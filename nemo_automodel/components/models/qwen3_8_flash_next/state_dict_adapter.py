# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""State-dict conversion for Qwen3.8-Flash-Next and its owner-sharded Engram table.

Dense, grouped-MoE, shared-expert, and GatedDeltaNet parameters reuse the
Qwen3.5-MoE checkpoint layouts.  The PLE table is special: the checkpoint
stores ``split_ngram_parts`` physical shard tensors while the native module
registers one contiguous rank-local row range.  ``to_hf`` exposes the local
range as narrow views of the native parameter, so the checkpoint reader writes
directly into final model storage and the 51.2B-parameter global table is
never materialized.  MTP checkpoint keys are ignored in both directions
because the SFT target does not construct MTP.
"""

from __future__ import annotations

import re
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.qwen3_5_moe.state_dict_adapter import (
    _BASE_SPLIT_FP8_EXPERT_PARAM,
    _FP8_BLOCK_SIZE,
    Qwen3_5MoeStateDictAdapter,
    _get_local_safetensors_keys,
)
from nemo_automodel.components.models.qwen3_8_flash_next.config import Qwen3_8_FlashNextTextConfig
from nemo_automodel.components.models.qwen3_8_flash_next.engram import Qwen3_8_FlashNextOwnerShardedEmbedding
from nemo_automodel.components.moe import state_dict_utils
from nemo_automodel.components.moe.experts import dequantize_block_fp8_3d
from nemo_automodel.components.moe.layers import MoEConfig

_MTP_HF_TO_NATIVE_PREFIX = {
    "mtp.fc_embedding.": "mtp.layers.0.fc_embedding.",
    "mtp.fc_hidden.": "mtp.layers.0.fc_hidden.",
    "mtp.hyper_connection_mixer.": "mtp.layers.0.hyper_connection_mixer.",
}
_MTP_NATIVE_TO_HF_PREFIX = {native: hf for hf, native in _MTP_HF_TO_NATIVE_PREFIX.items()}


def _replace_prefix(key: str, prefixes: dict[str, str]) -> str:
    for old, new in prefixes.items():
        if key.startswith(old):
            return new + key[len(old) :]
    return key


_NATIVE_FP8_EXPERT_KEY_RE = re.compile(
    r"^(((?:model\.)?(?:language_model\.)?|mtp\.)layers\.(\d+)\.mlp\.experts)\."
    r"(gate_and_up_projs|down_projs)(_fp8|_scale_inv)?$"
)
_HF_FP8_EXPERT_WEIGHT_RE = re.compile(
    r"^(?:(?:model\.)?(?:language_model\.)?|mtp\.)layers\.\d+\.mlp\.experts\.\d+\.(?:gate_proj|up_proj|down_proj)\.weight$"
)
_HF_FP8_EXPERT_SCALE_RE = re.compile(
    r"^(?:(?:model\.)?(?:language_model\.)?|mtp\.)layers\.\d+\.mlp\.experts\.\d+\.(?:gate_proj|up_proj|down_proj)\.weight_scale_inv$"
)
_DCP_FP8_MASTER_KEY_RE = re.compile(
    r"^(((?:model\.)?(?:language_model\.)?|mtp\.)layers\.(\d+)\.mlp\.experts)\.(gate_and_up_projs|down_projs)\.master_weight$"
)
_MTP_SPLIT_FP8_EXPERT_PARAM = re.compile(
    r"mtp\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight(?P<scale>_scale_inv)?$"
)


def quantize_block_fp8_3d(weight: torch.Tensor, block_size: int = _FP8_BLOCK_SIZE) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a ``[E, out, in]`` BF16/FP32 weight tensor to 128x128 blockwise E4M3 + FP32 scale_inv."""
    e, out_dim, in_dim = weight.shape
    pad_out = (block_size - out_dim % block_size) % block_size
    pad_in = (block_size - in_dim % block_size) % block_size
    w_f = weight.float()
    if pad_out or pad_in:
        w_f = torch.nn.functional.pad(w_f, (0, pad_in, 0, pad_out))
    nb_out = w_f.shape[1] // block_size
    nb_in = w_f.shape[2] // block_size
    blocks = w_f.view(e, nb_out, block_size, nb_in, block_size)
    amax = blocks.abs().amax(dim=(2, 4)).clamp(min=1e-12)
    scale_inv = (amax / 448.0).to(torch.float32)
    q = (blocks / scale_inv.unsqueeze(2).unsqueeze(4)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.view(e, w_f.shape[1], w_f.shape[2])[:, :out_dim, :in_dim].contiguous(), scale_inv.contiguous()


class Qwen3_8_FlashNextStateDictAdapter(Qwen3_5MoeStateDictAdapter):
    """Convert Qwen3.8-Flash-Next checkpoints without gathering the global PLE table."""

    _supports_low_memory_dcp_load = True

    def __init__(
        self,
        config: Qwen3_8_FlashNextTextConfig,
        moe_config: MoEConfig,
        backend: BackendConfig,
        engram_table: Qwen3_8_FlashNextOwnerShardedEmbedding,
        dtype: torch.dtype = torch.bfloat16,
        pretrained_model_name_or_path: str | None = None,
        model: Any | None = None,
        *,
        load_mtp: bool = False,
    ) -> None:
        super().__init__(
            config=config,
            moe_config=moe_config,
            backend=backend,
            dtype=dtype,
            pretrained_model_name_or_path=pretrained_model_name_or_path,
            mtp_expert_hf_layout="grouped",
            text_only=False,
        )
        self.engram_table = engram_table
        self._model = model
        self.load_mtp = load_mtp
        self.fp8_native = bool(getattr(backend, "fp8_native", False))
        self.fp8_keep_master_weights = bool(getattr(backend, "fp8_keep_master_weights", True))
        self.exports_quantized_hf = self.fp8_native
        self.split_ngram_parts = int(config.split_ngram_parts)
        ple_layer_idx = int(config.ple_layer_ids[0]) - 1
        self._table_native_key = f"model.language_model.layers.{ple_layer_idx}.ple.ple_embedding.ngram_embedding.weight"
        self._table_hf_prefix = self._table_native_key.removesuffix(".weight")
        self._table_scale_key = f"{self._table_hf_prefix}.weight_scale"
        self._table_hf_key_pattern = re.compile(rf"{re.escape(self._table_hf_prefix)}\.shard_(\d+)\.weight")
        self._checkpoint_has_ple_scale: bool | None = None
        self._bf16_ple_staging: torch.Tensor | None = None
        self._bf16_expert_staging: dict[str, Any] = {}
        self._for_checkpoint_load: bool = False
        self._is_init_step: bool = True
        self._include_fp8_masters: bool = False

        self._rows_per_checkpoint_shard = engram_table.num_embeddings // self.split_ngram_parts
        if not engram_table.owner_group_pending:
            self._validate_checkpoint_shard_alignment()
        self._view_loaded_native_keys: set[str] = set()

    def _validate_checkpoint_shard_alignment(self) -> None:
        """Raise unless this rank's row range covers complete physical checkpoint shards."""
        if self.engram_table.owner_group_pending:
            raise RuntimeError("The Engram owner group must be bound before converting its checkpoint shards")
        start, end = int(self.engram_table.global_row_start), int(self.engram_table.global_row_end)
        if start % self._rows_per_checkpoint_shard or end % self._rows_per_checkpoint_shard:
            raise ValueError(
                "The owner-sharded Engram row range must align to complete physical checkpoint shards; "
                f"got [{start}, {end}) with {self._rows_per_checkpoint_shard} rows per shard."
            )

    def _local_checkpoint_shard_range(self) -> tuple[int, int]:
        """Return the half-open range of physical checkpoint shards this rank owns."""
        self._validate_checkpoint_shard_alignment()
        start, end = int(self.engram_table.global_row_start), int(self.engram_table.global_row_end)
        return start // self._rows_per_checkpoint_shard, end // self._rows_per_checkpoint_shard

    @property
    def view_loaded_native_keys(self) -> set[str]:
        """Return native parameters already populated through checkpoint views."""
        return set(self._view_loaded_native_keys)

    def _expand_fp8_expert_tensor(
        self, fqn: str, tensor: Any, *, include_masters: bool = False
    ) -> list[tuple[str, Any]] | None:
        m = _NATIVE_FP8_EXPERT_KEY_RE.match(fqn)
        if m is None:
            return None
        expert_prefix, _, _, base_proj, suffix = m.groups()
        if suffix is None:
            if include_masters:
                return [(f"{expert_prefix}.{base_proj}.master_weight", tensor)]
            return []  # BF16 master weights are omitted from HF FP8 export/load views

        splits, expert_ids = state_dict_utils.split_experts_weights_dtensor_aware(
            tensor,
            self.moe_config.n_routed_experts,
        )
        result: list[tuple[str, Any]] = []
        hf_suffix = "weight" if suffix == "_fp8" else "weight_scale_inv"
        if base_proj == "gate_and_up_projs":
            split_dim = (
                self.moe_config.moe_inter_dim
                if suffix == "_fp8"
                else (self.moe_config.moe_inter_dim + _FP8_BLOCK_SIZE - 1) // _FP8_BLOCK_SIZE
            )
            for expert_tensor, expert_id in zip(splits, expert_ids):
                gate_t = expert_tensor[:split_dim]
                up_t = expert_tensor[split_dim:]
                result.append((f"{expert_prefix}.{expert_id}.gate_proj.{hf_suffix}", gate_t))
                result.append((f"{expert_prefix}.{expert_id}.up_proj.{hf_suffix}", up_t))
        else:
            for expert_tensor, expert_id in zip(splits, expert_ids):
                result.append((f"{expert_prefix}.{expert_id}.down_proj.{hf_suffix}", expert_tensor))
        return result

    def get_hf_state_dict_keys(self, state_dict: dict[str, Any]) -> list[str]:
        """Return the rank-independent global HF key set without gathering PLE."""
        keys: list[str] = []
        for fqn, tensor in state_dict.items():
            if (fqn.startswith("mtp.") and not self.load_mtp) or re.match(r".*_extra_state.*", fqn):
                continue
            if fqn == self._table_native_key:
                keys.extend(
                    f"{self._table_hf_prefix}.shard_{shard_idx}.weight" for shard_idx in range(self.split_ngram_parts)
                )
                continue
            if fqn == self._table_scale_key:
                if self.fp8_native:
                    keys.append(self._table_scale_key)
                continue
            if self.fp8_native:
                expanded = self._expand_fp8_expert_tensor(fqn, tensor)
                if expanded is not None:
                    keys.extend(k for k, _ in expanded)
                    continue
            keys.extend(
                key
                for key, _ in self.convert_single_tensor_to_hf(
                    fqn,
                    tensor,
                    exclude_key_regex=r".*_extra_state.*",
                    quantization=self.fp8_native,
                )
            )
        return keys

    def _has_checkpoint_ple_scale(self) -> bool:
        if self._checkpoint_has_ple_scale is None:
            keys = _get_local_safetensors_keys(self.pretrained_model_name_or_path)
            self._checkpoint_has_ple_scale = self._table_scale_key in keys
        return self._checkpoint_has_ple_scale

    def to_hf(
        self,
        state_dict: dict[str, Any],
        exclude_key_regex: str | None = None,
        quantization: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        prev_for_load = self._for_checkpoint_load
        prev_is_init = self._is_init_step
        prev_include_masters = self._include_fp8_masters
        self._for_checkpoint_load = bool(kwargs.get("for_checkpoint_load", False))
        # Default True when caller did not specify (e.g. direct HF init); False only on DCP training resume
        self._is_init_step = bool(kwargs.get("is_init_step", True))
        self._include_fp8_masters = bool(kwargs.get("include_fp8_masters", False))
        try:
            hf_state_dict = super().to_hf(
                state_dict,
                exclude_key_regex=exclude_key_regex,
                quantization=quantization,
                **kwargs,
            )
            if (
                not self.fp8_native
                and self._for_checkpoint_load
                and self._is_init_step
                and self._has_checkpoint_ple_scale()
            ):
                local_w = (
                    self.engram_table.weight.to_local()
                    if isinstance(self.engram_table.weight, DTensor)
                    else self.engram_table.weight
                )
                hf_state_dict[self._table_scale_key] = torch.ones(1, dtype=torch.bfloat16, device=local_w.device)
            return hf_state_dict
        finally:
            self._for_checkpoint_load = prev_for_load
            self._is_init_step = prev_is_init
            self._include_fp8_masters = prev_include_masters

    def convert_single_tensor_to_hf(self, fqn: str, tensor: Any, **kwargs: Any) -> list[tuple[str, Any]]:
        """Convert one native tensor, specializing PLE, FP8 MoE, and MTP entries."""
        if fqn.startswith("mtp.") and not self.load_mtp:
            return []
        for_checkpoint_load = self._for_checkpoint_load or bool(kwargs.get("for_checkpoint_load", False))
        is_init_step = self._is_init_step if self._for_checkpoint_load else bool(kwargs.get("is_init_step", True))
        if fqn == self._table_scale_key:
            if self.fp8_native:
                if for_checkpoint_load and is_init_step and not self._has_checkpoint_ple_scale():
                    return []
                return [(self._table_scale_key, tensor)]
            return []
        if fqn == self._table_native_key:
            local_tensor = tensor.to_local() if isinstance(tensor, DTensor) else tensor
            if (
                self.fp8_native
                and for_checkpoint_load
                and is_init_step
                and not self._has_checkpoint_ple_scale()
                and local_tensor.dtype == torch.float8_e4m3fn
            ):
                if self._bf16_ple_staging is None or self._bf16_ple_staging.shape != local_tensor.shape:
                    self._bf16_ple_staging = torch.empty(
                        local_tensor.shape, dtype=torch.bfloat16, device=local_tensor.device
                    )
                local_tensor = self._bf16_ple_staging
            exclude_key_regex = kwargs.get("exclude_key_regex")
            views: list[tuple[str, torch.Tensor]] = []
            first_local_shard, end_local_shard = self._local_checkpoint_shard_range()
            for shard_idx in range(first_local_shard, end_local_shard):
                key = f"{self._table_hf_prefix}.shard_{shard_idx}.weight"
                if exclude_key_regex and re.match(exclude_key_regex, key):
                    continue
                local_row_start = shard_idx * self._rows_per_checkpoint_shard - int(self.engram_table.global_row_start)
                views.append((key, local_tensor.narrow(0, local_row_start, self._rows_per_checkpoint_shard)))
            return views

        if self.fp8_native:
            # DCP training checkpoints saved by fp8_native=True always use split-fp8 (+ master_weight);
            # only base HF checkpoint init (is_init_step=True) may come from a grouped BF16 checkpoint.
            source_layout = self._get_expert_hf_layout() if (for_checkpoint_load and is_init_step) else "split-fp8"
            m = _NATIVE_FP8_EXPERT_KEY_RE.match(fqn)
            if m is not None:
                if source_layout == "split-fp8":
                    expanded = self._expand_fp8_expert_tensor(
                        fqn, tensor, include_masters=self._include_fp8_masters
                    )
                    return expanded if expanded is not None else []
                # Loading a BF16 grouped checkpoint into fp8_native=True:
                expert_prefix, _, _, base_proj, suffix = m.groups()
                if suffix == "_scale_inv":
                    return []
                if suffix == "_fp8":
                    mtp_frozen = fqn.startswith("mtp.") and self._model is not None and not getattr(self._model, "mtp_enable_train", True)
                    if self.fp8_keep_master_weights and not mtp_frozen:
                        return []
                    # Ref mode (no BF16 masters): stage BF16 DTensor/Tensor matching grouped layout
                    master_fqn = f"{expert_prefix}.{base_proj}"
                    if isinstance(tensor, DTensor):
                        local_t = tensor.to_local()
                        staging_local = torch.empty(
                            (local_t.shape[0], local_t.shape[2], local_t.shape[1]),
                            dtype=torch.bfloat16,
                            device=local_t.device,
                        )
                        staging = DTensor.from_local(
                            staging_local,
                            device_mesh=tensor.device_mesh,
                            placements=tensor.placements,
                            run_check=False,
                        )
                    else:
                        staging = torch.empty(
                            (tensor.shape[0], tensor.shape[2], tensor.shape[1]),
                            dtype=torch.bfloat16,
                            device=tensor.device,
                        )
                    self._bf16_expert_staging[master_fqn] = staging
                    return [
                        (_replace_prefix(key, _MTP_NATIVE_TO_HF_PREFIX), value)
                        for key, value in super().convert_single_tensor_to_hf(
                            master_fqn, staging, **{**kwargs, "quantization": False}
                        )
                    ]
                return [
                    (_replace_prefix(key, _MTP_NATIVE_TO_HF_PREFIX), value)
                    for key, value in super().convert_single_tensor_to_hf(fqn, tensor, **{**kwargs, "quantization": False})
                ]

        # Fallback: non-fp8_native path (keep float32 scales when dequantizing FP8 checkpoints)
        res = super().convert_single_tensor_to_hf(fqn, tensor, **kwargs)
        if fqn.startswith("mtp."):
            res = [(_replace_prefix(key, _MTP_NATIVE_TO_HF_PREFIX), value) for key, value in res]
        if kwargs.get("quantization", False) and not self.fp8_native:
            res = [
                (k, v.to(torch.float32) if k.endswith(".weight_scale_inv") and v.dtype != torch.float32 else v)
                for k, v in res
            ]
        return res

    def _populate_master_weights_from_fp8(self, loaded_layers: set[str]) -> None:
        """Dequantize local EP FP8 experts into trainable BF16/FP32 master weights on each rank."""
        if self._model is None or not self.fp8_keep_master_weights:
            return
        lm = getattr(getattr(self._model, "model", self._model), "language_model", None)
        mtp = getattr(self._model, "mtp", None)
        for layer_token in sorted(loaded_layers):
            if layer_token.startswith("mtp:"):
                mtp_idx = int(layer_token.split(":", 1)[1])
                if mtp is None or not hasattr(mtp, "layers") or mtp_idx >= len(mtp.layers):
                    continue
                layer = mtp.layers[mtp_idx]
                layer_prefix = f"mtp.layers.{mtp_idx}"
            else:
                if lm is None or not hasattr(lm, "layers") or layer_token not in lm.layers:
                    continue
                layer = lm.layers[layer_token]
                prefix = "model.language_model" if self._uses_model_prefix else "language_model"
                layer_prefix = f"{prefix}.layers.{layer_token}"
            experts = getattr(getattr(layer, "mlp", None), "experts", None)
            if experts is None or not getattr(experts, "_fp8_native", False):
                continue
            for master_name, fp8_name, scale_name in (
                ("gate_and_up_projs", "gate_and_up_projs_fp8", "gate_and_up_projs_scale_inv"),
                ("down_projs", "down_projs_fp8", "down_projs_scale_inv"),
            ):
                master = getattr(experts, master_name, None)
                fp8_param = getattr(experts, fp8_name, None)
                scale_param = getattr(experts, scale_name, None)
                if master is None or fp8_param is None or scale_param is None:
                    continue
                fp8_local = fp8_param.to_local() if isinstance(fp8_param, DTensor) else fp8_param
                scale_local = scale_param.to_local() if isinstance(scale_param, DTensor) else scale_param
                master_local = master.to_local() if isinstance(master, DTensor) else master
                dequant = dequantize_block_fp8_3d(fp8_local, scale_local, master_local.dtype).transpose(1, 2)
                if isinstance(master, DTensor):
                    # Handle ep_shard placement on dim=1 when dp_size > ep_size
                    mesh = master.device_mesh
                    for m_dim, pl in enumerate(master.placements):
                        if pl.is_shard(1) and mesh.size(m_dim) > 1:
                            shard_size = mesh.size(m_dim)
                            shard_rank = mesh.get_local_rank(m_dim)
                            chunk = dequant.shape[1] // shard_size
                            dequant = dequant[:, shard_rank * chunk : (shard_rank + 1) * chunk, :]
                with torch.no_grad():
                    master_local.copy_(dequant)
                self._view_loaded_native_keys.add(f"{layer_prefix}.mlp.experts.{master_name}")

    def _quantize_loaded_bf16_to_fp8(self, state_dict: dict[str, Any]) -> None:
        """Quantize BF16 checkpoint weights into native FP8 buffers when fp8_native=True loads a BF16 ckpt."""
        if self._model is None:
            return
        lm = getattr(getattr(self._model, "model", self._model), "language_model", None)
        if lm is None or not hasattr(lm, "layers"):
            return
        # Quantize PLE if BF16 shards were loaded without weight_scale
        if self._bf16_ple_staging is not None and self._table_native_key in self._view_loaded_native_keys:
            w_local = (
                self.engram_table.weight.to_local()
                if isinstance(self.engram_table.weight, DTensor)
                else self.engram_table.weight
            )
            amax = self._bf16_ple_staging.float().abs().max()
            if self.engram_table.process_group is not None:
                dist.all_reduce(amax, op=dist.ReduceOp.MAX, group=self.engram_table.process_group)
            scale = (amax / 448.0).clamp(min=1e-12).to(torch.bfloat16)
            with torch.no_grad():
                self.engram_table.weight_scale.copy_(scale.view(1))
                w_local.copy_((self._bf16_ple_staging.float() / scale.float()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn))
            self._view_loaded_native_keys.add(self._table_scale_key)
            self._bf16_ple_staging = None

        # Quantize experts from state_dict (or Ref staging) BF16 grouped tensors into *_fp8 + *_scale_inv
        prefix = "model.language_model" if self._uses_model_prefix else "language_model"
        layer_items: list[tuple[str, Any]] = [
            (f"{prefix}.layers.{layer_idx_str}", layer) for layer_idx_str, layer in lm.layers.items()
        ]
        mtp = getattr(self._model, "mtp", None)
        if self.load_mtp and mtp is not None and hasattr(mtp, "layers"):
            for mtp_idx, layer in enumerate(mtp.layers):
                layer_items.append((f"mtp.layers.{mtp_idx}", layer))

        for layer_prefix, layer in layer_items:
            experts = getattr(getattr(layer, "mlp", None), "experts", None)
            if experts is None or not getattr(experts, "_fp8_native", False):
                continue
            for master_name, fp8_name, scale_name in (
                ("gate_and_up_projs", "gate_and_up_projs_fp8", "gate_and_up_projs_scale_inv"),
                ("down_projs", "down_projs_fp8", "down_projs_scale_inv"),
            ):
                native_key = f"{layer_prefix}.mlp.experts.{master_name}"
                val = state_dict.get(native_key)
                if val is None:
                    val = self._bf16_expert_staging.pop(native_key, None)
                if val is None:
                    continue
                val_local = val.to_local() if isinstance(val, DTensor) else val
                q_t, s_t = quantize_block_fp8_3d(val_local.transpose(1, 2).contiguous())
                fp8_param = getattr(experts, fp8_name)
                scale_param = getattr(experts, scale_name)
                fp8_local = fp8_param.to_local() if isinstance(fp8_param, DTensor) else fp8_param
                scale_local = scale_param.to_local() if isinstance(scale_param, DTensor) else scale_param
                with torch.no_grad():
                    fp8_local.copy_(q_t)
                    scale_local.copy_(s_t)
                self._view_loaded_native_keys.add(f"{layer_prefix}.mlp.experts.{fp8_name}")
                self._view_loaded_native_keys.add(f"{layer_prefix}.mlp.experts.{scale_name}")
                if not self.fp8_keep_master_weights:
                    state_dict.pop(native_key, None)
        self._bf16_expert_staging.clear()

    def from_hf(
        self,
        hf_state_dict: dict[str, Any],
        device_mesh: DeviceMesh | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Convert HF weights (native FP8 or BF16) to native module storage."""
        self._view_loaded_native_keys.clear()
        self._uses_model_prefix = any(key.startswith("model.") for key in hf_state_dict if not key.startswith("mtp."))
        checkpoint_keys = set(hf_state_dict)
        expert_layout = self._get_expert_hf_layout(checkpoint_keys) if checkpoint_keys else "grouped"

        filtered_state_dict: dict[str, Any] = {}
        ple_weight_scale: torch.Tensor | None = None
        fp8_expert_layers_loaded: set[str] = set()
        fp8_master_layers_loaded: set[str] = set()

        try:
            for key, value in hf_state_dict.items():
                if key.startswith("mtp."):
                    if not self.load_mtp:
                        continue
                    key = _replace_prefix(key, _MTP_HF_TO_NATIVE_PREFIX)
                if self._table_hf_key_pattern.fullmatch(key):
                    self._view_loaded_native_keys.add(self._table_native_key)
                    continue
                if key == self._table_scale_key:
                    if self.fp8_native:
                        filtered_state_dict[key] = value
                    else:
                        ple_weight_scale = value
                    continue
                if self.fp8_native:
                    m_master = _DCP_FP8_MASTER_KEY_RE.match(key)
                    if m_master is not None:
                        prefix, ns_prefix, layer_num, base_proj = m_master.groups()
                        self._view_loaded_native_keys.add(f"{prefix}.{base_proj}")
                        token = f"mtp:{layer_num}" if ns_prefix == "mtp." else layer_num
                        fp8_master_layers_loaded.add(token)
                        continue
                if self.fp8_native and expert_layout == "split-fp8":
                    m = _BASE_SPLIT_FP8_EXPERT_PARAM.match(key)
                    if m is not None:
                        layer_num = m.group(1)
                        proj = m.group(3)
                        is_scale = bool(m.group("scale"))
                        fp8_expert_layers_loaded.add(layer_num)
                        prefix = "model.language_model" if self._uses_model_prefix else "language_model"
                        if proj in ("gate_proj", "up_proj"):
                            target = "gate_and_up_projs_scale_inv" if is_scale else "gate_and_up_projs_fp8"
                        else:
                            target = "down_projs_scale_inv" if is_scale else "down_projs_fp8"
                        self._view_loaded_native_keys.add(f"{prefix}.layers.{layer_num}.mlp.experts.{target}")
                        continue
                    m_mtp = _MTP_SPLIT_FP8_EXPERT_PARAM.match(key)
                    if m_mtp is not None:
                        layer_num = m_mtp.group(1)
                        proj = m_mtp.group(3)
                        is_scale = bool(m_mtp.group("scale"))
                        fp8_expert_layers_loaded.add(f"mtp:{layer_num}")
                        if proj in ("gate_proj", "up_proj"):
                            target = "gate_and_up_projs_scale_inv" if is_scale else "gate_and_up_projs_fp8"
                        else:
                            target = "down_projs_scale_inv" if is_scale else "down_projs_fp8"
                        self._view_loaded_native_keys.add(f"mtp.layers.{layer_num}.mlp.experts.{target}")
                        continue
                filtered_state_dict[key] = value

            if self.fp8_native and expert_layout == "split-fp8":
                # Prevent super().from_hf() from creating dummy BF16 experts if all expert keys were handled via views
                adapted = super().from_hf(filtered_state_dict, device_mesh=device_mesh, **kwargs)
                layers_needing_dequant = fp8_expert_layers_loaded - fp8_master_layers_loaded
                if layers_needing_dequant:
                    self._populate_master_weights_from_fp8(layers_needing_dequant)
                return adapted

            adapted = super().from_hf(filtered_state_dict, device_mesh=device_mesh, **kwargs)
            if self.fp8_native and expert_layout == "grouped":
                self._quantize_loaded_bf16_to_fp8(adapted)
            elif not self.fp8_native and ple_weight_scale is not None:
                # BF16 training from an FP8 checkpoint: apply PLE weight_scale in-place
                w_local = (
                    self.engram_table.weight.to_local()
                    if isinstance(self.engram_table.weight, DTensor)
                    else self.engram_table.weight
                )
                with torch.no_grad():
                    w_local.mul_(ple_weight_scale.to(device=w_local.device, dtype=w_local.dtype))
            return adapted
        finally:
            self._bf16_ple_staging = None
            self._bf16_expert_staging.clear()

    def forced_hf_dtype_mapping(self, state_dict: dict[str, Any]) -> dict[str, str]:
        """Return HF export dtype overrides for native FP8 tensors, preserving base GDN dtypes."""
        mapping: dict[str, str] = {}
        if self.fp8_native:
            for key in state_dict:
                if _HF_FP8_EXPERT_WEIGHT_RE.match(key) or self._table_hf_key_pattern.fullmatch(key):
                    mapping[key] = "F8_E4M3"
                elif _HF_FP8_EXPERT_SCALE_RE.match(key):
                    mapping[key] = "F32"
                elif key == self._table_scale_key:
                    mapping[key] = "BF16"
        return mapping
