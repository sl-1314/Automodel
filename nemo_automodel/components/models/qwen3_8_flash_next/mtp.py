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

"""Multi-token prediction (MTP) head of Qwen3.8-Flash-Next checkpoints such as Qwen4-35B-A3B.

Slot ``t`` of the head predicts token ``t + 2``. It fuses the HyperConnection
streams that leave the last decoder layer at slot ``t`` with the input
embedding of token ``t + 1``, runs one PLE-free decoder layer (QSA attention
and MoE) at the trunk's own positions, and collapses the streams with its own
read-only HyperConnection mixer. The trunk's ``lm_head`` projects the result.
"""

from __future__ import annotations

import copy
from typing import Required, TypedDict, Unpack

import torch
from torch import nn

from nemo_automodel.components.distributed.activation_checkpointing import unwrap_checkpoint_wrapper
from nemo_automodel.components.models.common import BackendConfig, initialize_linear_module
from nemo_automodel.components.models.common.mtp import MTPConfig, MTPModule
from nemo_automodel.components.models.qwen3_8_flash_next.config import Qwen3_8_FlashNextTextConfig
from nemo_automodel.components.models.qwen3_8_flash_next.cp import Qwen3_8_FlashNextCPContext
from nemo_automodel.components.models.qwen3_8_flash_next.layers import (
    Qwen3_8_FlashNextDecoderLayer,
    Qwen3_8_FlashNextGroupedRMSNorm,
    Qwen3_8_FlashNextHyperConnection,
    _AttentionKwargs,
)
from nemo_automodel.components.moe.config import MoEConfig


class Qwen3_8_FlashNextMTPBatch(TypedDict, total=False):
    """Batch fields the MTP target preparation reads before context-parallel sharding."""

    input_ids: Required[torch.Tensor]
    labels: Required[torch.Tensor]
    cu_seqlens: torch.Tensor
    _packed_seq_ids: torch.Tensor


_MTP_BLOCK_KEYS = ("hybrid", "layer_types", "mtp_use_hidden_state_from_layer", "num_hidden_layers", "rope_theta")


def validate_qwen3_8_flash_next_mtp_config(config: Qwen3_8_FlashNextTextConfig) -> None:
    """Reject MTP settings this head does not implement."""
    block = config.mtp
    missing = [key for key in _MTP_BLOCK_KEYS if key not in block]
    if missing:
        raise ValueError(f"Qwen3.8-Flash-Next MTP needs every field of the config's mtp block; missing {missing}")
    unsupported: list[str] = []
    if config.mtp_num_hidden_layers != 1 or block["num_hidden_layers"] != 1:
        unsupported.append(
            f"mtp_num_hidden_layers={config.mtp_num_hidden_layers} and mtp.num_hidden_layers="
            f"{block['num_hidden_layers']} (one MTP layer is supported)"
        )
    if block["layer_types"] != ["full_attention"]:
        unsupported.append(f"mtp.layer_types={block['layer_types']} (only ['full_attention'])")
    if block["hybrid"] is not True:
        unsupported.append(f"mtp.hybrid={block['hybrid']} (only true)")
    if block["mtp_use_hidden_state_from_layer"] is not None:
        unsupported.append(
            f"mtp.mtp_use_hidden_state_from_layer={block['mtp_use_hidden_state_from_layer']} "
            "(only null: the streams after the last decoder layer)"
        )
    if float(block["rope_theta"]) != float(config.rope_theta):
        unsupported.append(
            f"mtp.rope_theta={block['rope_theta']} (must equal the decoder's rope_theta={config.rope_theta})"
        )
    if config.mtp_use_dedicated_embeddings:
        unsupported.append("mtp_use_dedicated_embeddings=true (the head shares the decoder's token embedding)")
    if unsupported:
        raise ValueError("Unsupported Qwen3.8-Flash-Next MTP configuration: " + "; ".join(unsupported))


def next_token_embeddings(
    inputs_embeds: torch.Tensor,
    *,
    following_embeds: torch.Tensor | None = None,
    padding_mask: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    cp_context: Qwen3_8_FlashNextCPContext | None = None,
) -> torch.Tensor:
    """Return, for every slot, the input embedding of the following token."""
    batch_size, sequence_length, hidden_size = inputs_embeds.shape
    if cp_context is None:
        start, total_length = 0, sequence_length
        following_embeds = inputs_embeds.new_zeros(batch_size, 1, hidden_size)
    else:
        if following_embeds is None:
            raise ValueError("Context-parallel MTP requires the embedding of the token after the local shard")
        start, total_length = cp_context.local_sequence_start, cp_context.global_sequence_length
        padding_mask, cu_seqlens = cp_context.global_padding_mask, cp_context.global_cu_seqlens
    shifted = torch.cat((inputs_embeds[:, 1:], following_embeds.to(inputs_embeds.dtype)), dim=1)

    no_following = torch.zeros(batch_size, total_length + 1, dtype=torch.bool, device=inputs_embeds.device)
    no_following[:, total_length] = True
    if padding_mask is not None:
        no_following[:, :total_length] |= padding_mask.to(torch.bool)
    if cu_seqlens is not None:
        no_following[:, cu_seqlens.reshape(-1).to(device=inputs_embeds.device, dtype=torch.long)] = True
    invalid = no_following[:, start + 1 : start + sequence_length + 1]
    return shifted.masked_fill(invalid.unsqueeze(-1), 0)


class Qwen3_8_FlashNextMTPSublayer(Qwen3_8_FlashNextDecoderLayer):
    """The MTP layer: embedding fusion, one PLE-free decoder layer, and the head's stream mixer."""

    def __init__(
        self,
        config: Qwen3_8_FlashNextTextConfig,
        moe_config: MoEConfig,
        backend: BackendConfig,
        dtype: torch.dtype,
    ) -> None:
        layer_idx = config.num_hidden_layers
        block_config = copy.copy(config)
        block_config.layer_types = [*config.layer_types, *config.mtp["layer_types"]]
        block_config.num_hidden_layers = layer_idx + 1
        # Rollout Routing Replay (R3) only captures target decoder layers; keep MTP gate free-running.
        mtp_moe_config = copy.copy(moe_config)
        if getattr(mtp_moe_config, "enable_routing_replay", False):
            mtp_moe_config.enable_routing_replay = False
        super().__init__(layer_idx, block_config, mtp_moe_config, backend)
        hidden_size, flat_hidden_size = config.hidden_size, config.hc_count * config.hidden_size
        self.enorm = Qwen3_8_FlashNextGroupedRMSNorm(hidden_size, group_size=hidden_size, eps=config.rms_norm_eps)
        self.hnorm = Qwen3_8_FlashNextGroupedRMSNorm(
            flat_hidden_size, group_size=flat_hidden_size, eps=config.rms_norm_eps
        )
        self.fc_embedding = initialize_linear_module(backend.linear, hidden_size, hidden_size, bias=False, dtype=dtype)
        self.fc_hidden = initialize_linear_module(backend.linear, hidden_size, hidden_size, bias=False, dtype=dtype)
        self.hyper_connection_mixer = Qwen3_8_FlashNextHyperConnection(
            hidden_size=hidden_size,
            hc_count=config.hc_count,
            lowrank_size=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            backend=backend,
            use_combine=False,
            dtype=dtype,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        embed_input: torch.Tensor,
        freqs_cis: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        cp_context: Qwen3_8_FlashNextCPContext | None = None,
        **attn_kwargs: Unpack[_AttentionKwargs],
    ) -> torch.Tensor:
        """Predict one token further ahead than the decoder."""
        projection_dtype = self.fc_hidden.weight.dtype
        streams = self.fc_hidden(self.hnorm(hidden_states).to(projection_dtype).unflatten(-1, (self.hc_count, -1)))
        embedding = self.fc_embedding(self.enorm(embed_input).to(projection_dtype))
        streams = (streams + embedding.unsqueeze(-2)).flatten(-2).to(hidden_states.dtype)
        streams = super().forward(
            streams,
            freqs_cis=freqs_cis,
            attention_mask=attention_mask,
            padding_mask=padding_mask,
            cp_context=cp_context,
            **attn_kwargs,
        )
        mixed, _ = self.hyper_connection_mixer.mix(streams)
        return mixed

    @torch.no_grad()
    def init_weights(self, buffer_device: torch.device, init_std: float = 0.02) -> None:
        """Initialize the layer for training without a checkpoint."""
        super().init_weights(buffer_device, init_std=init_std)
        self.enorm.reset_parameters()
        self.hnorm.reset_parameters()
        nn.init.trunc_normal_(self.fc_embedding.weight, mean=0.0, std=init_std)
        nn.init.trunc_normal_(self.fc_hidden.weight, mean=0.0, std=init_std)
        self.hyper_connection_mixer.init_weights(init_std=init_std)


class Qwen3_8_FlashNextMTP(MTPModule):
    """Qwen3.8-Flash-Next MTP head with one :class:`Qwen3_8_FlashNextMTPSublayer`."""

    def __init__(
        self,
        config: Qwen3_8_FlashNextTextConfig,
        mtp_config: MTPConfig,
        moe_config: MoEConfig,
        backend: BackendConfig,
        dtype: torch.dtype,
    ) -> None:
        validate_qwen3_8_flash_next_mtp_config(config)
        if mtp_config.num_layers != 1 or mtp_config.layer_pattern != "*":
            raise ValueError(
                "Qwen3.8-Flash-Next MTP runs one depth with one layer (pattern '*'); got "
                f"num_layers={mtp_config.num_layers}, layer_pattern={mtp_config.layer_pattern!r}"
            )

        def build_sublayer(
            *,
            global_idx: int,
            depth: int,
            sublayer_idx: int,
            block_type: str,
            has_fusion: bool,
            has_final_norm: bool,
        ) -> Qwen3_8_FlashNextMTPSublayer:
            del global_idx, depth, sublayer_idx, block_type, has_fusion, has_final_norm
            return Qwen3_8_FlashNextMTPSublayer(config, moe_config, backend, dtype)

        super().__init__(mtp_config, ["*"], build_sublayer)

    @torch.no_grad()
    def init_weights(self, buffer_device: torch.device, init_std: float = 0.02) -> None:
        """Initialize the head for training without a checkpoint."""
        for layer in self.layers:
            unwrap_checkpoint_wrapper(layer).init_weights(buffer_device, init_std=init_std)


__all__ = [
    "Qwen3_8_FlashNextMTP",
    "Qwen3_8_FlashNextMTPBatch",
    "Qwen3_8_FlashNextMTPSublayer",
    "next_token_embeddings",
    "validate_qwen3_8_flash_next_mtp_config",
]
