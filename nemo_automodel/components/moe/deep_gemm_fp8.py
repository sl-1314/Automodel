# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

"""Hopper SM90 DeepGEMM 128x128 blockwise FP8 grouped-GEMM support for MoE experts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
from torch.autograd import Function

from nemo_automodel.shared.import_utils import safe_import

_HAVE_DEEP_GEMM, deep_gemm = safe_import("deep_gemm")
_HAVE_SGL_KERNEL, sgl_kernel = safe_import("sgl_kernel")
_HAVE_SGL_FP8_QUANT = bool(_HAVE_SGL_KERNEL and hasattr(sgl_kernel, "sgl_per_token_group_quant_fp8"))
_HAVE_TRITON, triton = safe_import("triton")
_HAVE_TRITON_LANG, tl = safe_import("triton.language")

_FP8_BLOCK_SIZE = 128
_FP8_E4M3_MAX = 448.0
_FP8_E4M3_MIN = -448.0


if _HAVE_TRITON and _HAVE_TRITON_LANG:

    @triton.jit
    def _build_pad_layout_kernel(
        counts_ptr,
        unpad_starts_ptr,
        padded_counts_ptr,
        pad_starts_ptr,
        m_indices_ptr,
        unpad_to_pad_ptr,
        pad_to_unpad_ptr,
        BLOCK: tl.constexpr,
    ):
        e = tl.program_id(0)
        cnt = tl.load(counts_ptr + e)
        pcnt = tl.load(padded_counts_ptr + e)
        u_start = tl.load(unpad_starts_ptr + e)
        p_start = tl.load(pad_starts_ptr + e)
        for off in range(0, pcnt, BLOCK):
            offs = off + tl.arange(0, BLOCK)
            mask = offs < pcnt
            tl.store(m_indices_ptr + p_start + offs, e, mask=mask)
            is_real = offs < cnt
            src_idx = tl.where(is_real, u_start + offs, -1)
            tl.store(pad_to_unpad_ptr + p_start + offs, src_idx, mask=mask)
            tl.store(unpad_to_pad_ptr + u_start + offs, p_start + offs, mask=is_real)

    @triton.jit
    def _gather_pad_rows_kernel(
        src_ptr,
        dst_ptr,
        pad_to_unpad_ptr,
        K: tl.constexpr,
        src_stride: tl.constexpr,
        dst_stride: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0)
        src_row = tl.load(pad_to_unpad_ptr + row)
        for k_off in range(0, K, BLOCK_K):
            cols = k_off + tl.arange(0, BLOCK_K)
            mask = cols < K
            if src_row >= 0:
                vals = tl.load(src_ptr + src_row.to(tl.int64) * src_stride + cols, mask=mask, other=0.0)
            else:
                vals = tl.zeros((BLOCK_K,), dtype=dst_ptr.dtype.element_ty)
            tl.store(dst_ptr + row.to(tl.int64) * dst_stride + cols, vals, mask=mask)

    @triton.jit
    def _transpose_fp8_3d_kernel(
        src_ptr,
        dst_ptr,
        N,
        K,
        src_stride_e,
        src_stride_n,
        dst_stride_e,
        dst_stride_k,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        e = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_k = tl.program_id(2)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        in_mask = (n_offs[:, None] < N) & (k_offs[None, :] < K)
        tile = tl.load(
            src_ptr + e.to(tl.int64) * src_stride_e + n_offs[:, None].to(tl.int64) * src_stride_n + k_offs[None, :],
            mask=in_mask,
            other=0.0,
        )
        out_mask = (k_offs[:, None] < K) & (n_offs[None, :] < N)
        tl.store(
            dst_ptr + e.to(tl.int64) * dst_stride_e + k_offs[:, None].to(tl.int64) * dst_stride_k + n_offs[None, :],
            tl.trans(tile),
            mask=out_mask,
        )

    @triton.jit
    def _quantize_kn_to_nk_fp8_kernel(
        src_ptr,
        out_fp8_ptr,
        out_scale_ptr,
        K,
        N,
        src_stride_e,
        src_stride_k,
        out_stride_e,
        out_stride_n,
        s_stride_e,
        s_stride_nb,
        SUB: tl.constexpr,
    ):
        """Fused transpose + 128x128 blockwise E4M3 quantization: [E, K, N] -> [E, N, K] + [E, N//128, K//128]."""
        e = tl.program_id(0)
        bn = tl.program_id(1)
        bk = tl.program_id(2)
        k_base = bk * 128
        n_base = bn * 128

        amax = 0.0
        for sk in tl.static_range(0, 128, SUB):
            k_offs = k_base + sk + tl.arange(0, SUB)
            for sn in tl.static_range(0, 128, SUB):
                n_offs = n_base + sn + tl.arange(0, SUB)
                mask = (k_offs[:, None] < K) & (n_offs[None, :] < N)
                vals = tl.load(
                    src_ptr
                    + e.to(tl.int64) * src_stride_e
                    + k_offs[:, None].to(tl.int64) * src_stride_k
                    + n_offs[None, :],
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                tile_max = tl.max(tl.abs(vals))
                amax = tl.maximum(amax, tile_max)

        scale_inv = tl.maximum(amax, 1e-12) / 448.0
        tl.store(out_scale_ptr + e.to(tl.int64) * s_stride_e + bn * s_stride_nb + bk, scale_inv)

        for sk in tl.static_range(0, 128, SUB):
            k_offs = k_base + sk + tl.arange(0, SUB)
            for sn in tl.static_range(0, 128, SUB):
                n_offs = n_base + sn + tl.arange(0, SUB)
                in_mask = (k_offs[:, None] < K) & (n_offs[None, :] < N)
                vals = tl.load(
                    src_ptr
                    + e.to(tl.int64) * src_stride_e
                    + k_offs[:, None].to(tl.int64) * src_stride_k
                    + n_offs[None, :],
                    mask=in_mask,
                    other=0.0,
                ).to(tl.float32)
                q = tl.clamp(tl.div_rn(vals, scale_inv), -448.0, 448.0).to(out_fp8_ptr.dtype.element_ty)
                out_mask = (n_offs[:, None] < N) & (k_offs[None, :] < K)
                tl.store(
                    out_fp8_ptr
                    + e.to(tl.int64) * out_stride_e
                    + n_offs[:, None].to(tl.int64) * out_stride_n
                    + k_offs[None, :],
                    tl.trans(q),
                    mask=out_mask,
                )


def _fast_transpose_fp8_3d(w_fp8: torch.Tensor) -> torch.Tensor:
    e, n, k = w_fp8.shape
    if _HAVE_TRITON and _HAVE_TRITON_LANG and w_fp8.is_cuda and w_fp8.is_contiguous():
        out = torch.empty((e, k, n), dtype=w_fp8.dtype, device=w_fp8.device)
        BLOCK = 32
        grid = (e, triton.cdiv(n, BLOCK), triton.cdiv(k, BLOCK))
        _transpose_fp8_3d_kernel[grid](
            w_fp8, out, n, k, w_fp8.stride(0), w_fp8.stride(1), out.stride(0), out.stride(1),
            BLOCK_N=BLOCK, BLOCK_K=BLOCK, num_warps=4,
        )
        return out
    return w_fp8.transpose(1, 2).contiguous()


def _pad_rows_bf16(x: torch.Tensor, pad_to_unpad_idx: torch.Tensor | None, m_padded: int, unpad_to_pad_idx: torch.Tensor | None) -> torch.Tensor:
    if unpad_to_pad_idx is None:
        return x
    if _HAVE_TRITON and _HAVE_TRITON_LANG and x.is_cuda and pad_to_unpad_idx is not None:
        if not x.is_contiguous():
            x = x.contiguous()
        k = x.shape[1]
        out = torch.empty((m_padded, k), dtype=x.dtype, device=x.device)
        block_k = min(2048, triton.next_power_of_2(k))
        _gather_pad_rows_kernel[(m_padded,)](
            x, out, pad_to_unpad_idx, k, x.stride(0), out.stride(0), BLOCK_K=block_k, num_warps=8 if block_k >= 1024 else 4
        )
        return out
    out = x.new_zeros((m_padded, x.shape[1]))
    out[unpad_to_pad_idx] = x
    return out


def is_deep_gemm_fp8_available() -> bool:
    """Return True when Hopper (SM90) DeepGEMM blockwise FP8 grouped GEMM is usable."""
    if not _HAVE_DEEP_GEMM or not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability()[0] == 9 and hasattr(deep_gemm, "m_grouped_fp8_gemm_nt_contiguous")


def quantize_per_token_1x128(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2-D ``[M, K]`` BF16/FP16/FP32 activations into 1x128 E4M3 + FP32 scale_inv."""
    if not x.is_contiguous():
        x = x.contiguous()
    m, k = x.shape
    if _HAVE_SGL_FP8_QUANT and k % _FP8_BLOCK_SIZE == 0 and m > 0:
        x_q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
        x_s = torch.empty((m, k // _FP8_BLOCK_SIZE), dtype=torch.float32, device=x.device)
        sgl_kernel.sgl_per_token_group_quant_fp8(
            x, x_q, x_s, _FP8_BLOCK_SIZE, 1e-10, _FP8_E4M3_MIN, _FP8_E4M3_MAX, False
        )
        return x_q, x_s
    return deep_gemm.per_token_cast_to_fp8(x, use_ue8m0=False)


def dequantize_per_token_1x128(x_q: torch.Tensor, x_s: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Dequantize 2-D ``[M, K]`` 1x128 E4M3 + ``[M, K // 128]`` FP32 scales back to ``out_dtype``."""
    m, k = x_q.shape
    if m == 0:
        return torch.empty((0, k), dtype=out_dtype, device=x_q.device)
    return (x_q.float().view(m, k // _FP8_BLOCK_SIZE, _FP8_BLOCK_SIZE) * x_s.unsqueeze(-1)).view(m, k).to(out_dtype)


@dataclass
class DeepGEMMPadLayout:
    """Reusable padding/offset metadata for one MoE dispatch across GEMM1 & GEMM2."""

    m_unpadded: int
    m_padded: int
    offs: torch.Tensor
    m_indices: torch.Tensor
    unpad_to_pad_idx: torch.Tensor | None
    pad_to_unpad_idx: torch.Tensor | None


def build_deep_gemm_pad_layout(tokens_per_expert: torch.Tensor, device: torch.device) -> DeepGEMMPadLayout:
    """Build 128-aligned contiguous grouped-GEMM layout from per-expert token counts."""
    align = deep_gemm.get_mk_alignment_for_contiguous_layout() if _HAVE_DEEP_GEMM else _FP8_BLOCK_SIZE
    num_experts = tokens_per_expert.numel()

    if tokens_per_expert.device.type == "cpu":
        counts_cpu = tokens_per_expert.to(torch.int64)
        padded_cpu = ((counts_cpu + align - 1) // align) * align
        m_unpadded = int(counts_cpu.sum().item())
        m_padded = int(padded_cpu.sum().item())
        counts_gpu = counts_cpu.to(device=device, non_blocking=True)
        padded_gpu = padded_cpu.to(device=device, non_blocking=True)
    else:
        counts_gpu = tokens_per_expert.to(device=device, dtype=torch.int64)
        padded_gpu = ((counts_gpu + align - 1) // align) * align
        m_unpadded = int(counts_gpu.sum().item())
        m_padded = int(padded_gpu.sum().item())

    offs_i64 = counts_gpu.cumsum(dim=0)
    offs = offs_i64.to(torch.int32)
    unpad_starts = offs_i64 - counts_gpu
    pad_cumsum = padded_gpu.cumsum(dim=0)
    pad_starts = pad_cumsum - padded_gpu

    m_indices = torch.empty((m_padded,), dtype=torch.int32, device=device)
    if m_unpadded == m_padded:
        unpad_to_pad_idx = None
        pad_to_unpad_idx = None
    else:
        unpad_to_pad_idx = torch.empty((m_unpadded,), dtype=torch.int64, device=device)
        pad_to_unpad_idx = torch.empty((m_padded,), dtype=torch.int32, device=device)

    if _HAVE_TRITON and _HAVE_TRITON_LANG and m_padded > 0 and unpad_to_pad_idx is not None:
        _build_pad_layout_kernel[(num_experts,)](
            counts_gpu,
            unpad_starts,
            padded_gpu,
            pad_starts,
            m_indices,
            unpad_to_pad_idx,
            pad_to_unpad_idx,
            BLOCK=256,
            num_warps=4,
        )
    else:
        expert_ids_i32 = torch.arange(num_experts, device=device, dtype=torch.int32)
        m_indices = torch.repeat_interleave(expert_ids_i32, padded_gpu)
        if unpad_to_pad_idx is not None:
            shift = pad_starts - unpad_starts
            expert_of_tok = torch.repeat_interleave(torch.arange(num_experts, device=device, dtype=torch.int64), counts_gpu)
            unpad_to_pad_idx = torch.arange(m_unpadded, device=device, dtype=torch.int64) + shift[expert_of_tok]
            pad_to_unpad_idx = torch.full((m_padded,), -1, dtype=torch.int32, device=device)
            pad_to_unpad_idx[unpad_to_pad_idx] = torch.arange(m_unpadded, device=device, dtype=torch.int32)

    return DeepGEMMPadLayout(
        m_unpadded=m_unpadded,
        m_padded=m_padded,
        offs=offs,
        m_indices=m_indices,
        unpad_to_pad_idx=unpad_to_pad_idx,
        pad_to_unpad_idx=pad_to_unpad_idx,
    )


class _DeepGEMMGroupedMM(Function):
    """Hopper DeepGEMM 128x128 blockwise FP8 grouped GEMM (fwd + dgrad) with BF16 wgrad on master weights."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_master: torch.Tensor | None,
        w_fp8: torch.Tensor,
        w_scale_inv: torch.Tensor,
        offs: torch.Tensor,
        m_indices: torch.Tensor,
        unpad_to_pad_idx: torch.Tensor | None,
        pad_to_unpad_idx: torch.Tensor | None,
        m_padded: int,
    ) -> torch.Tensor:
        out_features = w_fp8.shape[1]
        x_pad = _pad_rows_bf16(x, pad_to_unpad_idx, m_padded, unpad_to_pad_idx)
        x_q, x_s = quantize_per_token_1x128(x_pad)
        out_pad = torch.empty((m_padded, out_features), dtype=x.dtype, device=x.device)
        deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
            (x_q, x_s),
            (w_fp8, w_scale_inv),
            out_pad,
            m_indices,
            disable_ue8m0_cast=True,
        )
        out = out_pad[unpad_to_pad_idx] if unpad_to_pad_idx is not None else out_pad

        ctx.save_for_backward(x, w_fp8, w_scale_inv, offs, m_indices, unpad_to_pad_idx, pad_to_unpad_idx)
        ctx.m_padded = m_padded
        ctx.need_wgrad_tensor = w_master is not None
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, w_fp8, w_scale_inv, offs, m_indices, unpad_to_pad_idx, pad_to_unpad_idx = ctx.saved_tensors
        m_padded = ctx.m_padded
        grad_output = grad_output.contiguous()

        grad_x = None
        if ctx.needs_input_grad[0]:
            in_features = w_fp8.shape[2]
            dy_pad = _pad_rows_bf16(grad_output, pad_to_unpad_idx, m_padded, unpad_to_pad_idx)
            dy_q, dy_s = quantize_per_token_1x128(dy_pad)
            wt_fp8 = _fast_transpose_fp8_3d(w_fp8)
            wt_s = w_scale_inv.transpose(1, 2).contiguous()
            dx_pad = torch.empty((m_padded, in_features), dtype=grad_output.dtype, device=grad_output.device)
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
                (dy_q, dy_s),
                (wt_fp8, wt_s),
                dx_pad,
                m_indices,
                disable_ue8m0_cast=True,
            )
            grad_x = dx_pad[unpad_to_pad_idx] if unpad_to_pad_idx is not None else dx_pad

        grad_w_master = None
        if ctx.need_wgrad_tensor and ctx.needs_input_grad[1]:
            grad_w_master = torch._grouped_mm(x.t(), grad_output, offs=offs)

        return grad_x, grad_w_master, None, None, None, None, None, None, None


def deep_gemm_grouped_mm(
    x: torch.Tensor,
    w_master: torch.Tensor | None,
    w_fp8: torch.Tensor,
    w_scale_inv: torch.Tensor,
    layout: DeepGEMMPadLayout,
) -> torch.Tensor:
    """Execute blockwise FP8 grouped GEMM when dimensions are 128-aligned, else dequant fallback."""
    out_dim, in_dim = w_fp8.shape[1], w_fp8.shape[2]
    if is_deep_gemm_fp8_available() and out_dim % _FP8_BLOCK_SIZE == 0 and in_dim % _FP8_BLOCK_SIZE == 0:
        return _DeepGEMMGroupedMM.apply(
            x,
            w_master,
            w_fp8,
            w_scale_inv,
            layout.offs,
            layout.m_indices,
            layout.unpad_to_pad_idx,
            layout.pad_to_unpad_idx,
            layout.m_padded,
        )
    if w_master is not None:
        w_bf16 = w_master.to(x.dtype)
    else:
        exp_s = w_scale_inv.float().repeat_interleave(_FP8_BLOCK_SIZE, dim=1).repeat_interleave(_FP8_BLOCK_SIZE, dim=2)
        w_bf16 = (w_fp8.float() * exp_s[:, :out_dim, :in_dim]).to(x.dtype).transpose(1, 2)
    return torch._grouped_mm(x, w_bf16, offs=layout.offs)


def quantize_master_to_fp8_3d(
    master: torch.Tensor,
    out_fp8: torch.Tensor,
    out_scale_inv: torch.Tensor,
) -> None:
    """Quantize ``[E, K, N]`` master weights in-place into ``[E, N, K]`` FP8 + ``[E, ceil(N/128), ceil(K/128)]`` FP32 scale_inv."""
    if not master.is_contiguous():
        master = master.contiguous()
    e, k, n = master.shape
    if (
        _HAVE_TRITON
        and _HAVE_TRITON_LANG
        and master.is_cuda
        and out_fp8.is_cuda
        and out_scale_inv.is_cuda
        and out_fp8.is_contiguous()
        and out_scale_inv.is_contiguous()
    ):
        grid = (e, triton.cdiv(n, _FP8_BLOCK_SIZE), triton.cdiv(k, _FP8_BLOCK_SIZE))
        _quantize_kn_to_nk_fp8_kernel[grid](
            master,
            out_fp8,
            out_scale_inv,
            k,
            n,
            master.stride(0),
            master.stride(1),
            out_fp8.stride(0),
            out_fp8.stride(1),
            out_scale_inv.stride(0),
            out_scale_inv.stride(1),
            SUB=64,
            num_warps=4,
        )
        return

    # CPU / non-contiguous fallback
    w_t = master.transpose(1, 2).float()
    pad_n = (_FP8_BLOCK_SIZE - n % _FP8_BLOCK_SIZE) % _FP8_BLOCK_SIZE
    pad_k = (_FP8_BLOCK_SIZE - k % _FP8_BLOCK_SIZE) % _FP8_BLOCK_SIZE
    if pad_n or pad_k:
        w_t = torch.nn.functional.pad(w_t, (0, pad_k, 0, pad_n))
    nb_n, nb_k = w_t.shape[1] // _FP8_BLOCK_SIZE, w_t.shape[2] // _FP8_BLOCK_SIZE
    blocks = w_t.view(e, nb_n, _FP8_BLOCK_SIZE, nb_k, _FP8_BLOCK_SIZE)
    amax = blocks.abs().amax(dim=(2, 4)).clamp(min=1e-12)
    s = (amax / _FP8_E4M3_MAX).to(torch.float32)
    q = (blocks / s.unsqueeze(2).unsqueeze(4)).clamp(_FP8_E4M3_MIN, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    out_fp8.copy_(q.view(e, w_t.shape[1], w_t.shape[2])[:, :n, :k])
    out_scale_inv.copy_(s)


@torch.no_grad()
def requantize_fp8_experts(model: torch.nn.Module) -> int:
    """Requantize updated BF16/FP32 MoE master weights into resident FP8 + scale_inv tensors.

    Handles both single-rank ``nn.Parameter`` and FSDP2/EP ``DTensor`` (including ``ep_shard``
    sharding on ``dim=1`` when ``dp_size > ep_size``). Returns the number of expert projection
    tensors refreshed.
    """
    from torch.distributed.tensor import DTensor, Replicate, Shard

    refreshed = 0
    for module in model.modules():
        if not getattr(module, "_fp8_native", False):
            continue
        for master_name, fp8_name, scale_name in (
            ("gate_and_up_projs", "gate_and_up_projs_fp8", "gate_and_up_projs_scale_inv"),
            ("down_projs", "down_projs_fp8", "down_projs_scale_inv"),
        ):
            master = getattr(module, master_name, None)
            fp8_param = getattr(module, fp8_name, None)
            scale_param = getattr(module, scale_name, None)
            if master is None or fp8_param is None or scale_param is None or not master.requires_grad:
                continue
            if isinstance(master, DTensor):
                mesh = master.device_mesh
                has_non_ep_shard = any(
                    pl.is_shard() and mesh.mesh_dim_names[i] != "ep" and mesh.size(i) > 1
                    for i, pl in enumerate(master.placements)
                )
                if has_non_ep_shard:
                    target_placements = [
                        Shard(0) if mesh.mesh_dim_names[i] == "ep" else Replicate()
                        for i in range(mesh.ndim)
                    ]
                    master_local = master.redistribute(mesh, target_placements).to_local()
                else:
                    master_local = master.to_local()
            else:
                master_local = master

            fp8_local = fp8_param.to_local() if isinstance(fp8_param, DTensor) else fp8_param
            scale_local = scale_param.to_local() if isinstance(scale_param, DTensor) else scale_param
            quantize_master_to_fp8_3d(master_local, fp8_local, scale_local)
            refreshed += 1
    return refreshed


def register_fp8_requant_hook(model: torch.nn.Module, optimizer: torch.optim.Optimizer):
    """Attach an optimizer post-step hook that refreshes resident FP8 expert weights when present."""
    has_fp8_masters = any(
        getattr(m, "_fp8_native", False) and getattr(m, "gate_and_up_projs", None) is not None
        for m in model.modules()
    )
    if not has_fp8_masters:
        return None

    def _post_step_hook(_opt, _args, _kwargs):
        requantize_fp8_experts(model)

    return optimizer.register_step_post_hook(_post_step_hook)


def deep_gemm_experts_fwd(
    hidden_states: torch.Tensor,
    gate_and_up_master: torch.Tensor | None,
    gate_and_up_fp8: torch.Tensor,
    gate_and_up_scale_inv: torch.Tensor,
    down_master: torch.Tensor | None,
    down_fp8: torch.Tensor,
    down_scale_inv: torch.Tensor,
    tokens_per_expert: torch.Tensor,
    activation_probs: torch.Tensor,
    activation_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    *,
    gate_up_proj_bias: torch.Tensor | None = None,
    down_proj_bias: torch.Tensor | None = None,
    apply_router_weight_after_down: bool = False,
    permuted_probs: torch.Tensor | None = None,
    apply_bias_fn: Callable[..., torch.Tensor] | None = None,
) -> torch.Tensor:
    """Run two-stage routed MoE expert MLP using Hopper DeepGEMM 128x128 FP8 kernels."""
    layout = build_deep_gemm_pad_layout(tokens_per_expert, hidden_states.device)
    output1 = deep_gemm_grouped_mm(hidden_states, gate_and_up_master, gate_and_up_fp8, gate_and_up_scale_inv, layout)
    if gate_up_proj_bias is not None and apply_bias_fn is not None:
        output1 = apply_bias_fn(output1, gate_up_proj_bias, tokens_per_expert)
    output1 = activation_fn(output1, activation_probs)
    output2 = deep_gemm_grouped_mm(output1, down_master, down_fp8, down_scale_inv, layout)
    if down_proj_bias is not None and apply_bias_fn is not None:
        output2 = apply_bias_fn(
            output2,
            down_proj_bias,
            tokens_per_expert,
            None if apply_router_weight_after_down else permuted_probs,
        )
    return output2
