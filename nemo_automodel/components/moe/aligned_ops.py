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

"""SGLang Option-B1 aligned MoE and dense-FP8 primitives with differentiable VJPs."""

from __future__ import annotations

import contextlib
import os
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.tensor import DTensor

from nemo_automodel.shared.import_utils import UnavailableError, safe_import

if "SGLANG_JIT_DEEPGEMM_PRECOMPILE" not in os.environ:
    # Avoid precompiling 16k+ DeepGEMM shapes on first import inside training processes.
    os.environ["SGLANG_JIT_DEEPGEMM_PRECOMPILE"] = "0"
os.environ.setdefault("SGLANG_DSV4_FP4_DEQUANT", "1")
os.environ.setdefault("SGLANG_DSV4_USE_BF16_KV_QUANT_SOURCE", "1")
os.environ.setdefault("SGLANG_OPT_HOPPER_BLOCK_FP8_BF16", "0")

SGLANG_AVAILABLE, _sglang_bi = safe_import("sglang.srt.batch_invariant_ops")
TRITON_AVAILABLE, triton = safe_import("triton")
if TRITON_AVAILABLE:
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
else:
    tl = None
    libdevice = None


def require_sglang_aligned() -> None:
    """Raise a clear error when ``aligned_mode=True`` is requested without SGLang."""
    if not SGLANG_AVAILABLE:
        raise UnavailableError(
            "BackendConfig.aligned_mode=True requires SGLang (`sglang.srt.batch_invariant_ops`) to be installed."
        )


@contextlib.contextmanager
def sglang_aligned_context(
    ep_group: Optional[dist.ProcessGroup] = None,
    ep_size: int = 1,
    ep_rank: int = 0,
):
    """Enter SGLang deterministic + batch-invariant runtime context without touching globals."""
    require_sglang_aligned()
    from sglang.srt.batch_invariant_ops import set_batch_invariant_mode
    from sglang.srt.runtime_context import get_context, get_exec, get_parallel

    ctx = get_context()
    with contextlib.ExitStack() as stack:
        if getattr(ctx, "_server_args", None) is None:
            stack.enter_context(
                ctx.override_server_args(
                    enable_deterministic_inference=True,
                    trust_remote_code=True,
                )
            )
        elif getattr(ctx, "_config_bags", None) is not None:
            stack.enter_context(get_exec().deterministic.override(enable_deterministic_inference=True))

        parallel = get_parallel()
        if ep_size > 1:
            stack.enter_context(
                parallel.override(
                    tp_group=ep_group,
                    tp_size=ep_size,
                    tp_rank=ep_rank,
                    moe_ep_size=ep_size,
                    moe_ep_rank=ep_rank,
                    moe_dp_size=1,
                    moe_dp_rank=0,
                    moe_tp_size=1,
                    moe_tp_rank=0,
                    attn_dp_size=ep_size,
                    attn_dp_rank=ep_rank,
                    attn_tp_size=1,
                    attn_tp_rank=0,
                    attn_cp_size=1,
                    attn_cp_rank=0,
                )
            )
        elif "tp_group" not in getattr(parallel, "_overrides", {}) and "tp_group" not in getattr(parallel, "_stamp", {}):
            stack.enter_context(
                parallel.override(
                    tp_group=None,
                    tp_size=1,
                    tp_rank=0,
                    moe_ep_size=1,
                    moe_ep_rank=0,
                    moe_dp_size=1,
                    moe_dp_rank=0,
                    moe_tp_size=1,
                    moe_tp_rank=0,
                    attn_dp_size=1,
                    attn_dp_rank=0,
                    attn_tp_size=1,
                    attn_tp_rank=0,
                    attn_cp_size=1,
                    attn_cp_rank=0,
                )
            )
        stack.enter_context(set_batch_invariant_mode(True))
        yield


class _AlignedFP8BlockLinearFn(torch.autograd.Function):
    """Forward: SGLang [32, 32] block-FP8 DeepGEMM linear. Backward: deterministic BF16 STE matmul."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        block_m: int,
        block_k: int,
    ) -> torch.Tensor:
        require_sglang_aligned()
        from sglang.srt.layers.quantization.fp8_utils import (
            deepgemm_w8a8_block_fp8_linear_with_fallback,
            per_block_cast_to_fp8,
        )

        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        ctx.save_for_backward(x, weight)
        ctx.has_bias = bias is not None
        ctx.orig_dtype = x.dtype

        if x_2d.shape[0] == 0:
            out = x.new_empty((*orig_shape[:-1], weight.shape[0]), dtype=torch.bfloat16)
            if bias is not None:
                out = out + bias.to(torch.bfloat16)
            return out

        x_bf16 = x_2d.to(torch.bfloat16).contiguous()
        w_bf16 = weight.to(torch.bfloat16).contiguous()
        w_q, w_s = per_block_cast_to_fp8(w_bf16, (block_m, block_k))
        with sglang_aligned_context():
            out = deepgemm_w8a8_block_fp8_linear_with_fallback(
                x_bf16,
                w_q,
                [block_m, block_k],
                w_s.float(),
                act_scale_ue8m0=True,
            )
        if bias is not None:
            out = out + bias.to(out.dtype)
        return out.reshape(*orig_shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, weight = ctx.saved_tensors
        orig_shape = x.shape
        g_2d = grad_output.reshape(-1, grad_output.shape[-1]).to(torch.bfloat16).contiguous()
        x_2d = x.reshape(-1, orig_shape[-1]).to(torch.bfloat16).contiguous()
        w_bf16 = weight.to(torch.bfloat16).contiguous()

        with sglang_aligned_context():
            grad_x = (
                torch.mm(g_2d, w_bf16).reshape(orig_shape).to(ctx.orig_dtype)
                if ctx.needs_input_grad[0]
                else None
            )
            grad_w = (
                torch.mm(g_2d.t(), x_2d).to(weight.dtype)
                if ctx.needs_input_grad[1]
                else None
            )
        grad_bias = None
        if ctx.has_bias and ctx.needs_input_grad[2]:
            grad_bias = g_2d.float().sum(dim=0).to(weight.dtype)
        return grad_x, grad_w, grad_bias, None, None


def aligned_fp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    block_size: tuple[int, int] = (32, 32),
) -> torch.Tensor:
    """Bit-exact SGLang Option-B1 [32, 32] block-FP8 linear with differentiable STE backward."""
    return _AlignedFP8BlockLinearFn.apply(x, weight, bias, int(block_size[0]), int(block_size[1]))


class _AlignedSiluAndMulClampFn(torch.autograd.Function):
    """Forward: SGLang silu_and_mul_clamp. Backward: exact clamped SwiGLU VJP."""

    @staticmethod
    def forward(
        ctx,
        gate: torch.Tensor,
        up: torch.Tensor,
        swiglu_limit: Optional[float],
    ) -> torch.Tensor:
        require_sglang_aligned()
        from sglang.kernels.ops.activation.silu_and_mul_clamp import silu_and_mul_clamp

        orig_shape = gate.shape
        g_2d = gate.reshape(-1, orig_shape[-1]).to(torch.bfloat16).contiguous()
        u_2d = up.reshape(-1, orig_shape[-1]).to(torch.bfloat16).contiguous()
        ctx.save_for_backward(gate, up)
        ctx.swiglu_limit = swiglu_limit

        if g_2d.shape[0] == 0:
            return gate.new_empty(orig_shape, dtype=torch.bfloat16)

        if swiglu_limit is not None and float(swiglu_limit) > 0.0:
            gate_up = torch.cat([g_2d, u_2d], dim=-1).contiguous()
            out = torch.empty_like(g_2d)
            silu_and_mul_clamp(gate_up, out, float(swiglu_limit))
        else:
            out = (F.silu(g_2d.float()) * u_2d.float()).to(torch.bfloat16)
        return out.reshape(orig_shape)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        gate, up = ctx.saved_tensors
        limit = ctx.swiglu_limit
        g_f = gate.float()
        u_f = up.float()
        if limit is not None and float(limit) > 0.0:
            lim = float(limit)
            g_c = g_f.clamp(max=lim)
            u_c = u_f.clamp(min=-lim, max=lim)
            dg_mask = g_f <= lim
            du_mask = (u_f >= -lim) & (u_f <= lim)
        else:
            g_c = g_f
            u_c = u_f
            dg_mask = None
            du_mask = None

        sig = torch.sigmoid(g_c)
        silu_g = g_c * sig
        dsilu_dg = sig * (1.0 + g_c * (1.0 - sig))
        go = grad_output.float()

        grad_g = go * u_c * dsilu_dg
        grad_u = go * silu_g
        if dg_mask is not None:
            grad_g = grad_g * dg_mask
            grad_u = grad_u * du_mask
        return grad_g.to(gate.dtype), grad_u.to(up.dtype), None


def aligned_silu_and_mul_clamp(
    gate: torch.Tensor,
    up: torch.Tensor,
    swiglu_limit: Optional[float] = None,
) -> torch.Tensor:
    """Bit-exact SGLang clamped SwiGLU activation with differentiable VJP."""
    return _AlignedSiluAndMulClampFn.apply(gate, up, swiglu_limit)


def aligned_mlp_forward(mlp, x: torch.Tensor) -> torch.Tensor:
    """Bit-exact SGLang Option-B1 forward for Automodel ``MLP`` (shared experts / dense MLP)."""
    if mlp.activation == "relu2":
        up = aligned_fp8_linear(x, mlp.up_proj.weight, mlp.up_proj.bias)
        return aligned_fp8_linear(F.relu(up).square(), mlp.down_proj.weight, mlp.down_proj.bias)
    w_gu = torch.cat([mlp.gate_proj.weight, mlp.up_proj.weight], dim=0)
    b_gu = (
        torch.cat([mlp.gate_proj.bias, mlp.up_proj.bias], dim=0)
        if mlp.gate_proj.bias is not None and mlp.up_proj.bias is not None
        else None
    )
    gate, up = aligned_fp8_linear(x, w_gu, b_gu).chunk(2, dim=-1)
    act = aligned_silu_and_mul_clamp(gate, up, getattr(mlp, "swiglu_limit", None))
    return aligned_fp8_linear(act, mlp.down_proj.weight, mlp.down_proj.bias)


class _AlignedGateLinearFn(torch.autograd.Function):
    """Forward: BF16->FP32 deterministic router matmul. Backward: deterministic BF16 matmul."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]) -> torch.Tensor:
        require_sglang_aligned()
        ctx.save_for_backward(x, weight)
        ctx.has_bias = bias is not None
        ctx.orig_dtype = x.dtype

        x_2d = x.reshape(-1, x.shape[-1]).to(torch.bfloat16).contiguous()
        w_bf16 = weight.to(torch.bfloat16).contiguous()
        with sglang_aligned_context():
            logits = torch.mm(x_2d, w_bf16.t(), out_dtype=torch.float32)
        if bias is not None:
            logits = logits + bias.float()
        return logits.reshape(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, weight = ctx.saved_tensors
        g_2d = grad_output.reshape(-1, grad_output.shape[-1]).to(torch.bfloat16).contiguous()
        x_2d = x.reshape(-1, x.shape[-1]).to(torch.bfloat16).contiguous()
        w_bf16 = weight.to(torch.bfloat16).contiguous()
        with sglang_aligned_context():
            grad_x = (
                torch.mm(g_2d, w_bf16).reshape(x.shape).to(ctx.orig_dtype)
                if ctx.needs_input_grad[0]
                else None
            )
            grad_w = (
                torch.mm(g_2d.t(), x_2d).to(weight.dtype)
                if ctx.needs_input_grad[1]
                else None
            )
        grad_bias = None
        if ctx.has_bias and ctx.needs_input_grad[2]:
            grad_bias = grad_output.reshape(-1, grad_output.shape[-1]).float().sum(dim=0).to(weight.dtype)
        return grad_x, grad_w, grad_bias


def aligned_gate_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Bit-exact SGLang router logits: BF16 matmul with FP32 accumulation."""
    return _AlignedGateLinearFn.apply(x, weight, bias)


def sqrtsoftplus_activation(scores: torch.Tensor, log1p: bool) -> torch.Tensor:
    """Activation term of SGLang's router, matching the Triton kernel lane for lane.

    ``log1p=True`` is DeepSeek-V4.1: ``sqrt(log1p(exp(z)))`` for ``z <= 20`` and
    ``sqrt(z)`` above, so small positive scores survive negative logits.
    ``log1p=False`` reproduces the DeepSeek-V4 open-coded ``log1p`` (``exp(-|z|)``
    lane), which flattens to ``sqrt(z)`` at ``z = 0``; ``F.softplus``'s linear
    threshold instead sits at ``z = 20`` and is a different value there.
    """
    z = scores.float()
    if log1p:
        sp = torch.where(z > 20.0, z, torch.log1p(torch.exp(z)))
    else:
        ez = torch.exp(-z.abs())
        u = 1.0 + ez
        exact = u == 1.0
        log1p_z = torch.where(exact, ez, ez * torch.log(u) / torch.where(exact, torch.ones_like(u), u - 1.0))
        sp = torch.maximum(z, torch.zeros_like(z)) + log1p_z
    return torch.sqrt(sp)


def _sqrtsoftplus_vjp(scores: torch.Tensor, log1p: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Activation and its derivative for the backward, evaluated exactly like the kernel.

    The kernel zeroes the ``exp`` / ``log`` lane beyond ``z = 20``; ``log1p``
    keeps the gradient because the branch there is ``z`` itself. Clamping the
    activation away from zero keeps the quotient finite where ``sp == 0``.
    """
    z = scores.float()
    if log1p:
        sp = torch.where(z > 20.0, z, torch.log1p(torch.exp(z)))
        dsp_dz = torch.where(z > 20.0, torch.ones_like(z), torch.sigmoid(z))
    else:
        sp = sqrtsoftplus_activation(z, False)
        # log1p'(ez) * dez/dz = ez / (1 + ez) * (-sign(z) * ez), and the
        # ``max(z, 0)`` term contributes its indicator.
        ez = torch.exp(-z.abs())
        dsp_dz = torch.where(z >= 0, torch.ones_like(z), torch.zeros_like(z)) - torch.sign(z) * ez * ez / (1.0 + ez)
    act = torch.sqrt(sp)
    dact_dz = dsp_dz / (2.0 * act.clamp_min(1e-30))
    return act, dact_dz


if TRITON_AVAILABLE:
    @triton.jit
    def _sqrtsoftplus_triton_replay(s, SQRTSOFTPLUS_LOG1P: tl.constexpr):
        if SQRTSOFTPLUS_LOG1P:
            sp = tl.where(s > 20.0, s, libdevice.log1p(libdevice.exp(s)))
            return libdevice.sqrt(sp)
        else:
            z = tl.exp(-tl.abs(s))
            u = 1.0 + z
            exact = u == 1.0
            log1p_z = tl.where(exact, z, z * tl.log(u) / tl.where(exact, 1.0, u - 1.0))
            sp = tl.maximum(s, 0.0) + log1p_z
            return tl.sqrt(sp)

    @triton.jit
    def _sqrtsoftplus_route_warp_replay(x):
        # Bitwise match sglang::device::activation::sqrt_softplus<true>(x).
        log2e: tl.constexpr = 1.4426950408889634
        loge2: tl.constexpr = 0.6931471805599453
        kHalfL2e: tl.constexpr = 0.5 * log2e
        kHalfL2eLo: tl.constexpr = 0.5 * 1.925963033500011e-08

        nx = tl.maximum(-tl.abs(x), -500.0)
        n_shift = libdevice.fma(nx, kHalfL2e, 12582912.0)
        n = n_shift - 12582912.0
        f = libdevice.fma(nx, kHalfL2eLo, libdevice.fma(nx, kHalfL2e, -n))
        fl2 = f * loge2
        e = 1.0 / 5040.0
        e = libdevice.fma(e, fl2, 1.0 / 720.0)
        e = libdevice.fma(e, fl2, 1.0 / 120.0)
        e = libdevice.fma(e, fl2, 1.0 / 24.0)
        e = libdevice.fma(e, fl2, 1.0 / 6.0)
        e = libdevice.fma(e, fl2, 0.5)
        e = libdevice.fma(e, fl2, 1.0)
        e = libdevice.fma(e, fl2, 1.0)
        w_bits = e.to(tl.int32, bitcast=True) + (n_shift.to(tl.int32, bitcast=True) << 23)
        w = tl.maximum(w_bits.to(tl.float32, bitcast=True), 0.0)
        z = w * w
        d = 2.0 + z
        inv0 = tl.inline_asm_elementwise(
            "rcp.approx.ftz.f32 $0, $1;", "=f,f", [d], dtype=tl.float32, is_pure=True, pack=1
        )
        inv = libdevice.fma(inv0, libdevice.fma(-d, inv0, 1.0), inv0)
        s = z * inv
        s2 = s * s
        poly = 1.0 / 13.0
        poly = libdevice.fma(poly, s2, 1.0 / 11.0)
        poly = libdevice.fma(poly, s2, 1.0 / 9.0)
        poly = libdevice.fma(poly, s2, 1.0 / 7.0)
        poly = libdevice.fma(poly, s2, 1.0 / 5.0)
        poly = libdevice.fma(poly, s2, 1.0 / 3.0)
        two_inv = 2.0 * inv
        r = libdevice.fma(two_inv * s2, poly, two_inv)
        pos = ~(x <= 0.0)
        arg = tl.where(pos, libdevice.fma(z, r, x), r)
        sq = tl.inline_asm_elementwise(
            "sqrt.approx.ftz.f32 $0, $1;", "=f,f", [arg], dtype=tl.float32, is_pure=True, pack=1
        )
        return sq * tl.where(pos, 1.0, w)

    @triton.jit
    def _div_full_f32(a, b):
        return tl.inline_asm_elementwise(
            "div.full.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1
        )

    @triton.jit
    def _load_act_replay(
        scores_ptr,
        indices_ptr,
        m,
        k,
        mask_m,
        stride_sm,
        stride_sn,
        stride_im,
        stride_ik,
        USE_WARP_MATH: tl.constexpr,
        SQRTSOFTPLUS_LOG1P: tl.constexpr,
    ):
        idx = tl.load(indices_ptr + m * stride_im + k * stride_ik, mask=mask_m, other=0).to(tl.int32)
        s = tl.load(scores_ptr + m * stride_sm + idx * stride_sn, mask=mask_m, other=0.0).to(tl.float32)
        if USE_WARP_MATH:
            return _sqrtsoftplus_route_warp_replay(s)
        else:
            return _sqrtsoftplus_triton_replay(s, SQRTSOFTPLUS_LOG1P)

    @triton.jit
    def _replay_sqrtsoftplus_k6_kernel(
        scores_ptr,
        indices_ptr,
        out_w_ptr,
        stride_sm,
        stride_sn,
        stride_im,
        stride_ik,
        stride_wm,
        stride_wk,
        M,
        BLOCK_M: tl.constexpr,
        RENORMALIZE: tl.constexpr,
        USE_WARP_MATH: tl.constexpr,
        LINEAR4_SUM: tl.constexpr,
        SQRTSOFTPLUS_LOG1P: tl.constexpr,
    ):
        m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = m < M

        a0 = _load_act_replay(scores_ptr, indices_ptr, m, 0, mask_m, stride_sm, stride_sn, stride_im, stride_ik, USE_WARP_MATH, SQRTSOFTPLUS_LOG1P)
        a1 = _load_act_replay(scores_ptr, indices_ptr, m, 1, mask_m, stride_sm, stride_sn, stride_im, stride_ik, USE_WARP_MATH, SQRTSOFTPLUS_LOG1P)
        a2 = _load_act_replay(scores_ptr, indices_ptr, m, 2, mask_m, stride_sm, stride_sn, stride_im, stride_ik, USE_WARP_MATH, SQRTSOFTPLUS_LOG1P)
        a3 = _load_act_replay(scores_ptr, indices_ptr, m, 3, mask_m, stride_sm, stride_sn, stride_im, stride_ik, USE_WARP_MATH, SQRTSOFTPLUS_LOG1P)
        a4 = _load_act_replay(scores_ptr, indices_ptr, m, 4, mask_m, stride_sm, stride_sn, stride_im, stride_ik, USE_WARP_MATH, SQRTSOFTPLUS_LOG1P)
        a5 = _load_act_replay(scores_ptr, indices_ptr, m, 5, mask_m, stride_sm, stride_sn, stride_im, stride_ik, USE_WARP_MATH, SQRTSOFTPLUS_LOG1P)

        if RENORMALIZE:
            if LINEAR4_SUM:
                rsum = (((a0 + a1) + a2) + a3) + (a4 + a5)
            else:
                rsum = ((a0 + a1) + (a2 + a3)) + (a4 + a5)
            norm = tl.where(rsum > 0.0, rsum, 1.0)
            if USE_WARP_MATH:
                a0 = _div_full_f32(a0, norm)
                a1 = _div_full_f32(a1, norm)
                a2 = _div_full_f32(a2, norm)
                a3 = _div_full_f32(a3, norm)
                a4 = _div_full_f32(a4, norm)
                a5 = _div_full_f32(a5, norm)
            else:
                a0 = a0 / norm
                a1 = a1 / norm
                a2 = a2 / norm
                a3 = a3 / norm
                a4 = a4 / norm
                a5 = a5 / norm

        tl.store(out_w_ptr + m * stride_wm + 0 * stride_wk, a0, mask=mask_m)
        tl.store(out_w_ptr + m * stride_wm + 1 * stride_wk, a1, mask=mask_m)
        tl.store(out_w_ptr + m * stride_wm + 2 * stride_wk, a2, mask=mask_m)
        tl.store(out_w_ptr + m * stride_wm + 3 * stride_wk, a3, mask=mask_m)
        tl.store(out_w_ptr + m * stride_wm + 4 * stride_wk, a4, mask=mask_m)
        tl.store(out_w_ptr + m * stride_wm + 5 * stride_wk, a5, mask=mask_m)

    @triton.jit
    def _replay_sqrtsoftplus_k8_kernel(
        scores_ptr,
        indices_ptr,
        out_w_ptr,
        stride_sm,
        stride_sn,
        stride_im,
        stride_ik,
        stride_wm,
        stride_wk,
        M,
        BLOCK_M: tl.constexpr,
        RENORMALIZE: tl.constexpr,
        USE_WARP_MATH: tl.constexpr,
        LINEAR4_SUM: tl.constexpr,
        SQRTSOFTPLUS_LOG1P: tl.constexpr,
    ):
        m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = m < M

        a0 = _load_act_replay(scores_ptr, indices_ptr, m, 0, mask_m, stride_sm, stride_sn, stride_im, stride_ik, USE_WARP_MATH, SQRTSOFTPLUS_LOG1P)
        a1 = _load_act_replay(scores_ptr, indices_ptr, m, 1, mask_m, stride_sm, stride_sn, stride_im, stride_ik, USE_WARP_MATH, SQRTSOFTPLUS_LOG1P)
        a2 = _load_act_replay(scores_ptr, indices_ptr, m, 2, mask_m, stride_sm, stride_sn, stride_im, stride_ik, USE_WARP_MATH, SQRTSOFTPLUS_LOG1P)
        a3 = _load_act_replay(scores_ptr, indices_ptr, m, 3, mask_m, stride_sm, stride_sn, stride_im, stride_ik, USE_WARP_MATH, SQRTSOFTPLUS_LOG1P)
        a4 = _load_act_replay(scores_ptr, indices_ptr, m, 4, mask_m, stride_sm, stride_sn, stride_im, stride_ik, USE_WARP_MATH, SQRTSOFTPLUS_LOG1P)
        a5 = _load_act_replay(scores_ptr, indices_ptr, m, 5, mask_m, stride_sm, stride_sn, stride_im, stride_ik, USE_WARP_MATH, SQRTSOFTPLUS_LOG1P)
        a6 = _load_act_replay(scores_ptr, indices_ptr, m, 6, mask_m, stride_sm, stride_sn, stride_im, stride_ik, USE_WARP_MATH, SQRTSOFTPLUS_LOG1P)
        a7 = _load_act_replay(scores_ptr, indices_ptr, m, 7, mask_m, stride_sm, stride_sn, stride_im, stride_ik, USE_WARP_MATH, SQRTSOFTPLUS_LOG1P)

        if RENORMALIZE:
            if LINEAR4_SUM:
                rsum = (((a0 + a1) + a2) + a3) + (((a4 + a5) + a6) + a7)
            else:
                rsum = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7))
            norm = tl.where(rsum > 0.0, rsum, 1.0)
            if USE_WARP_MATH:
                a0 = _div_full_f32(a0, norm)
                a1 = _div_full_f32(a1, norm)
                a2 = _div_full_f32(a2, norm)
                a3 = _div_full_f32(a3, norm)
                a4 = _div_full_f32(a4, norm)
                a5 = _div_full_f32(a5, norm)
                a6 = _div_full_f32(a6, norm)
                a7 = _div_full_f32(a7, norm)
            else:
                a0 = a0 / norm
                a1 = a1 / norm
                a2 = a2 / norm
                a3 = a3 / norm
                a4 = a4 / norm
                a5 = a5 / norm
                a6 = a6 / norm
                a7 = a7 / norm

        tl.store(out_w_ptr + m * stride_wm + 0 * stride_wk, a0, mask=mask_m)
        tl.store(out_w_ptr + m * stride_wm + 1 * stride_wk, a1, mask=mask_m)
        tl.store(out_w_ptr + m * stride_wm + 2 * stride_wk, a2, mask=mask_m)
        tl.store(out_w_ptr + m * stride_wm + 3 * stride_wk, a3, mask=mask_m)
        tl.store(out_w_ptr + m * stride_wm + 4 * stride_wk, a4, mask=mask_m)
        tl.store(out_w_ptr + m * stride_wm + 5 * stride_wk, a5, mask=mask_m)
        tl.store(out_w_ptr + m * stride_wm + 6 * stride_wk, a6, mask=mask_m)
        tl.store(out_w_ptr + m * stride_wm + 7 * stride_wk, a7, mask=mask_m)


def _replay_sqrtsoftplus_weights(
    scores_f: torch.Tensor,
    indices: torch.Tensor,
    topk: int,
    renormalize: bool,
    sqrtsoftplus_log1p: bool,
) -> torch.Tensor:
    """Recompute routing weights for ``indices`` bit-identically to ``moe_fused_gate``."""
    num_tokens, num_experts = scores_f.shape
    if num_tokens == 0:
        return scores_f.new_empty((0, topk), dtype=torch.float32)

    if TRITON_AVAILABLE and scores_f.is_cuda and topk in (6, 8):
        from sglang.kernels.ops.moe import moe_route_warp

        use_warp = moe_route_warp.covered(torch.float32, num_experts, topk, "sqrtsoftplus", 0, 1, 1)
        block_n = 1 << (num_experts - 1).bit_length()
        linear4_sum = (not use_warp) and (block_n >= 32)
        weights = torch.empty((num_tokens, topk), dtype=torch.float32, device=scores_f.device)
        kernel = _replay_sqrtsoftplus_k6_kernel if topk == 6 else _replay_sqrtsoftplus_k8_kernel
        block_m = 32
        kernel[(triton.cdiv(num_tokens, block_m),)](
            scores_f,
            indices,
            weights,
            scores_f.stride(0),
            scores_f.stride(1),
            indices.stride(0),
            indices.stride(1),
            weights.stride(0),
            weights.stride(1),
            num_tokens,
            BLOCK_M=block_m,
            RENORMALIZE=bool(renormalize),
            USE_WARP_MATH=bool(use_warp),
            LINEAR4_SUM=bool(linear4_sum),
            SQRTSOFTPLUS_LOG1P=bool(sqrtsoftplus_log1p),
            enable_fp_fusion=not bool(use_warp),
        )
        return weights

    activated = sqrtsoftplus_activation(scores_f, sqrtsoftplus_log1p)
    weights = activated.gather(1, indices.long())
    if renormalize and topk > 1:
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    return weights


class _AlignedSqrtSoftplusTopkFn(torch.autograd.Function):
    """Forward: SGLang moe_fused_gate sqrtsoftplus top-k. Backward: exact VJP wrt logits."""

    @staticmethod
    def forward(
        ctx,
        scores: torch.Tensor,
        correction_bias: Optional[torch.Tensor],
        topk: int,
        renormalize: bool,
        sqrtsoftplus_log1p: bool,
        replay_indices: Optional[torch.Tensor],
        alt_bias: Optional[torch.Tensor],
        alt_mask: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        require_sglang_aligned()
        from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate

        scores_f = scores.float().contiguous()
        num_tokens, num_experts = scores_f.shape
        bias = (
            correction_bias.to_local() if isinstance(correction_bias, DTensor) else correction_bias
        )
        if bias is None:
            bias = scores_f.new_zeros((num_experts,), dtype=torch.float32)
        else:
            bias = bias.to(device=scores_f.device).contiguous()

        if replay_indices is not None:
            indices = replay_indices.to(device=scores_f.device, dtype=torch.int32).contiguous()
            weights = _replay_sqrtsoftplus_weights(
                scores_f,
                indices,
                topk=topk,
                renormalize=renormalize,
                sqrtsoftplus_log1p=sqrtsoftplus_log1p,
            )
        else:
            if num_tokens == 0:
                weights = scores_f.new_empty((0, topk), dtype=torch.float32)
                indices = scores_f.new_empty((0, topk), dtype=torch.int32)
            else:
                packed_out = torch.empty((num_tokens, topk), dtype=torch.int32, device=scores_f.device)
                if alt_mask is not None:
                    # Modality-aware selection (DeepSeek-V4.1 ``bias_vl``): the kernel
                    # swaps the whole ranking bias per token, it does not rank twice.
                    input_ids = alt_mask.to(device=scores_f.device).reshape(-1).to(torch.int32)
                    bias_alt = (
                        alt_bias.to_local() if isinstance(alt_bias, DTensor) else alt_bias
                    ).to(device=scores_f.device, dtype=bias.dtype).contiguous()
                    weights, indices = moe_fused_gate(
                        scores_f,
                        bias,
                        topk=topk,
                        scoring_func="sqrtsoftplus",
                        renormalize=renormalize,
                        routed_scaling_factor=1.0,
                        apply_routed_scaling_factor_on_output=True,
                        packed_out=packed_out,
                        sqrtsoftplus_log1p=sqrtsoftplus_log1p,
                        bias_alt=bias_alt,
                        input_ids=input_ids,
                        bias_alt_token_id=1,
                    )
                else:
                    weights, indices = moe_fused_gate(
                        scores_f,
                        bias,
                        topk=topk,
                        scoring_func="sqrtsoftplus",
                        renormalize=renormalize,
                        routed_scaling_factor=1.0,
                        apply_routed_scaling_factor_on_output=True,
                        packed_out=packed_out,
                        sqrtsoftplus_log1p=sqrtsoftplus_log1p,
                    )
        ctx.save_for_backward(scores_f, indices.long(), weights)
        ctx.renormalize = renormalize
        ctx.topk = topk
        ctx.sqrtsoftplus_log1p = bool(sqrtsoftplus_log1p)
        ctx.mark_non_differentiable(indices)
        return weights, indices

    @staticmethod
    def backward(ctx, grad_weights: torch.Tensor, grad_indices: Optional[torch.Tensor]):
        scores_f, indices, weights = ctx.saved_tensors
        grad_scores = torch.zeros_like(scores_f)
        if scores_f.shape[0] == 0:
            return grad_scores, None, None, None, None, None, None, None

        sel_scores = scores_f.gather(1, indices)
        act, dact_dz = _sqrtsoftplus_vjp(sel_scores, ctx.sqrtsoftplus_log1p)

        gw = grad_weights.float()
        if ctx.renormalize and ctx.topk > 1:
            sum_act = act.sum(dim=-1, keepdim=True).clamp_min(1e-20)
            # weights = act / sum_act; dL/d(act_j) = (gw_j - sum_k(gw_k * weights_k)) / sum_act
            dot = (gw * weights).sum(dim=-1, keepdim=True)
            grad_act = (gw - dot) / sum_act
        else:
            grad_act = gw

        grad_sel = grad_act * dact_dz
        grad_scores.scatter_(1, indices, grad_sel)
        return grad_scores, None, None, None, None, None, None, None


def aligned_sqrtsoftplus_topk(
    scores: torch.Tensor,
    correction_bias: Optional[torch.Tensor],
    topk: int,
    renormalize: bool = True,
    *,
    router_replay=None,
    aux_loss_coeff: float = 0.0,
    training: bool = False,
    sqrtsoftplus_log1p: bool = True,
    alt_bias: Optional[torch.Tensor] = None,
    alt_mask: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Bit-exact SGLang sqrtsoftplus top-k routing (unscaled by ``route_scale``).

    ``alt_bias`` / ``alt_mask`` select the modality-aware ranking bias per token
    (DeepSeek-V4.1 vision routing); ``alt_mask`` is the flat ``[tokens]``
    boolean/strictly-positive indicator of tokens that rank with ``alt_bias``.
    """
    from nemo_automodel.components.moe.router_replay import RouterReplayMode, replay_selection

    replay_indices = None
    if router_replay is not None and getattr(router_replay, "mode", None) == RouterReplayMode.REPLAY:
        # In R3 replay mode, pull recorded expert IDs and gather differentiable weights on those IDs.
        dummy = torch.empty((scores.shape[0], topk), dtype=torch.int64, device=scores.device)
        replay_indices = replay_selection(router_replay, dummy)

    if (alt_bias is None) != (alt_mask is None):
        raise ValueError("aligned_sqrtsoftplus_topk: alt_bias and alt_mask must be given together")

    weights, indices = _AlignedSqrtSoftplusTopkFn.apply(
        scores,
        correction_bias,
        int(topk),
        bool(renormalize),
        bool(sqrtsoftplus_log1p),
        replay_indices,
        alt_bias,
        alt_mask,
    )
    if router_replay is not None and replay_indices is None:
        indices = replay_selection(router_replay, indices)

    original_scores = None
    if aux_loss_coeff > 0 and training:
        original_scores = sqrtsoftplus_activation(scores, sqrtsoftplus_log1p)
        if renormalize and topk > 1:
            original_scores = original_scores / (original_scores.sum(dim=-1, keepdim=True) + 1e-20)
    return weights, indices.to(torch.int64), original_scores


class _AlignedRoutedExpertsFn(torch.autograd.Function):
    """Forward: SGLang chunked DeepEP LL + [128,128] UE8M0 DeepGEMM.
    Backward: deterministic sorted all_to_all_single + local BF16/FP32 VJP (zero atomics).
    """

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        w_gate_up: torch.Tensor,
        w_down: torch.Tensor,
        ep_group: Optional[dist.ProcessGroup],
        num_experts: int,
        num_local_experts: int,
        intermediate_size: int,
        topk: int,
        swiglu_limit: Optional[float],
        layer_id: int,
    ) -> torch.Tensor:
        require_sglang_aligned()
        from sglang.srt.layers import deep_gemm_wrapper
        from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
        from sglang.srt.layers.moe.moe_runner.deep_gemm import (
            DeepGemmMoeQuantInfo,
            DeepGemmRunnerCore,
            DeepGemmRunnerInput,
        )
        from sglang.srt.layers.quantization.fp8_utils import (
            quant_weight_ue8m0,
            transform_scale_ue8m0,
        )

        x_bf16 = hidden_states.to(torch.bfloat16).contiguous()
        ids_i64 = topk_ids.to(torch.int64).contiguous()
        w_f32 = topk_weights.to(torch.float32).contiguous()

        ctx.save_for_backward(hidden_states, ids_i64, w_f32, w_gate_up, w_down)
        ctx.ep_group = ep_group
        ctx.num_experts = num_experts
        ctx.num_local_experts = num_local_experts
        ctx.intermediate_size = intermediate_size
        ctx.topk = topk
        ctx.swiglu_limit = swiglu_limit
        ctx.orig_dtype = hidden_states.dtype
        ctx.weights_dtype = topk_weights.dtype

        ep_size = dist.get_world_size(ep_group) if ep_group is not None else 1
        ep_rank = dist.get_rank(ep_group) if ep_group is not None else 0
        hidden_size = x_bf16.shape[-1]
        local_tokens = x_bf16.shape[0]

        # Transpose Automodel [E_local, H, 2*I] / [E_local, I, H] -> SGLang [E_local, 2*I, H] / [E_local, H, I]
        w13_bf16 = w_gate_up.to(torch.bfloat16).transpose(1, 2).contiguous()
        w2_bf16 = w_down.to(torch.bfloat16).transpose(1, 2).contiguous()
        w13_q, w13_s = quant_weight_ue8m0(w13_bf16, [128, 128])
        w2_q, w2_s = quant_weight_ue8m0(w2_bf16, [128, 128])
        if deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0:
            w13_s = transform_scale_ue8m0(w13_s, mn=w13_q.shape[-2], block_mn=128)
            w2_s = transform_scale_ue8m0(w2_s, mn=w2_q.shape[-2], block_mn=128)

        qinfo = DeepGemmMoeQuantInfo(
            w13_weight=w13_q,
            w2_weight=w2_q,
            use_fp8=True,
            w13_scale=w13_s,
            w2_scale=w2_s,
            block_shape=[128, 128],
        )
        rcfg = MoeRunnerConfig(
            num_experts=num_experts,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size,
            layer_id=layer_id,
            top_k=topk,
            num_fused_shared_experts=0,
            params_dtype=torch.bfloat16,
            activation="silu",
            # SGLang treats a non-positive limit as "no clamp" (None), and
            # ``MoeRunnerConfig`` forwards ``None`` to the unfused fallback.
            swiglu_limit=float(swiglu_limit) if swiglu_limit is not None and float(swiglu_limit) > 0.0 else None,
            routed_scaling_factor=1.0,
            silu_mul_keep_fp32=False,
        )

        with sglang_aligned_context(ep_group=ep_group, ep_size=ep_size, ep_rank=ep_rank):
            runner = DeepGemmRunnerCore(rcfg)
            if ep_size > 1:
                from sglang.srt.layers.moe.token_dispatcher.deepep import DeepEPBuffer, DeepEPMode

                t_tensor = torch.tensor([local_tokens], dtype=torch.int32, device=x_bf16.device)
                dist.all_reduce(t_tensor, op=dist.ReduceOp.MAX, group=ep_group)
                max_tokens = int(t_tensor.item())
                if max_tokens == 0:
                    return hidden_states.new_zeros((0, hidden_size))

                DeepEPBuffer.set_dispatch_mode_as_low_latency()
                buf_state = DeepEPBuffer._state()
                max_dispatch = getattr(buf_state, "num_max_dispatch_tokens_per_rank", None) or 256
                chunk_size = min(64, int(max_dispatch))
                buf = DeepEPBuffer.get_deepep_buffer(
                    ep_group,
                    hidden_size,
                    2,
                    DeepEPMode.LOW_LATENCY,
                    max_dispatch,
                    num_experts,
                )
                ll_key = (id(buf), int(max_dispatch), int(hidden_size), int(num_experts))
                if getattr(buf, "_automodel_ll_layout_key", None) != ll_key:
                    buf.clean_low_latency_buffer(max_dispatch, hidden_size, num_experts)
                    buf._automodel_ll_layout_key = ll_key
                # Drain FSDP2 / NCCL auxiliary streams before launching persistent DeepEP kernels
                # to prevent GPU SM-occupancy deadlock between concurrent collective streams.
                torch.cuda.synchronize()

                outs = []
                for start in range(0, max_tokens, chunk_size):
                    end = min(start + chunk_size, local_tokens)
                    if start < local_tokens:
                        xc = x_bf16[start:end]
                        ic = ids_i64[start:end]
                        wc = w_f32[start:end]
                    else:
                        xc = x_bf16[:0].contiguous()
                        ic = ids_i64[:0].contiguous()
                        wc = w_f32[:0].contiguous()
                    global_chunk = min(chunk_size, max_tokens - start)
                    expected_m = (global_chunk * ep_size * topk + num_experts) // num_experts
                    (recv_x, recv_s), masked_m, handle, _, _ = buf.low_latency_dispatch(
                        xc,
                        ic,
                        max_dispatch,
                        num_experts,
                        use_fp8=True,
                        async_finish=False,
                        return_recv_hook=False,
                    )
                    rout = runner.run(
                        DeepGemmRunnerInput(
                            hidden_states=recv_x,
                            hidden_states_scale=recv_s,
                            use_masked_gemm=True,
                            masked_m=masked_m,
                            expected_m=expected_m,
                            activation_scale_block_size=128,
                        ),
                        qinfo,
                        {"hidden_states_device": x_bf16.device},
                    ).hidden_states
                    comb, _, _ = buf.low_latency_combine(
                        x=rout,
                        topk_idx=ic,
                        topk_weights=wc,
                        handle=handle,
                        async_finish=False,
                        return_recv_hook=False,
                    )
                    if start < local_tokens:
                        outs.append(comb)
                torch.cuda.synchronize()
                out = torch.cat(outs, dim=0) if outs else x_bf16[:0].contiguous()
            else:
                if local_tokens == 0:
                    return hidden_states.new_zeros((0, hidden_size))
                from sglang.kernels.ops.moe.ep_moe_kernels import ep_gather, ep_scatter
                from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8

                x_fp8, x_scale = sglang_per_token_group_quant_fp8(
                    x_bf16,
                    128,
                    column_major_scales=bool(deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0),
                    scale_tma_aligned=bool(deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0),
                    scale_ue8m0=bool(deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0),
                )
                valid_ids = ids_i64.reshape(-1)
                valid_ids = valid_ids[valid_ids >= 0]
                counts = torch.bincount(valid_ids, minlength=num_experts).to(torch.int32)
                padded_counts = ((counts + 127) // 128) * 128
                all_tokens = int(padded_counts.sum().item())
                if all_tokens == 0:
                    return hidden_states.new_zeros((local_tokens, hidden_size))
                inp = torch.zeros((all_tokens, hidden_size), device=x_bf16.device, dtype=x_fp8.dtype)
                if deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0:
                    inp_s = torch.zeros(
                        (x_scale.shape[1], all_tokens), device=x_bf16.device, dtype=x_scale.dtype
                    ).transpose(0, 1)
                else:
                    inp_s = torch.zeros((all_tokens, hidden_size // 128), device=x_bf16.device, dtype=torch.float32)
                m_ind = torch.zeros(all_tokens, device=x_bf16.device, dtype=torch.int32)
                out_idx = torch.empty_like(ids_i64, dtype=torch.int32)
                exp_start = torch.empty_like(padded_counts)
                ep_scatter(
                    x_fp8,
                    x_scale,
                    ids_i64,
                    padded_counts,
                    padded_counts,
                    exp_start,
                    inp,
                    inp_s,
                    m_ind,
                    out_idx,
                    scale_ue8m0=bool(deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0),
                )
                rout = runner.run(
                    DeepGemmRunnerInput(
                        hidden_states=inp,
                        hidden_states_scale=inp_s,
                        use_masked_gemm=False,
                        m_indices=m_ind,
                        activation_scale_block_size=128,
                    ),
                    qinfo,
                    {
                        "all_tokens": all_tokens,
                        "hidden_states_device": x_bf16.device,
                        "hidden_states_dtype": x_fp8.dtype,
                        "hidden_states_shape": x_fp8.shape,
                    },
                ).hidden_states
                out = torch.empty_like(x_bf16)
                ep_gather(rout, ids_i64, w_f32, out_idx, out)

        return out.to(ctx.orig_dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        hidden_states, ids_i64, w_f32, w_gate_up, w_down = ctx.saved_tensors
        ep_group = ctx.ep_group
        num_experts = ctx.num_experts
        num_local_experts = ctx.num_local_experts
        swiglu_limit = ctx.swiglu_limit

        ep_size = dist.get_world_size(ep_group) if ep_group is not None else 1
        ep_rank = dist.get_rank(ep_group) if ep_group is not None else 0
        device = hidden_states.device
        local_tokens, hidden_size = hidden_states.shape
        topk = ids_i64.shape[1]

        x_bf16 = hidden_states.to(torch.bfloat16).contiguous()
        g_bf16 = grad_output.to(torch.bfloat16).contiguous()
        wgu_bf16 = w_gate_up.to(torch.bfloat16).contiguous()
        wd_bf16 = w_down.to(torch.bfloat16).contiguous()

        grad_w_gate_up = torch.zeros_like(w_gate_up)
        grad_w_down = torch.zeros_like(w_down)

        flat_experts_raw = ids_i64.reshape(-1)
        valid_mask = flat_experts_raw >= 0
        flat_experts = flat_experts_raw.clamp(min=0)
        flat_weights = w_f32.reshape(-1) * valid_mask.to(w_f32.dtype)
        total_assign = flat_experts.numel()
        flat_tokens = torch.arange(local_tokens, device=device, dtype=torch.int64).repeat_interleave(topk)

        owner = flat_experts // num_local_experts
        seq_pos = torch.arange(total_assign, device=device, dtype=torch.int64)
        stride_exp = max(1, total_assign)
        sort_key = owner * (num_experts * stride_exp) + flat_experts * stride_exp + seq_pos
        send_order = torch.argsort(sort_key, stable=True)

        valid_send = valid_mask[send_order]
        send_x = x_bf16[flat_tokens[send_order]]
        send_g = g_bf16[flat_tokens[send_order]] * valid_send.to(g_bf16.dtype).unsqueeze(-1)
        send_w = flat_weights[send_order]
        send_e = (flat_experts[send_order] - owner[send_order] * num_local_experts).to(torch.int64)

        if ep_size > 1:
            send_counts_t = torch.bincount(owner, minlength=ep_size).to(torch.int64)
            recv_counts_t = torch.empty_like(send_counts_t)
            dist.all_to_all_single(recv_counts_t, send_counts_t, group=ep_group)
            send_splits = send_counts_t.cpu().tolist()
            recv_splits = recv_counts_t.cpu().tolist()
            total_recv = sum(recv_splits)

            recv_x = send_x.new_empty((total_recv, hidden_size))
            recv_g = send_g.new_empty((total_recv, hidden_size))
            recv_w = send_w.new_empty((total_recv,))
            recv_e = send_e.new_empty((total_recv,))
            dist.all_to_all_single(recv_x, send_x, output_split_sizes=recv_splits, input_split_sizes=send_splits, group=ep_group)
            dist.all_to_all_single(recv_g, send_g, output_split_sizes=recv_splits, input_split_sizes=send_splits, group=ep_group)
            dist.all_to_all_single(recv_w, send_w, output_split_sizes=recv_splits, input_split_sizes=send_splits, group=ep_group)
            dist.all_to_all_single(recv_e, send_e, output_split_sizes=recv_splits, input_split_sizes=send_splits, group=ep_group)
        else:
            recv_x, recv_g, recv_w, recv_e = send_x, send_g, send_w, send_e
            total_recv = total_assign

        if total_recv > 0:
            # Stable sort by local expert preserves deterministic (src_rank, token_idx, slot) order.
            recv_order = torch.argsort(recv_e, stable=True)
            sx = recv_x[recv_order]
            sg = recv_g[recv_order]
            sw = recv_w[recv_order]
            se = recv_e[recv_order]

            expert_counts = torch.bincount(se, minlength=num_local_experts).cpu().tolist()
            grad_sx = torch.empty_like(sx)
            grad_sw = torch.empty_like(sw)

            with sglang_aligned_context(ep_group=ep_group, ep_size=ep_size, ep_rank=ep_rank):
                offset = 0
                for e_idx, m_e in enumerate(expert_counts):
                    if m_e == 0:
                        continue
                    end = offset + m_e
                    x_e = sx[offset:end]
                    g_e = sg[offset:end]
                    w_e = sw[offset:end]

                    gu_e = torch.mm(x_e, wgu_bf16[e_idx])
                    gate_e, up_e = gu_e.chunk(2, dim=-1)
                    gate_f = gate_e.float()
                    up_f = up_e.float()
                    if swiglu_limit is not None and float(swiglu_limit) > 0.0:
                        lim = float(swiglu_limit)
                        g_c = gate_f.clamp(max=lim)
                        u_c = up_f.clamp(min=-lim, max=lim)
                        dg_mask = gate_f <= lim
                        du_mask = (up_f >= -lim) & (up_f <= lim)
                    else:
                        g_c = gate_f
                        u_c = up_f
                        dg_mask = None
                        du_mask = None

                    sig = torch.sigmoid(g_c)
                    silu_g = g_c * sig
                    act_e = (silu_g * u_c).to(torch.bfloat16)
                    out_e = torch.mm(act_e, wd_bf16[e_idx])

                    grad_sw[offset:end] = (g_e.float() * out_e.float()).sum(dim=-1)
                    d_out_e = (g_e.float() * w_e.unsqueeze(-1)).to(torch.bfloat16)
                    if ctx.needs_input_grad[4]:
                        grad_w_down[e_idx] = torch.mm(act_e.t(), d_out_e).to(w_down.dtype)
                    d_act_e = torch.mm(d_out_e, wd_bf16[e_idx].t()).float()

                    dsilu_dg = sig * (1.0 + g_c * (1.0 - sig))
                    d_gate_e = d_act_e * u_c * dsilu_dg
                    d_up_e = d_act_e * silu_g
                    if dg_mask is not None:
                        d_gate_e = d_gate_e * dg_mask
                        d_up_e = d_up_e * du_mask

                    d_gu_e = torch.cat([d_gate_e, d_up_e], dim=-1).to(torch.bfloat16)
                    if ctx.needs_input_grad[3]:
                        grad_w_gate_up[e_idx] = torch.mm(x_e.t(), d_gu_e).to(w_gate_up.dtype)
                    grad_sx[offset:end] = torch.mm(d_gu_e, wgu_bf16[e_idx].t())
                    offset = end

            inv_recv_order = torch.argsort(recv_order)
            grad_recv_x = grad_sx[inv_recv_order]
            grad_recv_w = grad_sw[inv_recv_order]
        else:
            grad_recv_x = recv_x.new_empty((0, hidden_size))
            grad_recv_w = recv_w.new_empty((0,))

        if ep_size > 1:
            grad_send_x = grad_recv_x.new_empty((total_assign, hidden_size))
            grad_send_w = grad_recv_w.new_empty((total_assign,))
            dist.all_to_all_single(grad_send_x, grad_recv_x, output_split_sizes=send_splits, input_split_sizes=recv_splits, group=ep_group)
            dist.all_to_all_single(grad_send_w, grad_recv_w, output_split_sizes=send_splits, input_split_sizes=recv_splits, group=ep_group)
        else:
            grad_send_x, grad_send_w = grad_recv_x, grad_recv_w

        if total_assign > 0:
            inv_send_order = torch.argsort(send_order)
            grad_assign_x = grad_send_x[inv_send_order].view(local_tokens, topk, hidden_size)
            grad_assign_w = grad_send_w[inv_send_order].view(local_tokens, topk)
            grad_hidden = grad_assign_x.float().sum(dim=1).to(ctx.orig_dtype)
            grad_topk_weights = grad_assign_w.to(ctx.weights_dtype) if ctx.needs_input_grad[2] else None
        else:
            grad_hidden = hidden_states.new_zeros((local_tokens, hidden_size))
            grad_topk_weights = w_f32.new_zeros((local_tokens, topk), dtype=ctx.weights_dtype) if ctx.needs_input_grad[2] else None

        return (
            grad_hidden,
            None,
            grad_topk_weights,
            grad_w_gate_up if ctx.needs_input_grad[3] else None,
            grad_w_down if ctx.needs_input_grad[4] else None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def aligned_routed_experts_forward(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w_gate_up: torch.Tensor,
    w_down: torch.Tensor,
    *,
    ep_group: Optional[dist.ProcessGroup],
    num_experts: int,
    num_local_experts: int,
    intermediate_size: int,
    topk: int,
    swiglu_limit: Optional[float] = None,
    layer_id: int = 0,
) -> torch.Tensor:
    """Bit-exact SGLang Option-B1 routed experts forward + deterministic EP VJP backward."""
    return _AlignedRoutedExpertsFn.apply(
        hidden_states,
        topk_ids,
        topk_weights,
        w_gate_up,
        w_down,
        ep_group,
        int(num_experts),
        int(num_local_experts),
        int(intermediate_size),
        int(topk),
        swiglu_limit,
        int(layer_id),
    )
