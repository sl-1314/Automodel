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

"""Typed SGLang Option-B1 ops imported without loading SGLang's kernels eagerly.

``aligned_ops`` is imported from module scope (gates and models need its pure
PyTorch helpers), so importing SGLang there would also precompile its kernels
in every training process. These wrappers resolve the kernels on first call,
which is when ``aligned_mode`` is actually in use.
"""

from __future__ import annotations

import functools
import math
from typing import Optional

import torch
import torch.nn.functional as F


def aligned_mlp_forward(mlp, x: torch.Tensor) -> torch.Tensor:
    """Bit-exact SGLang Option-B1 forward for an Automodel ``MLP`` (shared experts / dense MLP)."""
    from nemo_automodel.components.moe.aligned_ops import (
        aligned_fp8_linear,
        aligned_silu_and_mul_clamp,
    )

    if mlp.activation == "relu2":
        up = aligned_fp8_linear(x, mlp.up_proj.weight, mlp.up_proj.bias)
        return aligned_fp8_linear(torch.relu(up).square(), mlp.down_proj.weight, mlp.down_proj.bias)
    w_gu = torch.cat([mlp.gate_proj.weight, mlp.up_proj.weight], dim=0)
    b_gu = (
        torch.cat([mlp.gate_proj.bias, mlp.up_proj.bias], dim=0)
        if mlp.gate_proj.bias is not None and mlp.up_proj.bias is not None
        else None
    )
    gate, up = aligned_fp8_linear(x, w_gu, b_gu).chunk(2, dim=-1)
    act = aligned_silu_and_mul_clamp(gate, up, getattr(mlp, "swiglu_limit", None))
    return aligned_fp8_linear(act, mlp.down_proj.weight, mlp.down_proj.bias)


class _AlignedRMSNormFn(torch.autograd.Function):
    """Forward: SGLang ``rms_norm_batch_invariant``. Backward: exact FP32 RMSNorm VJP."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        from sglang.srt.batch_invariant_ops import rms_norm_batch_invariant

        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
        w_c = weight.contiguous()
        ctx.save_for_backward(x_2d, w_c)
        ctx.orig_shape = orig_shape
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype
        ctx.eps = float(eps)
        if x_2d.shape[0] == 0:
            return torch.empty_like(x)
        out = rms_norm_batch_invariant(x_2d, w_c, ctx.eps)
        return out.reshape(orig_shape)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_2d, w_c = ctx.saved_tensors
        if x_2d.shape[0] == 0:
            grad_x = torch.zeros_like(x_2d).reshape(ctx.orig_shape).to(ctx.x_dtype) if ctx.needs_input_grad[0] else None
            grad_w = torch.zeros_like(w_c).to(ctx.w_dtype) if ctx.needs_input_grad[1] else None
            return grad_x, grad_w, None

        x_f = x_2d.float()
        w_f = w_c.float()
        g_f = grad_output.reshape(-1, x_2d.shape[-1]).float()

        inv_rms = torch.rsqrt((x_f * x_f).mean(dim=-1, keepdim=True) + ctx.eps)
        grad_x = None
        if ctx.needs_input_grad[0]:
            gw = g_f * w_f
            dot_mean = (gw * x_f).mean(dim=-1, keepdim=True)
            grad_x = (inv_rms * (gw - x_f * (inv_rms * inv_rms) * dot_mean)).reshape(ctx.orig_shape).to(ctx.x_dtype)
        grad_w = None
        if ctx.needs_input_grad[1]:
            grad_w = (g_f * (x_f * inv_rms)).sum(dim=0).to(ctx.w_dtype)
        return grad_x, grad_w, None


def aligned_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """SGLang's batch-invariant RMSNorm (row-blocked fp32 reduction) with exact VJP."""
    return _AlignedRMSNormFn.apply(x, weight, float(eps))


class _AlignedEngramGateFn(torch.autograd.Function):
    """Forward: SGLang ``fused_engram_gate``. Backward: closed-form VJP of the released gate.

    The kernel evaluates one row per (token, hc copy) with ``enable_fp_fusion=False``:
    ``w = q_weight * k_weight``,
    ``rstd = rsqrt(sum(x*x)/D + eps) * rsqrt(sum(key*key)/D + eps)``,
    ``dot = sum((x * w) * key) * rstd * D**-0.5``,
    ``gate = sigmoid(copysign(sqrt(max(|dot|, clamp)), dot))``,
    ``out = x + gate * value``.
    Image rows (``image_mask == True``) keep ``x`` unchanged and pass no gradient
    through ``kv``, ``q_weight``, or ``k_weight``.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        kv: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        eps: float,
        image_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        from sglang.kernels.ops.embeddings.engram_gate import fused_engram_gate
        from sglang.srt.batch_invariant_ops import set_batch_invariant_mode

        x_c = x.contiguous()
        kv_c = kv.contiguous()
        q_c = q_weight.contiguous()
        k_c = k_weight.contiguous()
        t, hc, d = x_c.shape
        ids = None
        if image_mask is not None:
            ids = torch.full((t,), -1, dtype=torch.int32, device=x_c.device)
            ids.masked_fill_(image_mask.reshape(-1), 0)
        with set_batch_invariant_mode(True):
            out = fused_engram_gate(x_c, kv_c, q_c, k_c, float(eps), 1e-6, ids, 0)
        ctx.save_for_backward(x_c, kv_c, q_c, k_c)
        ctx.eps = float(eps)
        ctx.clamp = 1e-6
        ctx.hc = hc
        ctx.image_mask = None if image_mask is None else image_mask.reshape(-1).bool()
        ctx.q_dtype = q_weight.dtype
        ctx.k_dtype = k_weight.dtype
        return out.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, kv, q_weight, k_weight = ctx.saved_tensors
        t, hc, d = x.shape
        key, value = kv.split([hc * d, d], dim=-1)
        h_dtype, kv_dtype = x.dtype, kv.dtype
        h = x.float()
        k = key.float().unflatten(-1, (hc, d))  # [T, hc, D]
        v = value.float().unsqueeze(1)  # [T, 1, D]
        q = q_weight.float()  # [hc, D]
        kw = k_weight.float()  # [hc, D]
        w = q * kw  # [hc, D]
        go = grad_output.float()  # [T, hc, D]

        if ctx.image_mask is not None:
            keep = (1.0 - ctx.image_mask.to(h.dtype)).view(t, 1, 1)
            go_active = go * keep
        else:
            go_active = go

        mean_x = (h * h).sum(-1) / d  # [T, hc]
        mean_k = (k * k).sum(-1) / d  # [T, hc]
        rstd = torch.rsqrt(mean_x + ctx.eps) * torch.rsqrt(mean_k + ctx.eps)  # [T, hc]
        xw = h * w  # [T, hc, D]
        wk = w * k  # [T, hc, D]
        raw_dot = (xw * k).sum(-1)  # [T, hc]
        scale = rstd * (d**-0.5)  # [T, hc]
        dot = raw_dot * scale  # [T, hc]

        abs_dot = dot.abs()
        sqrt_abs = abs_dot.clamp_min(ctx.clamp).sqrt()
        gate = torch.sigmoid(torch.copysign(sqrt_abs, dot))  # [T, hc]
        dgate_ddot = torch.where(
            abs_dot > ctx.clamp,
            gate * (1.0 - gate) * (0.5 / sqrt_abs),
            torch.zeros_like(dot),
        )
        dL_dgate = (go_active * v).sum(-1)  # [T, hc]
        a = dL_dgate * dgate_ddot * scale  # [T, hc]

        grad_x = go + a.unsqueeze(-1) * (wk - (raw_dot / (d * (mean_x + ctx.eps))).unsqueeze(-1) * h)
        grad_key = a.unsqueeze(-1) * (xw - (raw_dot / (d * (mean_k + ctx.eps))).unsqueeze(-1) * k)
        grad_value = (go_active * gate.unsqueeze(-1)).sum(dim=1)  # [T, D]
        grad_kv = torch.cat([grad_key.flatten(1), grad_value], dim=-1)

        ahk = a.unsqueeze(-1) * h * k  # [T, hc, D]
        ahk_sum = ahk.sum(dim=0)  # [hc, D]
        grad_q = (ahk_sum * kw) if ctx.needs_input_grad[2] else None
        grad_k = (ahk_sum * q) if ctx.needs_input_grad[3] else None
        return (
            grad_x.to(h_dtype),
            grad_kv.to(kv_dtype),
            grad_q.to(ctx.q_dtype) if grad_q is not None else None,
            grad_k.to(ctx.k_dtype) if grad_k is not None else None,
            None,
            None,
        )


def aligned_engram_gate(
    x: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    image_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Bit-exact SGLang Engram gate with a differentiable VJP through ``x``/``kv``/``q``/``k``."""
    return _AlignedEngramGateFn.apply(x, kv, q_weight, k_weight, float(eps), image_mask)


class _AlignedRopeWoAFn(torch.autograd.Function):
    """Forward: SGLang inverse RoPE + BF16 grouped ``wo_a`` einsum.

    SGLang runs ``fused_rope_inplace(..., inverse=True)`` on the head-major
    ``[T, H, D]`` attention output, then ``torch.einsum("tgd,grd->tgr", o, wo_a)``
    in BF16 before feeding the flattened ``[T, G * R]`` activation to ``wo_b``.
    Backward differentiates through the inverse-RoPE + einsum in FP32.
    """

    @staticmethod
    def forward(
        ctx, x: torch.Tensor, angles: torch.Tensor, wo_a: torch.Tensor, groups: int, rope_pairs: int
    ) -> torch.Tensor:
        from sglang.kernels.ops.attention.dsv4.norm_rope import fused_rope_inplace

        orig_shape = x.shape
        tokens = x.reshape(-1, orig_shape[-2], orig_shape[-1]).to(torch.bfloat16).contiguous()
        t = tokens.shape[0]
        ctx.x_shape = orig_shape
        ctx.x_dtype = x.dtype
        ctx.wo_a_dtype = wo_a.dtype
        ctx.groups = groups
        ctx.rope_pairs = rope_pairs
        if t == 0:
            ctx.save_for_backward(tokens.new_empty(0, groups, tokens.shape[-2] * tokens.shape[-1] // groups), wo_a)
            ctx.freqs = None
            return tokens.new_empty(*orig_shape[:2], groups * wo_a.shape[1])

        angles_flat = angles.reshape(t, rope_pairs).float()
        positions = torch.arange(t, device=x.device, dtype=torch.int64)
        freqs = torch.polar(torch.ones_like(angles_flat), angles_flat)
        fused_rope_inplace(
            tokens[..., -2 * rope_pairs :], None, freqs, positions=positions, inverse=True
        )
        rotated = tokens.view(t, groups, -1)
        wo_a_bf16 = wo_a.to(torch.bfloat16)
        out = torch.einsum("tgd,grd->tgr", rotated, wo_a_bf16)
        ctx.save_for_backward(rotated, wo_a)
        ctx.freqs = freqs
        return out.reshape(orig_shape[0], orig_shape[1], -1)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        rotated, wo_a = ctx.saved_tensors
        t = rotated.shape[0]
        if t == 0:
            return (
                grad_output.new_empty(ctx.x_shape, dtype=ctx.x_dtype) if ctx.needs_input_grad[0] else None,
                None,
                torch.zeros_like(wo_a) if ctx.needs_input_grad[2] else None,
                None,
                None,
            )

        go = grad_output.reshape(t, ctx.groups, -1).float()
        grad_wo_a = (
            torch.einsum("tgd,tgr->grd", rotated.float(), go).to(ctx.wo_a_dtype)
            if ctx.needs_input_grad[2]
            else None
        )
        grad_x = None
        if ctx.needs_input_grad[0]:
            grad_rotated = torch.einsum("tgr,grd->tgd", go, wo_a.float())
            tokens = grad_rotated.reshape(t, ctx.x_shape[-2], ctx.x_shape[-1])
            rotary_dim = 2 * ctx.rope_pairs
            pairs = torch.view_as_complex(tokens[..., -rotary_dim:].unflatten(-1, (-1, 2)).contiguous())
            unrotated_tail = torch.view_as_real(pairs * ctx.freqs.unsqueeze(1)).flatten(-2)
            out_tokens = tokens.clone()
            out_tokens[..., -rotary_dim:] = unrotated_tail
            grad_x = out_tokens.reshape(ctx.x_shape).to(ctx.x_dtype)
        return grad_x, None, grad_wo_a, None, None


def aligned_output_projection(
    x: torch.Tensor, angles: torch.Tensor, wo_a: torch.Tensor, wo_b: torch.Tensor, groups: int
) -> torch.Tensor:
    """SGLang's attention output projection for ``[batch, sequence, heads, head_dim]`` inputs."""
    from nemo_automodel.components.moe.aligned_ops import aligned_fp8_linear

    wo_a_out = _AlignedRopeWoAFn.apply(x, angles, wo_a, groups, angles.shape[-1])
    return aligned_fp8_linear(wo_a_out, wo_b)


def aligned_engram_kv(wkv, embeddings: torch.Tensor) -> torch.Tensor:
    """SGLang's Engram ``wkv`` under Option-B1: the released FP8 weights on a BF16 activation."""
    from nemo_automodel.components.moe.aligned_ops import aligned_fp8_linear

    return aligned_fp8_linear(embeddings, wkv.weight)


class _AlignedHcHeadFn(torch.autograd.Function):
    """Forward: SGLang ``fused_hc_head``. Backward: exact FP32 VJP."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        fn: torch.Tensor,
        scale: torch.Tensor,
        base: torch.Tensor,
        norm_eps: float,
        eps: float,
    ) -> torch.Tensor:
        from sglang.kernels.ops.layernorm.mhc_head import fused_hc_head

        orig_shape = hidden_states.shape
        b, s, hc, h = orig_shape
        x_3d = hidden_states.reshape(b * s, hc, h).to(torch.bfloat16).contiguous()
        fn_c = fn.float().contiguous()
        scale_c = scale.float().contiguous()
        base_c = base.float().contiguous()
        ctx.save_for_backward(x_3d, fn_c, scale_c, base_c)
        ctx.orig_shape = orig_shape
        ctx.orig_dtype = hidden_states.dtype
        ctx.fn_dtype = fn.dtype
        ctx.scale_dtype = scale.dtype
        ctx.base_dtype = base.dtype
        ctx.norm_eps = float(norm_eps)
        ctx.eps = float(eps)
        out = fused_hc_head(
            x_3d,
            fn_c,
            scale_c,
            base_c,
            norm_eps=ctx.norm_eps,
            hc_eps=ctx.eps,
        )
        return out.view(b, s, h).to(hidden_states.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_3d, fn_c, scale_c, base_c = ctx.saved_tensors
        b, s, hc, h = ctx.orig_shape
        t = b * s
        go = grad_output.reshape(t, h).float()
        x_f = x_3d.float()
        x_flat = x_f.reshape(t, hc * h)
        k_total = hc * h
        inv_rms = torch.rsqrt(x_flat.square().mean(-1, keepdim=True) + ctx.norm_eps)  # [T, 1]
        raw_mix = F.linear(x_flat, fn_c)  # [T, hc]
        sig = torch.sigmoid(raw_mix * inv_rms * scale_c + base_c)  # [T, hc]
        pre = sig + ctx.eps  # [T, hc]

        dL_dpre = (x_f * go.unsqueeze(1)).sum(-1)  # [T, hc]
        dL_dlogits = dL_dpre * sig * (1.0 - sig)  # [T, hc]

        grad_scale = (
            (dL_dlogits * raw_mix * inv_rms).sum().reshape_as(scale_c).to(ctx.scale_dtype)
            if ctx.needs_input_grad[2]
            else None
        )
        grad_base = (
            dL_dlogits.sum(dim=0).to(ctx.base_dtype)
            if ctx.needs_input_grad[3]
            else None
        )
        dL_dmix = dL_dlogits * scale_c  # [T, hc]
        grad_fn = (
            ((dL_dmix * inv_rms).t() @ x_flat).to(ctx.fn_dtype)
            if ctx.needs_input_grad[1]
            else None
        )
        grad_x = None
        if ctx.needs_input_grad[0]:
            dL_dx_flat = (dL_dmix * inv_rms) @ fn_c  # [T, K]
            dL_dinv_rms = (dL_dmix * raw_mix).sum(-1, keepdim=True)  # [T, 1]
            dL_dx_flat = dL_dx_flat - (dL_dinv_rms * (inv_rms**3) / k_total) * x_flat
            grad_x_3d = pre.unsqueeze(-1) * go.unsqueeze(1) + dL_dx_flat.view(t, hc, h)
            grad_x = grad_x_3d.view(ctx.orig_shape).to(ctx.orig_dtype)
        return grad_x, grad_fn, grad_scale, grad_base, None, None


def aligned_hc_head(
    hidden_states: torch.Tensor, fn: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, norm_eps: float, eps: float
) -> torch.Tensor:
    """SGLang's head-level mHC: ``pre = sigmoid(mix * scale + base) + eps``, ``y = sum_m pre[m] * R[m]``."""
    return _AlignedHcHeadFn.apply(hidden_states, fn, scale, base, float(norm_eps), float(eps))


# ----------------------------------------------------------------------------------------------- mHC
class _AlignedHcMixStatsFn(torch.autograd.Function):
    """Forward: SGLang ``hc_mix_stats``. Backward: exact FP32 VJP."""

    @staticmethod
    def forward(ctx, hidden_states: torch.Tensor, fn: torch.Tensor, norm_eps: float) -> torch.Tensor:
        from sglang.kernels.ops.layernorm.mhc import hc_mix_stats
        from sglang.srt.batch_invariant_ops import set_batch_invariant_mode

        b, s = hidden_states.shape[:2]
        x_2d = hidden_states.reshape(b * s, -1).contiguous()
        fn_c = fn.float().contiguous()
        with set_batch_invariant_mode(True):
            mixes = hc_mix_stats(x_2d, fn_c, float(norm_eps))
        ctx.save_for_backward(x_2d, fn_c)
        ctx.orig_shape = hidden_states.shape
        ctx.orig_dtype = hidden_states.dtype
        ctx.fn_dtype = fn.dtype
        ctx.norm_eps = float(norm_eps)
        return mixes.reshape(b, s, -1)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_2d, fn_c = ctx.saved_tensors
        b, s = ctx.orig_shape[:2]
        t, k = x_2d.shape
        if t == 0:
            return (
                grad_output.new_empty(ctx.orig_shape, dtype=ctx.orig_dtype) if ctx.needs_input_grad[0] else None,
                torch.zeros_like(fn_c, dtype=ctx.fn_dtype) if ctx.needs_input_grad[1] else None,
                None,
            )
        u = x_2d.float()
        go = grad_output.reshape(t, -1).float()
        inv_rms = torch.rsqrt((u * u).mean(-1, keepdim=True) + ctx.norm_eps)
        grad_fn = (
            ((go * inv_rms).t() @ u).to(ctx.fn_dtype)
            if ctx.needs_input_grad[1]
            else None
        )
        grad_x = None
        if ctx.needs_input_grad[0]:
            y = F.linear(u, fn_c)
            dL_du = (go * inv_rms) @ fn_c
            dL_dinv_rms = (go * y).sum(-1, keepdim=True)
            grad_u = dL_du - (dL_dinv_rms * (inv_rms**3) / k) * u
            grad_x = grad_u.reshape(ctx.orig_shape).to(ctx.orig_dtype)
        return grad_x, grad_fn, None


def aligned_hc_mix_stats(hidden_states: torch.Tensor, fn: torch.Tensor, norm_eps: float) -> torch.Tensor:
    """SGLang ``hc_mix_stats``: ``F.linear(x.flatten(1), fn) * rsqrt(mean(x^2) + eps)``, batch-invariant."""
    return _AlignedHcMixStatsFn.apply(hidden_states, fn, float(norm_eps))


def _hc_split_sinkhorn_ref(
    mixes: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    streams: int,
    iterations: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact PyTorch mirror of ``hc_split_sinkhorn_kernel_`` for Sinkhorn VJP."""
    m = mixes.float()
    sc = scale.float()
    bs = base.float()
    pre = torch.sigmoid(m[..., :streams] * sc[0] + bs[:streams]) + eps
    post = 2.0 * torch.sigmoid(m[..., streams : 2 * streams] * sc[1] + bs[streams : 2 * streams])
    comb = (m[..., 2 * streams :] * sc[2] + bs[2 * streams :]).unflatten(-1, (streams, streams))
    row_max = comb.amax(dim=-1, keepdim=True)
    comb = torch.exp(comb - row_max)
    comb = comb / comb.sum(dim=-1, keepdim=True) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(iterations - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


class _AlignedHcSplitSinkhornFn(torch.autograd.Function):
    """Forward: SGLang ``hc_split_sinkhorn``. Backward: exact VJP through Sinkhorn recurrence."""

    @staticmethod
    def forward(
        ctx,
        mixes: torch.Tensor,
        scale: torch.Tensor,
        base: torch.Tensor,
        streams: int,
        iterations: int,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from sglang.kernels.ops.layernorm.mhc import hc_split_sinkhorn

        b, s, _ = mixes.shape
        mixes_c = mixes.float().contiguous()
        scale_c = scale.float().contiguous()
        base_c = base.float().contiguous()
        pre, post, comb = hc_split_sinkhorn(mixes_c, scale_c, base_c, streams, iterations, eps)
        ctx.save_for_backward(mixes_c, scale_c, base_c)
        ctx.streams = int(streams)
        ctx.iterations = int(iterations)
        ctx.eps = float(eps)
        ctx.mixes_dtype = mixes.dtype
        ctx.scale_dtype = scale.dtype
        ctx.base_dtype = base.dtype
        return pre, post, comb

    @staticmethod
    def backward(ctx, g_pre: torch.Tensor, g_post: torch.Tensor, g_comb: torch.Tensor):
        mixes_c, scale_c, base_c = ctx.saved_tensors
        if mixes_c.shape[0] * mixes_c.shape[1] == 0:
            return (
                torch.zeros_like(mixes_c, dtype=ctx.mixes_dtype) if ctx.needs_input_grad[0] else None,
                torch.zeros_like(scale_c, dtype=ctx.scale_dtype) if ctx.needs_input_grad[1] else None,
                torch.zeros_like(base_c, dtype=ctx.base_dtype) if ctx.needs_input_grad[2] else None,
                None,
                None,
                None,
            )
        with torch.enable_grad():
            m = mixes_c.detach().requires_grad_(ctx.needs_input_grad[0])
            sc = scale_c.detach().requires_grad_(ctx.needs_input_grad[1])
            bs = base_c.detach().requires_grad_(ctx.needs_input_grad[2])
            pre, post, comb = _hc_split_sinkhorn_ref(m, sc, bs, ctx.streams, ctx.iterations, ctx.eps)
            targets = []
            if ctx.needs_input_grad[0]:
                targets.append(m)
            if ctx.needs_input_grad[1]:
                targets.append(sc)
            if ctx.needs_input_grad[2]:
                targets.append(bs)
            if not targets:
                return None, None, None, None, None, None
            grads = torch.autograd.grad(
                (pre, post, comb),
                targets,
                grad_outputs=(g_pre.float(), g_post.float(), g_comb.float()),
            )
        it = iter(grads)
        grad_m = next(it).to(ctx.mixes_dtype) if ctx.needs_input_grad[0] else None
        grad_sc = next(it).to(ctx.scale_dtype) if ctx.needs_input_grad[1] else None
        grad_bs = next(it).to(ctx.base_dtype) if ctx.needs_input_grad[2] else None
        return grad_m, grad_sc, grad_bs, None, None, None


def aligned_hc_split_sinkhorn(
    mixes: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, streams: int, iterations: int, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """SGLang ``hc_split_sinkhorn`` with differentiable VJP."""
    return _AlignedHcSplitSinkhornFn.apply(mixes, scale, base, int(streams), int(iterations), float(eps))


class _AlignedHcCombineFn(torch.autograd.Function):
    """Forward: SGLang ``mhc_combine``. Backward: exact FP32 VJP."""

    @staticmethod
    def forward(ctx, hidden_states: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
        from sglang.kernels.ops.layernorm.mhc import mhc_combine

        b, s, streams, h = hidden_states.shape
        x_flat = hidden_states.reshape(b * s, streams * h).contiguous()
        pre_2d = pre.reshape(b * s, streams).float().contiguous()
        ctx.save_for_backward(hidden_states, pre_2d)
        ctx.orig_shape = hidden_states.shape
        ctx.pre_shape = pre.shape
        ctx.pre_dtype = pre.dtype
        if b * s == 0:
            return hidden_states.new_empty(b, s, h)
        out = mhc_combine(x_flat, pre_2d, streams, hidden_states.dtype)
        return out.reshape(b, s, h)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        hidden_states, pre_2d = ctx.saved_tensors
        b, s, streams, h = ctx.orig_shape
        if b * s == 0:
            return (
                torch.zeros_like(hidden_states) if ctx.needs_input_grad[0] else None,
                grad_output.new_empty(ctx.pre_shape, dtype=ctx.pre_dtype) if ctx.needs_input_grad[1] else None,
            )
        go = grad_output.reshape(b * s, h).float()
        pre = pre_2d.float()
        grad_hidden = (
            (pre.unsqueeze(-1) * go.unsqueeze(-2)).reshape(ctx.orig_shape).to(hidden_states.dtype)
            if ctx.needs_input_grad[0]
            else None
        )
        grad_pre = (
            (go.unsqueeze(-2) * hidden_states.reshape(b * s, streams, h).float()).sum(-1).reshape(ctx.pre_shape).to(ctx.pre_dtype)
            if ctx.needs_input_grad[1]
            else None
        )
        return grad_hidden, grad_pre


def aligned_hc_combine(hidden_states: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
    """SGLang ``mhc_combine``: ``y[t, h] = sum_m pre[t, m] * R[t, m, h]`` with an FP32 accumulator."""
    return _AlignedHcCombineFn.apply(hidden_states, pre)


class _AlignedHcPostFn(torch.autograd.Function):
    """Forward: SGLang ``mhc_post``. Backward: exact FP32 VJP."""

    @staticmethod
    def forward(
        ctx, output: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor
    ) -> torch.Tensor:
        from sglang.kernels.ops.layernorm.mhc import mhc_post

        b, s, streams, h = residual.shape
        t = b * s
        out_2d = output.reshape(t, h).to(residual.dtype).contiguous()
        res_3d = residual.reshape(t, streams, h).contiguous()
        post_2d = post.reshape(t, streams).float().contiguous()
        comb_3d = comb.reshape(t, streams, streams).float().contiguous()
        ctx.save_for_backward(out_2d, res_3d, post_2d, comb_3d)
        ctx.out_shape = output.shape
        ctx.out_dtype = output.dtype
        ctx.res_shape = residual.shape
        ctx.res_dtype = residual.dtype
        ctx.post_shape = post.shape
        ctx.post_dtype = post.dtype
        ctx.comb_shape = comb.shape
        ctx.comb_dtype = comb.dtype
        if t == 0:
            return residual.new_empty(ctx.res_shape)
        res_next = mhc_post(out_2d, res_3d, post_2d, comb_3d)
        return res_next.reshape(ctx.res_shape)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        out_2d, res_3d, post_2d, comb_3d = ctx.saved_tensors
        b, s, streams, h = ctx.res_shape
        t = b * s
        if t == 0:
            return (
                grad_output.new_empty(ctx.out_shape, dtype=ctx.out_dtype) if ctx.needs_input_grad[0] else None,
                grad_output.new_empty(ctx.res_shape, dtype=ctx.res_dtype) if ctx.needs_input_grad[1] else None,
                grad_output.new_empty(ctx.post_shape, dtype=ctx.post_dtype) if ctx.needs_input_grad[2] else None,
                grad_output.new_empty(ctx.comb_shape, dtype=ctx.comb_dtype) if ctx.needs_input_grad[3] else None,
            )
        go = grad_output.reshape(t, streams, h).float()
        grad_out = (
            torch.einsum("toh,to->th", go, post_2d).reshape(ctx.out_shape).to(ctx.out_dtype)
            if ctx.needs_input_grad[0]
            else None
        )
        grad_res = (
            torch.einsum("tio,toh->tih", comb_3d, go).reshape(ctx.res_shape).to(ctx.res_dtype)
            if ctx.needs_input_grad[1]
            else None
        )
        grad_post = (
            torch.einsum("toh,th->to", go, out_2d.float()).reshape(ctx.post_shape).to(ctx.post_dtype)
            if ctx.needs_input_grad[2]
            else None
        )
        grad_comb = (
            torch.einsum("tih,toh->tio", res_3d.float(), go).reshape(ctx.comb_shape).to(ctx.comb_dtype)
            if ctx.needs_input_grad[3]
            else None
        )
        return grad_out, grad_res, grad_post, grad_comb


def aligned_hc_post(
    output: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor
) -> torch.Tensor:
    """SGLang ``mhc_post``: ``R'[o] = post[o] * y + sum_i comb[i][o] * R[i]``, orientation as released."""
    return _AlignedHcPostFn.apply(output, residual, post, comb)


# ----------------------------------------------------------------------------------------------- Sparse Attention (FlashMLA + KVLayout.V4)
def encode_kv_v4_tokens(kv_rot: torch.Tensor) -> torch.Tensor:
    """Encode post-RoPE ``[B, T, 512]`` BF16 KV into SGLang ``KVLayout.V4`` per-token bytes ``[B, T, 584]`` uint8.

    Layout per token:
      - bytes ``0..447``: 448 FP8 E4M3 values (7 blocks of 64, scaled by power-of-2 ceiling of ``amax / 448``)
      - bytes ``448..575``: 64 BF16 RoPE values (128 bytes)
      - bytes ``576..582``: 7 ``ue8m0`` scale exponent bytes
      - byte ``583``: zero padding byte
    """
    from nemo_automodel.components.models.deepseek_v41.quantization import _power_of_two_ceiling

    b, t, d = kv_rot.shape
    if d != 512:
        raise ValueError(f"KVLayout.V4 requires head_dim=512, got {d}")
    tokens = torch.zeros((b, t, 584), dtype=torch.uint8, device=kv_rot.device)
    if t == 0 or b == 0:
        return tokens
    nope = kv_rot[..., :448].float().unflatten(-1, (7, 64))
    rope = kv_rot[..., 448:].to(torch.bfloat16).contiguous()
    maximum = nope.abs().amax(dim=-1, keepdim=True)
    scale = _power_of_two_ceiling(maximum.clamp_min(1e-4) * (1.0 / 448.0))
    fp8_nope = (nope / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).flatten(-2)
    ue8m0 = ((scale.squeeze(-1).view(torch.int32) >> 23) & 0xFF).to(torch.uint8)
    tokens[:, :, :448] = fp8_nope.view(torch.uint8)
    tokens[:, :, 448:576] = rope.view(torch.uint8).reshape(b, t, 128)
    tokens[:, :, 576:583] = ue8m0
    return tokens


def pack_kv_v4_pages(tokens_u8: torch.Tensor, page_size: int = 128) -> tuple[torch.Tensor, int]:
    """Pack ``[B, T, 584]`` uint8 token payloads into FlashMLA ``KVLayout.V4`` paged cache.

    Each page has ``bytes_per_page_padded = ceil_div(page_size * 584, 576) * 576`` bytes:
    ``[page_size * 576 data bytes][page_size * 8 scale bytes]``, returned as
    ``[num_pages, page_size, 1, 584]`` ``float8_e4m3fn`` together with ``pages_per_seq``.
    """
    b, t, c = tokens_u8.shape
    if c != 584:
        raise ValueError(f"Expected 584 bytes per KVLayout.V4 token, got {c}")
    pages_per_seq = max((t + page_size - 1) // page_size, 1)
    pad_t = pages_per_seq * page_size
    if t < pad_t:
        tokens_u8 = F.pad(tokens_u8, (0, 0, 0, pad_t - t), value=0)
    num_pages = b * pages_per_seq
    paged = tokens_u8.reshape(num_pages, page_size, 584)
    bytes_per_page_padded = ((page_size * 584 + 575) // 576) * 576
    buf = torch.zeros((num_pages, bytes_per_page_padded), dtype=torch.uint8, device=tokens_u8.device)
    buf[:, : page_size * 576] = paged[..., :576].reshape(num_pages, page_size * 576)
    buf[:, page_size * 576 : page_size * 584] = paged[..., 576:584].reshape(num_pages, page_size * 8)
    k_cache = buf[:, : page_size * 584].view(num_pages, page_size, 1, 584).view(torch.float8_e4m3fn)
    return k_cache, pages_per_seq


@functools.lru_cache(maxsize=None)
def _unsplit_flashmla_sched_template(
    b: int, num_sm_parts: int, device_index: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Static ``(b, num_sm_parts)`` unsplit FlashMLA SM90 schedule skeleton on GPU."""
    device = torch.device("cuda", device_index)
    active = min(b, num_sm_parts)
    rows = []
    last_req_indices = []
    if active > 0:
        base, rem = divmod(b, active)
        cur = 0
        for p in range(num_sm_parts):
            if p < active:
                cnt = base + (1 if p < rem else 0)
                last_r = cur + cnt - 1
                rows.append([cur, last_r, 0, 0, 0, 0, 0, 0])
                last_req_indices.append(last_r)
                cur += cnt
            else:
                rows.append([b, b - 1, 0, 0, 0, 0, 0, 0])
                last_req_indices.append(b - 1)
    else:
        rows = [[b, b - 1, 0, 1, 0, 0, 0, 0] for _ in range(num_sm_parts)]
        last_req_indices = []

    base_meta = torch.tensor(rows, dtype=torch.int32, device=device)
    last_req_idx_t = torch.tensor(last_req_indices, dtype=torch.long, device=device)
    num_splits = torch.arange(b + 1, dtype=torch.int32, device=device)
    return base_meta, last_req_idx_t, num_splits


def _build_unsplit_flashmla_sched_meta(
    q_4d: torch.Tensor,
    indices_3d: torch.Tensor,
    topk_length: Optional[torch.Tensor],
    extra_indices_3d: Optional[torch.Tensor],
    extra_topk_length: Optional[torch.Tensor],
):
    """Build unsplit SM90 ``FlashMLASchedMeta`` matching SGLang ``BI=1``."""
    import flash_mla
    from flash_mla.flash_mla_interface import FlashMLASchedMeta

    b, s_q, h_q = q_4d.shape[0], q_4d.shape[1], q_4d.shape[2]
    sched_meta = FlashMLASchedMeta()
    if not q_4d.is_cuda or torch.cuda.get_device_capability(q_4d.device)[0] != 9:
        return sched_meta

    if hasattr(flash_mla, "sparse_decode_num_sm_parts"):
        num_sm_parts = flash_mla.sparse_decode_num_sm_parts(b, s_q, h_q)
    else:
        num_sms = torch.cuda.get_device_properties(q_4d.device).multi_processor_count
        num_sm_parts = max(num_sms // s_q, 1)

    if topk_length is not None:
        swa_blocks_per_req = (topk_length.clamp(min=1) + 63) // 64
    else:
        swa_blocks_per_req = torch.full(
            (b,), max((indices_3d.shape[-1] + 63) // 64, 1), dtype=torch.int32, device=q_4d.device
        )

    if extra_indices_3d is not None:
        if extra_topk_length is not None:
            ex_blocks_per_req = (extra_topk_length + 63) // 64
        else:
            ex_blocks_per_req = torch.full(
                (b,), (extra_indices_3d.shape[-1] + 63) // 64, dtype=torch.int32, device=q_4d.device
            )
        total_blocks_per_req = (swa_blocks_per_req + ex_blocks_per_req).to(torch.int32)
    else:
        total_blocks_per_req = swa_blocks_per_req.to(torch.int32)

    base_meta, last_req_idx_t, num_splits = _unsplit_flashmla_sched_template(b, num_sm_parts, q_4d.device.index)
    meta = base_meta.clone()
    if last_req_idx_t.numel() > 0:
        meta[:, 3] = total_blocks_per_req.index_select(0, last_req_idx_t)

    sched_meta.have_initialized = False
    sched_meta.config = None
    sched_meta.tile_scheduler_metadata = meta
    sched_meta.num_splits = num_splits
    return sched_meta


class _AlignedFlashMLASparseAttnFn(torch.autograd.Function):
    """Forward: FlashMLA ``KVLayout.V4`` (bit-exact SGLang BI=1). Backward: TileLang fixed-order."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        kv_window: torch.Tensor,
        compressed_kv: Optional[torch.Tensor],
        attn_sink: torch.Tensor,
        kv_window_v4: torch.Tensor,
        compressed_kv_v4: Optional[torch.Tensor],
        indices_window: torch.Tensor,
        window_topk_len: torch.Tensor,
        indices_extra: Optional[torch.Tensor],
        extra_topk_len: Optional[torch.Tensor],
        sm_scale: float,
        backward_impl: str,
        backward_workspace_bytes: int,
    ) -> torch.Tensor:
        import flash_mla

        b, s, h, d = q.shape
        q_bf16 = q.to(torch.bfloat16).contiguous()
        kv_win_bf16 = kv_window.to(torch.bfloat16).contiguous()
        comp_bf16 = compressed_kv.to(torch.bfloat16).contiguous() if compressed_kv is not None else None
        sink_f32 = attn_sink.to(torch.float32).contiguous()

        if b * s == 0:
            out_empty = q.new_empty(b, s, h, d)
            lse_empty = torch.empty((b, s, h), dtype=torch.float32, device=q.device)
            ctx.save_for_backward(q_bf16, kv_win_bf16, comp_bf16, sink_f32, indices_window, indices_extra, out_empty.to(torch.bfloat16), lse_empty)
            ctx.sm_scale = float(sm_scale)
            ctx.backward_impl = backward_impl
            ctx.backward_workspace_bytes = int(backward_workspace_bytes)
            ctx.q_dtype = q.dtype
            ctx.kv_win_dtype = kv_window.dtype
            ctx.comp_dtype = compressed_kv.dtype if compressed_kv is not None else q.dtype
            ctx.sink_dtype = attn_sink.dtype
            return out_empty

        k_win_cache, win_pages_per_seq = pack_kv_v4_pages(kv_window_v4, page_size=128)
        if b > 1:
            win_offset = (torch.arange(b, device=q.device, dtype=torch.int32) * (win_pages_per_seq * 128)).view(b, 1, 1)
            win_idx_flat = torch.where(indices_window >= 0, indices_window + win_offset, -1)
        else:
            win_idx_flat = indices_window
        idx_win_3d = win_idx_flat.reshape(b * s, 1, -1).to(torch.int32).contiguous()
        win_len_1d = window_topk_len.reshape(b * s).to(torch.int32).contiguous()

        has_extra = (
            comp_bf16 is not None
            and comp_bf16.shape[1] > 0
            and compressed_kv_v4 is not None
            and indices_extra is not None
            and extra_topk_len is not None
        )
        if has_extra:
            k_ext_cache, ext_pages_per_seq = pack_kv_v4_pages(compressed_kv_v4, page_size=128)
            if b > 1:
                ext_offset = (torch.arange(b, device=q.device, dtype=torch.int32) * (ext_pages_per_seq * 128)).view(b, 1, 1)
                ext_idx_flat = torch.where(indices_extra >= 0, indices_extra + ext_offset, -1)
            else:
                ext_idx_flat = indices_extra
            idx_ext_3d = ext_idx_flat.reshape(b * s, 1, -1).to(torch.int32).contiguous()
            ext_len_1d = extra_topk_len.reshape(b * s).to(torch.int32).contiguous()
        else:
            k_ext_cache = None
            idx_ext_3d = None
            ext_len_1d = None

        q_4d = q_bf16.reshape(b * s, 1, h, d).contiguous()
        sched_meta = _build_unsplit_flashmla_sched_meta(
            q_4d, idx_win_3d, win_len_1d, idx_ext_3d, ext_len_1d
        )

        out_4d, lse_3d = flash_mla.flash_mla_with_kvcache(
            q=q_4d,
            k_cache=k_win_cache,
            head_dim_v=d,
            block_table=None,
            cache_seqlens=None,
            tile_scheduler_metadata=sched_meta,
            num_splits=None,
            softmax_scale=float(sm_scale),
            causal=False,
            is_fp8_kvcache=True,
            indices=idx_win_3d,
            attn_sink=sink_f32,
            extra_k_cache=k_ext_cache,
            extra_indices_in_kvcache=idx_ext_3d,
            topk_length=win_len_1d,
            extra_topk_length=ext_len_1d,
            use_legacy=True,
        )

        output_bf16 = out_4d.squeeze(1).view(b, s, h, d).contiguous()
        # FlashMLA returns natural-log LSE excluding attn_sink; TileLang backward expects base-2 LSE including attn_sink.
        lse_nat = lse_3d.squeeze(-1).view(b, s, h)
        lse_base2 = (torch.logaddexp(lse_nat, sink_f32.view(1, 1, h)) / math.log(2)).contiguous()

        ctx.save_for_backward(
            q_bf16,
            kv_win_bf16,
            comp_bf16,
            sink_f32,
            indices_window.to(torch.int32),
            indices_extra.to(torch.int32) if indices_extra is not None else None,
            output_bf16,
            lse_base2,
        )
        ctx.sm_scale = float(sm_scale)
        ctx.backward_impl = backward_impl
        ctx.backward_workspace_bytes = int(backward_workspace_bytes)
        ctx.q_dtype = q.dtype
        ctx.kv_win_dtype = kv_window.dtype
        ctx.comp_dtype = compressed_kv.dtype if compressed_kv is not None else q.dtype
        ctx.sink_dtype = attn_sink.dtype
        return output_bf16.to(q.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        q_bf16, kv_win_bf16, comp_bf16, sink_f32, indices_window, indices_extra, output_bf16, lse_base2 = ctx.saved_tensors
        b, s, h, d = q_bf16.shape
        if b * s == 0:
            return (
                torch.zeros(q_bf16.shape, dtype=ctx.q_dtype, device=q_bf16.device) if ctx.needs_input_grad[0] else None,
                torch.zeros(kv_win_bf16.shape, dtype=ctx.kv_win_dtype, device=kv_win_bf16.device)
                if ctx.needs_input_grad[1]
                else None,
                torch.zeros(comp_bf16.shape, dtype=ctx.comp_dtype, device=comp_bf16.device)
                if (comp_bf16 is not None and ctx.needs_input_grad[2])
                else None,
                torch.zeros(sink_f32.shape, dtype=ctx.sink_dtype, device=sink_f32.device)
                if ctx.needs_input_grad[3]
                else None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

        w = kv_win_bf16.shape[1]
        if comp_bf16 is not None and comp_bf16.shape[1] > 0:
            kv_all = torch.cat((kv_win_bf16, comp_bf16), dim=1).contiguous()
            if indices_extra is not None:
                topk_idxs = torch.cat(
                    (indices_window, torch.where(indices_extra >= 0, indices_extra + w, -1)), dim=-1
                ).contiguous()
            else:
                topk_idxs = indices_window.contiguous()
        else:
            kv_all = kv_win_bf16
            topk_idxs = indices_window.contiguous()

        grad_out_bf16 = grad_output.to(torch.bfloat16).contiguous()
        max_heads = 64
        if h <= max_heads:
            if ctx.backward_impl == "deterministic":
                from nemo_automodel.components.models.deepseek_v4.kernels.fixed_order_sparse_mla import (
                    fixed_order_backward,
                )

                grad_q, grad_kv_all, grad_sink = fixed_order_backward(
                    q_bf16,
                    kv_all,
                    sink_f32,
                    output_bf16,
                    grad_out_bf16,
                    topk_idxs,
                    lse_base2,
                    sm_scale=ctx.sm_scale,
                    workspace_bytes=ctx.backward_workspace_bytes,
                )
            else:
                from nemo_automodel.components.models.deepseek_v4.kernels import (
                    tilelang_sparse_mla_bwd as sparse_mla_bwd,
                )

                grad_q, grad_kv_all, grad_sink = sparse_mla_bwd.sparse_mqa_bwd_interface(
                    q_bf16,
                    kv_all,
                    sink_f32,
                    output_bf16,
                    grad_out_bf16,
                    topk_idxs,
                    lse_base2,
                    sm_scale=ctx.sm_scale,
                )
        else:
            grad_q = torch.empty_like(q_bf16)
            grad_kv_f32 = torch.zeros_like(kv_all, dtype=torch.float32)
            grad_sink = torch.empty_like(sink_f32)
            for h_start in range(0, h, max_heads):
                h_end = min(h_start + max_heads, h)
                if ctx.backward_impl == "deterministic":
                    from nemo_automodel.components.models.deepseek_v4.kernels.fixed_order_sparse_mla import (
                        fixed_order_backward,
                    )

                    gq_c, gkv_c, gsink_c = fixed_order_backward(
                        q_bf16[:, :, h_start:h_end, :].contiguous(),
                        kv_all,
                        sink_f32[h_start:h_end].contiguous(),
                        output_bf16[:, :, h_start:h_end, :].contiguous(),
                        grad_out_bf16[:, :, h_start:h_end, :].contiguous(),
                        topk_idxs,
                        lse_base2[:, :, h_start:h_end].contiguous(),
                        sm_scale=ctx.sm_scale,
                        workspace_bytes=ctx.backward_workspace_bytes,
                        return_dkv_accum_dtype=True,
                    )
                else:
                    from nemo_automodel.components.models.deepseek_v4.kernels import (
                        tilelang_sparse_mla_bwd as sparse_mla_bwd,
                    )

                    gq_c, gkv_c, gsink_c = sparse_mla_bwd.sparse_mqa_bwd_interface(
                        q_bf16[:, :, h_start:h_end, :].contiguous(),
                        kv_all,
                        sink_f32[h_start:h_end].contiguous(),
                        output_bf16[:, :, h_start:h_end, :].contiguous(),
                        grad_out_bf16[:, :, h_start:h_end, :].contiguous(),
                        topk_idxs,
                        lse_base2[:, :, h_start:h_end].contiguous(),
                        sm_scale=ctx.sm_scale,
                        return_dkv_accum_dtype=True,
                    )
                grad_q[:, :, h_start:h_end, :].copy_(gq_c)
                grad_kv_f32 += gkv_c
                grad_sink[h_start:h_end].copy_(gsink_c)
            grad_kv_all = grad_kv_f32.to(kv_all.dtype)

        grad_q_out = grad_q.to(ctx.q_dtype) if ctx.needs_input_grad[0] else None
        if comp_bf16 is not None and comp_bf16.shape[1] > 0:
            g_win, g_comp = grad_kv_all.split((w, comp_bf16.shape[1]), dim=1)
            grad_win_out = g_win.to(ctx.kv_win_dtype) if ctx.needs_input_grad[1] else None
            grad_comp_out = g_comp.to(ctx.comp_dtype) if ctx.needs_input_grad[2] else None
        elif comp_bf16 is not None:
            grad_win_out = grad_kv_all.to(ctx.kv_win_dtype) if ctx.needs_input_grad[1] else None
            grad_comp_out = (
                torch.zeros(comp_bf16.shape, dtype=ctx.comp_dtype, device=comp_bf16.device)
                if ctx.needs_input_grad[2]
                else None
            )
        else:
            grad_win_out = grad_kv_all.to(ctx.kv_win_dtype) if ctx.needs_input_grad[1] else None
            grad_comp_out = None
        grad_sink_out = grad_sink.to(ctx.sink_dtype) if ctx.needs_input_grad[3] else None

        return (
            grad_q_out,
            grad_win_out,
            grad_comp_out,
            grad_sink_out,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _AlignedLinearBF16FP32Fn(torch.autograd.Function):
    """Forward: BF16 x BF16 -> FP32 ``torch.mm`` matching SGLang ``linear_bf16_fp32``. Backward: FP32 VJP."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        x_2d = x.reshape(-1, x.shape[-1]).to(torch.bfloat16)
        w_bf16 = weight.to(torch.bfloat16)
        ctx.save_for_backward(x_2d, w_bf16)
        ctx.x_shape = x.shape
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype
        if x_2d.shape[0] == 0:
            return torch.empty((*x.shape[:-1], weight.shape[0]), dtype=torch.float32, device=x.device)
        out = torch.mm(x_2d, w_bf16.t(), out_dtype=torch.float32)
        return out.reshape(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_2d, w_bf16 = ctx.saved_tensors
        go_2d = grad_output.reshape(-1, grad_output.shape[-1]).float()
        if x_2d.shape[0] == 0:
            return (
                torch.zeros(ctx.x_shape, dtype=ctx.x_dtype, device=x_2d.device) if ctx.needs_input_grad[0] else None,
                torch.zeros(w_bf16.shape, dtype=ctx.w_dtype, device=w_bf16.device) if ctx.needs_input_grad[1] else None,
            )
        grad_x = (go_2d @ w_bf16.float()).reshape(ctx.x_shape).to(ctx.x_dtype) if ctx.needs_input_grad[0] else None
        grad_w = (go_2d.t() @ x_2d.float()).to(ctx.w_dtype) if ctx.needs_input_grad[1] else None
        return grad_x, grad_w


def aligned_linear_bf16_fp32(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """SGLang ``linear_bf16_fp32``: BF16 inputs/weights accumulated into FP32 output."""
    return _AlignedLinearBF16FP32Fn.apply(x, weight)


def aligned_sparse_attention(
    q: torch.Tensor,
    kv_window: torch.Tensor,
    compressed_kv: Optional[torch.Tensor],
    attn_sink: torch.Tensor,
    kv_window_v4: torch.Tensor,
    compressed_kv_v4: Optional[torch.Tensor],
    indices_window: torch.Tensor,
    window_topk_len: torch.Tensor,
    indices_extra: Optional[torch.Tensor],
    extra_topk_len: Optional[torch.Tensor],
    sm_scale: float,
    backward_impl: str = "deterministic",
    backward_workspace_bytes: int = 2 * 1024**3,
) -> torch.Tensor:
    """Bit-exact FlashMLA ``KVLayout.V4`` forward with TileLang fixed-order backward."""
    return _AlignedFlashMLASparseAttnFn.apply(
        q,
        kv_window,
        compressed_kv,
        attn_sink,
        kv_window_v4,
        compressed_kv_v4,
        indices_window,
        window_topk_len,
        indices_extra,
        extra_topk_len,
        float(sm_scale),
        backward_impl,
        int(backward_workspace_bytes),
    )




__all__ = [
    "aligned_engram_gate",
    "aligned_engram_kv",
    "aligned_hc_combine",
    "aligned_hc_head",
    "aligned_hc_mix_stats",
    "aligned_hc_post",
    "aligned_hc_split_sinkhorn",
    "aligned_linear_bf16_fp32",
    "aligned_mlp_forward",
    "aligned_output_projection",
    "aligned_rms_norm",
    "aligned_sparse_attention",
    "encode_kv_v4_tokens",
    "pack_kv_v4_pages",
]
