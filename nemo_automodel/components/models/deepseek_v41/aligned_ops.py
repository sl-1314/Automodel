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


class _AlignedRMSNormFP32Fn(torch.autograd.Function):
    """Forward: SGLang ``rmsnorm_fp32`` (single-block fp32 stats+mul). Backward: exact FP32 RMSNorm VJP."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        from sglang.kernels.ops.layernorm.rmsnorm_fp32 import rmsnorm_fp32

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
        if (
            x_2d.is_cuda
            and x_2d.dtype in (torch.bfloat16, torch.float32)
            and w_c.dtype in (torch.bfloat16, torch.float32)
        ):
            out = rmsnorm_fp32(x_2d, w_c, ctx.eps)
        else:
            from sglang.srt.batch_invariant_ops import rms_norm_batch_invariant

            out = rms_norm_batch_invariant(x_2d, w_c, ctx.eps)
        return out.reshape(orig_shape)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return _AlignedRMSNormFn.backward(ctx, grad_output)


def aligned_rmsnorm_fp32(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """SGLang's ``rmsnorm_fp32`` (used by ``dsv41_sparse.RMSNorm``) with exact VJP."""
    return _AlignedRMSNormFP32Fn.apply(x, weight, float(eps))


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


_FREQS_CIS_CACHE: dict[tuple[int, int, float, float, float, float, torch.device], torch.Tensor] = {}


def aligned_freqs_cis(
    dim: int,
    min_seqlen: int,
    original_seq_len: int,
    base: float,
    factor: float,
    beta_fast: float,
    beta_slow: float,
    device: torch.device,
) -> torch.Tensor:
    """Return SGLang's cached complex64 ``precompute_freqs_cis`` table on ``device``."""
    from sglang.kernels.ops.attention.dsv4.rope import precompute_freqs_cis

    key = (int(dim), int(original_seq_len), float(base), float(factor), float(beta_fast), float(beta_slow), device)
    cached = _FREQS_CIS_CACHE.get(key)
    if cached is not None and cached.shape[0] >= min_seqlen:
        return cached
    seqlen = max(65536, ((int(min_seqlen) + 1023) // 1024) * 1024)
    with torch.device(device):
        table = precompute_freqs_cis(dim, seqlen, original_seq_len, base, factor, beta_fast, beta_slow)
        if table.device != device:
            precompute_freqs_cis.cache_clear()
            table = precompute_freqs_cis(dim, seqlen, original_seq_len, base, factor, beta_fast, beta_slow)
    gpu_table = table.contiguous()
    _FREQS_CIS_CACHE[key] = gpu_table
    return gpu_table


class _AlignedRopeFn(torch.autograd.Function):
    """Forward: SGLang ``fused_rope_inplace`` on the last ``rotary_dim`` channels. Backward: FP32 VJP."""

    @staticmethod
    def forward(
        ctx,
        values: torch.Tensor,
        freqs_cis: torch.Tensor,
        positions: torch.Tensor,
        inverse: bool = False,
    ) -> torch.Tensor:
        from sglang.kernels.ops.attention.dsv4.norm_rope import fused_rope_inplace

        rotary_dim = freqs_cis.shape[-1] * 2
        out = values.clone(memory_format=torch.contiguous_format)
        pos_flat = positions.reshape(-1).to(torch.int64).contiguous()
        ctx.save_for_backward(freqs_cis, pos_flat)
        ctx.inverse = bool(inverse)
        ctx.rotary_dim = rotary_dim
        ctx.val_dtype = values.dtype
        if out.numel() > 0:
            if out.ndim == 3:
                tail = out.view(-1, 1, out.shape[-1])[..., -rotary_dim:]
            elif out.ndim == 4:
                tail = out.view(-1, out.shape[-2], out.shape[-1])[..., -rotary_dim:]
            else:
                raise ValueError(f"aligned_rope expects 3D or 4D tensor, got {out.ndim}D")
            fused_rope_inplace(tail, None, freqs_cis, positions=pos_flat, inverse=ctx.inverse)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        freqs_cis, pos_flat = ctx.saved_tensors
        if grad_output.numel() == 0:
            return torch.empty_like(grad_output), None, None, None
        rotary_dim = ctx.rotary_dim
        freqs = freqs_cis[pos_flat]
        if not ctx.inverse:
            freqs = freqs.conj()
        if grad_output.ndim == 4:
            freqs = freqs.unsqueeze(1)
        tail = grad_output[..., -rotary_dim:].float()
        pairs_shape = (
            (freqs.shape[0], rotary_dim // 2, 2)
            if grad_output.ndim == 3
            else (freqs.shape[0], grad_output.shape[-2], rotary_dim // 2, 2)
        )
        pairs = torch.view_as_complex(tail.reshape(pairs_shape).contiguous())
        unrotated = torch.view_as_real(pairs * freqs).flatten(-2).to(ctx.val_dtype)
        grad_in = grad_output.clone(memory_format=torch.contiguous_format)
        grad_in[..., -rotary_dim:] = unrotated.reshape(grad_in[..., -rotary_dim:].shape)
        return grad_in, None, None, None


def aligned_rope(
    values: torch.Tensor,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    *,
    inverse: bool = False,
) -> torch.Tensor:
    """Bit-exact SGLang ``fused_rope_inplace`` with differentiable FP32 VJP."""
    return _AlignedRopeFn.apply(values, freqs_cis, positions, inverse)


class _AlignedKVNormRopeFn(torch.autograd.Function):
    """Forward: SGLang ``fused_norm_rope_inplace``. Backward: exact FP32 RMSNorm + inverse-RoPE VJP."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        freqs_cis: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        from sglang.kernels.ops.attention.dsv4.norm_rope import fused_norm_rope_inplace

        orig_shape = x.shape
        d = orig_shape[-1]
        x_2d = x.reshape(-1, d).to(torch.bfloat16).contiguous()
        w_c = weight.to(torch.bfloat16).contiguous()
        pos_flat = positions.reshape(-1).to(torch.int64).contiguous()
        ctx.save_for_backward(x_2d, w_c, freqs_cis, pos_flat)
        ctx.orig_shape = orig_shape
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype
        ctx.eps = float(eps)
        if x_2d.shape[0] == 0:
            return torch.empty_like(x)
        out = x_2d.clone()
        fused_norm_rope_inplace(out, w_c, ctx.eps, freqs_cis, pos_flat)
        return out.reshape(orig_shape).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_2d, w_c, freqs_cis, pos_flat = ctx.saved_tensors
        if x_2d.shape[0] == 0:
            grad_x = torch.zeros_like(x_2d).reshape(ctx.orig_shape).to(ctx.x_dtype) if ctx.needs_input_grad[0] else None
            grad_w = torch.zeros_like(w_c).to(ctx.w_dtype) if ctx.needs_input_grad[1] else None
            return grad_x, grad_w, None, None, None

        rotary_dim = freqs_cis.shape[-1] * 2
        g_norm = grad_output.reshape(-1, x_2d.shape[-1]).float().clone()
        freqs = freqs_cis[pos_flat].conj()
        pairs = torch.view_as_complex(g_norm[:, -rotary_dim:].unflatten(-1, (-1, 2)).contiguous())
        g_norm[:, -rotary_dim:] = torch.view_as_real(pairs * freqs).flatten(-2)

        x_f = x_2d.float()
        w_f = w_c.float()
        inv_rms = torch.rsqrt((x_f * x_f).mean(dim=-1, keepdim=True) + ctx.eps)
        grad_x = None
        if ctx.needs_input_grad[0]:
            gw = g_norm * w_f
            dot_mean = (gw * x_f).mean(dim=-1, keepdim=True)
            grad_x = (inv_rms * (gw - x_f * (inv_rms * inv_rms) * dot_mean)).reshape(ctx.orig_shape).to(ctx.x_dtype)
        grad_w = None
        if ctx.needs_input_grad[1]:
            grad_w = (g_norm * (x_f * inv_rms)).sum(dim=0).to(ctx.w_dtype)
        return grad_x, grad_w, None, None, None


def aligned_kv_norm_rope(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    """Bit-exact SGLang ``fused_norm_rope_inplace`` with differentiable FP32 VJP."""
    return _AlignedKVNormRopeFn.apply(x, weight, float(eps), freqs_cis, positions)


class _AlignedRopeWoAFn(torch.autograd.Function):
    """Forward: SGLang inverse RoPE + BF16 grouped ``wo_a`` einsum.

    SGLang runs ``fused_rope_inplace(..., inverse=True)`` on the head-major
    ``[T, H, D]`` attention output, then ``torch.einsum("tgd,grd->tgr", o, wo_a)``
    in BF16 before feeding the flattened ``[T, G * R]`` activation to ``wo_b``.
    Backward differentiates through the inverse-RoPE + einsum in FP32.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        angles: Optional[torch.Tensor],
        wo_a: torch.Tensor,
        groups: int,
        rope_pairs: int,
        freqs_cis: Optional[torch.Tensor] = None,
        positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from sglang.kernels.ops.attention.dsv4.norm_rope import fused_rope_inplace

        orig_shape = x.shape
        tokens = (
            x.reshape(-1, orig_shape[-2], orig_shape[-1])
            .to(torch.bfloat16)
            .clone(memory_format=torch.contiguous_format)
        )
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

        if freqs_cis is not None and positions is not None:
            pos_flat = positions.reshape(-1).to(torch.int64).contiguous()
            fused_rope_inplace(
                tokens[..., -2 * rope_pairs :], None, freqs_cis, positions=pos_flat, inverse=True
            )
            freqs = freqs_cis[pos_flat]
        else:
            angles_flat = angles.reshape(t, rope_pairs).float()
            pos_flat = torch.arange(t, device=x.device, dtype=torch.int64)
            freqs = torch.polar(torch.ones_like(angles_flat), angles_flat)
            fused_rope_inplace(
                tokens[..., -2 * rope_pairs :], None, freqs, positions=pos_flat, inverse=True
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
        return grad_x, None, grad_wo_a, None, None, None, None


def aligned_output_projection(
    x: torch.Tensor,
    angles: Optional[torch.Tensor],
    wo_a: torch.Tensor,
    wo_b: torch.Tensor,
    groups: int,
    *,
    freqs_cis: Optional[torch.Tensor] = None,
    positions: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """SGLang's attention output projection for ``[batch, sequence, heads, head_dim]`` inputs."""
    from nemo_automodel.components.moe.aligned_ops import aligned_fp8_linear

    rope_pairs = freqs_cis.shape[-1] if freqs_cis is not None else angles.shape[-1]
    wo_a_out = _AlignedRopeWoAFn.apply(x, angles, wo_a, groups, rope_pairs, freqs_cis, positions)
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




@functools.lru_cache(maxsize=16)
def _c12_dummy_buffers(device_index: int, head_dim: int, rope_dim: int):
    from sglang.kernels.ops.attention.dsv4.low_ratio_compress import KVLayout

    device = torch.device("cuda", device_index)
    k_cache = torch.zeros((1, KVLayout.V41.page_bytes(64)), dtype=torch.uint8, device=device)
    freqs = torch.zeros((1, rope_dim), dtype=torch.float32, device=device)
    kv_state = torch.zeros((2, 2 * head_dim), dtype=torch.float32, device=device)
    empty_i32 = torch.empty((0,), dtype=torch.int32, device=device)
    return k_cache, freqs, kv_state, empty_i32


class _AlignedC1RMSNormFn(torch.autograd.Function):
    """Forward: SGLang ``c1_decode_norm_rope_store`` pre-RoPE RMSNorm. Backward: exact FP32 RMSNorm VJP."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        from sglang.kernels.ops.attention.dsv4.low_ratio_compress import KVLayout, c1_decode_norm_rope_store

        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
        w_c = weight.contiguous()
        ctx.save_for_backward(x_2d, w_c)
        ctx.orig_shape = orig_shape
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype
        ctx.eps = float(eps)
        n, d = x_2d.shape
        if n == 0:
            return torch.empty_like(x)
        k_cache, freqs, _, _ = _c12_dummy_buffers(x_2d.device.index, d, 64)
        pos = torch.zeros((n,), dtype=torch.int32, device=x_2d.device)
        out_loc = torch.zeros((n,), dtype=torch.int64, device=x_2d.device)
        out = c1_decode_norm_rope_store(
            x_2d,
            w_c,
            pos,
            out_loc,
            ctx.eps,
            freqs,
            k_cache,
            page_size=64,
            layout=KVLayout.V41,
        )
        return out.reshape(orig_shape)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return _AlignedRMSNormFn.backward(ctx, grad_output)


def aligned_c1_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """SGLang ``c1_decode_norm_rope_store`` RMSNorm (ratio-1 compressor) with exact VJP."""
    if x.is_cuda and x.shape[-1] == 512 and x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16:
        return _AlignedC1RMSNormFn.apply(x, weight, float(eps))
    return aligned_rmsnorm_fp32(x, weight, float(eps))


class _AlignedC2PoolRMSNormFn(torch.autograd.Function):
    """Forward: SGLang ``c2_prefill_norm_rope_store`` pair-pool + RMSNorm. Backward: exact FP32 VJP."""

    @staticmethod
    def forward(
        ctx,
        values: torch.Tensor,
        scores: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        from sglang.kernels.ops.attention.dsv4.low_ratio_compress import KVLayout, c2_prefill_norm_rope_store

        b, length, d = values.shape
        w_c = weight.contiguous()
        ctx.save_for_backward(values, scores, w_c)
        ctx.eps = float(eps)
        ctx.out_dtype = out_dtype
        ctx.v_dtype = values.dtype
        ctx.s_dtype = scores.dtype
        ctx.w_dtype = weight.dtype
        if b == 0 or length == 0:
            return values.new_empty((b, length // 2, d), dtype=out_dtype)
        n = b * length
        kv_fused = torch.cat((values, scores), dim=-1).reshape(n, 2 * d).float().contiguous()
        k_cache, freqs, kv_state, empty_i32 = _c12_dummy_buffers(values.device.index, d, 64)
        pos = (torch.arange(n, dtype=torch.int32, device=values.device) & 1).contiguous()
        req = torch.zeros((n,), dtype=torch.int64, device=values.device)
        raw_out_loc = torch.full((n,), 2, dtype=torch.int64, device=values.device)
        out = c2_prefill_norm_rope_store(
            kv_fused,
            kv_state,
            w_c,
            pos,
            req,
            raw_out_loc,
            ctx.eps,
            freqs,
            k_cache,
            empty_i32,
            empty_i32,
            page_size=64,
            ring_size=2,
            layout=KVLayout.V41,
        )
        return out[1::2].reshape(b, length // 2, d).to(out_dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        values, scores, w_c = ctx.saved_tensors
        b, length, d = values.shape
        if b == 0 or length == 0:
            return (
                torch.zeros_like(values) if ctx.needs_input_grad[0] else None,
                torch.zeros_like(scores) if ctx.needs_input_grad[1] else None,
                torch.zeros_like(w_c) if ctx.needs_input_grad[2] else None,
                None,
                None,
            )
        v2 = values.float().unflatten(1, (-1, 2))
        s2 = scores.float().unflatten(1, (-1, 2))
        v0, v1 = v2[:, :, 0], v2[:, :, 1]
        delta = s2[:, :, 0] - s2[:, :, 1]
        scale = torch.exp(-delta.abs())
        w0 = torch.where(delta > 0, 1.0, scale)
        w1 = torch.where(delta > 0, scale, 1.0)
        denom = 1.0 + scale
        p = w0 / denom
        one_m_p = w1 / denom
        pooled_f = (v0 * p + v1 * one_m_p).to(ctx.out_dtype).float()

        w_f = w_c.float()
        g_f = grad_output.float()
        inv_rms = torch.rsqrt((pooled_f * pooled_f).mean(dim=-1, keepdim=True) + ctx.eps)
        gw = g_f * w_f
        dot_mean = (gw * pooled_f).mean(dim=-1, keepdim=True)
        g_pooled = inv_rms * (gw - pooled_f * (inv_rms * inv_rms) * dot_mean)

        grad_v = None
        if ctx.needs_input_grad[0]:
            grad_v = torch.stack((g_pooled * p, g_pooled * one_m_p), dim=2).flatten(1, 2).to(ctx.v_dtype)
        grad_s = None
        if ctx.needs_input_grad[1]:
            d_delta = g_pooled * (v0 - v1) * (p * one_m_p)
            grad_s = torch.stack((d_delta, -d_delta), dim=2).flatten(1, 2).to(ctx.s_dtype)
        grad_w = None
        if ctx.needs_input_grad[2]:
            grad_w = (g_f * (pooled_f * inv_rms)).reshape(-1, d).sum(dim=0).to(ctx.w_dtype)
        return grad_v, grad_s, grad_w, None, None


def aligned_c2_pool_rmsnorm(
    values: torch.Tensor,
    scores: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """SGLang ``c2_prefill_norm_rope_store`` pair-pooling + RMSNorm (ratio-2 compressor) with exact VJP."""
    if values.is_cuda and values.shape[-1] == 512 and weight.dtype == torch.bfloat16:
        return _AlignedC2PoolRMSNormFn.apply(values, scores, weight, float(eps), out_dtype)
    v2 = values.unflatten(1, (-1, 2))
    s2 = scores.unflatten(1, (-1, 2))
    delta = s2[:, :, 0] - s2[:, :, 1]
    scale = torch.exp(-delta.abs())
    w0 = torch.where(delta > 0, 1.0, scale)
    w1 = torch.where(delta > 0, scale, 1.0)
    pooled = ((v2[:, :, 0] * w0 + v2[:, :, 1] * w1) / (1.0 + scale)).to(out_dtype)
    return aligned_rmsnorm_fp32(pooled, weight, float(eps))


@torch.no_grad()
def aligned_index_k_norm_rope_quant(
    raw_k: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    freqs_cis: torch.Tensor,
    position_ids: torch.Tensor,
    *,
    ratio: int,
) -> torch.Tensor:
    """SGLang ``index_k_norm_rope_pack_store`` + FP4 dequant (bit-exact frozen indexer keys)."""
    from sglang.kernels.ops.attention.dsv4.fp4_indexer_rope import index_k_norm_rope_pack_store
    from sglang.srt.layers.quantization.fp8 import DSV4_DEQUANT_FP4_TABLE

    orig_shape = raw_k.shape
    k_2d = raw_k.reshape(-1, orig_shape[-1]).contiguous()
    n_k = k_2d.shape[0]
    if n_k == 0:
        return raw_k.new_empty(orig_shape)
    page_size = 64
    n_pages = (n_k + 1 + page_size - 1) // page_size
    locs = torch.arange(1, n_k + 1, dtype=torch.int64, device=k_2d.device)
    buf = torch.zeros((n_pages, page_size * 68), dtype=torch.uint8, device=k_2d.device)
    freqs_ri = torch.view_as_real(freqs_cis.contiguous()).flatten(-2).contiguous()
    pos_k = position_ids.reshape(-1).to(torch.int32).clamp(0, freqs_ri.shape[0] - 1).contiguous()
    index_k_norm_rope_pack_store(
        k_2d,
        norm_weight.contiguous(),
        float(eps),
        freqs_ri,
        pos_k,
        locs,
        buf,
        ratio=int(ratio),
    )
    page = (locs // page_size).unsqueeze(-1)
    off = locs % page_size
    pcols = (off * 64).unsqueeze(-1) + torch.arange(64, device=buf.device)
    scols = (page_size * 64 + off * 4).unsqueeze(-1) + torch.arange(4, device=buf.device)
    u = buf[page, pcols].view(torch.uint8)
    codes = torch.stack([u & 0x0F, (u >> 4) & 0x0F], dim=-1)
    vals = DSV4_DEQUANT_FP4_TABLE.to(buf.device)[codes.long()].flatten(1)
    exps = buf[page, scols].to(torch.int32) & 0xFF
    scales = torch.exp2(exps.float() - 127).repeat_interleave(32, dim=-1)
    return (vals * scales).to(raw_k.dtype).reshape(orig_shape)


@torch.no_grad()
def aligned_index_q_rope_quant(
    queries: torch.Tensor,
    freqs_cis: torch.Tensor,
    position_ids: torch.Tensor,
) -> torch.Tensor:
    """SGLang ``rope_tail_fake_quant_fp4`` (bit-exact frozen indexer queries)."""
    from sglang.kernels.ops.attention.dsv4.fp4_rope_fake_quant import rope_tail_fake_quant_fp4

    b, s, h, d = queries.shape
    if b * s == 0:
        return queries.new_empty(queries.shape)
    rope_dim = freqs_cis.shape[-1] * 2
    q_flat = queries.reshape(b * s, h, d).contiguous()
    pos_flat = position_ids.reshape(b * s).contiguous()
    out = rope_tail_fake_quant_fp4(
        q_flat,
        freqs_cis,
        rope_dim,
        compressed_kv=False,
        positions=pos_flat,
    )
    return out.reshape(b, s, h, d)


@torch.no_grad()
def aligned_indexer_select_queries(
    queries: torch.Tensor,
    keys: torch.Tensor,
    weights: torch.Tensor,
    positions: torch.Tensor,
    sequence_ids: Optional[torch.Tensor],
    *,
    compression_ratio: int,
    compressed_valid: Optional[torch.Tensor],
    compressed_seq_ids: Optional[torch.Tensor],
    topk: int,
    is_candidate_source: bool,
    uses_candidates: bool,
    candidate_topk_blocks: int,
    candidate_block_size: int,
    prev_candidates: Optional[torch.Tensor],
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """SGLang-exact Hopper prefill indexer scoring, candidate blocks, and deterministic top-k."""
    from sglang.kernels.ops.attention.dsv4.candidate_blocks import amax_topk_blocks
    from sglang.kernels.ops.attention.dsv4.index_score_reduce import reduce_head_scores
    from sglang.kernels.ops.attention.dsv4.topk import topk_transform_ragged_v2
    from sglang.srt.layers.attention.dsv4.v41_indexer.scoring import align_scores_for_topk

    batch, sequence = queries.shape[:2]
    width = keys.shape[1]
    indices = torch.full((batch, sequence, min(topk, width)), -1, dtype=torch.long, device=queries.device)
    block_count = (width + candidate_block_size - 1) // candidate_block_size
    candidates = (
        torch.zeros(batch, sequence, block_count, dtype=torch.bool, device=queries.device)
        if is_candidate_source
        else prev_candidates
    )
    if uses_candidates and (candidates is None or candidates.shape != (batch, sequence, block_count)):
        raise ValueError("A hierarchical Reindex layer requires candidates from its source layer")
    if sequence_ids is not None and (compressed_seq_ids is None or compressed_valid is None):
        raise ValueError("Packed CSA2 state requires compressed document IDs and validity")

    num_heads = queries.shape[2]
    for row in range(batch):
        documents = [None] if sequence_ids is None else sequence_ids[row].unique().tolist()
        for document in documents:
            if document == 0:
                continue
            query_ids = (
                torch.arange(sequence, device=queries.device)
                if document is None
                else torch.where(sequence_ids[row] == document)[0]
            )
            if document is None:
                key_ids = (
                    torch.where(compressed_valid[row])[0]
                    if compressed_valid is not None
                    else torch.arange(width, device=keys.device)
                )
            else:
                key_ids = torch.where((compressed_seq_ids[row] == document) & compressed_valid[row])[0]
            lc = int(key_ids.numel())
            q_len = int(query_ids.numel())
            if lc == 0 or q_len == 0:
                continue

            k_mat = keys[row, key_ids].contiguous()
            if lc >= 1024:
                sw = (lc + 63) // 64 * 64
                if sw != lc:
                    k_mat = F.pad(k_mat, (0, 0, 0, sw - lc))
            # Match SGLang's _TORCH_SCORE_BUDGET_BYTES = 1 << 30 score chunking.
            rows_per_chunk = max(1, (1 << 30) // (num_heads * k_mat.shape[0] * 2))
            visible_all = (positions[row, query_ids] + 1) // compression_ratio
            lens_all = torch.searchsorted(key_ids, visible_all, side="left")
            j = torch.arange(lc, device=queries.device)
            k_req = min(topk, lc)
            num_doc_blocks = (lc + candidate_block_size - 1) // candidate_block_size

            for start in range(0, q_len, rows_per_chunk):
                end = min(q_len, start + rows_per_chunk)
                q_chunk = query_ids[start:end]
                q_c = queries[row, q_chunk]
                w_c = weights[row, q_chunk]
                lens_c = lens_all[start:end]
                s = reduce_head_scores(torch.einsum("bhd,nd->bhn", q_c, k_mat), w_c)[:, :lc]
                s = s.masked_fill(j[None, :] >= lens_c[:, None], -torch.inf)
                scores_aligned = align_scores_for_topk(s)
                lens32 = lens_c.to(torch.int32).contiguous()

                if is_candidate_source:
                    nblocks = (lens32 + candidate_block_size - 1) // candidate_block_size
                    b_ids = amax_topk_blocks(
                        scores_aligned,
                        lens32,
                        nblocks,
                        candidate_topk_blocks,
                        max_seq_len=lc,
                        deterministic=True,
                    )
                    keep = torch.zeros(
                        (end - start, num_doc_blocks + 1), dtype=torch.bool, device=queries.device
                    )
                    keep.scatter_(
                        -1, b_ids.to(torch.int64).masked_fill(b_ids < 0, num_doc_blocks), True
                    )
                    candidates[row, q_chunk, :num_doc_blocks] = keep[:, :num_doc_blocks]
                    scores_for_topk = scores_aligned
                elif uses_candidates:
                    aligned_w = scores_aligned.shape[1]
                    mask = (
                        candidates[row, q_chunk, :num_doc_blocks]
                        .repeat_interleave(candidate_block_size, dim=-1)[:, :lc]
                    )
                    if aligned_w > lc:
                        mask = F.pad(mask, (0, aligned_w - lc), value=False)
                    scores_for_topk = scores_aligned.masked_fill(~mask, -torch.inf)
                else:
                    scores_for_topk = scores_aligned

                zero_offsets = torch.zeros_like(lens32)
                idx = torch.empty((end - start, topk), dtype=torch.int32, device=queries.device)
                topk_transform_ragged_v2(
                    scores_for_topk,
                    lens32,
                    out_offsets=zero_offsets,
                    out_indices=idx,
                    deterministic=True,
                )
                if uses_candidates:
                    picked_scores = scores_for_topk.gather(1, idx.clamp_min(0).long())
                    invalid = (idx < 0) | ~(picked_scores > -torch.inf)
                    idx = idx.masked_fill(invalid, lc)
                else:
                    idx = idx.masked_fill(idx < 0, lc)
                idx = idx.sort(dim=-1).values[:, :k_req]
                reach = idx < lens_c[:, None]
                indices[row, q_chunk, :k_req] = torch.where(reach, key_ids[idx.clamp_max(lc - 1)], -1)
    return indices, candidates


__all__ = [
    "aligned_c1_rmsnorm",
    "aligned_c2_pool_rmsnorm",
    "aligned_engram_gate",
    "aligned_engram_kv",
    "aligned_hc_combine",
    "aligned_hc_head",
    "aligned_hc_mix_stats",
    "aligned_hc_post",
    "aligned_hc_split_sinkhorn",
    "aligned_index_k_norm_rope_quant",
    "aligned_index_q_rope_quant",
    "aligned_indexer_select_queries",
    "aligned_linear_bf16_fp32",
    "aligned_mlp_forward",
    "aligned_output_projection",
    "aligned_rms_norm",
    "aligned_sparse_attention",
    "encode_kv_v4_tokens",
    "pack_kv_v4_pages",
]
