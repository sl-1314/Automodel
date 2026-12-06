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

"""SGLang-aligned batch-invariant forward & autograd-safe operators for Qwen4-35B-A3B.

Used strictly when ``BackendConfig.aligned_mode=True`` inside ``qwen3_8_flash_next``,
``moe``, and ``LMHead``. All external ``sglang`` / ``deep_gemm`` / ``sgl_kernel`` /
``fla`` imports use ``safe_import_from`` so Automodel imports cleanly when absent.
"""

from __future__ import annotations

import contextlib
import math
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
import triton
import triton.language as tl

from nemo_automodel.shared.import_utils import safe_import_from

_HAS_BI_MM, _bi_mm = safe_import_from(
    "sglang.srt.batch_invariant_ops.batch_invariant_ops", "mm_batch_invariant"
)
_HAS_BI_LOG_SOFTMAX, _bi_log_softmax = safe_import_from(
    "sglang.srt.batch_invariant_ops.batch_invariant_ops", "log_softmax"
)
_HAS_SET_BI_MODE, _set_batch_invariant_mode = safe_import_from(
    "sglang.srt.batch_invariant_ops", "set_batch_invariant_mode"
)
_HAS_GROUPED_GEMMA_NORM, _grouped_gemma_rmsnorm = safe_import_from(
    "sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm", "grouped_gemma_rmsnorm"
)
_HAS_GEMMA_RMSNORM, _sgl_gemma_rmsnorm = safe_import_from("sgl_kernel", "gemma_rmsnorm")
_HAS_HC_COMBINE, _sgl_hc_combine = safe_import_from(
    "sglang.kernels.ops.elementwise.hc_combine", "hc_combine"
)
_HAS_CONV1D_TRITON, _causal_conv1d_fn_triton = safe_import_from(
    "sglang.kernels.ops.mamba.causal_conv1d_triton", "causal_conv1d_fn"
)
_HAS_GDN_GATING, _fused_gdn_gating = safe_import_from(
    "sglang.kernels.ops.attention.linear.fused_gdn_gating", "fused_gdn_gating"
)
_HAS_CHUNK_GDN, _sgl_chunk_gated_delta_rule = safe_import_from(
    "sglang.kernels.ops.attention.fla.chunk", "chunk_gated_delta_rule"
)
_HAS_LN_GATED, _sgl_layer_norm_fwd = safe_import_from(
    "sglang.kernels.ops.attention.fla.layernorm_gated", "_layer_norm_fwd"
)
_HAS_FUSED_QK_ROPE_GATE, _fused_qk_gemma_rmsnorm_rope_gate = safe_import_from(
    "sglang.kernels.ops.attention.fused_qk_rmsnorm_rope_gate", "fused_qk_gemma_rmsnorm_rope_gate"
)
_HAS_FP4_FQ, _rope_tail_fake_quant_fp4 = safe_import_from(
    "sglang.kernels.ops.attention.dsv4.fp4_rope_fake_quant", "rope_tail_fake_quant_fp4"
)
_HAS_QSA_INDEXER_PREP, _qsa_index_q_norm_rope_store = safe_import_from(
    "sglang.kernels.ops.attention.qsa_indexer", "qsa_index_q_norm_rope_store"
)
_, _qsa_index_k_compress_store = safe_import_from(
    "sglang.kernels.ops.attention.qsa_indexer", "qsa_index_k_compress_store"
)
_HAS_QSA_MQA, _qsa_mqa_prefill_relative = safe_import_from(
    "sglang.srt.layers.attention.qsa.mqa", "qsa_mqa_prefill_relative"
)
_HAS_QSA_TOPK, _qsa_fast_topk = safe_import_from(
    "sglang.srt.layers.attention.qsa.kernel", "qsa_fast_topk"
)
_HAS_QSA_EXPAND, _expand_qsa_block_indices = safe_import_from(
    "sglang.srt.layers.attention.qsa.kernel", "expand_qsa_block_indices"
)
_HAS_QSA_TRITON, _sparse_gqa_fwd_interface_triton = safe_import_from(
    "sglang.srt.layers.attention.qsa.sparse_attn", "sparse_gqa_fwd_interface_triton"
)
_HAS_QSA_TRITON_CK, _sparse_gqa_fwd_interface_triton_ck = safe_import_from(
    "sglang.srt.layers.attention.qsa.sparse_attn", "sparse_gqa_fwd_interface_triton_ck"
)
_HAS_FUSED_SIGMOID_MUL, _sgl_fused_sigmoid_mul = safe_import_from(
    "sglang.kernels.ops.elementwise.elementwise", "fused_sigmoid_mul"
)
_HAS_SILU_MUL, _sgl_silu_and_mul = safe_import_from(
    "sglang.kernels.ops.activation.activation", "silu_and_mul"
)
_HAS_MOE_FUSED_GATE, _sgl_moe_fused_gate = safe_import_from(
    "sglang.kernels.ops.moe.moe_fused_gate", "moe_fused_gate"
)
_HAS_SILU_MASKED, _silu_and_mul_masked_fwd = safe_import_from(
    "sglang.kernels.ops.moe.ep_moe_kernels", "silu_and_mul_masked_fwd"
)
_HAS_DEEPGEMM, _deep_gemm = safe_import_from("deep_gemm", "m_grouped_bf16_gemm_nt_masked")
_HAS_GET_ROPE, _sgl_get_rope = safe_import_from("sglang.srt.layers.rotary_embedding", "get_rope")

_HAS_FLA_L2NORM, _fla_l2norm_fwd = safe_import_from("fla.modules.l2norm", "l2norm_fwd")
_, _fla_l2norm_bwd = safe_import_from("fla.modules.l2norm", "l2norm_bwd")
_HAS_FLA_CHUNK_FWD, _fla_chunk_gdn_fwd = safe_import_from(
    "fla.ops.gated_delta_rule.chunk", "chunk_gated_delta_rule_fwd"
)
_, _fla_chunk_gdn_bwd = safe_import_from(
    "fla.ops.gated_delta_rule.chunk", "chunk_gated_delta_rule_bwd"
)
_, _fla_prepare_chunk_indices = safe_import_from(
    "fla.ops.utils.index", "prepare_chunk_indices"
)


def _bi_ctx():
    if _HAS_SET_BI_MODE:
        return _set_batch_invariant_mode(True)
    return contextlib.nullcontext()


class _AlignedLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None):
        ctx.save_for_backward(x, weight)
        ctx.has_bias = bias is not None
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1]).contiguous()
        w_c = weight if weight.dtype == x2d.dtype else weight.to(x2d.dtype)
        if _HAS_BI_MM and x2d.is_cuda:
            out2d = _bi_mm(x2d, w_c.t())
            if bias is not None:
                b_c = bias if bias.dtype == out2d.dtype else bias.to(out2d.dtype)
                out2d = out2d + b_c
        else:
            b_c = None if bias is None else (bias if bias.dtype == x2d.dtype else bias.to(x2d.dtype))
            out2d = F.linear(x2d, w_c, b_c)
        return out2d.reshape(*orig_shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight = ctx.saved_tensors
        orig_shape = x.shape
        dy2d = grad_out.reshape(-1, weight.shape[0]).contiguous()
        dx = dw = db = None
        if ctx.needs_input_grad[0]:
            w_c = weight if weight.dtype == dy2d.dtype else weight.to(dy2d.dtype)
            dx2d = _bi_mm(dy2d, w_c) if (_HAS_BI_MM and dy2d.is_cuda) else (dy2d @ w_c)
            dx = dx2d.reshape(orig_shape)
            if dx.dtype != x.dtype:
                dx = dx.to(x.dtype)
        if ctx.needs_input_grad[1]:
            x2d = x.reshape(-1, orig_shape[-1]).contiguous()
            x_c = x2d if x2d.dtype == dy2d.dtype else x2d.to(dy2d.dtype)
            dw = _bi_mm(dy2d.t().contiguous(), x_c) if (_HAS_BI_MM and dy2d.is_cuda) else (dy2d.t() @ x_c)
            if dw.dtype != weight.dtype:
                dw = dw.to(weight.dtype)
        if ctx.has_bias and ctx.needs_input_grad[2]:
            db = dy2d.sum(dim=0)
        return dx, dw, db


def aligned_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    return _AlignedLinearFn.apply(x, weight, bias)


class _AlignedLogSoftmaxFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, dim: int):
        if _HAS_BI_LOG_SOFTMAX and x.is_cuda:
            out = _bi_log_softmax(x, dim=dim)
        else:
            out = F.log_softmax(x, dim=dim)
        ctx.save_for_backward(out)
        ctx.dim = dim
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (out,) = ctx.saved_tensors
        dim = ctx.dim
        probs = torch.exp(out)
        dx = grad_out - probs * grad_out.sum(dim=dim, keepdim=True)
        return dx, None


def aligned_log_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return _AlignedLogSoftmaxFn.apply(x, dim)


class _AlignedGroupedGemmaRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, group_size: int, eps: float):
        ctx.save_for_backward(x, weight)
        ctx.group_size = group_size
        ctx.eps = eps
        w_c = weight if weight.dtype == x.dtype else weight.to(x.dtype)
        if _HAS_GROUPED_GEMMA_NORM and x.is_cuda and group_size % 512 == 0 and x.dtype in (torch.bfloat16, torch.float16):
            return _grouped_gemma_rmsnorm(x, w_c, group_size, eps)
        in_dtype = x.dtype
        xg = x.float().reshape(*x.shape[:-1], -1, group_size)
        var = xg.square().mean(dim=-1, keepdim=True)
        xn = (xg * torch.rsqrt(var + eps)).flatten(-2)
        return (xn * (1.0 + weight.float())).to(in_dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight = ctx.saved_tensors
        gs, eps = ctx.group_size, ctx.eps
        xf = x.float().reshape(*x.shape[:-1], -1, gs)
        wf = (1.0 + weight.float()).reshape(1, -1, gs)
        while wf.ndim < xf.ndim:
            wf = wf.unsqueeze(0)
        dy = grad_out.float().reshape_as(xf)
        var = xf.square().mean(dim=-1, keepdim=True)
        inv_std = torch.rsqrt(var + eps)
        xhat = xf * inv_std
        dx = dw = None
        if ctx.needs_input_grad[0]:
            dy_w = dy * wf
            c = (dy_w * xhat).mean(dim=-1, keepdim=True)
            dx = ((dy_w - xhat * c) * inv_std).reshape_as(x).to(x.dtype)
        if ctx.needs_input_grad[1]:
            reduce_dims = tuple(range(xf.ndim - 2))
            dw = (dy * xhat).sum(dim=reduce_dims).reshape_as(weight).to(weight.dtype)
        return dx, dw, None, None


def aligned_grouped_gemma_rmsnorm(x: torch.Tensor, weight: torch.Tensor, group_size: int, eps: float) -> torch.Tensor:
    return _AlignedGroupedGemmaRMSNormFn.apply(x, weight, group_size, eps)


class _AlignedGemmaRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float):
        ctx.save_for_backward(x, weight)
        ctx.eps = eps
        w_c = weight if weight.dtype == x.dtype else weight.to(x.dtype)
        if _HAS_GEMMA_RMSNORM and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
            orig_shape = x.shape
            x2d = x.contiguous().reshape(-1, orig_shape[-1])
            out2d = _sgl_gemma_rmsnorm(x2d, w_c.data, eps)
            return out2d.reshape(orig_shape)
        in_dtype = x.dtype
        xf = x.float()
        inv_std = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
        return (xf * inv_std * (1.0 + weight.float())).to(in_dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight = ctx.saved_tensors
        eps = ctx.eps
        xf = x.float()
        dy = grad_out.float()
        inv_std = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
        xhat = xf * inv_std
        dx = dw = None
        if ctx.needs_input_grad[0]:
            dy_w = dy * (1.0 + weight.float())
            c = (dy_w * xhat).mean(dim=-1, keepdim=True)
            dx = ((dy_w - xhat * c) * inv_std).to(x.dtype)
        if ctx.needs_input_grad[1]:
            dw = (dy * xhat).reshape(-1, x.shape[-1]).sum(dim=0).to(weight.dtype)
        return dx, dw, None


def aligned_gemma_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return _AlignedGemmaRMSNormFn.apply(x, weight, eps)


class _AlignedHCCombineFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        block_output: torch.Tensor,
        streams: torch.Tensor,
        normed_streams: torch.Tensor,
        inject_weight: torch.Tensor,
        hc_count: int,
        hidden_size: int,
    ) -> torch.Tensor:
        ctx.save_for_backward(block_output, normed_streams, inject_weight)
        ctx.hc_count = hc_count
        ctx.hidden_size = hidden_size
        orig_shape = streams.shape
        bo2d = block_output.reshape(-1, hidden_size).contiguous()
        st2d = streams.reshape(-1, hc_count * hidden_size).contiguous()
        nm2d = normed_streams.reshape(-1, hc_count * hidden_size).contiguous()
        w_c = inject_weight if inject_weight.dtype == bo2d.dtype else inject_weight.to(bo2d.dtype)
        if _HAS_HC_COMBINE and bo2d.is_cuda and bo2d.dtype in (torch.bfloat16, torch.float16) and st2d.dtype == bo2d.dtype:
            out2d = _sgl_hc_combine(bo2d, st2d, nm2d.to(bo2d.dtype), w_c, hc_count, hidden_size)
            return out2d.reshape(orig_shape)
        inj = 2.0 * torch.sigmoid(aligned_linear(nm2d.to(bo2d.dtype), w_c) / hc_count)
        out2d = (st2d.unflatten(-1, (hc_count, hidden_size)) + bo2d.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
        return out2d.reshape(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        block_output, normed_streams, inject_weight = ctx.saved_tensors
        hc, hs = ctx.hc_count, ctx.hidden_size
        go = grad_out.reshape(-1, hc, hs)
        bo = block_output.reshape(-1, hs)
        nm = normed_streams.reshape(-1, hc * hs)
        nm_c = nm if nm.dtype == bo.dtype else nm.to(bo.dtype)
        w_c = inject_weight if inject_weight.dtype == bo.dtype else inject_weight.to(bo.dtype)
        logits = (_bi_mm(nm_c.contiguous(), w_c.t()) if (_HAS_BI_MM and nm_c.is_cuda) else F.linear(nm_c, w_c))
        sig = torch.sigmoid(logits.float() / hc)
        inj_gate = 2.0 * sig
        d_bo = d_st = d_nm = d_w = None
        if ctx.needs_input_grad[1]:
            d_st = grad_out
        if ctx.needs_input_grad[0]:
            d_bo = (go.float() * inj_gate.unsqueeze(-1)).sum(dim=-2).reshape_as(block_output).to(block_output.dtype)
        if ctx.needs_input_grad[2] or ctx.needs_input_grad[3]:
            d_inj = (go.float() * bo.float().unsqueeze(-2)).sum(dim=-1)
            d_logits = (d_inj * (2.0 / hc) * sig * (1.0 - sig)).to(bo.dtype)
            if ctx.needs_input_grad[2]:
                d_nm2d = _bi_mm(d_logits, w_c) if (_HAS_BI_MM and d_logits.is_cuda) else (d_logits @ w_c)
                d_nm = d_nm2d.reshape_as(normed_streams).to(normed_streams.dtype)
            if ctx.needs_input_grad[3]:
                d_w = (
                    _bi_mm(d_logits.t().contiguous(), nm_c.contiguous())
                    if (_HAS_BI_MM and d_logits.is_cuda)
                    else (d_logits.t() @ nm_c)
                ).to(inject_weight.dtype)
        return d_bo, d_st, d_nm, d_w, None, None


def aligned_hc_combine(
    block_output: torch.Tensor,
    streams: torch.Tensor,
    normed_streams: torch.Tensor,
    inject_weight: torch.Tensor,
    hc_count: int,
    hidden_size: int,
) -> torch.Tensor:
    return _AlignedHCCombineFn.apply(block_output, streams, normed_streams, inject_weight, hc_count, hidden_size)


class _AlignedSiluAndMulFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1]).contiguous()
        inter = orig_shape[-1] // 2
        if _HAS_SILU_MUL and x2d.is_cuda and x2d.dtype in (torch.bfloat16, torch.float16):
            out2d = torch.empty((x2d.shape[0], inter), dtype=x2d.dtype, device=x2d.device)
            _sgl_silu_and_mul(x2d, out2d)
            return out2d.reshape(*orig_shape[:-1], inter)
        g, u = x2d.chunk(2, dim=-1)
        return (F.silu(g) * u).reshape(*orig_shape[:-1], inter)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (x,) = ctx.saved_tensors
        x2d = x.reshape(-1, x.shape[-1])
        dy = grad_out.reshape(-1, x.shape[-1] // 2).float()
        g, u = x2d.float().chunk(2, dim=-1)
        sig = torch.sigmoid(g)
        silu_g = g * sig
        du = (dy * silu_g).to(x.dtype)
        dg = (dy * u * sig * (1.0 + g * (1.0 - sig))).to(x.dtype)
        return torch.cat([dg, du], dim=-1).reshape_as(x)


def aligned_silu_and_mul(x: torch.Tensor) -> torch.Tensor:
    return _AlignedSiluAndMulFn.apply(x)


class _AlignedCausalConv1dFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_ct: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        query_start_loc: torch.Tensor,
        seq_lens_cpu: tuple[int, ...],
        activation: str | None,
    ) -> torch.Tensor:
        ctx.save_for_backward(x_ct, weight, bias, query_start_loc)
        ctx.seq_lens_cpu = seq_lens_cpu
        ctx.activation = activation
        dim, _ = x_ct.shape
        width = weight.shape[1]
        num_seqs = len(seq_lens_cpu)
        w_c = weight if weight.dtype == x_ct.dtype else weight.to(x_ct.dtype)
        b_c = None if bias is None else (bias if bias.dtype == x_ct.dtype else bias.to(x_ct.dtype))
        if _HAS_CONV1D_TRITON and x_ct.is_cuda:
            conv_states = x_ct.new_zeros((num_seqs, dim, width - 1))
            has_init = torch.zeros(num_seqs, dtype=torch.bool, device=x_ct.device)
            cache_idx = torch.arange(num_seqs, dtype=torch.int32, device=x_ct.device)
            return _causal_conv1d_fn_triton(
                x_ct,
                w_c.contiguous(),
                b_c,
                conv_states=conv_states,
                query_start_loc=query_start_loc,
                seq_lens_cpu=list(seq_lens_cpu),
                cache_indices=cache_idx,
                has_initial_state=has_init,
                activation=activation,
            )
        outs = []
        offset = 0
        for sl in seq_lens_cpu:
            seg = x_ct[:, offset : offset + sl].unsqueeze(0)
            y = F.conv1d(F.pad(seg, (width - 1, 0)), w_c.unsqueeze(1), bias=b_c, groups=dim)
            if activation == "silu":
                y = F.silu(y)
            outs.append(y.squeeze(0))
            offset += sl
        return torch.cat(outs, dim=1)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_ct, weight, bias, _ = ctx.saved_tensors
        dim, _ = x_ct.shape
        width = weight.shape[1]
        w_c = (weight if weight.dtype == x_ct.dtype else weight.to(x_ct.dtype)).detach().requires_grad_(
            ctx.needs_input_grad[1]
        )
        b_c = (
            None
            if bias is None
            else (bias if bias.dtype == x_ct.dtype else bias.to(x_ct.dtype)).detach().requires_grad_(
                ctx.needs_input_grad[2]
            )
        )
        dx = torch.zeros_like(x_ct) if ctx.needs_input_grad[0] else None
        dw = torch.zeros_like(w_c) if ctx.needs_input_grad[1] else None
        db = torch.zeros_like(b_c) if (b_c is not None and ctx.needs_input_grad[2]) else None

        offset = 0
        with torch.enable_grad():
            for sl in ctx.seq_lens_cpu:
                seg = x_ct[:, offset : offset + sl].detach().requires_grad_(ctx.needs_input_grad[0])
                y = F.conv1d(F.pad(seg.unsqueeze(0), (width - 1, 0)), w_c.unsqueeze(1), bias=b_c, groups=dim)
                if ctx.activation == "silu":
                    y = F.silu(y)
                y = y.squeeze(0)
                targets = []
                if ctx.needs_input_grad[0]:
                    targets.append(seg)
                if ctx.needs_input_grad[1]:
                    targets.append(w_c)
                if b_c is not None and ctx.needs_input_grad[2]:
                    targets.append(b_c)
                grads = torch.autograd.grad(y, targets, grad_out[:, offset : offset + sl])
                gi = 0
                if ctx.needs_input_grad[0]:
                    dx[:, offset : offset + sl] = grads[gi]
                    gi += 1
                if ctx.needs_input_grad[1]:
                    dw.add_(grads[gi])
                    gi += 1
                if b_c is not None and ctx.needs_input_grad[2]:
                    db.add_(grads[gi])
                offset += sl
        if dw is not None and dw.dtype != weight.dtype:
            dw = dw.to(weight.dtype)
        if db is not None and db.dtype != bias.dtype:
            db = db.to(bias.dtype)
        return dx, dw, db, None, None, None


def aligned_causal_conv1d(
    x_ct: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    query_start_loc: torch.Tensor,
    seq_lens_cpu: tuple[int, ...],
    activation: str | None = "silu",
) -> torch.Tensor:
    return _AlignedCausalConv1dFn.apply(x_ct, weight, bias, query_start_loc, seq_lens_cpu, activation)


class _AlignedGDNGatingFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A_log: torch.Tensor, a_2d: torch.Tensor, b_2d: torch.Tensor, dt_bias: torch.Tensor):
        ctx.save_for_backward(A_log, a_2d, b_2d, dt_bias)
        if _HAS_GDN_GATING and a_2d.is_cuda:
            return _fused_gdn_gating(A_log, a_2d, b_2d, dt_bias)
        g = (-A_log.float().exp() * F.softplus(a_2d.float() + dt_bias.float())).unsqueeze(0)
        beta = torch.sigmoid(b_2d.float()).unsqueeze(0)
        return g, beta

    @staticmethod
    def backward(ctx, grad_g: torch.Tensor, grad_beta: torch.Tensor):
        A_log, a_2d, b_2d, dt_bias = ctx.saved_tensors
        exp_a = A_log.float().exp()
        x = a_2d.float() + dt_bias.float()
        sp = torch.where(x <= 20.0, torch.log1p(torch.exp(x.clamp_max(20.0))), x)
        sp_grad = torch.where(x <= 20.0, torch.sigmoid(x), torch.ones_like(x))
        dg = grad_g.squeeze(0).float()
        db = grad_beta.squeeze(0).float()
        dA_log = (-dg * exp_a * sp).sum(dim=0).to(A_log.dtype) if ctx.needs_input_grad[0] else None
        da_f = -dg * exp_a * sp_grad
        da = da_f.to(a_2d.dtype) if ctx.needs_input_grad[1] else None
        ddt_bias = da_f.sum(dim=0).to(dt_bias.dtype) if ctx.needs_input_grad[3] else None
        sig_b = torch.sigmoid(b_2d.float())
        db_out = (db * sig_b * (1.0 - sig_b)).to(b_2d.dtype) if ctx.needs_input_grad[2] else None
        return dA_log, da, db_out, ddt_bias


def aligned_gdn_gating(
    A_log: torch.Tensor, a_2d: torch.Tensor, b_2d: torch.Tensor, dt_bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return _AlignedGDNGatingFn.apply(A_log, a_2d, b_2d, dt_bias)


class _AlignedChunkGatedDeltaRuleFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float,
        cu_seqlens: torch.Tensor,
        num_seqs: int,
    ) -> torch.Tensor:
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        g = g.contiguous()
        beta = beta.contiguous()
        ctx.save_for_backward(q, k, v, g, beta, cu_seqlens)
        ctx.scale = scale
        if _HAS_CHUNK_GDN and q.is_cuda:
            init_state = torch.zeros((num_seqs, v.shape[2], k.shape[-1], v.shape[-1]), dtype=torch.float32, device=q.device)
            init_idx = torch.arange(num_seqs, dtype=torch.int32, device=q.device)
            out, _, _ = _sgl_chunk_gated_delta_rule(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                scale=scale,
                initial_state=init_state,
                initial_state_indices=init_idx,
                cu_seqlens=cu_seqlens,
                head_first=False,
                use_qk_l2norm_in_kernel=True,
                inplace_update=True,
            )
            return out
        raise RuntimeError("aligned_chunk_gated_delta_rule requires SGLang chunk_gated_delta_rule on CUDA")

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q, k, v, g, beta, cu_seqlens = ctx.saved_tensors
        if not (_HAS_FLA_L2NORM and _HAS_FLA_CHUNK_FWD):
            raise RuntimeError("aligned_chunk_gated_delta_rule backward requires flash-linear-attention")
        q_norm, q_rstd = _fla_l2norm_fwd(q)
        k_norm, k_rstd = _fla_l2norm_fwd(k)
        chunk_indices = _fla_prepare_chunk_indices(cu_seqlens, 64)
        g_cum, _, A, _, _ = _fla_chunk_gdn_fwd(
            q=q_norm,
            k=k_norm,
            v=v,
            g=g,
            beta=beta,
            scale=ctx.scale,
            initial_state=None,
            output_final_state=False,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=64,
        )[:5]
        dq, dk, dv, db, dg, _, _, _ = _fla_chunk_gdn_bwd(
            q=q_norm,
            k=k_norm,
            v=v,
            g=g_cum,
            beta=beta,
            A=A,
            scale=ctx.scale,
            initial_state=None,
            do=grad_out.contiguous(),
            dht=None,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=64,
        )
        dq = _fla_l2norm_bwd(q_norm, q_rstd, dq)
        dk = _fla_l2norm_bwd(k_norm, k_rstd, dk)
        return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), dg.to(g.dtype), db.to(beta.dtype), None, None, None


def aligned_chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    cu_seqlens: torch.Tensor,
    num_seqs: int,
) -> torch.Tensor:
    return _AlignedChunkGatedDeltaRuleFn.apply(q, k, v, g, beta, scale, cu_seqlens, num_seqs)


class _AlignedLayerNormGatedFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x2d: torch.Tensor, weight: torch.Tensor, z2d: torch.Tensor, eps: float) -> torch.Tensor:
        ctx.save_for_backward(x2d, weight, z2d)
        ctx.eps = eps
        w_c = weight if weight.dtype == x2d.dtype else weight.to(x2d.dtype)
        if _HAS_LN_GATED and x2d.is_cuda:
            out, _, _ = _sgl_layer_norm_fwd(
                x2d.contiguous(),
                w_c,
                None,
                eps,
                z=z2d.contiguous(),
                is_rms_norm=True,
                activation="sigmoid",
            )
            return out
        xf = x2d.float()
        rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
        return (xf * rstd * weight.float() * torch.sigmoid(z2d.float())).to(x2d.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d, weight, z2d = ctx.saved_tensors
        eps = ctx.eps
        xf = x2d.float()
        zf = z2d.float()
        wf = weight.float()
        dy = grad_out.float()
        rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
        xhat = xf * rstd
        sig_z = torch.sigmoid(zf)
        dx = dw = dz = None
        if ctx.needs_input_grad[0]:
            dy_wz = dy * sig_z * wf
            c = (dy_wz * xhat).mean(dim=-1, keepdim=True)
            dx = ((dy_wz - xhat * c) * rstd).to(x2d.dtype)
        if ctx.needs_input_grad[1]:
            dw = (dy * sig_z * xhat).sum(dim=0).to(weight.dtype)
        if ctx.needs_input_grad[2]:
            dz = (dy * xhat * wf * sig_z * (1.0 - sig_z)).to(z2d.dtype)
        return dx, dw, dz, None


def aligned_layer_norm_gated(x2d: torch.Tensor, weight: torch.Tensor, z2d: torch.Tensor, eps: float) -> torch.Tensor:
    return _AlignedLayerNormGatedFn.apply(x2d, weight, z2d, eps)


class _AlignedFusedQKRMSNormRopeGateFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_gate: torch.Tensor,
        k: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        positions: torch.Tensor,
        eps: float,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rotary_dim: int,
        has_gate: bool,
        mrope_axis_map: torch.Tensor | None,
    ):
        ctx.save_for_backward(q_gate, k, q_weight, k_weight, cos_sin_cache, positions, mrope_axis_map)
        ctx.eps = eps
        ctx.num_q_heads = num_q_heads
        ctx.num_kv_heads = num_kv_heads
        ctx.head_dim = head_dim
        ctx.rotary_dim = rotary_dim
        ctx.has_gate = has_gate
        q_out, k_out, gate_out = _fused_qk_gemma_rmsnorm_rope_gate(
            q_gate,
            k,
            q_weight.data,
            k_weight.data,
            cos_sin_cache,
            positions,
            eps,
            num_q_heads,
            num_kv_heads,
            head_dim,
            rotary_dim,
            has_gate=has_gate,
            mrope_axis_map=mrope_axis_map,
        )
        return q_out, k_out, gate_out

    @staticmethod
    def _norm_rope_bwd(
        x_heads: torch.Tensor,
        w: torch.Tensor,
        dy_heads: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
        rotary_dim: int,
        need_dx: bool,
        need_dw: bool,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        half_r = rotary_dim // 2
        xf = x_heads.float()
        wf = 1.0 + w.float()
        inv_rms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
        xhat = xf * inv_rms

        dy_f = dy_heads.float()
        dy1 = dy_f[..., :half_r]
        dy2 = dy_f[..., half_r:rotary_dim]
        cos_e = cos.unsqueeze(1)
        sin_e = sin.unsqueeze(1)
        dxnorm_r1 = dy1 * cos_e + dy2 * sin_e
        dxnorm_r2 = -dy1 * sin_e + dy2 * cos_e
        if rotary_dim < x_heads.shape[-1]:
            dxnorm = torch.cat([dxnorm_r1, dxnorm_r2, dy_f[..., rotary_dim:]], dim=-1)
        else:
            dxnorm = torch.cat([dxnorm_r1, dxnorm_r2], dim=-1)

        dx = dw = None
        if need_dx:
            dy_w = dxnorm * wf
            c = (dy_w * xhat).mean(dim=-1, keepdim=True)
            dx = ((dy_w - xhat * c) * inv_rms).to(x_heads.dtype)
        if need_dw:
            dw = (dxnorm * xhat).sum(dim=(0, 1)).to(w.dtype)
        return dx, dw

    @staticmethod
    def backward(ctx, grad_q: torch.Tensor, grad_k: torch.Tensor, grad_gate: torch.Tensor | None):
        q_gate, k, q_weight, k_weight, cos_sin_cache, positions, mrope_axis_map = ctx.saved_tensors
        T = q_gate.shape[0]
        hq, hkv, hd, rd = ctx.num_q_heads, ctx.num_kv_heads, ctx.head_dim, ctx.rotary_dim
        half_r = rd // 2

        if positions.dim() == 2:
            pos_flat = positions[mrope_axis_map.long(), torch.arange(T, device=positions.device).unsqueeze(0)].t()
            # positions[axis, T] -> gather per-lane cos/sin
            cs = cos_sin_cache[positions.long()]  # [3, T, rd]
            cos = cs[mrope_axis_map.long(), torch.arange(T, device=positions.device).unsqueeze(1), torch.arange(half_r, device=positions.device).unsqueeze(0)].float()
            sin = cs[mrope_axis_map.long(), torch.arange(T, device=positions.device).unsqueeze(1), half_r + torch.arange(half_r, device=positions.device).unsqueeze(0)].float()
        else:
            cs = cos_sin_cache[positions.long()]  # [T, rd]
            cos = cs[:, :half_r].float()
            sin = cs[:, half_r:rd].float()

        if ctx.has_gate:
            q_heads = q_gate.view(T, hq, 2, hd)[:, :, 0, :]
        else:
            q_heads = q_gate.view(T, hq, hd)

        dq_in, dqw = _AlignedFusedQKRMSNormRopeGateFn._norm_rope_bwd(
            q_heads, q_weight, grad_q.view(T, hq, hd), cos, sin, ctx.eps, rd,
            ctx.needs_input_grad[0], ctx.needs_input_grad[2],
        )
        dk_in, dkw = _AlignedFusedQKRMSNormRopeGateFn._norm_rope_bwd(
            k.view(T, hkv, hd), k_weight, grad_k.view(T, hkv, hd), cos, sin, ctx.eps, rd,
            ctx.needs_input_grad[1], ctx.needs_input_grad[3],
        )

        dq_gate = None
        if ctx.needs_input_grad[0]:
            if ctx.has_gate:
                d_gate = grad_gate.view(T, hq, hd) if grad_gate is not None else torch.zeros_like(dq_in)
                dq_gate = torch.stack([dq_in, d_gate], dim=2).reshape(T, hq * 2 * hd)
            else:
                dq_gate = dq_in.reshape(T, hq * hd)
        dk_out = dk_in.reshape(T, hkv * hd) if dk_in is not None else None
        return dq_gate, dk_out, dqw, dkw, None, None, None, None, None, None, None, None, None


def aligned_fused_qk_gemma_rmsnorm_rope_gate(
    q_gate: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    eps: float,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    has_gate: bool = True,
    mrope_axis_map: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    return _AlignedFusedQKRMSNormRopeGateFn.apply(
        q_gate, k, q_weight, k_weight, cos_sin_cache, positions,
        eps, num_q_heads, num_kv_heads, head_dim, rotary_dim, has_gate, mrope_axis_map,
    )


class _AlignedKVFP4QuantSTEFn(torch.autograd.Function):
    """QSA KV per-16 E4M3/E2M1 fake-quantization with Straight-Through Estimator backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, head_dim: int) -> torch.Tensor:
        orig_shape = x.shape
        x_3d = x.reshape(-1, x.shape[-2] if x.ndim >= 3 else x.shape[-1] // head_dim, head_dim).contiguous()
        if _HAS_FP4_FQ and x_3d.is_cuda:
            out_3d = _rope_tail_fake_quant_fp4(x_3d, None, 0, compressed_kv=True)
            return out_3d.reshape(orig_shape)
        return x

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        return grad_out, None


def aligned_kv_fp4_quant(x: torch.Tensor, head_dim: int) -> torch.Tensor:
    return _AlignedKVFP4QuantSTEFn.apply(x, head_dim)


@torch.no_grad()
def aligned_qsa_index_prep_q_and_raw_k(
    qk_proj: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    axis_map: torch.Tensor,
    q_weight: torch.Tensor,
    num_q_heads: int,
    rotary_dim: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run SGLang's fused index-Q norm+RoPE and raw-K/pos capture."""
    T = qk_proj.shape[0]
    head_dim = q_weight.shape[0]
    cache_loc = torch.arange(T, dtype=torch.int64, device=qk_proj.device)
    key_buf = torch.empty((T, head_dim), dtype=qk_proj.dtype, device=qk_proj.device)
    rope_pos_buf = torch.empty((T, 3), dtype=torch.int64, device=qk_proj.device)
    w_c = q_weight.data if q_weight.dtype == qk_proj.dtype else q_weight.data.to(qk_proj.dtype)
    q_out = _qsa_index_q_norm_rope_store(
        qk_proj.contiguous(),
        positions.long(),
        cos_sin_cache,
        axis_map.to(torch.int32),
        w_c,
        cache_loc,
        key_buf,
        rope_pos_buf,
        num_q_heads,
        rotary_dim,
        eps,
        True,
        q_heads_padded=num_q_heads,
        out_dtype=qk_proj.dtype,
    )
    return q_out, key_buf, rope_pos_buf


@torch.no_grad()
def aligned_qsa_index_compress_k(
    key_buf: torch.Tensor,
    rope_pos_buf: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    axis_map: torch.Tensor,
    k_weight: torch.Tensor,
    compress_ratio: int,
    rotary_dim: int,
    eps: float,
) -> torch.Tensor:
    """Run SGLang's fused index-K group compress + norm + RoPE."""
    T, head_dim = key_buf.shape
    num_groups = T // compress_ratio
    if num_groups == 0:
        return key_buf.new_empty((0, 1, head_dim))
    group_locs = torch.arange(num_groups * compress_ratio, dtype=torch.int32, device=key_buf.device).view(
        num_groups, compress_ratio
    )
    write_locs = torch.arange(num_groups, dtype=torch.int32, device=key_buf.device)
    comp_k = torch.empty((num_groups, head_dim), dtype=key_buf.dtype, device=key_buf.device)
    w_c = k_weight.data if k_weight.dtype == key_buf.dtype else k_weight.data.to(key_buf.dtype)
    _qsa_index_k_compress_store(
        key_buf.contiguous(),
        group_locs,
        rope_pos_buf,
        cos_sin_cache,
        axis_map.to(torch.int32),
        w_c,
        write_locs,
        comp_k,
        compress_ratio,
        rotary_dim,
        eps,
        True,
    )
    return comp_k.unsqueeze(1)


@torch.no_grad()
def aligned_qsa_index_select(
    index_queries: torch.Tensor,
    compressed_keys: torch.Tensor,
    sequence_lengths: torch.Tensor,
    *,
    token_budget: int,
    compress_ratio: int,
    query_position_offset: int = 0,
    global_sequence_length: int | None = None,
) -> torch.Tensor:
    """Select QSA top-k token IDs using SGLang's exact MQA + fast_topk + expand kernels."""
    batch_size, query_seq_len, num_heads, head_dim = index_queries.shape
    final_width = token_budget + compress_ratio - 1
    block_budget = token_budget // compress_ratio
    out = torch.full((batch_size, query_seq_len, final_width), -1, dtype=torch.int32, device=index_queries.device)
    if global_sequence_length is None:
        global_sequence_length = query_seq_len

    lengths = [int(v) for v in sequence_lengths.tolist()]
    for b, logical_len in enumerate(lengths):
        local_valid = min(max(logical_len - query_position_offset, 0), query_seq_len)
        if local_valid == 0:
            continue
        avail_blocks = logical_len // compress_ratio
        pos_b = torch.arange(
            query_position_offset, query_position_offset + local_valid, dtype=torch.int32, device=index_queries.device
        )
        if avail_blocks == 0:
            # All visible positions are in the causal tail (< compress_ratio)
            tail_offs = torch.arange(final_width, dtype=torch.int32, device=index_queries.device).unsqueeze(0)
            tok_idx = torch.where(tail_offs <= pos_b.unsqueeze(1), tail_offs, -1)
            out[b, :local_valid] = tok_idx
            continue
        q_b = index_queries[b, :local_valid].contiguous()
        k_b = compressed_keys[b, :avail_blocks].contiguous()
        row_starts = torch.zeros(local_valid, dtype=torch.int32, device=index_queries.device)
        row_ends = torch.div(pos_b + 1, compress_ratio, rounding_mode="floor")
        logits = _qsa_mqa_prefill_relative(q_b, k_b, row_starts, row_ends, avail_blocks)
        with _bi_ctx():
            blk_idx = _qsa_fast_topk(logits, row_starts, row_ends - row_starts, topk=block_budget)
        seq_lens_rows = torch.full((local_valid,), logical_len, dtype=torch.int32, device=index_queries.device)
        tok_idx = _expand_qsa_block_indices(
            blk_idx, pos_b, seq_lens_rows, compress_ratio=compress_ratio, token_topk=token_budget
        )
        out[b, :local_valid, : tok_idx.shape[1]] = tok_idx
    return out


class _AlignedSparseGQAFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        indices: torch.Tensor,
        cu_q: torch.Tensor,
        cu_k: torch.Tensor,
        kv_lens: torch.Tensor,
        scale: float,
        max_q: int,
        is_cp: bool,
    ) -> torch.Tensor:
        q_c = q.contiguous()
        k_c = k.contiguous()
        v_c = v.contiguous()
        idx_c = indices.to(torch.int32).contiguous()
        with _bi_ctx():
            if not is_cp and q_c.shape[0] == k_c.shape[0]:
                out = _sparse_gqa_fwd_interface_triton(q_c, k_c, v_c, max_q, idx_c, cu_q, scale)
            else:
                out = _sparse_gqa_fwd_interface_triton_ck(q_c, k_c, v_c, idx_c, cu_q, cu_k, kv_lens, scale, max_q=max_q)
        has_valid = (idx_c >= 0).any(dim=-1)
        if not bool(has_valid.all()):
            out = torch.where(has_valid[:, None, None], out, 0.0)
        ctx.save_for_backward(q_c, k_c, v_c, out, idx_c, cu_q, cu_k)
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q, k, v, out, idx, cu_q, cu_k = ctx.saved_tensors
        scale = ctx.scale
        hq, hkv, hd = q.shape[1], k.shape[1], q.shape[2]
        group_size = hq // hkv
        dq = torch.zeros_like(q) if ctx.needs_input_grad[0] else None
        dk = torch.zeros_like(k, dtype=torch.float32) if ctx.needs_input_grad[1] else None
        dv = torch.zeros_like(v, dtype=torch.float32) if ctx.needs_input_grad[2] else None
        cu_q_list = cu_q.tolist()
        cu_k_list = cu_k.tolist()
        chunk_q = 16

        for bi in range(len(cu_q_list) - 1):
            qs, qe = cu_q_list[bi], cu_q_list[bi + 1]
            ks = cu_k_list[bi]
            q_len = qe - qs
            if q_len == 0:
                continue
            k_seg = k[ks : cu_k_list[bi + 1]].float()
            v_seg = v[ks : cu_k_list[bi + 1]].float()
            for cs in range(0, q_len, chunk_q):
                ce = min(cs + chunk_q, q_len)
                c_ids = idx[qs + cs : qs + ce].long()  # [C, topk]
                valid = c_ids >= 0
                safe_ids = c_ids.clamp_min(0)
                k_g = k_seg[safe_ids].permute(0, 2, 1, 3)  # [C, Hkv, topk, D]
                v_g = v_seg[safe_ids].permute(0, 2, 1, 3)  # [C, Hkv, topk, D]
                q_c = q[qs + cs : qs + ce].view(ce - cs, hkv, group_size, hd).float()
                do_c = grad_out[qs + cs : qs + ce].view(ce - cs, hkv, group_size, hd).float()
                o_c = out[qs + cs : qs + ce].view(ce - cs, hkv, group_size, hd).float()

                scores = torch.einsum("qhgd,qhkd->qhgk", q_c, k_g) * scale
                s_valid = valid[:, None, None, :]
                scores = scores.masked_fill(~s_valid, -torch.inf)
                has_tok = valid.any(dim=-1)[:, None, None, None]
                scores = torch.where(has_tok, scores, torch.zeros_like(scores))
                probs = torch.softmax(scores, dim=-1).masked_fill(~s_valid, 0.0)

                if dq is not None:
                    dp = torch.einsum("qhgd,qhkd->qhgk", do_c, v_g)
                    delta = (do_c * o_c).sum(dim=-1, keepdim=True)
                    ds = probs * (dp - delta) * scale
                    dq[qs + cs : qs + ce] = torch.einsum("qhgk,qhkd->qhgd", ds, k_g).reshape(ce - cs, hq, hd).to(q.dtype)
                if dk is not None:
                    if dq is None:
                        dp = torch.einsum("qhgd,qhkd->qhgk", do_c, v_g)
                        delta = (do_c * o_c).sum(dim=-1, keepdim=True)
                        ds = probs * (dp - delta) * scale
                    dk_g = torch.einsum("qhgk,qhgd->qhkd", ds, q_c).permute(0, 2, 1, 3)
                    dk_masked = dk_g * valid[:, :, None, None].to(dk_g.dtype)
                    dk[ks : cu_k_list[bi + 1]].index_add_(0, safe_ids.reshape(-1), dk_masked.reshape(-1, hkv, hd))
                if dv is not None:
                    dv_g = torch.einsum("qhgk,qhgd->qhkd", probs, do_c).permute(0, 2, 1, 3)
                    dv_masked = dv_g * valid[:, :, None, None].to(dv_g.dtype)
                    dv[ks : cu_k_list[bi + 1]].index_add_(0, safe_ids.reshape(-1), dv_masked.reshape(-1, hkv, hd))

        return (
            dq,
            dk.to(k.dtype) if dk is not None else None,
            dv.to(v.dtype) if dv is not None else None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def aligned_sparse_gqa_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    kv_lens: torch.Tensor,
    scale: float,
    max_q: int,
    is_cp: bool = False,
) -> torch.Tensor:
    return _AlignedSparseGQAFn.apply(q, k, v, indices, cu_q, cu_k, kv_lens, scale, max_q, is_cp)


class _AlignedFusedSigmoidMulFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(attn_out, gate)
        if _HAS_FUSED_SIGMOID_MUL and attn_out.is_cuda:
            return _sgl_fused_sigmoid_mul(attn_out.clone(), gate, inplace=False)
        return attn_out * torch.sigmoid(gate.reshape_as(attn_out))

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        attn_out, gate = ctx.saved_tensors
        g2d = gate.reshape_as(attn_out).float()
        sig = torch.sigmoid(g2d)
        dy = grad_out.float()
        d_attn = (dy * sig).to(attn_out.dtype) if ctx.needs_input_grad[0] else None
        d_gate = (dy * attn_out.float() * sig * (1.0 - sig)).reshape_as(gate).to(gate.dtype) if ctx.needs_input_grad[1] else None
        return d_attn, d_gate


def aligned_fused_sigmoid_mul(attn_out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return _AlignedFusedSigmoidMulFn.apply(attn_out, gate)


class _AlignedMoEGateFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x2d: torch.Tensor, gate_weight: torch.Tensor, topk: int) -> tuple[torch.Tensor, torch.Tensor]:
        w_c = gate_weight if gate_weight.dtype == x2d.dtype else gate_weight.to(x2d.dtype)
        logits = _bi_mm(x2d, w_c.t()) if (_HAS_BI_MM and x2d.is_cuda) else F.linear(x2d, w_c)
        if _HAS_MOE_FUSED_GATE and x2d.is_cuda:
            topk_w, topk_i = _sgl_moe_fused_gate(logits, None, topk, scoring_func="softmax", renormalize=True)
        else:
            probs = torch.softmax(logits.float(), dim=-1)
            topk_w, topk_i = torch.topk(probs, k=topk, dim=-1)
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
            topk_i = topk_i.to(torch.int32)
        ctx.save_for_backward(x2d, gate_weight, logits, topk_w, topk_i)
        ctx.mark_non_differentiable(topk_i)
        return topk_w, topk_i

    @staticmethod
    def backward(ctx, grad_topk_w: torch.Tensor, _grad_topk_i: torch.Tensor | None):
        x2d, gate_weight, logits, topk_w, topk_i = ctx.saved_tensors
        dx = dw = None
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            probs = torch.softmax(logits.float(), dim=-1)
            p_sel = probs.gather(1, topk_i.long())
            s_sel = p_sel.sum(dim=-1, keepdim=True)
            g_w = grad_topk_w.float()
            dot_gw = (g_w * topk_w.float()).sum(dim=-1, keepdim=True)
            dp_sel = (g_w - dot_gw) / s_sel
            dp = torch.zeros_like(probs).scatter_add_(1, topk_i.long(), dp_sel)
            dot_p = (dp * probs).sum(dim=-1, keepdim=True)
            d_logits = (probs * (dp - dot_p)).to(x2d.dtype)
            if ctx.needs_input_grad[0]:
                w_c = gate_weight if gate_weight.dtype == d_logits.dtype else gate_weight.to(d_logits.dtype)
                dx = _bi_mm(d_logits, w_c) if (_HAS_BI_MM and d_logits.is_cuda) else (d_logits @ w_c)
                if dx.dtype != x2d.dtype:
                    dx = dx.to(x2d.dtype)
            if ctx.needs_input_grad[1]:
                dw = (
                    _bi_mm(d_logits.t().contiguous(), x2d)
                    if (_HAS_BI_MM and d_logits.is_cuda)
                    else (d_logits.t() @ x2d)
                ).to(gate_weight.dtype)
        return dx, dw, None


def aligned_moe_gate(x2d: torch.Tensor, gate_weight: torch.Tensor, topk: int) -> tuple[torch.Tensor, torch.Tensor]:
    return _AlignedMoEGateFn.apply(x2d, gate_weight, topk)


@triton.jit
def _moe_combine_fma_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    m = h < H
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for k in tl.static_range(TOPK):
        wk = tl.load(w_ptr + t * TOPK + k).to(tl.float32)
        vk = tl.load(x_ptr + (t * TOPK + k) * H + h, mask=m, other=0.0).to(tl.float32)
        acc = tl.fma(vk, wk, acc)
    tl.store(out_ptr + t * H + h, acc.to(out_ptr.dtype.element_ty), mask=m)


def aligned_moe_combine_fma(x_topk: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
    """Combine [T, TOPK, H] expert outputs in canonical topk=0..TOPK-1 FMA order matching DeepEP LL."""
    T, TOPK, H = x_topk.shape
    out = torch.empty((T, H), dtype=x_topk.dtype, device=x_topk.device)
    if T == 0:
        return out
    block_h = 256
    _moe_combine_fma_kernel[(T, triton.cdiv(H, block_h))](
        x_topk.contiguous(),
        topk_weights.contiguous(),
        out,
        H=H,
        TOPK=TOPK,
        BLOCK_H=block_h,
    )
    return out


class _AlignedMoERoutedFn(torch.autograd.Function):
    """Exact DeepGEMM-masked + FMA-combine routed MoE supporting arbitrary ep_size >= 1."""

    _M_CHUNK = 512

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        token_mask: torch.Tensor,
        topk_w: torch.Tensor,
        topk_i: torch.Tensor,
        gate_and_up_projs: torch.Tensor,
        down_projs: torch.Tensor,
        ep_group: dist.ProcessGroup | None,
        ep_size: int,
        ep_rank: int,
    ) -> torch.Tensor:
        T, H = x.shape
        K = topk_i.shape[1]
        n_local_experts = gate_and_up_projs.shape[0]
        inter_dim = down_projs.shape[1]
        device = x.device
        dtype = x.dtype

        valid_mask_2d = token_mask.unsqueeze(-1).expand(T, K)
        valid_flat = valid_mask_2d.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
        t_valid = torch.div(valid_flat, K, rounding_mode="floor")
        k_valid = valid_flat % K
        e_valid = topk_i.reshape(-1)[valid_flat].long()

        if ep_size > 1:
            dest_rank = torch.div(e_valid, n_local_experts, rounding_mode="floor")
            dest_sort = torch.argsort(dest_rank, stable=True)
            t_sorted = t_valid[dest_sort]
            k_sorted = k_valid[dest_sort]
            local_e_send = (e_valid[dest_sort] % n_local_experts).to(torch.int32)
            x_send = x[t_sorted].contiguous()

            send_counts = torch.zeros(ep_size, dtype=torch.int64, device=device).scatter_add_(
                0, dest_rank[dest_sort], torch.ones_like(dest_rank, dtype=torch.int64)
            )
            gathered_counts = send_counts.new_empty(ep_size * ep_size)
            dist.all_gather_into_tensor(gathered_counts, send_counts, group=ep_group)
            count_mat = gathered_counts.view(ep_size, ep_size).cpu()
            send_splits = [int(v) for v in count_mat[ep_rank].tolist()]
            recv_splits = [int(v) for v in count_mat[:, ep_rank].tolist()]
            n_recv = sum(recv_splits)

            x_recv = torch.empty((n_recv, H), dtype=dtype, device=device)
            local_e_recv = torch.empty((n_recv,), dtype=torch.int32, device=device)
            dist.all_to_all_single(x_recv, x_send, output_split_sizes=recv_splits, input_split_sizes=send_splits, group=ep_group)
            dist.all_to_all_single(
                local_e_recv, local_e_send, output_split_sizes=recv_splits, input_split_sizes=send_splits, group=ep_group
            )
        else:
            t_sorted = t_valid
            k_sorted = k_valid
            local_e_recv = e_valid.to(torch.int32)
            x_recv = x[t_sorted].contiguous()
            n_recv = x_recv.shape[0]
            send_splits = recv_splits = [n_recv]

        sort_local = torch.argsort(local_e_recv.long(), stable=True)
        local_e_sorted = local_e_recv[sort_local].long()
        x_grouped = x_recv[sort_local].contiguous()

        masked_m = torch.zeros((n_local_experts,), dtype=torch.int32, device=device)
        if n_recv > 0:
            masked_m.scatter_add_(0, local_e_sorted, torch.ones_like(local_e_sorted, dtype=torch.int32))
            exp_offs = torch.cat([masked_m.new_zeros(1), masked_m.cumsum(0)[:-1]])
            row_in_exp = torch.arange(n_recv, device=device, dtype=torch.int32) - exp_offs[local_e_sorted]
            max_m_actual = int(masked_m.max().item())
            total_padded_m = max(64, ((max_m_actual + 63) // 64) * 64)

            w13 = gate_and_up_projs.to(dtype).transpose(-1, -2).contiguous()
            w2 = down_projs.to(dtype).transpose(-1, -2).contiguous()
            # DeepGEMM m_grouped_bf16_gemm_nt_masked selects a non-deterministic/corrupt
            # schedule for expected_m > 64 on sparse masked_m layouts; <= 64 stays bitwise exact.
            expected_m = min(64, max(1, (n_recv + n_local_experts - 1) // n_local_experts))
            down_grouped = torch.empty((n_recv, H), dtype=dtype, device=device)

            for s in range(0, total_padded_m, _AlignedMoERoutedFn._M_CHUNK):
                chunk_m = min(_AlignedMoERoutedFn._M_CHUNK, total_padded_m - s)
                mc = (masked_m - s).clamp(0, chunk_m).to(torch.int32)
                masked_x = torch.zeros((n_local_experts, chunk_m, H), dtype=dtype, device=device)
                if s == 0 and total_padded_m <= _AlignedMoERoutedFn._M_CHUNK:
                    e_sel = local_e_sorted
                    r_sel = row_in_exp.long()
                    masked_x[e_sel, r_sel] = x_grouped
                else:
                    sel_idx = ((row_in_exp >= s) & (row_in_exp < s + chunk_m)).nonzero(as_tuple=False).squeeze(-1)
                    e_sel = local_e_sorted[sel_idx]
                    r_sel = (row_in_exp[sel_idx] - s).long()
                    masked_x[e_sel, r_sel] = x_grouped[sel_idx]

                gateup_out = torch.empty((n_local_experts, chunk_m, 2 * inter_dim), dtype=dtype, device=device)
                _deep_gemm(masked_x, w13, gateup_out, mc, expected_m)
                down_in = torch.empty((n_local_experts, chunk_m, inter_dim), dtype=dtype, device=device)
                _silu_and_mul_masked_fwd(gateup_out, down_in, mc)
                down_out = torch.empty((n_local_experts, chunk_m, H), dtype=dtype, device=device)
                _deep_gemm(down_in, w2, down_out, mc, expected_m)
                if s == 0 and total_padded_m <= _AlignedMoERoutedFn._M_CHUNK:
                    down_grouped = down_out[e_sel, r_sel]
                else:
                    down_grouped[sel_idx] = down_out[e_sel, r_sel]

            down_recv = torch.empty_like(down_grouped)
            down_recv[sort_local] = down_grouped
        else:
            down_recv = torch.empty((0, H), dtype=dtype, device=device)

        if ep_size > 1:
            down_back = torch.empty((len(t_sorted), H), dtype=dtype, device=device)
            dist.all_to_all_single(
                down_back, down_recv, output_split_sizes=send_splits, input_split_sizes=recv_splits, group=ep_group
            )
        else:
            down_back = down_recv

        y_slots = torch.zeros((T, K, H), dtype=dtype, device=device)
        if len(t_sorted) > 0:
            y_slots[t_sorted, k_sorted] = down_back
        out = aligned_moe_combine_fma(y_slots, topk_w)

        offs = masked_m.cumsum(0).to(torch.int32)
        ctx.save_for_backward(
            x, x_grouped, offs, sort_local, topk_w, y_slots, gate_and_up_projs, down_projs, t_sorted, k_sorted
        )
        ctx.ep_group = ep_group
        ctx.ep_size = ep_size
        ctx.send_splits = send_splits
        ctx.recv_splits = recv_splits
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (
            x,
            x_grouped,
            offs,
            sort_local,
            topk_w,
            y_slots,
            gate_and_up_projs,
            down_projs,
            t_sorted,
            k_sorted,
        ) = ctx.saved_tensors
        dtype = x.dtype
        n_recv = x_grouped.shape[0]
        H = x.shape[1]

        d_topk_w = None
        if ctx.needs_input_grad[2]:
            d_topk_w = (grad_out.unsqueeze(1).float() * y_slots.float()).sum(dim=-1).to(topk_w.dtype)

        d_y_slots = (grad_out.unsqueeze(1).float() * topk_w.unsqueeze(-1).float()).to(dtype)
        d_slots_send = d_y_slots[t_sorted, k_sorted].contiguous() if len(t_sorted) > 0 else torch.empty((0, H), dtype=dtype, device=x.device)

        if ctx.ep_size > 1:
            d_down_recv = torch.empty((n_recv, H), dtype=dtype, device=x.device)
            dist.all_to_all_single(
                d_down_recv,
                d_slots_send,
                output_split_sizes=ctx.recv_splits,
                input_split_sizes=ctx.send_splits,
                group=ctx.ep_group,
            )
        else:
            d_down_recv = d_slots_send

        d_gate_up_projs = torch.zeros_like(gate_and_up_projs) if ctx.needs_input_grad[4] else None
        d_down_projs = torch.zeros_like(down_projs) if ctx.needs_input_grad[5] else None
        if n_recv > 0:
            d_down_grouped = d_down_recv[sort_local].contiguous()
            w13_t = gate_and_up_projs.to(dtype)
            w2_t = down_projs.to(dtype)
            gate_up = torch._grouped_mm(x_grouped, w13_t, offs=offs)
            g_part, u_part = gate_up.chunk(2, dim=-1)
            gf = g_part.float()
            uf = u_part.float()
            sig_g = torch.sigmoid(gf)
            silu_g = gf * sig_g
            act = (silu_g * uf).to(dtype)
            if d_down_projs is not None:
                d_down_projs.copy_(torch._grouped_mm(act.t(), d_down_grouped, offs=offs).to(down_projs.dtype))
            d_act = torch._grouped_mm(d_down_grouped, w2_t.transpose(-1, -2), offs=offs).float()
            du = (d_act * silu_g).to(dtype)
            dg = (d_act * uf * sig_g * (1.0 + gf * (1.0 - sig_g))).to(dtype)
            d_gate_up = torch.cat([dg, du], dim=-1)
            if d_gate_up_projs is not None:
                d_gate_up_projs.copy_(torch._grouped_mm(x_grouped.t(), d_gate_up, offs=offs).to(gate_and_up_projs.dtype))
            d_x_grouped = torch._grouped_mm(d_gate_up, w13_t.transpose(-1, -2), offs=offs)
            d_x_recv = torch.empty_like(d_x_grouped)
            d_x_recv[sort_local] = d_x_grouped
        else:
            d_x_recv = torch.empty((0, H), dtype=dtype, device=x.device)

        dx = None
        if ctx.needs_input_grad[0]:
            if ctx.ep_size > 1:
                d_x_send = torch.empty((len(t_sorted), H), dtype=dtype, device=x.device)
                dist.all_to_all_single(
                    d_x_send,
                    d_x_recv,
                    output_split_sizes=ctx.send_splits,
                    input_split_sizes=ctx.recv_splits,
                    group=ctx.ep_group,
                )
            else:
                d_x_send = d_x_recv
            dx = torch.zeros_like(x)
            if len(t_sorted) > 0:
                dx.index_add_(0, t_sorted, d_x_send)

        return dx, None, d_topk_w, None, d_gate_up_projs, d_down_projs, None, None, None


def aligned_moe_routed(
    x: torch.Tensor,
    token_mask: torch.Tensor,
    topk_w: torch.Tensor,
    topk_i: torch.Tensor,
    gate_and_up_projs: torch.Tensor,
    down_projs: torch.Tensor,
    ep_group: dist.ProcessGroup | None = None,
    ep_size: int = 1,
    ep_rank: int = 0,
) -> torch.Tensor:
    return _AlignedMoERoutedFn.apply(
        x, token_mask, topk_w, topk_i, gate_and_up_projs, down_projs, ep_group, ep_size, ep_rank
    )


_SGLANG_ROPE_CACHE: dict[tuple[Any, ...], Any] = {}


def get_sglang_cuda_rope(config: Any, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> Any:
    """Build and cache SGLang MRotaryEmbedding on ``device`` so cos_sin_cache matches bitwise."""
    if not _HAS_GET_ROPE:
        raise RuntimeError("BackendConfig.aligned_mode=True requires sglang.srt.layers.rotary_embedding.get_rope")
    head_dim = int(getattr(config, "head_dim"))
    max_pos = int(getattr(config, "max_position_embeddings"))
    rope_params = getattr(config, "rope_parameters", None) or {}
    rope_theta = float(rope_params.get("rope_theta", getattr(config, "rope_theta", 10000000)))
    partial_rotary_factor = float(
        rope_params.get("partial_rotary_factor", getattr(config, "partial_rotary_factor", 1.0))
    )
    mrope_section = tuple(rope_params.get("mrope_section", ())) if "mrope_section" in rope_params else None
    mrope_interleaved = bool(rope_params.get("mrope_interleaved", False))
    rope_scaling = (
        {
            "rope_type": rope_params.get("rope_type", "default"),
            "mrope_section": list(mrope_section),
            "mrope_interleaved": mrope_interleaved,
        }
        if mrope_section
        else None
    )
    key = (str(device), head_dim, max_pos, rope_theta, partial_rotary_factor, mrope_section, mrope_interleaved, dtype)
    cached = _SGLANG_ROPE_CACHE.get(key)
    if cached is not None:
        return cached
    with torch.device(device):
        rope = _sgl_get_rope(
            head_size=head_dim,
            rotary_dim=head_dim,
            max_position=max_pos,
            rope_scaling=rope_scaling,
            base=rope_theta,
            partial_rotary_factor=partial_rotary_factor,
            is_neox_style=True,
            dtype=dtype,
        )
    _SGLANG_ROPE_CACHE[key] = rope
    return rope


def has_aligned_sglang_ops() -> bool:
    return bool(
        _HAS_BI_MM
        and _HAS_GROUPED_GEMMA_NORM
        and _HAS_GEMMA_RMSNORM
        and _HAS_HC_COMBINE
        and _HAS_CONV1D_TRITON
        and _HAS_GDN_GATING
        and _HAS_CHUNK_GDN
        and _HAS_LN_GATED
        and _HAS_FUSED_QK_ROPE_GATE
        and _HAS_FP4_FQ
        and _HAS_QSA_MQA
        and _HAS_QSA_TOPK
        and _HAS_QSA_EXPAND
        and _HAS_QSA_TRITON
        and _HAS_QSA_TRITON_CK
        and _HAS_FUSED_SIGMOID_MUL
        and _HAS_SILU_MUL
        and _HAS_MOE_FUSED_GATE
        and _HAS_SILU_MASKED
        and _HAS_DEEPGEMM
        and _HAS_GET_ROPE
    )


