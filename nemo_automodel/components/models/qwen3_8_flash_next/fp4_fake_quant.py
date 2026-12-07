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

"""FP4 compressed-KV fake quantization (per-16 E4M3 scale, E2M1 grid, STE backward)."""

from __future__ import annotations

import torch

FP8_MAX = 448.0
FP4_MAX = 6.0
COMPRESSED_KV_BLOCK_SIZE = 16
COMPRESSED_KV_SCALE_MIN = 2.0**-9

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    _HAVE_TRITON = True
except ImportError:
    _HAVE_TRITON = False


if _HAVE_TRITON:

    @triton.jit
    def _fake_quant_compressed_kv_kernel(
        x_ptr,
        out_ptr,
        n_rows,
        BLOCK: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * ROWS + tl.arange(0, ROWS)
        cols = tl.arange(0, BLOCK)
        mask = (rows < n_rows)[:, None]
        offs = rows[:, None] * BLOCK + cols[None, :]
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=1)
        scale = tl.minimum(tl.maximum(amax * (1.0 / 6.0), 2.0**-9), 448.0)
        scale = scale.to(tl.float8e4nv).to(tl.float32)
        scaled = tl.minimum(tl.maximum(tl.div_rn(x, scale[:, None]), -6.0), 6.0)
        mag = tl.abs(scaled)
        step = tl.where(mag < 2.0, 0.5, tl.where(mag < 4.0, 1.0, 2.0))
        sign = tl.where(scaled > 0, 1.0, tl.where(scaled < 0, -1.0, 0.0))
        q = libdevice.rint(mag / step) * step * sign
        out = q * scale[:, None]
        tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


def _fake_quant_compressed_kv_torch(x: torch.Tensor) -> torch.Tensor:
    blocks = x.float().unflatten(-1, (-1, COMPRESSED_KV_BLOCK_SIZE))
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    scale = (amax * (1.0 / FP4_MAX)).clamp(min=COMPRESSED_KV_SCALE_MIN, max=FP8_MAX)
    scale = scale.to(torch.float8_e4m3fn).float()
    scaled = (blocks / scale).clamp(-FP4_MAX, FP4_MAX)
    mag = scaled.abs()
    step = torch.where(mag < 2.0, 0.5, torch.where(mag < 4.0, 1.0, 2.0))
    deq = torch.round(mag / step) * step * torch.sign(scaled) * scale
    return deq.flatten(-2).to(x.dtype)


def fake_quant_compressed_kv_forward(x: torch.Tensor) -> torch.Tensor:
    """Round-trip ``x`` through E2M1 with per-16 E4M3 scales in ``x.dtype``."""
    assert x.shape[-1] % COMPRESSED_KV_BLOCK_SIZE == 0, (
        f"Expected last dim divisible by {COMPRESSED_KV_BLOCK_SIZE}, got {x.shape[-1]}"
    )
    if not _HAVE_TRITON or not x.is_cuda:
        return _fake_quant_compressed_kv_torch(x)
    xc = x.contiguous()
    out = torch.empty_like(xc)
    n_rows = xc.numel() // COMPRESSED_KV_BLOCK_SIZE
    if n_rows == 0:
        return out
    rows_per_prog = 64
    grid = (triton.cdiv(n_rows, rows_per_prog),)
    _fake_quant_compressed_kv_kernel[grid](
        xc,
        out,
        n_rows,
        BLOCK=COMPRESSED_KV_BLOCK_SIZE,
        ROWS=rows_per_prog,
    )
    return out


class _StraightThrough(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return fake_quant_compressed_kv_forward(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output


def fake_quant_compressed_kv(x: torch.Tensor) -> torch.Tensor:
    """Apply FP4 compressed-KV fake quantization with straight-through gradients."""
    return _StraightThrough.apply(x)
