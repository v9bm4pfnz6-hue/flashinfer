"""MXFP8 weight expansion for the large-M A16 lowering.

``mxfp8_a16_dequant`` plans expand the packed E4M3 weight with its UE8M0 block
scales into caller-provided BF16 scratch and run a BF16 GEMM. Every product of
an E4M3 value and a power-of-two scale is exact in BF16, so the result matches
A16 over the same weight values.
"""

from __future__ import annotations

import triton
import triton.language as tl

from ._quantize import _scale_offset

DEQUANT_BLOCK_K = 512
DEQUANT_BLOCK_M = 16
DEQUANT_BLOCK_G = 8


@triton.jit
def _dequantize_mxfp8(W, S, OUT, K: tl.constexpr, BLOCK_K: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = k < K
    w = tl.load(W + row * K + k, mask, 0.0).to(tl.float32)
    e = tl.load(S + _scale_offset(row, k // 32, K // 32), mask, 127).to(tl.int32)
    scale_bits = tl.where(e == 0, 1 << 22, e << 23)
    scale = scale_bits.to(tl.float32, bitcast=True)
    tl.store(OUT + row * K + k, (w * scale).to(tl.bfloat16), mask)


@triton.jit
def _dequantize_mxfp8_2d(
    W,
    S,
    OUT,
    N: tl.constexpr,
    IN_K: tl.constexpr,
    PAD_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    """Vectorized 2D MXFP8 -> BF16 expansion with exact UE8M0 bitshift and IN_K <= PAD_K."""
    pid_m = tl.program_id(0)
    pid_g = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    groups = pid_g * BLOCK_G + tl.arange(0, BLOCK_G)
    row_mask = rows < N
    GROUPS: tl.constexpr = PAD_K // 32
    grp_mask = groups < GROUPS

    s_off = _scale_offset(rows[:, None].to(tl.int64), groups[None, :].to(tl.int64), GROUPS)
    e = tl.load(S + s_off, mask=row_mask[:, None] & grp_mask[None, :], other=127).to(tl.int32)
    # Exact IEEE-754 UE8M0 conversion: e==0 -> 2^-127 (0x00400000 = 1<<22),
    # 1 <= e <= 254 -> 2^(e-127) (e<<23), e==255 -> inf (255<<23).
    scale_bits = tl.where(e == 0, 1 << 22, e << 23)
    scale = scale_bits.to(tl.float32, bitcast=True)

    k_idx = groups[None, :, None] * 32 + tl.arange(0, 32)[None, None, :]
    k_mask = k_idx < IN_K
    w_ptrs = W + rows[:, None, None].to(tl.int64) * PAD_K + k_idx.to(tl.int64)
    w = tl.load(w_ptrs, mask=row_mask[:, None, None] & k_mask, other=0.0).to(tl.float32)
    out = (w * scale[:, :, None]).to(tl.bfloat16)
    o_ptrs = OUT + rows[:, None, None].to(tl.int64) * IN_K + k_idx.to(tl.int64)
    tl.store(o_ptrs, out, mask=row_mask[:, None, None] & k_mask)
