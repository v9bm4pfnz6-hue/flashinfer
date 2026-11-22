"""Standalone CuTe DSL SM120 MXFP8 W8A16 small-M decode GEMV V2 + fused router/latent_down."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.intrinsics.memory import ld_global_nc_v4_u32, ld_global_v4_u32, u32_as_f32
from b12x._lib.intrinsics.packed import fp8x4_e4m3_to_bfloat2x2_native_sm120
from b12x._lib.program_cache import program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr


@dsl_user_op
def _bf16x2_dot_fma_f32(
    a_bf2: Uint32, w_bf2: Uint32, acc: Float32, *, loc=None, ip=None
) -> Float32:
    """Compute acc + a.lo * w.lo + a.hi * w.hi in FP32 directly from packed BF16x2 words."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Uint32(a_bf2).ir_value(loc=loc, ip=ip),
                Uint32(w_bf2).ir_value(loc=loc, ip=ip),
                Float32(acc).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b32 a_hi, a_lo, w_hi, w_lo;
                .reg .f32 fa_hi, fa_lo, fw_hi, fw_lo, tmp;
                and.b32 a_hi, $1, 0xFFFF0000;
                shl.b32 a_lo, $1, 16;
                and.b32 w_hi, $2, 0xFFFF0000;
                shl.b32 w_lo, $2, 16;
                mov.b32 fa_hi, a_hi;
                mov.b32 fa_lo, a_lo;
                mov.b32 fw_hi, w_hi;
                mov.b32 fw_lo, w_lo;
                fma.rn.f32 tmp, fa_lo, fw_lo, $3;
                fma.rn.f32 $0, fa_hi, fw_hi, tmp;
            }
            """,
            "=f,r,r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


class Mxfp8A16GemvLaunch:
    """SM120 MXFP8 W8A16 small-M decode GEMV V2 (1 or 2 rows/warp + optional intra-CTA K-split).

    Each warp covers 512 K elements (16 MXFP8 scale groups of 32) per step across
    ``rows_per_warp`` output rows, reusing every loaded activation tile across rows
    and eliminating external WeightOnlySplitKReduce launches.
    """

    def __init__(
        self,
        m: int,
        n: int,
        in_k: int,
        pad_k: int,
        warps_n: int = 4,
        warps_k: int = 1,
        rows_per_warp: int = 2,
    ):
        self.m = int(m)
        self.n = int(n)
        self.in_k = int(in_k)
        self.pad_k = int(pad_k)
        self.groups = self.pad_k // 32
        self.k_tiles_4 = (self.groups + 3) // 4
        self.warps_n = int(warps_n)
        self.warps_k = int(warps_k)
        self.rows_per_warp = int(rows_per_warp)
        self.rows_per_cta = self.warps_n * self.rows_per_warp
        self.cta_threads = self.warps_n * self.warps_k * 32
        self.exact_k512 = self.in_k % 512 == 0

    @cute.jit
    def __call__(
        self,
        a_ptr: cute.Pointer,
        w_ptr: cute.Pointer,
        s_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        stream: cuda.CUstream,
    ):
        grid_n = (self.n + self.rows_per_cta - 1) // self.rows_per_cta
        self.kernel(a_ptr, w_ptr, s_ptr, out_ptr).launch(
            grid=(grid_n, 1, 1),
            block=[self.cta_threads, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        a_ptr: cute.Pointer,
        w_ptr: cute.Pointer,
        s_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        if cutlass.const_expr(self.warps_k > 1):
            wn = warp // Int32(self.warps_k)
            wk = warp - wn * Int32(self.warps_k)
            smem_ptr = cute.arch.alloc_smem(
                Float32, self.rows_per_cta * self.warps_k * self.m
            )
            smem = cute.make_tensor(
                smem_ptr,
                cute.make_layout(
                    (self.rows_per_cta * self.warps_k * self.m,), stride=(1,)
                ),
            )
        else:
            wn = warp
            wk = Int32(0)

        row_base = Int32(bidx) * Int32(self.rows_per_cta) + wn * Int32(
            self.rows_per_warp
        )
        acc = cute.make_rmem_tensor((self.rows_per_warp, self.m), Float32)
        for ri in cutlass.range_constexpr(self.rows_per_warp):
            for mi in cutlass.range_constexpr(self.m):
                acc[ri, mi] = Float32(0.0)

        a_base_addr = Int64(a_ptr.toint())
        w_base_addr = Int64(w_ptr.toint())
        s_u8 = cute.make_tensor(
            s_ptr, layout=cute.make_layout((Int64(1 << 30),), stride=(1,))
        )
        half_in_group = lane & Int32(1)
        grp_in_step = lane >> Int32(1)
        total_steps = (self.in_k + 511) // 512

        w_rb = cute.make_rmem_tensor((self.rows_per_warp,), Int64)
        s_rb = cute.make_rmem_tensor((self.rows_per_warp,), Int64)
        for ri in cutlass.range_constexpr(self.rows_per_warp):
            r = row_base + Int32(ri)
            r_safe = r if r < Int32(self.n) else Int32(0)
            w_rb[ri] = w_base_addr + Int64(r_safe) * Int64(self.pad_k)
            s_rb[ri] = Int64(r_safe // Int32(128)) * Int64(self.k_tiles_4) * Int64(
                512
            ) + Int64(
                (r_safe & Int32(31)) * Int32(16)
                + ((r_safe >> Int32(5)) & Int32(3)) * Int32(4)
            )

        if row_base < Int32(self.n):
            step = wk
            while step < Int32(total_steps):
                g = step * Int32(16) + grp_in_step
                k0 = g * Int32(32) + half_in_group * Int32(16)
                in_bounds = (
                    True if cutlass.const_expr(self.exact_k512) else (k0 < Int32(self.in_k))
                )
                if in_bounds:
                    s_g_off = Int64((g >> Int32(2)) * Int32(512) + (g & Int32(3)))
                    wb = cute.make_rmem_tensor((self.rows_per_warp, 8), Uint32)
                    sc = cute.make_rmem_tensor((self.rows_per_warp,), Float32)
                    for ri in cutlass.range_constexpr(self.rows_per_warp):
                        w0, w1, w2, w3 = ld_global_nc_v4_u32(w_rb[ri] + Int64(k0))
                        e = Int32(s_u8[s_rb[ri] + s_g_off])
                        sb = Uint32(e << Int32(23))
                        if e == Int32(0):
                            sb = Uint32(1 << 22)
                        sc[ri] = u32_as_f32(sb)
                        b0, b1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(w0)
                        b2, b3 = fp8x4_e4m3_to_bfloat2x2_native_sm120(w1)
                        b4, b5 = fp8x4_e4m3_to_bfloat2x2_native_sm120(w2)
                        b6, b7 = fp8x4_e4m3_to_bfloat2x2_native_sm120(w3)
                        wb[ri, 0], wb[ri, 1], wb[ri, 2], wb[ri, 3] = b0, b1, b2, b3
                        wb[ri, 4], wb[ri, 5], wb[ri, 6], wb[ri, 7] = b4, b5, b6, b7
                    for mi in cutlass.range_constexpr(self.m):
                        a_addr = a_base_addr + (
                            Int64(mi) * Int64(self.in_k) + Int64(k0)
                        ) * Int64(2)
                        a0, a1, a2, a3 = ld_global_v4_u32(a_addr)
                        a4, a5, a6, a7 = ld_global_v4_u32(a_addr + Int64(16))
                        for ri in cutlass.range_constexpr(self.rows_per_warp):
                            gd = Float32(0.0)
                            gd = _bf16x2_dot_fma_f32(a0, wb[ri, 0], gd)
                            gd = _bf16x2_dot_fma_f32(a1, wb[ri, 1], gd)
                            gd = _bf16x2_dot_fma_f32(a2, wb[ri, 2], gd)
                            gd = _bf16x2_dot_fma_f32(a3, wb[ri, 3], gd)
                            gd = _bf16x2_dot_fma_f32(a4, wb[ri, 4], gd)
                            gd = _bf16x2_dot_fma_f32(a5, wb[ri, 5], gd)
                            gd = _bf16x2_dot_fma_f32(a6, wb[ri, 6], gd)
                            gd = _bf16x2_dot_fma_f32(a7, wb[ri, 7], gd)
                            acc[ri, mi] = acc[ri, mi] + gd * sc[ri]
                step += Int32(self.warps_k)

            for ri in cutlass.range_constexpr(self.rows_per_warp):
                for mi in cutlass.range_constexpr(self.m):
                    v = acc[ri, mi]
                    for off in (16, 8, 4, 2, 1):
                        v = v + Float32(cute.arch.shuffle_sync_bfly(v, offset=off))
                    acc[ri, mi] = v

        if cutlass.const_expr(self.warps_k == 1):
            if lane == Int32(0):
                out_t = cute.make_tensor(
                    out_ptr,
                    layout=cute.make_layout((Int64(self.m) * Int64(self.n),), stride=(1,)),
                )
                for ri in cutlass.range_constexpr(self.rows_per_warp):
                    r = row_base + Int32(ri)
                    if r < Int32(self.n):
                        for mi in cutlass.range_constexpr(self.m):
                            out_t[Int64(mi) * Int64(self.n) + Int64(r)] = cutlass.BFloat16(
                                acc[ri, mi]
                            )
        else:
            if lane == Int32(0):
                for ri in cutlass.range_constexpr(self.rows_per_warp):
                    lr = wn * Int32(self.rows_per_warp) + Int32(ri)
                    bs = (lr * Int32(self.warps_k) + wk) * Int32(self.m)
                    for mi in cutlass.range_constexpr(self.m):
                        smem[bs + Int32(mi)] = acc[ri, mi]
            cute.arch.sync_threads()
            if wk == Int32(0) and lane == Int32(0):
                out_t = cute.make_tensor(
                    out_ptr,
                    layout=cute.make_layout((Int64(self.m) * Int64(self.n),), stride=(1,)),
                )
                for ri in cutlass.range_constexpr(self.rows_per_warp):
                    r = row_base + Int32(ri)
                    if r < Int32(self.n):
                        lr = wn * Int32(self.rows_per_warp) + Int32(ri)
                        rs = lr * Int32(self.warps_k) * Int32(self.m)
                        for mi in cutlass.range_constexpr(self.m):
                            tot = Float32(0.0)
                            for kw in cutlass.range_constexpr(self.warps_k):
                                tot = tot + smem[rs + Int32(kw * self.m + mi)]
                            out_t[Int64(mi) * Int64(self.n) + Int64(r)] = cutlass.BFloat16(
                                tot
                            )


class FusedRouterLatentDownLaunch:
    """Fused BF16 router [N_r, K] -> FP32 + MXFP8 latent_down [N_l, K] -> BF16 decode GEMV."""

    def __init__(
        self,
        m: int,
        n_router: int,
        n_latent: int,
        in_k: int,
        pad_k: int,
        warps_per_row: int = 8,
    ):
        self.m = int(m)
        self.n_router = int(n_router)
        self.n_latent = int(n_latent)
        self.in_k = int(in_k)
        self.pad_k = int(pad_k)
        self.groups = self.pad_k // 32
        self.k_tiles_4 = (self.groups + 3) // 4
        self.warps_per_row = int(warps_per_row)
        self.cta_threads = self.warps_per_row * 32
        self.exact_k256 = self.in_k % 256 == 0
        self.exact_k512 = self.in_k % 512 == 0

    @cute.jit
    def __call__(
        self,
        a_ptr: cute.Pointer,
        wr_ptr: cute.Pointer,
        wl_ptr: cute.Pointer,
        sl_ptr: cute.Pointer,
        out_r_ptr: cute.Pointer,
        out_l_ptr: cute.Pointer,
        stream: cuda.CUstream,
    ):
        self.kernel(a_ptr, wr_ptr, wl_ptr, sl_ptr, out_r_ptr, out_l_ptr).launch(
            grid=(self.n_router + self.n_latent, 1, 1),
            block=[self.cta_threads, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        a_ptr: cute.Pointer,
        wr_ptr: cute.Pointer,
        wl_ptr: cute.Pointer,
        sl_ptr: cute.Pointer,
        out_r_ptr: cute.Pointer,
        out_l_ptr: cute.Pointer,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        row_g = Int32(bidx)

        smem_ptr = cute.arch.alloc_smem(Float32, self.warps_per_row * self.m)
        smem = cute.make_tensor(
            smem_ptr, cute.make_layout((self.warps_per_row * self.m,), stride=(1,))
        )
        acc = cute.make_rmem_tensor((self.m,), Float32)
        for mi in cutlass.range_constexpr(self.m):
            acc[mi] = Float32(0.0)

        a_base = Int64(a_ptr.toint())
        if row_g < Int32(self.n_router):
            wr_row = Int64(wr_ptr.toint()) + Int64(row_g) * Int64(self.in_k) * Int64(2)
            total_steps = (self.in_k + 255) // 256
            step = warp
            while step < Int32(total_steps):
                k0 = step * Int32(256) + lane * Int32(8)
                in_b = True if cutlass.const_expr(self.exact_k256) else (k0 < Int32(self.in_k))
                if in_b:
                    w0, w1, w2, w3 = ld_global_nc_v4_u32(wr_row + Int64(k0) * Int64(2))
                    for mi in cutlass.range_constexpr(self.m):
                        a_addr = a_base + (
                            Int64(mi) * Int64(self.in_k) + Int64(k0)
                        ) * Int64(2)
                        a0, a1, a2, a3 = ld_global_v4_u32(a_addr)
                        v = acc[mi]
                        v = _bf16x2_dot_fma_f32(a0, w0, v)
                        v = _bf16x2_dot_fma_f32(a1, w1, v)
                        v = _bf16x2_dot_fma_f32(a2, w2, v)
                        v = _bf16x2_dot_fma_f32(a3, w3, v)
                        acc[mi] = v
                step += Int32(self.warps_per_row)
            for mi in cutlass.range_constexpr(self.m):
                v = acc[mi]
                for off in (16, 8, 4, 2, 1):
                    v = v + Float32(cute.arch.shuffle_sync_bfly(v, offset=off))
                acc[mi] = v
            if lane == Int32(0):
                for mi in cutlass.range_constexpr(self.m):
                    smem[warp * Int32(self.m) + Int32(mi)] = acc[mi]
            cute.arch.sync_threads()
            if warp == Int32(0) and lane == Int32(0):
                out_r = cute.make_tensor(
                    out_r_ptr,
                    layout=cute.make_layout((Int64(self.m) * Int64(self.n_router),), stride=(1,)),
                )
                for mi in cutlass.range_constexpr(self.m):
                    tot = Float32(0.0)
                    for kw in cutlass.range_constexpr(self.warps_per_row):
                        tot = tot + smem[Int32(kw * self.m + mi)]
                    out_r[Int64(mi) * Int64(self.n_router) + Int64(row_g)] = tot
        else:
            row = row_g - Int32(self.n_router)
            s_row_base = (
                Int64(row // Int32(128)) * Int64(self.k_tiles_4) * Int64(512)
                + Int64(
                    (row & Int32(31)) * Int32(16)
                    + ((row >> Int32(5)) & Int32(3)) * Int32(4)
                )
            )
            w_row_base = Int64(wl_ptr.toint()) + Int64(row) * Int64(self.pad_k)
            s_u8 = cute.make_tensor(
                sl_ptr, layout=cute.make_layout((Int64(1 << 30),), stride=(1,))
            )
            half_in_group = lane & Int32(1)
            grp_in_step = lane >> Int32(1)
            total_steps = (self.in_k + 511) // 512
            step = warp
            while step < Int32(total_steps):
                g = step * Int32(16) + grp_in_step
                k0 = g * Int32(32) + half_in_group * Int32(16)
                in_b = True if cutlass.const_expr(self.exact_k512) else (k0 < Int32(self.in_k))
                if in_b:
                    w0, w1, w2, w3 = ld_global_nc_v4_u32(w_row_base + Int64(k0))
                    s_idx = s_row_base + Int64(
                        (g >> Int32(2)) * Int32(512) + (g & Int32(3))
                    )
                    e = Int32(s_u8[s_idx])
                    scale_bits = Uint32(e << Int32(23))
                    if e == Int32(0):
                        scale_bits = Uint32(1 << 22)
                    scale = u32_as_f32(scale_bits)
                    wb0, wb1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(w0)
                    wb2, wb3 = fp8x4_e4m3_to_bfloat2x2_native_sm120(w1)
                    wb4, wb5 = fp8x4_e4m3_to_bfloat2x2_native_sm120(w2)
                    wb6, wb7 = fp8x4_e4m3_to_bfloat2x2_native_sm120(w3)
                    for mi in cutlass.range_constexpr(self.m):
                        a_addr = a_base + (
                            Int64(mi) * Int64(self.in_k) + Int64(k0)
                        ) * Int64(2)
                        a0, a1, a2, a3 = ld_global_v4_u32(a_addr)
                        a4, a5, a6, a7 = ld_global_v4_u32(a_addr + Int64(16))
                        gdot = Float32(0.0)
                        gdot = _bf16x2_dot_fma_f32(a0, wb0, gdot)
                        gdot = _bf16x2_dot_fma_f32(a1, wb1, gdot)
                        gdot = _bf16x2_dot_fma_f32(a2, wb2, gdot)
                        gdot = _bf16x2_dot_fma_f32(a3, wb3, gdot)
                        gdot = _bf16x2_dot_fma_f32(a4, wb4, gdot)
                        gdot = _bf16x2_dot_fma_f32(a5, wb5, gdot)
                        gdot = _bf16x2_dot_fma_f32(a6, wb6, gdot)
                        gdot = _bf16x2_dot_fma_f32(a7, wb7, gdot)
                        acc[mi] = acc[mi] + gdot * scale
                step += Int32(self.warps_per_row)
            for mi in cutlass.range_constexpr(self.m):
                v = acc[mi]
                for off in (16, 8, 4, 2, 1):
                    v = v + Float32(cute.arch.shuffle_sync_bfly(v, offset=off))
                acc[mi] = v
            if lane == Int32(0):
                for mi in cutlass.range_constexpr(self.m):
                    smem[warp * Int32(self.m) + Int32(mi)] = acc[mi]
            cute.arch.sync_threads()
            if warp == Int32(0) and lane == Int32(0):
                out_l = cute.make_tensor(
                    out_l_ptr,
                    layout=cute.make_layout((Int64(self.m) * Int64(self.n_latent),), stride=(1,)),
                )
                for mi in cutlass.range_constexpr(self.m):
                    tot = Float32(0.0)
                    for kw in cutlass.range_constexpr(self.warps_per_row):
                        tot = tot + smem[Int32(kw * self.m + mi)]
                    out_l[Int64(mi) * Int64(self.n_latent) + Int64(row)] = cutlass.BFloat16(
                        tot
                    )


def mxfp8_a16_gemv_eligible(query, config) -> bool:
    """Whether an MXFP8 A16 small-M plan wins with the standalone CuTe decode GEMV V2."""
    if (
        query.recipe != "mxfp8"
        or config.mode != "a16"
        or config.a16_backend != "auto"
        or config.fuse_swiglu
        or not query.source_contiguous
        or not query.source_aligned
        or query.output_partition is not None
        or query.reference_rows is not None
        or query.in_features % 16 != 0
        or query.padded_in_features % 32 != 0
        or query.out_features <= 0
    ):
        return False
    m = int(query.num_tokens)
    k = int(query.in_features)
    n = int(query.out_features)
    if 1 <= m <= 3:
        return True
    if m == 4:
        return k < 1024 or (n >= 1720 and k >= 1536)
    if m == 5:
        return 1024 <= k <= 1536 and n >= 2048
    if m == 6:
        return k <= 512 or (k <= 1536 and n <= 2112)
    return False


def choose_gemv_geometry(m: int, n: int, in_k: int) -> tuple[int, int, int]:
    """Select (warps_n, warps_k, rows_per_warp) matched to 250 W SM120 microbenchmarks."""
    total_steps = (in_k + 511) // 512
    if n <= 768 and total_steps >= 8:
        return (1, 8, 1)
    if n <= 1536 and total_steps >= 8:
        return (1, 8, 2) if m == 1 else (1, 4, 2)
    if n <= 2048 and total_steps >= 8:
        return (1, 4, 2)
    if n <= 1536 and total_steps >= 4:
        return (1, 4, 2)
    if n <= 3072:
        return (2, 1, 2)
    if n >= 4096 and total_steps >= 8:
        return (8, 1, 2) if m in (4, 5) else (4, 1, 2)
    return (4, 1, 2)


@program_cache
def compile_mxfp8_a16_gemv(
    m: int,
    n: int,
    in_k: int,
    pad_k: int,
    ordinal: int,
    warps_n: int | None = None,
    warps_k: int | None = None,
    rows_per_warp: int | None = None,
):
    del ordinal
    if warps_n is None or warps_k is None or rows_per_warp is None:
        warps_n, warps_k, rows_per_warp = choose_gemv_geometry(m, n, in_k)
    launch = Mxfp8A16GemvLaunch(m, n, in_k, pad_k, warps_n, warps_k, rows_per_warp)
    cache_key = (
        int(m),
        int(n),
        int(in_k),
        int(pad_k),
        int(warps_n),
        int(warps_k),
        int(rows_per_warp),
    )
    raise_if_kernel_resolution_frozen("cute.compile", target=launch, cache_key=cache_key)
    raw = b12x_compile(
        launch,
        make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "gemm.blockscaled.mxfp8_a16_gemv", 2, cache_key
        ),
    )

    def run(a_tensor, w_tensor, s_bytes, out_tensor):
        raw(
            make_ptr(
                cutlass.BFloat16,
                a_tensor.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.Uint8,
                w_tensor.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.Uint8,
                s_bytes.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.BFloat16,
                out_tensor.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            current_cuda_stream(),
        )

    return attach_programs(run, raw)


class Mxfp8A16GemvAddLaunch(Mxfp8A16GemvLaunch):
    """SM120 MXFP8 W8A16 small-M decode GEMV V2 with fused BF16 residual addend epilogue."""

    @cute.jit
    def __call__(
        self,
        a_ptr: cute.Pointer,
        w_ptr: cute.Pointer,
        s_ptr: cute.Pointer,
        add_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        stream: cuda.CUstream,
    ):
        grid_n = (self.n + self.rows_per_cta - 1) // self.rows_per_cta
        self.kernel_add(a_ptr, w_ptr, s_ptr, add_ptr, out_ptr).launch(
            grid=(grid_n, 1, 1),
            block=[self.cta_threads, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel_add(
        self,
        a_ptr: cute.Pointer,
        w_ptr: cute.Pointer,
        s_ptr: cute.Pointer,
        add_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        if cutlass.const_expr(self.warps_k > 1):
            wn = warp // Int32(self.warps_k)
            wk = warp - wn * Int32(self.warps_k)
            smem_ptr = cute.arch.alloc_smem(
                Float32, self.rows_per_cta * self.warps_k * self.m
            )
            smem = cute.make_tensor(
                smem_ptr,
                cute.make_layout(
                    (self.rows_per_cta * self.warps_k * self.m,), stride=(1,)
                ),
            )
        else:
            wn = warp
            wk = Int32(0)

        row_base = Int32(bidx) * Int32(self.rows_per_cta) + wn * Int32(
            self.rows_per_warp
        )
        acc = cute.make_rmem_tensor((self.rows_per_warp, self.m), Float32)
        for ri in cutlass.range_constexpr(self.rows_per_warp):
            for mi in cutlass.range_constexpr(self.m):
                acc[ri, mi] = Float32(0.0)

        a_base_addr = Int64(a_ptr.toint())
        w_base_addr = Int64(w_ptr.toint())
        s_u8 = cute.make_tensor(
            s_ptr, layout=cute.make_layout((Int64(1 << 30),), stride=(1,))
        )
        half_in_group = lane & Int32(1)
        grp_in_step = lane >> Int32(1)
        total_steps = (self.in_k + 511) // 512

        w_rb = cute.make_rmem_tensor((self.rows_per_warp,), Int64)
        s_rb = cute.make_rmem_tensor((self.rows_per_warp,), Int64)
        for ri in cutlass.range_constexpr(self.rows_per_warp):
            r = row_base + Int32(ri)
            r_safe = r if r < Int32(self.n) else Int32(0)
            w_rb[ri] = w_base_addr + Int64(r_safe) * Int64(self.pad_k)
            s_rb[ri] = Int64(r_safe // Int32(128)) * Int64(self.k_tiles_4) * Int64(
                512
            ) + Int64(
                (r_safe & Int32(31)) * Int32(16)
                + ((r_safe >> Int32(5)) & Int32(3)) * Int32(4)
            )

        if row_base < Int32(self.n):
            step = wk
            while step < Int32(total_steps):
                g = step * Int32(16) + grp_in_step
                k0 = g * Int32(32) + half_in_group * Int32(16)
                in_bounds = (
                    True if cutlass.const_expr(self.exact_k512) else (k0 < Int32(self.in_k))
                )
                if in_bounds:
                    s_g_off = Int64((g >> Int32(2)) * Int32(512) + (g & Int32(3)))
                    wb = cute.make_rmem_tensor((self.rows_per_warp, 8), Uint32)
                    sc = cute.make_rmem_tensor((self.rows_per_warp,), Float32)
                    for ri in cutlass.range_constexpr(self.rows_per_warp):
                        w0, w1, w2, w3 = ld_global_nc_v4_u32(w_rb[ri] + Int64(k0))
                        e = Int32(s_u8[s_rb[ri] + s_g_off])
                        sb = Uint32(e << Int32(23))
                        if e == Int32(0):
                            sb = Uint32(1 << 22)
                        sc[ri] = u32_as_f32(sb)
                        b0, b1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(w0)
                        b2, b3 = fp8x4_e4m3_to_bfloat2x2_native_sm120(w1)
                        b4, b5 = fp8x4_e4m3_to_bfloat2x2_native_sm120(w2)
                        b6, b7 = fp8x4_e4m3_to_bfloat2x2_native_sm120(w3)
                        wb[ri, 0], wb[ri, 1], wb[ri, 2], wb[ri, 3] = b0, b1, b2, b3
                        wb[ri, 4], wb[ri, 5], wb[ri, 6], wb[ri, 7] = b4, b5, b6, b7
                    for mi in cutlass.range_constexpr(self.m):
                        a_addr = a_base_addr + (
                            Int64(mi) * Int64(self.in_k) + Int64(k0)
                        ) * Int64(2)
                        a0, a1, a2, a3 = ld_global_v4_u32(a_addr)
                        a4, a5, a6, a7 = ld_global_v4_u32(a_addr + Int64(16))
                        for ri in cutlass.range_constexpr(self.rows_per_warp):
                            gd = Float32(0.0)
                            gd = _bf16x2_dot_fma_f32(a0, wb[ri, 0], gd)
                            gd = _bf16x2_dot_fma_f32(a1, wb[ri, 1], gd)
                            gd = _bf16x2_dot_fma_f32(a2, wb[ri, 2], gd)
                            gd = _bf16x2_dot_fma_f32(a3, wb[ri, 3], gd)
                            gd = _bf16x2_dot_fma_f32(a4, wb[ri, 4], gd)
                            gd = _bf16x2_dot_fma_f32(a5, wb[ri, 5], gd)
                            gd = _bf16x2_dot_fma_f32(a6, wb[ri, 6], gd)
                            gd = _bf16x2_dot_fma_f32(a7, wb[ri, 7], gd)
                            acc[ri, mi] = acc[ri, mi] + gd * sc[ri]
                step += Int32(self.warps_k)

            for ri in cutlass.range_constexpr(self.rows_per_warp):
                for mi in cutlass.range_constexpr(self.m):
                    v = acc[ri, mi]
                    for off in (16, 8, 4, 2, 1):
                        v = v + Float32(cute.arch.shuffle_sync_bfly(v, offset=off))
                    acc[ri, mi] = v

        if cutlass.const_expr(self.warps_k == 1):
            if lane == Int32(0):
                add_t = cute.make_tensor(
                    add_ptr,
                    layout=cute.make_layout((Int64(self.m) * Int64(self.n),), stride=(1,)),
                )
                out_t = cute.make_tensor(
                    out_ptr,
                    layout=cute.make_layout((Int64(self.m) * Int64(self.n),), stride=(1,)),
                )
                for ri in cutlass.range_constexpr(self.rows_per_warp):
                    r = row_base + Int32(ri)
                    if r < Int32(self.n):
                        for mi in cutlass.range_constexpr(self.m):
                            idx = Int64(mi) * Int64(self.n) + Int64(r)
                            rounded = cutlass.BFloat16(acc[ri, mi]).to(Float32)
                            out_t[idx] = cutlass.BFloat16(rounded + add_t[idx].to(Float32))
        else:
            if lane == Int32(0):
                for ri in cutlass.range_constexpr(self.rows_per_warp):
                    lr = wn * Int32(self.rows_per_warp) + Int32(ri)
                    bs = (lr * Int32(self.warps_k) + wk) * Int32(self.m)
                    for mi in cutlass.range_constexpr(self.m):
                        smem[bs + Int32(mi)] = acc[ri, mi]
            cute.arch.sync_threads()
            if wk == Int32(0) and lane == Int32(0):
                add_t = cute.make_tensor(
                    add_ptr,
                    layout=cute.make_layout((Int64(self.m) * Int64(self.n),), stride=(1,)),
                )
                out_t = cute.make_tensor(
                    out_ptr,
                    layout=cute.make_layout((Int64(self.m) * Int64(self.n),), stride=(1,)),
                )
                for ri in cutlass.range_constexpr(self.rows_per_warp):
                    r = row_base + Int32(ri)
                    if r < Int32(self.n):
                        lr = wn * Int32(self.rows_per_warp) + Int32(ri)
                        rs = lr * Int32(self.warps_k) * Int32(self.m)
                        for mi in cutlass.range_constexpr(self.m):
                            tot = Float32(0.0)
                            for kw in cutlass.range_constexpr(self.warps_k):
                                tot = tot + smem[rs + Int32(kw * self.m + mi)]
                            idx = Int64(mi) * Int64(self.n) + Int64(r)
                            rounded = cutlass.BFloat16(tot).to(Float32)
                            out_t[idx] = cutlass.BFloat16(rounded + add_t[idx].to(Float32))


@program_cache
def compile_mxfp8_a16_gemv_add(
    m: int,
    n: int,
    in_k: int,
    pad_k: int,
    ordinal: int,
    warps_n: int | None = None,
    warps_k: int | None = None,
    rows_per_warp: int | None = None,
):
    del ordinal
    if warps_n is None or warps_k is None or rows_per_warp is None:
        warps_n, warps_k, rows_per_warp = choose_gemv_geometry(m, n, in_k)
    launch = Mxfp8A16GemvAddLaunch(m, n, in_k, pad_k, warps_n, warps_k, rows_per_warp)
    cache_key = (
        int(m),
        int(n),
        int(in_k),
        int(pad_k),
        int(warps_n),
        int(warps_k),
        int(rows_per_warp),
    )
    raise_if_kernel_resolution_frozen("cute.compile", target=launch, cache_key=cache_key)
    raw = b12x_compile(
        launch,
        make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "gemm.blockscaled.mxfp8_a16_gemv_add", 1, cache_key
        ),
    )

    def run(a_tensor, w_tensor, s_bytes, add_tensor, out_tensor):
        raw(
            make_ptr(
                cutlass.BFloat16,
                a_tensor.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.Uint8,
                w_tensor.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.Uint8,
                s_bytes.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.BFloat16,
                add_tensor.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.BFloat16,
                out_tensor.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            current_cuda_stream(),
        )

    return attach_programs(run, raw)


@program_cache
def compile_fused_router_latent_down(
    m: int,
    n_router: int,
    n_latent: int,
    in_k: int,
    pad_k: int,
    ordinal: int,
    warps_per_row: int = 8,
):
    del ordinal
    launch = FusedRouterLatentDownLaunch(
        m, n_router, n_latent, in_k, pad_k, warps_per_row
    )
    cache_key = (
        int(m),
        int(n_router),
        int(n_latent),
        int(in_k),
        int(pad_k),
        int(warps_per_row),
    )
    raise_if_kernel_resolution_frozen("cute.compile", target=launch, cache_key=cache_key)
    raw = b12x_compile(
        launch,
        make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "gemm.blockscaled.fused_router_latent_down", 1, cache_key
        ),
    )

    def run(a_tensor, wr_tensor, wl_tensor, sl_bytes, out_r_tensor, out_l_tensor):
        raw(
            make_ptr(
                cutlass.BFloat16,
                a_tensor.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.BFloat16,
                wr_tensor.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.Uint8,
                wl_tensor.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.Uint8,
                sl_bytes.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.Float32,
                out_r_tensor.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.BFloat16,
                out_l_tensor.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            current_cuda_stream(),
        )

    return attach_programs(run, raw)
