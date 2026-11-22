"""Single-launch cooperative persistent 16/24-warp 64KB-LUT Direct-Decode MMA EXL3 2-bit MoE kernel."""

from __future__ import annotations

from dataclasses import dataclass
import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import torch

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.intrinsics.atomics import (
    atomic_add_global_i32,
    atomic_add_shared_i32,
    ld_shared_f32,
    ld_shared_i32,
    red_add_global_f32,
    red_add_global_release_i32,
    st_global_i32,
    st_shared_f32,
    st_shared_i32,
)
from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global,
    ld_global_nc_u32,
    shared_ptr_to_u32,
)
from b12x._lib.intrinsics.mma import f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32
from b12x._lib.intrinsics.packed import fp8x4_e4m3_to_half2x2
from b12x._lib.intrinsics.sync import ld_global_acquire_i32, threadfence
from b12x._lib.intrinsics.trellis import packed_decode_lut_e4m3_direct_to_e4m3x8
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.pointers import make_ptr
from b12x.moe._shared.kernels.activations import (
    SITU_DEFAULT_BETA,
    SITU_DEFAULT_LINEAR_BETA,
)
from b12x.moe._shared.kernels.trellis_ring import trellis256_lane_geom_bits
from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots
from b12x.moe._shared.kernels.w4a16.kernel.config import (
    _cooperative_smem_carveout,
    _trellis256_execution_lut,
)
from b12x.moe._shared.trellis_codebooks import LUT_E4M3


@dsl_user_op
def _shf_r_wrap_b32(
    lo: Uint32, hi: Uint32, shift: Int32, *, loc=None, ip=None
) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(lo).ir_value(loc=loc, ip=ip),
                Uint32(hi).ir_value(loc=loc, ip=ip),
                Int32(shift).ir_value(loc=loc, ip=ip),
            ],
            "shf.r.wrap.b32 $0, $1, $2, $3;",
            "=r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_ca_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
    """Load u32 from global memory cached at L1+L2 (.ca), for non-aliasing phase outputs."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.ca.u32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_cg_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    """Load s32 from global memory at L2 (.cg), coherent with same-kernel writes."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.cg.s32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_cg_v4_f32(addr: Int64, *, loc=None, ip=None):
    """Load 4x fp32 (16B aligned) from global memory at L2 (.cg), bypassing stale L1."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [3], loc=loc, ip=ip)),
    )


@cute.jit
def _had128_quad_f32(
    v0: Float32, v1: Float32, v2: Float32, v3: Float32, lane: Int32
):
    s0, d0 = v0 + v1, v0 - v1
    s1, d1 = v2 + v3, v2 - v3
    h0, h1, h2, h3 = s0 + s1, d0 + d1, s0 - s1, d0 - d1
    for i in cutlass.range_constexpr(5):
        st = 1 << i
        p0 = cute.arch.shuffle_sync_bfly(h0, offset=st)
        p1 = cute.arch.shuffle_sync_bfly(h1, offset=st)
        p2 = cute.arch.shuffle_sync_bfly(h2, offset=st)
        p3 = cute.arch.shuffle_sync_bfly(h3, offset=st)
        if (lane & Int32(st)) != Int32(0):
            h0, h1, h2, h3 = p0 - h0, p1 - h1, p2 - h2, p3 - h3
        else:
            h0, h1, h2, h3 = p0 + h0, p1 + h1, p2 + h2, p3 + h3
    rs = Float32(0.088388347648)
    return h0 * rs, h1 * rs, h2 * rs, h3 * rs


@cute.jit
def _had4_norm_f32(v0: Float32, v1: Float32, v2: Float32, v3: Float32):
    s0, d0 = v0 + v1, v0 - v1
    s1, d1 = v2 + v3, v2 - v3
    rs = Float32(0.5)
    return (s0 + s1) * rs, (d0 + d1) * rs, (s0 - s1) * rs, (d0 - d1) * rs


class TrellisDecodeMma2BitKernel:
    """Fused 5-phase cooperative persistent 2-bit lut_e4m3 EXL3 MoE kernel (16/24 warps/SM).

    Phases (all in one cooperative launch sharing ONE 64 KiB direct LUT copy per SM):
      0: cp.async 64 KiB direct LUT || InputRot (H128->H4->*suh->H128) || zero accum || optional M8 route pack
      1: Pipelined persistent FC1 (mma.sync.m16n8k16, 2 N16 tiles/warp, shf.r.wrap.b32, fc1_split_k)
      2: SiTU + Intermediate Hadamard (reads L2-hot FP32 fc1 -> writes L2-hot FP16 act)
      3: Pipelined persistent FC2 (mma.sync.m16n8k16, 2 N16 tiles/warp, fc2_split_k -> red_add_global_f32)
      4: Inlined 4-warp BroadcastSvhFinalize (H128->*svh->H128->H4 -> BF16 output)
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        topk: int,
        sms: int,
        max_shared_mem: int,
        cta_threads: int,
        fc1_split_k: int,
        fc2_split_k: int,
        packed_m8: bool,
    ):
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.num_experts = int(num_experts)
        self.topk = int(topk)
        self.sms = int(sms)
        self.cta_threads = int(cta_threads)
        self.warps_per_cta = self.cta_threads // 32
        self.fc1_split_k = int(fc1_split_k)
        self.fc2_split_k = int(fc2_split_k)
        self.packed_m8 = bool(packed_m8)

        self.fc1_k_tiles = self.hidden_size // 16
        self.fc1_n_tiles_half = self.intermediate_size // 16
        self.fc1_n_pairs_half = self.fc1_n_tiles_half // 2
        self.fc1_plane_u32 = (
            self.num_experts * self.fc1_k_tiles * self.fc1_n_tiles_half * 16
        )
        self.fc1_expert_u32 = self.fc1_k_tiles * self.fc1_n_tiles_half * 16

        self.fc2_k_tiles = self.intermediate_size // 16
        self.fc2_n_tiles = self.hidden_size // 16
        self.fc2_n_pairs = self.fc2_n_tiles // 2
        self.fc2_expert_u32 = self.fc2_k_tiles * self.fc2_n_tiles * 16

        self.lut_bytes = 65536
        self.tail_off = 65536
        self.hist_stride_bytes = ((self.num_experts * 4 + 255) // 256) * 256
        tail_bytes = max(2048, 2 * self.hist_stride_bytes if self.packed_m8 else 2048)
        self.shared_words = (self.lut_bytes + tail_bytes) // 4
        self.smem_carveout = _cooperative_smem_carveout(
            blocks_per_sm=1,
            shared_bytes=self.shared_words * 4,
            shared_mem_per_sm=int(max_shared_mem),
        )

    @cute.jit
    def _grid_barrier(self, locks_ptr: cute.Pointer, tid: Int32, grid_x: Int32):
        cute.arch.sync_threads()
        if tid == Int32(0):
            base = Int64(locks_ptr.toint())
            count_addr = base
            sense_addr = base + Int64(4)
            old_sense = ld_global_acquire_i32(sense_addr)
            threadfence()
            old_count = atomic_add_global_i32(count_addr, Int32(1))
            if old_count == grid_x - Int32(1):
                st_global_i32(count_addr, Int32(0))
                threadfence()
                red_add_global_release_i32(sense_addr, Int32(1))
            else:
                sense = old_sense
                while sense == old_sense:
                    sense = ld_global_acquire_i32(sense_addr)
        cute.arch.sync_threads()

    @cute.jit
    def _sigmoid(self, x: Float32) -> Float32:
        return Float32(1.0) / (Float32(1.0) + cute.math.exp(-x, fastmath=True))

    @cute.jit
    def __call__(
        self,
        x_in_ptr: cute.Pointer,
        rot_a_ptr: cute.Pointer,
        w13_ptr: cute.Pointer,
        w2_ptr: cute.Pointer,
        w13_gs_ptr: cute.Pointer,
        w2_gs_ptr: cute.Pointer,
        suh_ptr: cute.Pointer,
        svh_ptr: cute.Pointer,
        rot_scales_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        topk_w_ptr: cute.Pointer,
        packed_idx_ptr: cute.Pointer,
        block_exp_ptr: cute.Pointer,
        packed_cnt_ptr: cute.Pointer,
        fc1_f32_ptr: cute.Pointer,
        act_f16_ptr: cute.Pointer,
        fc2_f32_ptr: cute.Pointer,
        out_bf16_ptr: cute.Pointer,
        locks_ptr: cute.Pointer,
        active_m: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x_in_ptr,
            rot_a_ptr,
            w13_ptr,
            w2_ptr,
            w13_gs_ptr,
            w2_gs_ptr,
            suh_ptr,
            svh_ptr,
            rot_scales_ptr,
            lut_ptr,
            topk_ids_ptr,
            topk_w_ptr,
            packed_idx_ptr,
            block_exp_ptr,
            packed_cnt_ptr,
            fc1_f32_ptr,
            act_f16_ptr,
            fc2_f32_ptr,
            out_bf16_ptr,
            locks_ptr,
            active_m,
        ).launch(
            grid=(self.sms, 1, 1),
            block=[self.cta_threads, 1, 1],
            min_blocks_per_mp=1,
            cooperative=True,
            preferred_smem_carveout=self.smem_carveout,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        x_in_ptr: cute.Pointer,
        rot_a_ptr: cute.Pointer,
        w13_ptr: cute.Pointer,
        w2_ptr: cute.Pointer,
        w13_gs_ptr: cute.Pointer,
        w2_gs_ptr: cute.Pointer,
        suh_ptr: cute.Pointer,
        svh_ptr: cute.Pointer,
        rot_scales_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        topk_w_ptr: cute.Pointer,
        packed_idx_ptr: cute.Pointer,
        block_exp_ptr: cute.Pointer,
        packed_cnt_ptr: cute.Pointer,
        fc1_f32_ptr: cute.Pointer,
        act_f16_ptr: cute.Pointer,
        fc2_f32_ptr: cute.Pointer,
        out_bf16_ptr: cute.Pointer,
        locks_ptr: cute.Pointer,
        active_m: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_x_raw, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)
        cta = Int32(bidx)
        grid_x = Int32(grid_x_raw)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        gwarp = cta * Int32(self.warps_per_cta) + warp
        gw_stride = grid_x * Int32(self.warps_per_cta)
        gtid = cta * Int32(self.cta_threads) + tid
        gt_stride = grid_x * Int32(self.cta_threads)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, self.shared_words],
                1024,
            ]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())
        lut_smem_i32 = smem_base
        lut_g_i64 = Int64(lut_ptr.toint())

        # Phase 0A: Async 64 KiB direct LUT copy
        chunks = self.lut_bytes // 16
        for i in cutlass.range_constexpr(
            (chunks + self.cta_threads - 1) // self.cta_threads
        ):
            ch = Int32(i * self.cta_threads) + tid
            if ch < Int32(chunks):
                cp_async4_shared_global(
                    lut_smem_i32 + ch * Int32(16),
                    lut_g_i64 + Int64(ch) * Int64(16),
                )
        cute.arch.cp_async_commit_group()

        live_routes = active_m * Int32(self.topk)
        ids_t = cute.make_tensor(
            topk_ids_ptr, layout=cute.make_layout((Int64(live_routes),), stride=(1,))
        )
        w_t = cute.make_tensor(
            topk_w_ptr, layout=cute.make_layout((Int64(live_routes),), stride=(1,))
        )
        pidx_t = cute.make_tensor(
            packed_idx_ptr, layout=cute.make_layout((Int64(1 << 24),), stride=(1,))
        )
        bexp_t = cute.make_tensor(
            block_exp_ptr, layout=cute.make_layout((Int64(1 << 20),), stride=(1,))
        )
        pcnt_t = cute.make_tensor(
            packed_cnt_ptr, layout=cute.make_layout((1,), stride=(1,))
        )

        # Phase 0D: In-kernel 1-CTA M8 route packer on last CTA
        if cutlass.const_expr(self.packed_m8):
            if cta == grid_x - Int32(1):
                cnt_base = smem_base + Int32(self.tail_off)
                off_base = smem_base + Int32(self.tail_off + self.hist_stride_bytes)
                ei = tid
                while ei < Int32(self.num_experts):
                    st_shared_i32(cnt_base + ei * Int32(4), Int32(0))
                    ei += Int32(self.cta_threads)
                cute.arch.sync_threads()
                ri = tid
                while ri < live_routes:
                    ex = ids_t[Int64(ri)].to(Int32)
                    if ex >= Int32(0) and ex < Int32(self.num_experts):
                        atomic_add_shared_i32(cnt_base + ex * Int32(4), Int32(1))
                    ri += Int32(self.cta_threads)
                cute.arch.sync_threads()
                if warp == Int32(0):
                    running = Int32(0)
                    for ch_e in cutlass.range_constexpr((self.num_experts + 31) // 32):
                        e_idx = Int32(ch_e * 32) + lane
                        c_val = Int32(0)
                        if e_idx < Int32(self.num_experts):
                            c_val = ld_shared_i32(cnt_base + e_idx * Int32(4))
                        blks = (c_val + Int32(7)) >> Int32(3)
                        scan = blks
                        for off_s in (1, 2, 4, 8, 16):
                            up = cute.arch.shuffle_sync_up(scan, offset=off_s)
                            if lane >= Int32(off_s):
                                scan = scan + up
                        excl = running + scan - blks
                        if e_idx < Int32(self.num_experts):
                            st_shared_i32(off_base + e_idx * Int32(4), excl)
                            st_shared_i32(cnt_base + e_idx * Int32(4), Int32(0))
                        tot_chunk = cute.arch.shuffle_sync(scan, Int32(31))
                        running = running + tot_chunk
                    if lane == Int32(0):
                        pcnt_t[Int32(0)] = running * Int32(8)
                cute.arch.sync_threads()
                tot_blks = _ld_global_cg_i32(Int64(packed_cnt_ptr.toint())) // Int32(8)
                si = tid
                while si < tot_blks * Int32(8):
                    pidx_t[Int64(si)] = live_routes
                    si += Int32(self.cta_threads)
                ei = tid
                while ei < Int32(self.num_experts):
                    b0 = ld_shared_i32(off_base + ei * Int32(4))
                    b1 = tot_blks
                    if ei + Int32(1) < Int32(self.num_experts):
                        b1 = ld_shared_i32(off_base + (ei + Int32(1)) * Int32(4))
                    bi = b0
                    while bi < b1:
                        bexp_t[Int64(bi)] = ei
                        bi += Int32(1)
                    ei += Int32(self.cta_threads)
                cute.arch.sync_threads()
                ri = tid
                while ri < live_routes:
                    ex = ids_t[Int64(ri)].to(Int32)
                    if ex >= Int32(0) and ex < Int32(self.num_experts):
                        slot = atomic_add_shared_i32(cnt_base + ex * Int32(4), Int32(1))
                        b0 = ld_shared_i32(off_base + ex * Int32(4))
                        pidx_t[Int64(b0 * Int32(8) + slot)] = ri
                    ri += Int32(self.cta_threads)

        # Phase 0B: InputRot (H128 -> H4 -> *suh -> H128)
        nblk_h = Int32(self.hidden_size // 512)
        rot_units = active_m * nblk_h
        if gwarp < rot_units:
            token = gwarp // nblk_h
            blk = gwarp - token * nblk_h
            col0 = blk * Int32(512) + lane * Int32(4)
            x_t = cute.make_tensor(
                x_in_ptr,
                layout=cute.make_layout(
                    (Int64(active_m) * Int64(self.hidden_size),), stride=(1,)
                ),
            )
            s_t = cute.make_tensor(
                suh_ptr, layout=cute.make_layout((Int64(self.hidden_size),), stride=(1,))
            )
            r_t = cute.make_tensor(
                rot_a_ptr,
                layout=cute.make_layout(
                    (Int64(active_m) * Int64(self.hidden_size),), stride=(1,)
                ),
            )
            xb = Int64(token) * Int64(self.hidden_size) + Int64(col0)
            vals = cute.make_rmem_tensor((16,), Float32)
            for g in cutlass.range_constexpr(4):
                off = Int64(g * 128)
                v0 = cutlass.Float16(x_t[xb + off + Int64(0)].to(Float32)).to(Float32)
                v1 = cutlass.Float16(x_t[xb + off + Int64(1)].to(Float32)).to(Float32)
                v2 = cutlass.Float16(x_t[xb + off + Int64(2)].to(Float32)).to(Float32)
                v3 = cutlass.Float16(x_t[xb + off + Int64(3)].to(Float32)).to(Float32)
                v0, v1, v2, v3 = _had128_quad_f32(v0, v1, v2, v3, lane)
                vals[g * 4 + 0], vals[g * 4 + 1], vals[g * 4 + 2], vals[g * 4 + 3] = (
                    v0,
                    v1,
                    v2,
                    v3,
                )
            cc = cute.make_rmem_tensor((16,), Float32)
            for r in cutlass.range_constexpr(4):
                c0, c1, c2, c3 = _had4_norm_f32(
                    vals[r], vals[4 + r], vals[8 + r], vals[12 + r]
                )
                cc[r], cc[4 + r], cc[8 + r], cc[12 + r] = c0, c1, c2, c3
            for g in cutlass.range_constexpr(4):
                off = Int64(g * 128)
                c0 = cutlass.Float16(
                    cc[g * 4 + 0] * s_t[Int64(col0) + off + Int64(0)].to(Float32)
                ).to(Float32)
                c1 = cutlass.Float16(
                    cc[g * 4 + 1] * s_t[Int64(col0) + off + Int64(1)].to(Float32)
                ).to(Float32)
                c2 = cutlass.Float16(
                    cc[g * 4 + 2] * s_t[Int64(col0) + off + Int64(2)].to(Float32)
                ).to(Float32)
                c3 = cutlass.Float16(
                    cc[g * 4 + 3] * s_t[Int64(col0) + off + Int64(3)].to(Float32)
                ).to(Float32)
                o0, o1, o2, o3 = _had128_quad_f32(c0, c1, c2, c3, lane)
                r_t[xb + off + Int64(0)] = cutlass.Float16(o0)
                r_t[xb + off + Int64(1)] = cutlass.Float16(o1)
                r_t[xb + off + Int64(2)] = cutlass.Float16(o2)
                r_t[xb + off + Int64(3)] = cutlass.Float16(o3)

        # Phase 0C: Zero fc2_f32 (and fc1_f32 when fc1_split_k > 1)
        fc2_acc = cute.make_tensor(
            fc2_f32_ptr,
            layout=cute.make_layout(
                (Int64(active_m) * Int64(self.hidden_size),), stride=(1,)
            ),
        )
        zi = gtid
        z2_tot = active_m * Int32(self.hidden_size)
        while zi < z2_tot:
            fc2_acc[Int64(zi)] = Float32(0.0)
            zi += gt_stride
        fc1_acc = cute.make_tensor(
            fc1_f32_ptr,
            layout=cute.make_layout(
                (Int64(live_routes) * Int64(2 * self.intermediate_size),), stride=(1,)
            ),
        )
        if cutlass.const_expr(self.fc1_split_k > 1):
            zi = gtid
            z1_tot = live_routes * Int32(2 * self.intermediate_size)
            while zi < z1_tot:
                fc1_acc[Int64(zi)] = Float32(0.0)
                zi += gt_stride

        cute.arch.cp_async_wait_group(0)
        self._grid_barrier(locks_ptr, tid, grid_x)

        ia, ib, s2, _ = trellis256_lane_geom_bits(lane, 0, 8, 2)
        s2_hi = s2 + Int32(8)
        group = lane >> Int32(2)
        tid_g = lane & Int32(3)
        k_lo_off = Int64(tid_g * Int32(2)) * Int64(2)
        k_hi_off = Int64(tid_g * Int32(2) + Int32(8)) * Int64(2)

        w13_gs = cute.make_tensor(
            w13_gs_ptr, layout=cute.make_layout((Int64(self.num_experts),), stride=(1,))
        )
        w2_gs = cute.make_tensor(
            w2_gs_ptr, layout=cute.make_layout((Int64(self.num_experts),), stride=(1,))
        )
        pidx_base = Int64(packed_idx_ptr.toint())
        bexp_base = Int64(block_exp_ptr.toint())
        pcnt_base = Int64(packed_cnt_ptr.toint())
        num_blocks = (
            (_ld_global_cg_i32(pcnt_base) // Int32(8))
            if cutlass.const_expr(self.packed_m8)
            else live_routes
        )

        # Phase 1: Pipelined Persistent FC1
        fc1_pairs_total = Int32(2 * self.fc1_n_pairs_half)
        sk1 = Int32(self.fc1_split_k)
        fc1_tasks_per_blk = fc1_pairs_total * sk1
        fc1_total_tasks = num_blocks * fc1_tasks_per_blk
        fc1_kt_stride = Int64(self.fc1_n_tiles_half * 16 * 4)
        rot_a_base = Int64(rot_a_ptr.toint())
        w13_base = Int64(w13_ptr.toint())
        fc1_f32_base = Int64(fc1_f32_ptr.toint())

        task = gwarp
        while task < fc1_total_tasks:
            rb = task // fc1_tasks_per_blk
            rem = task - rb * fc1_tasks_per_blk
            pair_g = rem // sk1
            ks = rem - pair_g * sk1

            proj = Int32(0)
            pair_l = pair_g
            if pair_g >= Int32(self.fc1_n_pairs_half):
                proj = Int32(1)
                pair_l = pair_g - Int32(self.fc1_n_pairs_half)
            n16_0 = pair_l * Int32(2)

            if cutlass.const_expr(self.packed_m8):
                expert = _ld_global_cg_i32(bexp_base + Int64(rb) * Int64(4))
                my_route = _ld_global_cg_i32(pidx_base + (Int64(rb) * Int64(8) + Int64(group)) * Int64(4))
                my_valid = my_route < live_routes
                my_tok = (my_route // Int32(self.topk)) if my_valid else Int32(0)
                ex_valid = True
            else:
                expert = ids_t[Int64(rb)].to(Int32)
                ex_valid = expert >= Int32(0) and expert < Int32(self.num_experts)
                my_route = rb
                my_valid = (group == Int32(0)) and ex_valid
                my_tok = rb // Int32(self.topk)

            if ex_valid:
                a_row_addr = rot_a_base + Int64(my_tok) * Int64(self.hidden_size) * Int64(2)
                w_tile_base = (
                    w13_base
                    + (
                        Int64(proj) * Int64(self.fc1_plane_u32)
                        + Int64(expert) * Int64(self.fc1_expert_u32)
                        + Int64(n16_0 * 16)
                    )
                    * Int64(4)
                )

                d00, d01, d02, d03 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                d10, d11, d12, d13 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)

                kt = ks
                w_cur = ld_global_nc_u32(
                    w_tile_base + Int64(kt) * fc1_kt_stride + Int64(lane) * Int64(4)
                )
                a_lo_cur = Uint32(0)
                a_hi_cur = Uint32(0)
                if my_valid:
                    kb = Int64(kt) * Int64(32)
                    a_lo_cur = _ld_global_ca_u32(a_row_addr + kb + k_lo_off)
                    a_hi_cur = _ld_global_ca_u32(a_row_addr + kb + k_hi_off)

                while kt < Int32(self.fc1_k_tiles):
                    kt_next = kt + sk1
                    w_nxt = Uint32(0)
                    a_lo_nxt = Uint32(0)
                    a_hi_nxt = Uint32(0)
                    if kt_next < Int32(self.fc1_k_tiles):
                        w_nxt = ld_global_nc_u32(
                            w_tile_base + Int64(kt_next) * fc1_kt_stride + Int64(lane) * Int64(4)
                        )
                        if my_valid:
                            kb_n = Int64(kt_next) * Int64(32)
                            a_lo_nxt = _ld_global_ca_u32(a_row_addr + kb_n + k_lo_off)
                            a_hi_nxt = _ld_global_ca_u32(a_row_addr + kb_n + k_hi_off)

                    ta0 = Uint32(cute.arch.shuffle_sync(w_cur, ia))
                    tb0 = Uint32(cute.arch.shuffle_sync(w_cur, ib))
                    wa0 = _shf_r_wrap_b32(tb0, ta0, s2)
                    wb0 = _shf_r_wrap_b32(tb0, ta0, s2_hi)
                    el0, eh0 = packed_decode_lut_e4m3_direct_to_e4m3x8(
                        wa0, wb0, lut_smem_i32, 2, in_shared=True
                    )
                    o0, o1 = fp8x4_e4m3_to_half2x2(el0)
                    o2, o3 = fp8x4_e4m3_to_half2x2(eh0)
                    d00, d01, d02, d03 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                        d00, d01, d02, d03, o0, o2, o1, o3, a_lo_cur, a_hi_cur
                    )

                    ta1 = Uint32(cute.arch.shuffle_sync(w_cur, ia + Int32(16)))
                    tb1 = Uint32(cute.arch.shuffle_sync(w_cur, ib + Int32(16)))
                    wa1 = _shf_r_wrap_b32(tb1, ta1, s2)
                    wb1 = _shf_r_wrap_b32(tb1, ta1, s2_hi)
                    el1, eh1 = packed_decode_lut_e4m3_direct_to_e4m3x8(
                        wa1, wb1, lut_smem_i32, 2, in_shared=True
                    )
                    p0, p1 = fp8x4_e4m3_to_half2x2(el1)
                    p2, p3 = fp8x4_e4m3_to_half2x2(eh1)
                    d10, d11, d12, d13 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                        d10, d11, d12, d13, p0, p2, p1, p3, a_lo_cur, a_hi_cur
                    )

                    w_cur = w_nxt
                    a_lo_cur, a_hi_cur = a_lo_nxt, a_hi_nxt
                    kt = kt_next

                gs = w13_gs[Int64(expert)]
                col_base = Int64(proj) * Int64(self.intermediate_size) + Int64(n16_0 * 16)
                if cutlass.const_expr(not self.packed_m8):
                    if tid_g == Int32(0):
                        rbase = Int64(rb) * Int64(2 * self.intermediate_size) + col_base
                        if cutlass.const_expr(self.fc1_split_k > 1):
                            red_add_global_f32(fc1_f32_base + (rbase + Int64(group)) * Int64(4), d00 * gs)
                            red_add_global_f32(fc1_f32_base + (rbase + Int64(group + Int32(8))) * Int64(4), d02 * gs)
                            red_add_global_f32(fc1_f32_base + (rbase + Int64(group + Int32(16))) * Int64(4), d10 * gs)
                            red_add_global_f32(fc1_f32_base + (rbase + Int64(group + Int32(24))) * Int64(4), d12 * gs)
                        else:
                            fc1_acc[rbase + Int64(group)] = d00 * gs
                            fc1_acc[rbase + Int64(group + Int32(8))] = d02 * gs
                            fc1_acc[rbase + Int64(group + Int32(16))] = d10 * gs
                            fc1_acc[rbase + Int64(group + Int32(24))] = d12 * gs
                else:
                    rt0 = _ld_global_cg_i32(pidx_base + (Int64(rb) * Int64(8) + Int64(tid_g * Int32(2))) * Int64(4))
                    rt1 = _ld_global_cg_i32(pidx_base + (Int64(rb) * Int64(8) + Int64(tid_g * Int32(2) + Int32(1))) * Int64(4))
                    if rt0 < live_routes:
                        rb0 = Int64(rt0) * Int64(2 * self.intermediate_size) + col_base
                        if cutlass.const_expr(self.fc1_split_k > 1):
                            red_add_global_f32(fc1_f32_base + (rb0 + Int64(group)) * Int64(4), d00 * gs)
                            red_add_global_f32(fc1_f32_base + (rb0 + Int64(group + Int32(8))) * Int64(4), d02 * gs)
                            red_add_global_f32(fc1_f32_base + (rb0 + Int64(group + Int32(16))) * Int64(4), d10 * gs)
                            red_add_global_f32(fc1_f32_base + (rb0 + Int64(group + Int32(24))) * Int64(4), d12 * gs)
                        else:
                            fc1_acc[rb0 + Int64(group)] = d00 * gs
                            fc1_acc[rb0 + Int64(group + Int32(8))] = d02 * gs
                            fc1_acc[rb0 + Int64(group + Int32(16))] = d10 * gs
                            fc1_acc[rb0 + Int64(group + Int32(24))] = d12 * gs
                    if rt1 < live_routes:
                        rb1 = Int64(rt1) * Int64(2 * self.intermediate_size) + col_base
                        if cutlass.const_expr(self.fc1_split_k > 1):
                            red_add_global_f32(fc1_f32_base + (rb1 + Int64(group)) * Int64(4), d01 * gs)
                            red_add_global_f32(fc1_f32_base + (rb1 + Int64(group + Int32(8))) * Int64(4), d03 * gs)
                            red_add_global_f32(fc1_f32_base + (rb1 + Int64(group + Int32(16))) * Int64(4), d11 * gs)
                            red_add_global_f32(fc1_f32_base + (rb1 + Int64(group + Int32(24))) * Int64(4), d13 * gs)
                        else:
                            fc1_acc[rb1 + Int64(group)] = d01 * gs
                            fc1_acc[rb1 + Int64(group + Int32(8))] = d03 * gs
                            fc1_acc[rb1 + Int64(group + Int32(16))] = d11 * gs
                            fc1_acc[rb1 + Int64(group + Int32(24))] = d13 * gs
            task += gw_stride

        self._grid_barrier(locks_ptr, tid, grid_x)

        # Phase 2: SiTU + Intermediate Hadamard
        nblk_i = Int32(self.intermediate_size // 128)
        act_units = live_routes * nblk_i
        rot_t = cute.make_tensor(
            rot_scales_ptr,
            layout=cute.make_layout(
                (Int64(self.num_experts) * Int64(6 * self.intermediate_size),),
                stride=(1,),
            ),
        )
        act_t = cute.make_tensor(
            act_f16_ptr,
            layout=cute.make_layout(
                (Int64(live_routes) * Int64(self.intermediate_size),), stride=(1,)
            ),
        )
        isz = Int32(self.intermediate_size)
        chunk = lane >> Int32(3)
        chunk_lane = lane & Int32(7)
        slot = chunk & Int32(1)
        u = gwarp
        while u < act_units:
            row = u // nblk_i
            post_block = u - row * nblk_i
            expert = ids_t[Int64(row)].to(Int32)
            if expert >= Int32(0) and expert < Int32(self.num_experts):
                rot_base = Int64(expert) * Int64(6 * self.intermediate_size)
                p0 = post_block * Int32(2)
                ab = cute.make_rmem_tensor((8,), Float32)
                for hi in cutlass.range_constexpr(2):
                    pre_block = p0 + Int32(hi)
                    cg = pre_block * Int32(2) + (chunk >> Int32(1))
                    coord = cg * Int32(32) + chunk_lane * Int32(4)
                    fb = Int64(row) * Int64(2 * self.intermediate_size) + Int64(
                        slot * isz + coord
                    )
                    sb = rot_base + Int64(slot * isz + coord)
                    gb = (
                        rot_base
                        + Int64(3 * self.intermediate_size)
                        + Int64(pre_block * Int32(128) + lane * Int32(4))
                    )
                    f0, f1, f2, f3 = _ld_global_cg_v4_f32(fc1_f32_base + fb * Int64(4))
                    h0, h1, h2, h3 = _had128_quad_f32(f0, f1, f2, f3, lane)
                    h0 = h0 * rot_t[sb + Int64(0)].to(Float32)
                    h1 = h1 * rot_t[sb + Int64(1)].to(Float32)
                    h2 = h2 * rot_t[sb + Int64(2)].to(Float32)
                    h3 = h3 * rot_t[sb + Int64(3)].to(Float32)
                    h0, h1, h2, h3 = _had128_quad_f32(h0, h1, h2, h3, lane)
                    ab[hi * 4 + 0] = h0 * rot_t[gb + Int64(0)].to(Float32)
                    ab[hi * 4 + 1] = h1 * rot_t[gb + Int64(1)].to(Float32)
                    ab[hi * 4 + 2] = h2 * rot_t[gb + Int64(2)].to(Float32)
                    ab[hi * 4 + 3] = h3 * rot_t[gb + Int64(3)].to(Float32)
                beta = Float32(SITU_DEFAULT_BETA)
                lbeta = Float32(SITU_DEFAULT_LINEAR_BETA)
                aa0 = (
                    beta
                    * cute.math.tanh(ab[0] / beta, fastmath=True)
                    * self._sigmoid(ab[0])
                    * lbeta
                    * cute.math.tanh(ab[1] / lbeta, fastmath=True)
                )
                aa1 = (
                    beta
                    * cute.math.tanh(ab[2] / beta, fastmath=True)
                    * self._sigmoid(ab[2])
                    * lbeta
                    * cute.math.tanh(ab[3] / lbeta, fastmath=True)
                )
                bb0 = (
                    beta
                    * cute.math.tanh(ab[4] / beta, fastmath=True)
                    * self._sigmoid(ab[4])
                    * lbeta
                    * cute.math.tanh(ab[5] / lbeta, fastmath=True)
                )
                bb1 = (
                    beta
                    * cute.math.tanh(ab[6] / beta, fastmath=True)
                    * self._sigmoid(ab[6])
                    * lbeta
                    * cute.math.tanh(ab[7] / lbeta, fastmath=True)
                )
                s0 = (lane & Int32(15)) << Int32(1)
                s1 = s0 + Int32(1)
                av0, av1 = cute.arch.shuffle_sync(aa0, s0), cute.arch.shuffle_sync(aa1, s0)
                av2, av3 = cute.arch.shuffle_sync(aa0, s1), cute.arch.shuffle_sync(aa1, s1)
                bv0, bv1 = cute.arch.shuffle_sync(bb0, s0), cute.arch.shuffle_sync(bb1, s0)
                bv2, bv3 = cute.arch.shuffle_sync(bb0, s1), cute.arch.shuffle_sync(bb1, s1)
                v0, v1, v2, v3 = av0, av1, av2, av3
                if lane >= Int32(16):
                    v0, v1, v2, v3 = bv0, bv1, bv2, bv3
                col0 = post_block * Int32(128) + lane * Int32(4)
                sgb = rot_base + Int64(5 * self.intermediate_size) + Int64(col0)
                v0 = v0 * rot_t[sgb + Int64(0)].to(Float32)
                v1 = v1 * rot_t[sgb + Int64(1)].to(Float32)
                v2 = v2 * rot_t[sgb + Int64(2)].to(Float32)
                v3 = v3 * rot_t[sgb + Int64(3)].to(Float32)
                v0, v1, v2, v3 = _had128_quad_f32(v0, v1, v2, v3, lane)
                dnb = rot_base + Int64(2 * self.intermediate_size) + Int64(col0)
                v0 = v0 * rot_t[dnb + Int64(0)].to(Float32)
                v1 = v1 * rot_t[dnb + Int64(1)].to(Float32)
                v2 = v2 * rot_t[dnb + Int64(2)].to(Float32)
                v3 = v3 * rot_t[dnb + Int64(3)].to(Float32)
                v0, v1, v2, v3 = _had128_quad_f32(v0, v1, v2, v3, lane)
                ob = Int64(row) * Int64(self.intermediate_size) + Int64(col0)
                act_t[ob + Int64(0)] = cutlass.Float16(v0)
                act_t[ob + Int64(1)] = cutlass.Float16(v1)
                act_t[ob + Int64(2)] = cutlass.Float16(v2)
                act_t[ob + Int64(3)] = cutlass.Float16(v3)
            u += gw_stride

        self._grid_barrier(locks_ptr, tid, grid_x)

        # Phase 3: Pipelined Persistent FC2 with fc2_split_k
        sk2 = Int32(self.fc2_split_k)
        fc2_tasks_per_blk = Int32(self.fc2_n_pairs) * sk2
        fc2_total_tasks = num_blocks * fc2_tasks_per_blk
        fc2_kt_stride = Int64(self.fc2_n_tiles * 16 * 4)
        act_base = Int64(act_f16_ptr.toint())
        w2_base = Int64(w2_ptr.toint())
        fc2_f32_base = Int64(fc2_f32_ptr.toint())

        task = gwarp
        while task < fc2_total_tasks:
            rb = task // fc2_tasks_per_blk
            rem = task - rb * fc2_tasks_per_blk
            pair_n = rem // sk2
            ks2 = rem - pair_n * sk2
            n16_0 = pair_n * Int32(2)

            if cutlass.const_expr(self.packed_m8):
                expert = _ld_global_cg_i32(bexp_base + Int64(rb) * Int64(4))
                my_route = _ld_global_cg_i32(pidx_base + (Int64(rb) * Int64(8) + Int64(group)) * Int64(4))
                my_valid = my_route < live_routes
                safe_r = my_route if my_valid else Int32(0)
                ex_valid = True
            else:
                expert = ids_t[Int64(rb)].to(Int32)
                ex_valid = expert >= Int32(0) and expert < Int32(self.num_experts)
                my_route = rb
                my_valid = (group == Int32(0)) and ex_valid
                safe_r = rb

            if ex_valid:
                act_row_addr = act_base + Int64(safe_r) * Int64(self.intermediate_size) * Int64(2)
                w_tile_base = (
                    w2_base
                    + (Int64(expert) * Int64(self.fc2_expert_u32) + Int64(n16_0 * 16))
                    * Int64(4)
                )

                d00, d01, d02, d03 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                d10, d11, d12, d13 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)

                kt = ks2
                w_cur = ld_global_nc_u32(
                    w_tile_base + Int64(kt) * fc2_kt_stride + Int64(lane) * Int64(4)
                )
                a_lo_cur = Uint32(0)
                a_hi_cur = Uint32(0)
                if my_valid:
                    kb = Int64(kt) * Int64(32)
                    a_lo_cur = _ld_global_ca_u32(act_row_addr + kb + k_lo_off)
                    a_hi_cur = _ld_global_ca_u32(act_row_addr + kb + k_hi_off)

                while kt < Int32(self.fc2_k_tiles):
                    kt_next = kt + sk2
                    w_nxt = Uint32(0)
                    a_lo_nxt = Uint32(0)
                    a_hi_nxt = Uint32(0)
                    if kt_next < Int32(self.fc2_k_tiles):
                        w_nxt = ld_global_nc_u32(
                            w_tile_base + Int64(kt_next) * fc2_kt_stride + Int64(lane) * Int64(4)
                        )
                        if my_valid:
                            kb_n = Int64(kt_next) * Int64(32)
                            a_lo_nxt = _ld_global_ca_u32(act_row_addr + kb_n + k_lo_off)
                            a_hi_nxt = _ld_global_ca_u32(act_row_addr + kb_n + k_hi_off)

                    ta0 = Uint32(cute.arch.shuffle_sync(w_cur, ia))
                    tb0 = Uint32(cute.arch.shuffle_sync(w_cur, ib))
                    wa0 = _shf_r_wrap_b32(tb0, ta0, s2)
                    wb0 = _shf_r_wrap_b32(tb0, ta0, s2_hi)
                    el0, eh0 = packed_decode_lut_e4m3_direct_to_e4m3x8(
                        wa0, wb0, lut_smem_i32, 2, in_shared=True
                    )
                    o0, o1 = fp8x4_e4m3_to_half2x2(el0)
                    o2, o3 = fp8x4_e4m3_to_half2x2(eh0)
                    d00, d01, d02, d03 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                        d00, d01, d02, d03, o0, o2, o1, o3, a_lo_cur, a_hi_cur
                    )

                    ta1 = Uint32(cute.arch.shuffle_sync(w_cur, ia + Int32(16)))
                    tb1 = Uint32(cute.arch.shuffle_sync(w_cur, ib + Int32(16)))
                    wa1 = _shf_r_wrap_b32(tb1, ta1, s2)
                    wb1 = _shf_r_wrap_b32(tb1, ta1, s2_hi)
                    el1, eh1 = packed_decode_lut_e4m3_direct_to_e4m3x8(
                        wa1, wb1, lut_smem_i32, 2, in_shared=True
                    )
                    p0, p1 = fp8x4_e4m3_to_half2x2(el1)
                    p2, p3 = fp8x4_e4m3_to_half2x2(eh1)
                    d10, d11, d12, d13 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                        d10, d11, d12, d13, p0, p2, p1, p3, a_lo_cur, a_hi_cur
                    )

                    w_cur = w_nxt
                    a_lo_cur, a_hi_cur = a_lo_nxt, a_hi_nxt
                    kt = kt_next

                gs2 = w2_gs[Int64(expert)]
                col0 = Int64(n16_0 * 16)
                if cutlass.const_expr(not self.packed_m8):
                    if tid_g == Int32(0):
                        sc = gs2 * w_t[Int64(rb)]
                        tok = rb // Int32(self.topk)
                        ob = Int64(tok) * Int64(self.hidden_size) + col0
                        red_add_global_f32(fc2_f32_base + (ob + Int64(group)) * Int64(4), d00 * sc)
                        red_add_global_f32(fc2_f32_base + (ob + Int64(group + Int32(8))) * Int64(4), d02 * sc)
                        red_add_global_f32(fc2_f32_base + (ob + Int64(group + Int32(16))) * Int64(4), d10 * sc)
                        red_add_global_f32(fc2_f32_base + (ob + Int64(group + Int32(24))) * Int64(4), d12 * sc)
                else:
                    rt0 = _ld_global_cg_i32(pidx_base + (Int64(rb) * Int64(8) + Int64(tid_g * Int32(2))) * Int64(4))
                    rt1 = _ld_global_cg_i32(pidx_base + (Int64(rb) * Int64(8) + Int64(tid_g * Int32(2) + Int32(1))) * Int64(4))
                    if rt0 < live_routes:
                        sc0 = gs2 * w_t[Int64(rt0)]
                        ob0 = Int64(rt0 // Int32(self.topk)) * Int64(self.hidden_size) + col0
                        red_add_global_f32(fc2_f32_base + (ob0 + Int64(group)) * Int64(4), d00 * sc0)
                        red_add_global_f32(fc2_f32_base + (ob0 + Int64(group + Int32(8))) * Int64(4), d02 * sc0)
                        red_add_global_f32(fc2_f32_base + (ob0 + Int64(group + Int32(16))) * Int64(4), d10 * sc0)
                        red_add_global_f32(fc2_f32_base + (ob0 + Int64(group + Int32(24))) * Int64(4), d12 * sc0)
                    if rt1 < live_routes:
                        sc1 = gs2 * w_t[Int64(rt1)]
                        ob1 = Int64(rt1 // Int32(self.topk)) * Int64(self.hidden_size) + col0
                        red_add_global_f32(fc2_f32_base + (ob1 + Int64(group)) * Int64(4), d01 * sc1)
                        red_add_global_f32(fc2_f32_base + (ob1 + Int64(group + Int32(8))) * Int64(4), d03 * sc1)
                        red_add_global_f32(fc2_f32_base + (ob1 + Int64(group + Int32(16))) * Int64(4), d11 * sc1)
                        red_add_global_f32(fc2_f32_base + (ob1 + Int64(group + Int32(24))) * Int64(4), d13 * sc1)
            task += gw_stride

        self._grid_barrier(locks_ptr, tid, grid_x)

        # Phase 4: Inlined BroadcastSvhFinalize (4 warps/CTA -> BF16 output)
        svh_t = cute.make_tensor(
            svh_ptr, layout=cute.make_layout((Int64(self.hidden_size),), stride=(1,))
        )
        out_t = cute.make_tensor(
            out_bf16_ptr,
            layout=cute.make_layout(
                (Int64(active_m) * Int64(self.hidden_size),), stride=(1,)
            ),
        )
        u_fin = cta
        tot_fin = active_m * nblk_h
        while u_fin < tot_fin:
            token = u_fin // nblk_h
            blk = u_fin - token * nblk_h
            block_col = blk * Int32(512)
            if warp < Int32(4):
                col0_f = block_col + warp * Int32(128) + lane * Int32(4)
                base_f = Int64(token) * Int64(self.hidden_size) + Int64(col0_f)
                a0, a1, a2, a3 = _ld_global_cg_v4_f32(fc2_f32_base + base_f * Int64(4))
                a0, a1, a2, a3 = _had128_quad_f32(a0, a1, a2, a3, lane)
                a0 = a0 * svh_t[Int64(col0_f + Int32(0))].to(Float32)
                a1 = a1 * svh_t[Int64(col0_f + Int32(1))].to(Float32)
                a2 = a2 * svh_t[Int64(col0_f + Int32(2))].to(Float32)
                a3 = a3 * svh_t[Int64(col0_f + Int32(3))].to(Float32)
                a0, a1, a2, a3 = _had128_quad_f32(a0, a1, a2, a3, lane)
                sb_off = Int32(self.tail_off) + (
                    warp * Int32(128) + lane * Int32(4)
                ) * Int32(4)
                st_shared_f32(smem_base + sb_off + Int32(0), a0)
                st_shared_f32(smem_base + sb_off + Int32(4), a1)
                st_shared_f32(smem_base + sb_off + Int32(8), a2)
                st_shared_f32(smem_base + sb_off + Int32(12), a3)
            cute.arch.sync_threads()
            if tid < Int32(128):
                sb0 = smem_base + Int32(self.tail_off) + tid * Int32(4)
                h0, h1, h2, h3 = _had4_norm_f32(
                    ld_shared_f32(sb0),
                    ld_shared_f32(sb0 + Int32(512)),
                    ld_shared_f32(sb0 + Int32(1024)),
                    ld_shared_f32(sb0 + Int32(1536)),
                )
                ob_f = Int64(token) * Int64(self.hidden_size) + Int64(block_col + tid)
                out_t[ob_f] = cutlass.BFloat16(h0)
                out_t[ob_f + Int64(128)] = cutlass.BFloat16(h1)
                out_t[ob_f + Int64(256)] = cutlass.BFloat16(h2)
                out_t[ob_f + Int64(384)] = cutlass.BFloat16(h3)
            cute.arch.sync_threads()
            u_fin += grid_x


@dataclass(frozen=True)
class W4A16TrellisDecodeMmaCompileResult:
    compiled: object
    size_m: int
    hidden_size: int
    intermediate_size: int
    num_experts: int
    top_k: int
    cta_threads: int
    fc1_split_k: int
    fc2_split_k: int
    packed_m8: bool
    moe_block_size: int = 8
    broadcast_suh: bool = True
    prefill_fused_sum_fp32: bool = False
    tc_decode_fused_sum: bool = False
    direct_topk_routes: bool = False
    use_expert_map: bool = False
    trellis_decode_mma: bool = True


_TRELLIS_DECODE_MMA_CACHE: dict[tuple, W4A16TrellisDecodeMmaCompileResult] = {}
register_program_cache(_TRELLIS_DECODE_MMA_CACHE)


def trellis_decode_mma_enabled() -> bool:
    return os.environ.get("B12X_TRELLIS_DECODE_MMA", "1") != "0"


def trellis_decode_mma_schedule(m: int) -> tuple[int, int, int, bool] | None:
    """Return (cta_threads, fc1_split_k, fc2_split_k, packed_m8) for 250 W CUPTI-verified strict-win regimes.

    9-GPU 250 W CUPTI ground truth on Kimi K3.1 TP9 (E=896, H=3584, I=384, topk=16):
      - M = 1:      TrellisDecodeMma(768, 16, 4, False) beats PROD W4A16+TopKSum (3.60 vs 3.70 ms).
      - M = 2..15:  PROD W4A16FusedMoeKernel (inkernel_route_pack=2 + 64 KiB direct LUT + dynamic
                    stripe split-K) wins under real correlated speculative routing.
      - M = 16..32: TrellisDecodeMma(512, 2, 1, True) beats PROD at M=16 (21.31 vs 21.52 ms) and
                    eliminates PROD's +17 ms compact-LUT cliff at M>=17 (21.6..26.4 vs 34.2..44.9 ms).
    """
    m = int(m)
    if m == 1:
        return (768, 16, 4, False)
    if 16 <= m <= 32:
        return (512, 2, 1, True)
    return None


def trellis_decode_mma_eligible(
    *,
    m: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    top_k: int,
    activation: str,
    trellis_bits: int,
    trellis_codebook: str,
    full_rotation: bool,
    intermediate_hadamard: bool,
    rotation_input_dtype: str,
    apply_router_weight_on_input: bool,
    collect_activation_amax: bool,
    max_shared_mem: int,
) -> bool:
    if not trellis_decode_mma_enabled():
        return False
    sched = trellis_decode_mma_schedule(m)
    if sched is None:
        return False
    _, _, _, packed_m8 = sched
    hist_bytes = ((int(num_experts) * 4 + 255) // 256) * 256
    needed_smem = 65536 + max(2048, 2 * hist_bytes if packed_m8 else 2048)
    return bool(
        full_rotation
        and intermediate_hadamard
        and int(trellis_bits) == 2
        and str(trellis_codebook) == LUT_E4M3
        and str(activation) == "situ"
        and str(rotation_input_dtype) == "bf16"
        and not apply_router_weight_on_input
        and not collect_activation_amax
        and int(hidden_size) % 512 == 0
        and int(intermediate_size) % 128 == 0
        and (int(intermediate_size) // 16) % 2 == 0
        and (int(hidden_size) // 16) % 2 == 0
        and int(num_experts) > 0
        and int(top_k) > 0
        and needed_smem <= int(max_shared_mem)
    )


def compile_trellis_decode_mma(
    *,
    size_m: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    top_k: int,
    sms: int,
    max_shared_mem: int,
) -> W4A16TrellisDecodeMmaCompileResult:
    sched = trellis_decode_mma_schedule(size_m)
    if sched is None:
        raise ValueError(f"unsupported trellis decode MMA token count {size_m}")
    cta_threads, fc1_split_k, fc2_split_k, packed_m8 = sched
    cache_key = (
        int(hidden_size),
        int(intermediate_size),
        int(num_experts),
        int(top_k),
        int(sms),
        int(max_shared_mem),
        int(cta_threads),
        int(fc1_split_k),
        int(fc2_split_k),
        bool(packed_m8),
    )
    cached = _TRELLIS_DECODE_MMA_CACHE.get(cache_key)
    if cached is not None:
        return attach_programs(
            W4A16TrellisDecodeMmaCompileResult(
                compiled=cached.compiled,
                size_m=int(size_m),
                hidden_size=int(hidden_size),
                intermediate_size=int(intermediate_size),
                num_experts=int(num_experts),
                top_k=int(top_k),
                cta_threads=int(cta_threads),
                fc1_split_k=int(fc1_split_k),
                fc2_split_k=int(fc2_split_k),
                packed_m8=bool(packed_m8),
            ),
            cached.compiled,
        )
    kernel = TrellisDecodeMma2BitKernel(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        topk=top_k,
        sms=sms,
        max_shared_mem=max_shared_mem,
        cta_threads=cta_threads,
        fc1_split_k=fc1_split_k,
        fc2_split_k=fc2_split_k,
        packed_m8=packed_m8,
    )
    raise_if_kernel_resolution_frozen("cute.compile", target=kernel, cache_key=cache_key)
    compiled = b12x_compile(
        kernel,
        make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
        Int32(1),
        cuda.CUstream(0),
        compile_spec=KernelCompileSpec.from_key(
            "moe.w4a16.trellis_decode_mma", 3, cache_key
        ),
    )
    res = attach_programs(
        W4A16TrellisDecodeMmaCompileResult(
            compiled=compiled,
            size_m=int(size_m),
            hidden_size=int(hidden_size),
            intermediate_size=int(intermediate_size),
            num_experts=int(num_experts),
            top_k=int(top_k),
            cta_threads=int(cta_threads),
            fc1_split_k=int(fc1_split_k),
            fc2_split_k=int(fc2_split_k),
            packed_m8=bool(packed_m8),
        ),
        compiled,
    )
    _TRELLIS_DECODE_MMA_CACHE[cache_key] = res
    return res


def run_trellis_decode_mma(
    *,
    a_input: torch.Tensor,
    prepared: object,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    intermediate_cache13: torch.Tensor,
    intermediate_cache2: torch.Tensor,
    packed_route_indices: torch.Tensor,
    block_expert_ids: torch.Tensor,
    packed_route_count: torch.Tensor,
    rotation_a_gate: torch.Tensor,
    suh_table: torch.Tensor,
    svh_table: torch.Tensor,
    rot_scales: torch.Tensor,
    output: torch.Tensor,
    launcher: W4A16TrellisDecodeMmaCompileResult,
    stream: int,
) -> torch.Tensor:
    m = int(a_input.shape[0])
    h = int(launcher.hidden_size)
    i = int(launcher.intermediate_size)
    topk = int(launcher.top_k)
    fc1_bytes = m * topk * 2 * i * 4
    fc2_off = ((fc1_bytes + 255) // 256) * 256
    fc2_bytes = m * h * 4
    cache13_bytes = intermediate_cache13.numel() * intermediate_cache13.element_size()
    if fc2_off + fc2_bytes > cache13_bytes:
        raise ValueError(
            f"trellis_decode_mma requires {fc2_off + fc2_bytes} bytes in intermediate_cache13, "
            f"got {cache13_bytes}"
        )
    if launcher.packed_m8:
        need_slots = max_packed_route_slots(m * topk, 8, int(launcher.num_experts))
        if packed_route_indices.numel() < need_slots or block_expert_ids.numel() < (need_slots + 7) // 8:
            raise ValueError(
                f"trellis_decode_mma packed_m8 requires {need_slots} route slots, "
                f"got {packed_route_indices.numel()}"
            )
    lut_direct = _trellis256_execution_lut(a_input.device, LUT_E4M3, direct_lut=True)
    cache13_base = intermediate_cache13.data_ptr()
    fc1_ptr = cache13_base
    fc2_ptr = cache13_base + fc2_off
    launcher.compiled(
        make_ptr(cutlass.BFloat16, a_input.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float16, rotation_a_gate.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Int32, prepared.w13.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Int32, prepared.w2.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float32, prepared.w13_global_scale.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float32, prepared.w2_global_scale.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float16, suh_table.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float16, svh_table.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float16, rot_scales.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Uint8, lut_direct.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Int32, topk_ids.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float32, topk_weights.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Int32, packed_route_indices.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Int32, block_expert_ids.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Int32, packed_route_count.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float32, fc1_ptr, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float16, intermediate_cache2.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float32, fc2_ptr, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.BFloat16, output.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Int32, prepared.workspace.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        Int32(m),
        cuda.CUstream(int(stream)),
    )
    return output
