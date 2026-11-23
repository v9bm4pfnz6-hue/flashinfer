"""CuTe DSL fused epilogue collectives for PCIe oneshot channels.

Lives in a standalone leaf module so existing oneshot/all-reduce compile keys
and saved autotuning selections remain unchanged.
"""

from __future__ import annotations

from collections.abc import Callable

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32

from b12x._lib.compiler import KernelCompileSpec
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.compile_plan import attach_programs
from b12x._lib.program_cache import program_cache
from b12x._lib.intrinsics.memory import (
    ld_global_v2_u32,
    ld_global_v4_u32,
    st_global_v2_u32,
    st_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr

from ._cute_intrinsics import (
    add_bf16x2,
    add_f16x2,
    f32_as_u32,
    graph_epoch_arrive,
    ld_acquire_sys_global_v4_u32,
    ld_relaxed_gpu_u32,
    ld_relaxed_sys_global_v4_u32,
    pack_f32x2_to_bf16x2,
    plain_graph_epoch_arrive,
    rsqrt_approx_f32,
    st_release_sys_global_v4_u32,
    st_relaxed_sys_global_v4_u32,
    unpack_bf16x2,
)
from ._oneshot_cute import (
    _GRAPH_ARRIVED_OFFSET,
    _GRAPH_EPOCH_OFFSET,
    _MAX_BLOCKS,
    _MAX_RANKS,
    _PLAIN_GRAPH_ARRIVED_OFFSET,
    _PLAIN_GRAPH_EPOCH_OFFSET,
    _PLAIN_GRAPH_LAST_EPOCH,
    _SELF_COUNTER_BYTES,
    _OneshotLaunch,
    _PackedMath,
)

# Unused words of the first padded peer-flag record (bytes 20..27 of 128).
_EXPERT_RN_EPOCH_OFFSET = _SELF_COUNTER_BYTES + 20
_EXPERT_RN_ARRIVED_OFFSET = _SELF_COUNTER_BYTES + 24
# Tail region inside each rank payload-ready shard, disjoint from <=32-row plain ops
# and self-cleared to zero before every kernel exit: 32 rows * 52 packs + 64 stat packs = 1728 <= 2048.
_EXPERT_RN_TAIL_PACKS = 2048
_EXPERT_RN_STAT_BASE = 1792
_STAT_TAG = 0xFFFFFFFF

_PREPARED_ONESHOT_ADD_LAUNCHERS: set[tuple[object, ...]] = set()
_PREPARED_EXPERT_RN_LAUNCHERS: set[tuple[object, ...]] = set()


def _dummy(dtype, alignment: int):
    return make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=alignment)


class _OneshotAddLaunch(_OneshotLaunch):
    """Plain oneshot all-reduce with fused pre-reduction BF16/FP16 input + addend sum."""

    def __init__(
        self,
        dtype_name: str,
        world_size: int,
        rank: int,
        stage_input: bool,
        device_slot_selection: bool,
        slot_bias: int,
        transport: str,
        threads: int,
    ) -> None:
        if dtype_name not in ("bfloat16", "float16"):
            raise ValueError("fused input addend requires BF16 or FP16")
        super().__init__(
            dtype_name,
            world_size,
            rank,
            stage_input,
            device_slot_selection,
            slot_bias,
            transport,
            threads,
        )

    @cute.jit
    def _load_sum_v4(self, input_addr: Int64, addend_addr: Int64):
        lhs = ld_global_v4_u32(input_addr)
        rhs = ld_global_v4_u32(addend_addr)
        out = cute.make_rmem_tensor((4,), Uint32)
        for w in cutlass.range_constexpr(4):
            if cutlass.const_expr(self._dtype_name == "float16"):
                out[w] = add_f16x2(lhs[w], rhs[w])
            else:
                out[w] = add_bf16x2(lhs[w], rhs[w])
        return out

    @cute.jit
    def _load_sum_v2(self, input_addr: Int64, addend_addr: Int64):
        lhs = ld_global_v2_u32(input_addr)
        rhs = ld_global_v2_u32(addend_addr)
        out = cute.make_rmem_tensor((2,), Uint32)
        for w in cutlass.range_constexpr(2):
            if cutlass.const_expr(self._dtype_name == "float16"):
                out[w] = add_f16x2(lhs[w], rhs[w])
            else:
                out[w] = add_bf16x2(lhs[w], rhs[w])
        return out

    @cute.jit
    def __call__(
        self,
        peer_ptrs: cute.Pointer,
        signal_ptrs: cute.Pointer,
        input_ptr: cute.Pointer,
        addend_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        size_packs: Int32,
        plain_region_packs: Int64,
        plain_capacity_packs: Int64,
        plain_local_slot0: Int64,
        plain_peer_slot0: Int64,
        plain_local_slot1: Int64,
        plain_peer_slot1: Int64,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.add_kernel(
            peer_ptrs,
            signal_ptrs,
            input_ptr,
            addend_ptr,
            output_ptr,
            size_packs,
            plain_region_packs,
            plain_capacity_packs,
            plain_local_slot0,
            plain_peer_slot0,
            plain_local_slot1,
            plain_peer_slot1,
        ).launch(
            grid=(grid_x, 1, 1),
            block=[self._threads, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def add_kernel(
        self,
        peer_ptrs: cute.Pointer,
        signal_ptrs: cute.Pointer,
        input_ptr: cute.Pointer,
        addend_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        size_packs: Int32,
        plain_region_packs: Int64,
        plain_capacity_packs: Int64,
        plain_local_slot0: Int64,
        plain_peer_slot0: Int64,
        plain_local_slot1: Int64,
        plain_peer_slot1: Int64,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        input_base = Int64(input_ptr.toint())
        addend_base = Int64(addend_ptr.toint())
        output_base = Int64(output_ptr.toint())
        generation = Uint32(0)
        slot = Uint32(0)
        if cutlass.const_expr(self._device_slot_selection):
            if cutlass.const_expr(self._transport == "pull"):
                generation = ld_relaxed_gpu_u32(
                    Int64(signal_ptrs[self._rank]) + Int64(_GRAPH_EPOCH_OFFSET)
                )
            else:
                generation = ld_relaxed_gpu_u32(
                    Int64(signal_ptrs[self._rank]) + Int64(_PLAIN_GRAPH_EPOCH_OFFSET)
                )
            slot = (generation + Uint32(self._slot_bias)) % Uint32(2)
            if cutlass.const_expr(self._transport == "pull"):
                peer_ptrs = peer_ptrs + Int64(slot) * Int64(_MAX_RANKS)
            else:
                cute.arch.sync_threads()
                if Int32(tidx) == Int32(0):
                    self_signal = Int64(signal_ptrs[self._rank])
                    plain_graph_epoch_arrive(
                        self_signal + Int64(_PLAIN_GRAPH_EPOCH_OFFSET),
                        self_signal + Int64(_PLAIN_GRAPH_ARRIVED_OFFSET),
                        Uint32(gdim),
                    )

        index = Int32(bidx) * Int32(self._threads) + Int32(tidx)
        stride = Int32(gdim) * Int32(self._threads)
        if cutlass.const_expr(self._transport == "pull"):
            staging_base = Int64(peer_ptrs[self._rank])
            stage_index = index
            while stage_index < size_packs:
                words = self._load_sum_v4(
                    input_base + Int64(stage_index) * Int64(16),
                    addend_base + Int64(stage_index) * Int64(16),
                )
                st_global_v4_u32(
                    staging_base + Int64(stage_index) * Int64(16),
                    words[0], words[1], words[2], words[3],
                )
                stage_index += stride

            self._multi_gpu_barrier(signal_ptrs)
            if cutlass.const_expr(self._pdl):
                cute.arch.griddepcontrol_launch_dependents()

            while index < size_packs:
                accumulator = cute.make_rmem_tensor((self._pack_elems,), cutlass.Float32)
                for peer_index in cutlass.range_constexpr(self._world_size):
                    peer_rank = (self._rank + peer_index) % self._world_size
                    peer_base = Int64(peer_ptrs[peer_rank])
                    self._load_accumulate(
                        accumulator,
                        peer_base + Int64(index) * Int64(16),
                        peer_index == 0,
                    )
                self._store_accumulator(
                    output_base + Int64(index) * Int64(16), accumulator
                )
                index += stride

            if cutlass.const_expr(self._device_slot_selection):
                if Int32(tidx) == Int32(0):
                    self_signal = Int64(signal_ptrs[self._rank])
                    graph_epoch_arrive(
                        self_signal + Int64(_GRAPH_EPOCH_OFFSET),
                        self_signal + Int64(_GRAPH_ARRIVED_OFFSET),
                        Uint32(gdim),
                    )
        elif cutlass.const_expr(self._transport == "remote_push_full_mcast"):
            slot_table = peer_ptrs + Int64(slot) * Int64(_MAX_RANKS)
            mcast_send = Int64(slot_table[9])
            mcast_recv = Int64(slot_table[10])
            group_stride = Int64(8 << 20)
            publish_index = index
            while publish_index < size_packs:
                words = self._load_sum_v4(
                    input_base + Int64(publish_index) * Int64(16),
                    addend_base + Int64(publish_index) * Int64(16),
                )
                self._publish_bf16_words(
                    mcast_send + Int64(publish_index) * Int64(16), words
                )
                publish_index += stride

            while index < size_packs:
                incoming = cute.make_rmem_tensor((self._world_size, 4), Uint32)
                self_words = self._load_sum_v4(
                    input_base + Int64(index) * Int64(16),
                    addend_base + Int64(index) * Int64(16),
                )
                for word in cutlass.range_constexpr(4):
                    incoming[self._rank, word] = self_words[word]
                waiting = cutlass.Boolean(True)
                while waiting:
                    waiting = cutlass.Boolean(False)
                    for peer in cutlass.range_constexpr(self._world_size):
                        if cutlass.const_expr(peer != self._rank):
                            addr = (
                                mcast_recv
                                + Int64(peer) * group_stride
                                + Int64(index) * Int64(16)
                            )
                            w = ld_relaxed_sys_global_v4_u32(addr)
                            for word in cutlass.range_constexpr(4):
                                incoming[peer, word] = w[word]
                                waiting = (
                                    waiting
                                    | ((w[word] & Uint32(0xFFFF)) == Uint32(0))
                                    | ((w[word] & Uint32(0xFFFF0000)) == Uint32(0))
                                )
                accumulator = cute.make_rmem_tensor((8,), Float32)
                for peer_index in cutlass.range_constexpr(self._world_size):
                    peer = (self._rank + peer_index) % self._world_size
                    self._accumulate_words(
                        accumulator,
                        incoming[peer, 0],
                        incoming[peer, 1],
                        incoming[peer, 2],
                        incoming[peer, 3],
                        peer_index == 0,
                    )
                self._store_accumulator(
                    output_base + Int64(index) * Int64(16), accumulator
                )
                for peer in cutlass.range_constexpr(self._world_size):
                    if cutlass.const_expr(peer != self._rank):
                        addr = (
                            mcast_recv
                            + Int64(peer) * group_stride
                            + Int64(index) * Int64(16)
                        )
                        st_relaxed_sys_global_v4_u32(
                            addr, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        )
                index += stride
        elif cutlass.const_expr(self._transport == "remote_push_rsag_mcast"):
            slot_table = peer_ptrs + Int64(slot) * Int64(_MAX_RANKS)
            local_base = Int64(slot_table[self._rank]) + plain_region_packs * Int64(16)
            mcast_send = Int64(slot_table[9])
            mcast_recv = Int64(slot_table[10])
            group_stride = Int64(8 << 20)
            part = size_packs // Int32(self._world_size)

            if Int32(gdim) >= Int32(8):
                lane_step = Int32(bidx) & Int32(7)
                sub_b = Int32(bidx) >> Int32(3)
                sub_g = (Int32(gdim) + Int32(7) - lane_step) >> Int32(3)
                sub_stride = sub_g * Int32(self._threads)
                owner = (Int32(self._rank) + Int32(1) + lane_step) % Int32(self._world_size)
                start = owner * part
                end = size_packs if owner == Int32(self._world_size - 1) else start + part
                owner_base = (
                    Int64(slot_table[owner])
                    + plain_region_packs * Int64(16)
                    + Int64(self._rank) * plain_capacity_packs * Int64(16)
                )
                off = sub_b * Int32(self._threads) + Int32(tidx)
                while start + off < end:
                    gidx = start + off
                    words = self._load_sum_v4(
                        input_base + Int64(gidx) * Int64(16),
                        addend_base + Int64(gidx) * Int64(16),
                    )
                    self._publish_bf16_words(owner_base + Int64(gidx) * Int64(16), words)
                    off += sub_stride
            else:
                for step in cutlass.range_constexpr(1, self._world_size):
                    owner = (self._rank + step) % self._world_size
                    start = Int32(owner) * part
                    end = size_packs if owner == self._world_size - 1 else start + part
                    off = index
                    while start + off < end:
                        gidx = start + off
                        words = self._load_sum_v4(
                            input_base + Int64(gidx) * Int64(16),
                            addend_base + Int64(gidx) * Int64(16),
                        )
                        address = (
                            Int64(slot_table[owner])
                            + plain_region_packs * Int64(16)
                            + (
                                Int64(self._rank) * plain_capacity_packs
                                + Int64(gidx)
                            )
                            * Int64(16)
                        )
                        self._publish_bf16_words(address, words)
                        off += stride

            my_start = Int32(self._rank) * part
            my_end = size_packs if self._rank == self._world_size - 1 else my_start + part
            off = index
            while my_start + off < my_end:
                gidx = my_start + off
                incoming = cute.make_rmem_tensor((self._world_size, 4), Uint32)
                self_words = self._load_sum_v4(
                    input_base + Int64(gidx) * Int64(16),
                    addend_base + Int64(gidx) * Int64(16),
                )
                for word in cutlass.range_constexpr(4):
                    incoming[self._rank, word] = self_words[word]
                waiting = cutlass.Boolean(True)
                while waiting:
                    waiting = cutlass.Boolean(False)
                    for peer in cutlass.range_constexpr(self._world_size):
                        if cutlass.const_expr(peer != self._rank):
                            addr = local_base + (
                                Int64(peer) * plain_capacity_packs + Int64(gidx)
                            ) * Int64(16)
                            w = ld_relaxed_sys_global_v4_u32(addr)
                            for word in cutlass.range_constexpr(4):
                                incoming[peer, word] = w[word]
                                waiting = (
                                    waiting
                                    | ((w[word] & Uint32(0xFFFF)) == Uint32(0))
                                    | ((w[word] & Uint32(0xFFFF0000)) == Uint32(0))
                                )
                accumulator = cute.make_rmem_tensor((8,), Float32)
                for peer_index in cutlass.range_constexpr(self._world_size):
                    peer = (self._rank + peer_index) % self._world_size
                    self._accumulate_words(
                        accumulator,
                        incoming[peer, 0],
                        incoming[peer, 1],
                        incoming[peer, 2],
                        incoming[peer, 3],
                        peer_index == 0,
                    )
                result = cute.make_rmem_tensor((4,), Uint32)
                for word in cutlass.range_constexpr(4):
                    result[word] = pack_f32x2_to_bf16x2(
                        accumulator[word * 2], accumulator[word * 2 + 1]
                    )
                st_global_v4_u32(
                    output_base + Int64(gidx) * Int64(16),
                    result[0],
                    result[1],
                    result[2],
                    result[3],
                )
                self._publish_bf16_words(
                    mcast_send + Int64(off) * Int64(16), result
                )
                for peer in cutlass.range_constexpr(self._world_size):
                    if cutlass.const_expr(peer != self._rank):
                        addr = local_base + (
                            Int64(peer) * plain_capacity_packs + Int64(gidx)
                        ) * Int64(16)
                        st_relaxed_sys_global_v4_u32(
                            addr, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        )
                off += stride

            if Int32(gdim) >= Int32(8):
                lane_step = Int32(bidx) & Int32(7)
                sub_b = Int32(bidx) >> Int32(3)
                sub_g = (Int32(gdim) + Int32(7) - lane_step) >> Int32(3)
                sub_stride = sub_g * Int32(self._threads)
                owner = (Int32(self._rank) + Int32(1) + lane_step) % Int32(self._world_size)
                start = owner * part
                end = size_packs if owner == Int32(self._world_size - 1) else start + part
                recv_base = mcast_recv + Int64(owner) * group_stride
                off = sub_b * Int32(self._threads) + Int32(tidx)
                while start + off < end:
                    addr = recv_base + Int64(off) * Int64(16)
                    w = ld_relaxed_sys_global_v4_u32(addr)
                    waiting = (
                        ((w[0] & Uint32(0xFFFF)) == Uint32(0))
                        | ((w[0] & Uint32(0xFFFF0000)) == Uint32(0))
                        | ((w[1] & Uint32(0xFFFF)) == Uint32(0))
                        | ((w[1] & Uint32(0xFFFF0000)) == Uint32(0))
                        | ((w[2] & Uint32(0xFFFF)) == Uint32(0))
                        | ((w[2] & Uint32(0xFFFF0000)) == Uint32(0))
                        | ((w[3] & Uint32(0xFFFF)) == Uint32(0))
                        | ((w[3] & Uint32(0xFFFF0000)) == Uint32(0))
                    )
                    while waiting:
                        w = ld_relaxed_sys_global_v4_u32(addr)
                        waiting = (
                            ((w[0] & Uint32(0xFFFF)) == Uint32(0))
                            | ((w[0] & Uint32(0xFFFF0000)) == Uint32(0))
                            | ((w[1] & Uint32(0xFFFF)) == Uint32(0))
                            | ((w[1] & Uint32(0xFFFF0000)) == Uint32(0))
                            | ((w[2] & Uint32(0xFFFF)) == Uint32(0))
                            | ((w[2] & Uint32(0xFFFF0000)) == Uint32(0))
                            | ((w[3] & Uint32(0xFFFF)) == Uint32(0))
                            | ((w[3] & Uint32(0xFFFF0000)) == Uint32(0))
                        )
                    st_global_v4_u32(
                        output_base + Int64(start + off) * Int64(16),
                        w[0],
                        w[1],
                        w[2],
                        w[3],
                    )
                    st_relaxed_sys_global_v4_u32(
                        addr, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    )
                    off += sub_stride
            else:
                for step in cutlass.range_constexpr(1, self._world_size):
                    owner = (self._rank + step) % self._world_size
                    start = Int32(owner) * part
                    end = size_packs if owner == self._world_size - 1 else start + part
                    off = index
                    while start + off < end:
                        addr = (
                            mcast_recv
                            + Int64(owner) * group_stride
                            + Int64(off) * Int64(16)
                        )
                        w = ld_relaxed_sys_global_v4_u32(addr)
                        waiting = (
                            ((w[0] & Uint32(0xFFFF)) == Uint32(0))
                            | ((w[0] & Uint32(0xFFFF0000)) == Uint32(0))
                            | ((w[1] & Uint32(0xFFFF)) == Uint32(0))
                            | ((w[1] & Uint32(0xFFFF0000)) == Uint32(0))
                            | ((w[2] & Uint32(0xFFFF)) == Uint32(0))
                            | ((w[2] & Uint32(0xFFFF0000)) == Uint32(0))
                            | ((w[3] & Uint32(0xFFFF)) == Uint32(0))
                            | ((w[3] & Uint32(0xFFFF0000)) == Uint32(0))
                        )
                        while waiting:
                            w = ld_relaxed_sys_global_v4_u32(addr)
                            waiting = (
                                ((w[0] & Uint32(0xFFFF)) == Uint32(0))
                                | ((w[0] & Uint32(0xFFFF0000)) == Uint32(0))
                                | ((w[1] & Uint32(0xFFFF)) == Uint32(0))
                                | ((w[1] & Uint32(0xFFFF0000)) == Uint32(0))
                                | ((w[2] & Uint32(0xFFFF)) == Uint32(0))
                                | ((w[2] & Uint32(0xFFFF0000)) == Uint32(0))
                                | ((w[3] & Uint32(0xFFFF)) == Uint32(0))
                                | ((w[3] & Uint32(0xFFFF0000)) == Uint32(0))
                            )
                        st_global_v4_u32(
                            output_base + Int64(start + off) * Int64(16),
                            w[0],
                            w[1],
                            w[2],
                            w[3],
                        )
                        st_relaxed_sys_global_v4_u32(
                            addr, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        )
                        off += stride
        elif cutlass.const_expr(
            self._transport
            in ("remote_push_full", "remote_push_rsag", "remote_push_rsag_side")
        ):
            slot_table = peer_ptrs + Int64(slot) * Int64(_MAX_RANKS)
            local_base = Int64(slot_table[self._rank]) + plain_region_packs * Int64(16)
            publish_index = index
            while publish_index < size_packs:
                words = self._load_sum_v4(
                    input_base + Int64(publish_index) * Int64(16),
                    addend_base + Int64(publish_index) * Int64(16),
                )
                if cutlass.const_expr(self._transport == "remote_push_full"):
                    for target in cutlass.range_constexpr(self._world_size):
                        address = (
                            Int64(slot_table[target])
                            + plain_region_packs * Int64(16)
                            + (
                                Int64(self._rank) * plain_capacity_packs
                                + Int64(publish_index)
                            )
                            * Int64(16)
                        )
                        self._publish_bf16_words(address, words)
                else:
                    owner = self._pack_owner(publish_index, size_packs)
                    address = (
                        Int64(slot_table[owner])
                        + plain_region_packs * Int64(16)
                        + (
                            Int64(self._rank) * plain_capacity_packs
                            + Int64(publish_index)
                        )
                        * Int64(16)
                    )
                    self._publish_bf16_words(address, words)
                publish_index += stride

            reduce_index = index
            while reduce_index < size_packs:
                owner = Int32(self._rank)
                if cutlass.const_expr(self._rsag):
                    owner = self._pack_owner(reduce_index, size_packs)
                if owner == Int32(self._rank):
                    accumulator = cute.make_rmem_tensor((8,), Float32)
                    self._receive_bf16_sum(
                        local_base,
                        plain_capacity_packs,
                        Int64(reduce_index),
                        accumulator,
                    )
                    result = cute.make_rmem_tensor((4,), Uint32)
                    for word in cutlass.range_constexpr(4):
                        result[word] = pack_f32x2_to_bf16x2(
                            accumulator[word * 2], accumulator[word * 2 + 1]
                        )
                    st_global_v4_u32(
                        output_base + Int64(reduce_index) * Int64(16),
                        result[0], result[1], result[2], result[3],
                    )
                    if cutlass.const_expr(self._transport == "remote_push_rsag"):
                        for peer in cutlass.range_constexpr(self._world_size):
                            if cutlass.const_expr(peer != self._rank):
                                destination = (
                                    Int64(slot_table[peer])
                                    + plain_region_packs * Int64(16)
                                    + (
                                        Int64(self._rank) * plain_capacity_packs
                                        + Int64(reduce_index)
                                    )
                                    * Int64(16)
                                )
                                self._publish_bf16_words(destination, result)
                    if cutlass.const_expr(self._transport == "remote_push_rsag_side"):
                        for peer in cutlass.range_constexpr(self._world_size):
                            if cutlass.const_expr(
                                (self._rank, peer) in self._side_forwards
                            ):
                                destination = (
                                    Int64(slot_table[peer])
                                    + plain_region_packs * Int64(16)
                                    + (
                                        Int64(self._rank) * plain_capacity_packs
                                        + Int64(reduce_index)
                                    )
                                    * Int64(16)
                                )
                                self._publish_bf16_words(destination, result)
                reduce_index += stride

            if cutlass.const_expr(self._rsag):
                while index < size_packs:
                    owner = self._pack_owner(index, size_packs)
                    if owner != Int32(self._rank):
                        address = local_base + (
                            Int64(owner) * plain_capacity_packs + Int64(index)
                        ) * Int64(16)
                        gathered = cute.make_rmem_tensor((4,), Uint32)
                        waiting = cutlass.Boolean(True)
                        while waiting:
                            words = ld_relaxed_sys_global_v4_u32(address)
                            waiting = cutlass.Boolean(False)
                            for word in cutlass.range_constexpr(4):
                                gathered[word] = words[word]
                                waiting = (
                                    waiting
                                    | ((words[word] & Uint32(0xFFFF)) == Uint32(0))
                                    | ((words[word] & Uint32(0xFFFF0000)) == Uint32(0))
                                )
                        if cutlass.const_expr(len(self._side_forwards) > 0):
                            for source in cutlass.range_constexpr(self._world_size):
                                for child in cutlass.range_constexpr(self._world_size):
                                    if cutlass.const_expr(
                                        source != self._rank
                                        and (source, child) in self._side_forwards
                                    ):
                                        if owner == Int32(source):
                                            st_relaxed_sys_global_v4_u32(
                                                Int64(slot_table[child])
                                                + plain_region_packs * Int64(16)
                                                + (
                                                    Int64(source) * plain_capacity_packs
                                                    + Int64(index)
                                                )
                                                * Int64(16),
                                                gathered[0], gathered[1], gathered[2], gathered[3],
                                            )
                        st_global_v4_u32(
                            output_base + Int64(index) * Int64(16),
                            gathered[0], gathered[1], gathered[2], gathered[3],
                        )
                        st_relaxed_sys_global_v4_u32(
                            address, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        )
                    index += stride
        elif cutlass.const_expr(
            self._transport in ("remote_push_ll", "remote_push_simple")
        ):
            index = Int64(index)
            stride = Int64(stride)
            slot_table = peer_ptrs + Int64(slot) * Int64(_MAX_RANKS)
            local_base = Int64(slot_table[self._rank]) + plain_region_packs * Int64(16)
            source_bytes = plain_capacity_packs * Int64(32)
            expected = generation + Uint32(2)
            flag_offset = (
                source_bytes - Int64(_MAX_BLOCKS * 16) + Int64(bidx) * Int64(16)
            )

            publish_index = index
            while publish_index < size_packs:
                words = self._load_sum_v4(
                    input_base + Int64(publish_index) * Int64(16),
                    addend_base + Int64(publish_index) * Int64(16),
                )
                for destination in cutlass.range_constexpr(self._world_size):
                    if cutlass.const_expr(destination != self._rank):
                        source_slot = self._rank - int(self._rank > destination)
                        address = (
                            Int64(slot_table[destination])
                            + plain_region_packs * Int64(16)
                            + Int64(source_slot) * source_bytes
                        )
                        if cutlass.const_expr(self._transport == "remote_push_simple"):
                            st_global_v4_u32(
                                address + Int64(publish_index) * Int64(16),
                                words[0], words[1], words[2], words[3],
                            )
                        else:
                            for half in cutlass.range_constexpr(2):
                                st_relaxed_sys_global_v4_u32(
                                    address
                                    + (publish_index * Int64(2) + Int64(half))
                                    * Int64(16),
                                    words[half * 2], expected, words[half * 2 + 1], expected,
                                )
                publish_index += stride

            if cutlass.const_expr(self._transport == "remote_push_simple"):
                cute.arch.sync_threads()
                if tidx == Int32(0):
                    for destination in cutlass.range_constexpr(self._world_size):
                        if cutlass.const_expr(destination != self._rank):
                            source_slot = self._rank - int(self._rank > destination)
                            address = (
                                Int64(slot_table[destination])
                                + plain_region_packs * Int64(16)
                                + Int64(source_slot) * source_bytes
                                + flag_offset
                            )
                            st_release_sys_global_v4_u32(
                                address, expected, expected, expected, expected
                            )
                    for source in cutlass.range_constexpr(self._world_size):
                        if cutlass.const_expr(source != self._rank):
                            source_slot = source - int(source > self._rank)
                            address = (
                                local_base
                                + Int64(source_slot) * source_bytes
                                + flag_offset
                            )
                            flag = ld_relaxed_sys_global_v4_u32(address)
                            waiting = (
                                (flag[0] ^ expected)
                                | (flag[1] ^ expected)
                                | (flag[2] ^ expected)
                                | (flag[3] ^ expected)
                            )
                            while waiting != Uint32(0):
                                flag = ld_relaxed_sys_global_v4_u32(address)
                                waiting = (
                                    (flag[0] ^ expected)
                                    | (flag[1] ^ expected)
                                    | (flag[2] ^ expected)
                                    | (flag[3] ^ expected)
                                )
                            ld_acquire_sys_global_v4_u32(address)
                cute.arch.sync_threads()

            while index < size_packs:
                local_sum = self._load_sum_v4(
                    input_base + Int64(index) * Int64(16),
                    addend_base + Int64(index) * Int64(16),
                )
                accumulator = cute.make_rmem_tensor((self._pack_elems,), Float32)
                self._accumulate_words(
                    accumulator, local_sum[0], local_sum[1], local_sum[2], local_sum[3], True,
                )
                for source_index in cutlass.range_constexpr(1, self._world_size):
                    source = (self._rank + source_index) % self._world_size
                    source_slot = source - int(source > self._rank)
                    address = local_base + Int64(source_slot) * source_bytes
                    words = cute.make_rmem_tensor((4,), Uint32)
                    if cutlass.const_expr(self._transport == "remote_push_simple"):
                        incoming = ld_relaxed_sys_global_v4_u32(
                            address + Int64(index) * Int64(16)
                        )
                        for word in cutlass.range_constexpr(4):
                            words[word] = incoming[word]
                        st_global_v4_u32(
                            address + Int64(index) * Int64(16),
                            Uint32(0), Uint32(0), Uint32(0), Uint32(0),
                        )
                    else:
                        for half in cutlass.range_constexpr(2):
                            line_address = address + (
                                Int64(index) * Int64(2) + Int64(half)
                            ) * Int64(16)
                            line = ld_relaxed_sys_global_v4_u32(line_address)
                            waiting = (line[1] ^ expected) | (line[3] ^ expected)
                            while waiting != Uint32(0):
                                line = ld_relaxed_sys_global_v4_u32(line_address)
                                waiting = (line[1] ^ expected) | (line[3] ^ expected)
                            words[half * 2] = line[0]
                            words[half * 2 + 1] = line[2]
                    self._accumulate_words(
                        accumulator, words[0], words[1], words[2], words[3], False
                    )
                self._store_accumulator(
                    output_base + Int64(index) * Int64(16), accumulator
                )
                index += stride

            if generation == Uint32(_PLAIN_GRAPH_LAST_EPOCH):
                self._multi_gpu_barrier(signal_ptrs)
                clear_index = Int64(bidx) * Int64(self._threads) + Int64(tidx)
                clear_count = plain_capacity_packs
                if cutlass.const_expr(self._transport == "remote_push_simple"):
                    clear_count = plain_capacity_packs * Int64(2) - Int64(_MAX_BLOCKS)
                while clear_index < clear_count:
                    for clear_slot in cutlass.range_constexpr(2):
                        for source_slot in cutlass.range_constexpr(self._world_size - 1):
                            address = (
                                Int64(peer_ptrs[clear_slot * _MAX_RANKS + self._rank])
                                + plain_region_packs * Int64(16)
                                + Int64(source_slot) * source_bytes
                            )
                            if cutlass.const_expr(self._transport == "remote_push_simple"):
                                st_global_v4_u32(
                                    address + clear_index * Int64(16),
                                    Uint32(0), Uint32(0), Uint32(0), Uint32(0),
                                )
                            else:
                                for half in cutlass.range_constexpr(2):
                                    st_global_v4_u32(
                                        address + (clear_index * Int64(2) + Int64(half)) * Int64(16),
                                        Uint32(0), Uint32(0), Uint32(0), Uint32(0),
                                    )
                    clear_index += Int64(stride)
                if cutlass.const_expr(self._transport == "remote_push_simple"):
                    if tidx == Int32(0):
                        flag_index = Int32(bidx)
                        while flag_index < Int32(_MAX_BLOCKS):
                            for clear_slot in cutlass.range_constexpr(2):
                                for source_slot in cutlass.range_constexpr(self._world_size - 1):
                                    address = (
                                        Int64(peer_ptrs[clear_slot * _MAX_RANKS + self._rank])
                                        + plain_region_packs * Int64(16)
                                        + Int64(source_slot) * source_bytes
                                        + source_bytes - Int64(_MAX_BLOCKS * 16) + Int64(flag_index) * Int64(16)
                                    )
                                    st_global_v4_u32(
                                        address, Uint32(0), Uint32(0), Uint32(0), Uint32(0),
                                    )
                            flag_index += Int32(gdim)
                self._multi_gpu_barrier(signal_ptrs)
        elif cutlass.const_expr(self._transport.startswith("tp2_remote_push")):
            local_scratch_base = plain_local_slot0
            peer_scratch_base = plain_peer_slot0
            if slot != Uint32(0):
                local_scratch_base = plain_local_slot1
                peer_scratch_base = plain_peer_slot1
            peer_write_base = peer_scratch_base + plain_region_packs * Int64(16)
            local_poll_base = local_scratch_base + plain_region_packs * Int64(16)
            expected_generation = generation + Uint32(2)
            retained_words = cute.make_rmem_tensor((4,), Uint32)
            for word in cutlass.range_constexpr(4):
                retained_words[word] = Uint32(0)
            if cutlass.const_expr(self._transport == "tp2_remote_push_simple"):
                flag_offset = plain_capacity_packs * Int64(32) - Int64(_MAX_BLOCKS * 16) + Int64(bidx) * Int64(16)
                publish_index = index
                while publish_index < size_packs:
                    words = self._load_sum_v4(input_base + Int64(publish_index) * Int64(16), addend_base + Int64(publish_index) * Int64(16))
                    if size_packs <= stride:
                        for word in cutlass.range_constexpr(4): retained_words[word] = words[word]
                    st_global_v4_u32(peer_write_base + Int64(publish_index) * Int64(16), words[0], words[1], words[2], words[3])
                    publish_index += stride
                cute.arch.sync_threads()
                if Int32(tidx) == Int32(0):
                    st_release_sys_global_v4_u32(peer_write_base + flag_offset, expected_generation, expected_generation, expected_generation, expected_generation)
                    flag = ld_relaxed_sys_global_v4_u32(local_poll_base + flag_offset)
                    waiting = (flag[0] ^ expected_generation) | (flag[1] ^ expected_generation) | (flag[2] ^ expected_generation) | (flag[3] ^ expected_generation)
                    while waiting != Uint32(0):
                        flag = ld_relaxed_sys_global_v4_u32(local_poll_base + flag_offset)
                        waiting = (flag[0] ^ expected_generation) | (flag[1] ^ expected_generation) | (flag[2] ^ expected_generation) | (flag[3] ^ expected_generation)
                    ld_acquire_sys_global_v4_u32(local_poll_base + flag_offset)
                cute.arch.sync_threads()
                while index < size_packs:
                    local_words = retained_words
                    if size_packs > stride:
                        loaded_words = self._load_sum_v4(input_base + Int64(index) * Int64(16), addend_base + Int64(index) * Int64(16))
                        for word in cutlass.range_constexpr(4): local_words[word] = loaded_words[word]
                    peer_words = ld_relaxed_sys_global_v4_u32(local_poll_base + Int64(index) * Int64(16))
                    packed_sum = cute.make_rmem_tensor((4,), cutlass.Uint32)
                    for word in cutlass.range_constexpr(4):
                        packed_sum[word] = add_f16x2(local_words[word], peer_words[word]) if cutlass.const_expr(self._dtype_name == "float16") else add_bf16x2(local_words[word], peer_words[word])
                    st_global_v4_u32(output_base + Int64(index) * Int64(16), packed_sum[0], packed_sum[1], packed_sum[2], packed_sum[3])
                    st_global_v4_u32(local_poll_base + Int64(index) * Int64(16), Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                    index += stride
            if cutlass.const_expr(self._transport == "tp2_remote_push"):
                line_count = size_packs * Int32(2)
                publish_index = index
                while publish_index < line_count:
                    words = self._load_sum_v2(input_base + Int64(publish_index) * Int64(8), addend_base + Int64(publish_index) * Int64(8))
                    if line_count <= stride:
                        for word in cutlass.range_constexpr(2): retained_words[word] = words[word]
                    st_relaxed_sys_global_v4_u32(peer_write_base + Int64(publish_index) * Int64(16), words[0], expected_generation, words[1], expected_generation)
                    publish_index += stride
                while index < line_count:
                    local_words = retained_words
                    if line_count > stride:
                        loaded_words = self._load_sum_v2(input_base + Int64(index) * Int64(8), addend_base + Int64(index) * Int64(8))
                        for word in cutlass.range_constexpr(2): local_words[word] = loaded_words[word]
                    line_address = local_poll_base + Int64(index) * Int64(16)
                    line = ld_relaxed_sys_global_v4_u32(line_address)
                    waiting = (line[1] ^ expected_generation) | (line[3] ^ expected_generation)
                    while waiting != Uint32(0):
                        line = ld_relaxed_sys_global_v4_u32(line_address)
                        waiting = (line[1] ^ expected_generation) | (line[3] ^ expected_generation)
                    packed_sum = cute.make_rmem_tensor((2,), Uint32)
                    for word in cutlass.range_constexpr(2):
                        packed_sum[word] = add_f16x2(local_words[word], line[word * 2]) if cutlass.const_expr(self._dtype_name == "float16") else add_bf16x2(local_words[word], line[word * 2])
                    st_global_v2_u32(output_base + Int64(index) * Int64(8), packed_sum[0], packed_sum[1])
                    index += stride
            if cutlass.const_expr(self._transport == "tp2_remote_push_stream"):
                while index < size_packs:
                    local_words = self._load_sum_v4(input_base + Int64(index) * Int64(16), addend_base + Int64(index) * Int64(16))
                    peer_line_address = peer_write_base + Int64(index) * Int64(32)
                    st_relaxed_sys_global_v4_u32(peer_line_address, local_words[0], expected_generation, local_words[1], expected_generation)
                    st_relaxed_sys_global_v4_u32(peer_line_address + Int64(16), local_words[2], expected_generation, local_words[3], expected_generation)
                    line_address = local_poll_base + Int64(index) * Int64(32)
                    line0 = ld_relaxed_sys_global_v4_u32(line_address)
                    line1 = ld_relaxed_sys_global_v4_u32(line_address + Int64(16))
                    waiting = (line0[1] ^ expected_generation) | (line0[3] ^ expected_generation) | (line1[1] ^ expected_generation) | (line1[3] ^ expected_generation)
                    while waiting != Uint32(0):
                        line0 = ld_relaxed_sys_global_v4_u32(line_address)
                        line1 = ld_relaxed_sys_global_v4_u32(line_address + Int64(16))
                        waiting = (line0[1] ^ expected_generation) | (line0[3] ^ expected_generation) | (line1[1] ^ expected_generation) | (line1[3] ^ expected_generation)
                    peer_words = (line0[0], line0[2], line1[0], line1[2])
                    packed_sum = cute.make_rmem_tensor((4,), cutlass.Uint32)
                    for word in cutlass.range_constexpr(4):
                        packed_sum[word] = add_f16x2(local_words[word], peer_words[word]) if cutlass.const_expr(self._dtype_name == "float16") else add_bf16x2(local_words[word], peer_words[word])
                    st_global_v4_u32(output_base + Int64(index) * Int64(16), packed_sum[0], packed_sum[1], packed_sum[2], packed_sum[3])
                    index += stride
            if generation == Uint32(_PLAIN_GRAPH_LAST_EPOCH):
                self._clear_plain_graph_slots(signal_ptrs, plain_local_slot0, plain_local_slot1, plain_region_packs, plain_capacity_packs)


class _OneshotExpertReduceNormLaunch(_PackedMath):
    """Single-launch column-owner BF16 reduce-scatter + scalar sq-sum exchange + RMSNorm."""

    def __init__(
        self,
        world_size: int,
        rank: int,
        full_packs: int,
        local_packs: int,
        device_slot_selection: bool,
        slot_bias: int,
        threads: int = 512,
        use_mcast: bool = False,
    ) -> None:
        super().__init__("bfloat16")
        if (
            world_size not in (2, 3, 4, 6, 8, 9, 10)
            or not 0 <= rank < world_size
            or full_packs <= 0
            or local_packs <= 0
            or full_packs > threads
            or (world_size - 1) * local_packs >= full_packs
            or world_size * local_packs < full_packs
            or (use_mcast and world_size != 9)
        ):
            raise ValueError("invalid expert reduce-norm geometry")
        self._world_size = int(world_size)
        self._rank = int(rank)
        self._full_packs = int(full_packs)
        self._local_packs = int(local_packs)
        self._owned_packs = min(local_packs, full_packs - rank * local_packs)
        self._full_width_f = float(full_packs * 8)
        self._device_slot_selection = bool(device_slot_selection)
        self._slot_bias = int(slot_bias) & 1
        self._threads = int(threads)
        self._use_mcast = bool(use_mcast)

    @cute.jit
    def __call__(
        self,
        peer_ptrs: cute.Pointer,
        signal_ptrs: cute.Pointer,
        input_ptr: cute.Pointer,
        weight_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        plain_region_packs: Int64,
        plain_capacity_packs: Int64,
        eps: Float32,
        rows: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            peer_ptrs,
            signal_ptrs,
            input_ptr,
            weight_ptr,
            output_ptr,
            plain_region_packs,
            plain_capacity_packs,
            eps,
        ).launch(
            grid=(rows, 1, 1),
            block=[self._threads, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        peer_ptrs: cute.Pointer,
        signal_ptrs: cute.Pointer,
        input_ptr: cute.Pointer,
        weight_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        plain_region_packs: Int64,
        plain_capacity_packs: Int64,
        eps: Float32,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        row = Int64(bidx)

        slot = Uint32(0)
        if cutlass.const_expr(self._device_slot_selection):
            self_signal = Int64(signal_ptrs[self._rank])
            generation = ld_relaxed_gpu_u32(self_signal + Int64(_EXPERT_RN_EPOCH_OFFSET))
            slot = (generation + Uint32(self._slot_bias)) % Uint32(2)
            cute.arch.sync_threads()
            if Int32(tidx) == Int32(0):
                graph_epoch_arrive(
                    self_signal + Int64(_EXPERT_RN_EPOCH_OFFSET),
                    self_signal + Int64(_EXPERT_RN_ARRIVED_OFFSET),
                    Uint32(gdim),
                )

        slot_table = peer_ptrs + Int64(slot) * Int64(_MAX_RANKS)
        tail_offset = plain_capacity_packs - Int64(_EXPERT_RN_TAIL_PACKS)
        local_base = Int64(slot_table[self._rank]) + plain_region_packs * Int64(16)

        smem = cutlass.utils.SmemAllocator()
        warp_sums = smem.allocate_tensor(
            element_type=cutlass.Float32,
            layout=cute.make_layout((16,)),
            byte_alignment=16,
        )
        peer_sq_smem = smem.allocate_tensor(
            element_type=cutlass.Float32,
            layout=cute.make_layout((16,)),
            byte_alignment=16,
        )
        inv_rms_smem = smem.allocate_tensor(
            element_type=cutlass.Float32,
            layout=cute.make_layout((1,)),
            byte_alignment=4,
        )

        input_base = Int64(input_ptr.toint()) + row * Int64(self._full_packs * 16)
        if cutlass.const_expr(self._use_mcast):
            # Staggered cyclic Reduce-Scatter push: eliminates 9-to-1 incast and skips self-push.
            push_total = Int32(self._world_size * self._local_packs)
            push_idx = Int32(tidx)
            while push_idx < push_total:
                raw_owner = push_idx // Int32(self._local_packs)
                col_in_owner = push_idx - raw_owner * Int32(self._local_packs)
                owner = (raw_owner + Int32(self._rank)) % Int32(self._world_size)
                global_pack = owner * Int32(self._local_packs) + col_in_owner
                if owner != Int32(self._rank) and global_pack < Int32(self._full_packs):
                    words = ld_global_v4_u32(input_base + Int64(global_pack) * Int64(16))
                    pack_slot = tail_offset + row * Int64(self._local_packs) + Int64(col_in_owner)
                    dest = (
                        Int64(slot_table[owner])
                        + plain_region_packs * Int64(16)
                        + (Int64(self._rank) * plain_capacity_packs + pack_slot) * Int64(16)
                    )
                    self._publish_bf16_words(dest, words)
                push_idx += Int32(self._threads)
        else:
            if Int32(tidx) < Int32(self._full_packs):
                words = ld_global_v4_u32(input_base + Int64(tidx) * Int64(16))
                owner = Int32(tidx) // Int32(self._local_packs)
                col_in_owner = Int32(tidx) - owner * Int32(self._local_packs)
                pack_slot = tail_offset + row * Int64(self._local_packs) + Int64(col_in_owner)
                dest = (
                    Int64(slot_table[owner])
                    + plain_region_packs * Int64(16)
                    + (Int64(self._rank) * plain_capacity_packs + pack_slot) * Int64(16)
                )
                self._publish_bf16_words(dest, words)

        rounded = cute.make_rmem_tensor((8,), Float32)
        for lane in cutlass.range_constexpr(8):
            rounded[lane] = Float32(0.0)
        thread_sq = Float32(0.0)
        if Int32(tidx) < Int32(self._owned_packs):
            pack_slot = tail_offset + row * Int64(self._local_packs) + Int64(tidx)
            acc = cute.make_rmem_tensor((8,), Float32)
            if cutlass.const_expr(self._use_mcast):
                self_pack = Int32(self._rank * self._local_packs) + Int32(tidx)
                self_words = ld_global_v4_u32(input_base + Int64(self_pack) * Int64(16))
                self._accumulate_words(
                    acc, self_words[0], self_words[1], self_words[2], self_words[3], True
                )
                for peer_index in cutlass.range_constexpr(1, self._world_size):
                    peer = (self._rank + peer_index) % self._world_size
                    addr = local_base + (
                        Int64(peer) * plain_capacity_packs + pack_slot
                    ) * Int64(16)
                    w = ld_relaxed_sys_global_v4_u32(addr)
                    waiting = (
                        ((w[0] & Uint32(0xFFFF)) == Uint32(0))
                        | ((w[0] & Uint32(0xFFFF0000)) == Uint32(0))
                        | ((w[1] & Uint32(0xFFFF)) == Uint32(0))
                        | ((w[1] & Uint32(0xFFFF0000)) == Uint32(0))
                        | ((w[2] & Uint32(0xFFFF)) == Uint32(0))
                        | ((w[2] & Uint32(0xFFFF0000)) == Uint32(0))
                        | ((w[3] & Uint32(0xFFFF)) == Uint32(0))
                        | ((w[3] & Uint32(0xFFFF0000)) == Uint32(0))
                    )
                    while waiting:
                        w = ld_relaxed_sys_global_v4_u32(addr)
                        waiting = (
                            ((w[0] & Uint32(0xFFFF)) == Uint32(0))
                            | ((w[0] & Uint32(0xFFFF0000)) == Uint32(0))
                            | ((w[1] & Uint32(0xFFFF)) == Uint32(0))
                            | ((w[1] & Uint32(0xFFFF0000)) == Uint32(0))
                            | ((w[2] & Uint32(0xFFFF)) == Uint32(0))
                            | ((w[2] & Uint32(0xFFFF0000)) == Uint32(0))
                            | ((w[3] & Uint32(0xFFFF)) == Uint32(0))
                            | ((w[3] & Uint32(0xFFFF0000)) == Uint32(0))
                        )
                    self._accumulate_words(acc, w[0], w[1], w[2], w[3], False)
                    st_relaxed_sys_global_v4_u32(
                        addr, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    )
            else:
                self._receive_bf16_sum(local_base, plain_capacity_packs, pack_slot, acc)
            for word in cutlass.range_constexpr(4):
                packed_bf16 = pack_f32x2_to_bf16x2(acc[word * 2], acc[word * 2 + 1])
                lo, hi = unpack_bf16x2(packed_bf16)
                rounded[word * 2] = lo
                rounded[word * 2 + 1] = hi
                thread_sq = thread_sq + lo * lo + hi * hi

        warp_id = Int32(tidx) // Int32(32)
        lane_id = Int32(tidx) % Int32(32)
        warp_sq = self._warp_reduce_down(thread_sq)
        if lane_id == Int32(0):
            warp_sums[warp_id] = warp_sq
        cute.arch.sync_threads()

        if warp_id == Int32(0):
            val = Float32(0.0)
            if lane_id < Int32(self._threads // 32):
                val = warp_sums[lane_id]
            total_local_sq = self._warp_reduce_down(val)
            if cutlass.const_expr(self._use_mcast):
                mcast_send = Int64(slot_table[11])
                mcast_recv = Int64(slot_table[12])
                group_stride = Int64(8 << 20)
                if lane_id == Int32(0):
                    bits = f32_as_u32(total_local_sq)
                    st_relaxed_sys_global_v4_u32(
                        mcast_send + row * Int64(16),
                        bits,
                        Uint32(_STAT_TAG),
                        bits,
                        Uint32(_STAT_TAG),
                    )
                    peer_sq_smem[self._rank] = total_local_sq
                if lane_id < Int32(self._world_size) and lane_id != Int32(self._rank):
                    stat_addr = (
                        mcast_recv
                        + Int64(lane_id) * group_stride
                        + row * Int64(16)
                    )
                    w = ld_relaxed_sys_global_v4_u32(stat_addr)
                    waiting = (
                        (w[1] ^ Uint32(_STAT_TAG))
                        | (w[3] ^ Uint32(_STAT_TAG))
                        | (w[0] ^ w[2])
                    )
                    while waiting != Uint32(0):
                        w = ld_relaxed_sys_global_v4_u32(stat_addr)
                        waiting = (
                            (w[1] ^ Uint32(_STAT_TAG))
                            | (w[3] ^ Uint32(_STAT_TAG))
                            | (w[0] ^ w[2])
                        )
                    peer_sq_smem[lane_id] = u32_as_f32(w[0])
                    st_relaxed_sys_global_v4_u32(
                        stat_addr, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    )
                cute.arch.sync_warp()
                if lane_id == Int32(0):
                    global_sq = Float32(0.0)
                    for peer in cutlass.range_constexpr(self._world_size):
                        global_sq = global_sq + peer_sq_smem[peer]
                    inv_rms_smem[0] = rsqrt_approx_f32(
                        global_sq / Float32(self._full_width_f) + eps
                    )
            else:
                if lane_id == Int32(0):
                    inv_rms_smem[0] = total_local_sq
                cute.arch.sync_warp()
                if lane_id < Int32(self._world_size):
                    bits = f32_as_u32(inv_rms_smem[0])
                    stat_slot = tail_offset + Int64(_EXPERT_RN_STAT_BASE) + row
                    stat_dest = (
                        Int64(slot_table[lane_id])
                        + plain_region_packs * Int64(16)
                        + (Int64(self._rank) * plain_capacity_packs + stat_slot) * Int64(16)
                    )
                    st_relaxed_sys_global_v4_u32(
                        stat_dest, bits, Uint32(_STAT_TAG), bits, Uint32(_STAT_TAG)
                    )
                if lane_id == Int32(0):
                    stat_slot = tail_offset + Int64(_EXPERT_RN_STAT_BASE) + row
                    global_sq = Float32(0.0)
                    for peer in cutlass.range_constexpr(self._world_size):
                        stat_addr = local_base + (
                            Int64(peer) * plain_capacity_packs + stat_slot
                        ) * Int64(16)
                        w = ld_relaxed_sys_global_v4_u32(stat_addr)
                        waiting = (
                            (w[1] ^ Uint32(_STAT_TAG))
                            | (w[3] ^ Uint32(_STAT_TAG))
                            | (w[0] ^ w[2])
                        )
                        while waiting != Uint32(0):
                            w = ld_relaxed_sys_global_v4_u32(stat_addr)
                            waiting = (
                                (w[1] ^ Uint32(_STAT_TAG))
                                | (w[3] ^ Uint32(_STAT_TAG))
                                | (w[0] ^ w[2])
                            )
                        global_sq = global_sq + u32_as_f32(w[0])
                        st_relaxed_sys_global_v4_u32(
                            stat_addr, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        )
                    inv_rms_smem[0] = rsqrt_approx_f32(
                        global_sq / Float32(self._full_width_f) + eps
                    )
        cute.arch.sync_threads()

        if Int32(tidx) < Int32(self._owned_packs):
            inv_rms = inv_rms_smem[0]
            w_words = ld_global_v4_u32(Int64(weight_ptr.toint()) + Int64(tidx) * Int64(16))
            out_words = cute.make_rmem_tensor((4,), Uint32)
            for word in cutlass.range_constexpr(4):
                w_lo, w_hi = unpack_bf16x2(w_words[word])
                norm_packed = pack_f32x2_to_bf16x2(
                    rounded[word * 2] * inv_rms, rounded[word * 2 + 1] * inv_rms
                )
                n_lo, n_hi = unpack_bf16x2(norm_packed)
                out_words[word] = pack_f32x2_to_bf16x2(w_lo * n_lo, w_hi * n_hi)
            out_addr = (
                Int64(output_ptr.toint())
                + (row * Int64(self._local_packs) + Int64(tidx)) * Int64(16)
            )
            st_global_v4_u32(
                out_addr, out_words[0], out_words[1], out_words[2], out_words[3]
            )
        elif Int32(tidx) < Int32(self._local_packs):
            out_addr = (
                Int64(output_ptr.toint())
                + (row * Int64(self._local_packs) + Int64(tidx)) * Int64(16)
            )
            st_global_v4_u32(out_addr, Uint32(0), Uint32(0), Uint32(0), Uint32(0))


def _oneshot_add_process_key(
    dtype_name: str,
    world_size: int,
    rank: int,
    stage_input: bool,
    device_slot_selection: bool,
    slot_bias: int,
    transport: str,
    threads: int,
    device_index: int,
) -> tuple[object, ...]:
    return (
        str(dtype_name),
        int(world_size),
        int(rank),
        bool(stage_input),
        bool(device_slot_selection),
        int(slot_bias) & 1 if device_slot_selection else 0,
        str(transport),
        int(threads),
        int(device_index),
    )


@program_cache
def get_oneshot_add_launcher(
    dtype_name: str,
    world_size: int,
    rank: int,
    stage_input: bool,
    device_slot_selection: bool,
    slot_bias: int,
    transport: str,
    threads: int,
    device_index: int,
) -> Callable[..., None]:
    process_key = _oneshot_add_process_key(
        dtype_name, world_size, rank, stage_input, device_slot_selection,
        slot_bias, transport, threads, device_index,
    )
    del device_index
    slot_bias = int(slot_bias) & 1 if device_slot_selection else 0
    launch = _OneshotAddLaunch(
        dtype_name, world_size, rank, stage_input, device_slot_selection,
        slot_bias, transport, threads,
    )
    cache_key = (
        dtype_name, int(world_size), int(rank), bool(stage_input),
        bool(device_slot_selection), slot_bias, str(transport), int(threads),
        ("pdl", bool(launch._pdl)),
    )
    raise_if_kernel_resolution_frozen("cute.compile", target=launch, cache_key=cache_key)
    raw = b12x_compile(
        launch,
        _dummy(cutlass.Uint64, 8),
        _dummy(cutlass.Uint64, 8),
        _dummy(cutlass.Uint32, 16),
        _dummy(cutlass.Uint32, 16),
        _dummy(cutlass.Uint32, 16),
        1, 1, 1, 1, 1, 1, 1, 1,
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key("comm.pcie.oneshot_add", 1, cache_key),
    )

    def run(
        peer_table_address: int,
        signal_table_address: int,
        input_address: int,
        addend_address: int,
        output_address: int,
        size_packs: int,
        plain_region_packs: int,
        plain_capacity_packs: int,
        plain_local_slot0: int,
        plain_peer_slot0: int,
        plain_local_slot1: int,
        plain_peer_slot1: int,
        grid_x: int,
    ) -> None:
        raw(
            make_ptr(cutlass.Uint64, peer_table_address, cute.AddressSpace.gmem, assumed_align=8),
            make_ptr(cutlass.Uint64, signal_table_address, cute.AddressSpace.gmem, assumed_align=8),
            make_ptr(cutlass.Uint32, input_address, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Uint32, addend_address, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Uint32, output_address, cute.AddressSpace.gmem, assumed_align=16),
            int(size_packs), int(plain_region_packs), int(plain_capacity_packs),
            int(plain_local_slot0), int(plain_peer_slot0), int(plain_local_slot1), int(plain_peer_slot1),
            int(grid_x), current_cuda_stream(),
        )

    _PREPARED_ONESHOT_ADD_LAUNCHERS.add(process_key)
    return attach_programs(run, raw)


@program_cache
def get_expert_reduce_norm_launcher(
    world_size: int,
    rank: int,
    full_packs: int,
    local_packs: int,
    device_slot_selection: bool,
    slot_bias: int,
    threads: int,
    device_index: int,
    use_mcast: bool = False,
) -> Callable[..., None]:
    process_key = (
        int(world_size), int(rank), int(full_packs), int(local_packs),
        bool(device_slot_selection), int(slot_bias) & 1 if device_slot_selection else 0,
        int(threads), int(device_index),
    ) + (("mcast",) if use_mcast else ())
    del device_index
    slot_bias = int(slot_bias) & 1 if device_slot_selection else 0
    launch = _OneshotExpertReduceNormLaunch(
        world_size, rank, full_packs, local_packs, device_slot_selection, slot_bias, threads,
        use_mcast=use_mcast,
    )
    cache_key = (
        int(world_size), int(rank), int(full_packs), int(local_packs),
        bool(device_slot_selection), slot_bias, int(threads),
    ) + (("mcast",) if use_mcast else ())
    raise_if_kernel_resolution_frozen("cute.compile", target=launch, cache_key=cache_key)
    raw = b12x_compile(
        launch,
        _dummy(cutlass.Uint64, 8),
        _dummy(cutlass.Uint64, 8),
        _dummy(cutlass.Uint32, 16),
        _dummy(cutlass.Uint32, 16),
        _dummy(cutlass.Uint32, 16),
        1, 4096, Float32(1e-5), 1,
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key("comm.pcie.expert_reduce_norm", 1, cache_key),
    )

    def run(
        peer_table_address: int,
        signal_table_address: int,
        input_address: int,
        weight_address: int,
        output_address: int,
        plain_region_packs: int,
        plain_capacity_packs: int,
        eps: float,
        rows: int,
    ) -> None:
        if plain_capacity_packs < _EXPERT_RN_TAIL_PACKS or plain_region_packs <= 0:
            raise ValueError("expert reduce-norm requires payload-ready staging capacity")
        if not 1 <= rows <= 32:
            raise ValueError("expert reduce-norm covers 1 to 32 decode rows")
        raw(
            make_ptr(cutlass.Uint64, peer_table_address, cute.AddressSpace.gmem, assumed_align=8),
            make_ptr(cutlass.Uint64, signal_table_address, cute.AddressSpace.gmem, assumed_align=8),
            make_ptr(cutlass.Uint32, input_address, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Uint32, weight_address, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Uint32, output_address, cute.AddressSpace.gmem, assumed_align=16),
            int(plain_region_packs), int(plain_capacity_packs), Float32(float(eps)),
            int(rows), current_cuda_stream(),
        )

    _PREPARED_EXPERT_RN_LAUNCHERS.add(process_key)
    return attach_programs(run, raw)


@program_cache(scope="preparation")
def compile_oneshot_add_variants(payload, ordinal):
    import torch

    q = dict(payload)
    dtype_name = str(q["dtype"])
    world_size = int(q["world_size"])
    rank = int(q["rank"])
    stage_input = bool(q["stage_input"])
    variants = ((False, 0), (True, 0), (True, 1)) if stage_input else ((False, 0),)
    transports = [
        ("pull", int(q["eager_threads"])),
    ]
    if stage_input:
        from ._mcast_pex88096 import mcast_enabled
        for th in (32, 64, 128, 256, 512):
            transports.extend([
                ("pull", th),
                ("remote_push_ll", th),
                ("remote_push_simple", th),
                ("remote_push_full", th),
                ("remote_push_rsag", th),
            ])
            if world_size == 9:
                transports.append(("remote_push_rsag_side", th))
        if mcast_enabled(world_size):
            for th in (32, 64, 128, 256, 512):
                transports.append(("remote_push_full_mcast", th))
                transports.append(("remote_push_rsag_mcast", th))
    result = {}
    with torch.cuda.device(int(ordinal)):
        for tr, th in transports:
            for dev_sel, bias in variants:
                eff_tr = tr if dev_sel else "pull"
                eff_th = th if dev_sel else int(q["eager_threads"])
                key = (eff_tr, eff_th, dev_sel, bias)
                if key not in result:
                    result[key] = get_oneshot_add_launcher(
                        dtype_name, world_size, rank, stage_input,
                        dev_sel, bias, eff_tr, eff_th, int(ordinal),
                    )
    return result


@program_cache(scope="preparation")
def compile_expert_reduce_norm_variants(payload, ordinal):
    import torch
    from ._mcast_pex88096 import mcast_enabled

    q = dict(payload)
    world_size = int(q["world_size"])
    rank = int(q["rank"])
    full_packs = int(q["full_packs"])
    local_packs = int(q["local_packs"])
    threads = int(q["threads"])
    # Empirically verified on 9x RTX PRO 6000 (dual PEX88096, RMPcieP2PType=1):
    # Direct BAR1 P2P ERN beats mcast stat exchange by 12-20% at M=6,12,24 (9.17 vs 11.04 us at M=6).
    use_mcast = False
    variants = ((False, 0), (True, 0), (True, 1))
    with torch.cuda.device(int(ordinal)):
        return {
            variant: get_expert_reduce_norm_launcher(
                world_size, rank, full_packs, local_packs,
                variant[0], variant[1], threads, int(ordinal),
                use_mcast=use_mcast,
            )
            for variant in variants
        }
