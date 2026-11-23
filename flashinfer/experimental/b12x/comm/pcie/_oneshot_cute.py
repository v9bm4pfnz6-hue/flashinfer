"""CuTe DSL implementations of the PCIe oneshot collectives.

The launch ABI uses stable device-resident ``uint64`` pointer tables. Payload
transfers use aligned 16-byte records. TP2 graph peer-push records carry their
generation beside the payload so readiness does not depend on a separate peer
atomic operation.
"""

from __future__ import annotations

import os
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
    st_global_v4_f32,
    st_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr

from ._side_routes import side_entry_forwards
from ._cute_intrinsics import (
    add_bf16x2,
    add_rn_f32,
    mul_rn_f32,
    ld_global_u32,
    ld_global_u64,
    add_f16x2,
    atomic_add_global_u32,
    f32_as_u32,
    graph_epoch_arrive,
    plain_graph_epoch_arrive,
    ld_global_f32,
    ld_relaxed_gpu_u32,
    ld_acquire_sys_global_v4_u32,
    ld_relaxed_sys_global_v4_u32,
    pack_f32x2_to_bf16x2,
    pack_f32x2_to_f16x2,
    pcie_arrive_and_wait,
    rsqrt_approx_f32,
    spin_until_changed_acquire_gpu,
    st_global_f32,
    st_global_u32,
    st_release_sys_global_v4_u32,
    st_relaxed_sys_global_v4_u32,
    threadfence_gpu,
    unpack_bf16x2,
    unpack_f16x2,
)


_MAX_BLOCKS = 36
_MAX_RANKS = 16
_FLAG_STRIDE = 32
_SELF_COUNTER_BYTES = _MAX_BLOCKS * _MAX_RANKS * 4
_PEER_SLOT_BYTES = _MAX_BLOCKS * _MAX_RANKS * _FLAG_STRIDE * 4
_PEER_COUNTER_BYTES = 2 * _PEER_SLOT_BYTES
# Words one through four of the first padded peer-flag record are unused by
# the barrier layout. Graph slot counters live there without changing signal
# allocation; plain peer-push has a separate lifetime from pull and fused ops.
_GRAPH_EPOCH_OFFSET = _SELF_COUNTER_BYTES + 4
_GRAPH_ARRIVED_OFFSET = _SELF_COUNTER_BYTES + 8
_PLAIN_GRAPH_EPOCH_OFFSET = _SELF_COUNTER_BYTES + 12
_PLAIN_GRAPH_ARRIVED_OFFSET = _SELF_COUNTER_BYTES + 16
_PLAIN_GRAPH_LAST_EPOCH = 0xFFFFFFFD
_RMS_ARRIVE_OFFSET = _SELF_COUNTER_BYTES + _PEER_COUNTER_BYTES
_RMS_GEN_OFFSET = 150_016
_RMS_PARTIAL_OFFSET = 150_272
_REG_PACKS = 3

_DTYPE_PACK_ELEMS = {"float32": 4, "float16": 8, "bfloat16": 8}

# CUDA graph capture must never be the first call that compiles or loads a
# specialization.  These process-local keys record successful launcher
# construction; host runtimes query them before entering the capture path.
_PREPARED_ONESHOT_LAUNCHERS: set[tuple[object, ...]] = set()
_PREPARED_FUSED_ONESHOT_LAUNCHERS: set[tuple[object, ...]] = set()


class _PackedMath:
    def __init__(self, dtype_name: str) -> None:
        if dtype_name not in _DTYPE_PACK_ELEMS:
            raise ValueError(f"unsupported oneshot dtype {dtype_name!r}")
        self._dtype_name = dtype_name
        self._pack_elems = _DTYPE_PACK_ELEMS[dtype_name]

    @cute.jit
    def _publish_bf16_words(self, address: Int64, words) -> None:
        encoded = cute.make_rmem_tensor((4,), Uint32)
        for word in cutlass.range_constexpr(4):
            value = words[word]
            encoded[word] = (
                value
                | (Uint32((value & Uint32(0xFFFF)) == Uint32(0)) << Uint32(15))
                | (Uint32((value & Uint32(0xFFFF0000)) == Uint32(0)) << Uint32(31))
            )
        st_relaxed_sys_global_v4_u32(
            address, encoded[0], encoded[1], encoded[2], encoded[3]
        )

    @cute.jit
    def _receive_bf16_sum(
        self,
        local_base: Int64,
        shard_packs: Int64,
        index: Int64,
        accumulator: cute.Tensor,
    ) -> None:
        incoming = cute.make_rmem_tensor((self._world_size, 4), Uint32)
        waiting = cutlass.Boolean(True)
        while waiting:
            waiting = cutlass.Boolean(False)
            for peer in cutlass.range_constexpr(self._world_size):
                address = local_base + (Int64(peer) * shard_packs + index) * Int64(16)
                words = ld_relaxed_sys_global_v4_u32(address)
                for word in cutlass.range_constexpr(4):
                    incoming[peer, word] = words[word]
                    waiting = (
                        waiting
                        | ((words[word] & Uint32(0xFFFF)) == Uint32(0))
                        | ((words[word] & Uint32(0xFFFF0000)) == Uint32(0))
                    )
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
        for peer in cutlass.range_constexpr(self._world_size):
            address = local_base + (Int64(peer) * shard_packs + index) * Int64(16)
            st_relaxed_sys_global_v4_u32(
                address, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            )

    @cute.jit
    def _accumulate_words(
        self,
        accumulator: cute.Tensor,
        word0: Uint32,
        word1: Uint32,
        word2: Uint32,
        word3: Uint32,
        initialize: cutlass.Constexpr[bool],
    ) -> None:
        words = (word0, word1, word2, word3)
        if cutlass.const_expr(self._dtype_name == "float32"):
            for word in cutlass.range_constexpr(4):
                value = u32_as_f32(words[word])
                if cutlass.const_expr(initialize):
                    accumulator[word] = value
                else:
                    accumulator[word] = accumulator[word] + value
        else:
            for word in cutlass.range_constexpr(4):
                if cutlass.const_expr(self._dtype_name == "float16"):
                    lo, hi = unpack_f16x2(words[word])
                else:
                    lo, hi = unpack_bf16x2(words[word])
                lane = word * 2
                if cutlass.const_expr(initialize):
                    accumulator[lane] = lo
                    accumulator[lane + 1] = hi
                else:
                    accumulator[lane] = accumulator[lane] + lo
                    accumulator[lane + 1] = accumulator[lane + 1] + hi

    @cute.jit
    def _load_accumulate(
        self,
        accumulator: cute.Tensor,
        address: Int64,
        initialize: cutlass.Constexpr[bool],
    ) -> None:
        words = ld_global_v4_u32(address)
        self._accumulate_words(
            accumulator,
            words[0],
            words[1],
            words[2],
            words[3],
            initialize,
        )

    @cute.jit
    def _store_accumulator(self, address: Int64, accumulator: cute.Tensor) -> None:
        if cutlass.const_expr(self._dtype_name == "float32"):
            st_global_v4_f32(
                address,
                accumulator[0],
                accumulator[1],
                accumulator[2],
                accumulator[3],
            )
        else:
            packed = cute.make_rmem_tensor((4,), cutlass.Uint32)
            for word in cutlass.range_constexpr(4):
                lane = word * 2
                if cutlass.const_expr(self._dtype_name == "float16"):
                    packed[word] = pack_f32x2_to_f16x2(
                        accumulator[lane], accumulator[lane + 1]
                    )
                else:
                    packed[word] = pack_f32x2_to_bf16x2(
                        accumulator[lane], accumulator[lane + 1]
                    )
            st_global_v4_u32(address, packed[0], packed[1], packed[2], packed[3])

    @cute.jit
    def _copy_pack(self, source: Int64, destination: Int64) -> None:
        words = ld_global_v4_u32(source)
        st_global_v4_u32(destination, words[0], words[1], words[2], words[3])

    @cute.jit
    def _warp_reduce_down(self, value: Float32) -> Float32:
        for offset in (16, 8, 4, 2, 1):
            value = value + cute.arch.shuffle_sync_down(value, offset=offset)
        return value


class _OneshotLaunch(_PackedMath):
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
        super().__init__(dtype_name)
        if transport not in (
            "pull",
            "tp2_remote_push",
            "tp2_remote_push_stream",
            "tp2_remote_push_simple",
            "remote_push_ll",
            "remote_push_simple",
            "remote_push_full",
            "remote_push_rsag",
            "remote_push_rsag_side",
            "remote_push_full_mcast",
            "remote_push_rsag_mcast",
        ):
            raise ValueError(f"invalid plain oneshot transport {transport!r}")
        if transport.startswith("tp2_remote_push") and (
            world_size != 2
            or not stage_input
            or not device_slot_selection
            or dtype_name not in ("float16", "bfloat16")
        ):
            raise ValueError(
                "TP2 remote push requires a graph-owned staged FP16 or BF16 "
                "input on two ranks"
            )
        if transport in ("remote_push_ll", "remote_push_simple") and (
            world_size not in (2, 3, 4, 6, 8, 9, 10)
            or not 0 <= rank < world_size
            or not stage_input
            or not device_slot_selection
            or dtype_name not in ("float16", "bfloat16")
        ):
            raise ValueError(
                "tagged peer push requires graph-owned staged FP16/BF16 input"
            )
        if transport in ("remote_push_rsag_side", "remote_push_full_mcast", "remote_push_rsag_mcast") and world_size != 9:
            raise ValueError("world-9 topology/multicast transports are defined for nine ranks")
        if transport in (
            "remote_push_full",
            "remote_push_rsag",
            "remote_push_rsag_side",
            "remote_push_full_mcast",
            "remote_push_rsag_mcast",
        ) and (
            world_size not in (2, 3, 4, 6, 8, 9, 10)
            or not stage_input
            or not device_slot_selection
            or dtype_name != "bfloat16"
        ):
            raise ValueError(
                "Payload-ready push requires staged BF16 input on a supported rank group"
            )
        self._world_size = int(world_size)
        self._rank = int(rank)
        self._stage_input = bool(stage_input)
        self._device_slot_selection = bool(device_slot_selection)
        self._slot_bias = int(slot_bias) & 1
        self._transport = transport
        # Reduce-scatter, then the owners' results gathered: pushed to every peer, sent along
        # side-entry routes, or broadcast in 1 hop via PEX88096 hardware PCIe multicast.
        self._rsag = transport in ("remote_push_rsag", "remote_push_rsag_side", "remote_push_rsag_mcast")
        self._side_forwards = (
            side_entry_forwards(self._rank)
            if transport == "remote_push_rsag_side"
            else frozenset()
        )
        self._threads = int(threads)
        self._pdl = _ONESHOT_PDL and transport == "pull"

    @cute.jit
    def __call__(
        self,
        peer_ptrs: cute.Pointer,
        signal_ptrs: cute.Pointer,
        input_ptr: cute.Pointer,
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
        self.kernel(
            peer_ptrs,
            signal_ptrs,
            input_ptr,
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

    @cute.jit
    def _pack_owner(self, index: Int32, size_packs: Int32) -> Int32:
        part = size_packs // Int32(self._world_size)
        owner = Int32(self._world_size - 1)
        if part > Int32(0):
            owner = cutlass.min(index // part, Int32(self._world_size - 1))
        return owner

    @cute.jit
    def _multi_gpu_barrier(self, signal_ptrs: cute.Pointer) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self._stage_input):
            cute.arch.sync_threads()
        if tidx < Int32(self._world_size):
            self_signal = Int64(signal_ptrs[self._rank])
            peer_signal = Int64(signal_ptrs[tidx])
            self_counter = self_signal + (
                Int64(bidx) * Int64(_MAX_RANKS) + Int64(tidx)
            ) * Int64(4)
            peer_slot0 = (
                peer_signal
                + Int64(_SELF_COUNTER_BYTES)
                + (
                    Int64(bidx) * Int64(_MAX_RANKS * _FLAG_STRIDE)
                    + Int64(self._rank * _FLAG_STRIDE)
                )
                * Int64(4)
            )
            wait_slot0 = (
                self_signal
                + Int64(_SELF_COUNTER_BYTES)
                + (
                    Int64(bidx) * Int64(_MAX_RANKS * _FLAG_STRIDE)
                    + Int64(tidx) * Int64(_FLAG_STRIDE)
                )
                * Int64(4)
            )
            pcie_arrive_and_wait(
                self_counter,
                peer_slot0,
                wait_slot0,
                Int64(_PEER_SLOT_BYTES),
            )
        cute.arch.sync_threads()

    @cute.jit
    def _clear_plain_graph_slots(
        self,
        signal_ptrs: cute.Pointer,
        plain_local_slot0: Int64,
        plain_local_slot1: Int64,
        plain_region_packs: Int64,
        plain_capacity_packs: Int64,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        stride = Int32(gdim) * Int32(self._threads)
        # These barriers join matching CTAs, so clearing must follow reader ownership.
        self._multi_gpu_barrier(signal_ptrs)
        for clear_slot in cutlass.range_constexpr(2):
            clear_base = plain_local_slot0
            if cutlass.const_expr(clear_slot == 1):
                clear_base = plain_local_slot1
            clear_base += plain_region_packs * Int64(16)
            clear_index = Int64(bidx) * Int64(self._threads) + Int64(tidx)
            if cutlass.const_expr(self._transport == "tp2_remote_push_stream"):
                while clear_index < plain_capacity_packs:
                    line = clear_base + clear_index * Int64(32)
                    st_global_v4_u32(line, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                    st_global_v4_u32(
                        line + Int64(16), Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    )
                    clear_index += Int64(stride)
            else:
                clear_limit = plain_capacity_packs * Int64(2)
                if cutlass.const_expr(self._transport == "tp2_remote_push_simple"):
                    clear_limit -= Int64(_MAX_BLOCKS)
                while clear_index < clear_limit:
                    st_global_v4_u32(
                        clear_base + clear_index * Int64(16),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                    )
                    clear_index += Int64(stride)
                if cutlass.const_expr(self._transport == "tp2_remote_push_simple"):
                    # Active CTA flags belong to their pollers; the rest are unused.
                    if tidx == Int32(0):
                        flag = Int64(bidx)
                        while flag < Int64(_MAX_BLOCKS):
                            st_global_v4_u32(
                                clear_base + (clear_limit + flag) * Int64(16),
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                            )
                            flag += Int64(gdim)
        # Both ranks finish clearing before another kernel may reuse either slot.
        self._multi_gpu_barrier(signal_ptrs)

    @cute.kernel
    def kernel(
        self,
        peer_ptrs: cute.Pointer,
        signal_ptrs: cute.Pointer,
        input_ptr: cute.Pointer,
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
                # All threads retain the epoch before the final CTA advances it.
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
            if cutlass.const_expr(self._stage_input):
                staging_base = Int64(peer_ptrs[self._rank])
                stage_index = index
                while stage_index < size_packs:
                    self._copy_pack(
                        input_base + Int64(stage_index) * Int64(16),
                        staging_base + Int64(stage_index) * Int64(16),
                    )
                    stage_index += stride

            self._multi_gpu_barrier(signal_ptrs)
            if cutlass.const_expr(self._pdl):
                cute.arch.griddepcontrol_launch_dependents()

            while index < size_packs:
                accumulator = cute.make_rmem_tensor(
                    (self._pack_elems,), cutlass.Float32
                )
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
                words = ld_global_v4_u32(input_base + Int64(publish_index) * Int64(16))
                self._publish_bf16_words(
                    mcast_send + Int64(publish_index) * Int64(16), words
                )
                publish_index += stride

            while index < size_packs:
                incoming = cute.make_rmem_tensor((self._world_size, 4), Uint32)
                self_words = ld_global_v4_u32(input_base + Int64(index) * Int64(16))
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

            # Phase 1: Zero-division CTA-partitioned staggered cyclic Reduce-Scatter push
            # When gdim >= 8, each CTA (bidx & 7) owns one target peer -> 100% coalesced warps,
            # 100% SM utilization, zero integer division, and zero 9-to-1 incast!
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
                    words = ld_global_v4_u32(input_base + Int64(gidx) * Int64(16))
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
                        words = ld_global_v4_u32(input_base + Int64(gidx) * Int64(16))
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

            # Phase 2: Owner FP32 reduce (8-way parallel MLP poll) + 1-Hop HW Multicast!
            my_start = Int32(self._rank) * part
            my_end = size_packs if self._rank == self._world_size - 1 else my_start + part
            off = index
            while my_start + off < my_end:
                gidx = my_start + off
                incoming = cute.make_rmem_tensor((self._world_size, 4), Uint32)
                self_words = ld_global_v4_u32(input_base + Int64(gidx) * Int64(16))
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

            # Phase 3: Zero-division CTA-partitioned parallel poll of 8 owners' 1-hop HW mcast slots
            # (threads with index >= my_len skip Phase 2 and start Phase 3 immediately!)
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
                words = ld_global_v4_u32(input_base + Int64(publish_index) * Int64(16))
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
                        result[0],
                        result[1],
                        result[2],
                        result[3],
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
                        # The result leaves along the side-entry routes: to this rank's
                        # partner, to one member of each other leaf of its side and to one
                        # rank of the other side.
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
                # Input publication and output use identical pack ownership for aliases.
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
                            # Forward the published words of another owner's result to the
                            # ranks that receive that owner's results from this one.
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
                                                gathered[0],
                                                gathered[1],
                                                gathered[2],
                                                gathered[3],
                                            )
                        st_global_v4_u32(
                            output_base + Int64(index) * Int64(16),
                            gathered[0],
                            gathered[1],
                            gathered[2],
                            gathered[3],
                        )
                        st_relaxed_sys_global_v4_u32(
                            address, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        )
                    index += stride
        elif cutlass.const_expr(
            self._transport in ("remote_push_ll", "remote_push_simple")
        ):
            # The final grid-stride increment may exceed the Int32 payload size.
            index = Int64(index)
            stride = Int64(stride)
            slot_table = peer_ptrs + Int64(slot) * Int64(_MAX_RANKS)
            local_base = Int64(slot_table[self._rank]) + plain_region_packs * Int64(16)
            source_bytes = plain_capacity_packs * Int64(32)
            expected = generation + Uint32(2)
            flag_offset = (
                source_bytes - Int64(_MAX_BLOCKS * 16) + Int64(bidx) * Int64(16)
            )

            # Publish every owned pack to every receiver before an aliased output is written.
            publish_index = index
            while publish_index < size_packs:
                words = ld_global_v4_u32(input_base + Int64(publish_index) * Int64(16))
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
                                words[0],
                                words[1],
                                words[2],
                                words[3],
                            )
                        else:
                            for half in cutlass.range_constexpr(2):
                                st_relaxed_sys_global_v4_u32(
                                    address
                                    + (publish_index * Int64(2) + Int64(half))
                                    * Int64(16),
                                    words[half * 2],
                                    expected,
                                    words[half * 2 + 1],
                                    expected,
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
                accumulator = cute.make_rmem_tensor((self._pack_elems,), Float32)
                self._load_accumulate(
                    accumulator, input_base + Int64(index) * Int64(16), True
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
                        # Arbitrary dense bits must never remain as a later LL wire tag.
                        st_global_v4_u32(
                            address + Int64(index) * Int64(16),
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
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
                # The barrier pairs matching CTAs, so clearing follows live-record ownership.
                clear_index = Int64(bidx) * Int64(self._threads) + Int64(tidx)
                clear_count = plain_capacity_packs
                if cutlass.const_expr(self._transport == "remote_push_simple"):
                    clear_count = plain_capacity_packs * Int64(2) - Int64(_MAX_BLOCKS)
                while clear_index < clear_count:
                    for clear_slot in cutlass.range_constexpr(2):
                        for source_slot in cutlass.range_constexpr(
                            self._world_size - 1
                        ):
                            address = (
                                Int64(peer_ptrs[clear_slot * _MAX_RANKS + self._rank])
                                + plain_region_packs * Int64(16)
                                + Int64(source_slot) * source_bytes
                            )
                            if cutlass.const_expr(
                                self._transport == "remote_push_simple"
                            ):
                                st_global_v4_u32(
                                    address + clear_index * Int64(16),
                                    Uint32(0),
                                    Uint32(0),
                                    Uint32(0),
                                    Uint32(0),
                                )
                            else:
                                for half in cutlass.range_constexpr(2):
                                    st_global_v4_u32(
                                        address
                                        + (clear_index * Int64(2) + Int64(half))
                                        * Int64(16),
                                        Uint32(0),
                                        Uint32(0),
                                        Uint32(0),
                                        Uint32(0),
                                    )
                    clear_index += Int64(stride)
                if cutlass.const_expr(self._transport == "remote_push_simple"):
                    if tidx == Int32(0):
                        flag_index = Int32(bidx)
                        while flag_index < Int32(_MAX_BLOCKS):
                            for clear_slot in cutlass.range_constexpr(2):
                                for source_slot in cutlass.range_constexpr(
                                    self._world_size - 1
                                ):
                                    address = (
                                        Int64(
                                            peer_ptrs[
                                                clear_slot * _MAX_RANKS + self._rank
                                            ]
                                        )
                                        + plain_region_packs * Int64(16)
                                        + Int64(source_slot) * source_bytes
                                        + source_bytes
                                        - Int64(_MAX_BLOCKS * 16)
                                        + Int64(flag_index) * Int64(16)
                                    )
                                    st_global_v4_u32(
                                        address,
                                        Uint32(0),
                                        Uint32(0),
                                        Uint32(0),
                                        Uint32(0),
                                    )
                            flag_index += Int32(gdim)
                self._multi_gpu_barrier(signal_ptrs)
        elif cutlass.const_expr(self._transport.startswith("tp2_remote_push")):
            peer_rank = self._rank ^ 1
            local_scratch_base = plain_local_slot0
            peer_scratch_base = plain_peer_slot0
            if slot != Uint32(0):
                local_scratch_base = plain_local_slot1
                peer_scratch_base = plain_peer_slot1
            peer_write_base = peer_scratch_base + plain_region_packs * Int64(16)
            local_poll_base = local_scratch_base + plain_region_packs * Int64(16)
            # Wire tags zero and one are reserved. Before the epoch restarts,
            # both ranks drain and clear the full incoming capacity, including
            # records not touched by this shape.
            expected_generation = generation + Uint32(2)
            retained_words = cute.make_rmem_tensor((4,), Uint32)
            for word in cutlass.range_constexpr(4):
                retained_words[word] = Uint32(0)

            if cutlass.const_expr(self._transport == "tp2_remote_push_simple"):
                # Match NCCL Simple publication: the payload crosses PCIe once,
                # 16 bytes per pack, and each CTA then raises one generation line
                # after a system fence. LL records take 32 bytes per pack, so the
                # last lines of the incoming capacity hold the CTA flags. A flag
                # validates only on this generation in every lane, which neither
                # an older flag nor an LL record carries.
                flag_offset = (
                    plain_capacity_packs * Int64(32)
                    - Int64(_MAX_BLOCKS * 16)
                    + Int64(bidx) * Int64(16)
                )
                publish_index = index
                while publish_index < size_packs:
                    words = ld_global_v4_u32(
                        input_base + Int64(publish_index) * Int64(16)
                    )
                    if size_packs <= stride:
                        for word in cutlass.range_constexpr(4):
                            retained_words[word] = words[word]
                    st_global_v4_u32(
                        peer_write_base + Int64(publish_index) * Int64(16),
                        words[0],
                        words[1],
                        words[2],
                        words[3],
                    )
                    publish_index += stride
                cute.arch.sync_threads()
                if Int32(tidx) == Int32(0):
                    st_release_sys_global_v4_u32(
                        peer_write_base + flag_offset,
                        expected_generation,
                        expected_generation,
                        expected_generation,
                        expected_generation,
                    )
                    flag = ld_relaxed_sys_global_v4_u32(local_poll_base + flag_offset)
                    waiting = (
                        (flag[0] ^ expected_generation)
                        | (flag[1] ^ expected_generation)
                        | (flag[2] ^ expected_generation)
                        | (flag[3] ^ expected_generation)
                    )
                    while waiting != Uint32(0):
                        flag = ld_relaxed_sys_global_v4_u32(
                            local_poll_base + flag_offset
                        )
                        waiting = (
                            (flag[0] ^ expected_generation)
                            | (flag[1] ^ expected_generation)
                            | (flag[2] ^ expected_generation)
                            | (flag[3] ^ expected_generation)
                        )
                    # The successful read and same-location acquire form one pattern.
                    ld_acquire_sys_global_v4_u32(local_poll_base + flag_offset)
                cute.arch.sync_threads()
                while index < size_packs:
                    local_words = retained_words
                    if size_packs > stride:
                        loaded_words = ld_global_v4_u32(
                            input_base + Int64(index) * Int64(16)
                        )
                        for word in cutlass.range_constexpr(4):
                            local_words[word] = loaded_words[word]
                    peer_words = ld_relaxed_sys_global_v4_u32(
                        local_poll_base + Int64(index) * Int64(16)
                    )
                    packed_sum = cute.make_rmem_tensor((4,), cutlass.Uint32)
                    for word in cutlass.range_constexpr(4):
                        if cutlass.const_expr(self._dtype_name == "float16"):
                            packed_sum[word] = add_f16x2(
                                local_words[word], peer_words[word]
                            )
                        else:
                            packed_sum[word] = add_bf16x2(
                                local_words[word], peer_words[word]
                            )
                    st_global_v4_u32(
                        output_base + Int64(index) * Int64(16),
                        packed_sum[0],
                        packed_sum[1],
                        packed_sum[2],
                        packed_sum[3],
                    )
                    # Dense payload bits must not become tags in a later LL epoch.
                    st_global_v4_u32(
                        local_poll_base + Int64(index) * Int64(16),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                    )
                    index += stride

            if cutlass.const_expr(self._transport == "tp2_remote_push"):
                line_count = size_packs * Int32(2)
                publish_index = index
                while publish_index < line_count:
                    words = ld_global_v2_u32(
                        input_base + Int64(publish_index) * Int64(8)
                    )
                    if line_count <= stride:
                        for word in cutlass.range_constexpr(2):
                            retained_words[word] = words[word]
                    # Match NCCL LL publication: each naturally aligned
                    # 16-byte line carries eight payload bytes and two copies
                    # of the generation. The protocol does not assume that the
                    # line is atomically visible; repeated generation lanes let
                    # the receiver reject a torn observation.
                    line_base = peer_write_base + Int64(publish_index) * Int64(16)
                    st_relaxed_sys_global_v4_u32(
                        line_base,
                        words[0],
                        expected_generation,
                        words[1],
                        expected_generation,
                    )
                    publish_index += stride
                while index < line_count:
                    local_words = retained_words
                    if line_count > stride:
                        loaded_words = ld_global_v2_u32(
                            input_base + Int64(index) * Int64(8)
                        )
                        for word in cutlass.range_constexpr(2):
                            local_words[word] = loaded_words[word]
                    line_address = local_poll_base + Int64(index) * Int64(16)
                    line = ld_relaxed_sys_global_v4_u32(line_address)
                    waiting = (line[1] ^ expected_generation) | (
                        line[3] ^ expected_generation
                    )
                    while waiting != Uint32(0):
                        line = ld_relaxed_sys_global_v4_u32(line_address)
                        waiting = (line[1] ^ expected_generation) | (
                            line[3] ^ expected_generation
                        )
                    packed_sum = cute.make_rmem_tensor((2,), Uint32)
                    for word in cutlass.range_constexpr(2):
                        if cutlass.const_expr(self._dtype_name == "float16"):
                            packed_sum[word] = add_f16x2(
                                local_words[word], line[word * 2]
                            )
                        else:
                            packed_sum[word] = add_bf16x2(
                                local_words[word], line[word * 2]
                            )
                    st_global_v2_u32(
                        output_base + Int64(index) * Int64(8),
                        packed_sum[0],
                        packed_sum[1],
                    )
                    index += stride

            if cutlass.const_expr(self._transport == "tp2_remote_push_stream"):
                while index < size_packs:
                    local_words = ld_global_v4_u32(
                        input_base + Int64(index) * Int64(16)
                    )
                    peer_line_address = peer_write_base + Int64(index) * Int64(32)
                    st_relaxed_sys_global_v4_u32(
                        peer_line_address,
                        local_words[0],
                        expected_generation,
                        local_words[1],
                        expected_generation,
                    )
                    st_relaxed_sys_global_v4_u32(
                        peer_line_address + Int64(16),
                        local_words[2],
                        expected_generation,
                        local_words[3],
                        expected_generation,
                    )
                    line_address = local_poll_base + Int64(index) * Int64(32)
                    line0 = ld_relaxed_sys_global_v4_u32(line_address)
                    line1 = ld_relaxed_sys_global_v4_u32(line_address + Int64(16))
                    waiting = (
                        (line0[1] ^ expected_generation)
                        | (line0[3] ^ expected_generation)
                        | (line1[1] ^ expected_generation)
                        | (line1[3] ^ expected_generation)
                    )
                    while waiting != Uint32(0):
                        line0 = ld_relaxed_sys_global_v4_u32(line_address)
                        line1 = ld_relaxed_sys_global_v4_u32(line_address + Int64(16))
                        waiting = (
                            (line0[1] ^ expected_generation)
                            | (line0[3] ^ expected_generation)
                            | (line1[1] ^ expected_generation)
                            | (line1[3] ^ expected_generation)
                        )
                    peer_words = (line0[0], line0[2], line1[0], line1[2])
                    packed_sum = cute.make_rmem_tensor((4,), cutlass.Uint32)
                    for word in cutlass.range_constexpr(4):
                        if cutlass.const_expr(self._dtype_name == "float16"):
                            packed_sum[word] = add_f16x2(
                                local_words[word], peer_words[word]
                            )
                        else:
                            packed_sum[word] = add_bf16x2(
                                local_words[word], peer_words[word]
                            )
                    st_global_v4_u32(
                        output_base + Int64(index) * Int64(16),
                        packed_sum[0],
                        packed_sum[1],
                        packed_sum[2],
                        packed_sum[3],
                    )
                    index += stride

            if generation == Uint32(_PLAIN_GRAPH_LAST_EPOCH):
                self._clear_plain_graph_slots(
                    signal_ptrs,
                    plain_local_slot0,
                    plain_local_slot1,
                    plain_region_packs,
                    plain_capacity_packs,
                )


class _FusedOneshotLaunch(_PackedMath):
    def __init__(
        self,
        dtype_name: str,
        world_size: int,
        rank: int,
        mode: str,
        single_cta: bool,
        register_normalize: bool,
        device_slot_selection: bool,
        slot_bias: int,
        threads: int,
        residual_dtype: str | None = None,
        weight_dtype: str | None = None,
        output_dtype: str | None = None,
        zero_centered: bool = False,
        reduction_dtype: str | None = None,
        input_addend: bool = False,
        group_size: int = 0,
        group_id_limit: int = 0,
        group_ids_dtype: str = "int32",
        normalize: bool = True,
    ) -> None:
        super().__init__(dtype_name)
        self._residual_dtype = residual_dtype or dtype_name
        self._weight_dtype = weight_dtype or dtype_name
        self._output_dtype = output_dtype or dtype_name
        for dtype in (self._residual_dtype, self._weight_dtype, self._output_dtype):
            if dtype not in _DTYPE_PACK_ELEMS:
                raise ValueError(f"unsupported fused RMSNorm dtype {dtype!r}")
        if reduction_dtype not in (None, "float32", "float16", "bfloat16"):
            raise ValueError(
                f"unsupported reduction rounding dtype {reduction_dtype!r}"
            )
        self._zero_centered = bool(zero_centered)
        self._reduction_dtype = reduction_dtype
        self._group_size, self._group_id_limit = int(group_size), int(group_id_limit)
        self._group_ids_dtype = group_ids_dtype
        self._input_addend = bool(input_addend)
        self._apply_norm = bool(normalize)
        if (self._input_addend or self._group_size) and mode == "registered":
            raise ValueError("input addend requires staged collective storage")
        if mode not in (
            "registered",
            "stage_pull",
            "stage_push",
            "stage_remote_push",
            "stage_tp8_owner",
            "stage_tp4_owner",
            "stage_bf16_sentinel",
        ):
            raise ValueError(f"invalid fused oneshot mode {mode!r}")
        if mode == "stage_remote_push" and world_size not in (2, 4):
            raise ValueError("fused remote push requires TP2 or TP4")
        if mode == "stage_bf16_sentinel" and (
            world_size != 4 or dtype_name != "bfloat16"
        ):
            raise ValueError("payload-ready fused reduction requires TP4 BF16")
        if mode == "stage_tp8_owner" and world_size != 8:
            raise ValueError("fused owner transport requires TP8")
        if mode == "stage_tp8_owner" and dtype_name not in (
            "float16",
            "bfloat16",
        ):
            raise ValueError("fused TP8 owner transport requires float16 or bfloat16")
        if mode == "stage_tp4_owner" and (
            world_size != 4
            or dtype_name not in ("float16", "bfloat16")
            or reduction_dtype != dtype_name
        ):
            raise ValueError(
                "TP4 owner transport requires matching 16-bit reduction rounding"
            )
        self._world_size = int(world_size)
        self._rank = int(rank)
        self._mode = mode
        self._single_cta = bool(single_cta)
        self._register_normalize = bool(register_normalize)
        self._device_slot_selection = bool(device_slot_selection)
        self._slot_bias = int(slot_bias) & 1
        self._threads = int(threads)
        # C1 uses the ordinary staged protocol while C2-C8 use three scoped
        # phases. Keep their reusable barrier generations in separate rank
        # slots when one graph-owned channel alternates between those shapes.
        self._barrier_rank_offset = 8 if mode == "stage_tp8_owner" else 0

    @cute.jit
    def _load_operand(
        self,
        values: cute.Tensor,
        pointer: cute.Pointer,
        index: Int64,
        dtype: cutlass.Constexpr[str],
    ) -> None:
        address = Int64(pointer.toint())
        if cutlass.const_expr(dtype == self._dtype_name):
            self._load_accumulate(values, address + index * Int64(16), True)
        elif cutlass.const_expr(dtype == "float32"):
            for pack in cutlass.range_constexpr(self._pack_elems // 4):
                words = ld_global_v4_u32(
                    address
                    + (index * Int64(self._pack_elems) + Int64(pack * 4)) * Int64(4)
                )
                for lane in cutlass.range_constexpr(4):
                    values[pack * 4 + lane] = u32_as_f32(words[lane])
        else:
            # Four FP32 transport lanes occupy two words in a 16-bit operand.
            words = cute.recast_ptr(pointer, dtype=cutlass.Uint32)
            for pair in cutlass.range_constexpr(self._pack_elems // 2):
                packed = words[index * Int64(self._pack_elems // 2) + Int64(pair)]
                if cutlass.const_expr(dtype == "float16"):
                    low, high = unpack_f16x2(packed)
                else:
                    low, high = unpack_bf16x2(packed)
                values[pair * 2] = low
                values[pair * 2 + 1] = high

    @cute.jit
    def _store_operand(
        self,
        pointer: cute.Pointer,
        index: Int64,
        values: cute.Tensor,
        dtype: cutlass.Constexpr[str],
    ) -> None:
        address = Int64(pointer.toint())
        if cutlass.const_expr(dtype == self._dtype_name):
            self._store_accumulator(address + index * Int64(16), values)
        elif cutlass.const_expr(dtype == "float32"):
            for pack in cutlass.range_constexpr(self._pack_elems // 4):
                st_global_v4_f32(
                    address
                    + (index * Int64(self._pack_elems) + Int64(pack * 4)) * Int64(4),
                    values[pack * 4],
                    values[pack * 4 + 1],
                    values[pack * 4 + 2],
                    values[pack * 4 + 3],
                )
        else:
            for pair in cutlass.range_constexpr(self._pack_elems // 2):
                if cutlass.const_expr(dtype == "float16"):
                    packed = pack_f32x2_to_f16x2(values[pair * 2], values[pair * 2 + 1])
                else:
                    packed = pack_f32x2_to_bf16x2(
                        values[pair * 2], values[pair * 2 + 1]
                    )
                st_global_u32(
                    address
                    + (index * Int64(self._pack_elems // 2) + Int64(pair)) * Int64(4),
                    packed,
                )

    @cute.jit
    def _normalize(self, value: Float32, scale: Float32, inv_rms: Float32) -> Float32:
        if cutlass.const_expr(self._zero_centered):
            return (value * inv_rms) * (Float32(1.0) + scale)
        return value * (inv_rms * scale)

    @cute.jit
    def __call__(
        self,
        peer_ptrs: cute.Pointer,
        signal_ptrs: cute.Pointer,
        input_ptr: cute.Pointer,
        residual_ptr: cute.Pointer,
        weight_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        residual_output_ptr: cute.Pointer,
        hidden_packs: Int32,
        rows: Int32,
        ctas_per_row: Int32,
        shard_packs: Int64,
        payload_ready_region_packs: Int64,
        epsilon: Float32,
        grid_x: Int32,
        input_addend_ptr: cute.Pointer,
        group_weights_ptr: cute.Pointer,
        group_ids_ptr: cute.Pointer,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            peer_ptrs,
            signal_ptrs,
            input_ptr,
            residual_ptr,
            weight_ptr,
            output_ptr,
            residual_output_ptr,
            hidden_packs,
            rows,
            ctas_per_row,
            shard_packs,
            payload_ready_region_packs,
            epsilon,
            input_addend_ptr,
            group_weights_ptr,
            group_ids_ptr,
        ).launch(
            grid=(grid_x, 1, 1),
            block=[self._threads, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _pair_arrive_and_wait(
        self,
        signal_ptrs: cute.Pointer,
        peer_rank: Int32,
    ) -> None:
        bidx, _, _ = cute.arch.block_idx()
        barrier_peer = peer_rank + Int32(self._barrier_rank_offset)
        self_signal = Int64(signal_ptrs[self._rank])
        peer_signal = Int64(signal_ptrs[peer_rank])
        self_counter = self_signal + (
            Int64(bidx) * Int64(_MAX_RANKS) + Int64(barrier_peer)
        ) * Int64(4)
        peer_slot0 = (
            peer_signal
            + Int64(_SELF_COUNTER_BYTES)
            + (
                Int64(bidx) * Int64(_MAX_RANKS * _FLAG_STRIDE)
                + Int64((self._rank + self._barrier_rank_offset) * _FLAG_STRIDE)
            )
            * Int64(4)
        )
        wait_slot0 = (
            self_signal
            + Int64(_SELF_COUNTER_BYTES)
            + (
                Int64(bidx) * Int64(_MAX_RANKS * _FLAG_STRIDE)
                + Int64(barrier_peer) * Int64(_FLAG_STRIDE)
            )
            * Int64(4)
        )
        pcie_arrive_and_wait(
            self_counter,
            peer_slot0,
            wait_slot0,
            Int64(_PEER_SLOT_BYTES),
        )

    @cute.jit
    def _multi_gpu_barrier(self, signal_ptrs: cute.Pointer) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        if cutlass.const_expr(self._mode != "registered"):
            cute.arch.sync_threads()
        if tidx < Int32(self._world_size):
            self._pair_arrive_and_wait(signal_ptrs, Int32(tidx))
        cute.arch.sync_threads()

    @cute.jit
    def _tp8_island_barrier(self, signal_ptrs: cute.Pointer) -> None:
        """Publish and acquire payloads within one four-rank island."""

        tidx, _, _ = cute.arch.thread_idx()
        island_base = Int32(0 if self._rank < 4 else 4)
        cute.arch.sync_threads()
        if tidx < Int32(4):
            peer_rank = island_base + Int32(tidx)
            if peer_rank != Int32(self._rank):
                self._pair_arrive_and_wait(signal_ptrs, peer_rank)
        cute.arch.sync_threads()

    @cute.jit
    def _tp8_owner_pair_barrier(self, signal_ptrs: cute.Pointer) -> None:
        """Publish and acquire one FP32 partial between paired owners.

        This barrier must remain mutual so paired owners can skew by at most
        one invocation. Eager slots alternate between invocations, making
        that bounded skew use different storage. Both properties are safety
        requirements for local-partial publication and final consumption.
        """

        tidx, _, _ = cute.arch.thread_idx()
        cute.arch.sync_threads()
        if Int32(tidx) == Int32(0):
            self._pair_arrive_and_wait(signal_ptrs, Int32(self._rank ^ 4))
        cute.arch.sync_threads()

    @cute.jit
    def _pack_input_values(self, values: cute.Tensor):
        if cutlass.const_expr(self._dtype_name == "float32"):
            words = (
                f32_as_u32(values[0]),
                f32_as_u32(values[1]),
                f32_as_u32(values[2]),
                f32_as_u32(values[3]),
            )
        else:
            packed = cute.make_rmem_tensor((4,), Uint32)
            for word in cutlass.range_constexpr(4):
                if cutlass.const_expr(self._dtype_name == "float16"):
                    packed[word] = pack_f32x2_to_f16x2(
                        values[word * 2], values[word * 2 + 1]
                    )
                else:
                    packed[word] = pack_f32x2_to_bf16x2(
                        values[word * 2], values[word * 2 + 1]
                    )
            words = (packed[0], packed[1], packed[2], packed[3])
        return words

    @cute.jit
    def _input_words(
        self,
        input_base: Int64,
        input_addend_base: Int64,
        index: Int64,
        group_weights_base: Int64,
        group_ids_base: Int64,
        hidden_packs: Int32,
    ):
        if cutlass.const_expr(self._group_size > 0):
            row, column = index // Int64(hidden_packs), index % Int64(hidden_packs)
            values = cute.make_rmem_tensor((self._pack_elems,), Float32)
            for lane in cutlass.range_constexpr(self._pack_elems):
                values[lane] = Float32(0.0)
            for group in cutlass.range_constexpr(self._group_size):
                route = row * Int64(self._group_size) + Int64(group)
                if cutlass.const_expr(self._group_ids_dtype == "int64"):
                    group_id = Int64(ld_global_u64(group_ids_base + route * Int64(8)))
                else:
                    group_id = Int64(
                        Int32(ld_global_u32(group_ids_base + route * Int64(4)))
                    )
                term = cute.make_rmem_tensor((self._pack_elems,), Float32)
                for lane in cutlass.range_constexpr(self._pack_elems):
                    term[lane] = Float32(0.0)
                if group_id >= Int64(0) and group_id < Int64(self._group_id_limit):
                    words = ld_global_v4_u32(
                        input_base + (route * Int64(hidden_packs) + column) * Int64(16)
                    )
                    self._accumulate_words(
                        term, words[0], words[1], words[2], words[3], True
                    )
                weight = ld_global_f32(group_weights_base + route * Int64(4))
                for lane in cutlass.range_constexpr(self._pack_elems):
                    values[lane] = add_rn_f32(
                        values[lane], mul_rn_f32(term[lane], weight)
                    )
            words = self._pack_input_values(values)
        else:
            words = ld_global_v4_u32(input_base + index * Int64(16))
        if cutlass.const_expr(self._input_addend):
            extra = ld_global_v4_u32(input_addend_base + index * Int64(16))
            values = cute.make_rmem_tensor((self._pack_elems,), Float32)
            self._accumulate_words(values, words[0], words[1], words[2], words[3], True)
            self._accumulate_words(
                values, extra[0], extra[1], extra[2], extra[3], False
            )
            words = self._pack_input_values(values)
        return words

    @cute.jit
    def _stage_pack(
        self,
        peer_ptrs: cute.Pointer,
        input_base: Int64,
        index: Int64,
        total_packs: Int64,
        shard_packs: Int64,
        payload_ready_region_packs: Int64,
        input_addend_base: Int64,
        group_weights_base: Int64,
        group_ids_base: Int64,
        hidden_packs: Int32,
    ) -> None:
        if cutlass.const_expr(self._mode == "stage_bf16_sentinel"):
            words = self._input_words(
                input_base,
                input_addend_base,
                index,
                group_weights_base,
                group_ids_base,
                hidden_packs,
            )
            for peer in cutlass.range_constexpr(self._world_size):
                address = Int64(peer_ptrs[peer]) + (
                    payload_ready_region_packs + Int64(self._rank) * shard_packs + index
                ) * Int64(16)
                self._publish_bf16_words(address, words)
        elif cutlass.const_expr(self._mode == "stage_pull"):
            words = self._input_words(
                input_base,
                input_addend_base,
                index,
                group_weights_base,
                group_ids_base,
                hidden_packs,
            )
            st_global_v4_u32(
                Int64(peer_ptrs[self._rank]) + index * Int64(16),
                words[0],
                words[1],
                words[2],
                words[3],
            )
        elif cutlass.const_expr(self._mode == "stage_tp4_owner"):
            owner_rank = (index // Int64(32)) % Int64(4)
            destination = Int64(peer_ptrs[owner_rank]) + (
                Int64(self._rank) * shard_packs + index
            ) * Int64(16)
            words = self._input_words(
                input_base,
                input_addend_base,
                index,
                group_weights_base,
                group_ids_base,
                hidden_packs,
            )
            st_global_v4_u32(destination, words[0], words[1], words[2], words[3])
        elif cutlass.const_expr(
            self._mode == "stage_push" or self._mode == "stage_remote_push"
        ):
            words = self._input_words(
                input_base,
                input_addend_base,
                index,
                group_weights_base,
                group_ids_base,
                hidden_packs,
            )
            for peer_index in cutlass.range_constexpr(1, self._world_size):
                destination_rank = (self._rank + peer_index) % self._world_size
                destination = Int64(peer_ptrs[destination_rank]) + (
                    Int64(self._rank) * shard_packs + index
                ) * Int64(16)
                st_global_v4_u32(destination, words[0], words[1], words[2], words[3])
        elif cutlass.const_expr(self._mode == "stage_tp8_owner"):
            part = total_packs // Int64(4)
            chunk = index // part
            if chunk > Int64(3):
                chunk = Int64(3)
            island_base = Int64(0 if self._rank < 4 else 4)
            owner_rank = island_base + chunk
            destination = Int64(peer_ptrs[owner_rank]) + (
                Int64(self._rank) * shard_packs + index
            ) * Int64(16)
            words = self._input_words(
                input_base,
                input_addend_base,
                index,
                group_weights_base,
                group_ids_base,
                hidden_packs,
            )
            st_global_v4_u32(destination, words[0], words[1], words[2], words[3])

    @cute.jit
    def _tp4_publish_rounded(
        self,
        peer_ptrs: cute.Pointer,
        index: Int64,
        shard_packs: Int64,
    ) -> None:
        if (index // Int64(32)) % Int64(4) == Int64(self._rank):
            inputs = cute.make_rmem_tensor((4, self._pack_elems), Float32)
            term = cute.make_rmem_tensor((self._pack_elems,), Float32)
            owner_stage = Int64(peer_ptrs[self._rank])
            # Load every source before shard 1 becomes the recipient's output.
            for source in cutlass.range_constexpr(4):
                self._load_accumulate(
                    term,
                    owner_stage + (Int64(source) * shard_packs + index) * Int64(16),
                    True,
                )
                for lane in cutlass.range_constexpr(self._pack_elems):
                    inputs[source, lane] = term[lane]
            for recipient in cutlass.range_constexpr(4):
                for lane in cutlass.range_constexpr(self._pack_elems):
                    term[lane] = inputs[recipient, lane]
                for peer_index in cutlass.range_constexpr(1, 4):
                    source = (recipient + peer_index) % 4
                    for lane in cutlass.range_constexpr(self._pack_elems):
                        term[lane] = term[lane] + inputs[source, lane]
                self._store_accumulator(
                    Int64(peer_ptrs[recipient]) + (shard_packs + index) * Int64(16),
                    term,
                )

    @cute.jit
    def _tp8_publish_local_partial(
        self,
        peer_ptrs: cute.Pointer,
        index: Int64,
        total_packs: Int64,
        shard_packs: Int64,
    ) -> None:
        part = total_packs // Int64(4)
        chunk = index // part
        if chunk > Int64(3):
            chunk = Int64(3)
        island_base = 0 if self._rank < 4 else 4
        owner_rank = Int32(island_base) + Int32(chunk)
        if Int32(self._rank) == owner_rank:
            local_stage = Int64(peer_ptrs[self._rank])
            local_sum = cute.make_rmem_tensor((self._pack_elems,), cutlass.Float32)
            for peer_local in cutlass.range_constexpr(4):
                source_rank = island_base + peer_local
                self._load_accumulate(
                    local_sum,
                    local_stage
                    + (Int64(source_rank) * shard_packs + index) * Int64(16),
                    peer_local == 0,
                )

            low = (
                f32_as_u32(local_sum[0]),
                f32_as_u32(local_sum[1]),
                f32_as_u32(local_sum[2]),
                f32_as_u32(local_sum[3]),
            )
            high = (
                f32_as_u32(local_sum[4]),
                f32_as_u32(local_sum[5]),
                f32_as_u32(local_sum[6]),
                f32_as_u32(local_sum[7]),
            )
            cross_owner = self._rank ^ 4
            for destination_rank in (self._rank, cross_owner):
                destination_stage = Int64(peer_ptrs[destination_rank])
                st_global_v4_u32(
                    destination_stage
                    + (Int64(self._rank) * shard_packs + index) * Int64(16),
                    low[0],
                    low[1],
                    low[2],
                    low[3],
                )
                st_global_v4_u32(
                    destination_stage
                    + (Int64(self._rank ^ 1) * shard_packs + index) * Int64(16),
                    high[0],
                    high[1],
                    high[2],
                    high[3],
                )

    @cute.jit
    def _tp8_publish_final(
        self,
        peer_ptrs: cute.Pointer,
        index: Int64,
        total_packs: Int64,
        shard_packs: Int64,
    ) -> None:
        part = total_packs // Int64(4)
        chunk = index // part
        if chunk > Int64(3):
            chunk = Int64(3)
        island_base = 0 if self._rank < 4 else 4
        owner_rank = Int32(island_base) + Int32(chunk)
        if Int32(self._rank) == owner_rank:
            local_stage = Int64(peer_ptrs[self._rank])
            cross_owner = self._rank ^ 4
            local_low = ld_global_v4_u32(
                local_stage + (Int64(self._rank) * shard_packs + index) * Int64(16)
            )
            local_high = ld_global_v4_u32(
                local_stage + (Int64(self._rank ^ 1) * shard_packs + index) * Int64(16)
            )
            cross_low = ld_global_v4_u32(
                local_stage + (Int64(cross_owner) * shard_packs + index) * Int64(16)
            )
            cross_high = ld_global_v4_u32(
                local_stage + (Int64(cross_owner ^ 1) * shard_packs + index) * Int64(16)
            )
            final_low = cute.make_rmem_tensor((4,), cutlass.Uint32)
            final_high = cute.make_rmem_tensor((4,), cutlass.Uint32)
            for lane in cutlass.range_constexpr(4):
                final_low[lane] = f32_as_u32(
                    u32_as_f32(local_low[lane]) + u32_as_f32(cross_low[lane])
                )
                final_high[lane] = f32_as_u32(
                    u32_as_f32(local_high[lane]) + u32_as_f32(cross_high[lane])
                )

            for peer_local in cutlass.range_constexpr(4):
                destination_rank = island_base + peer_local
                destination_stage = Int64(peer_ptrs[destination_rank])
                st_global_v4_u32(
                    destination_stage
                    + (Int64(self._rank) * shard_packs + index) * Int64(16),
                    final_low[0],
                    final_low[1],
                    final_low[2],
                    final_low[3],
                )
                st_global_v4_u32(
                    destination_stage
                    + (Int64(self._rank ^ 1) * shard_packs + index) * Int64(16),
                    final_high[0],
                    final_high[1],
                    final_high[2],
                    final_high[3],
                )

    @cute.jit
    def _reduce_pack(
        self,
        peer_ptrs: cute.Pointer,
        input_base: Int64,
        residual_ptr: cute.Pointer,
        index: Int64,
        total_packs: Int64,
        shard_packs: Int64,
        payload_ready_region_packs: Int64,
        accumulator: cute.Tensor,
        input_addend_base: Int64,
        group_weights_base: Int64,
        group_ids_base: Int64,
        hidden_packs: Int32,
    ) -> None:
        if cutlass.const_expr(self._mode == "stage_bf16_sentinel"):
            local_base = Int64(
                peer_ptrs[self._rank]
            ) + payload_ready_region_packs * Int64(16)
            self._receive_bf16_sum(local_base, shard_packs, index, accumulator)
        elif cutlass.const_expr(self._mode == "stage_tp8_owner"):
            part = total_packs // Int64(4)
            chunk = index // part
            if chunk > Int64(3):
                chunk = Int64(3)
            island_base = Int64(0 if self._rank < 4 else 4)
            owner_rank = island_base + chunk
            local_stage = Int64(peer_ptrs[self._rank])
            low = ld_global_v4_u32(
                local_stage + (owner_rank * shard_packs + index) * Int64(16)
            )
            high = ld_global_v4_u32(
                local_stage
                + ((owner_rank ^ Int64(1)) * shard_packs + index) * Int64(16)
            )
            for lane in cutlass.range_constexpr(4):
                accumulator[lane] = u32_as_f32(low[lane])
                accumulator[lane + 4] = u32_as_f32(high[lane])
        elif cutlass.const_expr(self._mode == "stage_tp4_owner"):
            self._load_accumulate(
                accumulator,
                Int64(peer_ptrs[self._rank]) + (shard_packs + index) * Int64(16),
                True,
            )
        elif cutlass.const_expr(self._mode == "stage_remote_push"):
            words = self._input_words(
                input_base,
                input_addend_base,
                index,
                group_weights_base,
                group_ids_base,
                hidden_packs,
            )
            self._accumulate_words(
                accumulator, words[0], words[1], words[2], words[3], True
            )
            local_stage = Int64(peer_ptrs[self._rank])
            for peer_index in cutlass.range_constexpr(1, self._world_size):
                source_rank = (self._rank + peer_index) % self._world_size
                self._load_accumulate(
                    accumulator,
                    local_stage
                    + (Int64(source_rank) * shard_packs + index) * Int64(16),
                    False,
                )
        elif cutlass.const_expr(self._mode == "stage_push"):
            words = self._input_words(
                input_base,
                input_addend_base,
                index,
                group_weights_base,
                group_ids_base,
                hidden_packs,
            )
            self._accumulate_words(
                accumulator, words[0], words[1], words[2], words[3], True
            )
            local_stage = Int64(peer_ptrs[self._rank])
            initialized = True
            for source_rank in cutlass.range_constexpr(self._world_size):
                if cutlass.const_expr(source_rank != self._rank):
                    self._load_accumulate(
                        accumulator,
                        local_stage
                        + (Int64(source_rank) * shard_packs + index) * Int64(16),
                        not initialized,
                    )
                    initialized = True
        else:
            for peer_index in cutlass.range_constexpr(self._world_size):
                peer_rank = (self._rank + peer_index) % self._world_size
                self._load_accumulate(
                    accumulator,
                    Int64(peer_ptrs[peer_rank]) + index * Int64(16),
                    peer_index == 0,
                )
        for lane in cutlass.range_constexpr(self._pack_elems):
            if cutlass.const_expr(self._reduction_dtype == "bfloat16"):
                accumulator[lane] = accumulator[lane].to(cutlass.BFloat16).to(Float32)
            elif cutlass.const_expr(self._reduction_dtype == "float16"):
                accumulator[lane] = accumulator[lane].to(cutlass.Float16).to(Float32)
        residual = cute.make_rmem_tensor((self._pack_elems,), Float32)
        self._load_operand(residual, residual_ptr, index, self._residual_dtype)
        for lane in cutlass.range_constexpr(self._pack_elems):
            accumulator[lane] = accumulator[lane] + residual[lane]
            # The norm consumes the residual value retained for the next layer.
            if cutlass.const_expr(self._residual_dtype == "bfloat16"):
                accumulator[lane] = accumulator[lane].to(cutlass.BFloat16).to(Float32)
            elif cutlass.const_expr(self._residual_dtype == "float16"):
                accumulator[lane] = accumulator[lane].to(cutlass.Float16).to(Float32)

    @cute.jit
    def _block_reduce(
        self,
        value: Float32,
        warp_sums: cute.Tensor,
    ) -> Float32:
        tidx, _, _ = cute.arch.thread_idx()
        lane = Int32(tidx) % Int32(32)
        warp = Int32(tidx) // Int32(32)
        value = self._warp_reduce_down(value)
        if lane == Int32(0):
            warp_sums[warp] = value
        cute.arch.sync_threads()
        block_value = Float32(0.0)
        if Int32(tidx) < Int32(self._threads // 32):
            block_value = warp_sums[lane]
        if warp == Int32(0):
            block_value = self._warp_reduce_down(block_value)
        return block_value

    @cute.kernel
    def kernel(
        self,
        peer_ptrs: cute.Pointer,
        signal_ptrs: cute.Pointer,
        input_ptr: cute.Pointer,
        residual_ptr: cute.Pointer,
        weight_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        residual_output_ptr: cute.Pointer,
        hidden_packs: Int32,
        rows: Int32,
        ctas_per_row: Int32,
        shard_packs: Int64,
        payload_ready_region_packs: Int64,
        epsilon: Float32,
        input_addend_ptr: cute.Pointer,
        group_weights_ptr: cute.Pointer,
        group_ids_ptr: cute.Pointer,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        if cutlass.const_expr(self._single_cta):
            row = Int32(bidx)
            row_cta = Int32(0)
            col_stride = Int32(self._threads)
        else:
            row = Int32(bidx) // ctas_per_row
            row_cta = Int32(bidx) - row * ctas_per_row
            col_stride = ctas_per_row * Int32(self._threads)
        col0 = row_cta * Int32(self._threads) + Int32(tidx)
        row_offset = Int64(row) * Int64(hidden_packs)
        total_packs = Int64(rows) * Int64(hidden_packs)

        input_base = Int64(input_ptr.toint())
        input_addend_base = Int64(input_addend_ptr.toint())
        group_weights_base = Int64(group_weights_ptr.toint())
        group_ids_base = Int64(group_ids_ptr.toint())
        self_signal = Int64(signal_ptrs[self._rank])
        if cutlass.const_expr(self._device_slot_selection):
            if cutlass.const_expr(self._mode == "stage_bf16_sentinel"):
                generation = ld_relaxed_gpu_u32(
                    self_signal + Int64(_PLAIN_GRAPH_EPOCH_OFFSET)
                )
            else:
                generation = ld_relaxed_gpu_u32(
                    self_signal + Int64(_GRAPH_EPOCH_OFFSET)
                )
            slot = (generation + Uint32(self._slot_bias)) % Uint32(2)
            peer_ptrs = peer_ptrs + Int64(slot) * Int64(_MAX_RANKS)
            if cutlass.const_expr(self._mode == "stage_bf16_sentinel"):
                cute.arch.sync_threads()
                if Int32(tidx) == Int32(0):
                    plain_graph_epoch_arrive(
                        self_signal + Int64(_PLAIN_GRAPH_EPOCH_OFFSET),
                        self_signal + Int64(_PLAIN_GRAPH_ARRIVED_OFFSET),
                        Uint32(gdim),
                    )

        smem = cutlass.utils.SmemAllocator()
        warp_sums = smem.allocate_tensor(
            element_type=cutlass.Float32,
            layout=cute.make_layout((32,)),
            byte_alignment=16,
        )
        inv_rms_smem = smem.allocate_tensor(
            element_type=cutlass.Float32,
            layout=cute.make_layout((1,)),
            byte_alignment=4,
        )

        row_generation = Uint32(0)
        if cutlass.const_expr(not self._single_cta):
            if Int32(tidx) == Int32(0):
                row_generation = ld_relaxed_gpu_u32(
                    self_signal + Int64(_RMS_GEN_OFFSET) + Int64(row) * Int64(4)
                )

        if cutlass.const_expr(self._single_cta and self._mode != "registered"):
            # Matching CTAs on every rank publish all of their rows before the peer barrier.
            stage_row = row
            while stage_row < rows:
                col = col0
                while col < hidden_packs:
                    self._stage_pack(
                        peer_ptrs,
                        input_base,
                        Int64(stage_row) * Int64(hidden_packs) + Int64(col),
                        total_packs,
                        shard_packs,
                        payload_ready_region_packs,
                        input_addend_base,
                        group_weights_base,
                        group_ids_base,
                        hidden_packs,
                    )
                    col += col_stride
                stage_row += Int32(gdim)
        elif cutlass.const_expr(not self._single_cta):
            if cutlass.const_expr(self._register_normalize):
                for pack_number in cutlass.range_constexpr(_REG_PACKS):
                    col = col0 + Int32(pack_number) * col_stride
                    if col < hidden_packs:
                        self._stage_pack(
                            peer_ptrs,
                            input_base,
                            row_offset + Int64(col),
                            total_packs,
                            shard_packs,
                            payload_ready_region_packs,
                            input_addend_base,
                            group_weights_base,
                            group_ids_base,
                            hidden_packs,
                        )
            elif cutlass.const_expr(self._mode != "registered"):
                col = col0
                while col < hidden_packs:
                    self._stage_pack(
                        peer_ptrs,
                        input_base,
                        row_offset + Int64(col),
                        total_packs,
                        shard_packs,
                        payload_ready_region_packs,
                        input_addend_base,
                        group_weights_base,
                        group_ids_base,
                        hidden_packs,
                    )
                    col += col_stride

        if cutlass.const_expr(self._mode == "stage_tp8_owner"):
            self._tp8_island_barrier(signal_ptrs)
            col = col0
            while col < hidden_packs:
                self._tp8_publish_local_partial(
                    peer_ptrs,
                    row_offset + Int64(col),
                    total_packs,
                    shard_packs,
                )
                col += col_stride
            self._tp8_owner_pair_barrier(signal_ptrs)

            col = col0
            while col < hidden_packs:
                self._tp8_publish_final(
                    peer_ptrs,
                    row_offset + Int64(col),
                    total_packs,
                    shard_packs,
                )
                col += col_stride
            self._tp8_island_barrier(signal_ptrs)
        elif cutlass.const_expr(self._mode != "stage_bf16_sentinel"):
            self._multi_gpu_barrier(signal_ptrs)

        if cutlass.const_expr(self._mode == "stage_tp4_owner"):
            publish_row = row
            publish_col = Int32(col0)
            while publish_row < rows:
                publish_col = Int32(col0)
                while publish_col < hidden_packs:
                    self._tp4_publish_rounded(
                        peer_ptrs,
                        Int64(publish_row) * Int64(hidden_packs) + Int64(publish_col),
                        shard_packs,
                    )
                    publish_col += col_stride
                if cutlass.const_expr(self._single_cta):
                    publish_row += Int32(gdim)
                else:
                    publish_row += rows
            self._multi_gpu_barrier(signal_ptrs)

        if cutlass.const_expr(not self._apply_norm):
            add_col = Int32(col0)
            while row < rows:
                add_col = Int32(col0)
                while add_col < hidden_packs:
                    index = Int64(row) * Int64(hidden_packs) + Int64(add_col)
                    accumulator = cute.make_rmem_tensor(
                        (self._pack_elems,), cutlass.Float32
                    )
                    self._reduce_pack(
                        peer_ptrs,
                        input_base,
                        residual_ptr,
                        index,
                        total_packs,
                        shard_packs,
                        payload_ready_region_packs,
                        accumulator,
                        input_addend_base,
                        group_weights_base,
                        group_ids_base,
                        hidden_packs,
                    )
                    self._store_operand(
                        residual_output_ptr, index, accumulator, self._residual_dtype
                    )
                    add_col += col_stride
                if cutlass.const_expr(self._single_cta):
                    row += Int32(gdim)
                else:
                    row += rows
        else:
            col = Int32(col0)
            while row < rows:
                row_offset = Int64(row) * Int64(hidden_packs)
                square_sum = Float32(0.0)
                values = cute.make_rmem_tensor(
                    (_REG_PACKS, self._pack_elems), cutlass.Float32
                )
                if cutlass.const_expr(self._register_normalize):
                    for pack_number in cutlass.range_constexpr(_REG_PACKS):
                        col = col0 + Int32(pack_number) * col_stride
                        if col < hidden_packs:
                            index = row_offset + Int64(col)
                            accumulator = cute.make_rmem_tensor(
                                (self._pack_elems,), cutlass.Float32
                            )
                            self._reduce_pack(
                                peer_ptrs,
                                input_base,
                                residual_ptr,
                                index,
                                total_packs,
                                shard_packs,
                                payload_ready_region_packs,
                                accumulator,
                                input_addend_base,
                                group_weights_base,
                                group_ids_base,
                                hidden_packs,
                            )
                            self._store_operand(
                                residual_output_ptr,
                                index,
                                accumulator,
                                self._residual_dtype,
                            )
                            for lane in cutlass.range_constexpr(self._pack_elems):
                                value = accumulator[lane]
                                square_sum = square_sum + value * value
                                values[pack_number, lane] = value
                else:
                    col = col0
                    while col < hidden_packs:
                        index = row_offset + Int64(col)
                        accumulator = cute.make_rmem_tensor(
                            (self._pack_elems,), cutlass.Float32
                        )
                        self._reduce_pack(
                            peer_ptrs,
                            input_base,
                            residual_ptr,
                            index,
                            total_packs,
                            shard_packs,
                            payload_ready_region_packs,
                            accumulator,
                            input_addend_base,
                            group_weights_base,
                            group_ids_base,
                            hidden_packs,
                        )
                        self._store_operand(
                            residual_output_ptr,
                            index,
                            accumulator,
                            self._residual_dtype,
                        )
                        for lane in cutlass.range_constexpr(self._pack_elems):
                            value = accumulator[lane]
                            square_sum = square_sum + value * value
                        col += col_stride

                square_sum = self._block_reduce(square_sum, warp_sums)
                hidden_size_f = Float32(hidden_packs * Int32(self._pack_elems))
                if cutlass.const_expr(self._single_cta):
                    if Int32(tidx) == Int32(0):
                        inv_rms_smem[0] = rsqrt_approx_f32(
                            square_sum / hidden_size_f + epsilon
                        )
                else:
                    if Int32(tidx) == Int32(0):
                        st_global_f32(
                            self_signal
                            + Int64(_RMS_PARTIAL_OFFSET)
                            + Int64(bidx) * Int64(4),
                            square_sum,
                        )
                        threadfence_gpu()
                        arrive_address = (
                            self_signal
                            + Int64(_RMS_ARRIVE_OFFSET)
                            + Int64(row) * Int64(4)
                        )
                        prior = atomic_add_global_u32(arrive_address, Uint32(1))
                        if prior == Uint32(ctas_per_row - Int32(1)):
                            st_global_u32(arrive_address, Uint32(0))
                            threadfence_gpu()
                            atomic_add_global_u32(
                                self_signal
                                + Int64(_RMS_GEN_OFFSET)
                                + Int64(row) * Int64(4),
                                Uint32(1),
                            )
                        else:
                            spin_until_changed_acquire_gpu(
                                self_signal
                                + Int64(_RMS_GEN_OFFSET)
                                + Int64(row) * Int64(4),
                                row_generation,
                            )
                    cute.arch.sync_threads()
                    if Int32(tidx) < Int32(32):
                        partial = Float32(0.0)
                        partial_index = Int32(tidx)
                        while partial_index < ctas_per_row:
                            partial = partial + ld_global_f32(
                                self_signal
                                + Int64(_RMS_PARTIAL_OFFSET)
                                + (
                                    Int64(row) * Int64(ctas_per_row)
                                    + Int64(partial_index)
                                )
                                * Int64(4)
                            )
                            partial_index += Int32(32)
                        partial = self._warp_reduce_down(partial)
                        if Int32(tidx) == Int32(0):
                            inv_rms_smem[0] = rsqrt_approx_f32(
                                partial / hidden_size_f + epsilon
                            )
                cute.arch.sync_threads()
                inv_rms = inv_rms_smem[0]

                if cutlass.const_expr(self._register_normalize):
                    for pack_number in cutlass.range_constexpr(_REG_PACKS):
                        col = col0 + Int32(pack_number) * col_stride
                        if col < hidden_packs:
                            scale = cute.make_rmem_tensor(
                                (self._pack_elems,), cutlass.Float32
                            )
                            self._load_operand(
                                scale, weight_ptr, Int64(col), self._weight_dtype
                            )
                            normalized = cute.make_rmem_tensor(
                                (self._pack_elems,), cutlass.Float32
                            )
                            for lane in cutlass.range_constexpr(self._pack_elems):
                                normalized[lane] = self._normalize(
                                    values[pack_number, lane], scale[lane], inv_rms
                                )
                            self._store_operand(
                                output_ptr,
                                row_offset + Int64(col),
                                normalized,
                                self._output_dtype,
                            )
                else:
                    col = col0
                    while col < hidden_packs:
                        index = row_offset + Int64(col)
                        value = cute.make_rmem_tensor(
                            (self._pack_elems,), cutlass.Float32
                        )
                        scale = cute.make_rmem_tensor(
                            (self._pack_elems,), cutlass.Float32
                        )
                        self._load_operand(
                            value, residual_output_ptr, index, self._residual_dtype
                        )
                        self._load_operand(
                            scale, weight_ptr, Int64(col), self._weight_dtype
                        )
                        for lane in cutlass.range_constexpr(self._pack_elems):
                            value[lane] = self._normalize(
                                value[lane], scale[lane], inv_rms
                            )
                        self._store_operand(
                            output_ptr, index, value, self._output_dtype
                        )
                        col += col_stride

                if cutlass.const_expr(self._single_cta):
                    row += Int32(gdim)
                else:
                    row += rows

        if cutlass.const_expr(
            self._device_slot_selection and self._mode != "stage_bf16_sentinel"
        ):
            if Int32(tidx) == Int32(0):
                graph_epoch_arrive(
                    self_signal + Int64(_GRAPH_EPOCH_OFFSET),
                    self_signal + Int64(_GRAPH_ARRIVED_OFFSET),
                    Uint32(gdim),
                )


# Release the dependent launch once this rank's input is published and every
# peer has arrived. The dependent kernel (the mHC partial) waits in-kernel for
# this grid to complete before reading its output, so the release only hides
# the dependent's launch latency and can never expose a partial result.
_ONESHOT_PDL = os.getenv("B12X_PCIE_ONESHOT_PDL", "0") != "0"


def _dummy(dtype, alignment: int):
    return make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=alignment)


def _oneshot_process_key(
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


def is_oneshot_launcher_prepared(
    dtype_name: str,
    world_size: int,
    rank: int,
    stage_input: bool,
    device_slot_selection: bool,
    slot_bias: int,
    transport: str,
    threads: int,
    device_index: int,
) -> bool:
    """Return whether this exact process-local launcher is already loaded."""

    return (
        _oneshot_process_key(
            dtype_name,
            world_size,
            rank,
            stage_input,
            device_slot_selection,
            slot_bias,
            transport,
            threads,
            device_index,
        )
        in _PREPARED_ONESHOT_LAUNCHERS
    )


@program_cache
def get_oneshot_launcher(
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
    process_key = _oneshot_process_key(
        dtype_name,
        world_size,
        rank,
        stage_input,
        device_slot_selection,
        slot_bias,
        transport,
        threads,
        device_index,
    )
    del device_index  # Retained in the launcher and preparation keys.
    slot_bias = int(slot_bias) & 1 if device_slot_selection else 0
    launch = _OneshotLaunch(
        dtype_name,
        world_size,
        rank,
        stage_input,
        device_slot_selection,
        slot_bias,
        transport,
        threads,
    )
    cache_key = (
        dtype_name,
        int(world_size),
        int(rank),
        bool(stage_input),
        bool(device_slot_selection),
        slot_bias,
        str(transport),
        int(threads),
        ("pdl", bool(launch._pdl)),
    )
    raise_if_kernel_resolution_frozen(
        "cute.compile", target=launch, cache_key=cache_key
    )
    raw = b12x_compile(
        launch,
        _dummy(cutlass.Uint64, 8),
        _dummy(cutlass.Uint64, 8),
        _dummy(cutlass.Uint32, 16),
        _dummy(cutlass.Uint32, 16),
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key("comm.pcie.oneshot", 6, cache_key),
    )

    def run(
        peer_table_address: int,
        signal_table_address: int,
        input_address: int,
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
        if transport in ("remote_push_ll", "remote_push_simple"):
            if size_packs > 0x7FFFFFFF:
                raise ValueError(
                    "tagged peer push payload exceeds the Int32 pack-count ABI"
                )
            if not 0 < size_packs <= plain_capacity_packs or plain_region_packs <= 0:
                raise ValueError(
                    "tagged peer push requires allocated incoming capacity covering the payload"
                )
            if transport == "remote_push_simple" and plain_capacity_packs < _MAX_BLOCKS:
                raise ValueError(
                    "Simple incoming capacity must leave space for CTA flags"
                )
        raw(
            make_ptr(
                cutlass.Uint64,
                peer_table_address,
                cute.AddressSpace.gmem,
                assumed_align=8,
            ),
            make_ptr(
                cutlass.Uint64,
                signal_table_address,
                cute.AddressSpace.gmem,
                assumed_align=8,
            ),
            make_ptr(
                cutlass.Uint32,
                input_address,
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.Uint32,
                output_address,
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            int(size_packs),
            int(plain_region_packs),
            int(plain_capacity_packs),
            int(plain_local_slot0),
            int(plain_peer_slot0),
            int(plain_local_slot1),
            int(plain_peer_slot1),
            int(grid_x),
            current_cuda_stream(),
        )

    _PREPARED_ONESHOT_LAUNCHERS.add(process_key)
    return attach_programs(run, raw)


def _fused_oneshot_process_key(
    dtype_name: str,
    world_size: int,
    rank: int,
    mode: str,
    single_cta: bool,
    register_normalize: bool,
    device_slot_selection: bool,
    slot_bias: int,
    threads: int,
    device_index: int,
    residual_dtype: str | None = None,
    weight_dtype: str | None = None,
    output_dtype: str | None = None,
    zero_centered: bool = False,
    reduction_dtype: str | None = None,
    input_addend: bool = False,
    group_size: int = 0,
    group_id_limit: int = 0,
    group_ids_dtype: str = "int32",
    normalize: bool = True,
) -> tuple[object, ...]:
    return (
        str(dtype_name),
        int(world_size),
        int(rank),
        str(mode),
        bool(single_cta),
        bool(register_normalize),
        bool(device_slot_selection),
        int(slot_bias) & 1 if device_slot_selection else 0,
        int(threads),
        int(device_index),
        residual_dtype or dtype_name,
        weight_dtype or dtype_name,
        output_dtype or dtype_name,
        bool(zero_centered),
        reduction_dtype,
        bool(input_addend),
        int(group_size),
        int(group_id_limit),
        group_ids_dtype,
        bool(normalize),
    )


def is_fused_oneshot_launcher_prepared(
    dtype_name: str,
    world_size: int,
    rank: int,
    mode: str,
    single_cta: bool,
    register_normalize: bool,
    device_slot_selection: bool,
    slot_bias: int,
    threads: int,
    device_index: int,
    residual_dtype: str | None = None,
    weight_dtype: str | None = None,
    output_dtype: str | None = None,
    zero_centered: bool = False,
    reduction_dtype: str | None = None,
    input_addend: bool = False,
    group_size: int = 0,
    group_id_limit: int = 0,
    group_ids_dtype: str = "int32",
    normalize: bool = True,
) -> bool:
    """Return whether this exact fused graph launcher is already loaded."""

    return (
        _fused_oneshot_process_key(
            dtype_name,
            world_size,
            rank,
            mode,
            single_cta,
            register_normalize,
            device_slot_selection,
            slot_bias,
            threads,
            device_index,
            residual_dtype,
            weight_dtype,
            output_dtype,
            zero_centered,
            reduction_dtype,
            input_addend,
            group_size,
            group_id_limit,
            group_ids_dtype,
            bool(normalize),
        )
        in _PREPARED_FUSED_ONESHOT_LAUNCHERS
    )


@program_cache
def get_fused_oneshot_launcher(
    dtype_name: str,
    world_size: int,
    rank: int,
    mode: str,
    single_cta: bool,
    register_normalize: bool,
    device_slot_selection: bool,
    slot_bias: int,
    threads: int,
    device_index: int,
    residual_dtype: str | None = None,
    weight_dtype: str | None = None,
    output_dtype: str | None = None,
    zero_centered: bool = False,
    reduction_dtype: str | None = None,
    input_addend: bool = False,
    group_size: int = 0,
    group_id_limit: int = 0,
    group_ids_dtype: str = "int32",
    normalize: bool = True,
) -> Callable[..., None]:
    process_key = _fused_oneshot_process_key(
        dtype_name,
        world_size,
        rank,
        mode,
        single_cta,
        register_normalize,
        device_slot_selection,
        slot_bias,
        threads,
        device_index,
        residual_dtype,
        weight_dtype,
        output_dtype,
        zero_centered,
        reduction_dtype,
        bool(input_addend),
        int(group_size),
        int(group_id_limit),
        group_ids_dtype,
        bool(normalize),
    )
    del device_index
    slot_bias = int(slot_bias) & 1 if device_slot_selection else 0
    launch = _FusedOneshotLaunch(
        dtype_name,
        world_size,
        rank,
        mode,
        single_cta,
        register_normalize,
        device_slot_selection,
        slot_bias,
        threads,
        residual_dtype,
        weight_dtype,
        output_dtype,
        zero_centered,
        reduction_dtype,
        bool(input_addend),
        int(group_size),
        int(group_id_limit),
        group_ids_dtype,
        bool(normalize),
    )
    cache_key = (
        dtype_name,
        int(world_size),
        int(rank),
        mode,
        bool(single_cta),
        bool(register_normalize),
        bool(device_slot_selection),
        slot_bias,
        int(threads),
        residual_dtype or dtype_name,
        weight_dtype or dtype_name,
        output_dtype or dtype_name,
        bool(zero_centered),
        reduction_dtype,
        bool(input_addend),
        int(group_size),
        int(group_id_limit),
        group_ids_dtype,
        bool(normalize),
    )
    raise_if_kernel_resolution_frozen(
        "cute.compile", target=launch, cache_key=cache_key
    )
    raw = b12x_compile(
        launch,
        _dummy(cutlass.Uint64, 8),
        _dummy(cutlass.Uint64, 8),
        _dummy(cutlass.Uint32, 16),
        _dummy(cutlass.Uint32, 16),
        _dummy(cutlass.Uint32, 16),
        _dummy(cutlass.Uint32, 16),
        _dummy(cutlass.Uint32, 16),
        1,
        1,
        1,
        1,
        0,
        0.0,
        1,
        _dummy(cutlass.Uint32, 16),
        _dummy(cutlass.Uint32, 4),
        _dummy(cutlass.Uint32, 4),
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "comm.pcie.oneshot_fused_rmsnorm", 10, cache_key
        ),
    )

    def run(
        peer_table_address: int,
        signal_table_address: int,
        input_address: int,
        residual_address: int,
        weight_address: int,
        output_address: int,
        residual_output_address: int,
        hidden_packs: int,
        rows: int,
        ctas_per_row: int,
        shard_packs: int,
        payload_ready_region_packs: int,
        epsilon: float,
        grid_x: int,
        *,
        input_addend_address: int = 0,
        group_weights_address: int = 0,
        group_ids_address: int = 0,
    ) -> None:
        raw(
            make_ptr(
                cutlass.Uint64,
                peer_table_address,
                cute.AddressSpace.gmem,
                assumed_align=8,
            ),
            make_ptr(
                cutlass.Uint64,
                signal_table_address,
                cute.AddressSpace.gmem,
                assumed_align=8,
            ),
            make_ptr(
                cutlass.Uint32, input_address, cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                cutlass.Uint32,
                residual_address,
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.Uint32, weight_address, cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                cutlass.Uint32, output_address, cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                cutlass.Uint32,
                residual_output_address,
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            int(hidden_packs),
            int(rows),
            int(ctas_per_row),
            int(shard_packs),
            int(payload_ready_region_packs),
            float(epsilon),
            int(grid_x),
            make_ptr(
                cutlass.Uint32,
                input_addend_address,
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.Uint32,
                group_weights_address,
                cute.AddressSpace.gmem,
                assumed_align=4,
            ),
            make_ptr(
                cutlass.Uint32,
                group_ids_address,
                cute.AddressSpace.gmem,
                assumed_align=4,
            ),
            current_cuda_stream(),
        )

    _PREPARED_FUSED_ONESHOT_LAUNCHERS.add(process_key)
    return attach_programs(run, raw)


__all__ = [
    "get_fused_oneshot_launcher",
    "get_oneshot_launcher",
    "is_fused_oneshot_launcher_prepared",
    "is_oneshot_launcher_prepared",
]
