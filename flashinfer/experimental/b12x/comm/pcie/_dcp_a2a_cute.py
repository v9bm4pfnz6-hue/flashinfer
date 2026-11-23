"""CuTe DSL kernels for the PCIe DCP attention exchange."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence

from b12x._lib.compile_plan import attach_programs
from b12x._lib.env import env_flag
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint8, Uint32
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.compile_plan import attach_programs
from b12x._lib.program_cache import program_cache
from b12x._lib.intrinsics.math import fmax_f32
from b12x._lib.intrinsics.memory import (
    ld_global_v4_f32,
    ld_global_v4_u32,
    st_global_v4_f32,
    st_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr

from ._side_routes import PAIR_PUSH_ORDER, SIDE_ENTRY_RANKS, side_entry_phases
from ._dcp_cute_common import (
    _membar_sys,
    block_pair_barrier,
    block_pair_barrier_acquire,
)
from ._cute_intrinsics import (
    float_order_key,
    ld_acquire_sys_global_v4_u32,
    ld_relaxed_sys_global_v4_u32,
    redux_max_u32,
    ld_generic_f32,
    ld_relaxed_gpu_u32,
    pack_f32x2_to_bf16x2,
    pack_f32x2_to_f16x2,
    st_relaxed_sys_global_v4_u32,
    st_release_sys_global_v4_u32,
    unpack_bf16x2,
    unpack_f16x2,
)
from ._mcast_pex88096 import (
    DCP_FLAG_OFFSET,
    DCP_SLOT_BYTES,
    MCAST_GROUP_BYTES,
    mcast_enabled,
)


_MAX_BLOCKS = 64
_MAX_RANKS = 16
_SLOT_ALIGNMENT = 256
_SELF_COUNTER_WORDS = _MAX_BLOCKS * _MAX_RANKS
# The barrier consumes only word zero of each 32-word flag record. Keep the
# graph epoch in its first two padding words so the native signal layout and
# slab capacity remain unchanged.
_GRAPH_EPOCH_INDEX = _SELF_COUNTER_WORDS + 1
_GRAPH_ARRIVED_INDEX = _SELF_COUNTER_WORDS + 2

_PREPARED_LSE_LAUNCHERS: set[tuple[object, ...]] = set()
_PREPARED_GATHER_LAUNCHERS: set[tuple[object, ...]] = set()
_PREPARED_PAIR_LAUNCHERS: set[tuple[object, ...]] = set()
_PREPARED_KIMI_TOPK_LAUNCHERS: set[int] = set()

# Opt-in multi-CTA PUSH transport for the paired (route) gather: one CTA per
# row writes its row into every peer's staging (posted writes) and reads only
# local memory after the per-CTA barrier.  The default pull transport (one CTA,
# non-posted peer reads) is unchanged when this is unset or "0".
PAIR_PUSH_ENV = "B12X_PCIE_DCP_PAIR_PUSH"
PAIR_PUSH_MAX_ROWS = 8
# A Kimi latent row (3,584 BF16) and router row (896 FP32) in 16-byte packs. A
# world that does not divide those widths gathers ceil-width shards whose
# padding is the tail of the last rank's shard; the fused push clips there.
_KIMI_LATENT_PACKS = 448
_KIMI_ROUTER_PACKS = 224
# Worlds whose deployments select experts with kimi_topk16 after an unfused exchange. The fused
# exchange keeps that kernel's arithmetic there (sigmoid through exp, left-to-right weight sum,
# unit denominator for an empty sum), so that moving the selection into the exchange changes no
# bit. Other worlds keep the arithmetic of the native kernel the fused exchange was derived from
# (sigmoid through tanh, weight sum folded by halves).
_KIMI_TOPK16_ARITHMETIC_WORLDS = (9,)


def pair_push_enabled() -> bool:
    """Read the paired-gather push switch (plan/compile time, default off)."""
    return os.environ.get(PAIR_PUSH_ENV, "0").strip() not in ("", "0")


# Opt-in: the barrier-transport all_gather_heads (attention/DCP gathers) polls
# its peer flags with ld.acquire.sys and drops the separate post-barrier
# membar.sys (the all-reduce's flag scheme). Default keeps the original kernel.
GATHER_ACQUIRE_ENV = "B12X_PCIE_DCP_GATHER_ACQUIRE"


def gather_acquire_enabled() -> bool:
    """Read the all_gather_heads acquire-flag switch (plan/compile time, default off)."""
    return os.environ.get(GATHER_ACQUIRE_ENV, "0").strip() not in ("", "0")


# Opt-in: at world 8 the barrier-transport all_gather_heads crosses the PCIe
# island boundary (ranks 0-3 | 4-7) once per segment (to rank ^ 4), and the
# partner fans it out inside its island. Default keeps the flat push kernel.
GATHER_ISLAND_ENV = "B12X_PCIE_DCP_GATHER_ISLAND"


def gather_island_enabled(world_size: int | None = None) -> bool:
    """Read the island gather switch (plan/compile time, default off; worlds 8 and 9).

    World 8 is two islands of four ranks. World 9 is four leaf pairs and one
    single rank, (0,1), (2,3), (4,5), (6,7) and 8 (``pair_gather_roles``).
    """
    on = os.environ.get(GATHER_ISLAND_ENV, "0").strip() not in ("", "0")
    return on and (world_size is None or int(world_size) in (8, 9))


def gather_island_design(world_size: int | None = None):
    """The island gather of a world: False, True, or the name of a world-9 route design.

    The switch at 1 selects the two-island gather at world 8 and the pair gather at world 9
    (True). At 2 it selects the side-entry gather at world 9 (``"side-entry"``,
    ``side_entry_gather_roles``) and means the same as 1 at world 8.
    """
    if not gather_island_enabled(world_size):
        return False
    value = os.environ.get(GATHER_ISLAND_ENV, "0").strip()
    if value == "2" and world_size is not None and int(world_size) == 9:
        return "side-entry"
    return True


def gather_island_argument(topology):
    """The ``island`` argument of the gather launchers for a plan's ``gather_topology``."""
    if topology == "island":
        return True
    return topology if topology in ("side-entry", "mcast") else False


def pair_gather_roles(rank: int) -> dict:
    """Peers of one rank in the nine-rank pair gather.

    Topology contract: ranks 2i and 2i+1 share a leaf switch (i < 4) whose one
    uplink carries everything that leaves the pair; rank 8 has a leaf of its
    own. A flat push sends every segment to all eight peers, so 14 copies of a
    segment leave each pair and 20 cross between ranks 0-3,8 and ranks 4-7. Here
    a pair member pushes its segment to its partner, to the member of the same
    parity in each other pair and to rank 8, and forwards what those same-parity
    members (and rank 8, to one member per pair) pushed to it to its partner:
    8 copies leave a pair, 7 enter it, 10 and 12 cross between the two sides.

    Returns the ranks this rank pushes to (``direct``), the sources it forwards
    to its partner (``forwarded``), the peers of its first barrier (``first``,
    a symmetric relation) and its partner (None for rank 8).
    """
    if not 0 <= rank < 9:
        raise ValueError("the pair gather is defined for ranks 0 to 8")
    if rank == 8:
        return dict(
            direct=tuple(2 * pair + pair % 2 for pair in range(4)),
            forwarded=(),
            first=tuple(range(8)),
            partner=None,
        )
    pair, member = divmod(rank, 2)
    partner = rank ^ 1
    same = tuple(2 * other + member for other in range(4) if other != pair)
    return dict(
        direct=(partner, *same, 8),
        forwarded=same + ((8,) if member == pair % 2 else ()),
        first=(partner, *same, 8),
        partner=partner,
    )


def side_entry_gather_roles(rank: int) -> tuple:
    """Pushes and barrier peers of one rank in the nine-rank side-entry gather.

    Topology contract: that of ``pair_gather_roles``, with ranks 0-3 and 8 on one side of a
    single link and ranks 4-7 on the other. In the pair gather 10 and 12 copies of every
    segment cross that link. Here a segment crosses it once. First its rank pushes it to its
    partner, to one member of each other leaf of its side and to one rank of the other side
    (``SIDE_ENTRY_RANKS``). Second, the members that received it forward it to their partners,
    and the entry rank forwards it to its partner and to one member of each other leaf of its
    side. Third, those members forward it to their partners.

    Returns one ``(pushes, mask)`` per phase. ``pushes`` holds ``(source, child)`` for every
    segment this rank writes into the staging of ``child`` in that phase: its own input when
    it is the source, otherwise what an earlier phase left in its staging. ``mask`` has the
    bits of the ranks that push to this rank or receive from it in that phase, a symmetric
    relation, so the ranks of every pair pass the same barriers.
    """
    if not 0 <= rank < 9:
        raise ValueError("the side-entry gather is defined for ranks 0 to 8")
    roles = []
    for phase in side_entry_phases():
        mask = 0
        for sender, _, child in phase:
            if sender == rank:
                mask |= 1 << child
            if child == rank:
                mask |= 1 << sender
        roles.append(
            (tuple((source, child) for sender, source, child in phase if sender == rank), mask)
        )
    return tuple(roles)


def lse_push_tp8_enabled() -> bool:
    """Opt-in push transport for the TP8 LSE reduce-scatter (default: pull).

    ``B12X_PCIE_DCP_LSE_PUSH_TP8=1`` makes every TP8 rank write each
    destination's heads into that destination's staging (posted PCIe writes,
    as TP2/TP4 already do) instead of reading seven peers' staging after the
    barrier.  The value is read when the launcher is compiled, so it must be
    identical on every rank and fixed for the process lifetime.
    """

    return env_flag("PCIE_DCP_LSE_PUSH_TP8", default=False)


def lse_push_tp9_enabled() -> bool:
    """Opt-in push transport for the TP9 LSE reduce-scatter (default: pull).

    ``B12X_PCIE_DCP_LSE_PUSH_TP9=1`` selects the indexed push of TP4/TP8 at
    world 9: the staging rows a destination reads are indexed by source rank,
    so the capacity and the accumulation order are those of the pull kernel.
    Read when the launcher is compiled; identical on every rank.
    """

    return env_flag("PCIE_DCP_LSE_PUSH_TP9", default=False)


def lse_quad_tp9_enabled() -> bool:
    """Read the quad-partial switch of the TP9 LSE reduce-scatter (plan time).

    ``B12X_PCIE_DCP_LSE_PUSH_TP9=2`` keeps the push transport and sends the partials of a
    quad of ranks for a rank of the other quad as one FP32 partial (``lse_quad_roles``).
    """
    return os.environ.get("B12X_PCIE_DCP_LSE_PUSH_TP9", "").strip() == "2"


def lse_quad_roles(rank: int) -> dict:
    """Roles of one rank in the nine-rank quad-partial LSE reduce-scatter.

    Topology contract: ranks 0-3 and ranks 4-7 are two quads on the two sides of a single
    link, and rank 8 sits with ranks 0-3. In the plain push every rank writes its partial
    rows for a destination's heads into that destination's staging, so the rows of 20
    (source, destination) pairs cross the link in each direction. Here rank r < 8 combines,
    for the rank across (r ^ 4), the four partials of its own quad into one LSE-weighted FP32
    partial with its combined LSE: twice the bytes of one row cross per destination instead
    of four rows. Rank 8 exchanges rows with every rank directly, as before.

    A staging holds nine groups of rows, one per source rank. At rank r < 8 they hold the
    rows of its three quad peers and of rank 8 for its own heads (the groups of those ranks),
    the FP32 partial for its own heads in the two groups of the pair that contains r ^ 4
    (its LSE in the first), and the rows of its quad peers for the heads of r ^ 4: group r
    for peer r ^ 1, group r ^ 6 for peer r ^ 2 and group r ^ 7 for peer r ^ 3.

    Returns ``first`` and ``second``, the ``(destination, head_owner, group)`` of the rows
    this rank pushes before its first and its second barrier, with the barrier masks
    ``first_mask`` and ``second_mask`` (symmetric relations); ``across`` and ``duty``, the
    groups of its own staging it combines with its own rows for the heads of ``across``
    (None and () for rank 8); ``partial``, the two groups of the staging of ``across`` that
    take the FP32 partial; and ``terms``, the sources of the final combination of its own
    heads in order: ``("own",)``, ``("rows", group)`` and ``("partial", group, group)``.
    """
    if not 0 <= rank < 9:
        raise ValueError("the quad-partial reduce-scatter is defined for ranks 0 to 8")
    if rank == 8:
        return dict(
            first=tuple((peer, peer, 8) for peer in range(8)),
            first_mask=0xFF,
            second=(),
            second_mask=0,
            across=None,
            duty=(),
            partial=None,
            terms=(("own",), *(("rows", source) for source in range(8))),
        )
    peers = (rank ^ 1, rank ^ 2, rank ^ 3)
    across = rank ^ 4

    def duty_group(combiner: int, source: int) -> int:
        return {1: combiner, 2: combiner ^ 6, 3: combiner ^ 7}[combiner ^ source]

    mask = sum(1 << peer for peer in peers)
    rows = sorted((*peers, 8), key=lambda source: (source - rank) % 9)
    return dict(
        first=(*((peer, peer ^ 4, duty_group(peer, rank)) for peer in peers), (8, 8, rank)),
        first_mask=mask | 1 << 8,
        second=tuple((peer, peer, rank) for peer in peers),
        second_mask=mask | 1 << across,
        across=across,
        duty=tuple(duty_group(rank, peer) for peer in peers),
        partial=(rank & ~1, rank | 1),
        terms=(
            ("own",),
            *(("rows", source) for source in rows),
            ("partial", across & ~1, across | 1),
        ),
    )


@dsl_user_op
def _a2a_graph_epoch_arrive(
    epoch_addr: Int64,
    arrived_addr: Int64,
    blocks: Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Retire one A2A graph generation on its serialized local stream.

    Every CTA calls this once after all of its threads have loaded the current
    epoch.  The final CTA is the only epoch writer.  A subsequent A2A kernel
    using this channel cannot start until this kernel completes, so kernel
    ordering makes the reset and plain epoch store visible without another
    GPU fence or an atomic epoch update.  A one-CTA grid needs no arrival
    accounting at all.
    """

    llvm.inline_asm(
        None,
        [
            Int64(epoch_addr).ir_value(loc=loc, ip=ip),
            Int64(arrived_addr).ir_value(loc=loc, ip=ip),
            Uint32(blocks).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .pred single_block, not_last;
            .reg .b32 prior, last, generation;
            setp.eq.u32 single_block, $2, 1;
            @single_block bra a2a_epoch_advance;
            sub.u32 last, $2, 1;
            atom.global.add.u32 prior, [$1], 1;
            setp.ne.u32 not_last, prior, last;
            @not_last bra a2a_epoch_arrive_done;
            st.global.u32 [$1], 0;
        a2a_epoch_advance:
            ld.global.u32 generation, [$0];
            add.u32 generation, generation, 1;
            st.global.u32 [$0], generation;
        a2a_epoch_arrive_done:
        }
        """,
        "l,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _copy_16b(source: cute.Pointer, destination: cute.Pointer) -> None:
    values = ld_global_v4_u32(source.toint())
    st_global_v4_u32(destination.toint(), *values)


@dsl_user_op
def _select_if_eq_u32(
    lhs: Uint32,
    rhs: Uint32,
    on_equal: Uint32,
    otherwise: Uint32,
    *,
    loc=None,
    ip=None,
) -> Uint32:
    """``lhs == rhs ? on_equal : otherwise`` as one predicated select."""

    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(lhs).ir_value(loc=loc, ip=ip),
                Uint32(rhs).ir_value(loc=loc, ip=ip),
                Uint32(on_equal).ir_value(loc=loc, ip=ip),
                Uint32(otherwise).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred p; setp.eq.u32 p, $1, $2; selp.b32 $0, $3, $4, p; }",
            "=r,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _select_if_eq_u64(
    lhs: cutlass.Uint64,
    rhs: cutlass.Uint64,
    on_equal: cutlass.Uint64,
    otherwise: cutlass.Uint64,
    *,
    loc=None,
    ip=None,
) -> cutlass.Uint64:
    """``lhs == rhs ? on_equal : otherwise`` as one predicated select.

    A Python ``if`` on a runtime condition becomes a branch region. The top-16
    rounds update a register-held key array, so a divergent branch can spill the
    array to local memory. A ternary chain emits straight-line predicated code
    and lets ptxas fold repeated ``setp`` operations.
    """

    return cutlass.Uint64(
        llvm.inline_asm(
            T.i64(),
            [
                cutlass.Uint64(lhs).ir_value(loc=loc, ip=ip),
                cutlass.Uint64(rhs).ir_value(loc=loc, ip=ip),
                cutlass.Uint64(on_equal).ir_value(loc=loc, ip=ip),
                cutlass.Uint64(otherwise).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred p; setp.eq.u64 p, $1, $2; selp.b64 $0, $3, $4, p; }",
            "=l,l,l,l,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _copy_16b_addr(source: Int64, destination: Int64) -> None:
    """Copy 16B between two byte addresses already resolved by the caller.

    The gather loops pick their source rank at runtime.  Selecting the address
    first and issuing one copy keeps a single load in flight per thread; cloning
    the copy once per peer inside a constexpr chain makes a warp that straddles
    two source ranks issue its loads in two serialised batches.
    """
    values = ld_global_v4_u32(source)
    st_global_v4_u32(destination, *values)


@dsl_user_op
def _fma_rn_f32(
    a: Float32,
    b: Float32,
    c: Float32,
    *,
    loc=None,
    ip=None,
) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(a).ir_value(loc=loc, ip=ip),
                Float32(b).ir_value(loc=loc, ip=ip),
                Float32(c).ir_value(loc=loc, ip=ip),
            ],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_generic_v4_u32(
    address: Int64,
    *,
    loc=None,
    ip=None,
) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    """Load one 16-byte payload through a generic/UVA address."""

    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(address).ir_value(loc=loc, ip=ip)],
        "ld.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), result, [index], loc=loc, ip=ip))
        for index in range(4)
    )


@dsl_user_op
def _add_u64_opaque(
    base: Int64,
    offset: Int64,
    *,
    loc=None,
    ip=None,
) -> Int64:
    """Add a payload offset without CSE into the LSE-address calculation."""

    return Int64(
        llvm.inline_asm(
            T.i64(),
            [
                Int64(base).ir_value(loc=loc, ip=ip),
                Int64(offset).ir_value(loc=loc, ip=ip),
            ],
            "add.u64 $0, $1, $2;",
            "=l,l,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


_KIMI_NEG_INF = float("-inf")


@cute.jit
def _kimi_pack_key(score: Float32, expert: Int32) -> cutlass.Uint64:
    """Pack (score, expert) so that a plain integer max picks the winner.

    The expert index goes in complemented, so a tie on score resolves to the
    lower index -- the same order the native reference produces, without a
    second comparison at every step.
    """
    return (cutlass.Uint64(float_order_key(score)) << cutlass.Uint64(32)) | (
        cutlass.Uint64(0xFFFF) - cutlass.Uint64(expert)
    )


@cute.jit
def _kimi_key_expert(key: cutlass.Uint64) -> Int32:
    return Int32(cutlass.Uint64(0xFFFF) - (key & cutlass.Uint64(0xFFFF)))


@cute.jit
def _kimi_warp_max_key(key: cutlass.Uint64) -> cutlass.Uint64:
    """Warp-wide max of a 64-bit key in two instructions.

    Reduces the high words, then only the low words of the lanes that tied on
    the high word, which is cheaper than carrying a 64-bit value through a
    shuffle chain.
    """
    hi = cutlass.Uint32(key >> cutlass.Uint64(32))
    lo = cutlass.Uint32(key & cutlass.Uint64(0xFFFFFFFF))
    max_hi = redux_max_u32(hi)
    contribution = _select_if_eq_u32(hi, max_hi, lo, Uint32(0))
    max_lo = redux_max_u32(contribution)
    return (cutlass.Uint64(max_hi) << cutlass.Uint64(32)) | cutlass.Uint64(max_lo)


def _kimi_sort_desc(keys, count: int) -> None:
    """Descending bitonic sort over a compile-time number of packed keys.

    Every index is a Python constant, so the whole network unrolls and the
    per-round selection can just read ``keys[0]``.
    """
    width = 2
    while width <= count:
        stride = width // 2
        while stride > 0:
            for index in range(count):
                peer = index ^ stride
                if peer <= index:
                    continue
                descending = (index & width) == 0
                lower = keys[index]
                upper = keys[peer]
                if descending:
                    keys[index] = cutlass.max(lower, upper)
                    keys[peer] = cutlass.min(lower, upper)
                else:
                    keys[index] = cutlass.min(lower, upper)
                    keys[peer] = cutlass.max(lower, upper)
            stride //= 2
        width *= 2


class _DCPA2ABase:
    def __init__(
        self,
        world_size: int,
        rank: int,
        threads: int,
        device_slot_selection: bool,
    ) -> None:
        self._world_size = int(world_size)
        self._rank = int(rank)
        self._threads = int(threads)
        self._warps_per_block = self._threads // 32
        self._device_slot_selection = bool(device_slot_selection)

    @cute.jit
    def _staging_words(self, pointer: cute.Pointer) -> cute.Pointer:
        return cute.recast_ptr(pointer.align(16), dtype=Uint32)

    @cute.jit
    def _staging_lse(
        self,
        pointer: cute.Pointer,
        lse_offset: Int64,
    ) -> cute.Pointer:
        return cute.recast_ptr((pointer + lse_offset).align(4), dtype=Float32)


class _LseReduceScatterLaunch(_DCPA2ABase):
    def __init__(
        self,
        world_size: int,
        rank: int,
        dtype_name: str,
        threads: int,
        device_slot_selection: bool,
        push_tp8: bool = False,
    ) -> None:
        super().__init__(
            world_size,
            rank,
            threads,
            device_slot_selection,
        )
        self._dtype_name = str(dtype_name)
        # Push transport: TP2/TP4 always; TP8 only behind the opt-in
        # B12X_PCIE_DCP_LSE_PUSH_TP8 switch (process-constant, read at
        # compile-factory time).  TP4/TP8 index incoming rows by source rank.
        self._push = self._world_size in (2, 3, 4) or (
            self._world_size in (8, 9) and bool(push_tp8)
        )
        self._indexed_push = self._push and self._world_size != 2
        # TP8 push issues destinations in XOR order with the cross-island
        # partners (rank ^ 4..7) first: every step is a perfect matching, so
        # no destination receives from all ranks at once.  Other paths keep
        # the ascending order.
        if self._push and self._world_size == 8:
            self._destination_order = tuple(
                self._rank ^ (step ^ 4) for step in range(8)
            )
        elif self._push and self._world_size in (3, 9):
            # Odd-world push rotates: at every step each rank writes to a different
            # destination, so no destination receives from all ranks at once.
            self._destination_order = tuple(
                (self._rank + step) % self._world_size
                for step in range(self._world_size)
            )
        else:
            self._destination_order = tuple(range(self._world_size))

    @cute.jit
    def __call__(
        self,
        local_output: cute.Pointer,
        local_lse: cute.Pointer,
        output: cute.Pointer,
        staging0: cute.Pointer,
        staging1: cute.Pointer,
        staging2: cute.Pointer,
        staging3: cute.Pointer,
        staging4: cute.Pointer,
        staging5: cute.Pointer,
        staging6: cute.Pointer,
        staging7: cute.Pointer,
        staging8: cute.Pointer,
        staging9: cute.Pointer,
        staging10: cute.Pointer,
        staging11: cute.Pointer,
        staging12: cute.Pointer,
        staging13: cute.Pointer,
        staging14: cute.Pointer,
        staging15: cute.Pointer,
        signal0: cute.Pointer,
        signal1: cute.Pointer,
        signal2: cute.Pointer,
        signal3: cute.Pointer,
        signal4: cute.Pointer,
        signal5: cute.Pointer,
        signal6: cute.Pointer,
        signal7: cute.Pointer,
        signal8: cute.Pointer,
        signal9: cute.Pointer,
        signal10: cute.Pointer,
        signal11: cute.Pointer,
        signal12: cute.Pointer,
        signal13: cute.Pointer,
        signal14: cute.Pointer,
        signal15: cute.Pointer,
        lse_offset: Int64,
        batch: Int32,
        total_heads: Int32,
        head_dim: Int32,
        input_stride_batch: Int64,
        input_stride_head: Int64,
        output_stride_batch: Int64,
        output_stride_head: Int64,
        natural_log: Int32,
        slot_delta_256b: Int32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            local_output,
            local_lse,
            output,
            staging0,
            staging1,
            staging2,
            staging3,
            staging4,
            staging5,
            staging6,
            staging7,
            staging8,
            staging9,
            staging10,
            staging11,
            staging12,
            staging13,
            staging14,
            staging15,
            signal0,
            signal1,
            signal2,
            signal3,
            signal4,
            signal5,
            signal6,
            signal7,
            signal8,
            signal9,
            signal10,
            signal11,
            signal12,
            signal13,
            signal14,
            signal15,
            lse_offset,
            batch,
            total_heads,
            head_dim,
            input_stride_batch,
            input_stride_head,
            output_stride_batch,
            output_stride_head,
            natural_log,
            slot_delta_256b,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self._threads, 1, 1),
            max_number_threads=(512, 1, 1),
            min_blocks_per_mp=1,
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _unpack_pair(self, value: Uint32) -> tuple[Float32, Float32]:
        if cutlass.const_expr(self._dtype_name == "fp16"):
            return unpack_f16x2(value)
        return unpack_bf16x2(value)

    @cute.jit
    def _pack_pair(self, lo: Float32, hi: Float32) -> Uint32:
        if cutlass.const_expr(self._dtype_name == "fp16"):
            return pack_f32x2_to_f16x2(lo, hi)
        return pack_f32x2_to_bf16x2(lo, hi)

    @cute.kernel
    def kernel(
        self,
        local_output: cute.Pointer,
        local_lse: cute.Pointer,
        output: cute.Pointer,
        staging0: cute.Pointer,
        staging1: cute.Pointer,
        staging2: cute.Pointer,
        staging3: cute.Pointer,
        staging4: cute.Pointer,
        staging5: cute.Pointer,
        staging6: cute.Pointer,
        staging7: cute.Pointer,
        staging8: cute.Pointer,
        staging9: cute.Pointer,
        staging10: cute.Pointer,
        staging11: cute.Pointer,
        staging12: cute.Pointer,
        staging13: cute.Pointer,
        staging14: cute.Pointer,
        staging15: cute.Pointer,
        signal0: cute.Pointer,
        signal1: cute.Pointer,
        signal2: cute.Pointer,
        signal3: cute.Pointer,
        signal4: cute.Pointer,
        signal5: cute.Pointer,
        signal6: cute.Pointer,
        signal7: cute.Pointer,
        signal8: cute.Pointer,
        signal9: cute.Pointer,
        signal10: cute.Pointer,
        signal11: cute.Pointer,
        signal12: cute.Pointer,
        signal13: cute.Pointer,
        signal14: cute.Pointer,
        signal15: cute.Pointer,
        lse_offset: Int64,
        batch: Int32,
        total_heads: Int32,
        head_dim: Int32,
        input_stride_batch: Int64,
        input_stride_head: Int64,
        output_stride_batch: Int64,
        output_stride_head: Int64,
        natural_log: Int32,
        slot_delta_256b: Int32,
    ) -> None:
        staging = (
            staging0,
            staging1,
            staging2,
            staging3,
            staging4,
            staging5,
            staging6,
            staging7,
            staging8,
            staging9,
            staging10,
            staging11,
            staging12,
            staging13,
            staging14,
            staging15,
        )
        signals = (
            signal0,
            signal1,
            signal2,
            signal3,
            signal4,
            signal5,
            signal6,
            signal7,
            signal8,
            signal9,
            signal10,
            signal11,
            signal12,
            signal13,
            signal14,
            signal15,
        )
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        slot_offset = Int64(0)
        if cutlass.const_expr(self._device_slot_selection):
            generation = ld_relaxed_gpu_u32(
                (signals[self._rank] + Int64(_GRAPH_EPOCH_INDEX)).toint()
            )
            slot = generation % Uint32(2)
            slot_offset = Int64(slot) * Int64(slot_delta_256b) * Int64(_SLOT_ALIGNMENT)
        lane = Int32(tidx) % Int32(32)
        warp_first = Int32(bidx) * Int32(self._warps_per_block) + Int32(tidx) // Int32(
            32
        )
        warp_stride = Int32(gdim) * Int32(self._warps_per_block)
        heads_per_rank = total_heads // Int32(self._world_size)
        packs_per_head = head_dim // Int32(8)
        rows = batch * heads_per_rank
        # Keep the remote staging bases in their scalar launch parameters.
        # Materializing all eight slot-adjusted pointers here keeps them live
        # through the copy and barrier phases, which materially increases the
        # graph kernel's register footprint.  Only the local pointer is needed
        # before the barrier; form each remote address at its eventual use.
        # TP2 and TP4 push each destination's heads into its local staging.
        # TP4 indexes incoming rows by source rank to keep the existing capacity.
        if cutlass.const_expr(self._world_size == 2):
            local_staging = staging[1 - self._rank] + slot_offset
        else:
            local_staging = staging[self._rank] + slot_offset
        local_stage_words = self._staging_words(local_staging)
        local_stage_lse = self._staging_lse(local_staging, lse_offset)

        row = warp_first
        while row < rows:
            batch_index = row // heads_per_rank
            local_head = row - batch_index * heads_per_rank
            for step in cutlass.range_constexpr(self._world_size):
                destination = self._destination_order[step]
                if cutlass.const_expr(not self._push or destination != self._rank):
                    source_row = (
                        Int64(batch_index) * Int64(total_heads)
                        + Int64(destination) * Int64(heads_per_rank)
                        + Int64(local_head)
                    )
                    input_base = (
                        Int64(batch_index) * input_stride_batch
                        + (
                            Int64(destination) * Int64(heads_per_rank)
                            + Int64(local_head)
                        )
                        * input_stride_head
                    )
                    incoming_row = source_row
                    if cutlass.const_expr(self._indexed_push):
                        incoming_row = (
                            Int64(batch_index) * Int64(total_heads)
                            + Int64(self._rank) * Int64(heads_per_rank)
                            + Int64(local_head)
                        )
                        destination_staging = staging[destination] + slot_offset
                        local_stage_words = self._staging_words(destination_staging)
                        local_stage_lse = self._staging_lse(
                            destination_staging, lse_offset
                        )
                    staging_base = incoming_row * Int64(packs_per_head)
                    pack = lane
                    while pack < packs_per_head:
                        _copy_16b(
                            local_output
                            + input_base * Int64(4)
                            + Int64(pack) * Int64(4),
                            local_stage_words
                            + staging_base * Int64(4)
                            + Int64(pack) * Int64(4),
                        )
                        pack += Int32(32)
                    if lane == Int32(0):
                        value = cute.arch.load(local_lse + source_row, Float32)
                        cute.arch.store(local_stage_lse + incoming_row, value)
            row += warp_stride

        block_pair_barrier(
            signals,
            self_signal=signals[self._rank],
            rank=self._rank,
            world_size=self._world_size,
            max_blocks=_MAX_BLOCKS,
        )
        if cutlass.const_expr(self._push):
            # Acquire the peer's pushed partials before reading them locally.
            if Int32(tidx) == Int32(0):
                _membar_sys()
            cute.arch.sync_threads()

        row = warp_first
        while row < rows:
            batch_index = row // heads_per_rank
            local_head = row - batch_index * heads_per_rank
            global_head = Int32(self._rank) * heads_per_rank + local_head
            source_row = Int64(batch_index) * Int64(total_heads) + Int64(global_head)

            # Match the native lane-selected pointer shape: choose one source
            # address, then issue one runtime-guarded LSE load.  Spelling this
            # as eight predicated loads makes every peer address/sanitize chain
            # part of the hot path and materially lengthens the graph kernel.
            lane_lse_base = Int64(local_lse.toint())
            for source_index in cutlass.range_constexpr(1, self._world_size):
                source = (self._rank + source_index) % self._world_size
                incoming = self._rank if self._push else source
                source_lse_base = (
                    Int64(staging[incoming].toint()) + slot_offset + lse_offset
                )
                if cutlass.const_expr(self._indexed_push):
                    source_lse_base += (
                        Int64(source - self._rank) * Int64(heads_per_rank) * Int64(4)
                    )
                if lane == Int32(source_index):
                    lane_lse_base = source_lse_base

            lane_lse = Float32(float("-inf"))
            if lane < Int32(self._world_size):
                lane_lse = ld_generic_f32(lane_lse_base + source_row * Int64(4))
                if not cute.math.isfinite(lane_lse):
                    lane_lse = Float32(float("-inf"))

            weights = cute.make_rmem_tensor((self._world_size,), Float32)
            max_lse = Float32(float("-inf"))
            for source_index in cutlass.range_constexpr(self._world_size):
                value = cute.arch.shuffle_sync(lane_lse, offset=source_index)
                weights[source_index] = value
                max_lse = fmax_f32(max_lse, value)
            if not cute.math.isfinite(max_lse):
                max_lse = Float32(0.0)

            weight_sum = Float32(0.0)
            if natural_log != Int32(0):
                for source_index in cutlass.range_constexpr(self._world_size):
                    value = weights[source_index]
                    delta = value - max_lse
                    weight = Float32(0.0)
                    if cute.math.isfinite(value):
                        weight = cute.math.exp(delta, fastmath=False)
                    weights[source_index] = weight
                    weight_sum += weight
            else:
                for source_index in cutlass.range_constexpr(self._world_size):
                    value = weights[source_index]
                    delta = value - max_lse
                    weight = Float32(0.0)
                    if cute.math.isfinite(value):
                        weight = cute.math.exp2(delta, approx=True)
                    weights[source_index] = weight
                    weight_sum += weight
            inv_weight_sum = Float32(1.0) / fmax_f32(weight_sum, Float32(1.0e-10))

            staging_base = source_row * Int64(packs_per_head)
            local_base = (
                Int64(batch_index) * input_stride_batch
                + Int64(global_head) * input_stride_head
            )
            output_base = (
                Int64(batch_index) * output_stride_batch
                + Int64(local_head) * output_stride_head
            )
            payload_row_addresses = cute.make_rmem_tensor((self._world_size,), Int64)
            for source_index in cutlass.range_constexpr(self._world_size):
                source = (self._rank + source_index) % self._world_size
                if cutlass.const_expr(source == self._rank):
                    source_address = local_output.toint() + local_base * Int64(16)
                else:
                    incoming = self._rank if self._push else source
                    incoming_pack = staging_base
                    if cutlass.const_expr(self._indexed_push):
                        incoming_pack += (
                            Int64(source - self._rank)
                            * Int64(heads_per_rank)
                            * Int64(packs_per_head)
                        )
                    source_address = _add_u64_opaque(
                        staging[incoming].toint(),
                        slot_offset + incoming_pack * Int64(16),
                    )
                payload_row_addresses[source_index] = source_address
            for pack in cutlass.range(
                lane,
                packs_per_head,
                Int32(32),
                unroll=1,
            ):
                accum = cute.make_rmem_tensor((8,), Float32)
                source_addresses = cute.make_rmem_tensor((self._world_size,), Int64)
                for element in cutlass.range_constexpr(8):
                    accum[element] = Float32(0.0)
                for source_index in cutlass.range_constexpr(self._world_size):
                    source_addresses[source_index] = payload_row_addresses[
                        source_index
                    ] + Int64(pack) * Int64(16)
                for source_index in cutlass.range_constexpr(self._world_size):
                    normalized_weight = weights[source_index] * inv_weight_sum
                    if normalized_weight != Float32(0.0):
                        words = _ld_generic_v4_u32(source_addresses[source_index])
                        for pair in cutlass.range_constexpr(4):
                            lo, hi = self._unpack_pair(words[pair])
                            accum[pair * 2] = _fma_rn_f32(
                                normalized_weight, lo, accum[pair * 2]
                            )
                            accum[pair * 2 + 1] = _fma_rn_f32(
                                normalized_weight, hi, accum[pair * 2 + 1]
                            )
                result0 = self._pack_pair(accum[0], accum[1])
                result1 = self._pack_pair(accum[2], accum[3])
                result2 = self._pack_pair(accum[4], accum[5])
                result3 = self._pack_pair(accum[6], accum[7])
                st_global_v4_u32(
                    (output + output_base * Int64(4) + Int64(pack) * Int64(4)).toint(),
                    result0,
                    result1,
                    result2,
                    result3,
                )
            row += warp_stride

        if cutlass.const_expr(self._device_slot_selection):
            if Int32(tidx) == Int32(0):
                self_signal = signals[self._rank]
                _a2a_graph_epoch_arrive(
                    (self_signal + Int64(_GRAPH_EPOCH_INDEX)).toint(),
                    (self_signal + Int64(_GRAPH_ARRIVED_INDEX)).toint(),
                    Uint32(gdim),
                )


class _LseQuadReduceScatterLaunch(_LseReduceScatterLaunch):
    """Nine-rank LSE reduce-scatter with one FP32 partial per destination between the quads.

    Same staging, launch geometry and row-to-warp mapping as the pushed reduce-scatter
    (``lse_quad_roles``). The combination of a head is the same weighted mean; the rows of
    the other quad enter it as one partial that was weighted and summed in FP32 by the rank
    across, so FP32 products and sums group differently and a BF16 result can differ in its
    last place from the pushed reduce-scatter's.
    """

    def __init__(
        self,
        world_size: int,
        rank: int,
        dtype_name: str,
        threads: int,
        device_slot_selection: bool,
    ) -> None:
        if int(world_size) != 9:
            raise ValueError("the quad-partial LSE reduce-scatter is defined for nine ranks")
        super().__init__(world_size, rank, dtype_name, threads, device_slot_selection, True)
        self._roles = lse_quad_roles(self._rank)

    @cute.jit
    def _quad_barrier(self, signals, lane_mask: int):
        """Per-CTA barrier with the peers of ``lane_mask``, then visibility of their rows."""
        tidx, _, _ = cute.arch.thread_idx()
        block_pair_barrier(
            signals,
            self_signal=signals[self._rank],
            rank=self._rank,
            world_size=self._world_size,
            max_blocks=_MAX_BLOCKS,
            lane_mask=lane_mask,
        )
        if Int32(tidx) == Int32(0):
            _membar_sys()
        cute.arch.sync_threads()

    @cute.jit
    def _push_rows(
        self,
        pushes,
        local_output,
        local_lse,
        staging,
        slot_offset,
        lse_offset,
        batch_index,
        local_head,
        total_heads,
        heads_per_rank,
        packs_per_head,
        input_stride_batch,
        input_stride_head,
        lane,
    ):
        """Write this warp's row of every ``(destination, head_owner, group)`` with its LSE."""
        for index in cutlass.range_constexpr(len(pushes)):
            destination = pushes[index][0]
            head_owner = pushes[index][1]
            group = pushes[index][2]
            source_row = (
                Int64(batch_index) * Int64(total_heads)
                + Int64(head_owner) * Int64(heads_per_rank)
                + Int64(local_head)
            )
            input_base = (
                Int64(batch_index) * input_stride_batch
                + (Int64(head_owner) * Int64(heads_per_rank) + Int64(local_head))
                * input_stride_head
            )
            staged_row = (
                Int64(batch_index) * Int64(total_heads)
                + Int64(group) * Int64(heads_per_rank)
                + Int64(local_head)
            )
            destination_staging = staging[destination] + slot_offset
            stage_words = self._staging_words(destination_staging)
            stage_lse = self._staging_lse(destination_staging, lse_offset)
            staging_base = staged_row * Int64(packs_per_head)
            pack = lane
            while pack < packs_per_head:
                _copy_16b(
                    local_output + input_base * Int64(4) + Int64(pack) * Int64(4),
                    stage_words + staging_base * Int64(4) + Int64(pack) * Int64(4),
                )
                pack += Int32(32)
            if lane == Int32(0):
                value = cute.arch.load(local_lse + source_row, Float32)
                cute.arch.store(stage_lse + staged_row, value)

    @cute.jit
    def _lse_weights(self, weights, count: int, lane_lse, natural_log):
        """Turn the LSEs that lanes 0 to count - 1 hold into weights; return their maximum and sum.

        The statements of the pushed reduce-scatter: non-finite LSEs weigh zero, the others
        exp(LSE - maximum), with the exponential the caller's log base selects.
        """
        max_lse = Float32(float("-inf"))
        for index in cutlass.range_constexpr(count):
            value = cute.arch.shuffle_sync(lane_lse, offset=index)
            weights[index] = value
            max_lse = fmax_f32(max_lse, value)
        if not cute.math.isfinite(max_lse):
            max_lse = Float32(0.0)
        weight_sum = Float32(0.0)
        if natural_log != Int32(0):
            for index in cutlass.range_constexpr(count):
                value = weights[index]
                delta = value - max_lse
                weight = Float32(0.0)
                if cute.math.isfinite(value):
                    weight = cute.math.exp(delta, fastmath=False)
                weights[index] = weight
                weight_sum += weight
        else:
            for index in cutlass.range_constexpr(count):
                value = weights[index]
                delta = value - max_lse
                weight = Float32(0.0)
                if cute.math.isfinite(value):
                    weight = cute.math.exp2(delta, approx=True)
                weights[index] = weight
                weight_sum += weight
        return max_lse, weight_sum

    @cute.kernel
    def kernel(
        self,
        local_output: cute.Pointer,
        local_lse: cute.Pointer,
        output: cute.Pointer,
        staging0: cute.Pointer,
        staging1: cute.Pointer,
        staging2: cute.Pointer,
        staging3: cute.Pointer,
        staging4: cute.Pointer,
        staging5: cute.Pointer,
        staging6: cute.Pointer,
        staging7: cute.Pointer,
        staging8: cute.Pointer,
        staging9: cute.Pointer,
        staging10: cute.Pointer,
        staging11: cute.Pointer,
        staging12: cute.Pointer,
        staging13: cute.Pointer,
        staging14: cute.Pointer,
        staging15: cute.Pointer,
        signal0: cute.Pointer,
        signal1: cute.Pointer,
        signal2: cute.Pointer,
        signal3: cute.Pointer,
        signal4: cute.Pointer,
        signal5: cute.Pointer,
        signal6: cute.Pointer,
        signal7: cute.Pointer,
        signal8: cute.Pointer,
        signal9: cute.Pointer,
        signal10: cute.Pointer,
        signal11: cute.Pointer,
        signal12: cute.Pointer,
        signal13: cute.Pointer,
        signal14: cute.Pointer,
        signal15: cute.Pointer,
        lse_offset: Int64,
        batch: Int32,
        total_heads: Int32,
        head_dim: Int32,
        input_stride_batch: Int64,
        input_stride_head: Int64,
        output_stride_batch: Int64,
        output_stride_head: Int64,
        natural_log: Int32,
        slot_delta_256b: Int32,
    ) -> None:
        staging = (
            staging0,
            staging1,
            staging2,
            staging3,
            staging4,
            staging5,
            staging6,
            staging7,
            staging8,
            staging9,
            staging10,
            staging11,
            staging12,
            staging13,
            staging14,
            staging15,
        )
        signals = (
            signal0,
            signal1,
            signal2,
            signal3,
            signal4,
            signal5,
            signal6,
            signal7,
            signal8,
            signal9,
            signal10,
            signal11,
            signal12,
            signal13,
            signal14,
            signal15,
        )
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        slot_offset = Int64(0)
        if cutlass.const_expr(self._device_slot_selection):
            generation = ld_relaxed_gpu_u32(
                (signals[self._rank] + Int64(_GRAPH_EPOCH_INDEX)).toint()
            )
            slot = generation % Uint32(2)
            slot_offset = Int64(slot) * Int64(slot_delta_256b) * Int64(_SLOT_ALIGNMENT)
        lane = Int32(tidx) % Int32(32)
        warp_first = Int32(bidx) * Int32(self._warps_per_block) + Int32(tidx) // Int32(
            32
        )
        warp_stride = Int32(gdim) * Int32(self._warps_per_block)
        heads_per_rank = total_heads // Int32(self._world_size)
        packs_per_head = head_dim // Int32(8)
        rows = batch * heads_per_rank
        roles = self._roles
        first = roles["first"]
        second = roles["second"]
        duty = roles["duty"]
        terms = roles["terms"]
        own_lse_base = Int64(staging[self._rank].toint()) + slot_offset + lse_offset

        # First the rows nothing waits for: this rank's partials for the heads of the ranks
        # across from its quad peers, to those peers, and the rows it exchanges with rank 8.
        row = warp_first
        while row < rows:
            batch_index = row // heads_per_rank
            local_head = row - batch_index * heads_per_rank
            self._push_rows(
                first,
                local_output,
                local_lse,
                staging,
                slot_offset,
                lse_offset,
                batch_index,
                local_head,
                total_heads,
                heads_per_rank,
                packs_per_head,
                input_stride_batch,
                input_stride_head,
                lane,
            )
            row += warp_stride
        self._quad_barrier(signals, roles["first_mask"])

        if cutlass.const_expr(roles["across"] is not None):
            across = roles["across"]
            partial_first = roles["partial"][0]
            partial_second = roles["partial"][1]
            sources = len(duty) + 1
            across_staging = staging[across] + slot_offset
            across_lse = self._staging_lse(across_staging, lse_offset)
            across_base = Int64(staging[across].toint()) + slot_offset
            row = warp_first
            while row < rows:
                batch_index = row // heads_per_rank
                local_head = row - batch_index * heads_per_rank
                # The rows for the quad peers' own heads travel while the partial forms.
                self._push_rows(
                    second,
                    local_output,
                    local_lse,
                    staging,
                    slot_offset,
                    lse_offset,
                    batch_index,
                    local_head,
                    total_heads,
                    heads_per_rank,
                    packs_per_head,
                    input_stride_batch,
                    input_stride_head,
                    lane,
                )
                head_row = Int64(batch_index) * Int64(total_heads) + Int64(local_head)
                across_row = head_row + Int64(across) * Int64(heads_per_rank)
                lane_address = Int64(local_lse.toint()) + across_row * Int64(4)
                for index in cutlass.range_constexpr(len(duty)):
                    if lane == Int32(index + 1):
                        lane_address = own_lse_base + (
                            head_row + Int64(duty[index]) * Int64(heads_per_rank)
                        ) * Int64(4)
                lane_lse = Float32(float("-inf"))
                if lane < Int32(sources):
                    lane_lse = ld_generic_f32(lane_address)
                    if not cute.math.isfinite(lane_lse):
                        lane_lse = Float32(float("-inf"))
                weights = cute.make_rmem_tensor((sources,), Float32)
                max_lse, weight_sum = self._lse_weights(
                    weights, sources, lane_lse, natural_log
                )
                inv_weight_sum = Float32(1.0) / fmax_f32(weight_sum, Float32(1.0e-10))
                # The partial's LSE is the log of the four ranks' summed weights.
                combined = Float32(float("-inf"))
                if weight_sum > Float32(0.0):
                    if natural_log != Int32(0):
                        combined = max_lse + cute.math.log(weight_sum, fastmath=False)
                    else:
                        combined = max_lse + cute.math.log2(weight_sum, fastmath=False)
                first_row = head_row + Int64(partial_first) * Int64(heads_per_rank)
                second_row = head_row + Int64(partial_second) * Int64(heads_per_rank)
                if lane == Int32(0):
                    cute.arch.store(across_lse + first_row, combined)
                row_addresses = cute.make_rmem_tensor((sources,), Int64)
                row_addresses[0] = (
                    local_output.toint()
                    + (
                        Int64(batch_index) * input_stride_batch
                        + (Int64(across) * Int64(heads_per_rank) + Int64(local_head))
                        * input_stride_head
                    )
                    * Int64(16)
                )
                for index in cutlass.range_constexpr(len(duty)):
                    row_addresses[index + 1] = _add_u64_opaque(
                        staging[self._rank].toint(),
                        slot_offset
                        + (head_row + Int64(duty[index]) * Int64(heads_per_rank))
                        * Int64(packs_per_head)
                        * Int64(16),
                    )
                for pack in cutlass.range(
                    lane,
                    packs_per_head,
                    Int32(32),
                    unroll=1,
                ):
                    accum = cute.make_rmem_tensor((8,), Float32)
                    for element in cutlass.range_constexpr(8):
                        accum[element] = Float32(0.0)
                    for index in cutlass.range_constexpr(sources):
                        normalized_weight = weights[index] * inv_weight_sum
                        if normalized_weight != Float32(0.0):
                            words = _ld_generic_v4_u32(
                                row_addresses[index] + Int64(pack) * Int64(16)
                            )
                            for pair in cutlass.range_constexpr(4):
                                lo, hi = self._unpack_pair(words[pair])
                                accum[pair * 2] = _fma_rn_f32(
                                    normalized_weight, lo, accum[pair * 2]
                                )
                                accum[pair * 2 + 1] = _fma_rn_f32(
                                    normalized_weight, hi, accum[pair * 2 + 1]
                                )
                    # Eight FP32 values: four into each of the destination's two groups.
                    st_global_v4_f32(
                        across_base
                        + (first_row * Int64(packs_per_head) + Int64(pack)) * Int64(16),
                        accum[0],
                        accum[1],
                        accum[2],
                        accum[3],
                    )
                    st_global_v4_f32(
                        across_base
                        + (second_row * Int64(packs_per_head) + Int64(pack)) * Int64(16),
                        accum[4],
                        accum[5],
                        accum[6],
                        accum[7],
                    )
                row += warp_stride
            self._quad_barrier(signals, roles["second_mask"])

        count = len(terms)
        row = warp_first
        while row < rows:
            batch_index = row // heads_per_rank
            local_head = row - batch_index * heads_per_rank
            global_head = Int32(self._rank) * heads_per_rank + local_head
            head_row = Int64(batch_index) * Int64(total_heads) + Int64(local_head)
            source_row = head_row + Int64(self._rank) * Int64(heads_per_rank)
            lane_address = Int64(local_lse.toint()) + source_row * Int64(4)
            for index in cutlass.range_constexpr(1, count):
                if lane == Int32(index):
                    lane_address = own_lse_base + (
                        head_row + Int64(terms[index][1]) * Int64(heads_per_rank)
                    ) * Int64(4)
            lane_lse = Float32(float("-inf"))
            if lane < Int32(count):
                lane_lse = ld_generic_f32(lane_address)
                if not cute.math.isfinite(lane_lse):
                    lane_lse = Float32(float("-inf"))
            weights = cute.make_rmem_tensor((count,), Float32)
            max_lse, weight_sum = self._lse_weights(weights, count, lane_lse, natural_log)
            inv_weight_sum = Float32(1.0) / fmax_f32(weight_sum, Float32(1.0e-10))
            local_base = (
                Int64(batch_index) * input_stride_batch
                + Int64(global_head) * input_stride_head
            )
            output_base = (
                Int64(batch_index) * output_stride_batch
                + Int64(local_head) * output_stride_head
            )
            row_addresses = cute.make_rmem_tensor((count + 1,), Int64)
            row_addresses[0] = local_output.toint() + local_base * Int64(16)
            for index in cutlass.range_constexpr(1, count):
                row_addresses[index] = _add_u64_opaque(
                    staging[self._rank].toint(),
                    slot_offset
                    + (head_row + Int64(terms[index][1]) * Int64(heads_per_rank))
                    * Int64(packs_per_head)
                    * Int64(16),
                )
            row_addresses[count] = row_addresses[count - 1]
            if cutlass.const_expr(terms[count - 1][0] == "partial"):
                row_addresses[count] = _add_u64_opaque(
                    staging[self._rank].toint(),
                    slot_offset
                    + (head_row + Int64(terms[count - 1][2]) * Int64(heads_per_rank))
                    * Int64(packs_per_head)
                    * Int64(16),
                )
            for pack in cutlass.range(
                lane,
                packs_per_head,
                Int32(32),
                unroll=1,
            ):
                accum = cute.make_rmem_tensor((8,), Float32)
                for element in cutlass.range_constexpr(8):
                    accum[element] = Float32(0.0)
                for index in cutlass.range_constexpr(count):
                    normalized_weight = weights[index] * inv_weight_sum
                    if normalized_weight != Float32(0.0):
                        if cutlass.const_expr(terms[index][0] == "partial"):
                            # The other quad's FP32 partial: four values in each group.
                            low = ld_global_v4_f32(
                                row_addresses[index] + Int64(pack) * Int64(16)
                            )
                            high = ld_global_v4_f32(
                                row_addresses[index + 1] + Int64(pack) * Int64(16)
                            )
                            for element in cutlass.range_constexpr(4):
                                accum[element] = _fma_rn_f32(
                                    normalized_weight, low[element], accum[element]
                                )
                                accum[element + 4] = _fma_rn_f32(
                                    normalized_weight, high[element], accum[element + 4]
                                )
                        else:
                            words = _ld_generic_v4_u32(
                                row_addresses[index] + Int64(pack) * Int64(16)
                            )
                            for pair in cutlass.range_constexpr(4):
                                lo, hi = self._unpack_pair(words[pair])
                                accum[pair * 2] = _fma_rn_f32(
                                    normalized_weight, lo, accum[pair * 2]
                                )
                                accum[pair * 2 + 1] = _fma_rn_f32(
                                    normalized_weight, hi, accum[pair * 2 + 1]
                                )
                result0 = self._pack_pair(accum[0], accum[1])
                result1 = self._pack_pair(accum[2], accum[3])
                result2 = self._pack_pair(accum[4], accum[5])
                result3 = self._pack_pair(accum[6], accum[7])
                st_global_v4_u32(
                    (output + output_base * Int64(4) + Int64(pack) * Int64(4)).toint(),
                    result0,
                    result1,
                    result2,
                    result3,
                )
            row += warp_stride

        if cutlass.const_expr(self._device_slot_selection):
            if Int32(tidx) == Int32(0):
                self_signal = signals[self._rank]
                _a2a_graph_epoch_arrive(
                    (self_signal + Int64(_GRAPH_EPOCH_INDEX)).toint(),
                    (self_signal + Int64(_GRAPH_ARRIVED_INDEX)).toint(),
                    Uint32(gdim),
                )


class _AllGatherHeadsLaunch(_DCPA2ABase):
    @cute.jit
    def __call__(
        self,
        local_input: cute.Pointer,
        output: cute.Pointer,
        staging0: cute.Pointer,
        staging1: cute.Pointer,
        staging2: cute.Pointer,
        staging3: cute.Pointer,
        staging4: cute.Pointer,
        staging5: cute.Pointer,
        staging6: cute.Pointer,
        staging7: cute.Pointer,
        staging8: cute.Pointer,
        staging9: cute.Pointer,
        staging10: cute.Pointer,
        staging11: cute.Pointer,
        staging12: cute.Pointer,
        staging13: cute.Pointer,
        staging14: cute.Pointer,
        staging15: cute.Pointer,
        signal0: cute.Pointer,
        signal1: cute.Pointer,
        signal2: cute.Pointer,
        signal3: cute.Pointer,
        signal4: cute.Pointer,
        signal5: cute.Pointer,
        signal6: cute.Pointer,
        signal7: cute.Pointer,
        signal8: cute.Pointer,
        signal9: cute.Pointer,
        signal10: cute.Pointer,
        signal11: cute.Pointer,
        signal12: cute.Pointer,
        signal13: cute.Pointer,
        signal14: cute.Pointer,
        signal15: cute.Pointer,
        batch: Int32,
        local_heads: Int32,
        packs_per_head: Int32,
        slot_delta_256b: Int32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            local_input,
            output,
            staging0,
            staging1,
            staging2,
            staging3,
            staging4,
            staging5,
            staging6,
            staging7,
            staging8,
            staging9,
            staging10,
            staging11,
            staging12,
            staging13,
            staging14,
            staging15,
            signal0,
            signal1,
            signal2,
            signal3,
            signal4,
            signal5,
            signal6,
            signal7,
            signal8,
            signal9,
            signal10,
            signal11,
            signal12,
            signal13,
            signal14,
            signal15,
            batch,
            local_heads,
            packs_per_head,
            slot_delta_256b,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self._threads, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        local_input: cute.Pointer,
        output: cute.Pointer,
        staging0: cute.Pointer,
        staging1: cute.Pointer,
        staging2: cute.Pointer,
        staging3: cute.Pointer,
        staging4: cute.Pointer,
        staging5: cute.Pointer,
        staging6: cute.Pointer,
        staging7: cute.Pointer,
        staging8: cute.Pointer,
        staging9: cute.Pointer,
        staging10: cute.Pointer,
        staging11: cute.Pointer,
        staging12: cute.Pointer,
        staging13: cute.Pointer,
        staging14: cute.Pointer,
        staging15: cute.Pointer,
        signal0: cute.Pointer,
        signal1: cute.Pointer,
        signal2: cute.Pointer,
        signal3: cute.Pointer,
        signal4: cute.Pointer,
        signal5: cute.Pointer,
        signal6: cute.Pointer,
        signal7: cute.Pointer,
        signal8: cute.Pointer,
        signal9: cute.Pointer,
        signal10: cute.Pointer,
        signal11: cute.Pointer,
        signal12: cute.Pointer,
        signal13: cute.Pointer,
        signal14: cute.Pointer,
        signal15: cute.Pointer,
        batch: Int32,
        local_heads: Int32,
        packs_per_head: Int32,
        slot_delta_256b: Int32,
    ) -> None:
        staging = (
            staging0,
            staging1,
            staging2,
            staging3,
            staging4,
            staging5,
            staging6,
            staging7,
            staging8,
            staging9,
            staging10,
            staging11,
            staging12,
            staging13,
            staging14,
            staging15,
        )
        signals = (
            signal0,
            signal1,
            signal2,
            signal3,
            signal4,
            signal5,
            signal6,
            signal7,
            signal8,
            signal9,
            signal10,
            signal11,
            signal12,
            signal13,
            signal14,
            signal15,
        )
        gdim, _, _ = cute.arch.grid_dim()
        self.gather(
            local_input,
            output,
            staging,
            signals,
            batch,
            local_heads,
            packs_per_head,
            slot_delta_256b,
            Int32(gdim),
        )

    @cute.jit
    def _gather_barrier(self, signals, lane_mask: int):
        """Per-CTA barrier with the peers of ``lane_mask``, then visibility of their pushes."""
        tidx, _, _ = cute.arch.thread_idx()
        if cutlass.const_expr(getattr(self, "_gather_acquire", False)):
            block_pair_barrier_acquire(
                signals,
                self_signal=signals[self._rank],
                rank=self._rank,
                world_size=self._world_size,
                max_blocks=_MAX_BLOCKS,
                lane_mask=lane_mask,
            )
        else:
            block_pair_barrier(
                signals,
                self_signal=signals[self._rank],
                rank=self._rank,
                world_size=self._world_size,
                max_blocks=_MAX_BLOCKS,
                lane_mask=lane_mask,
            )
            if Int32(tidx) == Int32(0):
                _membar_sys()
            cute.arch.sync_threads()

    @cute.jit
    def _gather_forward(
        self,
        pushes,
        local_input,
        staging,
        batch,
        local_packs,
        tiles_per_rank,
        warp_first,
        warp_stride,
        lane,
    ):
        """Write this CTA's tiles of every ``(source, child)`` of ``pushes`` into the child's staging."""
        tiles_per_batch = tiles_per_rank * Int32(self._world_size)
        tiles = batch * tiles_per_batch
        own_stage = self._staging_words(staging[self._rank])
        peers = Int64(self._world_size - 1)
        tile = warp_first
        while tile < tiles:
            batch_index = tile // tiles_per_batch
            batch_tile = tile - batch_index * tiles_per_batch
            source_rank = batch_tile // tiles_per_rank
            rank_tile = batch_tile - source_rank * tiles_per_rank
            pack = rank_tile * Int32(32) + lane
            if pack < local_packs:
                for source in cutlass.range_constexpr(self._world_size):
                    for child in cutlass.range_constexpr(self._world_size):
                        if cutlass.const_expr((source, child) in pushes):
                            if source_rank == Int32(source):
                                staged_pack = (
                                    Int64(batch_index) * peers
                                    + Int64(source if source < child else source - 1)
                                ) * Int64(local_packs) + Int64(pack)
                                if cutlass.const_expr(source == self._rank):
                                    source_pack = Int64(batch_index) * Int64(
                                        local_packs
                                    ) + Int64(pack)
                                    _copy_16b(
                                        local_input + source_pack * Int64(4),
                                        self._staging_words(staging[child])
                                        + staged_pack * Int64(4),
                                    )
                                else:
                                    mine_pack = (
                                        Int64(batch_index) * peers
                                        + Int64(
                                            source if source < self._rank else source - 1
                                        )
                                    ) * Int64(local_packs) + Int64(pack)
                                    _copy_16b(
                                        own_stage + mine_pack * Int64(4),
                                        self._staging_words(staging[child])
                                        + staged_pack * Int64(4),
                                    )
            tile += warp_stride

    @cute.jit
    def _gather_side_entry(
        self,
        local_input,
        output,
        staging,
        signals,
        batch,
        local_packs,
        tiles_per_rank,
        warp_first,
        warp_stride,
        lane,
    ):
        """Nine ranks on two sides of one link (``side_entry_gather_roles``).

        Same staging layout, tile-to-CTA mapping and output bytes as the flat push. A segment
        crosses between the sides once and reaches the ranks of the other side in two more
        phases; a CTA forwards exactly the tiles the receiving rank's CTA of the same index
        assembles or forwards, and every phase ends in a barrier with the ranks it exchanged
        tiles with.
        """
        first, second, third = side_entry_gather_roles(self._rank)
        self._gather_forward(
            first[0],
            local_input,
            staging,
            batch,
            local_packs,
            tiles_per_rank,
            warp_first,
            warp_stride,
            lane,
        )
        self._gather_barrier(signals, first[1])
        if cutlass.const_expr(len(second[0]) > 0):
            self._gather_forward(
                second[0],
                local_input,
                staging,
                batch,
                local_packs,
                tiles_per_rank,
                warp_first,
                warp_stride,
                lane,
            )
        if cutlass.const_expr(second[1] != 0):
            self._gather_barrier(signals, second[1])
        if cutlass.const_expr(len(third[0]) > 0):
            self._gather_forward(
                third[0],
                local_input,
                staging,
                batch,
                local_packs,
                tiles_per_rank,
                warp_first,
                warp_stride,
                lane,
            )
        if cutlass.const_expr(third[1] != 0):
            self._gather_barrier(signals, third[1])
        tiles_per_batch = tiles_per_rank * Int32(self._world_size)
        tiles = batch * tiles_per_batch
        own_stage = self._staging_words(staging[self._rank])
        peers = Int64(self._world_size - 1)
        tile = warp_first
        while tile < tiles:
            batch_index = tile // tiles_per_batch
            batch_tile = tile - batch_index * tiles_per_batch
            source_rank = batch_tile // tiles_per_rank
            rank_tile = batch_tile - source_rank * tiles_per_rank
            pack = rank_tile * Int32(32) + lane
            if pack < local_packs:
                source_pack = Int64(batch_index) * Int64(local_packs) + Int64(pack)
                output_pack = (
                    Int64(batch_index) * Int64(self._world_size) + Int64(source_rank)
                ) * Int64(local_packs) + Int64(pack)
                source_address = Int64((local_input + source_pack * Int64(4)).toint())
                for source in cutlass.range_constexpr(self._world_size):
                    if source_rank == Int32(source):
                        if cutlass.const_expr(source != self._rank):
                            staged_pack = (
                                Int64(batch_index) * peers
                                + Int64(source if source < self._rank else source - 1)
                            ) * Int64(local_packs) + Int64(pack)
                            source_address = Int64(
                                (own_stage + staged_pack * Int64(4)).toint()
                            )
                _copy_16b_addr(
                    source_address,
                    Int64((output + output_pack * Int64(4)).toint()),
                )
            tile += warp_stride

    @cute.jit
    def _gather_pairs(
        self,
        local_input,
        output,
        staging,
        signals,
        batch,
        local_packs,
        tiles_per_rank,
        warp_first,
        warp_stride,
        lane,
    ):
        """Nine ranks on four leaf pairs and a single rank (``pair_gather_roles``).

        Same staging layout, tile-to-CTA mapping and output bytes as the flat
        push. A segment enters a pair once and is forwarded inside it, so a CTA
        forwards exactly the tiles its partner's CTA of the same index assembles.
        """
        roles = pair_gather_roles(self._rank)
        direct, forwarded, partner = roles["direct"], roles["forwarded"], roles["partner"]
        first_mask = 0
        for peer in roles["first"]:
            first_mask |= 1 << peer
        tiles_per_batch = tiles_per_rank * Int32(self._world_size)
        tiles = batch * tiles_per_batch
        own_stage = self._staging_words(staging[self._rank])
        peers = Int64(self._world_size - 1)
        tile = warp_first
        while tile < tiles:
            batch_index = tile // tiles_per_batch
            batch_tile = tile - batch_index * tiles_per_batch
            source_rank = batch_tile // tiles_per_rank
            rank_tile = batch_tile - source_rank * tiles_per_rank
            pack = rank_tile * Int32(32) + lane
            if source_rank == Int32(self._rank) and pack < local_packs:
                source_pack = Int64(batch_index) * Int64(local_packs) + Int64(pack)
                for peer in cutlass.range_constexpr(self._world_size):
                    if cutlass.const_expr(peer in direct):
                        staged_pack = (
                            Int64(batch_index) * peers
                            + Int64(self._rank if self._rank < peer else self._rank - 1)
                        ) * Int64(local_packs) + Int64(pack)
                        _copy_16b(
                            local_input + source_pack * Int64(4),
                            self._staging_words(staging[peer]) + staged_pack * Int64(4),
                        )
            tile += warp_stride
        # The ranks that pushed to this one have pushed; rank 8 pairs with all.
        self._gather_barrier(signals, first_mask)
        if cutlass.const_expr(partner is not None):
            partner_stage = self._staging_words(staging[partner])
            tile = warp_first
            while tile < tiles:
                batch_index = tile // tiles_per_batch
                batch_tile = tile - batch_index * tiles_per_batch
                source_rank = batch_tile // tiles_per_rank
                rank_tile = batch_tile - source_rank * tiles_per_rank
                pack = rank_tile * Int32(32) + lane
                if pack < local_packs:
                    for source in cutlass.range_constexpr(self._world_size):
                        if cutlass.const_expr(source in forwarded):
                            if source_rank == Int32(source):
                                mine_pack = (
                                    Int64(batch_index) * peers
                                    + Int64(source if source < self._rank else source - 1)
                                ) * Int64(local_packs) + Int64(pack)
                                staged_pack = (
                                    Int64(batch_index) * peers
                                    + Int64(source if source < partner else source - 1)
                                ) * Int64(local_packs) + Int64(pack)
                                _copy_16b(
                                    own_stage + mine_pack * Int64(4),
                                    partner_stage + staged_pack * Int64(4),
                                )
                tile += warp_stride
            # The partner has forwarded what only it received.
            self._gather_barrier(signals, 1 << partner)
        tile = warp_first
        while tile < tiles:
            batch_index = tile // tiles_per_batch
            batch_tile = tile - batch_index * tiles_per_batch
            source_rank = batch_tile // tiles_per_rank
            rank_tile = batch_tile - source_rank * tiles_per_rank
            pack = rank_tile * Int32(32) + lane
            if pack < local_packs:
                source_pack = Int64(batch_index) * Int64(local_packs) + Int64(pack)
                output_pack = (
                    Int64(batch_index) * Int64(self._world_size) + Int64(source_rank)
                ) * Int64(local_packs) + Int64(pack)
                source_address = Int64((local_input + source_pack * Int64(4)).toint())
                for source in cutlass.range_constexpr(self._world_size):
                    if source_rank == Int32(source):
                        if cutlass.const_expr(source != self._rank):
                            staged_pack = (
                                Int64(batch_index) * peers
                                + Int64(source if source < self._rank else source - 1)
                            ) * Int64(local_packs) + Int64(pack)
                            source_address = Int64(
                                (own_stage + staged_pack * Int64(4)).toint()
                            )
                _copy_16b_addr(
                    source_address,
                    Int64((output + output_pack * Int64(4)).toint()),
                )
            tile += warp_stride

    @cute.jit
    def _gather_mcast(
        self,
        local_input,
        output,
        staging,
        batch,
        local_packs,
        gdim,
    ):
        """1-hop PEX88096 hardware PCIe multicast all_gather_heads for world 9.

        Each CTA ``bidx`` multicasts its strided subset of ``total_packs = batch * local_packs``
        into ``mcast_send + slot_off``, issues one 1-hop release multicast flag at
        ``DCP_FLAG_OFFSET + bidx * 16``, acquires all 8 peers' flags in local VRAM, and copies
        all 9 ranks' slices directly from local GDDR7 into ``output``. Uses a single process-wide
        monotonic generation counter at ``staging[11]`` across all DCP channel instances.
        """
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        mcast_state = Int64(staging[11].toint())
        gen = ld_relaxed_gpu_u32(mcast_state)
        slot_off = Int64(gen % Uint32(2)) * Int64(DCP_SLOT_BYTES)
        mcast_send = Int64(staging[9].toint()) + slot_off
        mcast_recv = Int64(staging[10].toint()) + slot_off
        expected_gen = gen + Uint32(2)

        total_packs = batch * local_packs
        stride = Int32(gdim) * Int32(self._threads)
        input_base = Int64(local_input.toint())
        output_base = Int64(output.toint())

        p = Int32(bidx) * Int32(self._threads) + Int32(tidx)
        while p < total_packs:
            v = ld_global_v4_u32(input_base + Int64(p) * Int64(16))
            st_relaxed_sys_global_v4_u32(
                mcast_send + Int64(p) * Int64(16), v[0], v[1], v[2], v[3]
            )
            p += stride

        cute.arch.sync_threads()
        flag_off = Int64(DCP_FLAG_OFFSET) + Int64(bidx) * Int64(16)
        if Int32(tidx) == Int32(0):
            st_release_sys_global_v4_u32(
                mcast_send + flag_off,
                expected_gen,
                expected_gen,
                expected_gen,
                expected_gen,
            )
        if Int32(tidx) < Int32(self._world_size) and Int32(tidx) != Int32(self._rank):
            peer_flag = (
                mcast_recv
                + Int64(tidx) * Int64(MCAST_GROUP_BYTES)
                + flag_off
            )
            w = ld_relaxed_sys_global_v4_u32(peer_flag)
            waiting = (
                (w[0] ^ expected_gen)
                | (w[1] ^ expected_gen)
                | (w[2] ^ expected_gen)
                | (w[3] ^ expected_gen)
            )
            while waiting != Uint32(0):
                w = ld_relaxed_sys_global_v4_u32(peer_flag)
                waiting = (
                    (w[0] ^ expected_gen)
                    | (w[1] ^ expected_gen)
                    | (w[2] ^ expected_gen)
                    | (w[3] ^ expected_gen)
                )
            ld_acquire_sys_global_v4_u32(peer_flag)
        cute.arch.sync_threads()

        for peer in cutlass.range_constexpr(self._world_size):
            p = Int32(bidx) * Int32(self._threads) + Int32(tidx)
            while p < total_packs:
                batch_index = p // local_packs
                pack = p - batch_index * local_packs
                output_pack = (
                    Int64(batch_index) * Int64(self._world_size) + Int64(peer)
                ) * Int64(local_packs) + Int64(pack)
                if cutlass.const_expr(peer == self._rank):
                    src_addr = input_base + Int64(p) * Int64(16)
                else:
                    src_addr = (
                        mcast_recv
                        + Int64(peer) * Int64(MCAST_GROUP_BYTES)
                        + Int64(p) * Int64(16)
                    )
                _copy_16b_addr(src_addr, output_base + output_pack * Int64(16))
                p += stride

        cute.arch.sync_threads()
        if Int32(tidx) == Int32(0):
            _a2a_graph_epoch_arrive(
                mcast_state,
                mcast_state + Int64(4),
                Uint32(gdim),
            )

    @cute.jit
    def gather(
        self,
        local_input,
        output,
        staging,
        signals,
        batch,
        local_heads,
        packs_per_head,
        slot_delta_256b,
        gdim,
    ):
        local_packs = local_heads * packs_per_head
        if cutlass.const_expr(
            getattr(self, "_gather_routes", None) == "mcast"
            and self._world_size == 9
        ):
            self._gather_mcast(
                local_input,
                output,
                staging,
                batch,
                local_packs,
                gdim,
            )
            return
        (
            staging0,
            staging1,
            staging2,
            staging3,
            staging4,
            staging5,
            staging6,
            staging7,
            staging8,
            staging9,
            staging10,
            staging11,
            staging12,
            staging13,
            staging14,
            staging15,
        ) = staging
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self._device_slot_selection):
            generation = ld_relaxed_gpu_u32(
                (signals[self._rank] + Int64(_GRAPH_EPOCH_INDEX)).toint()
            )
            slot = generation % Uint32(2)
            slot_offset = Int64(slot) * Int64(slot_delta_256b) * Int64(_SLOT_ALIGNMENT)
            staging = (
                staging0 + slot_offset,
                staging1 + slot_offset,
                staging2 + slot_offset,
                staging3 + slot_offset,
                staging4 + slot_offset,
                staging5 + slot_offset,
                staging6 + slot_offset,
                staging7 + slot_offset,
                staging8 + slot_offset,
                staging9 + slot_offset,
                staging10 + slot_offset,
                staging11 + slot_offset,
                staging12 + slot_offset,
                staging13 + slot_offset,
                staging14 + slot_offset,
                staging15 + slot_offset,
            )
        lane = Int32(tidx) % Int32(32)
        warp_first = Int32(bidx) * Int32(self._warps_per_block) + Int32(tidx) // Int32(
            32
        )
        warp_stride = Int32(gdim) * Int32(self._warps_per_block)
        tiles_per_rank = (local_packs + Int32(31)) // Int32(32)
        if cutlass.const_expr(self._world_size == 2):
            tiles = batch * tiles_per_rank
            tile = warp_first
            while tile < tiles:
                batch_index = tile // tiles_per_rank
                pack = (tile - batch_index * tiles_per_rank) * Int32(32) + lane
                if pack < local_packs:
                    source_pack = Int64(batch_index) * Int64(local_packs) + Int64(pack)
                    output_pack = (
                        Int64(batch_index) * Int64(2) + Int64(self._rank)
                    ) * Int64(local_packs) + Int64(pack)
                    values = ld_global_v4_u32(
                        (local_input + source_pack * Int64(4)).toint()
                    )
                    st_global_v4_u32(
                        (
                            self._staging_words(staging[1 - self._rank])
                            + source_pack * Int64(4)
                        ).toint(),
                        *values,
                    )
                    st_global_v4_u32((output + output_pack * Int64(4)).toint(), *values)
                tile += warp_stride
            if cutlass.const_expr(getattr(self, "_gather_acquire", False)):
                block_pair_barrier_acquire(
                    signals,
                    self_signal=signals[self._rank],
                    rank=self._rank,
                    world_size=self._world_size,
                    max_blocks=_MAX_BLOCKS,
                )
            else:
                block_pair_barrier(
                    signals,
                    self_signal=signals[self._rank],
                    rank=self._rank,
                    world_size=self._world_size,
                    max_blocks=_MAX_BLOCKS,
                )
                if Int32(tidx) == Int32(0):
                    _membar_sys()
                cute.arch.sync_threads()
            tile = warp_first
            while tile < tiles:
                batch_index = tile // tiles_per_rank
                pack = (tile - batch_index * tiles_per_rank) * Int32(32) + lane
                if pack < local_packs:
                    source_pack = Int64(batch_index) * Int64(local_packs) + Int64(pack)
                    output_pack = (
                        Int64(batch_index) * Int64(2) + Int64(1 - self._rank)
                    ) * Int64(local_packs) + Int64(pack)
                    _copy_16b(
                        self._staging_words(staging[self._rank])
                        + source_pack * Int64(4),
                        output + output_pack * Int64(4),
                    )
                tile += warp_stride
        else:
            if cutlass.const_expr(
                getattr(self, "_gather_routes", None) == "side-entry"
                and self._world_size == 9
            ):
                self._gather_side_entry(
                    local_input,
                    output,
                    staging,
                    signals,
                    batch,
                    local_packs,
                    tiles_per_rank,
                    warp_first,
                    warp_stride,
                    lane,
                )
            elif cutlass.const_expr(
                getattr(self, "_gather_island", False) and self._world_size == 9
            ):
                self._gather_pairs(
                    local_input,
                    output,
                    staging,
                    signals,
                    batch,
                    local_packs,
                    tiles_per_rank,
                    warp_first,
                    warp_stride,
                    lane,
                )
            elif cutlass.const_expr(getattr(self, "_gather_island", False)):
                # Two-island topology (ranks [0, W/2) and [W/2, W) behind two PCIe
                # switches whose uplinks are shared by the island): each segment
                # crosses the uplink ONCE, to the partner rank (rank ^ W/2), which
                # forwards it to its island peers. Same staging layout, tile-to-CTA
                # mapping and output assembly as the flat push below.
                tiles_per_batch = tiles_per_rank * Int32(self._world_size)
                tiles = batch * tiles_per_batch
                own_stage = self._staging_words(staging[self._rank])
                peers = Int64(self._world_size - 1)
                half = self._world_size // 2
                partner = self._rank ^ half
                island_first = (self._rank // half) * half
                tile = warp_first
                while tile < tiles:
                    batch_index = tile // tiles_per_batch
                    batch_tile = tile - batch_index * tiles_per_batch
                    source_rank = batch_tile // tiles_per_rank
                    rank_tile = batch_tile - source_rank * tiles_per_rank
                    pack = rank_tile * Int32(32) + lane
                    if source_rank == Int32(self._rank) and pack < local_packs:
                        source_pack = Int64(batch_index) * Int64(local_packs) + Int64(
                            pack
                        )
                        for peer in cutlass.range_constexpr(self._world_size):
                            if cutlass.const_expr(
                                peer != self._rank
                                and (peer == partner or peer // half == self._rank // half)
                            ):
                                staged_pack = (
                                    Int64(batch_index) * peers
                                    + Int64(
                                        self._rank if self._rank < peer else self._rank - 1
                                    )
                                ) * Int64(local_packs) + Int64(pack)
                                _copy_16b(
                                    local_input + source_pack * Int64(4),
                                    self._staging_words(staging[peer])
                                    + staged_pack * Int64(4),
                                )
                    tile += warp_stride
                # Partner only: its segments are in our staging before we forward them.
                if cutlass.const_expr(getattr(self, "_gather_acquire", False)):
                    block_pair_barrier_acquire(
                        signals,
                        self_signal=signals[self._rank],
                        rank=self._rank,
                        world_size=self._world_size,
                        max_blocks=_MAX_BLOCKS,
                        lane_first=partner,
                        lane_count=1,
                    )
                else:
                    block_pair_barrier(
                        signals,
                        self_signal=signals[self._rank],
                        rank=self._rank,
                        world_size=self._world_size,
                        max_blocks=_MAX_BLOCKS,
                        lane_first=partner,
                        lane_count=1,
                    )
                    if Int32(tidx) == Int32(0):
                        _membar_sys()
                    cute.arch.sync_threads()
                tile = warp_first
                while tile < tiles:
                    batch_index = tile // tiles_per_batch
                    batch_tile = tile - batch_index * tiles_per_batch
                    source_rank = batch_tile // tiles_per_rank
                    rank_tile = batch_tile - source_rank * tiles_per_rank
                    pack = rank_tile * Int32(32) + lane
                    if source_rank == Int32(partner) and pack < local_packs:
                        mine_pack = (
                            Int64(batch_index) * peers
                            + Int64(partner if partner < self._rank else partner - 1)
                        ) * Int64(local_packs) + Int64(pack)
                        for peer in cutlass.range_constexpr(self._world_size):
                            if cutlass.const_expr(
                                peer != self._rank and peer // half == self._rank // half
                            ):
                                staged_pack = (
                                    Int64(batch_index) * peers
                                    + Int64(partner if partner < peer else partner - 1)
                                ) * Int64(local_packs) + Int64(pack)
                                _copy_16b(
                                    own_stage + mine_pack * Int64(4),
                                    self._staging_words(staging[peer])
                                    + staged_pack * Int64(4),
                                )
                    tile += warp_stride
                # Island only: local peers' own + forwarded segments have landed.
                if cutlass.const_expr(getattr(self, "_gather_acquire", False)):
                    block_pair_barrier_acquire(
                        signals,
                        self_signal=signals[self._rank],
                        rank=self._rank,
                        world_size=self._world_size,
                        max_blocks=_MAX_BLOCKS,
                        lane_first=island_first,
                        lane_count=half,
                    )
                else:
                    block_pair_barrier(
                        signals,
                        self_signal=signals[self._rank],
                        rank=self._rank,
                        world_size=self._world_size,
                        max_blocks=_MAX_BLOCKS,
                        lane_first=island_first,
                        lane_count=half,
                    )
                    if Int32(tidx) == Int32(0):
                        _membar_sys()
                    cute.arch.sync_threads()
                tile = warp_first
                while tile < tiles:
                    batch_index = tile // tiles_per_batch
                    batch_tile = tile - batch_index * tiles_per_batch
                    source_rank = batch_tile // tiles_per_rank
                    rank_tile = batch_tile - source_rank * tiles_per_rank
                    pack = rank_tile * Int32(32) + lane
                    if pack < local_packs:
                        source_pack = Int64(batch_index) * Int64(local_packs) + Int64(
                            pack
                        )
                        output_pack = (
                            Int64(batch_index) * Int64(self._world_size)
                            + Int64(source_rank)
                        ) * Int64(local_packs) + Int64(pack)
                        source_address = Int64(
                            (local_input + source_pack * Int64(4)).toint()
                        )
                        for source in cutlass.range_constexpr(self._world_size):
                            if source_rank == Int32(source):
                                if cutlass.const_expr(source != self._rank):
                                    staged_pack = (
                                        Int64(batch_index) * peers
                                        + Int64(
                                            source if source < self._rank else source - 1
                                        )
                                    ) * Int64(local_packs) + Int64(pack)
                                    source_address = Int64(
                                        (own_stage + staged_pack * Int64(4)).toint()
                                    )
                        _copy_16b_addr(
                            source_address,
                            Int64((output + output_pack * Int64(4)).toint()),
                        )
                    tile += warp_stride
            else:
                tiles_per_batch = tiles_per_rank * Int32(self._world_size)
                tiles = batch * tiles_per_batch
                # Every rank pushes its segments into each peer's staging and reads only
                # its own memory after the barrier, so PCIe carries posted writes and no
                # peer reads. Staging holds the peers' segments in rank order without the
                # receiver's own.
                own_stage = self._staging_words(staging[self._rank])
                peers = Int64(self._world_size - 1)

                # Assign complete 512-byte segments to warps, independently of head
                # boundaries. Each rank stages and reads the same CTA's segments.
                tile = warp_first
                while tile < tiles:
                    batch_index = tile // tiles_per_batch
                    batch_tile = tile - batch_index * tiles_per_batch
                    source_rank = batch_tile // tiles_per_rank
                    rank_tile = batch_tile - source_rank * tiles_per_rank
                    pack = rank_tile * Int32(32) + lane
                    if source_rank == Int32(self._rank) and pack < local_packs:
                        source_pack = Int64(batch_index) * Int64(local_packs) + Int64(pack)
                        for peer in cutlass.range_constexpr(self._world_size):
                            if cutlass.const_expr(peer != self._rank):
                                staged_pack = (
                                    Int64(batch_index) * peers
                                    + Int64(
                                        self._rank if self._rank < peer else self._rank - 1
                                    )
                                ) * Int64(local_packs) + Int64(pack)
                                _copy_16b(
                                    local_input + source_pack * Int64(4),
                                    self._staging_words(staging[peer])
                                    + staged_pack * Int64(4),
                                )
                    tile += warp_stride

                if cutlass.const_expr(getattr(self, "_gather_acquire", False)):
                    # Peer flags are polled with ld.acquire.sys inside the barrier.
                    block_pair_barrier_acquire(
                        signals,
                        self_signal=signals[self._rank],
                        rank=self._rank,
                        world_size=self._world_size,
                        max_blocks=_MAX_BLOCKS,
                    )
                else:
                    block_pair_barrier(
                        signals,
                        self_signal=signals[self._rank],
                        rank=self._rank,
                        world_size=self._world_size,
                        max_blocks=_MAX_BLOCKS,
                    )
                    # Acquire the peers' pushed segments before reading them locally.
                    if Int32(tidx) == Int32(0):
                        _membar_sys()
                    cute.arch.sync_threads()

                tile = warp_first
                while tile < tiles:
                    batch_index = tile // tiles_per_batch
                    batch_tile = tile - batch_index * tiles_per_batch
                    source_rank = batch_tile // tiles_per_rank
                    rank_tile = batch_tile - source_rank * tiles_per_rank
                    pack = rank_tile * Int32(32) + lane
                    if pack < local_packs:
                        source_pack = Int64(batch_index) * Int64(local_packs) + Int64(pack)
                        output_pack = (
                            Int64(batch_index) * Int64(self._world_size)
                            + Int64(source_rank)
                        ) * Int64(local_packs) + Int64(pack)
                        source_address = Int64(
                            (local_input + source_pack * Int64(4)).toint()
                        )
                        for source in cutlass.range_constexpr(self._world_size):
                            if source_rank == Int32(source):
                                if cutlass.const_expr(source != self._rank):
                                    staged_pack = (
                                        Int64(batch_index) * peers
                                        + Int64(
                                            source if source < self._rank else source - 1
                                        )
                                    ) * Int64(local_packs) + Int64(pack)
                                    source_address = Int64(
                                        (own_stage + staged_pack * Int64(4)).toint()
                                    )
                        _copy_16b_addr(
                            source_address,
                            Int64((output + output_pack * Int64(4)).toint()),
                        )
                    tile += warp_stride

        if cutlass.const_expr(self._device_slot_selection):
            if Int32(tidx) == Int32(0):
                self_signal = signals[self._rank]
                _a2a_graph_epoch_arrive(
                    (self_signal + Int64(_GRAPH_EPOCH_INDEX)).toint(),
                    (self_signal + Int64(_GRAPH_ARRIVED_INDEX)).toint(),
                    Uint32(gdim),
                )


class _AllGatherPairLaunch(_DCPA2ABase):
    def __init__(
        self,
        world_size: int,
        rank: int,
        threads: int,
        device_slot_selection: bool,
        kimi_topk: bool,
        push: bool = False,
        side_entry: bool = False,
        mcast: bool = False,
    ) -> None:
        super().__init__(world_size, rank, threads, device_slot_selection)
        self._kimi_topk = bool(kimi_topk)
        self._push = bool(push)
        self._mcast = bool(mcast) and bool(push) and int(world_size) == 9
        self._pair_acquire = world_size == 9 and kimi_topk and push and side_entry and not self._mcast
        if self._pair_acquire:
            index = PAIR_PUSH_ORDER.index(rank)
            self._push_peers = PAIR_PUSH_ORDER[index + 1:] + PAIR_PUSH_ORDER[:index]
        else:
            self._push_peers = tuple(peer for peer in range(world_size) if peer != rank)

    @cute.jit
    def __call__(
        self,
        local_first: cute.Pointer,
        local_second: cute.Pointer,
        correction_bias: cute.Pointer,
        output_first: cute.Pointer,
        output_second: cute.Pointer,
        output_ids: cute.Pointer,
        staging0: cute.Pointer,
        staging1: cute.Pointer,
        staging2: cute.Pointer,
        staging3: cute.Pointer,
        staging4: cute.Pointer,
        staging5: cute.Pointer,
        staging6: cute.Pointer,
        staging7: cute.Pointer,
        staging8: cute.Pointer,
        staging9: cute.Pointer,
        staging10: cute.Pointer,
        staging11: cute.Pointer,
        staging12: cute.Pointer,
        staging13: cute.Pointer,
        staging14: cute.Pointer,
        staging15: cute.Pointer,
        signal0: cute.Pointer,
        signal1: cute.Pointer,
        signal2: cute.Pointer,
        signal3: cute.Pointer,
        signal4: cute.Pointer,
        signal5: cute.Pointer,
        signal6: cute.Pointer,
        signal7: cute.Pointer,
        signal8: cute.Pointer,
        signal9: cute.Pointer,
        signal10: cute.Pointer,
        signal11: cute.Pointer,
        signal12: cute.Pointer,
        signal13: cute.Pointer,
        signal14: cute.Pointer,
        signal15: cute.Pointer,
        batch: Int32,
        first_packs: Int32,
        second_packs: Int32,
        slot_delta_256b: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            local_first,
            local_second,
            correction_bias,
            output_first,
            output_second,
            output_ids,
            staging0,
            staging1,
            staging2,
            staging3,
            staging4,
            staging5,
            staging6,
            staging7,
            staging8,
            staging9,
            staging10,
            staging11,
            staging12,
            staging13,
            staging14,
            staging15,
            signal0,
            signal1,
            signal2,
            signal3,
            signal4,
            signal5,
            signal6,
            signal7,
            signal8,
            signal9,
            signal10,
            signal11,
            signal12,
            signal13,
            signal14,
            signal15,
            batch,
            first_packs,
            second_packs,
            slot_delta_256b,
        ).launch(
            grid=(batch if self._push else 1, 1, 1),
            block=(self._threads, 1, 1),
            max_number_threads=(512, 1, 1),
            min_blocks_per_mp=1,
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        local_first: cute.Pointer,
        local_second: cute.Pointer,
        correction_bias: cute.Pointer,
        output_first: cute.Pointer,
        output_second: cute.Pointer,
        output_ids: cute.Pointer,
        staging0: cute.Pointer,
        staging1: cute.Pointer,
        staging2: cute.Pointer,
        staging3: cute.Pointer,
        staging4: cute.Pointer,
        staging5: cute.Pointer,
        staging6: cute.Pointer,
        staging7: cute.Pointer,
        staging8: cute.Pointer,
        staging9: cute.Pointer,
        staging10: cute.Pointer,
        staging11: cute.Pointer,
        staging12: cute.Pointer,
        staging13: cute.Pointer,
        staging14: cute.Pointer,
        staging15: cute.Pointer,
        signal0: cute.Pointer,
        signal1: cute.Pointer,
        signal2: cute.Pointer,
        signal3: cute.Pointer,
        signal4: cute.Pointer,
        signal5: cute.Pointer,
        signal6: cute.Pointer,
        signal7: cute.Pointer,
        signal8: cute.Pointer,
        signal9: cute.Pointer,
        signal10: cute.Pointer,
        signal11: cute.Pointer,
        signal12: cute.Pointer,
        signal13: cute.Pointer,
        signal14: cute.Pointer,
        signal15: cute.Pointer,
        batch: Int32,
        first_packs: Int32,
        second_packs: Int32,
        slot_delta_256b: Int32,
    ) -> None:
        staging = (
            staging0,
            staging1,
            staging2,
            staging3,
            staging4,
            staging5,
            staging6,
            staging7,
            staging8,
            staging9,
            staging10,
            staging11,
            staging12,
            staging13,
            staging14,
            staging15,
        )
        signals = (
            signal0,
            signal1,
            signal2,
            signal3,
            signal4,
            signal5,
            signal6,
            signal7,
            signal8,
            signal9,
            signal10,
            signal11,
            signal12,
            signal13,
            signal14,
            signal15,
        )
        tidx, _, _ = cute.arch.thread_idx()
        if cutlass.const_expr(self._push):
            push_row_index, _, _ = cute.arch.block_idx()
            push_row = Int32(push_row_index)
        slot_offset = Int64(0)
        mcast_recv = Int64(0)
        mcast_state = Int64(0)
        if cutlass.const_expr(self._mcast):
            mcast_state = Int64(staging[11].toint())
            mcast_gen = ld_relaxed_gpu_u32(mcast_state)
            mcast_slot_off = Int64(mcast_gen % Uint32(2)) * Int64(DCP_SLOT_BYTES)
            mcast_send = Int64(staging[9].toint()) + mcast_slot_off
            mcast_recv = Int64(staging[10].toint()) + mcast_slot_off
            self._push_exchange_mcast(
                local_first,
                local_second,
                output_first,
                output_second,
                mcast_send,
                mcast_recv,
                mcast_gen + Uint32(2),
                first_packs,
                second_packs,
            )
        elif cutlass.const_expr(self._device_slot_selection):
            generation = ld_relaxed_gpu_u32(
                (signals[self._rank] + Int64(_GRAPH_EPOCH_INDEX)).toint()
            )
            slot = generation % Uint32(2)
            slot_offset = Int64(slot) * Int64(slot_delta_256b) * Int64(_SLOT_ALIGNMENT)
        combined_packs = first_packs + second_packs
        if cutlass.const_expr(self._mcast):
            pass
        elif cutlass.const_expr(self._push):
            self._push_exchange(
                local_first,
                local_second,
                output_first,
                output_second,
                staging,
                signals,
                slot_offset,
                first_packs,
                second_packs,
            )
        else:
            local_stage = self._staging_words(staging[self._rank] + slot_offset)

            linear = Int32(tidx)
            while linear < batch * first_packs:
                batch_index = linear // first_packs
                pack = linear - batch_index * first_packs
                _copy_16b(
                    local_first + Int64(linear) * Int64(4),
                    local_stage
                    + (Int64(batch_index) * Int64(combined_packs) + Int64(pack)) * Int64(4),
                )
                linear += Int32(self._threads)
            linear = Int32(tidx)
            while linear < batch * second_packs:
                batch_index = linear // second_packs
                pack = linear - batch_index * second_packs
                _copy_16b(
                    local_second + Int64(linear) * Int64(4),
                    local_stage
                    + (
                        Int64(batch_index) * Int64(combined_packs)
                        + Int64(first_packs)
                        + Int64(pack)
                    )
                    * Int64(4),
                )
                linear += Int32(self._threads)

            block_pair_barrier(
                signals,
                self_signal=signals[self._rank],
                rank=self._rank,
                world_size=self._world_size,
                max_blocks=_MAX_BLOCKS,
            )

            first_output_packs = batch * Int32(self._world_size) * first_packs
            linear = Int32(tidx)
            while linear < first_output_packs:
                batch_index = linear // (Int32(self._world_size) * first_packs)
                row_pack = linear - (batch_index * Int32(self._world_size) * first_packs)
                source_rank = row_pack // first_packs
                pack = row_pack - source_rank * first_packs
                # Default to this rank's own slice so the address is always
                # mappable; the chain below always overwrites it, because
                # source_rank is derived from row_pack and is in range.
                source_address = Int64(
                    (
                        local_first
                        + (Int64(batch_index) * Int64(first_packs) + Int64(pack)) * Int64(4)
                    ).toint()
                )
                for source in cutlass.range_constexpr(self._world_size):
                    if source_rank == Int32(source):
                        if cutlass.const_expr(source == self._rank):
                            source_words = local_first
                            source_base = Int64(batch_index) * Int64(first_packs)
                        else:
                            source_words = self._staging_words(
                                staging[source] + slot_offset
                            )
                            source_base = Int64(batch_index) * Int64(combined_packs)
                        source_address = Int64(
                            (source_words + (source_base + Int64(pack)) * Int64(4)).toint()
                        )
                _copy_16b_addr(
                    source_address,
                    Int64((output_first + Int64(linear) * Int64(4)).toint()),
                )
                linear += Int32(self._threads)

            if cutlass.const_expr(not self._kimi_topk):
                second_output_packs = batch * Int32(self._world_size) * second_packs
                linear = Int32(tidx)
                while linear < second_output_packs:
                    batch_index = linear // (Int32(self._world_size) * second_packs)
                    row_pack = linear - (
                        batch_index * Int32(self._world_size) * second_packs
                    )
                    source_rank = row_pack // second_packs
                    pack = row_pack - source_rank * second_packs
                    source_address = Int64(
                        (
                            local_second
                            + (Int64(batch_index) * Int64(second_packs) + Int64(pack))
                            * Int64(4)
                        ).toint()
                    )
                    for source in cutlass.range_constexpr(self._world_size):
                        if source_rank == Int32(source):
                            if cutlass.const_expr(source == self._rank):
                                source_words = local_second
                                source_base = Int64(batch_index) * Int64(second_packs)
                            else:
                                source_words = self._staging_words(
                                    staging[source] + slot_offset
                                )
                                source_base = Int64(batch_index) * Int64(
                                    combined_packs
                                ) + Int64(first_packs)
                            source_address = Int64(
                                (
                                    source_words + (source_base + Int64(pack)) * Int64(4)
                                ).toint()
                            )
                    _copy_16b_addr(
                        source_address,
                        Int64((output_second + Int64(linear) * Int64(4)).toint()),
                    )
                    linear += Int32(self._threads)
        if cutlass.const_expr(self._kimi_topk):
            smem_alloc = cutlass.utils.SmemAllocator()

            @cute.struct
            class SharedStorage:
                selection_scores: cute.struct.Align[
                    cute.struct.MemRange[Float32, 896], 16
                ]
                unbiased_scores: cute.struct.Align[
                    cute.struct.MemRange[Float32, 896], 16
                ]
                # The 64 survivors of the warp-local rounds, as packed keys.
                reduce_keys: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Uint64, 64], 16
                ]

            storage = smem_alloc.allocate(SharedStorage)
            selection_scores = storage.selection_scores.get_tensor(
                cute.make_layout((896,), stride=(1,))
            )
            unbiased_scores = storage.unbiased_scores.get_tensor(
                cute.make_layout((896,), stride=(1,))
            )
            reduce_keys = storage.reduce_keys.get_tensor(
                cute.make_layout((64,), stride=(1,))
            )

            # Pull the 3,584-byte router row in 16-byte packs. This uses 224
            # peer transactions instead of 896 scalar transactions; PCIe
            # transaction count dominates router-row transfer time.
            router_pack = Int32(tidx)
            router_packs_total = Int32(self._world_size) * second_packs
            # Padded worlds gather more than 896 logits; the padding follows
            # the last valid expert in rank-major order.
            if router_packs_total > Int32(_KIMI_ROUTER_PACKS):
                router_packs_total = Int32(_KIMI_ROUTER_PACKS)
            while router_pack < router_packs_total:
                source_rank = router_pack // second_packs
                pack = router_pack - source_rank * second_packs
                if cutlass.const_expr(self._push):
                    source_address = Int64(
                        (
                            local_second
                            + (Int64(push_row) * Int64(second_packs) + Int64(pack))
                            * Int64(4)
                        ).toint()
                    )
                else:
                    source_address = Int64(
                        (local_second + Int64(pack) * Int64(4)).toint()
                    )
                for source in cutlass.range_constexpr(self._world_size):
                    if source_rank == Int32(source):
                        if cutlass.const_expr(source == self._rank):
                            source_words = local_second
                            if cutlass.const_expr(self._push):
                                source_base = Int64(push_row) * Int64(second_packs)
                            else:
                                source_base = Int64(0)
                            source_address = Int64(
                                (
                                    source_words + (source_base + Int64(pack)) * Int64(4)
                                ).toint()
                            )
                        elif cutlass.const_expr(self._mcast):
                            source_address = (
                                mcast_recv
                                + Int64(source) * Int64(MCAST_GROUP_BYTES)
                                + (
                                    Int64(push_row) * Int64(first_packs + second_packs)
                                    + Int64(first_packs)
                                    + Int64(pack)
                                )
                                * Int64(16)
                            )
                        elif cutlass.const_expr(self._push):
                            # Pushed rows live in this rank's own staging:
                            # [row][source slot (peers only)][first|second].
                            source_words = self._staging_words(
                                staging[self._rank] + slot_offset
                            )
                            source_base = (
                                Int64(push_row) * Int64(self._world_size - 1)
                                + Int64(source if source < self._rank else source - 1)
                            ) * Int64(first_packs + second_packs) + Int64(first_packs)
                            source_address = Int64(
                                (
                                    source_words + (source_base + Int64(pack)) * Int64(4)
                                ).toint()
                            )
                        else:
                            source_words = self._staging_words(
                                staging[source] + slot_offset
                            )
                            source_base = Int64(first_packs)
                            source_address = Int64(
                                (
                                    source_words + (source_base + Int64(pack)) * Int64(4)
                                ).toint()
                            )
                word0, word1, word2, word3 = ld_global_v4_u32(source_address)
                # router_pack counts packs in rank-major order, so multiplying
                # it by four yields the first global expert index in the pack
                # for every supported world size.
                base_expert = router_pack * Int32(4)
                selection_scores[base_expert] = u32_as_f32(word0)
                selection_scores[base_expert + Int32(1)] = u32_as_f32(word1)
                selection_scores[base_expert + Int32(2)] = u32_as_f32(word2)
                selection_scores[base_expert + Int32(3)] = u32_as_f32(word3)
                router_pack += Int32(self._threads)
            cute.arch.sync_threads()

            expert = Int32(tidx)
            while expert < Int32(896):
                router_value = selection_scores[expert]
                bias = cute.arch.load(correction_bias + Int64(expert), Float32)
                unbiased = Float32(0.0)
                selection = Float32(float("-inf"))
                if cutlass.const_expr(
                    self._world_size in _KIMI_TOPK16_ARITHMETIC_WORLDS
                ):
                    # Statement for statement the scores of _KimiTopK16Launch.
                    unbiased = Float32(1.0) / (
                        Float32(1.0) + cute.math.exp(-router_value, fastmath=True)
                    )
                    if not cute.math.isfinite(unbiased):
                        unbiased = Float32(0.0)
                    selection = unbiased + bias
                    if not cute.math.isfinite(selection):
                        if selection > Float32(0.0):
                            selection = Float32(float("inf"))
                        else:
                            selection = Float32(float("-inf"))
                    if selection == Float32(0.0):
                        selection = Float32(0.0)
                else:
                    if cute.math.isfinite(router_value) and cute.math.isfinite(bias):
                        unbiased = Float32(0.5) * cute.math.tanh(
                            Float32(0.5) * router_value, fastmath=False
                        ) + Float32(0.5)
                        selection = unbiased + bias
                        if selection == Float32(0.0):
                            selection = Float32(0.0)
                selection_scores[expert] = selection
                unbiased_scores[expert] = unbiased
                expert += Int32(self._threads)
            cute.arch.sync_threads()

            # Two-level top-16 over packed (score, expert) keys. Four warps each
            # reduce 256 experts held in registers (8 per lane); warp 0 then
            # merges the 64 survivors.
            # A round costs one warp reduction -- two instructions -- because the
            # tie-break lives in the key rather than in a second comparison.
            lane = Int32(tidx) % Int32(32)
            warp = Int32(tidx) // Int32(32)
            lane_key = cutlass.Uint64(0)
            keys = cute.make_rmem_tensor((8,), cutlass.Uint64)
            if warp < Int32(4):
                for item in cutlass.range_constexpr(8):
                    expert_id = warp * Int32(256) + Int32(item * 32) + lane
                    value = Float32(_KIMI_NEG_INF)
                    if expert_id < Int32(896):
                        value = selection_scores[expert_id]
                    keys[item] = _kimi_pack_key(value, expert_id)
                _kimi_sort_desc(keys, 8)
                previous = cutlass.Uint64(0)
                for selected in cutlass.range_constexpr(16):
                    if cutlass.const_expr(selected > 0):
                        # Hold the head before the shift overwrites it, so
                        # every element selects on the same condition.
                        head = keys[0]
                        tail_key = _kimi_pack_key(
                            Float32(_KIMI_NEG_INF), _kimi_key_expert(keys[7])
                        )
                        for item in cutlass.range_constexpr(7):
                            keys[item] = _select_if_eq_u64(
                                previous, head, keys[item + 1], keys[item]
                            )
                        keys[7] = _select_if_eq_u64(previous, head, tail_key, keys[7])
                    previous = _kimi_warp_max_key(keys[0])
                    lane_key = _select_if_eq_u64(
                        cutlass.Uint64(lane),
                        cutlass.Uint64(selected),
                        previous,
                        lane_key,
                    )
                if lane < Int32(16):
                    reduce_keys[warp * Int32(16) + lane] = lane_key
            cute.arch.sync_threads()
            selected_ids = cute.make_rmem_tensor((16,), Int32)
            selected_weights = cute.make_rmem_tensor((16,), Float32)
            weight_sum = Float32(0.0)
            if warp == Int32(0):
                merge_keys = cute.make_rmem_tensor((2,), cutlass.Uint64)
                for item in cutlass.range_constexpr(2):
                    merge_keys[item] = reduce_keys[Int32(item * 32) + lane]
                _kimi_sort_desc(merge_keys, 2)
                previous = cutlass.Uint64(0)
                for selected in cutlass.range_constexpr(16):
                    if cutlass.const_expr(selected > 0):
                        head = merge_keys[0]
                        tail_key = _kimi_pack_key(
                            Float32(_KIMI_NEG_INF),
                            _kimi_key_expert(merge_keys[1]),
                        )
                        merge_keys[0] = _select_if_eq_u64(
                            previous, head, merge_keys[1], merge_keys[0]
                        )
                        merge_keys[1] = _select_if_eq_u64(
                            previous, head, tail_key, merge_keys[1]
                        )
                    previous = _kimi_warp_max_key(merge_keys[0])
                    # The reduction broadcasts, so every lane agrees here.
                    final_expert = _kimi_key_expert(previous)
                    selected_ids[selected] = final_expert
                    weight = unbiased_scores[final_expert]
                    selected_weights[selected] = weight
                # The native kernel renormalises with cg::reduce over the warp,
                # which folds by halves (lane l adds lane l+stride, stride
                # halving from 16). Summing left to right instead lands a ULP
                # away, so fold in the same order. Same fifteen adds.
                if cutlass.const_expr(
                    self._world_size in _KIMI_TOPK16_ARITHMETIC_WORLDS
                ):
                    for item in cutlass.range_constexpr(16):
                        weight_sum += selected_weights[item]
                else:
                    eight = [
                        selected_weights[item] + selected_weights[item + 8]
                        for item in range(8)
                    ]
                    four = [eight[item] + eight[item + 4] for item in range(4)]
                    two = [four[item] + four[item + 2] for item in range(2)]
                    weight_sum = two[0] + two[1]
            if Int32(tidx) == Int32(0):
                scale = Float32(1.0)
                if cutlass.const_expr(
                    self._world_size in _KIMI_TOPK16_ARITHMETIC_WORLDS
                ):
                    denominator = Float32(1.0)
                    if weight_sum > Float32(0.0):
                        denominator = weight_sum
                    scale = Float32(1.0) / denominator
                else:
                    scale = Float32(1.0) / (weight_sum + Float32(1.0e-20))
                row_out = Int64(0)
                if cutlass.const_expr(self._push):
                    row_out = Int64(push_row) * Int64(16)
                for selected in cutlass.range_constexpr(16):
                    cute.arch.store(
                        output_second + row_out + Int64(selected),
                        selected_weights[selected] * scale,
                    )
                    cute.arch.store(
                        output_ids + row_out + Int64(selected), selected_ids[selected]
                    )

        if cutlass.const_expr(self._mcast):
            cute.arch.sync_threads()
            if Int32(tidx) == Int32(0):
                push_grid, _, _ = cute.arch.grid_dim()
                _a2a_graph_epoch_arrive(
                    mcast_state,
                    mcast_state + Int64(4),
                    Uint32(push_grid),
                )
        elif cutlass.const_expr(self._device_slot_selection):
            if Int32(tidx) == Int32(0):
                self_signal = signals[self._rank]
                if cutlass.const_expr(self._push):
                    push_grid, _, _ = cute.arch.grid_dim()
                    _a2a_graph_epoch_arrive(
                        (self_signal + Int64(_GRAPH_EPOCH_INDEX)).toint(),
                        (self_signal + Int64(_GRAPH_ARRIVED_INDEX)).toint(),
                        Uint32(push_grid),
                    )
                else:
                    _a2a_graph_epoch_arrive(
                        (self_signal + Int64(_GRAPH_EPOCH_INDEX)).toint(),
                        (self_signal + Int64(_GRAPH_ARRIVED_INDEX)).toint(),
                        Uint32(1),
                    )

    @cute.jit
    def _push_exchange_mcast(
        self,
        local_first,
        local_second,
        output_first,
        output_second,
        mcast_send,
        mcast_recv,
        expected_gen,
        first_packs,
        second_packs,
    ):
        """One CTA per row: 1-hop PEX88096 hardware PCIe multicast paired exchange."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        row = Int32(bidx)
        combined_packs = first_packs + second_packs
        row_base_packs = Int64(row) * Int64(combined_packs)

        linear = Int32(tidx)
        while linear < combined_packs:
            source_address = Int64(
                (
                    local_first
                    + (Int64(row) * Int64(first_packs) + Int64(linear)) * Int64(4)
                ).toint()
            )
            if linear >= first_packs:
                source_address = Int64(
                    (
                        local_second
                        + (
                            Int64(row) * Int64(second_packs)
                            + Int64(linear - first_packs)
                        )
                        * Int64(4)
                    ).toint()
                )
            values = ld_global_v4_u32(source_address)
            st_relaxed_sys_global_v4_u32(
                mcast_send + (row_base_packs + Int64(linear)) * Int64(16),
                values[0],
                values[1],
                values[2],
                values[3],
            )
            linear += Int32(self._threads)

        cute.arch.sync_threads()
        flag_off = Int64(DCP_FLAG_OFFSET) + Int64(row) * Int64(16)
        if Int32(tidx) == Int32(0):
            st_release_sys_global_v4_u32(
                mcast_send + flag_off,
                expected_gen,
                expected_gen,
                expected_gen,
                expected_gen,
            )
        if Int32(tidx) < Int32(self._world_size) and Int32(tidx) != Int32(self._rank):
            peer_flag = (
                mcast_recv
                + Int64(tidx) * Int64(MCAST_GROUP_BYTES)
                + flag_off
            )
            w = ld_relaxed_sys_global_v4_u32(peer_flag)
            waiting = (
                (w[0] ^ expected_gen)
                | (w[1] ^ expected_gen)
                | (w[2] ^ expected_gen)
                | (w[3] ^ expected_gen)
            )
            while waiting != Uint32(0):
                w = ld_relaxed_sys_global_v4_u32(peer_flag)
                waiting = (
                    (w[0] ^ expected_gen)
                    | (w[1] ^ expected_gen)
                    | (w[2] ^ expected_gen)
                    | (w[3] ^ expected_gen)
                )
            ld_acquire_sys_global_v4_u32(peer_flag)
        cute.arch.sync_threads()

        row_first = Int32(self._world_size) * first_packs
        output_row_first = row_first
        if cutlass.const_expr(self._kimi_topk):
            output_row_first = Int32(_KIMI_LATENT_PACKS)
            if row_first > output_row_first:
                row_first = output_row_first
        linear = Int32(tidx)
        while linear < row_first:
            source_rank = linear // first_packs
            pack = linear - source_rank * first_packs
            source_address = Int64(
                (
                    local_first
                    + (Int64(row) * Int64(first_packs) + Int64(pack)) * Int64(4)
                ).toint()
            )
            for source in cutlass.range_constexpr(self._world_size):
                if cutlass.const_expr(source != self._rank):
                    if source_rank == Int32(source):
                        source_address = (
                            mcast_recv
                            + Int64(source) * Int64(MCAST_GROUP_BYTES)
                            + (row_base_packs + Int64(pack)) * Int64(16)
                        )
            _copy_16b_addr(
                source_address,
                Int64(
                    (
                        output_first
                        + (Int64(row) * Int64(output_row_first) + Int64(linear))
                        * Int64(4)
                    ).toint()
                ),
            )
            linear += Int32(self._threads)

        if cutlass.const_expr(not self._kimi_topk):
            row_second = Int32(self._world_size) * second_packs
            linear = Int32(tidx)
            while linear < row_second:
                source_rank = linear // second_packs
                pack = linear - source_rank * second_packs
                source_address = Int64(
                    (
                        local_second
                        + (Int64(row) * Int64(second_packs) + Int64(pack)) * Int64(4)
                    ).toint()
                )
                for source in cutlass.range_constexpr(self._world_size):
                    if cutlass.const_expr(source != self._rank):
                        if source_rank == Int32(source):
                            source_address = (
                                mcast_recv
                                + Int64(source) * Int64(MCAST_GROUP_BYTES)
                                + (row_base_packs + Int64(first_packs) + Int64(pack))
                                * Int64(16)
                            )
                _copy_16b_addr(
                    source_address,
                    Int64(
                        (
                            output_second
                            + (Int64(row) * Int64(row_second) + Int64(linear))
                            * Int64(4)
                        ).toint()
                    ),
                )
                linear += Int32(self._threads)


    @cute.jit
    def _push_exchange(
        self,
        local_first,
        local_second,
        output_first,
        output_second,
        staging,
        signals,
        slot_offset,
        first_packs,
        second_packs,
    ):
        """One CTA per row: push this rank's row to every peer, barrier, then
        assemble the rank-major row from local memory only.

        Receiver staging layout per slot: ``[row][source slot][first|second]``
        where the source slot skips the receiver (``W - 1`` slots).  CTA ``b``
        on every rank handles row ``b``, so the per-CTA pair barrier orders
        exactly the writes that CTA ``b`` reads afterwards.
        """
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        row = Int32(bidx)
        combined_packs = first_packs + second_packs
        peers = Int64(self._world_size - 1)
        own_stage = self._staging_words(staging[self._rank] + slot_offset)

        linear = Int32(tidx)
        while linear < combined_packs:
            source_address = Int64(
                (
                    local_first
                    + (Int64(row) * Int64(first_packs) + Int64(linear)) * Int64(4)
                ).toint()
            )
            if linear >= first_packs:
                source_address = Int64(
                    (
                        local_second
                        + (
                            Int64(row) * Int64(second_packs)
                            + Int64(linear - first_packs)
                        )
                        * Int64(4)
                    ).toint()
                )
            values = ld_global_v4_u32(source_address)
            for step in cutlass.range_constexpr(self._world_size - 1):
                peer = self._push_peers[step]
                staged_pack = (
                    Int64(row) * peers
                    + Int64(self._rank if self._rank < peer else self._rank - 1)
                ) * Int64(combined_packs) + Int64(linear)
                st_global_v4_u32(
                    (
                        self._staging_words(staging[peer] + slot_offset)
                        + staged_pack * Int64(4)
                    ).toint(),
                    *values,
                )
            linear += Int32(self._threads)

        if cutlass.const_expr(self._pair_acquire):
            block_pair_barrier_acquire(
                signals, self_signal=signals[self._rank], rank=self._rank,
                world_size=self._world_size, max_blocks=_MAX_BLOCKS,
            )
        else:
            block_pair_barrier(
                signals, self_signal=signals[self._rank], rank=self._rank,
                world_size=self._world_size, max_blocks=_MAX_BLOCKS,
            )
            if Int32(tidx) == Int32(0):
                _membar_sys()
            cute.arch.sync_threads()

        row_first = Int32(self._world_size) * first_packs
        output_row_first = row_first
        if cutlass.const_expr(self._kimi_topk):
            # The fused output is the Kimi latent row itself: a padded world's
            # last shard is clipped at the row's 448 packs.
            output_row_first = Int32(_KIMI_LATENT_PACKS)
            if row_first > output_row_first:
                row_first = output_row_first
        linear = Int32(tidx)
        while linear < row_first:
            source_rank = linear // first_packs
            pack = linear - source_rank * first_packs
            source_address = Int64(
                (
                    local_first
                    + (Int64(row) * Int64(first_packs) + Int64(pack)) * Int64(4)
                ).toint()
            )
            for source in cutlass.range_constexpr(self._world_size):
                if cutlass.const_expr(source != self._rank):
                    if source_rank == Int32(source):
                        staged_pack = (
                            Int64(row) * peers
                            + Int64(source if source < self._rank else source - 1)
                        ) * Int64(combined_packs) + Int64(pack)
                        source_address = Int64(
                            (own_stage + staged_pack * Int64(4)).toint()
                        )
            _copy_16b_addr(
                source_address,
                Int64(
                    (
                        output_first
                        + (Int64(row) * Int64(output_row_first) + Int64(linear))
                        * Int64(4)
                    ).toint()
                ),
            )
            linear += Int32(self._threads)

        if cutlass.const_expr(not self._kimi_topk):
            row_second = Int32(self._world_size) * second_packs
            linear = Int32(tidx)
            while linear < row_second:
                source_rank = linear // second_packs
                pack = linear - source_rank * second_packs
                source_address = Int64(
                    (
                        local_second
                        + (Int64(row) * Int64(second_packs) + Int64(pack)) * Int64(4)
                    ).toint()
                )
                for source in cutlass.range_constexpr(self._world_size):
                    if cutlass.const_expr(source != self._rank):
                        if source_rank == Int32(source):
                            staged_pack = (
                                Int64(row) * peers
                                + Int64(source if source < self._rank else source - 1)
                            ) * Int64(combined_packs) + Int64(first_packs + pack)
                            source_address = Int64(
                                (own_stage + staged_pack * Int64(4)).toint()
                            )
                _copy_16b_addr(
                    source_address,
                    Int64(
                        (
                            output_second
                            + (Int64(row) * Int64(row_second) + Int64(linear))
                            * Int64(4)
                        ).toint()
                    ),
                )
                linear += Int32(self._threads)


class _KimiTopK16Launch:
    """Select Kimi-K3's 16 routed experts in one CTA per token."""

    def __init__(self, threads: int) -> None:
        self._threads = int(threads)

    @cute.jit
    def __call__(
        self,
        router_logits: cute.Pointer,
        correction_bias: cute.Pointer,
        output_weights: cute.Pointer,
        output_ids: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            router_logits,
            correction_bias,
            output_weights,
            output_ids,
        ).launch(
            grid=(rows, 1, 1),
            block=(self._threads, 1, 1),
            max_number_threads=(512, 1, 1),
            min_blocks_per_mp=1,
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        router_logits: cute.Pointer,
        correction_bias: cute.Pointer,
        output_weights: cute.Pointer,
        output_ids: cute.Pointer,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        smem_alloc = cutlass.utils.SmemAllocator()

        @cute.struct
        class SharedStorage:
            selection_scores: cute.struct.Align[cute.struct.MemRange[Float32, 896], 16]
            unbiased_scores: cute.struct.Align[cute.struct.MemRange[Float32, 896], 16]
            active_experts: cute.struct.Align[cute.struct.MemRange[Int32, 896], 16]
            warp_keys: cute.struct.Align[cute.struct.MemRange[cutlass.Uint64, 16], 16]

        storage = smem_alloc.allocate(SharedStorage)
        selection_scores = storage.selection_scores.get_tensor(
            cute.make_layout((896,), stride=(1,))
        )
        unbiased_scores = storage.unbiased_scores.get_tensor(
            cute.make_layout((896,), stride=(1,))
        )
        active_experts = storage.active_experts.get_tensor(
            cute.make_layout((896,), stride=(1,))
        )
        warp_keys = storage.warp_keys.get_tensor(cute.make_layout((16,), stride=(1,)))

        row_offset = Int64(bidx) * Int64(896)
        expert = Int32(tidx)
        while expert < Int32(896):
            router_value = cute.arch.load(
                router_logits + row_offset + Int64(expert), Float32
            )
            bias = cute.arch.load(correction_bias + Int64(expert), Float32)
            unbiased = Float32(1.0) / (
                Float32(1.0) + cute.math.exp(-router_value, fastmath=True)
            )
            if not cute.math.isfinite(unbiased):
                unbiased = Float32(0.0)
            selection = unbiased + bias
            if not cute.math.isfinite(selection):
                if selection > Float32(0.0):
                    selection = Float32(float("inf"))
                else:
                    selection = Float32(float("-inf"))
            # Canonicalize signed zero because packed keys distinguish -0.0
            # from +0.0 and expert ties require one deterministic ordering.
            if selection == Float32(0.0):
                selection = Float32(0.0)
            selection_scores[expert] = selection
            unbiased_scores[expert] = unbiased
            active_experts[expert] = Int32(1)
            expert += Int32(self._threads)
        cute.arch.sync_threads()

        # Each round reduces one candidate per thread, then merges the warp
        # winners. The selected key is invalidated in shared memory before the
        # following round. Packed keys preserve lower-ID tie-breaking.
        lane = Int32(tidx) % Int32(32)
        warp = Int32(tidx) // Int32(32)
        selected_ids = cute.make_rmem_tensor((16,), Int32)
        selected_weights = cute.make_rmem_tensor((16,), Float32)
        for selected in cutlass.range_constexpr(16):
            thread_key = cutlass.Uint64(0)
            candidate = Int32(tidx)
            while candidate < Int32(896):
                candidate_key = cutlass.Uint64(0)
                if active_experts[candidate] != Int32(0):
                    candidate_key = _kimi_pack_key(
                        selection_scores[candidate], candidate
                    )
                thread_key = cutlass.max(thread_key, candidate_key)
                candidate += Int32(self._threads)
            warp_key = _kimi_warp_max_key(thread_key)
            if lane == Int32(0):
                warp_keys[warp] = warp_key
            cute.arch.sync_threads()
            if Int32(tidx) == Int32(0):
                selected_key = warp_keys[0]
                for source_warp in cutlass.range_constexpr(1, self._threads // 32):
                    selected_key = cutlass.max(selected_key, warp_keys[source_warp])
                final_expert = _kimi_key_expert(selected_key)
                selected_ids[selected] = final_expert
                selected_weights[selected] = unbiased_scores[final_expert]
                active_experts[final_expert] = Int32(0)
            cute.arch.sync_threads()

        weight_sum = Float32(0.0)
        if Int32(tidx) == Int32(0):
            for selected in cutlass.range_constexpr(16):
                weight_sum += selected_weights[selected]

        if Int32(tidx) == Int32(0):
            output_offset = Int64(bidx) * Int64(16)
            denominator = Float32(1.0)
            if weight_sum > Float32(0.0):
                denominator = weight_sum
            scale = Float32(1.0) / denominator
            for selected in cutlass.range_constexpr(16):
                cute.arch.store(
                    output_weights + output_offset + Int64(selected),
                    selected_weights[selected] * scale,
                )
                cute.arch.store(
                    output_ids + output_offset + Int64(selected),
                    selected_ids[selected],
                )


def _pad_ptrs(values: Sequence[int], world_size: int) -> tuple[int, ...]:
    if not (world_size <= len(values) <= _MAX_RANKS):
        raise ValueError("pointer bundle does not match DCP world size")
    padded = [int(value) for value in values]
    padded.extend([padded[-1]] * (_MAX_RANKS - len(padded)))
    return tuple(padded)


def _slot_delta_256b(slot_delta_bytes: int) -> int:
    """Encode a signed aligned delta without narrowing address arithmetic."""

    value = int(slot_delta_bytes)
    if value == 0 or value % _SLOT_ALIGNMENT:
        raise ValueError("DCP staging slot delta must be a nonzero 256B multiple")
    units = value // _SLOT_ALIGNMENT
    if not -(1 << 31) <= units < (1 << 31):
        raise ValueError("DCP staging slot delta exceeds the 512 GiB graph ABI limit")
    return units


def _u32_ptr(value: int, *, align: int = 16) -> cute.Pointer:
    return make_ptr(Uint32, int(value), cute.AddressSpace.gmem, assumed_align=align)


def _u8_ptr(value: int) -> cute.Pointer:
    return make_ptr(Uint8, int(value), cute.AddressSpace.gmem, assumed_align=16)


def _f32_ptr(value: int) -> cute.Pointer:
    return make_ptr(Float32, int(value), cute.AddressSpace.gmem, assumed_align=4)


def _i32_ptr(value: int) -> cute.Pointer:
    return make_ptr(Int32, int(value), cute.AddressSpace.gmem, assumed_align=4)


def _lse_launcher_key(
    world_size: int,
    rank: int,
    dtype_name: str,
    threads: int,
    device_slot_selection: bool,
) -> tuple[object, ...]:
    return (
        int(world_size),
        int(rank),
        str(dtype_name),
        int(threads),
        bool(device_slot_selection),
    )


def is_lse_reduce_scatter_prepared(
    world_size: int,
    rank: int,
    dtype_name: str,
    threads: int,
    device_slot_selection: bool,
) -> bool:
    return (
        _lse_launcher_key(
            world_size,
            rank,
            dtype_name,
            threads,
            device_slot_selection,
        )
        in _PREPARED_LSE_LAUNCHERS
    )


@program_cache
def _get_compiled_lse_reduce_scatter(
    world_size: int,
    rank: int,
    dtype_name: str,
    threads: int,
    device_slot_selection: bool,
    quad: bool = False,
) -> Callable:
    """Compile and retain one LSE reduce-scatter launcher specialization."""
    push_tp8 = (int(world_size) == 8 and lse_push_tp8_enabled()) or (
        int(world_size) == 9 and lse_push_tp9_enabled()
    )
    if quad:
        # The quad-partial transport of nine ranks is a plan declaration.
        launch = _LseQuadReduceScatterLaunch(
            world_size,
            rank,
            dtype_name,
            threads,
            device_slot_selection,
        )
    else:
        launch = _LseReduceScatterLaunch(
            world_size,
            rank,
            dtype_name,
            threads,
            device_slot_selection,
            push_tp8,
        )
    key = (
        int(world_size),
        int(rank),
        str(dtype_name),
        int(threads),
        bool(device_slot_selection),
    )
    labels = (
        "world_size",
        "rank",
        "dtype",
        "threads",
        "device_slot_selection",
    )
    if quad:
        key = (*key, "quad")
        labels = (*labels, "tp9_transport")
    elif push_tp8:
        # Only the opt-in variant extends the compile identity, so default
        # (pull) TP8 programs keep their existing cache keys.
        key = (*key, "push")
        labels = (*labels, "tp9_transport" if int(world_size) == 9 else "tp8_transport")
    raise_if_kernel_resolution_frozen("cute.compile", target=launch, cache_key=key)
    p_u32 = _u32_ptr(16, align=4)
    p_f32 = _f32_ptr(16)
    p_u8 = _u8_ptr(16)
    raw = b12x_compile(
        launch,
        p_u32,
        p_f32,
        p_u32,
        *(p_u8 for _ in range(_MAX_RANKS)),
        *(p_u32 for _ in range(_MAX_RANKS)),
        0,
        1,
        1,
        8,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "comm.pcie.dcp_a2a.lse_reduce_scatter",
            35,
            key,
            labels=labels,
        ),
    )

    def run(
        local_output_ptr: int,
        local_lse_ptr: int,
        output_ptr: int,
        staging_ptrs: Sequence[int],
        signal_ptrs: Sequence[int],
        lse_offset: int,
        batch: int,
        total_heads: int,
        head_dim: int,
        input_stride_batch: int,
        input_stride_head: int,
        output_stride_batch: int,
        output_stride_head: int,
        natural_log: bool,
        slot_delta_256b: int,
        blocks: int,
    ) -> None:
        """Launch the compiled LSE reduce-scatter with runtime arguments."""
        stages = _pad_ptrs(staging_ptrs, world_size)
        signals = _pad_ptrs(signal_ptrs, world_size)
        raw(
            _u32_ptr(local_output_ptr),
            _f32_ptr(local_lse_ptr),
            _u32_ptr(output_ptr),
            *(_u8_ptr(ptr) for ptr in stages),
            *(_u32_ptr(ptr, align=4) for ptr in signals),
            int(lse_offset),
            int(batch),
            int(total_heads),
            int(head_dim),
            int(input_stride_batch),
            int(input_stride_head),
            int(output_stride_batch),
            int(output_stride_head),
            int(bool(natural_log)),
            int(slot_delta_256b),
            int(blocks),
            current_cuda_stream(),
        )

    _PREPARED_LSE_LAUNCHERS.add(
        _lse_launcher_key(
            world_size,
            rank,
            dtype_name,
            threads,
            device_slot_selection,
        )
    )
    return attach_programs(run, raw)


def _gather_launcher_key(
    world_size: int,
    rank: int,
    threads: int,
    device_slot_selection: bool,
    acquire: bool = False,
    island: bool = False,
) -> tuple[object, ...]:
    """Return the cache key for an all-gather-heads launcher."""
    key = (
        int(world_size),
        int(rank),
        int(threads),
        bool(device_slot_selection),
    )
    key = key + ("acquire",) if acquire else key
    if isinstance(island, str):
        # A named world-9 route design.
        return key + ("island", island)
    return key + ("island",) if island else key


def is_all_gather_heads_prepared(
    world_size: int,
    rank: int,
    threads: int,
    device_slot_selection: bool,
    acquire: bool | None = None,
    island: bool | None = None,
) -> bool:
    return (
        _gather_launcher_key(
            world_size,
            rank,
            threads,
            device_slot_selection,
            gather_acquire_enabled() if acquire is None else acquire,
            gather_island_design(world_size) if island is None else island,
        )
        in _PREPARED_GATHER_LAUNCHERS
    )


@program_cache
def _get_compiled_all_gather_heads(
    world_size: int,
    rank: int,
    threads: int,
    device_slot_selection: bool,
    acquire: bool = False,
    island: bool = False,
) -> Callable:
    """Compile and retain one all-gather-heads launcher specialization."""
    if island and int(world_size) not in (8, 9):
        raise ValueError("island all_gather_heads requires world_size 8 or 9")
    if isinstance(island, str) and (island not in ("side-entry", "mcast") or int(world_size) != 9):
        raise ValueError("named route designs ('side-entry', 'mcast') require world_size 9")
    launch = _AllGatherHeadsLaunch(
        world_size,
        rank,
        threads,
        device_slot_selection,
    )
    if acquire:
        launch._gather_acquire = True
    if island:
        launch._gather_island = True
    if isinstance(island, str):
        launch._gather_routes = island
    key = _gather_launcher_key(
        world_size, rank, threads, device_slot_selection, acquire, island
    )
    raise_if_kernel_resolution_frozen("cute.compile", target=launch, cache_key=key)
    p_u32 = _u32_ptr(16, align=4)
    p_u8 = _u8_ptr(16)
    raw = b12x_compile(
        launch,
        p_u32,
        p_u32,
        *(p_u8 for _ in range(_MAX_RANKS)),
        *(p_u32 for _ in range(_MAX_RANKS)),
        1,
        1,
        8,
        1,
        1,
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "comm.pcie.dcp_a2a.all_gather_heads",
            14,
            key,
            labels=(
                "world_size",
                "rank",
                "threads",
                "device_slot_selection",
            )
            + (("sync",) if acquire else ())
            + (("topology",) if island else ())
            + (("routes",) if isinstance(island, str) else ()),
        ),
    )

    def run(
        local_input_ptr: int,
        output_ptr: int,
        staging_ptrs: Sequence[int],
        signal_ptrs: Sequence[int],
        batch: int,
        local_heads: int,
        head_dim: int,
        element_size: int,
        slot_delta_256b: int,
        blocks: int,
    ) -> None:
        """Launch the compiled all-gather-heads kernel with runtime arguments."""
        row_bytes = int(head_dim) * int(element_size)
        if row_bytes % 16:
            raise ValueError("DCP gather rows must be a multiple of 16 bytes")
        packs_per_head = row_bytes // 16
        stages = _pad_ptrs(staging_ptrs, world_size)
        signals = _pad_ptrs(signal_ptrs, world_size)
        raw(
            _u32_ptr(local_input_ptr),
            _u32_ptr(output_ptr),
            *(_u8_ptr(ptr) for ptr in stages),
            *(_u32_ptr(ptr, align=4) for ptr in signals),
            int(batch),
            int(local_heads),
            packs_per_head,
            int(slot_delta_256b),
            int(blocks),
            current_cuda_stream(),
        )

    _PREPARED_GATHER_LAUNCHERS.add(key)
    return attach_programs(run, raw)


def _pair_launcher_key(
    world_size: int,
    rank: int,
    threads: int,
    device_slot_selection: bool,
    kimi_topk: bool,
    push: bool = False,
    side_entry: bool = False,
    mcast: bool = False,
) -> tuple[object, ...]:
    """Return the cache key for a paired all-gather launcher."""
    key = (
        int(world_size),
        int(rank),
        int(threads),
        bool(device_slot_selection),
        bool(kimi_topk),
    )
    if push and mcast and int(world_size) == 9:
        return key + ("tp9_mcast",)
    if push and world_size == 9 and kimi_topk and side_entry:
        return key + ("tp9_balanced_push_acquire",)
    return key + ("push",) if push else key


def is_all_gather_pair_prepared(
    world_size: int,
    rank: int,
    threads: int,
    device_slot_selection: bool,
    kimi_topk: bool = False,
    push: bool | None = None,
    side_entry: bool | None = None,
    mcast: bool | None = None,
) -> bool:
    return (
        _pair_launcher_key(
            world_size,
            rank,
            threads,
            device_slot_selection,
            kimi_topk,
            pair_push_enabled() if push is None else push,
            gather_island_design(world_size) == "side-entry" if side_entry is None else side_entry,
            mcast_enabled(world_size) if mcast is None else mcast,
        )
        in _PREPARED_PAIR_LAUNCHERS
    )


@program_cache
def _get_compiled_all_gather_pair(
    world_size: int,
    rank: int,
    threads: int,
    device_slot_selection: bool,
    kimi_topk: bool = False,
    push: bool = False,
    side_entry: bool = False,
    mcast: bool = False,
) -> Callable:
    """Compile and retain one paired all-gather launcher specialization."""
    launch = _AllGatherPairLaunch(
        world_size,
        rank,
        threads,
        device_slot_selection,
        kimi_topk,
        push,
        side_entry,
        mcast,
    )
    key = _pair_launcher_key(
        world_size,
        rank,
        threads,
        device_slot_selection,
        kimi_topk,
        push,
        side_entry,
        mcast,
    )
    raise_if_kernel_resolution_frozen("cute.compile", target=launch, cache_key=key)
    p_u32 = _u32_ptr(16, align=4)
    p_f32 = _f32_ptr(16)
    p_i32 = _i32_ptr(16)
    p_u8 = _u8_ptr(16)
    raw = b12x_compile(
        launch,
        p_u32,
        p_u32,
        p_f32,
        p_u32,
        p_f32 if kimi_topk else p_u32,
        p_i32,
        *(p_u8 for _ in range(_MAX_RANKS)),
        *(p_u32 for _ in range(_MAX_RANKS)),
        1,
        1,
        1,
        1,
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            (
                "comm.pcie.dcp_a2a.all_gather_pair_kimi_topk"
                if kimi_topk
                else "comm.pcie.dcp_a2a.all_gather_pair"
            ),
            1,
            key,
            labels=(
                "world_size",
                "rank",
                "threads",
                "device_slot_selection",
                "kimi_topk",
            )
            + (("transport",) if push else ()),
        ),
    )

    def run(
        local_first_ptr: int,
        local_second_ptr: int,
        correction_bias_ptr: int,
        output_first_ptr: int,
        output_second_ptr: int,
        output_ids_ptr: int,
        staging_ptrs: Sequence[int],
        signal_ptrs: Sequence[int],
        batch: int,
        first_packs: int,
        second_packs: int,
        slot_delta_256b: int,
    ) -> None:
        """Launch the compiled paired all-gather kernel with runtime arguments."""
        stages = _pad_ptrs(staging_ptrs, world_size)
        signals = _pad_ptrs(signal_ptrs, world_size)
        raw(
            _u32_ptr(local_first_ptr),
            _u32_ptr(local_second_ptr),
            _f32_ptr(correction_bias_ptr),
            _u32_ptr(output_first_ptr),
            (_f32_ptr(output_second_ptr) if kimi_topk else _u32_ptr(output_second_ptr)),
            _i32_ptr(output_ids_ptr),
            *(_u8_ptr(ptr) for ptr in stages),
            *(_u32_ptr(ptr, align=4) for ptr in signals),
            int(batch),
            int(first_packs),
            int(second_packs),
            int(slot_delta_256b),
            current_cuda_stream(),
        )

    _PREPARED_PAIR_LAUNCHERS.add(key)
    return attach_programs(run, raw)


def is_kimi_topk16_prepared(threads: int = 256) -> bool:
    """Report whether the Kimi top-16 launcher is prepared for ``threads``."""
    return int(threads) in _PREPARED_KIMI_TOPK_LAUNCHERS


@program_cache
def _get_compiled_kimi_topk16(threads: int = 256) -> Callable:
    """Compile and retain one Kimi top-16 launcher specialization."""
    normalized_threads = int(threads)
    if normalized_threads not in (128, 256, 512):
        raise ValueError("Kimi top-16 threads must be 128, 256, or 512")
    launch = _KimiTopK16Launch(normalized_threads)
    raise_if_kernel_resolution_frozen(
        "cute.compile",
        target=launch,
        cache_key=(normalized_threads,),
    )
    p_f32 = _f32_ptr(16)
    p_i32 = _i32_ptr(16)
    raw = b12x_compile(
        launch,
        p_f32,
        p_f32,
        p_f32,
        p_i32,
        1,
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "comm.pcie.dcp_a2a.kimi_topk16",
            1,
            (normalized_threads,),
            labels=("threads",),
        ),
    )

    def run(
        router_logits_ptr: int,
        correction_bias_ptr: int,
        output_weights_ptr: int,
        output_ids_ptr: int,
        rows: int,
    ) -> None:
        """Launch the compiled Kimi top-16 kernel for ``rows`` router rows."""
        raw(
            _f32_ptr(router_logits_ptr),
            _f32_ptr(correction_bias_ptr),
            _f32_ptr(output_weights_ptr),
            _i32_ptr(output_ids_ptr),
            int(rows),
            current_cuda_stream(),
        )

    _PREPARED_KIMI_TOPK_LAUNCHERS.add(normalized_threads)
    return attach_programs(run, raw)


def lse_reduce_scatter(
    *,
    world_size: int,
    rank: int,
    dtype_name: str,
    threads: int,
    local_output_ptr: int,
    local_lse_ptr: int,
    output_ptr: int,
    staging_ptrs: Sequence[int],
    signal_ptrs: Sequence[int],
    lse_offset: int,
    batch: int,
    total_heads: int,
    head_dim: int,
    input_stride_batch: int,
    input_stride_head: int,
    output_stride_batch: int,
    output_stride_head: int,
    natural_log: bool,
    device_slot_selection: bool,
    slot_delta_bytes: int,
    blocks: int,
    launcher: Callable | None = None,
) -> None:
    """Reduce attention LSE values across PCIe ranks using a prepared launcher."""
    slot_delta_256b = _slot_delta_256b(slot_delta_bytes)
    if launcher is None:
        launcher = _get_compiled_lse_reduce_scatter(
            world_size,
            rank,
            dtype_name,
            threads,
            device_slot_selection,
        )
        if not device_slot_selection:
            _get_compiled_lse_reduce_scatter(
                world_size,
                rank,
                dtype_name,
                threads,
                True,
            )
    launcher(
        local_output_ptr,
        local_lse_ptr,
        output_ptr,
        staging_ptrs,
        signal_ptrs,
        lse_offset,
        batch,
        total_heads,
        head_dim,
        input_stride_batch,
        input_stride_head,
        output_stride_batch,
        output_stride_head,
        natural_log,
        slot_delta_256b,
        blocks,
    )


def all_gather_heads(
    *,
    world_size: int,
    rank: int,
    threads: int,
    local_input_ptr: int,
    output_ptr: int,
    staging_ptrs: Sequence[int],
    signal_ptrs: Sequence[int],
    batch: int,
    local_heads: int,
    head_dim: int,
    element_size: int,
    device_slot_selection: bool,
    slot_delta_bytes: int,
    blocks: int,
    launcher: Callable | None = None,
) -> None:
    slot_delta_256b = _slot_delta_256b(slot_delta_bytes)
    if launcher is None:
        acquire = gather_acquire_enabled()
        island = gather_island_design(world_size)
        launcher = _get_compiled_all_gather_heads(
            world_size,
            rank,
            threads,
            device_slot_selection,
            acquire,
            island,
        )
        if not device_slot_selection:
            _get_compiled_all_gather_heads(
                world_size,
                rank,
                threads,
                True,
                acquire,
                island,
            )
    launcher(
        local_input_ptr,
        output_ptr,
        staging_ptrs,
        signal_ptrs,
        batch,
        local_heads,
        head_dim,
        element_size,
        slot_delta_256b,
        blocks,
    )


def all_gather_pair(
    *,
    world_size: int,
    rank: int,
    threads: int,
    local_first_ptr: int,
    local_second_ptr: int,
    output_first_ptr: int,
    output_second_ptr: int,
    staging_ptrs: Sequence[int],
    signal_ptrs: Sequence[int],
    batch: int,
    first_row_bytes: int,
    second_row_bytes: int,
    device_slot_selection: bool,
    slot_delta_bytes: int,
    launcher: Callable | None = None,
) -> None:
    if first_row_bytes % 16 or second_row_bytes % 16:
        raise ValueError("paired DCP rows must be multiples of 16 bytes")
    slot_delta_256b = _slot_delta_256b(slot_delta_bytes)
    if launcher is None:
        push = pair_push_enabled()
        use_mcast = push and mcast_enabled(world_size)
        launcher = _get_compiled_all_gather_pair(
            world_size,
            rank,
            threads,
            device_slot_selection,
            False,
            push,
            False,
            use_mcast,
        )
        if not device_slot_selection:
            _get_compiled_all_gather_pair(world_size, rank, threads, True, False, push, False, use_mcast)
    launcher(
        local_first_ptr,
        local_second_ptr,
        local_second_ptr,
        output_first_ptr,
        output_second_ptr,
        output_second_ptr,
        staging_ptrs,
        signal_ptrs,
        batch,
        first_row_bytes // 16,
        second_row_bytes // 16,
        slot_delta_256b,
    )


def all_gather_pair_kimi_topk(
    *,
    world_size: int,
    rank: int,
    local_down_ptr: int,
    local_router_ptr: int,
    correction_bias_ptr: int,
    output_down_ptr: int,
    topk_weights_ptr: int,
    topk_ids_ptr: int,
    staging_ptrs: Sequence[int],
    signal_ptrs: Sequence[int],
    device_slot_selection: bool,
    slot_delta_bytes: int,
    launcher: Callable | None = None,
    rows: int = 1,
    down_packs: int | None = None,
    router_packs: int | None = None,
) -> None:
    slot_delta_256b = _slot_delta_256b(slot_delta_bytes)
    if launcher is None:
        push = pair_push_enabled()
        use_mcast = push and mcast_enabled(world_size)
        side_entry = False if use_mcast else gather_island_design(world_size) == "side-entry"
        launcher = _get_compiled_all_gather_pair(
            world_size,
            rank,
            512,
            device_slot_selection,
            True,
            push,
            side_entry,
            use_mcast,
        )
        if not device_slot_selection:
            _get_compiled_all_gather_pair(world_size, rank, 512, True, True, push, side_entry, use_mcast)
    launcher(
        local_down_ptr,
        local_router_ptr,
        correction_bias_ptr,
        output_down_ptr,
        topk_weights_ptr,
        topk_ids_ptr,
        staging_ptrs,
        signal_ptrs,
        int(rows),
        _KIMI_LATENT_PACKS // world_size if down_packs is None else int(down_packs),
        _KIMI_ROUTER_PACKS // world_size if router_packs is None else int(router_packs),
        slot_delta_256b,
    )


def kimi_topk16(
    *,
    router_logits_ptr: int,
    correction_bias_ptr: int,
    output_weights_ptr: int,
    output_ids_ptr: int,
    rows: int,
    threads: int = 256,
    launcher: Callable | None = None,
) -> None:
    if launcher is None:
        launcher = _get_compiled_kimi_topk16(threads)
    launcher(
        router_logits_ptr,
        correction_bias_ptr,
        output_weights_ptr,
        output_ids_ptr,
        rows,
    )


__all__ = [
    "all_gather_heads",
    "all_gather_pair",
    "all_gather_pair_kimi_topk",
    "kimi_topk16",
    "lse_reduce_scatter",
]
