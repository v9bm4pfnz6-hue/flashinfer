"""TP9 full-width prefill reduction on the 5|4 PCIe switch tree.

The producer publishes each 64-row tile only after all its column CTAs finish.
Peer DMA ships original BF16 contributions within a side and FP32 carries
between sides. The result stays at the row owner until its consumer runs.
"""

from dataclasses import dataclass
from functools import lru_cache

import torch
import triton
import triton.language as tl

from .pcie_dma import _device_view

WORLD, ROWS, WIDTH, TILE, PIECES = 9, 2304, 7168, 64, 4
TILES = WORLD * PIECES
ELEMENTS = TILE * WIDTH
SIDES = ((8, 0, 1, 2, 3), (4, 5, 6, 7))
LOCAL_READY = 12 * TILES
BCAST_READY = LOCAL_READY + TILES
FLAG_WORDS = BCAST_READY + TILES
LOCAL_INPUT = 1
MISSING = -1

# Foreign FP32 combiner for each of an owner's four producer tiles.
COMBINERS = (
    (7, 5, 4, 7), (6, 7, 7, 4), (5, 6, 6, 6),
    (5, 4, 7, 5), (2, 1, 8, 0), (0, 8, 8, 8),
    (8, 2, 0, 3), (3, 8, 8, 1), (5, 4, 6, 4),
)

# Parent of each receiver, indexed by the row owner and receiver. The owner's
# -1 entry roots its tree. The three phases send one whole shard across the
# bridge and one into each other leaf. The choice of forwarders accounts for
# the attention and MoE traffic already using the paired uplinks.
PREFIX_PARENTS = (
    (-1, 0, 3, 0, 5, 0, 5, 6, 3),
    (1, -1, 1, 2, 6, 4, 1, 6, 2),
    (1, 2, -1, 2, 5, 6, 2, 6, 1),
    (3, 0, 3, -1, 7, 4, 7, 3, 0),
    (1, 8, 3, 8, -1, 4, 7, 4, 4),
    (8, 0, 8, 2, 5, -1, 7, 5, 5),
    (8, 0, 3, 8, 5, 6, -1, 6, 6),
    (1, 8, 8, 2, 7, 4, 7, -1, 7),
    (1, 8, 3, 8, 8, 4, 7, 4, -1),
)


@lru_cache(maxsize=1)
def prefix_phases():
    phases = [[], [], []]
    for owner, parents in enumerate(PREFIX_PARENTS):
        arrived = {owner}
        for phase in phases:
            children = [r for r, parent in enumerate(parents) if r not in arrived and parent in arrived]
            phase.extend((parents[child], owner, child) for child in children)
            arrived.update(children)
        assert len(arrived) == WORLD
    return tuple(tuple(phase) for phase in phases)


@dataclass(frozen=True)
class Copy:
    tile: int
    target: int
    offset: int
    flag: int
    nbytes: int


@dataclass(frozen=True)
class Sum:
    tile: int
    inputs: tuple
    flags: tuple
    send: Copy | None
    fp32: bool


def route(owner, piece):
    combiner = COMBINERS[owner][piece]
    far = SIDES[1] if owner in SIDES[0] else SIDES[0]
    order = [(owner + 1 + i) % WORLD for i in range(WORLD)]
    start = next(i for i, rank in enumerate(order) if rank in far)
    end = start + len(far)
    assert set(order[start:end]) == set(far) and combiner in far
    edges = tuple(
        (sender, child) for phase in prefix_phases()
        for sender, source, child in phase if source == owner
    )
    return combiner, order[:start], order[start:end], order[end:], edges


@lru_cache(maxsize=2)
def schedule(ordered):
    """Offsets are relative to the pre-existing, serially leased DMA ring arena."""
    cursors = [0] * WORLD
    copies, sums, broadcast = ([[] for _ in range(WORLD)] for _ in range(3))
    for tile in range(TILES):
        chunk, piece = divmod(tile, PIECES)
        # Match the deployed all-reduce: chunk c starts at c and finishes on c-1.
        owner = (chunk - 1) % WORLD
        combiner, first, far, last, edges = route(owner, piece)
        near = first + last

        def reserve(dst, flag, bytes_per_element):
            offset = cursors[dst]
            nbytes = ELEMENTS * bytes_per_element
            cursors[dst] += nbytes
            return Copy(tile, dst, offset, tile * 12 + flag, nbytes)

        def operands(dst, members):
            refs = {}
            for src in members:
                if src == dst:
                    refs[src] = (LOCAL_INPUT, LOCAL_READY + tile)
                else:
                    msg = reserve(dst, src, 2)
                    copies[src].append(msg)
                    refs[src] = (msg.offset, msg.flag)
            return refs

        near_refs, far_refs = operands(owner, near), operands(combiner, far)

        def term(msg, fp32):
            return msg.offset + (2 if fp32 else 0), msg.flag

        def instruction(dst, refs, outgoing, fp32):
            assert 1 <= len(refs) <= 6
            sums[dst].append(
                Sum(
                    tile,
                    tuple(x for x, _ in refs),
                    tuple(f for _, f in refs),
                    outgoing,
                    fp32,
                )
            )

        carry = []
        if ordered and first:
            use_fp32 = len(first) > 1
            msg = reserve(combiner, 9, 4 if use_fp32 else 2)
            instruction(owner, [near_refs[r] for r in first], msg, use_fp32)
            carry = [term(msg, use_fp32)]
        partial = reserve(owner, 10, 4)
        instruction(combiner, carry + [far_refs[r] for r in far], partial, True)
        final = (
            [term(partial, True)] + [near_refs[r] for r in last]
            if ordered
            else [near_refs[r] for r in near] + [term(partial, True)]
        )
        instruction(owner, final, None, False)
        for rank in range(WORLD):
            children = tuple(b for a, b in edges if a == rank)
            broadcast[rank].append((tile, owner == rank, children))
    # The compute stream drains each intermediate DMA before reusing its staging tile.
    temporary = max(cursors)
    return copies, sums, broadcast, temporary, temporary + ELEMENTS * 4


@triton.jit
def _project_tiles(
    X,
    Weight,
    Addend,
    Out,
    Counts,
    Flags,
    Epoch,
    K: tl.constexpr,
    WK: tl.constexpr,
    ADD: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # Adjacent CTAs finish the columns of one row tile before moving on to
    # another owner. A row-fast grid would delay all ready flags until late in GEMM.
    nt, tile = tl.program_id(0), tl.program_id(1)
    m = tile * BM + tl.arange(0, BM)
    n = nt * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for step in range(tl.cdiv(K, BK)):
        kk = step * BK + k
        a = tl.load(X + m[:, None] * K + kk[None, :], kk[None, :] < K, other=0)
        b = tl.load(Weight + n[None, :] * WK + kk[:, None], kk[:, None] < K, other=0)
        acc = tl.dot(a, b, acc)
    value = acc.to(tl.bfloat16)
    pos = m[:, None] * N + n[None, :]
    if ADD:
        value = (value.to(tl.float32) + tl.load(Addend + pos).to(tl.float32)).to(
            tl.bfloat16
        )
    tl.store(Out + pos, value)
    tl.debug_barrier()
    previous = tl.atomic_add(Counts + tile, 1, sem="acq_rel", scope="gpu")
    if previous == tl.cdiv(N, BN) - 1:
        tl.atomic_xchg(
            Flags + LOCAL_READY_CONST + tile, tl.load(Epoch), sem="release", scope="sys"
        )


# A constexpr global is usable in Triton as well as regular Python on both the
# offline compiler and the device interpreter.
LOCAL_READY_CONST = tl.constexpr(LOCAL_READY)


@triton.jit(do_not_specialize=["slot"])
def _publish(Peer, Epoch, slot):
    tl.atomic_xchg(Peer + slot, tl.load(Epoch), sem="release", scope="sys")


@triton.jit(do_not_specialize=["slot"])
def _wait_one(Flags, Epoch, slot):
    expected = tl.load(Epoch)
    val = tl.inline_asm_elementwise(
        "ld.acquire.sys.global.u32 $0, [$1];",
        "=r,l",
        [Flags + slot],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
    while val != expected:
        val = tl.inline_asm_elementwise(
            "ld.acquire.sys.global.u32 $0, [$1];",
            "=r,l",
            [Flags + slot],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )


@triton.jit(do_not_specialize=["command"])
def _wait_inputs(Flags, Epoch, Tables, command):
    expected = tl.load(Epoch)
    for i in tl.static_range(6):
        flag = tl.load(Tables + command * 6 + i)
        if flag >= 0:
            val = tl.inline_asm_elementwise(
                "ld.acquire.sys.global.u32 $0, [$1];",
                "=r,l",
                [Flags + flag],
                dtype=tl.int32,
                is_pure=False,
                pack=1,
            )
            while val != expected:
                val = tl.inline_asm_elementwise(
                    "ld.acquire.sys.global.u32 $0, [$1];",
                    "=r,l",
                    [Flags + flag],
                    dtype=tl.int32,
                    is_pure=False,
                    pack=1,
                )


@triton.jit(do_not_specialize=["command", "tile", "dst_offset"])
def _side_sum(
    Local,
    Arena,
    Tables,
    Output,
    command,
    tile,
    dst_offset,
    ELEMS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0, tl.float32)
    for i in tl.static_range(6):
        ref = tl.load(Tables + command * 6 + i)
        if ref >= 0:
            if ref == 1:
                value = tl.load(Local + tile * ELEMS + x).to(tl.float32)
            elif ref % 4 == 2:
                value = tl.load((Arena + ref - 2).to(tl.pointer_type(tl.float32)) + x)
            else:
                value = tl.load((Arena + ref).to(tl.pointer_type(tl.bfloat16)) + x).to(
                    tl.float32
                )
            if i == 0:
                acc = value
            else:
                acc = value + acc
    tl.store(Output + dst_offset + x, acc)


class SidePipeline:
    """Tile producer, raw operand delivery, side reduction and the final row owner.

    The caller supplies a release barrier and leases the main prefill ring's
    scratch exclusively. Flags and epochs are separate from scratch because
    the ordinary latent/expert ring writes that scratch between side operations.
    """

    def __init__(self, runtime, shared, *, ordered=False):
        self.runtime, self.shared = runtime, shared
        self.rank, self.device = runtime.rank, runtime.device
        if (
            runtime.world_size != WORLD
            or runtime.direct_mode != "fp32"
            or shared.world != WORLD
        ):
            raise ValueError("side prefill requires the TP9 ordered FP32 DMA transport")
        all_copies, all_sums, _, self.temporary, required = schedule(ordered)
        self.copies, self.sums = all_copies[self.rank], all_sums[self.rank]
        self.arena_bytes = 16 * runtime.shard_capacity
        if max(required, ROWS * WIDTH * 2) > self.arena_bytes:
            raise ValueError("side prefill inbox exceeds the existing ring arena")
        self.bases = [runtime._scratch_ptr(r, 0) for r in range(WORLD)]
        self.arena = _device_view(
            self.bases[self.rank], self.arena_bytes, torch.uint8, self.device
        )
        self.flags = shared.staging.view(torch.int32).flatten()
        if self.flags.numel() < FLAG_WORDS + 1 + TILES:
            raise ValueError("insufficient side completion flags")
        self.peer_flags = [
            _device_view(p, FLAG_WORDS, torch.int32, self.device) for p in shared.peers
        ]
        # These are shared across both MTP variants so an intervening graph cannot
        # observe another variant's flags as the next local epoch.
        self.epoch = self.flags[FLAG_WORDS : FLAG_WORDS + 1]
        self.counts = self.flags[FLAG_WORDS + 1 : FLAG_WORDS + 1 + TILES]
        self.terms = torch.tensor(
            [s.inputs + (MISSING,) * (6 - len(s.inputs)) for s in self.sums],
            dtype=torch.int32,
            device=self.device,
        )
        self.waits = torch.tensor(
            [s.flags + (MISSING,) * (6 - len(s.flags)) for s in self.sums],
            dtype=torch.int32,
            device=self.device,
        )
        self.producer = torch.cuda.Stream(device=self.device)
        self.sender = torch.cuda.Stream(device=self.device)
        self.reducer = torch.cuda.Stream(device=self.device)

    def arena_view(self, offset, shape, dtype):
        import math

        item = torch.empty((), dtype=dtype).element_size()
        count = math.prod(shape)
        if offset % item or offset + count * item > self.arena_bytes:
            raise ValueError("view outside shared prefill arena")
        return self.arena.narrow(0, offset, count * item).view(dtype).view(shape)

    def copy(self, destination, source, nbytes, stream):
        self.runtime._ipc.cudaMemcpyAsync(
            destination, source, nbytes, stream.cuda_stream
        )

    def signal(self, target, slot):
        _publish[(1,)](self.peer_flags[target], self.epoch, slot, num_warps=1)

    def warm(self, example, owned):
        """Load every polling and reduction launch using already-satisfied local flags."""
        self.epoch.fill_(1)
        self.flags.fill_(1)
        _publish[(1,)](self.flags, self.epoch, 0, num_warps=1)
        for msg in self.copies:
            _wait_one[(1,)](self.flags, self.epoch, LOCAL_READY + msg.tile, num_warps=1)
        temp16 = self.arena_view(self.temporary, (ELEMENTS,), torch.bfloat16)
        temp32 = self.arena_view(self.temporary, (ELEMENTS,), torch.float32)
        for i, s in enumerate(self.sums):
            _wait_inputs[(1,)](self.flags, self.epoch, self.waits, i, num_warps=1)
            dest = owned if s.send is None else (temp32 if s.fp32 else temp16)
            _side_sum[(ELEMENTS // 512,)](
                example,
                self.arena,
                self.terms,
                dest,
                i,
                s.tile,
                s.tile % PIECES * ELEMENTS if s.send is None else 0,
                ELEMS=ELEMENTS,
                BLOCK=512,
                num_warps=4,
            )

    def project_reduce(self, source, weight, addend, local, owned, fence):
        if (
            source.shape[0] != ROWS
            or local.shape != (ROWS, WIDTH)
            or owned.shape != (ROWS // WORLD, WIDTH)
        ):
            raise ValueError(
                "side wave must contain 2,304 rows and 7,168 output columns"
            )
        if not (
            source.is_contiguous()
            and weight.is_contiguous()
            and local.is_contiguous()
            and owned.is_contiguous()
        ):
            raise ValueError(
                "side projection requires contiguous source, weight and output views"
            )
        if addend is not None and (
            not addend.is_contiguous() or addend.shape != local.shape
        ):
            raise ValueError("shared-expert addend has a different output geometry")
        main = torch.cuda.current_stream(self.device)
        self.counts.zero_()
        self.epoch.add_(1)
        for stream in (self.producer, self.sender, self.reducer):
            stream.wait_stream(main)
        with torch.cuda.stream(self.producer):
            _project_tiles[(WIDTH // 128, TILES)](
                source,
                weight,
                local if addend is None else addend,
                local,
                self.counts,
                self.flags,
                self.epoch,
                K=source.shape[1],
                WK=weight.shape[1],
                ADD=addend is not None,
                N=WIDTH,
                BM=TILE,
                BN=128,
                BK=32,
                num_warps=4,
                num_stages=3,
            )
        with torch.cuda.stream(self.sender):
            for msg in self.copies:
                _wait_one[(1,)](
                    self.flags, self.epoch, LOCAL_READY + msg.tile, num_warps=1
                )
                self.copy(
                    self.bases[msg.target] + msg.offset,
                    local.data_ptr() + msg.tile * ELEMENTS * 2,
                    msg.nbytes,
                    self.sender,
                )
                self.signal(msg.target, msg.flag)
        with torch.cuda.stream(self.reducer):
            temp16 = self.arena_view(self.temporary, (ELEMENTS,), torch.bfloat16)
            temp32 = self.arena_view(self.temporary, (ELEMENTS,), torch.float32)
            for i, s in enumerate(self.sums):
                _wait_inputs[(1,)](self.flags, self.epoch, self.waits, i, num_warps=1)
                dest = owned if s.send is None else (temp32 if s.fp32 else temp16)
                _side_sum[(ELEMENTS // 512,)](
                    local,
                    self.arena,
                    self.terms,
                    dest,
                    i,
                    s.tile,
                    s.tile % PIECES * ELEMENTS if s.send is None else 0,
                    ELEMS=ELEMENTS,
                    BLOCK=512,
                    num_warps=4,
                )
                if s.send is not None:
                    msg = s.send
                    self.copy(
                        self.bases[msg.target] + msg.offset,
                        dest.data_ptr(),
                        msg.nbytes,
                        self.reducer,
                    )
                    self.signal(msg.target, msg.flag)
        for stream in (self.producer, self.sender, self.reducer):
            main.wait_stream(stream)
        fence()

    def gather_prefix(self, prefix, fence):
        """Gather whole residual shards after their four producer tiles have been consumed."""
        if prefix.shape != (ROWS, WIDTH) or prefix.dtype != torch.bfloat16 or not prefix.is_contiguous():
            raise ValueError("side gather requires one contiguous BF16 residual wave")
        main = torch.cuda.current_stream(self.device)
        shard_bytes = PIECES * ELEMENTS * 2
        local = self.bases[self.rank]
        output = prefix.data_ptr()
        for phase in prefix_phases():
            for sender, owner, child in phase:
                if sender != self.rank:
                    continue
                offset = ((owner + 1) % WORLD) * shard_bytes
                source = output if owner == self.rank else local
                self.copy(self.bases[child] + offset, source + offset, shard_bytes, main)
            # Every rank participates so forwarders see all peer DMA from this phase.
            fence()
        start = ((self.rank + 1) % WORLD) * shard_bytes
        end = start + shard_bytes
        if start:
            self.copy(output, local, start, main)
        if end < WORLD * shard_bytes:
            self.copy(output + end, local + end, WORLD * shard_bytes - end, main)
        # A peer may lease the same arena for the next reduction after this barrier.
        fence()
