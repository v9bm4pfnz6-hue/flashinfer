"""Prepared launch ownership for the fixed PCIe DMA all-reduce channel."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x.preparation import (
    FrozenMapping,
    MemoryRequirements,
    PersistentMemory,
    Plan,
    PreparedCall,
    current_plan,
)

from ._dma_kernels import DmaLaunchers, compile_launchers
from ._tuning import PcieConfig, PcieQuery, TUNING

_SURFACE = "DmaAllReduce.all_reduce"


def _require(call: FrozenMapping, *names: str) -> dict[str, object]:
    values = dict(call)
    missing = [name for name in names if name not in values]
    if missing:
        raise ValueError(f"DMA preparation call metadata misses {missing}")
    return values


def query_from_runtime(runtime, *, surface: str, call) -> PcieQuery:
    """Snapshot immutable DMA channel metadata without serializing IPC owners."""

    if surface != _SURFACE:
        raise ValueError(f"DMA preparation does not own PCIe surface {surface!r}")
    values = FrozenMapping(
        {
            "max_bytes": int(runtime.max_bytes),
            "wire_mode": str(runtime._fp8),
            "bf16_gather": bool(runtime._bf16_gather),
            "pieces_override": int(runtime._pieces_override),
            "a2a_chunks_override": int(runtime._a2a_chunks_override),
            # Present only for a tree channel, so ring queries keep their identity.
            **({"tree": str(runtime.tree)} if getattr(runtime, "tree", None) else {}),
            # Present only when the first reduce hop carries BF16 values.
            **({"bf16_first_hop": True} if getattr(runtime, "_bf16_first_hop", False) else {}),
            **({"direct_mode": str(runtime.direct_mode)} if getattr(runtime, "direct_mode", "") else {}),
            **dict(call),
        }
    )
    _require(
        values,
        "max_bytes",
        "wire_mode",
        "bf16_gather",
        "pieces_override",
        "a2a_chunks_override",
    )
    if int(values["max_bytes"]) != int(runtime.max_bytes):
        raise ValueError("DMA preparation max_bytes differs from its runtime channel")
    if str(values["wire_mode"]) != runtime._fp8:
        raise ValueError("DMA preparation wire mode differs from its runtime channel")
    if bool(values["bf16_gather"]) != bool(runtime._bf16_gather):
        raise ValueError(
            "DMA preparation BF16 broadcast mode differs from its runtime channel"
        )
    if (
        int(values["pieces_override"]) != runtime._pieces_override
        or int(values["a2a_chunks_override"]) != runtime._a2a_chunks_override
    ):
        raise ValueError(
            "DMA preparation crossover metadata differs from its runtime channel"
        )
    setup = FrozenMapping(
        {
            "shard_capacity": int(runtime.shard_capacity),
            "flag_slots": 256,
            "flag_stride": 128,
            "steps": 2 * (int(runtime.world_size) - 1),
            "slab_nbytes": int(runtime._slab_nbytes)
            if getattr(runtime, "tree", None)
            else 256 * 128
            + 2 * (int(runtime.world_size) - 1) * int(runtime.shard_capacity),
            "stage_nbytes": 0
            if runtime._fp8_stage is None
            else int(runtime._fp8_stage.numel()),
            "stage_stride": int(runtime._fp8_stage_stride),
            "bf16_stage_nbytes": 0
            if runtime._bf16_stage is None
            else int(runtime._bf16_stage.numel()),
            **(
                {"tree_stage_nbytes": int(runtime._tree_stage.numel())}
                if getattr(runtime, "tree", None)
                else {}
            ),
            **(
                {"direct_stage_nbytes": int(runtime._direct_stage.numel())}
                if getattr(runtime, "_direct_stage", None) is not None
                else {}
            ),
        }
    )
    return PcieQuery(
        surface=surface,
        world_size=int(runtime.world_size),
        rank=int(runtime.rank),
        topology="pcie_ipc",
        call=values,
        setup=setup,
    )


def query_from_metadata(
    runtime,
    *,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    strides: tuple[int, ...] | None = None,
    alignment: int = 16,
) -> PcieQuery:
    """Snapshot a concrete DMA invocation without allocating an activation."""
    if not shape or any(type(extent) is not int or extent <= 0 for extent in shape):
        raise ValueError("DMA metadata requires a positive shape")
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("DMA metadata dtype is unsupported")
    count = 1
    for extent in shape:
        count *= extent
    contiguous = []
    stride = 1
    for extent in reversed(shape):
        contiguous.append(stride)
        stride *= extent
    contiguous = tuple(reversed(contiguous))
    if strides is None:
        strides = contiguous
    if tuple(strides) != contiguous or alignment < 16 or alignment & (alignment - 1):
        raise ValueError("DMA metadata requires contiguous aligned input")
    direct_mode = getattr(runtime, 'direct_mode', '')
    align_group = 128 if direct_mode else 8
    if count % (int(runtime.world_size) * align_group):
        raise ValueError("DMA metadata does not satisfy native shard alignment")
    max_cap = (
        max(int(runtime.max_bytes), int(getattr(runtime, '_direct_max_shard_elems', 0)) * int(runtime.world_size) * 2)
        if direct_mode
        else int(runtime.max_bytes)
    )
    if count * dtype.itemsize > max_cap:
        raise ValueError("DMA metadata exceeds existing runtime capacity")
    return query_from_runtime(
        runtime,
        surface=_SURFACE,
        call=FrozenMapping(
            {
                "shape": tuple(shape),
                "dtype": str(dtype).removeprefix("torch."),
                "strides": tuple(strides),
                "alignment": alignment,
            }
        ),
    )


def gather_query_from_metadata(
    runtime, *, shape: tuple[int, ...], dtype: torch.dtype
) -> PcieQuery:
    """Snapshot a ring all-gather of one `shape` segment per rank on a DMA channel.

    The gather runs the channel's copy and flag programs, so its plan compiles what a reduction's
    plan compiles; the operation and the segment are part of the query, not of the code.
    """
    if not shape or any(type(extent) is not int or extent <= 0 for extent in shape):
        raise ValueError("DMA gather metadata requires a positive shape")
    count = 1
    for extent in shape:
        count *= extent
    nbytes = count * dtype.itemsize
    if nbytes % 16 or nbytes > int(runtime.gather_capacity):
        raise ValueError(
            "DMA gather segments are whole 16-byte packs within the ring's shard capacity"
        )
    call = {"operation": "all_gather", "shape": tuple(shape),
            "dtype": str(dtype).removeprefix("torch.")}
    from ._dcp_a2a_cute import gather_island_design
    if (runtime.world_size == 9 and getattr(runtime, "direct_mode", "") == "fp32"
            and dtype == torch.bfloat16 and len(shape) == 2 and shape[1] == 624
            and shape[0] in (512, 1024, 1280, 1536, 1792, 2048, 2304)
            and gather_island_design(9) == "side-entry"):
        # Each copy engine forwards the first half of a packed TP9 routing shard
        # while the second arrives. The registered slot and FP32 words stay intact.
        call["gather_pieces"] = 2
    return query_from_runtime(runtime, surface=_SURFACE, call=FrozenMapping(call))


def accumulate_variants(call, tree=()) -> tuple:
    """Accumulate kernels of a channel: a tree's schedule variants, and for a ring whose first
    reduce hop carries BF16 the sum of one BF16 piece and one FP32 partial stored as FP32."""
    return tuple(tree) + (((1, 1, False),) if call.get("bf16_first_hop") else ())


@program_cache(scope="preparation")
def compile_dma_surface(query_payload, ordinal: int) -> DmaLaunchers:
    """Compiler-pool factory using only query metadata and native factories."""

    import torch

    query = PcieQuery(**dict(query_payload))
    values = _require(query.call, "wire_mode")
    variants = ()
    if values.get("tree"):
        from ._dma_tree import schedule, topology

        routing = topology(str(values["tree"]))
        variants = tuple(
            sorted({variant for pieces in (1, 2, 4) for variant in schedule(routing, pieces).variants})
        )
    variants = accumulate_variants(values, variants)
    direct_mode = str(values.get("direct_mode", ""))
    direct_variants = (("bf16", direct_mode), (direct_mode, direct_mode), (direct_mode, "bf16")) if direct_mode else ()
    with torch.cuda.device(int(ordinal)):
        return compile_launchers(
            world_size=query.world_size,
            wire_mode=str(values["wire_mode"]),
            tree_variants=variants,
            direct_variants=direct_variants,
        )


@dataclass(frozen=True)
class _DmaExecutionState:
    query: PcieQuery
    runtime: object
    launchers: DmaLaunchers

    def require_runtime(self, runtime) -> None:
        if runtime is not self.runtime:
            raise ValueError("DMA plan belongs to a different native runtime channel")
        if (runtime.rank, runtime.world_size) != (
            self.query.rank,
            self.query.world_size,
        ):
            raise ValueError("DMA runtime rank or world size differs from preparation")

    def run(self, inp, *, out=None):
        return self.runtime._run_prepared(inp, out=out, state=self)

    def run_reduce_scatter(self, inp, *, out):
        self.require_runtime(self.runtime)
        torch.cuda.set_device(self.runtime.device)
        return self.runtime._run_direct_bf16(inp, out, reduce_scatter_only=True)

    def prime_reduce_scatter(self, inp, *, out) -> None:
        self.runtime._prime_prepared(self)
        self.run_reduce_scatter(inp, out=out)

    def run_gather(self, slots):
        """Ring/multicast all-gather into the runtime's gather_slots view; release_gather ends it."""
        self.require_runtime(self.runtime)
        torch.cuda.set_device(self.runtime.device)
        use_mcast = (
            getattr(self.runtime, "_mcast", None) is not None
            and slots.data_ptr() == self.runtime._mcast.recv_va
        )
        self.runtime._run_gather(
            self.runtime._gather_segment_bytes(slots),
            pieces=self.query.call.get("gather_pieces"),
            use_mcast=use_mcast,
        )
        return slots

    def release_gather(self) -> None:
        use_mcast = (
            getattr(self.runtime, "_mcast", None) is not None
            and self.runtime._gather_uses_mcast_for_query(self.query)
        )
        self.runtime._release_gather(use_mcast=use_mcast)

    def prime_gather(self, slots) -> None:
        """Load the channel's kernels before the first gather waits on a flag, then gather once."""
        self.runtime._prime_prepared(self)
        self.run_gather(slots)
        self.release_gather()

    def prime(self, inp, *, out) -> None:
        """Prime the actual caller-owned collective transport after loading code."""
        if self.runtime._fp8 and (
            inp.dtype is not torch.bfloat16
            or inp.numel() // self.runtime.world_size % 128
        ):
            raise ValueError(
                "compressed DMA preparation requires a BF16 priming input with "
                "128-element shard alignment"
            )
        self.runtime._prime_prepared(self)
        self.run(inp, out=out)


def prepared_call(state: object, *, inp, out) -> PreparedCall:
    """Build a priming call from actual channel input/output buffers."""

    if not isinstance(state, _DmaExecutionState):
        raise TypeError("DMA prepared call requires its materialized state")
    if out is None:
        raise ValueError("DMA collective priming requires an actual output buffer")
    return PreparedCall(run=lambda: state.prime(inp, out=out), capture_safe=False)


def plan(
    query: PcieQuery,
    *,
    runtime,
    invocation: FrozenMapping = FrozenMapping(),
    override: PcieConfig | None = None,
) -> Plan:
    """Declare the caller-owned DMA channel; no channel resource is created."""

    if not isinstance(query, PcieQuery) or query.surface != _SURFACE:
        raise TypeError("DMA plan requires a DmaAllReduce PcieQuery")
    if runtime is None:
        raise TypeError("DMA declarations require the existing IPC runtime channel")
    if invocation:
        raise ValueError("DMA invocation semantics belong in PcieQuery.call")
    if (runtime.rank, runtime.world_size) != (query.rank, query.world_size):
        raise ValueError("DMA query does not match its runtime channel")

    payload = TUNING.encode_query(query)

    def compile_jobs(config, device):
        return (
            CompileJob.create(
                "b12x.comm.pcie._dma_preparation:compile_dma_surface",
                payload,
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def memory(config, device):
        del config, device
        required = (
            int(query.setup["slab_nbytes"])
            + int(query.setup["stage_nbytes"])
            + int(query.setup["bf16_stage_nbytes"])
            + int(query.setup.get("tree_stage_nbytes", 0))
            + int(query.setup.get("direct_stage_nbytes", 0))
            + 3 * int(query.setup["flag_slots"]) * 4
        )
        # The runtime owns its IPC slab/stage before declaration; preparation
        # retains and reports the exact pre-existing resident envelope.
        return MemoryRequirements(
            persistent=(
                PersistentMemory(
                    key=(current_plan(), "pcie_dma_channel"),
                    required_nbytes=required,
                    resident_nbytes=required,
                ),
            )
        )

    def materialize(selection, device):
        from b12x._lib.compile_plan import load_programs

        del selection
        launchers = load_programs(compile_dma_surface(payload, device.ordinal))
        runtime._kernels.install(launchers)
        return _DmaExecutionState(query, runtime, launchers)

    return Plan(
        contract=TUNING,
        query=query,
        invocation=FrozenMapping(invocation),
        override=override,
        _compile_jobs=compile_jobs,
        _memory_requirements=memory,
        _materialize=materialize,
        _device=runtime.device,
    )


__all__ = ["gather_query_from_metadata", "plan", "prepared_call", "query_from_runtime"]
