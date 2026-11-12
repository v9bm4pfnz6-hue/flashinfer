from __future__ import annotations

from types import SimpleNamespace

import torch

from b12x.comm import pcie
from b12x.comm.pcie import _dcp_a2a_cute as kernels
from b12x.comm.pcie._tuning import SURFACES
from b12x.comm.pcie.pcie_dcp_a2a import SUPPORTED_WORLD_SIZES, _staging_layout
from b12x._lib.compile_plan import ProgramKey


def test_dcp_world3_supported_and_surfaces_registered() -> None:
    assert 3 in SUPPORTED_WORLD_SIZES
    for surface in (
        "DcpAllToAll.lse_reduce_scatter",
        "DcpAllToAll.all_gather_heads",
        "DcpAllToAll.all_gather_pair",
        "DcpAllToAll.kimi_topk16",
        "DcpAllToAllPool.lse_reduce_scatter",
        "DcpAllToAllPool.all_gather_heads",
    ):
        assert 3 in SURFACES[surface], surface


def test_dcp_world3_staging_layout_and_direct_plan() -> None:
    layout = _staging_layout(
        signal_bytes=16384,
        world_size=3,
        max_batch_size=32,
        total_heads=33,
        head_dim=512,
        query_head_dim=576,
    )
    assert layout.output_capacity_elems >= 32 * 33 * 576
    assert layout.lse_capacity >= 32 * 33
    assert layout.staging1_offset >= layout.staging0_offset + layout.slot_bytes

    fake_rt = SimpleNamespace(
        world_size=3,
        rank=1,
        device=torch.device('cpu'),
        max_batch_size=32,
        total_heads=33,
        heads_per_rank=11,
        head_dim=512,
        query_head_dim=576,
        _slot_bytes=layout.slot_bytes,
        _signal_ptrs=(100, 200, 300),
        _signal_bytes=16384,
        _threads_override=0,
        _block_limit_override=64,
        _resolve_launch_config=lambda threads, block_limit, max_threads=512: (min(threads, max_threads), block_limit),
    )
    q_in = torch.zeros((4, 11, 576), dtype=torch.float8_e4m3fn)
    q_out = torch.zeros((4, 33, 576), dtype=torch.float8_e4m3fn)
    ag_q = pcie.query_from_runtime(
        fake_rt, surface='DcpAllToAll.all_gather_heads', call={'local_input': q_in, 'out': q_out}
    )
    ag_plan = pcie.plan(ag_q, runtime=fake_rt)
    assert ag_plan.query.world_size == 3 and ag_plan.query.rank == 1

    part = torch.zeros((4, 33, 512), dtype=torch.bfloat16)
    lse = torch.zeros((4, 33), dtype=torch.float32)
    lse_q = pcie.query_from_runtime(
        fake_rt, surface='DcpAllToAll.lse_reduce_scatter', call={'partial_output': part, 'partial_lse': lse}
    )
    lse_plan = pcie.plan(lse_q, runtime=fake_rt)
    assert lse_plan.query.world_size == 3 and lse_plan.query.rank == 1


def _declared_plans(world_size: int) -> dict:
    """Head-gather and LSE reduce-scatter plans of rank 1 for four rows and eleven heads per rank."""
    total_heads = 11 * world_size
    layout = _staging_layout(
        signal_bytes=16384,
        world_size=world_size,
        max_batch_size=32,
        total_heads=total_heads,
        head_dim=512,
        query_head_dim=576,
    )
    runtime = SimpleNamespace(
        world_size=world_size,
        rank=1,
        device=torch.device('cpu'),
        max_batch_size=32,
        total_heads=total_heads,
        heads_per_rank=11,
        head_dim=512,
        query_head_dim=576,
        _slot_bytes=layout.slot_bytes,
        _signal_ptrs=tuple(100 * (peer + 1) for peer in range(world_size)),
        _signal_bytes=16384,
        _threads_override=0,
        _block_limit_override=64,
        _resolve_launch_config=lambda threads, block_limit, max_threads=512: (min(threads, max_threads), block_limit),
    )
    calls = {
        'DcpAllToAll.all_gather_heads': {
            'local_input': torch.zeros((4, 11, 576), dtype=torch.float8_e4m3fn),
            'out': torch.zeros((4, total_heads, 576), dtype=torch.float8_e4m3fn),
        },
        'DcpAllToAll.lse_reduce_scatter': {
            'partial_output': torch.zeros((4, total_heads, 512), dtype=torch.bfloat16),
            'partial_lse': torch.zeros((4, total_heads), dtype=torch.float32),
        },
    }
    return {
        surface: pcie.plan(pcie.query_from_runtime(runtime, surface=surface, call=call), runtime=runtime)
        for surface, call in calls.items()
    }


def test_dcp_world3_declares_its_launch_like_world9_without_a_transport_race() -> None:
    """Two, four and eight ranks race transports for the head gather and the LSE reduce-scatter.

    Three ranks declare the caller's launch, as nine do: the three subgroups of a nine-rank world
    prepare the same collective side by side and take one launch geometry from their caller.
    """
    three, four, nine = (_declared_plans(world_size) for world_size in (3, 4, 9))
    for surface in ('DcpAllToAll.all_gather_heads', 'DcpAllToAll.lse_reduce_scatter'):
        assert three[surface].contract == nine[surface].contract, surface
        assert three[surface].contract != four[surface].contract, surface


def test_dcp_world3_lse_push_uses_rotated_perfect_matching(monkeypatch) -> None:
    compiled = []

    def fake_compile(launch, *args, compile_spec, **kwargs):
        def raw(*a, **k):
            return None

        raw.__b12x_programs__ = (ProgramKey('cute', 'test', 'dcp-w3-lse'),)
        compiled.append((launch, compile_spec))
        return raw

    monkeypatch.setattr(kernels, 'b12x_compile', fake_compile)
    monkeypatch.setattr(kernels, 'raise_if_kernel_resolution_frozen', lambda *a, **k: None)
    monkeypatch.setattr(kernels, '_u32_ptr', lambda *a, **k: 0)
    monkeypatch.setattr(kernels, '_f32_ptr', lambda *a, **k: 0)
    monkeypatch.setattr(kernels, '_u8_ptr', lambda *a, **k: 0)
    monkeypatch.setattr(kernels, 'current_cuda_stream', lambda: 0)

    for rk in range(3):
        kernels._get_compiled_lse_reduce_scatter.__wrapped__(3, rk, 'bf16', 256, True)
    orders = {launch._rank: launch._destination_order for launch, _ in compiled}
    assert all(launch._push and launch._indexed_push for launch, _ in compiled)
    assert orders == {0: (0, 1, 2), 1: (1, 2, 0), 2: (2, 0, 1)}
    # At every step, the 3 ranks target 3 distinct destinations (no congestion).
    for step in range(3):
        assert {orders[rk][step] for rk in range(3)} == {0, 1, 2}
