"""B12X_W4A16_PREFILL_TABLE: direct decode table for large-M Trellis prefill blocks.

Mode 1 applies it to launches of 1,536 to 2,560 tokens. Mode 2 applies it to every launch of 1,024 tokens
and more: 32-row blocks below 1,536 tokens, 48-row blocks from there. Policy table, decode-size gate, and
the kernel geometry it selects (constructed, not compiled).

B12X_W4A16_NONCOOP_PREFILL_SMS: launches of 512 tokens and more are built for a launch that is not
cooperative, on a grid capped at that many SMs.
"""
from __future__ import annotations

import pytest

from b12x.moe._shared.kernels.w4a16.host import (
    trellis_prefill_launch_shape,
    trellis_prefill_table_shape,
)


@pytest.mark.parametrize("shapes", ["0", "1"])
@pytest.mark.parametrize("m", [1, 2, 4, 8, 16, 17, 32, 128, 1024, 1536, 2048, 2560, 3072])
def test_off_by_default(monkeypatch, shapes, m):
    monkeypatch.delenv("B12X_W4A16_PREFILL_TABLE", raising=False)
    monkeypatch.setenv("B12X_W4A16_PREFILL_SHAPES", shapes)
    assert trellis_prefill_table_shape(m) is None
    shape = trellis_prefill_launch_shape(m)
    assert shape is None or shape["trellis_decode_table"] != "full1"


# Mode 2 starts at 1,024 tokens, mode 1 at 1,536.
_UNTOUCHED = [1, 2, 3, 4, 5, 8, 12, 16, 17, 32, 64, 127, 128, 512, 1023]


@pytest.mark.parametrize("shapes", ["0", "1"])
@pytest.mark.parametrize(
    "mode,m", [(mode, m) for mode in ("1", "2") for m in _UNTOUCHED] + [("1", 1024), ("1", 1535)])
def test_small_sizes_untouched_when_on(monkeypatch, mode, shapes, m):
    monkeypatch.setenv("B12X_W4A16_PREFILL_TABLE", mode)
    monkeypatch.setenv("B12X_W4A16_PREFILL_SHAPES", shapes)
    assert trellis_prefill_table_shape(m) is None
    monkeypatch.setenv("B12X_W4A16_PREFILL_TABLE", "0")
    reference = trellis_prefill_launch_shape(m)
    monkeypatch.setenv("B12X_W4A16_PREFILL_TABLE", mode)
    assert trellis_prefill_launch_shape(m) == reference


_R48 = (48, 2, "full1", (128, 128, 64, 256))
_R32 = (32, 2, "full1", (128, 128, 64, 256))


@pytest.mark.parametrize(
    "mode,m,expected",
    [
        ("1", 1536, _R48), ("1", 2047, _R48), ("1", 2048, _R48), ("1", 2559, _R48), ("1", 2560, _R48),
        ("1", 2561, None), ("1", 3072, None), ("1", 8192, None),
        # Mode 2 takes 32-row blocks from 1,024 tokens (the 1,024-row prefill graph and the halves of the
        # 2,048-row graph) and 48-row blocks from 1,536 tokens.
        ("2", 1023, None), ("2", 1024, _R32), ("2", 1152, _R32), ("2", 1535, _R32),
        # Mode 2 has no upper bound: the 3,072-, 4,096- and 4,608-row prefill graphs take the table too.
        ("2", 1536, _R48), ("2", 2048, _R48), ("2", 2560, _R48), ("2", 2561, _R48),
        ("2", 3072, _R48), ("2", 4096, _R48), ("2", 4608, _R48), ("2", 8192, _R48),
        # Any other value leaves the table off.
        ("3", 1536, None), ("3", 2048, None), ("3", 3072, None), ("3", 4608, None),
    ],
)
def test_policy_table(monkeypatch, mode, m, expected):
    monkeypatch.setenv("B12X_W4A16_PREFILL_TABLE", mode)
    assert trellis_prefill_table_shape(m) == (
        None if expected is None else dict(zip(
            ("block_size_m", "pipeline_stages", "trellis_decode_table", "tile_config"), expected))
    )
    for shapes in ("0", "1"):
        monkeypatch.setenv("B12X_W4A16_PREFILL_SHAPES", shapes)
        shape = trellis_prefill_launch_shape(m)
        if expected is not None:
            assert (
                shape["block_size_m"],
                shape["pipeline_stages"],
                shape["trellis_decode_table"],
                shape["tile_config"],
            ) == expected
        else:
            assert shape is None or shape["trellis_decode_table"] != "full1"


def _kimi_fused(size_m, block, stages, table, tile):
    from b12x.moe._shared.kernels.w4a16.kernel.fused import W4A16FusedMoeKernel

    fk, fn, sk, sn = tile
    return W4A16FusedMoeKernel(
        size_m=size_m, hidden_size=3584, intermediate_size=384, num_experts=896, top_k=16,
        activation="situ", apply_router_weight_on_input=False, zero_fc2_output=False,
        fc1_tile_n=fn, fc1_tile_k=fk, fc2_tile_n=sn, fc2_tile_k=sk,
        moe_block_size=block, max_m_blocks=size_m * 16 // block + 896, element_dtype="fp16",
        weight_layout="trellis_t256", scale_format="e4m3_k32", w13_layout="trellis_t256_proj",
        trellis_bits=2, trellis_codebook="lut_e4m3", intermediate_rotation=True, full_rotation=True,
        intermediate_hadamard=True, rotation_input_dtype="bf16", broadcast_suh=True,
        pipeline_stages=stages, trellis_decode_table=table,
    )


@pytest.mark.parametrize(
    "mode,m",
    [("1", 1536), ("1", 2048), ("1", 2560), ("2", 1024), ("2", 1535), ("2", 3072), ("2", 4096), ("2", 4608)])
def test_policy_geometry_holds_the_direct_table(monkeypatch, mode, m):
    monkeypatch.setenv("B12X_W4A16_PREFILL_TABLE", mode)
    shape = trellis_prefill_table_shape(m)
    kernel = _kimi_fused(m, shape["block_size_m"], shape["pipeline_stages"], "full1", shape["tile_config"])
    assert kernel.trellis_direct_lut
    assert kernel.blocks_per_sm == kernel.fc1.blocks_per_sm == kernel.fc2.blocks_per_sm == 1
    assert kernel.fc1.reduction_over_stages and kernel.fc2.reduction_over_stages
    assert kernel.lut_e4m3_smem_off + 65536 <= kernel.fc1.max_shared_mem
    if shape["block_size_m"] == 48:
        # The same geometry is rejected without the prefill layout (why the switch exists). 32-row
        # stages leave room for the table in either layout.
        with pytest.raises(ValueError, match="decode table"):
            _kimi_fused(m, shape["block_size_m"], shape["pipeline_stages"], "full", shape["tile_config"])


def _serving_fused(monkeypatch, m):
    """A kernel of the serving geometry at `m` tokens: the mode-2 table from 1,024 tokens, the default plan below."""
    if m >= 1024:
        monkeypatch.setenv("B12X_W4A16_PREFILL_TABLE", "2")
        shape = trellis_prefill_table_shape(m)
        return _kimi_fused(m, shape["block_size_m"], shape["pipeline_stages"], "full1", shape["tile_config"])
    return _kimi_fused(m, 16, None, "auto", (128, 128, 64, 256))


def _persistent_grid(kernel, m, sms=188):
    from b12x.moe._shared.kernels.w4a16.kernel.fused_launch import _w4a16_fused_persistent_grid_x

    return _w4a16_fused_persistent_grid_x(
        fused=kernel, m=m, topk=16, intermediate_size=384, activation="situ", direct_topk_routes=False, sms=sms)


@pytest.mark.parametrize("m", [1, 16, 128, 511])
def test_noncooperative_cap_leaves_launches_below_512_tokens_alone(monkeypatch, m):
    monkeypatch.delenv("B12X_W4A16_NONCOOP_PREFILL_SMS", raising=False)
    reference = _serving_fused(monkeypatch, m)
    monkeypatch.setenv("B12X_W4A16_NONCOOP_PREFILL_SMS", "170")
    kernel = _serving_fused(monkeypatch, m)
    assert kernel.non_cooperative_sms == reference.non_cooperative_sms == 0
    assert kernel.__cache_key__ == reference.__cache_key__
    assert _persistent_grid(kernel, m) == _persistent_grid(reference, m) == 188 * kernel.blocks_per_sm


@pytest.mark.parametrize("m", [512, 1023, 1024, 1536, 2304, 4608])
def test_noncooperative_cap_bounds_the_grid_from_512_tokens(monkeypatch, m):
    monkeypatch.delenv("B12X_W4A16_NONCOOP_PREFILL_SMS", raising=False)
    reference = _serving_fused(monkeypatch, m)
    assert reference.non_cooperative_sms == 0 and reference.blocks_per_sm == 1
    assert _persistent_grid(reference, m) == 188
    monkeypatch.setenv("B12X_W4A16_NONCOOP_PREFILL_SMS", "0")
    assert _serving_fused(monkeypatch, m).__cache_key__ == reference.__cache_key__
    monkeypatch.setenv("B12X_W4A16_NONCOOP_PREFILL_SMS", "170")
    kernel = _serving_fused(monkeypatch, m)
    assert kernel.non_cooperative_sms == 170 and kernel.blocks_per_sm == 1
    assert _persistent_grid(kernel, m) == 170
    # A device with fewer SMs than the cap keeps its own count.
    assert _persistent_grid(kernel, m, sms=120) == 120
    # The launch mode is part of the compile identity.
    assert kernel.__cache_key__ != reference.__cache_key__


@pytest.mark.parametrize("m", [1, 8, 16])
def test_full1_refused_at_decode_sizes(m):
    with pytest.raises(ValueError, match="prefill-only"):
        _kimi_fused(m, 16, 2, "full1", (128, 128, 64, 256))


@pytest.mark.parametrize("m,block", [(1, 8), (8, 8), (16, 16)])
@pytest.mark.parametrize("table", ["auto", "compact"])
def test_decode_cache_keys_have_no_prefill_layout(m, block, table):
    kernel = _kimi_fused(m, block, None, table, (128, 128, 64, 256))
    assert not kernel.fc1.reduction_over_stages and not kernel.fc2.reduction_over_stages
    assert "reduction_over_stages" not in kernel.fc1.__cache_key__
    assert "reduction_over_stages" not in kernel.fc2.__cache_key__
