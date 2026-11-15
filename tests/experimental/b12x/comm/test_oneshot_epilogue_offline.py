# SPDX-License-Identifier: Apache-2.0
"""Offline SM120 CuTe compilation and source-closure checks for fused oneshot epilogues."""

from pathlib import Path
import os

import pytest


def test_oneshot_epilogue_leaves_base_oneshot_source_closure_unchanged():
    import b12x
    from b12x._lib.compiler import callable_sources
    from b12x.comm.pcie._oneshot_cute import _FusedOneshotLaunch, _OneshotLaunch
    from b12x.comm.pcie._oneshot_epilogue_cute import (
        _OneshotAddLaunch,
        _OneshotExpertReduceNormLaunch,
    )

    root = Path(b12x.__file__).resolve().parent
    base_plain = callable_sources(_OneshotLaunch, root)
    base_fused = callable_sources(_FusedOneshotLaunch, root)
    add_sources = callable_sources(_OneshotAddLaunch, root)
    ern_sources = callable_sources(_OneshotExpertReduceNormLaunch, root)
    assert not any("_oneshot_epilogue_cute" in str(p) for p in base_plain)
    assert not any("_oneshot_epilogue_cute" in str(p) for p in base_fused)
    assert any("_oneshot_epilogue_cute" in str(p) for p in add_sources)
    assert any("_oneshot_epilogue_cute" in str(p) for p in ern_sources)


def test_oneshot_epilogue_compiles_offline_for_sm120(monkeypatch):
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from b12x._lib.compile_plan import ProgramKey
    from b12x._lib.utils import device as device_utils
    from b12x.comm.pcie import _oneshot_epilogue_cute as epilogue

    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_120a")
    monkeypatch.setattr(device_utils, "current_cuda_stream", lambda: cuda.CUstream(0))
    monkeypatch.setattr(epilogue, "current_cuda_stream", lambda: cuda.CUstream(0))
    monkeypatch.setattr(epilogue, "raise_if_kernel_resolution_frozen", lambda *a, **k: None)
    compiled = []

    def compile_only(launch, *args, compile_spec=None, **kwargs):
        cute.compile(launch, *args)
        compiled.append((type(launch).__name__, compile_spec.json_key))

        def dummy_run(*a, **k):
            raise RuntimeError("offline compile check does not launch")

        dummy_run.__b12x_programs__ = (ProgramKey("cute", "offline", type(launch).__name__),)
        return dummy_run

    monkeypatch.setattr(epilogue, "b12x_compile", compile_only)
    epilogue.get_oneshot_add_launcher.__wrapped__("bfloat16", 9, 0, True, True, 0, "pull", 256, 0)
    epilogue.get_oneshot_add_launcher.__wrapped__("bfloat16", 9, 8, True, True, 1, "remote_push_rsag_side", 256, 0)
    epilogue.get_expert_reduce_norm_launcher.__wrapped__(9, 0, 448, 52, True, 0, 512, 0)
    epilogue.get_expert_reduce_norm_launcher.__wrapped__(9, 8, 448, 52, True, 0, 512, 0)
    assert len(compiled) == 4


def test_expert_reduce_norm_rejects_invalid_geometry():
    from b12x.comm.pcie._oneshot_epilogue_cute import _OneshotExpertReduceNormLaunch

    with pytest.raises(ValueError):
        _OneshotExpertReduceNormLaunch(9, 9, 448, 52, True, 0, 512)
    with pytest.raises(ValueError):
        _OneshotExpertReduceNormLaunch(9, 0, 600, 72, True, 0, 512)
