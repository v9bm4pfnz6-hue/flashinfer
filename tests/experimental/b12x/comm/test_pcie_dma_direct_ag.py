"""9-rank CPU stream/event protocol emulator & mutation checks for zero-SM decoupled direct ring."""

from __future__ import annotations

import importlib.util
import pathlib

import numpy as np
import pytest
import torch

_spec = importlib.util.spec_from_file_location(
    "_pcie_dma_tree_emulator", pathlib.Path(__file__).with_name("test_pcie_dma_tree.py"))
emulator = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(emulator)

WORLD = 9


class _DirectMachine(emulator._Machine):
    def dma_exchange_flag(self, peer_flag, send_ctr, local_flag, wait_ctr):
        self.emit("set_flag", peer_flag, send_ctr)
        self.emit("wait_flag", local_flag, wait_ctr)

    def dma_direct_step(self, in_m, out_m, local_bf16, wire_in, scales_in, out_ptr, scales_out, elems, *, wait):
        self.emit("wait_flag", wait[0], wait[1])
        space = self.space

        def step_fn():
            loc = space.bf16(local_bf16, elems).float()
            if in_m == "bf16":
                inc = space.bf16(wire_in, elems).float()
            else:
                inc = space.f32(wire_in, elems).clone()
            res = inc + loc
            if out_m == "bf16":
                space.bf16(out_ptr, elems)[:] = res.to(torch.bfloat16)
            else:
                space.f32(out_ptr, elems)[:] = res

        self.emit("host", step_fn)


def _direct_ranks(monkeypatch, elems_per_shard=256, pieces_override=1):
    from b12x.comm.pcie import pcie_dma

    space = emulator._Space()
    flags_bytes = pcie_dma.FLAG_SLOTS * pcie_dma.FLAG_STRIDE
    capacity = elems_per_shard * 4 + 512
    slabs = [space.allocate(flags_bytes + 2 * (WORLD - 1) * capacity) for _ in range(WORLD)]
    machines, runtimes = [], []
    for rank in range(WORLD):
        machine = _DirectMachine(space)
        machine.streams = {
            name: emulator._Stream(machine, name)
            for name in ("copy", "ag_copy", "flag", "ring")
        }
        rt = pcie_dma.PCIeDmaAllReduce.__new__(pcie_dma.PCIeDmaAllReduce)
        rt.world_size, rt.rank, rt.device = WORLD, rank, torch.device("cpu")
        rt._tree, rt._closed, rt._direct_mode = None, False, "fp32"
        rt.shard_capacity = capacity
        rt._pieces_override = pieces_override
        # Small emulated payloads still exercise every requested piece and flag slot.
        # The production selector's 512 KiB transfer floor is covered separately.
        rt._pick_direct_pieces = lambda elems, rt=rt: rt._pieces_override
        rt._flags_base = list(slabs)
        rt._scratch_base = [b + flags_bytes for b in slabs]
        rt._send_counters = emulator._FakeTensor(space, pcie_dma.FLAG_SLOTS * 4, torch.int32)
        rt._wait_counters = emulator._FakeTensor(space, pcie_dma.FLAG_SLOTS * 4, torch.int32)
        rt._wait_done = emulator._FakeTensor(space, pcie_dma.FLAG_SLOTS * 4, torch.int32)
        rt._direct_stage = emulator._FakeTensor(space, 2 * capacity, torch.uint8)
        rt._copy_stream = machine.streams["copy"]
        rt._ag_copy_stream = machine.streams["ag_copy"]
        rt._flag_stream = machine.streams["flag"]
        rt._ring_stream = machine.streams["ring"]
        rt._piece_events = [emulator._Event(machine) for _ in range(pcie_dma.MAX_PIECES)]
        rt._ag_arrived_events = [
            emulator._Event(machine) for _ in range((WORLD - 1) * pcie_dma.MAX_PIECES)
        ]
        rt._copied_events = [
            emulator._Event(machine) for _ in range(2 * (WORLD - 1) * pcie_dma.MAX_PIECES)
        ]
        rt._input_ready = emulator._Event(machine)
        rt._kernels = machine
        machines.append(machine)
        runtimes.append(rt)
    return pcie_dma, space, machines, runtimes


def _tensor_on_space(space, values: torch.Tensor):
    raw = values.contiguous().view(torch.uint8).numpy()
    addr = space.allocate(raw.size)
    space.view(addr, raw.size)[:] = raw

    class _FakeBF16:
        dtype = torch.bfloat16
        device = torch.device('cpu')
        shape = values.shape
        nbytes = raw.size
        def is_contiguous(self): return True
        def numel(self): return values.numel()
        def data_ptr(self): return addr

    return _FakeBF16(), addr


@pytest.mark.parametrize('pieces', [1, 2, 4, 8])
@pytest.mark.parametrize('in_place', [False, True])
@pytest.mark.parametrize('seed', [0, 1, 2, 3])
def test_decoupled_ag_direct_ring_consecutive_calls_bit_exact(monkeypatch, pieces, in_place, seed):
    shard_elems = 128 * pieces
    total_elems = WORLD * shard_elems
    rounds = 3
    pcie_dma, space, machines, runtimes = _direct_ranks(monkeypatch, shard_elems, pieces)
    gen = torch.Generator().manual_seed(500 + 10 * pieces + seed)
    inputs = [(torch.randn((WORLD, total_elems), generator=gen) * 4).to(torch.bfloat16) for _ in range(rounds)]
    out_addrs = [[0] * WORLD for _ in range(rounds)]

    for rk, (m, rt) in enumerate(zip(machines, runtimes)):
        monkeypatch.setattr(pcie_dma.torch.cuda, 'current_stream', lambda device=None, m=m: m.main)
        monkeypatch.setattr(pcie_dma.torch.cuda, 'stream', m.stream)
        for r in range(rounds):
            inp_t, inp_addr = _tensor_on_space(space, inputs[r][rk])
            if in_place:
                out_t, out_addr = inp_t, inp_addr
            else:
                out_t, out_addr = _tensor_on_space(space, torch.full((total_elems,), float('nan'), dtype=torch.bfloat16))
            out_addrs[r][rk] = out_addr
            rt._run_direct_bf16(inp_t, out_t, reduce_scatter_only=False)

    # Zero DirectWaitCopyLaunch calls: AG materialization uses ag_copy_stream CE copies only!
    assert len(machines[0].streams['ag_copy'].operations) > 0
    emulator._execute(space, machines, seed=seed)

    for r in range(rounds):
        # Exact ring accumulation order for chunk c: rank (c+1) + (c+2) + ... + c
        ref = torch.empty((total_elems,), dtype=torch.bfloat16)
        for c in range(WORLD):
            sl = slice(c * shard_elems, (c + 1) * shard_elems)
            acc = inputs[r][(c + 1) % WORLD, sl].float()
            for step in range(2, WORLD + 1):
                acc = acc + inputs[r][(c + step) % WORLD, sl].float()
            ref[sl] = acc.to(torch.bfloat16)
        for rk in range(WORLD):
            got = space.bf16(out_addrs[r][rk], total_elems)
            assert torch.equal(got.view(torch.int16), ref.view(torch.int16)), (r, rk)


def test_removing_ag_arrived_wait_is_detected_by_emulator(monkeypatch):
    shard_elems = 128
    total_elems = WORLD * shard_elems
    gen = torch.Generator().manual_seed(99)
    inp_vals = (torch.randn((WORLD, total_elems), generator=gen) * 4).to(torch.bfloat16)
    mismatch_found = False
    for s in range(8):
        pcie_dma2, sp2, ms2, rts2 = _direct_ranks(monkeypatch, shard_elems, 1)
        oadd = []
        for rk, (m, rt) in enumerate(zip(ms2, rts2)):
            monkeypatch.setattr(pcie_dma2.torch.cuda, 'current_stream', lambda device=None, m=m: m.main)
            monkeypatch.setattr(pcie_dma2.torch.cuda, 'stream', m.stream)
            it, _ = _tensor_on_space(sp2, inp_vals[rk])
            ot, oa = _tensor_on_space(sp2, torch.zeros((total_elems,), dtype=torch.bfloat16))
            oadd.append(oa)
            rt._run_direct_bf16(it, ot, reduce_scatter_only=False)
            # Replace wait_event in-place with a no-op record so join indices remain valid!
            m.streams['ag_copy'].operations = [
                ('record', None) if op[0] == 'wait_event' else op
                for op in m.streams['ag_copy'].operations
            ]
        emulator._execute(sp2, ms2, seed=s)
        if not all(torch.equal(sp2.bf16(oadd[rk], total_elems).view(torch.int16),
                               sp2.bf16(oadd[0], total_elems).view(torch.int16)) for rk in range(1, WORLD)):
            mismatch_found = True
            break
    assert mismatch_found, 'mutation removing ag_arrived wait must corrupt output under random interleaving'
