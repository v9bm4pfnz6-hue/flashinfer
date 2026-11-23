"""PEX88096 Hardware PCIe Multicast runtime context for 9-GPU Blackwell (SM120) rigs.

Opt-in via ``B12X_PCIE_MCAST=1``. Allocates:
  1. A shared 128 MiB ``/dev/mem`` IOMEMORY aperture at fixed VA ``MCAST_APERTURE_VA``
     mapped to the unallocated 64-bit PCIe MMIO hole ``MCAST_HOLE_PHYS`` (0x15800000000),
     registered with ``CU_MEMHOSTREGISTER_PORTABLE | DEVICEMAP | IOMEMORY``.
  2. A per-rank 128 MiB physically contiguous, 128 MiB-BAR1-aligned CUDA VMM receive
     window at fixed VA ``mcast_recv_va(rank)`` (1 GiB-spaced across ranks so multi-rank
     in-process native serving never collides in UVA or package reservations).

The 8 MiB per-sender multicast group is partitioned into permanent disjoint channel
regions so concurrent/overlapped streams never alias:
  - [0.00 MiB .. 6.00 MiB): DMA prefill AllGather & Ring-RS+Mcast-AG (flags at 0x5F0000)
  - [6.00 MiB .. 7.00 MiB): Oneshot / OneshotAdd decode AllReduce (2 x 512 KiB ping-pong)
  - [7.00 MiB .. 7.75 MiB): DCP AllGatherHeads / AllGatherPair (2 x 384 KiB ping-pong)
  - [7.75 MiB .. 8.00 MiB): OneshotExpertReduceNorm scalar sum_sq (2 x 128 KiB ping-pong)
"""

from __future__ import annotations

import atexit
import ctypes
import logging
import mmap
import os
import subprocess
import threading
from dataclasses import dataclass

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

MCAST_ENV = "B12X_PCIE_MCAST"
MCAST_CTL_BIN = "/usr/local/sbin/pcie-mcast-ctl"

MCAST_HOLE_PHYS = 0x15800000000
MCAST_GROUP_MB = 8
MCAST_NUM_GROUPS = 16
MCAST_GROUP_BYTES = MCAST_GROUP_MB << 20
MCAST_WINDOW_MB = MCAST_GROUP_MB * MCAST_NUM_GROUPS  # 128 MiB
MCAST_WINDOW_BYTES = MCAST_WINDOW_MB << 20

# Aperture lives at 56 TiB (above PackageStorage DEVICE_BASE 8..17 TiB and HOST_BASE 32..41 TiB,
# below 0x7000_0000_0000 Linux libs) and is shared across all ranks in one process.
# Each rank's 128 MiB recv window lives at offset +992 GiB inside its own 1 TiB PackageStorage
# window (0x0800_0000_0000 + rank * 1 TiB), well above both the PyTorch pool [0..512 GiB) and
# dynamic KV/state reservations [512..~710 GiB), so flare_package_initialize pre-reserves it
# before weight loading and flare run reserves disjoint 1 GiB spans per rank cleanly.
MCAST_APERTURE_VA = 0x3800_0000_0000
MCAST_RECV_VA_BASE = 0x08f8_0000_0000
MCAST_RECV_VA_STRIDE = 1 << 40

# Permanent disjoint regions within each 8 MiB sender group:
DMA_REGION_OFFSET = 0
DMA_FLAG_OFFSET = 0x5F0000  # 5.9375 MiB (up to 5.93 MiB/GPU payload + 64 KiB flags)
DMA_MAX_PAYLOAD_BYTES = DMA_FLAG_OFFSET

ONESHOT_REGION_OFFSET = 6 << 20
ONESHOT_SLOT_BYTES = 512 << 10  # 2 x 512 KiB ping-pong slots

DCP_REGION_OFFSET = 7 << 20
DCP_SLOT_BYTES = 384 << 10  # 2 x 384 KiB ping-pong slots
DCP_FLAG_OFFSET = DCP_SLOT_BYTES - 64 * 16  # 1 KiB per-CTA release flags at end of each slot

ERN_REGION_OFFSET = (7 << 20) + (768 << 10)
ERN_SLOT_BYTES = 128 << 10  # 2 x 128 KiB ping-pong slots

# Shared monotonic epoch/arrived state in unused Group 15 of local_mcast_recv_va (never targeted by Groups 0..8)
MCAST_STATE_OFFSET = 127 << 20

CU_MEMHOSTREGISTER_PORTABLE = 0x01
CU_MEMHOSTREGISTER_DEVICEMAP = 0x02
CU_MEMHOSTREGISTER_IOMEMORY = 0x04
_MAP_FIXED_NOREPLACE = 0x100000


class _CuMemAllocationProp(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("requestedHandleTypes", ctypes.c_int),
        ("loc_type", ctypes.c_int),
        ("loc_id", ctypes.c_int),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags", ctypes.c_uint16),
        ("reserved", ctypes.c_uint16),
    ]


class _CuMemAccessDesc(ctypes.Structure):
    _fields_ = [
        ("loc_type", ctypes.c_int),
        ("loc_id", ctypes.c_int),
        ("flags", ctypes.c_uint32),
    ]


def mcast_enabled(world_size: int | None = None) -> bool:
    """Return True when PEX88096 hardware PCIe multicast is opted-in for world 9."""
    if os.environ.get(MCAST_ENV, "0").strip().lower() not in ("1", "true", "yes", "on"):
        return False
    return world_size is None or int(world_size) == 9


def mcast_recv_va(rank: int) -> int:
    return MCAST_RECV_VA_BASE + int(rank) * MCAST_RECV_VA_STRIDE


def _pci_bdf(device: torch.device) -> str:
    props = torch.cuda.get_device_properties(device)
    return f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"


def _load_cuda():
    cu = ctypes.CDLL("libcuda.so.1")
    cu.cuMemHostRegister_v2.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
    cu.cuMemHostRegister_v2.restype = ctypes.c_int
    cu.cuMemHostUnregister.argtypes = [ctypes.c_void_p]
    cu.cuMemHostUnregister.restype = ctypes.c_int
    cu.cuMemHostGetDevicePointer_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.c_uint]
    cu.cuMemHostGetDevicePointer_v2.restype = ctypes.c_int
    cu.cuMemCreate.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t, ctypes.POINTER(_CuMemAllocationProp), ctypes.c_uint64]
    cu.cuMemCreate.restype = ctypes.c_int
    cu.cuMemRelease.argtypes = [ctypes.c_uint64]
    cu.cuMemRelease.restype = ctypes.c_int
    cu.cuMemAddressReserve.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint64]
    cu.cuMemAddressReserve.restype = ctypes.c_int
    cu.cuMemAddressFree.argtypes = [ctypes.c_uint64, ctypes.c_size_t]
    cu.cuMemAddressFree.restype = ctypes.c_int
    cu.cuMemMap.argtypes = [ctypes.c_uint64, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint64]
    cu.cuMemMap.restype = ctypes.c_int
    cu.cuMemUnmap.argtypes = [ctypes.c_uint64, ctypes.c_size_t]
    cu.cuMemUnmap.restype = ctypes.c_int
    cu.cuMemSetAccess.argtypes = [ctypes.c_uint64, ctypes.c_size_t, ctypes.POINTER(_CuMemAccessDesc), ctypes.c_size_t]
    cu.cuMemSetAccess.restype = ctypes.c_int
    cu.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
    cu.cuMemcpyHtoD_v2.restype = ctypes.c_int
    cu.cuMemcpyDtoDAsync_v2.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p]
    cu.cuMemcpyDtoDAsync_v2.restype = ctypes.c_int
    cu.cuMemsetD8_v2.argtypes = [ctypes.c_uint64, ctypes.c_ubyte, ctypes.c_size_t]
    cu.cuMemsetD8_v2.restype = ctypes.c_int
    cu.cuCtxSynchronize.argtypes = []
    cu.cuCtxSynchronize.restype = ctypes.c_int
    return cu


def _run_ctl(args: list[str]) -> str:
    cmd = [MCAST_CTL_BIN, *args]
    if os.geteuid() != 0:
        cmd = ["sudo", "-n", *cmd]
    return subprocess.check_output(cmd, text=True).strip()


def _allocate_aligned_bar1_vmm(cu, device_ordinal: int, bdf: str, fixed_va: int, rank: int) -> tuple[int, int, bool]:
    """Allocate a 128 MiB contiguous VMM handle whose BAR1 physical base is 128 MiB-aligned at offset 0."""
    prop = _CuMemAllocationProp(1, 0, 1, int(device_ordinal), None, 0, 0)
    acc = _CuMemAccessDesc(1, int(device_ordinal), 3)

    va_out = ctypes.c_uint64(0)
    st = cu.cuMemAddressReserve(
        ctypes.byref(va_out),
        ctypes.c_size_t(MCAST_WINDOW_BYTES),
        ctypes.c_size_t(2 << 20),
        ctypes.c_uint64(fixed_va),
        ctypes.c_uint64(0),
    )
    owns_va = (st == 0 and va_out.value == fixed_va)
    if not owns_va:
        # When running inside ignition PackageStorage, flare_package_initialize has already
        # reserved [0x0800_0000_0000 + rank*1TiB, +1TiB); map directly into that reserved range.
        if st == 0:
            cu.cuMemAddressFree(va_out, ctypes.c_size_t(MCAST_WINDOW_BYTES))

    fillers: list[int] = []
    prev_p0: int | None = None
    try:
        for attempt in range(12):
            h = ctypes.c_uint64(0)
            st = cu.cuMemCreate(ctypes.byref(h), ctypes.c_size_t(MCAST_WINDOW_BYTES), ctypes.byref(prop), 0)
            if st != 0:
                raise RuntimeError(f"cuMemCreate(128MB) failed: status={st}")
            st = cu.cuMemMap(ctypes.c_uint64(fixed_va), ctypes.c_size_t(MCAST_WINDOW_BYTES), 0, h, 0)
            if st != 0:
                cu.cuMemRelease(h)
                raise RuntimeError(f"cuMemMap(128MB, va={fixed_va:#x}, owns_va={owns_va}) failed: status={st}")
            st = cu.cuMemSetAccess(ctypes.c_uint64(fixed_va), ctypes.c_size_t(MCAST_WINDOW_BYTES), ctypes.byref(acc), 1)
            if st != 0:
                cu.cuMemUnmap(ctypes.c_uint64(fixed_va), ctypes.c_size_t(MCAST_WINDOW_BYTES))
                cu.cuMemRelease(h)
                raise RuntimeError(f"cuMemSetAccess(128MB) failed: status={st}")

            sentinel = 0x67A0_0000_0000_0000 | ((rank & 0xF) << 40) | ((attempt & 0xF) << 32)
            for idx in range(MCAST_WINDOW_MB // 2):
                val = ctypes.c_uint64(sentinel | idx)
                assert cu.cuMemcpyHtoD_v2(ctypes.c_uint64(fixed_va + (idx << 21)), ctypes.byref(val), 8) == 0
            assert cu.cuCtxSynchronize() == 0

            out = _run_ctl([
                "scan", "--bdf", bdf, "--sentinel", hex(sentinel),
                "--size-mb", str(MCAST_WINDOW_MB), "--scan-gb", "128",
            ])
            p0_s, contig_s, aligned_s, gap_s = out.split()
            p0 = int(p0_s, 0)
            contig = int(contig_s) == 1
            aligned = int(aligned_s) == 1
            gap_up_mb = int(gap_s)
            rem_mb = (p0 % MCAST_WINDOW_BYTES) >> 20
            # Adapt to allocator direction: top-down needs rem_mb; bottom-up needs gap_up_mb.
            if prev_p0 is not None and p0 < prev_p0:
                gap_mb = rem_mb
            else:
                gap_mb = gap_up_mb
            prev_p0 = p0

            if contig and aligned:
                # Zero out sentinels cleanly!
                assert cu.cuMemsetD8_v2(ctypes.c_uint64(fixed_va), 0, ctypes.c_size_t(MCAST_WINDOW_BYTES)) == 0
                assert cu.cuCtxSynchronize() == 0
                return int(h.value), p0, owns_va

            # Keep this unaligned handle pinned in `fillers` until we succeed so the gap_mb
            # filler steps strictly PAST it onto the next 128 MiB BAR1 boundary!
            cu.cuMemUnmap(ctypes.c_uint64(fixed_va), ctypes.c_size_t(MCAST_WINDOW_BYTES))
            fillers.append(int(h.value))
            if gap_mb > 0:
                fh = ctypes.c_uint64(0)
                st = cu.cuMemCreate(ctypes.byref(fh), ctypes.c_size_t(gap_mb << 20), ctypes.byref(prop), 0)
                if st != 0:
                    raise RuntimeError(f"cuMemCreate filler({gap_mb}MB) failed: status={st}")
                fillers.append(int(fh.value))

        raise RuntimeError(f"failed to align 128 MiB BAR1 receive buffer on {bdf} after 12 attempts")
    except BaseException:
        if owns_va:
            cu.cuMemAddressFree(ctypes.c_uint64(fixed_va), ctypes.c_size_t(MCAST_WINDOW_BYTES))
        raise
    finally:
        for fh in fillers:
            cu.cuMemRelease(ctypes.c_uint64(fh))


@dataclass
class Pex88096MulticastContext:
    rank: int
    world_size: int
    device: torch.device
    aperture_va: int
    recv_va: int
    recv_phys: int
    group_bytes: int
    window_bytes: int
    _cu: object
    _libc: object
    _fd: int
    _vmm_handle: int
    _owns_va_reservation: bool = True
    _closed: bool = False

    @property
    def send_base(self) -> int:
        return self.aperture_va + self.rank * self.group_bytes

    def region_bases(self, offset: int) -> tuple[int, int]:
        """Return (mcast_send_region_base, local_mcast_recv_region_base) for a channel region."""
        return self.send_base + offset, self.recv_va + offset

    def memcpy_mcast_async(self, dst_mcast_va: int, src_device_va: int, nbytes: int, stream: int) -> None:
        st = self._cu.cuMemcpyDtoDAsync_v2(
            ctypes.c_uint64(dst_mcast_va),
            ctypes.c_uint64(src_device_va),
            ctypes.c_size_t(nbytes),
            ctypes.c_void_p(stream),
        )
        if st != 0:
            raise RuntimeError(f"cuMemcpyDtoDAsync_v2(mcast) failed: CUDA {st}")

    def zero_recv(self) -> None:
        if self._closed:
            return
        with torch.cuda.device(self.device):
            st = self._cu.cuMemsetD8_v2(ctypes.c_uint64(self.recv_va), 0, ctypes.c_size_t(self.window_bytes))
            if st != 0:
                raise RuntimeError(f"cuMemsetD8_v2(mcast_recv) failed: CUDA {st}")
            self._cu.cuCtxSynchronize()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self.rank == 0:
                _run_ctl(["disable"])
        except Exception:
            pass
        try:
            self._cu.cuMemHostUnregister(ctypes.c_void_p(self.aperture_va))
        except Exception:
            pass
        try:
            self._libc.munmap(ctypes.c_void_p(self.aperture_va), ctypes.c_size_t(self.window_bytes))
        except Exception:
            pass
        try:
            os.close(self._fd)
        except Exception:
            pass
        try:
            self._cu.cuMemUnmap(ctypes.c_uint64(self.recv_va), ctypes.c_size_t(self.window_bytes))
            if self._owns_va_reservation:
                self._cu.cuMemAddressFree(ctypes.c_uint64(self.recv_va), ctypes.c_size_t(self.window_bytes))
            self._cu.cuMemRelease(ctypes.c_uint64(self._vmm_handle))
        except Exception:
            pass


_LOCK = threading.Lock()
_ACTIVE_CONTEXT: Pex88096MulticastContext | None = None


def active_mcast_context() -> Pex88096MulticastContext | None:
    """Return the active process-local PEX88096 multicast context, if initialized."""
    with _LOCK:
        ctx = _ACTIVE_CONTEXT
        return None if ctx is None or ctx._closed else ctx


def get_or_create_mcast_context(
    group: dist.ProcessGroup,
    device: torch.device,
) -> Pex88096MulticastContext | None:
    """Return or initialize the shared PEX88096 hardware multicast context for a 9-rank group."""
    global _ACTIVE_CONTEXT
    world = dist.get_world_size(group=group)
    if not mcast_enabled(world):
        return None
    rank = dist.get_rank(group=group)
    dev = torch.device(device)
    with _LOCK:
        if _ACTIVE_CONTEXT is not None and not _ACTIVE_CONTEXT._closed:
            return _ACTIVE_CONTEXT

    with torch.cuda.device(dev):
        # Ensure CUDA primary context is active before driver calls
        torch.empty(1, device=dev)
        cu = _load_cuda()
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int64]
        libc.mmap.restype = ctypes.c_void_p
        libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]

        fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
        host_va = libc.mmap(
            ctypes.c_void_p(MCAST_APERTURE_VA),
            ctypes.c_size_t(MCAST_WINDOW_BYTES),
            mmap.PROT_READ | mmap.PROT_WRITE,
            mmap.MAP_SHARED | _MAP_FIXED_NOREPLACE,
            fd,
            MCAST_HOLE_PHYS,
        )
        if host_va != MCAST_APERTURE_VA:
            err = ctypes.get_errno()
            os.close(fd)
            raise RuntimeError(f"mmap(/dev/mem, {MCAST_APERTURE_VA:#x}) failed: got={host_va:#x} errno={err}")

        reg_flags = CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP | CU_MEMHOSTREGISTER_IOMEMORY
        st = cu.cuMemHostRegister_v2(ctypes.c_void_p(host_va), ctypes.c_size_t(MCAST_WINDOW_BYTES), reg_flags)
        if st != 0:
            libc.munmap(ctypes.c_void_p(host_va), ctypes.c_size_t(MCAST_WINDOW_BYTES))
            os.close(fd)
            raise RuntimeError(f"cuMemHostRegister_v2(IOMEMORY) failed: CUDA {st}")

        dptr = ctypes.c_uint64(0)
        st = cu.cuMemHostGetDevicePointer_v2(ctypes.byref(dptr), ctypes.c_void_p(host_va), 0)
        if st != 0 or dptr.value != MCAST_APERTURE_VA:
            cu.cuMemHostUnregister(ctypes.c_void_p(host_va))
            libc.munmap(ctypes.c_void_p(host_va), ctypes.c_size_t(MCAST_WINDOW_BYTES))
            os.close(fd)
            raise RuntimeError(f"cuMemHostGetDevicePointer_v2 mismatch: st={st} got={dptr.value:#x}")

        bdf = _pci_bdf(dev)
        recv_va = mcast_recv_va(rank)
        vmm_handle, recv_phys, owns_va = _allocate_aligned_bar1_vmm(cu, dev.index, bdf, recv_va, rank)

    all_info: list[tuple[int, str, int] | None] = [None] * world
    dist.all_gather_object(all_info, (rank, bdf, recv_phys), group=group)
    if rank == 0:
        mapping = ",".join(f"{r}:{b}:{hex(p)}" for r, b, p in all_info)
        _run_ctl([
            "enable",
            "--window-phys", hex(MCAST_HOLE_PHYS),
            "--group-mb", str(MCAST_GROUP_MB),
            "--num-groups", str(MCAST_NUM_GROUPS),
            "--map", mapping,
        ])
    dist.barrier(group=group)

    ctx = Pex88096MulticastContext(
        rank=rank,
        world_size=world,
        device=dev,
        aperture_va=MCAST_APERTURE_VA,
        recv_va=recv_va,
        recv_phys=recv_phys,
        group_bytes=MCAST_GROUP_BYTES,
        window_bytes=MCAST_WINDOW_BYTES,
        _cu=cu,
        _libc=libc,
        _fd=fd,
        _vmm_handle=vmm_handle,
        _owns_va_reservation=owns_va,
    )
    with _LOCK:
        _ACTIVE_CONTEXT = ctx
    atexit.register(ctx.close)
    logger.info(
        "PEX88096 hardware PCIe multicast initialized on rank %d (%s): aperture=%#x recv_va=%#x recv_phys=%#x",
        rank, bdf, ctx.aperture_va, ctx.recv_va, ctx.recv_phys,
    )
    return ctx
