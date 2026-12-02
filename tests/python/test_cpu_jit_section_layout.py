import ctypes
import os
import subprocess
import sys
from ctypes import wintypes
from pathlib import Path

import numpy as np
import pytest

import quadrants as qd

from tests.helpers import test_utils


class MemoryBasicInformation(ctypes.Structure):
    """Match Windows MEMORY_BASIC_INFORMATION so VirtualQuery can report each address region's size and state."""

    _fields_ = [
        ("BaseAddress", ctypes.c_void_p),
        ("AllocationBase", ctypes.c_void_p),
        ("AllocationProtect", wintypes.DWORD),
        ("PartitionId", wintypes.WORD),
        ("RegionSize", ctypes.c_size_t),
        ("State", wintypes.DWORD),
        ("Protect", wintypes.DWORD),
        ("Type", wintypes.DWORD),
    ]


def fragment_address_space(gap_gb: int) -> None:
    """Reserve free address space below 16 TiB, leaving 64 KiB holes spaced gap_gb GiB apart without committing RAM.

    Query Windows for free regions and reserve them except for a 64 KiB hole at each multiple of gap_gb GiB. Existing
    allocations are left untouched. Separate JIT section allocations can then land in distant holes, exposing COFF's
    32-bit offset limit. The reservations remain until the child process exits, which releases them automatically.
    """
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.VirtualAlloc.restype = ctypes.c_void_p
    kernel32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD, wintypes.DWORD]
    kernel32.VirtualQuery.restype = ctypes.c_size_t
    kernel32.VirtualQuery.argtypes = [ctypes.c_void_p, ctypes.POINTER(MemoryBasicInformation), ctypes.c_size_t]
    gap_bytes = gap_gb << 30
    granularity = 65536
    limit = 16 << 40
    address = granularity
    reservations = 0
    while address < limit:
        info = MemoryBasicInformation()
        if not kernel32.VirtualQuery(address, ctypes.byref(info), ctypes.sizeof(info)):
            raise ctypes.WinError(ctypes.get_last_error())
        start = info.BaseAddress or 0
        next_address = start + info.RegionSize
        if info.State == 0x10000:  # MEM_FREE
            current = (start + granularity - 1) // granularity * granularity
            end = min(next_address, limit) // granularity * granularity
            while current < end:
                hole = (current + gap_bytes - 1) // gap_bytes * gap_bytes
                stop = min(hole, end)
                if stop > current:
                    # MEM_RESERVE / PAGE_NOACCESS consumes address space, without committing physical memory.
                    if not kernel32.VirtualAlloc(current, stop - current, 0x2000, 0x01):
                        next_address = current
                        break
                    reservations += 1
                current = hole + granularity
        address = max(next_address, address + granularity)
    assert reservations > 0


def run_fragmented_cpu_jit_child(args: list[str]) -> None:
    """Warm up the CPU runtime, fragment memory using the gap in GiB from args[0], then check new kernels and reset."""
    qd.init(arch=qd.cpu, offline_cache=False, src_ll_cache=False)

    @qd.kernel
    def update(x: qd.types.ndarray(), c: qd.template()) -> None:
        """Apply a numerical update whose template parameter forces a new compiled kernel for each distinct value."""
        for j in range(x.shape[0]):
            x[j] = qd.sin(x[j] + c) / (1.0 + qd.exp(-x[j]))

    expected = np.linspace(-1, 1, 64, dtype=np.float32)
    x = qd.ndarray(qd.f32, shape=64)
    x.from_numpy(expected)
    for index, constant in enumerate((0.5, 1.0, 2.0, 3.0)):
        if index == 1:
            fragment_address_space(int(args[0]))
        # Each template value forces a new JIT module after the initial, unfragmented warmup.
        update(x, constant)
        expected = np.sin(expected + constant) / (1.0 + np.exp(-expected))
        np.testing.assert_allclose(x.to_numpy(), expected, rtol=1e-5, atol=1e-6)
    qd.reset()
    print("kernels and teardown completed", flush=True)


@pytest.mark.slow
@pytest.mark.skipif(sys.platform != "win32", reason="Exercises Windows virtual-memory allocation and COFF relocations")
@pytest.mark.parametrize("gap_gib", [3, 6])
@test_utils.test(arch=qd.cpu)
def test_cpu_jit_fragmented_address_space(gap_gib: int) -> None:
    """Verify that CPU kernels produce correct results and exit cleanly despite fragmented Windows address space."""
    # Isolate reservations and native failures from the worker. The parent timeout also covers a stuck Program teardown.
    env = {key: value for key, value in os.environ.items() if key != "QD_OFFLINE_CACHE"}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(Path(__file__).resolve().parents[2]), env.get("PYTHONPATH"))))
    result = subprocess.run(
        [sys.executable, __file__, run_fragmented_cpu_jit_child.__name__, str(gap_gib)],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "kernels and teardown completed" in output, output


# Dispatch the child workload when this file is executed by the subprocess test.
if __name__ == "__main__":
    globals()[sys.argv[1]](sys.argv[2:])
