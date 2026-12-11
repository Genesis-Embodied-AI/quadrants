# type: ignore

import warnings

from quadrants._lib import core as _qd_core
from quadrants.lang import impl


def arch_uses_spv(arch):
    return arch == _qd_core.vulkan or arch == _qd_core.metal


def mem_fence():
    arch = impl.get_runtime().prog.config().arch
    if arch == _qd_core.cuda or arch == _qd_core.amdgpu:
        return impl.call_internal("grid_mem_fence", with_runtime_context=False)
    if arch_uses_spv(arch):
        # On Vulkan: `OpMemoryBarrier(ScopeDevice, ...)`. Native Metal targets MSL 3.2, so SPIRV-Cross translates
        # this to a device-scope `atomic_thread_fence`, including ordering for non-atomic payload accesses.
        # Vulkan on macOS uses MoltenVK's separate MSL target selection; see `grid.md` for the portability note.
        return impl.call_internal("gridMemoryBarrier", with_runtime_context=False)
    raise ValueError(f"qd.simt.grid.mem_fence is not supported for arch {arch}")


def memfence():
    warnings.warn(
        "qd.simt.grid.memfence() is deprecated; use qd.simt.grid.mem_fence() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return mem_fence()
