# Grid primitives

Grid-level primitives operate across **all blocks of a single kernel launch** — i.e. the entire device for the duration of one kernel. They sit one tier above block-scope primitives and one tier below "finish the kernel and launch a new one" (the only fully cross-block thread synchronization Quadrants offers).

Grid ops live under `qd.simt.grid`. The namespace currently contains a single op, the device-scope memory fence:

## What's available

| Op                        | CUDA | AMDGPU | Vulkan | Metal |
|---------------------------|------|--------|--------|-------|
| `qd.simt.grid.mem_fence()`| yes  | yes    | yes\*  | yes   |

\* Quadrants wheels on macOS bundle MoltenVK 1.4.2, which selects the Metal Shading Language (MSL) target for the system. Custom Vulkan builds on macOS need MoltenVK 1.4.2 or newer with an MSL target of at least 3.2 for grid fences.

### Naming and deprecated alias

The op was previously named `qd.simt.grid.memfence()` (no underscore). It is still callable under that name as a deprecated alias that emits `DeprecationWarning` on first use; new code should use `qd.simt.grid.mem_fence()`. The alias will be removed in a future release.

## Barrier vs fence at grid scope

There is no `grid.sync()`: Quadrants does not provide a barrier that makes all blocks wait for one another within a single kernel launch. Finish the kernel and launch another when you need all blocks to complete before the next phase begins.

What Quadrants does provide at grid scope is a pure **memory fence**:

- **`qd.simt.grid.mem_fence()`** orders memory operations issued by the calling thread so that prior writes are visible to other threads **anywhere in the grid** (across blocks) before any subsequent read in the calling thread can be reordered ahead of the fence. It does **not** synchronize threads.
- For full thread synchronization across the grid, finish the current kernel and launch a new one — the implicit kernel-end barrier is the canonical cross-block synchronization in Quadrants.

## Semantics

### `qd.simt.grid.mem_fence()`

A device-scope memory fence. Threads do not need to reach this call together, so it is safe to call from a conditional such as `if tid == 0`. Backend implementation details are in [the advanced section](#under-the-hood-advanced).

Use the [atomic flag protocol](atomics.md#publishing-other-data) to publish data to other blocks. Initialize the flags before the communicating threads run. The producer writes its payload, fences, and publishes readiness atomically. The consumer observes readiness atomically, fences, and reads the payload. Ordinary field and ndarray payloads work with this protocol on the bundled Vulkan backend on macOS.

For example, one thread in each block can publish its partial sum and atomically increment an arrival counter. The last arriving block can then read the partial sums. Initialize `arrivals` to zero before the launch.

```python
if tid == 0:
    partials[bid] = block_sum
    qd.simt.grid.mem_fence()
    if qd.atomic_add(arrivals[0], 1) == num_blocks - 1:
        qd.simt.grid.mem_fence()
        for block_index in range(num_blocks):
            total[0] += partials[block_index]
```

A fence orders memory accesses made by the calling thread. It offers no scheduling guarantee for waiting threads. If a consumer spins while occupying resources needed by an unscheduled producer, the kernel can stall. Use an algorithm that avoids this dependency, such as having the last arriving block read the earlier blocks' results. Separate producer and consumer launches also avoid the dependency.

## Performance and portability notes

- **Fence cost varies by device and workload.** In tight loops, batch multiple payload writes before the publication fence where the synchronization protocol allows it.
- **Fence on both sides of publication.** The producer fences before the atomic flag update. The consumer observes the flag atomically and fences before reading the payload.
- **Not a substitute for atomics on contended locations.** A fence orders writes but does not serialize them. If multiple blocks write to the same location, you need an atomic regardless of how the fence is placed.

## Under the hood (advanced)

### Per-backend lowering

- **CUDA**: `__threadfence()` (NVVM intrinsic `nvvm_membar_gl`).
- **AMDGPU**: an LLVM IR `fence syncscope("agent") acq_rel` synthesized in `llvm_context.cpp::patch_fence` after the bitcode is retargeted to AMDGCN. (We can't use `__builtin_amdgcn_fence` directly because the runtime stubs are compiled host-side.)
- **Vulkan** uses SPIR-V `OpMemoryBarrier` with device scope and acquire-release semantics for device and workgroup memory. On macOS, MoltenVK emits a sequentially consistent device-scope fence. Quadrants also enables Metal device coherence for the data buffers in shaders that use the grid fence.
- **Metal**: same SPIR-V op as Vulkan; SPIRV-Cross targets MSL 3.2 and emits `atomic_thread_fence(mem_flags::mem_device | mem_flags::mem_threadgroup, memory_order_seq_cst, thread_scope_device)`. This orders both non-atomic and atomic memory accesses on Apple Silicon with macOS 15+.

## Related

- `qd.simt.block.*` — the block-scope counterpart, including `qd.simt.block.mem_fence()` (block-scope fence) and `qd.simt.block.sync()` (block-scope barrier).
- `qd.simt.subgroup.*` — subgroup-scope barriers, fences, shuffles, and reductions.
- [parallelization](parallelization.md) — the broader synchronization story; explains how grid-scope fences fit relative to atomics, block barriers, and the kernel boundary.
