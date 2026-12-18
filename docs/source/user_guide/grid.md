# Grid primitives

Grid-level primitives operate across **all blocks of a single kernel launch** — i.e. the entire device for the duration of one kernel. They sit one tier above block-scope primitives and one tier below "finish the kernel and launch a new one" (the only fully cross-block thread synchronization Quadrants offers).

Grid ops live under `qd.simt.grid`. The namespace currently contains a single op, the device-scope memory fence:

## What's available

| Op                        | CUDA | AMDGPU | Vulkan | Metal |
|---------------------------|------|--------|--------|-------|
| `qd.simt.grid.mem_fence()`| yes  | yes    | yes\*  | broken |

\* Vulkan on Linux/Windows supports device-scope memory fences. Vulkan on macOS uses MoltenVK, a Vulkan-to-Metal translation layer. Use separate kernel launches for publication on that path because its cross-block fence behavior has not been verified. Metal targets Metal Shading Language (MSL) 3.2 on macOS 15+, but its fences are not working correctly yet. Use separate producer and consumer kernel launches on Metal too.

> FIXME: Fix Metal's device-scope memory fences ([quadrants#925](https://github.com/Genesis-Embodied-AI/quadrants/issues/925)) and validate producer-consumer publication before marking Metal as supported above.

### Naming and deprecated alias

The op was previously named `qd.simt.grid.memfence()` (no underscore). It is still callable under that name as a deprecated alias that emits `DeprecationWarning` on first use; new code should use `qd.simt.grid.mem_fence()`. The alias will be removed in a future release.

## Barrier vs fence at grid scope

There is no `grid.sync()`: Quadrants does not provide a barrier that makes all blocks wait for one another within a single kernel launch. Finish the kernel and launch another when you need all blocks to complete before the next phase begins.

What Quadrants does provide at grid scope is a pure **memory fence**:

- **`qd.simt.grid.mem_fence()`** orders memory operations issued by the calling thread across the device. It does not make other threads wait or observe a publication by itself; use it with atomic flag accesses and a matching fence in the reader, as shown below.
- For full thread synchronization across the grid, finish the current kernel and launch a new one — the implicit kernel-end barrier is the canonical cross-block synchronization in Quadrants.

## Semantics

### `qd.simt.grid.mem_fence()`

A device-scope memory fence. On the supported backends above, threads do not need to reach this call together, so it is safe to call from a conditional such as `if tid == 0`. Backend implementation details are in [the advanced section](#under-the-hood-advanced).

Use this when one block (or one thread per block) needs to publish data to global memory and have the publication be visible to other blocks **without** waiting at a kernel boundary. For example, each block can publish a partial sum and read the partial sums produced by preceding blocks. In the sketch below, [`qd.simt.block.global_thread_idx()`](block.md#blockglobal_thread_idx) returns the thread's index across the entire kernel launch. This illustrates the memory-ordering protocol, not a complete scan or a guarantee of scheduling progress; read [progress restrictions](#progress-and-deadlock) before using it:

```python
@qd.kernel
def lookback_scan(...) -> None:
    bid = qd.simt.block.global_thread_idx() // BLOCK_SIZE
    tid = qd.simt.block.global_thread_idx() %  BLOCK_SIZE

    block_sum = ...

    if tid == 0:
        partials[bid] = block_sum
        qd.simt.grid.mem_fence()
        qd.atomic_exchange(flags[bid], STATE_AGGREGATE)

    if tid == 0:
        prev = bid - 1
        while prev >= 0:
            while qd.atomic_or(flags[prev], 0) == STATE_INVALID:
                pass
            qd.simt.grid.mem_fence()
            block_sum += partials[prev]
            prev -= 1
```

Initialize the integer flags to `STATE_INVALID` before launching the kernel, with `STATE_AGGREGATE` as a distinct ready value. The publishing thread must already have its complete `block_sum`; if other threads helped produce it, synchronize those contributions within the block first. Keep each published partial sum unchanged until its consumers finish.

The two fences serve different purposes:

1. The producer fence orders the payload write before the atomic ready-flag update.
2. The consumer fence, after atomic polling observes readiness, orders the subsequent payload read.

The flag operations are atomic on both sides. `qd.atomic_or(flag, 0)` returns the current flag value while leaving its numeric value unchanged. These GPU atomics are relaxed: neither replaces its side's fence. See [memory ordering](atomics.md#memory-ordering).

The fence itself does not require other threads to reach the same call, so it can appear inside `if tid == 0`. A [block barrier](block.md#blocksync) has different participation requirements and cannot replace this fence inside that conditional.

#### Spin-wait gotcha

An ordinary array read does not tell the compiler that another thread may change the value:

```python
while flags[prev] == STATE_INVALID:
    pass
```

The compiler may read the flag once and reuse that value on every iteration, causing an infinite loop. Use atomic polling as in the example above. A fence inside this plain-load loop does not replace the atomic flag accesses required by the publication protocol.

### Progress and deadlock

Correct memory ordering does not guarantee scheduling progress: the producer must be able to run while the consumer waits. GPUs can run only a limited number of blocks at once. If waiting blocks occupy the resources needed by producers that have not started, the kernel can deadlock. Do not assume that blocks start in index order, or that a producer thread can always advance while another thread spins.

Use an in-kernel polling scheme only when its scheduling and thread-participation requirements are established for the target backend and launch configuration. Otherwise, launch the producer kernel first and the consumer kernel afterward, with the normal ordering between kernel launches. Use separate kernel launches on Metal, whose fences are not working correctly yet, and Vulkan on macOS, whose device-scope fence behavior has not been verified.

## Performance and portability notes

- **GPU portability.** Use this protocol on CUDA, AMDGPU, or Vulkan on Linux/Windows. Use separate kernel launches on Metal while its fences remain broken, and on Vulkan on macOS until its device-fence lowering is verified.
- **Fence cost varies by device and workload.** In tight loops, batch multiple payload writes before the publication fence where the synchronization protocol allows it.
- **Pair fences with atomic flag accesses.** The producer fences before publishing the flag atomically; the consumer fences after observing it atomically and before reading the payload. An atomic flag read alone does not order the payload read.
- **Not a substitute for atomics on contended locations.** A fence orders writes but does not serialize them. If multiple blocks write to the same location, you need an atomic regardless of how the fence is placed.

## Under the hood (advanced)

### Per-backend lowering

- **CUDA**: `__threadfence()` (NVVM intrinsic `nvvm_membar_gl`).
- **AMDGPU**: an LLVM IR `fence syncscope("agent") acq_rel` synthesized in `llvm_context.cpp::patch_fence` after the bitcode is retargeted to AMDGCN. (We can't use `__builtin_amdgcn_fence` directly because the runtime stubs are compiled host-side.)
- **Vulkan**: SPIR-V `OpMemoryBarrier(ScopeDevice, AcquireRelease | UniformMemory)` emitted by `spirv_codegen.cpp` for the `gridMemoryBarrier` internal op.
- **Metal**: same SPIR-V op as Vulkan; SPIRV-Cross targets MSL 3.2 and emits `atomic_thread_fence(mem_flags::mem_device | mem_flags::mem_threadgroup, memory_order_seq_cst, thread_scope_device)`. The current Metal fence behavior is not working correctly yet; this lowering must not be taken as a working publication guarantee.

## Related

- `qd.simt.block.*` — the block-scope counterpart, including `qd.simt.block.mem_fence()` (block-scope fence) and `qd.simt.block.sync()` (block-scope barrier).
- `qd.simt.subgroup.*` — subgroup-scope barriers, fences, shuffles, and reductions.
- [parallelization](parallelization.md) — the broader synchronization story; explains how grid-scope fences fit relative to atomics, block barriers, and the kernel boundary.
