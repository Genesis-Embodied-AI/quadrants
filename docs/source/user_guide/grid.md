# Grid primitives

Grid-level primitives operate across **all blocks of a single kernel launch** — i.e. the entire device for the duration of one kernel. They sit one tier above block-scope primitives and one tier below "finish the kernel and launch a new one" (the only fully cross-block thread synchronization Quadrants offers).

Grid ops live under `qd.simt.grid`. The namespace currently contains a single op, the device-scope memory fence:

## What's available

| Op                        | CUDA | AMDGPU | Vulkan | Metal |
|---------------------------|------|--------|--------|-------|
| `qd.simt.grid.mem_fence()`| yes  | yes    | yes\*  | yes   |

\* Native Vulkan (Linux / Windows) supports device-scope memory fences. Vulkan on macOS uses MoltenVK, whose MSL target selection is separate from Quadrants' native Metal backend; this change does not establish its cross-workgroup fence behavior. Use separate kernel launches for publication on that path until its generated shader is verified. Native Metal targets MSL 3.2 on macOS 15+ and supports device-scope fences that order both non-atomic and atomic memory accesses.

Per-backend lowering:

- **CUDA**: `__threadfence()` (NVVM intrinsic `nvvm_membar_gl`).
- **AMDGPU**: an LLVM IR `fence syncscope("agent") acq_rel` synthesized in `llvm_context.cpp::patch_fence` after the bitcode is retargeted to AMDGCN. (We can't use `__builtin_amdgcn_fence` directly because the runtime stubs are compiled host-side.)
- **Vulkan**: SPIR-V `OpMemoryBarrier(ScopeDevice, AcquireRelease | UniformMemory)` emitted by `spirv_codegen.cpp` for the `gridMemoryBarrier` internal op.
- **Metal**: same SPIR-V op as Vulkan; SPIRV-Cross targets MSL 3.2 and emits `atomic_thread_fence(mem_flags::mem_device | mem_flags::mem_threadgroup, memory_order_seq_cst, thread_scope_device)`. This orders both non-atomic and atomic memory accesses on Apple Silicon with macOS 15+.

### Naming and deprecated alias

The op was previously named `qd.simt.grid.memfence()` (no underscore). It is still callable under that name as a deprecated alias that emits `DeprecationWarning` on first use; new code should use `qd.simt.grid.mem_fence()`. The alias will be removed in a future release.

## Barrier vs fence at grid scope

There is no `grid.sync()` — Quadrants does not expose a thread-converging barrier across blocks within a single kernel launch. The reasons are practical: CUDA cooperative groups need launch-time opt-in, AMDGPU and SPIR-V either lack a comparable primitive or expose it only under non-portable extensions, and the latency of an in-kernel grid barrier is comparable to a kernel relaunch on most hardware.

What Quadrants does provide at grid scope is a pure **memory fence**:

- **`qd.simt.grid.mem_fence()`** orders memory operations issued by the calling thread so that prior writes are visible to other threads **anywhere in the grid** (across blocks) before any subsequent read in the calling thread can be reordered ahead of the fence. It does **not** synchronize threads.
- For full thread synchronization across the grid, finish the current kernel and launch a new one — the implicit kernel-end barrier is the canonical cross-block synchronization in Quadrants.

## Semantics

### `qd.simt.grid.mem_fence()`

A device-scope memory fence. Lowering on each backend is described in "Per-backend lowering" above. No convergence requirement on any backend — safe to call from divergent control flow (e.g. inside `if tid == 0`).

Use this when one block (or one thread per block) needs to publish data to global memory and have the publication be visible to other blocks **without** waiting at a kernel boundary. The canonical use case is the decoupled-look-back pattern in Onesweep-style device scans:

```python
@qd.kernel
def lookback_scan(...) -> None:
    bid = qd.simt.block.global_thread_idx() // BLOCK_SIZE
    tid = qd.simt.block.global_thread_idx() %  BLOCK_SIZE

    block_sum = ...

    if tid == 0:
        partials[bid] = block_sum
        qd.simt.grid.mem_fence()
        flags[bid] = STATE_AGGREGATE

    if tid == 0:
        prev = bid - 1
        while prev >= 0:
            while flags[prev] == STATE_INVALID:
                qd.simt.grid.mem_fence()
            qd.simt.grid.mem_fence()
            block_sum += partials[prev]
            ...
```

The three `grid.mem_fence()` calls are doing different jobs:

1. The first orders the publication: any block reading `flags[bid] == STATE_AGGREGATE` is guaranteed to also see the published `partials[bid]`.
2. The second is **inside** the spin-wait, and is what forces each iteration to actually re-fetch `flags[prev]` from global memory (see "Spin-wait gotcha" below).
3. The third is the symmetric reader-side fence: after observing the predecessor's flag, the reader needs to refresh its view of `partials[prev]` (the scope of which is already global, but the fence pins down the ordering).

The fence does not require thread convergence, which is why it appears inside `if tid == 0` without deadlocking — `qd.simt.block.sync()` would deadlock there; `grid.mem_fence()` is safe.

> **Native Metal publication:** MSL 3.2 device fences order non-atomic payload accesses; the payload does not need to be atomic solely because the backend is Metal. Use the [atomic-flag publication protocol](atomics.md#publishing-other-data): write the payload, fence, update the flag atomically; observe the flag atomically, fence, read the payload. Vulkan on macOS follows MoltenVK's separate translation path; use separate kernel launches there until its device-fence lowering is verified.

#### Spin-wait gotcha

Quadrants ndarray reads compile to plain LLVM loads with no ordering or volatility. A naive spin-wait

```python
while flags[prev] == STATE_INVALID:
    pass
```

is therefore unsafe: LLVM's loop-invariant-code-motion will hoist the load out of the loop (the loop body has no aliasing writes), so once the first read sees `STATE_INVALID` the loop never observes the producer's update — it spins forever. Three correct approaches, in order of preference:

- **Volatile load** (recommended; cross-backend, cheapest):

  ```python
  while qd.volatile_load(flags[prev]) == STATE_INVALID:
      pass
  ```

  `qd.volatile_load` lowers to LLVM `load volatile` on CUDA / AMDGPU and to `OpLoad` with the SPIR-V `Volatile` `MemoryAccess` mask on Vulkan / Metal — the optimizer is forbidden from hoisting / merging the load on every backend, with no per-iteration cache-flush or atomic-RMW overhead. See [atomics](atomics.md) for the full primitive description, including the producer-side pairing requirements (atomic store, or plain store + fence on non-Metal backends).

- **Fence inside the loop body** (used in the example above; legacy approach):

  ```python
  while flags[prev] == STATE_INVALID:
      qd.simt.grid.mem_fence()
  ```

  Cost: one fence per spin iteration. A fence is an ordering primitive, not a replacement for atomic flag accesses in the publication protocol. Prefer atomic flag polling with a producer fence before publication and a reader fence after observing the flag, as described in [atomics](atomics.md#publishing-other-data).

- **Atomic load via `atomic_or` with zero** (legacy approach):

  ```python
  while qd.atomic_or(flags[prev], 0) == STATE_INVALID:
      pass
  ```

  `qd.atomic_or(x, 0)` is an atomic op that returns the current value without modifying it, which forces a real memory access on every iteration and additionally pins down ordering. Cheaper than a per-iteration full grid fence but still pays the atomic-RMW hardware cost (and contention with concurrent stores on the same cell). Was previously the only Metal-portable approach; `qd.volatile_load` now covers Metal too and is preferred for new code. Useful as a paired idiom with an atomic *store* on the producer side (`qd.atomic_or(flags[bid], STATE_AGGREGATE)`) when the producer also wants atomic-store semantics.

## Performance and portability notes

- **GPU portability.** CUDA, AMDGPU, native Vulkan, and native Metal with MSL 3.2 provide device-scope memory fences. Vulkan on macOS depends on MoltenVK's separate translation; use separate kernel launches until its device-fence lowering is verified.
- **Cost scales with the global-cache invalidation domain.** A grid fence drains the L2 (and on some GPUs the L1) caches of all SMs / CUs touching the address. On A100 / H100 the cost is on the order of tens to low hundreds of nanoseconds per call; AMDGPU `acq_rel` agent fences and Vulkan `OpMemoryBarrier(ScopeDevice)` are in the same ballpark on contemporary hardware. In tight loops, prefer batching multiple cross-block updates per fence.
- **Pair with the right ordering of memory ops.** The fence orders the *calling thread*'s memory ops; readers in other blocks need their own fence (or an atomic load) to refresh their view. The producer-fence + consumer-fence pattern is the canonical idiom.
- **Not a substitute for atomics on contended locations.** A fence orders writes but does not serialize them. If multiple blocks write to the same location, you need an atomic regardless of how the fence is placed.

## Related

- `qd.simt.block.*` — the block-scope counterpart, including `qd.simt.block.mem_fence()` (block-scope fence) and `qd.simt.block.sync()` (block-scope barrier).
- `qd.simt.subgroup.*` — subgroup-scope barriers, fences, shuffles, and reductions.
- [parallelization](parallelization.md) — the broader synchronization story; explains how grid-scope fences fit relative to atomics, block barriers, and the kernel boundary.
