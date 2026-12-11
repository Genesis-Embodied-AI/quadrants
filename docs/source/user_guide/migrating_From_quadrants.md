# Migrating from earlier Quadrants releases

This guide covers changes to make when upgrading code that relies on earlier Quadrants behavior.

## Augmented assignments are non-atomic

Augmented assignments previously performed implicit atomic updates. In kernel and function scope, assignments such as `+=`, `-=`, `&=`, `|=`, and `^=` perform ordinary read/modify/write updates. For example, `a[i] += value` has the same update semantics as `a[i] = a[i] + value`, while evaluating the target once.

Use augmented assignments for thread-local values and array elements owned by one thread. When parallel iterations update the same location, use an explicit atomic operation:

```python
@qd.kernel
def sum_values(values: qd.types.ndarray(), total: qd.types.ndarray()):
    for i in range(values.shape[0]):
        qd.atomic_add(total[0], values[i])
```

**Update your code:** replace `+=`, `-=`, `&=`, `|=`, and `^=` with `qd.atomic_add`, `qd.atomic_sub`, `qd.atomic_and`, `qd.atomic_or`, and `qd.atomic_xor` wherever concurrent updates must be preserved. This also applies to scalar accumulators declared outside a parallel loop. Multiplication, division, remainder, shifts, and exponentiation assignments already used ordinary updates.

Autodiff accumulation into fields and ndarrays also needs explicit `qd.atomic_add` or `qd.atomic_sub`, even when each parallel iteration owns a separate element. Ordinary augmented assignment introduces a read followed by a write instead of the accumulation operation expected by autodiff.

Specialized augmented-assignment APIs, such as sparse-matrix triplet insertion and tile outer-product subtraction, retain their own semantics. See [atomic operations](atomics.md) for the explicit atomic API.

## `qd.volatile_load` has been removed

The public `qd.volatile_load` API has been removed. It prevented certain compiler optimizations but did not provide portable cross-thread synchronization.

For ordinary reads that do not race with another thread's writes, replace `qd.volatile_load(values[i])` with `values[i]`.

For GPU producer-consumer communication, do not replace a polling load with a plain read. Use atomic accesses to an integer readiness flag and matching fences: the producer writes the payload, fences, then publishes the flag atomically; the consumer polls atomically, fences after observing readiness, then reads the payload. For example, use `qd.atomic_exchange(flag, READY)` to publish and `qd.atomic_or(flag, 0)` to poll. See the [complete publication protocol](atomics.md#publishing-other-data) and its [scheduling restrictions](grid.md#progress-and-deadlock). Separate producer and consumer kernel launches are an alternative when in-kernel waiting cannot be made safe.

There is no general replacement API for volatile access to external devices or other side-effecting memory. Such uses require a separately supported interface; neither a plain load nor an atomic flag operation is a drop-in substitute.
