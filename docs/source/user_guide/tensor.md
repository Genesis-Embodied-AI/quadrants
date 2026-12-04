# Tensors

Quadrants offers two underlying tensor implementations, [`qd.field` and `qd.ndarray`](tensor_types.md). They have different runtime/compile-time trade-offs, and different physical memory layouts can suit different kernels.

The tensor API lets you pick both the **backend** and the **physical memory layout** on a per-tensor basis at allocation time. The rest of the system (kernels, [fastcache](fastcache.md), autograd) stays out of the way.

See [`tensor_types`](tensor_types.md), [`scalar_tensors`](scalar_tensors.md), and [`matrix_vector`](matrix_vector.md) for the underlying tensor primitives.

## Choosing a backend: `qd.Backend`

`qd.Backend` is an `IntEnum` with two members:

| Member | Underlying type | When to prefer |
|---|---|---|
| `qd.Backend.FIELD` | `qd.field` | Faster at runtime; recompiles when any dimension size changes. |
| `qd.Backend.NDARRAY` | `qd.ndarray` | Slower at runtime but avoids recompilation when sizes change. |

The choice is per tensor: a single program can freely mix backends.

## Allocating a tensor with `qd.tensor()`

`qd.tensor(dtype, shape, backend=...)` is a thin dispatcher over `qd.field` and `qd.ndarray`. It selects the underlying allocator based on the `backend=` keyword:

```python
import quadrants as qd

qd.init(arch=qd.x64)

a = qd.tensor(qd.f32, shape=(4, 5))                                 # ndarray (default)
b = qd.tensor(qd.f32, shape=(4, 5), backend=qd.Backend.FIELD)       # field

assert isinstance(a, qd.Tensor)
assert isinstance(b, qd.Tensor)
```

`qd.tensor()` (and the `qd.Vector.tensor` / `qd.Matrix.tensor` siblings) returns a `qd.Tensor` wrapper that uniformly forwards a fixed surface (`shape`, `dtype`, `layout`, `to_numpy`, `from_numpy`, `to_torch`, `from_torch`, `to_dlpack`, `fill`, `copy_from`, `grad`, host-side `__getitem__` / `__setitem__`, pickle) regardless of which backend it wraps. Drop down to the bare impl with `t._unwrap()` (returns the underlying object that `qd.ndarray` or `qd.field` created - a `qd.Ndarray` or `qd.ScalarField` instance respectively) only if you need a backend-specific knob.

The default backend is `qd.Backend.NDARRAY`: it avoids recompilation when sizes change.

## Vector and matrix tensors

For tensors whose elements are vectors or matrices, use `qd.Vector.tensor` or `qd.Matrix.tensor`. They dispatch over `qd.Vector.field` / `qd.Vector.ndarray` and `qd.Matrix.field` / `qd.Matrix.ndarray` respectively, with the same `backend=` keyword:

```python
import quadrants as qd

qd.init(arch=qd.x64)

# A 1-D tensor of 4 length-3 vectors (ndarray backend, default).
v = qd.Vector.tensor(3, qd.f32, shape=(4,))

# Same shape, on the field backend.
u = qd.Vector.tensor(3, qd.f32, shape=(4,), backend=qd.Backend.FIELD)

# A 1-D tensor of 3 (2x2) matrices, ndarray backend.
m = qd.Matrix.tensor(2, 2, qd.f32, shape=(3,))
```

## Initial values

Pass `fill=` to initialize a tensor at allocation. All three factories support it on both storage backends:

```python
weights = qd.tensor(qd.f32, shape=(4, 5), fill=1.0)
gravity = qd.tensor(qd.f32, shape=(), backend=qd.Backend.FIELD, fill=-9.81)
directions = qd.Vector.tensor(3, qd.f32, shape=8, fill=[0, 0, 1])
matrices = qd.Matrix.tensor(2, 2, qd.f32, shape=4, fill=[[1, 0], [0, 1]])
```

A scalar fills every component. Vector and matrix tensors also accept per-component lists, tuples, or Quadrants vectors and matrices. The values are captured at declaration. `fill=` initializes only the tensor's forward values, leaving gradient buffers at their defaults.

With `Backend.FIELD`, initialization is deferred with allocation, so consecutive declarations can share storage allocation without an intervening kernel launch. With `Backend.NDARRAY`, initialization is submitted during allocation.

## Gradients

`needs_grad=True` works on every tensor factory and on every backend, by passing the keyword through to the underlying `qd.field` / `qd.ndarray` call. Enabling it allocates a matching gradient buffer, reachable as `.grad`, alongside the tensor's own forward values (the *primal*):

```python
import quadrants as qd

qd.init(arch=qd.x64)

# Ndarray-backed primal + grad (default backend).
a = qd.tensor(qd.f32, shape=(4,), needs_grad=True)
assert a.grad is not None

# Same on the field backend.
b = qd.tensor(qd.f32, shape=(4,), backend=qd.Backend.FIELD, needs_grad=True)
assert b.grad is not None

# Kernels write through canonical indices on both primal and grad.
@qd.kernel
def write_grad(x: qd.Tensor):
    for i in range(4):
        x.grad[i] = i * 100.0

write_grad(a)
print(a.grad.to_numpy())   # [0., 100., 200., 300.]
```

Gradient buffers always share the canonical shape of the primal, on both backends. The `needs_grad` keyword also passes through `qd.Vector.tensor` and `qd.Matrix.tensor` for compound element types.

## Controlling physical layout

Tweaking the memory layout on a per-tensor basis is commonly used to improve runtime performance. In practice, tuning axis order is sufficient in most cases. For advanced users seeking finer-grained control over the memory layout, see the SNode API (`qd.root`), the lower-level interface for describing how a tensor's storage is hierarchically nested in memory (an SNode is one level of that nesting).

The `layout=` keyword lets you pick per-tensor:

```python
import quadrants as qd

qd.init(arch=qd.x64)

# Default (canonical) layout: same order as the canonical shape.
a = qd.tensor(qd.f32, shape=(N, B))

# Transposed storage: axis 1 (batch) becomes the outer SNode, axis 0 inner.
b = qd.tensor(qd.f32, shape=(N, B), layout=(1, 0))
```

`layout` is a tuple of `int` listing the **canonical axis index at each successive memory-nesting level, outermost first**. It must be a permutation of `range(len(shape))`. The canonical (logical) shape that you pass and that `tensor.shape` returns is *not* affected by `layout`:

```python
b = qd.tensor(qd.f32, shape=(N, B), layout=(1, 0))
assert b.shape == (N, B)        # canonical shape, unchanged
b[i, j] = ...                   # canonical indexing in kernels still works
```

Any permutation is supported, up to Quadrants' maximum number of tensor dimensions (`quadrants_max_num_indices`, a compile-time constant currently equal to 12). `layout=None` and the identity permutation (`(0, 1, ..., N-1)`) are equivalent and forward no permutation to the underlying allocator.

For vector or matrix elements, pass the compound dtype to `qd.tensor`, or use `qd.Vector.tensor` / `qd.Matrix.tensor`. All three factories accept `layout=`. The permutation covers only the axes of `shape`; vector components and matrix rows/columns stay innermost in their original order:

```python
v = qd.tensor(qd.types.vector(3, qd.f32), shape=(4, 5), layout=(1, 0))
m = qd.tensor(qd.types.matrix(2, 3, qd.f32), shape=(4, 5), layout=(1, 0), backend=qd.Backend.FIELD)
assert v.shape == m.shape == (4, 5)
assert v.to_numpy().shape == (4, 5, 3)
assert m.to_numpy().shape == (4, 5, 2, 3)
```

The vector tensor above stores axis 1 outermost, then axis 0, then the three components. Indexing remains `v[i, j][component]`, and exports use canonical shape axes followed by component axes. The equivalent convenience-factory calls are:

```python
v = qd.Vector.tensor(3, qd.f32, shape=(4, 5), layout=(1, 0))
m = qd.Matrix.tensor(2, 3, qd.f32, shape=(4, 5), layout=(1, 0), backend=qd.Backend.FIELD)
```

The ndarray constructors `qd.ndarray`, `qd.Vector.ndarray` and `qd.Matrix.ndarray` take the same `layout=` keyword, for code that allocates ndarrays directly rather than through `qd.tensor`. They return the bare ndarray (not a `qd.Tensor` wrapper), with the same canonical shape, indexing and interop behavior:

```python
x = qd.ndarray(qd.f32, shape=(N, B), layout=(1, 0))
v = qd.Vector.ndarray(3, qd.f32, shape=(N, B), layout=(1, 0))
m = qd.Matrix.ndarray(2, 3, qd.f32, shape=(N, B), layout=(1, 0))
assert x.shape == (N, B) and x.layout == (1, 0)
```

Pickling a bare ndarray keeps its values but not its layout: the restored ndarray uses the default layout. Pickle a `qd.Tensor` to keep both.

For best performance, pair `qd.tensor(..., layout=...)` with a matching iteration order via `qd.ndrange(..., axes=...)` (see [`parallelization`](parallelization.md#controlling-iteration-order-with-axes)): the permutation has the same meaning in both APIs (canonical axis index at each successive nesting level, outermost first), and using the same value on both lines adjacent flat threads up with adjacent physical memory slots.

Quadrants rejects mismatched / invalid layouts up front:

```python
qd.tensor(qd.f32, shape=(4, 5), layout=(0, 1, 2))   # ValueError: wrong length
qd.tensor(qd.f32, shape=(4, 5), layout=(0, 0))      # ValueError: not a permutation
qd.tensor(qd.f32, shape=(4, 5), order="ji")         # TypeError: use layout=
```

## Interop with NumPy and PyTorch

Every Python-side accessor — `tensor.shape`, `tensor.layout`, `tensor.to_numpy()`, `tensor.to_numpy(dtype=...)`, `tensor.from_numpy(...)`, `tensor.to_torch(device=...)`, `tensor.from_torch(...)`, `tensor.to_dlpack()` (and therefore anything built on top of it like `torch.utils.dlpack.from_dlpack`) — returns the **canonical view**: the shape you passed at allocation time, indexed in canonical axis order.

`layout=` is purely an internal performance hint. The data lives in permuted physical storage, but Python callers never have to reason about that:

```python
a = qd.tensor(qd.f32, shape=(N, B), layout=(1, 0))
assert a.shape == (N, B)                 # canonical
assert a.layout == (1, 0)                # introspectable
assert a.to_numpy().shape == (N, B)      # canonical view of the same data

# Round-trips work in canonical-shape terms.
src = np.zeros((N, B), dtype=np.float32)
a.from_numpy(src)
assert (a.to_numpy() == src).all()

# DLPack carries the canonical shape with permuted strides; the resulting torch tensor is a transposed view of the underlying buffer (no data movement until you call ``.contiguous()``).
import torch
t = torch.utils.dlpack.from_dlpack(a.to_dlpack())
assert tuple(t.shape) == (N, B)

# ``to_torch`` / ``from_torch`` are equivalent on either backend.
out = a.to_torch()
assert tuple(out.shape) == (N, B)
a.from_torch(out)
```

The exact same surface is available on both backends — switching `qd.tensor(..., backend=qd.Backend.FIELD/NDARRAY)` does not require any other code change at the call site.

### Zero-copy with `copy=False`

`to_numpy()` and `to_torch()` accept a keyword-only `copy` argument:

```python
a = qd.tensor(qd.f32, shape=(1024,))
a.fill(1.0)

view  = a.to_torch(copy=False)   # zero-copy: aliases a's memory, or ValueError
auto  = a.to_torch(copy=None)    # zero-copy if possible, otherwise copy
clone = a.to_torch(copy=True)    # independent copy (default)
```

| Value | Behavior |
|---|---|
| `True` (default) | Independent copy via kernel. Safe to mutate freely. |
| `None` | Zero-copy when available, otherwise falls back to a copy silently. |
| `False` | Zero-copy DLPack view, or `ValueError` if unsupported for this backend/dtype. |

`copy=False` and `copy=None` avoid both the buffer allocation and the copy kernel when zero-copy is available — the returned numpy array or torch tensor points directly at Quadrants' existing memory. For a large tensor this eliminates a potentially expensive memcpy and a device-side kernel launch. Writes through the view are immediately visible to subsequent Quadrants kernels (and vice versa), removing the need for `to_torch` → modify → `from_torch` round-trips.

The difference between `False` and `None`: `copy=False` raises `ValueError` when zero-copy is not supported (e.g. unsupported dtype or GPU-to-numpy), while `copy=None` silently falls back to a kernel copy in those cases. Use `copy=None` when you want zero-copy as a best-effort optimization without having to handle exceptions.

The tradeoff of zero-copy is lifetime coupling: the view is invalidated on `qd.reset()` or `qd.init()` (both of which release the current Quadrants runtime allocations), and on GPU you must be mindful of stream synchronization when both frameworks write to the same buffer.

This works identically on both backends. For the full support matrix (which backends/dtypes qualify, lifetime caveats, Metal synchronization) see [`interop`](interop.md#zero-copy-interop-via-dlpack).

Gradient buffers behave identically: `a.grad.to_numpy()` returns the canonical view of the gradient.

## Annotating kernel arguments: `qd.Tensor`

Kernel parameter annotations use `qd.Tensor` regardless of backend. The same class doubles as the wrapper class returned by `qd.tensor()`, so the annotation and the runtime values agree:

```python
import quadrants as qd

qd.init(arch=qd.x64)

@qd.kernel
def fill(x: qd.Tensor):
    for i in range(x.shape[0]):
        x[i] = i

a = qd.tensor(qd.f32, shape=(4,), backend=qd.Backend.FIELD)
b = qd.tensor(qd.f32, shape=(4,), backend=qd.Backend.NDARRAY)

fill(a)   # field branch
fill(b)   # ndarray branch
```

Inside the kernel the argument is the bare impl rather than the wrapper, so kernel bodies still write `x[i, j]` and pay no per-call cost for the wrapper.

For a parameter annotated `qd.Tensor`, calls to the same kernel may alternate among a wrapper, its bare field or ndarray implementation, and `None`. If callers can pass `None`, guard tensor operations with [`qd.static()`](static.md), for example `if qd.static(x is not None):`; the guarded operations are not traced for the `None` specialization. The parameter remains annotated `qd.Tensor`, and `None` must be passed explicitly.

A `qd.Tensor` parameter also accepts **external arrays** - `numpy.ndarray` and `torch.Tensor` - in addition to the `qd.field` / `qd.ndarray` tensors and `None`. An external array is specialized by its dtype, rank and gradient state rather than by the identity of the array object, so two distinct arrays that share those properties reuse the same compiled kernel, while any difference between them - including a torch tensor's `requires_grad` - compiles a separate one.

### Declaring that an argument may be `None`: `T | None`

To make it explicit in the signature that an argument accepts `None`, spell it `T | None`. This is supported for three annotation families: `qd.Tensor`, `qd.types.Template`, and [`qd.types.NDArray`](tensor_types.md). The `typing.Optional[T]` spelling is equivalent for the two class-style families (`qd.Tensor`, `qd.types.Template`) but not for `qd.types.NDArray[...]`: a subscripted ndarray annotation evaluates to an instance that `typing.Optional[...]` cannot wrap (it raises `TypeError` while the annotation is being constructed), so ndarray arguments must use the `T | None` spelling. Guard the present-only operations with `qd.static(x is not None)` exactly as above:

```python
@qd.kernel
def add_bias(out: qd.types.NDArray[qd.f32, 1], bias: qd.Tensor | None):
    for i in range(out.shape[0]):
        if qd.static(bias is not None):
            out[i] = qd.f32(i) + bias[i]
        else:
            out[i] = qd.f32(i)

add_bias(out, None)   # absent: the bias branch is specialized away
add_bias(out, bias)   # present: bias is a qd.Tensor (or a bare field / ndarray)
```

The bare `qd.Tensor` spelling (above) keeps accepting `None`, so `x: qd.Tensor` and `x: qd.Tensor | None` behave the same at runtime; `T | None` is the form to prefer when you want the optionality visible in the signature. Only the two-member `T | None` union is accepted - other unions (`A | B`, `A | B | None`) and `| None` on any other annotation family are rejected at kernel-registration time.

All three families accept `None` at launch: `qd.Tensor | None`, `qd.types.Template | None` and `qd.types.NDArray[...] | None`. For an optional `qd.types.NDArray` argument, passing `None` specializes away any branch guarded with `if qd.static(x is not None):` and consumes no runtime argument slot; a present array is dispatched by its dtype, rank and gradient state exactly as a non-optional ndarray argument is.

`qd.Tensor` is also the right annotation when storing a tensor as a `dataclasses.dataclass` member:

```python
@dataclass
class State:
    a: qd.Tensor
    b: qd.Tensor
```

## Pickle

`qd.Tensor` objects are picklable on **both** backends, including under non-identity layouts. Round-trip (pickle then unpickle) preserves the canonical data, the dtype, the shape, and the layout:

```python
import pickle
import quadrants as qd

qd.init(arch=qd.x64)

a = qd.tensor(qd.f32, shape=(3, 4), backend=qd.Backend.FIELD, layout=(1, 0))
a.from_numpy(np.arange(12, dtype=np.float32).reshape(3, 4))

restored = pickle.loads(pickle.dumps(a))
assert isinstance(restored, qd.Tensor)
assert restored.shape == (3, 4)
assert restored.layout == (1, 0)
assert (restored.to_numpy() == a.to_numpy()).all()
```

## Wrapping a bare tensor: `qd.wrap`

If you have a bare `qd.field` / `qd.ndarray` / `qd.Vector.field` / `qd.Matrix.field` / `qd.Vector.ndarray` / `qd.Matrix.ndarray` impl (e.g. from older code or library boundaries) and want the unified `qd.Tensor` surface around it, use `qd.wrap(impl)`. It picks the most specific subclass (`Tensor`, `VectorTensor`, `MatrixTensor`):

```python
import quadrants as qd

qd.init(arch=qd.x64)

a = qd.ndarray(qd.f32, shape=(4, 5))
t = qd.wrap(a)
assert isinstance(t, qd.Tensor)
assert t._unwrap() is a   # same underlying impl
```

`qd.wrap` is the only sanctioned way to construct a wrapper around a bare impl after the fact. The `qd.Tensor(impl)` constructor itself rejects double-wrapping so you can't accidentally end up with a `Tensor` containing a `Tensor`.

## Cross-backend `copy_from` is not supported

`tensor.copy_from(other)` requires both tensors to share the same backend. Mixed-backend copies are not supported:

```python
a = qd.tensor(qd.f32, shape=(4,), backend=qd.Backend.FIELD)
b = qd.tensor(qd.f32, shape=(4,), backend=qd.Backend.NDARRAY)
a.copy_from(b)   # raises: cross-backend copy unsupported
```

If you genuinely need to move data across backends, route it through Torch: `a.from_torch(b.to_torch())`.

## Known asymmetry: real-dtype `.grad` placeholder on the field backend

For tensors of a real (`f32` / `f64`) dtype allocated **without** `needs_grad=True`, the field backend exposes `t.grad` as a wrapper around an un-placed gradient placeholder - a gradient field whose storage has not been allocated yet. You can allocate it later with the `qd.root` placement calls: `qd.root.place(t.grad)` allocates storage for that one gradient field, while `qd.root.lazy_grad()` allocates it for every gradient field declared so far. The ndarray backend reports `t.grad is None` in the same case:

```python
t_field = qd.tensor(qd.f32, shape=(4,), backend=qd.Backend.FIELD)
t_nd    = qd.tensor(qd.f32, shape=(4,), backend=qd.Backend.NDARRAY)

t_field.grad   # Tensor wrapper around an un-placed grad field (ready for manual placement)
t_nd.grad      # None
```

Pass `needs_grad=True` at tensor creation to automatically allocate gradient storage with default memory layout if needed: floating-point tensors get a grad buffer of the same shape and dtype as the primal, whereas integer-dtype tensors never get a grad buffer - `needs_grad=True` is a no-op there.

Use `Tensor.has_grad()` to check whether the gradient storage (`.grad`) is actually allocated, regardless of whether the allocation came from `needs_grad=True` or a manual `qd.root.place(field.grad)`:

```python
t_field.has_grad()   # False -- the placeholder has not been placed
t_nd.has_grad()      # False

ng = qd.tensor(qd.f32, shape=(4,), needs_grad=True)
ng.has_grad()        # True
```

Reading or writing `.grad` on an un-allocated gradient raises `QuadrantsRuntimeError("Field has no allocation. ...")` - the failure is loud, never silent. Use `has_grad()` as the pre-check in generic code paths that may receive either a `needs_grad` tensor or a plain one. `has_dual()` mirrors it for the [forward-mode dual](autodiff.md#forward-mode-ad-via-qdadfwdmode) companion (the tangent buffer used for forward-mode autodiff, the forward-mode counterpart to `.grad`).
