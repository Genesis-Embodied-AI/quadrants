# Compound types

## Overview

It can be useful to combine multiple ndarrays or fields together into a single struct-like object that can be passed into kernels, and into @qd.func's.

The following compound types are available:
- `@dataclasses.dataclass` — lightweight container of tensors and primitives; can contain ndarrays
- `@qd.data_oriented` — enables object-oriented programming with Quadrants: `@qd.kernel` can decorate instance methods, with tensors stored on `self` instead of being passed in as kernel arguments or held as global fields
- `@qd.dataclass` — for structures that are embedded into the kernel, and don't contain ndarrays

| property                            | `@dataclasses.dataclass`              | `@qd.data_oriented`                   | `@qd.dataclass`                     |
|-------------------------------------|:-------------------------------------:|:-------------------------------------:|:-----------------------------------:|
| Exists as a struct in the kernel    | no (members flattened to args)        | no (members flattened to args)        | yes (fixed memory layout)           |
| Can be used as tensor element type  | no                                    | no                                    | yes                                 |
| Members can be tensors (field, ndarray) | yes                               | yes                                   | no                                  |
| `@qd.kernel` instance methods       | no                                    | yes                                   | no                                  |
| `@qd.func` instance methods         | no                                    | yes                                   | yes                                 |
| Member declaration                  | type-annotated class fields           | live attributes (no annotations)      | type-annotated class fields         |
| Kernel-arg annotation               | [`qd.RuntimeTyped`](#runtime-member-types) or `MyStruct`       | `qd.Template`                       | `MyStruct` (the struct type)        |
| Primitive members are               | runtime args, or compile-time constants when annotated [`Final[T]`](#compile-time-constant-fields-typingfinal) | compile-time constants by default ([opt out](#runtime-primitives-template_primitivesfalse)) | fields of the in-kernel struct |

See [Nesting compatibility](#nesting-compatibility) below for a per-container × per-member-type breakdown, including the constraints on the outer kernel-arg annotation and ndarray reassignment.

## How to choose a compound type?

It's of course very subjective, but some guidelines you could consider:

- if you are trying to write a python class that runs on the GPU => use a `@qd.data_oriented`
- if you are trying to write typed dataclasses, for passing data around between the `@data_oriented` classes, and between methods of the same `@data_oriented` class => use `@dataclasses.dataclass`es
- if you are writing a **static configuration object** - a bag of flags and sizes fixed at setup time, used to specialize kernels => use a frozen `@dataclasses.dataclass` with [`Final[T]`](#compile-time-constant-fields-typingfinal) fields
- `@qd.dataclass` is used to create structured element types for field tensors. We also use it to create the Cholesky [tiles](tile.md).

## dataclasses.dataclass

### Runtime member types

Use `qd.RuntimeTyped` on a kernel or `qd.func` parameter to accept a Python dataclass instance without naming its concrete class:

```python
@dataclass
class State:
    positions: object
    increment: object

@qd.kernel
def advance(state: qd.RuntimeTyped):
    state.positions[0] += state.increment
```

Quadrants infers ordinary member types from the arriving values, including nested dataclasses. Member annotations do not constrain array dtypes or dimensionality and do not cast scalar values. Except for `qd.Template`, an arriving dataclass instance takes precedence over its parameter annotation, including a concrete dataclass class or a scalar/array annotation. Quadrants uses the actual instance's class and fields, including subclass fields, without checking compatibility with the annotated class. `qd.RuntimeTyped` makes that intent explicit.

Passing a dataclass to a `qd.Template`-annotated kernel parameter raises an error. Use `qd.RuntimeTyped` or the dataclass type instead; member types are still inferred from the arriving values.

`typing.Final` and `typing.Final[T]` mark compile-time constants; any inner annotation is ignored. The actual value determines the constant type, as described below.

Python `int` and `float` members use `qd.init`'s default integer precision (`default_ip`) and floating-point precision (`default_fp`); NumPy scalars retain their dtype. Arrays retain their runtime dtype and dimensions. External NumPy and PyTorch arrays are interpreted as arrays of scalars, since their values do not distinguish vector/matrix element axes from array axes. Changing a member's runtime type selects a new kernel specialization; changing an ordinary scalar's value supplies a fresh runtime argument.

When migrating existing containers, array annotation options such as `boundary="clamp"` and explicit `needs_grad` overrides no longer apply: inferred arrays do not clamp out-of-bounds indices and use the arriving array's gradient metadata. A primitive member previously annotated `qd.Template` becomes a runtime scalar; use `Final[T]` when it must remain compile-time.

A member may be `None`. You can test whether the member is present with [`qd.static(state.member is not None)`](static.md). Dataclasses may contain unsupported Python values, provided kernel code does not access those members.

Dataclass arguments to `@qd.func` must be passed explicitly. If a parameter has a dataclass instance as its default, omitting that argument raises an error, regardless of its annotation. Passing the dataclass explicitly, by position or keyword, is supported. Ordinary scalar defaults remain supported.

`dataclasses.dataclass` allows you to create structs containing:
- ndarrays
- fields
- primitive types

These structs:
- can be passed into kernels (`@qd.kernel`) and sub-functions (`@qd.func`)
- can be combined with other parameters in the function signature
- do not affect runtime performance compared to passing elements directly as parameters
- can be nested (a dataclass can contain other dataclasses)

Pass Python dataclass instances as kernel arguments, directly or as a nested child of another dataclass or a data_oriented object. Capturing dataclass instances or classes is not supported.

The members are read-only. However, ndarrays and fields are stored as references (pointers), so the contents of the ndarrays and fields can be freely mutated by the kernels and `@qd.func`s.

### Example

```python
import quadrants as qd
from dataclasses import dataclass

qd.init(arch=qd.gpu)

@dataclass
class MyStruct:
    a: qd.types.NDArray[qd.i32, 1]
    b: qd.types.NDArray[qd.i32, 1]

a = qd.ndarray(qd.i32, shape=(55,))
b = qd.ndarray(qd.i32, shape=(57,))

@qd.kernel
def k1(my_struct: MyStruct) -> None:
    my_struct.a[35] += 3
    my_struct.b[37] += 5

my_struct = MyStruct(a=a, b=b)
k1(my_struct)
print("my_struct.a[35]", my_struct.a[35])
print("my_struct.b[37]", my_struct.b[37])
```

Output:
```text
my_struct.a[35] 3
my_struct.b[37] 5
```

### Nesting

Python dataclasses can contain other Python dataclasses. Individual Quadrants Struct values created with `@qd.dataclass`, `qd.types.struct`, or `qd.Struct` (which constructs a struct value directly from named members) are unsupported as members; accessing such a member in a kernel raises an error. Unused unsupported members are allowed.

For example, nested Python dataclasses are supported:

```python
@dataclass
class Inner:
    x: qd.types.NDArray[qd.f32, 1]

@dataclass
class Outer:
    inner: Inner
    y: qd.types.NDArray[qd.f32, 1]

@qd.kernel
def k2(s: Outer) -> None:
    s.inner.x[0] = 1.0
    s.y[0] = 2.0
```

### Passing nested sub-structs to a `qd.func`

You can pass either a whole nested-dataclass argument or one of its sub-struct members to a `qd.func`. The callee declares the sub-struct's type as the parameter annotation; the caller writes the attribute access at the call site:

```python
@dataclass
class Inner:
    x: qd.types.NDArray[qd.f32, 1]

@dataclass
class Outer:
    inner: Inner
    y: qd.types.NDArray[qd.f32, 1]

@qd.func
def touch_inner(inner: Inner) -> None:
    inner.x[0] += 1.0

@qd.func
def touch_outer(s: Outer) -> None:
    s.y[0] += 10.0
    touch_inner(s.inner)        # call site inside a qd.func body

@qd.kernel
def k(s: Outer) -> None:
    touch_outer(s)              # whole-struct call
    touch_inner(s.inner)        # sub-struct call
```

Sub-struct passing supports:

- arbitrary nesting depth (`f(s.a.b.c)` where each level is a dataclass)
- positional and keyword call sites (`f(s.inner)` and `f(inner=s.inner)`)
- call sites both directly inside `@qd.kernel` bodies and inside other `@qd.func` bodies
- pruning of the sub-struct's leaf members that the callee never reads

Note: assigning a sub-struct to a local variable and then passing it (`t = s.inner; touch_inner(t)`) is **not** supported. Pass the attribute access directly at the call site.

### Frozen vs non-frozen

A `dataclasses.dataclass` may be either non-frozen (the default) or frozen (`@dataclass(frozen=True)`). Both work as kernel arguments. Quadrants can cache inferred types and launch arguments for frozen containers when their members retain the same types and references. A frozen outer container does not freeze its children: if a nested dataclass is not frozen, Quadrants re-reads its members on each launch. It is strongly recommended to make all dataclasses frozen for best performance.

**Container terminology.** A structured object groups named members that can have different types, such as a Python dataclass, a data-oriented object, or a Quadrants struct. A container means either a structured object or a Python collection, such as a tuple, list, dictionary, or set. A container reference is a reference to one of these objects. Freezing a container reference prevents replacing or deleting it; it does not freeze the contents of the referenced object.

**Important.** After first kernel use, references to nested dataclass and data-oriented objects are frozen. For example, if `state.grid` holds a dataclass, ordinary assignment of `state.grid = another_grid` raises an error. You can pass a different `state` instance on the next call, or update an ordinary runtime scalar such as `state.grid.n` on a mutable dataclass. These reference guards cover Python dataclass and data-oriented instances, not Quadrants structs.

When these objects are used as dataclass members, Quadrants assumes:

- **Built-in [`qd.Tensor`](tensor.md) wrappers:** the backing object and its type remain fixed; element values may change. Custom Tensor subclasses are unsupported as Python dataclass members and raise an error if accessed by a kernel.
- **[`qd.Matrix` and `qd.Vector`](matrix_vector_per_thread.md):** shape and dtype remain fixed; element values may change.
- **`unsafe_hash=True`:** the caller preserves frozen-style bindings: do not reassign fields after first use in a kernel.

### Container alias cache

To speed up repeated kernel calls, Quadrants caches which arguments share the same dataclass or data-oriented object, including objects nested inside those arguments. If you repeatedly create new containers to pass to kernels and keep many different argument combinations alive, the cache can fill up. Quadrants then reports a warning at reset or process exit. Your kernels still run correctly, but recomputing entries can slow down later calls. Where practical, create these containers during setup and reuse them across calls. You can raise the default limit of 1,024 entries with `qd.init(container_alias_cache_size=4096)`.

### Subclasses

You are able to pass any subclass of the annotated dataclass type. This is especially useful for cases where only a subset of your class is valid in quadrants, as below:

```python
@dataclass(frozen=True)  # the base need not be frozen for subclassing to work
class Position:
    x: qd.types.NDArray[qd.math.vec3, 1]  # qd.math.vec3 is a three-component floating-point vector type.

# A dataclass subclass of a frozen base must itself be frozen (Python forbids inheriting a non-frozen dataclass from a
# frozen one). A plain, non-dataclass subclass also works and needs no decorator.
@dataclass(frozen=True)
class Particle(Position):
    name: list[str]

@qd.kernel
def update_positions(pos: Position) -> None:
    for i in range(pos.x.shape[0]):
        update_position(pos.x, i)
```

Do not bypass a frozen dataclass's assignment restrictions with `object.__setattr__` after its first launch: cached type descriptions and launch arguments assume those member bindings remain fixed. Mutable nested dataclasses and `Final`-bearing containers are re-read on each launch.

### Compile-time constant fields: `typing.Final`

Within one process, enum members used in `Final` fields, and their enum class definitions, must remain unchanged after their first use in a kernel. Modifying them afterward results in undefined behavior. Enum definitions may change between process launches; the disk cache accounts for those changes.

Final field values must be exact Python `bool`, `int`, `float`, or `str` objects, or supported enum members. NumPy scalars and custom non-enum scalar subclasses are rejected, including as enum underlying values. Convert NumPy scalars to the corresponding built-in Python type explicitly.


By default a primitive dataclass field becomes a **runtime** kernel argument: you can change its value between launches without recompiling, and the kernel reads the fresh value each launch. That also means the value is not known at compile time, so it cannot be used inside [`qd.static(...)`](static.md), as a static loop bound, or to eliminate a branch at compile time.

Annotate the field with `typing.Final` or `typing.Final[T]` to make it a **compile-time constant** instead. Quadrants ignores `T` when present and uses the arriving value and its actual Python type. The value is baked into the compiled kernel:

```python
import dataclasses
from typing import Final

@dataclasses.dataclass(frozen=True)
class SimConfig:
    enable_gravity: Final        # compile-time constant
    n_substeps: Final[int]        # also a compile-time constant; int is ignored by Quadrants
    gain: int                     # ordinary runtime kernel argument

@qd.kernel
def integrate(config: SimConfig, positions: qd.types.NDArray[qd.i32, 1]):
    # Legal because n_substeps is Final: qd.static requires a compile-time constant.
    steps = qd.static(config.n_substeps)
    for i in positions:
        # This branch is resolved at compile time; the untaken side is not compiled at all.
        if qd.static(config.enable_gravity):
            positions[i] -= 1
        positions[i] += config.gain * steps   # gain read at runtime

integrate(SimConfig(enable_gravity=True, n_substeps=4, gain=3), positions)
```

This is the recommended pattern for **static configuration objects** - bags of flags and sizes that are fixed once at setup time and used to specialize kernels. It replaces the older approach of declaring such a config as `@qd.data_oriented` and passing it via `qd.Template` purely to obtain compile-time member reads.

Semantics of a `Final` or `Final[T]` field:

- **Baked into the kernel.** `config.field` inside a kernel body (or inside a `@qd.func` called from one) resolves at compile time to the field's actual Python value.
- **The actual type and value select the compiled kernel.** For example, `True`, `1`, and `1.0` select distinct versions, even though Python compares them as equal. Repeating the same type and value reuses its compiled version.
- **Not a runtime kernel argument.** A `Final` field occupies no runtime kernel argument slot. Quadrants still validates it and selects a compiled version before launch.
- **Mixing is fine.** Final and ordinary fields coexist in the same dataclass, at any nesting depth.

Restrictions:

- **Every class on the path to the field must be frozen** (`frozen=True`, or `unsafe_hash=True` with the caller responsible for never reassigning fields). Replacing a containing dataclass could change a baked constant, so mutable ancestors are also rejected.
- **The arriving value must be a supported constant**: an exact built-in `bool`, `int`, `float`, `str`, or a supported member of an `enum.Enum` subclass. Custom non-enum scalar subclasses and NumPy scalars are rejected. Convert NumPy scalars to the corresponding built-in Python type explicitly. The optional inner annotation is ignored. Arrays, `qd.dataclass` structs, [`qd.Tensor`](tensor.md), nested dataclasses and arbitrary objects are rejected. To make a nested dataclass's leaves compile-time, mark those leaf fields `Final` rather than the nested field itself.
- **An `enum` baked this way must be *plain*: state-free, behavior-free and scalar-valued.** Quadrants keys a baked member on its class plus its name/value, so it rejects (at first launch) any enum that carries something a kernel could additionally observe but the key cannot capture: per-member state (attributes set in `__init__`, or a populated `__slots__` slot - e.g. `config.mode.unit`), user-defined methods, properties, class variables or overridden operators on the class (e.g. `config.mode.label`, a custom `==`), or a member `value` that is not itself a bakeable scalar. Plain `Enum` / `IntEnum` / `IntFlag` members (including composites) are fine. A locally defined or otherwise dynamically recreated enum class is still accepted, but disables [fastcache](fastcache.md), which loads compiled kernels from disk without re-analyzing their Python source, for that call. Calls within the same process can still reuse compiled kernels held in memory. Define enums at module scope to be compatible with fastcache.
- **An arriving floating-point Final value requires the [`raise_on_templated_floats`](init_options.md#raise_on_templated_floats) `qd.init` option to be off** (its default). That option makes Quadrants reject `float` values that drive kernel specialization, so an arriving float is rejected when the option is enabled, including under bare `Final` or `Final[int]`.
- **String and postponed annotations are supported.** Quadrants recognizes `Final`, `typing.Final`, `typing_extensions.Final`, and aliases available in the defining module or class. Only the outer marker is resolved: `"Final[UnknownType]"` works without defining `UnknownType`, and expressions inside the brackets are not evaluated. Function-local aliases must remain available in the module or class namespace, or use a canonical spelling. Unrelated string annotations stay ordinary runtime fields.

If you want the opposite trade-off for a `@qd.data_oriented` class (primitive members that are *runtime* rather than baked), see [Runtime primitives: `template_primitives=False`](#runtime-primitives-template_primitivesfalse).

### Under the hood

A `dataclasses.dataclass` is a Python-only container. The compiler reads it at compile time and flattens its members into individual kernel parameters — the container itself has no memory layout and doesn't exist on the kernel side. Inside a kernel, tensor members are read-write through indexing (`s.x[i] = ...`), but the member *binding* itself (`s.x = other_tensor`) cannot be reassigned from inside a kernel.

**Reserved field names (`_qd_` prefix).** Field names beginning with `_qd_` are reserved for Quadrants' internal state; defining a dataclass field with such a name is unsupported and gives undefined behavior.

## qd.data_oriented

`@qd.data_oriented` is designed for classes that define `@qd.kernel` methods as class members. It wraps these methods to correctly bind `self` during kernel compilation.

```python
@qd.data_oriented
class Simulation:
    def __init__(self, n):
        self.x = qd.field(qd.f32, shape=n)

    @qd.kernel
    def step(self):
        for i in self.x:
            self.x[i] += 1.0

sim = Simulation(100)
sim.step()
```

`@qd.data_oriented` objects can also be passed as `qd.Template` parameters to kernels defined outside the class, and they support nesting (one `@qd.data_oriented` struct containing another).

### stable_members

**Recommended for any `@qd.data_oriented` class whose ndarray members are allocated once (typically in `__init__`) and not subsequently rebound - the common case.** Decorate with `stable_members=True`:

```python
@qd.data_oriented(stable_members=True)
class Simulation:
    def __init__(self, n):
        self.x = qd.ndarray(qd.f32, shape=(n,))
        self.v = qd.ndarray(qd.f32, shape=(n,))
        # ... more ndarray / field / primitive members
```

This skips a per-call walk that Quadrants otherwise runs to detect ndarray member rebinding between kernel launches. The walk is O(number of ndarray members) per kernel call, so the savings scale with the container's size.

Microbenchmark on an RTX PRO 6000 Blackwell with a container holding 30 `qd.ndarray` members across two nesting levels, calling a trivial kernel that takes the container as a `qd.template()` arg:

| | Per-launch Python overhead |
|---|---|
| `stable_members=False` (default) | 18.5 us/call |
| `stable_members=True` | 13.5 us/call |
| | **-5 us/call (-28%)** |

**Trade-off:** with `stable_members=True`, reassigning an ndarray member on an instance is undefined behavior - the previously compiled kernel will be reused even if the new ndarray has a different `dtype`, `ndim`, or layout, silently bit-reinterpreting the new array's storage. Set it only on classes whose ndarray members are allocated once (typically in `__init__`) and never rebound. See [Reassigning ndarray members](#reassigning-ndarray-members) below for the supported alternative.

`stable_members` concerns only ndarray members and is independent of [`template_primitives`](#runtime-primitives-template_primitivesfalse), which concerns primitive members; the two can be combined, e.g. `@qd.data_oriented(stable_members=True, template_primitives=False)`.

Setting the class attribute `_qd_stable_members = True` has the same effect as the decorator argument, for the case where you need to opt a class in without controlling its decoration. It is read from the class itself, not from its bases, so each subclass that wants the hint has to set it (or be decorated) too.

### Primitive members

Primitive members on `self` (e.g. `int`, `float`, `bool`, `enum.Enum`) are supported, but they are treated as **template values**: each distinct primitive value across instances triggers a new kernel compilation, with the value baked into the compiled kernel.

```python
@qd.data_oriented
class Simulation:
    def __init__(self, n):
        self.n = n
        self.x = qd.ndarray(qd.f32, shape=(n,))

    @qd.kernel
    def step(self):
        for i in range(self.n):
            self.x[i] += 1.0

Simulation(100).step()   # compiles kernel #1 with n=100 baked in
Simulation(200).step()   # compiles kernel #2 with n=200 baked in
```

#### Dataclasses stored on data-oriented objects

Scalar fields of a Python dataclass stored on a data-oriented object are runtime kernel parameters, just as when passing the dataclass directly. Their arriving values determine the parameter types. Updating an ordinary scalar value between launches takes effect without recompilation. This applies regardless of `template_primitives` on the data-oriented object. Use `Final` for dataclass fields needed in `qd.static(...)`.

```python
@dataclasses.dataclass
class State:
    count: int

@qd.data_oriented
class DataOriented:
    def __init__(self):
        self.state = State(3)
        self.alias = self.state

@qd.kernel
def read(data_oriented_obj: qd.Template) -> qd.i32:
    return data_oriented_obj.alias.count

data_oriented_obj = DataOriented()
print(read(data_oriented_obj))  # 3
data_oriented_obj.state.count = 7
print(read(data_oriented_obj))  # 7, using the same compiled kernel
```

Stored aliases are supported. The first kernel use freezes the tracked container references. Replacing or deleting these references, or adding a container attribute, raises on ordinary assignment to a tracked object. Runtime scalar values may change. Mutable owners with stored container references must support weak references. For a data-oriented owner, references to Python collections are also frozen. This collection-reference rule does not apply to dataclass owners. Lists, dictionaries, and sets under data-oriented attributes are unsupported.

Calls evaluated while compiling a kernel or its `@qd.func` helpers must not return Python dataclass or data-oriented instances. Create these objects outside kernels and pass them as arguments or through stored attributes.

#### Runtime primitives: `template_primitives=False`

Access dataclasses inside data-oriented arguments through stored attributes, such as `data_oriented_obj.state`, rather than through properties, method calls, or indexing.

`template_primitives` controls scalar attributes of data-oriented objects. Dataclass fields follow the same rules as dataclasses passed directly to a kernel.

If you want to change a primitive member's value **from Python between launches without triggering a recompile**, decorate the data_oriented class with `@qd.data_oriented(template_primitives=False)`. The member stays read-only inside the kernel.

```python
@qd.data_oriented(template_primitives=False)
class Simulation:
    def __init__(self):
        self.n = 100
        self.x = qd.ndarray(qd.f32, shape=(256,))

    @qd.kernel
    def step(self):
        for i in range(self.n):
            self.x[i] += 1.0

sim = Simulation()
sim.step()        # compiles once; n is a runtime kernel argument
sim.n = 200       # no recompilation
sim.step()        # the new value of n takes effect immediately
```

Notes and restrictions:

- **dtype** follows the runtime defaults - an `int` / `bool` member becomes the default integer type (`qd.i32`, unless you override the runtime default integer type in `qd.init()`) and a `float` member becomes the default float type (`qd.f32`, unless you override the runtime default float type in `qd.init()`). A member whose value falls outside the default integer range will overflow where a baked literal would not; if you need exact wide-integer constants, keep the default (baked) behaviour.
- **dtype is fixed at first compile**: the kernel-argument dtype is chosen from the member's Python type the first time the kernel compiles, and is *not* re-specialised if you later reassign the member to a different type. The live value is coerced to that dtype on every launch, so binding a `float` to a member that was first seen as an `int` truncates it (exactly as passing a `float` to an `int`-typed kernel argument would). Keep the member's type stable across launches; if the type itself must vary, use the default (baked) behaviour, which re-specialises the kernel per type.
- **Pruning**: only the primitives the kernel actually reads are turned into kernel arguments, so a class with many primitive members does not blow up the kernel argument count.
- **`qd.static` is an error**: a runtime primitive cannot be used inside [`qd.static(...)`](static.md), because that context requires a compile-time constant. Doing so raises `QuadrantsSyntaxError`. Use the default `template_primitives=True` for values that must be baked (e.g. unrolled loop bounds).
- **No re-specialisation on value change**: because the value is a runtime argument, mutating it never triggers a recompile. Distinct instances of the class still compile separately (the kernel is keyed per instance), exactly as with the default.
- This is **opt-in**: the default `@qd.data_oriented` continues to bake primitive members as shown above.

### Tensor members

`@qd.data_oriented` classes may hold tensor members of any backend: `qd.field`, `qd.ndarray`, or [qd.Tensor](tensor.md).

```python
@qd.data_oriented
class State:
    def __init__(self, n):
        self.n = n
        self.a = qd.field(qd.f32, shape=n)
        self.b = qd.ndarray(qd.f32, shape=(n,))
        self.c = qd.tensor(qd.f32, shape=(n,))

    @qd.kernel
    def step(self):
        for i in range(self.n):
            self.a[i] += 1.0
            self.b[i] += 1.0
            self.c[i] += 1.0

state = State(100)
state.step()
```

### Fastcache

`@qd.kernel(fastcache=True)` is supported on methods of `@qd.data_oriented` classes, but is disabled for fields; see [Appendix — compound-type cache keying](fastcache.md#compound-type-cache-keying) for more information.

### Under the hood

Like `dataclasses.dataclass`, a `@qd.data_oriented` object is Python-only - the compiler flattens it into individual kernel parameters and the object itself has no kernel-side representation. Unlike `dataclasses.dataclass` it needs no member annotations: the compiler reads the live instance's attributes directly. Primitive members are baked into the kernel as constants by default, so each distinct primitive value compiles a new specialized kernel - unless the class is decorated `@qd.data_oriented(template_primitives=False)`, in which case the accessed primitives become runtime kernel arguments (see [Runtime primitives](#runtime-primitives-template_primitivesfalse) above).

## qd.dataclass / qd.types.struct

Unlike `@qd.data_oriented` and `@dataclasses.dataclass`, `@qd.dataclass` creates a struct type that is available *inside* the kernels themselves. The other two compound types only exist on the Python side, before compilation, and don't appear in compiled kernel code at all.

`@qd.dataclass` members can only be:

- primitives (`qd.f32`, `qd.i32`, `qd.bool`, etc.)
- fixed-size vectors (`qd.types.vector(N, dtype)`)
- fixed-size matrices (`qd.types.matrix(M, N, dtype)`)

A `qd.dataclass` is analogous to a C struct. All members, including the fixed-size vectors and fixed-size matrices, are laid out within the struct itself. They are not pointers to tensors allocated elsewhere. Changing the size of a vector or matrix changes thus the size of the qd.dataclass.

A consequence of a qd.dataclass containing all members within itself, rather than being pointers, is that a qd.dataclass cannot contain `qd.field` or `qd.ndarray` members.

A `@qd.dataclass` can be turned into a tensor of structs (e.g. `MyStruct.field(shape=(N,))`) with two possible memory layouts:

- **Struct-of-arrays (SoA)** (`qd.Layout.SOA`): extrudes each member of the struct into its own tensor of length `N`.
- **Array-of-structs (AoS)** (`qd.Layout.AOS`): the storage is an array of `N` struct cells laid out contiguously in memory. AoS is only available with `qd.field` backing.

Note that although a `@qd.dataclass`'s members can't themselves be tensors, allocating one in SoA layout (`MyStruct.field(shape=(N,), layout=qd.Layout.SOA)`) extrudes each member into its own length-`N` tensor — so the resulting *collection* effectively behaves like a struct of parallel tensors, even though the `@qd.dataclass` type itself doesn't have tensor-typed members.

```python
@qd.dataclass
class Particle:
    pos: qd.types.vector(3, qd.f32)
    vel: qd.types.vector(3, qd.f32)
    mass: qd.f32

# AOS layout: each element of `particles` is a (pos, vel, mass) cell contiguous in memory.
# Only possible because Particle is a `@qd.dataclass`. `@qd.data_oriented` and
# `dataclasses.dataclass` containers can't be the element type of a tensor.
particles = Particle.field(shape=(N,), layout=qd.Layout.AOS)
```

Methods can be added to a `@qd.dataclass` and may be decorated with `@qd.func` so they can be called from kernels via `instance.method(...)` syntax (the call is inlined at compile time, like any other `@qd.func`).

```python
@qd.dataclass
class Particle:
    pos: qd.types.vector(3, qd.f32)
    vel: qd.types.vector(3, qd.f32)
    mass: qd.f32

    @qd.func
    def kinetic_energy(self):
        return 0.5 * self.mass * self.vel.dot(self.vel)

particles = Particle.field(shape=(N,))

@qd.kernel
def total_ke() -> qd.f32:
    total = 0.0
    for i in range(N):
        qd.atomic_add(total, particles[i].kinetic_energy())
    return total
```

`qd.types.struct(name1=type1, ...)` is the function-form equivalent of `@qd.dataclass`: it builds a `@qd.dataclass` without a class body.

```python
vec3 = qd.types.vector(3, qd.f32)
Particle = qd.types.struct(pos=vec3, vel=vec3, mass=qd.f32)
particles = Particle.field(shape=(N,))
```

### Under the hood

Unlike the other two compound types, `@qd.dataclass` is a real kernel-side type with a fixed memory layout. Each instance is laid out contiguously in memory, members are stored by value, and a tensor of the struct can be allocated (`Particle.field(...)`). Storing by value is also why ndarrays can't be members — ndarrays are heap-allocated buffers with dynamic shape and don't fit into a fixed-size cell.

## Nesting compatibility

This table summarizes which member types are allowed inside which container type. "yes" means the member is handled correctly when the container is passed to a kernel; "no" means the member is ignored or the combination raises an error.

| Container ↓ &nbsp;&nbsp;&nbsp; / &nbsp;&nbsp;&nbsp; Member → | `qd.ndarray` | `qd.field` | primitive | `dataclasses.dataclass` | `@qd.data_oriented` | `@qd.dataclass` |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| `dataclasses.dataclass`         | yes | yes | yes | yes | no | yes |
| `@qd.data_oriented`             | yes | yes | yes | yes | yes      | yes |
| `@qd.dataclass`                 | no  | yes | yes | no  | no       | yes |

### Outer kernel-arg annotation

Choose the kernel parameter annotation as follows:

| Kernel parameter compound type | Annotation |
|--------------------------------|------------------------------|
| `@dataclasses.dataclass`       | Use the annotation appropriate for static checking, such as `State`. Quadrants ignores the parameter annotation when the arriving object is a dataclass. |
| `@qd.data_oriented`            | `qd.Template` |

### Reassigning ndarray members

For `@qd.data_oriented` containers passed via `qd.Template`, reassigning an ndarray member between kernel launches is supported, including changes to `dtype`, `ndim`, or layout. A new specialized kernel is compiled and cached for the new shape; subsequent launches with the original shape continue to use the original cached kernel. (For `@dataclasses.dataclass` containers — passed via the dataclass-type annotation — the member binding follows the standard dataclass mutability rules: frozen dataclasses can't rebind, non-frozen ones can, and a rebind triggers a fresh kernel arg setup on the next launch.)

This support is only available on `@qd.data_oriented` classes *without* the [`stable_members=True`](#stable_members) opt-in. Setting `stable_members=True` is a promise that ndarray members on instances of the class are never reassigned; if you break that promise the previously compiled kernel is silently reused against the new ndarray.

### Restrictions

- **A class cannot be both a Python dataclass and data-oriented**, including through inheritance.

- **`@qd.dataclass` cannot contain `qd.ndarray` or `qd.field` members.** See the [`@qd.dataclass`](#qddataclass-qdtypesstruct) section above for the full list of allowed member types. (The function-form factory `qd.types.struct(...)` has the same restrictions.)
- **Kernel code cannot access a `@qd.data_oriented` object stored inside a Python dataclass.** Store the dataclass on the data-oriented object instead.
- **Declare all ndarray members on a `@qd.data_oriented` class in `__init__`.**
    - **Deleting an ndarray attribute** that was present on an `@qd.data_oriented` instance's first launch raises `AttributeError` on the next launch on that instance.
    - **Adding a new ndarray attribute after first launch** on a given `@qd.data_oriented` instance will cause incorrect undefined behavior.
