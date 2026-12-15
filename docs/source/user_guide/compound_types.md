# Compound types

## Overview

It can be useful to combine multiple ndarrays or fields together into a single struct-like object that can be passed into kernels, and into @qd.func's.

The following compound types are available:

- [`qd.Tuple`](#qdtuple) - a fixed sequence of functions, dataclasses, scalars, or Quadrants arrays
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
| Kernel-arg annotation               | optional; inferred from arriving values       | `qd.Template`                       | `MyStruct` (the struct type)        |
| Primitive members are               | runtime args, or compile-time constants when annotated [`Final[T]`](#compile-time-constant-fields-typingfinal) | compile-time constants | fields of the in-kernel struct |

See [Nesting compatibility](#nesting-compatibility) below for a per-container × per-member-type breakdown, including the constraints on the outer kernel-arg annotation and ndarray reassignment.

## How to choose a compound type?

It's of course very subjective, but some guidelines you could consider:

- if you are trying to write a python class that runs on the GPU => use a `@qd.data_oriented`
- if you are trying to write typed dataclasses, for passing data around between the `@data_oriented` classes, and between methods of the same `@data_oriented` class => use `@dataclasses.dataclass`es
- if you are writing a **static configuration object** - a bag of flags and sizes fixed at setup time, used to specialize kernels => use a frozen `@dataclasses.dataclass` with [`Final[T]`](#compile-time-constant-fields-typingfinal) fields
- `@qd.dataclass` is used to create structured element types for field tensors. We also use it to create the Cholesky [tiles](tile.md).

## dataclasses.dataclass

### Runtime member types

Kernel and `qd.func` parameters accept Python dataclass instances without annotations:

```python
@dataclass(frozen=True)
class State:
    positions: object
    increment: object

@qd.kernel
def advance(state):
    state.positions[0] += state.increment
```

Quadrants infers ordinary member types from the arriving values, including nested dataclasses. Member annotations do not constrain array dtypes or dimensionality and do not cast scalar values. Except for `qd.Template`, an arriving dataclass instance takes precedence over its parameter annotation, including a concrete dataclass class or a scalar/array annotation. Quadrants uses the actual instance's class and fields, including subclass fields, without checking compatibility with the annotated class. Annotations may be omitted or chosen for Python type checking; they do not select the runtime member types.

Passing a dataclass to a `qd.Template`-annotated kernel parameter raises an error. Omit the annotation or use a non-template annotation instead; member types are still inferred from the arriving values.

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

@dataclass(frozen=True)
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
@dataclass(frozen=True)
class Inner:
    x: qd.types.NDArray[qd.f32, 1]

@dataclass(frozen=True)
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
@dataclass(frozen=True)
class Inner:
    x: qd.types.NDArray[qd.f32, 1]

@dataclass(frozen=True)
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

### Frozen dataclasses required

Python dataclasses used by kernels must declare `frozen=True` or `unsafe_hash=True`. This applies to direct kernel arguments and nested dataclasses, including those stored on data-oriented objects. `unsafe_hash=True` is treated as a promise to preserve frozen-style bindings: do not reassign members after first use. Use `frozen=True` to have Python enforce that restriction. Non-frozen dataclasses without `unsafe_hash=True` raise an error before compilation or disk-cache loading.

**Important.** Once a dataclass or `@qd.data_oriented` object has been used in a kernel call, keep its references to nested dataclass and data-oriented objects fixed. For example, if `state.grid` holds a dataclass, assigning `state.grid = another_grid` between launches is unsupported and can give incorrect results. To supply different scalar values, pass a new frozen dataclass instance on the next call. Array elements may still change in place.

When these objects are used as dataclass members, Quadrants assumes:

- **Built-in [`qd.Tensor`](tensor.md) wrappers:** the backing object and its type remain fixed; element values may change. Custom Tensor subclasses are unsupported as Python dataclass members and raise an error if accessed by a kernel.
- **[`qd.Matrix` and `qd.Vector`](matrix_vector_per_thread.md):** shape and dtype remain fixed; element values may change.
- **`unsafe_hash=True`:** the caller preserves frozen-style bindings: do not reassign fields after first use in a kernel.

### Container alias cache

To speed up repeated kernel calls, Quadrants caches which arguments share the same dataclass or data-oriented object, including objects nested inside those arguments. If you repeatedly create new containers to pass to kernels and keep many different argument combinations alive, the cache can fill up. Quadrants then reports a warning at reset or process exit. Your kernels still run correctly, but recomputing entries can slow down later calls. Where practical, create these containers during setup and reuse them across calls. You can raise the default limit of 1,024 entries with `qd.init(container_alias_cache_size=4096)`.

### Subclasses

You are able to pass any subclass of the annotated dataclass type. This is especially useful for cases where only a subset of your class is valid in quadrants, as below:

```python
@dataclass(frozen=True)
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

Do not bypass a frozen dataclass's assignment restrictions with `object.__setattr__` after its first launch: cached type descriptions and launch arguments assume those member bindings remain fixed. This also applies to containers with `Final` fields; their schemas and specialization results can be reused between launches.

### Compile-time constant fields: `typing.Final`

Within one process, enum members used in `Final` fields, and their enum class definitions, must remain unchanged after their first use in a kernel. Modifying them afterward results in undefined behavior. Enum definitions may change between process launches; the disk cache accounts for those changes.

Final field values must be exact Python `bool`, `int`, `float`, or `str` objects, or supported enum members. NumPy scalars and custom non-enum scalar subclasses are rejected, including as enum underlying values. Convert NumPy scalars to the corresponding built-in Python type explicitly.

Floating-point template arguments and `Final` fields are supported. Each distinct value can select a separate compiled kernel. Use an ordinary runtime argument or dataclass member for frequently changing values.


By default a primitive dataclass field becomes a **runtime** kernel argument: a different frozen instance can supply a different value without recompiling when its runtime types match. That also means the value is not known at compile time, so it cannot be used inside [`qd.static(...)`](static.md), as a static loop bound, or to eliminate a branch at compile time.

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
- **String and postponed annotations are supported.** Quadrants recognizes `Final`, `typing.Final`, `typing_extensions.Final`, and aliases available in the defining module or class. Only the outer marker is resolved: `"Final[UnknownType]"` works without defining `UnknownType`, and expressions inside the brackets are not evaluated. Function-local aliases must remain available in the module or class namespace, or use a canonical spelling. Unrelated string annotations stay ordinary runtime fields.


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

Scalar fields of a Python dataclass stored on a data-oriented object are runtime kernel parameters, just as when passing the dataclass directly. Their arriving values determine the parameter types. To supply different scalar values, create a new frozen dataclass and a new containing data-oriented object. Use `Final` for dataclass fields needed in `qd.static(...)`.

```python
@dataclasses.dataclass(frozen=True)
class State:
    count: int

@qd.data_oriented
class DataOriented:
    def __init__(self, count):
        self.state = State(count)
        self.alias = self.state

@qd.kernel
def read(data_oriented_obj: qd.Template) -> qd.i32:
    return data_oriented_obj.alias.count

print(read(DataOriented(3)))  # 3
print(read(DataOriented(7)))  # 7; a new data-oriented instance may compile separately
```

Stored aliases are supported. Keep references to their containing objects fixed after the first kernel call; replacing containers or changing their layout after that point is unsupported. Array elements may change in place. This does not add discovery through tuples or lists: an indexed alias must refer to a dataclass already reachable through stored attributes.

Calls evaluated while compiling a kernel or its `@qd.func` helpers must not return Python dataclass or data-oriented instances. Create these objects outside kernels and pass them as arguments or through stored attributes.

#### Scalar attributes

Scalar attributes on a data-oriented object are compile-time constants. Quadrants rejects reassignment or deletion after a kernel first reads the attribute. For numeric values that must change between calls, use an array member or pass them as separate scalar kernel arguments.

Dataclass fields follow the same rules as dataclasses passed directly to a kernel. Access dataclasses inside data-oriented arguments through stored attributes, such as `data_oriented_obj.state`, rather than through properties, method calls, or indexing.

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

Like `dataclasses.dataclass`, a `@qd.data_oriented` object is Python-only - the compiler flattens it into individual kernel parameters and the object itself has no kernel-side representation. Unlike `dataclasses.dataclass` it needs no member annotations: the compiler reads the live instance's attributes directly. Primitive members are compiled into the kernel as constants. Repeated calls with the same data-oriented instance reuse those constants; keep its scalar attributes fixed after the first call.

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

## qd.Tuple

Use `qd.Tuple(a, b, ...)` to pass a fixed sequence of functions, dataclasses, scalars, or Quadrants arrays into a kernel. Each positional argument is one element. The arriving values determine their types; kernel and inline `qd.func` parameters may omit their annotations.

```python
from dataclasses import dataclass
import quadrants as qd

@dataclass(frozen=True)
class State:
    values: object
    scale: float

@qd.func
def evaluate(state):
    return state.values[0] * state.scale

@qd.kernel
def sum_groups(groups) -> qd.f32:
    result = 0.0
    for group in groups:
        function, state = group
        result += function(state)
    return result

values = qd.ndarray(qd.f32, shape=1)
values[0] = 2.0
groups = qd.Tuple(qd.Tuple(evaluate, State(values, 3.0)))
assert sum_groups(groups) == 6.0
```

Tuple loops are unrolled during compilation. Indexing must select an element at compile time. Python indexing, slicing, length, iteration, and unpacking are supported; slices return `qd.Tuple`. Empty and nested `qd.Tuple` values are supported. A tuple's elements cannot be replaced, but objects referenced by those elements may remain mutable.

### Migration from Python tuples

Ordinary Python tuples, including tuple subclasses, are rejected as explicit kernel and inline-function inputs. Use `qd.Tuple(*existing_values)` to convert a Python sequence. Nested sequences must also use `qd.Tuple`. `qd.Tuple((a, b))` contains one unsupported Python tuple; use `qd.Tuple(a, b)` instead.

`qd.Tuple` fields inside dataclasses remain unsupported. Data-oriented objects are not supported inside `qd.Tuple`. The `qd.Tuple` class cannot be decorated with `qd.data_oriented`. This includes bound methods whose instance is data-oriented and data-oriented objects reached through nested captures. Pass bare `qd.func` functions and their dataclass arguments as separate tuple elements, as in the example. External NumPy/PyTorch arrays, lists, dictionaries, and opaque objects remain unsupported tuple captures; use Quadrants arrays or tensors.

This restriction does not change Python's internal argument packet: `kernel(a, b)` still supplies two separate arguments. Existing multiple-return syntax and array-shape tuples are unaffected. This feature does not add `qd.Tuple` support to `qd.real_func`, which compiles a function as a separate device function instead of inserting its body into the caller.

### Reuse and caching

Construct `qd.Tuple` once when possible. A stable tuple can reuse its inferred schema and specialization by identity, even after other tuples have been passed to the same kernel. Dataclasses must be frozen or declared with `unsafe_hash=True`, including nested dataclasses. Their inferred schemas are cached. Changing array contents updates the next launch without changing the structural cache key.

A fresh equivalent `qd.Tuple` can reuse compiled code, but must first establish its structure. Weak references let identity-cache entries disappear when the wrapper is collected. The wrapper has identity-based equality and hashing, rather than element-by-element equality. The schema cache does not retain the wrapper or its captured arrays.

Use `@qd.kernel(fastcache=True)` for cross-process disk caching. Disk signatures describe structure, shared captures, function sources, runtime types, and compile-time constants. Captured fields and objects created while compiling a kernel, such as expressions for kernel variables, still disable disk fastcache for that call. The tuple signature currently describes all captured members, including unused ones.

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

A kernel freezes the data-oriented attributes it reads, including references to arrays and nested objects. Reassigning or deleting those attributes raises an error. Unused attributes remain writable, and array or vector elements can still change. For example, after reading `simulation.config.count`, both `simulation.config` and `config.count` are protected.

To supply different members, create a new containing object. Alternatively, call `qd.reset()` to clear Quadrants' runtime state and caches, including the attribute protections. Then call `qd.init()` and recreate Quadrants arrays and fields before launching kernels again. The same protection applies when a kernel is loaded from fastcache. Classes using `__slots__` must support weak references by including `"__weakref__"` in their slots; immutable named tuples do not need this.

Protection covers ordinary instance attribute assignments and deletions. Do not bypass it through `__dict__`, `object.__setattr__`, class attribute changes, or mutable Python collections. For properties and custom attribute getters, keep the Python state used to compute their results fixed after kernel use.

### Restrictions

- **A class cannot be both a Python dataclass and data-oriented**, including through inheritance.

- **`@qd.dataclass` cannot contain `qd.ndarray` or `qd.field` members.** See the [`@qd.dataclass`](#qddataclass-qdtypesstruct) section above for the full list of allowed member types. (The function-form factory `qd.types.struct(...)` has the same restrictions.)
- **Kernel code cannot access a `@qd.data_oriented` object stored inside a Python dataclass.** Store the dataclass on the data-oriented object instead.
- **Declare all ndarray members on a `@qd.data_oriented` class in `__init__`.**
    - **Deleting an ndarray attribute** that was present on an `@qd.data_oriented` instance's first launch raises `AttributeError` on the next launch on that instance.
    - **Adding a new ndarray attribute after first launch** on a given `@qd.data_oriented` instance will cause incorrect undefined behavior.
