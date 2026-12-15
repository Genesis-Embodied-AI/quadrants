# Runtime-typed sequences with qd.Tuple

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

## Migration from Python tuples

Ordinary Python tuples, including tuple subclasses, are rejected as explicit kernel and inline-function inputs. Use `qd.Tuple(*existing_values)` to convert a Python sequence. Nested sequences must also use `qd.Tuple`. `qd.Tuple((a, b))` contains one unsupported Python tuple; use `qd.Tuple(a, b)` instead.

`qd.Tuple` fields inside dataclasses remain unsupported. Data-oriented objects are not supported inside `qd.Tuple`. This includes bound methods whose instance is data-oriented and data-oriented objects reached through nested captures. Pass bare `qd.func` functions and their dataclass arguments as separate tuple elements, as in the example. External NumPy/PyTorch arrays, lists, dictionaries, and opaque objects remain unsupported tuple captures; use Quadrants arrays or tensors.

This restriction does not change Python's internal argument packet: `kernel(a, b)` still supplies two separate arguments. Existing multiple-return syntax and array-shape tuples are unaffected. This feature does not add `qd.Tuple` support to `qd.real_func`, which compiles a function as a separate device function instead of inserting its body into the caller.

## Reuse and caching

Construct `qd.Tuple` once when possible. A stable tuple can reuse its inferred schema and specialization by identity, even after other tuples have been passed to the same kernel. Dataclasses must be frozen or declared with `unsafe_hash=True`, including nested dataclasses. Their inferred schemas are cached. Changing array contents updates the next launch without changing the structural cache key.

A fresh equivalent `qd.Tuple` can reuse compiled code, but must first establish its structure. Weak references let identity-cache entries disappear when the wrapper is collected. The wrapper has identity-based equality and hashing, rather than element-by-element equality. The schema cache does not retain the wrapper or its captured arrays.

Use `@qd.kernel(fastcache=True)` for cross-process disk caching. Disk signatures describe structure, shared captures, function sources, runtime types, and compile-time constants. Captured fields and objects created while compiling a kernel, such as expressions for kernel variables, still disable disk fastcache for that call. The tuple signature currently describes all captured members, including unused ones.
