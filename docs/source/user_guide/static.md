# qd.static

`qd.static()` evaluates expressions at compile time rather than at kernel runtime. It is similar to `constexpr` in C++.

This enables two main capabilities:
- **Compile-time branching**: eliminating branches entirely from the compiled kernel
- **Loop unrolling**: unrolling loops at compile time

Since the expressions are evaluated at compile time, the arguments to `qd.static()` must be known at compile time — they cannot depend on non-templated kernel parameters or other runtime values.

## Compile-time branching

```python
@qd.kernel
def compute(use_fast_path: qd.Template, a: qd.Template) -> None:
    for i in range(10):
        if qd.static(use_fast_path):
            a[i] = i * 2
        else:
            a[i] = i * 3 + 1

compute(True, my_field)
```

Because `use_fast_path` is a templated parameter, it is known at compile time. The compiler will eliminate the `if/else` entirely — the compiled kernel will contain only `a[i] = i * 2`, with no branch at all. Calling `compute(False, my_field)` would trigger a recompilation that keeps only the `else` branch.

Without `qd.static`, the condition would be evaluated at runtime for every thread, which is slower. In addition, the kernel will contain the code for both branches, which will increase register pressure, and likely reduce occupancy.

`is None` and `is not None` are supported inside `qd.static()` for direct kernel arguments, inline `@qd.func` parameters, and dataclass members. Presence is determined from the arriving value, not its annotation. Passing `None` skips compilation of a branch guarded by `if qd.static(value is not None):`. Other identity comparisons remain unsupported.

## Loop unrolling

```python
@qd.kernel
def compute(a: qd.Template) -> None:
    for i in qd.static(range(3)):
        a[i] = i * 10
```

This is compiled as if you had written:

```python
@qd.kernel
def compute(a: qd.Template) -> None:
    a[0] = 0
    a[1] = 10
    a[2] = 20
```

This is useful when the loop count is small and known at compile time, and you want to avoid loop overhead or enable further compiler optimizations.

## Interaction with parallelization

A top-level for loop is normally parallelized across GPU threads. Wrapping it in `qd.static()` changes the behavior: the loop is unrolled at compile time instead of being parallelized.

A `qd.static` `if` wrapping a top-level for loop does **not** prevent the for loop from being parallelized — the `if` is resolved at compile time, leaving the for loop as a top-level construct.

```python
@qd.kernel
def compute(enable_pass: qd.Template, N: int, a: qd.Template) -> None:
    if qd.static(enable_pass):
        for i in range(N):  # still parallelized
            a[i] += 1
```

## Compile-time error

If you pass a runtime value (e.g. as a non-templated kernel parameter) to `qd.static()`, you will get a compilation error:

```python
@qd.kernel
def compute(val: float) -> None:
    if qd.static(val > 0.5):  # ERROR: val is a runtime value
        pass
```

This will raise a `QuadrantsCompilationError` with a message indicating that the argument must be a compile-time constant.

## Absent kernel arguments

Any kernel parameter can receive `None`. It represents an absent value at compile time and consumes no runtime argument slots. Use `qd.static()` to guard operations that require a present value.

Dataclass arguments and `None` do not require a parameter annotation. When present, a dataclass is typed from its member values. Other present arguments still require a supported annotation; for example, use `value: qd.f32` for a parameter that receives a float or `None`. `value: qd.f32 | None` is also valid.

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class State:
    value: float

@qd.kernel
def read(state) -> qd.f32:
    result = 0.0
    if qd.static(state is not None):
        result = state.value
    return result

assert read(None) == 0.0
assert read(State(3.0)) == 3.0
```

Missing or unsupported kernel-parameter annotations are checked when a value needing that annotation arrives. Return annotations are still checked when the kernel is defined. Pass every argument explicitly; kernel parameters do not support defaults.

Optional values can be forwarded through inline `@qd.func` calls. A presence check inside the function is resolved while compiling its caller, so the absent branch can avoid accessing the missing tensor. This also works for unannotated function parameters. Presence checks on direct `@qd.real_func` parameters are not supported.
