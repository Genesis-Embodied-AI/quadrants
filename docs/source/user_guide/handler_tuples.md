# Tuples of handlers

A kernel can accept a Python tuple of handlers whose `__call__` methods are [`@qd.func`](sub_functions.md) functions. Quadrants discovers the functions and their captured data from the arriving objects. Python annotations such as `Protocol`, `Callable`, and `tuple[Handler, ...]` do not select the implementation.

The example uses [`qd.Tensor`](tensor.md), a common wrapper for Quadrants ndarrays and fields.

```python
import dataclasses
import quadrants as qd

@dataclasses.dataclass(frozen=True)
class Data:
    increments: qd.Tensor

@qd.func
def add(i: int, value: float, data: Data) -> float:
    return value + data.increments[i]

@qd.data_oriented
class Bound:
    def __init__(self, func, *data):
        self.func = func
        self.data = data

    @qd.func
    def __call__(self, i: int, value: float) -> float:
        return self.func(i, value, *self.data)

@qd.kernel
def apply(values: qd.Tensor, handlers: tuple):
    for i in range(values.shape[0]):
        value = values[i]
        for handler in handlers:
            value = handler(i, value)
        values[i] = value
```

Pass a tuple such as `(Bound(add, first_data), Bound(add, second_data))` to `apply`. The handler loop is unrolled: the compiler emits each handler body in order, while the outer element loop runs on the selected backend. An empty tuple applies no handlers. Nested tuple loops and tuples of bare `qd.func` functions are also supported. Ordinary range and field loops retain their existing behavior.

The tuple determines its argument handling at runtime, regardless of its kernel parameter annotation, including unrelated types, unions, or unresolved annotation strings. Dataclass and tuple parameters of kernels and inlined `qd.func` functions may omit their annotations entirely. Passing a tuple through `qd.func` also uses the arriving tuple regardless of its parameter annotation; no `qd.Template` annotation is needed. For Python type checking, you can still write annotations such as `tuple` or `tuple[Handler, ...]`. Parameter-annotation validation is deferred until the arriving value is known. Other kernel arguments still require a supported annotation. Inlined `qd.func` functions retain their existing support for unannotated scalar arguments. This does not change the annotation requirements for `qd.real_func`. This does not enable arbitrary Python objects or callbacks on the device: callable objects must expose a `qd.func __call__` method.

## Captured values and changes between launches

Captured data may contain tuples, Python dataclasses, data-oriented objects, Quadrants ndarrays, Fields, and `qd.Tensor` wrappers around those arrays or Fields. Ordinary scalar dataclass members are runtime arguments, using the same [runtime type inference](compound_types.md#runtime-member-types) as direct dataclass arguments. `Final` members remain compile-time constants. Data-oriented configuration members are compile-time constants by default: changing their values can select a different compiled version.

Changing tensor contents or an ordinary scalar dataclass value updates the next launch without requiring another compilation. Rebinding a tensor with the same element type, rank, and layout also reuses compiled code. Changing a selected function, handler order, tuple structure, captured runtime type, or compile-time constant selects a matching specialization. Equivalent fresh handler objects can reuse compiled code; object identity alone is not the specialization key. Sharing captured objects is tracked because it affects which kernel arguments can be shared.

You can reassign `Bound.func` or replace the captured `Bound.data` tuple between launches. Quadrants checks the captured structure on each launch, so this flexibility has Python dispatch cost proportional to the captured structure. Keep handler sequences small when launch overhead matters. Cycles and unsupported capture types produce an error identifying the capture path. Mutation during an active launch is not supported.

## Caching and limitations

Compiled specializations are reused within the current runtime. Handler tuple arguments currently disable [offline caching](fastcache.md): the disk cache does not yet record enough information about the selected functions and where their captured values occur in the tuple. Other kernel arguments retain their existing caching behavior. Captured external NumPy/PyTorch arrays, arbitrary lists/dictionaries, and opaque application objects are not supported by this tuple path; use Quadrants tensors and supported containers.

## Detecting repeated tuple allocation

Set `QD_WARN_RECREATED_TUPLES=1` before defining your kernels to enable an optional warning. It detects consecutive calls that pass different tuples containing the same objects, in the same order, to the same parameter. Reusing the same tuple does not warn. The diagnostic stops tracking after its first warning for a kernel.

```python
handlers = (first_handler, second_handler)
for step in range(100):
    apply(values, handlers)
```

Tracking retains the previous tuple for each tuple parameter until it is replaced, the runtime resets, or a warning is emitted. With diagnostics disabled, calls only check whether tracking is enabled; they do not compare tuple members. This diagnostic does not add a tuple-identity cache or remove the existing capture traversal.
