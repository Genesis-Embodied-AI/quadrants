# pyright: reportAttributeAccessIssue=false

"""
This function '_build_arg_mem_spec_sig' is called so often during physics simulation with Genesis that it becomes a
major bottleneck for simple scenes running faster than 10M FPS. In practice, it adds about 100% overhead when running
20M FPS, and things get worst as FPS increases. At this scale, it is necessary to chase not just us (microseconds) but
also ns (nanoseconds). This requires special optimization technics, to name a few:
* Avoid attribute lookup as much as possible, indirectly for submodules, instance methods and class attributes.
* Do not define local-scope function, because the definition itself is costly, and called methods that are not in
  global scope is slowe
* Avoid function indirection as much as possible, especially for very short method
* Prefer list comprehension over tuple + generator
* Prefer using 'in' operator of set if possible, otherwise tuple, instead of list
* Avoid redundant operations by inlining complementary methods, i.e. 'dataclasses.is_dataclass' in conjunction with
  'dataclasses.fields'.
* Prefer using 'arg_type = type(arg)' plus 'issubclass' over 'isinstance' when doing many checks successively
* Prefer 'is' operator over '==', 'isinstance' and 'issubclass' whenever it is applicable
* Order branches by hit probability
* Guard complex manually debug checks with 'if __debug__ and __builtins__["__debug__"]' to allow disabling them at
  runtime instead of compile time only
* Use 'getattr' on class rather than instances for static properties

A direct consequence of this breaking type checking because pyright is not able to understand that 'arg_type' is
immutably bound to 'type(arg)'. Moreover, some privates fields of standard module 'dataclass' had to be imported as
a consequence of inlining 'is_dataclass' and 'fields'.
"""

import sys
import weakref
from dataclasses import _FIELD, _FIELDS
from enum import Enum
from types import BuiltinFunctionType, FunctionType, MethodType
from typing import Any, Union, cast

import numpy as np

from quadrants import _tensor_wrapper
from quadrants._lib import core as _qd_core
from quadrants._tensor import (
    _TENSOR_T_FIELD_MARKER,
    _TENSOR_T_NDARRAY_MARKER,
)
from quadrants._tensor_wrapper import _TENSOR_WRAPPER_TYPES
from quadrants._tensor_wrapper import Tensor as _TensorClass
from quadrants.lang._final.final_constant_values import (
    cached_get_final_value_mem_spec_sig,
)
from quadrants.lang._final.final_dataclass_fields import (
    final_field_names,
)
from quadrants.lang._ndarray import Ndarray
from quadrants.lang._quadrants_callable import BoundQuadrantsCallable, QuadrantsCallable
from quadrants.lang._runtime_typing.qd_tuple_schemas import QdTupleSchema
from quadrants.lang._runtime_typing.types import (
    DataclassSchema,
    DeferredMemberType,
    FinalValueMemorySpecializationSignatureCache,
    RuntimeDataclassMemorySpecializationSignature,
)
from quadrants.lang.any_array import AnyArray
from quadrants.lang.exception import QuadrantsRuntimeTypeError
from quadrants.lang.expr import Expr
from quadrants.lang.field import Field
from quadrants.lang.matrix import Matrix, MatrixType
from quadrants.lang.snode import SNode
from quadrants.lang.struct import Struct
from quadrants.lang.util import (
    cached_reject_slotted_data_oriented_class,
    is_data_oriented,
    to_quadrants_type,
)
from quadrants.types import (
    ndarray_type,
    primitive_types,
    sparse_matrix_builder,
    template,
)

# Default ndarray annotation for Tensor-resolved-as-ndarray. Defining at module scope avoids re-allocating per call.
# boundary defaults to UNSAFE (the same default a bare `qd.types.ndarray()` would produce).
_TENSOR_T_NDARRAY_ANNOTATION = ndarray_type.NdarrayType()

AnnotationType = Union[
    QdTupleSchema,
    template,
    ndarray_type.NdarrayType,
    sparse_matrix_builder,
    Any,
]


_ExprCxx = _qd_core.ExprCxx
_composite_mutable_types = {list, dict, set}
# `type(None)` belongs here so `None` arguments are treated like other primitives and excluded from the
# weakref-based specialization signature cache tracker in `KernelSpecializationMapper.build_mem_spec_sig`:
# `weakref.ref(None)` raises `TypeError`, and `None` is an immortal singleton that never needs lifetime tracking.
# Without it, the specialization signature cache entry for a `None` argument is dropped and every such launch re-runs
# full specialization signature extraction.
_primitive_types = {int, float, bool, type(None)}
_np_ndarray = np.ndarray

# Values that already have compile-time meaning without treating an ordinary object's attributes as a container.
_TEMPLATE_VALUE_TYPES = (
    type(None),
    bool,
    int,
    float,
    complex,
    str,
    bytes,
    range,
    slice,
    frozenset,
    type,
    Enum,
    np.generic,
    FunctionType,
    BuiltinFunctionType,
    MethodType,
    QuadrantsCallable,
    BoundQuadrantsCallable,
    Field,
    Matrix,
    Struct,
    _qd_core.DataTypeCxx,
)


def _is_external_array(arg: Any) -> bool:
    if isinstance(arg, _np_ndarray):
        return True
    torch = sys.modules.get("torch")
    if torch is not None:
        return isinstance(arg, torch.Tensor)
    return False


def _build_arg_mem_spec_sig(
    arg: Any,
    annotation: AnnotationType,
    diagnostic_argument_path: str,
    final_value_mem_spec_sig_by_value_id: FinalValueMemorySpecializationSignatureCache | None = None,
) -> Any:
    # `qd.Tensor` wrappers passed as struct fields. Top-level kernel-arg unwrap in `Kernel.__call__` covers direct
    # args, but the dataclass-field recursion at the bottom of this function walks struct attributes via raw
    # `getattr`, so a wrapper stored as a struct field arrives here un-stripped with its declared annotation (e.g.
    # `qd.types.NDArray[qd.f32, 2]`). Without this unwrap the function falls through to the "external arrays" path
    # (line ~149) which technically reads `.shape` off the wrapper but produces a meaningless cache mem_spec_sig.
    # Idempotent for top-level args.
    #
    # PERF-CRITICAL: The _any_tensor_constructed guard makes this check zero-cost when no qd.Tensor has been created.
    # This function runs on *every* argument of *every* kernel invocation. `type(arg) in _TENSOR_WRAPPER_TYPES` is
    # used instead of `isinstance` because it is a pointer comparison (~10 ns) vs an MRO walk (~100-200 ns). Do not
    # replace with isinstance or remove the guard.
    if (
        _tensor_wrapper._any_tensor_constructed and type(arg) in _TENSOR_WRAPPER_TYPES
    ):  # pyright: ignore[reportOptionalMemberAccess]
        arg = arg._impl
    annotation_type = type(annotation)
    if annotation_type is DeferredMemberType:
        return annotation
    # qd.Tensor: value-dispatch. Ndarray-shaped values flow through the ndarray feature path; everything else falls
    # through to the template path (Field, SNode, primitives). Both branches are salted with a marker so cache keys
    # disambiguate. The annotation is the wrapper *class* (`qd.Tensor`); `arg` is always a bare impl by the time
    # we get here (`Kernel.__call__` unwraps `Tensor` instances).
    if annotation is _TensorClass:
        if type(arg) in _TENSOR_WRAPPER_TYPES:
            arg = arg._impl
        arg_type = type(arg)
        if issubclass(arg_type, (Ndarray, AnyArray)) or _is_external_array(arg):
            return (_TENSOR_T_NDARRAY_MARKER,) + tuple(
                _build_arg_mem_spec_sig(
                    arg,
                    _TENSOR_T_NDARRAY_ANNOTATION,
                    diagnostic_argument_path,
                )
            )
        # Fall through to the template path below by retargeting the annotation. Wrap the result with a field marker
        # so its cache entry is distinct from the ndarray branch above.
        annotation = template
        annotation_type = type(template)
        return (_TENSOR_T_FIELD_MARKER,) + (_build_arg_mem_spec_sig(arg, template, diagnostic_argument_path),)
    arg_type = type(arg)
    if annotation_type is QdTupleSchema:
        return annotation.spec_sig

    if annotation is template or annotation_type is template:
        if arg_type is SNode:
            return arg.ptr
        if arg_type is Expr:
            return arg.ptr.get_underlying_ptr_address()
        if arg_type is _ExprCxx:
            return arg.get_underlying_ptr_address()
        if issubclass(arg_type, tuple):  # Handle all tuple-based containers, incl. NamedTuple
            if is_data_oriented(arg):
                cached_reject_slotted_data_oriented_class(arg_type)
            return tuple(
                [_build_arg_mem_spec_sig(item, annotation, diagnostic_argument_path) for item in cast(tuple, arg)]
            )
        if issubclass(arg_type, Ndarray):
            raise QuadrantsRuntimeTypeError(
                "Ndarray shouldn't be passed in via `qd.template()`, please annotate your kernel using `qd.types.ndarray(...)` instead"
            )
        if arg_type in _composite_mutable_types:
            # [Composite arguments] Return weak reference to the object
            # Quadrants kernel will cache the extracted arguments, thus we can't simply return the original argument.
            # Instead, a weak reference to the original value is returned to avoid memory leak.

            # TODO(zhanlue): replacing "tuple(args)" with "hash of argument values"
            # This can resolve the following issues:
            # 1. Invalid weak-ref will leave a dead(dangling) entry in both caches: "self.mapping" and "self.compiled_functions"
            # 2. Different argument instances with same type and same value, will get templatized into separate kernels.
            return weakref.ref(arg)
        if is_data_oriented(arg):
            cached_reject_slotted_data_oriented_class(arg_type)
            # Used attributes are frozen, so this instance's compiled inputs cannot change.
            return (id(arg), weakref.ref(arg))

        if not isinstance(arg, _TEMPLATE_VALUE_TYPES):
            raise QuadrantsRuntimeTypeError(
                f"Argument {diagnostic_argument_path!r} has unsupported template type {arg_type.__name__!r}. "
                "Decorate Python container classes with @qd.data_oriented, or use a frozen dataclass."
            )

        return arg
    if annotation_type is ndarray_type.NdarrayType:
        if isinstance(arg, Ndarray):
            # Allow deferring '__debug__' evaluation at runtime
            if __debug__ and __builtins__["__debug__"]:
                annotation.check_matched(arg.get_type(), diagnostic_argument_path)
            assert arg.shape is not None
            needs_grad = annotation.needs_grad
            if needs_grad is None:
                needs_grad = arg.grad is not None
            # Convert singleton primitive dtype to int. This will dramatically speed up hashing later on.
            type_id = id(arg.element_type)
            element_type = type_id if type_id in primitive_types.type_ids else arg.element_type
            # Optional tensor layout (None for legacy / identity).
            #
            # PERF-CRITICAL: arg._qd_layout uses direct attribute access (not getattr) because Ndarray has a class-level
            # _qd_layout=None default. This avoids getattr(..., default) overhead on every kernel arg. Do not replace
            # with getattr().
            return element_type, len(arg.shape), needs_grad, annotation.boundary, arg._qd_layout
        if isinstance(arg, AnyArray):
            ty = arg.get_type()
            if __debug__ and __builtins__["__debug__"]:
                annotation.check_matched(ty, diagnostic_argument_path)
            assert arg.shape is not None
            return ty.element_type, len(arg.shape), ty.needs_grad, annotation.boundary, arg._qd_layout
        # external arrays
        shape = getattr(arg, "shape", None)
        if shape is None:
            raise QuadrantsRuntimeTypeError(f"Invalid type for argument {diagnostic_argument_path}, got {arg}")
        shape = tuple(shape)
        element_shape: tuple[int, ...] = ()
        dtype = to_quadrants_type(arg.dtype)
        if isinstance(annotation.dtype, MatrixType):
            if annotation.ndim is not None:
                if len(shape) != annotation.dtype.ndim + annotation.ndim:
                    raise ValueError(
                        f"Invalid value for argument {diagnostic_argument_path} "
                        f"- required array has ndim={annotation.ndim} "
                        f"element_dim={annotation.dtype.ndim}, array with {len(shape)} dimensions is provided"
                    )
            else:
                if len(shape) < annotation.dtype.ndim:
                    raise ValueError(
                        f"Invalid value for argument {diagnostic_argument_path} "
                        f"- required element_dim={annotation.dtype.ndim}, "
                        f"array with {len(shape)} dimensions is provided"
                    )
            element_shape = shape[-annotation.dtype.ndim :]
            anno_element_shape = annotation.dtype.get_shape()
            if None not in anno_element_shape and element_shape != anno_element_shape:
                raise ValueError(
                    f"Invalid value for argument {diagnostic_argument_path} "
                    f"- required element_shape={anno_element_shape}, "
                    f"array with element shape of {element_shape} is provided"
                )
        elif annotation.dtype is not None:
            # User specified scalar dtype
            if annotation.dtype != dtype:
                raise ValueError(
                    f"Invalid value for argument {diagnostic_argument_path} "
                    f"- required array has dtype={annotation.dtype.to_string()}, "
                    f"array with dtype={dtype.to_string()} is provided"
                )

            if annotation.ndim is not None and len(shape) != annotation.ndim:
                raise ValueError(
                    f"Invalid value for argument {diagnostic_argument_path} "
                    f"- required array has ndim={annotation.ndim}, "
                    f"array with {len(shape)} dimensions is provided"
                )
        needs_grad = getattr(arg, "requires_grad", False) if annotation.needs_grad is None else annotation.needs_grad
        if element_shape:
            element_type = _qd_core.get_type_factory_instance().get_tensor_type(element_shape, dtype)
        else:
            element_type = arg.dtype
        return element_type, len(shape) - len(element_shape), needs_grad, annotation.boundary, None
    # Inlining `dataclasses.is_dataclass` and `dataclasess.fields`, which are very slow due to extra runtime checks
    is_runtime_schema = isinstance(annotation, DataclassSchema)
    dataclass_fields = annotation.fields if is_runtime_schema else getattr(annotation, _FIELDS, None)
    if dataclass_fields is not None:
        # Keyed by `id(annotation)` so a subclass extracted against different ancestor annotations caches a separate
        # mem_spec_sig per view; the stored annotation is identity-checked on read, so a metaclass-equal ancestor or a
        # recycled `id` cannot return the wrong mem_spec_sig.
        try:
            # Instance-level (not class-level): instances of one class may differ in memory layout. The reserved
            # `_qd_` prefix avoids collision with a user field named `_key`. Absent under `slots=True`.
            cached_mem_spec_sig_entry = arg._qd_mem_spec_sig.get(id(annotation))
        except AttributeError:
            cached_mem_spec_sig_entry = None
        if cached_mem_spec_sig_entry is not None and cached_mem_spec_sig_entry[0] is annotation:
            return cached_mem_spec_sig_entry[1]
        # `Final[T]` fields drive the mem_spec_sig by *value*; other fields keep the recursive
        # `_build_arg_mem_spec_sig`. PERF: with no Final fields (the common case) we take the original
        # comprehension verbatim.
        final_names = annotation.final_names if is_runtime_schema else final_field_names(annotation)
        if final_names:
            member_mem_spec_sigs = []
            for field in dataclass_fields.values():
                if not is_runtime_schema and field._field_type is not _FIELD:
                    continue
                field_value = getattr(arg, field.name)
                if field.name in final_names:
                    # Memory signatures distinguish enum classes by object identity.
                    member_mem_spec_sigs.append(
                        cached_get_final_value_mem_spec_sig(field_value, final_value_mem_spec_sig_by_value_id)
                    )
                else:
                    member_mem_spec_sigs.append(
                        _build_arg_mem_spec_sig(
                            field_value,
                            field.type,
                            f"{diagnostic_argument_path}.{field.name}",
                            final_value_mem_spec_sig_by_value_id,
                        )
                    )
            mem_spec_sig = tuple(member_mem_spec_sigs)
        else:
            mem_spec_sig = tuple(
                [
                    _build_arg_mem_spec_sig(
                        getattr(arg, field.name),
                        field.type,
                        f"{diagnostic_argument_path}.{field.name}",
                        final_value_mem_spec_sig_by_value_id,
                    )
                    for field in dataclass_fields.values()
                    if is_runtime_schema or field._field_type is _FIELD
                ]
            )
        if is_runtime_schema:
            mem_spec_sig = RuntimeDataclassMemorySpecializationSignature(
                mem_spec_sig, cast(DataclassSchema, annotation)
            )
        try:
            mem_spec_sig_by_annotation_id = arg._qd_mem_spec_sig
        except AttributeError:
            mem_spec_sig_by_annotation_id = None
        if mem_spec_sig_by_annotation_id is None:
            try:
                # FIXME: Do not modify arg. Do not use setattr.
                object.__setattr__(arg, "_qd_mem_spec_sig", {id(annotation): (annotation, mem_spec_sig)})
            except AttributeError:
                # Impossible to store _qd_mem_spec_sig at instance-level if 'slots=True'. It is recomputed each
                # time.
                pass
        else:
            mem_spec_sig_by_annotation_id[id(annotation)] = (annotation, mem_spec_sig)
        return mem_spec_sig
    if annotation_type is sparse_matrix_builder:
        return arg.dtype
    # Use '#' as a placeholder because other kinds of arguments are not involved in template instantiation
    return "#"
