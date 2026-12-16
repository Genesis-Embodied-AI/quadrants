"""Resolve Python dataclass values to the field descriptions consumed by the existing flattening pipeline.

Descriptions are private dataclass-shaped types, never user objects. Keeping them immutable and interning them by
structure lets compilation, inlined calls, dispatch and launch packing share precisely the same field order/types
without modifying the user's class or its annotations.
"""

import dataclasses
from dataclasses import _FIELD  # type: ignore[reportAttributeAccessIssue]
from typing import TYPE_CHECKING, Any

import numpy as np

from quadrants import _warnings
from quadrants._lib.core.quadrants_python import DataTypeCxx
from quadrants._tensor_wrapper import _TENSOR_WRAPPER_TYPES, Tensor
from quadrants.lang import impl
from quadrants.lang._final.final_annotation import dataclass_field_is_final
from quadrants.lang._final.final_dataclass_fields import (
    validate_final_field_and_cache_mem_spec_sig,
)
from quadrants.lang._ndarray import Ndarray
from quadrants.lang._qd_tuple import Tuple
from quadrants.lang._runtime_typing.deferred_errors import (
    create_deferred_member_type_for_invalid_dataclass_member,
)
from quadrants.lang._runtime_typing.types import (
    DataclassInstance,
    DeferredMemberType,
    FinalValueMemorySpecializationSignatureCache,
    InferredMemberType,
    RuntimeDataclassSchema,
    create_dataclass_schema,
    is_frozen_dataclass,
    is_runtime_dataclass_schema,
)
from quadrants.lang._weak_identity_cache import WeakIdentityCache
from quadrants.lang.any_array import AnyArray
from quadrants.lang.buffer_view import BufferView
from quadrants.lang.exception import QuadrantsRuntimeTypeError
from quadrants.lang.field import Field
from quadrants.lang.kernel_arguments import ArgMetadata
from quadrants.lang.matrix import Matrix, MatrixType, VectorType
from quadrants.lang.util import (
    is_data_oriented,
    is_dataclass_instance,
    to_quadrants_type,
)
from quadrants.types import buffer_view_type, ndarray_type, primitive_types
from quadrants.types.annotations import RuntimeTyped

if TYPE_CHECKING:
    from typing import _SpecialForm


# Schema lookup uses three cache layers:
# - Dataclass instance -> schema.
# - Dataclass type -> field names and Final flags.
# - Dataclass type and inferred member types -> schema.
#
# Arriving instance -> check for cycles -> look up instance schema
#   Hit  -> return schema
#   Miss -> reject non-frozen instances -> look up field names and Final flags
#        -> infer member types and validate Final values
#        -> reuse or create schema by dataclass type and member types
#        -> cache schema for this instance -> return schema
#
# Instance-cache writes require weak-reference support.
_schema_by_dataclass_instance: WeakIdentityCache[type[RuntimeDataclassSchema]] = WeakIdentityCache()

# These caches retain dataclass classes until reset. Repeatedly generating new classes grows the caches.
#
# Generated schema classes, keyed by source class identity and ordered member names/type identities.
_schema_by_dataclass_type_and_member_types: dict[
    tuple[int, tuple[tuple[str, int], ...]], type[RuntimeDataclassSchema]
] = {}
# Source classes and ordered field names and Final flags.
_field_names_and_finality_by_dataclass_type: dict[int, tuple[type, tuple[tuple[str, bool], ...]]] = {}
# Matrix/vector type descriptions, keyed by rows, columns, dimensionality, and scalar dtype.
_matrix_types: dict[tuple[int, int, int, DataTypeCxx], MatrixType] = {}
# Shared buffer-view type description; contains no instance data.
_buffer_annotation = buffer_view_type.BufferViewType()
# Shared array type description; actual dtype and rank are checked during specialization.
_array_annotation = ndarray_type.NdarrayType()

_reset_hook_registered = False


def _clear_schema_caches() -> None:
    """Discard inferred schemas and cached type descriptions when the runtime resets."""
    _schema_by_dataclass_instance.clear()
    _schema_by_dataclass_type_and_member_types.clear()
    _field_names_and_finality_by_dataclass_type.clear()
    _matrix_types.clear()


def _cached_get_field_names_and_finality(
    dataclass_type: type[DataclassInstance],
) -> tuple[tuple[str, bool], ...]:
    """Return cached (field name, is_final) pairs."""
    _, field_names_and_final = _field_names_and_finality_by_dataclass_type.get(id(dataclass_type), (None, None))
    if field_names_and_final is None:
        field_names_and_final = tuple(
            (field.name, dataclass_field_is_final(dataclass_type, field.name, field.type))
            for field in dataclasses.fields(dataclass_type)
        )
        _field_names_and_finality_by_dataclass_type[id(dataclass_type)] = (
            dataclass_type,
            field_names_and_final,
        )
    return field_names_and_final


def is_dataclass_annotation(annotation: Any) -> bool:
    """Recognize RuntimeTyped and concrete dataclass annotations without inferring member types from them."""
    return annotation is RuntimeTyped or isinstance(annotation, type) and dataclasses.is_dataclass(annotation)


def infer_member_type(
    py_obj: Any,
    path: str,
    ancestor_ids: frozenset[int],
    final_value_mem_spec_sig_by_value_id: FinalValueMemorySpecializationSignatureCache | None = None,
) -> InferredMemberType | DeferredMemberType:
    """Return the inferred member type, or a DeferredMemberType describing an unsupported value."""
    # FIXME: Generalize runtime type inference to all kernel arguments, not just dataclass members.
    if type(py_obj) in _TENSOR_WRAPPER_TYPES:
        return infer_member_type(py_obj._unwrap(), path, ancestor_ids, final_value_mem_spec_sig_by_value_id)

    if isinstance(py_obj, Tuple):
        return (
            create_deferred_member_type_for_invalid_dataclass_member(
                QuadrantsRuntimeTypeError, "qd.Tuple inside a dataclass field is unsupported", py_obj
            ),
            False,
        )

    if hasattr(type(py_obj), "__dataclass_fields__"):
        return cached_infer_dataclass_schema(py_obj, path, ancestor_ids, final_value_mem_spec_sig_by_value_id)

    if is_data_oriented(py_obj):
        return create_deferred_member_type_for_invalid_dataclass_member(
            QuadrantsRuntimeTypeError,
            "Data-oriented objects inside Python dataclass fields are unsupported. "
            "Store the dataclass on the data-oriented object instead.",
            py_obj,
        )

    if py_obj is None:
        return Tensor

    if isinstance(py_obj, Field):
        return Tensor

    if isinstance(py_obj, (Ndarray, np.ndarray, AnyArray)):
        return _array_annotation

    # Avoid importing torch on the inference path when it is not already in use.
    import sys  # pylint: disable=import-outside-toplevel

    torch = sys.modules.get("torch")
    if torch is not None and isinstance(py_obj, torch.Tensor):
        return _array_annotation

    if isinstance(py_obj, BufferView):
        return _buffer_annotation

    # FIXME: Dataclass scalar members are frozen. Compile their values into the kernel instead of passing them as runtime
    # kernel parameters.
    if isinstance(py_obj, (bool, np.bool_)):
        return primitive_types.u1

    if isinstance(py_obj, np.generic) and py_obj.dtype.kind in ("i", "u", "f") and py_obj.dtype.itemsize <= 8:
        return to_quadrants_type(py_obj.dtype)

    if isinstance(py_obj, int):
        return impl.get_runtime().default_ip

    if isinstance(py_obj, float):
        return impl.get_runtime().default_fp

    if isinstance(py_obj, Matrix):
        dtype = py_obj.dtype
        key = (py_obj.n, py_obj.m, py_obj.ndim, dtype)
        if key not in _matrix_types:
            _matrix_types[key] = (
                VectorType(py_obj.n, dtype) if py_obj.ndim == 1 else MatrixType(py_obj.n, py_obj.m, py_obj.ndim, dtype)
            )
        return _matrix_types[key]

    return create_deferred_member_type_for_invalid_dataclass_member(
        QuadrantsRuntimeTypeError, f"unsupported runtime type {type(py_obj).__name__}", py_obj
    )


def _infer_dataclass_runtime_member_types(
    dataclass_instance: DataclassInstance,
    field_names_and_final: tuple[tuple[str, bool], ...],
    path: str,
    ancestor_ids: frozenset[int],
    final_value_mem_spec_sig_by_value_id: FinalValueMemorySpecializationSignatureCache | None,
) -> tuple["list[InferredMemberType | DeferredMemberType | _SpecialForm]", bool]:
    """Infer member types and return (member_types, has_deferred_error)."""
    member_types: list[InferredMemberType | DeferredMemberType | _SpecialForm] = []
    has_deferred_error = False
    for name, is_final in field_names_and_final:
        member = getattr(dataclass_instance, name)
        if is_final:
            member_type = validate_final_field_and_cache_mem_spec_sig(member, final_value_mem_spec_sig_by_value_id)
        else:
            member_type = infer_member_type(
                member,
                f"{path}.{name}",
                ancestor_ids,
                final_value_mem_spec_sig_by_value_id,
            )
        if isinstance(member_type, DeferredMemberType):
            has_deferred_error = True
        elif is_runtime_dataclass_schema(member_type):
            has_deferred_error |= member_type._qd_has_deferred_errors
        member_types.append(member_type)
    return member_types, has_deferred_error


def _create_dataclass_field(
    name: str,
    member_type: "InferredMemberType | DeferredMemberType | _SpecialForm",
) -> dataclasses.Field[Any]:
    """Create a dataclass field with the given name and inferred type."""
    field = dataclasses.field()
    field.name = name
    field.type = member_type
    # dataclasses.fields() includes only entries marked as normal fields.
    field._field_type = _FIELD
    return field


def _store_schema_in_instance_cache(
    dataclass_instance: DataclassInstance,
    schema: type[RuntimeDataclassSchema],
) -> None:
    """Cache a schema when the instance supports weak references."""
    try:
        _schema_by_dataclass_instance[dataclass_instance] = schema
    except TypeError as error:
        # Slotted dataclasses may lack weak-reference support; infer without an instance cache.
        _warnings.warn_uncacheable_weakref(error)


def cached_infer_dataclass_schema(
    dataclass_instance: DataclassInstance,
    path: str,
    ancestor_ids: frozenset[int] = frozenset(),
    final_value_mem_spec_sig_by_value_id: FinalValueMemorySpecializationSignatureCache | None = None,
) -> type[RuntimeDataclassSchema]:
    """Build or reuse a private schema class for a frozen dataclass instance.

    The caller must verify that dataclass_instance is a dataclass instance.
    """
    if id(dataclass_instance) in ancestor_ids:
        raise QuadrantsRuntimeTypeError(f"Dataclass member {path!r} contains a cycle")

    ancestor_ids = ancestor_ids | {id(dataclass_instance)}
    dataclass_type = type(dataclass_instance)
    global _reset_hook_registered
    if not _reset_hook_registered:
        impl.on_reset(_clear_schema_caches)
        _reset_hook_registered = True

    cached_schema_entry = _schema_by_dataclass_instance.get(dataclass_instance)
    if cached_schema_entry is not None:
        return cached_schema_entry

    if not is_frozen_dataclass(dataclass_type):
        raise QuadrantsRuntimeTypeError(
            f"Dataclass {path!r} must use frozen=True or unsafe_hash=True to be used in a kernel."
        )

    field_names_and_final = _cached_get_field_names_and_finality(dataclass_type)
    member_types, has_deferred_error = _infer_dataclass_runtime_member_types(
        dataclass_instance,
        field_names_and_final,
        path,
        ancestor_ids,
        final_value_mem_spec_sig_by_value_id,
    )
    dataclass_type_and_member_types = (
        id(dataclass_type),
        tuple((name, id(member_type)) for (name, _), member_type in zip(field_names_and_final, member_types)),
    )
    schema = _schema_by_dataclass_type_and_member_types.get(dataclass_type_and_member_types)
    if schema is None:
        fields = {
            name: _create_dataclass_field(name, member_type)
            for (name, _), member_type in zip(field_names_and_final, member_types)
        }
        schema = create_dataclass_schema(dataclass_type, fields, has_deferred_error)
        _schema_by_dataclass_type_and_member_types[dataclass_type_and_member_types] = schema
    _store_schema_in_instance_cache(dataclass_instance, schema)
    return schema


def infer_kernel_dataclass_arg_types(
    arg_metas: list[ArgMetadata],
    py_objs: tuple[Any, ...],
    final_value_mem_spec_sig_by_value_id: FinalValueMemorySpecializationSignatureCache | None = None,
) -> list[ArgMetadata]:
    """Replace kernel dataclass parameter annotations with schemas inferred from their arriving values."""
    resolved_arg_metas = []
    for arg_meta, py_obj in zip(arg_metas, py_objs):
        if isinstance(py_obj, Tuple):
            # Tuple and dataclass schema inference depend on each other; import after module initialization.
            # pylint: disable=import-outside-toplevel
            from quadrants.lang._runtime_typing._qd_tuple_schemas import (
                create_tuple_annotation,
            )

            arg_meta = ArgMetadata(
                create_tuple_annotation(py_obj, arg_meta.name),
                arg_meta.name,
                arg_meta.default,
                optional=arg_meta.optional,
            )
        elif is_dataclass_instance(py_obj):
            arg_meta = ArgMetadata(
                cached_infer_dataclass_schema(
                    py_obj,
                    arg_meta.name,
                    final_value_mem_spec_sig_by_value_id=final_value_mem_spec_sig_by_value_id,
                ),
                arg_meta.name,
                arg_meta.default,
                optional=arg_meta.optional,
            )
        elif arg_meta.annotation_error is not None:
            raise arg_meta.annotation_error

        elif is_dataclass_annotation(arg_meta.annotation):
            raise QuadrantsRuntimeTypeError(
                f"Argument {arg_meta.name!r} requires a Python dataclass instance, got {type(py_obj).__name__}"
            )
        resolved_arg_metas.append(arg_meta)
    return resolved_arg_metas
