"""Cache frozen dataclass launch values without attaching caches to user instances."""

from typing import Any, Mapping
from weakref import ReferenceType, ref

from quadrants import _tensor_wrapper
from quadrants._tensor_wrapper import _TENSOR_WRAPPER_TYPES
from quadrants.lang import impl
from quadrants.lang._runtime_typing.types import DataclassMember, DataclassSchema
from quadrants.lang._weak_identity_cache import WeakIdentityCache
from quadrants.lang.field import Field

# Non-scalar values are weak references: a member may hold a reference back to its parent dataclass.
_member_values_by_dataclass_instance: WeakIdentityCache[dict[int, tuple[DataclassSchema, dict[str, Any]]]] = (
    WeakIdentityCache()
)
_all_fields_by_dataclass_instance: WeakIdentityCache[dict[int, tuple[DataclassSchema, bool]]] = WeakIdentityCache()
_reset_hook_registered = False


def _clear_dataclass_launch_values() -> None:
    """Discard cached member values and all-Field verdicts when the runtime resets."""
    _member_values_by_dataclass_instance.clear()
    _all_fields_by_dataclass_instance.clear()


def _read_dataclass_member_values(
    dataclass_instance: Any, fields_dict: Mapping[str, DataclassMember]
) -> dict[str, Any]:
    """Read member values, unwrapping qd.Tensor values to their underlying arrays or fields."""
    values: dict[str, Any] = {}
    for field in fields_dict.values():
        value = getattr(dataclass_instance, field.name)
        if _tensor_wrapper._any_tensor_constructed and type(value) in _TENSOR_WRAPPER_TYPES:
            value = value._unwrap()
        values[field.name] = value
    return values


def cached_get_dataclass_member_values(
    dataclass_instance: Any, schema: DataclassSchema, fields_dict: Mapping[str, DataclassMember]
) -> dict[str, Any]:
    """Return frozen dataclass member values, unwrapping qd.Tensor values to their arrays or fields.

    Cache by instance and schema identity. Retain only built-in scalar values strongly; resolve weak references to
    other values on each hit. Instances or members without weak-reference support use uncached reads.
    """
    global _reset_hook_registered
    if not _reset_hook_registered:
        impl.on_reset(_clear_dataclass_launch_values)
        _reset_hook_registered = True

    cache = _member_values_by_dataclass_instance.get(dataclass_instance)
    if cache is not None:
        hit = cache.get(id(schema))
        if hit is not None and hit[0] is schema:
            values: dict[str, Any] = {}
            for name, cached_value in hit[1].items():
                if isinstance(cached_value, ReferenceType):
                    value = cached_value()
                    if value is None:
                        break
                    values[name] = value
                else:
                    values[name] = cached_value
            else:
                return values

    values = _read_dataclass_member_values(dataclass_instance, fields_dict)
    all_fields = _all_fields_by_dataclass_instance.get(dataclass_instance)
    if all_fields is None:
        all_fields = {}
        try:
            _all_fields_by_dataclass_instance[dataclass_instance] = all_fields
        except TypeError:
            # Slotted dataclasses may not support weak references.
            return values

    all_fields[id(schema)] = (schema, all(isinstance(value, Field) for value in values.values()))
    try:
        cached_values = {
            name: value if type(value) in (type(None), bool, int, float, str, bytes) else ref(value)
            for name, value in values.items()
        }
    except TypeError:
        # Do not retain an unsupported member strongly: it could refer back to the dataclass instance.
        return values

    if cache is None:
        cache = {}
        _member_values_by_dataclass_instance[dataclass_instance] = cache
    cache[id(schema)] = (schema, cached_values)
    return values
