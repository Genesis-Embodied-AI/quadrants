"""Cache frozen dataclass launch values outside user instances."""

from typing import Any, Mapping
from weakref import ref

from quadrants import _tensor_wrapper
from quadrants._tensor_wrapper import _TENSOR_WRAPPER_TYPES
from quadrants.lang import impl
from quadrants.lang._runtime_typing.types import DataclassMember, DataclassSchema
from quadrants.lang._weak_identity_cache import WeakIdentityCache

_member_values_by_dataclass_instance: WeakIdentityCache[dict[int, tuple[DataclassSchema, dict[str, Any]]]] = (
    WeakIdentityCache()
)
_all_fields_by_dataclass_instance: WeakIdentityCache[dict[int, tuple[DataclassSchema, bool]]] = WeakIdentityCache()
_dataclass_launch_values_reset_hook_registered = False


def _clear_dataclass_launch_values() -> None:
    """Discard cached member values and all-Field verdicts when the runtime resets."""
    _member_values_by_dataclass_instance.clear()
    _all_fields_by_dataclass_instance.clear()


def _compute_frozen_dc_unwrapped(v: Any, fields_dict: Mapping[str, DataclassMember]) -> dict[str, Any]:
    """field_name -> unwrapped value for a frozen dataclass (no caching)."""
    unwrapped: dict[str, Any] = {}
    for field in fields_dict.values():
        val = getattr(v, field.name)
        if _tensor_wrapper._any_tensor_constructed and type(val) in _TENSOR_WRAPPER_TYPES:
            val = val._unwrap()
        unwrapped[field.name] = val
    return unwrapped


def _get_frozen_dc_unwrapped(
    v: Any, struct_cls: DataclassSchema, fields_dict: Mapping[str, DataclassMember]
) -> dict[str, Any]:
    """Return cached scalars and weak references to unwrapped dataclass member values.

    Cache by instance and schema identity. The launch loop resolves references only for the members it uses.
    Instances or members without weak-reference support return uncached values directly.
    """
    global _dataclass_launch_values_reset_hook_registered
    if not _dataclass_launch_values_reset_hook_registered:
        impl.on_reset(_clear_dataclass_launch_values)
        _dataclass_launch_values_reset_hook_registered = True

    cache = _member_values_by_dataclass_instance.get(v)
    if cache is not None:
        hit = cache.get(id(struct_cls))
        if hit is not None and hit[0] is struct_cls:
            return hit[1]

    values = _compute_frozen_dc_unwrapped(v, fields_dict)
    all_fields = _all_fields_by_dataclass_instance.get(v)
    if all_fields is None:
        all_fields = {}
        try:
            _all_fields_by_dataclass_instance[v] = all_fields
        except TypeError:
            # Slotted dataclasses may not support weak references.
            return values

    from quadrants.lang.field import Field as _Field  # pylint: disable=C0415

    all_fields[id(struct_cls)] = (struct_cls, all(isinstance(value, _Field) for value in values.values()))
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
        _member_values_by_dataclass_instance[v] = cache
    cache[id(struct_cls)] = (struct_cls, cached_values)
    return cached_values
