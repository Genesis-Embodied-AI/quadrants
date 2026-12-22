"""Cache whether frozen dataclasses contain only fields, without modifying user instances."""

from quadrants import _tensor_wrapper
from quadrants._tensor_wrapper import _TENSOR_WRAPPER_TYPES
from quadrants.lang import impl
from quadrants.lang._runtime_typing.types import DataclassInstance, DataclassSchema
from quadrants.lang._weak_identity_cache import WeakIdentityCache

_all_fields_by_dataclass_instance: WeakIdentityCache[dict[int, tuple[DataclassSchema, bool]]] = WeakIdentityCache()
_reset_hook_registered = False


def cached_check_dataclass_members_are_fields(instance: DataclassInstance, schema: DataclassSchema) -> bool:
    """Return whether every member is a Field, including Tensor wrappers holding Fields.

    Cache the verdict by instance and schema identity. Dataclasses without weak-reference support are checked again
    on each call. The cache holds no member values and is cleared on reset.
    """
    global _reset_hook_registered
    if not _reset_hook_registered:
        impl.on_reset(_all_fields_by_dataclass_instance.clear)
        _reset_hook_registered = True

    cache = _all_fields_by_dataclass_instance.get(instance)
    if cache is not None:
        hit = cache.get(id(schema))
        if hit is not None and hit[0] is schema:
            return hit[1]

    from quadrants.lang.field import Field  # pylint: disable=C0415

    all_fields = True
    for member_name in schema.fields:
        value = getattr(instance, member_name)
        if _tensor_wrapper._any_tensor_constructed and type(value) in _TENSOR_WRAPPER_TYPES:
            value = value._impl
        if not isinstance(value, Field):
            all_fields = False
            break

    if cache is None:
        cache = {}
        try:
            _all_fields_by_dataclass_instance[instance] = cache
        except TypeError:
            return all_fields

    cache[id(schema)] = (schema, all_fields)
    return all_fields
