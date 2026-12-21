"""Read and cache frozen dataclass member values for kernel launches."""

from typing import Any, Mapping

from quadrants import _tensor_wrapper
from quadrants._tensor_wrapper import _TENSOR_WRAPPER_TYPES
from quadrants.lang._runtime_typing.types import DataclassMember, DataclassSchema

# Frozen instances cache unwrapped member values; launch structure and native slots belong to each specialization.


def _read_dataclass_member_values(v: Any, fields_dict: Mapping[str, DataclassMember]) -> dict[str, Any]:
    """Return member names mapped to values, unwrapping qd.Tensor values to their underlying arrays or fields."""
    unwrapped: dict[str, Any] = {}
    for field in fields_dict.values():
        val = getattr(v, field.name)
        if _tensor_wrapper._any_tensor_constructed and type(val) in _TENSOR_WRAPPER_TYPES:
            val = val._unwrap()
        unwrapped[field.name] = val
    return unwrapped


def cached_get_dataclass_member_values(
    v: Any, struct_cls: DataclassSchema, fields_dict: Mapping[str, DataclassMember]
) -> dict[str, Any]:
    """Return cached member values for a frozen dataclass, unwrapping qd.Tensor values to their arrays or fields.

    Keyed by `id(struct_cls)` so a subclass instance reused under several ancestor annotations keeps a distinct entry
    per view. The stored `(struct_cls, ...)` tuple is identity-checked on read, so a recycled `id` or a metaclass
    that makes two ancestors compare/hash equal cannot serve the wrong view.

    """
    cache = getattr(v, "_qd_dc_unwrapped", None)
    if cache is not None:
        hit = cache.get(id(struct_cls))
        if hit is not None and hit[0] is struct_cls:  # identity guard against a recycled id
            return hit[1]
    unwrapped = _read_dataclass_member_values(v, fields_dict)
    if cache is None:
        try:
            object.__setattr__(v, "_qd_dc_unwrapped", {id(struct_cls): (struct_cls, unwrapped)})
        except AttributeError:
            pass
    else:
        cache[id(struct_cls)] = (struct_cls, unwrapped)
    # Cache whether ALL unwrapped values are Fields (zero launch-context slots); this depends on the active field
    # subset, so it is keyed per annotated type like the unwrapped values above.
    all_field_cache = getattr(v, "_qd_all_field", None)
    _af_hit = None if all_field_cache is None else all_field_cache.get(id(struct_cls))
    if _af_hit is None or _af_hit[0] is not struct_cls:
        from quadrants.lang.field import Field as _Field  # pylint: disable=C0415

        _all_field = all(isinstance(fv, _Field) for fv in unwrapped.values())
        if all_field_cache is None:
            try:
                object.__setattr__(v, "_qd_all_field", {id(struct_cls): (struct_cls, _all_field)})
            except (AttributeError, TypeError):
                pass
        else:
            all_field_cache[id(struct_cls)] = (struct_cls, _all_field)
    return unwrapped
