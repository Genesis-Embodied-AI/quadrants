"""Prevent reassignment of data-oriented attributes read by kernels."""

from collections.abc import Callable, Sequence
from functools import partialmethod
from typing import Any
from weakref import WeakSet

from quadrants.lang import impl
from quadrants.lang._name_utils import ArgumentPath
from quadrants.lang._weak_identity_cache import WeakIdentityCache
from quadrants.lang.exception import (
    QuadrantsFrozenAttributeError,
    QuadrantsRuntimeTypeError,
)
from quadrants.lang.kernel_arguments import ArgMetadata
from quadrants.lang.util import DataOriented, is_data_oriented, is_dataclass_instance

_frozen_attribute_names_by_instance: WeakIdentityCache[set[str]] = WeakIdentityCache()
_guarded_classes: WeakSet[type] = WeakSet()
_reset_hook_registered = False


def _reject_frozen_attribute_change(data_oriented: DataOriented, member_name: str) -> None:
    """Reject reassignment or deletion of an attribute already read by a kernel."""
    names = _frozen_attribute_names_by_instance.get(data_oriented)
    if names is not None and member_name in names:
        raise QuadrantsFrozenAttributeError(
            f"Data-oriented attribute {type(data_oriented).__name__}.{member_name} is frozen after kernel use. "
            "Use array contents or a separate kernel argument for changing values, or call qd.reset() before reconfiguring."
        )


def _set_unfrozen_attribute(
    data_oriented: DataOriented, member_name: str, value: Any, *, original_setattr: Callable[..., None]
) -> None:
    """Check the attribute before delegating to the class's existing setter."""
    _reject_frozen_attribute_change(data_oriented, member_name)
    original_setattr(data_oriented, member_name, value)


def _delete_unfrozen_attribute(
    data_oriented: DataOriented, member_name: str, *, original_delattr: Callable[..., None]
) -> None:
    """Check the attribute before delegating to the class's existing deleter."""
    _reject_frozen_attribute_change(data_oriented, member_name)
    original_delattr(data_oriented, member_name)


def freeze_data_oriented_attribute(data_oriented: DataOriented, member_name: str) -> None:
    """Protect one accessed attribute on this instance, preserving existing assignment behavior elsewhere."""
    # Data-oriented named tuples already have immutable members and cannot be weakly referenced.
    if isinstance(data_oriented, tuple):
        return

    global _reset_hook_registered
    if not _reset_hook_registered:
        impl.on_reset(_frozen_attribute_names_by_instance.clear)
        _reset_hook_registered = True
    names = _frozen_attribute_names_by_instance.get(data_oriented)
    if names is None:
        names = set()
        try:
            _frozen_attribute_names_by_instance[data_oriented] = names
        except TypeError as error:
            raise QuadrantsRuntimeTypeError(
                f"{type(data_oriented).__name__} must support weak references to protect attributes used by kernels. "
                'Include "__weakref__" in __slots__.'
            ) from error

    cls = type(data_oriented)
    if cls not in _guarded_classes:
        # partialmethod preserves the original hooks, including custom setters and calls through super().
        setattr(cls, "__setattr__", partialmethod(_set_unfrozen_attribute, original_setattr=cls.__setattr__))
        setattr(cls, "__delattr__", partialmethod(_delete_unfrozen_attribute, original_delattr=cls.__delattr__))
        _guarded_classes.add(cls)
    names.add(member_name)


def freeze_data_oriented_attributes_from_used_paths(
    py_args: tuple[Any, ...], arg_metas: Sequence[ArgMetadata], used_paths: set[ArgumentPath]
) -> None:
    """Restore attribute guards on a disk-cache hit, which skips kernel body compilation."""
    missing = object()
    py_args_by_name = {arg_meta.name: py_arg for arg_meta, py_arg in zip(arg_metas, py_args)}
    for argument_path in used_paths:
        parts = argument_path
        if len(parts) < 2 or parts[0] not in py_args_by_name:
            continue
        assert isinstance(parts[0], str)
        parent: Any = py_args_by_name[parts[0]]
        for name in parts[1:]:
            if isinstance(name, int):
                parent = parent[name]
                continue

            if not (is_data_oriented(parent) or is_dataclass_instance(parent)):
                break
            # Shared functions union paths across argument types; some paths exist only on another type.
            child = getattr(parent, name, missing)
            if child is missing:
                break
            if is_data_oriented(parent):
                freeze_data_oriented_attribute(parent, name)
            parent = child
