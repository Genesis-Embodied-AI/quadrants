"""Traverse stored container members independently of kernel nesting restrictions."""

import dataclasses
from collections.abc import Iterator
from typing import Any, overload

from quadrants.lang._name_utils import ArgumentPath
from quadrants.lang._qd_tuple import QdTuple
from quadrants.lang.util import DataOriented, is_data_oriented, is_dataclass_instance


@overload
def iter_container_members(py_obj: DataOriented) -> Iterator[tuple[str, Any]]: ...


@overload
def iter_container_members(py_obj: Any) -> Iterator[tuple[str | int, Any]] | None: ...


def iter_container_members(py_obj: Any) -> Iterator[tuple[str | int, Any]] | None:
    """Return stored members, or None for a leaf. Kernel validation decides which nesting combinations are allowed."""
    if isinstance(py_obj, QdTuple):
        return iter(enumerate(py_obj))

    if is_dataclass_instance(py_obj):
        return ((field.name, getattr(py_obj, field.name)) for field in dataclasses.fields(py_obj))

    if is_data_oriented(py_obj):
        asdict = getattr(py_obj, "_asdict", None)
        members = asdict() if asdict is not None else vars(py_obj)
        return ((name, value) for name, value in members.items() if not name.startswith("_qd_"))

    return None


@overload
def walk_containers(py_obj: Any, argument_path: ArgumentPath = ()) -> Iterator[tuple[ArgumentPath, Any]]: ...


@overload
def walk_containers(py_obj: Any, argument_path: None) -> Iterator[tuple[None, Any]]: ...


def walk_containers(py_obj: Any, argument_path: ArgumentPath | None = ()) -> Iterator[tuple[ArgumentPath | None, Any]]:
    """Yield containers and their paths, recording repeated references but expanding each identity only once.

    Pass None to skip path construction; yielded paths then stay None. An empty tuple tracks paths from the root.
    Visit stored members in reverse order, matching container-alias numbering. Scalars and arrays are leaves.
    Properties are not evaluated. This traversal does not validate whether a container combination is supported.
    """
    pending = [(argument_path, py_obj)]
    seen_ids: set[int] = set()
    while pending:
        path, py_obj = pending.pop()
        identity = id(py_obj)
        if identity in seen_ids:
            yield path, py_obj
            continue

        members = iter_container_members(py_obj)
        if members is None:
            continue

        seen_ids.add(identity)
        yield path, py_obj
        pending.extend((None if path is None else (*path, name), member) for name, member in members)
