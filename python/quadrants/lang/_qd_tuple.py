"""Immutable, weak-referenceable sequences for runtime-typed kernel arguments."""

from collections.abc import Iterator
from dataclasses import FrozenInstanceError
from reprlib import recursive_repr
from typing import overload


class QdTuple:
    """Hold positional elements without freezing the objects they reference."""

    __slots__ = ("_items", "__weakref__")

    _items: tuple[object, ...]

    def __init__(self, *items: object) -> None:
        if hasattr(self, "_items"):
            raise TypeError("qd.Tuple cannot be reinitialized")

        object.__setattr__(self, "_items", items)

    def __init_subclass__(cls) -> None:
        raise TypeError("qd.Tuple cannot be subclassed")

    def __setattr__(self, name: str, value: object) -> None:
        raise FrozenInstanceError(f"cannot assign to field {name!r}")

    def __delattr__(self, name: str) -> None:
        raise FrozenInstanceError(f"cannot delete field {name!r}")

    @recursive_repr()
    def __repr__(self) -> str:
        return f"Tuple(_items={self._items!r})"

    def __reduce__(self) -> tuple[type["QdTuple"], tuple[object, ...]]:
        return type(self), self._items

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[object]:
        return iter(self._items)

    @overload
    def __getitem__(self, index: int) -> object: ...

    @overload
    def __getitem__(self, index: slice) -> "QdTuple": ...

    def __getitem__(self, index: int | slice) -> object:
        if isinstance(index, slice):
            return QdTuple(*self._items[index])

        return self._items[index]


__all__ = ["QdTuple"]
