"""Immutable, weak-referenceable sequences for runtime-typed kernel arguments."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import overload


@dataclass(frozen=True, slots=True, weakref_slot=True, eq=False, init=False)
class Tuple:
    """Hold positional elements without freezing the objects they reference."""

    _items: tuple[object, ...]

    def __init__(self, *items: object) -> None:
        if hasattr(self, "_items"):
            raise TypeError("qd.Tuple cannot be reinitialized")

        object.__setattr__(self, "_items", items)

    def __init_subclass__(cls) -> None:
        raise TypeError("qd.Tuple cannot be subclassed")

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[object]:
        return iter(self._items)

    @overload
    def __getitem__(self, index: int) -> object: ...

    @overload
    def __getitem__(self, index: slice) -> "Tuple": ...

    def __getitem__(self, index: int | slice) -> object:
        if isinstance(index, slice):
            return Tuple(*self._items[index])

        return self._items[index]


__all__ = ["Tuple"]
