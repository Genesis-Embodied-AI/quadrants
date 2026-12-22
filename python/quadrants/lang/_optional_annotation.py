"""Unwrap the optional (`T | None`) spelling of a kernel-argument annotation."""

import types
import typing

from quadrants.lang.exception import QuadrantsSyntaxError
from quadrants.types import ndarray_type

_NoneType = type(None)


class _OptionalAbsent:
    """specialization signature sentinel for an optional ndarray slot passed `None`.

    A distinct, hashable singleton so the absent case gets its own specialization signature.
    """

    __slots__ = ()

    def __repr__(self) -> str:
        return "<optional-absent>"


OPTIONAL_ABSENT = _OptionalAbsent()


def split_optional(annotation: typing.Any) -> tuple[typing.Any, bool]:
    """Return `(inner_type, True)` for `T | None`, or `(annotation, False)` otherwise.

    The caller validates the remaining type. Unions must contain None and exactly one other type.
    """
    if isinstance(annotation, ndarray_type._OptionalNdarray):
        return annotation.inner, True
    if isinstance(annotation, types.UnionType) or typing.get_origin(annotation) is typing.Union:
        args = typing.get_args(annotation)
        non_none_args = tuple(arg for arg in args if arg is not _NoneType)
        if _NoneType not in args or len(non_none_args) != 1:
            raise QuadrantsSyntaxError(
                f"Quadrants kernels only support optional annotations of the form 'T | None', got: {annotation}"
            )
        return non_none_args[0], True

    return annotation, False
