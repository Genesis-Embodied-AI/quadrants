"""Detect consecutive new tuple arguments containing the same objects."""

import warnings
from typing import Any

from quadrants.lang.kernel_arguments import ArgMetadata


def warn_recreated_tuple_args(
    kernel_name: str, arg_metas: list[ArgMetadata], args: tuple[Any, ...], previous: dict[int, tuple]
) -> bool:
    """Warn once when a tuple is replaced by another tuple of the same type and member identities."""
    for index, arg in enumerate(args):
        if not isinstance(arg, tuple):
            previous.pop(index, None)
            continue
        old = previous.get(index)
        if old is arg:
            continue
        # Keep the actual tuple: bare IDs could be reused after the previous tuple or its members are collected.
        previous[index] = arg
        if (
            old is not None
            and type(old) is type(arg)
            and len(old) == len(arg)
            and all(a is b for a, b in zip(old, arg))
        ):
            previous.clear()
            warnings.warn(
                f"Kernel {kernel_name!r} received a new tuple for {arg_metas[index].name!r} containing the same "
                "objects as the previous call. Reuse the tuple to avoid repeated tuple allocation.",
                stacklevel=3,
            )
            return True

    return False
