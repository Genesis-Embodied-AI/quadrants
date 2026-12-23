"""Lower qd.Tuple iteration into a static loop."""

import ast
from collections.abc import Callable
from typing import Any

from quadrants.lang._qd_tuple import QdTuple


def build_tuple_for(
    ctx: Any, node: ast.For, decorator: Any, build_stmt: Callable, build_static_for: Callable
) -> tuple[bool, bool]:
    """Evaluate an ordinary iterable once, and use static-loop lowering when it is a qd.Tuple.

    Return whether the iterable was evaluated and whether the complete loop was handled. Range, explicitly
    decorated loops, and conditional iterables continue through their existing specialized transformations.
    """
    is_range = isinstance(node.iter, ast.Call) and isinstance(node.iter.func, ast.Name) and node.iter.func.id == "range"
    if decorator or is_range or isinstance(node.iter, ast.IfExp):
        return False, False
    build_stmt(ctx, node.iter)
    if not isinstance(getattr(node.iter, "ptr", None), QdTuple):
        return True, False
    with ctx.loop_scope_guard(is_static=True):
        build_static_for(ctx, node, False, iter_built=True)
    return True, True
