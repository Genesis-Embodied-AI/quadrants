"""Lower host-tuple iteration, callable objects, and starred captures before dataclass flattening."""

import ast
from collections.abc import Callable
from typing import Any

from quadrants._tuple import Tuple
from quadrants.lang._quadrants_callable import BoundQuadrantsCallable, QuadrantsCallable
from quadrants.lang.util import is_data_oriented


def resolve_callable(func: Any) -> Any:
    if is_data_oriented(func):
        method = getattr(func, "__call__", None)
        if isinstance(method, (QuadrantsCallable, BoundQuadrantsCallable)) and method._is_quadrants_function:
            return method
    return func


def build_tuple_for(
    ctx: Any, node: ast.For, decorator: Any, build_stmt: Callable, build_static_for: Callable
) -> tuple[bool, bool]:
    """Evaluate an ordinary iterable once, and use static-loop lowering when it is a host tuple.

    Return whether the iterable was evaluated and whether the complete loop was handled. Range, explicitly
    decorated loops, and conditional iterables continue through their existing specialized transformations.
    """
    is_range = isinstance(node.iter, ast.Call) and isinstance(node.iter.func, ast.Name) and node.iter.func.id == "range"
    if decorator or is_range or isinstance(node.iter, ast.IfExp):
        return False, False
    build_stmt(ctx, node.iter)
    if not isinstance(getattr(node.iter, "ptr", None), Tuple):
        return True, False
    with ctx.loop_scope_guard(is_static=True):
        build_static_for(ctx, node, False, iter_built=True)
    return True, True
