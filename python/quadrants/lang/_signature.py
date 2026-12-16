import inspect
from typing import Callable

from quadrants.lang.exception import QuadrantsSyntaxError


def get_func_signature(func: Callable, *, defer_parameter_errors: bool = False) -> inspect.Signature:
    """Resolve annotation strings, optionally deferring errors from evaluating parameter annotation strings.

    This function does not validate whether Quadrants supports the annotations.

    Return-annotation errors are never deferred. `TypeError` from inspecting an unsupported callable is not wrapped
    as an annotation error. When parameter errors are deferred, `TypeError` from evaluating a parameter annotation
    is deferred too, because runtime inference may replace that annotation.
    """
    try:
        if defer_parameter_errors:
            # Keep annotation strings unevaluated so the loop below can evaluate each separately and retain a
            # parameter's original string if evaluation fails, without stopping at the first error.
            signature = inspect.signature(func, eval_str=False)
            annotations = {}
            for name, annotation in inspect.get_annotations(func, eval_str=False).items():
                if isinstance(annotation, str):
                    try:
                        annotation = eval(annotation, inspect.unwrap(func).__globals__)
                    except (NameError, AttributeError, SyntaxError, TypeError):
                        if name == "return":
                            raise

                annotations[name] = annotation
            return signature.replace(
                parameters=[
                    param.replace(annotation=annotations.get(name, param.annotation))
                    for name, param in signature.parameters.items()
                ],
                return_annotation=annotations.get("return", signature.return_annotation),
            )

        # `eval_str=True` resolves annotations stored as strings by `from __future__ import annotations`, so compiler code
        # can inspect the resulting types. Unresolved references (`NameError` or `AttributeError`) and malformed expressions
        # (`SyntaxError`) become `QuadrantsSyntaxError` with the function name.
        return inspect.signature(func, eval_str=True)
    except (NameError, AttributeError, SyntaxError) as e:
        qualname = getattr(func, "__qualname__", repr(func))
        raise QuadrantsSyntaxError(f"Invalid type annotation in `{qualname}`: {e}") from e
