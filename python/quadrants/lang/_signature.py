import inspect
from typing import Callable

from quadrants.lang.exception import QuadrantsSyntaxError


def get_func_signature(func: Callable, *, defer_parameter_errors: bool = False) -> inspect.Signature:
    """Resolve annotation strings, optionally deferring parameter errors until runtime inference.

    Return-annotation errors are never deferred.
    """
    try:
        if defer_parameter_errors:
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

        return inspect.signature(func, eval_str=True)
    except (NameError, AttributeError, SyntaxError) as e:
        qualname = getattr(func, "__qualname__", repr(func))
        raise QuadrantsSyntaxError(f"Invalid type annotation in `{qualname}`: {e}") from e
