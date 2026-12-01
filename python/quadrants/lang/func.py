from typing import Any, Callable

from quadrants.lang import impl
from quadrants.lang.ast import (
    transform_tree,
)
from quadrants.lang.ast.ast_transformer_utils import ReturnStatus
from quadrants.lang.exception import (
    QuadrantsSyntaxError,
)

from ._func_base import FuncBase


class Func(FuncBase):
    function_counter = 1  # MUST start from >= 1, because 0 means "kernel".

    def __init__(self, _func: Callable, _classfunc=False, _pyfunc=False) -> None:
        super().__init__(
            func=_func,
            is_classfunc=_classfunc,
            is_kernel=False,
            is_classkernel=False,
            func_id=Func.function_counter,
        )
        Func.function_counter += 1
        self.classfunc = _classfunc
        self.pyfunc = _pyfunc
        self.has_print = False

    def __call__(self: "Func", *py_args, **kwargs) -> Any:
        runtime = impl.get_runtime()
        kernel_compile_context = runtime._current_kernel_compile_context
        current_kernel = kernel_compile_context.current_kernel if kernel_compile_context is not None else None
        py_args = self.fuse_args(
            is_func=True,
            is_pyfunc=self.pyfunc,
            py_args=py_args,
            kwargs=kwargs,
            kernel_compile_context=kernel_compile_context,  # type: ignore[arg-type]
        )

        if not impl.inside_kernel():
            if not self.pyfunc:
                raise QuadrantsSyntaxError("Quadrants functions cannot be called from Python-scope.")
            return self.func(*py_args)

        assert current_kernel is not None
        assert kernel_compile_context is not None
        tree, ctx = self.get_tree_and_ctx(
            is_kernel=False,
            py_args=py_args,
            ast_builder=current_kernel.ast_builder(),
        )

        ret = transform_tree(tree, ctx)
        if self.return_type and ctx.returned != ReturnStatus.ReturnedValue:
            raise QuadrantsSyntaxError("Function has a return type but does not have a return statement")

        return ret
