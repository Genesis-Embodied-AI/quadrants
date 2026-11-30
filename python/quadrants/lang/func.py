from typing import Any, Callable

from quadrants._lib import core as _qd_core
from quadrants._lib.core.quadrants_python import (
    Function as FunctionCxx,
)
from quadrants._lib.core.quadrants_python import FunctionKey
from quadrants.lang import impl, ops
from quadrants.lang._runtime_typing.real_function_arguments import (
    build_real_function_dataclass_signature,
    collect_real_function_dataclass_arguments,
    create_real_function_compile_context,
)
from quadrants.lang._runtime_typing.types import is_runtime_dataclass_schema
from quadrants.lang.any_array import AnyArray
from quadrants.lang.ast import (
    transform_tree,
)
from quadrants.lang.ast.ast_transformer_utils import ReturnStatus
from quadrants.lang.exception import (
    QuadrantsSyntaxError,
    QuadrantsTypeError,
)
from quadrants.lang.expr import Expr
from quadrants.lang.matrix import MatrixType
from quadrants.lang.struct import StructType
from quadrants.types import (
    Template,
    ndarray_type,
    primitive_types,
    template,
)
from quadrants.types.enums import AutodiffMode

from ._func_base import FuncBase

# Define proxy for fast lookup
_NONE = AutodiffMode.NONE


class Func(FuncBase):
    function_counter = 1  # MUST start from >= 1, because 0 means "kernel".

    def __init__(self, _func: Callable, _classfunc=False, _pyfunc=False, is_real_function=False) -> None:
        super().__init__(
            func=_func,
            is_classfunc=_classfunc,
            is_kernel=False,
            is_classkernel=False,
            is_real_function=is_real_function,
            func_id=Func.function_counter,
        )
        Func.function_counter += 1
        self.compiled: dict[int, Callable] = {}  # only for real funcs
        self.classfunc = _classfunc
        self.pyfunc = _pyfunc
        self.is_real_function = is_real_function
        self.cxx_function_by_id: dict[int, FunctionCxx] = {}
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
        if self.is_real_function:
            if current_kernel.autodiff_mode != _NONE:
                raise QuadrantsSyntaxError("Real function in gradient kernels unsupported.")
            has_dataclass_args = any(is_runtime_dataclass_schema(meta.annotation) for meta in self.arg_metas)
            if has_dataclass_args:
                instance_id, arg_spec_sigs = build_real_function_dataclass_signature(self, py_args)
                native_arguments = collect_real_function_dataclass_arguments(
                    py_args, self.arg_metas, kernel_compile_context
                )
            else:
                instance_id, arg_spec_sigs = self.mapper.build_kernel_specialization_signature(
                    impl.current_cfg().raise_on_templated_floats, py_args
                )
                native_arguments = None
            key = FunctionKey(self.func.__name__, self.func_id, instance_id)
            if key.instance_id not in self.compiled:
                self.do_compile(
                    key=key, args=py_args, arg_spec_sigs=arg_spec_sigs, isolate_dataclass_bindings=has_dataclass_args
                )
            return self.func_call_rvalue(key=key, args=py_args, native_arguments=native_arguments)
        tree, ctx = self.get_tree_and_ctx(
            is_kernel=False,
            py_args=py_args,
            ast_builder=current_kernel.ast_builder(),
            is_real_function=self.is_real_function,
        )

        ret = transform_tree(tree, ctx)
        if not self.is_real_function:
            if self.return_type and ctx.returned != ReturnStatus.ReturnedValue:
                raise QuadrantsSyntaxError("Function has a return type but does not have a return statement")

        return ret

    def func_call_rvalue(
        self, key: FunctionKey, args: tuple[Any, ...], native_arguments: list[tuple[Any, Any]] | None = None
    ) -> Any:
        # Skip the template args, e.g., |self|
        assert self.is_real_function
        non_template_args = []
        dbg_info = _qd_core.DebugInfo(impl.get_runtime().get_current_src_info())
        if native_arguments is None:
            native_arguments = [(meta.annotation, arg) for meta, arg in zip(self.arg_metas, args)]
        for anno, argument in native_arguments:
            if anno is not Template and type(anno) is not template:
                if id(anno) in primitive_types.type_ids:
                    non_template_args.append(ops.cast(argument, anno))
                elif isinstance(anno, primitive_types.RefType):
                    non_template_args.append(_qd_core.make_reference(argument.ptr, dbg_info))
                elif isinstance(anno, ndarray_type.NdarrayType):
                    if not isinstance(argument, AnyArray):
                        raise QuadrantsTypeError(
                            f"Expected ndarray in the kernel argument for argument with annotation {anno}, got {argument}"
                        )
                    non_template_args += _qd_core.get_external_tensor_real_func_args(argument.ptr, dbg_info)
                else:
                    non_template_args.append(argument)
        non_template_args = impl.make_expr_group(non_template_args)
        compiling_callable = impl.get_runtime().compiling_callable
        assert compiling_callable is not None
        func_call = compiling_callable.ast_builder().insert_func_call(
            self.cxx_function_by_id[key.instance_id], non_template_args, dbg_info
        )
        if self.return_type is None:
            return None
        func_call = Expr(func_call)
        ret = []

        for i, return_type in enumerate(self.return_type):
            if id(return_type) in primitive_types.type_ids:
                ret.append(Expr(_qd_core.make_get_element_expr(func_call.ptr, (i,), dbg_info)))
            elif isinstance(return_type, (StructType, MatrixType)):
                ret.append(return_type.from_quadrants_object(func_call, (i,)))
            else:
                raise QuadrantsTypeError(f"Unsupported return type for return value {i}: {return_type}")
        if len(ret) == 1:
            return ret[0]
        return tuple(ret)

    def do_compile(
        self,
        key: FunctionKey,
        args: tuple[Any, ...],
        arg_spec_sigs: tuple[Any, ...],
        isolate_dataclass_bindings: bool = False,
    ) -> None:
        """
        only for real func
        """
        runtime = impl.get_runtime()
        caller_context = runtime._current_kernel_compile_context
        assert caller_context is not None
        function_context = (
            create_real_function_compile_context(caller_context) if isolate_dataclass_bindings else caller_context
        )
        tree, ctx = self.get_tree_and_ctx(
            kernel_compile_context=function_context,
            is_kernel=False,
            py_args=args,
            arg_spec_sigs=arg_spec_sigs,
            is_real_function=self.is_real_function,
        )
        fn = impl.get_runtime().prog.create_function(key)

        def func_body():
            old_callable = impl.get_runtime().compiling_callable
            impl.get_runtime()._compiling_callable = fn
            ctx.ast_builder = fn.ast_builder()
            old_context = runtime._current_kernel_compile_context
            runtime._current_kernel_compile_context = function_context
            try:
                transform_tree(tree, ctx)
            finally:
                runtime._current_kernel_compile_context = old_context
                runtime._compiling_callable = old_callable

        self.cxx_function_by_id[key.instance_id] = fn
        self.compiled[key.instance_id] = func_body
        self.cxx_function_by_id[key.instance_id].set_function_body(func_body)
