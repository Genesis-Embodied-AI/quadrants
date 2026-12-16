from collections.abc import Sequence
from inspect import Parameter
from typing import Any, Callable

from quadrants._lib import core as _qd_core
from quadrants._lib.core.quadrants_python import (
    Function as FunctionCxx,
)
from quadrants._lib.core.quadrants_python import FunctionKey
from quadrants.lang import impl, ops
from quadrants.lang._qd_tuple import QdTuple
from quadrants.lang._runtime_typing.dataclass_schemas import (
    cached_infer_dataclass_schema,
    is_dataclass_annotation,
)
from quadrants.lang._runtime_typing.qd_tuple_schemas import (
    QdTupleSchema,
    cached_infer_qd_tuple_schema,
)
from quadrants.lang._runtime_typing.types import RuntimeDataclassSchema
from quadrants.lang.any_array import AnyArray
from quadrants.lang.ast import (
    transform_tree,
)
from quadrants.lang.ast.ast_transformer_utils import ReturnStatus
from quadrants.lang.exception import (
    QuadrantsRuntimeTypeError,
    QuadrantsSyntaxError,
    QuadrantsTypeError,
)
from quadrants.lang.expr import Expr
from quadrants.lang.kernel_arguments import ArgMetadata
from quadrants.lang.matrix import MatrixType
from quadrants.lang.struct import StructType
from quadrants.lang.util import is_dataclass_instance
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
        runtime_arg_metas = self._infer_dataclass_runtime_arg_metas(py_args, kwargs) if impl.inside_kernel() else None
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

        assert runtime_arg_metas is not None
        assert current_kernel is not None
        assert kernel_compile_context is not None
        if self.is_real_function:
            if current_kernel.autodiff_mode != _NONE:
                raise QuadrantsSyntaxError("Real function in gradient kernels unsupported.")
            instance_id, arg_mem_spec_sigs = self._mapper.build_kernel_mem_spec_sig(py_args)
            key = FunctionKey(self.func.__name__, self.func_id, instance_id)
            if key.instance_id not in self.compiled:
                self.do_compile(key, py_args, arg_mem_spec_sigs, runtime_arg_metas)
            return self.func_call_rvalue(key, py_args, runtime_arg_metas)
        tree, ctx = self.get_tree_and_ctx(
            is_kernel=False,
            py_args=py_args,
            ast_builder=current_kernel.ast_builder(),
            is_real_function=self.is_real_function,
            runtime_arg_metas=runtime_arg_metas,
        )

        ret = transform_tree(tree, ctx)
        if not self.is_real_function:
            if self.return_type and ctx.returned != ReturnStatus.ReturnedValue:
                raise QuadrantsSyntaxError("Function has a return type but does not have a return statement")

        return ret

    def _infer_dataclass_runtime_arg_metas(self, py_args: Sequence[Any], keywords: dict[str, Any]) -> list[ArgMetadata]:
        """Infer dataclass and inline tuple schemas from arriving values."""
        runtime_arg_metas = list(self._declared_arg_metas)
        py_arg_by_name = {meta.name: py_arg for meta, py_arg in zip(runtime_arg_metas, py_args)}
        py_arg_by_name.update(keywords)
        for i, meta in enumerate(runtime_arg_metas):
            # The caller omitted this parameter: use its default, or let argument binding report a missing required arg.
            if meta.name not in py_arg_by_name:
                if meta.default is not Parameter.empty:
                    if hasattr(type(meta.default), "__dataclass_fields__"):
                        raise QuadrantsRuntimeTypeError(
                            f"Omitted dataclass defaults are not supported in @qd.func. Pass {meta.name!r} explicitly."
                        )

                    # Defaults do not undergo runtime type inference, so raise any saved annotation error.
                    if meta.annotation_error is not None:
                        raise meta.annotation_error

                    if is_dataclass_annotation(meta.annotation):
                        raise QuadrantsRuntimeTypeError(
                            f"Argument {meta.name!r} requires a Python dataclass instance, got {type(meta.default).__name__}"
                        )

                continue
            py_arg = py_arg_by_name[meta.name]
            if is_dataclass_instance(py_arg):
                runtime_annotation: type[RuntimeDataclassSchema] | QdTupleSchema = cached_infer_dataclass_schema(
                    py_arg, meta.name
                )
            elif isinstance(py_arg, QdTuple) and not self.is_real_function:
                runtime_annotation = cached_infer_qd_tuple_schema(py_arg, meta.name)
            elif meta.annotation_error is not None:
                raise meta.annotation_error

            elif is_dataclass_annotation(meta.annotation):
                raise QuadrantsRuntimeTypeError(
                    f"Argument {meta.name!r} requires a Python dataclass instance, got {type(py_arg).__name__}"
                )
            else:
                # Use the declared annotation for other arguments, such as scalars and arrays.
                continue
            runtime_arg_metas[i] = ArgMetadata(runtime_annotation, meta.name, meta.default, optional=meta.optional)
        return runtime_arg_metas

    def func_call_rvalue(self, key: FunctionKey, args: tuple[Any, ...], runtime_arg_metas: list[ArgMetadata]) -> Any:
        # Skip the template args, e.g., |self|
        assert self.is_real_function
        non_template_args = []
        dbg_info = _qd_core.DebugInfo(impl.get_runtime().get_current_src_info())
        for i, kernel_arg in enumerate(runtime_arg_metas):
            anno = kernel_arg.annotation
            if anno is not Template and type(anno) is not template:
                if id(anno) in primitive_types.type_ids:
                    non_template_args.append(ops.cast(args[i], anno))
                elif isinstance(anno, primitive_types.RefType):
                    non_template_args.append(_qd_core.make_reference(args[i].ptr, dbg_info))
                elif isinstance(anno, ndarray_type.NdarrayType):
                    if not isinstance(args[i], AnyArray):
                        raise QuadrantsTypeError(
                            f"Expected ndarray in the kernel argument for argument {kernel_arg.name}, got {args[i]}"
                        )
                    non_template_args += _qd_core.get_external_tensor_real_func_args(args[i].ptr, dbg_info)
                else:
                    non_template_args.append(args[i])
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
        arg_mem_spec_sigs: tuple[Any, ...],
        runtime_arg_metas: list[ArgMetadata],
    ) -> None:
        """
        only for real func
        """
        tree, ctx = self.get_tree_and_ctx(
            is_kernel=False,
            py_args=args,
            arg_mem_spec_sigs=arg_mem_spec_sigs,
            is_real_function=self.is_real_function,
            runtime_arg_metas=runtime_arg_metas,
        )
        fn = impl.get_runtime().prog.create_function(key)

        def func_body():
            old_callable = impl.get_runtime().compiling_callable
            impl.get_runtime()._compiling_callable = fn
            ctx.ast_builder = fn.ast_builder()
            transform_tree(tree, ctx)
            impl.get_runtime()._compiling_callable = old_callable

        self.cxx_function_by_id[key.instance_id] = fn
        self.compiled[key.instance_id] = func_body
        self.cxx_function_by_id[key.instance_id].set_function_body(func_body)
