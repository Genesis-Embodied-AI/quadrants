import ast
import inspect
import os
import textwrap
import types
import typing
from typing import TYPE_CHECKING, Any, Callable


def _kernel_coverage_enabled() -> bool:
    return os.environ.get("QD_KERNEL_COVERAGE") == "1"


from quadrants._lib import core as _qd_core
from quadrants._tensor_wrapper import Tensor as _TensorClass
from quadrants.lang import impl
from quadrants.lang._runtime_typing.dataclass_schemas import is_dataclass_annotation
from quadrants.lang._signature import get_func_signature
from quadrants.lang._wrap_inspect import get_source_info_and_src
from quadrants.lang.ast import FuncCompilePassContext
from quadrants.lang.exception import (
    QuadrantsSyntaxError,
)
from quadrants.lang.kernel_arguments import ArgMetadata
from quadrants.lang.matrix import MatrixType
from quadrants.lang.struct import StructType
from quadrants.types import (
    ndarray_type,
    primitive_types,
    sparse_matrix_builder,
    template,
)

from ._exceptions import raise_exception
from .ast.ast_transformer_utils import KernelCompileContext

if TYPE_CHECKING:
    from quadrants._lib.core.quadrants_python import ASTBuilder


from ._kernel_specialization_mapper import KernelSpecializationMapper
from ._optional_annotation import split_optional

# Define proxies for fast lookup
_ARG_EMPTY = inspect.Parameter.empty


class FuncBase:
    """
    Base class for Kernels and Funcs
    """

    def __init__(
        self, func, func_id: int, is_kernel: bool, is_classkernel: bool, is_classfunc: bool, is_real_function: bool
    ) -> None:
        self.func = func
        self.func_id = func_id
        self.is_kernel = is_kernel
        self.is_real_function = is_real_function
        # TODO: merge is_classkernel and is_classfunc?
        self.is_classkernel = is_classkernel
        self.is_classfunc = is_classfunc
        self._declared_arg_metas: list[ArgMetadata] = []
        self.return_type = None
        # Shared by every AST transform of this function; see
        # FuncCompilePassContext.memoized_get_formatted_location_with_source_context.
        self._pos_info_cache: dict[tuple, str] = {}

        self.check_parameter_annotations()

        self._mapper = KernelSpecializationMapper(
            self._declared_arg_metas, self._declared_template_slot_locations, is_kernel=self.is_kernel
        )

    def check_parameter_annotations(self) -> None:
        """
        Look at annotations of function parameters, and store into self._declared_arg_metas
        - they just contain the original parameter annotations after this call, unexpanded
        - this function mostly just does checking

        Note: NOT in the hot path. Just run once, on function registration
        """
        sig = get_func_signature(self.func, defer_parameter_errors=self.is_kernel)
        if hasattr(self.func, "__wrapped__"):
            raise_exception(
                QuadrantsSyntaxError,
                msg="Cant put kernel in front of other annotations",
                err_code="KERNEL_ANNOTATION_ORDER",
            )
        if sig.return_annotation not in {inspect._empty, None}:
            self.return_type = sig.return_annotation
            if (
                isinstance(self.return_type, (types.GenericAlias, typing._GenericAlias))  # type: ignore
                and self.return_type.__origin__ is tuple
            ):
                self.return_type = self.return_type.__args__
            if not isinstance(self.return_type, (list, tuple)):
                self.return_type = (self.return_type,)
            for return_type in self.return_type:
                if return_type is Ellipsis:
                    raise QuadrantsSyntaxError("Ellipsis is not supported in return type annotations")
        params = dict(sig.parameters)
        arg_names = params.keys()
        for i, arg_name in enumerate(arg_names):
            param = params[arg_name]
            if param.kind == inspect.Parameter.VAR_KEYWORD:
                raise QuadrantsSyntaxError(
                    "Quadrants kernels do not support variable keyword parameters (i.e., **kwargs)"
                )
            if param.kind == inspect.Parameter.VAR_POSITIONAL:
                raise QuadrantsSyntaxError(
                    "Quadrants kernels do not support variable positional parameters (i.e., *args)"
                )
            if self.is_kernel and param.default is not inspect.Parameter.empty:
                raise QuadrantsSyntaxError("Quadrants kernels do not support default values for arguments")
            if param.kind == inspect.Parameter.KEYWORD_ONLY:
                raise QuadrantsSyntaxError("Quadrants kernels do not support keyword parameters")
            if param.kind != inspect.Parameter.POSITIONAL_OR_KEYWORD:
                raise QuadrantsSyntaxError('Quadrants kernels only support "positional or keyword" parameters')
            annotation = param.annotation
            optional = False
            annotation_error = None
            if param.annotation is inspect.Parameter.empty:
                if i == 0 and (self.is_classkernel or self.is_classfunc):  # The |self| parameter
                    annotation = template()
                elif self.is_kernel:
                    annotation_error = QuadrantsSyntaxError("Quadrants kernels parameters must be type annotated")
                elif self.is_real_function:
                    raise QuadrantsSyntaxError("Quadrants kernels parameters must be type annotated")
            else:
                try:
                    annotation, optional = split_optional(annotation)
                    annotation_type = type(annotation)
                    if annotation_type is ndarray_type.NdarrayType:
                        pass
                    elif annotation is ndarray_type.NdarrayType:
                        # convert from qd.types.NDArray into qd.types.NDArray()
                        annotation = annotation()
                    elif id(annotation) in primitive_types.type_ids:
                        pass
                    elif issubclass(annotation_type, MatrixType):
                        pass
                    elif not self.is_kernel and annotation_type is primitive_types.RefType:
                        pass
                    elif annotation_type is StructType:
                        pass
                    elif annotation_type is template or annotation is template:
                        pass
                    elif isinstance(annotation, template):
                        # Catch Template subclasses.
                        pass
                    elif annotation is _TensorClass:
                        # `qd.Tensor` (the wrapper class) used as the polymorphic kernel-arg annotation. Behaves like
                        # a template slot upfront; the actual dispatch happens at extract-time / AST-build-time.
                        pass
                    elif is_dataclass_annotation(annotation):
                        pass
                    elif self.is_kernel and isinstance(annotation, sparse_matrix_builder):
                        pass
                    else:
                        raise QuadrantsSyntaxError(
                            f"Invalid type annotation (argument {i}) of Quadrants kernel: {annotation}"
                        )
                except QuadrantsSyntaxError as error:
                    if not self.is_kernel:
                        raise

                    # None and dataclasses replace the declared annotation before validation.
                    annotation = param.annotation
                    optional = False
                    annotation_error = error
            self._declared_arg_metas.append(
                ArgMetadata(annotation, param.name, param.default, optional=optional, annotation_error=annotation_error)
            )

        self._declared_template_slot_locations: list[int] = []
        for i, arg in enumerate(self._declared_arg_metas):
            if (
                arg.annotation == template
                or isinstance(arg.annotation, template)
                or arg.annotation is _TensorClass
                # An optional ndarray registers as a template slot so presence (None vs array) can specialize.
                or (arg.optional and type(arg.annotation) is ndarray_type.NdarrayType)
            ):
                self._declared_template_slot_locations.append(i)

    def _populate_global_vars_for_templates(
        self,
        runtime_template_slot_locations: list[int],
        argument_metas: list[ArgMetadata],
        global_vars: dict[str, Any],
        py_args: tuple[Any, ...],
    ):
        """Expose template argument objects to the compiler."""
        for i in runtime_template_slot_locations:
            template_var_name = argument_metas[i].name
            global_vars[template_var_name] = py_args[i]

    def get_tree_and_ctx(
        self,
        py_args: tuple[Any, ...],
        runtime_template_slot_locations=(),
        is_kernel: bool = True,
        arg_mem_spec_sigs=None,
        ast_builder: "ASTBuilder | None" = None,
        is_real_function: bool = False,
        kernel_compile_context: KernelCompileContext | None = None,
        runtime_arg_metas: list[ArgMetadata] | None = None,
    ) -> tuple[ast.Module, FuncCompilePassContext]:
        function_source_info, src = get_source_info_and_src(self.func)
        src = [textwrap.fill(line, tabsize=4, width=9999) for line in src]
        tree = ast.parse(textwrap.dedent("\n".join(src)))

        func_body = tree.body[0]
        func_body.decorator_list = []  # type: ignore , kick that can down the road...

        runtime = impl.get_runtime()

        if kernel_compile_context is None:
            kernel_compile_context = runtime._current_kernel_compile_context
            assert kernel_compile_context is not None
        current_kernel = kernel_compile_context.current_kernel
        if is_kernel:
            current_kernel.kernel_function_info = function_source_info
        current_kernel.visited_functions.add(function_source_info)

        autodiff_mode = current_kernel.autodiff_mode

        _kcov = None
        if _kernel_coverage_enabled() and autodiff_mode == _qd_core.AutodiffMode.NONE:
            from . import (  # pylint: disable=import-outside-toplevel
                _kernel_coverage as _kcov,
            )

            tree = _kcov.rewrite_ast(tree, function_source_info.filepath, function_source_info.start_lineno)

        quadrants_callable = current_kernel.quadrants_callable
        is_pure = quadrants_callable is not None and quadrants_callable.is_pure
        global_vars = self._get_global_vars(self.func)
        if _kcov is not None:
            cov_field = _kcov.get_field()
            if cov_field is not None:
                global_vars[_kcov.FIELD_VAR_NAME] = cov_field

        if runtime_arg_metas is None:
            runtime_arg_metas = (
                current_kernel._current_launch.runtime_arg_metas if is_kernel else self._declared_arg_metas
            )
        template_vars = {}
        if is_kernel or is_real_function:
            self._populate_global_vars_for_templates(
                runtime_template_slot_locations=(
                    current_kernel._current_launch.runtime_template_slot_locations
                    if is_kernel
                    else self._declared_template_slot_locations
                ),
                argument_metas=runtime_arg_metas,
                global_vars=template_vars,
                py_args=py_args,
            )

        ctx = FuncCompilePassContext(
            kernel_compile_context=kernel_compile_context,  # type: ignore[arg-type]
            runtime_template_slot_locations=runtime_template_slot_locations,
            is_kernel=is_kernel,
            is_pure=is_pure,
            func=self,  # type: ignore[arg-type]
            runtime_arg_metas=runtime_arg_metas,
            arg_mem_spec_sigs=arg_mem_spec_sigs,
            global_vars=global_vars,
            template_vars=template_vars,
            py_args=py_args,
            src=src,
            start_lineno=function_source_info.start_lineno,
            end_lineno=function_source_info.end_lineno,
            file=function_source_info.filepath,
            ast_builder=ast_builder,
            is_real_function=is_real_function,
            autodiff_mode=autodiff_mode,
        )
        if not is_kernel:
            # Seed the func context with the caller's `loop_depth` so a non-static `range(...)` inside the func body
            # sees any outer for-loops the caller is already inside. Without this seeding the dynamic-range backward-
            # mode diagnostic at `ASTTransformer.build_For` only fires when the loop is written directly in the
            # kernel, and routing the same loop through a `@qd.func` would silently emit a wrong adjoint. Kernels
            # start at the top of the call stack so they always begin at depth 0.
            ctx.loop_depth = kernel_compile_context.current_pass.caller_loop_depth
            # Likewise inherit whether the caller chain was already inside non-static control flow, so a
            # `requires_top_level=True` func called at this func's top level is still rejected when this func was
            # itself invoked from a runtime for / if / while. Kernels always begin False.
            ctx.inherited_non_static_control_flow = (
                kernel_compile_context.current_pass.caller_in_non_static_control_flow
            )
        return tree, ctx

    def fuse_args(
        self,
        kernel_compile_context: KernelCompileContext | None,
        is_pyfunc: bool,
        is_func: bool,
        py_args: tuple[Any, ...],
        kwargs,
    ) -> tuple[Any, ...]:
        """Combine positional arguments, keyword arguments, and defaults in parameter order."""
        num_args = len(py_args)
        num_arg_metas = len(self._declared_arg_metas)
        if num_args > num_arg_metas:
            arg_str = ", ".join(map(str, py_args))
            expected_str = ", ".join(f"{arg.name} : {arg.annotation}" for arg in self._declared_arg_metas)
            msg_l = []
            msg_l.append(f"Too many arguments. Expected ({expected_str}), got ({arg_str}).")
            for i in range(num_args):
                if i < num_arg_metas:
                    msg_l.append(f" - {i} arg meta: {self._declared_arg_metas[i].name} arg type: {type(py_args[i])}")
                else:
                    msg_l.append(f" - {i} arg meta: <out of arg metas> arg type: {type(py_args[i])}")
            msg_l.append(f"In function: {self.func}")
            raise QuadrantsSyntaxError("\n".join(msg_l))

        # Early return without further processing if possible for efficiency. This is by far the most common scenario.
        if not (kwargs or num_arg_metas > num_args):
            return py_args

        fused_py_args: list[Any] = [*py_args, *[arg_meta.default for arg_meta in self._declared_arg_metas[num_args:]]]
        errors_l: list[str] = []
        if kwargs:
            num_invalid_kwargs_args = len(kwargs)
            for i in range(num_args, num_arg_metas):
                arg_meta = self._declared_arg_metas[i]
                py_arg = kwargs.get(arg_meta.name, _ARG_EMPTY)
                if py_arg is not _ARG_EMPTY:
                    fused_py_args[i] = py_arg
                    num_invalid_kwargs_args -= 1
                elif fused_py_args[i] is _ARG_EMPTY:
                    errors_l.append(f"Missing argument '{arg_meta.name}'.")
                    continue
            if num_invalid_kwargs_args:
                for key, py_arg in kwargs.items():
                    for i, arg_meta in enumerate(self._declared_arg_metas):
                        if key == arg_meta.name:
                            if i < num_args:
                                errors_l.append(f"Multiple values for argument '{key}'.")
                            break
                    else:
                        errors_l.append(f"Unexpected argument '{key}'.")
        else:
            for i in range(num_args, num_arg_metas):
                if fused_py_args[i] is _ARG_EMPTY:
                    arg_meta = self._declared_arg_metas[i]
                    errors_l.append(f"Missing argument '{arg_meta.name}'.")
                    continue

        if errors_l:
            if len(errors_l) == 1:
                raise QuadrantsSyntaxError(errors_l[0])
            else:
                primary_, secondaries_ = errors_l[0], errors_l[1:]
                raise QuadrantsSyntaxError(
                    f"Primary exception: {primary_}\n\nAdditional diagnostic/dev info:\n" "\n".join(secondaries_)
                )

        return tuple(fused_py_args)

    def _get_global_vars(self, _func: Callable) -> dict[str, Any]:
        # Discussions: https://github.com/taichi-dev/taichi/issues/282
        global_vars = _func.__globals__.copy()
        freevar_names = _func.__code__.co_freevars
        closure = _func.__closure__
        if closure:
            freevar_values = list(map(lambda x: x.cell_contents, closure))
            for name, value in zip(freevar_names, freevar_values):
                global_vars[name] = value

        return global_vars
