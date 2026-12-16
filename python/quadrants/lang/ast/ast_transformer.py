# type: ignore

import ast
import collections.abc
import dataclasses
import enum
import itertools
import math
import platform
import warnings
from ast import unparse
from typing import Any, Generator, Sequence, Type, TypeAlias

import numpy as np

from quadrants._lib import core as _qd_core
from quadrants.lang import exception, expr, impl, matrix, mesh
from quadrants.lang import ops as qd_ops
from quadrants.lang._frozen_data_oriented_attributes import (
    freeze_data_oriented_attribute,
)
from quadrants.lang._ndrange import _Ndrange
from quadrants.lang._qd_tuple import Tuple as QdTuple
from quadrants.lang._runtime_typing.dataclass_in_data_oriented import (
    reject_dataclass_member_if_not_discovered,
)
from quadrants.lang._runtime_typing.types import DeferredMemberType
from quadrants.lang._unpacked import _UnpackedVectorRef
from quadrants.lang.ast.ast_transformer_utils import (
    Builder,
    FuncCompilePassContext,
    LoopStatus,
    ReturnStatus,
    get_decorator,
    resolve_bound_member,
)
from quadrants.lang.ast.ast_transformers import graph_api
from quadrants.lang.ast.ast_transformers.call_transformer import CallTransformer
from quadrants.lang.ast.ast_transformers.checkpoint_transformer import (
    CheckpointTransformer,
)
from quadrants.lang.ast.ast_transformers.function_def_transformer import (
    FunctionDefTransformer,
)
from quadrants.lang.ast.ast_transformers.graph_parallel_transformer import (
    GraphParallelTransformer,
)
from quadrants.lang.ast.ast_transformers.runtime_tuple_transform import build_tuple_for
from quadrants.lang.exception import (
    QuadrantsIndexError,
    QuadrantsRuntimeTypeError,
    QuadrantsSyntaxError,
    QuadrantsTypeError,
    handle_exception_from_cpp,
)
from quadrants.lang.expr import Expr, make_expr_group
from quadrants.lang.field import Field
from quadrants.lang.matrix import Matrix, MatrixType
from quadrants.lang.snode import append, deactivate, length
from quadrants.lang.struct import Struct, StructType
from quadrants.lang.util import is_data_oriented, is_dataclass_instance
from quadrants.lang.util import (
    is_from_quadrants_module as _is_from_quadrants_module,
)
from quadrants.lang.util import (
    is_quadrants_internal_file as _is_quadrants_internal_file,
)
from quadrants.types import primitive_types
from quadrants.types.utils import is_integral

AutodiffMode = _qd_core.AutodiffMode

_LayoutIndex: TypeAlias = (
    int | np.integer | np.ndarray | Expr | Matrix | slice | None | list["_LayoutIndex"] | tuple["_LayoutIndex", ...]
)


def reshape_list(flat_list: list[Any], target_shape: Sequence[int]) -> list[Any]:
    if len(target_shape) < 2:
        return flat_list

    curr_list = []
    dim = target_shape[-1]
    for i, elem in enumerate(flat_list):
        if i % dim == 0:
            curr_list.append([])
        curr_list[-1].append(elem)

    return reshape_list(curr_list, target_shape[:-1])


def boundary_type_cast_warning(expression: Expr) -> None:
    expr_dtype = expression.ptr.get_rvalue_type()
    if not is_integral(expr_dtype) or expr_dtype in [
        primitive_types.i64,
        primitive_types.u64,
        primitive_types.u32,
    ]:
        warnings.warn(
            f"Casting range_for boundary values from {expr_dtype} to i32, which may cause numerical issues",
            Warning,
        )


class ASTTransformer(Builder):
    @staticmethod
    def _reject_captured_tuple(value: Any, is_captured: bool) -> None:
        if isinstance(value, QdTuple) and is_captured:
            raise QuadrantsSyntaxError(
                "Captured qd.Tuple values are unsupported. Pass the tuple as a kernel argument instead."
            )

    @staticmethod
    def build_Name(ctx: FuncCompilePassContext, node: ast.Name):
        # Seed the argument path that `build_Attribute` extends and records in pruning.
        if node.id in ctx.kernel_args or node.id in ctx.fn_param_names:
            node._qd_arg_path = (node.id,)  # type: ignore[attr-defined]
        else:
            node._qd_arg_path = None  # type: ignore[attr-defined]
        node.violates_pure, node.ptr, node.violates_pure_reason = ctx.get_var_by_name(node.id)
        ASTTransformer._reject_captured_tuple(node.ptr, node.violates_pure)
        if ctx.data_oriented_arg_path_by_id is not None and is_data_oriented(node.ptr):
            # Store a known argument path, or recover it by object identity when this name is a local alias.
            # For non-captured aliases such as `local = sim.config`, the right-hand side is processed first,
            # recording `sim.config` before any subsequent use of `local` needs to recover that path.
            if node._qd_arg_path is not None:  # type: ignore[attr-defined]
                ctx.data_oriented_arg_path_by_id[id(node.ptr)] = (node.ptr, node._qd_arg_path)  # type: ignore[attr-defined]
            elif (entry := ctx.data_oriented_arg_path_by_id.get(id(node.ptr))) is not None:
                node._qd_arg_path = entry[1]  # type: ignore[attr-defined]
        ctx.validate_dataclass_is_kernel_argument(node.ptr)
        node.ptr = ASTTransformer._promote_ndarray_if_declared(ctx, node.ptr)
        if isinstance(node, (ast.stmt, ast.expr)) and isinstance(node.ptr, Expr):
            node.ptr.dbg_info = _qd_core.DebugInfo(ctx.memoized_get_formatted_location_with_source_context(node))
            node.ptr.ptr.set_dbg_info(node.ptr.dbg_info)
        # ``qd.static`` is intentionally NOT a purity escape hatch: a captured module global is still flagged inside
        # a static scope, since its value never enters the fastcache key regardless of static wrapping.
        if ctx.is_pure and node.violates_pure:
            # ``str`` is included alongside the numeric/``Field`` types: a captured string only affects a kernel through
            # compile-time ``qd.static`` branches, and its value never enters the fastcache key, so it is cache-unsafe
            # in exactly the same way as a captured int/float.
            if isinstance(node.ptr, (float, int, str, Field)):
                if not _is_quadrants_internal_file(ctx.file):
                    message = f"[PURE.VIOLATION] WARNING: Accessing global variable {node.id} {type(node.ptr)} {node.violates_pure_reason}"
                    # Transition period: violations inside a ``qd.static`` scope only warn instead of raising, giving
                    # downstream code time to migrate such constants to kernel params. ``UPPERCASE`` names also warn.
                    if node.id.upper() == node.id or ctx.is_in_static_scope():
                        warnings.warn(message)
                    else:
                        raise exception.QuadrantsCompilationError(message)
        if isinstance(node.ptr, Generator):
            raise ValueError("Cannot store generators in variables, inside kernels or functions")
        return node.ptr

    @staticmethod
    def build_AnnAssign(ctx: FuncCompilePassContext, node: ast.AnnAssign):
        build_stmt(ctx, node.value)
        build_stmt(ctx, node.annotation)

        is_static_assign = isinstance(node.value, ast.Call) and node.value.func.ptr is impl.static

        node.ptr = ASTTransformer.build_assign_annotated(
            ctx, node.target, node.value.ptr, is_static_assign, node.annotation.ptr
        )
        return node.ptr

    @staticmethod
    def build_assign_annotated(
        ctx: FuncCompilePassContext,
        target: ast.Name,
        value,
        is_static_assign: bool,
        annotation: Type,
    ):
        """Build an annotated assignment like this: target: annotation = value.

        Args:
           ctx (ast_builder_utils.BuilderContext): The builder context.
           target (ast.Name): A variable name. `target.id` holds the name as a string.
           annotation: A type we hope to assign to the target
           value: A node representing the value.
           is_static_assign: A boolean value indicating whether this is a static assignment
        """
        is_local = isinstance(target, ast.Name)
        if is_local and target.id in ctx.kernel_args:
            raise QuadrantsSyntaxError(
                f'Kernel argument "{target.id}" is immutable in the kernel. '
                f"If you want to change its value, please create a new variable."
            )
        anno = impl.expr_init(annotation)
        if is_static_assign:
            raise QuadrantsSyntaxError("Static assign cannot be used on annotated assignment")
        if is_local and not ctx.is_var_declared(target.id):
            var = qd_ops.cast(value, anno)
            var = impl.expr_init(var)
            ctx.create_variable(target.id, var)
        else:
            var = build_stmt(ctx, target)
            if var.ptr.get_rvalue_type() != anno:
                raise QuadrantsSyntaxError("Static assign cannot have type overloading")
            var._assign(value)
        return var

    @staticmethod
    def build_Assign(ctx: FuncCompilePassContext, node: ast.Assign) -> None:
        build_stmt(ctx, node.value)
        is_static_assign = isinstance(node.value, ast.Call) and node.value.func.ptr is impl.static

        # Keep all generated assign statements and compose single one at last. The variable is introduced to support
        # chained assignments. Ref https://github.com/taichi-dev/taichi/issues/2659.
        values = node.value.ptr if is_static_assign else impl.expr_init(node.value.ptr)

        for node_target in node.targets:
            ASTTransformer.build_assign_unpack(ctx, node_target, values, is_static_assign)
        return None

    @staticmethod
    def build_assign_unpack(
        ctx: FuncCompilePassContext,
        node_target: list | ast.Tuple,
        values,
        is_static_assign: bool,
    ):
        """Build the unpack assignments like this: (target1, target2) = (value1, value2).
        The function should be called only if the node target is a tuple.

        Args:
            ctx (ast_builder_utils.BuilderContext): The builder context.
            node_target (ast.Tuple): A list or tuple object. `node_target.elts` holds a
            list of nodes representing the elements.
            values: A node/list representing the values.
            is_static_assign: A boolean value indicating whether this is a static assignment
        """
        if not isinstance(node_target, ast.Tuple):
            return ASTTransformer.build_assign_basic(ctx, node_target, values, is_static_assign)
        targets = node_target.elts

        if isinstance(values, matrix.Matrix):
            if not values.m == 1:
                raise ValueError("Matrices with more than one columns cannot be unpacked")
            values = values._members

        # Unpack: a, b, c = qd.Vector([1., 2., 3.])
        if isinstance(values, impl.Expr) and values.ptr.is_tensor():
            if len(values.get_shape()) > 1:
                raise ValueError("Matrices with more than one columns cannot be unpacked")

            values = ctx.ast_builder.expand_exprs([values.ptr])
            if len(values) == 1:
                values = values[0]

        if isinstance(values, impl.Expr) and values.ptr.is_struct():
            values = ctx.ast_builder.expand_exprs([values.ptr])
            if len(values) == 1:
                values = values[0]

        if not isinstance(values, collections.abc.Sequence):
            raise QuadrantsSyntaxError(f"Cannot unpack type: {type(values)}")

        if len(values) != len(targets):
            raise QuadrantsSyntaxError("The number of targets is not equal to value length")

        for i, target in enumerate(targets):
            ASTTransformer.build_assign_basic(ctx, target, values[i], is_static_assign)

        return None

    @staticmethod
    def build_assign_basic(ctx: FuncCompilePassContext, target: ast.Name, value, is_static_assign: bool):
        """Build basic assignment like this: target = value.

        Args:
           ctx (ast_builder_utils.BuilderContext): The builder context.
           target (ast.Name): A variable name. `target.id` holds the name as
           a string.
           value: A node representing the value.
           is_static_assign: A boolean value indicating whether this is a static assignment
        """
        is_local = isinstance(target, ast.Name)
        if is_local and target.id in ctx.kernel_args:
            raise QuadrantsSyntaxError(
                f'Kernel argument "{target.id}" is immutable in the kernel. '
                f"If you want to change its value, please create a new variable."
            )
        if is_static_assign:
            if not is_local:
                raise QuadrantsSyntaxError("Static assign cannot be used on elements in arrays")
            ctx.create_variable(target.id, value)
            var = value
        elif is_local and not ctx.is_var_declared(target.id):
            var = impl.expr_init(value)
            ctx.create_variable(target.id, var)
        else:
            var = build_stmt(ctx, target)
            try:
                var._assign(value)
            except AttributeError:
                raise QuadrantsSyntaxError(
                    f"Variable '{unparse(target).strip()}' cannot be assigned. Maybe it is not a Quadrants object?"
                )
        return var

    @staticmethod
    def build_NamedExpr(ctx: FuncCompilePassContext, node: ast.NamedExpr):
        build_stmt(ctx, node.value)
        is_static_assign = isinstance(node.value, ast.Call) and node.value.func.ptr is impl.static
        node.ptr = ASTTransformer.build_assign_basic(ctx, node.target, node.value.ptr, is_static_assign)
        return node.ptr

    @staticmethod
    def is_python_tuple(node: Any) -> bool:
        # Recognize Python index syntax such as array[i, j] and its evaluated tuple value.
        if isinstance(node, ast.Tuple):
            return True

        index = node.value.ptr if isinstance(node, ast.Index) else node.ptr
        return isinstance(index, tuple)

    @staticmethod
    def is_qd_tuple(node: Any) -> bool:
        # Recognize index components supplied through the user-facing qd.Tuple wrapper.
        index = node.value.ptr if isinstance(node, ast.Index) else node.ptr
        return isinstance(index, QdTuple)

    @staticmethod
    def _unpack_layout_vector_index(ast_builder: _qd_core.ASTBuilder | None, index: _LayoutIndex) -> list[_LayoutIndex]:
        """Unpack Python lists, tuples, single-column Matrix indices, and rank-1 Expr indices for per-axis layout
        permutation. Otherwise return ``[index]`` unchanged.

        Handles the following forms a single subscript can take inside a kernel:

        - Python ``list`` / ``tuple``, including indices passed through a ``@qd.func``.
        - ``Matrix`` (Python class) indices supplied from Python scope.
        - ``Expr`` with tensor shape ``(N,)`` — produced by ``matrix.make_matrix(loop_indices, ...)`` in
          :func:`build_struct_for` / :func:`build_grouped_ndrange_for`, which is what real kernels see for
          ``for I in qd.grouped(...)``.
        """
        if isinstance(index, (list, tuple)):
            return list(index)
        if isinstance(index, Matrix) and index.m == 1:
            return index.to_list()
        if isinstance(index, expr.Expr) and index.is_tensor():
            shape = index.get_shape()
            if len(shape) == 1:
                return [impl.subscript(ast_builder, index, k) for k in range(shape[0])]
        return [index]

    @staticmethod
    def build_Subscript(ctx: FuncCompilePassContext, node: ast.Subscript):
        build_stmt(ctx, node.value)
        build_stmt(ctx, node.slice)
        # Unpacked-vector group subscript: rewrite ``obj.{group}[k]`` to a direct reference to the synthetic scalar
        # field ``_{group}{k}`` when ``k`` is a python-int. The resolution lives entirely at AST-build time so the
        # runtime IR/PTX is byte-identical to the named-field form. Runtime indices are not supported here -- the user
        # must spell the cascade explicitly.
        if isinstance(node.value.ptr, _UnpackedVectorRef):
            slice_val = node.slice.ptr
            node.ptr = node.value.ptr._qd_field_for(slice_val)
            node.violates_pure = node.value.violates_pure
            if node.violates_pure:
                node.violates_pure_reason = node.value.violates_pure_reason
            return node.ptr
        if not (ASTTransformer.is_python_tuple(node.slice) or ASTTransformer.is_qd_tuple(node.slice)):
            node.slice.ptr = [node.slice.ptr]
        # Tensors layout: a layout-tagged Ndarray or Field with a non-identity ``_qd_layout`` has its canonical indices
        # permuted into physical-storage order before forwarding. ``None`` and identity layouts are handled
        # transparently (no rewrite => byte-identical IR for legacy code).
        #
        # Both backends use the same attribute name (``_qd_layout``) and the same storage contract: the underlying
        # buffer is allocated at the permuted physical shape (``[shape[a] for a in layout]``) with natural axis order,
        # and the rewrite here translates each user-supplied canonical index tuple ``(i0, ..., i_{N-1})`` into
        # ``(i_{layout[0]}, ..., i_{layout[N-1]})`` — the physical index tuple that the flat rank-N SNode / Ndarray
        # expects.
        #
        # Two indexing forms must be permuted:
        # 1. Multi-arg subscript ``x[i, j, ...]``: ``node.slice.ptr`` is already a list of N scalars; permute by axis.
        # 2. Single-sequence subscript ``x[I]`` where I is a list, tuple, or vector coming from ``qd.grouped(...)``:
        #    unpack into N scalars first, then permute. Without this, ``x[I]`` writes at canonical indices into the
        #    permuted physical buffer, potentially going out of bounds.
        layout = getattr(node.value.ptr, "_qd_layout", None)
        if layout is not None:
            if len(node.slice.ptr) == 1:
                node.slice.ptr = ASTTransformer._unpack_layout_vector_index(ctx.ast_builder, node.slice.ptr[0])
            if len(node.slice.ptr) == len(layout):
                node.slice.ptr = [node.slice.ptr[axis] for axis in layout]
        node.ptr = impl.subscript(ctx.ast_builder, node.value.ptr, *node.slice.ptr)
        node.ptr = ASTTransformer._promote_ndarray_if_declared(ctx, node.ptr)
        if ctx.data_oriented_arg_path_by_id is not None and is_data_oriented(node.ptr):
            entry = ctx.data_oriented_arg_path_by_id.get(id(node.ptr))
            if entry is not None:
                node._qd_arg_path = entry[1]  # type: ignore[attr-defined]
        ASTTransformer._reject_captured_tuple(node.ptr, node.value.violates_pure)
        ctx.validate_dataclass_is_kernel_argument(node.ptr)
        node.violates_pure = node.value.violates_pure
        if node.violates_pure:
            node.violates_pure_reason = node.value.violates_pure_reason
        return node.ptr

    @staticmethod
    def build_Slice(ctx: FuncCompilePassContext, node: ast.Slice):
        if node.lower is not None:
            build_stmt(ctx, node.lower)
        if node.upper is not None:
            build_stmt(ctx, node.upper)
        if node.step is not None:
            build_stmt(ctx, node.step)

        node.ptr = slice(
            node.lower.ptr if node.lower else None,
            node.upper.ptr if node.upper else None,
            node.step.ptr if node.step else None,
        )
        return node.ptr

    @staticmethod
    def build_ExtSlice(ctx: FuncCompilePassContext, node: ast.ExtSlice):
        build_stmts(ctx, node.dims)
        node.ptr = tuple(dim.ptr for dim in node.dims)
        return node.ptr

    @staticmethod
    def build_Tuple(ctx: FuncCompilePassContext, node: ast.Tuple):
        build_stmts(ctx, node.elts)
        node.ptr = tuple(elt.ptr for elt in node.elts)
        return node.ptr

    @staticmethod
    def build_List(ctx: FuncCompilePassContext, node: ast.List):
        build_stmts(ctx, node.elts)
        reason = []
        for elt in node.elts:
            if elt.violates_pure:
                node.violates_pure = True
                reason.append("list member violates pure " + str(elt))
        node.ptr = [elt.ptr for elt in node.elts]
        node.violates_pure_reason = "\n".join(reason) if reason else None
        return node.ptr

    @staticmethod
    def build_Dict(ctx: FuncCompilePassContext, node: ast.Dict):
        dic = {}
        for key, value in zip(node.keys, node.values):
            if key is None:
                dic.update(build_stmt(ctx, value))
            else:
                dic[build_stmt(ctx, key)] = build_stmt(ctx, value)
        node.ptr = dic
        return node.ptr

    @staticmethod
    def process_listcomp(ctx: FuncCompilePassContext, node, result) -> None:
        result.append(build_stmt(ctx, node.elt))

    @staticmethod
    def process_dictcomp(ctx: FuncCompilePassContext, node, result) -> None:
        key = build_stmt(ctx, node.key)
        value = build_stmt(ctx, node.value)
        result[key] = value

    @staticmethod
    def process_generators(ctx: FuncCompilePassContext, node: ast.GeneratorExp, now_comp, func, result):
        if now_comp >= len(node.generators):
            return func(ctx, node, result)
        with ctx.static_scope_guard():
            _iter = build_stmt(ctx, node.generators[now_comp].iter)

        if isinstance(_iter, impl.Expr) and _iter.ptr.is_tensor():
            shape = _iter.ptr.get_shape()
            flattened = [Expr(x) for x in ctx.ast_builder.expand_exprs([_iter.ptr])]
            _iter = reshape_list(flattened, shape)

        for value in _iter:
            with ctx.variable_scope_guard():
                ASTTransformer.build_assign_unpack(ctx, node.generators[now_comp].target, value, True)
                with ctx.static_scope_guard():
                    build_stmts(ctx, node.generators[now_comp].ifs)
                ASTTransformer.process_ifs(ctx, node, now_comp, 0, func, result)
        return None

    @staticmethod
    def process_ifs(ctx: FuncCompilePassContext, node: ast.If, now_comp, now_if, func, result):
        if now_if >= len(node.generators[now_comp].ifs):
            return ASTTransformer.process_generators(ctx, node, now_comp + 1, func, result)
        cond = node.generators[now_comp].ifs[now_if].ptr
        if cond:
            ASTTransformer.process_ifs(ctx, node, now_comp, now_if + 1, func, result)

        return None

    @staticmethod
    def build_ListComp(ctx: FuncCompilePassContext, node: ast.ListComp):
        result = []
        ASTTransformer.process_generators(ctx, node, 0, ASTTransformer.process_listcomp, result)
        node.ptr = result
        return node.ptr

    @staticmethod
    def build_DictComp(ctx: FuncCompilePassContext, node: ast.DictComp):
        result = {}
        ASTTransformer.process_generators(ctx, node, 0, ASTTransformer.process_dictcomp, result)
        node.ptr = result
        return node.ptr

    @staticmethod
    def build_Index(ctx: FuncCompilePassContext, node: ast.Index):
        node.ptr = build_stmt(ctx, node.value)
        return node.ptr

    @staticmethod
    def build_Constant(ctx: FuncCompilePassContext, node: ast.Constant):
        node.ptr = node.value
        return node.ptr

    @staticmethod
    def build_keyword(ctx: FuncCompilePassContext, node: ast.keyword):
        build_stmt(ctx, node.value)
        if node.arg is None:
            node.ptr = node.value.ptr
        else:
            node.ptr = {node.arg: node.value.ptr}
        return node.ptr

    @staticmethod
    def build_Starred(ctx: FuncCompilePassContext, node: ast.Starred):
        node.ptr = build_stmt(ctx, node.value)
        return node.ptr

    @staticmethod
    def build_FormattedValue(ctx: FuncCompilePassContext, node: ast.FormattedValue):
        node.ptr = build_stmt(ctx, node.value)
        if node.format_spec is None or len(node.format_spec.values) == 0:
            return node.ptr
        values = node.format_spec.values
        assert len(values) == 1
        format_str = values[0].value
        assert format_str is not None
        # distinguished from normal list
        return ["__qd_fmt_value__", node.ptr, format_str]

    @staticmethod
    def build_JoinedStr(ctx: FuncCompilePassContext, node: ast.JoinedStr):
        str_spec = ""
        args = []
        for sub_node in node.values:
            if isinstance(sub_node, ast.FormattedValue):
                str_spec += "{}"
                args.append(build_stmt(ctx, sub_node))
            elif isinstance(sub_node, ast.Constant):
                str_spec += sub_node.value
            else:
                raise QuadrantsSyntaxError("Invalid value for fstring.")

        args.insert(0, str_spec)
        node.ptr = impl.qd_format(*args)
        return node.ptr

    @staticmethod
    def build_Call(ctx: FuncCompilePassContext, node: ast.Call) -> Any | None:
        return_value = CallTransformer.build_Call(ctx, node, build_stmt, build_stmts)
        if is_dataclass_instance(return_value) or is_data_oriented(return_value):
            raise exception.QuadrantsRuntimeTypeError(
                "Calls returning Python dataclass or data-oriented instances are unsupported inside kernels. "
                "Create these objects in Python and pass them as kernel arguments or through stored attributes."
            )
        return return_value

    @staticmethod
    def build_FunctionDef(ctx: FuncCompilePassContext, node: ast.FunctionDef) -> None:
        FunctionDefTransformer.build_FunctionDef(ctx, node, build_stmts)

    @staticmethod
    def build_Return(ctx: FuncCompilePassContext, node: ast.Return) -> None:
        if not ctx.is_real_function:
            if ctx.is_in_non_static_control_flow():
                raise QuadrantsSyntaxError("Return inside non-static if/for is not supported")
        if node.value is not None:
            build_stmt(ctx, node.value)
        if node.value is None or node.value.ptr is None:
            if not ctx.is_real_function:
                ctx.returned = ReturnStatus.ReturnedVoid
            return None
        if ctx.is_kernel or ctx.is_real_function:
            # TODO: check if it's at the end of a kernel, throw QuadrantsSyntaxError if not
            if ctx.func.return_type is None:
                raise QuadrantsSyntaxError(
                    f'A {"kernel" if ctx.is_kernel else "function"} '
                    "with a return value must be annotated "
                    "with a return type, e.g. def func() -> qd.f32"
                )
            return_exprs = []
            if len(ctx.func.return_type) == 1:
                node.value.ptr = [node.value.ptr]
            assert len(ctx.func.return_type) == len(node.value.ptr)
            for return_type, ptr in zip(ctx.func.return_type, node.value.ptr):
                if id(return_type) in primitive_types.type_ids:
                    if isinstance(ptr, Expr):
                        if ptr.is_tensor() or ptr.is_struct() or ptr.element_type() not in primitive_types.all_types:
                            raise QuadrantsRuntimeTypeError.get_ret(str(return_type), ptr)
                    elif not isinstance(ptr, (float, int, np.floating, np.integer)):
                        raise QuadrantsRuntimeTypeError.get_ret(str(return_type), ptr)
                    return_exprs += [qd_ops.cast(expr.Expr(ptr), return_type).ptr]
                elif isinstance(return_type, MatrixType):
                    values = ptr
                    if isinstance(values, Matrix):
                        if values.ndim != ctx.func.return_type.ndim:
                            raise QuadrantsRuntimeTypeError(
                                f"Return matrix ndim mismatch, expecting={return_type.ndim}, got={values.ndim}."
                            )
                        elif return_type.get_shape() != values.get_shape():
                            raise QuadrantsRuntimeTypeError(
                                f"Return matrix shape mismatch, expecting={return_type.get_shape()}, got={values.get_shape()}."
                            )
                        values = (
                            itertools.chain.from_iterable(values.to_list())
                            if values.ndim == 1
                            else iter(values.to_list())
                        )
                    elif isinstance(values, Expr):
                        if not values.is_tensor():
                            raise QuadrantsRuntimeTypeError.get_ret(return_type.to_string(), ptr)
                        elif (
                            return_type.dtype in primitive_types.real_types
                            and not values.element_type() in primitive_types.all_types
                        ):
                            raise QuadrantsRuntimeTypeError.get_ret(
                                return_type.dtype.to_string(), values.element_type()
                            )
                        elif (
                            return_type.dtype in primitive_types.integer_types
                            and not values.element_type() in primitive_types.integer_types
                        ):
                            raise QuadrantsRuntimeTypeError.get_ret(
                                return_type.dtype.to_string(), values.element_type()
                            )
                        elif len(values.get_shape()) != return_type.ndim:
                            raise QuadrantsRuntimeTypeError(
                                f"Return matrix ndim mismatch, expecting={return_type.ndim}, got={len(values.get_shape())}."
                            )
                        elif return_type.get_shape() != values.get_shape():
                            raise QuadrantsRuntimeTypeError(
                                f"Return matrix shape mismatch, expecting={return_type.get_shape()}, got={values.get_shape()}."
                            )
                        values = [values]
                    else:
                        np_array = np.array(values)
                        dt, shape, ndim = np_array.dtype, np_array.shape, np_array.ndim
                        if return_type.dtype in primitive_types.real_types and dt not in (
                            float,
                            int,
                            np.floating,
                            np.integer,
                        ):
                            raise QuadrantsRuntimeTypeError.get_ret(return_type.dtype.to_string(), dt)
                        elif return_type.dtype in primitive_types.integer_types and dt not in (int, np.integer):
                            raise QuadrantsRuntimeTypeError.get_ret(return_type.dtype.to_string(), dt)
                        elif ndim != return_type.ndim:
                            raise QuadrantsRuntimeTypeError(
                                f"Return matrix ndim mismatch, expecting={return_type.ndim}, got={ndim}."
                            )
                        elif return_type.get_shape() != shape:
                            raise QuadrantsRuntimeTypeError(
                                f"Return matrix shape mismatch, expecting={return_type.get_shape()}, got={shape}."
                            )
                        values = [values]
                    return_exprs += [qd_ops.cast(exp, return_type.dtype) for exp in values]
                elif isinstance(return_type, StructType):
                    if not isinstance(ptr, Struct) or not isinstance(ptr, return_type):
                        raise QuadrantsRuntimeTypeError.get_ret(str(return_type), ptr)
                    values = ptr
                    assert isinstance(values, Struct)
                    return_exprs += expr._get_flattened_ptrs(values)
                else:
                    raise QuadrantsSyntaxError("The return type is not supported now!")
            ctx.ast_builder.create_kernel_exprgroup_return(
                expr.make_expr_group(return_exprs),
                _qd_core.DebugInfo(ctx.memoized_get_formatted_location_with_source_context(node)),
            )
        else:
            ctx.return_data = node.value.ptr
            if ctx.func.return_type is not None:
                if len(ctx.func.return_type) == 1:
                    ctx.return_data = [ctx.return_data]
                for i, return_type in enumerate(ctx.func.return_type):
                    if id(return_type) in primitive_types.type_ids:
                        ctx.return_data[i] = qd_ops.cast(ctx.return_data[i], return_type)
                if len(ctx.func.return_type) == 1:
                    ctx.return_data = ctx.return_data[0]
        if not ctx.is_real_function:
            ctx.returned = ReturnStatus.ReturnedValue
        return None

    @staticmethod
    def build_Module(ctx: FuncCompilePassContext, node: ast.Module) -> None:
        with ctx.variable_scope_guard():
            # Do NOT use |build_stmts| which inserts 'del' statements to the
            # end and deletes parameters passed into the module
            for stmt in node.body:
                build_stmt(ctx, stmt)
        return None

    @staticmethod
    def build_attribute_if_is_dynamic_snode_method(ctx: FuncCompilePassContext, node) -> bool:
        is_subscript = isinstance(node.value, ast.Subscript)
        names = ("append", "deactivate", "length")
        if node.attr not in names:
            return False
        if is_subscript:
            x = node.value.value.ptr
            indices = node.value.slice.ptr
        else:
            x = node.value.ptr
            indices = []
        if not isinstance(x, Field):
            return False
        if not x.parent().ptr.type == _qd_core.SNodeType.dynamic:
            return False
        field_dim = x.snode.ptr.num_active_indices()
        indices_expr_group = make_expr_group(*indices)
        index_dim = indices_expr_group.size()
        if field_dim != index_dim + 1:
            return False
        if node.attr == "append":
            node.ptr = lambda val: append(x.parent(), indices, val)
        elif node.attr == "deactivate":
            node.ptr = lambda: deactivate(x.parent(), indices)
        else:
            node.ptr = lambda: length(x.parent(), indices)
        return True

    @staticmethod
    def _promote_ndarray_if_declared(ctx: FuncCompilePassContext, value: Any) -> Any:
        """If *value* is a bare ``Ndarray`` that was pre-declared as a kernel arg (in ``_predeclare_struct_ndarrays``),
        return the ``AnyArray`` proxy from the cache. Otherwise return *value* unchanged.

        Also records the source ndarray id in ``pruning.used_struct_ndarray_ids`` on the non-enforcing first pass, so
        that the enforcing pass can skip ndarrays the kernel never accesses. An already-promoted ``AnyArray`` (tagged
        with ``_qd_source_ndarray_id``) counts too: that is how accesses inside an inlined ``@qd.func`` body arrive.
        """
        from quadrants.lang._ndarray import Ndarray  # pylint: disable=C0415

        pruning = ctx.kernel_compile_context.pruning
        # Same gate as ``build_Name``'s mark_used: the callee body's own accesses are what count, not the synthetic
        # per-leaf expansion of a ``@qd.func`` call's arguments.
        should_mark = not pruning.enforcing and not ctx.expanding_dataclass_call_parameters
        if isinstance(value, Ndarray):
            cache = ctx.kernel_compile_context.current_pass.ndarray_to_any_array
            key = id(value)
            arr = cache.get(key)
            if arr is not None:
                if should_mark:
                    pruning.used_struct_ndarray_ids.add(key)
                return arr
            return value
        if should_mark:
            src_id = getattr(value, "_qd_source_ndarray_id", None)
            if src_id is not None:
                pruning.used_struct_ndarray_ids.add(src_id)
        return value

    @staticmethod
    def build_Attribute(ctx: FuncCompilePassContext, node: ast.Attribute):
        # There are two valid cases for the methods of Dynamic SNode:
        #
        # 1. x[i, j].append (where the dimension of the field (3 in this case) is equal to one plus the number of the
        # indices (2 in this case) )
        #
        # 2. x.append (where the dimension of the field is one, equal to x[()].append)
        #
        # For the first case, the AST (simplified) is like node = Attribute(value=Subscript(value=x, slice=[i, j]),
        # attr="append"), when we build_stmt(node.value)(build the expression of the Subscript i.e. x[i, j]),
        # it should build the expression of node.value.value (i.e. x) and node.value.slice (i.e. [i, j]), and raise a
        # QuadrantsIndexError because the dimension of the field is not equal to the number of the indices. Therefore,
        # when we meet the error, we can detect whether it is a method of Dynamic SNode and build the expression if
        # it is by calling build_attribute_if_is_dynamic_snode_method. If we find that it is not a method of Dynamic
        # SNode, we raise the error again.
        #
        # For the second case, the AST (simplified) is like node = Attribute(value=x, attr="append"), and it does not
        # raise error when we build_stmt(node.value). Therefore, when we do not meet the error, we can also detect
        # whether it is a method of Dynamic SNode and build the expression if it is by calling
        # build_attribute_if_is_dynamic_snode_method. If we find that it is not a method of Dynamic SNode,
        # we continue to process it as a normal attribute node.
        try:
            build_stmt(ctx, node.value)
        except Exception as e:
            e = handle_exception_from_cpp(e)
            if isinstance(e, QuadrantsIndexError):
                node.value.ptr = None
                if ASTTransformer.build_attribute_if_is_dynamic_snode_method(ctx, node):
                    return node.ptr
            raise e

        if ASTTransformer.build_attribute_if_is_dynamic_snode_method(ctx, node):
            return node.ptr

        if isinstance(node.value.ptr, Expr) and not hasattr(node.value.ptr, node.attr):
            if node.attr in Matrix._swizzle_to_keygroup:
                keygroup = Matrix._swizzle_to_keygroup[node.attr]
                Matrix._keygroup_to_checker[keygroup](node.value.ptr, node.attr)
                attr_len = len(node.attr)
                if attr_len == 1:
                    node.ptr = Expr(
                        impl.get_runtime()
                        .compiling_callable.ast_builder()
                        .expr_subscript(
                            node.value.ptr.ptr,
                            make_expr_group(keygroup.index(node.attr)),
                            _qd_core.DebugInfo(impl.get_runtime().get_current_src_info()),
                        )
                    )
                else:
                    node.ptr = Expr(
                        _qd_core.subscript_with_multiple_indices(
                            node.value.ptr.ptr,
                            [make_expr_group(keygroup.index(ch)) for ch in node.attr],
                            (attr_len,),
                            _qd_core.DebugInfo(impl.get_runtime().get_current_src_info()),
                        )
                    )
            else:
                from quadrants.lang import (  # pylint: disable=C0415
                    matrix_ops as tensor_ops,
                )

                node.ptr = getattr(tensor_ops, node.attr)
                setattr(node, "caller", node.value.ptr)
        elif dataclasses.is_dataclass(node.value.ptr):
            schema_entry = ctx.kernel_compile_context.current_pass.runtime_schema_by_id.get(id(node.value.ptr))
            assert schema_entry is not None
            schema, path = schema_entry
            field = schema.__dataclass_fields__.get(node.attr)
            if field is not None and isinstance(field.type, DeferredMemberType):
                field.type.bind(f"{path}.{node.attr}").raise_invalid_member_exception()

            if is_data_oriented(node.value.ptr):
                raise exception.QuadrantsRuntimeTypeError(
                    "A class cannot be both a Python dataclass and data-oriented."
                )
            lifted = resolve_bound_member(ctx, node.value.ptr, node)
            node.ptr = lifted if lifted is not None else getattr(node.value.ptr, node.attr)
            if is_data_oriented(node.ptr):
                raise exception.QuadrantsRuntimeTypeError(
                    "Data-oriented objects inside Python dataclass fields are unsupported. "
                    "Store the dataclass on the data-oriented object instead."
                )
            if lifted is not None:
                return node.ptr

            reject_dataclass_member_if_not_discovered(
                node.value.ptr,
                node.attr,
                node.ptr,
                ctx.kernel_compile_context.current_pass.discovered_outer_dataclass_parent_id_attribute_name_pair_set,
            )
            from quadrants._tensor_wrapper import (  # pylint: disable=C0415
                Tensor as _TensorClass,
            )

            if isinstance(node.ptr, _TensorClass):
                node.ptr = node.ptr._unwrap()
            node.ptr = ASTTransformer._promote_ndarray_if_declared(ctx, node.ptr)
        else:
            # Unpacked-vector group access on a ``@qd.dataclass`` Struct expression. Returns a transient
            # ``_UnpackedVectorRef`` that ``build_Subscript`` (or its assignment-LHS sibling) resolves to a direct field
            # reference. The lookup is by-name on ``_qd_unpacked_groups``, which ``StructType.__call__`` attaches to
            # every Struct instance whose type declared at least one vector field with ``unpacked=True``. Tested in
            # ``test_unpacked.py``.
            groups = getattr(node.value.ptr, "_qd_unpacked_groups", None)
            if groups and node.attr in groups:
                count, dtype, naming_fn = groups[node.attr]
                node.ptr = _UnpackedVectorRef(node.value.ptr, node.attr, count, dtype, naming_fn)
                return node.ptr
            lifted = resolve_bound_member(ctx, node.value.ptr, node)
            if lifted is not None:
                node.ptr = lifted
                return node.ptr
            node.ptr = getattr(node.value.ptr, node.attr)
            ASTTransformer._reject_captured_tuple(node.ptr, node.value.violates_pure)
            if isinstance(node.ptr, QdTuple) and is_data_oriented(node.value.ptr):
                raise exception.QuadrantsRuntimeTypeError(
                    f"Cannot read qd.Tuple member {node.attr!r} through a data-oriented object inside a kernel. "
                    "Pass the qd.Tuple directly as a kernel argument instead."
                )

            if ctx.kernel_compile_context.pruning.enforcing and is_data_oriented(node.value.ptr):
                freeze_data_oriented_attribute(node.value.ptr, node.attr)
            reject_dataclass_member_if_not_discovered(
                node.value.ptr,
                node.attr,
                node.ptr,
                ctx.kernel_compile_context.current_pass.discovered_outer_dataclass_parent_id_attribute_name_pair_set,
            )
            # ``qd.Tensor`` wrappers reached via attribute access on a ``@qd.data_oriented`` struct field at AST-build
            # time. The IR layer downstream (``build_Subscript`` -> ``impl.subscript``) only knows about ``Ndarray`` /
            # ``Field`` / ``Expr``; the wrapper is host-side. Unwrap here so ``state.a[i, j]`` inside a kernel body
            # resolves to the bare impl. Top-level wrapper args (``def k(x: qd.Tensor)``) are unwrapped earlier in
            # ``Kernel.__call__``; this handles the in-struct case.
            from quadrants._tensor_wrapper import (  # pylint: disable=C0415
                Tensor as _TensorClass,
            )

            if isinstance(node.ptr, _TensorClass):
                node.ptr = node.ptr._unwrap()
            node.ptr = ASTTransformer._promote_ndarray_if_declared(ctx, node.ptr)
            node.violates_pure = node.value.violates_pure
            if node.violates_pure:
                node.violates_pure_reason = node.value.violates_pure_reason
            # ``qd.static`` is intentionally NOT a purity escape hatch (see ``build_Name``).
            if ctx.is_pure and node.violates_pure:
                # ``str`` included for the same reason as in ``build_Name``: a captured string is cache-unsafe.
                if isinstance(node.ptr, (int, float, str, Field)):
                    violation = True
                    if violation and isinstance(node.ptr, enum.Enum):
                        violation = False
                    if violation and node.value.ptr in [math, np]:
                        violation = False
                    if violation and _is_from_quadrants_module(node.value.ptr):
                        violation = False
                    if violation:
                        message = f"[PURE.VIOLATION] WARNING: Accessing global var {node.attr} from outside function scope within pure kernel {node.value.violates_pure_reason}"
                        # Transition period (see ``build_Name``): ``qd.static`` scope downgrades this to a warning.
                        if node.attr.upper() == node.attr or ctx.is_in_static_scope():
                            warnings.warn(message)
                        else:
                            raise exception.QuadrantsCompilationError(message)
        # Extend the argument-path annotation seeded by `build_Name` (`self` -> `self.x` -> ...) and record it.
        # `Pruning.fold_arg_paths` merges these paths into the kernel's used set once both passes are done.
        parent_path = getattr(node.value, "_qd_arg_path", None)
        if parent_path is not None:
            arg_path = (*parent_path, node.attr)
            node._qd_arg_path = arg_path  # type: ignore[attr-defined]
            if ctx.data_oriented_arg_path_by_id is not None and is_data_oriented(node.ptr):
                ctx.data_oriented_arg_path_by_id[id(node.ptr)] = (node.ptr, arg_path)
            pruning = ctx.kernel_compile_context.pruning
            if not pruning.enforcing and not ctx.expanding_dataclass_call_parameters:
                pruning.mark_arg_path_used(ctx.func.func_id, arg_path)
        else:
            node._qd_arg_path = None  # type: ignore[attr-defined]
        ctx.validate_dataclass_is_kernel_argument(node.ptr)
        return node.ptr

    @staticmethod
    def build_BinOp(ctx: FuncCompilePassContext, node: ast.BinOp):
        build_stmt(ctx, node.left)
        build_stmt(ctx, node.right)
        # pylint: disable-msg=C0415
        from quadrants.lang.matrix_ops import matmul

        op = {
            ast.Add: lambda l, r: l + r,
            ast.Sub: lambda l, r: l - r,
            ast.Mult: lambda l, r: l * r,
            ast.Div: lambda l, r: l / r,
            ast.FloorDiv: lambda l, r: l // r,
            ast.Mod: lambda l, r: l % r,
            ast.Pow: lambda l, r: l**r,
            ast.LShift: lambda l, r: l << r,
            ast.RShift: lambda l, r: l >> r,
            ast.BitOr: lambda l, r: l | r,
            ast.BitXor: lambda l, r: l ^ r,
            ast.BitAnd: lambda l, r: l & r,
            ast.MatMult: matmul,
        }.get(type(node.op))
        try:
            node.ptr = op(node.left.ptr, node.right.ptr)
        except TypeError as e:
            raise QuadrantsTypeError(str(e)) from None
        return node.ptr

    @staticmethod
    def build_AugAssign(ctx: FuncCompilePassContext, node: ast.AugAssign):
        build_stmt(ctx, node.target)
        build_stmt(ctx, node.value)
        if isinstance(node.target, ast.Name) and node.target.id in ctx.kernel_args:
            raise QuadrantsSyntaxError(
                f'Kernel argument "{node.target.id}" is immutable in the kernel. '
                f"If you want to change its value, please create a new variable."
            )
        node.ptr = node.target.ptr._augassign(node.value.ptr, type(node.op).__name__)
        return node.ptr

    @staticmethod
    def build_UnaryOp(ctx: FuncCompilePassContext, node: ast.UnaryOp):
        build_stmt(ctx, node.operand)
        op = {
            ast.UAdd: lambda l: l,
            ast.USub: lambda l: -l,
            ast.Not: qd_ops.logical_not,
            ast.Invert: lambda l: ~l,
        }.get(type(node.op))
        node.ptr = op(node.operand.ptr)
        return node.ptr

    @staticmethod
    def build_bool_op(op):
        def inner(operands):
            if len(operands) == 1:
                return operands[0].ptr
            return op(operands[0].ptr, inner(operands[1:]))

        return inner

    @staticmethod
    def build_static_and(operands):
        for operand in operands:
            if not operand.ptr:
                return operand.ptr
        return operands[-1].ptr

    @staticmethod
    def build_static_or(operands):
        for operand in operands:
            if operand.ptr:
                return operand.ptr
        return operands[-1].ptr

    @staticmethod
    def build_BoolOp(ctx: FuncCompilePassContext, node: ast.BoolOp):
        build_stmts(ctx, node.values)
        if ctx.is_in_static_scope():
            ops = {
                ast.And: ASTTransformer.build_static_and,
                ast.Or: ASTTransformer.build_static_or,
            }
        elif impl.get_runtime().short_circuit_operators:
            ops = {
                ast.And: ASTTransformer.build_bool_op(qd_ops.logical_and),
                ast.Or: ASTTransformer.build_bool_op(qd_ops.logical_or),
            }
        else:
            ops = {
                ast.And: ASTTransformer.build_bool_op(qd_ops.bit_and),
                ast.Or: ASTTransformer.build_bool_op(qd_ops.bit_or),
            }
        op = ops.get(type(node.op))
        node.ptr = op(node.values)
        return node.ptr

    @staticmethod
    def build_Compare(ctx: FuncCompilePassContext, node: ast.Compare):
        build_stmt(ctx, node.left)
        build_stmts(ctx, node.comparators)
        ops = {
            ast.Eq: lambda l, r: l == r,
            ast.NotEq: lambda l, r: l != r,
            ast.Lt: lambda l, r: l < r,
            ast.LtE: lambda l, r: l <= r,
            ast.Gt: lambda l, r: l > r,
            ast.GtE: lambda l, r: l >= r,
        }
        ops_static = {
            ast.In: lambda l, r: l in r,
            ast.NotIn: lambda l, r: l not in r,
            ast.Is: lambda l, r: l is r,
            ast.IsNot: lambda l, r: l is not r,
        }
        if ctx.is_in_static_scope():
            ops = {**ops, **ops_static}
        operands = [node.left.ptr] + [comparator.ptr for comparator in node.comparators]
        operand_nodes = (node.left, *node.comparators)
        val = True
        # node.ops contains one operator for x < 10, two for 0 < x <= 10, and more for longer comparison chains.
        for i, node_op in enumerate(node.ops):
            if not ctx.is_in_static_scope() and isinstance(node_op, (ast.Is, ast.IsNot)):
                name = "is" if isinstance(node_op, ast.Is) else "is not"
                raise QuadrantsSyntaxError(f'Operator "{name}" in non-static scope is not supported.')
            l = operands[i]
            r = operands[i + 1]
            op = ops.get(type(node_op))

            if op is None:
                if type(node_op) in ops_static:
                    raise QuadrantsSyntaxError(f'"{type(node_op).__name__}" is only supported inside `qd.static`.')
                else:
                    raise QuadrantsSyntaxError(f'"{type(node_op).__name__}" is not supported in Quadrants kernels.')
            if isinstance(node_op, (ast.Is, ast.IsNot)):
                name = "is" if isinstance(node_op, ast.Is) else "is not"
                l_node, r_node = operand_nodes[i : i + 2]
                if isinstance(r_node, ast.Constant) and r_node.value is None:
                    template_node = l_node
                    template_side = "left"
                elif isinstance(l_node, ast.Constant) and l_node.value is None:
                    template_node = r_node
                    template_side = "right"
                else:
                    raise QuadrantsSyntaxError(
                        f'Operator "{name}" inside `qd.static` requires comparison against literal `None`.'
                    )

                template_arg_names = {
                    ctx.func._declared_arg_metas[index].name for index in ctx.runtime_template_slot_locations
                }
                is_dataclass_member = isinstance(template_node, ast.Attribute) and is_dataclass_instance(
                    template_node.value.ptr
                )
                if is_dataclass_member:
                    assert id(template_node.value.ptr) in ctx.kernel_compile_context.current_pass.runtime_schema_by_id

                if not is_dataclass_member and (
                    not ctx.is_kernel
                    or not isinstance(template_node, ast.Name)
                    or template_node.id.startswith("__qd_")
                    or any(template_node.id in scope for scope in ctx.local_scopes[1:])
                    or template_node.id not in template_arg_names
                    or template_node.id not in ctx.template_vars
                ):
                    raise QuadrantsSyntaxError(
                        f'Operator "{name}" inside `qd.static` requires a dataclass member or a direct kernel argument '
                        "compared against `None`. Direct arguments must be annotated `qd.Tensor | None`, "
                        "`qd.types.Template | None`, or `qd.types.NDArray[...] | None`."
                    )
                if is_dataclass_member:
                    # The results in l and r are already ready to compare.
                    pass
                elif template_side == "left":
                    l = ctx.template_vars[template_node.id]
                else:
                    r = ctx.template_vars[template_node.id]
            val = qd_ops.logical_and(val, op(l, r))
        if not isinstance(val, (bool, np.bool_)):
            val = qd_ops.cast(val, primitive_types.u1)
        node.ptr = val
        return node.ptr

    @staticmethod
    def get_for_loop_targets(node: ast.Name | ast.Tuple | Any) -> list:
        """
        Returns the list of indices of the for loop |node|.
        See also: https://docs.python.org/3/library/ast.html#ast.For
        """
        if isinstance(node.target, ast.Name):
            return [node.target.id]
        assert isinstance(node.target, ast.Tuple)
        return [name.id for name in node.target.elts]

    @staticmethod
    def build_static_for(ctx: FuncCompilePassContext, node: ast.For, is_grouped: bool, iter_built=False) -> None:
        qd_unroll_limit = impl.get_runtime().unrolling_limit
        if is_grouped:
            assert len(node.iter.args[0].args) == 1
            ndrange_arg = build_stmt(ctx, node.iter.args[0].args[0])
            if not isinstance(ndrange_arg, _Ndrange):
                raise QuadrantsSyntaxError("Only 'qd.ndrange' is allowed in 'qd.static(qd.grouped(...))'.")
            targets = ASTTransformer.get_for_loop_targets(node)
            if len(targets) != 1:
                raise QuadrantsSyntaxError(f"Group for should have 1 loop target, found {len(targets)}")
            target = targets[0]
            iter_time = 0
            alert_already = False

            for value in impl.grouped(ndrange_arg):
                iter_time += 1
                if not alert_already and qd_unroll_limit and iter_time > qd_unroll_limit:
                    alert_already = True
                    warnings.warn_explicit(
                        f"""You are unrolling more than
                        {qd_unroll_limit} iterations, so the compile time may be extremely long.
                        You can use a non-static for loop if you want to decrease the compile time.
                        You can disable this warning by setting qd.init(unrolling_limit=0).""",
                        SyntaxWarning,
                        ctx.file,
                        node.lineno + ctx.lineno_offset,
                        module="quadrants",
                    )

                with ctx.variable_scope_guard():
                    ctx.create_variable(target, value)
                    build_stmts(ctx, node.body)
                    status = ctx.loop_status()
                    if status == LoopStatus.Break:
                        break
                    elif status == LoopStatus.Continue:
                        ctx.set_loop_status(LoopStatus.Normal)
        else:
            if not iter_built:
                build_stmt(ctx, node.iter)
            targets = ASTTransformer.get_for_loop_targets(node)

            iter_time = 0
            alert_already = False
            for target_values in node.iter.ptr:
                if not isinstance(target_values, collections.abc.Sequence) or len(targets) == 1:
                    target_values = [target_values]

                iter_time += 1
                if not alert_already and qd_unroll_limit and iter_time > qd_unroll_limit:
                    alert_already = True
                    warnings.warn_explicit(
                        f"""You are unrolling more than
                        {qd_unroll_limit} iterations, so the compile time may be extremely long.
                        You can use a non-static for loop if you want to decrease the compile time.
                        You can disable this warning by setting qd.init(unrolling_limit=0).""",
                        SyntaxWarning,
                        ctx.file,
                        node.lineno + ctx.lineno_offset,
                        module="quadrants",
                    )

                with ctx.variable_scope_guard():
                    for target, target_value in zip(targets, target_values):
                        ctx.create_variable(target, target_value)
                    build_stmts(ctx, node.body)
                    status = ctx.loop_status()
                    if status == LoopStatus.Break:
                        break
                    elif status == LoopStatus.Continue:
                        ctx.set_loop_status(LoopStatus.Normal)
        return None

    @staticmethod
    def build_range_for(ctx: FuncCompilePassContext, node: ast.For) -> None:
        with ctx.variable_scope_guard():
            loop_name = node.target.id
            ctx.check_loop_var(loop_name)
            loop_var = expr.Expr(ctx.ast_builder.make_id_expr(""))
            ctx.create_variable(loop_name, loop_var)
            if len(node.iter.args) not in [1, 2]:
                raise QuadrantsSyntaxError(f"Range should have 1 or 2 arguments, found {len(node.iter.args)}")
            if len(node.iter.args) == 2:
                begin_expr = expr.Expr(build_stmt(ctx, node.iter.args[0]))
                end_expr = expr.Expr(build_stmt(ctx, node.iter.args[1]))

                # Warning for implicit dtype conversion
                boundary_type_cast_warning(begin_expr)
                boundary_type_cast_warning(end_expr)

                begin = qd_ops.cast(begin_expr, primitive_types.i32)
                end = qd_ops.cast(end_expr, primitive_types.i32)

            else:
                end_expr = expr.Expr(build_stmt(ctx, node.iter.args[0]))

                # Warning for implicit dtype conversion
                boundary_type_cast_warning(end_expr)

                begin = qd_ops.cast(expr.Expr(0), primitive_types.i32)
                end = qd_ops.cast(end_expr, primitive_types.i32)

            for_di = _qd_core.DebugInfo(ctx.memoized_get_formatted_location_with_source_context(node))
            ctx.ast_builder.begin_frontend_range_for(loop_var.ptr, begin.ptr, end.ptr, for_di)
            ctx.loop_depth += 1
            build_stmts(ctx, node.body)
            ctx.loop_depth -= 1
            ctx.ast_builder.end_frontend_range_for()
        return None

    @staticmethod
    def build_ndrange_for(ctx: FuncCompilePassContext, node: ast.For) -> None:
        with ctx.variable_scope_guard():
            ndrange_var = impl.expr_init(build_stmt(ctx, node.iter))
            ndrange_begin = qd_ops.cast(expr.Expr(0), primitive_types.i32)
            ndrange_end = qd_ops.cast(
                expr.Expr(impl.subscript(ctx.ast_builder, ndrange_var.acc_dimensions, 0)),
                primitive_types.i32,
            )
            ndrange_loop_var = expr.Expr(ctx.ast_builder.make_id_expr(""))
            for_di = _qd_core.DebugInfo(ctx.memoized_get_formatted_location_with_source_context(node))
            ctx.ast_builder.begin_frontend_range_for(ndrange_loop_var.ptr, ndrange_begin.ptr, ndrange_end.ptr, for_di)
            I = impl.expr_init(ndrange_loop_var)
            targets = ASTTransformer.get_for_loop_targets(node)
            if len(targets) != len(ndrange_var.dimensions):
                raise QuadrantsSyntaxError(
                    "Ndrange for loop with number of the loop variables not equal to "
                    "the dimension of the ndrange is not supported. "
                    "Please check if the number of arguments of qd.ndrange() is equal to "
                    "the number of the loop variables."
                )
            # ``physical_to_canonical[p]`` is the canonical (user-visible) axis index that receives
            # the decomposed index for physical nesting level ``p``. For the identity / ``axes=None``
            # case this is ``[0, 1, ..., n-1]`` and the emitted IR matches the pre-``axes=`` codegen
            # byte-for-byte.
            physical_to_canonical = ndrange_var._physical_to_canonical
            n_levels = len(ndrange_var.dimensions)
            for p in range(n_levels):
                if p + 1 < n_levels:
                    target_tmp = impl.expr_init(I // ndrange_var.acc_dimensions[p + 1])
                else:
                    target_tmp = impl.expr_init(I)
                canonical_idx = physical_to_canonical[p]
                target = targets[canonical_idx]
                ctx.create_variable(
                    target,
                    impl.expr_init(
                        target_tmp
                        + impl.subscript(
                            ctx.ast_builder,
                            impl.subscript(ctx.ast_builder, ndrange_var.bounds, p),
                            0,
                        )
                    ),
                )
                if p + 1 < n_levels:
                    I._assign(I - target_tmp * ndrange_var.acc_dimensions[p + 1])
            ctx.loop_depth += 1
            build_stmts(ctx, node.body)
            ctx.loop_depth -= 1
            ctx.ast_builder.end_frontend_range_for()
        return None

    @staticmethod
    def build_grouped_ndrange_for(ctx: FuncCompilePassContext, node: ast.For) -> None:
        with ctx.variable_scope_guard():
            ndrange_var = impl.expr_init(build_stmt(ctx, node.iter.args[0]))
            ndrange_begin = qd_ops.cast(expr.Expr(0), primitive_types.i32)
            ndrange_end = qd_ops.cast(
                expr.Expr(impl.subscript(ctx.ast_builder, ndrange_var.acc_dimensions, 0)),
                primitive_types.i32,
            )
            ndrange_loop_var = expr.Expr(ctx.ast_builder.make_id_expr(""))
            for_di = _qd_core.DebugInfo(ctx.memoized_get_formatted_location_with_source_context(node))
            ctx.ast_builder.begin_frontend_range_for(ndrange_loop_var.ptr, ndrange_begin.ptr, ndrange_end.ptr, for_di)

            targets = ASTTransformer.get_for_loop_targets(node)
            if len(targets) != 1:
                raise QuadrantsSyntaxError(f"Group for should have 1 loop target, found {len(targets)}")
            target = targets[0]
            mat = matrix.make_matrix([0] * len(ndrange_var.dimensions), dt=primitive_types.i32)
            target_var = impl.expr_init(mat)

            ctx.create_variable(target, target_var)
            I = impl.expr_init(ndrange_loop_var)
            # See ``build_ndrange_for`` above for the ``axes=`` semantics. The grouped target_var
            # is a vector indexed by canonical axis, so element ``physical_to_canonical[p]`` (not ``p``)
            # receives the decomposition of physical level ``p``.
            physical_to_canonical = ndrange_var._physical_to_canonical
            n_levels = len(ndrange_var.dimensions)
            for p in range(n_levels):
                if p + 1 < n_levels:
                    target_tmp = I // ndrange_var.acc_dimensions[p + 1]
                else:
                    target_tmp = I
                canonical_idx = physical_to_canonical[p]
                impl.subscript(ctx.ast_builder, target_var, canonical_idx)._assign(
                    target_tmp + ndrange_var.bounds[p][0]
                )
                if p + 1 < n_levels:
                    I._assign(I - target_tmp * ndrange_var.acc_dimensions[p + 1])
            ctx.loop_depth += 1
            build_stmts(ctx, node.body)
            ctx.loop_depth -= 1
            ctx.ast_builder.end_frontend_range_for()
        return None

    @staticmethod
    def build_struct_for(ctx: FuncCompilePassContext, node: ast.For, is_grouped: bool) -> None:
        # for i, j in x
        # for I in qd.grouped(x)
        targets = ASTTransformer.get_for_loop_targets(node)

        for target in targets:
            ctx.check_loop_var(target)

        with ctx.variable_scope_guard():
            if is_grouped:
                if len(targets) != 1:
                    raise QuadrantsSyntaxError(f"Group for should have 1 loop target, found {len(targets)}")
                target = targets[0]
                loop_var = build_stmt(ctx, node.iter)
                loop_indices = expr.make_var_list(size=len(loop_var.shape), ast_builder=ctx.ast_builder)
                expr_group = expr.make_expr_group(loop_indices)
                impl.begin_frontend_struct_for(ctx.ast_builder, expr_group, loop_var)
                # Layout-tagged tensors (both ndarray and field): the runtime delivers *physical* loop indices (one
                # per axis of the underlying buffer), but the user-visible ``I`` must be canonical so that ``x[I]``
                # round-trips correctly through the canonical->physical AST rewrite in :func:`build_Subscript`.
                # Reorder the indices so position ``m`` carries the canonical-axis-``m`` value.
                layout = getattr(loop_var, "_qd_layout", None)
                if layout is not None and len(layout) == len(loop_indices):
                    invperm = [0] * len(layout)
                    for k, axis in enumerate(layout):
                        invperm[axis] = k
                    user_indices = [loop_indices[invperm[m]] for m in range(len(layout))]
                else:
                    user_indices = loop_indices
                ctx.create_variable(target, matrix.make_matrix(user_indices, dt=primitive_types.i32))
                build_stmts(ctx, node.body)
                ctx.ast_builder.end_frontend_struct_for()
            else:
                loop_var = node.iter.ptr
                # Layout-tagged tensors (both ndarray and field): the runtime fills the loop-target slots with
                # *physical* indices but the user spelled them with canonical names (``for i, j in x`` where ``i``
                # is canonical axis 0). Allocate hidden physical slots and rebind each user name to the physical slot
                # whose runtime value is the canonical-axis value the user expects.
                layout = getattr(loop_var, "_qd_layout", None)
                if layout is not None and len(layout) == len(targets):
                    phys_vars = [expr.Expr(ctx.ast_builder.make_id_expr("")) for _ in targets]
                    invperm = [0] * len(layout)
                    for k, axis in enumerate(layout):
                        invperm[axis] = k
                    for canon_idx, name in enumerate(targets):
                        ctx.create_variable(name, phys_vars[invperm[canon_idx]])
                    expr_group = expr.make_expr_group(*phys_vars)
                else:
                    _vars = []
                    for name in targets:
                        var = expr.Expr(ctx.ast_builder.make_id_expr(""))
                        _vars.append(var)
                        ctx.create_variable(name, var)
                    expr_group = expr.make_expr_group(*_vars)
                impl.begin_frontend_struct_for(ctx.ast_builder, expr_group, loop_var)
                ctx.loop_depth += 1
                build_stmts(ctx, node.body)
                ctx.loop_depth -= 1
                ctx.ast_builder.end_frontend_struct_for()
        return None

    @staticmethod
    def build_mesh_for(ctx: FuncCompilePassContext, node: ast.For) -> None:
        targets = ASTTransformer.get_for_loop_targets(node)
        if len(targets) != 1:
            raise QuadrantsSyntaxError("Mesh for should have 1 loop target, found {len(targets)}")
        target = targets[0]

        with ctx.variable_scope_guard():
            var = expr.Expr(ctx.ast_builder.make_id_expr(""))
            ctx.mesh = node.iter.ptr.mesh
            assert isinstance(ctx.mesh, impl.MeshInstance)
            mesh_idx = mesh.MeshElementFieldProxy(ctx.mesh, node.iter.ptr._type, var.ptr)
            ctx.create_variable(target, mesh_idx)
            ctx.ast_builder.begin_frontend_mesh_for(
                mesh_idx.ptr,
                ctx.mesh.mesh_ptr,
                node.iter.ptr._type,
                _qd_core.DebugInfo(impl.get_runtime().get_current_src_info()),
            )
            ctx.loop_depth += 1
            build_stmts(ctx, node.body)
            ctx.loop_depth -= 1
            ctx.mesh = None
            ctx.ast_builder.end_frontend_mesh_for()
        return None

    @staticmethod
    def build_nested_mesh_for(ctx: FuncCompilePassContext, node: ast.For) -> None:
        targets = ASTTransformer.get_for_loop_targets(node)
        if len(targets) != 1:
            raise QuadrantsSyntaxError("Nested-mesh for should have 1 loop target, found {len(targets)}")
        target = targets[0]

        with ctx.variable_scope_guard():
            ctx.mesh = node.iter.ptr.mesh
            assert isinstance(ctx.mesh, impl.MeshInstance)
            loop_name = node.target.id + "_index__"
            loop_var = expr.Expr(ctx.ast_builder.make_id_expr(""))
            ctx.create_variable(loop_name, loop_var)
            begin = expr.Expr(0)
            end = qd_ops.cast(node.iter.ptr.size, primitive_types.i32)
            for_di = _qd_core.DebugInfo(ctx.memoized_get_formatted_location_with_source_context(node))
            ctx.ast_builder.begin_frontend_range_for(loop_var.ptr, begin.ptr, end.ptr, for_di)
            entry_expr = _qd_core.get_relation_access(
                ctx.mesh.mesh_ptr,
                node.iter.ptr.from_index.ptr,
                node.iter.ptr.to_element_type,
                loop_var.ptr,
            )
            entry_expr.type_check(impl.get_runtime().prog.config())
            mesh_idx = mesh.MeshElementFieldProxy(ctx.mesh, node.iter.ptr.to_element_type, entry_expr)
            ctx.create_variable(target, mesh_idx)
            ctx.loop_depth += 1
            build_stmts(ctx, node.body)
            ctx.loop_depth -= 1
            ctx.ast_builder.end_frontend_range_for()

        return None

    @staticmethod
    def build_For(ctx: FuncCompilePassContext, node: ast.For) -> None:
        if node.orelse:
            raise QuadrantsSyntaxError("'else' clause for 'for' not supported in Quadrants kernels")
        decorator = get_decorator(ctx, node.iter)
        double_decorator = ""
        if decorator != "" and len(node.iter.args) == 1:
            double_decorator = get_decorator(ctx, node.iter.args[0])

        if decorator == "static":
            if double_decorator == "static":
                raise QuadrantsSyntaxError("'qd.static' cannot be nested")
            with ctx.loop_scope_guard(is_static=True):
                return ASTTransformer.build_static_for(ctx, node, double_decorator == "grouped")
        iter_built, handled = build_tuple_for(ctx, node, decorator, build_stmt, ASTTransformer.build_static_for)
        if handled:
            return None
        with ctx.loop_scope_guard():
            if decorator == "ndrange":
                if double_decorator != "":
                    raise QuadrantsSyntaxError("No decorator is allowed inside 'qd.ndrange")
                return ASTTransformer.build_ndrange_for(ctx, node)
            if decorator == "grouped":
                if double_decorator == "static":
                    raise QuadrantsSyntaxError("'qd.static' is not allowed inside 'qd.grouped'")
                elif double_decorator == "ndrange":
                    return ASTTransformer.build_grouped_ndrange_for(ctx, node)
                elif double_decorator == "grouped":
                    raise QuadrantsSyntaxError("'qd.grouped' cannot be nested")
                else:
                    return ASTTransformer.build_struct_for(ctx, node, is_grouped=True)
            elif (
                isinstance(node.iter, ast.Call)
                and isinstance(node.iter.func, ast.Name)
                and node.iter.func.id == "range"
            ):
                if ctx.loop_depth > 0 and ctx.autodiff_mode == AutodiffMode.REVERSE and not ctx.adstack_enabled:
                    raise exception.QuadrantsCompilationError("Cannot use non static range in Backwards mode")
                return ASTTransformer.build_range_for(ctx, node)
            elif isinstance(node.iter, ast.IfExp):
                # Handle inline if expression as the top level iterator expression, e.g.:
                #
                #   for i in range(foo) if qd.static(some_flag) else qd.static(range(bar))
                #
                # Empirically, this appears to generalize to:
                # - being an inner loop
                # - either side can be static or not, as long as the if expression itself is static
                _iter = node.iter
                is_static_if = get_decorator(ctx, node.iter.test) == "static"
                if not is_static_if:
                    raise QuadrantsSyntaxError(
                        "Using non static inlined if statement as for-loop iterable is not currently supported."
                    )
                build_stmt(ctx, _iter.test)
                next_iter = _iter.body if _iter.test.ptr else _iter.orelse
                new_for = ast.For(
                    target=node.target,
                    iter=next_iter,
                    body=node.body,
                    orelse=None,
                    type_comment=getattr(node, "type_comment", None),
                    lineno=node.lineno,
                    end_lineno=node.end_lineno,
                    col_offset=node.col_offset,
                    end_col_offset=node.end_col_offset,
                )
                return ASTTransformer.build_For(ctx, new_for)
            else:
                if not iter_built:
                    build_stmt(ctx, node.iter)
                if isinstance(node.iter.ptr, mesh.MeshElementField):
                    if not _qd_core.is_extension_supported(impl.default_cfg().arch, _qd_core.Extension.mesh):
                        raise Exception(
                            "Backend " + str(impl.default_cfg().arch) + " doesn't support MeshQuadrants extension"
                        )
                    return ASTTransformer.build_mesh_for(ctx, node)
                if isinstance(node.iter.ptr, mesh.MeshRelationAccessProxy):
                    return ASTTransformer.build_nested_mesh_for(ctx, node)
                # Struct for
                return ASTTransformer.build_struct_for(ctx, node, is_grouped=False)

    @staticmethod
    def _is_graph_do_while_call(node: ast.expr) -> ast.expr | None:
        """If *node* is ``qd.graph.do_while(arg)`` (or the deprecated ``qd.graph_do_while(arg)``) return the arg AST
        node, else None.

        ``arg`` may be an ``ast.Name`` (a bare kernel parameter, e.g. ``counter``) or an ``ast.Attribute`` chain (a
        ``@qd.data_oriented`` member ndarray such as ``self.counter`` or a ``@dataclasses.dataclass`` parameter member
        such as ``params.counter``). The actual resolution to a kernel ndarray argument happens in ``build_While`` via
        ``_resolve_ndarray_kernel_arg_id``.
        """
        if not isinstance(node, ast.Call):
            return None
        if not graph_api.matches(node.func, "do_while"):
            return None
        if len(node.args) == 1 and isinstance(node.args[0], (ast.Name, ast.Attribute)):
            return node.args[0]
        return None

    @staticmethod
    def _resolve_ndarray_kernel_arg_id(
        ctx: FuncCompilePassContext,
        kernel,
        node: ast.expr,
        usage: str,
    ) -> tuple[str, int]:
        """Thin forwarding wrapper around ``ndarray_arg_resolver.resolve_ndarray_kernel_arg_id``; the actual logic lives
        in module ``ast_transformers/ndarray_arg_resolver.py`` to keep this file from growing per-feature (same pattern
        as ``_is_checkpoint_call`` / ``CheckpointTransformer``). Returns ``(label, flat_cpp_arg_id)`` or raises
        ``QuadrantsSyntaxError``."""
        # pylint: disable-next=C0415,import-outside-toplevel
        from quadrants.lang.ast.ast_transformers.ndarray_arg_resolver import (
            resolve_ndarray_kernel_arg_id,
        )

        return resolve_ndarray_kernel_arg_id(ctx, kernel, node, usage)

    @staticmethod
    def _is_checkpoint_call(node: ast.expr, global_vars: dict):
        """Thin forwarding wrapper around ``CheckpointTransformer.is_checkpoint_call``; the actual logic lives in module
        ``ast_transformers/checkpoint_transformer.py`` to keep this file from growing per-feature. Returns a
        ``CheckpointCallInfo`` or ``None``."""
        return CheckpointTransformer.is_checkpoint_call(node, global_vars)

    @staticmethod
    def build_While(ctx: FuncCompilePassContext, node: ast.While) -> None:
        if node.orelse:
            raise QuadrantsSyntaxError("'else' clause for 'while' not supported in Quadrants kernels")

        graph_do_while_node = ASTTransformer._is_graph_do_while_call(node.test)
        if graph_do_while_node is not None:
            graph_api.warn_if_deprecated(node.test.func, "do_while")
            from quadrants.lang.kernel import GraphDoWhileLevel  # pylint: disable=C0415

            kernel = ctx.kernel_compile_context.current_kernel
            if not kernel.use_graph:
                raise QuadrantsSyntaxError("qd.graph.do_while() requires @qd.kernel(graph=True)")
            # graph_do_while emits no loop IR; its body's for-loops must be top-level (offloaded) tasks. So it may only
            # appear at the kernel top level or directly inside another graph_do_while (both at loop_depth 0), never
            # inside a real for-loop.
            if ctx.loop_depth != 0:
                raise QuadrantsSyntaxError(
                    "qd.graph.do_while() must be at the kernel top level or directly nested inside "
                    "another qd.graph.do_while(); it cannot appear inside a for-loop."
                )
            # Resolve the condition ndarray (bare parameter or @qd.data_oriented member) to its flat C++ arg-id at AST-
            # build time -- the same id the runtime needs -- so the launch path forwards it directly with no per-launch
            # name matching. ``cond_arg_name`` keeps the readable label (e.g. "counter" or "self.counter") for
            # introspection and for the legacy ``graph_do_while_arg`` alias surfaced on Kernel.
            cond_label, cond_cpp_arg_id = ASTTransformer._resolve_ndarray_kernel_arg_id(
                ctx, kernel, graph_do_while_node, "qd.graph.do_while(...)"
            )
            # Register this loop as a new nesting level (the body restriction is validated up-front in
            # FunctionDefTransformer). Outer loops get lower ids than the inner loops they contain.
            parent_id = kernel._graph_do_while_level_stack[-1] if kernel._graph_do_while_level_stack else -1
            level_id = len(kernel.graph_do_while_levels)
            kernel.graph_do_while_levels.append(
                GraphDoWhileLevel(cond_arg_name=cond_label, parent_id=parent_id, cond_cpp_arg_id=cond_cpp_arg_id)
            )
            if level_id == 0:
                kernel.graph_do_while_arg = cond_label
            kernel._graph_do_while_level_stack.append(level_id)
            ctx.ast_builder.set_graph_do_while_level_id(level_id)
            try:
                build_stmts(ctx, node.body)
            finally:
                kernel._graph_do_while_level_stack.pop()
                restore_id = kernel._graph_do_while_level_stack[-1] if kernel._graph_do_while_level_stack else -1
                ctx.ast_builder.set_graph_do_while_level_id(restore_id)
            return None

        with ctx.loop_scope_guard():
            stmt_dbg_info = _qd_core.DebugInfo(ctx.memoized_get_formatted_location_with_source_context(node))
            ctx.ast_builder.begin_frontend_while(expr.Expr(1, dtype=primitive_types.i32).ptr, stmt_dbg_info)
            while_cond = build_stmt(ctx, node.test)
            impl.begin_frontend_if(ctx.ast_builder, while_cond, stmt_dbg_info)
            ctx.ast_builder.begin_frontend_if_true()
            ctx.ast_builder.pop_scope()
            ctx.ast_builder.begin_frontend_if_false()
            ctx.ast_builder.insert_break_stmt(stmt_dbg_info)
            ctx.ast_builder.pop_scope()
            build_stmts(ctx, node.body)
            ctx.ast_builder.pop_scope()
        return None

    @staticmethod
    def build_If(ctx: FuncCompilePassContext, node: ast.If) -> ast.If | None:
        build_stmt(ctx, node.test)
        is_static_if = get_decorator(ctx, node.test) == "static"

        if is_static_if:
            if node.test.ptr:
                build_stmts(ctx, node.body)
            else:
                build_stmts(ctx, node.orelse)
            return node

        with ctx.non_static_if_guard(node):
            stmt_dbg_info = _qd_core.DebugInfo(ctx.memoized_get_formatted_location_with_source_context(node))
            impl.begin_frontend_if(ctx.ast_builder, node.test.ptr, stmt_dbg_info)
            ctx.ast_builder.begin_frontend_if_true()
            build_stmts(ctx, node.body)
            ctx.ast_builder.pop_scope()
            ctx.ast_builder.begin_frontend_if_false()
            build_stmts(ctx, node.orelse)
            ctx.ast_builder.pop_scope()
        return None

    @staticmethod
    def build_Expr(ctx: FuncCompilePassContext, node: ast.Expr) -> None:
        build_stmt(ctx, node.value)
        return None

    @staticmethod
    def build_IfExp(ctx: FuncCompilePassContext, node: ast.IfExp):
        build_stmt(ctx, node.test)
        build_stmt(ctx, node.body)
        build_stmt(ctx, node.orelse)

        has_tensor_type = False
        if isinstance(node.test.ptr, expr.Expr) and node.test.ptr.is_tensor():
            has_tensor_type = True
        if isinstance(node.body.ptr, expr.Expr) and node.body.ptr.is_tensor():
            has_tensor_type = True
        if isinstance(node.orelse.ptr, expr.Expr) and node.orelse.ptr.is_tensor():
            has_tensor_type = True

        if has_tensor_type:
            if isinstance(node.test.ptr, expr.Expr) and node.test.ptr.is_tensor():
                raise QuadrantsSyntaxError(
                    "Using conditional expression for element-wise select operation on "
                    "Quadrants vectors/matrices is deprecated and removed starting from Quadrants v1.5.0 "
                    'Please use "qd.select" instead.'
                )
            node.ptr = qd_ops.select(node.test.ptr, node.body.ptr, node.orelse.ptr)
            return node.ptr

        is_static_if = get_decorator(ctx, node.test) == "static"

        if is_static_if:
            if node.test.ptr:
                node.ptr = build_stmt(ctx, node.body)
            else:
                node.ptr = build_stmt(ctx, node.orelse)
            return node.ptr

        node.ptr = qd_ops.ifte(node.test.ptr, node.body.ptr, node.orelse.ptr)
        return node.ptr

    @staticmethod
    def _is_string_mod_args(msg) -> bool:
        # 1. str % (a, b, c, ...)
        # 2. str % single_item
        # Note that |msg.right| may not be a tuple.
        if not isinstance(msg, ast.BinOp):
            return False
        if not isinstance(msg.op, ast.Mod):
            return False
        if isinstance(msg.left, ast.Constant) and isinstance(msg.left.value, str):
            return True
        return False

    @staticmethod
    def _handle_string_mod_args(ctx: FuncCompilePassContext, node):
        msg = build_stmt(ctx, node.left)
        args = build_stmt(ctx, node.right)
        if not isinstance(args, collections.abc.Sequence):
            args = (args,)
        args = [expr.Expr(x).ptr for x in args]
        return msg, args

    @staticmethod
    def qd_format_list_to_assert_msg(raw) -> tuple[str, list]:
        # TODO: ignore formats here for now
        entries, _ = impl.qd_format_list_to_content_entries([raw])
        msg = ""
        args = []
        for entry in entries:
            if isinstance(entry, str):
                msg += entry
            elif isinstance(entry, _qd_core.ExprCxx):
                ty = entry.get_rvalue_type()
                if ty in primitive_types.real_types:
                    msg += "%f"
                elif ty in primitive_types.integer_types:
                    msg += "%d"
                else:
                    raise QuadrantsSyntaxError(f"Unsupported data type: {type(ty)}")
                args.append(entry)
            else:
                raise QuadrantsSyntaxError(f"Unsupported type: {type(entry)}")
        return msg, args

    @staticmethod
    def build_Assert(ctx: FuncCompilePassContext, node: ast.Assert) -> None:
        u = platform.uname()
        if u.system == "linux" and u.machine in ("arm64", "aarch64"):
            build_stmt(ctx, node.test)
            warnings.warn("Assert not supported on linux arm64 currently")
            return None
        extra_args = []
        if node.msg is not None:
            if ASTTransformer._is_string_mod_args(node.msg):
                msg, extra_args = ASTTransformer._handle_string_mod_args(ctx, node.msg)
            else:
                msg = build_stmt(ctx, node.msg)
                if isinstance(node.msg, ast.Constant):
                    msg = str(msg)
                elif isinstance(msg, collections.abc.Sequence) and len(msg) > 0 and msg[0] == "__qd_format__":
                    msg, extra_args = ASTTransformer.qd_format_list_to_assert_msg(msg)
                else:
                    raise QuadrantsSyntaxError(f"assert info must be constant or formatted string, not {type(msg)}")
        else:
            msg = unparse(node.test)
        test = build_stmt(ctx, node.test)
        impl.qd_assert(
            test,
            msg.strip(),
            extra_args,
            _qd_core.DebugInfo(ctx.memoized_get_formatted_location_with_source_context(node)),
        )
        return None

    @staticmethod
    def build_Break(ctx: FuncCompilePassContext, node: ast.Break) -> None:
        if ctx.is_in_static_for():
            nearest_non_static_if = ctx.current_loop_scope().nearest_non_static_if
            if nearest_non_static_if:
                msg = ctx.memoized_get_formatted_location_with_source_context(nearest_non_static_if.test)
                msg += (
                    "You are trying to `break` a static `for` loop, "
                    "but the `break` statement is inside a non-static `if`. "
                )
                raise QuadrantsSyntaxError(msg)
            ctx.set_loop_status(LoopStatus.Break)
        else:
            ctx.ast_builder.insert_break_stmt(
                _qd_core.DebugInfo(ctx.memoized_get_formatted_location_with_source_context(node))
            )
        return None

    @staticmethod
    def build_Continue(ctx: FuncCompilePassContext, node: ast.Continue) -> None:
        if ctx.is_in_static_for():
            nearest_non_static_if = ctx.current_loop_scope().nearest_non_static_if
            if nearest_non_static_if:
                msg = ctx.memoized_get_formatted_location_with_source_context(nearest_non_static_if.test)
                msg += (
                    "You are trying to `continue` a static `for` loop, "
                    "but the `continue` statement is inside a non-static `if`. "
                )
                raise QuadrantsSyntaxError(msg)
            ctx.set_loop_status(LoopStatus.Continue)
        else:
            ctx.ast_builder.insert_continue_stmt(
                _qd_core.DebugInfo(ctx.memoized_get_formatted_location_with_source_context(node))
            )
        return None

    @staticmethod
    def build_With(ctx: FuncCompilePassContext, node: ast.With) -> None:
        if len(node.items) != 1:
            raise QuadrantsSyntaxError("'with' in Quadrants kernels only supports a single context manager")
        item = node.items[0]
        if item.optional_vars is not None:
            raise QuadrantsSyntaxError("'with ... as ...' is not supported in Quadrants kernels")
        if not isinstance(item.context_expr, ast.Call):
            raise QuadrantsSyntaxError("'with' in Quadrants kernels requires a call expression")

        checkpoint_info = ASTTransformer._is_checkpoint_call(item.context_expr, ctx.global_vars)
        if checkpoint_info is not None:
            return ASTTransformer._build_checkpoint_with(ctx, node, checkpoint_info)

        if GraphParallelTransformer.is_graph_parallel_context_call(item.context_expr):
            return GraphParallelTransformer.build_graph_parallel_context_with(ctx, node, build_stmts)

        if GraphParallelTransformer.is_parallel_section_call(item.context_expr):
            return GraphParallelTransformer.build_parallel_section_with(ctx, node, build_stmts)

        if not FunctionDefTransformer._is_stream_parallel_with(node, ctx.global_vars):
            raise QuadrantsSyntaxError(
                "'with' in Quadrants kernels only supports qd.stream_parallel(), qd.checkpoint(), "
                "qd.graph.parallel_context(), or qd.graph.parallel()"
            )
        if not ctx.is_kernel:
            raise QuadrantsSyntaxError("qd.stream_parallel() can only be used inside @qd.kernel, not @qd.func")
        kernel = ctx.kernel_compile_context.current_kernel
        if kernel is not None and kernel.use_graph:
            raise QuadrantsSyntaxError(
                "qd.stream_parallel() is not compatible with graph=True kernels. Streams and graphs cannot be "
                "combined; remove graph=True or the qd.stream_parallel() block."
            )
        ctx.ast_builder.begin_stream_parallel()
        build_stmts(ctx, node.body)
        ctx.ast_builder.end_stream_parallel()
        return None

    @staticmethod
    def _build_checkpoint_with(
        ctx: FuncCompilePassContext,
        node: ast.With,
        info,
    ) -> None:
        """Thin forwarding wrapper around ``CheckpointTransformer.build_checkpoint_with``; the actual logic lives in
        ``ast_transformers/checkpoint_transformer.py``."""
        return CheckpointTransformer.build_checkpoint_with(ctx, node, info, build_stmts)

    @staticmethod
    def build_Pass(ctx: FuncCompilePassContext, node: ast.Pass) -> None:
        return None


build_stmt = ASTTransformer()


def build_stmts(ctx: FuncCompilePassContext, stmts: list[ast.stmt]):
    # TODO: Should we just make this part of ASTTransformer? Then, easier to pass around (just
    # pass the ASTTransformer object around)
    with ctx.variable_scope_guard():
        for stmt in stmts:
            if ctx.returned != ReturnStatus.NoReturn or ctx.loop_status() != LoopStatus.Normal:
                break
            else:
                build_stmt(ctx, stmt)
    return stmts
