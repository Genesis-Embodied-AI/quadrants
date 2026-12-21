# type: ignore

import ast
from typing import Any, Callable

from quadrants.lang import (
    impl,
    kernel_arguments,
)
from quadrants.lang._kernel_launch_plan import ContainerLaunchPlan
from quadrants.lang._name_utils import (
    create_argument_path_from_parts,
)
from quadrants.lang.ast.ast_transformer_utils import (
    FuncCompilePassContext,
)
from quadrants.lang.ast.ast_transformers import graph_api
from quadrants.lang.ast.ast_transformers.argument_declarations import (
    bind_func_arg,
    bind_kernel_arg,
    decl_dataclass_args,
    declare_args_for_ndarrays_in_containers,
)
from quadrants.lang.ast.ast_transformers.checkpoint_transformer import (
    CheckpointTransformer,
)
from quadrants.lang.ast.ast_transformers.data_oriented_dataclass_collector import (
    collect_dataclasses_in_data_oriented_args,
)
from quadrants.lang.ast.symbol_resolver import ASTResolver
from quadrants.lang.exception import (
    QuadrantsSyntaxError,
)
from quadrants.lang.stream import stream_parallel


class FunctionDefTransformer:
    @staticmethod
    def _transform_as_kernel(ctx: FuncCompilePassContext, node: ast.FunctionDef, args: ast.arguments) -> None:
        runtime_arg_metas = ctx.runtime_arg_metas
        assert ctx.func is not None
        assert ctx.arg_mem_spec_sigs is not None
        if node.returns is not None:
            if not isinstance(node.returns, ast.Constant):
                assert ctx.func.return_type is not None
                for return_type in ctx.func.return_type:
                    kernel_arguments.decl_ret(return_type)
        compiling_callable = impl.get_runtime().compiling_callable
        assert compiling_callable is not None
        compiling_callable.finalize_rets()

        pass_ctx = ctx.kernel_compile_context.current_pass
        pass_ctx.argument_launch_plans = [None] * len(runtime_arg_metas)
        for i in range(len(args.args)):
            runtime_arg_meta = runtime_arg_metas[i]
            pass_ctx.argument_launch_plans[i] = bind_kernel_arg(
                ctx,
                runtime_arg_meta.name,
                runtime_arg_meta.annotation,
                ctx.arg_mem_spec_sigs[i] if ctx.arg_mem_spec_sigs is not None else (),
                ctx.py_args[i] if ctx.py_args is not None else None,
            )

        ctx.kernel_compile_context.current_pass.register_outer_dataclass_schemas_in_data_oriented_args(
            ctx.py_args,
            runtime_arg_metas,
            ctx.kernel_compile_context.current_kernel._current_launch.outer_dataclass_schemas_in_data_oriented_args,
        )
        dataclass_members = collect_dataclasses_in_data_oriented_args(ctx.py_args, runtime_arg_metas)
        for arg_idx, path, dataclass_instance in dataclass_members:
            argument_path = create_argument_path_from_parts([runtime_arg_metas[arg_idx].name, *path])
            if ctx.kernel_compile_context.pruning.enforcing and not ctx.kernel_compile_context.pruning.is_used(
                ctx.func.func_id, argument_path
            ):
                continue
            schema_entry = ctx.kernel_compile_context.current_pass.runtime_schema_by_id.get(id(dataclass_instance))
            if schema_entry is None:
                # Discovery also visits unused dataclasses, so skip binding here and reject only if accessed.
                continue
            schema, _ = schema_entry
            argument_launch_plan = pass_ctx.argument_launch_plans[arg_idx]
            assert isinstance(argument_launch_plan, ContainerLaunchPlan)
            for member_name in path:
                argument_launch_plan = argument_launch_plan.get_container_member(member_name)
            decl_dataclass_args(ctx, argument_path, schema, None, argument_launch_plan, dataclass_instance)
        declare_args_for_ndarrays_in_containers(ctx)
        compiling_callable.finalize_params()
        # remove original args
        node.args.args = []

    @staticmethod
    def _transform_as_func(ctx: FuncCompilePassContext, node: ast.FunctionDef, args: ast.arguments) -> None:
        # pylint: disable=import-outside-toplevel
        from quadrants.lang.kernel_impl import Func

        assert isinstance(ctx.func, Func)
        assert ctx.py_args is not None
        for py_arg_i, py_arg in enumerate(ctx.py_args):
            runtime_arg_meta = ctx.runtime_arg_metas[py_arg_i]
            bind_func_arg(ctx, runtime_arg_meta.name, runtime_arg_meta.annotation, py_arg)

    @staticmethod
    def build_FunctionDef(
        ctx: FuncCompilePassContext,
        node: ast.FunctionDef,
        build_stmts: Callable[[FuncCompilePassContext, list[ast.stmt]], None],
    ) -> None:
        if ctx.visited_funcdef:
            raise QuadrantsSyntaxError(
                f"Function definition is not allowed in 'qd.{'kernel' if ctx.is_kernel else 'func'}'."
            )
        ctx.visited_funcdef = True

        args = node.args
        assert args.vararg is None
        assert args.kwonlyargs == []
        assert args.kw_defaults == []
        assert args.kwarg is None

        if ctx.is_kernel:  # qd.kernel
            FunctionDefTransformer._transform_as_kernel(ctx, node, args)

        if ctx.only_parse_function_def:
            return None

        if not ctx.is_kernel:  # qd.func
            assert ctx.py_args is not None
            assert ctx.func is not None
            if ctx.is_real_function:
                FunctionDefTransformer._transform_as_kernel(ctx, node, args)
            else:
                FunctionDefTransformer._transform_as_func(ctx, node, args)

        if ctx.is_kernel:
            FunctionDefTransformer._validate_stream_parallel_exclusivity(node.body, ctx.global_vars)
            FunctionDefTransformer._validate_graph_do_while_structure(node.body)
            kernel = ctx.kernel_compile_context.current_kernel
            if kernel is not None:
                # Reset before walking the body so re-materialisations (e.g. when a templated kernel is compiled with a
                # different argument shape) start from an empty list. Mirrors how `graph_do_while_arg` gets overwritten
                # unconditionally during AST traversal.
                kernel.checkpoint_yield_on_args = []
                kernel.checkpoint_yield_on_cpp_arg_ids = []
                kernel.checkpoint_user_labels_by_cp_id = []
                # Auto-wrap pass for `@qd.kernel(graph=True, checkpoints=True)` kernels. Mutates `node.body` in place so
                # every top-level for-loop (and every for-loop inside a `qd.graph_do_while` body) that the user did not
                # already wrap in a `with qd.checkpoint(...)` gets wrapped in a synthetic implicit no-yield checkpoint.
                # Implicit checkpoints share the same dense source-order internal cp_id space as explicit ones, but
                # carry `None` in `checkpoint_user_labels_by_cp_id` so they never appear in `GraphStatus.checkpoint` /
                # `kernel.resume(from_checkpoint=...)`. Runs here (after coverage instrumentation has already injected
                # its top-level `_qd_cov[i] = 1` probes, which are bare assigns that the wrap pass intentionally leaves
                # alone) so that the regular `build_stmts` walk below sees a uniform stream of `with qd.checkpoint(...)`
                # blocks and bare prologue stmts.
                if kernel.use_checkpoints:
                    node.body = CheckpointTransformer.auto_wrap_for_loops(node.body)

        with ctx.variable_scope_guard():
            build_stmts(ctx, node.body)

        return None

    @staticmethod
    def _is_stream_parallel_with(stmt: ast.stmt, global_vars: dict[str, Any]) -> bool:
        if not isinstance(stmt, ast.With):
            return False
        if len(stmt.items) != 1:
            return False
        item = stmt.items[0]
        if not isinstance(item.context_expr, ast.Call):
            return False
        func_node = item.context_expr.func
        if ASTResolver.resolve_to(func_node, stream_parallel, global_vars):
            return True
        resolved = ASTResolver.resolve_value(func_node, global_vars)
        if resolved is not None:
            return getattr(resolved, "__name__", None) == "stream_parallel" and getattr(
                resolved, "__module__", ""
            ).startswith("quadrants")
        if isinstance(func_node, ast.Attribute) and func_node.attr == "stream_parallel":
            return True
        if isinstance(func_node, ast.Name) and func_node.id == "stream_parallel":
            return True
        return False

    @staticmethod
    def _is_graph_do_while_while(stmt: ast.stmt) -> bool:
        """Syntactic check matching ASTTransformer._is_graph_do_while_call: a `while qd.graph.do_while(var):` loop (or
        the deprecated `while qd.graph_do_while(var):`)."""
        if not isinstance(stmt, ast.While):
            return False
        if not isinstance(stmt.test, ast.Call):
            return False
        return graph_api.matches(stmt.test.func, "do_while")

    @staticmethod
    def _is_checkpoint_with(stmt: ast.With) -> bool:
        """Syntactic check matching CheckpointTransformer: a `with qd.checkpoint(...):` block. Accepted as a
        well-formed statement inside a graph_do_while body (the checkpoint itself enforces its own restrictions)."""
        if not isinstance(stmt, ast.With) or len(stmt.items) != 1:
            return False
        ctx = stmt.items[0].context_expr
        if not isinstance(ctx, ast.Call):
            return False
        func = ctx.func
        if isinstance(func, ast.Attribute) and func.attr == "checkpoint":
            return True
        if isinstance(func, ast.Name) and func.id == "checkpoint":
            return True
        return False

    @staticmethod
    def _is_loop_config_call(stmt: ast.stmt) -> bool:
        """A bare `qd.loop_config(...)` statement. It only configures the next for-loop (block_dim, serialize, ...) by
        mutating ast_builder state and emits no offloaded task, so it does not break graph_do_while level tagging and is
        allowed where bare statements otherwise are not."""
        if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
            return False
        func = stmt.value.func
        if isinstance(func, ast.Attribute) and func.attr == "loop_config":
            return True
        if isinstance(func, ast.Name) and func.id == "loop_config":
            return True
        return False

    @staticmethod
    def _is_graph_parallel_context_with(stmt: ast.stmt) -> bool:
        """Syntactic check matching GraphParallelTransformer.is_graph_parallel_context_call: a
        `with qd.graph.parallel_context():` fork/join region (or the deprecated `qd.graph_parallel_context()`)."""
        if not isinstance(stmt, ast.With) or len(stmt.items) != 1:
            return False
        ctx_expr = stmt.items[0].context_expr
        if not isinstance(ctx_expr, ast.Call):
            return False
        return graph_api.matches(ctx_expr.func, "parallel_context")

    @staticmethod
    def _is_parallel_section_with(stmt: ast.stmt) -> bool:
        """Syntactic check matching GraphParallelTransformer.is_parallel_section_call: a `with qd.graph.parallel():`
        section of a `qd.graph.parallel_context()` region (or the deprecated `qd.graph_parallel()`)."""
        if not isinstance(stmt, ast.With) or len(stmt.items) != 1:
            return False
        ctx_expr = stmt.items[0].context_expr
        if not isinstance(ctx_expr, ast.Call):
            return False
        return graph_api.matches(ctx_expr.func, "parallel")

    @staticmethod
    def _validate_graph_do_while_structure(body: list[ast.stmt]) -> None:
        """If a kernel uses qd.graph_do_while() anywhere, enforce the structural rules that remain after
        per-statement graph-region tagging landed (see the offloader's region-boundary flushing and
        `GraphRegionTag` in the C++ IR).

        Bare statements -- assignments, `@qd.func` calls, `qd.loop_config(...)` directives, `if`
        branches -- are now legal at the kernel top level *and* inside graph_do_while bodies: each lowers to
        a serial task tagged with the graph_do_while level it was written at, so it runs exactly once at the
        kernel top level and every iteration inside a loop (issue #744). The old `for _ in range(1):`
        wrapping is no longer required (it still works, since a one-trip for-loop is just an offloaded task).

        What this still checks is genuine well-formedness the offloader / runtime cannot express: a
        graph_do_while `while`-loop may not carry an `else` clause, and a bare runtime `while` (other
        than `qd.graph_do_while()`) is not a valid statement in a graph kernel. The placement rule that a
        graph_do_while loop may only sit at the kernel top level or directly inside another graph_do_while
        body (not inside a for-loop) is enforced elsewhere during lowering."""
        uses_gdw = any(FunctionDefTransformer._is_graph_do_while_while(n) for stmt in body for n in ast.walk(stmt))
        if not uses_gdw:
            return
        FunctionDefTransformer._validate_graph_do_while_stmt_list(body, is_kernel_top=True)

    @staticmethod
    def _validate_graph_do_while_stmt_list(stmts: list[ast.stmt], is_kernel_top: bool) -> None:
        for i, stmt in enumerate(stmts):
            if FunctionDefTransformer._is_docstring(stmt, i):
                continue
            if FunctionDefTransformer._is_coverage_probe(stmt):
                continue
            if FunctionDefTransformer._is_loop_config_call(stmt):
                # qd.loop_config(...) only tunes the next for-loop; it emits no serial task, so it is safe here.
                continue
            if isinstance(stmt, ast.For):
                # A for-loop is an offloaded task; its body is ordinary loop code (unrestricted).
                continue
            if FunctionDefTransformer._is_graph_do_while_while(stmt):
                if stmt.orelse:
                    raise QuadrantsSyntaxError("'else' clause for 'while' not supported in Quadrants kernels")
                FunctionDefTransformer._validate_graph_do_while_stmt_list(stmt.body, is_kernel_top=False)
                continue
            # Bare statements are now correctly region-tagged by the offloader, so they are permitted at the
            # kernel top level and inside graph_do_while bodies. `@qd.func` calls (bare `Expr`) inline at the
            # current level, keeping their internal parallel for-loops parallel; bare assignments / directives
            # lower to a serial task tagged at this level (run-once at the top level, every iteration inside a
            # loop).
            if isinstance(stmt, (ast.Expr, ast.Assign, ast.AugAssign, ast.AnnAssign)):
                continue
            if isinstance(stmt, ast.If):
                # Recurse so a malformed graph_do_while nested inside an `if` is still caught.
                FunctionDefTransformer._validate_graph_do_while_stmt_list(stmt.body, is_kernel_top=is_kernel_top)
                FunctionDefTransformer._validate_graph_do_while_stmt_list(stmt.orelse, is_kernel_top=is_kernel_top)
                continue
            if isinstance(stmt, ast.With) and FunctionDefTransformer._is_checkpoint_with(stmt):
                # `with qd.checkpoint(...)` is a legal placement for graph kernels (the checkpoint may sit at the kernel
                # top level or inside any graph_do_while level). Recurse so a malformed graph_do_while nested inside a
                # checkpoint body is still caught; the checkpoint's own body restrictions are enforced by
                # `CheckpointTransformer.build_checkpoint_with`.
                FunctionDefTransformer._validate_graph_do_while_stmt_list(stmt.body, is_kernel_top=is_kernel_top)
                continue
            if FunctionDefTransformer._is_graph_parallel_context_with(stmt):
                # A `with qd.graph_parallel_context()` region groups concurrent `with qd.graph_parallel()`
                # sections; it is a legal sibling of for-loops / checkpoints. Its body must be
                # `qd.graph_parallel` section blocks (optionally under `if qd.static(...)`); the full check
                # is in GraphParallelTransformer.build_graph_parallel_context_with. Each `qd.graph_parallel` section's
                # body is task territory, validated here with the in-loop rules. Descend through `if` members
                # so `qd.graph_parallel` sections inside an optional `if qd.static(...)` are reached too.
                pending = list(stmt.body)
                while pending:
                    member = pending.pop()
                    if FunctionDefTransformer._is_parallel_section_with(member):
                        FunctionDefTransformer._validate_graph_do_while_stmt_list(member.body, is_kernel_top=False)
                    elif isinstance(member, ast.If):
                        pending.extend(member.body)
                        pending.extend(member.orelse)
                    elif isinstance(member, ast.For):
                        # `for ... in qd.static(...)` generates sections; descend so each unrolled section
                        # body is still validated with the in-loop rules (a runtime for here is rejected
                        # earlier by GraphParallelTransformer.build_graph_parallel_context_with).
                        pending.extend(member.body)
                continue
            where = "the kernel body" if is_kernel_top else "a qd.graph.do_while() body"
            raise QuadrantsSyntaxError(
                f"When a kernel uses qd.graph.do_while(), {where} may not contain a {type(stmt).__name__} "
                f"statement. Allowed: for-loops, qd.graph.do_while() while-loops, bare assignments, and "
                f"@qd.func calls (freely mixed and nested). [offending stmt {i}: {type(stmt).__name__}]"
            )

    @staticmethod
    def _is_docstring(stmt: ast.stmt, index: int) -> bool:
        return index == 0 and isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)

    @staticmethod
    def _is_coverage_probe(stmt: ast.stmt) -> bool:
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            return False
        target = stmt.targets[0]
        return (
            isinstance(target, ast.Subscript)
            and isinstance(target.value, ast.Name)
            and target.value.id.startswith("_qd_cov")
        )

    @staticmethod
    def _validate_stream_parallel_exclusivity(body: list[ast.stmt], global_vars: dict[str, Any]) -> None:
        if not any(FunctionDefTransformer._is_stream_parallel_with(s, global_vars) for s in body):
            return
        for i, stmt in enumerate(body):
            if FunctionDefTransformer._is_docstring(stmt, i):
                continue
            if FunctionDefTransformer._is_coverage_probe(stmt):
                continue
            if not FunctionDefTransformer._is_stream_parallel_with(stmt, global_vars):
                stmt_desc = f"{type(stmt).__name__}"
                if isinstance(stmt, ast.With) and stmt.items:
                    ctx_expr = stmt.items[0].context_expr
                    if isinstance(ctx_expr, ast.Call) and isinstance(ctx_expr.func, ast.Attribute):
                        stmt_desc += f"(with {ast.dump(ctx_expr.func)})"
                raise QuadrantsSyntaxError(
                    "When using qd.stream_parallel(), all top-level statements "
                    "in the kernel must be 'with qd.stream_parallel():' blocks. "
                    f"Move non-parallel code to a separate kernel. "
                    f"[stmt {i}: {stmt_desc}, body_len={len(body)}]"
                )
