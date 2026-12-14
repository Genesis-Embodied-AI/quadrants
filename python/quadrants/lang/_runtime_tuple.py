"""Describe tuple captures and bind their runtime dataclasses and scalars."""

from typing import Any

from quadrants.lang.util import get_member_at_path
from quadrants.types.annotations import template


def create_tuple_annotation(value: tuple, name: str, raise_on_templated_floats: bool = False) -> template:
    # Runtime schema inference and tuple plans depend on each other.
    # pylint: disable=import-outside-toplevel
    from quadrants.lang._runtime_tuple_plan import TuplePlan

    annotation = template()
    annotation._qd_tuple_plan = TuplePlan(value, name, raise_on_templated_floats)
    return annotation


def bind_tuple_members(ctx: Any) -> None:
    # The transformer calls this helper during compilation.
    # pylint: disable=import-outside-toplevel
    from quadrants.lang._name_utils import create_flat_name_from_parts
    from quadrants.lang._runtime_typing.dataclass_schemas import (
        cached_infer_dataclass_schema,
    )
    from quadrants.lang.ast.ast_transformers.data_oriented_runtime_scalar_binder import (
        _ScalarMember,
        bind_data_oriented_runtime_scalars,
    )
    from quadrants.lang.ast.ast_transformers.function_def_transformer import (
        FunctionDefTransformer,
    )

    pass_ctx = ctx.kernel_compile_context.current_pass
    members = []
    for arg_idx, meta in enumerate(ctx.runtime_arg_metas):
        plan = getattr(meta.annotation, "_qd_tuple_plan", None)
        if plan is None:
            continue

        for path in plan.dataclass_paths:
            parent = get_member_at_path(ctx.py_args[arg_idx], path[:-1])
            pass_ctx.discovered_outer_dataclass_parent_id_attribute_name_pair_set.add((id(parent), path[-1]))
            obj = get_member_at_path(ctx.py_args[arg_idx], path)
            name = ".".join((meta.name, *map(str, path)))
            schema = cached_infer_dataclass_schema(obj, name)
            pass_ctx.register_runtime_dataclass_schema_tree(obj, schema, name)
            flat_name = create_flat_name_from_parts([meta.name, *map(str, path)])
            if ctx.kernel_compile_context.pruning.enforcing and not ctx.kernel_compile_context.pruning.is_used(
                ctx.func.func_id, flat_name
            ):
                continue

            FunctionDefTransformer._bind_dataclass(ctx, flat_name, schema, None, obj)
            pass_ctx.launch_infos_for_root_dataclasses_in_data_oriented.append((arg_idx, path, flat_name, schema))
        for path, _dtype in plan.scalars:
            parent = get_member_at_path(ctx.py_args[arg_idx], path[:-1])
            members.append(_ScalarMember(parent, path[-1], getattr(parent, path[-1]), arg_idx, path))
    bind_data_oriented_runtime_scalars(ctx, members)
