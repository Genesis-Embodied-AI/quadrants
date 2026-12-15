"""Collect outermost dataclasses reached through stored data-oriented attributes."""

from typing import Any

from quadrants._tensor_wrapper import Tensor as _TensorClass
from quadrants.lang._runtime_typing.types import DataclassInstance
from quadrants.lang.kernel_arguments import ArgMetadata
from quadrants.lang.util import is_data_oriented, is_dataclass_instance
from quadrants.types import annotations


def _collect_dataclasses_in_data_oriented(
    py_obj: Any,
    arg_idx: int,
    path: tuple[str, ...],
    seen_ids: set[int],
    dataclass_members: list[tuple[int, tuple[str, ...], DataclassInstance]],
    argument_name: str,
    used_paths: set[str] | None,
) -> None:
    """Walk stored data-oriented attributes, stopping at outermost dataclasses."""
    obj_id = id(py_obj)
    if obj_id in seen_ids:
        return

    seen_ids.add(obj_id)
    if hasattr(py_obj, "_asdict"):
        items = py_obj._asdict().items()
    elif hasattr(py_obj, "__dict__"):
        items = vars(py_obj).items()
    else:
        return

    for attr_name, attr_val in items:
        if attr_name.startswith("_qd_"):
            continue
        member_path = ".".join((argument_name, *path, attr_name))
        if used_paths is not None and member_path not in used_paths:
            continue
        if isinstance(attr_val, _TensorClass):
            attr_val = attr_val._unwrap()
        if is_dataclass_instance(attr_val):
            if id(attr_val) not in seen_ids:
                seen_ids.add(id(attr_val))
                dataclass_members.append((arg_idx, (*path, attr_name), attr_val))
        elif is_data_oriented(attr_val):
            _collect_dataclasses_in_data_oriented(
                attr_val,
                arg_idx,
                (*path, attr_name),
                seen_ids,
                dataclass_members,
                argument_name,
                used_paths,
            )


def collect_dataclasses_in_data_oriented_args(
    py_args: tuple[Any, ...], arg_metas: list[ArgMetadata], used_paths: set[str] | None = None
) -> list[tuple[int, tuple[str, ...], DataclassInstance]]:
    """Return outermost dataclasses found beneath data-oriented arguments."""
    data_oriented_args: list[tuple[int, Any]] = []
    for i, arg_meta in enumerate(arg_metas):
        anno = arg_meta.annotation
        is_template = anno is annotations.template or isinstance(anno, annotations.template)
        is_tensor_anno = anno is _TensorClass
        if not (is_template or is_tensor_anno):
            continue
        val = py_args[i]
        if isinstance(val, _TensorClass):
            val = val._unwrap()
        if is_data_oriented(val):
            data_oriented_args.append((i, val))

    dataclass_members: list[tuple[int, tuple[str, ...], DataclassInstance]] = []
    for arg_idx, val in data_oriented_args:
        _collect_dataclasses_in_data_oriented(
            val, arg_idx, (), set(), dataclass_members, arg_metas[arg_idx].name, used_paths
        )
    return dataclass_members
