"""Infer kernel argument types from arriving Python values."""

from typing import Any, cast

from quadrants.lang.exception import QuadrantsRuntimeTypeError
from quadrants.lang.kernel_arguments import ArgMetadata
from quadrants.types.annotations import template

from .dataclass_schemas import cached_infer_dataclass_schema, is_dataclass_annotation
from .types import DataclassInstance, FinalValueMemorySpecializationSignatureCache


def infer_kernel_runtime_arg_metas(
    arg_metas: list[ArgMetadata],
    py_objs: tuple[Any, ...],
    final_value_mem_spec_sig_by_value_id: FinalValueMemorySpecializationSignatureCache | None = None,
) -> list[ArgMetadata]:
    """Infer dataclass parameters and represent arriving None values as compile-time arguments."""
    resolved_arg_metas = []
    for arg_meta, py_obj in zip(arg_metas, py_objs):
        if py_obj is None:
            arg_meta = ArgMetadata(template(), arg_meta.name, arg_meta.default)
        elif hasattr(type(py_obj), "__dataclass_fields__"):
            arg_meta = ArgMetadata(
                cached_infer_dataclass_schema(
                    cast(DataclassInstance, py_obj),
                    arg_meta.name,
                    final_value_mem_spec_sig_by_value_id=final_value_mem_spec_sig_by_value_id,
                ),
                arg_meta.name,
                arg_meta.default,
                optional=arg_meta.optional,
            )
        elif arg_meta.annotation_error is not None:
            raise arg_meta.annotation_error

        elif is_dataclass_annotation(arg_meta.annotation):
            raise QuadrantsRuntimeTypeError(
                f"Argument {arg_meta.name!r} requires a Python dataclass instance, got {type(py_obj).__name__}"
            )

        resolved_arg_metas.append(arg_meta)
    return resolved_arg_metas
