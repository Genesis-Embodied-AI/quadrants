"""Infer kernel argument types from arriving Python values."""

from typing import Any

from quadrants.lang._qd_tuple import Tuple
from quadrants.lang.exception import QuadrantsRuntimeTypeError
from quadrants.lang.kernel_arguments import ArgMetadata
from quadrants.lang.util import is_dataclass_instance

from .dataclass_schemas import cached_infer_dataclass_schema, is_dataclass_annotation
from .qd_tuple_schemas import cached_infer_qd_tuple_schema
from .types import FinalValueMemorySpecializationSignatureCache


def infer_kernel_runtime_arg_metas(
    arg_metas: list[ArgMetadata],
    py_objs: tuple[Any, ...],
    final_value_mem_spec_sig_by_value_id: FinalValueMemorySpecializationSignatureCache | None = None,
) -> list[ArgMetadata]:
    """Return runtime argument metadata, inferring dataclass and tuple annotations from arriving values."""
    resolved_arg_metas = []
    for arg_meta, py_obj in zip(arg_metas, py_objs):
        if isinstance(py_obj, Tuple):
            arg_meta = ArgMetadata(
                cached_infer_qd_tuple_schema(py_obj, arg_meta.name),
                arg_meta.name,
                arg_meta.default,
                optional=arg_meta.optional,
            )
        elif is_dataclass_instance(py_obj):
            arg_meta = ArgMetadata(
                cached_infer_dataclass_schema(
                    py_obj,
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
