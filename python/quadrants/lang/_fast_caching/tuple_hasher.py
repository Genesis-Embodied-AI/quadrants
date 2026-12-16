"""Build process-independent signatures using the runtime tuple traversal."""

from typing import Any

from quadrants._tensor_wrapper import Tensor
from quadrants.lang._final.final_class_identity import UncacheableFinalValueError
from quadrants.lang._kernel_types import SpecSigTarget
from quadrants.lang._name_utils import ArgumentPath, format_argument_path
from quadrants.lang._qd_tuple import Tuple
from quadrants.lang._qd_tuple_schemas import TupleSchema
from quadrants.lang._runtime_typing.dataclass_in_data_oriented import (
    _cached_collect_dataclass_paths_in_data_oriented,
)
from quadrants.lang._runtime_typing.dataclass_schemas import (
    cached_infer_dataclass_schema,
)
from quadrants.lang._wrap_inspect import get_source_info_and_src
from quadrants.lang.kernel_arguments import ArgMetadata
from quadrants.lang.util import get_member_at_path, is_data_oriented
from quadrants.types.annotations import Template
from quadrants.types.ndarray_type import NdarrayType

from .args_hasher import _FailFastcache, build_argument_disk_spec_sig
from .function_hasher import hash_kernel


class _DiskTupleSchema(TupleSchema):
    """Keep the tuple traversal and alias numbering, replacing process-local key components."""

    _spec_sig_target = SpecSigTarget.DISK

    def __init__(
        self,
        value: Tuple,
        name: str,
        index_and_path: tuple[str, ...],
        pruning_paths: set[ArgumentPath] | None,
        parent_path: ArgumentPath | None,
    ) -> None:
        self.index_and_path = index_and_path
        self.pruning_paths = pruning_paths
        self.parent_path = parent_path
        super().__init__(value, name)

    def _describe(self, value: Any, path: tuple[str | int, ...]) -> tuple:
        if is_data_oriented(value):
            child_index_and_path = (*self.index_and_path, *map(str, path))
            schemas = {
                (*child_index_and_path, *child_path): cached_infer_dataclass_schema(
                    get_member_at_path(value, child_path), format_argument_path((self.name, *path, *child_path))
                )
                for child_path in _cached_collect_dataclass_paths_in_data_oriented(value)
            }
            signature = build_argument_disk_spec_sig(
                child_index_and_path,
                value,
                ArgMetadata(Template, self.name),
                self.pruning_paths,
                (*self.parent_path, *path) if self.parent_path is not None else None,
                schemas,
            )
            if isinstance(signature, _FailFastcache):
                raise UncacheableFinalValueError("Data-oriented tuple member cannot be disk cached")

            return ("data_oriented", signature)

        if isinstance(value, Tensor):
            value = value._unwrap()
        key = super()._describe(value, path)
        kind = key[0]
        if kind in ("field", "native"):
            raise UncacheableFinalValueError("Tuple captures contain a field or native compiler object")

        if kind == "array":
            signature = build_argument_disk_spec_sig(
                tuple(map(str, path)),
                value,
                ArgMetadata(NdarrayType(), self.name),
            )
            if isinstance(signature, _FailFastcache):
                raise UncacheableFinalValueError("Tuple array cannot be disk cached")

            return (kind, signature)

        if kind in ("function", "bound_function"):
            source_info, _ = get_source_info_and_src(value.wrapper.func)
            function_key = (source_info.filepath, source_info.start_lineno, hash_kernel(source_info))
            return (kind, function_key, *key[2:])

        if kind == "tuple" or (kind == "constant" and isinstance(key[1], type)):
            cls = key[1]
            return (kind, (cls.__module__, cls.__qualname__), *key[2:])

        return key


def build_tuple_disk_spec_sig(
    value: Tuple,
    name: str,
    index_and_path: tuple[str, ...],
    pruning_paths: set[ArgumentPath] | None,
    parent_path: ArgumentPath | None,
) -> str | _FailFastcache:
    """Hash tuple captures with the same constant/runtime distinction as their memory signature."""
    try:
        return repr(_DiskTupleSchema(value, name, index_and_path, pruning_paths, parent_path).key)

    except (UncacheableFinalValueError, OSError):
        # Fields and functions without readable source retain the normal compilation path.
        return _FailFastcache()
