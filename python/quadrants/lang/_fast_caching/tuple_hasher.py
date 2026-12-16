"""Build process-independent signatures using the runtime tuple traversal."""

from typing import Any

from quadrants.lang._final.final_class_identity import UncacheableFinalValueError
from quadrants.lang._kernel_types import SpecSigTarget
from quadrants.lang._name_utils import ArgumentPath, format_argument_path
from quadrants.lang._qd_tuple import Tuple
from quadrants.lang._runtime_typing._qd_tuple_schemas import TupleSchema
from quadrants.lang._runtime_typing.dataclass_in_data_oriented import (
    _cached_collect_dataclass_paths_in_data_oriented,
)
from quadrants.lang._runtime_typing.dataclass_schemas import (
    cached_infer_dataclass_schema,
)
from quadrants.lang._runtime_typing.tuple_specialization_signatures import (
    TupleMemorySpecializationSignatureBuilder,
)
from quadrants.lang._runtime_typing.types import TupleElementSchema
from quadrants.lang.kernel_arguments import ArgMetadata
from quadrants.lang.util import get_member_at_path
from quadrants.types.annotations import Template

from .args_hasher import _FailFastcache, build_argument_disk_spec_sig


class _TupleDiskSpecializationSignatureBuilder(TupleMemorySpecializationSignatureBuilder):
    """Keep the tuple traversal and alias numbering, replacing process-local key components."""

    _spec_sig_target = SpecSigTarget.DISK

    def __init__(
        self,
        name: str,
        index_and_path: tuple[str, ...],
        pruning_paths: set[ArgumentPath] | None,
        parent_path: ArgumentPath | None,
    ) -> None:
        self.index_and_path = index_and_path
        self.pruning_paths = pruning_paths
        self.parent_path = parent_path
        super().__init__(name)

    def _get_type_signature(self, cls: type) -> tuple[str, str]:
        return (cls.__module__, cls.__qualname__)

    def _build_leaf_spec_sig(self, value: Any, schema: TupleElementSchema, path: tuple[str | int, ...]) -> tuple:
        kind = schema.kind
        if kind == "data_oriented":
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

        if kind in ("field", "native"):
            raise UncacheableFinalValueError("Tuple captures contain a field or native compiler object")

        if kind == "array":
            signature = build_argument_disk_spec_sig(
                tuple(map(str, path)),
                value,
                ArgMetadata(schema.annotation, self.name),
            )
            if isinstance(signature, _FailFastcache):
                raise UncacheableFinalValueError("Tuple array cannot be disk cached")

            return (kind, signature)

        return super()._build_leaf_spec_sig(value, schema, path)


def build_tuple_disk_spec_sig(
    value: Tuple,
    name: str,
    index_and_path: tuple[str, ...],
    pruning_paths: set[ArgumentPath] | None,
    parent_path: ArgumentPath | None,
) -> str | _FailFastcache:
    """Hash tuple captures with the same constant/runtime distinction as their memory signature."""
    try:
        schema = TupleSchema(value, name)
        builder = _TupleDiskSpecializationSignatureBuilder(name, index_and_path, pruning_paths, parent_path)
        return repr(builder.build_spec_sig(value, schema.root))

    except (UncacheableFinalValueError, OSError):
        # Fields and handlers without readable source retain the normal compilation path.
        return _FailFastcache()
