"""Build process-independent signatures using the runtime tuple traversal."""

import dataclasses
from typing import Any

from quadrants._tensor_wrapper import Tensor
from quadrants._tuple import Tuple
from quadrants.lang._final.final_class_identity import UncacheableFinalValueError
from quadrants.lang._kernel_types import SpecSigTarget
from quadrants.lang._runtime_tuple_plan import TuplePlan
from quadrants.lang._runtime_typing.types import (
    RuntimeDataclassSchema,
    is_runtime_dataclass_schema,
)
from quadrants.lang._wrap_inspect import get_source_info_and_src
from quadrants.lang.kernel_arguments import ArgMetadata
from quadrants.types.ndarray_type import NdarrayType

from .args_hasher import (
    _FailFastcache,
    build_argument_disk_spec_sig,
    build_dataclass_disk_spec_sig,
)
from .function_hasher import hash_kernel


class _DiskTuplePlan(TuplePlan):
    """Keep the tuple traversal and alias numbering, replacing process-local key components."""

    _spec_sig_target = SpecSigTarget.DISK

    def _describe(self, value: Any, path: tuple[str | int, ...]) -> tuple:
        if isinstance(value, Tensor):
            value = value._unwrap()
        key = super()._describe(value, path)
        kind = key[0]
        if kind in ("field", "native"):
            raise UncacheableFinalValueError("Tuple captures contain a field or native compiler object")

        if kind == "array":
            signature = build_argument_disk_spec_sig(
                self.raise_on_templated_floats,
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

        if kind in ("tuple", "dataclass") or (kind == "constant" and isinstance(key[1], type)):
            cls = key[1]
            return (kind, (cls.__module__, cls.__qualname__), *key[2:])

        return key

    def _build_dataclass_signature(
        self, value: Any, schema: type[RuntimeDataclassSchema], path: tuple[str | int, ...]
    ) -> tuple:
        if self.raise_on_templated_floats:
            # The memory builder enforces the Final-float policy throughout nested dataclasses.
            super()._build_dataclass_signature(value, schema, path)
        signature = build_dataclass_disk_spec_sig(self.raise_on_templated_floats, tuple(map(str, path)), value, schema)
        if isinstance(signature, _FailFastcache):
            raise UncacheableFinalValueError("Tuple dataclass cannot be disk cached")

        return self._build_dataclass_type_key(schema), signature

    def _build_dataclass_type_key(self, schema: type[RuntimeDataclassSchema]) -> tuple:
        return (
            schema.__module__,
            schema.__qualname__,
            tuple(
                (field.name, self._build_dataclass_type_key(field.type))
                for field in dataclasses.fields(schema)
                if is_runtime_dataclass_schema(field.type)
            ),
        )


def build_tuple_disk_spec_sig(value: Tuple, name: str, raise_on_templated_floats: bool) -> str | _FailFastcache:
    """Hash tuple captures with the same constant/runtime distinction as their memory signature."""
    try:
        return repr(_DiskTuplePlan(value, name, raise_on_templated_floats).key)

    except (UncacheableFinalValueError, OSError):
        # Fields and functions without readable source retain the normal compilation path.
        return _FailFastcache()
