"""Describe qd.Tuple elements and cache their inferred schemas and memory signatures."""

from typing import Any, cast

import numpy as np

from quadrants._tensor_wrapper import Tensor
from quadrants.lang import impl
from quadrants.lang._kernel_specialization_mapper_hotpath import _ExprCxx
from quadrants.lang._ndarray import Ndarray
from quadrants.lang._qd_tuple import Tuple
from quadrants.lang._quadrants_callable import BoundQuadrantsCallable, QuadrantsCallable
from quadrants.lang._weak_identity_cache import WeakIdentityCache
from quadrants.lang.exception import QuadrantsRuntimeTypeError
from quadrants.lang.expr import Expr
from quadrants.lang.field import Field
from quadrants.lang.snode import SNode
from quadrants.lang.util import is_data_oriented, is_dataclass_instance
from quadrants.types.annotations import template

from .member_types import infer_non_container_member_type
from .tuple_specialization_signatures import TupleMemorySpecializationSignatureBuilder
from .types import TupleElementSchema


class TupleSchema:
    def __init__(self, value: Tuple, name: str) -> None:
        self.needs_member_check = False
        self.dataclass_paths: list[tuple[str | int, ...]] = []
        self.data_oriented_paths: list[tuple[str | int, ...]] = []
        self._seen: dict[int, int] = {}
        self._visiting: set[int] = set()
        self.name = name
        self.root = self._infer_element_schema(value, ())
        del self._seen, self._visiting

    def _infer_element_schema(self, value: Any, path: tuple[str | int, ...]) -> TupleElementSchema:
        if is_dataclass_instance(value):
            raise QuadrantsRuntimeTypeError(
                f"Tuple member {self.name}{path}: Python dataclass elements are unsupported"
            )

        if isinstance(value, tuple):
            raise QuadrantsRuntimeTypeError(f"Tuple member {self.name}{path}: use qd.Tuple(*value), not a Python tuple")

        if is_data_oriented(value):
            # Reuse discovery for dataclasses stored on data-oriented objects.
            # pylint: disable=import-outside-toplevel
            from quadrants.lang._runtime_typing.dataclass_in_data_oriented import (
                _cached_collect_dataclass_paths_in_data_oriented,
            )

            self.data_oriented_paths.append(path)
            self.dataclass_paths.extend(
                (*path, *child_path) for child_path in _cached_collect_dataclass_paths_in_data_oriented(value)
            )
            return TupleElementSchema("data_oriented", template)

        if isinstance(value, Tensor):
            value = value._unwrap()
        if value is None:
            return TupleElementSchema("none", infer_non_container_member_type(value))

        if isinstance(value, (bool, int, float, np.number, np.bool_)):
            self.needs_member_check |= type(value) not in (bool, int, float, str)
            return TupleElementSchema("constant", infer_non_container_member_type(value))

        if isinstance(value, (str, bytes)):
            return TupleElementSchema("string", type(value))

        if isinstance(value, (QuadrantsCallable, BoundQuadrantsCallable)):
            raise QuadrantsRuntimeTypeError(
                f"Tuple member {self.name}{path}: functions and bound methods are unsupported; "
                "pass a callable data-oriented object instead"
            )

        if isinstance(value, Field):
            self.needs_member_check = True
            return TupleElementSchema("field", infer_non_container_member_type(value))

        if isinstance(value, (Expr, _ExprCxx, SNode)):
            self.needs_member_check = True
            return TupleElementSchema("native", type(value))

        identity = id(value)
        if identity in self._visiting:
            raise QuadrantsRuntimeTypeError(f"Tuple member {self.name}{path} contains a cycle")

        if identity in self._seen:
            return TupleElementSchema("alias", alias_index=self._seen[identity])

        self._seen[identity] = len(self._seen)
        if isinstance(value, Ndarray):
            return TupleElementSchema("array", infer_non_container_member_type(value))

        self._visiting.add(identity)
        try:
            if isinstance(value, Tuple):
                return TupleElementSchema(
                    "tuple",
                    type(value),
                    tuple(self._infer_element_schema(child, (*path, i)) for i, child in enumerate(value)),
                )

        finally:
            self._visiting.remove(identity)
        raise QuadrantsRuntimeTypeError(
            f"Tuple member {self.name}{path} has unsupported runtime type {type(value).__name__}"
        )


# Keep the finished memory signature beside the schema so cache hits do not traverse tuple elements.
_schemas: WeakIdentityCache[tuple[TupleSchema, tuple[Any, ...]]] = WeakIdentityCache()
_reset_registered = False


def create_tuple_annotation(value: Tuple, name: str) -> template:
    global _reset_registered
    if not _reset_registered:
        impl.on_reset(_schemas.clear)
        _reset_registered = True
    cached_entry = _schemas.get(value)
    if cached_entry is None:
        schema = TupleSchema(value, name)
        mem_spec_sig = TupleMemorySpecializationSignatureBuilder(name).build_spec_sig(value, schema.root)
        if not schema.needs_member_check:
            _schemas[value] = (schema, mem_spec_sig)
    else:
        schema, mem_spec_sig = cached_entry
    annotation = template()
    cast(Any, annotation)._qd_tuple_schema = schema
    cast(Any, annotation)._qd_tuple_mem_spec_sig = mem_spec_sig
    return annotation
