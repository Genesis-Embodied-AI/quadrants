"""Build structural specialization keys for mutable tuple capture graphs."""

import dataclasses
from typing import Any
from weakref import ref

import numpy as np

from quadrants._tensor_wrapper import Tensor
from quadrants._tuple import Tuple
from quadrants.lang._container_aliases import _collect_container_ids_for_alias_detection
from quadrants.lang._final.final_constant_values import (
    get_final_value_spec_sig,
)
from quadrants.lang._kernel_specialization_mapper_hotpath import (
    _build_argument_mem_spec_sig,
    _ExprCxx,
)
from quadrants.lang._kernel_types import SpecSigTarget
from quadrants.lang._ndarray import Ndarray
from quadrants.lang._quadrants_callable import BoundQuadrantsCallable, QuadrantsCallable
from quadrants.lang._runtime_typing.dataclass_schemas import (
    cached_infer_dataclass_schema,
)
from quadrants.lang._runtime_typing.types import (
    DeferredMemberType,
    RuntimeDataclassSchema,
    is_runtime_dataclass_schema,
)
from quadrants.lang.exception import QuadrantsRuntimeTypeError
from quadrants.lang.expr import Expr
from quadrants.lang.field import Field
from quadrants.lang.snode import SNode
from quadrants.lang.util import is_data_oriented, is_dataclass_instance
from quadrants.types.annotations import template
from quadrants.types.ndarray_type import NdarrayType

_ARRAY_ANNOTATION = NdarrayType()


class TuplePlan:
    _spec_sig_target = SpecSigTarget.MEMORY

    def __init__(self, value: Any, name: str, raise_on_templated_floats: bool = False) -> None:
        self.needs_member_check = False
        self.dataclass_paths = []
        self._seen = {}
        self._visiting = set()
        self.name = name
        self.raise_on_templated_floats = raise_on_templated_floats
        self.key = self._describe(value, ())
        del self._seen, self._visiting

    def _describe(self, value: Any, path: tuple[str | int, ...]) -> tuple:
        if isinstance(value, tuple):
            raise QuadrantsRuntimeTypeError(f"Tuple member {self.name}{path}: use qd.Tuple(*value), not a Python tuple")

        if is_data_oriented(value):
            raise QuadrantsRuntimeTypeError(f"Tuple member {self.name}{path}: data-oriented objects are unsupported")

        if isinstance(value, Tensor):
            value = value._unwrap()
        if value is None:
            return ("none",)
        if isinstance(value, (bool, int, float, np.number, np.bool_)):
            return (
                "constant",
                self._constant_key(value),
            )
        if isinstance(value, (str, bytes)):
            return ("constant", type(value), value)
        if isinstance(value, QuadrantsCallable):
            if not value._is_quadrants_function:
                raise QuadrantsRuntimeTypeError(f"Tuple member {self.name}{path} must be a qd.func, not a kernel")
            return ("function", ref(value.wrapper))
        if isinstance(value, BoundQuadrantsCallable):
            return (
                "bound_function",
                ref(value.wrapper),
                self._describe(value.instance, (*path, "instance")),
            )
        if isinstance(value, Field):
            self.needs_member_check = True
            return ("field", value)
        if isinstance(value, (Expr, _ExprCxx, SNode)):
            self.needs_member_check = True
            return (
                "native",
                type(value),
                _build_argument_mem_spec_sig(False, value, template, self.name),
            )
        schema = None
        if is_dataclass_instance(value):
            self.dataclass_paths.append(path)
            schema = cached_infer_dataclass_schema(value, f"{self.name}{path}")
            self.needs_member_check |= schema._qd_needs_member_check
            if schema._qd_has_deferred_errors:
                self._validate_dataclass_schema(schema, f"{self.name}{path}")
        identity = id(value)
        if identity in self._visiting:
            raise QuadrantsRuntimeTypeError(f"Tuple member {self.name}{path} contains a cycle")
        if identity in self._seen:
            return ("alias", self._seen[identity])
        self._seen[identity] = len(self._seen)
        if isinstance(value, Ndarray):
            return (
                "array",
                _build_argument_mem_spec_sig(False, value, _ARRAY_ANNOTATION, self.name),
            )
        self._visiting.add(identity)
        try:
            if isinstance(value, Tuple):
                return (
                    "tuple",
                    type(value),
                    tuple(self._describe(child, (*path, i)) for i, child in enumerate(value)),
                )
            if schema is not None:
                # Preserve sharing with nested dataclasses, including ones reached through bound functions.
                aliases = tuple(
                    self._seen.setdefault(identity, len(self._seen))
                    for identity in _collect_container_ids_for_alias_detection(value)
                )
                return ("dataclass", type(value), aliases, self._build_dataclass_signature(value, schema, path))
        finally:
            self._visiting.remove(identity)
        raise QuadrantsRuntimeTypeError(
            f"Tuple member {self.name}{path} has unsupported runtime type {type(value).__name__}"
        )

    def _build_dataclass_signature(
        self, value: Any, schema: type[RuntimeDataclassSchema], path: tuple[str | int, ...]
    ) -> Any:
        return _build_argument_mem_spec_sig(self.raise_on_templated_floats, value, schema, f"{self.name}{path}")

    def _validate_dataclass_schema(self, schema: type[RuntimeDataclassSchema], path: str) -> None:
        # Tuple captures reject unsupported members during discovery, before compilation can prune them.
        for field in dataclasses.fields(schema):
            member_path = f"{path}.{field.name}"
            if isinstance(field.type, DeferredMemberType):
                field.type.bind(member_path).raise_invalid_member_exception()
            if is_runtime_dataclass_schema(field.type) and field.type._qd_has_deferred_errors:
                self._validate_dataclass_schema(field.type, member_path)

    def _constant_key(self, value: Any) -> tuple:
        self.needs_member_check |= type(value) not in (bool, int, float, str)
        if self.raise_on_templated_floats and isinstance(value, (float, np.floating)):
            raise ValueError("Floats not allowed as templated types.")

        return get_final_value_spec_sig(value, spec_sig_target=self._spec_sig_target)
