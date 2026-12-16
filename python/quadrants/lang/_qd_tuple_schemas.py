"""Build and cache schemas describing qd.Tuple contents and specialization signatures."""

from typing import Any, cast
from weakref import ref

import numpy as np

from quadrants._tensor_wrapper import Tensor
from quadrants.lang import impl
from quadrants.lang._final.final_constant_values import (
    get_final_value_spec_sig,
)
from quadrants.lang._kernel_specialization_mapper_hotpath import (
    _build_argument_mem_spec_sig,
    _ExprCxx,
)
from quadrants.lang._kernel_types import SpecSigTarget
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
from quadrants.types.ndarray_type import NdarrayType

_ARRAY_ANNOTATION = NdarrayType()


class TupleSchema:
    _spec_sig_target = SpecSigTarget.MEMORY

    def __init__(self, value: Any, name: str) -> None:
        self.needs_member_check = False
        self.dataclass_paths = []
        self.data_oriented_paths = []
        self._seen = {}
        self._visiting = set()
        self.name = name
        self.key = self._describe(value, ())
        del self._seen, self._visiting

    def _describe(self, value: Any, path: tuple[str | int, ...]) -> tuple:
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
            return ("data_oriented", _build_argument_mem_spec_sig(value, template, self.name))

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
            if is_data_oriented(value.instance):
                raise QuadrantsRuntimeTypeError(
                    "Pass the data-oriented object as a tuple element, not its bound method"
                )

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
                _build_argument_mem_spec_sig(value, template, self.name),
            )
        identity = id(value)
        if identity in self._visiting:
            raise QuadrantsRuntimeTypeError(f"Tuple member {self.name}{path} contains a cycle")
        if identity in self._seen:
            return ("alias", self._seen[identity])
        self._seen[identity] = len(self._seen)
        if isinstance(value, Ndarray):
            return (
                "array",
                _build_argument_mem_spec_sig(value, _ARRAY_ANNOTATION, self.name),
            )
        self._visiting.add(identity)
        try:
            if isinstance(value, Tuple):
                return (
                    "tuple",
                    type(value),
                    tuple(self._describe(child, (*path, i)) for i, child in enumerate(value)),
                )
        finally:
            self._visiting.remove(identity)
        raise QuadrantsRuntimeTypeError(
            f"Tuple member {self.name}{path} has unsupported runtime type {type(value).__name__}"
        )

    def _constant_key(self, value: Any) -> tuple:
        self.needs_member_check |= type(value) not in (bool, int, float, str)
        return get_final_value_spec_sig(value, spec_sig_target=self._spec_sig_target)


_schemas: WeakIdentityCache[TupleSchema] = WeakIdentityCache()
_reset_registered = False


def create_tuple_annotation(value: Tuple, name: str) -> template:
    global _reset_registered
    if not _reset_registered:
        impl.on_reset(_schemas.clear)
        _reset_registered = True
    schema = _schemas.get(value)
    if schema is None:
        schema = TupleSchema(value, name)
        if not schema.needs_member_check:
            _schemas[value] = schema
    annotation = template()
    cast(Any, annotation)._qd_tuple_schema = schema
    return annotation
