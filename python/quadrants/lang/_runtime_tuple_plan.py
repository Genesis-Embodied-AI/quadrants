"""Build structural specialization keys for mutable tuple capture graphs."""

import dataclasses
from typing import Any

import numpy as np

from quadrants._tensor_wrapper import Tensor
from quadrants.lang._final.final_constant_values import (
    get_final_value_spec_sig,
)
from quadrants.lang._final.final_dataclass_fields import final_field_names
from quadrants.lang._kernel_specialization_mapper_hotpath import (
    _build_argument_mem_spec_sig,
    _ExprCxx,
)
from quadrants.lang._kernel_types import SpecSigTarget
from quadrants.lang._ndarray import Ndarray
from quadrants.lang._quadrants_callable import BoundQuadrantsCallable, QuadrantsCallable
from quadrants.lang._runtime_typing.dataclass_schemas import infer_member_type
from quadrants.lang.exception import QuadrantsRuntimeTypeError
from quadrants.lang.expr import Expr
from quadrants.lang.field import Field
from quadrants.lang.snode import SNode
from quadrants.lang.util import is_data_oriented, uses_template_primitives
from quadrants.types.annotations import template
from quadrants.types.ndarray_type import NdarrayType

_ARRAY_ANNOTATION = NdarrayType()


class TuplePlan:
    def __init__(
        self, value: Any, name: str, raise_on_templated_floats: bool = False
    ) -> None:
        self.value = value
        self.arrays = []
        self.scalars = []
        self.dataclass_paths = []
        self._seen = {}
        self._visiting = set()
        self.name = name
        self.raise_on_templated_floats = raise_on_templated_floats
        self.key = self._describe(value, ())
        del self._seen, self._visiting

    def _describe(
        self, value: Any, path: tuple[str | int, ...], runtime_scalar: bool = False
    ) -> tuple:
        if isinstance(value, Tensor):
            value = value._unwrap()
        if value is None:
            return ("none",)
        if isinstance(value, (bool, int, float, np.number, np.bool_)):
            if runtime_scalar:
                dtype, _ = infer_member_type(value, self.name, frozenset())
                self.scalars.append((path, dtype))
                return ("scalar", dtype)
            if self.raise_on_templated_floats and isinstance(
                value, (float, np.floating)
            ):
                raise ValueError("Floats not allowed as templated types.")
            return (
                "constant",
                get_final_value_spec_sig(value, spec_sig_target=SpecSigTarget.MEMORY),
            )
        if isinstance(value, (str, bytes)):
            return ("constant", type(value), value)
        if isinstance(value, QuadrantsCallable):
            if not value._is_quadrants_function:
                raise QuadrantsRuntimeTypeError(
                    f"Tuple member {self.name}{path} must be a qd.func, not a kernel"
                )
            return ("function", value.wrapper)
        if isinstance(value, BoundQuadrantsCallable):
            return (
                "bound_function",
                value.wrapper,
                self._describe(value.instance, (*path, "instance")),
            )
        if isinstance(value, Field):
            return ("field", value)
        if isinstance(value, (Expr, _ExprCxx, SNode)):
            return (
                "native",
                type(value),
                _build_argument_mem_spec_sig(False, value, template, self.name),
            )
        if dataclasses.is_dataclass(value):
            self.dataclass_paths.append(path)
        identity = id(value)
        if identity in self._visiting:
            raise QuadrantsRuntimeTypeError(
                f"Tuple member {self.name}{path} contains a cycle"
            )
        if identity in self._seen:
            return ("alias", self._seen[identity])
        self._seen[identity] = len(self._seen)
        if isinstance(value, Ndarray):
            self.arrays.append((path, value))
            return (
                "array",
                _build_argument_mem_spec_sig(
                    False, value, _ARRAY_ANNOTATION, self.name
                ),
            )
        self._visiting.add(identity)
        try:
            if isinstance(value, tuple):
                return (
                    "tuple",
                    type(value),
                    tuple(
                        self._describe(child, (*path, i))
                        for i, child in enumerate(value)
                    ),
                )
            if hasattr(type(value), "__dataclass_fields__"):
                finals = final_field_names(type(value))
                return (
                    "dataclass",
                    type(value),
                    tuple(
                        (
                            field.name,
                            (
                                self._constant_key(getattr(value, field.name))
                                if field.name in finals
                                else self._describe(
                                    getattr(value, field.name),
                                    (*path, field.name),
                                    runtime_scalar=True,
                                )
                            ),
                        )
                        for field in dataclasses.fields(value)
                    ),
                )
            if is_data_oriented(value):
                # Bound Quadrants methods are cached in the instance dictionary by the descriptor. They are not
                # independent captures; describing them would walk straight back into the same instance.
                entries = tuple(
                    (key, child)
                    for key, child in vars(value).items()
                    if not key.startswith("_qd_")
                    and not isinstance(
                        getattr(type(value), key, None), QuadrantsCallable
                    )
                )
                runtime_primitives = not uses_template_primitives(value)
                return (
                    "object",
                    type(value),
                    tuple(
                        (key, self._describe(child, (*path, key), runtime_primitives))
                        for key, child in entries
                    ),
                )
        finally:
            self._visiting.remove(identity)
        raise QuadrantsRuntimeTypeError(
            f"Tuple member {self.name}{path} has unsupported runtime type {type(value).__name__}"
        )

    def _constant_key(self, value: Any) -> tuple:
        if self.raise_on_templated_floats and isinstance(value, (float, np.floating)):
            raise ValueError("Floats not allowed as templated types.")
        return get_final_value_spec_sig(value, spec_sig_target=SpecSigTarget.MEMORY)

    def validate_templated_floats(self) -> None:
        TuplePlan(self.value, self.name, raise_on_templated_floats=True)
