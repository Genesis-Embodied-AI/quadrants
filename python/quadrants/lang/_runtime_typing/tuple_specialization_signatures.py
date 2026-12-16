"""Build tuple specialization signatures from inferred element schemas and current values."""

from typing import Any

from quadrants._tensor_wrapper import Tensor
from quadrants.lang._final.final_constant_values import get_final_value_spec_sig
from quadrants.lang._kernel_specialization_mapper_hotpath import (
    _build_argument_mem_spec_sig,
)
from quadrants.lang._kernel_types import SpecSigTarget
from quadrants.types.annotations import template

from .types import TupleElementSchema


class TupleMemorySpecializationSignatureBuilder:
    """Traverse a tuple schema, using the existing argument and Final-value signature builders for its leaves."""

    _spec_sig_target = SpecSigTarget.MEMORY

    def __init__(self, name: str) -> None:
        self.name = name

    def build_spec_sig(self, value: Any, schema: TupleElementSchema, path: tuple[str | int, ...] = ()) -> tuple:
        if isinstance(value, Tensor):
            value = value._unwrap()
        if schema.kind == "alias":
            return ("alias", schema.alias_index)

        if schema.kind == "tuple":
            return (
                "tuple",
                self._get_type_signature(type(value)),
                tuple(
                    self.build_spec_sig(child, element, (*path, i))
                    for i, (child, element) in enumerate(zip(value, schema.elements))
                ),
            )

        return self._build_leaf_spec_sig(value, schema, path)

    def _get_type_signature(self, cls: type) -> Any:
        return cls

    def _build_leaf_spec_sig(self, value: Any, schema: TupleElementSchema, path: tuple[str | int, ...]) -> tuple:
        kind = schema.kind
        if kind == "none":
            return ("none",)

        if kind == "constant":
            # Tuple scalars are compile-time constants; ordinary dataclass scalars remain runtime parameters.
            return ("constant", get_final_value_spec_sig(value, spec_sig_target=self._spec_sig_target))

        if kind == "string":
            return ("constant", self._get_type_signature(type(value)), value)

        if kind == "field":
            return ("field", value)

        if kind == "native":
            return ("native", type(value), _build_argument_mem_spec_sig(value, template, self.name))

        return (kind, _build_argument_mem_spec_sig(value, schema.annotation, self.name))
