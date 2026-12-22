"""Types shared by runtime dataclass processing."""

import dataclasses
import functools
from types import MappingProxyType
from typing import (
    Any,
    ClassVar,
    Final,
    NamedTuple,
    NoReturn,
    Protocol,
    TypeAlias,
    TypeGuard,
)

from quadrants._lib.core.quadrants_python import DataTypeCxx
from quadrants.lang.matrix import MatrixType
from quadrants.types import ndarray_type


@dataclasses.dataclass(frozen=True, slots=True, eq=False)
class CompileTimeConstant:
    """Describe a compiled constant and its optional numeric expression dtype."""

    dtype: DataTypeCxx | None = None


@functools.cache
def get_compile_time_constant(dtype: DataTypeCxx | None = None) -> CompileTimeConstant:
    """Reuse one descriptor per dtype so member identity preserves schema interning."""
    return CompileTimeConstant(dtype)


def is_constant_member_type(member_type: Any) -> bool:
    """Recognize numeric, string, and enum members that have no runtime argument slot."""
    return member_type is Final or isinstance(member_type, CompileTimeConstant)


class DataclassOptions(Protocol):
    """Describe the attributes we read from Python's existing __dataclass_params__ object."""

    frozen: bool
    unsafe_hash: bool


class DataclassInstance(Protocol):
    """Describe the field metadata and decorator options shared by Python dataclass instances."""

    __dataclass_fields__: ClassVar[dict[str, dataclasses.Field[Any]]]
    __dataclass_params__: ClassVar[DataclassOptions]


class DataclassMember(NamedTuple):
    """Describe one inferred member in declaration order."""

    name: str
    type: Any


class DataclassSchema:
    """Describe inferred members without impersonating a Python dataclass class.

    Schemas are interned by source class and member type identity. Identity equality and hashing keep them suitable
    for compilation and launch caches, independently of the source class's metaclass behavior.

    Nested dataclass members must already have their schemas constructed or retrieved from the cache before this parent
    schema is constructed: its type signature incorporates each child schema's type signature.
    """

    __slots__ = ("dataclass_type", "fields", "has_deferred_errors", "type_signature", "final_names")

    def __init__(
        self,
        dataclass_type: type[DataclassInstance],
        fields: dict[str, DataclassMember],
        has_deferred_errors: bool,
    ) -> None:
        # Original Python dataclass class whose instances this schema describes.
        self.dataclass_type = dataclass_type
        # Read-only mapping of member names to runtime-inferred types, in declaration order.
        self.fields = MappingProxyType(fields.copy())
        # This schema or a nested schema has invalid members; report errors only if compilation uses those members.
        self.has_deferred_errors = has_deferred_errors
        # Process-local runtime type signature, not a signature of declared annotations or member values. Include the
        # source class identity and recursively inferred member types for in-memory kernel selection.
        self.type_signature = (
            id(dataclass_type),
            tuple(
                (name, field.type.type_signature if isinstance(field.type, DataclassSchema) else id(field.type))
                for name, field in fields.items()
            ),
        )
        # Members marked Final, whose values participate separately in compile-time specialization.
        self.final_names = frozenset(name for name, field in fields.items() if field.type is Final)


def is_frozen_dataclass(dataclass_type: type[DataclassInstance]) -> bool:
    """Treat frozen=True or unsafe_hash=True as a promise against field reassignment."""
    return dataclass_type.__dataclass_params__.frozen or dataclass_type.__dataclass_params__.unsafe_hash


def is_runtime_dataclass_schema(py_obj: object) -> TypeGuard[DataclassSchema]:
    """Recognize an inferred dataclass schema."""
    return isinstance(py_obj, DataclassSchema)


# Object identity maps to the retained object and its type-tagged constant specialization signature.
FinalValueMemorySpecializationSignatureCache: TypeAlias = dict[int, tuple[Any, tuple[Any, ...]]]

InferredMemberType: TypeAlias = (
    DataclassSchema | CompileTimeConstant | type | DataTypeCxx | ndarray_type.NdarrayType | MatrixType
)


class DeferredMemberType(NamedTuple):
    """Store what is wrong: the exception class, message, and optional debug type names.

    When created via _create_deferred_member_type, it is cached and can be shared by multiple members.

    An unsupported member in a schema gets this description instead of a normal inferred type. The schema cache key
    includes each member type's identity.
    """

    error_type: type[Exception]
    message: str
    # (type(py_obj).__module__, type(py_obj).__qualname__), e.g. ("builtins", "set"). Captured only with debug=True;
    # otherwise None. Store strings instead of the class so cached diagnostics do not keep application classes alive.
    runtime_type_names: tuple[str, str] | None = None

    def bind(self, dotted_argument_path: str) -> "DeferredMemberError":
        """Combine this description with a dotted argument path for a compiler error.

        The path starts with the argument name in the compiled code, followed by member names separated by dots.
        For example:

            dotted_argument_path = "state.inner.velocity"

        Here, "state" is the argument name, and "inner.velocity" identifies the member relative to that argument.
        """
        return DeferredMemberError(self, dotted_argument_path)


class DeferredMemberError(NamedTuple):
    """Combine the description from DeferredMemberType with where it occurred: the dotted argument path.

    An example dotted argument path is "state.velocity".

    Its raise_invalid_member_exception() method raises the error if compilation actually uses that member.
    """

    member_type: DeferredMemberType
    dotted_argument_path: str

    def raise_invalid_member_exception(self) -> NoReturn:
        """Raise the recorded error, formatting optional debug type names only when the member is used."""
        message = f"Dataclass member {self.dotted_argument_path!r}: {self.member_type.message}"
        if self.member_type.runtime_type_names is not None:
            module, qualname = self.member_type.runtime_type_names
            message += f" (runtime type: {module}.{qualname})"
        raise self.member_type.error_type(message)


class RuntimeDataclassMemorySpecializationSignature(tuple[Any, ...]):
    """Represent one dataclass argument's specialization signature for in-memory kernel selection.

    The tuple's field signatures and the attached schema's inferred type signature jointly determine hashing and
    equality. This object is one component of the complete kernel-call signature.
    """

    schema: DataclassSchema

    def __new__(
        cls, field_specialization_signatures: tuple[Any, ...], schema: DataclassSchema
    ) -> "RuntimeDataclassMemorySpecializationSignature":
        """Attach the inferred schema to the field specialization signatures."""
        result = super().__new__(cls, field_specialization_signatures)
        result.schema = schema
        return result

    def __hash__(self) -> int:
        """Hash the inferred type signature and field specialization signatures."""
        return hash((self.schema.type_signature, tuple(self)))

    def __eq__(self, other: object) -> bool:
        """Compare inferred type signatures and field specialization signatures."""
        return (
            type(other) is type(self)
            and self.schema.type_signature == other.schema.type_signature
            and tuple.__eq__(self, other)
        )

    def __ne__(self, other: object) -> bool:
        """Return whether the specialization signatures differ."""
        return not self == other
