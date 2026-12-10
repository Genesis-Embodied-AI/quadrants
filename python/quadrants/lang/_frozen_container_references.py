"""Freeze only container references on a compiled kernel's used attribute paths."""

from collections.abc import Sequence
from typing import Any

from quadrants._tensor_wrapper import _TENSOR_WRAPPER_TYPES
from quadrants.lang._weak_identity_cache import WeakIdentityCache
from quadrants.lang.exception import QuadrantsRuntimeTypeError
from quadrants.lang.kernel_arguments import ArgMetadata
from quadrants.lang.util import is_data_oriented, is_dataclass_instance

_frozen_names: WeakIdentityCache[set[str]] = WeakIdentityCache()


def check_container(value: Any) -> bool:
    """Recognize structured objects and Python collections handled by these reference guards."""
    return is_dataclass_instance(value) or is_data_oriented(value) or isinstance(value, (tuple, list, dict, set))


def reject_mutable_collections(value: Any) -> None:
    """Reject used mutable collections, including those nested inside tuples."""
    if isinstance(value, (list, dict, set)):
        raise QuadrantsRuntimeTypeError("Mutable Python collections on used kernel paths are unsupported; use tuples.")

    if isinstance(value, tuple):
        for item in value:
            reject_mutable_collections(item)


def _install_assignment_guards(cls: type) -> None:
    """Preserve existing setters and deleters while rejecting changes to frozen references."""
    if vars(cls).get("_qd_frozen_reference_guards", False):
        return

    original_setattr = getattr(cls, "__setattr__")
    original_delattr = getattr(cls, "__delattr__")

    def guarded_setattr(self: Any, name: str, value: Any) -> None:
        """Reject replacement of a reference already used by a kernel."""
        names = _frozen_names.get(self)
        if names is not None and name in names and getattr(self, name) is not value:
            raise QuadrantsRuntimeTypeError(
                f"Container reference {type(self).__name__}.{name} is frozen after kernel use."
            )

        original_setattr(self, name, value)

    def guarded_delattr(self: Any, name: str) -> None:
        """Reject deletion of a reference already used by a kernel."""
        names = _frozen_names.get(self)
        if names is not None and name in names:
            raise QuadrantsRuntimeTypeError(
                f"Container reference {type(self).__name__}.{name} is frozen after kernel use."
            )

        original_delattr(self, name)

    setattr(cls, "__setattr__", guarded_setattr)
    setattr(cls, "__delattr__", guarded_delattr)
    setattr(cls, "_qd_frozen_reference_guards", True)


def _freeze_reference(owner: Any, name: str) -> None:
    """Record a used attribute without retaining its owner or referenced value."""
    if isinstance(owner, tuple) or getattr(getattr(type(owner), "__dataclass_params__", None), "frozen", False):
        return

    names = _frozen_names.get(owner)
    if names is None:
        names = set()
        try:
            _frozen_names[owner] = names
        except TypeError as error:
            raise QuadrantsRuntimeTypeError(
                f"{type(owner).__name__} must support weak references to freeze its used container references. "
                "For a slotted dataclass, use weakref_slot=True."
            ) from error

        _install_assignment_guards(type(owner))
    names.add(name)


def freeze_used_container_references(
    args: tuple[Any, ...],
    arg_metas: Sequence[ArgMetadata],
    used_paths: set[str],
    runtime_scalar_paths: Sequence[tuple[int, int, tuple[str, ...], str]],
) -> None:
    """Reuse compiled pruning paths to freeze references, including on memory and disk cache hits.

    Only container-valued attributes are frozen. Scalar, array and field values remain governed by their existing
    launch rules. Additional kernels extend each owner's frozen-name set without restricting unused attributes.
    """
    args_by_name = {meta.name: arg for meta, arg in zip(arg_metas, args)}
    paths = []
    for flat in used_paths:
        parts = flat.split("__qd_")
        if len(parts) > 2 and parts[1] in args_by_name:
            paths.append((args_by_name[parts[1]], parts[2:]))
    paths.extend((args[arg_idx], chain) for _, arg_idx, chain, _ in runtime_scalar_paths)
    visited: set[tuple[int, str]] = set()
    for root, chain in paths:
        owner = root
        for name in chain:
            if type(owner) in _TENSOR_WRAPPER_TYPES:
                owner = owner._unwrap()
            if not (is_dataclass_instance(owner) or is_data_oriented(owner)):
                break
            value = getattr(owner, name)
            identity = (id(owner), name)
            if identity not in visited:
                visited.add(identity)
                if check_container(value):
                    reject_mutable_collections(value)
                    _freeze_reference(owner, name)
            owner = value


def rebase_used_alias_paths(
    args: tuple[Any, ...], arg_metas: Sequence[ArgMetadata], used_paths: set[str], source_paths: set[str]
) -> None:
    """Route shared members through source-used aliases before declaring the final kernel arguments.

    Discovery binds a shared object through its first stored route. If source code only uses another route, retaining
    the first route would freeze an unused reference and read from it at launch. Rebase that binding onto a used route.
    """
    args_by_name = {meta.name: arg for meta, arg in zip(arg_metas, args)}
    routes_by_identity: dict[int, str] = {}
    source_prefixes: set[str] = set()
    for flat in sorted(source_paths):
        parts = flat.split("__qd_")
        if len(parts) < 3 or parts[1] not in args_by_name:
            continue
        value = args_by_name[parts[1]]
        prefix = f"__qd_{parts[1]}"
        for name in parts[2:]:
            source_prefixes.add(prefix)
            if not (is_dataclass_instance(value) or is_data_oriented(value)):
                break
            routes_by_identity.setdefault(id(value), prefix)
            value = getattr(value, name)
            prefix += f"__qd_{name}"
        if is_dataclass_instance(value) or is_data_oriented(value):
            source_prefixes.add(prefix)
            routes_by_identity.setdefault(id(value), prefix)

    rewritten = set()
    for original_flat in used_paths:
        flat = _normalize_member_path(original_flat, arg_metas)
        parts = flat.split("__qd_")
        if len(parts) < 3 or parts[1] not in args_by_name:
            rewritten.add(flat)
            continue
        value = args_by_name[parts[1]]
        prefix = f"__qd_{parts[1]}"
        replacement = flat
        for index, name in enumerate(parts[2:], 2):
            candidate = routes_by_identity.get(id(value))
            if prefix not in source_prefixes and candidate is not None:
                replacement = candidate + "__qd_" + "__qd_".join(parts[index:])
                break
            if not (is_dataclass_instance(value) or is_data_oriented(value)):
                break
            value = getattr(value, name)
            prefix += f"__qd_{name}"
        else:
            candidate = routes_by_identity.get(id(value))
            if flat not in source_prefixes and candidate is not None:
                replacement = candidate
        if original_flat.startswith("__qd_doprim_"):
            parts = replacement.split("__qd_")
            arg_idx = next(i for i, meta in enumerate(arg_metas) if meta.name == parts[1])
            replacement = f"__qd_doprim_{arg_idx}__{'__'.join(parts[2:])}"
        rewritten.add(replacement)
    used_paths.clear()
    used_paths.update(rewritten)


def canonicalize_bound_member_paths(
    args: tuple[Any, ...],
    arg_metas: Sequence[ArgMetadata],
    source_paths: set[str],
    bindings: dict[tuple[int, str], Any],
) -> None:
    """Keep source container routes while mapping shared scalar leaves to their declared kernel input."""
    args_by_name = {meta.name: arg for meta, arg in zip(arg_metas, args)}
    canonical = set()
    for flat in source_paths:
        parts = flat.split("__qd_")
        binding = None
        if len(parts) > 2 and parts[1] in args_by_name:
            owner = args_by_name[parts[1]]
            for name in parts[2:]:
                if not (is_dataclass_instance(owner) or is_data_oriented(owner)):
                    binding = None
                    break
                binding = bindings.get((id(owner), name))
                owner = getattr(owner, name)
        canonical.add(binding.name if binding is not None else flat)
    source_paths.clear()
    source_paths.update(canonical)


def _normalize_member_path(flat: str, arg_metas: Sequence[ArgMetadata]) -> str:
    """Translate a runtime-scalar parameter name to the normal attribute-path spelling."""
    if flat.startswith("__qd_doprim_"):
        arg_idx, *chain = flat[len("__qd_doprim_") :].split("__")
        return "__qd_" + "__qd_".join([arg_metas[int(arg_idx)].name, *chain])

    return flat


def get_used_attribute_prefixes(used_paths: set[str], arg_metas: Sequence[ArgMetadata]) -> set[str]:
    """Expand recorded member paths into their attribute prefixes for enforcing-pass discovery."""
    prefixes = set()
    for path in used_paths:
        parts = _normalize_member_path(path, arg_metas).split("__qd_")
        for end in range(2, len(parts) + 1):
            prefixes.add("__qd_".join(parts[:end]))
    return prefixes
