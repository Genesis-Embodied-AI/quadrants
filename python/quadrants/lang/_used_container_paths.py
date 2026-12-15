"""Keep shared container bindings on attribute paths accessed by the kernel."""

from collections.abc import Sequence
from typing import Any

from quadrants.lang.kernel_arguments import ArgMetadata
from quadrants.lang.util import is_data_oriented, is_dataclass_instance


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
    for argument_path in sorted(source_paths):
        parts = argument_path.split(".")
        if len(parts) < 2 or parts[0] not in args_by_name:
            continue
        value = args_by_name[parts[0]]
        prefix = parts[0]
        for name in parts[1:]:
            source_prefixes.add(prefix)
            if not (is_dataclass_instance(value) or is_data_oriented(value)):
                break
            routes_by_identity.setdefault(id(value), prefix)
            value = getattr(value, name)
            prefix += f".{name}"
        if is_dataclass_instance(value) or is_data_oriented(value):
            source_prefixes.add(prefix)
            routes_by_identity.setdefault(id(value), prefix)

    rewritten = set()
    for original_argument_path in used_paths:
        argument_path = original_argument_path
        parts = argument_path.split(".")
        if len(parts) < 2 or parts[0] not in args_by_name:
            rewritten.add(argument_path)
            continue
        value = args_by_name[parts[0]]
        if not is_data_oriented(value):
            rewritten.add(argument_path)
            continue

        prefix = parts[0]
        replacement = argument_path
        for index, name in enumerate(parts[1:], 1):
            candidate = routes_by_identity.get(id(value))
            if prefix not in source_prefixes and candidate is not None:
                replacement = candidate + "." + ".".join(parts[index:])
                break
            if not (is_dataclass_instance(value) or is_data_oriented(value)):
                break
            value = getattr(value, name)
            prefix += f".{name}"
        else:
            candidate = routes_by_identity.get(id(value))
            if argument_path not in source_prefixes and candidate is not None:
                replacement = candidate
        rewritten.add(replacement)
    used_paths.clear()
    used_paths.update(rewritten)


def canonicalize_bound_member_paths(
    args: tuple[Any, ...],
    arg_metas: Sequence[ArgMetadata],
    source_paths: set[str],
    bindings: dict[tuple[int, str], Any],
) -> None:
    """Map shared dataclass leaves to their declared input so launch does not supply duplicate arguments."""
    args_by_name = {meta.name: arg for meta, arg in zip(arg_metas, args)}
    canonical = set()
    for argument_path in source_paths:
        parts = argument_path.split(".")
        binding = None
        if len(parts) > 1 and parts[0] in args_by_name:
            parent = args_by_name[parts[0]]
            for name in parts[1:]:
                if not (is_dataclass_instance(parent) or is_data_oriented(parent)):
                    binding = None
                    break
                binding = bindings.get((id(parent), name))
                parent = getattr(parent, name)
        canonical.add(binding.name if binding is not None else argument_path)
    source_paths.clear()
    source_paths.update(canonical)
