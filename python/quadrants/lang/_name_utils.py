"""Extract AST name components and format internal argument names."""

import ast


def extract_dotted_name_parts(ast_node: ast.expr) -> list[str] | None:
    """Return name components in lookup order, or None if the expression is not a name/attribute chain.

    Input: the expression tree for "module.typing.Final".
    Attribute
    |-- value: Attribute
    |   |-- value: Name("module")
    |   `-- attr: "typing"           <- a string
    `-- attr: "Final"                <- a string

    Output: ["module", "typing", "Final"].

    A plain Name("Final") produces ["Final"].

    The loop collects "Final", then "typing", and stops at Name("module"). Appending "module" and
    reversing puts the components in lookup order. Calls and subscripts, such as factory().Final or
    items[0].Final, return None. The input tree is not modified, and no Python objects are looked up.
    """
    name_parts = []
    current_node = ast_node
    while isinstance(current_node, ast.Attribute):
        name_parts.append(current_node.attr)
        current_node = current_node.value
    if not isinstance(current_node, ast.Name):
        return None
    name_parts.append(current_node.id)
    name_parts.reverse()
    return name_parts


def create_argument_path(parent_path: str, member_name: str) -> str:
    """Append a member name to an argument path, separated by a dot."""
    return f"{parent_path}.{member_name}"


def create_argument_path_from_parts(name_parts: list[str]) -> str:
    """Join name components into a dotted argument path; a single name passes through unchanged."""
    return ".".join(name_parts)


def format_argument_path_for_diagnostic(argument_name: str, path: tuple[str | int, ...] = ()) -> str:
    """Display tuple indices in brackets and attributes after dots, e.g. groups[0][1].values.

    Numeric components in an internal dotted argument name also represent tuple indices.
    This changes only the displayed path, not the stored lookup path or cache key.
    """
    root, *components = argument_name.split(".")
    result = root
    for component in (*components, *path):
        if isinstance(component, int) or component.isdecimal():
            result += f"[{component}]"
        else:
            result += f".{component}"
    return result
