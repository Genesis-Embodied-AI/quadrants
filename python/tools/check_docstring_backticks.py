"""Reject double backticks on added Python docstring lines relative to a PR's merge base."""

from __future__ import annotations

import argparse
import ast
import io
import re
import subprocess
import tokenize
from pathlib import Path

_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", re.MULTILINE)


def run_git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args])


def get_added_lines(diff: str) -> set[int]:
    """Read new-side ranges from a zero-context diff, ignoring deletion-only hunks."""
    lines = set()
    for match in _HUNK.finditer(diff):
        start = int(match[1])
        count = int(match[2]) if match[2] is not None else 1
        lines.update(range(start, start + count))
    return lines


def find_violations(source: str, added_lines: set[int]) -> list[int]:
    """Return changed lines containing double backticks inside actual docstring tokens."""
    tree = ast.parse(source)
    spans = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                value = first.value
                if isinstance(value.value, str):
                    spans.append(((value.lineno, value.col_offset), (value.end_lineno, value.end_col_offset)))

    source_lines = source.splitlines(keepends=True)
    violations = set()
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type != tokenize.STRING:
            continue
        # AST columns are UTF-8 byte offsets; tokenizer columns count characters.
        start = (token.start[0], len(source_lines[token.start[0] - 1][: token.start[1]].encode("utf-8")))
        end = (token.end[0], len(source_lines[token.end[0] - 1][: token.end[1]].encode("utf-8")))
        if not any(left <= start and end <= right for left, right in spans):
            continue
        for offset, line in enumerate(token.string.splitlines()):
            number = token.start[0] + offset
            if number in added_lines and "`" * 2 in line:
                violations.add(number)
    return sorted(violations)


def check_changes(base_ref: str, head_ref: str) -> int:
    """Inspect committed head sources, comparing only changes since the merge base."""
    base = run_git("merge-base", base_ref, head_ref).decode().strip()
    head = run_git("rev-parse", "--verify", head_ref).decode().strip()
    entries = run_git("diff", "--name-status", "-z", "--find-renames", "--diff-filter=ACMRT", base, head).split(b"\0")
    failed = False
    index = 0
    while index < len(entries) - 1:
        status = entries[index].decode()
        path = entries[index + 1].decode("utf-8", "surrogateescape")
        index += 2
        paths = [path]
        if status.startswith(("R", "C")):
            path = entries[index].decode("utf-8", "surrogateescape")
            paths.append(path)
            index += 1
        if Path(path).suffix not in (".py", ".pyi"):
            continue
        diff = run_git(
            "--literal-pathspecs",
            "diff",
            "--no-ext-diff",
            "--no-textconv",
            "--find-renames",
            "--unified=0",
            base,
            head,
            "--",
            *paths,
        ).decode("utf-8", "surrogateescape")
        added_lines = get_added_lines(diff)
        if not added_lines:
            continue
        try:
            raw = run_git("show", f"{head}:{path}")
            encoding, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
            source = raw.decode(encoding)
            violations = find_violations(source, added_lines)
        except (SyntaxError, UnicodeError, tokenize.TokenError) as error:
            print(f"{path}: cannot inspect docstrings: {error}")
            failed = True
            continue
        for line in violations:
            print(f"{path}:{line}: double backticks in an added docstring line; use single backticks")
            failed = True
    print("FAIL: docstring check failed." if failed else "PASS: no double backticks in added docstring lines.")
    return int(failed)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-ref", required=True, help="PR base branch or commit")
    parser.add_argument("--head-ref", default="HEAD", help="PR head commit (default: HEAD)")
    args = parser.parse_args()
    return check_changes(args.base_ref, args.head_ref)


if __name__ == "__main__":
    raise SystemExit(main())
