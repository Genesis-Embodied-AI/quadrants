"""Run typed fastcache test children in fresh Python processes."""

import importlib
import os
import pathlib
import subprocess
import sys
from collections.abc import Callable
from typing import TypeVar, get_type_hints

from pydantic import BaseModel

_Args = TypeVar("_Args", bound=BaseModel)
_COMPLETED = "FASTCACHE_CHILD_COMPLETED"


def run_in_fresh_process(child: Callable[[_Args], None], args: _Args) -> str:
    """Run a child with validated arguments and return its stdout after checking successful completion."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(str(pathlib.Path(path).resolve()) for path in sys.path)
    result = subprocess.run(
        [sys.executable, "-m", "tests.helpers.fastcache", child.__module__, child.__name__, args.model_dump_json()],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    diagnostics = f"{child.__name__}: exit code {result.returncode}\n{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, diagnostics
    # A child that exits early with status zero must not silently pass.
    assert _COMPLETED in result.stdout.splitlines(), diagnostics
    return result.stdout


def run_child(module_name: str, child_name: str, serialized_args: str) -> None:
    """Validate serialized arguments using the child's annotation, then run its assertions."""
    child = getattr(importlib.import_module(module_name), child_name)
    argument_type = get_type_hints(child)["args"]
    args = argument_type.model_validate_json(serialized_args, strict=True)
    child(args)
    print(_COMPLETED)


if __name__ == "__main__":
    run_child(*sys.argv[1:])
