import importlib.util
import subprocess
from pathlib import Path

import pytest

_TOOL = Path(__file__).resolve().parents[1] / "check_docstring_backticks.py"
_spec = importlib.util.spec_from_file_location("check_docstring_backticks", _TOOL)
assert _spec is not None and _spec.loader is not None
checker = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(checker)
_PAIR = "`" * 2


@pytest.mark.parametrize(
    "source, expected",
    [
        ('"""PAIRmodulePAIR"""\n', [1]),
        ('class C:\n    """PAIRclassPAIR"""\n', [2]),
        ('def f():\n    """PAIRfunctionPAIR"""\n', [2]),
        ('async def f():\n    """PAIRasyncPAIR"""\n', [2]),
        ('def outer():\n    def inner():\n        """PAIRnestedPAIR"""\n', [3]),
        ('r"""PAIRrawPAIR"""\n', [1]),
        ('"""single `backticks`"""\n', []),
        ('# PAIRcommentPAIR\nvalue = "PAIRstringPAIR"\n', []),
        ('def f():\n    pass\n    """PAIRnot a docstringPAIR"""\n', []),
        ('"""clean"""; value = "PAIRstringPAIR"  # PAIRcommentPAIR\n', []),
        ('("clean"\n # PAIRcommentPAIR\n "PAIRdocstringPAIR")\n', [3]),
        ('("\\u00e9" "PAIRdocstringPAIR")\n', [1]),
    ],
)
def test_docstring_detection(source: str, expected: list[int]) -> None:
    assert checker.find_violations(source.replace("PAIR", _PAIR), set(range(1, 10))) == expected


def test_only_added_lines_inside_multiline_docstring() -> None:
    source = f'def f():\n    """Old {_PAIR}text{_PAIR}.\n    New {_PAIR}text{_PAIR}.\n    """\n'
    assert checker.find_violations(source, {3}) == [3]
    assert checker.find_violations(source, {1, 4}) == []


def test_hunk_ranges() -> None:
    diff = "@@ -1 +1 @@\n-old\n+new\n@@ -5,0 +6,2 @@\n+a\n+b\n@@ -10,2 +11,0 @@\n-x\n-y\n"
    assert checker.get_added_lines(diff) == {1, 6, 7}


def run_git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def commit_all(repo: Path) -> str:
    run_git(repo, "add", "-A")
    run_git(repo, "commit", "-qm", "fixture")
    return run_git(repo, "rev-parse", "HEAD")


def run_checker(repo: Path, base: str) -> subprocess.CompletedProcess[str]:
    import sys

    return subprocess.run(
        [sys.executable, str(_TOOL), "--base-ref", base], cwd=repo, capture_output=True, text=True, check=False
    )


def test_git_diff_scope_and_renames(tmp_path: Path) -> None:
    run_git(tmp_path, "init", "-q")
    run_git(tmp_path, "config", "user.email", "test@example.com")
    run_git(tmp_path, "config", "user.name", "Test")
    original = f'"""Old {_PAIR}docstring{_PAIR}.\nMore documentation.\n"""\nvalue = 1\n'
    path = tmp_path / "old name.py"
    path.write_text(original)
    base = commit_all(tmp_path)
    path.rename(tmp_path / "new name.py")
    path = tmp_path / "new name.py"
    path.write_text(original.replace("value = 1", "value = 2"))
    commit_all(tmp_path)
    assert run_checker(tmp_path, base).returncode == 0
    path.write_text(original.replace("More documentation.", f"More {_PAIR}documentation{_PAIR}."))
    commit_all(tmp_path)
    result = run_checker(tmp_path, base)
    assert result.returncode == 1
    assert "new name.py:2:" in result.stdout
    assert "new name.py:1:" not in result.stdout
    path.unlink()
    commit_all(tmp_path)
    assert run_checker(tmp_path, base).returncode == 0


def test_merge_base_new_stub_and_parse_failure(tmp_path: Path) -> None:
    run_git(tmp_path, "init", "-q")
    run_git(tmp_path, "config", "user.email", "test@example.com")
    run_git(tmp_path, "config", "user.name", "Test")
    (tmp_path / "base.txt").write_text("base\n")
    base = commit_all(tmp_path)
    run_git(tmp_path, "checkout", "-qb", "target")
    (tmp_path / "unrelated.py").write_text(f'"""{_PAIR}existing{_PAIR}"""\n')
    target = commit_all(tmp_path)
    run_git(tmp_path, "checkout", "--detach", base)
    path = tmp_path / "new.pyi"
    path.write_text('def f():\n    """clean"""\n')
    commit_all(tmp_path)
    assert run_checker(tmp_path, target).returncode == 0
    path.write_text(f'def f():\n    """{_PAIR}new{_PAIR}"""\n')
    commit_all(tmp_path)
    result = run_checker(tmp_path, target)
    assert result.returncode == 1
    assert "new.pyi:2:" in result.stdout
    assert "unrelated.py:" not in result.stdout
    path.write_text("def f(:\n")
    commit_all(tmp_path)
    result = run_checker(tmp_path, target)
    assert result.returncode == 1
    assert "cannot inspect docstrings" in result.stdout
