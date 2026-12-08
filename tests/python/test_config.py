import os
import pathlib
import subprocess
import sys

import pytest

import quadrants as qd
from quadrants.lang import impl

from tests.helpers import test_utils

RET_SUCCESS = 42


def config_debug_dump_path_child(args: list[str]) -> None:
    print("args", args)
    arch = args[0]
    tmp_path = args[1]
    specify_path = args[2].lower() == "true"
    print("tmp_path", tmp_path)
    if specify_path:
        qd.init(debug_dump_path=tmp_path, arch=getattr(qd, arch), ir_keyed_disk_cache=False)
    else:
        qd.init(arch=getattr(qd, arch), ir_keyed_disk_cache=False)

    @qd.kernel(pure=True)
    def k1():
        print("hello")

    k1()
    sys.exit(RET_SUCCESS)


@pytest.mark.parametrize("specify_path", [False, True])
@test_utils.test()
def test_config_debug_dump_path(specify_path: bool, tmp_path: pathlib.Path):
    if not specify_path and sys.platform == "win32":
        pytest.skip("Default debug_dump_path for windows not supported")
    tmp_path.mkdir(exist_ok=True)
    assert qd.lang is not None
    arch = qd.lang.impl.current_cfg().arch.name
    cmd_line = [sys.executable, __file__, config_debug_dump_path_child.__name__, arch, str(tmp_path), str(specify_path)]
    print(cmd_line)
    env = dict(os.environ)
    env["PYTHONPATH"] = "."
    env["QD_DUMP_IR"] = "1"
    proc = subprocess.run(
        cmd_line,
        capture_output=True,
        text=True,
        env=env,
    )
    if proc.returncode != RET_SUCCESS:
        print(" ".join(cmd_line))
        print(proc.stdout)  # needs to do this to see error messages
        print("-" * 100)
        print(proc.stderr)
    assert proc.returncode == RET_SUCCESS
    if specify_path:
        assert len(list(tmp_path.glob("*"))) > 0
    else:
        assert len(list(pathlib.Path("/tmp/ir").glob("*"))) > 0


# The following lines are critical for the tests to work. If they are missing, the test will
# incorrectly pass, without doing anything.
if __name__ == "__main__":
    globals()[sys.argv[1]](sys.argv[2:])


@pytest.mark.parametrize(
    "suffix,value",
    [
        ("", False),
        ("_file_path", "/tmp/qd-cache-options"),
        ("_cleaning_policy", "fifo"),
        ("_max_size_of_files", 123456),
        ("_cleaning_factor", 0.5),
    ],
)
@pytest.mark.parametrize("from_environment", [False, True])
def test_disk_cache_option_aliases(
    suffix: str, value: object, from_environment: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that old disk-cache options warn and configure the same values as their replacement names."""
    old_name = "offline_cache" + suffix
    new_name = "ir_keyed_disk_cache" + suffix
    for name in (old_name, new_name):
        monkeypatch.delenv("QD_" + name.upper(), raising=False)
    environment_value = str(int(value)) if isinstance(value, bool) else str(value)
    if from_environment:
        monkeypatch.setenv("QD_" + new_name.upper(), environment_value)
        qd.init(arch=qd.cpu, _test_mode=True)
        monkeypatch.delenv("QD_" + new_name.upper())
    else:
        qd.init(arch=qd.cpu, _test_mode=True, **{new_name: value})
    assert getattr(impl.default_cfg(), new_name) == value
    options = {} if from_environment else {old_name: value}
    if from_environment:
        monkeypatch.setenv("QD_" + old_name.upper(), environment_value)
    with pytest.warns(DeprecationWarning, match=old_name):
        qd.init(arch=qd.cpu, _test_mode=True, **options)
    assert getattr(impl.default_cfg(), new_name) == value
    assert getattr(impl.default_cfg(), old_name) == value
    with pytest.raises(ValueError, match="Cannot specify both"):
        qd.init(arch=qd.cpu, _test_mode=True, **options, **{new_name: value})
    qd.reset()
