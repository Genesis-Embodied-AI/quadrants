import enum
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import pytest

import quadrants as qd

from tests.helpers import test_utils


def _check_fastcache_in_fresh_process(
    tmp_path: Path, scenario: str, arguments: list[Any], expect_hit: bool | None
) -> None:
    """Run one kernel launch in a fresh process using this test's shared disk-cache directory."""
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(str(Path(path or ".").resolve()) for path in sys.path)
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.python.test_runtime_dataclass_fast_cache",
            scenario,
            str(tmp_path),
            qd.lang.impl.current_cfg().arch.name,
            json.dumps(arguments),
            json.dumps(expect_hit),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert process.returncode == 0, process.stdout + process.stderr


def unused_deferred_members_allow_fastcache_reuse_child(initial_value: int) -> Any:
    @dataclass(frozen=True)
    class State:
        output: object
        unused: object

    @qd.kernel(fastcache=True)
    def run(state: qd.RuntimeTyped) -> None:
        state.output[0] += 1

    output = qd.ndarray(qd.i32, shape=1)
    output[0] = initial_value
    run(State(output, set()))
    assert output[0] == initial_value + 1
    return run


@test_utils.test(arch=qd.cpu)
def test_unused_deferred_members_allow_fastcache_reuse(tmp_path: Path) -> None:
    """Check that a fresh process loads fastcache code despite an unused unsupported dataclass member."""
    for initial_value, expect_hit in ((0, False), (7, True)):
        _check_fastcache_in_fresh_process(
            tmp_path, unused_deferred_members_allow_fastcache_reuse_child.__name__, [initial_value], expect_hit
        )


def nested_dataclass_aliases_allow_fastcache_reuse_child(
    num_alias_reads: int, shared_value: int, independent_value: int
) -> Any:
    @dataclass
    class State:
        value: int

    @qd.data_oriented
    class DataOriented:
        def __init__(self) -> None:
            self.first = State(shared_value)
            self.second = self.first
            self.used = State(independent_value)

    @qd.kernel(fastcache=True)
    def read(data_oriented_obj: qd.Template, alias_reads: qd.Template) -> qd.i32:
        if qd.static(alias_reads == 0):
            return data_oriented_obj.used.value

        elif qd.static(alias_reads == 1):
            return data_oriented_obj.first.value

        else:
            return data_oriented_obj.first.value + data_oriented_obj.second.value

    expected = independent_value if num_alias_reads == 0 else shared_value * num_alias_reads
    assert read(DataOriented(), num_alias_reads) == expected
    return read


@pytest.mark.parametrize("num_alias_reads", [0, 1, 2], ids=["unused", "one_alias", "both_aliases"])
@test_utils.test()
def test_nested_dataclass_aliases_allow_fastcache_reuse(num_alias_reads: int, tmp_path: Path) -> None:
    """Check cross-process fastcache reuse when neither, one, or both aliases of a nested dataclass are read."""
    for shared_value, independent_value, expect_hit in ((3, 9, False), (5, 15, True), (7, 11, True)):
        _check_fastcache_in_fresh_process(
            tmp_path,
            nested_dataclass_aliases_allow_fastcache_reuse_child.__name__,
            [num_alias_reads, shared_value, independent_value],
            expect_hit,
        )


def nested_dataclass_alias_uses_distinct_fastcache_entry_child(aliased: bool) -> Any:
    @dataclass
    class State:
        value: int

    @qd.data_oriented
    class DataOriented:
        def __init__(self) -> None:
            self.first = State(3)
            self.second = self.first if aliased else State(7)

    @qd.kernel(fastcache=True)
    def read(data_oriented_obj: qd.Template, output: qd.types.ndarray()) -> None:
        output[0] = data_oriented_obj.second.value

    output = qd.ndarray(qd.i32, shape=1)
    read(DataOriented(), output)
    assert output[0] == (3 if aliased else 7)
    return read


@test_utils.test()
def test_nested_dataclass_alias_uses_distinct_fastcache_entry(tmp_path: Path) -> None:
    """Check that fresh processes use separate fastcache entries for shared and distinct dataclass instances."""
    for aliased, expect_hit in ((False, False), (False, True), (True, False), (True, True)):
        _check_fastcache_in_fresh_process(
            tmp_path, nested_dataclass_alias_uses_distinct_fastcache_entry_child.__name__, [aliased], expect_hit
        )


def fastcache_distinguishes_dataclass_scalar_types_and_final_values_child(
    in_data_oriented: bool, bias: int, value: float | int
) -> Any:
    @dataclass(frozen=True)
    class Config:
        bias: Final[int]
        value: object

    @dataclass(frozen=True)
    class State:
        config: object
        output: object
        unused: object

    @qd.data_oriented
    class DataOriented:
        def __init__(self, state: State) -> None:
            self.state = state

    @qd.func
    def calculate(config: qd.RuntimeTyped):
        return qd.static(config.bias) + config.value

    if in_data_oriented:

        @qd.kernel(fastcache=True)
        def run(state: qd.Template) -> None:
            state.state.output[0] = calculate(state.state.config)

    else:

        @qd.kernel(fastcache=True)
        def run(state: qd.RuntimeTyped) -> None:
            state.output[0] = calculate(state.config)

    output = qd.ndarray(qd.f32, shape=1)
    state = State(Config(bias, value), output, qd.ndarray(qd.i32, shape=2))
    run(DataOriented(state) if in_data_oriented else state)
    assert output[0] == bias + value
    return run


@pytest.mark.parametrize("in_data_oriented", [False, True])
@test_utils.test()
def test_fastcache_distinguishes_dataclass_scalar_types_and_final_values(
    tmp_path: Path, in_data_oriented: bool
) -> None:
    """Check cross-process fastcache hits and misses as dataclass scalar types and Final values change."""
    for bias, value, expect_hit in ((3, 1.25, False), (3, 2.5, True), (7, 2.5, False), (7, 2, False), (3, 1.25, True)):
        _check_fastcache_in_fresh_process(
            tmp_path,
            fastcache_distinguishes_dataclass_scalar_types_and_final_values_child.__name__,
            [in_data_oriented, bias, value],
            expect_hit,
        )


def unused_runtime_deferred_members_allow_fastcache_reuse_child(bias: int, unsupported: bool) -> Any:
    @dataclass(frozen=True)
    class State:
        value: Final[int]
        output: object
        unused: object

    @qd.kernel(fastcache=True)
    def run(state: qd.RuntimeTyped) -> None:
        value = qd.static(state.value)
        state.output[0] = value

    output = qd.ndarray(qd.i32, shape=1)
    run(State(bias, output, object() if unsupported else 1))
    assert output[0] == bias
    return run


@test_utils.test()
def test_unused_runtime_deferred_members_allow_fastcache_reuse(tmp_path: Path) -> None:
    """Check that fresh processes reuse fastcache code when an unused member changes to an unsupported value."""
    for bias in (7, 9):
        for unsupported, expect_hit in ((False, False), (True, True), (True, True)):
            _check_fastcache_in_fresh_process(
                tmp_path,
                unused_runtime_deferred_members_allow_fastcache_reuse_child.__name__,
                [bias, unsupported],
                expect_hit,
            )


def fastcache_distinguishes_dataclass_final_values_child(in_data_oriented: bool, count: int) -> Any:
    @dataclass(frozen=True)
    class Config:
        count: Final[int]

    @qd.data_oriented
    class DataOriented:
        def __init__(self, state: Config) -> None:
            self.state = state

    if in_data_oriented:

        @qd.kernel(fastcache=True)
        def read(arg: qd.Template) -> int:
            return arg.state.count

    else:

        @qd.kernel(fastcache=True)
        def read(arg: Config) -> int:
            return arg.count

    state = Config(count)
    assert read(DataOriented(state) if in_data_oriented else state) == count
    return read


@pytest.mark.parametrize("in_data_oriented", [False, True])
@test_utils.test(arch=qd.cpu)
def test_fastcache_distinguishes_dataclass_final_values(tmp_path: Path, in_data_oriented: bool) -> None:
    """Check that fresh processes miss fastcache for a changed dataclass Final value and hit for a repeated value."""
    for count, expect_hit in ((3, False), (7, False), (7, True)):
        _check_fastcache_in_fresh_process(
            tmp_path,
            fastcache_distinguishes_dataclass_final_values_child.__name__,
            [in_data_oriented, count],
            expect_hit,
        )


def fastcache_distinguishes_dataclass_integer_types_child(in_data_oriented: bool, use_i64: bool, value: int) -> Any:
    @dataclass
    class State:
        value: object

    @qd.data_oriented
    class DataOriented:
        def __init__(self, state: State) -> None:
            self.state = state

    if in_data_oriented:

        @qd.kernel(fastcache=True)
        def read(arg: qd.Template) -> qd.i64:
            return arg.state.value

    else:

        @qd.kernel(fastcache=True)
        def read(arg: State) -> qd.i64:
            return arg.value

    state = State(np.int64(value) if use_i64 else np.int32(value))
    assert read(DataOriented(state) if in_data_oriented else state) == value
    return read


@pytest.mark.parametrize("in_data_oriented", [False, True])
@test_utils.test(arch=qd.cpu, require=qd.extension.data64)
def test_fastcache_distinguishes_dataclass_integer_types(tmp_path: Path, in_data_oriented: bool) -> None:
    """Check that a fresh process cannot load i32 fastcache code for an i64 member, but can reuse i64 code."""
    for use_i64, value, expect_hit in ((False, 3, False), (True, 2**32 + 3, False), (True, 2**32 + 3, True)):
        _check_fastcache_in_fresh_process(
            tmp_path,
            fastcache_distinguishes_dataclass_integer_types_child.__name__,
            [in_data_oriented, use_i64, value],
            expect_hit,
        )


class _ModuleMode(enum.IntEnum):
    VALUE = 3


def final_enum_fastcache_requires_module_scope_child(module_scope: bool) -> Any:
    class LocalMode(enum.IntEnum):
        VALUE = 3

    @dataclass(frozen=True)
    class State:
        mode: Final

    @qd.kernel(fastcache=True)
    def read(state: qd.RuntimeTyped) -> qd.i32:
        return state.mode.value

    state = State(_ModuleMode.VALUE if module_scope else LocalMode.VALUE)
    assert read(state) == 3
    assert read(state) == 3
    assert len(read._primal._materialized_kernels) == 1
    return read


@pytest.mark.parametrize("module_scope", [False, True], ids=["local_enum", "module_enum"])
@test_utils.test(arch=qd.cpu)
def test_final_enum_fastcache_requires_module_scope(tmp_path: Path, module_scope: bool) -> None:
    """Check that module enums reuse fastcache across processes, while local enums run with only memory-cache reuse."""
    for expect_hit in (False, True):
        _check_fastcache_in_fresh_process(
            tmp_path,
            final_enum_fastcache_requires_module_scope_child.__name__,
            [module_scope],
            expect_hit if module_scope else None,
        )


if __name__ == "__main__":
    scenario, cache_path, arch, arguments, expect_hit = sys.argv[1:]
    qd.init(arch=getattr(qd, arch), offline_cache=True, offline_cache_file_path=cache_path, src_ll_cache=True)
    kernel = globals()[scenario](*json.loads(arguments))
    observations = kernel._primal.src_ll_cache_observations
    expected_hit = json.loads(expect_hit)
    if expected_hit is None:
        assert not observations.cache_key_generated, observations
        assert not observations.cache_loaded, observations
        assert not observations.cache_stored, observations
    else:
        assert observations.cache_key_generated, observations
        assert observations.cache_loaded == expected_hit, observations
        assert observations.cache_loaded or observations.cache_stored, observations
