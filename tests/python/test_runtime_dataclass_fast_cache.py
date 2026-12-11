import enum
import importlib
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Final, TypeVar, get_type_hints

import numpy as np
import pytest
from pydantic import BaseModel, ConfigDict

import quadrants as qd

from tests.helpers import test_utils


class _FastcacheArgs(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


_Args = TypeVar("_Args", bound=_FastcacheArgs)


def _check_fastcache_in_fresh_process(tmp_path: Path, child: Callable[[_Args], None], arguments: _Args) -> None:
    """Run one kernel launch in a fresh process using this test's shared disk-cache directory."""
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(str(Path(path or ".").resolve()) for path in sys.path)
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.python.test_runtime_dataclass_fast_cache",
            child.__name__,
            str(tmp_path),
            qd.lang.impl.current_cfg().arch.name,
            arguments.model_dump_json(),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert process.returncode == 0, process.stdout + process.stderr


class UnusedDeferredMembersAllowFastcacheReuseArgs(_FastcacheArgs):
    initial_value: int
    expect_hit: bool


def unused_deferred_members_allow_fastcache_reuse_child(args: UnusedDeferredMembersAllowFastcacheReuseArgs) -> None:
    @dataclass(frozen=True)
    class State:
        output: object
        unused: object

    @qd.kernel(fastcache=True)
    def run(state: qd.RuntimeTyped) -> None:
        state.output[0] += 1

    output = qd.ndarray(qd.i32, shape=1)
    output[0] = args.initial_value
    run(State(output, set()))
    assert output[0] == args.initial_value + 1
    observations = run._primal.src_keyed_cache_observations
    assert observations.cache_key_generated, observations
    assert observations.cache_loaded == args.expect_hit, observations
    assert observations.cache_loaded or observations.cache_stored, observations


@test_utils.test(arch=qd.cpu)
def test_unused_deferred_members_allow_fastcache_reuse(tmp_path: Path) -> None:
    """Check that a fresh process loads fastcache code despite an unused unsupported dataclass member."""
    for initial_value, expect_hit in ((0, False), (7, True)):
        _check_fastcache_in_fresh_process(
            tmp_path,
            unused_deferred_members_allow_fastcache_reuse_child,
            UnusedDeferredMembersAllowFastcacheReuseArgs(initial_value=initial_value, expect_hit=expect_hit),
        )


class NestedDataclassAliasesAllowFastcacheReuseArgs(_FastcacheArgs):
    num_alias_reads: int
    shared_value: int
    independent_value: int
    expect_hit: bool


def nested_dataclass_aliases_allow_fastcache_reuse_child(args: NestedDataclassAliasesAllowFastcacheReuseArgs) -> None:
    @dataclass(frozen=True)
    class State:
        value: int

    @qd.data_oriented
    class DataOriented:
        def __init__(self) -> None:
            self.first = State(args.shared_value)
            self.second = self.first
            self.used = State(args.independent_value)

    @qd.kernel(fastcache=True)
    def read(data_oriented_obj: qd.Template, alias_reads: qd.Template) -> qd.i32:
        if qd.static(alias_reads == 0):
            return data_oriented_obj.used.value

        elif qd.static(alias_reads == 1):
            return data_oriented_obj.first.value

        else:
            return data_oriented_obj.first.value + data_oriented_obj.second.value

    expected = args.independent_value if args.num_alias_reads == 0 else args.shared_value * args.num_alias_reads
    assert read(DataOriented(), args.num_alias_reads) == expected
    observations = read._primal.src_keyed_cache_observations
    assert observations.cache_key_generated, observations
    assert observations.cache_loaded == args.expect_hit, observations
    assert observations.cache_loaded or observations.cache_stored, observations


@pytest.mark.parametrize("num_alias_reads", [0, 1, 2], ids=["unused", "one_alias", "both_aliases"])
@test_utils.test()
def test_nested_dataclass_aliases_allow_fastcache_reuse(num_alias_reads: int, tmp_path: Path) -> None:
    """Check cross-process fastcache reuse when neither, one, or both aliases of a nested dataclass are read."""
    for shared_value, independent_value, expect_hit in ((3, 9, False), (5, 15, True), (7, 11, True)):
        _check_fastcache_in_fresh_process(
            tmp_path,
            nested_dataclass_aliases_allow_fastcache_reuse_child,
            NestedDataclassAliasesAllowFastcacheReuseArgs(
                num_alias_reads=num_alias_reads,
                shared_value=shared_value,
                independent_value=independent_value,
                expect_hit=expect_hit,
            ),
        )


class NestedDataclassAliasUsesDistinctFastcacheEntryArgs(_FastcacheArgs):
    aliased: bool
    expect_hit: bool


def nested_dataclass_alias_uses_distinct_fastcache_entry_child(
    args: NestedDataclassAliasUsesDistinctFastcacheEntryArgs,
) -> None:
    @dataclass(frozen=True)
    class State:
        value: int

    @qd.data_oriented
    class DataOriented:
        def __init__(self) -> None:
            self.first = State(3)
            self.second = self.first if args.aliased else State(7)

    @qd.kernel(fastcache=True)
    def read(data_oriented_obj: qd.Template, output: qd.types.ndarray()) -> None:
        output[0] = data_oriented_obj.second.value

    output = qd.ndarray(qd.i32, shape=1)
    read(DataOriented(), output)
    assert output[0] == (3 if args.aliased else 7)
    observations = read._primal.src_keyed_cache_observations
    assert observations.cache_key_generated, observations
    assert observations.cache_loaded == args.expect_hit, observations
    assert observations.cache_loaded or observations.cache_stored, observations


@test_utils.test()
def test_nested_dataclass_alias_uses_distinct_fastcache_entry(tmp_path: Path) -> None:
    """Check that fresh processes use separate fastcache entries for shared and distinct dataclass instances."""
    for aliased, expect_hit in ((False, False), (False, True), (True, False), (True, True)):
        _check_fastcache_in_fresh_process(
            tmp_path,
            nested_dataclass_alias_uses_distinct_fastcache_entry_child,
            NestedDataclassAliasUsesDistinctFastcacheEntryArgs(aliased=aliased, expect_hit=expect_hit),
        )


class FastcacheDistinguishesDataclassScalarTypesAndFinalValuesArgs(_FastcacheArgs):
    in_data_oriented: bool
    bias: int
    value: float | int
    expect_hit: bool


def fastcache_distinguishes_dataclass_scalar_types_and_final_values_child(
    args: FastcacheDistinguishesDataclassScalarTypesAndFinalValuesArgs,
) -> None:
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

    if args.in_data_oriented:

        @qd.kernel(fastcache=True)
        def run(state: qd.Template) -> None:
            state.state.output[0] = calculate(state.state.config)

    else:

        @qd.kernel(fastcache=True)
        def run(state: qd.RuntimeTyped) -> None:
            state.output[0] = calculate(state.config)

    output = qd.ndarray(qd.f32, shape=1)
    state = State(Config(args.bias, args.value), output, qd.ndarray(qd.i32, shape=2))
    run(DataOriented(state) if args.in_data_oriented else state)
    assert output[0] == args.bias + args.value
    observations = run._primal.src_keyed_cache_observations
    assert observations.cache_key_generated, observations
    assert observations.cache_loaded == args.expect_hit, observations
    assert observations.cache_loaded or observations.cache_stored, observations


@pytest.mark.parametrize("in_data_oriented", [False, True])
@test_utils.test()
def test_fastcache_distinguishes_dataclass_scalar_types_and_final_values(
    tmp_path: Path, in_data_oriented: bool
) -> None:
    """Check cross-process fastcache hits and misses as dataclass scalar types and Final values change."""
    # Keep these calls in order with one cache directory: later calls reuse entries populated by earlier calls.
    # Parametrizing them would give each case its own tmp_path and remove those expected cache hits.
    for bias, value, expect_hit in ((3, 1.25, False), (3, 2.5, True), (7, 2.5, False), (7, 2, False), (3, 1.25, True)):
        _check_fastcache_in_fresh_process(
            tmp_path,
            fastcache_distinguishes_dataclass_scalar_types_and_final_values_child,
            FastcacheDistinguishesDataclassScalarTypesAndFinalValuesArgs(
                in_data_oriented=in_data_oriented, bias=bias, value=value, expect_hit=expect_hit
            ),
        )


class UnusedRuntimeDeferredMembersAllowFastcacheReuseArgs(_FastcacheArgs):
    bias: int
    unsupported: bool
    expect_hit: bool


def unused_runtime_deferred_members_allow_fastcache_reuse_child(
    args: UnusedRuntimeDeferredMembersAllowFastcacheReuseArgs,
) -> None:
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
    run(State(args.bias, output, object() if args.unsupported else 1))
    assert output[0] == args.bias
    observations = run._primal.src_keyed_cache_observations
    assert observations.cache_key_generated, observations
    assert observations.cache_loaded == args.expect_hit, observations
    assert observations.cache_loaded or observations.cache_stored, observations


@test_utils.test()
def test_unused_runtime_deferred_members_allow_fastcache_reuse(tmp_path: Path) -> None:
    """Check that fresh processes reuse fastcache code when an unused member changes to an unsupported value."""
    for bias in (7, 9):
        for unsupported, expect_hit in ((False, False), (True, True), (True, True)):
            _check_fastcache_in_fresh_process(
                tmp_path,
                unused_runtime_deferred_members_allow_fastcache_reuse_child,
                UnusedRuntimeDeferredMembersAllowFastcacheReuseArgs(
                    bias=bias, unsupported=unsupported, expect_hit=expect_hit
                ),
            )


class FastcacheDistinguishesDataclassFinalValuesArgs(_FastcacheArgs):
    in_data_oriented: bool
    count: int
    expect_hit: bool


def fastcache_distinguishes_dataclass_final_values_child(args: FastcacheDistinguishesDataclassFinalValuesArgs) -> None:
    @dataclass(frozen=True)
    class Config:
        count: Final[int]

    @qd.data_oriented
    class DataOriented:
        def __init__(self, state: Config) -> None:
            self.state = state

    if args.in_data_oriented:

        @qd.kernel(fastcache=True)
        def read(arg: qd.Template) -> int:
            return arg.state.count

    else:

        @qd.kernel(fastcache=True)
        def read(arg: Config) -> int:
            return arg.count

    state = Config(args.count)
    assert read(DataOriented(state) if args.in_data_oriented else state) == args.count
    observations = read._primal.src_keyed_cache_observations
    assert observations.cache_key_generated, observations
    assert observations.cache_loaded == args.expect_hit, observations
    assert observations.cache_loaded or observations.cache_stored, observations


@pytest.mark.parametrize("in_data_oriented", [False, True])
@test_utils.test(arch=qd.cpu)
def test_fastcache_distinguishes_dataclass_final_values(tmp_path: Path, in_data_oriented: bool) -> None:
    """Check that fresh processes miss fastcache for a changed dataclass Final value and hit for a repeated value."""
    for count, expect_hit in ((3, False), (7, False), (7, True)):
        _check_fastcache_in_fresh_process(
            tmp_path,
            fastcache_distinguishes_dataclass_final_values_child,
            FastcacheDistinguishesDataclassFinalValuesArgs(
                in_data_oriented=in_data_oriented, count=count, expect_hit=expect_hit
            ),
        )


class FastcacheDistinguishesDataclassIntegerTypesArgs(_FastcacheArgs):
    in_data_oriented: bool
    use_i64: bool
    value: int
    expect_hit: bool


def fastcache_distinguishes_dataclass_integer_types_child(
    args: FastcacheDistinguishesDataclassIntegerTypesArgs,
) -> None:
    @dataclass(frozen=True)
    class State:
        value: object

    @qd.data_oriented
    class DataOriented:
        def __init__(self, state: State) -> None:
            self.state = state

    if args.in_data_oriented:

        @qd.kernel(fastcache=True)
        def read(arg: qd.Template) -> qd.i64:
            return arg.state.value

    else:

        @qd.kernel(fastcache=True)
        def read(arg: State) -> qd.i64:
            return arg.value

    state = State(np.int64(args.value) if args.use_i64 else np.int32(args.value))
    assert read(DataOriented(state) if args.in_data_oriented else state) == args.value
    observations = read._primal.src_keyed_cache_observations
    assert observations.cache_key_generated, observations
    assert observations.cache_loaded == args.expect_hit, observations
    assert observations.cache_loaded or observations.cache_stored, observations


@pytest.mark.parametrize("in_data_oriented", [False, True])
@test_utils.test(arch=qd.cpu, require=qd.extension.data64)
def test_fastcache_distinguishes_dataclass_integer_types(tmp_path: Path, in_data_oriented: bool) -> None:
    """Check that a fresh process cannot load i32 fastcache code for an i64 member, but can reuse i64 code."""
    for use_i64, value, expect_hit in ((False, 3, False), (True, 2**32 + 3, False), (True, 2**32 + 3, True)):
        _check_fastcache_in_fresh_process(
            tmp_path,
            fastcache_distinguishes_dataclass_integer_types_child,
            FastcacheDistinguishesDataclassIntegerTypesArgs(
                in_data_oriented=in_data_oriented, use_i64=use_i64, value=value, expect_hit=expect_hit
            ),
        )


class _ModuleMode(enum.IntEnum):
    VALUE = 3


class FinalEnumFastcacheRequiresModuleScopeArgs(_FastcacheArgs):
    module_scope: bool
    expect_hit: bool


def final_enum_fastcache_requires_module_scope_child(args: FinalEnumFastcacheRequiresModuleScopeArgs) -> None:
    class LocalMode(enum.IntEnum):
        VALUE = 3

    @dataclass(frozen=True)
    class State:
        mode: Final

    @qd.kernel(fastcache=True)
    def read(state: qd.RuntimeTyped) -> qd.i32:
        return state.mode.value

    state = State(_ModuleMode.VALUE if args.module_scope else LocalMode.VALUE)
    assert read(state) == 3
    assert read(state) == 3
    assert len(read._primal._materialized_kernels) == 1
    observations = read._primal.src_keyed_cache_observations
    assert observations.cache_loaded == args.expect_hit, observations
    if args.module_scope:
        assert observations.cache_key_generated, observations
        assert observations.cache_loaded or observations.cache_stored, observations
    else:
        assert not observations.cache_key_generated, observations
        assert not observations.cache_stored, observations


@pytest.mark.parametrize("module_scope", [False, True], ids=["local_enum", "module_enum"])
@test_utils.test(arch=qd.cpu)
def test_final_enum_fastcache_requires_module_scope(tmp_path: Path, module_scope: bool) -> None:
    """Check that module enums reuse fastcache across processes, while local enums run with only memory-cache reuse."""
    for expect_hit in (False, True):
        _check_fastcache_in_fresh_process(
            tmp_path,
            final_enum_fastcache_requires_module_scope_child,
            FinalEnumFastcacheRequiresModuleScopeArgs(
                module_scope=module_scope, expect_hit=module_scope and expect_hit
            ),
        )


class ChangingEnumToIntEnumInvalidatesFastcacheArgs(_FastcacheArgs):
    module_directory: str
    is_int_enum: bool
    expect_hit: bool


def changing_enum_to_intenum_invalidates_fastcache_child(
    args: ChangingEnumToIntEnumInvalidatesFastcacheArgs,
) -> None:
    sys.path.insert(0, args.module_directory)
    module = importlib.import_module("final_enum_kind_probe")

    @dataclass(frozen=True)
    class State:
        mode: Final[object]

    @qd.kernel(fastcache=True)
    def matches_integer(state: qd.RuntimeTyped) -> qd.i32:
        if qd.static(state.mode == 1):
            return 1
        else:
            return 0

    assert matches_integer(State(module.Mode.A)) == int(args.is_int_enum)
    observations = matches_integer._primal.src_keyed_cache_observations
    assert observations.cache_key_generated, observations
    assert observations.cache_loaded == args.expect_hit, observations
    assert observations.cache_loaded or observations.cache_stored, observations


@test_utils.test(arch=qd.cpu)
def test_changing_enum_to_intenum_invalidates_fastcache(tmp_path: Path) -> None:
    """Check that changing Mode from Enum to IntEnum between processes invalidates fastcache and changes its
    comparison with an integer. The class name, member names and member values stay the same.
    """
    module_directory = tmp_path / "module"
    module_directory.mkdir()
    module_file = module_directory / "final_enum_kind_probe.py"
    for base, expect_hit in (("Enum", False), ("IntEnum", False), ("IntEnum", True)):
        module_file.write_text(f"import enum\n\nclass Mode(enum.{base}):\n    A = 1\n    B = 2\n")
        _check_fastcache_in_fresh_process(
            tmp_path / "cache",
            changing_enum_to_intenum_invalidates_fastcache_child,
            ChangingEnumToIntEnumInvalidatesFastcacheArgs(
                module_directory=str(module_directory), is_int_enum=base == "IntEnum", expect_hit=expect_hit
            ),
        )


if __name__ == "__main__":
    scenario, cache_path, arch, arguments = sys.argv[1:]
    qd.init(arch=getattr(qd, arch), offline_cache=True, offline_cache_file_path=cache_path, src_keyed_cache=True)
    child = globals()[scenario]
    argument_type = get_type_hints(child)["args"]
    args = argument_type.model_validate_json(arguments)
    child(args)
