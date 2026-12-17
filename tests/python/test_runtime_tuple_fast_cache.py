"""Check runtime tuple captures across fresh-process disk-cache loads."""

from dataclasses import dataclass
from pathlib import Path

import pytest
from pydantic import BaseModel

import quadrants as qd

from tests.helpers import test_utils
from tests.helpers.fastcache import run_in_fresh_process


class TupleCacheArgs(BaseModel):
    cache_path: str
    value: int
    constant: int = 3
    multiply: bool = False
    integer_array: bool = False
    expect_hit: bool = False
    dataclass_payload: bool = False


def check_tuple_cache_child(args: TupleCacheArgs) -> None:
    qd.init(arch=qd.cpu, offline_cache=True, offline_cache_file_path=args.cache_path, src_keyed_cache=True)

    @qd.data_oriented
    class State:
        def __init__(self, values: object) -> None:
            self.values = values
            self.scale = 3
            self.unused = 1

    @dataclass(frozen=True)
    class DataclassPayload:
        values: object
        scale: int = 3

    @qd.data_oriented
    class Envelope:
        def __init__(self, payload: object, function) -> None:
            self.payload = payload
            self.function = function
            self.unused = 1

        @qd.func
        def __call__(self):
            return self.function(2.0, self.payload)

    @qd.func
    def add(value: qd.f32, payload: qd.Template) -> qd.f32:
        return value + payload.values[0] * payload.scale

    @qd.func
    def multiply(value: qd.f32, payload: qd.Template) -> qd.f32:
        return value * payload.values[0] * payload.scale

    @qd.kernel(fastcache=True)
    def run(handlers: tuple) -> qd.f32:
        value = 0.0
        for state in handlers[0]:
            value += state()
        return value + handlers[1]

    values = qd.ndarray(qd.i32 if args.integer_array else qd.f32, shape=1)
    values[0] = args.value
    payload = DataclassPayload(values) if args.dataclass_payload else State(values)
    state = Envelope(payload, multiply if args.multiply else add)
    other_payload = DataclassPayload(values) if args.dataclass_payload else State(values)
    other_state = Envelope(other_payload, add)
    handlers = qd.Tuple(qd.Tuple(state, other_state), args.constant)
    value = args.value * payload.scale
    expected = (value * 2 if args.multiply else value + 2) + (value + 2) + args.constant
    assert run(handlers) == expected
    observations = run._primal.src_keyed_cache_observations
    assert observations.cache_key_generated, observations
    assert observations.cache_loaded == args.expect_hit, observations
    assert observations.cache_loaded or observations.cache_stored, observations
    for instance in (state, other_state):
        instance.unused = 2
        with pytest.raises(qd.QuadrantsFrozenAttributeError):
            instance.payload = State(values)
        with pytest.raises(qd.QuadrantsFrozenAttributeError):
            instance.function = add
    if not args.dataclass_payload:
        for instance in (payload, other_payload):
            instance.unused = 2
            with pytest.raises(qd.QuadrantsFrozenAttributeError):
                instance.scale = 4
            with pytest.raises(qd.QuadrantsFrozenAttributeError):
                instance.values = qd.ndarray(qd.f32, shape=1)
    qd.reset()


@pytest.mark.parametrize("dataclass_payload", [False, True])
@test_utils.test(arch=qd.cpu)
def test_runtime_tuple_fastcache(tmp_path: Path, dataclass_payload: bool) -> None:
    """Check callable data-oriented tuple elements reuse disk cache across processes and freeze used attributes.

    Each handler forwards its stored function and dataclass or data-oriented data through qd.func __call__.
    Array contents may change. Changed constants, functions, or array types select another kernel. Unused attributes
    stay writable after both compilation and disk-cache loading.
    """
    for value, constant, multiply, integer_array, expect_hit in (
        (2, 3, False, False, False),
        (5, 3, False, False, True),
        (5, 7, False, False, False),
        (5, 7, True, False, False),
        (5, 7, True, True, False),
        (8, 7, True, True, True),
    ):
        run_in_fresh_process(
            check_tuple_cache_child,
            TupleCacheArgs(
                cache_path=str(tmp_path),
                value=value,
                constant=constant,
                multiply=multiply,
                integer_array=integer_array,
                expect_hit=expect_hit,
                dataclass_payload=dataclass_payload,
            ),
        )


class TupleArrayIndexArgs(BaseModel):
    cache_path: str
    value: int
    expect_hit: bool


def check_tuple_array_index_child(args: TupleArrayIndexArgs) -> None:
    qd.init(arch=qd.cpu, offline_cache=True, offline_cache_file_path=args.cache_path, src_keyed_cache=True)

    @qd.kernel(fastcache=True)
    def update(arrays) -> qd.i32:
        arrays[0][0] += arrays[1][0][0]
        return arrays[0][0]

    first = qd.ndarray(qd.i32, shape=1)
    second = qd.ndarray(qd.i32, shape=1)
    unused = qd.ndarray(qd.f32, shape=1)
    first[0] = args.value
    second[0] = 3
    arrays = qd.Tuple(first, qd.Tuple(second), unused)
    assert update(arrays) == args.value + 3
    assert first[0] == args.value + 3
    observations = update._primal.src_keyed_cache_observations
    assert observations.cache_key_generated, observations
    assert observations.cache_loaded == args.expect_hit, observations
    assert observations.cache_loaded or observations.cache_stored, observations
    qd.reset()


@test_utils.test(arch=qd.cpu)
def test_tuple_array_index(tmp_path: Path) -> None:
    """Check direct reads and writes of arrays in nested tuples, including disk-cache reuse in a fresh process.

    New array contents are read on the cached launch, and an unused array does not disturb argument binding.
    """
    for value, expect_hit in ((2, False), (7, True)):
        run_in_fresh_process(
            check_tuple_array_index_child,
            TupleArrayIndexArgs(cache_path=str(tmp_path), value=value, expect_hit=expect_hit),
        )


def check_distinct_handler_paths_child(args: TupleArrayIndexArgs) -> None:
    qd.init(arch=qd.cpu, offline_cache=True, offline_cache_file_path=args.cache_path, src_keyed_cache=True)

    @qd.data_oriented
    class First:
        def __init__(self) -> None:
            self.first = args.value

        @qd.func
        def read(self) -> qd.i32:
            return self.first

    @qd.data_oriented
    class Second:
        def __init__(self) -> None:
            self.second = 3

        @qd.func
        def read(self) -> qd.i32:
            return self.second

    @qd.func
    def dispatch(handler: qd.Template) -> qd.i32:
        return handler.read()

    @qd.kernel(fastcache=True)
    def run(first: qd.Template, second: qd.Template) -> qd.i32:
        return dispatch(first) + dispatch(second)

    first, second = First(), Second()
    assert run(first, second) == args.value + 3
    observations = run._primal.src_keyed_cache_observations
    assert observations.cache_loaded == args.expect_hit, observations
    assert observations.cache_loaded or observations.cache_stored, observations
    for handler, member in ((first, "first"), (second, "second")):
        with pytest.raises(qd.QuadrantsFrozenAttributeError):
            setattr(handler, member, 9)
    first.second = 8
    second.first = 8
    qd.reset()


@test_utils.test(arch=qd.cpu)
def test_distinct_handler_paths_disk_cache(tmp_path: Path) -> None:
    """Check shared function calls with different handler attributes reload and restore only existing guards."""
    for expect_hit in (False, True):
        run_in_fresh_process(
            check_distinct_handler_paths_child,
            TupleArrayIndexArgs(cache_path=str(tmp_path), value=2, expect_hit=expect_hit),
        )
