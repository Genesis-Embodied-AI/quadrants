"""Check runtime tuple captures across fresh-process disk-cache loads."""

from dataclasses import dataclass
from pathlib import Path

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
    shared: bool = False


def check_tuple_cache_child(args: TupleCacheArgs) -> None:
    qd.init(arch=qd.cpu, offline_cache=True, offline_cache_file_path=args.cache_path, src_keyed_cache=True)

    @dataclass(frozen=True)
    class Child:
        value: int

    @dataclass(frozen=True)
    class State:
        values: object
        scale: object
        child: Child

    @qd.func
    def add(value: qd.f32) -> qd.f32:
        return value + 1

    @qd.func
    def multiply(value: qd.f32) -> qd.f32:
        return value * 2

    @qd.kernel(fastcache=True)
    def run(handlers: tuple) -> qd.f32:
        value = handlers[0].values[0] * handlers[0].scale + handlers[0].child.value + handlers[2].value
        return handlers[1][0](value) + handlers[1][1]

    values = qd.ndarray(qd.i32 if args.integer_array else qd.f32, shape=1)
    values[0] = args.value
    child = Child(args.value)
    state = State(values, args.value + 1, child)
    handlers = qd.Tuple(
        state,
        qd.Tuple(multiply if args.multiply else add, args.constant),
        child if args.shared else Child(args.value + 10),
    )
    value = args.value * state.scale + 2 * args.value + (0 if args.shared else 10)
    expected = (value * 2 if args.multiply else value + 1) + args.constant
    assert run(handlers) == expected
    assert run(handlers) == expected
    observations = run._primal.src_keyed_cache_observations
    assert observations.cache_key_generated, observations
    assert observations.cache_loaded == args.expect_hit, observations
    assert observations.cache_loaded or observations.cache_stored, observations
    qd.reset()


@test_utils.test(arch=qd.cpu)
def test_runtime_tuple_fastcache(tmp_path: Path) -> None:
    """Check memory and disk reuse, including nested dataclass aliases and changed constants, functions, and arrays."""
    for value, constant, multiply, integer_array, expect_hit, shared in (
        (2, 3, False, False, False, False),
        (5, 3, False, False, True, False),
        (5, 7, False, False, False, False),
        (5, 7, True, False, False, False),
        (5, 7, True, True, False, False),
        (8, 7, True, True, True, False),
        (8, 7, True, True, False, True),
        (9, 7, True, True, True, True),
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
                shared=shared,
            ),
        )
