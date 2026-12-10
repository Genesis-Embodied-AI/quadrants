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


def check_tuple_cache_child(args: TupleCacheArgs) -> None:
    qd.init(arch=qd.cpu, offline_cache=True, offline_cache_file_path=args.cache_path, src_keyed_cache=True)

    @dataclass
    class State:
        values: object
        scale: object

    @qd.data_oriented(template_primitives=False)
    class Handler:
        def __init__(self, state: State, offset: int) -> None:
            self.state = state
            self.offset = offset

        @qd.func
        def __call__(self, i: qd.i32) -> qd.f32:
            return self.state.values[i] * self.state.scale + self.offset

    @qd.func
    def add(value: qd.f32) -> qd.f32:
        return value + 1

    @qd.func
    def multiply(value: qd.f32) -> qd.f32:
        return value * 2

    @qd.kernel(fastcache=True)
    def run(handlers: tuple) -> qd.f32:
        value = handlers[0](0) + handlers[1](0)
        return handlers[2][0](value) + handlers[2][1]

    values = qd.ndarray(qd.i32 if args.integer_array else qd.f32, shape=1)
    values[0] = args.value
    state = State(values, args.value + 1)
    handler = Handler(state, args.value + 2)
    handlers = (handler, handler.__call__, (multiply if args.multiply else add, args.constant))
    value = 2 * (args.value * state.scale + handler.offset)
    expected = (value * 2 if args.multiply else value + 1) + args.constant
    assert run(handlers) == expected
    observations = run._primal.src_keyed_cache_observations
    assert observations.cache_key_generated, observations
    assert observations.cache_loaded == args.expect_hit, observations
    assert observations.cache_loaded or observations.cache_stored, observations
    qd.reset()


@test_utils.test(arch=qd.cpu)
def test_runtime_tuple_fastcache(tmp_path: Path) -> None:
    """Check fresh-process reuse with new captured values and misses for changed constants, functions, or array types."""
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
            ),
        )
