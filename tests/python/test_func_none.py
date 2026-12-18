from inspect import Parameter
from pathlib import Path

import numpy as np
import pytest
from pydantic import BaseModel

import quadrants as qd

from tests.helpers import test_utils
from tests.helpers.fastcache import run_in_fresh_process


@pytest.mark.parametrize("annotation", [Parameter.empty, qd.Template, qd.Tensor | None, qd.types.NDArray | None])
@test_utils.test(arch=qd.cpu)
def test_func_optional_tensor(annotation: object) -> None:
    """Check nested functions select all or indexed elements as an optional array becomes absent and present."""

    @qd.func
    def fill(indices: annotation, value: float, out: qd.Tensor) -> None:
        count = out.shape[0]
        if qd.static(indices is not None):
            count = indices.shape[0]
        for i in range(count):
            target = i
            if qd.static(None is not indices):
                target = indices[i]
            out[target] = value

    @qd.func
    def forward(indices: annotation, value: float, out: qd.Tensor) -> None:
        fill(indices, value, out)

    @qd.kernel
    def apply(indices: qd.Tensor, value: float, out: qd.Tensor) -> None:
        forward(out=out, value=value, indices=indices)

    indices = np.array([1, 3], dtype=np.int32)
    out = np.zeros(4, dtype=np.float32)
    for value in (1.0, 3.0):
        apply(None, value, out)
        np.testing.assert_array_equal(out, [value] * 4)
        apply(indices, value + 1, out)
        np.testing.assert_array_equal(out, [value, value + 1, value, value + 1])


@test_utils.test(arch=qd.cpu)
def test_func_none_skips_invalid_branch() -> None:
    """Check one kernel can inline both presence cases and never compile an absent array access."""

    @qd.func
    def read(value: Parameter.empty) -> qd.i32:
        result = 7
        if qd.static(value is not None):
            result = value[0]
        if qd.static(None is value):
            result += 1
        return result

    @qd.kernel
    def apply(value: qd.Tensor) -> qd.i32:
        return read(None) + read(value)

    value = qd.ndarray(qd.i32, shape=1)
    value[0] = 19
    assert apply(value) == 27


class FuncNoneCacheArgs(BaseModel):
    cache_path: str
    expect_hit: bool


def check_func_none_cache_child(args: FuncNoneCacheArgs) -> None:
    qd.init(arch=qd.cpu, offline_cache=True, offline_cache_file_path=args.cache_path, src_keyed_cache=True)

    @qd.func
    def read(value: qd.Tensor) -> qd.i32:
        result = 5
        if qd.static(value is not None):
            result += value[0]
        return result

    @qd.kernel(fastcache=True)
    def apply(value: qd.Tensor, out: qd.Tensor) -> None:
        out[0] = read(value)

    out = qd.ndarray(qd.i32, shape=1)
    value = qd.ndarray(qd.i32, shape=1)
    value[0] = 19 if args.expect_hit else 12
    values = [None, value] if not args.expect_hit else [value, None]
    for item in values:
        apply(item, out)
        assert out[0] == (5 if item is None else 5 + value[0])
        observations = apply._primal.src_keyed_cache_observations
        assert observations.cache_loaded == args.expect_hit, observations
        assert observations.cache_loaded or observations.cache_stored, observations
    qd.reset()


@test_utils.test(arch=qd.cpu)
def test_func_none_disk_cache(tmp_path: Path) -> None:
    """Check cached kernels retain function presence branches and read current arrays in a fresh process."""
    for expect_hit in (False, True):
        run_in_fresh_process(
            check_func_none_cache_child,
            FuncNoneCacheArgs(cache_path=str(tmp_path), expect_hit=expect_hit),
        )
