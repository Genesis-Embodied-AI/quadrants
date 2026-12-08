"""Augmented assignments use ordinary updates, while explicit atomics retain reduction semantics."""

import numpy as np
import pytest

import quadrants as qd

from tests.helpers import test_utils


@pytest.mark.parametrize("backend", [qd.Backend.FIELD, qd.Backend.NDARRAY])
@pytest.mark.parametrize("element", ["scalar", "vector", "matrix"])
@pytest.mark.parametrize(
    "op, expected",
    [
        ("add", 15),
        ("sub", 9),
        ("and", 0),
        ("or", 15),
        ("xor", 15),
        ("mul", 36),
        ("div", 4),
        ("floordiv", 4),
        ("mod", 0),
        ("pow", 1728),
        ("lshift", 96),
        ("rshift", 1),
    ],
)
@test_utils.test(print_ir=True, ir_keyed_disk_cache=False)
def test_augassign_uses_plain_updates(backend, element, op, expected, capfd):
    dtype = qd.i32
    if element == "vector":
        dtype = qd.types.vector(2, qd.i32)
    elif element == "matrix":
        dtype = qd.types.matrix(2, 2, qd.i32)
    values = qd.tensor(dtype, shape=(8,), backend=backend)
    values.fill(12)

    @qd.kernel
    def update(a: qd.Tensor):
        for i in range(8):
            if qd.static(op == "add"):
                a[i] += 3
            elif qd.static(op == "sub"):
                a[i] -= 3
            elif qd.static(op == "and"):
                a[i] &= 3
            elif qd.static(op == "or"):
                a[i] |= 3
            elif qd.static(op == "xor"):
                a[i] ^= 3
            elif qd.static(op == "mul"):
                a[i] *= 3
            elif qd.static(op == "div"):
                a[i] /= 3
            elif qd.static(op == "floordiv"):
                a[i] //= 3
            elif qd.static(op == "mod"):
                a[i] %= 3
            elif qd.static(op == "pow"):
                a[i] **= 3
            elif qd.static(op == "lshift"):
                a[i] <<= 3
            else:
                a[i] >>= 3

    capfd.readouterr()
    update(values)
    ir = capfd.readouterr().out
    # Inspect the IR before demotion too: a uniquely owned element could hide an implicit atomic in final code.
    assert "global store" in ir
    assert " = atomic " not in ir
    np.testing.assert_array_equal(values.to_numpy(), expected)


@test_utils.test()
def test_augassign_evaluates_target_once():
    counter = qd.field(qd.i32, shape=())
    values = qd.field(qd.i32, shape=4)

    @qd.func
    def next_index():
        return qd.atomic_add(counter[()], 1)

    @qd.kernel
    def update():
        values[next_index()] += 7
        values[next_index()] -= 3

    update()
    assert counter[()] == 2
    np.testing.assert_array_equal(values.to_numpy(), [7, -3, 0, 0])


@pytest.mark.parametrize("backend", [qd.Backend.FIELD, qd.Backend.NDARRAY])
@test_utils.test(print_ir=True, ir_keyed_disk_cache=False)
def test_explicit_atomic_reduction(backend, capfd):
    values = qd.tensor(qd.i32, shape=(4,), backend=backend)
    values.fill(0)

    @qd.kernel
    def reduce(a: qd.Tensor):
        for i in range(4096):
            qd.atomic_add(a[i % 4], 1)

    capfd.readouterr()
    reduce(values)
    ir = capfd.readouterr().out
    assert "atomic add(" in ir
    np.testing.assert_array_equal(values.to_numpy(), 1024)
