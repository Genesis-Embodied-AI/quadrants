"""Tape field validation composes with scalar and tensor ndarray accesses."""

import numpy as np
import pytest

import quadrants as qd

from tests.helpers import test_utils

ARCHS = [qd.cpu, qd.cuda, qd.amdgpu, qd.metal]


@pytest.mark.parametrize("vector", [False, True])
@test_utils.test(arch=ARCHS, debug=True, require=qd.extension.adstack)
def test_tape_validation_with_ndarrays(vector):
    dtype = qd.types.vector(2, qd.f32) if vector else qd.f32
    x, y, z = [qd.ndarray(dtype, 4, needs_grad=True) for _ in range(3)]
    x.fill(1)
    z.fill(0)
    loss = qd.field(qd.f32, (), needs_grad=True)

    @qd.kernel
    def produce(x: qd.types.NDArray, y: qd.types.NDArray):
        for i in range(4):
            if qd.static(vector):
                for c in qd.static(range(2)):
                    y[i][c] = 2 * x[i][c]
            else:
                y[i] = 2 * x[i]

    @qd.kernel
    def accumulate(y: qd.types.NDArray, z: qd.types.NDArray):
        for i in range(4):
            qd.atomic_add(z[i], y[i])

    @qd.kernel
    def reduce(z: qd.types.NDArray):
        for i in range(4):
            if qd.static(vector):
                qd.atomic_add(loss[()], z[i].sum())
            else:
                qd.atomic_add(loss[()], z[i])

    with qd.ad.Tape(loss, validation=True):
        produce(x, y)
        accumulate(y, z)
        reduce(z)
    np.testing.assert_array_equal(x.grad.to_numpy(), 2)


@test_utils.test(arch=qd.cpu, debug=True)
def test_tape_validation_still_catches_field_overwrite_with_ndarrays():
    arr = qd.ndarray(qd.f32, 4, needs_grad=True)
    arr.fill(1)
    fld = qd.field(qd.f32, 4, needs_grad=True)
    fld.fill(2)
    loss = qd.field(qd.f32, (), needs_grad=True)

    @qd.kernel
    def overwrite_field(a: qd.types.NDArray):
        for i in range(4):
            qd.atomic_add(loss[()], fld[i] * a[i])
            fld[i] = a[i]

    with pytest.raises(qd.QuadrantsAssertionError, match="global data access rule"):
        with qd.ad.Tape(loss, validation=True):
            overwrite_field(arr)
