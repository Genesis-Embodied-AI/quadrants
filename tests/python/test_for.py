import numpy as np
import pytest

import quadrants as qd

from tests.helpers import test_utils


@pytest.mark.parametrize("static_value", [False, True])
@pytest.mark.parametrize("is_inner", [False, True])
@pytest.mark.parametrize("use_field", [False, True])
@test_utils.test()
def test_for_static_if_iter_runs(use_field: bool, is_inner: bool, static_value: bool) -> None:
    # Note that we currently dont have a way to turn static range on/off using some kind of variable/parameter.
    # So, for now, we'll have one side as static range, and one side as non-static range.
    # Since the code itself treats either side identically (same code path except for choosing one or the other side),
    # whilst the test isn't ideal, it should give identical coverage to something more rigorous.
    # We can think about approaches to parametrizing the static range in the future (nop function, macro,
    # parametrizablle qd.static, parametrizable qd.range, etc...).

    B = 2
    N_right = 5

    V = qd.field if use_field else qd.ndarray
    V_ANNOT = qd.Template if use_field else qd.types.NDArray[qd.i32, 2]

    if is_inner:

        @qd.kernel
        def k1(a: V_ANNOT, n_left: qd.i32) -> None:
            for b in range(B):
                for i in range(n_left) if qd.static(static_value) else qd.static(range(N_right)):
                    a[b, i] = 1

    else:

        @qd.kernel
        def k1(a: V_ANNOT, n_left: qd.i32) -> None:
            for i in range(n_left) if qd.static(static_value) else qd.static(range(N_right)):
                a[0, i] = 1

    def create_expected(n_left: int):
        a_expected = np.zeros(dtype=np.int32, shape=(B, 6))
        for b in range(B) if is_inner else range(1):
            for i in range(n_left) if static_value else range(N_right):
                a_expected[b, i] = 1
        return a_expected

    a = V(qd.i32, (B, 6))
    k1(a, n_left=2)
    assert np.all(create_expected(n_left=2) == a.to_numpy())

    a = V(qd.i32, (B, 6))
    k1(a, n_left=3)
    assert np.all(create_expected(n_left=3) == a.to_numpy())


@pytest.mark.parametrize("use_field", [False, True])
@test_utils.test()
def test_for_static_if_forwards_backwards(use_field: bool) -> None:
    """
    Test a forwards/backwards requirement for rigid body differentiation.
    """
    MAX_LINKs = 3
    BATCH_SIZE = 1

    V = qd.field if use_field else qd.ndarray
    V_ANNOT = qd.Template if use_field else qd.types.NDArray[qd.i32, 1]
    V_ANNOT2 = qd.Template if use_field else qd.types.NDArray[qd.i32, 2]

    field_a = V(qd.i32, shape=(BATCH_SIZE))
    field_a.from_numpy(np.array([1]))

    field_target = V(qd.i32, (BATCH_SIZE, MAX_LINKs))

    @qd.kernel
    def k1(is_backward: qd.Template, field_a: V_ANNOT, field_target: V_ANNOT2):
        for i_b in range(BATCH_SIZE):
            for j in qd.static(range(MAX_LINKs)) if qd.static(is_backward) else range(field_a[i_b]):
                print("is_backward", is_backward, j)
                field_target[i_b, j] = 1

    k1(is_backward=False, field_a=field_a, field_target=field_target)
    k1(is_backward=True, field_a=field_a, field_target=field_target)
