"""Atomics on a boolean flag shared across a parallel loop (issue #926)."""

import pytest

import quadrants as qd

from tests.helpers import test_utils

N = 64


@pytest.mark.parametrize(
    "op, initial, expected_one_hit",
    [
        ("or", False, True),
        ("xor", False, True),
        ("and", True, False),
        ("mul", True, False),
    ],
)
@test_utils.test(arch=[qd.cpu, qd.cuda, qd.amdgpu])
def test_atomic_bool_local_in_parallel_loop(op, initial, expected_one_hit):
    values = qd.field(qd.i32, shape=(N,))

    @qd.kernel
    def reduce() -> bool:
        flag = initial
        for i in range(N):
            if qd.static(op == "or"):
                qd.atomic_or(flag, values[i] > 3)
            elif qd.static(op == "xor"):
                qd.atomic_xor(flag, values[i] > 3)
            elif qd.static(op == "and"):
                qd.atomic_and(flag, values[i] <= 3)
            else:
                qd.atomic_mul(flag, values[i] <= 3)
        return flag

    assert bool(reduce()) == initial
    values[5] = 9
    assert bool(reduce()) == expected_one_hit


@pytest.mark.parametrize("op", ["exchange", "cas"])
@test_utils.test(arch=[qd.cpu, qd.cuda, qd.amdgpu])
def test_atomic_bool_claim_returns_old_value(op):
    @qd.kernel
    def count_winners() -> qd.i32:
        claimed = False
        winners = 0
        for i in range(N):
            old = True
            if qd.static(op == "exchange"):
                old = qd.atomic_exchange(claimed, True)
            else:
                old = qd.atomic_cas(claimed, False, True)
            if not old:
                qd.atomic_add(winners, 1)
        return winners

    # Exactly one iteration may observe the flag as unset.
    assert count_winners() == 1
