"""Check backend memory ordering for LLVM user-kernel atomics, including CAS-based operations.

FIXME: Extend these tests to non-LLVM backends with ordering checks appropriate to their generated code.
"""

import glob
import re
from pathlib import Path

import numpy as np
import pytest

import quadrants as qd
from quadrants._lib.core import DataType

from tests.helpers import test_utils

_DEFINE = re.compile(r"^define .*@([\w.$]+)\(")


def _read_kernel_ir_lines(tmp_path: Path, kernel_name: str) -> list[str]:
    # Read kernel functions from backend IR dumps; CPU codegen emits only the generic dump.
    arch = qd.lang.impl.current_cfg().arch
    backend = "generic" if arch == qd.cpu else "cuda" if arch == qd.cuda else "amdgpu"
    files = sorted(glob.glob(str(tmp_path / f"quadrants_kernel_{backend}_llvm_ir_*.ll")))
    assert files, "expected print_kernel_llvm_ir to emit a .ll dump, but none was found"
    lines, current = [], None
    for f in files:
        with open(f, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                m = _DEFINE.match(line)
                if m:
                    current = m.group(1)
                elif line.startswith("}"):
                    current = None
                elif current and (kernel_name in current or current.startswith("function_body")):
                    lines.append(line)
    return lines


def _find_atomic_rmw_lines(lines: list[str], op: str) -> list[str]:
    # Find the requested atomic instruction and fail if code generation omitted it.
    pattern = re.compile(r"\batomicrmw (volatile )?" + op + r" ")
    found = [line for line in lines if pattern.search(line)]
    assert found, f"expected an `atomicrmw {op}` in the kernel IR"
    return found


def _check_cas_ordering_in_llvm_ir(lines: list[str]) -> None:
    # Check both success and failure ordering, requiring at least one CAS instruction.
    ordering = "monotonic" if qd.lang.impl.current_cfg().arch == qd.amdgpu else "seq_cst"
    cas = [line for line in lines if re.search(r"\bcmpxchg ", line)]
    assert cas and all(f"{ordering} {ordering}" in line for line in cas), "".join(cas)


@test_utils.test(arch=[qd.cpu, qd.cuda, qd.amdgpu], print_kernel_llvm_ir=True, offline_cache=False)
def test_accumulating_atomic_ordering(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # Check native accumulation paths on every LLVM backend, including CPU's SC guarantee.
    monkeypatch.chdir(tmp_path)
    ints = qd.ndarray(qd.i32, shape=4)
    floats = qd.ndarray(qd.f32, shape=3)
    old_i = qd.ndarray(qd.i32, shape=4)
    old_f = qd.ndarray(qd.f32, shape=3)
    ints.fill(3)
    floats.fill(3)

    @qd.kernel
    def ordering_accumulate(
        ints: qd.types.ndarray(dtype=qd.i32, ndim=1),
        floats: qd.types.ndarray(dtype=qd.f32, ndim=1),
        old_i: qd.types.ndarray(dtype=qd.i32, ndim=1),
        old_f: qd.types.ndarray(dtype=qd.f32, ndim=1),
    ) -> None:
        # Retain old values to exercise direct atomics instead of optimized reduction helpers.
        old_i[0] = qd.atomic_add(ints[0], 2)
        old_i[1] = qd.atomic_sub(ints[1], 2)
        old_i[2] = qd.atomic_min(ints[2], 1)
        old_i[3] = qd.atomic_max(ints[3], 7)
        old_f[0] = qd.atomic_add(floats[0], 2)
        old_f[1] = qd.atomic_min(floats[1], 1)
        old_f[2] = qd.atomic_max(floats[2], 7)

    ordering_accumulate(ints, floats, old_i, old_f)
    np.testing.assert_array_equal(ints.to_numpy(), [5, 1, 1, 7])
    np.testing.assert_array_equal(floats.to_numpy(), [5, 1, 7])
    np.testing.assert_array_equal(old_i.to_numpy(), [3] * 4)
    np.testing.assert_array_equal(old_f.to_numpy(), [3] * 3)
    lines = _read_kernel_ir_lines(tmp_path, "ordering_accumulate")
    for op in ("add", "min", "max", "fadd", "fmin", "fmax"):
        for line in _find_atomic_rmw_lines(lines, op):
            assert f" {'monotonic' if qd.lang.impl.current_cfg().arch == qd.amdgpu else 'seq_cst'}" in line, line
            if qd.lang.impl.current_cfg().arch == qd.amdgpu:
                assert 'syncscope("agent")' in line, line


@test_utils.test(arch=[qd.cpu, qd.cuda, qd.amdgpu], print_kernel_llvm_ir=True, offline_cache=False)
def test_non_accumulating_atomic_ordering(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # Check bitwise, exchange, and CAS ordering on each backend while verifying returned values.
    monkeypatch.chdir(tmp_path)
    values = qd.ndarray(qd.i32, shape=6)
    old = qd.ndarray(qd.i32, shape=6)
    floats = qd.ndarray(qd.f64, shape=2)
    values.fill(3)
    floats.fill(3)

    @qd.kernel
    def ordering_bitwise_and_cas(
        values: qd.types.ndarray(dtype=qd.i32, ndim=1),
        old: qd.types.ndarray(dtype=qd.i32, ndim=1),
        floats: qd.types.ndarray(dtype=qd.f64, ndim=1),
    ) -> None:
        # Retain atomic results so these operations exercise direct codegen instead of reduction helpers.
        old[0] = qd.atomic_and(values[0], 1)
        old[1] = qd.atomic_or(values[1], 4)
        old[2] = qd.atomic_xor(values[2], 1)
        old[3] = qd.atomic_exchange(values[3], 5)
        old[4] = qd.atomic_cas(values[4], 3, 7)
        old[5] = qd.atomic_mul(values[5], 2)
        floats[1] = qd.atomic_exchange(floats[0], 5)

    ordering_bitwise_and_cas(values, old, floats)
    np.testing.assert_array_equal(values.to_numpy(), [1, 7, 2, 5, 7, 6])
    np.testing.assert_array_equal(old.to_numpy(), [3] * 6)
    np.testing.assert_array_equal(floats.to_numpy(), [5, 3])
    lines = _read_kernel_ir_lines(tmp_path, "ordering_bitwise_and_cas")
    for op in ("and", "or", "xor", "xchg"):
        for line in _find_atomic_rmw_lines(lines, op):
            assert f" {'monotonic' if qd.lang.impl.current_cfg().arch == qd.amdgpu else 'seq_cst'}" in line, line
    _check_cas_ordering_in_llvm_ir(lines)


@pytest.mark.parametrize("dtype", [qd.i32, qd.f16, qd.f32, qd.f64])
@test_utils.test(arch=[qd.cpu, qd.cuda, qd.amdgpu], print_kernel_llvm_ir=True, offline_cache=False)
def test_cas_loop_ordering(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, dtype: DataType) -> None:
    # Check multiply CAS ordering for integer and floating-point types, including f16.
    monkeypatch.chdir(tmp_path)
    values = qd.ndarray(dtype, shape=1)
    values.fill(1)

    @qd.kernel
    def ordering_multiply(values: qd.types.ndarray(dtype=dtype, ndim=1)) -> None:
        # Multiply one shared value under contention to exercise CAS retries.
        for i in range(8):
            qd.atomic_mul(values[0], 2)

    ordering_multiply(values)
    assert values.to_numpy()[0] == 256
    lines = _read_kernel_ir_lines(tmp_path, "ordering_multiply")
    _check_cas_ordering_in_llvm_ir(lines)


@pytest.mark.parametrize("dtype", [qd.f32, qd.f64])
@test_utils.test(arch=[qd.cpu, qd.cuda, qd.amdgpu], print_kernel_llvm_ir=True, offline_cache=False)
def test_float_exchange_ordering(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, dtype: DataType) -> None:
    # Check floating-point exchange values and ordering on its separate codegen path.
    monkeypatch.chdir(tmp_path)
    values = qd.ndarray(dtype, shape=1)
    old = qd.ndarray(dtype, shape=1)

    @qd.kernel
    def ordering_float_exchange(
        values: qd.types.ndarray(dtype=dtype, ndim=1),
        old: qd.types.ndarray(dtype=dtype, ndim=1),
    ) -> None:
        # Exchange a floating-point value and retain the previous value for verification.
        old[0] = qd.atomic_exchange(values[0], 5)

    ordering_float_exchange(values, old)
    assert values.to_numpy()[0] == 5
    assert old.to_numpy()[0] == 0
    for line in _find_atomic_rmw_lines(_read_kernel_ir_lines(tmp_path, "ordering_float_exchange"), "xchg"):
        assert f" {'monotonic' if qd.lang.impl.current_cfg().arch == qd.amdgpu else 'seq_cst'}" in line, line


@test_utils.test(
    arch=[qd.cuda, qd.amdgpu],
    require=qd.extension.quant_basic,
    print_kernel_llvm_ir=True,
    offline_cache=False,
)
def test_packed_atomic_add_ordering(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # Check GPU packed-field CAS ordering and verify that neighboring bits remain unchanged.
    monkeypatch.chdir(tmp_path)
    value = qd.field(qd.types.quant.int(16, False))
    neighbor = qd.field(qd.types.quant.int(16, False))
    packed = qd.BitpackedFields(max_num_bits=32)
    packed.place(value, neighbor)
    qd.root.place(packed)
    value[None] = 0
    neighbor[None] = 17

    @qd.kernel
    def ordering_packed_add() -> None:
        # Contend on one packed value while leaving the adjacent value untouched.
        for i in range(64):
            qd.atomic_add(value[None], 1)

    ordering_packed_add()
    assert value[None] == 64
    assert neighbor[None] == 17
    lines = _read_kernel_ir_lines(tmp_path, "ordering_packed_add")
    _check_cas_ordering_in_llvm_ir(lines)
