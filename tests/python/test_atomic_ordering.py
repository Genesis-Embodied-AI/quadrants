"""Check relaxed ordering in LLVM GPU user-kernel atomics, including CAS-based operations."""

import glob
import re

import numpy as np
import pytest

import quadrants as qd

from tests.helpers import test_utils

_DEFINE = re.compile(r"^define .*@([\w.$]+)\(")


def _kernel_ir_lines(tmp_path, kernel_name):
    # Lines of the functions generated for `kernel_name` (its task functions and their `function_body*` loop bodies),
    # taken from the GPU IR dumps. Runtime helpers linked into the same module are skipped.
    files = sorted(
        glob.glob(str(tmp_path / "quadrants_kernel_amdgpu_llvm_ir_*.ll"))
        + glob.glob(str(tmp_path / "quadrants_kernel_cuda_llvm_ir_*.ll"))
    )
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


def _rmw(lines, op):
    # Find the requested atomic instruction and fail if code generation omitted it.
    pattern = re.compile(r"\batomicrmw (volatile )?" + op + r" ")
    found = [line for line in lines if pattern.search(line)]
    assert found, f"expected an `atomicrmw {op}` in the kernel IR"
    return found


@test_utils.test(arch=qd.amdgpu, print_kernel_llvm_ir=True, offline_cache=False)
def test_amdgpu_accumulating_atomics_are_monotonic(monkeypatch, tmp_path):
    # print_kernel_llvm_ir writes .ll dumps to the process CWD; isolate them.
    # Check accumulation results and require relaxed, device-wide ordering in the generated IR.
    monkeypatch.chdir(tmp_path)

    n = 4096
    bins = 7
    hist_f = qd.ndarray(qd.f32, shape=bins)
    hist_i = qd.ndarray(qd.i32, shape=bins)
    lo_i = qd.ndarray(qd.i32, shape=2)
    hi_i = qd.ndarray(qd.i32, shape=2)
    lo_f = qd.ndarray(qd.f32, shape=2)
    hi_f = qd.ndarray(qd.f32, shape=2)

    @qd.kernel
    def ordering_accumulate(
        hist_f: qd.types.ndarray(dtype=qd.f32, ndim=1),
        hist_i: qd.types.ndarray(dtype=qd.i32, ndim=1),
        lo_i: qd.types.ndarray(dtype=qd.i32, ndim=1),
        hi_i: qd.types.ndarray(dtype=qd.i32, ndim=1),
        lo_f: qd.types.ndarray(dtype=qd.f32, ndim=1),
        hi_f: qd.types.ndarray(dtype=qd.f32, ndim=1),
    ):
        # Exercise augmented add/sub assignments and explicit integer and floating-point min/max.
        for i in range(n):
            hist_f[i % bins] += 1.0
            hist_i[i % bins] -= 2
            qd.atomic_min(lo_i[i % 2], i)
            qd.atomic_max(hi_i[i % 2], i)
            qd.atomic_min(lo_f[i % 2], qd.cast(i, qd.f32))
            qd.atomic_max(hi_f[i % 2], qd.cast(i, qd.f32))

    lo_i.from_numpy(np.array([n, n], dtype=np.int32))
    hi_i.from_numpy(np.array([-1, -1], dtype=np.int32))
    lo_f.from_numpy(np.array([n, n], dtype=np.float32))
    hi_f.from_numpy(np.array([-1.0, -1.0], dtype=np.float32))
    ordering_accumulate(hist_f, hist_i, lo_i, hi_i, lo_f, hi_f)

    expected = np.array([len(range(b, n, bins)) for b in range(bins)])
    np.testing.assert_array_equal(hist_f.to_numpy(), expected.astype(np.float32))
    np.testing.assert_array_equal(hist_i.to_numpy(), (-2 * expected).astype(np.int32))
    np.testing.assert_array_equal(lo_i.to_numpy(), [0, 1])
    np.testing.assert_array_equal(hi_i.to_numpy(), [n - 2, n - 1])
    np.testing.assert_array_equal(lo_f.to_numpy(), [0.0, 1.0])
    np.testing.assert_array_equal(hi_f.to_numpy(), [n - 2, n - 1])

    lines = _kernel_ir_lines(tmp_path, "ordering_accumulate")
    for op in ("fadd", "add", "min", "max", "fmin", "fmax"):
        for line in _rmw(lines, op):
            assert 'syncscope("agent") monotonic' in line, f"expected agent-scope monotonic `atomicrmw {op}`:\n{line}"


@test_utils.test(arch=qd.amdgpu, print_kernel_llvm_ir=True, offline_cache=False)
def test_amdgpu_exchange_cas_and_bitwise_atomics_are_monotonic(monkeypatch, tmp_path):
    # Guard relaxed ordering for bitwise updates, exchange, and both success and failure of CAS.
    monkeypatch.chdir(tmp_path)

    flags = qd.ndarray(qd.i32, shape=5)
    old = qd.ndarray(qd.i32, shape=2)

    @qd.kernel
    def ordering_publish(
        flags: qd.types.ndarray(dtype=qd.i32, ndim=1),
        old: qd.types.ndarray(dtype=qd.i32, ndim=1),
    ):
        # Exercise bitwise updates and capture the old values returned by exchange and CAS.
        for i in range(64):
            qd.atomic_or(flags[0], 1 << (i % 31))
            qd.atomic_and(flags[3], 7)
            qd.atomic_xor(flags[4], 1)
            if i == 0:
                old[0] = qd.atomic_exchange(flags[1], 5)
                old[1] = qd.atomic_cas(flags[2], 0, 7)

    ordering_publish(flags, old)
    assert list(flags.to_numpy()[1:]) == [5, 7, 0, 0]
    assert list(old.to_numpy()) == [0, 0]

    lines = _kernel_ir_lines(tmp_path, "ordering_publish")
    for op in ("and", "or", "xor", "xchg"):
        for line in _rmw(lines, op):
            assert " monotonic" in line, f"expected monotonic `atomicrmw {op}`:\n{line}"
    cas = [line for line in lines if re.search(r"\bcmpxchg ", line)]
    assert cas and all("monotonic monotonic" in line for line in cas), "expected monotonic cmpxchg:\n" + "".join(cas)


@pytest.mark.parametrize("dtype", [qd.i32, qd.f16, qd.f32, qd.f64])
@test_utils.test(arch=qd.amdgpu, print_kernel_llvm_ir=True, offline_cache=False)
def test_amdgpu_cas_loops_are_monotonic(monkeypatch, tmp_path, dtype):
    # Check that multiply uses relaxed CAS loops for integer and floating-point types, including f16.
    monkeypatch.chdir(tmp_path)
    values = qd.ndarray(dtype, shape=1)
    values.fill(1)

    @qd.kernel
    def ordering_multiply(values: qd.types.ndarray(dtype=dtype, ndim=1)):
        # Multiply one shared value under contention to exercise CAS retries.
        for i in range(8):
            qd.atomic_mul(values[0], 2)

    ordering_multiply(values)
    assert values.to_numpy()[0] == 256
    lines = _kernel_ir_lines(tmp_path, "ordering_multiply")
    cas = [line for line in lines if re.search(r"\bcmpxchg ", line)]
    assert cas and all("monotonic monotonic" in line for line in cas), "".join(cas)


@pytest.mark.parametrize("dtype", [qd.f32, qd.f64])
@test_utils.test(arch=qd.amdgpu, print_kernel_llvm_ir=True, offline_cache=False)
def test_amdgpu_float_exchange_is_monotonic(monkeypatch, tmp_path, dtype):
    # Check floating-point exchange values and require relaxed ordering on its separate codegen path.
    monkeypatch.chdir(tmp_path)
    values = qd.ndarray(dtype, shape=1)
    old = qd.ndarray(dtype, shape=1)

    @qd.kernel
    def ordering_float_exchange(
        values: qd.types.ndarray(dtype=dtype, ndim=1),
        old: qd.types.ndarray(dtype=dtype, ndim=1),
    ):
        # Exchange a floating-point value and retain the previous value for verification.
        old[0] = qd.atomic_exchange(values[0], 5)

    ordering_float_exchange(values, old)
    assert values.to_numpy()[0] == 5
    assert old.to_numpy()[0] == 0
    for line in _rmw(_kernel_ir_lines(tmp_path, "ordering_float_exchange"), "xchg"):
        assert " monotonic" in line, line


@test_utils.test(
    arch=qd.amdgpu,
    require=qd.extension.quant_basic,
    print_kernel_llvm_ir=True,
    offline_cache=False,
)
def test_amdgpu_packed_atomic_add_is_monotonic(monkeypatch, tmp_path):
    # Check relaxed CAS in packed-field helpers and verify that neighboring bits remain unchanged.
    monkeypatch.chdir(tmp_path)
    value = qd.field(qd.types.quant.int(16, False))
    neighbor = qd.field(qd.types.quant.int(16, False))
    packed = qd.BitpackedFields(max_num_bits=32)
    packed.place(value, neighbor)
    qd.root.place(packed)
    value[None] = 0
    neighbor[None] = 17

    @qd.kernel
    def ordering_packed_add():
        # Contend on one packed value while leaving the adjacent value untouched.
        for i in range(64):
            qd.atomic_add(value[None], 1)

    ordering_packed_add()
    assert value[None] == 64
    assert neighbor[None] == 17
    lines = _kernel_ir_lines(tmp_path, "ordering_packed_add")
    cas = [line for line in lines if re.search(r"\bcmpxchg ", line)]
    assert cas and all("monotonic monotonic" in line for line in cas), "".join(cas)


@test_utils.test(arch=qd.cuda, print_kernel_llvm_ir=True, offline_cache=False)
def test_cuda_non_accumulating_atomics_are_monotonic(monkeypatch, tmp_path):
    # Check relaxed CUDA bitwise, exchange, and CAS paths while verifying returned values.
    monkeypatch.chdir(tmp_path)
    values = qd.ndarray(qd.i32, shape=6)
    old = qd.ndarray(qd.i32, shape=6)
    floats = qd.ndarray(qd.f64, shape=2)
    values.fill(3)
    floats.fill(3)

    @qd.kernel
    def ordering_cuda_ops(
        values: qd.types.ndarray(dtype=qd.i32, ndim=1),
        old: qd.types.ndarray(dtype=qd.i32, ndim=1),
        floats: qd.types.ndarray(dtype=qd.f64, ndim=1),
    ):
        # Retain atomic results so these operations exercise direct codegen instead of reduction helpers.
        old[0] = qd.atomic_and(values[0], 1)
        old[1] = qd.atomic_or(values[1], 4)
        old[2] = qd.atomic_xor(values[2], 1)
        old[3] = qd.atomic_exchange(values[3], 5)
        old[4] = qd.atomic_cas(values[4], 3, 7)
        old[5] = qd.atomic_mul(values[5], 2)
        floats[1] = qd.atomic_exchange(floats[0], 5)

    ordering_cuda_ops(values, old, floats)
    np.testing.assert_array_equal(values.to_numpy(), [1, 7, 2, 5, 7, 6])
    np.testing.assert_array_equal(old.to_numpy(), [3] * 6)
    np.testing.assert_array_equal(floats.to_numpy(), [5, 3])
    lines = _kernel_ir_lines(tmp_path, "ordering_cuda_ops")
    for op in ("and", "or", "xor", "xchg"):
        for line in _rmw(lines, op):
            assert " monotonic" in line, line
    cas = [line for line in lines if re.search(r"\bcmpxchg ", line)]
    assert cas and all("monotonic monotonic" in line for line in cas), "".join(cas)
