"""Check backend memory ordering for LLVM user-kernel atomics, including CAS-based operations.

FIXME: Extend these tests to non-LLVM backends with ordering checks appropriate to their generated code.
"""

import glob
import re
from pathlib import Path

import numpy as np
import pytest

import quadrants as qd
from quadrants._lib.core.quadrants_python import DataTypeCxx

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
    ordering = "seq_cst" if qd.lang.impl.current_cfg().arch == qd.cpu else "monotonic"
    cas = [line for line in lines if re.search(r"\bcmpxchg ", line)]
    assert cas and all(f"{ordering} {ordering}" in line for line in cas), "".join(cas)


@pytest.mark.parametrize(
    "op,dtype",
    [
        # Cover integer widths, signed/unsigned min/max, native floats, and CAS fallbacks without a full cross-product.
        ("add", qd.i32),
        ("add", qd.f32),
        ("add", qd.f16),
        ("sub", qd.i64),
        ("min", qd.i32),
        ("min", qd.u32),
        ("min", qd.f32),
        ("max", qd.i64),
        ("max", qd.u64),
        ("max", qd.f64),
        ("mul", qd.i32),
        ("mul", qd.f64),
        ("and", qd.i32),
        ("or", qd.i64),
        ("xor", qd.u32),
        ("exchange", qd.i32),
        ("exchange", qd.f32),
        ("cas", qd.u64),
    ],
)
@test_utils.test(arch=[qd.cpu, qd.cuda, qd.amdgpu], print_kernel_llvm_ir=True, ir_keyed_disk_cache=False)
def test_atomic_ordering(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, op: str, dtype: DataTypeCxx) -> None:
    # Check each operation's old value, updated value, and LLVM ordering using representative scalar types.
    is_float = dtype in (qd.f16, qd.f32, qd.f64)
    monkeypatch.chdir(tmp_path)
    values = qd.ndarray(dtype, shape=2)
    old = qd.ndarray(dtype, shape=2)
    values.fill(3)
    atomic_op = getattr(qd, f"atomic_{op}")

    @qd.kernel
    def apply_atomic_operation(
        values: qd.types.ndarray(dtype=dtype, ndim=1),
        old: qd.types.ndarray(dtype=dtype, ndim=1),
    ) -> None:
        # Parallel updates prevent serial atomic demotion; retain old values to avoid reduction helpers.
        for i in range(2):
            if qd.static(op == "cas"):
                old[i] = qd.atomic_cas(values[0], qd.cast(3, dtype), qd.cast(2, dtype))
            else:
                old[i] = atomic_op(values[0], qd.cast(1 if qd.static(op == "sub") else 2, dtype))

    apply_atomic_operation(values, old)
    expected = {"add": 7, "sub": 1, "min": 2, "max": 3, "mul": 12, "and": 2, "or": 3, "xor": 3, "exchange": 2, "cas": 2}
    intermediate = {
        "add": 5,
        "sub": 2,
        "min": 2,
        "max": 3,
        "mul": 6,
        "and": 2,
        "or": 3,
        "xor": 1,
        "exchange": 2,
        "cas": 2,
    }
    np.testing.assert_array_equal(values.to_numpy(), [expected[op], 3])
    np.testing.assert_array_equal(np.sort(old.to_numpy()), sorted([3, intermediate[op]]))
    lines = _read_kernel_ir_lines(tmp_path, "apply_atomic_operation")
    uses_cas = op in ("cas", "mul") or (dtype == qd.f16 and op in ("add", "sub", "min", "max"))
    if uses_cas:
        _check_cas_ordering_in_llvm_ir(lines)
    else:
        ir_op = {"sub": "add", "exchange": "xchg"}.get(op, op)
        if is_float and op != "exchange":
            ir_op = "f" + ir_op
        elif dtype in (qd.u32, qd.u64) and op in ("min", "max"):
            ir_op = "u" + ir_op
        for line in _find_atomic_rmw_lines(lines, ir_op):
            assert f" {'seq_cst' if qd.lang.impl.current_cfg().arch == qd.cpu else 'monotonic'}" in line, line
            if qd.lang.impl.current_cfg().arch == qd.amdgpu and not (is_float and op == "exchange"):
                assert 'syncscope("agent")' in line, line


@test_utils.test(
    arch=[qd.cuda, qd.amdgpu],
    require=qd.extension.quant_basic,
    print_kernel_llvm_ir=True,
    ir_keyed_disk_cache=False,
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
    # The unoptimized dump keeps the packed-field CAS in its runtime helper.
    lines = _read_kernel_ir_lines(tmp_path, "atomic_add_partial_bits_b32")
    _check_cas_ordering_in_llvm_ir(lines)
