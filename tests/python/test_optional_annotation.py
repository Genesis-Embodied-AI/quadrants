"""Tests for the `T | None` optional kernel-argument spelling."""

import typing

import numpy as np
import pytest

import quadrants as qd
from quadrants.lang.exception import QuadrantsSyntaxError
from quadrants.types.ndarray_type import NdarrayType

from tests.helpers import test_utils

# Parse + normalization (decoration-time): the union spelling is accepted and marks the slot optional.


def _arg0(kernel):
    return kernel._primal._declared_arg_metas[0]


def test_tensor_union_parses_and_marks_optional():
    @qd.kernel
    def k(x: qd.Tensor | None):
        pass

    meta = _arg0(k)
    assert meta.optional is True
    # None is stripped: the stored annotation is the bare qd.Tensor.
    assert meta.annotation is qd.Tensor


def test_template_union_parses_and_marks_optional():
    @qd.kernel
    def k(x: qd.types.Template | None):
        pass

    meta = _arg0(k)
    assert meta.optional is True
    assert meta.annotation is qd.types.Template


def test_ndarray_union_parses_and_preserves_spec():
    @qd.kernel
    def k(x: qd.types.NDArray[qd.f32, 1] | None):
        pass

    meta = _arg0(k)
    assert meta.optional is True
    # The dtype/ndim on the subscripted instance must survive the __or__ unwrap.
    assert isinstance(meta.annotation, NdarrayType)
    assert meta.annotation.ndim == 1
    assert meta.annotation.dtype == qd.f32


def test_optional_typing_form_parses_for_class_families():
    """`typing.Optional[T]` works for the class-style families; ndarray stays `|`-only because `NDArray[...]` is
    an instance and `typing.Optional` rejects instances."""

    @qd.kernel
    def kt(x: typing.Optional[qd.Tensor]):
        pass

    @qd.kernel
    def ktemplate(x: typing.Optional[qd.types.Template]):
        pass

    assert _arg0(kt).optional is True
    assert _arg0(kt).annotation is qd.Tensor
    assert _arg0(ktemplate).optional is True
    assert _arg0(ktemplate).annotation is qd.types.Template


def test_non_optional_annotation_stays_non_optional():
    @qd.kernel
    def k(x: qd.Tensor):
        pass

    assert _arg0(k).optional is False
    assert _arg0(k).annotation is qd.Tensor


@test_utils.test(arch=qd.cpu)
def test_union_without_none_is_rejected() -> None:
    """Check a scalar call still rejects an unsupported union annotation."""

    @qd.kernel
    def k(x: int | float) -> None:
        pass

    with pytest.raises(QuadrantsSyntaxError, match=r"T \| None"):
        k(1)


@test_utils.test(arch=qd.cpu)
def test_multi_member_optional_union_is_rejected() -> None:
    """Check scalar calls reject multi-member unions even though None overrides the annotation."""

    @qd.kernel
    def k(x: qd.Tensor | int | None) -> None:
        pass

    k(None)
    with pytest.raises(QuadrantsSyntaxError, match=r"T \| None"):
        k(1)


@pytest.mark.parametrize("annotation, value", [(int | None, 7), (float | None, 2.5), (qd.f32 | None, 2.5)])
@test_utils.test(arch=qd.cpu)
def test_optional_scalar_annotation(annotation: object, value: int | float) -> None:
    """Check optional Python and Quadrants scalar annotations alternate between None and present values."""

    @qd.kernel
    def read(x: annotation) -> qd.f32:
        result = 0.0
        if qd.static(x is not None):
            result = x
        return result

    for arriving, expected in ((None, 0.0), (value, value), (None, 0.0), (value, value)):
        assert read(arriving) == expected
    assert len(read._primal._mapper.mapping) == 2


# Runtime: qd.Tensor | None works end to end (both branches), just like the bare spelling.


@test_utils.test()
def test_tensor_union_none_and_present_run():
    out = qd.ndarray(qd.f32, shape=(4,))
    bias = qd.ndarray(qd.f32, shape=(4,))
    bias.from_numpy(np.full(4, 100.0, dtype=np.float32))

    @qd.kernel
    def add_bias(out: qd.types.NDArray[qd.f32, 1], bias: qd.Tensor | None):
        for i in range(out.shape[0]):
            if qd.static(bias is not None):
                out[i] = qd.f32(i) + bias[i]
            else:
                out[i] = qd.f32(i)

    add_bias(out, None)
    np.testing.assert_array_equal(out.to_numpy(), np.arange(4, dtype=np.float32))

    add_bias(out, qd.wrap(bias))
    np.testing.assert_array_equal(out.to_numpy(), np.arange(4, dtype=np.float32) + 100.0)

    # Present and absent branches specialize separately.
    assert len(add_bias._primal._mapper.mapping) == 2


@test_utils.test()
def test_template_union_none_and_present_run():
    out = qd.ndarray(qd.i32, shape=(1,))

    @qd.kernel
    def pick(out: qd.types.NDArray[qd.i32, 1], flag: qd.types.Template | None):
        if qd.static(flag is not None):
            out[0] = flag
        else:
            out[0] = -1

    pick(out, None)
    assert out.to_numpy()[0] == -1

    pick(out, 7)
    assert out.to_numpy()[0] == 7


# Runtime: qd.types.NDArray[...] | None


@test_utils.test()
def test_ndarray_union_present_value_runs():
    a = qd.ndarray(qd.f32, shape=(4,))

    @qd.kernel
    def fill(x: qd.types.NDArray[qd.f32, 1] | None):
        for i in range(x.shape[0]):
            x[i] = qd.f32(i) * 10.0

    fill(a)
    np.testing.assert_array_equal(a.to_numpy(), np.array([0, 10, 20, 30], dtype=np.float32))


@test_utils.test()
def test_ndarray_union_none_launches_absent():
    """Absent optional ndarray consumes no runtime arg; the following required slot still binds correctly."""
    a = qd.ndarray(qd.f32, shape=(4,))

    @qd.kernel
    def maybe_fill(x: qd.types.NDArray[qd.f32, 1] | None, out: qd.types.NDArray[qd.f32, 1]):
        for i in range(out.shape[0]):
            out[i] = qd.f32(i)

    maybe_fill(None, a)
    np.testing.assert_array_equal(a.to_numpy(), np.arange(4, dtype=np.float32))


@test_utils.test()
def test_ndarray_union_none_and_present_specialize_separately():
    """Present and absent calls compile distinct specializations via qd.static(x is not None)."""
    out = qd.ndarray(qd.f32, shape=(4,))
    bias = qd.ndarray(qd.f32, shape=(4,))
    bias.from_numpy(np.full(4, 100.0, dtype=np.float32))

    @qd.kernel
    def add_bias(out: qd.types.NDArray[qd.f32, 1], bias: qd.types.NDArray[qd.f32, 1] | None):
        for i in range(out.shape[0]):
            if qd.static(bias is not None):
                out[i] = qd.f32(i) + bias[i]
            else:
                out[i] = qd.f32(i)

    add_bias(out, None)
    np.testing.assert_array_equal(out.to_numpy(), np.arange(4, dtype=np.float32))

    add_bias(out, bias)
    np.testing.assert_array_equal(out.to_numpy(), np.arange(4, dtype=np.float32) + 100.0)

    assert len(add_bias._primal._mapper.mapping) == 2


@test_utils.test()
def test_ndarray_union_absent_in_middle_preserves_arg_binding():
    """An absent optional ndarray between two required slots keeps runtime-arg accounting aligned."""
    first = qd.ndarray(qd.f32, shape=(4,))
    last = qd.ndarray(qd.f32, shape=(4,))

    @qd.kernel
    def k(
        first: qd.types.NDArray[qd.f32, 1],
        mid: qd.types.NDArray[qd.f32, 1] | None,
        last: qd.types.NDArray[qd.f32, 1],
    ):
        for i in range(first.shape[0]):
            first[i] = qd.f32(i)
            last[i] = qd.f32(i) * 2.0

    k(first, None, last)
    np.testing.assert_array_equal(first.to_numpy(), np.arange(4, dtype=np.float32))
    np.testing.assert_array_equal(last.to_numpy(), np.arange(4, dtype=np.float32) * 2.0)


# ndarray autodiff is only supported on these backends (vulkan excluded).
_archs_support_ndarray_ad = [qd.cpu, qd.cuda, qd.amdgpu, qd.metal]


@test_utils.test(arch=_archs_support_ndarray_ad, require=qd.extension.adstack)
def test_ndarray_union_autodiff_present():
    """Autodiff through a present optional ndarray slot matches the non-optional case."""
    N = 10

    @qd.kernel
    def compute(
        a: qd.types.NDArray[qd.f32, 1] | None,
        b: qd.types.NDArray[qd.i32, 1],
        p: qd.types.NDArray[qd.f32, 1],
    ):
        for i in range(N):
            ret = 1.0
            for j in range(b[i]):
                ret = ret + a[i]
            p[i] = ret

    a = qd.ndarray(qd.f32, shape=N, needs_grad=True)
    b = qd.ndarray(qd.i32, shape=N)
    p = qd.ndarray(qd.f32, shape=N, needs_grad=True)
    for i in range(N):
        a[i] = 3
        b[i] = i

    compute(a, b, p)
    for i in range(N):
        assert p[i] == a[i] * b[i] + 1
        p.grad[i] = 1

    compute.grad(a, b, p)
    for i in range(N):
        assert a.grad[i] == b[i]
