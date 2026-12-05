"""Tests for ``layout=`` on the ndarray constructors: ``qd.ndarray``, ``qd.Vector.ndarray`` and ``qd.Matrix.ndarray``.

Contract verified here (the same one ``qd.tensor(..., backend=qd.Backend.NDARRAY, layout=...)`` follows):

- ``shape`` is the canonical shape; the buffer is allocated at the physical (permuted) shape and tagged with the layout.
- Kernel subscripts, struct-for loops and host-side ``x[i, j]`` all take canonical indices.
- ``to_numpy()`` / ``from_numpy()`` round-trip in canonical order, and the zero-copy view exposes the physical strides.
- ``needs_grad=True`` tags the grad companion with the same layout.
- Identity layouts produce a plain untagged ndarray; invalid layouts and ``order=`` are rejected.
"""

import itertools

import numpy as np
import pytest

import quadrants as qd

from tests.helpers import test_utils

_CANONICAL = (3, 4)
_PHYSICAL = (4, 3)


def _make_scalar(**kwargs):
    return qd.ndarray(qd.f32, _CANONICAL, **kwargs)


def _make_vector(**kwargs):
    return qd.Vector.ndarray(2, qd.f32, _CANONICAL, **kwargs)


def _make_matrix(**kwargs):
    return qd.Matrix.ndarray(2, 3, qd.f32, _CANONICAL, **kwargs)


def _make_vector_dtype(**kwargs):
    return qd.ndarray(qd.types.vector(2, qd.f32), _CANONICAL, **kwargs)


def _make_matrix_dtype(**kwargs):
    return qd.ndarray(qd.types.matrix(2, 3, qd.f32), _CANONICAL, **kwargs)


CONSTRUCTORS = [_make_scalar, _make_vector, _make_matrix, _make_vector_dtype, _make_matrix_dtype]
CONSTRUCTOR_IDS = ["ndarray", "vector_ndarray", "matrix_ndarray", "ndarray_vector_dtype", "ndarray_matrix_dtype"]


def _get_expected(arr):
    """Return the canonical reference contents: element ``(i, j)``, flat component ``c`` holds ``i * 100 + j * 10 + c``."""
    n_components = int(np.prod(arr.element_shape))
    out = np.zeros(_CANONICAL + (n_components,), dtype=np.float32)
    for i, j, c in itertools.product(range(_CANONICAL[0]), range(_CANONICAL[1]), range(n_components)):
        out[i, j, c] = i * 100 + j * 10 + c
    return out.reshape(_CANONICAL + tuple(arr.element_shape))


@qd.kernel
def _fill_scalar_by_subscript(x: qd.types.ndarray(ndim=2)):
    for i, j in qd.ndrange(_CANONICAL[0], _CANONICAL[1]):
        x[i, j] = i * 100 + j * 10


@qd.kernel
def _fill_vector_by_subscript(x: qd.types.ndarray(ndim=2)):
    for i, j in qd.ndrange(_CANONICAL[0], _CANONICAL[1]):
        for c in qd.static(range(2)):
            x[i, j][c] = i * 100 + j * 10 + c


@qd.kernel
def _fill_matrix_by_subscript(x: qd.types.ndarray(ndim=2)):
    for i, j in qd.ndrange(_CANONICAL[0], _CANONICAL[1]):
        for r, c in qd.static(qd.ndrange(2, 3)):
            x[i, j][r, c] = i * 100 + j * 10 + r * 3 + c


@qd.kernel
def _fill_scalar_by_struct_for(x: qd.types.ndarray(ndim=2)):
    for i, j in x:
        x[i, j] = i * 100 + j * 10


@qd.kernel
def _fill_vector_by_struct_for(x: qd.types.ndarray(ndim=2)):
    for i, j in x:
        for c in qd.static(range(2)):
            x[i, j][c] = i * 100 + j * 10 + c


@qd.kernel
def _fill_matrix_by_struct_for(x: qd.types.ndarray(ndim=2)):
    for i, j in x:
        for r, c in qd.static(qd.ndrange(2, 3)):
            x[i, j][r, c] = i * 100 + j * 10 + r * 3 + c


_FILL_BY_SUBSCRIPT = {0: _fill_scalar_by_subscript, 1: _fill_vector_by_subscript, 2: _fill_matrix_by_subscript}
_FILL_BY_STRUCT_FOR = {0: _fill_scalar_by_struct_for, 1: _fill_vector_by_struct_for, 2: _fill_matrix_by_struct_for}


@pytest.mark.parametrize("make", CONSTRUCTORS, ids=CONSTRUCTOR_IDS)
@test_utils.test(arch=qd.cpu)
def test_ndarray_layout_allocates_physical_and_tags(make):
    a = make(layout=(1, 0))
    assert isinstance(a, qd.Ndarray)
    assert a.layout == (1, 0)
    assert tuple(a.shape) == _CANONICAL
    assert tuple(a._physical_shape) == _PHYSICAL


@pytest.mark.parametrize("make", CONSTRUCTORS, ids=CONSTRUCTOR_IDS)
@pytest.mark.parametrize("layout", [None, (0, 1), [0, 1]])
@test_utils.test(arch=qd.cpu)
def test_ndarray_identity_layout_does_not_tag(make, layout):
    a = make(layout=layout)
    assert a.layout is None
    assert a._qd_layout is None
    assert tuple(a._physical_shape) == _CANONICAL


@pytest.mark.parametrize("make", CONSTRUCTORS, ids=CONSTRUCTOR_IDS)
@test_utils.test(arch=qd.cpu)
def test_ndarray_layout_accepts_list(make):
    a = make(layout=[1, 0])
    assert a.layout == (1, 0)
    assert tuple(a._physical_shape) == _PHYSICAL


@pytest.mark.parametrize("layout", list(itertools.permutations(range(3))))
@test_utils.test(arch=qd.cpu)
def test_ndarray_layout_matches_tensor_factory_rank3(layout):
    a = qd.ndarray(qd.f32, (2, 3, 4), layout=layout)
    t = qd.tensor(qd.f32, (2, 3, 4), backend=qd.Backend.NDARRAY, layout=layout)
    assert a.layout == t.layout
    assert tuple(a.shape) == tuple(t.shape) == (2, 3, 4)
    assert tuple(a._physical_shape) == tuple(t._unwrap()._physical_shape) == tuple((2, 3, 4)[axis] for axis in layout)


@test_utils.test(arch=qd.cpu)
def test_ndarray_layout_int_shape():
    a = qd.ndarray(qd.f32, 5, layout=(0,))
    assert a.layout is None
    assert tuple(a.shape) == (5,)


@pytest.mark.parametrize("make", CONSTRUCTORS, ids=CONSTRUCTOR_IDS)
@pytest.mark.parametrize("fill_kernels", [_FILL_BY_SUBSCRIPT, _FILL_BY_STRUCT_FOR], ids=["subscript", "struct_for"])
@test_utils.test(arch=qd.cpu)
def test_ndarray_layout_kernel_indexing_is_canonical(make, fill_kernels):
    tagged = make(layout=(1, 0))
    plain = make()
    fill_kernels[len(tagged.element_shape)](tagged)
    fill_kernels[len(plain.element_shape)](plain)
    np.testing.assert_array_equal(tagged.to_numpy(), _get_expected(tagged))
    np.testing.assert_array_equal(tagged.to_numpy(), plain.to_numpy())


@pytest.mark.parametrize("make", CONSTRUCTORS, ids=CONSTRUCTOR_IDS)
@test_utils.test(arch=qd.cpu)
def test_ndarray_layout_storage_is_permuted(make):
    """The zero-copy view keeps the canonical shape but walks the physical buffer: axis 1 is outermost."""
    a = make(layout=(1, 0))
    _FILL_BY_SUBSCRIPT[len(a.element_shape)](a)
    view = a.to_numpy(copy=False)
    assert view.shape == _CANONICAL + tuple(a.element_shape)
    element_bytes = int(np.prod(a.element_shape)) * view.itemsize
    assert view.strides[:2] == (element_bytes, _CANONICAL[0] * element_bytes)
    np.testing.assert_array_equal(view, _get_expected(a))


@pytest.mark.parametrize("make", CONSTRUCTORS, ids=CONSTRUCTOR_IDS)
@test_utils.test(arch=qd.cpu)
def test_ndarray_layout_numpy_roundtrip(make):
    a = make(layout=(1, 0))
    src = _get_expected(a)
    a.from_numpy(src)
    np.testing.assert_array_equal(a.to_numpy(), src)


@pytest.mark.parametrize("make", CONSTRUCTORS, ids=CONSTRUCTOR_IDS)
@test_utils.test(arch=qd.cpu)
def test_ndarray_layout_host_indexing_is_canonical(make):
    a = make(layout=(1, 0))
    src = _get_expected(a)
    a.from_numpy(src)
    for i, j in itertools.product(range(_CANONICAL[0]), range(_CANONICAL[1])):
        np.testing.assert_array_equal(np.asarray(a[i, j].to_numpy() if a.element_shape else a[i, j]), src[i, j])

    a[2, 1] = np.full(a.element_shape, -1.0).tolist() if a.element_shape else -1.0
    expected = src.copy()
    expected[2, 1] = -1.0
    np.testing.assert_array_equal(a.to_numpy(), expected)


@pytest.mark.parametrize("make", CONSTRUCTORS, ids=CONSTRUCTOR_IDS)
@test_utils.test(arch=qd.cpu)
def test_ndarray_layout_fill(make):
    a = make(layout=(1, 0), fill=7.0)
    np.testing.assert_array_equal(a.to_numpy(), np.full(_CANONICAL + tuple(a.element_shape), 7.0))


@pytest.mark.parametrize("make", CONSTRUCTORS, ids=CONSTRUCTOR_IDS)
@test_utils.test(arch=qd.cpu)
def test_ndarray_layout_tags_grad(make):
    a = make(layout=(1, 0), needs_grad=True)
    assert a.grad is not None
    assert a.grad.layout == (1, 0)
    assert tuple(a.grad.shape) == _CANONICAL
    assert tuple(a.grad._physical_shape) == _PHYSICAL


@test_utils.test(arch=qd.cpu)
def test_ndarray_layout_grad_kernel_indexing_is_canonical():
    @qd.kernel
    def square(x: qd.types.ndarray(ndim=2), y: qd.types.ndarray(ndim=2)):
        for i, j in x:
            y[i, j] = x[i, j] * x[i, j]

    x = qd.ndarray(qd.f32, _CANONICAL, needs_grad=True, layout=(1, 0))
    y = qd.ndarray(qd.f32, _CANONICAL, needs_grad=True, layout=(1, 0))
    src = np.arange(12, dtype=np.float32).reshape(_CANONICAL)
    x.from_numpy(src)
    y.grad.fill(1.0)
    square.grad(x, y)
    np.testing.assert_allclose(x.grad.to_numpy(), 2 * src)


@pytest.mark.parametrize("make", CONSTRUCTORS, ids=CONSTRUCTOR_IDS)
@pytest.mark.parametrize("layout", [(0,), (0, 1, 2), (0, 0), (1, 2)])
@test_utils.test(arch=qd.cpu)
def test_ndarray_layout_rejects_invalid(make, layout):
    with pytest.raises(ValueError, match="layout"):
        make(layout=layout)


@pytest.mark.parametrize("make", CONSTRUCTORS, ids=CONSTRUCTOR_IDS)
@test_utils.test(arch=qd.cpu)
def test_ndarray_rejects_order(make):
    with pytest.raises(TypeError, match="order"):
        make(order="ji")
