"""Tensors: per-tensor backend and layout.

This module is the user-facing entry point for selecting a tensor backend (``qd.field`` vs ``qd.ndarray``) and an
optional physical memory layout on a per-tensor basis.

See ``docs/source/user_guide/tensor.md`` for the user guide.

``qd.Tensor`` is the wrapper *class* defined in ``_tensor_wrapper.py``; it doubles as the polymorphic kernel-argument
annotation. Dispatch sites check ``annotation is Tensor`` (the class). See ``_func_base.py``,
``_kernel_specialization_mapper_hotpath.py`` and
``function_def_transformer.py``.
"""

# pylint: disable=import-outside-toplevel
# (Late imports below are intentional, to break circular import cycles between the tensor entry point and the
# lang/types subpackages.)

import numbers
from enum import IntEnum

# Re-export so ``from quadrants._tensor import *`` still binds ``Tensor`` — keeps the wildcard import in
# ``__init__.py`` simple and atomic.
from quadrants._tensor_wrapper import Tensor
from quadrants._tensor_wrapper import wrap as _wrap_impl
from quadrants.lang._fill_initializer import _FillValue

__all__ = [
    "Backend",
    "Tensor",
    "tensor",
]

# Marker tuples prefixed onto cache keys to keep field-resolved and ndarray-resolved instantiations of the same
# qd.Tensor slot distinct.
_TENSOR_T_FIELD_MARKER = "__qd_tensor_t_field__"
_TENSOR_T_NDARRAY_MARKER = "__qd_tensor_t_ndarray__"

# ----------------------------------------------------------------------------
# Internal: attach layout metadata to an existing Ndarray.
# ----------------------------------------------------------------------------


def _with_layout(ndarray, layout):
    """Tag ``ndarray`` with a canonical-axis permutation. Internal.

    Accepts either a bare ``Ndarray`` or a ``Tensor`` wrapper around one; in the wrapper case the tag goes on the
    underlying impl so the kernel-arg unwrap hook (and the AST rewrite that gates on ``_qd_layout``) sees it.

    If a companion ``grad`` ndarray exists (allocated by ``needs_grad=True``), the tag is propagated to it so kernel
    code reading ``x.grad[...]`` goes through the same canonical->physical AST rewrite as ``x[...]``.
    """
    # Unwrap Tensor wrappers transparently. Imported lazily to dodge the _tensor_wrapper -> _tensor cycle.
    from quadrants._tensor_wrapper import (  # pylint: disable=reimported
        Tensor as _TensorWrapper,
    )

    if isinstance(ndarray, _TensorWrapper):
        ndarray = ndarray._unwrap()

    layout = tuple(layout)
    ndim = len(ndarray.shape)
    if len(layout) != ndim:
        raise ValueError(f"layout has {len(layout)} entries but ndarray has {ndim} dims")
    if sorted(layout) != list(range(ndim)):
        raise ValueError(f"layout={layout!r} is not a permutation of range({ndim})")
    ndarray._qd_layout = layout
    grad = getattr(ndarray, "grad", None)
    if grad is not None and getattr(grad, "_qd_layout", None) != layout:
        grad._qd_layout = layout
    return ndarray


class Backend(IntEnum):
    """Tensor storage backend.

    Each value selects one of Quadrants' two underlying tensor implementations:

    - :attr:`FIELD` (``qd.field``): faster at runtime; recompiles kernels whenever any dimension size changes. Best for
      tensors whose shape is effectively static across a run.
    - :attr:`NDARRAY` (``qd.ndarray``): slightly slower at runtime but avoids kernel recompilation when sizes change.
      Best for tensors whose shape varies frequently (e.g. dynamic batch sizes, growing buffers).

    The choice is made per tensor at allocation time. A single program can freely mix both backends.
    """

    FIELD = 0
    NDARRAY = 1


def _coerce_backend(backend):
    if isinstance(backend, Backend):
        return backend
    try:
        return Backend(backend)
    except (ValueError, TypeError) as e:
        valid = ", ".join(f"qd.Backend.{m.name}" for m in Backend)
        raise ValueError(f"backend={backend!r} is not a valid qd.Backend; expected one of {valid}") from e


# Kwargs explicitly accepted by the unified tensor factories (in addition to the positional ``dtype`` / ``shape`` /
# ``n`` / ``m``). The factories hard-validate against these sets so typos and backend-specific options don't silently
# work on one backend and raise cryptic errors deep in the other. Users who need backend-specific knobs (e.g.
# ``offset=`` for field offset indexing, ``order=`` for SoA layouts) should call ``qd.field`` / ``qd.ndarray`` directly
# — they have explicitly opted out of the unified tensor API.
_TENSOR_ACCEPTED_KWARGS = frozenset({"backend", "needs_grad", "layout", "fill"})


def _validate_kwargs(kwargs, *, factory_name, accepted):
    if "order" in kwargs:
        raise TypeError(f"{factory_name}(...) does not accept order=; pass layout=(...) instead")
    extra = set(kwargs) - accepted
    if extra:
        accepted_str = ", ".join(sorted(accepted | {"dtype", "shape"}))
        raise TypeError(
            f"{factory_name}() got unexpected keyword argument(s) " f"{sorted(extra)!r}; accepted: {accepted_str}"
        )


def _validate_and_get_layout(layout, ndim):
    """Validate ``layout`` against a rank-``ndim`` shape and return it as a tuple, or ``None`` for the identity.

    ``layout`` is a tuple of ``ndim`` ints — a permutation of ``range(ndim)`` — listing the *canonical* axis index at
    each successive memory-nesting level, outermost first.
    """
    if not isinstance(layout, tuple):
        layout = tuple(layout)
    if len(layout) != ndim:
        raise ValueError(f"layout has {len(layout)} entries but shape has {ndim} " f"dimensions; they must match")
    if sorted(layout) != list(range(ndim)):
        raise ValueError(f"layout={layout!r} is not a permutation of range({ndim})")
    if layout == tuple(range(ndim)):
        return None
    return layout


def _layout_to_order(layout, ndim):
    """Validate ``layout`` and translate it to the ``order=`` string accepted by :func:`quadrants.field`.

    ``layout=(1, 0)`` for a 2-D tensor means axis 1 is the outer SNode, axis 0 is the inner one (i.e. transposed
    storage), which translates to ``order='ji'``. See :func:`_validate_and_get_layout` for the convention.

    Returns ``None`` for the identity permutation, so the caller can omit ``order=`` entirely (matches the unsuffixed
    default).
    """
    layout = _validate_and_get_layout(layout, ndim)
    if layout is None:
        return None  # identity layout — no order= needed
    return "".join(chr(ord("i") + axis) for axis in layout)


def _create_ndarray_with_layout(create_ndarray, shape, layout):
    """Allocate an ndarray of canonical ``shape`` whose storage follows ``layout``. Internal.

    Backs the ``layout=`` argument of ``qd.ndarray``, ``qd.Vector.ndarray`` and ``qd.Matrix.ndarray``.
    ``create_ndarray(physical_shape)`` allocates the untagged ndarray (and its grad companion, if requested). A
    non-identity layout allocates it at the physical (permuted) shape and tags it, so that kernel subscripts, struct-for
    loops and the Python-side accessors translate canonical indices to physical ones. The identity layout allocates a
    plain untagged ndarray.
    """
    shape_t = (shape,) if isinstance(shape, numbers.Number) else tuple(shape)
    layout_t = _validate_and_get_layout(layout, len(shape_t))
    if layout_t is None:
        return create_ndarray(shape_t)
    arr = create_ndarray(tuple(shape_t[axis] for axis in layout_t))
    # _with_layout propagates the tag to the companion grad ndarray if one was allocated by needs_grad=True, so kernel
    # code reading x.grad[i, j, ...] goes through the same canonical->physical AST rewrite as the primal access.
    return _with_layout(arr, layout_t)


def tensor(dtype, shape, *, backend=Backend.NDARRAY, layout=None, fill: _FillValue | None = None, **kwargs):
    """Allocate a tensor on the chosen backend, optionally with a custom physical layout.

    Thin dispatcher over :func:`quadrants.field` and :func:`quadrants.ndarray` that selects between the two via the
    :class:`Backend` enum.

    Args:
        dtype: Element data type (e.g. ``qd.f32``, ``qd.i32``, or a compound type from ``qd.types``).
        shape: Shape of the tensor as an ``int`` or tuple of ``int``.
        backend (Backend, optional): Storage backend. Defaults to :attr:`Backend.NDARRAY`.
        layout (tuple of int, optional): Permutation of canonical axes describing the physical memory nesting order,
            outermost first. For a rank-N tensor, must be a permutation of ``range(N)``. ``None`` (default) and the
            identity permutation both mean "natural row-major-like layout" (no permutation is applied). For vector or
            matrix dtypes, only the shape axes are permuted; component axes remain innermost in their original order.

            ``shape`` is always interpreted as the **canonical** shape (the shape you index inside kernels). The
            underlying allocation is automatically sized to the permuted *physical* shape, and kernel subscripts
            ``x[i, j, ...]`` are rewritten to hit the right physical slot. Supported on both ``Backend.FIELD`` and
            ``Backend.NDARRAY``.
        fill (optional): Initial scalar or per-component values. Field initialization is deferred with allocation;
            ndarray initialization is submitted during allocation. None preserves the allocator's default values.

    Returns:
        A ``Tensor``, ``VectorTensor``, or ``MatrixTensor`` wrapper for the selected backend and element type.
        ``.shape`` reports the canonical shape; the physical layout is managed transparently.

    Example::

        >>> import quadrants as qd
        >>> qd.init(arch=qd.x64)
        >>> a = qd.tensor(qd.f32, shape=(4, 5))                       # default layout
        >>> b = qd.tensor(qd.f32, shape=(4, 5), layout=(1, 0))        # transposed storage
        >>> c = qd.tensor(qd.f32, shape=(4, 5), backend=qd.Backend.NDARRAY)
        >>> d = qd.tensor(qd.f32, shape=(4, 5), backend=qd.Backend.NDARRAY,
        ...               layout=(1, 0))                              # transposed ndarray

    Raises:
        ValueError: If ``backend`` is not a valid :class:`Backend` member, or if ``layout`` is not a permutation of
            ``range(len(shape))``.
        TypeError: If any keyword argument outside the accepted set is passed (see ``_TENSOR_ACCEPTED_KWARGS``).
    """
    from quadrants.lang._ndarray import (
        Ndarray,  # pylint: disable=import-outside-toplevel
    )
    from quadrants.lang.field import Field  # pylint: disable=import-outside-toplevel

    if isinstance(dtype, (Ndarray, Field, Tensor)):
        raise TypeError(
            f"qd.tensor() allocates a new tensor; to wrap an existing {type(dtype).__name__}, use qd.wrap(impl) instead"
        )
    _validate_kwargs(kwargs, factory_name="qd.tensor", accepted=_TENSOR_ACCEPTED_KWARGS)
    backend = _coerce_backend(backend)
    forwarded = {k: v for k, v in kwargs.items() if k != "backend"}
    # pylint: disable-next=import-outside-toplevel  # late import to break circular dependency
    from quadrants.lang import impl

    if backend is Backend.FIELD:
        shape_t = (shape,) if isinstance(shape, int) else tuple(shape)
        order = _layout_to_order(layout, len(shape_t)) if layout is not None else None
        if order is not None:
            forwarded["order"] = order
        f = impl.field(dtype, shape, fill=fill, **forwarded)
        # The canonical->physical layout permutation is attached by ``_field`` itself via ``_qd_layout`` (identical
        # attribute to the one ``Ndarray`` uses). The AST subscript rewrite in ``build_Subscript`` /
        # ``build_struct_for`` reads it to permute user-supplied canonical indices into physical storage order;
        # ``Field.layout`` reads the same attribute for introspection.
        return _wrap_impl(f)
    if backend is Backend.NDARRAY:
        return _wrap_impl(impl.ndarray(dtype, shape, layout=layout, fill=fill, **forwarded))
    raise AssertionError(f"unhandled Backend member: {backend!r}")
