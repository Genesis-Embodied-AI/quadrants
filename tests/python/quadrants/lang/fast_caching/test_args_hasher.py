import dataclasses
from typing import NamedTuple

import numpy as np
import pytest

import quadrants as qd
from quadrants.lang._fast_caching import args_hasher
from quadrants.lang._fast_caching.args_hasher import FastcacheSkip
from quadrants.lang._runtime_typing.dataclass_schemas import (
    cached_infer_dataclass_schema,
)
from quadrants.lang._runtime_typing.types import DataclassInstance
from quadrants.lang.kernel_arguments import ArgMetadata
from quadrants.lang.util import has_pytorch

from tests.helpers import test_utils

if has_pytorch():
    import torch


def _build_dataclass_argument_disk_spec_sig(dataclass_instance: DataclassInstance) -> str | FastcacheSkip:
    """Supply inferred argument metadata, as kernel dispatch does before hashing."""
    meta = ArgMetadata(cached_infer_dataclass_schema(dataclass_instance, "state"), "state")
    return args_hasher.build_arguments_disk_spec_sig(False, [dataclass_instance], [meta])


@test_utils.test()
def test_args_hasher_numeric() -> None:
    seen = set()
    for arg in (3, 5.3, np.int32(3), np.int64(5), np.float32(2), np.float64(2)):
        for it in (0, 1):
            hash = args_hasher.build_arguments_disk_spec_sig(False, [arg], [None])
            assert hash is not None
            if it == 0:
                assert hash not in seen
                seen.add(hash)
            else:
                assert hash in seen


@pytest.mark.parametrize(
    "annotation,cache_value",
    [
        (None, False),
        (qd.i32, False),
        (qd.Template, True),
    ],
)
@test_utils.test()
def test_args_hasher_numeric_maybe_template(annotation: object, cache_value: bool) -> None:
    for arg in (3, 5.3, np.int32(3), np.int64(5), np.float32(2), np.float64(2)):
        orig_type = type(arg)
        arg_meta = ArgMetadata(name="", annotation=annotation)
        hash1 = args_hasher.build_arguments_disk_spec_sig(False, [arg], [arg_meta])
        assert hash1 is not None

        arg += 1
        assert type(arg) == orig_type
        arg_meta = ArgMetadata(name="", annotation=annotation)
        hash2 = args_hasher.build_arguments_disk_spec_sig(False, [arg], [arg_meta])
        assert hash2 is not None
        if cache_value:
            assert hash1 != hash2
        else:
            assert hash1 == hash2


@test_utils.test()
def test_args_hasher_none_is_cacheable() -> None:
    """A ``None`` argument must hash to a stable key rather than disabling fast cache.

    Reaching the catch-all in ``build_argument_disk_spec_sig`` makes ``build_arguments_disk_spec_sig`` return
    ``FastcacheSkip.WARN``, which disables fast cache for the whole call. ``None`` is a singleton, so it is tagged with
    a constant instead: it hashes, the hash is stable across calls, and it does not poison the other arguments in the
    same call.
    """
    for annotation in (None, qd.Tensor, qd.Template):
        arg_meta = ArgMetadata(name="", annotation=annotation)
        hash1 = args_hasher.build_arguments_disk_spec_sig(False, [None], [arg_meta])
        assert not isinstance(hash1, FastcacheSkip)
        assert hash1
        hash2 = args_hasher.build_arguments_disk_spec_sig(False, [None], [arg_meta])
        assert hash1 == hash2

    # A None argument does not disable fast cache for the other (valid) arguments in the same call.
    mixed = args_hasher.build_arguments_disk_spec_sig(False, [None, 3], [None, None])
    assert not isinstance(mixed, FastcacheSkip)
    assert mixed


@test_utils.test()
def test_args_hasher_bool() -> None:
    seen = set()
    for arg in (False, np.bool(False)):
        print("arg", arg, type(arg))
        for it in (0, 1):
            hash = args_hasher.build_arguments_disk_spec_sig(False, [arg], [None])
            assert hash is not None
            if it == 0:
                assert hash not in seen
                seen.add(hash)
            else:
                assert hash in seen


@pytest.mark.parametrize(
    "annotation,cache_value",
    [
        (None, False),
        (qd.i32, False),
        (qd.Template, True),
    ],
)
@test_utils.test()
def test_args_hasher_bool_maybe_template(annotation: object, cache_value: bool) -> None:
    for arg1, arg2 in [(False, True), (np.bool_(False), np.bool_(True))]:
        arg_meta = ArgMetadata(name="", annotation=annotation)
        hash1 = args_hasher.build_arguments_disk_spec_sig(False, [arg1], [arg_meta])
        assert hash1 is not None

        arg_meta = ArgMetadata(name="", annotation=annotation)
        hash2 = args_hasher.build_arguments_disk_spec_sig(False, [arg2], [arg_meta])
        assert hash2 is not None
        if cache_value:
            assert hash1 != hash2
        else:
            assert hash1 == hash2


@test_utils.test()
def test_args_hasher_data_oriented() -> None:
    @qd.data_oriented
    class Foo: ...

    foo = Foo()
    assert args_hasher.build_arguments_disk_spec_sig(False, [foo], [None]) is not None


@test_utils.test()
def test_args_hasher_data_oriented_template_primitives_value_not_keyed() -> None:
    """A normal @qd.data_oriented bakes primitive members into the kernel, so the fastcache key includes their value.
    @qd.data_oriented(template_primitives=False) lifts them to runtime scalar args instead, so the key must depend on
    the primitive's *type* only - otherwise fastcache would recompile on every value change, defeating the feature."""

    @qd.data_oriented(template_primitives=False)
    class Runtime:
        def __init__(self, k):
            self.k = k

    @qd.data_oriented
    class Baked:
        def __init__(self, k):
            self.k = k

    h = args_hasher.build_arguments_disk_spec_sig

    # Lifted (runtime) primitive: value change -> same key.
    h_rt = h(False, [Runtime(3)], [None])
    assert h_rt is not None and not isinstance(h_rt, FastcacheSkip)
    assert h_rt == h(False, [Runtime(7)], [None])

    # Baked primitive (default): value change -> different key.
    h_baked = h(False, [Baked(3)], [None])
    assert h_baked is not None and not isinstance(h_baked, FastcacheSkip)
    assert h_baked != h(False, [Baked(7)], [None])


@test_utils.test()
def test_args_hasher_data_oriented_template_primitives_nested_value_not_keyed() -> None:
    """The type-only keying applies through nested template_primitives=False data_oriented members and alongside
    ndarray members (the engine-F shape: Engine -> subsystem -> bare-primitive loop bound + ndarray buffers)."""

    @qd.data_oriented(template_primitives=False)
    class Inner:
        def __init__(self, n_rt):
            self.n_rt = n_rt
            self.buf = qd.ndarray(qd.f64, shape=(4,))

    @qd.data_oriented(template_primitives=False)
    class Outer:
        def __init__(self, n_rt):
            self.cap = 1000
            self.inner = Inner(n_rt)

    h = args_hasher.build_arguments_disk_spec_sig
    h4 = h(False, [Outer(4)], [None])
    assert h4 is not None and not isinstance(h4, FastcacheSkip)
    assert h4 == h(False, [Outer(6)], [None])


@test_utils.test()
def test_args_hasher_ndarray() -> None:
    seen = set()
    for dtype in [qd.i32, qd.i64, qd.f32, qd.f64]:
        for ndim in [0, 1, 2]:
            arg = qd.ndarray(dtype, [1] * ndim)
            for it in [0, 1]:
                hash = args_hasher.build_arguments_disk_spec_sig(False, [arg], [None])
                assert hash is not None
                if it == 0:
                    assert hash not in seen
                    seen.add(hash)
                else:
                    assert hash in seen


@test_utils.test()
def test_args_hasher_ndarray_vector() -> None:
    seen = set()
    for dtype in [qd.i32, qd.i64, qd.f32, qd.f64]:
        for vector_size in [2, 3]:
            for ndim in [0, 1, 2]:
                arg = qd.Vector.ndarray(vector_size, dtype, [1] * ndim)
                for it in [0, 1]:
                    hash = args_hasher.build_arguments_disk_spec_sig(False, [arg], [None])
                    assert hash is not None
                    if it == 0:
                        assert hash not in seen
                        seen.add(hash)
                    else:
                        assert hash in seen


@test_utils.test()
def test_args_hasher_ndarray_matrix() -> None:
    seen = set()
    for dtype in [qd.i32, qd.i64, qd.f32, qd.f64]:
        for m in [2, 3]:
            for n in [2, 3]:
                for ndim in [0, 1, 2]:
                    arg = qd.Matrix.ndarray(m, n, dtype, [1] * ndim)
                    for it in [0, 1]:
                        hash = args_hasher.build_arguments_disk_spec_sig(False, [arg], [None])
                        assert hash is not None
                        if it == 0:
                            assert hash not in seen
                            seen.add(hash)
                        else:
                            assert hash in seen


def _qd_init_same_arch() -> None:
    assert qd.cfg is not None
    qd.init(arch=getattr(qd, qd.cfg.arch.name))


@test_utils.test()
def test_args_hasher_field() -> None:
    """
    Check fields are correctly disabled.
    """
    for dtype in [qd.i32, qd.i64, qd.f32, qd.f64]:
        for shape in [(2,), (5,), (2, 5)]:
            _qd_init_same_arch()
            arg = qd.field(dtype, shape)
            hash = args_hasher.build_arguments_disk_spec_sig(False, [arg], [None])
            assert isinstance(hash, FastcacheSkip)


@test_utils.test()
def test_args_hasher_field_vector() -> None:
    seen = set()
    for dtype in [qd.i32, qd.i64, qd.f32, qd.f64]:
        for n in [2, 3]:
            for shape in [(2,), (5,), (2, 5)]:
                _qd_init_same_arch()
                arg = qd.Vector.field(n, dtype, shape)
                hash = args_hasher.build_arguments_disk_spec_sig(False, [arg], [None])
                assert isinstance(hash, FastcacheSkip)


@test_utils.test()
def test_args_hasher_field_matrix() -> None:
    seen = set()
    for dtype in [qd.i32, qd.i64, qd.f32, qd.f64]:
        for m in [2, 3]:
            for n in [2, 3]:
                for shape in [(2,), (5,), (2, 5)]:
                    _qd_init_same_arch()
                    arg = qd.Matrix.field(m, n, dtype, shape)
                    hash = args_hasher.build_arguments_disk_spec_sig(False, [arg], [None])
                    assert isinstance(hash, FastcacheSkip)


@test_utils.test()
def test_args_hasher_field_vs_ndarray() -> None:
    a_ndarray = qd.ndarray(qd.i32, 1)
    a_field = qd.field(qd.i32, 1)
    ndarray_hash = args_hasher.build_arguments_disk_spec_sig(False, [a_ndarray], [None])
    field_hash = args_hasher.build_arguments_disk_spec_sig(False, [a_field], [None])
    assert ndarray_hash is not None
    assert isinstance(field_hash, FastcacheSkip)
    assert ndarray_hash != field_hash


@test_utils.test()
def test_dataclass_disk_signatures_include_scalar_values() -> None:
    """Check that dataclass disk signatures ignore class names but distinguish scalar values and member names."""

    @dataclasses.dataclass(frozen=True)
    class MyConfigNoChecked:
        some_int_unchecked: int

    @dataclasses.dataclass(frozen=True)
    class MyConfigNoCheckedSame:
        some_int_unchecked: int

    @dataclasses.dataclass(frozen=True)
    class MyConfigNoCheckedDiff:
        some_int_new: int

    base = MyConfigNoChecked(some_int_unchecked=3)
    same = MyConfigNoCheckedSame(some_int_unchecked=3)
    diff = MyConfigNoCheckedDiff(some_int_new=3)

    h_base = _build_dataclass_argument_disk_spec_sig(base)
    assert isinstance(h_base, str)
    assert h_base == _build_dataclass_argument_disk_spec_sig(same)
    assert h_base != _build_dataclass_argument_disk_spec_sig(MyConfigNoChecked(some_int_unchecked=6))
    assert h_base != _build_dataclass_argument_disk_spec_sig(diff)


@pytest.mark.needs_torch
@pytest.mark.skipif(not has_pytorch(), reason="PyTorch not installed.")
@test_utils.test()
def test_args_hasher_torch_tensor() -> None:
    seen = set()
    arg = torch.zeros((2, 3), dtype=float)
    for it in range(2):
        hash = args_hasher.build_arguments_disk_spec_sig(False, [arg], [None])
        assert hash is not None
        if it == 0:
            assert hash not in seen
            seen.add(hash)
        else:
            assert hash in seen


@pytest.mark.needs_torch
@pytest.mark.skipif(not has_pytorch(), reason="PyTorch not installed.")
@test_utils.test()
def test_args_hasher_custom_torch_tensor() -> None:
    class CustomTensor(torch.Tensor): ...

    seen = set()
    arg = CustomTensor((2, 3))
    for it in range(2):
        hash = args_hasher.build_arguments_disk_spec_sig(False, [arg], [None])
        assert hash is not None
        if it == 0:
            assert hash not in seen
            seen.add(hash)
        else:
            assert hash in seen


@pytest.mark.parametrize("member_kind", ["field", "tensor_field", "ndarray"])
@test_utils.test()
def test_dataclass_array_member_disk_signatures(member_kind: str) -> None:
    """Check that ndarray members produce disk signatures while Fields and field-backed Tensors prevent them."""

    @dataclasses.dataclass(frozen=True)
    class State:
        a: object
        b: object

    if member_kind == "ndarray":
        a = qd.ndarray(qd.i32, shape=4)
    else:
        a = qd.field(qd.i32, shape=4)
        if member_kind == "tensor_field":
            a = qd.Tensor(a)
    state = State(a, qd.ndarray(qd.f32, shape=4))
    signature = _build_dataclass_argument_disk_spec_sig(state)
    assert isinstance(signature, str if member_kind == "ndarray" else FastcacheSkip)


@test_utils.test()
def test_args_hasher_named_tuple() -> None:
    @qd.data_oriented
    class Geom(NamedTuple):
        pos: qd.Template

    @qd.kernel(fastcache=True)
    def set_pos(geom: qd.Template, value: qd.types.NDArray):
        for I in qd.grouped(qd.ndrange(*geom.pos.shape)):
            for j in qd.static(range(3)):
                geom.pos[I][j] = value[(*I, j)]

    geom = Geom(pos=qd.field(dtype=qd.types.vector(3, qd.f32), shape=(1,)))
    set_pos(geom, np.ones((1, 3), dtype=np.float32))
    assert np.all(geom.pos.to_numpy() == np.ones((1, 3), dtype=np.float32))


@test_utils.test()
def test_args_hasher_frozen_dataclass_failure_does_not_poison_narrower_walk() -> None:
    """Check that an unsupported field prevents a disk signature only when that field is included in the requested
    walk.
    """
    args_hasher.reset_unknown_type_warn_state()

    @dataclasses.dataclass(frozen=True)
    class State:
        x: qd.types.NDArray[qd.i32, 1]  # actually holds a qd.field below (unsupported at read path)
        y: qd.types.NDArray[qd.i32, 1]  # cacheable ndarray

    state = State(x=qd.field(qd.i32, shape=(4,)), y=qd.ndarray(qd.i32, (4,)))
    arg_meta = ArgMetadata(name="state", annotation=cached_infer_dataclass_schema(state, "state"))

    # Kernel A: pruning set includes both fields; walking hits the qd.field and fails.
    paths_a = {"__qd_state__qd_x", "__qd_state__qd_y"}
    h_a = args_hasher.build_arguments_disk_spec_sig(False, [state], [arg_meta], pruning_paths=paths_a)
    assert isinstance(h_a, FastcacheSkip), f"kernel A should fail fastcache; got {h_a!r}"

    # Kernel B: narrower pruning set excludes the failing field. Same instance - must NOT inherit A's failure.
    paths_b = {"__qd_state__qd_y"}
    h_b = args_hasher.build_arguments_disk_spec_sig(False, [state], [arg_meta], pruning_paths=paths_b)
    assert not isinstance(
        h_b, FastcacheSkip
    ), f"kernel B should be fast-cacheable (its pruning set skips the unsupported field); got {h_b!r}"
    assert isinstance(h_b, str) and len(h_b) > 0

    # And unpruned walks are unaffected: no ``pruning_paths`` -> walk everything -> fail (same as A).
    h_none = args_hasher.build_arguments_disk_spec_sig(False, [state], [arg_meta])
    assert isinstance(h_none, FastcacheSkip), f"unpruned walk should fail fastcache; got {h_none!r}"


@test_utils.test()
def test_discovered_schemas_follow_argument_indices_and_member_paths() -> None:
    """Check that disk signatures use the schema for the correct argument and attribute path, even when paths match."""
    from quadrants.lang._runtime_typing.dataclass_in_data_oriented import (
        collect_dataclass_schemas_in_data_oriented_args,
    )

    @dataclasses.dataclass(frozen=True)
    class State:
        value: object

    @qd.data_oriented
    class DataOriented:
        def __init__(self, state: object) -> None:
            self.child = state

    data_oriented_args = (DataOriented(DataOriented(State(3))), DataOriented(DataOriented(State(2.5))))
    metas = [ArgMetadata(qd.Template, "first"), ArgMetadata(qd.Template, "second")]
    schemas = collect_dataclass_schemas_in_data_oriented_args(data_oriented_args, metas, [0, 1])
    assert isinstance(args_hasher.build_arguments_disk_spec_sig(False, data_oriented_args, metas), FastcacheSkip)
    expected = args_hasher.build_arguments_disk_spec_sig(
        False, data_oriented_args, metas, outer_dataclass_schemas_in_data_oriented_args=schemas
    )
    assert isinstance(expected, str)
    assert (
        args_hasher.build_arguments_disk_spec_sig(
            False, data_oriented_args, metas, outer_dataclass_schemas_in_data_oriented_args=schemas
        )
        == expected
    )

    data_oriented_args = (DataOriented(DataOriented(State(1.5))), data_oriented_args[1])
    replacement_schemas = collect_dataclass_schemas_in_data_oriented_args(data_oriented_args, metas, [0, 1])
    assert (
        args_hasher.build_arguments_disk_spec_sig(
            False, data_oriented_args, metas, outer_dataclass_schemas_in_data_oriented_args=replacement_schemas
        )
        != expected
    )


@test_utils.test()
def test_property_returning_dataclass_skips_fastcache() -> None:
    """Skip fastcache for a property returning a dataclass; kernel compilation would also reject this access."""

    @dataclasses.dataclass(frozen=True)
    class State:
        value: int

    @qd.data_oriented
    class DataOriented:
        @property
        def state(self) -> State:
            return State(3)

    assert isinstance(
        args_hasher.build_arguments_disk_spec_sig(
            False, [DataOriented()], [ArgMetadata(qd.Template, "data_oriented_obj")]
        ),
        FastcacheSkip,
    )


@pytest.mark.parametrize(
    "array_kind,has_grad",
    [(kind, has_grad) for kind in ("torch", "scalar", "vector", "matrix") for has_grad in (False, True)]
    + [("numpy", False)],
)
@pytest.mark.parametrize("annotation_needs_grad", [None, False, True])
@test_utils.test()
def test_array_gradient_signatures(array_kind: str, has_grad: bool, annotation_needs_grad: bool | None) -> None:
    """Check gradient signatures, including combinations that cannot be launched without gradient storage."""
    if array_kind == "numpy":
        py_array = np.zeros(2, dtype=np.float32)
    elif array_kind == "torch":
        if not has_pytorch():
            pytest.skip("PyTorch is unavailable")
        py_array = torch.zeros(2, requires_grad=has_grad)
    else:
        factory = {"scalar": qd.ndarray, "vector": qd.Vector.ndarray, "matrix": qd.Matrix.ndarray}[array_kind]
        dimensions = {"scalar": (), "vector": (2,), "matrix": (2, 2)}[array_kind]
        py_array = factory(*dimensions, dtype=qd.f32, shape=2, needs_grad=has_grad)
    explicit_signatures = [
        args_hasher.build_argument_disk_spec_sig(
            False, ("0",), py_array, ArgMetadata(qd.types.ndarray(needs_grad=grad), "a")
        )
        for grad in (False, True)
    ]
    assert explicit_signatures[0] != explicit_signatures[1]
    arg_meta = ArgMetadata(qd.types.ndarray(needs_grad=annotation_needs_grad), "a")
    expected_needs_grad = has_grad if annotation_needs_grad is None else annotation_needs_grad
    assert (
        args_hasher.build_argument_disk_spec_sig(False, ("0",), py_array, arg_meta)
        == explicit_signatures[expected_needs_grad]
    )
