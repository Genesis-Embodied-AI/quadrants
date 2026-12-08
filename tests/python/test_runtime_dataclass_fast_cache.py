import typing
from dataclasses import dataclass
from pathlib import Path

import pytest

import quadrants as qd
from quadrants.lang._runtime_typing import specialization_signatures

from tests.helpers import test_utils


@test_utils.test()
def test_frozen_tensor_reuses_metadata_in_both_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reuse inferred metadata in two kernels while reading updated array contents from the same frozen dataclass."""

    @dataclass(frozen=True)
    class State:
        tensor: object

    @qd.kernel
    def read(state: State) -> qd.i32:
        return state.tensor[0]

    @qd.kernel
    def twice(state: State) -> qd.i32:
        return state.tensor[0] * 2

    first = qd.ndarray(qd.i32, shape=1)
    first[0] = 3
    wrapped = qd.Tensor(first)
    state = State(wrapped)
    assert read(state) == 3
    assert twice(state) == 6

    def reject_inference(*args: object, **kwargs: object) -> typing.NoReturn:
        raise AssertionError("unchanged arguments should reuse inferred metadata")

    monkeypatch.setattr(specialization_signatures, "infer_kernel_dataclass_arg_types", reject_inference)
    first[0] = 9
    assert read(state) == 9
    assert twice(state) == 18


@test_utils.test(arch=qd.cpu, require=qd.extension.data64)
def test_cached_inference_uses_reinitialized_numeric_defaults() -> None:
    """Infer the same frozen dataclass with the new floating-point precision after reinitializing Quadrants."""

    @dataclass(frozen=True)
    class State:
        value: object

    @qd.kernel
    def read(state: State) -> qd.f64:
        return state.value

    state = State(1.0 + 2**-30)
    assert read(state) == 1.0
    qd.init(arch=qd.cpu, default_fp=qd.f64)
    assert read(state) == state.value
    assert len(read._primal._materialized_kernels) == 1


@test_utils.test(arch=qd.cpu)
def test_alternating_frozen_dataclasses_reuse_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    """Alternating argument instances reuse their metadata and preserve their different inferred scalar types."""

    @dataclass(frozen=True)
    class State:
        value: object

    @qd.kernel
    def read(state: qd.RuntimeTyped) -> qd.f32:
        return state.value

    integer_state = State(3)
    float_state = State(7.5)
    assert read(integer_state) == 3.0
    integer_launch = read._primal._mapper.mapper_current_launch
    assert read(float_state) == 7.5
    float_launch = read._primal._mapper.mapper_current_launch

    def reject_inference(*args: object, **kwargs: object) -> typing.NoReturn:
        raise AssertionError("cached argument combinations should reuse their metadata")

    monkeypatch.setattr(specialization_signatures, "infer_kernel_dataclass_arg_types", reject_inference)
    assert read(integer_state) == 3.0
    assert read._primal._mapper.mapper_current_launch is integer_launch
    assert read(float_state) == 7.5
    assert read._primal._mapper.mapper_current_launch is float_launch


@test_utils.test(arch=qd.cpu)
def test_template_rejects_dataclass_after_data_oriented_launch() -> None:
    """Reject dataclasses repeatedly while preserving cached launches for a data-oriented argument."""

    @dataclass(frozen=True)
    class State:
        value: int

    @qd.data_oriented
    class Container:
        def __init__(self, value: int) -> None:
            self.value = value

    @qd.kernel
    def read(state: qd.Template) -> qd.i32:
        return state.value

    dataclass_instance = State(7)
    data_oriented_obj = Container(3)
    for py_obj, expected in (
        (data_oriented_obj, 3),
        (data_oriented_obj, 3),
        (dataclass_instance, 7),
        (dataclass_instance, 7),
        (data_oriented_obj, 3),
        (dataclass_instance, 7),
    ):
        if isinstance(py_obj, State):
            with pytest.raises(qd.QuadrantsRuntimeTypeError, match="qd.Template-annotated parameter is unsupported"):
                read(py_obj)
        else:
            assert read(py_obj) == expected


@test_utils.test(arch=qd.cpu)
def test_unused_deferred_members_reuse_mapper_metadata(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Reuse mapper metadata and fastcache with unused deferred errors while still rejecting used invalid members."""
    qd.init(arch=qd.cpu, offline_cache=True, offline_cache_file_path=str(tmp_path))

    @dataclass(frozen=True)
    class State:
        output: object
        unused: object

    @qd.kernel(fastcache=True)
    def run(state: qd.RuntimeTyped) -> None:
        state.output[0] += 1

    @qd.kernel
    def invalid(state: qd.RuntimeTyped) -> None:
        print(state.unused)

    output = qd.ndarray(qd.i32, shape=1)
    output[0] = 0
    state = State(output, set())
    run(state)
    mapper = run._primal._mapper
    assert mapper._mapping_cache
    assert run._primal._current_launch.has_deferred_errors
    assert run._primal.src_ll_cache_observations.cache_stored

    def reject_inference(*args: object, **kwargs: object) -> typing.NoReturn:
        raise AssertionError("mapper cache should skip inference")

    with monkeypatch.context() as patched:
        patched.setattr(specialization_signatures, "infer_kernel_dataclass_arg_types", reject_inference)
        state.unused.add(4)
        run(state)
        assert output[0] == 2
        assert run._primal._current_launch.has_deferred_errors
        assert not run._primal.src_ll_cache_observations.cache_loaded

    for _ in range(2):
        with pytest.raises(Exception, match="unused"):
            invalid(state)
    assert invalid._primal._mapper._mapping_cache

    qd.init(arch=qd.cpu, offline_cache=True, offline_cache_file_path=str(tmp_path))
    output = qd.ndarray(qd.i32, shape=1)
    output[0] = 7
    run(State(output, set()))
    assert output[0] == 8
    assert run._primal.src_ll_cache_observations.cache_loaded


@pytest.mark.parametrize("frozen", [False, True])
@test_utils.test(arch=qd.cpu)
def test_dataclass_in_data_oriented_mapper_cache(frozen: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reuse nested schemas when frozen; re-infer mutable dataclass members on later launches."""

    @dataclass(frozen=frozen)
    class State:
        value: object
        unused: object

    @qd.data_oriented
    class Container:
        def __init__(self, state: State) -> None:
            self.state = state

    @qd.kernel
    def read(container: qd.Template) -> qd.f32:
        return container.state.value

    state = State(3, set())
    container = Container(state)
    assert read(container) == 3
    schemas = read._primal._current_launch.outer_dataclass_schemas_in_data_oriented_args
    assert schemas

    if frozen:

        def reject_collection(*args: object, **kwargs: object) -> typing.NoReturn:
            raise AssertionError("cached arguments should reuse nested schemas")

        monkeypatch.setattr(
            specialization_signatures, "collect_dataclass_schemas_in_data_oriented_args", reject_collection
        )
        assert read(container) == 3
        assert read._primal._current_launch.outer_dataclass_schemas_in_data_oriented_args is schemas
    else:
        state.value = 4.5
        assert read(container) == 4.5
        assert not read._primal._mapper._mapping_cache
    assert read._primal._current_launch.has_deferred_errors


@test_utils.test(offline_cache=True)
def test_unused_nested_dataclass_alias_is_harmless() -> None:
    """Unaccessed aliased scalar members must not prevent compilation."""

    @dataclass
    class State:
        value: int

    @qd.data_oriented
    class DataOriented:
        def __init__(self) -> None:
            """Store an unused alias beside an independent dataclass."""
            self.first = State(3)
            self.second = self.first
            self.used = State(9)

    @qd.kernel(fastcache=True)
    def read(data_oriented_obj: qd.Template) -> qd.i32:
        """Read only the independent dataclass."""
        return data_oriented_obj.used.value

    data_oriented_obj = DataOriented()
    assert read(data_oriented_obj) == 9
    new_data_oriented_obj = DataOriented()
    new_data_oriented_obj.used.value = 15
    assert read(new_data_oriented_obj) == 15
    assert read._primal.src_ll_cache_observations.cache_loaded
    data_oriented_obj.used.value = 11
    assert read(data_oriented_obj) == 11


@test_utils.test(offline_cache=True)
def test_nested_dataclass_alias_uses_distinct_disk_cache_entry() -> None:
    """A cache entry compiled with distinct objects must not omit an aliased scalar argument."""

    @dataclass
    class State:
        value: int

    @qd.data_oriented
    class DataOriented:
        def __init__(self, aliased: bool) -> None:
            """Choose distinct or shared dataclasses without changing their inferred types."""
            self.first = State(3)
            self.second = self.first if aliased else State(7)

    @qd.kernel(fastcache=True)
    def read(data_oriented_obj: qd.Template, output: qd.types.ndarray()) -> None:
        """Read the path that an identity-only lookup can confuse with first."""
        output[0] = data_oriented_obj.second.value

    output = qd.ndarray(qd.i32, shape=1)
    original = DataOriented(False)
    read(original, output)
    assert output[0] == 7
    aliased = DataOriented(True)
    read(aliased, output)
    assert output[0] == 3
    assert not read._primal.src_ll_cache_observations.cache_loaded


@test_utils.test()
def test_final_field_value_is_part_of_offline_fastcache_key(tmp_path: Path):
    """Include Final values in disk-cache keys so changing a constant cannot load code compiled for its old value.

    Two qd.init cycles share a cache directory to test persisted cache reuse.
    """
    from typing import Final

    @dataclass(frozen=True)
    class Cfg:
        offset: Final[int]

    arch_name = qd.lang.impl.current_cfg().arch.name
    for offset_value in (7, 100):
        qd.init(arch=getattr(qd, arch_name), offline_cache_file_path=str(tmp_path), offline_cache=True)

        @qd.kernel(fastcache=True)
        def bump(config: Cfg, x: qd.types.NDArray[qd.i32, 1]):
            v = qd.static(config.offset)
            for i in x:
                x[i] = v

        x = qd.ndarray(qd.i32, shape=(3,))
        bump(Cfg(offset=offset_value), x)
        assert x[0] == offset_value, (
            f"expected {offset_value}, got {x[0]} - a kernel with a different Final value was reused from the "
            f"offline fastcache"
        )


@test_utils.test()
def test_final_str_field_does_not_disable_offline_fastcache():
    """A `Final[str]` field must not disable the *offline* fastcache. `build_argument_disk_spec_sig` has no case for
    a bare `str` (it fails and logs an UNKNOWN_TYPE warning), so routing the Final field's value through it would make
    `build_dataclass_disk_spec_sig` fail and force a recompile in every process for an explicitly supported field
    type. Final fields are serialized directly via `get_final_value_spec_sig`, which yields a non-None,
    value-distinguishing repr; the neighbouring non-Final field confirms the ordinary type-only path still works
    alongside it."""
    from typing import Final

    from quadrants.lang._fast_caching.args_hasher import build_dataclass_disk_spec_sig
    from quadrants.lang._runtime_typing.dataclass_schemas import (
        cached_infer_dataclass_schema,
    )

    @dataclass(frozen=True)
    class Cfg:
        name: Final[str]
        scale: int

    r_a, r_a2, r_b = [
        build_dataclass_disk_spec_sig(False, (), config, cached_infer_dataclass_schema(config, "config"))
        for config in (Cfg(name="a", scale=1), Cfg(name="a", scale=1), Cfg(name="b", scale=1))
    ]
    assert isinstance(r_a, str), "a Final[str] field must not disable the offline fastcache"
    assert r_a == r_a2, "equal Final[str] values must produce equal offline keys"
    assert r_a != r_b, "distinct Final[str] values must produce distinct offline keys"
