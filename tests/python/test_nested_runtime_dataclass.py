from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest

import quadrants as qd
from quadrants.lang._fast_caching import args_hasher
from quadrants.lang._runtime_typing.dataclass_in_data_oriented import (
    collect_dataclass_schemas_in_data_oriented_args,
)
from quadrants.lang.kernel_arguments import ArgMetadata

from tests.helpers import test_utils


@test_utils.test()
def test_nested_dataclass_hash_ignores_declared_child_type() -> None:
    """An unused annotation must not invent a nested Final constraint in the disk-cache key."""

    @dataclass(frozen=True)
    class Declared:
        value: Final = 3

    @dataclass
    class State:
        value: Declared

    @qd.data_oriented
    class DataOriented:
        def __init__(self) -> None:
            self.state = State(7)

    data_oriented_args = (DataOriented(),)
    metas = [ArgMetadata(qd.Template, "data_oriented_obj")]
    launch_arg_schemas = collect_dataclass_schemas_in_data_oriented_args(data_oriented_args, metas, [0])
    result = args_hasher.build_arguments_disk_spec_sig(
        False, data_oriented_args, metas, launch_arg_schemas=launch_arg_schemas
    )
    assert isinstance(result, str)


@pytest.mark.parametrize("template_primitives", [True, False])
@test_utils.test()
def test_nested_dataclass_scalar_changes_are_runtime(template_primitives: bool) -> None:
    """Dataclass scalar values remain runtime inputs regardless of their containing object's policy."""

    @dataclass
    class State:
        value: str

    @qd.data_oriented(template_primitives=template_primitives)
    class DataOriented:
        def __init__(self) -> None:
            self.state = State(3)

    @qd.kernel
    def read(data_oriented_obj: qd.Template) -> qd.f32:
        return data_oriented_obj.state.value

    data_oriented_obj = DataOriented()
    assert read(data_oriented_obj) == 3
    compiled = len(read._primal._materialized_kernels)
    data_oriented_obj.state.value = 8
    assert read(data_oriented_obj) == 8
    assert len(read._primal._materialized_kernels) == compiled
    data_oriented_obj.state.value = 2.5
    assert read(data_oriented_obj) == 2.5
    assert len(read._primal._materialized_kernels) == compiled + 1


@test_utils.test()
def test_nested_dataclass_unused_invalid_final() -> None:
    """Unused invalid Final members are deferred even beneath a data-oriented object."""

    @dataclass
    class State:
        value: str
        unused: Final

    @qd.data_oriented
    class DataOriented:
        def __init__(self) -> None:
            self.state = State(4, {1, 2})

    @qd.kernel
    def read(data_oriented_obj: qd.Template) -> qd.i32:
        return data_oriented_obj.state.value

    assert read(DataOriented()) == 4


@test_utils.test()
def test_nested_dataclass_final_replacement_changes_specialization() -> None:
    """Replacing a frozen dataclass updates baked Final values inside its data-oriented object."""

    @dataclass(frozen=True)
    class State:
        bias: Final[str]
        value: str

    @qd.data_oriented
    class DataOriented:
        def __init__(self) -> None:
            self.state = State(2, 3)

    @qd.kernel
    def read(data_oriented_obj: qd.Template) -> qd.i32:
        return qd.static(data_oriented_obj.state.bias) + data_oriented_obj.state.value

    data_oriented_obj = DataOriented()
    assert read(data_oriented_obj) == 5
    data_oriented_obj.state = State(7, 4)
    assert read(data_oriented_obj) == 11


@test_utils.test()
def test_nested_dataclass_used_invalid_member_reports_path() -> None:
    """Used unsupported members fail with their kernel argument path."""

    @dataclass(frozen=True)
    class State:
        value: int

    @qd.data_oriented
    class DataOriented:
        def __init__(self) -> None:
            self.state = State({1, 2})

    @qd.kernel
    def read(data_oriented_obj: qd.Template) -> qd.i32:
        return len(data_oriented_obj.state.value)

    with pytest.raises(Exception, match=r"data_oriented_obj\.state\.value"):
        read(DataOriented())


@test_utils.test()
def test_nested_dataclass_offline_cache(tmp_path: Path) -> None:
    """Disk-cache reuse must bind current nested scalar values and retain Final specialization."""

    @dataclass(frozen=True)
    class State:
        bias: Final[str]
        value: str

    @qd.data_oriented
    class DataOriented:
        def __init__(self, bias: int, value: float) -> None:
            self.state = State(bias, value)

    arch = qd.lang.impl.current_cfg().arch
    for bias, value in ((2, 1.5), (2, 4.5), (7, 4.5), (2, 8.5), (2, 3), (2, 2.5)):
        qd.init(arch=arch, offline_cache=True, offline_cache_file_path=str(tmp_path))

        @qd.kernel(fastcache=True)
        def run(data_oriented_obj: qd.Template, output: qd.types.ndarray()):
            output[0] = qd.static(data_oriented_obj.state.bias) + data_oriented_obj.state.value

        output = qd.ndarray(qd.f32, shape=1)
        run(DataOriented(bias, value), output)
        assert output[0] == bias + value
        if value in (4.5, 8.5) and bias == 2:
            assert run._primal.src_ll_cache_observations.cache_loaded


@test_utils.test()
def test_nested_dataclass_final_keeps_mutable_ancestor_constraint() -> None:
    """A frozen child's Final field remains invalid beneath a mutable dataclass."""

    @dataclass(frozen=True)
    class Child:
        value: Final = 3

    @dataclass
    class Parent:
        child: int

    @qd.data_oriented
    class DataOriented:
        def __init__(self) -> None:
            self.state = Parent(Child())

    @qd.kernel
    def read(data_oriented_obj: qd.Template) -> qd.i32:
        return data_oriented_obj.state.child.value

    with pytest.raises(Exception, match=r"data_oriented_obj\.state\.child\.value"):
        read(DataOriented())


@test_utils.test()
def test_nested_dataclass_forwarded_to_func() -> None:
    """An inlined function receives live members from a nested dataclass."""

    @dataclass
    class State:
        value: str

    @qd.data_oriented
    class DataOriented:
        def __init__(self) -> None:
            self.state = State(3)

    @qd.func
    def get_value(state: qd.RuntimeTyped):
        return state.value

    @qd.kernel
    def read(data_oriented_obj: qd.Template) -> qd.f32:
        return get_value(data_oriented_obj.state)

    data_oriented_obj = DataOriented()
    assert read(data_oriented_obj) == 3
    data_oriented_obj.state.value = 7
    assert read(data_oriented_obj) == 7
    data_oriented_obj.state.value = 2.5
    assert read(data_oriented_obj) == 2.5


@test_utils.test()
def test_nested_dataclass_tensor_replacement() -> None:
    """Replacing a nested tensor with a different dtype changes the specialization."""

    @dataclass
    class State:
        value: str

    @qd.data_oriented
    class DataOriented:
        def __init__(self) -> None:
            self.state = State(qd.tensor(qd.i32, shape=1, backend=qd.Backend.NDARRAY))

    @qd.kernel
    def read(data_oriented_obj: qd.Template) -> qd.f32:
        return data_oriented_obj.state.value[0]

    data_oriented_obj = DataOriented()
    data_oriented_obj.state.value[0] = 3
    assert read(data_oriented_obj) == 3
    data_oriented_obj.state.value = qd.tensor(qd.f32, shape=1, backend=qd.Backend.NDARRAY)
    data_oriented_obj.state.value[0] = 2.5
    assert read(data_oriented_obj) == 2.5


@test_utils.test()
def test_nested_dataclass_rejects_data_oriented_child() -> None:
    """Using a data-oriented child of a dataclass raises a member-specific error."""

    @qd.data_oriented
    class Options:
        def __init__(self) -> None:
            self.count = 3

    @dataclass
    class State:
        options: int

    @qd.data_oriented
    class DataOriented:
        def __init__(self) -> None:
            self.state = State(Options())

    @qd.kernel
    def read(data_oriented_obj: qd.Template) -> qd.i32:
        return qd.static(data_oriented_obj.state.options.count)

    with pytest.raises(
        Exception, match=r"data_oriented_obj\.state\.options.*Data-oriented objects inside Python dataclass"
    ):
        read(DataOriented())


@pytest.mark.parametrize("dataclass_root", [True, False])
@test_utils.test()
def test_alternating_dataclass_and_data_oriented_nesting(dataclass_root: bool) -> None:
    """Reject the first data-oriented member inside an alternating dataclass chain."""

    @dataclass
    class Leaf:
        value: str

    @qd.data_oriented
    class Middle:
        def __init__(self) -> None:
            self.leaf = Leaf(3)

    @dataclass
    class State:
        middle: str

    @qd.data_oriented
    class DataOriented:
        def __init__(self) -> None:
            self.state = State(Middle())

    @qd.kernel
    def read_data_oriented(data_oriented_obj: qd.Template) -> qd.f32:
        return data_oriented_obj.state.middle.leaf.value

    @qd.kernel
    def read_state(state: qd.RuntimeTyped) -> qd.f32:
        return state.middle.leaf.value

    data_oriented_obj = DataOriented()
    read, argument = (
        (read_state, data_oriented_obj.state) if dataclass_root else (read_data_oriented, data_oriented_obj)
    )
    with pytest.raises(Exception, match=r"state\.middle.*Data-oriented objects inside Python dataclass"):
        read(argument)


@pytest.mark.parametrize("alias_stored_member", [False, True])
@test_utils.test()
def test_nested_dataclass_property_is_rejected(alias_stored_member: bool) -> None:
    """A property is unsupported even when it aliases a discovered stored dataclass."""

    @dataclass
    class State:
        value: int = 3

    @qd.data_oriented
    class DataOriented:
        def __init__(self) -> None:
            self.stored = State()

        @property
        def state(self) -> State:
            return self.stored if alias_stored_member else State()

    @qd.kernel
    def read(data_oriented_obj: qd.Template) -> qd.i32:
        return data_oriented_obj.state.value

    with pytest.raises(Exception, match=r"DataOriented\.state.*not discovered"):
        read(DataOriented())


@pytest.mark.parametrize("template_primitives", [True, False])
@test_utils.test()
def test_dataclass_added_after_discovery_is_rejected(template_primitives: bool) -> None:
    """Compiling a new kernel must not silently bake a dataclass absent from cached discovery paths."""

    @dataclass
    class State:
        value: int = 3

    @qd.data_oriented(template_primitives=template_primitives)
    class DataOriented:
        def __init__(self) -> None:
            self.value = 1

    @qd.kernel
    def initial(data_oriented_obj: qd.Template) -> qd.i32:
        return data_oriented_obj.value

    @qd.kernel
    def read(data_oriented_obj: qd.Template) -> qd.i32:
        return data_oriented_obj.added.value

    data_oriented_obj = DataOriented()
    assert initial(data_oriented_obj) == 1
    data_oriented_obj.added = State()
    with pytest.raises(Exception, match=r"DataOriented\.added.*not discovered"):
        read(data_oriented_obj)


@test_utils.test()
def test_unused_dataclass_property_is_not_evaluated() -> None:
    """Property detection must not execute unused getters during discovery."""

    @qd.data_oriented
    class DataOriented:
        def __init__(self) -> None:
            self.value = 3

        @property
        def state(self) -> object:
            raise AssertionError("Unused getter executed")

    @qd.kernel
    def read(data_oriented_obj: qd.Template) -> qd.i32:
        return data_oriented_obj.value

    assert read(DataOriented()) == 3


@test_utils.test()
def test_dataclass_discovery_guard_allows_nested_dataclass_fields() -> None:
    """Nested dataclasses expose their declared fields through a data-oriented object."""

    @dataclass
    class Leaf:
        value: int

    @dataclass
    class Middle:
        child: Leaf

    @qd.data_oriented
    class DataOriented:
        def __init__(self) -> None:
            self.middle = Middle(Leaf(3))

    @qd.kernel
    def read(data_oriented_obj: qd.Template) -> qd.i32:
        return data_oriented_obj.middle.child.value

    data_oriented_obj = DataOriented()
    assert read(data_oriented_obj) == 3
    data_oriented_obj.middle.child.value = 7
    assert read(data_oriented_obj) == 7


@pytest.mark.parametrize("frozen", [False, True])
@pytest.mark.parametrize("via_func", [False, True])
@test_utils.test()
def test_dataclass_data_oriented_member_rejected_before_fastcache(frozen: bool, via_func: bool) -> None:
    """Reject a data-oriented object inside a dataclass before loading an artifact missing nested Final dependencies."""

    @dataclass(frozen=True)
    class Config:
        enabled: Final[bool]

    @qd.data_oriented
    class DataOriented:
        def __init__(self, enabled: bool) -> None:
            self.config = Config(enabled)

    @dataclass(frozen=frozen)
    class Envelope:
        data_oriented_obj: object
        count: int = 3

    @qd.func
    def get_value(arg: qd.RuntimeTyped) -> qd.i32:
        return 100 if qd.static(arg.data_oriented_obj.config.enabled) else 200

    @qd.kernel(fastcache=True)
    def read(arg: qd.RuntimeTyped, use_func: qd.Template) -> qd.i32:
        if qd.static(use_func):
            return get_value(arg)
        else:
            return 100 if qd.static(arg.data_oriented_obj.config.enabled) else 200

    @qd.kernel(fastcache=True)
    def unused(arg: qd.RuntimeTyped) -> qd.i32:
        return arg.count

    for enabled in (True, False):
        arg = Envelope(DataOriented(enabled))
        assert unused(arg) == 3
        with pytest.raises(Exception, match="Data-oriented objects inside Python dataclass"):
            read(arg, via_func)
        assert read._primal._current_launch.fast_checksum is None


@pytest.mark.parametrize("container_kind", ["dataclass", "data_oriented"])
@pytest.mark.parametrize("already_bound", [False, True])
@test_utils.test(arch=qd.cpu)
def test_python_call_returning_container_is_rejected(container_kind: str, already_bound: bool) -> None:
    """Reject container results even when no runtime binding exists for the returned object."""

    @dataclass
    class State:
        value: int

    @qd.data_oriented
    class DataOriented:
        def __init__(self) -> None:
            self.state = State(3)

    result = State(3) if container_kind == "dataclass" else DataOriented()

    def get_container() -> object:
        """Return the container independently of the kernel argument."""
        return result

    annotation = qd.i32 if container_kind == "dataclass" else qd.Template

    @qd.kernel
    def read(arg: annotation) -> qd.i32:
        get_container()
        return 0

    error_type = qd.QuadrantsRuntimeTypeError
    message = "Calls returning Python dataclass or data-oriented"
    if container_kind == "dataclass" and not already_bound:
        error_type = qd.QuadrantsSyntaxError
        message = "Captured Python dataclasses are unsupported"
    with pytest.raises(error_type, match=message):
        read(result if already_bound else 0)
