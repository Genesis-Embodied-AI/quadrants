from dataclasses import dataclass
from pathlib import Path

import pytest
from pydantic import BaseModel

import quadrants as qd

from tests.helpers import test_utils
from tests.helpers.fastcache import run_in_fresh_process


@pytest.mark.parametrize("select_second", [False, True])
@pytest.mark.parametrize(
    "access, dataclass_child",
    [("direct", False), ("direct", True), ("helper", False), ("helper", True), ("local", False)],
)
@test_utils.test(arch=qd.cpu)
def test_freeze_only_used_container_references(dataclass_child: bool, select_second: bool, access: str) -> None:
    """Check that replacing an unused alias cannot change the array or dataclass read by a kernel."""

    @dataclass(frozen=True)
    class State:
        value: int

    @qd.data_oriented
    class ArrayState:
        def __init__(self, value: int) -> None:
            self.array = qd.ndarray(qd.i32, shape=1)
            self.array[0] = value

    def create_child(value: int) -> object:
        return State(value) if dataclass_child else ArrayState(value)

    @qd.data_oriented
    class Parent:
        def __init__(self) -> None:
            self.first = create_child(3)
            self.second = self.first

    @qd.func
    def read_child(child):
        if qd.static(dataclass_child):
            return child.value
        return child.array[0]

    @qd.kernel
    def read(parent: qd.Template) -> qd.i32:
        if qd.static(select_second):
            if qd.static(access == "helper"):
                return read_child(parent.second)
            elif qd.static(access == "local"):
                local = parent.second
                if qd.static(dataclass_child):
                    return local.value
                return local.array[0]
            elif qd.static(dataclass_child):
                return parent.second.value
            return parent.second.array[0]
        else:
            if qd.static(access == "helper"):
                return read_child(parent.first)
            elif qd.static(access == "local"):
                local = parent.first
                if qd.static(dataclass_child):
                    return local.value
                return local.array[0]
            elif qd.static(dataclass_child):
                return parent.first.value
            return parent.first.array[0]

    @qd.kernel
    def read_both(parent: qd.Template) -> qd.i32:
        return read_child(parent.first) + read_child(parent.second)

    parent = Parent()
    used = "second" if select_second else "first"
    unused = "first" if select_second else "second"
    assert read(parent) == 3
    setattr(parent, unused, create_child(9))
    assert read(parent) == 3
    with pytest.raises(qd.QuadrantsFrozenAttributeError, match=used):
        setattr(parent, used, create_child(5))
    assert read_both(parent) == 12


class UsedAliasArgs(BaseModel):
    cache_dir: str
    expect_hit: bool
    dataclass_child: bool


def used_alias_fastcache_child(args: UsedAliasArgs) -> None:
    qd.init(arch=qd.cpu, offline_cache=True, offline_cache_file_path=args.cache_dir)

    @dataclass(frozen=True)
    class DataclassChild:
        array: object

    @qd.data_oriented
    class ArrayChild:
        def __init__(self, array: qd.Ndarray) -> None:
            self.array = array

    def create_child(value: int) -> object:
        array = qd.ndarray(qd.i32, shape=1)
        array[0] = value
        return DataclassChild(array) if args.dataclass_child else ArrayChild(array)

    @qd.data_oriented
    class Parent:
        def __init__(self) -> None:
            self.first = create_child(3)
            self.second = self.first

    @qd.kernel(fastcache=True)
    def read(parent: qd.Template) -> qd.i32:
        return parent.second.array[0]

    parent = Parent()
    assert read(parent) == 3
    assert read._primal.src_keyed_cache_observations.cache_loaded == args.expect_hit
    parent.first = create_child(9)
    assert read(parent) == 3
    with pytest.raises(qd.QuadrantsFrozenAttributeError, match="second"):
        parent.second = create_child(5)


@pytest.mark.parametrize("dataclass_child", [False, True])
def test_used_alias_fastcache(tmp_path: Path, dataclass_child: bool) -> None:
    """Check that a fresh-process disk-cache hit reads the used alias and permits replacing the unused alias."""
    for expect_hit in (False, True):
        run_in_fresh_process(
            used_alias_fastcache_child,
            UsedAliasArgs(cache_dir=str(tmp_path), expect_hit=expect_hit, dataclass_child=dataclass_child),
        )
