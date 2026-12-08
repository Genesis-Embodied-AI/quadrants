from dataclasses import dataclass
from pathlib import Path

import pytest

import quadrants as qd

from tests.helpers import test_utils


@test_utils.test(arch=qd.cpu)
def test_unused_deferred_members_reuse_disk_cached_code(tmp_path: Path) -> None:
    """Check that an unused unsupported dataclass member allows disk-cached code to load after reinitialization."""
    qd.init(arch=qd.cpu, offline_cache=True, offline_cache_file_path=str(tmp_path))

    @dataclass(frozen=True)
    class State:
        output: object
        unused: object

    @qd.kernel(fastcache=True)
    def run(state: qd.RuntimeTyped) -> None:
        state.output[0] += 1

    output = qd.ndarray(qd.i32, shape=1)
    output[0] = 0
    state = State(output, set())
    run(state)
    assert output[0] == 1
    assert run._primal.src_ll_cache_observations.cache_stored

    qd.init(arch=qd.cpu, offline_cache=True, offline_cache_file_path=str(tmp_path))
    output = qd.ndarray(qd.i32, shape=1)
    output[0] = 7
    run(State(output, set()))
    assert output[0] == 8
    assert run._primal.src_ll_cache_observations.cache_loaded


@pytest.mark.parametrize(
    "num_alias_reads, expected",
    [(0, (9, 15, 11)), (1, (3, 5, 7)), (2, (6, 10, 14))],
    ids=["unused", "one_alias", "both_aliases"],
)
@test_utils.test()
def test_nested_dataclass_aliases_reuse_disk_cache(
    num_alias_reads: int, expected: tuple[int, int, int], tmp_path: Path
) -> None:
    """Check disk-cache reuse with the same dataclass alias arrangement when neither, one, or both aliases are read."""
    qd.init(arch=qd.lang.impl.current_cfg().arch, offline_cache=True, offline_cache_file_path=str(tmp_path))

    @dataclass
    class State:
        value: int

    @qd.data_oriented
    class DataOriented:
        def __init__(self) -> None:
            """Store two references to one dataclass beside an independent dataclass."""
            self.first = State(3)
            self.second = self.first
            self.used = State(9)

    @qd.kernel(fastcache=True)
    def read(data_oriented_obj: qd.Template, alias_reads: qd.Template) -> qd.i32:
        if qd.static(alias_reads == 0):
            return data_oriented_obj.used.value

        elif qd.static(alias_reads == 1):
            return data_oriented_obj.first.value

        else:
            return data_oriented_obj.first.value + data_oriented_obj.second.value

    data_oriented_obj = DataOriented()
    assert read(data_oriented_obj, num_alias_reads) == expected[0]
    new_data_oriented_obj = DataOriented()
    new_data_oriented_obj.used.value = 15
    new_data_oriented_obj.first.value = 5
    assert read(new_data_oriented_obj, num_alias_reads) == expected[1]
    assert read._primal.src_ll_cache_observations.cache_loaded
    data_oriented_obj.used.value = 11
    data_oriented_obj.first.value = 7
    assert read(data_oriented_obj, num_alias_reads) == expected[2]


@test_utils.test(offline_cache=True)
def test_nested_dataclass_alias_uses_distinct_disk_cache_entry() -> None:
    """Check that a call with shared dataclass instances does not load disk-cached code compiled for distinct
    instances.
    """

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
    """Check that different Final values produce the correct results across qd.init cycles sharing a disk-cache
    directory.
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
def test_final_string_values_produce_distinct_disk_cache_keys():
    """Check that Final strings produce disk signatures that match for equal strings and differ for unequal strings."""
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
