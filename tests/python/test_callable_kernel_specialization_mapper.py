from dataclasses import dataclass

import pytest

import quadrants as qd
from quadrants.lang._kernel_specialization_mapper import KernelSpecializationMapper
from quadrants.lang.kernel_arguments import ArgMetadata

from tests.helpers import test_utils


@test_utils.test()
def test_callable_kernel_specialization_mapper():
    x = qd.field(qd.i32)
    y = qd.field(qd.f32)

    qd.root.place(x, y)

    mapper = KernelSpecializationMapper(
        (
            ArgMetadata(qd.Template, qd.Template),
            ArgMetadata(qd.Template, qd.Template),
            ArgMetadata(qd.Template, qd.Template),
        ),
        declared_template_slot_locations=(0, 1, 2),
    )
    assert mapper.build_kernel_mem_spec_sig(False, (0, 0, 0))[0] == 0
    assert mapper.build_kernel_mem_spec_sig(False, (0, 1, 0))[0] == 1
    assert mapper.build_kernel_mem_spec_sig(False, (0, 0, 0))[0] == 0
    assert mapper.build_kernel_mem_spec_sig(False, (0, 0, 1))[0] == 2
    assert mapper.build_kernel_mem_spec_sig(False, (0, 1, 0))[0] == 1

    mapper = KernelSpecializationMapper(
        (
            ArgMetadata(qd.i32, qd.i32),
            ArgMetadata(qd.i32, qd.i32),
            ArgMetadata(qd.i32, qd.i32),
        ),
        (),
    )
    assert mapper.build_kernel_mem_spec_sig(False, (0, 0, 0))[0] == 0
    assert mapper.build_kernel_mem_spec_sig(False, (0, 1, 0))[0] == 0
    assert mapper.build_kernel_mem_spec_sig(False, (0, 0, 0))[0] == 0
    assert mapper.build_kernel_mem_spec_sig(False, (0, 0, 1))[0] == 0
    assert mapper.build_kernel_mem_spec_sig(False, (0, 1, 0))[0] == 0

    mapper = KernelSpecializationMapper(
        (
            ArgMetadata(qd.i32, qd.i32),
            ArgMetadata(qd.Template, qd.Template),
            ArgMetadata(qd.i32, qd.i32),
        ),
        (1,),
    )
    assert mapper.build_kernel_mem_spec_sig(False, (0, x, 0))[0] == 0
    assert mapper.build_kernel_mem_spec_sig(False, (0, y, 0))[0] == 1
    assert mapper.build_kernel_mem_spec_sig(False, (0, x, 1))[0] == 0


@test_utils.test()
def test_callable_kernel_specialization_mapper_numpy():
    x = qd.field(qd.i32)
    y = qd.field(qd.f32)

    qd.root.place(x, y)

    annotations = (
        ArgMetadata(qd.Template, qd.Template),
        ArgMetadata(qd.Template, qd.Template),
        ArgMetadata(qd.types.ndarray(), qd.types.ndarray()),
    )

    import numpy as np

    mapper = KernelSpecializationMapper(annotations, (0, 1, 2))
    assert mapper.build_kernel_mem_spec_sig(False, (0, 0, np.ones(shape=(1, 2, 3), dtype=np.float32)))[0] == 0
    assert mapper.build_kernel_mem_spec_sig(False, (0, 0, np.ones(shape=(1, 2, 4), dtype=np.float32)))[0] == 0
    assert mapper.build_kernel_mem_spec_sig(False, (0, 0, np.ones(shape=(1, 2, 1), dtype=np.int32)))[0] == 1

    # Retaining the weak references in the entry must still evict it when the array dies.
    array = np.ones(shape=(1, 2, 3), dtype=np.float32)
    args_hash = (id(0), id(0), id(array))
    result = mapper.build_kernel_mem_spec_sig(False, (0, 0, array))
    assert mapper.build_kernel_mem_spec_sig(False, (0, 0, array)) == result
    assert args_hash in mapper._mapping_cache
    del array
    assert args_hash not in mapper._mapping_cache


@test_utils.test(arch=qd.cpu)
def test_template_rejects_dataclass_after_data_oriented_launch() -> None:
    """Check that a qd.Template parameter keeps rejecting dataclasses after successful cached calls with data-oriented
    arguments.
    """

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
