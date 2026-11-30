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
        template_slot_locations=(0, 1, 2),
    )
    assert mapper.lookup(False, (0, 0, 0))[0] == 0
    assert mapper.lookup(False, (0, 1, 0))[0] == 1
    assert mapper.lookup(False, (0, 0, 0))[0] == 0
    assert mapper.lookup(False, (0, 0, 1))[0] == 2
    assert mapper.lookup(False, (0, 1, 0))[0] == 1

    mapper = KernelSpecializationMapper(
        (
            ArgMetadata(qd.i32, qd.i32),
            ArgMetadata(qd.i32, qd.i32),
            ArgMetadata(qd.i32, qd.i32),
        ),
        (),
    )
    assert mapper.lookup(False, (0, 0, 0))[0] == 0
    assert mapper.lookup(False, (0, 1, 0))[0] == 0
    assert mapper.lookup(False, (0, 0, 0))[0] == 0
    assert mapper.lookup(False, (0, 0, 1))[0] == 0
    assert mapper.lookup(False, (0, 1, 0))[0] == 0

    mapper = KernelSpecializationMapper(
        (
            ArgMetadata(qd.i32, qd.i32),
            ArgMetadata(qd.Template, qd.Template),
            ArgMetadata(qd.i32, qd.i32),
        ),
        (1,),
    )
    assert mapper.lookup(False, (0, x, 0))[0] == 0
    assert mapper.lookup(False, (0, y, 0))[0] == 1
    assert mapper.lookup(False, (0, x, 1))[0] == 0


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
    assert mapper.lookup(False, (0, 0, np.ones(shape=(1, 2, 3), dtype=np.float32)))[0] == 0
    assert mapper.lookup(False, (0, 0, np.ones(shape=(1, 2, 4), dtype=np.float32)))[0] == 0
    assert mapper.lookup(False, (0, 0, np.ones(shape=(1, 2, 1), dtype=np.int32)))[0] == 1


@test_utils.test(arch=qd.cpu)
def test_call_metadata_does_not_replace_mapper_declarations() -> None:
    """Check that a template override bypasses a cached scalar signature without changing later calls."""
    mapper = KernelSpecializationMapper([ArgMetadata(qd.i32, "value")], [])
    scalar_id, _ = mapper.lookup(False, (3,))

    call_context = mapper.create_call_context()
    call_context.arg_metas = [ArgMetadata(qd.Template, "value")]
    call_context.template_slot_locations = [0]
    template_id, _ = mapper.lookup(False, (3,), call_context)
    assert template_id != scalar_id
    assert mapper.lookup(False, (4,), call_context)[0] != template_id
    assert mapper.lookup(False, (3,))[0] == scalar_id
