import quadrants as qd
from quadrants.lang._kernel_specialization_mapper import KernelSpecializationMapper
from quadrants.lang.kernel_arguments import ArgMetadata

from tests.helpers import test_utils


@test_utils.test()
def test_kernel_template_basic():
    x = qd.field(qd.i32)
    y = qd.field(qd.f32)

    n = 16

    qd.root.dense(qd.i, n).place(x, y)

    @qd.kernel
    def inc(a: qd.Template, b: qd.Template):
        for i in a:
            a[i] += b

    inc(x, 1)
    inc(y, 2)

    for i in range(n):
        assert x[i] == 1
        assert y[i] == 2

    @qd.kernel
    def inc2(z: qd.i32, a: qd.Template, b: qd.i32):
        for i in a:
            a[i] += b + z

    inc2(10, x, 1)
    for i in range(n):
        assert x[i] == 12


@test_utils.test()
def test_kernel_template_gradient():
    x = qd.field(qd.f32)
    y = qd.field(qd.f32)
    z = qd.field(qd.f32)
    loss = qd.field(qd.f32)

    qd.root.dense(qd.i, 16).place(x, y, z)
    qd.root.place(loss)
    qd.root.lazy_grad()

    @qd.kernel
    def double(a: qd.Template, b: qd.Template):
        for i in range(16):
            b[i] = a[i] * 2 + 1

    @qd.kernel
    def compute_loss():
        for i in range(16):
            qd.atomic_add(loss[()], z[i])

    for i in range(16):
        x[i] = i

    with qd.ad.Tape(loss):
        double(x, y)
        double(y, z)
        compute_loss()

    for i in range(16):
        assert z[i] == i * 4 + 3
        assert x.grad[i] == 4


@test_utils.test()
def test_func_template():
    a = [qd.field(dtype=qd.f32) for _ in range(2)]
    b = [qd.field(dtype=qd.f32) for _ in range(2)]

    for l in range(2):
        qd.root.dense(qd.ij, 16).place(a[l], b[l])

    @qd.func
    def sample(x: qd.Template, l: qd.Template, I):
        return x[l][I]

    @qd.kernel
    def fill(l: qd.Template):
        for I in qd.grouped(a[l]):
            a[l][I] = l

    @qd.kernel
    def aTob(l: qd.Template):
        for I in qd.grouped(b[l]):
            b[l][I] = sample(a, l, I)

    for l in range(2):
        fill(l)
        aTob(l)

    for l in range(2):
        for i in range(16):
            for j in range(16):
                assert b[l][i, j] == l


@test_utils.test()
def test_func_template2():
    a = qd.field(dtype=qd.f32)
    b = qd.field(dtype=qd.f32)

    qd.root.dense(qd.ij, 16).place(a, b)

    @qd.func
    def sample(x: qd.Template, I):
        return x[I]

    @qd.kernel
    def fill():
        for I in qd.grouped(a):
            a[I] = 1.0

    @qd.kernel
    def aTob():
        for I in qd.grouped(b):
            b[I] = sample(a, I)

    for l in range(2):
        fill()
        aTob()

    for i in range(16):
        for j in range(16):
            assert b[i, j] == 1.0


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
