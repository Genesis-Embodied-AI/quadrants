import quadrants as qd

from tests.helpers import test_utils


@test_utils.test()
def test_no_grad():
    x = qd.field(qd.f32)
    loss = qd.field(qd.f32)

    N = 1

    # no gradients allocated for x
    qd.root.dense(qd.i, N).place(x)
    qd.root.place(loss, loss.grad)

    @qd.kernel
    def func():
        for i in range(N):
            qd.atomic_add(loss[()], x[i] ** 2)

    with qd.ad.Tape(loss):
        func()
