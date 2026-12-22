"""Tests for GPU stream and event support."""

import numpy as np
import pytest

import quadrants as qd
from quadrants.lang.stream import Event, Stream

from tests.helpers import test_utils


@test_utils.test(arch=[qd.cuda, qd.amdgpu])
def test_create_and_destroy_stream():
    s = qd.create_stream()
    assert isinstance(s, Stream)
    assert s.handle != 0
    s.destroy()
    assert s.handle == 0


@test_utils.test(arch=[qd.cuda, qd.amdgpu])
def test_create_and_destroy_event():
    e = qd.create_event()
    assert isinstance(e, Event)
    assert e.handle != 0
    e.destroy()
    assert e.handle == 0


@test_utils.test()
def test_kernel_on_stream():
    N = 1024
    x = qd.field(qd.f32, shape=(N,))

    @qd.kernel
    def fill():
        for i in range(N):
            x[i] = 42.0

    s = qd.create_stream()
    fill(qd_stream=s)
    s.synchronize()
    assert np.allclose(x.to_numpy(), 42.0)
    s.destroy()


@test_utils.test()
def test_two_streams():
    N = 1024
    a = qd.field(qd.f32, shape=(N,))
    b = qd.field(qd.f32, shape=(N,))

    @qd.kernel
    def fill_a():
        for i in range(N):
            a[i] = 1.0

    @qd.kernel
    def fill_b():
        for i in range(N):
            b[i] = 2.0

    s1 = qd.create_stream()
    s2 = qd.create_stream()
    fill_a(qd_stream=s1)
    fill_b(qd_stream=s2)
    s1.synchronize()
    s2.synchronize()
    assert np.allclose(a.to_numpy(), 1.0)
    assert np.allclose(b.to_numpy(), 2.0)
    s1.destroy()
    s2.destroy()


@test_utils.test()
def test_event_synchronization():
    N = 1024
    x = qd.field(qd.f32, shape=(N,))
    y = qd.field(qd.f32, shape=(N,))

    @qd.kernel
    def fill_x():
        for i in range(N):
            x[i] = 10.0

    @qd.kernel
    def copy_x_to_y():
        for i in range(N):
            y[i] = x[i]

    s1 = qd.create_stream()
    fill_x(qd_stream=s1)

    e = qd.create_event()
    e.record(s1)

    # Default stream waits for s1 to finish fill_x
    e.wait()
    copy_x_to_y()
    qd.sync()

    assert np.allclose(y.to_numpy(), 10.0)

    e.destroy()
    s1.destroy()


@test_utils.test()
def test_event_wait_on_stream():
    N = 1024
    x = qd.field(qd.f32, shape=(N,))
    y = qd.field(qd.f32, shape=(N,))

    @qd.kernel
    def fill_x():
        for i in range(N):
            x[i] = 5.0

    @qd.kernel
    def copy_x_to_y():
        for i in range(N):
            y[i] = x[i]

    s1 = qd.create_stream()
    s2 = qd.create_stream()

    fill_x(qd_stream=s1)

    e = qd.create_event()
    e.record(s1)

    # s2 waits for s1's event before running
    e.wait(qd_stream=s2)
    copy_x_to_y(qd_stream=s2)
    s2.synchronize()

    assert np.allclose(y.to_numpy(), 5.0)

    e.destroy()
    s1.destroy()
    s2.destroy()


@test_utils.test()
def test_default_stream_kernel():
    N = 1024
    x = qd.field(qd.f32, shape=(N,))

    @qd.kernel
    def fill():
        for i in range(N):
            x[i] = 7.0

    fill()
    qd.sync()
    assert np.allclose(x.to_numpy(), 7.0)


@test_utils.test(arch=[qd.cpu])
def test_stream_noop_on_cpu():
    """Streams should be no-ops on CPU without errors."""
    N = 64
    x = qd.field(qd.f32, shape=(N,))

    @qd.kernel
    def fill():
        for i in range(N):
            x[i] = 3.0

    s = qd.create_stream()
    assert s.handle == 0
    fill(qd_stream=s)
    qd.sync()
    assert np.allclose(x.to_numpy(), 3.0)

    e = qd.create_event()
    assert e.handle == 0
    e.record(s)
    e.wait()
    s.destroy()
    e.destroy()


@test_utils.test()
def test_concurrent_streams_with_events():
    """Check that stream kernels overlap on CUDA/AMDGPU and event waits order their dependent consumer."""
    SPIN_ITERS = 5_000_000
    supports_overlap = qd.lang.impl.current_cfg().arch in (qd.cuda, qd.amdgpu)

    @qd.kernel
    def slow_fill(
        a: qd.types.ndarray(dtype=qd.f32, ndim=1),
        lcg_state: qd.types.ndarray(dtype=qd.i32, ndim=1),
        sequence: qd.types.ndarray(dtype=qd.i32, ndim=1),
        tickets: qd.types.ndarray(dtype=qd.i32, ndim=2),
        index: qd.i32,
        value: qd.f32,
    ):
        qd.loop_config(block_dim=1)
        for _ in range(1):
            # One atomic counter orders markers across streams without comparing per-SM hardware clocks.
            start = qd.atomic_add(sequence[0], 1)
            tickets[index, 0] = start
            # Make the workload depend on the start marker so it cannot execute before that marker.
            x = lcg_state[index] + start
            for _j in range(SPIN_ITERS):
                x = (1664525 * x + 1013904223) % 2147483647
            lcg_state[index] = x
            a[index] = value
            if qd.static(supports_overlap):
                # Finish the workload's stores before recording the end marker.
                qd.simt.grid.mem_fence()
            tickets[index, 1] = qd.atomic_add(sequence[0], 1)

    @qd.kernel
    def add_first_two(a: qd.types.ndarray(dtype=qd.f32, ndim=1)):
        qd.loop_config(block_dim=1)
        for _ in range(1):
            a[2] = a[0] + a[1]

    a = qd.ndarray(qd.f32, shape=(3,))
    lcg = qd.ndarray(qd.i32, shape=(2,))
    sequence = qd.ndarray(qd.i32, shape=(1,))
    tickets = qd.ndarray(qd.i32, shape=(2, 2))

    # Warm up both kernels before checking overlap.
    lcg.fill(1)
    sequence.fill(0)
    slow_fill(a, lcg, sequence, tickets, 0, 0.0)
    add_first_two(a)
    qd.sync()

    # Negative control: two kernels on the default stream must have disjoint intervals.
    sequence.fill(0)
    slow_fill(a, lcg, sequence, tickets, 0, 5.0)
    slow_fill(a, lcg, sequence, tickets, 1, 7.0)
    add_first_two(a)
    qd.sync()
    np.testing.assert_array_equal(tickets.to_numpy(), [[0, 1], [2, 3]])
    assert np.isclose(a.to_numpy()[2], 12.0)

    s1 = qd.create_stream()
    s2 = qd.create_stream()
    e1 = qd.create_event()
    e2 = qd.create_event()
    attempts: list[list[list[int]]] = []
    try:
        # Contention can prevent overlap on an individual attempt, even with working independent streams.
        for _ in range(3 if supports_overlap else 1):
            a.fill(0)
            lcg.fill(1)
            sequence.fill(0)
            tickets.fill(-1)
            qd.sync()
            slow_fill(a, lcg, sequence, tickets, 0, 5.0, qd_stream=s1)
            slow_fill(a, lcg, sequence, tickets, 1, 7.0, qd_stream=s2)
            e1.record(s1)
            e2.record(s2)
            e1.wait()
            e2.wait()
            add_first_two(a)
            qd.sync()
            assert np.isclose(a.to_numpy()[2], 12.0)
            observed = tickets.to_numpy()
            attempts.append(observed.tolist())
            np.testing.assert_array_equal(np.sort(observed.ravel()), [0, 1, 2, 3])
            assert np.all(observed[:, 0] < observed[:, 1]), attempts
            if not supports_overlap or max(observed[:, 0]) < min(observed[:, 1]):
                break
        else:
            pytest.fail(f"No stream overlap observed in {len(attempts)} attempts; [start, end] tickets: {attempts}")
    finally:
        s1.destroy()
        s2.destroy()
        e1.destroy()
        e2.destroy()


@test_utils.test()
def test_stream_context_manager():
    N = 64
    x = qd.field(qd.f32, shape=(N,))

    @qd.kernel
    def fill():
        for i in range(N):
            x[i] = 11.0

    with qd.create_stream() as s:
        fill(qd_stream=s)
        s.synchronize()
    assert s.handle == 0
    assert np.allclose(x.to_numpy(), 11.0)


@test_utils.test()
def test_event_context_manager():
    with qd.create_event() as e:
        assert isinstance(e, Event)
    assert e.handle == 0


@test_utils.test()
def test_event_synchronize():
    N = 64
    x = qd.field(qd.f32, shape=(N,))

    @qd.kernel
    def fill():
        for i in range(N):
            x[i] = 13.0

    s = qd.create_stream()
    fill(qd_stream=s)
    e = qd.create_event()
    e.record(s)
    e.synchronize()
    assert np.allclose(x.to_numpy(), 13.0)
    e.destroy()
    s.destroy()


@test_utils.test(arch=[qd.cuda])
def test_stream_with_tape_raises():
    x = qd.field(qd.f32, shape=(), needs_grad=True)
    loss = qd.field(qd.f32, shape=(), needs_grad=True)

    @qd.kernel
    def compute():
        loss[()] = x[()] ** 2

    s = qd.create_stream()
    with pytest.raises(RuntimeError, match="not compatible with autograd Tape"):
        with qd.ad.Tape(loss):
            compute(qd_stream=s)
    s.destroy()


@test_utils.test(arch=[qd.cuda])
def test_stream_with_autodiff_kernel_raises():
    x = qd.field(qd.f32, shape=(), needs_grad=True)
    loss = qd.field(qd.f32, shape=(), needs_grad=True)

    @qd.kernel
    def compute():
        loss[()] = x[()] ** 2

    s = qd.create_stream()
    with pytest.raises(RuntimeError, match="not compatible with autodiff"):
        compute.grad(qd_stream=s)
    s.destroy()


@test_utils.test(arch=[qd.cuda])
def test_stream_with_graph_raises():
    N = 64
    x = qd.field(qd.f32, shape=(N,))

    @qd.kernel(graph=True)
    def fill():
        for i in range(N):
            x[i] = 1.0

    s = qd.create_stream()
    with pytest.raises(RuntimeError, match="not compatible with graph=True"):
        fill(qd_stream=s)
    s.destroy()


@test_utils.test()
def test_stream_parallel_basic():
    """Each with qd.stream_parallel() block runs on its own stream (serial fallback on CPU/Metal)."""
    N = 1024
    a = qd.field(qd.f32, shape=(N,))
    b = qd.field(qd.f32, shape=(N,))

    @qd.kernel
    def fill_parallel():
        with qd.stream_parallel():
            for i in range(N):
                a[i] = 1.0
        with qd.stream_parallel():
            for j in range(N):
                b[j] = 2.0

    fill_parallel()
    qd.sync()
    assert np.allclose(a.to_numpy(), 1.0)
    assert np.allclose(b.to_numpy(), 2.0)


@test_utils.test()
def test_stream_parallel_multiple_loops_per_stream():
    """Multiple for loops inside one stream_parallel block share a stream (serial fallback on CPU/Metal)."""
    N = 1024
    a = qd.field(qd.f32, shape=(N,))
    b = qd.field(qd.f32, shape=(N,))
    c = qd.field(qd.f32, shape=(N,))

    @qd.kernel
    def parallel_phase():
        with qd.stream_parallel():
            for i in range(N):
                a[i] = 1.0
            for i in range(N):
                a[i] = a[i] + 1.0
        with qd.stream_parallel():
            for j in range(N):
                b[j] = 10.0

    @qd.kernel
    def combine():
        for i in range(N):
            c[i] = a[i] + b[i]

    parallel_phase()
    combine()
    qd.sync()
    assert np.allclose(a.to_numpy(), 2.0)
    assert np.allclose(b.to_numpy(), 10.0)
    assert np.allclose(c.to_numpy(), 12.0)


@test_utils.test()
def test_stream_parallel_overlap() -> None:
    """Check stream_parallel overlap on CUDA/AMDGPU, serial fallback elsewhere, and both producer results."""
    SPIN_ITERS = 5_000_000
    supports_overlap = qd.lang.impl.current_cfg().arch in (qd.cuda, qd.amdgpu)
    lcg = qd.field(qd.i32, shape=(2,))
    results = qd.field(qd.i32, shape=(2,))
    sequence = qd.field(qd.i32, shape=())
    tickets = qd.field(qd.i32, shape=(2, 2))

    @qd.func
    def spin(index: qd.i32) -> None:
        # A shared counter gives comparable start/end markers across GPU execution units.
        start = qd.atomic_add(sequence[()], 1)
        tickets[index, 0] = start
        # Tie the workload to the start marker, and finish its stores before the end marker.
        x = lcg[index] + start
        for _j in range(SPIN_ITERS):
            x = (1664525 * x + 1013904223) % 2147483647
        lcg[index] = x
        results[index] = 5 + 2 * index
        if qd.static(supports_overlap):
            qd.simt.grid.mem_fence()
        tickets[index, 1] = qd.atomic_add(sequence[()], 1)

    @qd.kernel
    def serial_spin() -> None:
        for _ in range(1):
            spin(0)
        for _ in range(1):
            spin(1)

    @qd.kernel
    def parallel_spin() -> None:
        with qd.stream_parallel():
            for _ in range(1):
                spin(0)
        with qd.stream_parallel():
            for _ in range(1):
                spin(1)

    # Warm up both paths before checking overlap.
    lcg.fill(1)
    sequence[()] = 0
    serial_spin()
    parallel_spin()
    qd.sync()

    # The same instrumented workload on the default stream must not report overlap.
    sequence[()] = 0
    results.fill(0)
    serial_spin()
    qd.sync()
    np.testing.assert_array_equal(tickets.to_numpy(), [[0, 1], [2, 3]])
    np.testing.assert_array_equal(results.to_numpy(), [5, 7])

    attempts: list[list[list[int]]] = []
    # Allow transient scheduling contention without imposing a wall-clock speedup threshold.
    for _ in range(3 if supports_overlap else 1):
        sequence[()] = 0
        lcg.fill(1)
        results.fill(0)
        tickets.fill(-1)
        qd.sync()
        parallel_spin()
        qd.sync()
        np.testing.assert_array_equal(results.to_numpy(), [5, 7])
        observed = tickets.to_numpy()
        attempts.append(observed.tolist())
        np.testing.assert_array_equal(np.sort(observed.ravel()), [0, 1, 2, 3])
        assert np.all(observed[:, 0] < observed[:, 1]), attempts
        if not supports_overlap:
            np.testing.assert_array_equal(observed, [[0, 1], [2, 3]])
            break
        if max(observed[:, 0]) < min(observed[:, 1]):
            break
    else:
        pytest.fail(
            f"No stream_parallel overlap observed in {len(attempts)} attempts; [start, end] tickets: {attempts}"
        )


@test_utils.test()
def test_stream_parallel_rejects_mixed_top_level():
    """Mixing stream_parallel and non-stream_parallel at top level is an error."""
    import pytest  # noqa: I001

    from quadrants.lang.exception import QuadrantsSyntaxError

    N = 64
    a = qd.field(qd.f32, shape=(N,))

    with pytest.raises(QuadrantsSyntaxError, match="all top-level statements"):

        @qd.kernel
        def bad_kernel():
            with qd.stream_parallel():
                for i in range(N):
                    a[i] = 1.0
            for i in range(N):
                a[i] = 2.0

        bad_kernel()


@test_utils.test()
def test_stream_parallel_rejects_graph():
    """qd.stream_parallel() is incompatible with graph=True kernels."""
    from quadrants.lang.exception import QuadrantsSyntaxError

    N = 64
    a = qd.field(qd.f32, shape=(N,))
    b = qd.field(qd.f32, shape=(N,))

    with pytest.raises(QuadrantsSyntaxError, match="not compatible with graph=True"):

        @qd.kernel(graph=True)
        def bad_kernel():
            with qd.stream_parallel():
                for i in range(N):
                    a[i] = 1.0
            with qd.stream_parallel():
                for j in range(N):
                    b[j] = 2.0

        bad_kernel()


@test_utils.test()
def test_stream_with_ndarray():
    N = 1024

    @qd.kernel
    def fill(arr: qd.types.ndarray(dtype=qd.f32, ndim=1)):
        for i in range(N):
            arr[i] = 99.0

    arr = qd.ndarray(qd.f32, shape=(N,))
    s = qd.create_stream()
    fill(arr, qd_stream=s)
    s.synchronize()
    assert np.allclose(arr.to_numpy(), 99.0)
    s.destroy()


@test_utils.test()
def test_stream_pool_reuse():
    """Repeated stream_parallel invocations reuse pooled streams correctly."""
    N = 128
    a = qd.ndarray(qd.f32, shape=(N,))
    b = qd.ndarray(qd.f32, shape=(N,))

    @qd.kernel
    def parallel_fill(
        x: qd.types.ndarray(dtype=qd.f32, ndim=1),
        y: qd.types.ndarray(dtype=qd.f32, ndim=1),
        val: qd.f32,
    ):
        with qd.stream_parallel():
            for i in range(N):
                x[i] = val
        with qd.stream_parallel():
            for i in range(N):
                y[i] = val * 2.0

    for iteration in range(5):
        v = float(iteration + 1)
        parallel_fill(a, b, v)
        qd.sync()
        assert np.allclose(a.to_numpy(), v), f"iteration {iteration}"
        assert np.allclose(b.to_numpy(), v * 2.0), f"iteration {iteration}"


@test_utils.test()
def test_with_multiple_context_managers_rejected():
    import pytest

    from quadrants.lang.exception import QuadrantsSyntaxError

    N = 64
    a = qd.field(qd.f32, shape=(N,))

    with pytest.raises(QuadrantsSyntaxError, match="single context manager"):

        @qd.kernel
        def bad():
            with qd.stream_parallel(), qd.stream_parallel():
                for i in range(N):
                    a[i] = 1.0

        bad()


@test_utils.test()
def test_with_as_rejected():
    import pytest

    from quadrants.lang.exception import QuadrantsSyntaxError

    N = 64
    a = qd.field(qd.f32, shape=(N,))

    with pytest.raises(QuadrantsSyntaxError, match="with .* as"):

        @qd.kernel
        def bad():
            with qd.stream_parallel() as s:
                for i in range(N):
                    a[i] = 1.0

        bad()


@test_utils.test()
def test_with_non_call_expression_rejected():
    import pytest

    from quadrants.lang.exception import QuadrantsSyntaxError

    N = 64
    a = qd.field(qd.f32, shape=(N,))
    dummy = qd.stream_parallel

    with pytest.raises(QuadrantsSyntaxError, match="requires a call expression"):

        @qd.kernel
        def bad():
            with dummy:
                for i in range(N):
                    a[i] = 1.0

        bad()


@test_utils.test()
def test_with_non_stream_parallel_rejected():
    import pytest

    from quadrants.lang.exception import QuadrantsSyntaxError

    N = 64
    a = qd.field(qd.f32, shape=(N,))

    def other_ctx():
        pass

    with pytest.raises(QuadrantsSyntaxError, match="only supports qd.stream_parallel"):

        @qd.kernel
        def bad():
            with other_ctx():
                for i in range(N):
                    a[i] = 1.0

        bad()


@test_utils.test()
def test_stream_parallel_in_func_rejected():
    import pytest

    from quadrants.lang.exception import QuadrantsSyntaxError

    N = 64
    a = qd.field(qd.f32, shape=(N,))

    with pytest.raises(QuadrantsSyntaxError, match="only be used inside @qd.kernel"):

        @qd.func
        def helper():
            with qd.stream_parallel():
                for i in range(N):
                    a[i] = 1.0

        @qd.kernel
        def bad():
            helper()

        bad()
