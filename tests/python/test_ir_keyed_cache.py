import atexit
import functools
import math
import os
import pathlib
import shutil
import threading
from tempfile import mkdtemp

import pytest

import quadrants as qd

from tests.helpers import test_utils

# Coverage field allocation creates internal fill kernels that change cache file counts.
# CI runs these tests in a separate phase without QD_KERNEL_COVERAGE (see 4_test.sh).
pytestmark = pytest.mark.skipif(
    os.environ.get("QD_KERNEL_COVERAGE") == "1",
    reason="Kernel coverage adds internal kernels that invalidate cache file count assertions",
)

IR_KEYED_CACHE_TEMP_DIR = pathlib.Path(mkdtemp())
atexit.register(lambda: shutil.rmtree(IR_KEYED_CACHE_TEMP_DIR))

supported_llvm_archs = {qd.cpu, qd.cuda, qd.amdgpu}
supported_gfx_archs = {qd.vulkan, qd.metal}
supported_archs_ir_keyed_cache = supported_llvm_archs | supported_gfx_archs
supported_archs_ir_keyed_cache = {v for v in supported_archs_ir_keyed_cache if v in test_utils.expected_archs()}


def cache_files_size(path: pathlib.Path) -> int:
    result = 0
    for filepath in path.rglob("*.qdc"):
        if filepath.is_file():
            result += os.stat(filepath).st_size
    return result


def expected_num_cache_files(num_kernels: int = 0) -> int:
    if num_kernels == 0:
        return 0
    # code files(*.qdc) + metadata files(qdcache.qdb)
    return num_kernels + 1


def tmp_ir_keyed_disk_cache_file_path_base() -> pathlib.Path:
    return IR_KEYED_CACHE_TEMP_DIR / str(threading.current_thread().ident)


def tmp_ir_keyed_disk_cache_file_path() -> pathlib.Path:
    return tmp_ir_keyed_disk_cache_file_path_base() / "kernel_compilation_manager"


def current_thread_ext_options():
    return {
        "ir_keyed_disk_cache": True,
        "ir_keyed_disk_cache_file_path": str(tmp_ir_keyed_disk_cache_file_path_base()),
        "cuda_stack_limit": 1024,
        "device_memory_GB": 0.2,
    }


def cache_files_cnt(folder: pathlib.Path | None = None) -> int:
    if folder is None:
        folder = tmp_ir_keyed_disk_cache_file_path()
    try:
        count = 0
        for filepath in folder.rglob("*"):
            if filepath.is_file():
                count += 1
        return count
    except FileNotFoundError:
        return 0


@qd.kernel
def kernel0() -> qd.i32:
    return 1


def python_kernel0():
    return 1


@qd.kernel
def kernel1(a: qd.i32, b: qd.i32, c: qd.f32) -> qd.f32:
    return a / b + c * b - c + a**2 + qd.log(c)


def python_kernel1(a, b, c):
    return a / b + c * b - c + a**2 + math.log(c)


@qd.kernel
def kernel2(n: qd.i32) -> qd.i32:
    x = 0
    for i in range(n):
        qd.atomic_add(x, 1)
    return x


def python_kernel2(n):
    return n


def kernel3(a, mat):
    mat_type = qd.types.matrix(mat.n, mat.m, qd.i32)

    @qd.kernel
    def kernel(u: qd.i32, v: mat_type) -> mat_type:
        return u * v

    return kernel(a, mat)


def python_kernel3(a, mat):
    return a * mat


@qd.func
def func_sum(lo: qd.i32, hi: qd.i32) -> qd.i32:
    res = 0
    for i in range(lo, hi):
        res += i
    return res


@qd.func
def func_mul(lo: qd.i32, hi: qd.i32) -> qd.i32:
    res = 1
    for i in range(lo, hi):
        res *= i
    return res


@qd.kernel
def kernel4(lo: qd.i32, hi: qd.i32, n: qd.i32) -> qd.i32:
    res = 0
    for i in range(n):
        qd.atomic_add(res, func_sum(lo, hi))
    return res


def python_kernel4(lo: qd.i32, hi: qd.i32, n: qd.i32):
    res = 0
    for i in range(n):
        for j in range(lo, hi):
            res += j
    return res


@qd.kernel
def kernel5(lo: qd.i32, hi: qd.i32, n: qd.i32) -> qd.i32:
    res = 1
    for i in range(n):
        res *= func_mul(lo, hi)
    return res


def python_kernel5(lo: qd.i32, hi: qd.i32, n: qd.i32):
    res = 1
    for i in range(n):
        for j in range(lo, hi):
            res *= j
    return res


simple_kernels_to_test = [
    (kernel0, (), python_kernel0),
    (kernel1, (100, 200, 10.2), python_kernel1),
    (kernel2, (1024,), python_kernel2),
    # FIXME: add this kernel back once we have a better way to compare matrices
    #  with test_utils.approx()
    # (kernel3, (10, qd.Matrix([[1, 2], [256, 1024]],
    #                          qd.i32)), python_kernel3),
    # FIXME: add this kernel back once #6221 is fixed
    #   (kernel4, (1, 10, 2), python_kernel4),
    (kernel5, (1, 2, 2), python_kernel5),
]


def _test_ir_keyed_cache_dec(func):
    @functools.wraps(func)
    def wrapped(*args, **kwargs):
        test_utils.mkdir_p(tmp_ir_keyed_disk_cache_file_path())
        ret = None
        try:
            ret = func(*args, **kwargs)
        except Exception as e:
            raise e
        finally:
            qd.reset()
            shutil.rmtree(tmp_ir_keyed_disk_cache_file_path())
        return ret

    return wrapped


@_test_ir_keyed_cache_dec
def _test_ir_keyed_cache_for_a_kernel(curr_arch, kernel, args, result):
    count_of_cache_file = cache_files_cnt()

    def added_files():
        return cache_files_cnt() - count_of_cache_file

    qd.init(arch=curr_arch, enable_fallback=False, **current_thread_ext_options())
    res1 = kernel(*args)
    assert added_files() == expected_num_cache_files()

    qd.init(arch=curr_arch, enable_fallback=False, **current_thread_ext_options())
    assert added_files() == expected_num_cache_files(1)
    res2 = kernel(*args)
    assert res1 == test_utils.approx(result) and res1 == test_utils.approx(res2)

    qd.reset()
    assert added_files() == expected_num_cache_files(1)


@_test_ir_keyed_cache_dec
def _test_closing_ir_keyed_cache_for_a_kernel(curr_arch, kernel, args, result):
    count_of_cache_file = cache_files_cnt()

    def added_files():
        return cache_files_cnt() - count_of_cache_file

    def my_init():
        qd.init(
            arch=curr_arch,
            enable_fallback=False,
            ir_keyed_disk_cache=False,
            ir_keyed_disk_cache_file_path=str(tmp_ir_keyed_disk_cache_file_path_base()),
            cuda_stack_limit=1024,
            device_memory_GB=0.1,
        )

    my_init()
    res1 = kernel(*args)
    assert added_files() == expected_num_cache_files()

    my_init()
    assert added_files() == expected_num_cache_files()
    res2 = kernel(*args)

    assert res1 == test_utils.approx(result) and res1 == test_utils.approx(res2)

    qd.reset()
    assert added_files() == expected_num_cache_files()


@pytest.mark.parametrize("curr_arch", supported_archs_ir_keyed_cache)
def test_closing_ir_keyed_cache(curr_arch):
    for kernel, args, get_res in simple_kernels_to_test:
        _test_closing_ir_keyed_cache_for_a_kernel(curr_arch=curr_arch, kernel=kernel, args=args, result=get_res(*args))


@pytest.mark.parametrize("curr_arch", supported_archs_ir_keyed_cache)
def test_ir_keyed_cache_per_kernel(curr_arch):
    for kernel, args, get_res in simple_kernels_to_test:
        _test_ir_keyed_cache_for_a_kernel(curr_arch=curr_arch, kernel=kernel, args=args, result=get_res(*args))


# Pins `AdStackCache::ensure_runtime_registry_ids_for_max_reducer`'s IR-keyed cache reload path. On a fresh codegen run
# the registry is seeded by `register_adstack_sizing_info` calls inside
# `codegen_llvm.cpp::finalize_offloaded_task_function`, so the runtime helper's loop body is short-circuited by the
# `is_adstack_sizing_info_registered` fast-path gate. Only on IR-keyed cache reload (codegen skipped, kernels loaded
# from disk) does the helper actually do work: re-deriving `(kernel_name, task_id_in_kernel)` from the serialised
# `AdStackSizingInfo` fields and minting the same content-stable hash id the codegen-baked LLVM IR's overflow `cmpxchg`
# immediate references. Without that helper a cache-loaded max-reducer kernel would have `registry_id` correctly
# populated (since #635 follow-ups serialise it), but the per-`Program` registry would stay empty and the dispatcher's
# `if (registry_id == 0) continue` gate (read against the cache-loaded `ad_stack`) AND the diagnose-on-overflow path
# would both silently fail. The test below dispatches a max-reducer kernel twice with ir_keyed_disk_cache=True; the
# second run is a cache hit on disk but the per-spec in-memory cache is fresh, so the dispatch must fire and the counter
# must advance. A regression in the registry-seeding helper would leave the counter at zero (dispatcher gate skips).
# Restricted to LLVM-GPU arches because the recognizer is gated on those
# (`codegen_llvm.cpp::finalize_offloaded_task_function` skips it on CPU per #655); the SPIR-V backend has its own
# runtime re-registration loop in `runtime/gfx/adstack_sizer_launch.cpp:236`.
@pytest.mark.parametrize("curr_arch", {qd.cuda, qd.amdgpu} & set(test_utils.expected_archs()))
@_test_ir_keyed_cache_dec
def test_max_reducer_registry_seeded_on_ir_keyed_cache_reload(curr_arch):
    import numpy as np

    from quadrants.lang import impl

    arch_supported = qd.lang.misc.is_extension_supported(curr_arch, qd.extension.adstack)
    if not arch_supported:
        pytest.skip(reason=f"architecture not supported for adstack {curr_arch}")

    N = 4

    def helper():
        # Outer parallel-for over `a.shape[0]` with an inner `range(a[i])` is the canonical shape the recognizer
        # captures as `MaxOverRange(0, a.shape[0], a[i])` - same body grammar as
        # `test_max_reducer_dispatch_counts_advance_on_input_mutation`, copied here to avoid dragging the whole test
        # setup helper into this file.
        x = qd.field(qd.f32, shape=(N,), needs_grad=True)
        y = qd.field(qd.f32, shape=(), needs_grad=True)

        @qd.kernel
        def compute(a: qd.types.ndarray(dtype=qd.i32, ndim=1)):
            for i in range(a.shape[0]):
                v = x[i]
                n = a[i]
                for _ in range(n):
                    v = v * 0.95 + 0.01
                qd.atomic_add(y[()], v)

        a = qd.ndarray(qd.i32, shape=(N,))
        a.from_numpy(np.array([2, 3, 1, 2], dtype=np.int32))
        for i in range(N):
            x[i] = 0.1

        prog = impl.get_runtime().prog
        prog._reset_max_reducer_dispatch_count()
        compute(a)
        y.grad[()] = 1.0
        for i in range(N):
            x.grad[i] = 0.0
        compute.grad(a)
        qd.sync()
        return prog._get_max_reducer_dispatch_count()

    # First init: codegen runs, recognizer captures specs, dispatcher fires (per-spec cache miss), kernels written to
    # the IR-keyed cache including the new `(kernel_name, task_id_in_kernel, registry_id)` fields on
    # `AdStackSizingInfo`.
    qd.init(arch=curr_arch, enable_fallback=False, ad_stack_experimental_enabled=True, **current_thread_ext_options())
    first_run_dispatches = helper()
    assert (
        first_run_dispatches >= 1
    ), f"first run with cache_miss should dispatch at least once; got {first_run_dispatches}"

    # Second init: cache hit, codegen skipped, kernels loaded from disk. The per-spec `AdStackCache::max_reducer_cache_`
    # is in-memory only and starts fresh, so the dispatcher must still fire on the FIRST launch of the cache-loaded
    # kernel - this is the test's load-bearing assertion. Without the registry-seeding helper, the dispatcher's `if
    # (registry_id == 0) continue` gate would skip the spec (because the per-`Program` registry is empty at this point)
    # and the counter would stay at zero.
    qd.init(arch=curr_arch, enable_fallback=False, ad_stack_experimental_enabled=True, **current_thread_ext_options())
    second_run_dispatches = helper()
    assert (
        second_run_dispatches >= 1
    ), f"second run on cache-hit must still dispatch (registry seeding); got {second_run_dispatches}"


@pytest.mark.parametrize("curr_arch", supported_archs_ir_keyed_cache)
@_test_ir_keyed_cache_dec
def test_multiple_ib_with_ir_keyed_cache(curr_arch):
    count_of_cache_file = cache_files_cnt()

    assert qd.lang is not None
    arch_supported = qd.lang.misc.is_extension_supported(curr_arch, qd.extension.adstack)
    if not arch_supported:
        pytest.skip(reason=f"architecture not supported for adstack {curr_arch}")

    def added_files():
        return cache_files_cnt() - count_of_cache_file

    def helper():
        x = qd.field(float, (), needs_grad=True)
        y = qd.field(float, (), needs_grad=True)

        @qd.kernel
        def compute_y():
            for j in range(2):
                for i in range(3):
                    qd.atomic_add(y[()], x[()])
                for i in range(3):
                    qd.atomic_add(y[()], x[()])

        x[()] = 1.0
        with qd.ad.Tape(y):
            compute_y()

        assert y[()] == 12.0
        assert x.grad[()] == 12.0

    qd.init(arch=curr_arch, enable_fallback=False, ad_stack_experimental_enabled=True, **current_thread_ext_options())
    helper()
    assert added_files() == expected_num_cache_files()

    qd.init(arch=curr_arch, enable_fallback=False, ad_stack_experimental_enabled=True, **current_thread_ext_options())
    assert added_files() == expected_num_cache_files(9)
    helper()

    qd.reset()
    assert added_files() == expected_num_cache_files(9)


@pytest.mark.parametrize("curr_arch", supported_archs_ir_keyed_cache)
@_test_ir_keyed_cache_dec
def test_calling_a_kernel_with_different_param_list(curr_arch):
    count_of_cache_file = cache_files_cnt()

    def added_files():
        return cache_files_cnt() - count_of_cache_file

    mat_type = qd.types.matrix(2, 3, qd.i32)

    @qd.kernel
    def kernel(a: mat_type, b: mat_type) -> mat_type:
        return a + 10 * b

    def np_kernel(a, b):
        return a + 10 * b

    mat1 = qd.Matrix([[1, 2, 3], [3, 2, 1]], qd.i32)
    mat2 = qd.Matrix([[1, 2, 3], [3, 2, 1]], qd.i32)
    mat3 = qd.Matrix([[1, 2, 3], [3, 2, 1]], qd.i32)
    np_mat1 = mat1.to_numpy()
    np_mat2 = mat2.to_numpy()
    np_mat3 = mat3.to_numpy()

    assert added_files() == expected_num_cache_files()
    qd.init(arch=curr_arch, enable_fallback=False, **current_thread_ext_options())
    assert (kernel(mat1, mat1).to_numpy() == np_kernel(np_mat1, np_mat1)).all()

    qd.init(arch=curr_arch, enable_fallback=False, **current_thread_ext_options())
    assert added_files() == expected_num_cache_files(1)

    assert (kernel(mat1, mat1).to_numpy() == np_kernel(np_mat1, np_mat1)).all()
    assert (kernel(mat1, mat2).to_numpy() == np_kernel(np_mat1, np_mat2)).all()
    assert (kernel(mat2, mat2).to_numpy() == np_kernel(np_mat2, np_mat2)).all()
    assert (kernel(mat2, mat3).to_numpy() == np_kernel(np_mat2, np_mat3)).all()

    qd.reset()
    assert added_files() == expected_num_cache_files(1)


@pytest.mark.parametrize("curr_arch", supported_archs_ir_keyed_cache)
@_test_ir_keyed_cache_dec
def test_snode_reader_and_writer_with_ir_keyed_cache(curr_arch):
    count_of_cache_file = cache_files_cnt()

    def added_files():
        return cache_files_cnt() - count_of_cache_file

    def helper():
        x = qd.field(dtype=qd.f32, shape=())
        y = qd.field(dtype=qd.f32, shape=())

        x[()] = 3.14
        y[()] = 4.14
        assert x[()] == test_utils.approx(3.14)
        assert y[()] == test_utils.approx(4.14)

        x[()] = 6.28
        y[()] = 7.28
        assert x[()] == test_utils.approx(6.28)
        assert y[()] == test_utils.approx(7.28)

    assert added_files() == expected_num_cache_files()
    qd.init(arch=curr_arch, enable_fallback=False, **current_thread_ext_options())
    helper()

    qd.init(arch=curr_arch, enable_fallback=False, **current_thread_ext_options())
    assert added_files() == expected_num_cache_files(4)
    helper()

    qd.reset()
    assert added_files() == expected_num_cache_files(4)


@pytest.mark.parametrize("curr_arch", supported_archs_ir_keyed_cache)
@_test_ir_keyed_cache_dec
def test_calling_many_kernels(curr_arch):
    count_of_cache_file = cache_files_cnt()

    def added_files():
        return cache_files_cnt() - count_of_cache_file

    def helper():
        for kernel, args, get_res in simple_kernels_to_test:
            assert kernel(*args) == test_utils.approx(get_res(*args))

    qd.init(arch=curr_arch, enable_fallback=False, **current_thread_ext_options())
    helper()
    assert added_files() == expected_num_cache_files()

    qd.init(arch=curr_arch, enable_fallback=False, **current_thread_ext_options())
    assert added_files() == expected_num_cache_files(len(simple_kernels_to_test))
    helper()
    qd.reset()
    assert added_files() == expected_num_cache_files(len(simple_kernels_to_test))


@pytest.mark.parametrize("curr_arch", supported_archs_ir_keyed_cache)
@_test_ir_keyed_cache_dec
def test_ir_keyed_cache_with_different_snode_trees(curr_arch):
    count_of_cache_file = cache_files_cnt()

    def added_files():
        return cache_files_cnt() - count_of_cache_file

    def helper():
        x = qd.field(float, shape=5)

        @qd.kernel
        def trigger_compile():
            x[0] += 1

        # Check that SNodeTree storage order affects the IR-keyed cache key. Each `trigger_compile` allocates a field
        # to a different SNodeTree.
        # i.e.,
        # x = qd.field(float)
        # fb.dense(qd.i, 5).place(x)
        # fb.finalize()

        trigger_compile()
        a = qd.field(float, shape=5)
        trigger_compile()
        b = qd.field(float, shape=10)
        trigger_compile()
        c = qd.field(float, shape=5)
        trigger_compile()
        d = qd.field(float, shape=10)
        trigger_compile()
        e = qd.field(float, shape=5)
        trigger_compile()
        f = qd.field(float, shape=10)
        trigger_compile()
        g = qd.field(float, shape=5)
        trigger_compile()
        h = qd.field(float, shape=10)

        @qd.kernel
        def kernel_forward():
            for i in range(5):
                a[i] += i
                b[i] += i
                c[i] += i
                d[i] += i
                e[i] += i
                f[i] += i
                g[i] += i
                h[i] += i

        kernel_forward()

    assert added_files() == expected_num_cache_files(0)
    qd.init(arch=curr_arch, enable_fallback=False, **current_thread_ext_options())
    helper()

    qd.init(arch=curr_arch, enable_fallback=False, **current_thread_ext_options())
    assert added_files() == expected_num_cache_files(2)
    helper()

    # The number of cache file should not change
    for _ in range(5):
        qd.init(arch=curr_arch, enable_fallback=False, **current_thread_ext_options())
        assert added_files() == expected_num_cache_files(2)
        helper()


@pytest.mark.parametrize("curr_arch", supported_archs_ir_keyed_cache)
@_test_ir_keyed_cache_dec
def test_ir_keyed_cache_with_changing_compile_config(curr_arch):
    count_of_cache_file = cache_files_cnt()

    def added_files():
        return cache_files_cnt() - count_of_cache_file

    @qd.kernel
    def helper():
        b = 200
        c = 0
        for i in range(b):
            qd.atomic_add(c, i)

    assert added_files() == expected_num_cache_files()
    qd.init(
        arch=curr_arch,
        enable_fallback=False,
        opt_level=0,
        # Use an explicit baseline so the later 16 -> 32 -> 16 cache checks do not depend on the default.
        cpu_per_worker_min_block_dim=16,
        **current_thread_ext_options(),
    )
    helper()

    qd.init(
        arch=curr_arch,
        enable_fallback=False,
        opt_level=1,
        cpu_per_worker_min_block_dim=16,
        **current_thread_ext_options(),
    )
    assert added_files() == expected_num_cache_files(1)
    helper()

    qd.reset()
    assert added_files() == expected_num_cache_files(2)
    qd.init(
        arch=curr_arch,
        enable_fallback=False,
        opt_level=1,
        cpu_per_worker_min_block_dim=16,
        default_fp=qd.f32,
        **current_thread_ext_options(),
    )
    helper()

    qd.reset()
    assert added_files() == expected_num_cache_files(2)

    if curr_arch == qd.cpu:
        for cpu_per_worker_min_block_dim in [32, 16]:
            qd.init(
                arch=curr_arch,
                enable_fallback=False,
                opt_level=1,
                cpu_per_worker_min_block_dim=cpu_per_worker_min_block_dim,
                **current_thread_ext_options(),
            )
            helper()
            qd.reset()
            assert added_files() == expected_num_cache_files(3)


@pytest.mark.parametrize("curr_arch", supported_archs_ir_keyed_cache)
@pytest.mark.parametrize("factor", [0.0, 0.25, 0.85, 1.0])
@pytest.mark.parametrize("policy", ["never", "version", "lru", "fifo"])
@_test_ir_keyed_cache_dec
def test_ir_keyed_cache_cleaning(curr_arch, factor, policy):
    def only_init(max_size):
        qd.init(
            arch=curr_arch,
            enable_fallback=False,
            ir_keyed_disk_cache_cleaning_policy=policy,
            ir_keyed_disk_cache_max_size_of_files=max_size,  # bytes
            ir_keyed_disk_cache_cleaning_factor=factor,
            **current_thread_ext_options(),
        )

    def run_simple_kernels(max_size):
        only_init(max_size)
        for kernel, args, get_res in simple_kernels_to_test:
            assert kernel(*args) == test_utils.approx(get_res(*args))

    kernel_count = len(simple_kernels_to_test)
    count_of_cache_file = cache_files_cnt()

    def added_files():
        return cache_files_cnt() - count_of_cache_file

    assert added_files() == expected_num_cache_files()

    run_simple_kernels(1024**3)  # 1GB (>> size_of_cache_files)
    qd.reset()  # Dumping cache data
    size_of_cache_files = cache_files_size(tmp_ir_keyed_disk_cache_file_path())
    assert added_files() == expected_num_cache_files(kernel_count)

    only_init(size_of_cache_files * 2)
    qd.reset()
    assert added_files() == expected_num_cache_files(kernel_count)

    only_init(1)  # 1B (<< size_of_cache_files)
    qd.reset()
    rem = []
    if policy in ["never", "version"]:
        rem = kernel_count
    else:
        lo = -min(kernel_count - int(factor * kernel_count), kernel_count)
        lo = kernel_count if lo == 0 else lo
        rem = len(simple_kernels_to_test[lo:])
    assert added_files() == expected_num_cache_files(rem)


# FIXME: Change to `supported_archs_ir_keyed_cache` after fixing bugs of real-function on gpu
@pytest.mark.run_in_serial
@pytest.mark.parametrize("curr_arch", {qd.cpu, qd.cuda} & supported_archs_ir_keyed_cache)
@_test_ir_keyed_cache_dec
@test_utils.test(cuda_stack_limit=8192)
def test_ir_keyed_cache_for_kernels_calling_real_func(curr_arch):
    count_of_cache_file = cache_files_cnt()

    def added_files():
        return cache_files_cnt() - count_of_cache_file

    def helper1():
        @qd.real_func
        def sum(l: qd.i32, r: qd.i32) -> qd.i32:
            if l == r:
                return l
            else:
                return sum(l, (l + r) // 2) + sum((l + r) // 2 + 1, r)

        @qd.kernel
        def get_sum() -> qd.i32:
            return sum(0, 99)

        assert get_sum() == 99 * 50

    def helper2():
        @qd.real_func
        def sum(l: qd.i32, r: qd.i32) -> qd.i32:
            if l == r:
                return l
            else:
                return sum((l + r) // 2 + 1, r) + sum(l, (l + r) // 2)

        @qd.kernel
        def get_sum() -> qd.i32:
            return sum(0, 99)

        assert get_sum() == 99 * 50

    assert added_files() == expected_num_cache_files()

    def my_init():
        qd.init(arch=curr_arch, enable_fallback=False, **{**current_thread_ext_options(), "cuda_stack_limit": 4096})

    my_init()
    helper1()

    my_init()
    assert added_files() == expected_num_cache_files(1)
    helper1()

    my_init()
    assert added_files() == expected_num_cache_files(1)
    helper2()

    my_init()
    assert added_files() == expected_num_cache_files(2)
    helper2()

    qd.reset()
    assert added_files() == expected_num_cache_files(2)


@pytest.mark.parametrize("curr_arch", {qd.cpu, qd.cuda, qd.amdgpu} & supported_archs_ir_keyed_cache)
@_test_ir_keyed_cache_dec
def test_ir_keyed_cache_key_distinguishes_graph_parallel_regions(curr_arch):
    """
    Two graph kernels identical except for how their qd.graph.parallel() sections are grouped into
    qd.graph.parallel_context() regions must get distinct IR-keyed cache keys. The grouping shows up in the IR only as
    graph_parallel_region_id -- the context managers emit no statements of their own -- so if gen_ir_keyed_cache_key
    omits that field the two kernels collide: the second reuses the first's cached module, its two regions merge into
    one fork/join, and the second region can race the first. Regression test for the region id missing from the key.
    """
    count_of_cache_file = cache_files_cnt()

    def added_files():
        return cache_files_cnt() - count_of_cache_file

    n = 16

    # Both kernels write x and y in two independent qd.graph.parallel sections; they differ only in whether the two
    # sections share one context (one fork/join) or live in two back-to-back contexts (two fork/joins). That difference
    # lives purely in graph_parallel_region_id, so it must still change the cache key.
    def helper_one_context():
        @qd.kernel(graph=True)
        def k(x: qd.types.ndarray(qd.f32, ndim=1), y: qd.types.ndarray(qd.f32, ndim=1)):
            with qd.graph.parallel_context():
                with qd.graph.parallel():
                    for i in range(x.shape[0]):
                        x[i] = 1.0
                with qd.graph.parallel():
                    for i in range(y.shape[0]):
                        y[i] = 2.0

        x = qd.ndarray(qd.f32, shape=(n,))
        y = qd.ndarray(qd.f32, shape=(n,))
        k(x, y)

    def helper_two_contexts():
        @qd.kernel(graph=True)
        def k(x: qd.types.ndarray(qd.f32, ndim=1), y: qd.types.ndarray(qd.f32, ndim=1)):
            with qd.graph.parallel_context():
                with qd.graph.parallel():
                    for i in range(x.shape[0]):
                        x[i] = 1.0
            with qd.graph.parallel_context():
                with qd.graph.parallel():
                    for i in range(y.shape[0]):
                        y[i] = 2.0

        x = qd.ndarray(qd.f32, shape=(n,))
        y = qd.ndarray(qd.f32, shape=(n,))
        k(x, y)

    assert added_files() == expected_num_cache_files()

    def my_init():
        qd.init(arch=curr_arch, enable_fallback=False, **current_thread_ext_options())

    my_init()
    helper_one_context()

    my_init()
    assert added_files() == expected_num_cache_files(1)
    helper_one_context()

    my_init()
    assert added_files() == expected_num_cache_files(1)
    helper_two_contexts()

    my_init()
    assert added_files() == expected_num_cache_files(2)

    qd.reset()
    assert added_files() == expected_num_cache_files(2)


def test_disk_cache_options_reuse_across_processes(tmp_path: pathlib.Path) -> None:
    """Check that new options reuse disk artifacts written with legacy options in a separate Python process."""
    import subprocess
    import sys

    script = tmp_path / "run_kernel.py"
    script.write_text(
        "import sys\n"
        "import quadrants as qd\n"
        "prefix = sys.argv[2]\n"
        "qd.init(arch=qd.cpu, src_ll_cache=False, log_level=qd.DEBUG, "
        "**{prefix: sys.argv[3] == '1', prefix + '_file_path': sys.argv[1]})\n"
        "@qd.kernel\n"
        "def read(value: qd.i32) -> qd.i32:\n"
        "    return value + 1\n"
        "print('RESULT', read(41))\n"
        "qd.reset()\n"
    )
    for prefix, enabled, expect_disk_hit in (
        ("offline_cache", True, False),
        ("ir_keyed_disk_cache", True, True),
        ("ir_keyed_disk_cache", False, False),
    ):
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith(("QD_OFFLINE_CACHE", "QD_IR_KEYED_DISK_CACHE"))
        }
        result = subprocess.run(
            [sys.executable, "-Wdefault", str(script), str(tmp_path / "cache"), prefix, str(int(enabled))],
            capture_output=True,
            text=True,
            check=True,
            env=environment,
        )
        output = result.stdout + result.stderr
        assert "RESULT 42" in output
        assert ("from cache (key=" in output) == expect_disk_hit
        assert ("offline_cache / QD_OFFLINE_CACHE is deprecated" in output) == (prefix == "offline_cache")
