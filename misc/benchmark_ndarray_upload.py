"""Compare native and bridge uploads in separate processes on a CUDA device.

Run each mode in a fresh process so one allocator's retained memory does not contaminate the other measurement:

    python misc/benchmark_ndarray_upload.py --mode native --elements 200000000
    python misc/benchmark_ndarray_upload.py --mode bridge --elements 200000000

Measures retained device memory after upload and wall time, excluding source/destination allocation and JIT warmup.
Torch is not required. Driver memory measurements include allocations outside Quadrants, so use an idle GPU.
"""

import argparse
import ctypes
import json
import time

import numpy as np

import quadrants as qd
from quadrants._kernels import ext_arr_to_ndarray


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["native", "bridge"], required=True)
    parser.add_argument("--elements", type=int, default=200_000_000)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.elements <= 0 or args.elements > 2**31 - 1 or args.repeats <= 0:
        parser.error("elements must be in [1, 2**31 - 1] and repeats must be positive")
    qd.init(arch=qd.cuda)
    driver = ctypes.CDLL("libcuda.so.1")
    driver.cuMemGetInfo_v2.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    driver.cuMemGetInfo_v2.restype = ctypes.c_int

    def get_free_bytes():
        qd.sync()
        free = ctypes.c_size_t()
        total = ctypes.c_size_t()
        result = driver.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total))
        if result != 0:
            raise RuntimeError(f"cuMemGetInfo_v2 failed: {result}")
        return free.value

    def upload(dst, source):
        if args.mode == "native":
            dst.from_numpy(source)
        else:
            ext_arr_to_ndarray(source, dst)
            qd.sync()

    @qd.kernel
    def count_errors(a: qd.types.ndarray()) -> qd.i32:
        errors = 0
        for i in a:
            errors += qd.cast(a[i] != i, qd.i32)
        return errors

    warmup = qd.ndarray(qd.i32, shape=16)
    upload(warmup, np.arange(16, dtype=np.int32))
    assert count_errors(warmup) == 0
    source = np.arange(args.elements, dtype=np.int32)
    free_before_allocation = get_free_bytes()
    dst = qd.ndarray(qd.i32, shape=args.elements)
    free_before_upload = get_free_bytes()
    elapsed = []
    retained = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        upload(dst, source)
        elapsed.append(time.perf_counter() - start)
        retained.append(free_before_upload - get_free_bytes())
    assert count_errors(dst) == 0
    print(
        json.dumps(
            {
                "mode": args.mode,
                "elements": args.elements,
                "destination_bytes": free_before_allocation - free_before_upload,
                "retained_upload_bytes": retained,
                "upload_seconds": elapsed,
                "verified": True,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
