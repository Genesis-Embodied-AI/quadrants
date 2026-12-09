import pathlib

import pytest

import quadrants as qd

from tests.helpers import test_utils
from tests.helpers.runtime import qd_init_same_arch

_vk_on_mac = (qd.vulkan, "Darwin")


@test_utils.test(offline_cache=False)
def test_loop_config_name_ir_dump(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("QD_DUMP_IR", "1")
    qd_init_same_arch(debug_dump_path=str(tmp_path), offline_cache=False, src_keyed_cache=False)

    n = 128
    a = qd.ndarray(qd.i32, shape=(n,))
    b = qd.ndarray(qd.i32, shape=(n,))
    c = qd.ndarray(qd.i32, shape=(n,))

    @qd.kernel
    def three_loops(
        a: qd.types.ndarray(dtype=qd.i32, ndim=1),
        b: qd.types.ndarray(dtype=qd.i32, ndim=1),
        c: qd.types.ndarray(dtype=qd.i32, ndim=1),
    ):
        qd.loop_config(name="fill_a")
        for i in range(n):
            a[i] = i

        qd.loop_config(name="fill_b")
        for i in range(n):
            b[i] = i * 2

        # Non-empty loop_config but no `name`: must not pick up fill_a/fill_b in IR.
        qd.loop_config(block_dim=64)
        for i in range(n):
            c[i] = i + 7

    three_loops(a, b, c)
    qd.sync()

    a_np = a.to_numpy()
    b_np = b.to_numpy()
    c_np = c.to_numpy()
    for i in range(n):
        assert a_np[i] == i
        assert b_np[i] == i * 2
        assert c_np[i] == i + 7

    offload_files = list(tmp_path.glob("*after_offload*"))
    assert len(offload_files) > 0, f"No after_offload IR dumps found in {tmp_path}"
    combined = "\n".join(f.read_text() for f in offload_files)
    assert "loop_name=fill_a" in combined, f"loop_name=fill_a not found in IR dump:\n{combined}"
    assert "loop_name=fill_b" in combined, f"loop_name=fill_b not found in IR dump:\n{combined}"
    assert combined.count("loop_name=fill_a") == 1
    assert combined.count("loop_name=fill_b") == 1
    assert (
        combined.count("loop_name=") == 2
    ), f"Expected exactly two loop_name= annotations (named loops only), got {combined.count('loop_name=')}:\n{combined}"


@test_utils.test(offline_cache=False)
def test_loop_config_name_serialize_ir_dump(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("QD_DUMP_IR", "1")
    qd_init_same_arch(debug_dump_path=str(tmp_path), offline_cache=False, src_keyed_cache=False)

    @qd.kernel
    def serial_named() -> qd.i32:
        a = 0
        qd.loop_config(serialize=True, name="serial_sum")
        for i in range(11):
            qd.atomic_add(a, i)
        return a

    assert serial_named() == 55
    qd.sync()

    offload_files = list(tmp_path.glob("*after_offload*"))
    assert len(offload_files) > 0, f"No after_offload IR dumps in {tmp_path}"
    combined = "\n".join(f.read_text() for f in offload_files)
    assert "loop_name=serial_sum" in combined, combined
    assert combined.count("loop_name=serial_sum") == 1


@test_utils.test(offline_cache=False)
def test_loop_config_name_nested_loop_warns(capfd: pytest.CaptureFixture[str]):
    # A `name` on a loop nested inside another for-loop is silently dropped (only top-level loops
    # become separately named kernels), so quadrants should warn about it.
    n = 16
    a = qd.ndarray(qd.i32, shape=(n,))

    @qd.kernel
    def nested(a: qd.types.ndarray(dtype=qd.i32, ndim=1)):
        for _ in range(2):
            qd.loop_config(name="nested_inner")
            for i in range(n):
                a[i] = a[i] + 1

    capfd.readouterr()
    nested(a)
    qd.sync()

    combined = "".join(capfd.readouterr())
    assert "nested_inner" in combined, combined
    assert "nested inside another for-loop" in combined, combined


@test_utils.test(offline_cache=False)
def test_loop_config_name_top_level_does_not_warn(capfd: pytest.CaptureFixture[str]):
    # Names on top-level loops and on loops unrolled via `qd.static` are honored, so they must NOT
    # trigger the nested-loop warning.
    n = 16
    a = qd.ndarray(qd.i32, shape=(n,))

    @qd.kernel
    def top_and_static(a: qd.types.ndarray(dtype=qd.i32, ndim=1)):
        qd.loop_config(name="top_loop")
        for i in range(n):
            a[i] = a[i] + 1
        for _ in qd.static(range(2)):
            qd.loop_config(name="static_loop")
            for i in range(n):
                a[i] = a[i] + 1

    capfd.readouterr()
    top_and_static(a)
    qd.sync()

    combined = "".join(capfd.readouterr())
    assert "nested inside another for-loop" not in combined, combined


@test_utils.test(arch=[qd.cuda], offline_cache=False)
def test_loop_config_name_cuda_ptx_dump(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("QD_DUMP_IR", "1")
    qd_init_same_arch(debug_dump_path=str(tmp_path), offline_cache=False, src_keyed_cache=False)

    n = 16
    a = qd.ndarray(qd.i32, shape=(n,))

    @qd.kernel
    def ptx_probe(
        a: qd.types.ndarray(dtype=qd.i32, ndim=1),
    ):
        qd.loop_config(name="ptx_fill_loop")
        for i in range(n):
            a[i] = i

    ptx_probe(a)
    qd.sync()

    ptx_files = list(tmp_path.glob("*.ptx"))
    assert len(ptx_files) > 0, f"No .ptx files under debug_dump_path {tmp_path}"
    combined = "\n".join(f.read_text() for f in ptx_files)
    assert "ptx_fill_loop" in combined, combined


@test_utils.test(
    arch=[qd.metal, qd.vulkan],
    exclude=[_vk_on_mac],
    offline_cache=False,
)
def test_loop_config_name_spirv_dump(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("QD_DUMP_IR", "1")
    qd_init_same_arch(debug_dump_path=str(tmp_path), offline_cache=False, src_keyed_cache=False)

    n = 16
    a = qd.ndarray(qd.i32, shape=(n,))

    @qd.kernel
    def spirv_probe(
        a: qd.types.ndarray(dtype=qd.i32, ndim=1),
    ):
        qd.loop_config(name="spirv_fill_loop")
        for i in range(n):
            a[i] = i

    spirv_probe(a)
    qd.sync()

    spirv_files = list(tmp_path.glob("*_after_opt.spirv"))
    assert len(spirv_files) > 0, f"No *_after_opt.spirv under {tmp_path}"
    assert any("spirv_fill_loop" in f.name for f in spirv_files), [f.name for f in spirv_files]
