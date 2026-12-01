import pathlib
import re

import numpy as np
import pytest

import quadrants as qd

from tests.helpers import test_utils

_N = 256


def _get_ptx_entries(tmp_path: pathlib.Path) -> dict[str, str]:
    """Map each `.entry` name in the PTX dumped under `tmp_path` to the directives between its parameter list and its
    body (`.maxntid`, `.minnctapersm`, `.maxnreg`)."""
    entries = {}
    for ptx_file in tmp_path.glob("*.ptx"):
        ptx = ptx_file.read_text(errors="replace")
        for match in re.finditer(r"\.entry\s+(\w+)\(.*?\)\s*(.*?)\{", ptx, re.S):
            entries[match.group(1)] = match.group(2)
    return entries


@test_utils.test(arch=[qd.cuda], offline_cache=False)
def test_loop_config_max_registers_cuda_ptx(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("QD_DUMP_IR", "1")
    qd.lang.impl.current_cfg().debug_dump_path = str(tmp_path)

    @qd.kernel
    def two_loops(a: qd.types.ndarray(dtype=qd.i32, ndim=1), b: qd.types.ndarray(dtype=qd.i32, ndim=1)):
        qd.loop_config(name="capped_loop", block_dim=128, max_registers=32)
        for i in range(_N):
            a[i] = i * 3
        qd.loop_config(name="uncapped_loop", block_dim=128)
        for i in range(_N):
            b[i] = i + 7

    a = qd.ndarray(qd.i32, shape=(_N,))
    b = qd.ndarray(qd.i32, shape=(_N,))
    two_loops(a, b)
    qd.sync()

    entries = _get_ptx_entries(tmp_path)
    capped = [d for name, d in entries.items() if "capped_loop" in name and "uncapped_loop" not in name]
    uncapped = [d for name, d in entries.items() if "uncapped_loop" in name]
    assert len(capped) == 1 and len(uncapped) == 1, entries
    assert re.search(r"\.maxnreg\s+32\b", capped[0]), capped[0]
    assert ".minnctapersm" not in capped[0], capped[0]
    assert ".maxnreg" not in uncapped[0], uncapped[0]
    assert re.search(r"\.minnctapersm\s+2\b", uncapped[0]), uncapped[0]
    np.testing.assert_array_equal(a.to_numpy(), np.arange(_N, dtype=np.int32) * 3)
    np.testing.assert_array_equal(b.to_numpy(), np.arange(_N, dtype=np.int32) + 7)


@test_utils.test(arch=[qd.cuda], require=qd.extension.mesh, offline_cache=False)
def test_loop_config_max_registers_mesh_for_ptx(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("QD_DUMP_IR", "1")
    qd.lang.impl.current_cfg().debug_dump_path = str(tmp_path)
    mesh_builder = qd.lang.mesh._TetMesh()
    mesh_builder.verts.place({"t": qd.i32})
    model = mesh_builder.build(qd.Mesh.load_meta(str(pathlib.Path(__file__).parent / "ell.json")))

    @qd.kernel
    def vert_cell():
        qd.loop_config(max_registers=32)
        for v in model.verts:
            for j in range(v.cells.size):
                v.t += v.cells[j].id

    vert_cell()
    qd.sync()

    mesh_entries = [d for name, d in _get_ptx_entries(tmp_path).items() if "mesh_for" in name]
    assert len(mesh_entries) == 1, mesh_entries
    assert re.search(r"\.maxnreg\s+32\b", mesh_entries[0]), mesh_entries[0]
    assert ".minnctapersm" not in mesh_entries[0], mesh_entries[0]
    assert model.verts.t.to_numpy().sum() == 1104


@test_utils.test(arch=[qd.cuda])
def test_loop_config_max_registers_in_cache_key(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    # Two kernels that differ only in their register cap must not share a cached compilation: the second one is
    # compiled (and its PTX dumped) with its own cap.
    monkeypatch.setenv("QD_DUMP_IR", "1")
    qd.lang.impl.current_cfg().debug_dump_path = str(tmp_path)

    def make_kernel(max_registers):
        @qd.kernel
        def capped_fill(a: qd.types.ndarray(dtype=qd.i32, ndim=1)):
            qd.loop_config(max_registers=max_registers)
            for i in range(_N):
                a[i] = i

        return capped_fill

    a = qd.ndarray(qd.i32, shape=(_N,))
    for max_registers in (40, 48):
        make_kernel(max_registers)(a)
    qd.sync()

    directives = "\n".join(_get_ptx_entries(tmp_path).values())
    assert re.search(r"\.maxnreg\s+40\b", directives), directives
    assert re.search(r"\.maxnreg\s+48\b", directives), directives
    np.testing.assert_array_equal(a.to_numpy(), np.arange(_N, dtype=np.int32))


@test_utils.test()
def test_loop_config_max_registers_results():
    # Every backend accepts the cap; only CUDA applies it. A struct-for over a field and a range-for over an ndarray
    # both compute the same values with and without it.
    x = qd.field(qd.f32, shape=_N)

    @qd.kernel
    def fill(a: qd.types.ndarray(dtype=qd.f32, ndim=1)):
        qd.loop_config(max_registers=24)
        for i in x:
            x[i] = qd.sqrt(qd.cast(i, qd.f32)) + 1.0
        qd.loop_config(max_registers=255)
        for i in range(_N):
            a[i] = x[i] * 2.0

    a = qd.ndarray(qd.f32, shape=(_N,))
    fill(a)
    expected = (np.sqrt(np.arange(_N, dtype=np.float32)) + 1.0) * 2.0
    np.testing.assert_allclose(a.to_numpy(), expected, rtol=1e-6)


@pytest.mark.parametrize("max_registers", [0, 256, -1, True, 1.5, "64"])
@test_utils.test(arch=[qd.cpu])
def test_loop_config_max_registers_rejects_invalid(max_registers):
    @qd.kernel
    def invalid():
        qd.loop_config(max_registers=max_registers)
        for i in range(_N):
            pass

    with pytest.raises(ValueError, match="max_registers"):
        invalid()
