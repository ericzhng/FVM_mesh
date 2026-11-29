"""Cross-language check: Python writes meshes, the C++ header reads them and re-derives values."""

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from fvm_mesh.core import decompose, partition_mesh, save_mesh, structured_box

from .conftest import gmsh_box_mesh

ROOT = Path(__file__).resolve().parents[2] / "cpp"
CXX = shutil.which("g++") or shutil.which("clang++")
# Resolve executables to absolute paths at import: on Windows, once gmsh has run in-process,
# subprocess can no longer find programs by bare name (PATH itself is unchanged).
MPIEXEC = shutil.which("mpiexec")
pytestmark = pytest.mark.skipif(CXX is None, reason="no C++ compiler")


def _compile(tmp_path_factory, name, extra):
    out = tmp_path_factory.mktemp("cpp") / name
    cmd = [CXX, "-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror", f"-I{ROOT / 'include'}",
           str(ROOT / "tests" / "test_reader.cpp"), "-o", str(out), *extra]  # fmt: skip
    if sys.platform == "win32":
        cmd.insert(1, "-static")  # no dependency on the mingw runtime DLLs
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return out if r.returncode == 0 else (None, r.stderr)


@pytest.fixture(scope="module")
def plain_exe(tmp_path_factory):
    exe = _compile(tmp_path_factory, "plain", [])
    assert not isinstance(exe, tuple), exe[1]
    return exe


@pytest.fixture(scope="module")
def zlib_exe(tmp_path_factory):
    exe = _compile(tmp_path_factory, "zlib", ["-DFVM_MESH_USE_ZLIB", "-lz"])
    if isinstance(exe, tuple):
        pytest.skip("zlib not available for the C++ compiler")
    return exe


def expected(m):
    ni = m.n_internal_faces
    n = m.n_owned_cells
    v = {
        "dim": m.dim, "n_nodes": m.n_nodes, "n_cells": m.n_cells, "n_faces": m.n_faces,
        "n_internal_faces": ni, "sum_volume": m.cell_volumes[:n].sum(),
        "sum_area": m.face_areas.sum(), "sum_weights": m.face_weights.sum(),
        "sum_sfx": m.face_sf[:, 0].sum(), "sum_owner": float(m.owner.astype(np.int64).sum()),
        "sum_neighbour": float(m.neighbour.astype(np.int64).sum()),
        "sum_face_node_ids": float(m.face_nodes.indices.astype(np.int64).sum()),
        "n_patches": len(m.patches),
    }  # fmt: skip
    v["sum_abs_shift"] = (
        0.0 if m.face_shift is None else float(np.abs(m.face_shift).sum())
    )
    v["n_periodic_pairs"] = len(m.periodic)
    v["n_periodic_faces"] = sum(q.n_faces for q in m.periodic)
    v["sum_abs_offset"] = sum(abs(x) for q in m.periodic for x in q.offset)
    for p in m.patches:
        v[f"patch_size.{p.name}"] = p.size
        v[f"patch_start.{p.name}"] = p.start
    for k, ids in m.cell_zones.items():
        v[f"zone.{k}"] = ids.size
    if m.partition:
        q = m.partition
        v.update(
            rank=q.rank, n_ranks=q.n_ranks, n_owned=q.n_owned_cells, n_inner=q.n_inner_cells,
            n_halo=m.n_halo_cells, n_neighbors=q.comm.neighbor_ranks.size,
            sum_cell_gid=float(q.cell_gid.sum()), sum_send=float(q.comm.send.indices.astype(np.int64).sum()),
            sum_recv=float(q.comm.recv.indices.astype(np.int64).sum()),
            n_interface_ranks=q.interface_ranks.size,
        )  # fmt: skip
    return v


def run(exe, mesh, tmp_path, compress):
    f = tmp_path / "m.npz"
    save_mesh(mesh, f, compress=compress)
    e = tmp_path / "e.txt"
    e.write_text("\n".join(f"{k} {float(x)!r}" for k, x in expected(mesh).items()))
    return subprocess.run(
        [str(exe), str(f), str(e)], capture_output=True, text=True, check=False
    )


@pytest.mark.parametrize("dims", [(5, 4), (3, 3, 3)])
def test_global_and_local_meshes_stored(plain_exe, tmp_path, dims):
    m = structured_box(dims)
    for mesh in [m, *decompose(m, partition_mesh(m, 3, "rcb"), n_halo_layers=2)]:
        r = run(plain_exe, mesh, tmp_path, compress=False)
        assert r.returncode == 0, r.stdout + r.stderr


def test_periodic_meshes(plain_exe, tmp_path):
    m = structured_box((6, 5, 4), lengths=(2.0, 1.0, 1.5), periodic=(True, False, True))
    assert m.periodic and m.face_shift is not None
    for mesh in [m, *decompose(m, partition_mesh(m, 3, "rcb"), n_halo_layers=2)]:
        r = run(plain_exe, mesh, tmp_path, compress=False)
        assert r.returncode == 0, r.stdout + r.stderr


def test_compressed_files_with_zlib(zlib_exe, tmp_path):
    m = structured_box((4, 4, 3))
    for mesh in [m, *decompose(m, partition_mesh(m, 4, "morton"))]:
        r = run(zlib_exe, mesh, tmp_path, compress=True)
        assert r.returncode == 0, r.stdout + r.stderr


def test_compressed_without_zlib_gives_clear_error(plain_exe, tmp_path):
    r = run(plain_exe, structured_box((3, 3)), tmp_path, compress=True)
    assert r.returncode == 1 and "compress=False" in r.stderr


def test_unstructured_zones_and_patches(plain_exe, tmp_path):
    from fvm_mesh.core import read_gmsh

    m = read_gmsh(gmsh_box_mesh(tmp_path / "a.msh", "tet"))
    assert m.cell_zones
    r = run(plain_exe, m, tmp_path, compress=False)
    assert r.returncode == 0, r.stdout + r.stderr


def test_corrupt_and_missing_files(plain_exe, tmp_path):
    (tmp_path / "bad.npz").write_bytes(b"not a zip at all, definitely not")
    (tmp_path / "e.txt").write_text("dim 2")
    r = subprocess.run(
        [str(plain_exe), str(tmp_path / "bad.npz"), str(tmp_path / "e.txt")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 1 and "zip" in r.stderr
    r = subprocess.run(
        [str(plain_exe), str(tmp_path / "nope.npz"), str(tmp_path / "e.txt")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 1 and "cannot open" in r.stderr
    # truncated archive
    good = tmp_path / "g.npz"
    save_mesh(structured_box((3, 3)), good, compress=False)
    data = good.read_bytes()
    (tmp_path / "cut.npz").write_bytes(data[: len(data) // 2])
    r = subprocess.run(
        [str(plain_exe), str(tmp_path / "cut.npz"), str(tmp_path / "e.txt")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 1


def _mpi_cxx_command(out):
    """Compile command for the MPI example, or None if no MPI C++ toolchain is found."""
    import os

    src = str(ROOT / "examples" / "halo_mpi.cpp")
    common = [
        "-std=c++17",
        "-O1",
        "-Wall",
        "-Wextra",
        f"-I{ROOT / 'include'}",
        src,
        "-o",
        str(out),
    ]
    mpicxx = shutil.which("mpicxx") or shutil.which("mpic++")
    if mpicxx:
        return [mpicxx, *common]
    inc, lib = os.environ.get("MSMPI_INC"), os.environ.get("MSMPI_LIB64")
    if CXX and inc and lib and (Path(lib) / "msmpi.lib").exists():
        return [
            CXX,
            *common,
            f"-I{inc}",
            str(Path(lib) / "msmpi.lib"),
            "-static-libgcc",
            "-static-libstdc++",
        ]
    return None


@pytest.mark.skipif(MPIEXEC is None, reason="needs mpiexec")
def test_cpp_ranks_exchange_halos_from_python_files(tmp_path):
    exe = tmp_path / ("halo_mpi.exe" if sys.platform == "win32" else "halo_mpi")
    cmd = _mpi_cxx_command(exe)
    if cmd is None:
        pytest.skip("no MPI C++ compiler (mpicxx or MS-MPI SDK)")
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr

    from fvm_mesh.core import save_decomposition

    m = structured_box((12, 9, 6), lengths=(2, 1, 1))
    save_decomposition(
        decompose(m, partition_mesh(m, 4, "rcb"), n_halo_layers=2),
        str(tmp_path / "case"),
        compress=False,
    )
    r = subprocess.run(
        [MPIEXEC, "-n", "4", str(exe), str(tmp_path / "case")],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.count("CPP_RANK_OK") == 4 and "total_volume=2" in r.stdout


def test_reader_survives_corrupted_files(plain_exe, tmp_path):
    """Mini fuzz run (the full one is cpp/tests/fuzz_reader.py)."""
    import random

    m = structured_box((3, 3, 2))
    loc = decompose(m, partition_mesh(m, 2, "rcb"))[0]
    save_mesh(loc, tmp_path / "a.npz", compress=False)
    data = (tmp_path / "a.npz").read_bytes()
    (tmp_path / "e.txt").write_text("dim 3\n")
    rng = random.Random(3)
    for i in range(120):
        b = bytearray(data)
        if i % 4 == 0:
            b = b[: rng.randrange(len(b))]
        else:
            for _ in range(rng.randrange(1, 40)):
                b[rng.randrange(len(b))] = rng.randrange(256)
        (tmp_path / "f.npz").write_bytes(bytes(b))
        r = subprocess.run([str(plain_exe), str(tmp_path / "f.npz"), str(tmp_path / "e.txt")],
                           capture_output=True, text=True, errors="replace", timeout=30, check=False)  # fmt: skip
        assert r.returncode in (0, 1), (
            f"crash (rc={r.returncode}) on corrupted file #{i}"
        )
