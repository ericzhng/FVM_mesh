import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from fvm_mesh.core import (
    Csr,
    ParallelVtkWriter,
    build_mesh,
    decompose,
    partition_mesh,
    read_gmsh,
    run_ranks,
    structured_box,
    write_vtu,
)  # fmt: skip
from fvm_mesh.core.comm import SerialComm, distribute_mesh

from .conftest import gmsh_box_mesh

MPIEXEC = shutil.which("mpiexec")  # absolute path, see test_cpp.py


def phi(x):
    return np.sin(x[:, 0]) + 0.3 * x[:, 1] ** 2 + x[:, 2]


def hex_pyramid():
    nodes = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
         [0.5, 0.5, 2.0]], float)  # fmt: skip
    return build_mesh(
        nodes,
        Csr.from_lists([[0, 1, 2, 3, 4, 5, 6, 7], [4, 5, 6, 7, 8]]),
        np.array([5, 7]),
    )


# ------------------------------------------------------------------------------------- VTK
vtk = pytest.importorskip("vtk")
from vtk.util.numpy_support import vtk_to_numpy


def read_vtk(path):
    path = str(path)
    r = (
        vtk.vtkXMLPUnstructuredGridReader()
        if path.endswith(".pvtu")
        else vtk.vtkXMLUnstructuredGridReader()
    )
    r.SetFileName(path)
    r.Update()
    return r.GetOutput()


def cell_sizes(grid, dim):
    f = vtk.vtkCellSizeFilter()
    f.SetInputData(grid)
    f.ComputeVolumeOn()
    f.ComputeAreaOn()
    f.Update()
    return vtk_to_numpy(
        f.GetOutput().GetCellData().GetArray("Volume" if dim == 3 else "Area")
    )


def invalid_cells(grid):
    v = vtk.vtkCellValidator()
    v.SetInputData(grid)
    v.Update()
    return int(
        np.count_nonzero(
            vtk_to_numpy(v.GetOutput().GetCellData().GetArray("ValidityState"))
        )
    )


def case(name, tmp_path):
    if name == "quad":
        return structured_box((5, 4))
    if name == "hex":
        return structured_box((3, 3, 3), lengths=(1, 2, 3))
    if name == "periodic":
        return structured_box((4, 4, 3), periodic=(True, False, True))
    if name == "hex+pyramid":
        return hex_pyramid()
    kind = {"tet": "tet", "prism": "prism", "tri+quad": "mixed"}[name]
    return read_gmsh(gmsh_box_mesh(tmp_path / f"{name}.msh", kind, 0.3))


@pytest.mark.parametrize(
    "name", ["quad", "hex", "periodic", "tet", "prism", "tri+quad", "hex+pyramid"]
)
@pytest.mark.parametrize("binary", [True, False])
def test_vtu_is_valid_and_matches_the_mesh(tmp_path, name, binary):
    mesh = case(name, tmp_path)
    write_vtu(
        tmp_path / "a.vtu",
        mesh,
        {"vol": mesh.cell_volumes, "id": np.arange(mesh.n_cells, dtype=np.int32)},
        binary=binary,
    )
    g = read_vtk(tmp_path / "a.vtu")
    assert g.GetNumberOfCells() == mesh.n_cells
    assert invalid_cells(g) == 0  # catches wrong node ordering of any cell type
    assert np.allclose(
        cell_sizes(g, mesh.dim), mesh.cell_volumes, rtol=1e-12, atol=1e-14
    )
    cd = g.GetCellData()
    assert np.allclose(vtk_to_numpy(cd.GetArray("vol")), mesh.cell_volumes)
    assert np.array_equal(vtk_to_numpy(cd.GetArray("id")), np.arange(mesh.n_cells))
    assert cd.GetArray("id").GetDataType() == vtk.VTK_INT


def test_vector_tensor_and_dtypes(tmp_path):
    m = structured_box((4, 3, 2))
    rng = np.random.default_rng(1)
    U, T = (
        rng.normal(size=(m.n_cells, 3)),
        rng.normal(size=(m.n_cells, 3, 3)).astype(np.float32),
    )
    node_f = m.nodes[:, 0] + 2 * m.nodes[:, 1]
    write_vtu(
        tmp_path / "v.vtu",
        m,
        {"U": U, "T": T, "flag": (m.cell_volumes > 0).astype(np.uint8)},
        {"xy": node_f},
    )
    g = read_vtk(tmp_path / "v.vtu")
    cd = g.GetCellData()
    assert (
        cd.GetArray("U").GetNumberOfComponents() == 3
        and cd.GetArray("T").GetNumberOfComponents() == 9
    )
    assert np.allclose(vtk_to_numpy(cd.GetArray("U")), U)
    assert np.array_equal(vtk_to_numpy(cd.GetArray("T")).reshape(-1, 3, 3), T)
    assert cd.GetArray("T").GetDataType() == vtk.VTK_FLOAT
    xy = vtk_to_numpy(g.GetPointData().GetArray("xy"))
    pts = vtk_to_numpy(g.GetPoints().GetData())
    assert np.allclose(
        xy, pts[:, 0] + 2 * pts[:, 1]
    )  # point data follows the node renumbering


def test_owned_cells_only_and_partition_arrays(tmp_path):
    m = structured_box((8, 6))
    L = decompose(m, partition_mesh(m, 3, "rcb"), n_halo_layers=2)
    total, seen = 0.0, []
    for x in L:
        write_vtu(
            tmp_path / f"r{x.partition.rank}.vtu", x, {"p": phi_2d(x.cell_centers)}
        )
        g = read_vtk(tmp_path / f"r{x.partition.rank}.vtu")
        assert (
            g.GetNumberOfCells() == x.n_owned_cells < x.n_cells
        )  # halo cells are not drawn
        cd = g.GetCellData()
        assert set(vtk_to_numpy(cd.GetArray("rank"))) == {x.partition.rank}
        gid = vtk_to_numpy(cd.GetArray("global_cell_id"))
        assert np.array_equal(gid, x.partition.cell_gid[: x.n_owned_cells])
        seen.append(gid)
        total += cell_sizes(g, 2).sum()
    assert total == pytest.approx(m.cell_volumes.sum())
    assert np.array_equal(np.sort(np.concatenate(seen)), np.arange(m.n_cells))


def phi_2d(x):
    return np.sin(x[:, 0]) + 0.3 * x[:, 1] ** 2


def test_write_vtu_errors(tmp_path):
    m = structured_box((3, 3))
    with pytest.raises(ValueError, match="rows"):
        write_vtu(tmp_path / "a.vtu", m, {"p": np.zeros(2)})
    with pytest.raises(TypeError, match="dtype"):
        write_vtu(
            tmp_path / "a.vtu", m, {"p": np.zeros(m.n_cells, dtype=np.complex128)}
        )
    with pytest.raises(ValueError, match="rows"):
        write_vtu(tmp_path / "a.vtu", m, point_data={"p": np.zeros(3)})


def test_parallel_writer_pvtu_and_pvd(tmp_path):
    gm = structured_box((9, 7, 5))

    def fn(c):
        m = distribute_mesh(
            gm if c.rank == 0 else None, c, n_halo_layers=1, method="rcb"
        )
        w = ParallelVtkWriter(m, c, tmp_path / "out", "case")
        names = [
            w.write(0.5 * k, {"p": phi(m.cell_centers) * (k + 1)}) for k in range(2)
        ]
        return names

    res = run_ranks(4, fn)
    assert all(r == ["case_000000.pvtu", "case_000001.pvtu"] for r in res)
    out = tmp_path / "out"
    assert len(list(out.glob("case_*_r*.vtu"))) == 8
    for k in range(2):
        g = read_vtk(out / f"case_{k:06d}.pvtu")
        assert g.GetNumberOfCells() == gm.n_cells
        assert invalid_cells(g) == 0
        assert cell_sizes(g, 3).sum() == pytest.approx(gm.cell_volumes.sum())
        cd = g.GetCellData()
        gid = vtk_to_numpy(cd.GetArray("global_cell_id"))
        assert np.allclose(
            vtk_to_numpy(cd.GetArray("p")), phi(gm.cell_centers)[gid] * (k + 1)
        )
        assert set(vtk_to_numpy(cd.GetArray("rank"))) == {0, 1, 2, 3}
    pvd = ET.parse(out / "case.pvd").getroot()
    sets = pvd.find("Collection").findall("DataSet")
    assert [float(d.get("timestep")) for d in sets] == [0.0, 0.5]
    assert [d.get("file") for d in sets] == ["case_000000.pvtu", "case_000001.pvtu"]


def test_parallel_writer_serial_mesh_writes_single_vtu(tmp_path):
    m = structured_box((4, 4))
    w = ParallelVtkWriter(m, SerialComm(), tmp_path, "s")
    assert w.write(0.0, {"p": phi_2d(m.cell_centers)}) == "s_000000_r0.vtu"
    assert read_vtk(tmp_path / "s_000000_r0.vtu").GetNumberOfCells() == 16
    assert not list(tmp_path.glob("*.pvtu"))


# ------------------------------------------------------------------------------ real MPI
@pytest.mark.skipif(MPIEXEC is None, reason="needs mpiexec")
def test_real_mpi_output(tmp_path):
    pytest.importorskip("mpi4py")
    driver = Path(__file__).with_name("mpi_output_driver.py")
    r = subprocess.run([MPIEXEC, "-n", "4", sys.executable, str(driver), str(tmp_path)],
                       capture_output=True, text=True, timeout=300, check=False)  # fmt: skip
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.count("OUTPUT_RANK_OK") == 4
    g = read_vtk(tmp_path / "vtk" / "run_000001.pvtu")
    assert g.GetNumberOfCells() == 12 * 9 * 6 and invalid_cells(g) == 0
