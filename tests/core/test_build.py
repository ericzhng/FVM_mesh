import numpy as np
import pytest

from fvm_mesh.core import Csr, build_mesh, check_mesh, structured_box


def test_structured_geometry(box):
    m = box
    assert check_mesh(m).ok
    lengths = np.ptp(m.nodes[:, : m.dim], axis=0)
    assert m.cell_volumes.sum() == pytest.approx(lengths.prod())
    assert m.n_internal_faces + m.n_boundary_faces == m.n_faces
    assert [p.name for p in m.patches] == [
        "xmin",
        "xmax",
        "ymin",
        "ymax",
        "zmin",
        "zmax",
    ][: 2 * m.dim]
    # boundary area equals the box surface
    area = m.face_areas[m.n_internal_faces :].sum()
    if m.dim == 2:
        expect = 2 * lengths.sum()
    else:
        expect = 2 * (
            lengths[0] * lengths[1] + lengths[1] * lengths[2] + lengths[0] * lengths[2]
        )
    assert area == pytest.approx(expect)
    assert m.face_non_orthogonality.max() == pytest.approx(0.0, abs=1e-6)


def test_patch_normals_point_outwards(box):
    m = box
    for p in m.patches:
        axis = {"x": 0, "y": 1, "z": 2}[p.name[0]]
        sign = 1.0 if p.name.endswith("max") else -1.0
        n = m.face_normals[p.faces]
        assert np.allclose(n[:, axis], sign)


def test_cell_cells_symmetry(box):
    cc = box.cell_cells
    pairs = {(c, int(n)) for c in range(box.n_cells) for n in cc[c]}
    assert all((b, a) in pairs for a, b in pairs)
    assert len(pairs) == 2 * box.n_internal_faces


def test_triangle_quad_mix_and_clockwise_input():
    # two triangles + one quad, one triangle given clockwise
    nodes = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0], [2, 1, 0]], float
    )
    cells = Csr.from_lists([[0, 1, 2], [0, 3, 2], [1, 4, 5, 2]])  # second is clockwise
    m = build_mesh(nodes, cells, np.array([2, 2, 3]))
    assert check_mesh(m).ok
    assert m.cell_volumes.sum() == pytest.approx(2.0)
    assert (m.cell_volumes > 0).all()
    assert m.patches[0].name == "defaultFaces"


def test_non_manifold_rejected():
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0.5, -1, 0]], float)
    cells = Csr.from_lists([[0, 1, 2], [1, 3, 2], [0, 1, 4], [0, 1, 4]])
    with pytest.raises(ValueError, match="non-manifold"):
        build_mesh(nodes, cells, np.full(4, 2))


def test_mixed_dimension_rejected():
    nodes = np.zeros((7, 3))
    cells = Csr.from_lists([[0, 1, 2], [0, 1, 2, 3]])
    with pytest.raises(ValueError):
        build_mesh(nodes, cells, np.array([2, 4]))


def test_check_mesh_detects_corruption(box):
    m = structured_box((3, 3))
    m.owner[0], m.neighbour[0] = m.neighbour[0], m.owner[0]
    assert not check_mesh(m).ok
    m = structured_box((3, 3))
    m.face_sf[2] *= -1
    m._compute_interpolation()
    assert not check_mesh(m).ok


def test_skewed_quad_geometry():
    # a single trapezoid: area (1+2)/2*1 = 1.5, centroid x from composition
    nodes = np.array([[0, 0, 0], [2, 0, 0], [1.5, 1, 0], [0.5, 1, 0]], float)
    m = build_mesh(nodes, Csr.from_lists([[0, 1, 2, 3]]), np.array([3]))
    assert m.cell_volumes[0] == pytest.approx(1.5)
    assert m.cell_centers[0, 0] == pytest.approx(1.0)
    assert m.cell_centers[0, 1] == pytest.approx(
        4.0 / 9.0
    )  # trapezoid: h(a+2b)/(3(a+b))


def test_hex_pyramid_mixed_3d():
    # unit cube (hex) with a pyramid on its top face: conforming, one interior face
    nodes = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
         [0.5, 0.5, 2.0]], float)  # fmt: skip
    cells = Csr.from_lists([[0, 1, 2, 3, 4, 5, 6, 7], [4, 5, 6, 7, 8]])
    m = build_mesh(nodes, cells, np.array([5, 7]))
    rep = check_mesh(m, closure_tol=1e-12)
    assert rep.ok, rep
    assert m.n_internal_faces == 1
    assert m.cell_volumes == pytest.approx([1.0, 1.0 / 3.0])
    assert m.cell_centers[1, 2] == pytest.approx(
        1.25
    )  # pyramid centroid: 1/4 of height


@pytest.mark.skipif(
    __import__("sys").platform != "win32", reason="Windows-only gmsh PATH bug"
)
def test_read_gmsh_does_not_corrupt_process_path(tmp_path):
    import subprocess

    from fvm_mesh.core import read_gmsh
    from fvm_mesh.core._winenv import _get_win32_path

    from .conftest import gmsh_box_mesh

    path = gmsh_box_mesh(tmp_path / "a.msh", "tet")
    before = _get_win32_path()
    read_gmsh(path)
    assert _get_win32_path() == before
    # programs are still found by bare name
    assert (
        subprocess.run(["where", "python"], capture_output=True, check=False).returncode
        == 0
    )
