import numpy as np
import pytest

from fvm_mesh.core import (
    check_decomposition,
    check_mesh,
    decompose,
    load_mesh,
    make_periodic,
    ops,
    partition_mesh,
    read_gmsh,
    save_mesh,
    structured_box,
)  # fmt: skip

from .conftest import gmsh_box_mesh
from .test_parallel import exchange, green_gauss


def test_merge_counts_and_patches():
    base = structured_box((8, 6))
    m = structured_box((8, 6), periodic=(True, False))
    assert check_mesh(m).ok
    assert [p.name for p in m.patches] == ["ymin", "ymax"]
    assert m.n_internal_faces == base.n_internal_faces + 6
    assert m.n_faces == base.n_faces - 6
    assert m.periodic_faces.size == 6 and m.periodic[0].name_a == "xmin"
    assert m.cell_volumes.sum() == pytest.approx(1.0)
    assert np.all(m.cell_faces.counts == 4)  # every cell has four neighbours/faces in x


@pytest.mark.parametrize("dim", [2, 3])
def test_fully_periodic_has_no_boundary(dim):
    m = structured_box((5,) * dim, periodic=(True,) * dim)
    rep = check_mesh(m)
    assert rep.ok, rep
    assert m.n_boundary_faces == 0 and m.patches == []
    assert m.n_faces == dim * m.n_cells  # each cell owns `dim` faces on a torus
    assert rep.stats["max_cell_closure_error"] < 1e-14


def test_periodic_geometry_uses_images():
    L = 2.0
    m = structured_box((10, 4), lengths=(L, 1.0), periodic=(True, False))
    h = L / 10
    ni = m.n_internal_faces
    # all internal faces connect neighbouring cells: |d| equals the cell spacing, never L
    xfaces = np.abs(m.face_normals[:ni, 0]) > 0.5
    assert np.allclose(
        np.linalg.norm(m.face_d[:ni][xfaces], axis=1), h
    )  # includes the wrap faces
    assert np.allclose(np.linalg.norm(m.face_d[:ni][~xfaces], axis=1), 1.0 / 4)
    assert np.allclose(m.face_weights[:ni], 0.5)
    assert np.allclose(m.face_non_orthogonality[:ni], 0.0, atol=1e-6)
    wrap = m.periodic_faces
    assert np.allclose(np.abs(m.face_shift[wrap, 0]), L) and np.allclose(
        m.face_shift[wrap, 1:], 0
    )
    # wrap faces sit on a domain boundary plane (x = 0 or x = L)
    assert np.all(
        np.isclose(m.face_centers[wrap, 0], 0.0)
        | np.isclose(m.face_centers[wrap, 0], L)
    )


def test_periodic_gradient_converges_second_order():
    def err(n):
        m = structured_box((n, 4), lengths=(1.0, 1.0), periodic=(True, False))

        def u(x):
            return np.sin(2 * np.pi * x[:, 0])

        dm = m.to_device("numpy")
        g = ops.gradient(dm, u(m.cell_centers), u(m.face_centers[m.n_internal_faces :]))
        exact = 2 * np.pi * np.cos(2 * np.pi * m.cell_centers[:, 0])
        return np.abs(g[:, 0] - exact).max()

    e1, e2, e3 = err(16), err(32), err(64)
    assert (
        e1 / e2 > 3.7 and e2 / e3 > 3.9
    )  # second order, including the wrap-around cells


def periodic_phi(x):
    out = np.sin(2 * np.pi * x[:, 0]) + np.cos(4 * np.pi * x[:, 1])
    return out + np.sin(2 * np.pi * x[:, 2]) if x.shape[1] > 2 else out


@pytest.mark.parametrize("dims", [(9, 6), (5, 4, 4)])
def test_parallel_periodic_matches_serial(dims):
    m = structured_box(dims, periodic=(True,) * len(dims))
    ref = green_gauss(m, periodic_phi(m.cell_centers), periodic_phi)
    for layers in (1, 2):
        L = decompose(m, partition_mesh(m, 4, "rcb"), n_halo_layers=layers)
        assert check_decomposition(L, m).ok
        data = [periodic_phi(x.cell_centers) for x in L]
        for x, d in zip(L, data):
            assert check_mesh(x).ok
            d[x.n_owned_cells :] = np.nan
        exchange(L, data)
        for x, d in zip(L, data):
            n = x.n_owned_cells
            g = green_gauss(x, d, periodic_phi)[:n]
            assert np.allclose(g, ref[x.partition.cell_gid[:n]], atol=1e-12)
            assert (
                x.face_shift is not None and x.face_shift.shape[0] == x.n_internal_faces
            )


def test_periodic_partial_direction_with_walls_in_parallel():
    m = structured_box((8, 6), periodic=(True, False))
    L = decompose(m, partition_mesh(m, 3, "morton"))
    assert check_decomposition(L, m).ok and all(check_mesh(x).ok for x in L)
    assert sum(int(x.periodic_faces.size) for x in L) >= m.periodic_faces.size


def test_serialization_roundtrip(tmp_path):
    m = structured_box((6, 5), periodic=(True, False))
    f = tmp_path / "p.npz"
    for mesh in [m, *decompose(m, partition_mesh(m, 2, "rcb"))]:
        save_mesh(mesh, f)
        r = load_mesh(f)
        assert np.array_equal(r.face_shift, mesh.face_shift)
        assert [(p.name_a, p.name_b, p.offset, p.n_faces) for p in r.periodic] == [
            (p.name_a, p.name_b, p.offset, p.n_faces) for p in mesh.periodic
        ]
        assert np.array_equal(r.face_d, mesh.face_d)
    save_mesh(structured_box((3, 3)), f)
    assert load_mesh(f).face_shift is None


def test_device_view_exposes_shift():
    m = structured_box((5, 4), periodic=(True, False))
    assert np.array_equal(m.to_device("numpy").face_shift, m.face_shift)
    assert structured_box((3, 3)).to_device("numpy").face_shift is None


def test_errors():
    m = structured_box((6, 4))
    with pytest.raises(ValueError, match="one-to-one"):
        make_periodic(m, [("xmin", "xmax", (0.5, 0.0, 0.0))])  # wrong offset
    with pytest.raises(ValueError, match="same number"):
        make_periodic(m, [("xmin", "ymin")])
    with pytest.raises(ValueError, match="itself"):
        make_periodic(m, [("xmin", "xmin")])
    with pytest.raises(KeyError):
        make_periodic(m, [("xmin", "nope")])
    with pytest.raises(ValueError, match="one cell wide"):
        structured_box((1, 4), periodic=(True, False))
    with pytest.raises(ValueError, match="global"):
        make_periodic(decompose(m, partition_mesh(m, 2, "rcb"))[0], [("ymin", "ymax")])
    mp = structured_box((6, 4), periodic=(True, False))
    with pytest.raises(NotImplementedError, match="periodic"):
        decompose(mp, partition_mesh(mp, 2, "rcb"), halo_type="node")


def test_two_cell_wide_periodic_direction_is_allowed():
    m = structured_box((2, 3), periodic=(True, False))
    rep = check_mesh(m)
    assert rep.ok, rep
    assert m.cell_cells.counts.min() >= 2


def test_gmsh_periodic_triangles(tmp_path):
    m0 = read_gmsh(gmsh_box_mesh(tmp_path / "p.msh", "periodic2d", 0.2))
    assert {p.name for p in m0.patches} == {"bottom", "right", "top", "left"}
    m = make_periodic(m0, [("left", "right")])  # offset inferred from the patches
    rep = check_mesh(m)
    assert rep.ok, rep
    assert np.allclose(m.periodic[0].offset, (2.0, 0.0, 0.0))
    assert m.n_internal_faces == m0.n_internal_faces + m0.patch("left").size
    assert m.cell_volumes.sum() == pytest.approx(2.0)

    def f(x):  # period 2 in x
        return np.sin(np.pi * x[:, 0]) + 0.0 * x[:, 1]

    L = decompose(m, partition_mesh(m, 4, "rcb"))
    assert check_decomposition(L, m).ok
    ref = green_gauss(m, f(m.cell_centers), f)
    data = [f(x.cell_centers) for x in L]
    exchange(L, data)
    for x, d in zip(L, data):
        n = x.n_owned_cells
        assert np.allclose(
            green_gauss(x, d, f)[:n], ref[x.partition.cell_gid[:n]], atol=1e-11
        )
