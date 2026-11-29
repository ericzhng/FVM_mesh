import numpy as np
import pytest

from fvm_mesh.core import (
    check_decomposition,
    check_mesh,
    decompose,
    load_mesh,
    partition_mesh,
    save_mesh,
    structured_box,
)
from fvm_mesh.core.partition import partition_summary

from .conftest import gmsh_box_mesh


def green_gauss(mesh, phi_cells, phi_fun):
    """Green-Gauss gradient with linear face interpolation, exact boundary values."""
    ni = mesh.n_internal_faces
    phi_f = np.empty(mesh.n_faces)
    o, n, w = mesh.owner, mesh.neighbour, mesh.face_weights[:ni]
    phi_f[:ni] = w * phi_cells[o[:ni]] + (1 - w) * phi_cells[n]
    phi_f[ni:] = phi_fun(mesh.face_centers[ni:])
    contrib = phi_f[:, None] * mesh.face_sf
    g = np.zeros((mesh.n_cells, 3))
    np.add.at(g, o, contrib)
    np.add.at(g, n, -contrib[:ni])
    return g / mesh.cell_volumes[:, None]


def phi(x):
    return (
        np.sin(x[:, 0]) + 0.3 * x[:, 1] * x[:, 1] + (x[:, 2] if x.shape[1] > 2 else 0)
    )


def exchange(locals_, data):
    """Emulate the halo exchange described by the CommPlans."""
    for m, d in zip(locals_, data):
        p = m.partition
        for k, s in enumerate(p.comm.neighbor_ranks):
            src = locals_[int(s)]
            sd = data[int(s)]
            send = src.partition.comm.send_to(p.rank)
            d[p.comm.recv[k]] = sd[send]


@pytest.mark.parametrize("method", ["rcb", "morton"])
@pytest.mark.parametrize("n_parts", [2, 5])
@pytest.mark.parametrize("layers,htype", [(1, "face"), (2, "face"), (1, "node")])
def test_decomposition_consistent(box, method, n_parts, layers, htype):
    parts = partition_mesh(box, n_parts, method)
    L = decompose(box, parts, n_halo_layers=layers, halo_type=htype)
    rep = check_decomposition(L, box)
    assert rep.ok, rep
    for m in L:
        assert check_mesh(m).ok, check_mesh(m)
        p = m.partition
        assert (p.halo_layer <= layers).all()
        assert p.n_inner_cells <= p.n_owned_cells


def test_parallel_gradient_equals_serial(box):
    parts = partition_mesh(box, 4, "rcb")
    L = decompose(box, parts)
    ref = green_gauss(box, phi(box.cell_centers), phi)
    data = [phi(m.cell_centers) for m in L]
    # poison halos, then fill by exchange
    for m, d in zip(L, data):
        d[m.n_owned_cells :] = np.nan
    exchange(L, data)
    for m, d in zip(L, data):
        assert np.isfinite(d).all()
        assert np.allclose(d, phi(m.cell_centers))
        g = green_gauss(m, d, phi)
        n = m.n_owned_cells
        assert np.allclose(g[:n], ref[m.partition.cell_gid[:n]], atol=1e-12)


def test_single_part_has_no_halo(box):
    (m,) = decompose(box, np.zeros(box.n_cells, int))
    assert m.n_halo_cells == 0 and m.n_faces == box.n_faces
    assert m.partition.comm.neighbor_ranks.size == 0


def test_empty_partition_rejected(box):
    parts = np.zeros(box.n_cells, int)
    parts[0] = 2
    with pytest.raises(ValueError, match="empty"):
        decompose(box, parts)


def test_decompose_subset_of_ranks(box):
    parts = partition_mesh(box, 3, "morton")
    full = decompose(box, parts)
    one = decompose(box, parts, ranks=[1])[0]
    assert np.array_equal(one.partition.cell_gid, full[1].partition.cell_gid)
    assert np.array_equal(one.owner, full[1].owner)


def test_partition_weights_and_balance():
    m = structured_box((20, 20))
    w = np.where(m.cell_centers[:, 0] < 0.5, 3.0, 1.0)
    for method in ("rcb", "morton"):
        parts = partition_mesh(m, 4, method, cell_weights=w)
        load = np.bincount(parts, weights=w)
        assert load.max() / load.mean() < 1.1, (method, load)
    assert "imbalance" in partition_summary(parts, m)


def test_more_parts_than_expected_rcb_nonempty():
    m = structured_box((7, 3))
    for k in range(1, 22):
        parts = partition_mesh(m, k, "rcb")
        assert np.bincount(parts, minlength=k).min() > 0


def test_serialization_roundtrip(tmp_path, box):
    parts = partition_mesh(box, 3, "rcb")
    for m in [box, *decompose(box, parts)]:
        f = tmp_path / "m.npz"
        save_mesh(m, f)
        r = load_mesh(f)
        for name in (
            "nodes",
            "owner",
            "neighbour",
            "face_sf",
            "cell_volumes",
            "face_weights",
        ):
            assert np.array_equal(getattr(m, name), getattr(r, name)), name
        assert np.array_equal(m.face_nodes.indices, r.face_nodes.indices)
        assert [p.name for p in m.patches] == [p.name for p in r.patches]
        assert (m.partition is None) == (r.partition is None)
        if m.partition:
            assert np.array_equal(
                m.partition.comm.send.indices, r.partition.comm.send.indices
            )


@pytest.mark.parametrize("kind", ["tet", "prism"])
def test_unstructured_3d_gmsh(tmp_path, kind):
    from fvm_mesh.core import read_gmsh

    m = read_gmsh(gmsh_box_mesh(tmp_path / "a.msh", kind))
    rep = check_mesh(m)
    assert rep.ok, rep
    assert m.cell_volumes.sum() == pytest.approx(1.0)
    assert m.face_areas[m.n_internal_faces :].sum() == pytest.approx(6.0)
    assert "fluid" in m.cell_zones and m.cell_zones["fluid"].size == m.n_cells
    if kind == "tet":
        assert {p.name for p in m.patches} == {"inlet", "wall"}
        assert sum(p.size for p in m.patches) == m.n_boundary_faces
    L = decompose(m, partition_mesh(m, 4, "rcb"), n_halo_layers=2)
    assert check_decomposition(L, m).ok
    assert all(check_mesh(x).ok for x in L)
    ref = green_gauss(m, phi(m.cell_centers), phi)
    data = [phi(x.cell_centers) for x in L]
    exchange(L, data)
    for x, d in zip(L, data):
        n = x.n_owned_cells
        assert np.allclose(
            green_gauss(x, d, phi)[:n], ref[x.partition.cell_gid[:n]], atol=1e-10
        )


def test_mixed_2d_gmsh(tmp_path):
    from fvm_mesh.core import read_gmsh

    m = read_gmsh(gmsh_box_mesh(tmp_path / "b.msh", "mixed", 0.25))
    assert check_mesh(m).ok
    assert set(np.unique(m.cell_types)) <= {2, 3}
    assert m.cell_volumes.sum() == pytest.approx(2.0 - np.pi * 0.2**2, rel=2e-2)
    assert [p.name for p in m.patches] == ["walls"]


@pytest.mark.parametrize("method", ["rcb", "morton"])
def test_uniform_grid_is_perfectly_balanced(method):
    m = structured_box((16, 16))
    for k in (2, 4, 8, 16):
        assert (np.bincount(partition_mesh(m, k, method)) == 256 // k).all()
