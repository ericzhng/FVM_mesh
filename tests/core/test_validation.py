"""Error paths and validation: the checks must *detect* broken meshes, not just pass good ones."""

import importlib.util

import numpy as np
import pytest

from fvm_mesh.core import (
    Csr,
    build_mesh,
    check_decomposition,
    check_mesh,
    decompose,
    partition_mesh,
    structured_box,
)
from fvm_mesh.core.csr import as_index
from fvm_mesh.core.elements import get_element_type
from fvm_mesh.core.mesh import Patch


def fresh():
    return structured_box((4, 3))


# ------------------------------------------------------------------------------ check_mesh
def test_report_string_and_ok_flag():
    rep = check_mesh(fresh())
    assert (
        rep.ok and str(rep).startswith("mesh check: OK") and "max_skewness" in str(rep)
    )
    m = fresh()
    m.face_sf[2] *= -1
    m._compute_interpolation()
    bad = check_mesh(m)
    assert not bad.ok and "FAILED" in str(bad) and "error:" in str(bad)


def test_detects_inconsistent_owner_and_neighbour_arrays():
    m = fresh()
    m.owner = m.owner[:-1]
    assert any("owner array" in e for e in check_mesh(m).errors)
    m = fresh()
    m.neighbour[0] = m.n_cells + 5
    assert any("neighbour index" in e for e in check_mesh(m).errors)


def test_detects_patches_that_do_not_tile_the_boundary():
    m = fresh()
    m.patches[1].start += 1
    assert any("starts at" in e for e in check_mesh(m).errors)
    m = fresh()
    m.patches.pop()
    assert any("cover faces" in e for e in check_mesh(m).errors)


def test_detects_nonpositive_volume_and_unclosed_cells():
    m = fresh()
    m.cell_volumes[3] = -1.0
    assert any("non-positive volume" in e for e in check_mesh(m).errors)
    m = fresh()
    m.face_sf[0] *= 1.5  # a cell's face vectors no longer sum to zero
    assert any("not closed" in e for e in check_mesh(m).errors)


def test_warnings_for_untagged_faces_unused_nodes_and_poor_quality():
    nodes = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [9, 9, 0]], float
    )  # last node unused
    m = build_mesh(nodes, Csr.from_lists([[0, 1, 2, 3]]), np.array([3]))
    rep = check_mesh(m)
    assert rep.ok
    assert any("defaultFaces" in w for w in rep.warnings) and any(
        "unused nodes" in w for w in rep.warnings
    )

    # strongly sheared cells: large non-orthogonality / skewness are reported as warnings
    g = structured_box((6, 6))
    g.nodes[:, 0] += 3.0 * g.nodes[:, 1]
    sheared = build_mesh(
        g.nodes,
        g.cell_nodes,
        g.cell_types,
        boundary_tagger=lambda fc: np.full(len(fc), -1),
    )
    rep = check_mesh(sheared, max_non_orthogonality=10.0, max_skewness=0.01)
    assert rep.ok and any("non-orthogonality" in w for w in rep.warnings)
    assert rep.stats["max_non_orthogonality_deg"] > 10.0


def test_detects_periodic_bookkeeping_errors():
    m = structured_box((5, 4), periodic=(True, False))
    assert check_mesh(m).ok
    m.periodic[0].n_faces += 1
    assert any("periodic face count" in e for e in check_mesh(m).errors)
    m = structured_box((5, 4), periodic=(True, False))
    m.face_shift = m.face_shift[:-1]
    assert any("face_shift" in e for e in check_mesh(m).errors)


# ------------------------------------------------------------------------ check_decomposition
@pytest.fixture
def parts3():
    m = structured_box((8, 6))
    return m, decompose(m, partition_mesh(m, 3, "rcb"))


def test_decomposition_ok_and_detects_missing_rank(parts3):
    m, L = parts3
    assert check_decomposition(L, m).ok
    # a subset of the ranks is validated pairwise only (pairs with missing ranks are skipped)
    assert check_decomposition(L[:2]).ok
    rep = check_decomposition([L[0], L[0]])
    assert not rep.ok and "duplicate" in rep.errors[0]
    rep = check_decomposition(
        [m]
    )  # a mesh that was never decomposed: reported, not a crash
    assert not rep.ok and "decompose()" in rep.errors[0]


def test_decomposition_detects_wrong_send_lists_and_geometry(parts3):
    m, L = parts3
    send = L[0].partition.comm.send
    send.indices[:] = send.indices[::-1].copy()  # wrong cells (and order) are sent
    rep = check_decomposition(L)
    assert not rep.ok and any("does not match recv" in e for e in rep.errors)

    L = decompose(m, partition_mesh(m, 3, "rcb"))
    L[0].cell_centers[L[0].partition.comm.send[0]] += (
        1e-3  # the halo copy on rank 1 now differs
    )
    rep = check_decomposition(L)
    assert any("halo geometry" in e for e in rep.errors)


def test_decomposition_detects_interface_face_mismatch_and_wrong_volume(parts3):
    m, L = parts3
    p = L[0].partition
    lo = int(p.interface_offsets[0])
    p.face_gid[lo] += 1
    assert any("interface faces" in e for e in check_decomposition(L).errors)

    L = decompose(m, partition_mesh(m, 3, "rcb"))
    L[1].cell_volumes[0] *= 2
    assert any("volumes" in e for e in check_decomposition(L, m).errors)

    L = decompose(m, partition_mesh(m, 3, "rcb"))
    L[2].partition.cell_gid[0] = L[0].partition.cell_gid[0]  # a cell owned twice
    assert any("tile" in e for e in check_decomposition(L).errors)


# ---------------------------------------------------------------------------------- Mesh API
def test_mesh_accessors():
    m = fresh()
    assert m.patch("xmin").size == 3 and isinstance(m.patch("xmin"), Patch)
    with pytest.raises(KeyError, match="nope"):
        m.patch("nope")
    assert repr(m) == f"<Mesh 2D cells={m.n_cells} faces={m.n_faces}>"
    assert "patch 'xmin'" in m.summary() and "rank" not in m.summary()
    loc = decompose(m, partition_mesh(m, 2, "rcb"))[0]
    s = loc.summary()
    assert "rank 0/2" in s and "halo" in s
    assert loc.n_halo_cells == loc.n_cells - loc.n_owned_cells > 0
    assert m.n_boundary_faces == m.n_faces - m.n_internal_faces
    with pytest.raises(KeyError, match="not a neighbour"):
        loc.partition.comm.send_to(99)
    assert loc.partition.comm.recv_from(1).size > 0


def test_cell_cells_matches_adjacency_counts():
    m = structured_box((3, 3))
    cc = m.cell_cells
    assert cc.counts.tolist() == [2, 3, 2, 3, 4, 3, 2, 3, 2]
    assert sorted(cc[4].tolist()) == [1, 3, 5, 7]


# ----------------------------------------------------------------------------------- partition
def test_partition_argument_errors_and_trivial_cases():
    m = structured_box((5, 5))
    assert (partition_mesh(m, 1) == 0).all()
    with pytest.raises(ValueError, match="n_parts"):
        partition_mesh(m, 0)
    with pytest.raises(NotImplementedError, match="unknown partition method"):
        partition_mesh(m, 2, "bogus")
    with pytest.raises(ValueError, match="cell_weights"):
        partition_mesh(m, 2, "rcb", cell_weights=np.zeros(m.n_cells))
    with pytest.raises(ValueError, match="cell_weights"):
        partition_mesh(m, 2, "rcb", cell_weights=np.ones(3))
    assert np.array_equal(
        partition_mesh(m, 3, "hierarchical"), partition_mesh(m, 3, "rcb")
    )


def test_metis_reports_missing_dependency_clearly():
    if importlib.util.find_spec("pymetis") is not None:
        pytest.skip("pymetis is installed; the fallback path is not taken")
    m = structured_box((4, 4))
    with pytest.raises(ImportError, match="pymetis"):
        partition_mesh(m, 2, "metis")
    with pytest.warns(UserWarning, match="falling back"):
        assert partition_mesh(m, 2, "auto").max() == 1


# ---------------------------------------------------------------------------------- csr/elements
def test_csr_validation_and_helpers():
    c = Csr.from_lists([[1, 2], [], [3]])
    assert len(c) == 3 and c[0].tolist() == [1, 2] and c[1].size == 0
    assert c.counts.tolist() == [2, 0, 1] and c.row_ids.tolist() == [0, 0, 2]
    assert c.to_lists() == [[1, 2], [], [3]]
    d = c.copy()
    d.indices[0] = 99
    assert c.indices[0] == 1
    assert c.take([2, 0]).to_lists() == [[3], [1, 2]]
    with pytest.raises(ValueError, match="start at 0"):
        Csr(np.array([1, 2]), np.array([0]))
    with pytest.raises(ValueError, match="len\\(indices\\)"):
        Csr(np.array([0, 5]), np.array([0, 1]))
    assert as_index([1, 2, 3]).dtype == np.int32
    with pytest.raises(OverflowError):
        as_index(np.array([2**31]))


def test_element_registry_errors():
    assert get_element_type(5).name == "hexahedron" and get_element_type(7).n_nodes == 5
    with pytest.raises(NotImplementedError, match="not supported"):
        get_element_type(99)


def test_build_mesh_rejects_wrong_node_counts():
    nodes = np.zeros((5, 3))
    with pytest.raises(ValueError, match="must have 3 nodes"):
        build_mesh(nodes, Csr.from_lists([[0, 1, 2, 3]]), np.array([2]))


def test_metis_path_receives_vertex_weights_and_a_symmetric_graph(monkeypatch):
    """Regression for the old bug where cell weights were passed as target partition weights."""
    import sys
    import types

    seen = {}

    def part_graph(n_parts, xadj=None, adjncy=None, vweights=None, **kwargs):
        seen.update(
            n_parts=n_parts, xadj=xadj, adjncy=adjncy, vweights=vweights, extra=kwargs
        )
        return 0, [i % n_parts for i in range(len(xadj) - 1)]

    monkeypatch.setitem(
        sys.modules, "pymetis", types.SimpleNamespace(part_graph=part_graph)
    )
    m = structured_box((5, 4))
    w = np.linspace(1.0, 3.0, m.n_cells)
    parts = partition_mesh(m, 3, "metis", cell_weights=w)
    assert parts.dtype == np.int32 and parts.max() == 2

    assert seen["n_parts"] == 3 and not seen["extra"]  # no tpwgts-style arguments
    vw = np.asarray(seen["vweights"])
    assert (
        vw.shape == (m.n_cells,) and vw.min() >= 1 and np.all(np.diff(vw) >= 0)
    )  # monotone in w
    xadj, adjncy = np.asarray(seen["xadj"]), np.asarray(seen["adjncy"])
    assert (
        xadj.shape == (m.n_cells + 1,)
        and xadj[-1] == adjncy.size == 2 * m.n_internal_faces
    )
    edges = {
        (c, int(n)) for c in range(m.n_cells) for n in adjncy[xadj[c] : xadj[c + 1]]
    }
    assert all((b, a) in edges for a, b in edges)  # symmetric, METIS requires it

    seen.clear()
    partition_mesh(m, 2, "auto")  # "auto" picks METIS when it can be imported
    assert seen["n_parts"] == 2 and seen["vweights"] is None


def test_decompose_validates_the_partition_vector():
    m = structured_box((4, 4))
    with pytest.raises(ValueError, match="one entry per cell"):
        decompose(m, np.zeros(3, dtype=int))
    with pytest.raises(TypeError, match="integer"):
        decompose(m, np.zeros(m.n_cells))
    with pytest.raises(ValueError, match="negative"):
        decompose(m, np.full(m.n_cells, -1))
    local = decompose(m, partition_mesh(m, 2, "rcb"))[0]
    with pytest.raises(ValueError, match="already partitioned"):
        decompose(local, np.zeros(local.n_cells, dtype=int))
