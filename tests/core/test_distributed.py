import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from fvm_mesh.core import (
    check_decomposition,
    check_mesh,
    decompose,
    read_gmsh,
    run_ranks,
    structured_box,
)  # fmt: skip
from fvm_mesh.core.distributed import (
    CellChunk,
    chunk_from_mesh,
    distribute_chunks,
    distributed_sfc_partition,
    structured_box_chunk,
)

from .conftest import gmsh_box_mesh
from .test_parallel import exchange, green_gauss, phi

MPIEXEC = shutil.which("mpiexec")  # absolute path, see test_cpp.py


def global_parts(L, n_cells):
    parts = np.full(n_cells, -1)
    for m in L:
        parts[m.partition.cell_gid[: m.n_owned_cells]] = m.partition.rank
    assert (parts >= 0).all()
    return parts


def run_box(shape, P, layers=1, lengths=None, **kw):
    return run_ranks(
        P,
        lambda c: distribute_chunks(
            structured_box_chunk(shape, c, lengths=lengths),
            c,
            n_halo_layers=layers,
            **kw,
        ),
    )


def same_geometry_as_serial(L, gm, layers):
    """Local meshes must agree with decompose() of the global mesh for the same partition."""
    ref = decompose(gm, global_parts(L, gm.n_cells), n_halo_layers=layers)
    for a, b in zip(L, ref):
        pa, pb = a.partition, b.partition
        assert np.array_equal(
            pa.cell_gid[: pa.n_owned_cells][
                np.argsort(pa.cell_gid[: pa.n_owned_cells])
            ],
            np.sort(pb.cell_gid[: pb.n_owned_cells]),
        )
        # same halo cells with the same layers and owners
        ha, hb = (
            np.argsort(pa.cell_gid[pa.n_owned_cells :]),
            np.argsort(pb.cell_gid[pb.n_owned_cells :]),
        )
        assert np.array_equal(
            pa.cell_gid[pa.n_owned_cells :][ha], pb.cell_gid[pb.n_owned_cells :][hb]
        )
        assert np.array_equal(pa.halo_layer[ha], pb.halo_layer[hb])
        assert np.array_equal(pa.halo_owner[ha], pb.halo_owner[hb])
        assert list(pa.comm.neighbor_ranks) == list(pb.comm.neighbor_ranks)
        assert (pa.n_inner_cells, pa.n_inner_faces) == (
            pb.n_inner_cells,
            pb.n_inner_faces,
        )
        assert (a.n_faces, a.n_internal_faces) == (b.n_faces, b.n_internal_faces)
        assert [(p.name, p.size) for p in a.patches] == [
            (p.name, p.size) for p in b.patches
        ]
        # per-cell geometry by gid
        ia, ib = np.argsort(pa.cell_gid), np.argsort(pb.cell_gid)
        assert np.allclose(a.cell_volumes[ia], b.cell_volumes[ib], rtol=1e-12, atol=0)
        assert np.allclose(
            a.cell_centers[ia], b.cell_centers[ib], rtol=1e-12, atol=1e-13
        )

        # internal faces by (owner gid, neighbour gid): same area vector up to orientation
        def pair_key(m):
            og, ng = (
                m.partition.cell_gid[m.owner[: m.n_internal_faces]],
                m.partition.cell_gid[m.neighbour],
            )
            lo, hi = np.minimum(og, ng), np.maximum(og, ng)
            return lo * gm.n_cells + hi, np.where(
                (og > ng)[:, None], -1.0, 1.0
            ) * m.face_sf[: m.n_internal_faces]

        ka, sa = pair_key(a)
        kb, sb = pair_key(b)
        oa, ob = np.argsort(ka), np.argsort(kb)
        assert np.array_equal(ka[oa], kb[ob])
        assert np.allclose(sa[oa], sb[ob], rtol=1e-12, atol=1e-14)
    return ref


@pytest.mark.parametrize("shape", [(9, 7), (6, 5, 4)])
@pytest.mark.parametrize("P,layers", [(2, 1), (4, 2), (5, 3)])
def test_matches_serial_decomposition(shape, P, layers):
    L = run_box(shape, P, layers, lengths=[1.0 + 0.5 * i for i in range(len(shape))])
    gm = structured_box(shape, lengths=[1.0 + 0.5 * i for i in range(len(shape))])
    for m in L:
        rep = check_mesh(m)
        assert rep.ok, rep
    rep = check_decomposition(L)
    assert rep.ok, rep
    same_geometry_as_serial(L, gm, layers)
    loads = np.bincount(global_parts(L, gm.n_cells))
    assert (
        loads.max() - loads.min() <= 1
    )  # Morton bisection balances uniform meshes exactly


def test_interface_face_data_is_bit_identical_across_ranks():
    L = run_box((8, 6, 6), 4, 1)
    by_rank = {m.partition.rank: m for m in L}
    n = by_rank[0].partition.n_global_cells
    seen = 0
    for a in L:
        pa = a.partition
        for s, lo, hi in zip(
            pa.interface_ranks, pa.interface_offsets[:-1], pa.interface_offsets[1:]
        ):
            b = by_rank[int(s)]
            j = int(np.nonzero(b.partition.interface_ranks == pa.rank)[0][0])
            lo2, hi2 = (
                b.partition.interface_offsets[j],
                b.partition.interface_offsets[j + 1],
            )
            assert np.array_equal(pa.face_gid[lo:hi], b.partition.face_gid[lo2:hi2])
            assert np.all(pa.face_gid[lo:hi] >= 0) and np.all(
                pa.face_gid[lo:hi] < n * n
            )
            assert np.array_equal(
                a.face_sf[lo:hi], b.face_sf[lo2:hi2]
            )  # exactly equal, not allclose
            assert np.array_equal(a.face_centers[lo:hi], b.face_centers[lo2:hi2])
            assert np.array_equal(
                a.nodes[a.face_nodes.indices[a.face_nodes.offsets[lo]]],
                b.nodes[b.face_nodes.indices[b.face_nodes.offsets[lo2]]],
            )
            seen += hi - lo
    assert seen > 0


@pytest.mark.parametrize("dims,P,layers", [((10, 8), 3, 1), ((6, 5, 5), 4, 2)])
def test_parallel_gradient_equals_serial(dims, P, layers):
    gm = structured_box(dims)
    ref = green_gauss(gm, phi_n(gm.cell_centers), phi_n)
    L = run_box(dims, P, layers)
    data = [phi_n(m.cell_centers) for m in L]
    for m, d in zip(L, data):
        d[m.n_owned_cells :] = np.nan
    exchange(L, data)
    for m, d in zip(L, data):
        n = m.n_owned_cells
        assert np.allclose(
            green_gauss(m, d, phi_n)[:n], ref[m.partition.cell_gid[:n]], atol=1e-12
        )


def phi_n(x):
    return (
        phi(x)
        if x.shape[1] > 2 and np.ptp(x[:, 2]) > 0
        else np.sin(x[:, 0]) + 0.3 * x[:, 1] ** 2
    )


def test_tagged_boundary_faces_routed_from_arbitrary_ranks():
    gm = structured_box((7, 6, 4))

    def fn(c):
        return distribute_chunks(chunk_from_mesh(gm, c), c, n_halo_layers=1)

    L = run_ranks(3, fn)
    assert check_decomposition(L).ok and all(check_mesh(m).ok for m in L)
    for name in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax"):
        assert sum(m.patch(name).size for m in L) == gm.patch(name).size
    same_geometry_as_serial(L, gm, 1)


def test_untagged_faces_go_to_default_patch_on_every_rank():
    gm = structured_box((6, 6))

    def fn(c):
        ch = chunk_from_mesh(gm, c)
        ch.boundary_faces = ch.boundary_tags = None  # nothing tagged
        ch.patch_names = {}
        return distribute_chunks(ch, c)

    L = run_ranks(3, fn)
    assert all([p.name for p in m.patches] == ["defaultFaces"] for m in L)
    assert sum(m.patches[0].size for m in L) == gm.n_boundary_faces
    assert check_decomposition(L).ok


@pytest.mark.parametrize("kind,size", [("tet", 0.3), ("prism", 0.4), ("mixed", 0.3)])
def test_unstructured_gmsh_meshes(tmp_path, kind, size):
    gm = read_gmsh(gmsh_box_mesh(tmp_path / "m.msh", kind, size))

    def fn(c):
        return distribute_chunks(chunk_from_mesh(gm, c), c, n_halo_layers=2)

    L = run_ranks(4, fn)
    for m in L:
        rep = check_mesh(m)
        assert rep.ok, rep
    assert check_decomposition(L).ok
    same_geometry_as_serial(L, gm, 2)
    if gm.dim == 3:
        f = lambda x: np.sin(x[:, 0]) + x[:, 1] * x[:, 2]
    else:
        f = lambda x: np.sin(x[:, 0]) + 0.5 * x[:, 1]
    ref = green_gauss(gm, f(gm.cell_centers), f)
    data = [f(m.cell_centers) for m in L]
    exchange(L, data)
    for m, d in zip(L, data):
        n = m.n_owned_cells
        assert np.allclose(
            green_gauss(m, d, f)[:n], ref[m.partition.cell_gid[:n]], atol=1e-10
        )


def test_weighted_partition_balances_the_load():
    P = 4

    def fn(c):
        ch = structured_box_chunk((24, 24), c)
        centers = np.stack(
            [
                ch.node_xyz[np.searchsorted(ch.node_gid, ch.cell_nodes[i])].mean(0)
                for i in range(len(ch.cell_nodes))
            ]
        )
        w = np.where(centers[:, 0] < 0.5, 4.0, 1.0)
        return centers, w, distributed_sfc_partition(centers, w, c)

    res = run_ranks(P, fn)
    w = np.concatenate([r[1] for r in res])
    parts = np.concatenate([r[2] for r in res])
    load = np.bincount(parts, weights=w, minlength=P)
    assert load.max() / load.mean() < 1.05


@pytest.mark.parametrize("P", [2, 3, 7, 8])
def test_partitioner_is_balanced_for_any_rank_count(P):
    shape = (13, 11, 9)

    def fn(c):
        ch = structured_box_chunk(shape, c)
        cn = ch.cell_nodes
        ctr = (
            cn.reduce_sum(ch.node_xyz[np.searchsorted(ch.node_gid, cn.indices)])
            / cn.counts[:, None]
        )
        return distributed_sfc_partition(ctr, None, c)

    parts = np.concatenate(run_ranks(P, fn))
    counts = np.bincount(parts, minlength=P)
    assert counts.sum() == 13 * 11 * 9 and counts.max() - counts.min() <= 1


def test_chunks_may_be_arbitrary_not_just_contiguous():
    gm = structured_box((8, 6))
    rng = np.random.default_rng(0)
    owner_of = rng.integers(0, 3, gm.n_cells)

    def fn(c):
        mine = np.nonzero(owner_of == c.rank)[0]
        cn = gm.cell_nodes.take(mine)
        nodes = np.unique(cn.indices)
        base = chunk_from_mesh(gm, c)
        ch = CellChunk(2, gm.n_cells, mine.astype(np.int64), gm.cell_types[mine], cn, nodes, gm.nodes[nodes],
                       base.boundary_faces, base.boundary_tags, None, base.patch_names)  # tagged faces on any rank  # fmt: skip
        return distribute_chunks(ch, c)

    L = run_ranks(3, fn)
    assert check_decomposition(L).ok and all(check_mesh(m).ok for m in L)
    same_geometry_as_serial(L, gm, 1)


def test_errors():
    with pytest.raises(ValueError, match="empty partitions"):
        run_ranks(8, lambda c: distribute_chunks(structured_box_chunk((2, 2), c), c))
    with pytest.raises(ValueError, match="n_halo_layers"):
        run_ranks(
            2,
            lambda c: distribute_chunks(
                structured_box_chunk((4, 4), c), c, n_halo_layers=0
            ),
        )

    def wrong_total(c):
        ch = structured_box_chunk((4, 4), c)
        ch.n_global_cells = 99
        return distribute_chunks(ch, c)

    with pytest.raises(ValueError, match="expected n_global_cells"):
        run_ranks(2, wrong_total)

    def unknown_tag(c):
        ch = structured_box_chunk((4, 4), c)
        ch.patch_names = {1: "only"}
        return distribute_chunks(ch, c)

    with pytest.raises(ValueError, match="no entry in patch_names"):
        run_ranks(2, unknown_tag)


def test_single_rank_degenerates_to_plain_mesh():
    (m,) = run_ranks(1, lambda c: distribute_chunks(structured_box_chunk((5, 4), c), c))
    assert m.n_halo_cells == 0 and check_mesh(m).ok
    assert m.n_faces == structured_box((5, 4)).n_faces


@pytest.mark.skipif(MPIEXEC is None, reason="needs mpiexec")
def test_real_mpi_distributed(tmp_path):
    pytest.importorskip("mpi4py")
    driver = Path(__file__).with_name("mpi_distributed_driver.py")
    r = subprocess.run(
        [MPIEXEC, "-n", "4", sys.executable, str(driver)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.count("DIST_RANK_OK") == 4
