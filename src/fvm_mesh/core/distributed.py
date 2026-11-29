"""Partitioning and decomposition for meshes too large for one node.

``decompose`` needs the whole mesh in one process.  Here no rank ever holds more than its own cells
plus a halo.  The input is a :class:`CellChunk` per rank: any slice of the cells (e.g. produced by
a mesh generator or a chunked reader, see :func:`structured_box_chunk`); chunks do not need to
resemble the final partition.  :func:`distribute_chunks` then

1. partitions the cells with a **distributed Morton-curve partitioner** (``comm.allreduce`` only:
   a parallel bisection on the key finds the splitters, so the load is balanced up to ties);
2. moves every cell to its owner (``alltoall``);
3. discovers the faces of the owned cells locally and **matches the unmatched ones across ranks by
   hashing their node set to a rendezvous rank** (cost ~ partition surface, not volume), which also
   decides ownership and one canonical node order, so both sides compute bit-identical face data;
4. computes face and cell geometry for owned cells, then fetches ``n_halo_layers`` layers of halo
   cells (with their geometry) from their owners, which learn their send lists from the requests;
5. assembles a rank-local :class:`Mesh` with the same conventions as :func:`decompose`.

Differences from ``decompose``: partitions come from the space-filling curve (no graph cut
minimisation); ``face_gid`` of internal faces is ``owner_gid * n_cells + neighbour_gid`` and ``-1``
on boundary faces; periodic meshes and node-adjacency halos are not supported.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from . import geometry as geo
from .builder import _BIG, _match_tags, _sorted_keys, face_records, pair_records
from .csr import Csr, as_index, reverse_rows
from .mesh import CommPlan, Mesh, PartitionInfo, Patch
from .partition import morton_codes
from .structured import _NAMES, box_tagger


@dataclass
class CellChunk:
    """A rank's slice of the global cells (all node ids are *global*).

    Attributes:
        cell_gid: global id of each cell (unique over all ranks; must cover ``0..n_global_cells-1``).
        cell_nodes: CSR cell -> global node ids.
        node_gid / node_xyz: sorted unique global ids of the nodes referenced and their coordinates.
        boundary_faces / boundary_tags: optional tagged boundary faces anywhere in the global mesh
            (``(M, K)`` global node ids padded with -1); each may sit on any rank.
        boundary_tagger: alternative: maps boundary face centres to tags (must be the same
            function on every rank).
        patch_names: ``tag -> name``; untagged boundary faces end up in ``defaultFaces``.
    """

    dim: int
    n_global_cells: int
    cell_gid: np.ndarray
    cell_types: np.ndarray
    cell_nodes: Csr
    node_gid: np.ndarray
    node_xyz: np.ndarray
    boundary_faces: np.ndarray | None = None
    boundary_tags: np.ndarray | None = None
    boundary_tagger: Callable[[np.ndarray], np.ndarray] | None = None
    patch_names: dict[int, str] = field(default_factory=dict)
    patch_kinds: dict[str, str] | None = None


# ----------------------------------------------------------------------------- chunk makers
def chunk_from_mesh(mesh: Mesh, comm) -> CellChunk:
    """Slice an in-memory global mesh into this rank's chunk (for tests and small cases)."""
    n = mesh.n_cells
    lo, hi = comm.rank * n // comm.size, (comm.rank + 1) * n // comm.size
    cn = mesh.cell_nodes.take(np.arange(lo, hi))
    nodes = np.unique(cn.indices)
    bf = bt = None
    fn, ni = mesh.face_nodes, mesh.n_internal_faces
    faces = np.arange(ni, mesh.n_faces)
    faces = faces[(mesh.owner[faces] >= lo) & (mesh.owner[faces] < hi)]
    names: dict[int, str] = {}
    tags = np.full(mesh.n_faces, -1, dtype=np.int64)
    for p in mesh.patches:
        tags[p.start : p.start + p.size] = p.tag
        names[p.tag] = p.name
    names.pop(-1, None)
    if faces.size:
        sub = fn.take(faces)
        width = int(sub.counts.max())
        bf = np.full((faces.size, width), -1, dtype=np.int64)
        bf[np.arange(width) < sub.counts[:, None]] = sub.indices
        bt = tags[faces]
        keep = bt != -1
        bf, bt = bf[keep], bt[keep]
    return CellChunk(
        mesh.dim, n, np.arange(lo, hi, dtype=np.int64), mesh.cell_types[lo:hi].copy(),
        Csr(cn.offsets, cn.indices.astype(np.int64)), nodes, mesh.nodes[nodes],
        bf, bt, None, names,
    )  # fmt: skip


def structured_box_chunk(
    shape: Sequence[int],
    comm,
    lengths: Sequence[float] | None = None,
    origin: Sequence[float] | None = None,
) -> CellChunk:
    """This rank's contiguous slab of cells of :func:`structured_box` - built without ever
    creating the global mesh (cell and node ids/coordinates are computed analytically)."""
    shape = tuple(int(s) for s in shape)
    dim = len(shape)
    lengths = np.ones(dim) if lengths is None else np.asarray(lengths, dtype=float)
    origin = np.zeros(dim) if origin is None else np.asarray(origin, dtype=float)
    n = int(np.prod(shape))
    lo, hi = comm.rank * n // comm.size, (comm.rank + 1) * n // comm.size
    gid = np.arange(lo, hi, dtype=np.int64)
    ijk = np.stack(np.unravel_index(gid, shape), axis=1)
    nshape = tuple(s + 1 for s in shape)
    if dim == 2:
        corners = [(0, 0), (1, 0), (1, 1), (0, 1)]
        etype = 3
    else:
        corners = [
            (0, 0, 0),
            (1, 0, 0),
            (1, 1, 0),
            (0, 1, 0),
            (0, 0, 1),
            (1, 0, 1),
            (1, 1, 1),
            (0, 1, 1),
        ]
        etype = 5
    conn = np.stack(
        [np.ravel_multi_index(tuple((ijk + np.array(c)).T), nshape) for c in corners],
        axis=1,
    ).astype(np.int64)
    nodes = np.unique(conn)
    nijk = np.stack(np.unravel_index(nodes, nshape), axis=1)
    axes = [
        origin[d] + lengths[d] * np.linspace(0.0, 1.0, shape[d] + 1) for d in range(dim)
    ]
    xyz = np.zeros((nodes.size, 3))
    for d in range(dim):
        xyz[:, d] = axes[d][nijk[:, d]]
    return CellChunk(
        dim, n, gid, np.full(gid.size, etype, dtype=np.int16),
        Csr.from_counts(np.full(gid.size, conn.shape[1]), conn.ravel()), nodes, xyz,
        boundary_tagger=box_tagger(origin, lengths),
        patch_names={i + 1: _NAMES[i] for i in range(2 * dim)},
    )  # fmt: skip


# ----------------------------------------------------------------------------- partitioning
def distributed_sfc_partition(
    centers: np.ndarray, weights: np.ndarray | None, comm, n_parts: int | None = None
) -> np.ndarray:
    """Morton-curve partition of points spread over the ranks (no rank sees all points).

    A parallel bisection on the 60-bit key finds, for every part boundary, the smallest key whose
    lower side holds at least its share of the total weight.  Cost: 61 small allreduces.  Points
    with identical keys stay together, so balance is exact up to such ties.
    """
    P = comm.size if n_parts is None else n_parts
    n = centers.shape[0]
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    lo = comm.allreduce(centers.min(axis=0) if n else np.full(3, np.inf), "min")
    hi = comm.allreduce(centers.max(axis=0) if n else np.full(3, -np.inf), "max")
    keys = (
        morton_codes(centers, lo, hi).astype(np.int64) if n else np.empty(0, np.int64)
    )
    if P == 1:
        return np.zeros(n, dtype=np.int32)
    order = np.argsort(keys, kind="stable")
    ks = keys[order]
    cw = np.concatenate([[0.0], np.cumsum(w[order])])
    total = comm.allreduce(float(w.sum()), "sum")
    targets = total * np.arange(1, P) / P
    lo_k = np.zeros(P - 1, dtype=np.int64)
    hi_k = np.full(P - 1, 2**60, dtype=np.int64)
    for _ in range(62):
        mid = (lo_k + hi_k) // 2
        below = comm.allreduce(cw[np.searchsorted(ks, mid, side="left")], "sum")
        ok = below >= targets
        hi_k = np.where(ok, mid, hi_k)
        lo_k = np.where(ok, lo_k, mid + 1)
    return np.searchsorted(hi_k, keys, side="right").astype(np.int32)


# ------------------------------------------------------------------------------- helpers
def hash_rank(keys: np.ndarray, n_ranks: int) -> np.ndarray:
    """Rendezvous rank of every face key row (independent of the padding width)."""
    h = np.zeros(keys.shape[0], dtype=np.uint64)
    mult = np.uint64(0x9E3779B97F4A7C15)
    for c in range(keys.shape[1]):
        col = keys[:, c]
        mixed = (h ^ col.astype(np.uint64)) * mult
        mixed ^= mixed >> np.uint64(29)
        h = np.where(col != _BIG, mixed, h)
    return (h % np.uint64(n_ranks)).astype(np.int64)


def unpack_halo_reply(chunks: list[dict]) -> dict:
    """Concatenate the halo replies received so far (per-cell arrays + a node table)."""
    if not chunks:
        return {
            "gid": np.empty(0, np.int64), "types": np.empty(0, np.int16), "cn": Csr.from_counts(np.empty(0, np.int64), np.empty(0, np.int64)),
            "center": np.empty((0, 3)), "vol": np.empty(0), "ngid": np.empty(0, np.int64), "nxyz": np.empty((0, 3)),
            "rank": np.empty(0, np.int64), "layer": np.empty(0, np.int64),
        }  # fmt: skip
    cat = lambda k: np.concatenate([c[k] for c in chunks])
    return {
        "gid": cat("gid"), "types": cat("types"), "cn": Csr.from_counts(cat("counts"), cat("conn")),
        "center": cat("center"), "vol": cat("vol"), "ngid": cat("ngid"), "nxyz": cat("nxyz"),
        "rank": np.concatenate([np.full(len(c["gid"]), c["rank"], dtype=np.int64) for c in chunks]),
        "layer": np.concatenate([np.full(len(c["gid"]), c["layer"], dtype=np.int64) for c in chunks]),
    }  # fmt: skip


# ------------------------------------------------------------------------------- pipeline
def _cat(parts: list[np.ndarray], like: np.ndarray) -> np.ndarray:
    return np.concatenate(parts) if parts else like[:0]


def _pad_rows(rows: np.ndarray, width: int) -> np.ndarray:
    if rows.shape[1] == width:
        return rows
    return np.pad(rows, ((0, 0), (0, width - rows.shape[1])), constant_values=-1)


def distribute_chunks(
    chunk: CellChunk,
    comm,
    *,
    n_halo_layers: int = 1,
    cell_weights: np.ndarray | None = None,
) -> Mesh:
    """Build this rank's local mesh from chunks spread over all ranks (collective).

    One part per rank (``n_parts = comm.size``).  See the module docstring for the algorithm.
    """
    if n_halo_layers < 1:
        raise ValueError("n_halo_layers must be >= 1")
    P, me = comm.size, comm.rank
    dim, N = chunk.dim, chunk.n_global_cells

    # ---- A. partition by space-filling curve ------------------------------------------------
    cn_loc = Csr(
        chunk.cell_nodes.offsets,
        np.searchsorted(chunk.node_gid, chunk.cell_nodes.indices),
    )
    centers = (
        cn_loc.reduce_sum(chunk.node_xyz[cn_loc.indices]) / cn_loc.counts[:, None]
        if len(cn_loc)
        else np.zeros((0, 3))
    )
    parts = distributed_sfc_partition(centers, cell_weights, comm, P)
    per_part = comm.allreduce(np.bincount(parts, minlength=P).astype(np.int64), "sum")
    if int(per_part.sum()) != N:
        raise ValueError(
            f"chunks hold {int(per_part.sum())} cells, expected n_global_cells={N}"
        )
    if np.any(per_part == 0):
        raise ValueError(
            f"empty partitions {np.nonzero(per_part == 0)[0].tolist()}: too few cells for {P} ranks"
        )

    # ---- B. move cells (with the nodes they need) to their owners ---------------------------
    outbox = []
    for r in range(P):
        sel = np.nonzero(parts == r)[0]
        sub = chunk.cell_nodes.take(sel)
        need = np.unique(sub.indices)
        outbox.append({
            "gid": chunk.cell_gid[sel], "types": chunk.cell_types[sel], "counts": sub.counts, "conn": sub.indices,
            "ngid": need, "nxyz": chunk.node_xyz[np.searchsorted(chunk.node_gid, need)],
        })  # fmt: skip
    inbox = comm.alltoall(outbox)
    own_gid = np.concatenate([m["gid"] for m in inbox])
    order = np.argsort(own_gid, kind="stable")
    own_gid = own_gid[order]
    own_types = np.concatenate([m["types"] for m in inbox])[order]
    own_cn = Csr.from_counts(
        np.concatenate([m["counts"] for m in inbox]),
        np.concatenate([m["conn"] for m in inbox]),
    ).take(order)  # global node ids
    all_n = np.concatenate([m["ngid"] for m in inbox])
    all_x = np.concatenate([m["nxyz"] for m in inbox])
    node_gid, first_idx = np.unique(all_n, return_index=True)
    node_xyz = all_x[first_idx]
    n_own = own_gid.size
    del inbox, outbox

    own_cn_loc = Csr(own_cn.offsets, np.searchsorted(node_gid, own_cn.indices))
    cest = (
        own_cn_loc.reduce_sum(node_xyz[own_cn_loc.indices]) / own_cn_loc.counts[:, None]
    )

    # ---- C. faces of owned cells; match the unmatched ones across ranks --------------------
    rc, rn = face_records(own_cn, own_types)
    pr = pair_records(rc, rn)
    two = pr["two"]
    inn = np.nonzero(two)[0]
    inn_o, inn_n, inn_rows = pr["owner"][inn], pr["neigh"][inn], rn[pr["rec"][inn]]
    um = np.nonzero(~two)[0]
    um_cell, um_rec = pr["owner"][um], pr["rec"][um]
    um_rows, um_keys = rn[um_rec], pr["keys"][um_rec]
    U = um.size

    dest = hash_rank(um_keys, P)
    has_tags = chunk.boundary_faces is not None and len(chunk.boundary_faces) > 0
    tkeys = (
        _sorted_keys(np.asarray(chunk.boundary_faces))
        if has_tags
        else np.empty((0, 1), np.int64)
    )
    tdest = hash_rank(tkeys, P) if has_tags else np.empty(0, np.int64)
    ttags = (
        np.asarray(chunk.boundary_tags, dtype=np.int64)
        if has_tags
        else np.empty(0, np.int64)
    )
    req = []
    for r in range(P):
        s, t = dest == r, tdest == r
        req.append(
            {
                "rows": um_rows[s],
                "gid": own_gid[um_cell[s]],
                "uidx": np.nonzero(s)[0],
                "tkeys": tkeys[t],
                "tags": ttags[t],
            }
        )
    got = comm.alltoall(req)

    # rendezvous side: pair the records that reached this rank
    wd = max([g["rows"].shape[1] for g in got if g["rows"].size] + [1])
    rows_h = (
        np.concatenate([_pad_rows(g["rows"], wd) for g in got])
        if any(len(g["gid"]) for g in got)
        else np.empty((0, wd), np.int64)
    )
    gid_h = _cat([g["gid"] for g in got], np.empty(0, np.int64))
    src_h = (
        np.concatenate(
            [np.full(len(g["gid"]), s, dtype=np.int64) for s, g in enumerate(got)]
        )
        if gid_h.size
        else np.empty(0, np.int64)
    )
    uidx_h = _cat([g["uidx"] for g in got], np.empty(0, np.int64))
    replies: list[dict] = [None] * P  # type: ignore[list-item]
    if gid_h.size:
        ph = pair_records(gid_h, rows_h)
        first, second, tw = ph["first"], ph["second"], ph["two"]
        G = first.size
        grp = np.empty(gid_h.size, dtype=np.int64)
        grp[first] = np.arange(G)
        grp[second[tw]] = np.arange(G)[tw]
        partner = np.full(gid_h.size, -1, dtype=np.int64)
        partner[first[tw]] = second[tw]
        partner[second[tw]] = first[tw]
        tag_g = np.full(G, -1, dtype=np.int64)
        tk = [g["tkeys"] for g in got if g["tkeys"].size]
        if tk:
            w = max(k.shape[1] for k in tk)
            tkeys_h = np.concatenate(
                [
                    np.pad(k, ((0, 0), (0, w - k.shape[1])), constant_values=_BIG)
                    for k in tk
                ]
            )
            tag_g = _match_tags(
                ph["keys"][first],
                tkeys_h,
                np.concatenate([g["tags"] for g in got if g["tkeys"].size]),
            )
        has_p = partner >= 0
        rep_all = {
            "uidx": uidx_h,
            "kind": has_p.astype(np.int8),
            "other_gid": np.where(has_p, gid_h[np.maximum(partner, 0)], -1),
            "other_rank": np.where(has_p, src_h[np.maximum(partner, 0)], -1),
            "owner_is_me": gid_h == ph["owner"][grp],
            "tag": np.where(has_p, -1, tag_g[grp]),
            "rows": rows_h[ph["rec"][grp]],
        }  # fmt: skip
        for r in range(P):
            sel = src_h == r
            replies[r] = {k: v[sel] for k, v in rep_all.items()}
    else:
        empty = {"uidx": np.empty(0, np.int64), "kind": np.empty(0, np.int8), "other_gid": np.empty(0, np.int64),
                     "other_rank": np.empty(0, np.int64), "owner_is_me": np.empty(0, bool), "tag": np.empty(0, np.int64),
                     "rows": np.empty((0, wd), np.int64)}  # fmt: skip
        replies = [dict(empty) for _ in range(P)]
    back = comm.alltoall(replies)

    kind = np.zeros(U, dtype=np.int8)
    other_gid = np.full(U, -1, dtype=np.int64)
    other_rank = np.full(U, -1, dtype=np.int64)
    i_own = np.ones(U, dtype=bool)
    tag_u = np.full(U, -1, dtype=np.int64)
    wrow = max(
        [b["rows"].shape[1] for b in back if b["rows"].size]
        + [um_rows.shape[1] if U else 1]
    )
    canon = _pad_rows(um_rows, wrow) if U else np.empty((0, wrow), np.int64)
    for b in back:
        u = b["uidx"]
        kind[u], other_gid[u], other_rank[u] = (
            b["kind"],
            b["other_gid"],
            b["other_rank"],
        )
        i_own[u], tag_u[u] = b["owner_is_me"], b["tag"]
        canon[u] = _pad_rows(b["rows"], wrow)
    if U and not np.all(
        np.isin(np.arange(U), np.concatenate([b["uidx"] for b in back]))
    ):
        raise RuntimeError("internal error: unmatched face received no reply")

    iface = np.nonzero(kind == 1)[0]
    bnd = np.nonzero(kind == 0)[0]

    # ---- D. face + cell geometry of owned cells ---------------------------------------------
    W = max(inn_rows.shape[1] if inn.size else 1, wrow)
    rows_all = np.concatenate(
        [_pad_rows(inn_rows, W), _pad_rows(canon[iface], W), _pad_rows(um_rows[bnd], W)]
    )
    ref_cell = np.concatenate([inn_o, um_cell[iface], um_cell[bnd]])
    ref_sign = np.concatenate(
        [np.ones(inn.size), np.where(i_own[iface], 1.0, -1.0), np.ones(bnd.size)]
    )
    fn_g = Csr.from_counts((rows_all >= 0).sum(1), rows_all[rows_all >= 0])
    fc, sf = geo.face_geometry(
        node_xyz, Csr(fn_g.offsets, np.searchsorted(node_gid, fn_g.indices))
    )
    flip = ref_sign * np.einsum("ij,ij->i", sf, fc - cest[ref_cell]) < 0
    fn_g = reverse_rows(fn_g, flip)
    sf[flip] *= -1.0

    ni_, nf_, nb_ = inn.size, iface.size, bnd.size
    ent_cell = np.concatenate([inn_o, inn_n, um_cell[iface], um_cell[bnd]])
    ent_face = np.concatenate(
        [
            np.arange(ni_),
            np.arange(ni_),
            ni_ + np.arange(nf_),
            ni_ + nf_ + np.arange(nb_),
        ]
    )
    ent_sign = np.concatenate(
        [np.ones(ni_), -np.ones(ni_), ref_sign[ni_ : ni_ + nf_], np.ones(nb_)]
    )
    eo = np.lexsort((ent_face, ent_cell))
    cf_csr = Csr.from_counts(np.bincount(ent_cell, minlength=n_own), ent_face[eo])
    c_xyz, c_vol = geo.cell_geometry(dim, cf_csr, ent_sign[eo], fc, sf)

    # boundary tags (tagger wins, like build_mesh)
    if chunk.boundary_tagger is not None:
        btag = (
            np.asarray(chunk.boundary_tagger(fc[ni_ + nf_ :]), dtype=np.int64)
            if nb_
            else np.empty(0, np.int64)
        )
    else:
        btag = tag_u[bnd]

    # neighbour lists (gid, rank) of owned cells
    nb_cell = np.concatenate([inn_o, inn_n, um_cell[iface]])
    nb_g = np.concatenate([own_gid[inn_n], own_gid[inn_o], other_gid[iface]])
    nb_r = np.concatenate([np.full(2 * ni_, me, dtype=np.int64), other_rank[iface]])
    no = np.argsort(nb_cell, kind="stable")
    nb_csr = Csr.from_counts(
        np.bincount(nb_cell, minlength=n_own), np.arange(nb_cell.size)
    )
    nb_g, nb_r = nb_g[no], nb_r[no]

    # ---- E. fetch halo layers ---------------------------------------------------------------
    sent_to: list[list[np.ndarray]] = [[] for _ in range(P)]
    halo_chunks: list[dict] = []
    known = own_gid
    fr_g, fr_r = other_gid[iface], other_rank[iface]
    for layer in range(1, n_halo_layers + 1):
        if fr_g.size:
            pairs = np.unique(np.stack([fr_g, fr_r], axis=1), axis=0)
            pairs = pairs[~np.isin(pairs[:, 0], known)]
        else:
            pairs = np.empty((0, 2), np.int64)
        asks = [pairs[pairs[:, 1] == r, 0] for r in range(P)]
        incoming = comm.alltoall(asks)
        outs = []
        for s in range(P):
            g = incoming[s]
            if g.size:
                sent_to[s].append(g)
            pos = np.searchsorted(own_gid, g)
            if g.size and (pos.max() >= n_own or np.any(own_gid[pos] != g)):
                raise RuntimeError(
                    f"rank {me}: asked for cells it does not own (inconsistent neighbour data)"
                )
            sub = own_cn.take(pos)
            nd = np.unique(sub.indices)
            nbr = nb_csr.take(pos)
            nbi = nbr.indices
            outs.append({
                "gid": g, "types": own_types[pos], "counts": sub.counts, "conn": sub.indices, "center": c_xyz[pos],
                "vol": c_vol[pos], "nb_counts": nbr.counts, "nb_gid": nb_g[nbi], "nb_rank": nb_r[nbi],
                "ngid": nd, "nxyz": node_xyz[np.searchsorted(node_gid, nd)],
            })  # fmt: skip
        replies2 = comm.alltoall(outs)
        new_g, new_r = [], []
        for r, rep in enumerate(replies2):
            if rep["gid"].size:
                halo_chunks.append(dict(rep, rank=r, layer=layer))
                new_g.append(rep["nb_gid"])
                new_r.append(rep["nb_rank"])
        if new_g:
            fr_g, fr_r = np.concatenate(new_g), np.concatenate(new_r)
        else:
            fr_g, fr_r = np.empty(0, np.int64), np.empty(0, np.int64)
        known = np.sort(
            np.concatenate(
                [known] + [h["gid"] for h in halo_chunks if h["layer"] == layer]
            )
        )

    # ---- F. assemble the local mesh ---------------------------------------------------------
    sent = [
        np.unique(np.concatenate(x)) if x else np.empty(0, np.int64) for x in sent_to
    ]
    sent_all = (
        np.unique(np.concatenate(sent))
        if any(s.size for s in sent)
        else np.empty(0, np.int64)
    )
    is_sent = np.isin(own_gid, sent_all)
    own_order = np.concatenate([np.nonzero(~is_sent)[0], np.nonzero(is_sent)[0]])
    own_loc = np.empty(n_own, dtype=np.int64)
    own_loc[own_order] = np.arange(n_own)

    h = unpack_halo_reply(halo_chunks)
    horder = np.lexsort((h["gid"], h["rank"], h["layer"]))  # layer, owner rank, gid
    h_cn = h["cn"].take(horder)
    for k in ("gid", "types", "center", "vol", "rank", "layer"):
        h[k] = h[k][horder]
    n_halo = h["gid"].size
    cell_gid = np.concatenate([own_gid[own_order], h["gid"]]).astype(np.int64)
    gsort = np.argsort(h["gid"], kind="stable")

    def halo_local(gids: np.ndarray) -> np.ndarray:
        pos = np.searchsorted(h["gid"], gids, sorter=gsort)
        return n_own + gsort[np.clip(pos, 0, max(n_halo - 1, 0))]

    # nodes
    own_cn_o = own_cn.take(own_order)
    cn_all = Csr.from_counts(
        np.concatenate([own_cn_o.counts, h_cn.counts]),
        np.concatenate([own_cn_o.indices, h_cn.indices]),
    )
    lnode_gid = np.unique(cn_all.indices)
    ids = np.concatenate([node_gid, h["ngid"]])
    xyz = np.concatenate([node_xyz, h["nxyz"]])
    uid, ui = np.unique(ids, return_index=True)
    lnode_xyz = xyz[ui][np.searchsorted(uid, lnode_gid)]
    cell_nodes = Csr(
        cn_all.offsets, as_index(np.searchsorted(lnode_gid, cn_all.indices))
    )

    # faces: [inner | interface | boundary patches]
    lo_, ln_ = own_loc[inn_o], own_loc[inn_n]
    swap = lo_ > ln_
    i_owner, i_neigh = np.where(swap, ln_, lo_), np.where(swap, lo_, ln_)
    inner_sort = np.lexsort((i_neigh, i_owner))

    f_mine = own_loc[um_cell[iface]]
    f_other = halo_local(other_gid[iface])
    f_ogid = np.where(i_own[iface], own_gid[um_cell[iface]], other_gid[iface])
    f_ngid = np.where(i_own[iface], other_gid[iface], own_gid[um_cell[iface]])
    f_owner = np.where(i_own[iface], f_mine, f_other)
    f_neigh = np.where(i_own[iface], f_other, f_mine)
    f_orank = other_rank[iface]
    iface_sort = np.lexsort((f_ngid, f_ogid, f_orank))

    names = dict(chunk.patch_names)
    any_default = bool(comm.allreduce(int(np.any(btag == -1)), "max"))
    tag_list = sorted(names)
    if any_default:
        names[-1] = "defaultFaces"
        tag_list.append(-1)
    prank_of = {t: i for i, t in enumerate(tag_list)}
    unknown = set(np.unique(btag).tolist()) - set(tag_list)
    if unknown:
        raise ValueError(
            f"boundary tags {sorted(unknown)} have no entry in patch_names"
        )
    b_owner = own_loc[um_cell[bnd]]
    b_prank = np.array([prank_of[t] for t in btag], dtype=np.int64)
    bnd_sort = np.lexsort((b_owner, b_prank))

    sel_f = np.concatenate([inner_sort, ni_ + iface_sort, ni_ + nf_ + bnd_sort])
    flip_in = np.zeros(fn_g.counts.size, dtype=bool)
    flip_in[:ni_] = swap
    fn_f = reverse_rows(fn_g, flip_in)
    sf_f = sf.copy()
    sf_f[flip_in] *= -1.0
    face_nodes = fn_f.take(sel_f)
    face_nodes = Csr(
        face_nodes.offsets, as_index(np.searchsorted(lnode_gid, face_nodes.indices))
    )
    owner = np.concatenate(
        [i_owner[inner_sort], f_owner[iface_sort], b_owner[bnd_sort]]
    )
    neighbour = np.concatenate([i_neigh[inner_sort], f_neigh[iface_sort]])

    patches, pos = [], ni_ + nf_
    sizes = np.bincount(b_prank, minlength=len(tag_list))
    for t, size in zip(tag_list, sizes):
        nm = names[t]
        patches.append(
            Patch(nm, (chunk.patch_kinds or {}).get(nm, "patch"), pos, int(size), t)
        )
        pos += int(size)

    pair_gid = np.concatenate([own_gid[inn_o][inner_sort] * N + own_gid[inn_n][inner_sort],
                               f_ogid[iface_sort] * N + f_ngid[iface_sort]])  # fmt: skip
    face_gid = np.concatenate([pair_gid, np.full(nb_, -1, dtype=np.int64)])

    # communication plan
    h_rank = h["rank"].astype(np.int64)
    nbr = np.unique(
        np.concatenate([h_rank, np.nonzero([s.size for s in sent])[0]])
    ).astype(np.int64)
    send_rows = [as_index(own_loc[np.searchsorted(own_gid, sent[r])]) for r in nbr]
    recv_rows = []
    for r in nbr:
        mine = np.nonzero(h_rank == r)[0]
        recv_rows.append(
            as_index(n_own + mine[np.argsort(h["gid"][mine], kind="stable")])
        )
    ranks_u, first = np.unique(f_orank[iface_sort], return_index=True)
    iface_off = np.append(first, nf_) + ni_

    info = PartitionInfo(
        rank=me, n_ranks=P, n_global_cells=N, n_owned_cells=n_own, n_inner_cells=int((~is_sent).sum()),
        cell_gid=cell_gid, node_gid=lnode_gid, face_gid=face_gid,
        halo_owner=h_rank.astype(np.int32), halo_layer=h["layer"].astype(np.int32),
        comm=CommPlan(nbr, Csr.from_lists(send_rows), Csr.from_lists(recv_rows)),
        n_inner_faces=ni_, interface_ranks=ranks_u.astype(np.int64), interface_offsets=iface_off.astype(np.int64),
    )  # fmt: skip
    return Mesh(
        dim, lnode_xyz, cell_nodes,
        np.concatenate([own_types[own_order], h["types"]]), face_nodes, owner, neighbour, patches,
        face_centers=fc[sel_f], face_sf=sf_f[sel_f],
        cell_centers=np.concatenate([c_xyz[own_order], h["center"]]),
        cell_volumes=np.concatenate([c_vol[own_order], h["vol"]]),
        partition=info,
    )  # fmt: skip
