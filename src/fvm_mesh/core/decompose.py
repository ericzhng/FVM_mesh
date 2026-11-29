"""Domain decomposition: split a global :class:`Mesh` into rank-local meshes.

Each local mesh contains the cells owned by the rank, plus ``n_halo_layers``
layers of halo cells copied from neighbours.  Geometry is *sliced* from the
global mesh (never recomputed), so all ranks agree bit-for-bit on shared data.

Faces kept locally are exactly those touching an owned cell:
``[ owned-owned | interface (owned-halo, by neighbour rank) | boundary patches ]``.
Halo cells carry geometry (centre, volume) and only the faces they share with
owned cells; cells of halo layer >= 2 have no faces.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.sparse import coo_matrix

from .csr import Csr, as_index, reverse_rows
from .mesh import CommPlan, Mesh, PartitionInfo, Patch
from .partition import cell_adjacency


def _node_adjacency(mesh: Mesh):
    cn = mesh.cell_nodes
    inc = coo_matrix(
        (np.ones(cn.indices.size, dtype=np.int32), (cn.row_ids, cn.indices)),
        shape=(mesh.n_cells, mesh.n_nodes),
    ).tocsr()
    return (inc @ inc.T).tocsr()


def _halo_cells(adj, parts: np.ndarray, rank: int, n_layers: int):
    """Global ids of halo cells of ``rank`` and their 1-based layer."""
    seen = parts == rank
    frontier = np.nonzero(seen)[0]
    gids, layers = [], []
    for layer in range(1, n_layers + 1):
        if frontier.size == 0:
            break
        cand = np.unique(adj[frontier].indices)
        new = cand[~seen[cand]]
        seen[new] = True
        gids.append(new)
        layers.append(np.full(new.size, layer))
        frontier = new
    if not gids:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    g, l = np.concatenate(gids), np.concatenate(layers)
    order = np.lexsort((g, parts[g], l))  # layer, owner rank, gid
    return g[order], l[order]


def decompose(
    mesh: Mesh,
    parts: np.ndarray,
    *,
    n_halo_layers: int = 1,
    halo_type: str = "face",
    ranks: Sequence[int] | None = None,
) -> list[Mesh]:
    """Create rank-local meshes.

    Args:
        mesh: complete, un-partitioned mesh.
        parts: owning rank of every cell.
        n_halo_layers: depth of the halo (>= 1).
        halo_type: ``"face"`` (cells reachable through faces) or ``"node"``
            (cells sharing at least a node; needed for some stencils).
        ranks: build only these ranks (default all).  Send lists still use
            global knowledge, so the results are consistent.

    Returns:
        ``list`` of local meshes, ordered like ``ranks``.
    """
    parts = np.asarray(parts)
    if parts.shape != (mesh.n_cells,):
        raise ValueError("parts must have one entry per cell")
    if not np.issubdtype(parts.dtype, np.integer):
        raise TypeError(f"parts must hold integer part ids, got dtype {parts.dtype}")
    if parts.size and parts.min() < 0:
        raise ValueError("parts must not contain negative part ids")
    if mesh.partition is not None:
        raise ValueError("mesh is already partitioned")
    if n_halo_layers < 1:
        raise ValueError("n_halo_layers must be >= 1")
    n_ranks = int(parts.max()) + 1
    counts = np.bincount(parts, minlength=n_ranks)
    if np.any(counts == 0):
        raise ValueError(f"empty partitions: {np.nonzero(counts == 0)[0].tolist()}")
    if halo_type == "face":
        adj = cell_adjacency(mesh)
    elif halo_type == "node":
        if mesh.periodic:
            raise NotImplementedError(
                "halo_type='node' does not cross periodic boundaries yet"
            )
        adj = _node_adjacency(mesh)
    else:
        raise ValueError("halo_type must be 'face' or 'node'")

    halos = [_halo_cells(adj, parts, r, n_halo_layers) for r in range(n_ranks)]
    # sent[r] = owned cells of r that appear in somebody's halo
    sent = [np.zeros(0, np.int64)] * n_ranks
    for r in range(n_ranks):
        g = halos[r][0]
        for s in np.unique(parts[g]):
            sent[s] = np.union1d(sent[s], g[parts[g] == s])

    todo = range(n_ranks) if ranks is None else ranks
    return [_build_local(mesh, parts, r, halos, sent) for r in todo]


def _build_local(mesh: Mesh, parts, rank, halos, sent) -> Mesh:
    n_ranks = len(halos)
    owned_all = np.nonzero(parts == rank)[0]
    is_sent = np.isin(owned_all, sent[rank])
    owned = np.concatenate([owned_all[~is_sent], owned_all[is_sent]])
    n_owned, n_inner = owned.size, int((~is_sent).sum())
    halo_g, halo_layer = halos[rank]
    cell_gid = np.concatenate([owned, halo_g]).astype(np.int64)

    g2l = np.full(mesh.n_cells, -1, dtype=np.int64)
    g2l[cell_gid] = np.arange(cell_gid.size)

    # ---- nodes / cells -----------------------------------------------------
    cn = mesh.cell_nodes.take(cell_gid)
    node_gid = np.unique(cn.indices).astype(np.int64)
    cell_nodes = Csr(cn.offsets, as_index(np.searchsorted(node_gid, cn.indices)))
    zones = {}
    for name, ids in mesh.cell_zones.items():
        loc = g2l[ids]
        loc = np.sort(loc[loc >= 0])
        if loc.size:
            zones[name] = loc

    # ---- faces -------------------------------------------------------------
    ni = mesh.n_internal_faces
    owned_mask = parts == rank
    own_g = mesh.owner.astype(np.int64)
    nei_g = np.full(mesh.n_faces, -1, dtype=np.int64)
    nei_g[:ni] = mesh.neighbour
    o_in = owned_mask[own_g]
    n_in = np.zeros(mesh.n_faces, dtype=bool)
    n_in[:ni] = owned_mask[mesh.neighbour]

    inner = np.nonzero(o_in & n_in)[0]
    lo, ln = g2l[own_g[inner]], g2l[nei_g[inner]]
    swap = lo > ln
    lo, ln = np.where(swap, ln, lo), np.where(swap, lo, ln)
    inner = inner[np.lexsort((ln, lo))]  # sort by (owner, neighbour)
    # recompute swap flags in the new order
    swap_i = g2l[own_g[inner]] > g2l[nei_g[inner]]

    iface = np.nonzero((o_in ^ n_in) & (np.arange(mesh.n_faces) < ni))[0]
    other = np.where(o_in[iface], nei_g[iface], own_g[iface])
    iface = iface[np.lexsort((iface, parts[other]))]
    other_rank = parts[np.where(o_in[iface], nei_g[iface], own_g[iface])]
    ranks_u, first = np.unique(other_rank, return_index=True)
    iface_off = np.append(first, iface.size) + inner.size

    bnd = np.arange(ni, mesh.n_faces)
    bnd = bnd[o_in[bnd]]
    patches, pos = [], inner.size + iface.size
    bsel = []
    for p in mesh.patches:
        sel = bnd[(bnd >= p.start) & (bnd < p.start + p.size)]
        patches.append(Patch(p.name, p.kind, pos, int(sel.size), p.tag))
        bsel.append(sel)
        pos += sel.size
    gf = np.concatenate([inner, iface] + bsel).astype(np.int64)

    flip = np.zeros(gf.size, dtype=bool)
    flip[: inner.size] = swap_i
    fnodes = reverse_rows(mesh.face_nodes.take(gf), flip)
    fnodes = Csr(fnodes.offsets, as_index(np.searchsorted(node_gid, fnodes.indices)))
    sf = mesh.face_sf[gf].copy()
    sf[flip] *= -1.0
    shift_l = None
    if mesh.face_shift is not None:
        n_int_l = inner.size + iface.size
        shift_l = mesh.face_shift[gf[:n_int_l]].copy()
        shift_l[: inner.size][
            swap_i
        ] *= -1.0  # swapped owner/neighbour mirrors the image
    owner_l = g2l[own_g[gf]]
    neigh_l = g2l[nei_g[gf[: inner.size + iface.size]]]
    owner_l[: inner.size][flip[: inner.size]] = g2l[nei_g[inner]][swap_i]
    neigh_l[: inner.size][swap_i] = g2l[own_g[inner]][swap_i]

    # ---- communication plan -----------------------------------------------
    halo_owner = parts[halo_g]
    send_rows, recv_rows = {}, {}
    nbrs = set(np.unique(halo_owner).tolist())
    for s in range(n_ranks):
        if s != rank and np.any(parts[halos[s][0]] == rank):
            nbrs.add(s)
    nbr = np.array(sorted(nbrs), dtype=np.int64)
    for s in nbr:
        g = halos[s][0]
        send_rows[s] = np.sort(g[parts[g] == rank])
        mine = np.nonzero(halo_owner == s)[0]
        recv_rows[s] = n_owned + mine[np.argsort(halo_g[mine], kind="stable")]
    send = (
        Csr.from_lists([as_index(g2l[send_rows[s]]) for s in nbr])
        if nbr.size
        else Csr.from_lists([])
    )
    recv = (
        Csr.from_lists([as_index(recv_rows[s]) for s in nbr])
        if nbr.size
        else Csr.from_lists([])
    )

    info = PartitionInfo(
        rank=rank,
        n_ranks=n_ranks,
        n_global_cells=mesh.n_cells,
        n_owned_cells=n_owned,
        n_inner_cells=n_inner,
        cell_gid=cell_gid,
        node_gid=node_gid,
        face_gid=gf,
        halo_owner=halo_owner.astype(np.int32),
        halo_layer=halo_layer.astype(np.int32),
        comm=CommPlan(nbr, send, recv),
        n_inner_faces=int(inner.size),
        interface_ranks=ranks_u.astype(np.int64),
        interface_offsets=iface_off.astype(np.int64),
    )
    return Mesh(
        mesh.dim,
        mesh.nodes[node_gid],
        cell_nodes,
        mesh.cell_types[cell_gid],
        fnodes,
        owner_l,
        neigh_l,
        patches,
        face_centers=mesh.face_centers[gf],
        face_sf=sf,
        cell_centers=mesh.cell_centers[cell_gid],
        cell_volumes=mesh.cell_volumes[cell_gid],
        cell_zones=zones,
        partition=info,
        face_shift=shift_l,
        periodic=mesh.periodic,
    )
