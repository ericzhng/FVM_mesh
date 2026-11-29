"""Vectorised construction of a face-based :class:`Mesh` from cell connectivity."""

from __future__ import annotations

import logging
from collections.abc import Callable

import numpy as np

from . import geometry as geo
from .csr import Csr, reverse_rows
from .elements import get_element_type
from .mesh import Mesh, Patch

log = logging.getLogger(__name__)
_BIG = np.int64(2**62)


def _sorted_keys(rows: np.ndarray) -> np.ndarray:
    """Sort node ids within each (``-1``-padded) row; padding moves to the end."""
    return np.sort(np.where(rows < 0, _BIG, rows).astype(np.int64), axis=1)


def _match_tags(face_keys, tag_keys, tags) -> np.ndarray:
    """Tag of every row of ``face_keys`` found in ``tag_keys`` (else ``-1``)."""
    w = max(face_keys.shape[1], tag_keys.shape[1])

    def pad(k):
        return np.pad(k, ((0, 0), (0, w - k.shape[1])), constant_values=_BIG)

    nb = face_keys.shape[0]
    _, inv = np.unique(
        np.vstack([pad(face_keys), pad(tag_keys)]), axis=0, return_inverse=True
    )
    inv = inv.ravel()
    lut = np.zeros(inv.max() + 1, dtype=np.int64)
    has = np.zeros(inv.max() + 1, dtype=bool)
    lut[inv[nb:]] = tags
    has[inv[nb:]] = True
    if np.any(lut[inv[nb:]] != tags):
        raise ValueError("a boundary face is assigned to more than one physical group")
    return np.where(has[inv[:nb]], lut[inv[:nb]], -1)


def face_records(cell_nodes: Csr, cell_types: np.ndarray):
    """All (cell, face) incidences of a set of cells.

    Returns ``(rc, rn)``: ``rc[r]`` is the row index of the cell owning record ``r`` and
    ``rn[r]`` its face node ids (``-1``-padded, in the cell's own local face order).  Node ids
    are whatever ``cell_nodes`` contains (local or global).
    """
    types = np.asarray(cell_types)
    rc_parts, rn_parts = [], []
    for t in np.unique(types):
        et = get_element_type(t)
        cells = np.nonzero(types == t)[0]
        if np.any(cell_nodes.counts[cells] != et.n_nodes):
            raise ValueError(f"cells of type {et.name} must have {et.n_nodes} nodes")
        conn = cell_nodes.indices[
            cell_nodes.offsets[cells][:, None] + np.arange(et.n_nodes)
        ]
        for tmpl in et.faces:
            rc_parts.append(cells)
            rn_parts.append(conn[:, list(tmpl)])
    width = max(p.shape[1] for p in rn_parts)
    rc = np.concatenate(rc_parts).astype(np.int64)
    rn = np.concatenate(
        [
            np.pad(p, ((0, 0), (0, width - p.shape[1])), constant_values=-1)
            for p in rn_parts
        ]
    ).astype(np.int64)
    return rc, rn


def pair_records(rc: np.ndarray, rn: np.ndarray) -> dict:
    """Group face records that share the same node set (at most two per face).

    ``rc`` may be any integer cell label (row index or global id); the smaller label becomes the
    owner.  Returns arrays over faces: ``keys`` (sorted padded node ids per record), ``first``/
    ``second`` (record indices, ``second == first`` for single records), ``two`` (paired?),
    ``owner``/``neigh`` (cell labels, ``neigh = -1`` if single) and ``rec`` (the owner's record).

    Raises:
        ValueError: if a face is shared by more than two records.
    """
    n_rec = rc.size
    keys = _sorted_keys(rn)
    order = np.lexsort(keys.T[::-1])
    sk = keys[order]
    new = np.ones(n_rec, dtype=bool)
    new[1:] = np.any(sk[1:] != sk[:-1], axis=1)
    gstart = np.nonzero(new)[0]
    gsize = np.diff(np.append(gstart, n_rec))
    if np.any(gsize > 2):
        raise ValueError("non-manifold mesh: a face is shared by more than two cells")
    first = order[gstart]
    two = gsize == 2
    second = first.copy()
    second[two] = order[gstart[two] + 1]
    c1 = rc[first]
    c2 = np.where(two, rc[second], -1)
    swap = two & (c2 < c1)
    return {
        "keys": keys,
        "first": first,
        "second": second,
        "two": two,
        "owner": np.where(swap, c2, c1),
        "neigh": np.where(two, np.where(swap, c1, c2), -1),
        "rec": np.where(swap, second, first),
    }


def build_mesh(
    nodes: np.ndarray,
    cell_nodes: Csr,
    cell_types: np.ndarray,
    *,
    boundary_faces: np.ndarray | None = None,
    boundary_tags: np.ndarray | None = None,
    boundary_tagger: Callable[[np.ndarray], np.ndarray] | None = None,
    patch_names: dict[int, str] | None = None,
    patch_kinds: dict[str, str] | None = None,
    cell_zones: dict[str, np.ndarray] | None = None,
) -> Mesh:
    """Discover faces, orient them, group boundary faces into patches.

    Args:
        nodes: ``(n_nodes, 3)`` coordinates.
        cell_nodes: CSR cell->node connectivity (zero-based).
        cell_types: Gmsh element type id of every cell.
        boundary_faces: optional ``(M, K)`` node ids of tagged boundary faces,
            padded with ``-1``.
        boundary_tags: ``(M,)`` tag of each entry of ``boundary_faces``.
        boundary_tagger: alternative to ``boundary_faces``: called with the
            centres of boundary faces, returns one tag per face.
        patch_names: ``tag -> name``.  Untagged boundary faces go to a final
            patch called ``defaultFaces`` (tag ``-1``).
        patch_kinds: ``name -> kind`` (default ``"patch"``).
        cell_zones: ``name -> cell ids``.

    Raises:
        ValueError: on non-manifold faces (shared by more than two cells) or
            mixed-dimension cells.
    """
    nodes = np.asarray(nodes, dtype=np.float64)
    types = np.asarray(cell_types)
    dims = {get_element_type(t).dim for t in np.unique(types)}
    if len(dims) != 1:
        raise ValueError(f"cells of mixed dimension: {sorted(dims)}")
    dim = dims.pop()
    if (
        dim == 2
        and nodes.size
        and np.ptp(nodes[:, 2]) > 1e-9 * max(np.ptp(nodes[:, :2]), 1e-300)
    ):
        log.warning("2-D mesh is not planar in z; geometry assumes the xy-plane")

    rc, rn = face_records(cell_nodes, types)
    pr = pair_records(rc, rn)
    keys, rec, owner, neigh = pr["keys"], pr["rec"], pr["owner"], pr["neigh"]
    rows = rn[rec]
    fn = Csr.from_counts((rows >= 0).sum(1), rows[rows >= 0])

    # ---- 3. geometry and orientation (outward from owner) -----------------
    fc, sf = geo.face_geometry(nodes, fn)
    cest = cell_nodes.reduce_sum(nodes[cell_nodes.indices]) / cell_nodes.counts[:, None]
    flip = np.einsum("ij,ij->i", sf, fc - cest[owner]) < 0
    fn = reverse_rows(fn, flip)
    sf[flip] *= -1.0

    # ---- 4. boundary patches ----------------------------------------------
    bmask = neigh < 0
    tags = np.full(int(bmask.sum()), -1, dtype=np.int64)
    if boundary_tagger is not None:
        tags = np.asarray(boundary_tagger(fc[bmask]), dtype=np.int64)
    elif boundary_faces is not None and len(boundary_faces):
        tags = _match_tags(
            keys[rec][bmask],
            _sorted_keys(np.asarray(boundary_faces)),
            np.asarray(boundary_tags, dtype=np.int64),
        )
    names = dict(patch_names or {})
    present = set(np.unique(tags).tolist())
    tag_list = sorted((set(names) | present) - {-1})
    if -1 in present:
        names[-1] = "defaultFaces"
        tag_list.append(-1)
    rank_of_tag = {t: i for i, t in enumerate(tag_list)}
    prank = np.array([rank_of_tag[t] for t in tags], dtype=np.int64)

    # ---- 5. final face ordering -------------------------------------------
    iidx = np.nonzero(~bmask)[0]
    iidx = iidx[np.lexsort((neigh[iidx], owner[iidx]))]
    bidx = np.nonzero(bmask)[0]
    bidx = bidx[np.lexsort((owner[bidx], prank))]
    perm = np.concatenate([iidx, bidx])

    patches, pos = [], iidx.size
    sizes = np.bincount(prank, minlength=len(tag_list))
    for t, size in zip(tag_list, sizes):
        nm = names.get(t, f"patch{t}")
        patches.append(
            Patch(nm, (patch_kinds or {}).get(nm, "patch"), pos, int(size), t)
        )
        pos += int(size)

    return Mesh(
        dim,
        nodes,
        cell_nodes,
        types,
        fn.take(perm),
        owner[perm],
        neigh[iidx],
        patches,
        face_centers=fc[perm],
        face_sf=sf[perm],
        cell_zones=cell_zones,
    )
