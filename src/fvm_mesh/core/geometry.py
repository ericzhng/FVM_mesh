"""Vectorised geometry kernels for face-based meshes.

Conventions
-----------
* Face area vector ``Sf`` points from owner to neighbour and has magnitude
  equal to the face area (3-D) or edge length (2-D, unit thickness).
* 2-D meshes live in the xy-plane; a 2-D cell "volume" is its area.
* Cell volumes/centres use the pyramid (3-D) / triangle (2-D) decomposition
  around the mean face centre, valid for general polyhedra.
"""

from __future__ import annotations

import numpy as np

from .csr import Csr

_TINY = 1e-300


def face_geometry(nodes: np.ndarray, face_nodes: Csr) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(face_centers, face_area_vectors)`` for polygonal faces.

    Faces with two nodes are treated as 2-D edges whose normal is
    ``(dy, -dx, 0)``; all others use triangle decomposition about the mean node.
    """
    off, idx = face_nodes.offsets, face_nodes.indices
    counts = face_nodes.counts
    start = off[:-1]
    fid = face_nodes.row_ids
    pts = nodes[idx]

    pc = face_nodes.reduce_sum(pts) / counts[:, None]
    pos = np.arange(idx.size)
    nxt = pos + 1
    nxt[off[1:] - 1] = start
    pn = pts[nxt]
    a = 0.5 * np.cross(pts - pc[fid], pn - pc[fid])
    c = (pts + pn + pc[fid]) / 3.0

    sf = face_nodes.reduce_sum(a)
    mag = np.linalg.norm(sf, axis=1)
    hat = sf / np.maximum(mag, _TINY)[:, None]
    w = np.einsum("ij,ij->i", a, hat[fid])
    wsum = face_nodes.reduce_sum(w)
    centers = (
        face_nodes.reduce_sum(w[:, None] * c)
        / np.where(np.abs(wsum) > _TINY, wsum, 1.0)[:, None]
    )
    centers = np.where(np.abs(wsum)[:, None] > _TINY, centers, pc)

    two = counts == 2
    if two.any():
        p0 = nodes[idx[start[two]]]
        p1 = nodes[idx[start[two] + 1]]
        e = p1 - p0
        sf[two] = np.stack([e[:, 1], -e[:, 0], np.zeros(e.shape[0])], axis=1)
        centers[two] = 0.5 * (p0 + p1)
    return centers, sf


def cell_geometry(
    dim: int,
    cell_faces: Csr,
    cell_face_signs: np.ndarray,
    face_centers: np.ndarray,
    face_sf: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(cell_centers, cell_volumes)`` from complete cell-face lists."""
    f = cell_faces.indices
    cf = face_centers[f]
    sf = face_sf[f] * cell_face_signs[:, None]
    est = cell_faces.reduce_sum(cf) / cell_faces.counts[:, None]
    rid = cell_faces.row_ids
    vol_i = np.einsum("ij,ij->i", sf, cf - est[rid]) / dim
    pc = (dim * cf + est[rid]) / (dim + 1.0)
    vol = cell_faces.reduce_sum(vol_i)
    centers = (
        cell_faces.reduce_sum(vol_i[:, None] * pc)
        / np.where(np.abs(vol) > _TINY, vol, 1.0)[:, None]
    )
    centers = np.where(np.abs(vol)[:, None] > _TINY, centers, est)
    return centers, vol


def face_interpolation(
    n_internal: int,
    owner: np.ndarray,
    neighbour: np.ndarray,
    face_centers: np.ndarray,
    face_sf: np.ndarray,
    cell_centers: np.ndarray,
    neighbour_shift: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Per-face FVM interpolation data.

    Returns ``d`` (owner->neighbour or owner->boundary-face vector), ``weights``
    (owner weight; 1 on boundary faces), ``delta_coeffs`` (``1/|d|``),
    ``nonorth_delta_coeffs`` (``1/max(n.d, 0.05|d|)``), ``non_orthogonality``
    (degrees) and ``skewness`` (``|Cf - Ci| / |d|``, Ci = line/face intersection).
    ``neighbour_shift`` (``(n_internal, 3)``) is added to neighbour centres (periodic faces).
    """
    nf = face_sf.shape[0]
    co = cell_centers[owner]
    other = face_centers.copy()
    other[:n_internal] = cell_centers[neighbour]
    if neighbour_shift is not None:  # periodic faces: neighbour image next to the owner
        other[:n_internal] += neighbour_shift
    d = other - co
    area = np.linalg.norm(face_sf, axis=1)
    n = face_sf / np.maximum(area, _TINY)[:, None]
    dmag = np.maximum(np.linalg.norm(d, axis=1), _TINY)
    nd = np.einsum("ij,ij->i", n, d)

    weights = np.ones(nf)
    sn = np.einsum("ij,ij->i", n, face_centers - co)  # n.(Cf-Co)
    denom = np.where(np.abs(nd) > _TINY, nd, 1.0)
    weights[:n_internal] = (nd[:n_internal] - sn[:n_internal]) / denom[:n_internal]

    ci = co + (sn / denom)[:, None] * d
    skew = np.linalg.norm(face_centers - ci, axis=1) / dmag
    cosang = np.clip(nd / dmag, -1.0, 1.0)
    return {
        "d": d,
        "weights": weights,
        "delta_coeffs": 1.0 / dmag,
        "nonorth_delta_coeffs": 1.0 / np.maximum(nd, 0.05 * dmag),
        "non_orthogonality": np.degrees(np.arccos(cosang)),
        "skewness": skew,
    }
