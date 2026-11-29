"""Cell partitioning: METIS (via ``pymetis``), recursive bisection, Morton curve."""

from __future__ import annotations

import warnings

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from .mesh import Mesh


def cell_adjacency(mesh: Mesh) -> csr_matrix:
    """Symmetric face-adjacency matrix (pattern only) of all cells."""
    o = mesh.owner[: mesh.n_internal_faces].astype(np.int64)
    n = mesh.neighbour.astype(np.int64)
    rows = np.concatenate([o, n])
    cols = np.concatenate([n, o])
    return coo_matrix(
        (np.ones(rows.size, dtype=np.int8), (rows, cols)), shape=(mesh.n_cells,) * 2
    ).tocsr()


def partition_mesh(
    mesh: Mesh,
    n_parts: int,
    method: str = "auto",
    cell_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Assign every cell to one of ``n_parts`` parts.

    Args:
        method: ``"metis"`` (needs ``pymetis``; minimises cut), ``"rcb"``
            (recursive coordinate bisection), ``"morton"`` (Z-order curve), or
            ``"auto"`` (metis if available, else rcb with a warning).
        cell_weights: optional per-cell load, positive.

    Returns:
        ``int32`` array of part ids, shape ``(n_cells,)``.  Parts are never empty
        unless ``n_parts > n_cells``.
    """
    if n_parts < 1:
        raise ValueError("n_parts must be >= 1")
    if n_parts == 1:
        return np.zeros(mesh.n_cells, dtype=np.int32)
    w = None if cell_weights is None else np.asarray(cell_weights, dtype=float)
    if w is not None and (w.shape != (mesh.n_cells,) or np.any(w <= 0)):
        raise ValueError("cell_weights must be positive with one entry per cell")

    if method == "auto":
        try:
            import pymetis  # noqa: F401

            method = "metis"
        except ImportError:
            warnings.warn("pymetis not installed; falling back to 'rcb' partitioning")
            method = "rcb"
    if method == "metis":
        parts = _metis(mesh, n_parts, w)
    elif method in ("rcb", "hierarchical"):
        parts = rcb(mesh.cell_centers, n_parts, w)
    elif method == "morton":
        parts = morton(mesh.cell_centers, n_parts, w)
    else:
        raise NotImplementedError(f"unknown partition method {method!r}")
    return parts.astype(np.int32)


def _metis(mesh: Mesh, n_parts: int, w: np.ndarray | None) -> np.ndarray:
    return metis_graph(cell_adjacency(mesh), n_parts, w)


def metis_graph(
    adj: csr_matrix, n_parts: int, w: np.ndarray | None = None
) -> np.ndarray:
    """Partition a symmetric adjacency matrix with METIS; ``w`` are vertex weights."""
    try:
        import pymetis
    except ImportError as exc:
        raise ImportError(
            "method='metis' requires pymetis (pip install pymetis)"
        ) from exc
    vw = (
        None
        if w is None
        else np.maximum(1, np.round(w / w.min() * 100)).astype(np.int64).tolist()
    )
    _, parts = pymetis.part_graph(
        n_parts, xadj=adj.indptr.tolist(), adjncy=adj.indices.tolist(), vweights=vw
    )
    return np.asarray(parts)


def rcb(centers: np.ndarray, n_parts: int, w: np.ndarray | None) -> np.ndarray:
    """Weighted recursive coordinate bisection for any ``n_parts``."""
    n = centers.shape[0]
    w = np.ones(n) if w is None else w
    parts = np.zeros(n, dtype=np.int64)

    def split(ids: np.ndarray, first: int, k: int) -> None:
        if k == 1 or ids.size == 0:
            parts[ids] = first
            return
        pts = centers[ids]
        axis = int(np.argmax(np.ptp(pts, axis=0)))
        order = ids[np.argsort(pts[:, axis], kind="stable")]
        k_left = k // 2
        cum = np.cumsum(w[order])
        target = cum[-1] * k_left / k
        c = int(np.searchsorted(cum, target))  # first prefix reaching the target
        below = cum[c - 1] if c > 0 else 0.0
        cut = c + 1 if cum[min(c, cum.size - 1)] - target <= target - below else c
        if order.size >= k:  # keep at least one cell per part on each side
            cut = int(np.clip(cut, k_left, order.size - (k - k_left)))
        else:
            cut = int(np.clip(cut, 1, max(order.size - 1, 1)))
        split(order[:cut], first, k_left)
        split(order[cut:], first + k_left, k - k_left)

    split(np.arange(n), 0, n_parts)
    return parts


def morton_codes(centers: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """60-bit Morton (Z-order) code of every point, quantised to 20 bits per axis in ``[lo, hi]``."""
    q = ((centers - lo) / np.maximum(hi - lo, 1e-300) * (2**20 - 1)).astype(np.uint64)

    def spread(x):  # insert two zero bits between bits (21-bit input)
        x = (x | (x << np.uint64(32))) & np.uint64(0x1F00000000FFFF)
        x = (x | (x << np.uint64(16))) & np.uint64(0x1F0000FF0000FF)
        x = (x | (x << np.uint64(8))) & np.uint64(0x100F00F00F00F00F)
        x = (x | (x << np.uint64(4))) & np.uint64(0x10C30C30C30C30C3)
        x = (x | (x << np.uint64(2))) & np.uint64(0x1249249249249249)
        return x

    return (
        spread(q[:, 0])
        | (spread(q[:, 1]) << np.uint64(1))
        | (spread(q[:, 2]) << np.uint64(2))
    )


def morton(centers: np.ndarray, n_parts: int, w: np.ndarray | None) -> np.ndarray:
    """Weighted Morton-curve partition of ``centers`` into ``n_parts``."""
    n = centers.shape[0]
    code = morton_codes(centers, centers.min(axis=0), centers.max(axis=0))
    order = np.argsort(code, kind="stable")
    cum = np.cumsum(np.ones(n) if w is None else w[order])
    part_sorted = np.minimum((cum - 1e-12) / cum[-1] * n_parts, n_parts - 1).astype(
        np.int64
    )
    parts = np.empty(n, dtype=np.int64)
    parts[order] = part_sorted
    return parts


def partition_summary(parts: np.ndarray, mesh: Mesh | None = None) -> str:
    """Human-readable load-balance (and, with ``mesh``, edge-cut) summary."""
    n_parts = int(parts.max()) + 1
    counts = np.bincount(parts, minlength=n_parts)
    out = [
        (
            f"{n_parts} parts, cells/part min {counts.min()} max {counts.max()}, "
            f"imbalance {counts.max() / counts.mean():.3f}"
        )
    ]
    if mesh is not None:
        o = parts[mesh.owner[: mesh.n_internal_faces]]
        n = parts[mesh.neighbour]
        out.append(
            f"cut faces {int(np.count_nonzero(o != n))} of {mesh.n_internal_faces}"
        )
    return "; ".join(out)
