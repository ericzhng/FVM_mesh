# -*- coding: utf-8 -*-
"""
Legacy mesh partitioning for :class:`PolyMesh` (deprecated).

New code should use :func:`fvm_mesh.core.partition_mesh`.  This module now
delegates to the same algorithms, so METIS is taken from ``pymetis`` (works on
all platforms) instead of a bundled Windows-only DLL.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Optional

import numpy as np
from scipy.sparse import csr_matrix

from ..core.partition import metis_graph, rcb

if TYPE_CHECKING:
    from .poly_mesh import PolyMesh


def partition_mesh(
    mesh: "PolyMesh",
    n_parts: int,
    method: str = "auto",
    cell_weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Partitions mesh cells into ``n_parts`` parts.

    Args:
        mesh: The mesh object to partition.
        n_parts: The number of partitions.
        method: ``'metis'`` (needs ``pymetis``), ``'hierarchical'`` (recursive
            coordinate bisection) or ``'auto'`` (metis if installed, else
            hierarchical).
        cell_weights: Optional positive weight for each cell.

    Returns:
        A numpy array of partition IDs for each cell.
    """
    if n_parts <= 1:
        return np.zeros(mesh.n_cells, dtype=int)
    weights = None if cell_weights is None else np.asarray(cell_weights, dtype=float)

    if method == "auto":
        try:
            import pymetis  # noqa: F401

            method = "metis"
        except ImportError:
            warnings.warn("pymetis not installed; using 'hierarchical' partitioning")
            method = "hierarchical"
    if method == "metis":
        return np.asarray(metis_graph(_adjacency(mesh), n_parts, weights), dtype=int)
    if method == "hierarchical":
        if mesh.cell_centroids.size == 0:
            mesh._compute_cell_centroids()
        return rcb(mesh.cell_centroids, n_parts, weights).astype(int)
    raise NotImplementedError(f"Partition method '{method}' not implemented")


def _adjacency(mesh: "PolyMesh") -> csr_matrix:
    """Symmetric cell adjacency matrix built from ``mesh.cell_neighbors``."""
    if mesh.cell_neighbors.size == 0:
        mesh.analyze_mesh()
    rows = np.repeat(np.arange(mesh.n_cells), mesh.cell_neighbors.shape[1])
    cols = mesh.cell_neighbors.ravel()
    keep = (cols >= 0) & (cols != rows)
    adj = csr_matrix(
        (np.ones(int(keep.sum()), dtype=np.int8), (rows[keep], cols[keep])),
        shape=(mesh.n_cells, mesh.n_cells),
    )
    adj.data[:] = 1  # collapse duplicate entries
    return adj


def print_partition_summary(parts: np.ndarray) -> None:
    """Prints a summary of the cell distribution across partitions."""
    print("--- Partition Summary ---")
    if parts.size == 0:
        print("No partitions found.")
        return
    n_parts = int(np.max(parts) + 1)
    counts = np.bincount(parts, minlength=n_parts)
    print(f"Number of partitions: {n_parts}")
    for p, count in enumerate(counts):
        print(f"  Partition {p}: {count} cells")
