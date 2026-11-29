"""Structured box meshes (quads in 2-D, hexahedra in 3-D) for tests and demos."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .builder import build_mesh
from .csr import Csr
from .mesh import Mesh

_NAMES = ["xmin", "xmax", "ymin", "ymax", "zmin", "zmax"]


def box_tagger(origin, lengths):
    """Boundary tagger for an axis-aligned box: face centres -> tags 1..2*dim (-1 inside)."""
    lo = np.asarray(origin, dtype=float)
    hi = lo + np.asarray(lengths, dtype=float)
    dim = lo.size
    tol = 1e-9 * float(np.max(hi - lo))

    def tagger(fc: np.ndarray) -> np.ndarray:
        tag = np.full(fc.shape[0], -1, dtype=np.int64)
        for d in range(dim - 1, -1, -1):  # earlier directions win at corners
            tag[np.abs(fc[:, d] - hi[d]) < tol] = 2 * d + 2
            tag[np.abs(fc[:, d] - lo[d]) < tol] = 2 * d + 1
        return tag

    return tagger


def structured_box(
    shape: Sequence[int],
    lengths: Sequence[float] | None = None,
    origin: Sequence[float] | None = None,
    periodic: Sequence[bool] | None = None,
) -> Mesh:
    """Create a uniform box mesh.

    Args:
        shape: cells per direction, ``(nx, ny)`` or ``(nx, ny, nz)``.
        lengths: box size per direction (default 1).
        origin: lower corner (default 0).

    Patches are named ``xmin, xmax, ymin, ymax[, zmin, zmax]`` (tags 1..2*dim).
    ``periodic[d]=True`` merges the ``d``-direction pair into internal periodic faces
    (see :func:`fvm_mesh.core.periodic.make_periodic`); those patches then disappear.
    """
    shape = tuple(int(s) for s in shape)
    dim = len(shape)
    if dim not in (2, 3) or min(shape) < 1:
        raise ValueError("shape must be 2 or 3 positive integers")
    lengths = np.ones(dim) if lengths is None else np.asarray(lengths, dtype=float)
    origin = np.zeros(dim) if origin is None else np.asarray(origin, dtype=float)

    axes = [
        origin[d] + lengths[d] * np.linspace(0.0, 1.0, shape[d] + 1) for d in range(dim)
    ]
    grids = np.meshgrid(*axes, indexing="ij")
    nodes = np.zeros((grids[0].size, 3))
    for d in range(dim):
        nodes[:, d] = grids[d].ravel()

    nid = np.arange(nodes.shape[0]).reshape(tuple(s + 1 for s in shape))
    if dim == 2:
        c = [nid[:-1, :-1], nid[1:, :-1], nid[1:, 1:], nid[:-1, 1:]]
        etype = 3
    else:
        c = [
            nid[:-1, :-1, :-1], nid[1:, :-1, :-1], nid[1:, 1:, :-1], nid[:-1, 1:, :-1],
            nid[:-1, :-1, 1:], nid[1:, :-1, 1:], nid[1:, 1:, 1:], nid[:-1, 1:, 1:],
        ]  # fmt: skip
        etype = 5
    conn = np.stack([a.ravel() for a in c], axis=1)
    cells = Csr.from_counts(np.full(conn.shape[0], conn.shape[1]), conn.ravel())

    tagger = box_tagger(origin, lengths)

    mesh = build_mesh(
        nodes,
        cells,
        np.full(conn.shape[0], etype),
        boundary_tagger=tagger,
        patch_names={i + 1: _NAMES[i] for i in range(2 * dim)},
    )
    if periodic is not None and any(periodic):
        from .periodic import make_periodic

        if len(periodic) != dim:
            raise ValueError("periodic needs one flag per direction")
        pairs = []
        for d in range(dim):
            if periodic[d]:
                off = np.zeros(3)
                off[d] = lengths[d]
                pairs.append((_NAMES[2 * d], _NAMES[2 * d + 1], off))
        mesh = make_periodic(mesh, pairs)
    return mesh
