"""Periodic (translation) boundaries by merging matched patch faces into internal faces.

After :func:`make_periodic` a periodic pair no longer exists as boundary patches: every face of
patch A is paired with its image on patch B and becomes an ordinary *internal* face between the
two cells.  Everything downstream (cell adjacency, partitioning, halos, operators, file formats)
therefore works unchanged.  Only geometry needs to know the images: ``mesh.face_shift`` holds, for
each internal face, the vector to add to the *neighbour* cell centre to obtain its image next to
the owner (zero for ordinary faces).  ``face_d``, ``face_weights``, ``face_delta_coeffs``,
non-orthogonality and skewness already include it; use it yourself for anything that needs the
neighbour position (e.g. least-squares gradients).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .mesh import Mesh, Patch


@dataclass
class PeriodicPair:
    """Record of a merged periodic pair: ``x_B = x_A + offset``."""

    name_a: str
    name_b: str
    offset: tuple[float, float, float]
    n_faces: int


PairSpec = tuple[str, str] | tuple[str, str, Sequence[float]]


def make_periodic(mesh: Mesh, pairs: Sequence[PairSpec], tol: float = 1e-6) -> Mesh:
    """Return a new mesh in which the given patch pairs are merged into internal faces.

    Args:
        mesh: a global (un-partitioned) mesh.
        pairs: ``(name_a, name_b)`` or ``(name_a, name_b, offset)`` with ``x_B = x_A + offset``.
            Without ``offset`` it is taken from the patch face centroids (valid when the two
            patches are translated copies of each other).
        tol: matching tolerance relative to the mesh bounding-box diagonal.

    Raises:
        ValueError: patches of different size, faces that cannot be matched one-to-one,
            unequal face areas, or a periodic direction only one cell wide.
    """
    if mesh.partition is not None:
        raise ValueError("make_periodic works on the global mesh, before decompose()")
    ni, nf = mesh.n_internal_faces, mesh.n_faces
    owner = mesh.owner.astype(np.int64)
    extent = float(np.linalg.norm(np.ptp(mesh.nodes, axis=0))) or 1.0

    src_parts = [np.arange(ni)]
    own_parts = [owner[:ni]]
    nei_parts = [mesh.neighbour.astype(np.int64)]
    shift_parts = [np.zeros((ni, 3)) if mesh.face_shift is None else mesh.face_shift]
    removed = np.zeros(nf, dtype=bool)
    records = list(mesh.periodic)

    for spec in pairs:
        name_a, name_b = spec[0], spec[1]
        pa, pb = mesh.patch(name_a), mesh.patch(name_b)
        if pa is pb:
            raise ValueError("a patch cannot be periodic with itself")
        fa = np.arange(pa.start, pa.start + pa.size)
        fb = np.arange(pb.start, pb.start + pb.size)
        if fa.size == 0 or fa.size != fb.size:
            raise ValueError(
                f"periodic patches {name_a!r} ({fa.size} faces) and {name_b!r} ({fb.size} faces) "
                "must be non-empty and have the same number of faces"
            )
        if len(spec) > 2 and spec[2] is not None:
            offset = np.asarray(spec[2], dtype=float)
        else:
            offset = mesh.face_centers[fb].mean(axis=0) - mesh.face_centers[fa].mean(
                axis=0
            )

        dist, j = cKDTree(mesh.face_centers[fb]).query(mesh.face_centers[fa] + offset)
        if dist.max() > tol * extent or np.unique(j).size != j.size:
            raise ValueError(
                f"faces of {name_a!r} do not map one-to-one onto {name_b!r} with offset "
                f"{offset.tolist()} (worst mismatch {dist.max():.3e}); pass the offset explicitly"
            )
        fb_m = fb[j]
        if not np.allclose(
            mesh.face_areas[fa], mesh.face_areas[fb_m], rtol=1e-6, atol=0.0
        ):
            raise ValueError(
                f"matched faces of {name_a!r}/{name_b!r} have different areas"
            )

        ca, cb = owner[fa], owner[fb_m]
        if np.any(ca == cb):
            raise ValueError(
                f"periodic direction {name_a!r}/{name_b!r} is only one cell wide; "
                "a cell would be its own neighbour"
            )
        swap = cb < ca  # keep owner < neighbour
        src_parts.append(
            np.where(swap, fb_m, fa)
        )  # the owner's own face carries outward geometry
        own_parts.append(np.where(swap, cb, ca))
        nei_parts.append(np.where(swap, ca, cb))
        shift_parts.append(np.where(swap[:, None], offset, -offset))
        removed[fa] = removed[fb_m] = True
        records.append(
            PeriodicPair(name_a, name_b, tuple(float(x) for x in offset), int(fa.size))
        )

    src = np.concatenate(src_parts)
    own, nei, shift = (
        np.concatenate(own_parts),
        np.concatenate(nei_parts),
        np.concatenate(shift_parts),
    )
    order = np.lexsort((nei, own))
    kept_b = np.nonzero(~removed[ni:])[0] + ni
    src_all = np.concatenate([src[order], kept_b])
    n_int = src.size

    patches, pos = [], n_int
    merged = {r.name_a for r in records} | {r.name_b for r in records}
    for p in mesh.patches:
        if p.name in merged:
            continue
        patches.append(Patch(p.name, p.kind, pos, p.size, p.tag))
        pos += p.size

    return Mesh(
        mesh.dim,
        mesh.nodes,
        mesh.cell_nodes,
        mesh.cell_types,
        mesh.face_nodes.take(src_all),
        np.concatenate([own[order], owner[kept_b]]),
        nei[order],
        patches,
        face_centers=mesh.face_centers[src_all],
        face_sf=mesh.face_sf[src_all],
        cell_centers=mesh.cell_centers,
        cell_volumes=mesh.cell_volumes,
        cell_zones=mesh.cell_zones,
        face_shift=shift[order],
        periodic=records,
    )
