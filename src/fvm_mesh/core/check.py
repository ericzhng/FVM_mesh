"""Mesh and decomposition validation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .mesh import Mesh


@dataclass
class CheckReport:
    """Result of a validation: ``errors`` make it fail, ``warnings`` do not; ``stats`` holds quality figures."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, float] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """True if no errors were found."""
        return not self.errors

    def __str__(self) -> str:
        lines = ["mesh check: " + ("OK" if self.ok else "FAILED")]
        lines += [f"  error:   {e}" for e in self.errors]
        lines += [f"  warning: {w}" for w in self.warnings]
        lines += [f"  {k}: {v:.6g}" for k, v in self.stats.items()]
        return "\n".join(lines)


def check_mesh(
    mesh: Mesh,
    *,
    closure_tol: float = 1e-10,
    max_non_orthogonality: float = 70.0,
    max_skewness: float = 4.0,
) -> CheckReport:
    """Validate topology and geometry; never raises, returns a report."""
    r = CheckReport()
    ni, nf = mesh.n_internal_faces, mesh.n_faces
    part = mesh.partition

    if mesh.owner.size != nf or (mesh.owner.size and mesh.owner.max() >= mesh.n_cells):
        r.errors.append("owner array is inconsistent with faces/cells")
        return r
    if ni and mesh.neighbour.max() >= mesh.n_cells:
        r.errors.append("neighbour index out of range")
        return r
    if np.any(mesh.face_nodes.counts < 2):
        r.errors.append("face with fewer than 2 nodes")

    # patches must tile the boundary range exactly
    pos = ni
    for p in mesh.patches:
        if p.start != pos:
            r.errors.append(f"patch {p.name!r} starts at {p.start}, expected {pos}")
        pos = p.start + p.size
    if pos != nf:
        r.errors.append(f"patches cover faces up to {pos}, mesh has {nf}")
    if any(p.name == "defaultFaces" and p.size for p in mesh.patches):
        r.warnings.append("some boundary faces have no physical group (defaultFaces)")

    # owner < neighbour (not on interface faces of a partitioned mesh)
    n_check = part.n_inner_faces if part else ni
    if np.any(mesh.owner[:n_check] >= mesh.neighbour[:n_check]):
        r.errors.append("internal faces violate owner < neighbour")

    # orientation: Sf must point owner -> neighbour
    if ni and np.any(np.einsum("ij,ij->i", mesh.face_sf[:ni], mesh.face_d[:ni]) <= 0):
        r.errors.append("face area vector does not point from owner to neighbour")

    # volumes and closedness on cells with complete face lists
    n_own = mesh.n_owned_cells
    if np.any(mesh.cell_volumes[:n_own] <= 0):
        r.errors.append(
            f"{int((mesh.cell_volumes[:n_own] <= 0).sum())} owned cells with non-positive volume"
        )
    cf = mesh.cell_faces
    if n_own:
        sf = mesh.face_sf[cf.indices] * mesh.cell_face_signs[:, None]
        rid = cf.row_ids
        sel = rid < n_own
        rs = rid[sel]  # bincount is much faster than np.add.at on large meshes
        net = np.stack(
            [np.bincount(rs, weights=sf[sel, d], minlength=n_own) for d in range(3)],
            axis=1,
        )
        mag = np.bincount(rs, weights=np.linalg.norm(sf[sel], axis=1), minlength=n_own)
        rel = np.linalg.norm(net, axis=1) / np.maximum(mag, 1e-300)
        r.stats["max_cell_closure_error"] = float(rel.max())
        if rel.max() > closure_tol:
            r.errors.append(
                f"cells are not closed (max relative error {rel.max():.2e})"
            )

    if mesh.face_shift is not None and mesh.face_shift.shape != (ni, 3):
        r.errors.append("face_shift must have one row per internal face")
    if mesh.periodic:
        r.stats["n_periodic_faces"] = float(mesh.periodic_faces.size)
        if part is None and mesh.periodic_faces.size != sum(
            p.n_faces for p in mesh.periodic
        ):
            r.errors.append("periodic face count does not match the periodic records")

    used = np.zeros(mesh.n_nodes, dtype=bool)
    used[mesh.cell_nodes.indices] = True
    if not used.all():
        r.warnings.append(f"{int((~used).sum())} unused nodes")

    if nf:
        r.stats["max_non_orthogonality_deg"] = float(mesh.face_non_orthogonality.max())
        r.stats["max_skewness"] = float(mesh.face_skewness.max())
        r.stats["min_cell_volume"] = float(mesh.cell_volumes.min())
        r.stats["max_cell_volume"] = float(mesh.cell_volumes.max())
        if mesh.face_non_orthogonality.max() > max_non_orthogonality:
            r.warnings.append(
                f"max non-orthogonality {mesh.face_non_orthogonality.max():.1f} deg"
            )
        if mesh.face_skewness.max() > max_skewness:
            r.warnings.append(f"max skewness {mesh.face_skewness.max():.2f}")
    return r


def check_decomposition(
    locals_: Sequence[Mesh], global_mesh: Mesh | None = None
) -> CheckReport:
    """Cross-rank consistency of a complete set of local meshes."""
    r = CheckReport()
    if any(m.partition is None for m in locals_):
        r.errors.append("non-partitioned mesh given: decompose() the mesh first")
        return r
    by_rank = {m.partition.rank: m for m in locals_}
    if len(by_rank) != len(locals_):
        r.errors.append("duplicate ranks among the local meshes")
        return r
    n_global = next(iter(by_rank.values())).partition.n_global_cells
    if len(by_rank) == next(iter(by_rank.values())).partition.n_ranks:
        owned = np.concatenate(
            [m.partition.cell_gid[: m.n_owned_cells] for m in locals_]
        )
        if owned.size != n_global or np.unique(owned).size != n_global:
            r.errors.append("owned cells do not tile the global mesh exactly once")
        if global_mesh is not None:
            tot = sum(m.cell_volumes[: m.n_owned_cells].sum() for m in locals_)
            ref = global_mesh.cell_volumes.sum()
            if abs(tot - ref) > 1e-10 * abs(ref):
                r.errors.append("owned volumes do not sum to the global volume")

    for a in locals_:
        pa = a.partition
        for k, s in enumerate(pa.comm.neighbor_ranks):
            if s not in by_rank:
                continue
            b = by_rank[int(s)]
            sent = pa.cell_gid[pa.comm.send[k]]
            got = b.partition.cell_gid[b.partition.comm.recv_from(pa.rank)]
            if not np.array_equal(sent, got):
                r.errors.append(f"send {pa.rank}->{s} does not match recv on rank {s}")
            elif not np.allclose(
                a.cell_centers[pa.comm.send[k]],
                b.cell_centers[b.partition.comm.recv_from(pa.rank)],
            ):
                r.errors.append(f"halo geometry {pa.rank}->{s} differs from owner")
        for s, lo, hi in zip(
            pa.interface_ranks, pa.interface_offsets[:-1], pa.interface_offsets[1:]
        ):
            if int(s) in by_rank:
                b = by_rank[int(s)].partition
                j = int(np.nonzero(b.interface_ranks == pa.rank)[0][0])
                fb = b.face_gid[b.interface_offsets[j] : b.interface_offsets[j + 1]]
                if not np.array_equal(pa.face_gid[lo:hi], fb):
                    r.errors.append(f"interface faces {pa.rank}<->{s} differ")
    return r
