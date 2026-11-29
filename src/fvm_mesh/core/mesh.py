"""Face-based unstructured mesh (OpenFOAM-style owner/neighbour layout).

Face ordering
-------------
``[ internal faces | patch 0 | patch 1 | ... ]``.  Internal faces are sorted
by (owner, neighbour) with ``owner < neighbour``; boundary faces of each patch
are contiguous.  In a partitioned mesh the internal range ends with the
*interface faces* (between an owned and a halo cell), grouped by neighbouring
rank in ascending global-face-id order.  Interface faces keep their global
orientation so both ranks hold bit-identical face data; there the owner may be
the halo cell and ``owner < neighbour`` need not hold.

Cell ordering (partitioned meshes)
----------------------------------
``[ owned inner | owned interface | halo layer 1 | halo layer 2 | ... ]``;
within a halo layer cells are grouped by owning rank, then global id.  "Inner" cells are not sent to any
neighbour, which allows communication/computation overlap.

All arrays are flat, C-contiguous NumPy arrays (local indices ``int32``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import geometry as geo
from .csr import Csr, as_index


@dataclass
class Patch:
    """A contiguous range of boundary faces."""

    name: str
    kind: str  # "patch", "wall", "symmetry", "empty", ...
    start: int
    size: int
    tag: int = 0

    @property
    def faces(self) -> slice:
        """Slice of the face arrays covered by this patch."""
        return slice(self.start, self.start + self.size)


@dataclass
class CommPlan:
    """Halo-exchange plan in CSR form; row *k* belongs to ``neighbor_ranks[k]``.

    ``send`` holds local owned-cell indices, ``recv`` local halo-cell indices.
    Both are sorted by global cell id, so the two sides of a pair agree.
    """

    neighbor_ranks: np.ndarray
    send: Csr
    recv: Csr

    def _k(self, rank: int) -> int:
        hit = np.nonzero(self.neighbor_ranks == rank)[0]
        if hit.size == 0:
            raise KeyError(f"rank {rank} is not a neighbour")
        return int(hit[0])

    def send_to(self, rank: int) -> np.ndarray:
        """Local owned-cell indices sent to ``rank`` (sorted by global id)."""
        return self.send[self._k(rank)]

    def recv_from(self, rank: int) -> np.ndarray:
        """Local halo-cell indices received from ``rank`` (sorted by global id)."""
        return self.recv[self._k(rank)]


@dataclass
class PartitionInfo:
    """Parallel metadata attached to a rank-local :class:`Mesh`."""

    rank: int
    n_ranks: int
    n_global_cells: int
    n_owned_cells: int
    n_inner_cells: int
    cell_gid: np.ndarray  # (n_cells,)  int64
    node_gid: np.ndarray  # (n_nodes,)  int64
    face_gid: np.ndarray  # (n_faces,)  int64
    halo_owner: np.ndarray  # (n_halo,) owning rank of each halo cell
    halo_layer: np.ndarray  # (n_halo,) 1-based halo layer
    comm: CommPlan
    n_inner_faces: int  # internal faces with both cells owned
    interface_ranks: np.ndarray  # neighbouring ranks that own interface faces
    interface_offsets: np.ndarray  # face ranges: [off[k], off[k+1]) <-> rank k


class Mesh:
    """Unstructured finite-volume mesh with owner/neighbour faces.

    Prefer the factory functions (:func:`fvm_mesh.core.builder.build_mesh`,
    :func:`fvm_mesh.core.io_gmsh.read_gmsh`,
    :func:`fvm_mesh.core.structured.structured_box`) over the constructor.

    Geometry attributes (``n`` cells, ``nf`` faces):
        ``cell_centers (n,3)``, ``cell_volumes (n,)``, ``face_centers (nf,3)``,
        ``face_sf (nf,3)`` area vectors (owner -> neighbour), ``face_areas``,
        ``face_normals``, ``face_d`` (owner-centre to neighbour-centre or
        boundary-face-centre), ``face_weights`` (owner weight, 1 on boundary),
        ``face_delta_coeffs``, ``face_nonorth_delta_coeffs``,
        ``face_non_orthogonality`` (deg), ``face_skewness``.
        ``face_shift (n_internal,3)`` is ``None`` unless the mesh has periodic faces: add it to
        the neighbour centre to get its image next to the owner (see :mod:`.periodic`).
    """

    def __init__(
        self,
        dim: int,
        nodes: np.ndarray,
        cell_nodes: Csr,
        cell_types: np.ndarray,
        face_nodes: Csr,
        owner: np.ndarray,
        neighbour: np.ndarray,
        patches: list[Patch],
        *,
        face_centers: np.ndarray | None = None,
        face_sf: np.ndarray | None = None,
        cell_centers: np.ndarray | None = None,
        cell_volumes: np.ndarray | None = None,
        cell_zones: dict[str, np.ndarray] | None = None,
        partition: PartitionInfo | None = None,
        face_shift: np.ndarray | None = None,
        periodic: list | None = None,
    ) -> None:
        self.dim = int(dim)
        self.nodes = np.ascontiguousarray(nodes, dtype=np.float64)
        self.cell_nodes = cell_nodes
        self.cell_types = np.asarray(cell_types, dtype=np.int16)
        self.face_nodes = face_nodes
        self.owner = as_index(owner)
        self.neighbour = as_index(neighbour)
        self.n_internal_faces = int(self.neighbour.size)
        self.patches = list(patches)
        self.cell_zones = dict(cell_zones or {})
        self.partition = partition
        self.face_shift = (
            None
            if face_shift is None
            else np.ascontiguousarray(face_shift, dtype=np.float64)
        )
        self.periodic = list(periodic or [])  # PeriodicPair records (see core.periodic)

        self.n_nodes = self.nodes.shape[0]
        self.n_cells = len(cell_nodes)
        self.n_faces = len(face_nodes)

        self._build_cell_faces()
        if face_centers is None or face_sf is None:
            face_centers, face_sf = geo.face_geometry(self.nodes, self.face_nodes)
        self.face_centers = face_centers
        self.face_sf = face_sf
        self.face_areas = np.linalg.norm(face_sf, axis=1)
        self.face_normals = face_sf / np.maximum(self.face_areas, 1e-300)[:, None]

        if cell_centers is None or cell_volumes is None:
            cell_centers, cell_volumes = geo.cell_geometry(
                self.dim, self.cell_faces, self.cell_face_signs, face_centers, face_sf
            )
        self.cell_centers = cell_centers
        self.cell_volumes = cell_volumes
        self._compute_interpolation()

    # ------------------------------------------------------------------ build
    def _build_cell_faces(self) -> None:
        ni = self.n_internal_faces
        cells = np.concatenate([self.owner, self.neighbour]).astype(np.int64)
        faces = np.concatenate([np.arange(self.n_faces), np.arange(ni)]).astype(
            np.int64
        )
        signs = np.concatenate([np.ones(self.n_faces), -np.ones(ni)])
        order = np.lexsort((faces, cells))
        counts = np.bincount(cells, minlength=self.n_cells)
        self.cell_faces = Csr.from_counts(counts, as_index(faces[order]))
        self.cell_face_signs = np.ascontiguousarray(signs[order])

    def _compute_interpolation(self) -> None:
        r = geo.face_interpolation(
            self.n_internal_faces,
            self.owner,
            self.neighbour,
            self.face_centers,
            self.face_sf,
            self.cell_centers,
            self.face_shift,
        )
        self.face_d = r["d"]
        self.face_weights = r["weights"]
        self.face_delta_coeffs = r["delta_coeffs"]
        self.face_nonorth_delta_coeffs = r["nonorth_delta_coeffs"]
        self.face_non_orthogonality = r["non_orthogonality"]
        self.face_skewness = r["skewness"]

    # ------------------------------------------------------------ properties
    @property
    def periodic_faces(self) -> np.ndarray:
        """Indices of internal faces that wrap around a periodic boundary."""
        if self.face_shift is None:
            return np.empty(0, dtype=np.int32)
        return np.nonzero(np.any(self.face_shift != 0.0, axis=1))[0].astype(np.int32)

    @property
    def n_owned_cells(self) -> int:
        """Cells owned by this rank (all cells for a mesh that is not partitioned)."""
        return self.partition.n_owned_cells if self.partition else self.n_cells

    @property
    def n_halo_cells(self) -> int:
        """Halo cells copied from other ranks (0 for a mesh that is not partitioned)."""
        return self.n_cells - self.n_owned_cells

    @property
    def n_boundary_faces(self) -> int:
        """Number of faces on patches (all faces after the internal ones)."""
        return self.n_faces - self.n_internal_faces

    @property
    def cell_cells(self) -> Csr:
        """Face-neighbour cells of every cell (same order as ``cell_faces``)."""
        f = self.cell_faces.indices
        rid = self.cell_faces.row_ids
        interior = f < self.n_internal_faces
        other = np.full(f.size, -1, dtype=np.int64)
        is_owner = self.cell_face_signs > 0
        sel = interior & is_owner
        other[sel] = self.neighbour[f[sel]]
        sel = ~is_owner
        other[sel] = self.owner[f[sel]]
        keep = other >= 0
        counts = np.bincount(rid[keep], minlength=self.n_cells)
        return Csr.from_counts(counts, as_index(other[keep]))

    def to_device(self, backend="cupy"):
        """Lazy device view of this mesh (see :class:`fvm_mesh.core.device.DeviceMesh`)."""
        from .device import DeviceMesh

        return DeviceMesh(self, backend)

    def patch(self, name: str) -> Patch:
        """Return the patch called ``name``; raise ``KeyError`` listing the available names."""
        for p in self.patches:
            if p.name == name:
                return p
        raise KeyError(
            f"no patch named {name!r}; have {[p.name for p in self.patches]}"
        )

    # ------------------------------------------------------------------- misc
    def summary(self) -> str:
        """Multi-line human-readable description (sizes, volumes, patches, partition)."""
        n = self.n_owned_cells
        lines = [
            (
                f"Mesh {self.dim}D: {self.n_cells} cells, {self.n_faces} faces "
                f"({self.n_internal_faces} internal), {self.n_nodes} nodes"
            ),
            (
                f"  volume: owned total {self.cell_volumes[:n].sum():.6g}, "
                f"min {self.cell_volumes.min():.3e}, max {self.cell_volumes.max():.3e}"
            ),
        ]
        for p in self.patches:
            lines.append(f"  patch {p.name!r} [{p.kind}]: {p.size} faces")
        if self.partition:
            q = self.partition
            lines.append(
                f"  rank {q.rank}/{q.n_ranks}: owned {q.n_owned_cells} "
                f"({q.n_inner_cells} inner), halo {self.n_halo_cells}"
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"<Mesh {self.dim}D cells={self.n_cells} faces={self.n_faces}>"
