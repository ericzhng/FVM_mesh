"""Backend-agnostic reference FVM operators (NumPy or CuPy via :class:`DeviceMesh`).

These are small, deterministic building blocks (also used as GPU smoke tests and
benchmarks).  Results are only meaningful on owned cells: halo cells have
incomplete face lists.
"""

from __future__ import annotations

from .device import DeviceMesh



def face_to_cell_sum(dm: DeviceMesh, face_values):
    """Signed sum of per-face values (``(nf, ...)``) over each cell's faces."""
    trail = face_values.shape[1:]
    out = dm.face_to_cell @ face_values.reshape(dm.n_faces, -1)
    return out.reshape((dm.n_cells,) + trail)


def interpolate_to_faces(dm: DeviceMesh, phi, phi_boundary):
    """Linear interpolation on internal faces; ``phi_boundary`` on boundary faces."""
    xp = dm.backend.xp
    ni = dm.n_internal_faces
    out = xp.empty((dm.n_faces,) + phi.shape[1:], dtype=phi.dtype)
    w = dm.face_weights[:ni]
    w = w.reshape((ni,) + (1,) * (phi.ndim - 1))
    out[:ni] = w * phi[dm.owner[:ni]] + (1.0 - w) * phi[dm.neighbour]
    out[ni:] = phi_boundary
    return out


def gradient(dm: DeviceMesh, phi, phi_boundary):
    """Green-Gauss gradient of a scalar field: ``(n_cells, 3)``."""
    phi_f = interpolate_to_faces(dm, phi, phi_boundary)
    return face_to_cell_sum(dm, phi_f[:, None] * dm.face_sf) / dm.cell_volumes[:, None]


def divergence(dm: DeviceMesh, face_flux):
    """Divergence from per-face fluxes ``phi_f . Sf`` (shape ``(nf,)``)."""
    return face_to_cell_sum(dm, face_flux) / dm.cell_volumes
