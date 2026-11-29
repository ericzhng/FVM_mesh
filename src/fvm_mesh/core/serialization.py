"""Language-neutral on-disk format (``.npz``), readable from C++ via cnpy.

Schema version 1.  Every array is stored under a flat, C-contiguous key
(offsets ``int64``; local indices ``int32``; global ids ``int64``; floats ``float64``):

``format_version, dim, nodes, cell_types, cell_nodes_{offsets,indices},
face_nodes_{offsets,indices}, cell_faces_{offsets,indices}, cell_face_signs,
owner, neighbour, face_centers, face_sf, face_d, face_weights,
face_delta_coeffs, face_nonorth_delta_coeffs, face_non_orthogonality,
face_skewness, cell_centers, cell_volumes, patches_json, zone__<name>``,
optional ``face_shift`` (n_internal, 3) and ``periodic_json`` (periodic meshes) and,
for local meshes, ``part_*`` keys (see :class:`PartitionInfo`) plus
``part_comm_{ranks,send_offsets,send_indices,recv_offsets,recv_indices}``.
Patch json: ``[{"name","kind","start","size","tag"}, ...]``.

Keys not needed by Python (``cell_faces_*``, ``face_d`` ...) are stored for
C++ readers (``cpp/include/fvm_mesh/fvm_mesh.hpp``); the Python loader
recomputes them.  Pass ``compress=False`` for a zlib-free C++ build.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .csr import Csr, as_index
from .mesh import CommPlan, Mesh, PartitionInfo, Patch
from .periodic import PeriodicPair

FORMAT_VERSION = 1


def save_mesh(mesh: Mesh, path: str | Path, compress: bool = True) -> None:
    """Write ``mesh`` (global or rank-local) to a ``.npz`` file; see the module docstring for the schema."""
    d = {
        "format_version": np.int64(FORMAT_VERSION),
        "dim": np.int64(mesh.dim),
        "nodes": mesh.nodes,
        "cell_types": mesh.cell_types,
        "cell_nodes_offsets": mesh.cell_nodes.offsets,
        "cell_nodes_indices": as_index(mesh.cell_nodes.indices),
        "face_nodes_offsets": mesh.face_nodes.offsets,
        "face_nodes_indices": as_index(mesh.face_nodes.indices),
        "cell_faces_offsets": mesh.cell_faces.offsets,
        "cell_faces_indices": as_index(mesh.cell_faces.indices),
        "cell_face_signs": mesh.cell_face_signs.astype(np.int8),
        "owner": mesh.owner,
        "neighbour": mesh.neighbour,
        "face_centers": mesh.face_centers,
        "face_sf": mesh.face_sf,
        "face_d": mesh.face_d,
        "face_weights": mesh.face_weights,
        "face_delta_coeffs": mesh.face_delta_coeffs,
        "face_nonorth_delta_coeffs": mesh.face_nonorth_delta_coeffs,
        "face_non_orthogonality": mesh.face_non_orthogonality,
        "face_skewness": mesh.face_skewness,
        "cell_centers": mesh.cell_centers,
        "cell_volumes": mesh.cell_volumes,
        "patches_json": np.array(json.dumps([asdict(p) for p in mesh.patches])),
    }
    if mesh.face_shift is not None:
        d["face_shift"] = mesh.face_shift
        d["periodic_json"] = np.array(json.dumps([asdict(p) for p in mesh.periodic]))
    for name, ids in mesh.cell_zones.items():
        d[f"zone__{name}"] = as_index(ids)
    p = mesh.partition
    if p is not None:
        d.update(
            part_scalars=np.array(
                [
                    p.rank,
                    p.n_ranks,
                    p.n_global_cells,
                    p.n_owned_cells,
                    p.n_inner_cells,
                    p.n_inner_faces,
                ],
                dtype=np.int64,
            ),
            part_cell_gid=p.cell_gid,
            part_node_gid=p.node_gid,
            part_face_gid=p.face_gid,
            part_halo_owner=p.halo_owner,
            part_halo_layer=p.halo_layer,
            part_comm_ranks=p.comm.neighbor_ranks,
            part_comm_send_offsets=p.comm.send.offsets,
            part_comm_send_indices=p.comm.send.indices,
            part_comm_recv_offsets=p.comm.recv.offsets,
            part_comm_recv_indices=p.comm.recv.indices,
            part_interface_ranks=p.interface_ranks,
            part_interface_offsets=p.interface_offsets,
        )
    (np.savez_compressed if compress else np.savez)(path, **d)


def load_mesh(path: str | Path) -> Mesh:
    """Read a mesh written by :func:`save_mesh`; derived data is recomputed or taken from the file."""
    with np.load(path, allow_pickle=False) as z:
        v = int(z["format_version"])
        if v != FORMAT_VERSION:
            raise ValueError(f"unsupported mesh format version {v}")
        patches = [Patch(**q) for q in json.loads(str(z["patches_json"]))]
        zones = {k[6:]: z[k] for k in z.files if k.startswith("zone__")}
        shift = z["face_shift"] if "face_shift" in z.files else None
        periodic = []
        if "periodic_json" in z.files:
            for q in json.loads(str(z["periodic_json"])):
                q["offset"] = tuple(q["offset"])
                periodic.append(PeriodicPair(**q))
        part = None
        if "part_scalars" in z.files:
            s = z["part_scalars"]
            part = PartitionInfo(
                rank=int(s[0]), n_ranks=int(s[1]), n_global_cells=int(s[2]),
                n_owned_cells=int(s[3]), n_inner_cells=int(s[4]), n_inner_faces=int(s[5]),
                cell_gid=z["part_cell_gid"], node_gid=z["part_node_gid"],
                face_gid=z["part_face_gid"], halo_owner=z["part_halo_owner"],
                halo_layer=z["part_halo_layer"],
                comm=CommPlan(
                    z["part_comm_ranks"],
                    Csr(z["part_comm_send_offsets"], z["part_comm_send_indices"]),
                    Csr(z["part_comm_recv_offsets"], z["part_comm_recv_indices"]),
                ),
                interface_ranks=z["part_interface_ranks"],
                interface_offsets=z["part_interface_offsets"],
            )  # fmt: skip
        return Mesh(
            int(z["dim"]),
            z["nodes"],
            Csr(z["cell_nodes_offsets"], z["cell_nodes_indices"]),
            z["cell_types"],
            Csr(z["face_nodes_offsets"], z["face_nodes_indices"]),
            z["owner"],
            z["neighbour"],
            patches,
            face_centers=z["face_centers"],
            face_sf=z["face_sf"],
            cell_centers=z["cell_centers"],
            cell_volumes=z["cell_volumes"],
            cell_zones=zones,
            partition=part,
            face_shift=shift,
            periodic=periodic,
        )
