"""Run under ``mpiexec -n N``: build local meshes from chunks without a global mesh, then use them.

Prints DIST_RANK_OK on every rank when halos, geometry and global sums are right.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np

from fvm_mesh.core import check_mesh
from fvm_mesh.core.comm import HaloExchanger, MpiComm, global_sum_owned
from fvm_mesh.core.distributed import distribute_chunks, structured_box_chunk

comm = MpiComm()
shape = (24, 18, 12)
m = distribute_chunks(
    structured_box_chunk(shape, comm, lengths=(2, 1, 1)), comm, n_halo_layers=2
)  # no global mesh anywhere
assert m.partition.rank == comm.rank and m.partition.n_ranks == comm.size
rep = check_mesh(m)
assert rep.ok, rep

n_cells = int(np.prod(shape))
assert comm.allreduce(m.n_owned_cells) == n_cells
assert abs(global_sum_owned(m, comm, m.cell_volumes) - 2.0) < 1e-12


def phi(x):
    return np.sin(x[:, 0]) + 0.3 * x[:, 1] ** 2 + x[:, 2]


f = phi(m.cell_centers)
f[m.n_owned_cells :] = np.nan
HaloExchanger(m, comm).exchange(f)
assert np.allclose(f, phi(m.cell_centers)), "halo exchange wrong"

# boundary patches: the six faces of the box add up to the surface of the 2x1x1 box
area = {p.name: comm.allreduce(float(m.face_areas[p.faces].sum())) for p in m.patches}
assert (
    abs(area["xmin"] - 1.0) < 1e-12
    and abs(area["ymin"] - 2.0) < 1e-12
    and abs(area["zmax"] - 2.0) < 1e-12
), area
comm.barrier()
print(
    "DIST_RANK_OK",
    comm.rank,
    f"owned={m.n_owned_cells} halo={m.n_halo_cells}",
    flush=True,
)
