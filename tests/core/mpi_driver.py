"""Run under ``mpiexec -n N``; prints RANK_OK on success (used by test_comm.py)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np

from fvm_mesh.core import structured_box
from fvm_mesh.core.comm import HaloExchanger, MpiComm, distribute_mesh, global_sum_owned


def phi(x):
    return np.sin(x[:, 0]) + 0.3 * x[:, 1] ** 2 + x[:, 2] * (x.shape[1] > 2)


comm = MpiComm()
gm = structured_box((12, 9, 6), lengths=(2, 1, 1)) if comm.rank == 0 else None
m = distribute_mesh(gm, comm, n_halo_layers=2, method="rcb")
assert m.partition.rank == comm.rank and m.partition.n_ranks == comm.size

f = phi(m.cell_centers)
f[m.n_owned_cells :] = np.nan
halo = HaloExchanger(m, comm)
halo.begin(f)
_ = f[: m.partition.n_inner_cells].sum()
halo.end(f)
assert np.allclose(f, phi(m.cell_centers)), "halo values wrong"

total = global_sum_owned(m, comm, m.cell_volumes)
assert abs(total - 2.0) < 1e-12, total
assert comm.allreduce(m.n_owned_cells) == 12 * 9 * 6
comm.barrier()
if "--gpu" in sys.argv:
    import cupy as cp

    from fvm_mesh.core import ops
    from fvm_mesh.core.device import bind_device

    be = bind_device(comm)  # node-rank % n_gpus
    dm = m.to_device(be)
    g = cp.asarray(phi(m.cell_centers))
    g[m.n_owned_cells :] = cp.nan
    halo.exchange(g)  # device array, staged through pinned host buffers
    assert np.allclose(cp.asnumpy(g), phi(m.cell_centers)), "gpu halo values wrong"
    grad = ops.gradient(dm, g, cp.asarray(phi(m.face_centers[m.n_internal_faces :])))
    assert bool(cp.isfinite(grad[: m.n_owned_cells]).all())
    print("GPU", comm.rank, be, flush=True)
print("RANK_OK", comm.rank, flush=True)
