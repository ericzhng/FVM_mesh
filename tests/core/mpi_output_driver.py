"""Run under ``mpiexec -n N``: parallel VTK + HDF5 output, then restart on the same ranks.

Usage: mpiexec -n 4 python mpi_output_driver.py <output_dir>   (prints OUTPUT_RANK_OK per rank)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np

from fvm_mesh.core import (
    ParallelVtkWriter,
    list_steps,
    read_fields,
    structured_box,
    write_fields,
)
from fvm_mesh.core.comm import MpiComm, distribute_mesh

out = Path(sys.argv[1])
comm = MpiComm()
gm = structured_box((12, 9, 6), lengths=(2, 1, 1)) if comm.rank == 0 else None
m = distribute_mesh(gm, comm, n_halo_layers=1, method="rcb")


def phi(x):
    return np.sin(x[:, 0]) + 0.3 * x[:, 1] ** 2 + x[:, 2]


writer = ParallelVtkWriter(m, comm, out / "vtk", "run")
for k in range(2):
    writer.write(0.1 * k, {"p": phi(m.cell_centers) + k})

h5 = out / "ck.h5"
write_fields(h5, m, comm, {"p": phi(m.cell_centers) + 7}, step=3, time=0.3)
comm.barrier()
fields, t = read_fields(h5, m)
assert t == 0.3 and np.allclose(fields["p"], phi(m.cell_centers) + 7), (
    "restart values wrong"
)
assert list_steps(h5) == [(3, 0.3)]
comm.barrier()
print("OUTPUT_RANK_OK", comm.rank, flush=True)
