"""Distributed mesh build vs. building the global mesh in one process.

    mpiexec -n 4 python benchmarks/bench_distributed.py 120          # chunks -> local meshes
    python benchmarks/bench_distributed.py 120 serial                # global mesh + decompose (1 rank)

Prints wall time and the peak memory of the largest rank (psutil needed for memory figures).
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


from fvm_mesh.core import check_mesh, decompose, partition_mesh, structured_box
from fvm_mesh.core.comm import MpiComm
from fvm_mesh.core.distributed import distribute_chunks, structured_box_chunk


def peak_mb():
    try:
        import psutil

        info = psutil.Process().memory_info()
        return getattr(info, "peak_wset", info.rss) / 1e6
    except ImportError:
        return float("nan")


n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
serial = len(sys.argv) > 2 and sys.argv[2] == "serial"
shape = (n, n, n)
if serial:
    t = time.perf_counter()
    gm = structured_box(shape)
    parts = partition_mesh(gm, 4, "morton")
    locs = decompose(gm, parts, n_halo_layers=1)
    print(
        f"serial: {gm.n_cells} cells -> 4 local meshes in {time.perf_counter() - t:.1f} s, peak memory {peak_mb():.0f} MB"
    )
else:
    comm = MpiComm()
    t = time.perf_counter()
    m = distribute_chunks(structured_box_chunk(shape, comm), comm, n_halo_layers=1)
    dt = time.perf_counter() - t
    ok = check_mesh(m).ok
    total = comm.allreduce(m.n_owned_cells)
    worst_t, worst_mem = comm.allreduce(dt, "max"), comm.allreduce(peak_mb(), "max")
    if comm.rank == 0:
        print(
            f"distributed: {total} cells on {comm.size} ranks in {worst_t:.1f} s, peak memory of the largest rank {worst_mem:.0f} MB, "
            f"owned {m.n_owned_cells} halo {m.n_halo_cells}, check_mesh ok={ok}"
        )
