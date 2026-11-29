"""CPU vs GPU timing of the reference operators.  ``python benchmarks/bench_gpu.py [n]``"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cupy as cp
import numpy as np

from fvm_mesh.core import ops, structured_box


def timeit(fn, n=10, sync=None):
    fn()
    if sync:
        sync()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    if sync:
        sync()
    return (time.perf_counter() - t) / n


n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
t0 = time.perf_counter()
mesh = structured_box((n, n, n))
print(
    f"{mesh.n_cells} cells, {mesh.n_faces} faces; build {time.perf_counter() - t0:.2f} s"
)

x = np.sin(mesh.cell_centers[:, 0]) * mesh.cell_centers[:, 1]
xb = (
    np.sin(mesh.face_centers[mesh.n_internal_faces :, 0])
    * mesh.face_centers[mesh.n_internal_faces :, 1]
)
cpu = mesh.to_device("numpy")
t0 = time.perf_counter()
gpu = mesh.to_device("cupy")
gx, gxb = cp.asarray(x), cp.asarray(xb)
ops.gradient(gpu, gx, gxb)
cp.cuda.Device().synchronize()
print(
    f"upload + first call: {time.perf_counter() - t0:.2f} s, device memory {gpu.nbytes / 1e6:.0f} MB"
)

tc = timeit(lambda: ops.gradient(cpu, x, xb), 3)
tg = timeit(lambda: ops.gradient(gpu, gx, gxb), 20, cp.cuda.Device().synchronize)
print(
    f"gradient: CPU {tc * 1e3:.1f} ms | GPU {tg * 1e3:.2f} ms | speedup {tc / tg:.0f}x"
)
err = np.abs(cp.asnumpy(ops.gradient(gpu, gx, gxb)) - ops.gradient(cpu, x, xb)).max()
print(f"max |CPU-GPU| = {err:.2e}")
