import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    _ngpu = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:  # pragma: no cover
    _ngpu = 0
pytestmark = pytest.mark.skipif(_ngpu == 0, reason="no CUDA device")

from fvm_mesh.core import decompose, ops, partition_mesh, structured_box
from fvm_mesh.core.comm import HaloExchanger, distribute_mesh, run_ranks
from fvm_mesh.core.device import backend_of, bind_device, get_backend

from .test_parallel import green_gauss, phi


@pytest.fixture(params=[(7, 6), (5, 4, 4)], ids=["2d", "3d"])
def mesh(request):
    return structured_box(
        request.param, lengths=[1.0 + 0.3 * i for i in range(len(request.param))]
    )


def test_get_backend_specs():
    assert get_backend(None).name == "numpy"
    assert get_backend("cupy").is_gpu and get_backend("cuda:0").device_id == 0
    with pytest.raises(ValueError):
        get_backend("tpu")
    assert backend_of(cp.zeros(2)).is_gpu and not backend_of(np.zeros(2)).is_gpu


def test_device_mesh_is_lazy_and_exact(mesh):
    dm = mesh.to_device("cupy")
    assert dm.nbytes == 0
    assert np.array_equal(cp.asnumpy(dm.owner), mesh.owner)
    assert dm.owner.dtype == cp.int32 and dm.face_sf.flags.c_contiguous
    assert np.array_equal(cp.asnumpy(dm.face_sf), mesh.face_sf)
    off, idx = dm.cell_faces
    assert off.dtype == cp.int32 and np.array_equal(
        cp.asnumpy(idx), mesh.cell_faces.indices
    )
    used = dm.nbytes
    assert used > 0 and dm.n_cells == mesh.n_cells
    dm.release()
    assert dm.nbytes == 0
    with pytest.raises(AttributeError):
        _ = dm.not_an_array


def test_gpu_operators_match_cpu(mesh):
    cpu = mesh.to_device("numpy")
    gpu = mesh.to_device("cupy")
    x = phi(mesh.cell_centers)
    xb = phi(mesh.face_centers[mesh.n_internal_faces :])
    g_cpu = ops.gradient(cpu, x, xb)
    g_gpu = cp.asnumpy(ops.gradient(gpu, cp.asarray(x), cp.asarray(xb)))
    assert np.allclose(g_cpu, g_gpu, rtol=1e-12, atol=1e-12)
    assert np.allclose(g_cpu, green_gauss(mesh, x, phi), atol=1e-12)
    flux = cp.asarray(np.random.default_rng(0).normal(size=mesh.n_faces))
    d = cp.asnumpy(ops.divergence(gpu, flux))
    assert np.allclose(d, ops.divergence(cpu, cp.asnumpy(flux)), atol=1e-12)
    # vector-valued field
    v = np.stack([x, 2 * x], axis=1)
    vb = np.stack([xb, 2 * xb], axis=1)
    gv = ops.face_to_cell_sum(
        gpu, ops.interpolate_to_faces(gpu, cp.asarray(v), cp.asarray(vb))
    )
    assert gv.shape == (mesh.n_cells, 2)


def test_gpu_gradient_is_deterministic(mesh):
    gpu = mesh.to_device("cupy")
    x = cp.asarray(phi(mesh.cell_centers))
    xb = cp.asarray(phi(mesh.face_centers[mesh.n_internal_faces :]))
    a = ops.gradient(gpu, x, xb)
    assert all(bool((a == ops.gradient(gpu, x, xb)).all()) for _ in range(5))


@pytest.mark.parametrize("layers", [1, 2])
def test_gpu_halo_exchange_threads(layers):
    gmesh = structured_box((9, 7, 5))
    ref = ops.gradient(
        gmesh.to_device("numpy"),
        phi(gmesh.cell_centers),
        phi(gmesh.face_centers[gmesh.n_internal_faces :]),
    )

    def fn(c):
        m = distribute_mesh(
            gmesh if c.rank == 0 else None, c, n_halo_layers=layers, method="rcb"
        )
        be = bind_device(c, 1)  # one physical GPU shared by all thread-ranks
        dm = m.to_device(be)
        f = cp.asarray(phi(m.cell_centers))
        f[m.n_owned_cells :] = cp.nan
        halo = HaloExchanger(m, c)
        halo.begin(f)
        f[
            : m.partition.n_inner_cells
        ].sum()  # work on inner cells while messages are in flight
        halo.end(f)
        assert isinstance(f, cp.ndarray)
        assert np.allclose(cp.asnumpy(f), phi(m.cell_centers))
        v = cp.stack([f, -f], axis=1)
        v[m.n_owned_cells :] = 0
        halo.exchange(v)
        assert np.allclose(cp.asnumpy(v[:, 1]), -phi(m.cell_centers))
        g = cp.asnumpy(
            ops.gradient(dm, f, cp.asarray(phi(m.face_centers[m.n_internal_faces :])))
        )
        n = m.n_owned_cells
        return np.abs(g[:n] - ref[m.partition.cell_gid[:n]]).max()

    assert max(run_ranks(4, fn)) < 1e-12


def test_gpu_halo_mixed_dtype_float32():
    gmesh = structured_box((6, 6))

    def fn(c):
        m = distribute_mesh(gmesh if c.rank == 0 else None, c, method="rcb")
        f = cp.asarray(phi(m.cell_centers).astype(np.float32))
        f[m.n_owned_cells :] = 0
        HaloExchanger(m, c).exchange(f)
        return np.allclose(cp.asnumpy(f), phi(m.cell_centers).astype(np.float32))

    assert all(run_ranks(3, fn))


def test_cuda_aware_requires_mpi_comm():
    m = structured_box((4, 4))
    loc = decompose(m, partition_mesh(m, 2, "rcb"))[0]
    from fvm_mesh.core.comm import ThreadComm, _Group

    with pytest.raises(ValueError, match="CUDA-aware"):
        HaloExchanger(loc, ThreadComm(_Group(2), 0), cuda_aware=True)


MPIEXEC = shutil.which("mpiexec")  # absolute: see test_cpp.py


@pytest.mark.skipif(MPIEXEC is None, reason="needs mpiexec")
def test_real_mpi_gpu_four_ranks():
    pytest.importorskip("mpi4py")
    driver = Path(__file__).with_name("mpi_driver.py")
    r = subprocess.run(
        [MPIEXEC, "-n", "4", sys.executable, str(driver), "--gpu"],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.count("RANK_OK") == 4 and r.stdout.count("GPU") >= 4
