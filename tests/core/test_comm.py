import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from fvm_mesh.core import decompose, partition_mesh, structured_box
from fvm_mesh.core.comm import (
    HaloExchanger,
    SerialComm,
    distribute_mesh,
    global_sum_owned,
    load_rank_mesh,
    run_ranks,
    save_decomposition,
)

from .test_parallel import green_gauss, phi


def test_thread_collectives():
    def fn(c):
        return (
            c.allreduce(c.rank + 1, "sum"),
            c.allreduce(c.rank, "max"),
            c.bcast({"x": 5} if c.rank == 2 else None, root=2),
            c.scatter([10, 20, 30, 40] if c.rank == 0 else None),
            c.gather(c.rank * 2, root=1),
        )

    out = run_ranks(4, fn)
    assert all(o[0] == 10 and o[1] == 3 and o[2] == {"x": 5} for o in out)
    assert [o[3] for o in out] == [10, 20, 30, 40]
    assert out[1][4] == [0, 2, 4, 6] and out[0][4] is None


def test_exception_in_rank_propagates():
    def fn(c):
        if c.rank == 1:
            raise RuntimeError("boom")
        c.barrier()

    with pytest.raises(RuntimeError, match="boom"):
        run_ranks(3, fn)


@pytest.mark.parametrize("dims", [(9, 7), (5, 4, 4)])
@pytest.mark.parametrize("layers", [1, 2])
def test_halo_exchange_threads(dims, layers):
    gmesh = structured_box(dims)
    ref = green_gauss(gmesh, phi(gmesh.cell_centers), phi)

    def fn(c):
        m = distribute_mesh(
            gmesh if c.rank == 0 else None, c, n_halo_layers=layers, method="rcb"
        )
        halo = HaloExchanger(m, c)
        f = phi(m.cell_centers)
        f[m.n_owned_cells :] = np.nan
        halo.begin(f)
        inner_sum = f[: m.partition.n_inner_cells].sum()  # work that needs no halo
        halo.end(f)
        assert np.allclose(f, phi(m.cell_centers))
        # vector field with trailing dimension, second call reuses buffers
        v = np.stack([f, 2 * f], axis=1)
        v[m.n_owned_cells :] = -1
        halo.exchange(v)
        assert np.allclose(v[:, 1], 2 * phi(m.cell_centers))
        g = green_gauss(m, f, phi)[: m.n_owned_cells]
        err = np.abs(g - ref[m.partition.cell_gid[: m.n_owned_cells]]).max()
        return err, global_sum_owned(m, c, m.cell_volumes), inner_sum

    for err, vol, _ in run_ranks(4, fn):
        assert err < 1e-12
        assert vol == pytest.approx(gmesh.cell_volumes.sum())


def test_exchanger_rejects_wrong_communicator():
    m = structured_box((4, 4))
    loc = decompose(m, partition_mesh(m, 2, "rcb"))[0]
    with pytest.raises(ValueError):
        HaloExchanger(loc, SerialComm())
    with pytest.raises(ValueError):
        HaloExchanger(m, SerialComm())


def test_serial_comm_single_rank():
    m = structured_box((3, 3))
    (loc,) = decompose(m, np.zeros(m.n_cells, int))
    f = np.ones(loc.n_cells)
    HaloExchanger(loc, SerialComm()).exchange(f)
    assert global_sum_owned(loc, SerialComm(), loc.cell_volumes) == pytest.approx(1.0)


def test_save_and_load_per_rank(tmp_path):
    m = structured_box((6, 6))
    locs = decompose(m, partition_mesh(m, 3, "morton"))
    save_decomposition(locs, str(tmp_path / "case"))

    def fn(c):
        mesh = load_rank_mesh(str(tmp_path / "case"), c)
        f = phi(mesh.cell_centers)
        f[mesh.n_owned_cells :] = 0
        HaloExchanger(mesh, c).exchange(f)
        return np.allclose(f, phi(mesh.cell_centers))

    assert all(run_ranks(3, fn))
    with pytest.raises(ValueError, match="written for"):
        load_rank_mesh(str(tmp_path / "case"), type("C", (), {"rank": 0, "size": 5})())


# absolute path: after gmsh runs in-process on Windows, bare names no longer resolve in subprocess
MPIEXEC = shutil.which("mpiexec")


@pytest.mark.skipif(MPIEXEC is None, reason="needs mpiexec")
def test_real_mpi_four_ranks():
    pytest.importorskip("mpi4py")
    driver = Path(__file__).with_name("mpi_driver.py")
    r = subprocess.run(
        [MPIEXEC, "-n", "4", sys.executable, str(driver)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.count("RANK_OK") == 4
