import numpy as np
import pytest

from fvm_mesh.core import (
    decompose,
    list_steps,
    partition_mesh,
    read_fields,
    run_ranks,
    structured_box,
    write_fields,
)
from fvm_mesh.core.comm import SerialComm, distribute_mesh

h5py = pytest.importorskip("h5py")


def phi(x):
    return np.sin(x[:, 0]) + 0.3 * x[:, 1] ** 2 + x[:, 2]


def test_hdf5_restart_on_a_different_decomposition(tmp_path):
    gm = structured_box((10, 8, 6))
    f = tmp_path / "ck.h5"
    vec = lambda x: np.stack([phi(x), 2 * phi(x), -phi(x)], axis=1)

    def writer(c):
        m = distribute_mesh(gm if c.rank == 0 else None, c, method="morton")
        for step, t in ((0, 0.0), (5, 0.25)):
            write_fields(
                f,
                m,
                c,
                {
                    "p": phi(m.cell_centers) + step,
                    "U": vec(m.cell_centers),
                    "i": m.partition.cell_gid.astype(np.int32),
                },
                step=step,
                time=t,
            )

    run_ranks(4, writer)
    assert list_steps(f) == [(0, 0.0), (5, 0.25)]

    # serial read of the whole mesh
    fields, t = read_fields(f, gm)
    assert t == 0.25  # last step by default
    assert np.allclose(fields["p"], phi(gm.cell_centers) + 5)
    assert np.allclose(fields["U"], vec(gm.cell_centers))
    assert np.array_equal(fields["i"], np.arange(gm.n_cells))
    first, t0 = read_fields(f, gm, names=["p"], step=0)
    assert (
        t0 == 0.0
        and list(first) == ["p"]
        and np.allclose(first["p"], phi(gm.cell_centers))
    )

    # restart on 3 ranks with 2 halo layers: halo cells are filled too, no exchange needed
    for x in decompose(gm, partition_mesh(gm, 3, "rcb"), n_halo_layers=2):
        fl, _ = read_fields(f, x, step=0)
        assert np.allclose(fl["p"], phi(x.cell_centers))
        assert np.array_equal(fl["i"], x.partition.cell_gid)


def test_hdf5_rewrite_step_and_errors(tmp_path):
    m = structured_box((4, 4))
    f = tmp_path / "a.h5"
    s = SerialComm()
    write_fields(f, m, s, {"p": np.ones(16)}, step=1, time=1.0)
    write_fields(
        f, m, s, {"q": np.full(16, 2.0)}, step=1, time=2.0
    )  # replaces the step
    fields, t = read_fields(f, m, step=1)
    assert list(fields) == ["q"] and t == 2.0
    with pytest.raises(KeyError):
        read_fields(f, m, step=9)
    with pytest.raises(ValueError, match="different mesh|cells"):
        write_fields(f, structured_box((5, 5)), s, {"q": np.zeros(25)}, step=2)
    with pytest.raises(ValueError, match="cells"):
        read_fields(f, structured_box((5, 5)))
    with pytest.raises(ValueError, match="rows"):
        write_fields(f, m, s, {"q": np.zeros(3)}, step=3)
    with pytest.raises(ValueError, match="'/'"):
        write_fields(f, m, s, {"a/b": np.zeros(16)}, step=3)
    with h5py.File(tmp_path / "other.h5", "w") as g:
        g.attrs["format"] = "something else"
    with pytest.raises(ValueError):
        write_fields(tmp_path / "other.h5", m, s, {"q": np.zeros(16)})
    with pytest.raises(ValueError, match="not an fvm_mesh"):
        read_fields(tmp_path / "other.h5", m)


def test_hdf5_inconsistent_fields_across_ranks_fail(tmp_path):
    gm = structured_box((6, 6))

    def fn(c):
        m = distribute_mesh(gm if c.rank == 0 else None, c, method="rcb")
        name = "p" if c.rank != 1 else "other"
        write_fields(tmp_path / "bad.h5", m, c, {name: np.zeros(m.n_cells)})

    with pytest.raises(ValueError, match="differ from rank 0"):
        run_ranks(3, fn)
