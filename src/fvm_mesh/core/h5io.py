"""Checkpoint / restart fields in one HDF5 file, indexed by *global cell id*.

Layout::

    /                 attrs: format="fvm_mesh_fields", version=1, n_global_cells
    /steps/000000     attrs: time          datasets: <field> of shape (n_global_cells, ...)

Because data is stored by global cell id, a run can restart on a **different number of ranks or
partitioning**: :func:`read_fields` gathers exactly the cells (owned and halo) of the mesh it is
given.  Writes are serialised in rank order (each rank opens, writes its runs of consecutive cell
ids, closes), which needs only a stock ``h5py``; it is therefore meant for checkpoints, while
:mod:`fvm_mesh.core.vtk` is the tool for frequent visualisation output.  Requires ``h5py``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence

import numpy as np

from .mesh import Mesh

_FORMAT, _VERSION = "fvm_mesh_fields", 1


def _h5py():
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover
        raise ImportError("HDF5 output needs h5py (pip install h5py)") from exc
    return h5py


def _gids(mesh: Mesh, owned: bool) -> tuple[np.ndarray, int]:
    p = mesh.partition
    n = mesh.n_owned_cells if owned else mesh.n_cells
    if p is None:
        return np.arange(n, dtype=np.int64), mesh.n_cells
    return p.cell_gid[:n], p.n_global_cells


def _runs(sorted_ids: np.ndarray) -> list[tuple[int, int, int]]:
    """Maximal runs of consecutive ids as (id_start, id_stop, position_in_array)."""
    if sorted_ids.size == 0:
        return []
    cuts = np.nonzero(np.diff(sorted_ids) != 1)[0] + 1
    starts = np.concatenate([[0], cuts])
    stops = np.concatenate([cuts, [sorted_ids.size]])
    return [
        (int(sorted_ids[a]), int(sorted_ids[b - 1]) + 1, int(a))
        for a, b in zip(starts, stops)
    ]


def _step_name(step: int) -> str:
    return f"steps/{int(step):06d}"


def write_fields(
    path: str | os.PathLike,
    mesh: Mesh,
    comm,
    fields: Mapping[str, np.ndarray],
    step: int = 0,
    time: float = 0.0,
) -> None:
    """Write cell fields for one step (collective: every rank must call it).

    Args:
        fields: ``name -> array`` with at least ``n_owned_cells`` rows; halo rows are ignored.
            All ranks must pass the same names, dtypes and trailing shapes.
        step: step number (rewriting an existing step replaces it).
    """
    h5py = _h5py()
    gid, n_global = _gids(mesh, owned=True)
    n = gid.size
    order = np.argsort(gid, kind="stable")
    runs = _runs(gid[order])
    data = {}
    for name, a in fields.items():
        if "/" in name:
            raise ValueError(f"field name {name!r} must not contain '/'")
        a = np.asarray(a)
        if a.shape[0] < n:
            raise ValueError(f"field {name!r} has {a.shape[0]} rows, need at least {n}")
        data[name] = a[:n][order]

    # the layout (names, dtypes, trailing shapes) is defined by rank 0
    layout = comm.bcast(
        {k: (v.dtype.str, v.shape[1:]) for k, v in data.items()}
        if comm.rank == 0
        else None,
        root=0,
    )
    mine = {k: (v.dtype.str, v.shape[1:]) for k, v in data.items()}
    if mine != layout:
        raise ValueError(
            f"rank {comm.rank}: fields differ from rank 0 (names/dtypes/shapes): {mine} vs {layout}"
        )

    if comm.rank == 0:
        with h5py.File(path, "a") as f:
            if "format" in f.attrs and f.attrs["format"] != _FORMAT:
                raise ValueError(f"{path} is not an fvm_mesh field file")
            if (
                "n_global_cells" in f.attrs
                and int(f.attrs["n_global_cells"]) != n_global
            ):
                raise ValueError(
                    "file was written for a different mesh (global cell count differs)"
                )
            f.attrs.update(format=_FORMAT, version=_VERSION, n_global_cells=n_global)
            name = _step_name(step)
            if name in f:
                del f[name]
            g = f.create_group(name)
            g.attrs["time"] = float(time)
            for k, (dt, tail) in layout.items():
                g.create_dataset(k, shape=(n_global,) + tuple(tail), dtype=np.dtype(dt))
    comm.barrier()

    for r in range(
        comm.size
    ):  # serialised by rank: plain h5py, no MPI-enabled build needed
        if comm.rank == r:
            with h5py.File(path, "r+") as f:
                g = f[_step_name(step)]
                for k, v in data.items():
                    for a, b, pos in runs:
                        g[k][a:b] = v[pos : pos + (b - a)]
        comm.barrier()


def list_steps(path: str | os.PathLike) -> list[tuple[int, float]]:
    """``[(step, time), ...]`` in increasing step order."""
    h5py = _h5py()
    with h5py.File(path, "r") as f:
        if "steps" not in f:
            return []
        return sorted((int(k), float(f["steps"][k].attrs["time"])) for k in f["steps"])


def read_fields(
    path: str | os.PathLike,
    mesh: Mesh,
    names: Sequence[str] | None = None,
    step: int | None = None,
) -> tuple[dict[str, np.ndarray], float]:
    """Read fields for every local cell (owned and halo) of ``mesh``.

    Independent of the partitioning the file was written with.  Returns ``(fields, time)``;
    ``step=None`` selects the last step.
    """
    h5py = _h5py()
    gid, n_global = _gids(mesh, owned=False)
    uniq, inverse = np.unique(gid, return_inverse=True)
    runs = _runs(uniq)
    with h5py.File(path, "r") as f:
        if f.attrs.get("format") != _FORMAT:
            raise ValueError(f"{path} is not an fvm_mesh field file")
        if int(f.attrs["n_global_cells"]) != n_global:
            raise ValueError(
                f"file holds {int(f.attrs['n_global_cells'])} cells but the mesh has {n_global}"
            )
        if "steps" not in f or len(f["steps"]) == 0:
            raise ValueError("file contains no steps")
        if step is None:
            step = max(int(k) for k in f["steps"])
        name = _step_name(step)
        if name not in f:
            raise KeyError(
                f"step {step} not in file (have {[s for s, _ in list_steps(path)]})"
            )
        g = f[name]
        out = {}
        for k in names if names is not None else list(g):
            ds = g[k]
            buf = np.empty((uniq.size,) + ds.shape[1:], dtype=ds.dtype)
            for a, b, pos in runs:
                buf[pos : pos + (b - a)] = ds[a:b]
            out[k] = buf[inverse]
        return out, float(g.attrs["time"])
