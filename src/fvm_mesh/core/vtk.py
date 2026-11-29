"""VTK XML output (``.vtu`` / ``.pvtu`` / ``.pvd``) without any VTK dependency.

* :func:`write_vtu` writes one piece (a rank's *owned* cells; halo cells are left out so nothing is
  drawn twice) with cell data.  Arrays are base64 inline binary (``header_type="UInt64"``) or ASCII.
* :func:`write_pvtu` writes the parallel master file that ParaView/VTK use to load all pieces.
* :class:`PvdWriter` writes a time-series collection.
* :class:`ParallelVtkWriter` ties them together for a distributed run:
  every rank writes its piece, rank 0 writes the ``.pvtu`` and the ``.pvd``.

Cell types follow VTK: triangle 5, quad 9, tetra 10, hexahedron 12, wedge 13, pyramid 14.
Gmsh node numbering agrees with VTK for all of them, so connectivity is written as is (checked
against VTK's cell validator and cell sizes in the tests).
"""

from __future__ import annotations

import base64
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np

from .mesh import Mesh

#: gmsh element id -> VTK cell type
VTK_CELL_TYPE = {2: 5, 3: 9, 4: 10, 5: 12, 6: 13, 7: 14}

_VTK_DTYPE = {
    np.dtype("float64"): "Float64", np.dtype("float32"): "Float32",
    np.dtype("int64"): "Int64", np.dtype("int32"): "Int32", np.dtype("int16"): "Int16",
    np.dtype("int8"): "Int8", np.dtype("uint8"): "UInt8", np.dtype("uint32"): "UInt32",
    np.dtype("uint64"): "UInt64",
}  # fmt: skip


def _vtk_type(a: np.ndarray) -> str:
    try:
        return _VTK_DTYPE[a.dtype]
    except KeyError:
        raise TypeError(f"unsupported array dtype for VTK output: {a.dtype}") from None


def _array_xml(name: str, a: np.ndarray, binary: bool, indent: str = "        ") -> str:
    a = np.ascontiguousarray(a)
    ncomp = 1 if a.ndim == 1 else int(np.prod(a.shape[1:]))
    head = (f'{indent}<DataArray type="{_vtk_type(a)}" Name={quoteattr(name)} '
            f'NumberOfComponents="{ncomp}" ')  # fmt: skip
    if binary:
        raw = a.tobytes()
        payload = base64.b64encode(np.uint64(len(raw)).tobytes() + raw).decode("ascii")
        return f'{head}format="binary">\n{indent}  {payload}\n{indent}</DataArray>\n'
    body = " ".join(map(str, a.ravel().tolist()))
    return f'{head}format="ascii">\n{indent}  {body}\n{indent}</DataArray>\n'


def _prepare_piece(mesh: Mesh, owned_only: bool):
    n = mesh.n_owned_cells if owned_only else mesh.n_cells
    cn = mesh.cell_nodes
    sel = cn.indices[: cn.offsets[n]]
    used, local = np.unique(sel, return_inverse=True)
    conn = local.astype(np.int64)
    lut = np.zeros(max(VTK_CELL_TYPE) + 1, dtype=np.uint8)
    for g, v in VTK_CELL_TYPE.items():
        lut[g] = v
    types = lut[mesh.cell_types[:n]]
    return n, mesh.nodes[used], conn, cn.offsets[1 : n + 1].copy(), types, used


def write_vtu(
    path: str | os.PathLike,
    mesh: Mesh,
    cell_data: Mapping[str, np.ndarray] | None = None,
    point_data: Mapping[str, np.ndarray] | None = None,
    *,
    owned_only: bool = True,
    binary: bool = True,
    add_partition_arrays: bool = True,
) -> None:
    """Write ``mesh`` (this rank's cells) and fields as a ``.vtu`` file.

    Args:
        cell_data: ``name -> array`` with ``n_cells`` (or ``n_owned_cells``) rows; only the rows of
            written cells are used.  Trailing dimensions become vector/tensor components.
        point_data: ``name -> array`` with one row per *mesh node* (``mesh.n_nodes`` rows).
        owned_only: skip halo cells of a partitioned mesh (default).
        add_partition_arrays: add ``rank`` and ``global_cell_id`` cell arrays for partitioned meshes.
    """
    n, pts, conn, offs, types, used = _prepare_piece(mesh, owned_only)
    cdata: dict[str, np.ndarray] = {}
    for k, v in (cell_data or {}).items():
        v = np.asarray(v)
        if v.shape[0] < n:
            raise ValueError(
                f"cell field {k!r} has {v.shape[0]} rows, need at least {n}"
            )
        cdata[k] = v[:n]
    if add_partition_arrays and mesh.partition is not None:
        cdata["rank"] = np.full(n, mesh.partition.rank, dtype=np.int32)
        cdata["global_cell_id"] = mesh.partition.cell_gid[:n].astype(np.int64)
    pdata = {}
    for k, v in (point_data or {}).items():
        v = np.asarray(v)
        if v.shape[0] != mesh.n_nodes:
            raise ValueError(f"point field {k!r} needs {mesh.n_nodes} rows")
        pdata[k] = v[used]

    out: list[str] = [
        '<?xml version="1.0"?>\n',
        '<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian" header_type="UInt64">\n',
        "  <UnstructuredGrid>\n",
        f'    <Piece NumberOfPoints="{pts.shape[0]}" NumberOfCells="{n}">\n',
        "      <PointData>\n"
        + "".join(_array_xml(k, v, binary) for k, v in pdata.items())
        + "      </PointData>\n",
        "      <CellData>\n"
        + "".join(_array_xml(k, v, binary) for k, v in cdata.items())
        + "      </CellData>\n",
        "      <Points>\n" + _array_xml("Points", pts, binary) + "      </Points>\n",
        "      <Cells>\n",
        _array_xml("connectivity", conn, binary),
        _array_xml("offsets", offs.astype(np.int64), binary),
        _array_xml("types", types, binary),
        "      </Cells>\n",
        "    </Piece>\n  </UnstructuredGrid>\n</VTKFile>\n",
    ]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="ascii") as f:
        f.writelines(out)


def write_pvtu(
    path: str | os.PathLike,
    pieces: Sequence[str],
    cell_arrays: Mapping[str, np.ndarray],
    point_arrays: Mapping[str, np.ndarray] | None = None,
) -> None:
    """Write the parallel master file.

    ``pieces`` are the ``.vtu`` file names relative to ``path``'s directory.  ``cell_arrays`` /
    ``point_arrays`` only provide dtype and component count (the arrays of any one piece work).
    """

    def decl(name, a):
        a = np.asarray(a)
        ncomp = 1 if a.ndim == 1 else int(np.prod(a.shape[1:]))
        return f'      <PDataArray type="{_vtk_type(a)}" Name={quoteattr(name)} NumberOfComponents="{ncomp}"/>\n'

    lines = [
        '<?xml version="1.0"?>\n',
        '<VTKFile type="PUnstructuredGrid" version="1.0" byte_order="LittleEndian" header_type="UInt64">\n',
        '  <PUnstructuredGrid GhostLevel="0">\n',
        "    <PPointData>\n"
        + "".join(decl(k, v) for k, v in (point_arrays or {}).items())
        + "    </PPointData>\n",
        "    <PCellData>\n"
        + "".join(decl(k, v) for k, v in cell_arrays.items())
        + "    </PCellData>\n",
        '    <PPoints>\n      <PDataArray type="Float64" Name="Points" NumberOfComponents="3"/>\n    </PPoints>\n',
    ]
    lines += [f"    <Piece Source={quoteattr(p)}/>\n" for p in pieces]
    lines.append("  </PUnstructuredGrid>\n</VTKFile>\n")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(lines), encoding="ascii")


class PvdWriter:
    """ParaView time-series collection; rewritten on every :meth:`add`."""

    def __init__(self, path: str | os.PathLike) -> None:
        self.path = Path(path)
        self.entries: list[tuple] = []

    def add(self, time: float, file: str) -> None:
        """Append ``file`` at ``time`` and rewrite the ``.pvd`` file."""
        self.entries.append((float(time), file))
        body = "".join(
            f'    <DataSet timestep="{t!r}" group="" part="0" file={quoteattr(f)}/>\n'
            for t, f in self.entries
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            '<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">\n'
            f"  <Collection>\n{body}  </Collection>\n</VTKFile>\n",
            encoding="ascii",
        )


class ParallelVtkWriter:
    """Time-dependent output of a distributed run::

        out = ParallelVtkWriter(mesh, comm, "results", "case")
        out.write(t, {"p": p, "U": U})        # every rank calls; fields have >= n_owned rows

    Files: ``results/case_000000_r<rank>.vtu`` (one per rank and step),
    ``results/case_000000.pvtu`` (master) and ``results/case.pvd`` (open this in ParaView).
    For a serial (non-partitioned) mesh a single ``.vtu`` is written and the ``.pvtu`` is skipped.
    """

    def __init__(
        self,
        mesh: Mesh,
        comm,
        directory: str | os.PathLike,
        name: str,
        binary: bool = True,
    ) -> None:
        self.mesh, self.comm, self.dir, self.name, self.binary = (
            mesh,
            comm,
            Path(directory),
            name,
            binary,
        )
        self.step = 0
        self._pvd = PvdWriter(self.dir / f"{name}.pvd") if comm.rank == 0 else None
        self.dir.mkdir(parents=True, exist_ok=True)

    def write(self, time: float, cell_data: Mapping[str, np.ndarray] | None = None,
              point_data: Mapping[str, np.ndarray] | None = None) -> str:  # fmt: skip
        """Write one time step; returns the master file name (``.pvtu`` or ``.vtu``)."""
        tag = f"{self.name}_{self.step:06d}"
        piece = f"{tag}_r{self.comm.rank}.vtu"
        write_vtu(
            self.dir / piece, self.mesh, cell_data, point_data, binary=self.binary
        )
        pieces = self.comm.gather(piece, root=0)
        master = piece
        if self.comm.size > 1:
            master = f"{tag}.pvtu"
            if self.comm.rank == 0:
                n = self.mesh.n_owned_cells
                arrays = {k: np.asarray(v)[:n] for k, v in (cell_data or {}).items()}
                arrays["rank"] = np.zeros(1, dtype=np.int32)
                arrays["global_cell_id"] = np.zeros(1, dtype=np.int64)
                write_pvtu(
                    self.dir / master,
                    pieces,
                    arrays,
                    {k: np.asarray(v) for k, v in (point_data or {}).items()},
                )
        if self.comm.rank == 0:
            self._pvd.add(time, master)
        self.comm.barrier()  # all pieces exist when write() returns
        self.step += 1
        return master
