"""Face-based, partition-aware mesh data model (pure Python + NumPy/SciPy)."""

from .builder import build_mesh
from .check import CheckReport, check_decomposition, check_mesh
from .comm import (
    HaloExchanger,
    MpiComm,
    SerialComm,
    ThreadComm,
    distribute_mesh,
    global_sum_owned,
    load_rank_mesh,
    run_ranks,
    save_decomposition,
)  # fmt: skip
from .csr import Csr
from .decompose import decompose
from .device import Backend, DeviceMesh, bind_device, get_backend
from .distributed import (
    CellChunk,
    chunk_from_mesh,
    distribute_chunks,
    distributed_sfc_partition,
    structured_box_chunk,
)  # fmt: skip
from .h5io import list_steps, read_fields, write_fields
from .mesh import CommPlan, Mesh, PartitionInfo, Patch
from .partition import cell_adjacency, partition_mesh, partition_summary
from .periodic import PeriodicPair, make_periodic
from .serialization import load_mesh, save_mesh
from .structured import structured_box
from .vtk import ParallelVtkWriter, PvdWriter, write_pvtu, write_vtu


def read_gmsh(path, **kwargs):
    """Read a Gmsh ``.msh`` file (requires the ``gmsh`` package)."""
    from .io_gmsh import read_gmsh as _read

    return _read(path, **kwargs)


__all__ = [
    "Backend",
    "CellChunk",
    "CheckReport",
    "CommPlan",
    "Csr",
    "DeviceMesh",
    "HaloExchanger",
    "Mesh",
    "MpiComm",
    "ParallelVtkWriter",
    "PartitionInfo",
    "Patch",
    "PeriodicPair",
    "PvdWriter",
    "SerialComm",
    "ThreadComm",
    "bind_device",
    "build_mesh",
    "cell_adjacency",
    "check_decomposition",
    "check_mesh",
    "chunk_from_mesh",
    "decompose",
    "distribute_chunks",
    "distribute_mesh",
    "distributed_sfc_partition",
    "get_backend",
    "global_sum_owned",
    "list_steps",
    "load_mesh",
    "load_rank_mesh",
    "make_periodic",
    "partition_mesh",
    "partition_summary",
    "read_fields",
    "read_gmsh",
    "run_ranks",
    "save_decomposition",
    "save_mesh",
    "structured_box",
    "structured_box_chunk",
    "write_fields",
    "write_pvtu",
    "write_vtu",
]
