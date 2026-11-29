"""Face-based, partition-aware mesh data model (pure Python + NumPy/SciPy)."""

from .builder import build_mesh
from .check import CheckReport, check_decomposition, check_mesh
from .comm import (
    HaloExchanger, MpiComm, SerialComm, ThreadComm, distribute_mesh,
    global_sum_owned, load_rank_mesh, run_ranks, save_decomposition,
)  # fmt: skip
from .csr import Csr
from .device import Backend, DeviceMesh, bind_device, get_backend
from .decompose import decompose
from .distributed import (
    CellChunk, chunk_from_mesh, distribute_chunks, distributed_sfc_partition, structured_box_chunk,
)  # fmt: skip
from .h5io import list_steps, read_fields, write_fields
from .mesh import CommPlan, Mesh, PartitionInfo, Patch
from .periodic import PeriodicPair, make_periodic
from .partition import cell_adjacency, partition_mesh, partition_summary
from .vtk import ParallelVtkWriter, PvdWriter, write_pvtu, write_vtu
from .serialization import load_mesh, save_mesh
from .structured import structured_box


def read_gmsh(path, **kwargs):
    """Read a Gmsh ``.msh`` file (requires the ``gmsh`` package)."""
    from .io_gmsh import read_gmsh as _read

    return _read(path, **kwargs)


__all__ = [
    "structured_box_chunk",
    "distributed_sfc_partition",
    "distribute_chunks",
    "chunk_from_mesh",
    "CellChunk",
    "write_vtu",
    "write_pvtu",
    "write_fields",
    "read_fields",
    "list_steps",
    "PvdWriter",
    "ParallelVtkWriter",
    "Backend",
    "CheckReport",
    "CommPlan",
    "Csr",
    "DeviceMesh",
    "HaloExchanger",
    "Mesh",
    "MpiComm",
    "PartitionInfo",
    "PeriodicPair",
    "Patch",
    "SerialComm",
    "ThreadComm",
    "bind_device",
    "build_mesh",
    "cell_adjacency",
    "check_decomposition",
    "check_mesh",
    "decompose",
    "distribute_mesh",
    "get_backend",
    "global_sum_owned",
    "load_mesh",
    "make_periodic",
    "load_rank_mesh",
    "partition_mesh",
    "partition_summary",
    "read_gmsh",
    "run_ranks",
    "save_decomposition",
    "save_mesh",
    "structured_box",
]
