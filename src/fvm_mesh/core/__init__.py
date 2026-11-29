"""Face-based, partition-aware mesh data model (pure Python + NumPy/SciPy)."""

from .builder import build_mesh
from .check import CheckReport, check_decomposition, check_mesh
from .csr import Csr
from .decompose import decompose
from .mesh import CommPlan, Mesh, PartitionInfo, Patch
from .partition import cell_adjacency, partition_mesh, partition_summary
from .serialization import load_mesh, save_mesh
from .structured import structured_box


def read_gmsh(path, **kwargs):
    """Read a Gmsh ``.msh`` file (requires the ``gmsh`` package)."""
    from .io_gmsh import read_gmsh as _read

    return _read(path, **kwargs)


__all__ = [
    "CheckReport",
    "CommPlan",
    "Csr",
    "Mesh",
    "PartitionInfo",
    "Patch",
    "build_mesh",
    "cell_adjacency",
    "check_decomposition",
    "check_mesh",
    "decompose",
    "load_mesh",
    "partition_mesh",
    "partition_summary",
    "read_gmsh",
    "save_mesh",
    "structured_box",
]
