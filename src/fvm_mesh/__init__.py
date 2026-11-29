"""FVM-Mesh: face-based, partition-aware unstructured meshes for finite volume solvers.

The supported API lives in :mod:`fvm_mesh.core` and is re-exported here.
``meshgen`` (Gmsh geometry/meshing helpers) and ``polymesh`` (legacy,
cell-based API) are imported lazily because they need ``gmsh``/``matplotlib``.
"""

import importlib

from .core import (
    CheckReport,
    CommPlan,
    Csr,
    Mesh,
    PartitionInfo,
    Patch,
    build_mesh,
    cell_adjacency,
    check_decomposition,
    check_mesh,
    decompose,
    load_mesh,
    partition_mesh,
    partition_summary,
    read_gmsh,
    save_mesh,
    structured_box,
)

__version__ = "4.0.0.dev0"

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
    "meshgen",
    "polymesh",
]


def __getattr__(name):
    if name in ("meshgen", "polymesh"):
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
