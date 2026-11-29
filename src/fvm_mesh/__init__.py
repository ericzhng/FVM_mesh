"""FVM-Mesh: face-based, partition-aware unstructured meshes for finite volume solvers.

The supported API lives in :mod:`fvm_mesh.core` and is re-exported here.
``meshgen`` (Gmsh geometry/meshing helpers) and ``polymesh`` (legacy,
cell-based API) are imported lazily because they need ``gmsh``/``matplotlib``.
"""

import importlib

from .core import (
    Backend,
    CheckReport,
    CommPlan,
    Csr,
    DeviceMesh,
    HaloExchanger,
    Mesh,
    MpiComm,
    PartitionInfo,
    PeriodicPair,
    ParallelVtkWriter,
    Patch,
    PvdWriter,
    SerialComm,
    ThreadComm,
    bind_device,
    build_mesh,
    cell_adjacency,
    check_decomposition,
    check_mesh,
    decompose,
    distribute_mesh,
    get_backend,
    global_sum_owned,
    list_steps,
    load_mesh,
    make_periodic,
    load_rank_mesh,
    partition_mesh,
    partition_summary,
    read_fields,
    read_gmsh,
    run_ranks,
    save_decomposition,
    save_mesh,
    structured_box,
    write_fields,
    write_pvtu,
    write_vtu,
)

__version__ = "4.0.0.dev0"

__all__ = [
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
    "meshgen",
    "polymesh",
]


def __getattr__(name):
    if name in ("meshgen", "polymesh"):
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
