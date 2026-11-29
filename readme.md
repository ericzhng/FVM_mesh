# FVM Mesh

A pure-Python (NumPy/SciPy) **face-based, partition-aware unstructured mesh library** for
finite-volume solvers written in Python or C++. 2-D and 3-D; triangles, quads, tets, hexes,
prisms and pyramids (mixed meshes allowed).

* OpenFOAM-style `owner` / `neighbour` faces, flat CSR arrays only (no Python lists in the data model),
  `int32` local indices: arrays can be handed zero-copy to CuPy, Numba or C++.
* Fully vectorised construction (1e6 hexes in ~7 s on a laptop) and geometry
  (face area vectors, centres, volumes, interpolation weights, non-orthogonality, skewness).
* Domain decomposition with configurable halo depth (face or node adjacency), rank-local meshes with
  global ids, CSR communication plans, and exactly shared interface-face data.
* Partitioners: METIS (`pymetis`), weighted recursive coordinate bisection, Morton curve.
* Language-neutral `.npz` format (schema v1) readable from C++ (cnpy).
* Mesh and cross-rank validation (`check_mesh`, `check_decomposition`).

## Install

```bash
pip install -e ".[test]"        # numpy, scipy + gmsh, matplotlib, pytest
pip install pymetis             # optional: METIS partitioning
```

Extras: `gmsh`, `metis`, `viz`, `mpi`, `legacy`, `test`. Python >= 3.10.

## Quick start

```python
from fvm_mesh import structured_box, read_gmsh, partition_mesh, decompose, check_mesh, save_mesh

mesh = read_gmsh("case.msh")                 # or structured_box((64, 64, 32), lengths=(2, 1, 1))
print(mesh.summary()); assert check_mesh(mesh).ok

parts = partition_mesh(mesh, 8, method="auto")   # metis if installed, else rcb
locals_ = decompose(mesh, parts, n_halo_layers=2)  # one Mesh per rank
for m in locals_:
    save_mesh(m, f"case.rank{m.partition.rank}.npz")
```

### Meshes too large for one node

`decompose` needs the whole mesh in one process. `distribute_chunks` does not: every rank starts from *its own
slice of the cells* and ends with its local mesh (owned cells + halo), so no rank ever holds the global mesh.

```python
from fvm_mesh import MpiComm, structured_box_chunk, distribute_chunks, CellChunk

comm = MpiComm()
chunk = structured_box_chunk((400, 400, 400), comm)       # this rank's slab, generated analytically
# or build a CellChunk from your own reader: global cell/node ids, connectivity, coordinates, tagged faces
mesh = distribute_chunks(chunk, comm, n_halo_layers=2)    # collective; one part per rank
```

Partitioning is a distributed Morton-curve bisection (a few dozen small allreduces; balanced up to key ties,
not cut-minimising like METIS). Faces between ranks are matched by hashing their node set to a rendezvous
rank, so the cost scales with the partition *surface*; that step also fixes ownership and one canonical node
order, so both sides get bit-identical face data. The result follows the same conventions as `decompose` and is
verified against it. For 1e6 hexahedra: 3.5 GB peak / 14 s building the global mesh in one process, versus
1.1 GB per rank on 4 ranks (0.6 GB on 8) and 9.5 s (6.8 s); `benchmarks/bench_distributed.py` reproduces this.
Limits: no periodic meshes, no `halo_type="node"`, input chunks must carry global ids.

### Output: ParaView and restart files

```python
from fvm_mesh import ParallelVtkWriter, write_fields, read_fields

out = ParallelVtkWriter(mesh, comm, "results", "case")   # every rank calls write(); open results/case.pvd
out.write(t, {"p": p, "U": U})                           # owned cells only; adds `rank` and `global_cell_id`

write_fields("ck.h5", mesh, comm, {"p": p, "U": U}, step=k, time=t)   # needs h5py
fields, t = read_fields("ck.h5", mesh)                   # any decomposition: restart on a different rank count
```

VTK files are written by pure Python (no VTK needed): one `.vtu` per rank and step, a `.pvtu` master, a `.pvd`
time series (all six cell types are checked against VTK's cell validator). HDF5 checkpoints are indexed by
global cell id; writes are serialised in rank order (stock `h5py`), so they suit checkpoints rather than
per-step output.

### Periodic boundaries

```python
from fvm_mesh import structured_box, make_periodic
mesh = structured_box((64, 32, 32), lengths=(4, 2, 2), periodic=(True, False, True))
# any mesh with matching patches (node/face-matched, e.g. gmsh setPeriodic):
mesh = make_periodic(read_gmsh("channel.msh"), [("inlet", "outlet")])   # offset inferred, or pass it
```

Each matched pair of boundary faces is merged into one *internal* face between the two cells, so cell
adjacency, partitioning, halos, operators and file formats need no special cases (a periodic pair may
straddle ranks and then simply becomes an interface face). `mesh.face_shift` holds, per internal face, the
vector to add to the neighbour cell centre to get its image next to the owner (`None` without periodic
faces); `face_d`, `face_weights`, non-orthogonality and skewness already include it. Limits: translation
periodicity only, `halo_type="node"` does not cross periodic faces, and a periodic direction needs >= 2 cells.

### Running in parallel

```python
from fvm_mesh import MpiComm, HaloExchanger, distribute_mesh, load_rank_mesh, global_sum_owned

comm = MpiComm()                                    # mpiexec -n 8 python run.py
mesh = distribute_mesh(read_gmsh("case.msh") if comm.rank == 0 else None, comm, n_halo_layers=2)
#  ...or, for big cases, write once with save_decomposition(...) and on every rank:
# mesh = load_rank_mesh("case", comm)               # reads only case.rank<k>.npz

halo = HaloExchanger(mesh, comm)                    # persistent buffers, non-blocking messages
halo.begin(phi)                                     # post sends/receives
residual_inner = ...                                # work on cells < mesh.partition.n_inner_cells
halo.end(phi)                                       # halo rows of phi are now up to date
total_volume = global_sum_owned(mesh, comm, mesh.cell_volumes)
```

`SerialComm` (one rank) and `ThreadComm` / `run_ranks(n, fn)` (ranks as threads, for tests and
debugging without MPI) implement the same interface. C++ solvers read the `.rank<k>.npz` files and use
`partition.comm` directly (`neighbor_ranks`, CSR `send` / `recv` local-cell lists, sorted by global id on
both sides).

### GPU (CuPy)

```python
import cupy as cp
from fvm_mesh import bind_device, HaloExchanger
from fvm_mesh.core import ops

be = bind_device(comm)               # one GPU per rank: node-local rank % n_gpus
dm = mesh.to_device(be)              # lazy: arrays are uploaded on first use (int32 indices, float64)
phi = cp.asarray(phi_host)
halo = HaloExchanger(mesh, comm)     # same class; packs/unpacks on the GPU
halo.begin(phi); halo.end(phi)       # staged via pinned host buffers; cuda_aware=True for CUDA-aware MPI
grad = ops.gradient(dm, phi, phi_boundary)   # deterministic SpMV-based Green-Gauss
```

`dm.face_to_cell` is a sparse signed face-to-cell operator (no atomics), `dm.cell_faces` etc. are
CSR `(offsets, indices)` device arrays that CUDA kernels or C++ code can use directly
(`__cuda_array_interface__` / DLPack). `python benchmarks/bench_gpu.py` compares CPU and GPU
(RTX 3080, 1e6 hex cells: Green-Gauss gradient 164 ms CPU vs 12 ms GPU, identical results).

### C++ solvers

`cpp/include/fvm_mesh/fvm_mesh.hpp` is a dependency-free, header-only C++17 reader for the `.npz` files
(global meshes and the per-rank files from `save_decomposition`):

```cpp
#include <fvm_mesh/fvm_mesh.hpp>
auto m = fvm_mesh::load_mesh("case.rank3.npz");   // throws std::runtime_error on any inconsistency
for (size_t f = 0; f < m.n_internal_faces; ++f) {  // owner/neighbour faces, Sf points owner -> neighbour
    int o = m.owner[f], n = m.neighbour[f];  const double* sf = &m.face_sf[3 * f];  double w = m.face_weights[f];
}
const auto& plan = m.partition->comm;               // neighbor_ranks, CSR send / recv (sorted by global id)
```

The same flat arrays as in Python (`std::vector`, row-major `(n,3)`), plus `patches`, `cell_zones` and the
`partition` info. Copy `.data()` to the GPU with `cudaMemcpy`. Write meshes with
`save_mesh(mesh, path, compress=False)` / `save_decomposition(..., compress=False)` for a zlib-free build, or
define `FVM_MESH_USE_ZLIB` and link zlib to read the default compressed files. The reader validates sizes,
CSR monotonicity and all index ranges, so a corrupt file raises instead of crashing (checked with a fuzzer:
`python cpp/tests/fuzz_reader.py`). `cpp/examples/halo_mpi.cpp` is a complete MPI halo exchange driven by the
stored plan; `cpp/CMakeLists.txt` provides the `fvm_mesh::fvm_mesh` target.

> **Windows + gmsh:** gmsh 4.15 truncates the process `PATH` on `initialize()`/`finalize()`, which breaks
> `subprocess`, MPI launches and CuPy's NVRTC afterwards. `fvm_mesh.read_gmsh` and `PolyMesh.read_gmsh`
> restore it; if you call `gmsh.initialize()` yourself (e.g. with `meshgen`) wrap it in
> `fvm_mesh.core._winenv.preserve_process_path()`.

## Data model (`fvm_mesh.core.Mesh`)

| Array | Shape | Meaning |
|---|---|---|
| `nodes` | `(nn,3)` | coordinates (2-D meshes lie in the xy-plane) |
| `cell_nodes`, `face_nodes` | CSR | `offsets` (int64), `indices` (int32) |
| `owner`, `neighbour` | `(nf,)`, `(n_internal,)` | face -> cells; `owner < neighbour` |
| `cell_faces`, `cell_face_signs` | CSR, `(entries,)` | faces of a cell, `+1` if the cell is the owner |
| `face_sf`, `face_areas`, `face_normals`, `face_centers` | `(nf,3)`/`(nf,)` | `Sf` points owner -> neighbour; 2-D uses unit thickness |
| `cell_centers`, `cell_volumes` | `(nc,3)`, `(nc,)` | true centroid / volume (area in 2-D) |
| `face_d`, `face_weights`, `face_delta_coeffs`, `face_nonorth_delta_coeffs`, `face_non_orthogonality`, `face_skewness` | per face | interpolation / correction data |
| `patches` | list | `Patch(name, kind, start, size, tag)` contiguous boundary ranges |
| `cell_zones` | dict | physical volume groups -> cell ids |

Face order: `[internal | patch 0 | patch 1 | ...]`.
Partitioned meshes (`mesh.partition`): cells `[owned inner | owned interface | halo layer 1 | ...]`;
internal faces end with the *interface* faces (owned-halo, grouped by neighbour rank, ascending global id);
`partition.cell_gid / node_gid / face_gid` give global ids. Halo cells have geometry but only the faces
shared with owned cells; halo layers >= 2 have no faces.

## Status / roadmap

Done: face-based core, vectorised geometry, decomposition, serialization, validation, MPI/thread/serial
communicators with overlapped halo exchange, per-rank mesh files, tests (including real `mpiexec -n 4`).
CuPy backend (device views, SpMV operators, GPU halo pack/unpack, GPU-per-rank binding).
C++ header-only reader with validation, fuzzing and an MPI halo example.
Periodic (translation) boundaries.
Parallel output (VTK pieces + PVD, HDF5 checkpoints with decomposition-independent restart).
Distributed partitioning/decomposition for meshes that do not fit on one node.
Next: graph-based (cut-minimising) distributed partitioning, node-adjacency and periodic support there.

The older cell-based `fvm_mesh.polymesh` / `fvm_mesh.meshgen` modules remain for compatibility
(`PolyMesh.to_mesh()` converts); `meshgen` is still the Gmsh geometry helper.

## Tests

```bash
python -m pytest
```

## License

MIT, see `LICENSE.md`. Author: Eric Zhang.
