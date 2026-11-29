"""Array backends (NumPy / CuPy) and device views of a :class:`Mesh`.

The host :class:`Mesh` stays the single source of truth.  ``mesh.to_device(b)``
returns a :class:`DeviceMesh` whose arrays are created lazily on first access
(so only what a solver touches uses device memory).  Everything is flat and
contiguous, indices are ``int32``; solvers written in Python can use the
arrays directly, C++/CUDA solvers can take the pointers (``__cuda_array_interface__``,
DLPack) or read the same data from the ``.npz`` files.

Multi-GPU: bind each rank to a GPU with :func:`bind_device`, then give each rank
its own ``DeviceMesh``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as _sp

from .mesh import Mesh


class Backend:
    """Array namespace plus the matching sparse module."""

    def __init__(self, name: str = "numpy", device_id: int = 0) -> None:
        self.name = name
        self.device_id = device_id
        if name == "numpy":
            self.xp, self.sparse, self.is_gpu = np, _sp, False
        elif name == "cupy":
            try:
                import cupy
                import cupyx.scipy.sparse as cps
            except ImportError as exc:
                raise ImportError(
                    "backend 'cupy' needs CuPy (pip install cupy-cuda12x / cupy-cuda13x)"
                ) from exc
            self.xp, self.sparse, self.is_gpu = cupy, cps, True
            self.use()
        else:
            raise ValueError(f"unknown backend {name!r}; use 'numpy' or 'cupy'")

    def use(self) -> None:
        """Make this backend's device current for the calling thread."""
        if self.is_gpu:
            self.xp.cuda.Device(self.device_id).use()

    def asarray(self, host: np.ndarray):
        """Copy a host array to this backend's device (no-op for NumPy)."""
        self.use()
        return self.xp.asarray(host) if self.is_gpu else host

    def to_host(self, a) -> np.ndarray:
        """Return a NumPy copy of a backend array."""
        return self.xp.asnumpy(a) if self.is_gpu else np.asarray(a)

    def synchronize(self) -> None:
        """Wait for all queued device work to finish (no-op for NumPy)."""
        if self.is_gpu:
            self.use()
            self.xp.cuda.Device().synchronize()

    def __repr__(self) -> str:
        return (
            f"Backend({self.name!r}, device={self.device_id})"
            if self.is_gpu
            else "Backend('numpy')"
        )


def backend_of(array: Any) -> Backend:
    """Backend matching an existing array (cupy arrays -> their current device)."""
    if type(array).__module__.split(".")[0] == "cupy":
        return Backend("cupy", int(array.device.id))
    return Backend("numpy")


def get_backend(spec: str | Backend | None = None) -> Backend:
    """``None``/``"numpy"``, ``"cupy"``, ``"cuda"``, ``"cuda:1"`` or a Backend."""
    if isinstance(spec, Backend):
        return spec
    if spec in (None, "numpy", "cpu"):
        return Backend("numpy")
    if spec in ("cupy", "cuda", "gpu"):
        return Backend("cupy", 0)
    if isinstance(spec, str) and spec.startswith(("cuda:", "cupy:", "gpu:")):
        return Backend("cupy", int(spec.split(":")[1]))
    raise ValueError(f"cannot interpret backend {spec!r}")


def bind_device(comm, n_devices: int | None = None) -> Backend:
    """CuPy backend for this rank: node-local rank ``% n_devices`` (round robin)."""
    if n_devices is None:
        import cupy

        n_devices = cupy.cuda.runtime.getDeviceCount()
    return Backend("cupy", comm.node_rank() % n_devices)


class DeviceMesh:
    """Lazily materialised copy of a mesh's arrays on a backend."""

    _ARRAYS = (
        "nodes", "owner", "neighbour", "cell_types", "face_centers", "face_sf", "face_areas",
        "face_normals", "face_d", "face_weights", "face_delta_coeffs", "face_nonorth_delta_coeffs",
        "face_non_orthogonality", "face_skewness", "cell_centers", "cell_volumes",
        "cell_face_signs", "face_shift",
    )  # fmt: skip
    _SCALARS = ("dim", "n_nodes", "n_cells", "n_faces", "n_internal_faces", "n_boundary_faces",
                "n_owned_cells", "n_halo_cells")  # fmt: skip

    def __init__(self, mesh: Mesh, backend: Backend | str | None = "cupy") -> None:
        self.host = mesh
        self.backend = get_backend(backend)
        self._cache: dict[str, Any] = {}

    def __getattr__(self, name: str):
        if name.startswith("_") or name in ("host", "backend"):
            raise AttributeError(name)
        if name in self._ARRAYS:
            if name not in self._cache:
                host = getattr(self.host, name)
                self._cache[name] = None if host is None else self.backend.asarray(host)
            return self._cache[name]
        if name in self._SCALARS:
            return getattr(self.host, name)
        raise AttributeError(f"DeviceMesh has no attribute {name!r}")

    # -- CSR connectivity ------------------------------------------------
    def _csr(self, key: str, csr):
        if key not in self._cache:
            self._cache[key] = (
                self.backend.asarray(csr.offsets.astype(np.int32)),
                self.backend.asarray(csr.indices),
            )
        return self._cache[key]

    @property
    def cell_faces(self):
        """``(offsets, indices)`` of faces per cell (int32 on device)."""
        return self._csr("cell_faces", self.host.cell_faces)

    @property
    def face_nodes(self):
        """``(offsets, indices)`` of the nodes of every face (int32 on device)."""
        return self._csr("face_nodes", self.host.face_nodes)

    @property
    def cell_nodes(self):
        """``(offsets, indices)`` of the nodes of every cell (int32 on device)."""
        return self._csr("cell_nodes", self.host.cell_nodes)

    @property
    def face_to_cell(self):
        """Sparse ``(n_cells, n_faces)`` matrix: signed sum of face values per cell.

        ``A @ flux`` is the net outflow of every cell; it is a CSR SpMV, so it is
        deterministic and atomics-free on GPUs.
        """
        if "face_to_cell" not in self._cache:
            off, idx = self.cell_faces
            data = self.backend.asarray(self.host.cell_face_signs)
            self._cache["face_to_cell"] = self.backend.sparse.csr_matrix(
                (data, idx, off), shape=(self.n_cells, self.n_faces)
            )
        return self._cache["face_to_cell"]

    # -- communication indices --------------------------------------------
    def comm_indices(self):
        """Device copies of the halo ``(send_indices, recv_indices)``."""
        if "comm" not in self._cache:
            plan = self.host.partition.comm
            self._cache["comm"] = (
                self.backend.asarray(plan.send.indices),
                self.backend.asarray(plan.recv.indices),
            )
        return self._cache["comm"]

    # -- misc ---------------------------------------------------------------
    @property
    def nbytes(self) -> int:
        """Device bytes currently held by this view."""
        total = 0
        for v in self._cache.values():
            items = v if isinstance(v, tuple) else (v,)
            for a in items:
                if hasattr(a, "indptr"):  # sparse matrix
                    total += a.data.nbytes + a.indices.nbytes + a.indptr.nbytes
                else:
                    total += int(a.nbytes)
        return total

    def release(self) -> None:
        """Drop all device arrays."""
        self._cache.clear()
