"""Communicator layer: serial, in-process threads (for tests), and MPI.

All communicators share one small interface so mesh code and solvers never
import ``mpi4py`` directly:

* point-to-point: ``isend(array, dest, tag)`` / ``irecv(array, source, tag)``
  returning a request with ``wait()``; buffers must be contiguous NumPy arrays;
* collectives: ``allreduce(x, op)``, ``barrier()``, ``bcast(obj, root)``,
  ``scatter(objs, root)``, ``gather(obj, root)`` (pickle-able Python objects).

:class:`HaloExchanger` implements the halo update of a mesh's
:class:`~fvm_mesh.core.mesh.CommPlan` on top of it, with split ``begin`` /
``end`` phases so interior work can overlap communication.
"""

from __future__ import annotations

import operator
import pickle
import queue
import threading
from collections.abc import Callable, Sequence
from typing import Any, Protocol

import numpy as np

from .mesh import Mesh

_OPS = {
    "sum": operator.add,
    "max": np.maximum,
    "min": np.minimum,
}  # element-wise on arrays


class Request(Protocol):
    """Handle of a non-blocking send or receive."""

    def wait(self) -> None:
        """Block until the operation has completed."""


class Communicator(Protocol):
    """Interface shared by :class:`SerialComm`, :class:`MpiComm` and :class:`ThreadComm`."""

    rank: int
    size: int

    def isend(self, buf: np.ndarray, dest: int, tag: int = 0) -> Request:
        """Start sending the contiguous NumPy array ``buf`` to rank ``dest``."""

    def irecv(self, buf: np.ndarray, source: int, tag: int = 0) -> Request:
        """Start receiving into the contiguous array ``buf`` from rank ``source``."""

    def allreduce(self, value: Any, op: str = "sum") -> Any:
        """Reduce ``value`` (scalar or NumPy array) over all ranks; ``op`` is ``'sum'``, ``'max'`` or ``'min'``."""

    def barrier(self) -> None:
        """Wait until every rank has arrived."""

    def node_rank(self) -> int:
        """Rank among the ranks sharing this node (used to choose a GPU)."""

    def bcast(self, obj: Any, root: int = 0) -> Any:
        """Return ``obj`` of rank ``root`` on every rank."""

    def scatter(self, objs: Sequence[Any] | None, root: int = 0) -> Any:
        """Give rank ``i`` the entry ``objs[i]`` held by ``root``."""

    def gather(self, obj: Any, root: int = 0) -> list[Any] | None:
        """Collect one object per rank on ``root`` (``None`` elsewhere)."""

    def allgather(self, obj: Any) -> list[Any]:
        """Collect one object per rank on every rank."""

    def alltoall(self, objs: Sequence[Any]) -> list[Any]:
        """Send ``objs[j]`` to rank ``j``; return the objects received from every rank."""


class _Done:
    def wait(self) -> None:
        return None


# --------------------------------------------------------------------- serial
class SerialComm:
    """Single-rank communicator; every collective is the identity."""

    rank = 0
    size = 1

    def isend(self, buf, dest, tag=0):
        raise RuntimeError("SerialComm has no peers to send to")

    irecv = isend

    def allreduce(self, value, op="sum"):
        return value

    def node_rank(self) -> int:
        return 0

    def barrier(self) -> None:
        return None

    def bcast(self, obj, root=0):
        return obj

    def scatter(self, objs, root=0):
        return objs[0]

    def gather(self, obj, root=0):
        return [obj]

    def allgather(self, obj):
        return [obj]

    def alltoall(self, objs):
        return [objs[0]]


# ------------------------------------------------------------------------ MPI
class MpiComm:
    """Thin wrapper over an ``mpi4py`` communicator (default ``COMM_WORLD``)."""

    def __init__(self, comm=None) -> None:
        from mpi4py import MPI

        self._mpi = MPI
        self._c = MPI.COMM_WORLD if comm is None else comm
        self.rank = self._c.Get_rank()
        self.size = self._c.Get_size()

    def isend(self, buf, dest, tag=0):
        return self._c.Isend(np.ascontiguousarray(buf), dest=dest, tag=tag)

    def irecv(self, buf, source, tag=0):
        return self._c.Irecv(buf, source=source, tag=tag)

    def allreduce(self, value, op="sum"):
        mop = {"sum": self._mpi.SUM, "max": self._mpi.MAX, "min": self._mpi.MIN}[op]
        if isinstance(value, np.ndarray):  # buffer reduction: element-wise, no pickling
            out = np.empty_like(value)
            self._c.Allreduce(np.ascontiguousarray(value), out, op=mop)
            return out
        return self._c.allreduce(value, op=mop)

    def barrier(self) -> None:
        self._c.Barrier()

    def node_rank(self) -> int:
        """Rank among the ranks sharing this node (used to pick a GPU)."""
        shared = self._c.Split_type(self._mpi.COMM_TYPE_SHARED)
        try:
            return shared.Get_rank()
        finally:
            shared.Free()

    def bcast(self, obj, root=0):
        return self._c.bcast(obj, root=root)

    def scatter(self, objs, root=0):
        return self._c.scatter(objs, root=root)

    def gather(self, obj, root=0):
        return self._c.gather(obj, root=root)

    def allgather(self, obj):
        return self._c.allgather(obj)

    def alltoall(self, objs):
        return self._c.alltoall(list(objs))


# -------------------------------------------------------------------- threads
class _Group:
    def __init__(self, size: int) -> None:
        self.size = size
        self.barrier = threading.Barrier(size)
        self.boxes = {}
        self.lock = threading.Lock()
        self.slots: list = [None] * size

    def box(self, src: int, dst: int, tag: int) -> queue.Queue:
        with self.lock:
            return self.boxes.setdefault((src, dst, tag), queue.Queue())


class _RecvRequest:
    def __init__(self, q: queue.Queue, buf: np.ndarray, timeout: float) -> None:
        self._q, self._buf, self._timeout, self._done = q, buf, timeout, False

    def wait(self) -> None:
        if not self._done:
            try:
                data = self._q.get(timeout=self._timeout)
            except queue.Empty:
                raise TimeoutError(
                    "ThreadComm receive timed out (missing matching send?)"
                ) from None
            self._buf[...] = data
            self._done = True


class ThreadComm:
    """Communicator whose ranks are threads of one process (testing/debugging).

    Create a group with :func:`run_ranks`.  Semantics follow MPI: sends are
    buffered copies, receives match on ``(source, tag)`` in order.
    """

    def __init__(self, group: _Group, rank: int, timeout: float = 30.0) -> None:
        self._g, self.rank, self.size, self._timeout = group, rank, group.size, timeout

    def isend(self, buf, dest, tag=0):
        self._g.box(self.rank, dest, tag).put(np.array(buf, copy=True))
        return _Done()

    def irecv(self, buf, source, tag=0):
        return _RecvRequest(self._g.box(source, self.rank, tag), buf, self._timeout)

    def barrier(self) -> None:
        self._g.barrier.wait(self._timeout)

    def node_rank(self) -> int:
        return self.rank  # all thread-ranks live on one "node"

    def _exchange(self, obj):
        self.barrier()
        self._g.slots[self.rank] = obj
        self.barrier()
        out = list(self._g.slots)
        self.barrier()
        return out

    def allreduce(self, value, op="sum"):
        f = _OPS[op]
        vals = self._exchange(value)
        out = vals[0]
        for v in vals[1:]:
            out = f(out, v)
        return out

    def bcast(self, obj, root=0):
        return self._exchange(obj if self.rank == root else None)[root]

    def scatter(self, objs, root=0):
        return self._exchange(list(objs) if self.rank == root else None)[root][
            self.rank
        ]

    def gather(self, obj, root=0):
        out = self._exchange(obj)
        return out if self.rank == root else None

    def allgather(self, obj):
        return [pickle.loads(pickle.dumps(o)) for o in self._exchange(obj)]

    def alltoall(self, objs):
        if len(objs) != self.size:
            raise ValueError("alltoall needs one object per rank")
        table = self._exchange(list(objs))
        # round-trip through pickle: same isolation (and same picklability demands) as real MPI
        return [
            pickle.loads(pickle.dumps(table[src][self.rank]))
            for src in range(self.size)
        ]


def run_ranks(n: int, fn: Callable[[ThreadComm], Any], timeout: float = 60.0) -> list:
    """Run ``fn(comm)`` on ``n`` thread-ranks; return the list of results.

    The first exception raised by any rank is re-raised in the caller.
    """
    group = _Group(n)
    results: list = [None] * n
    errors: list = [None] * n

    def target(r: int) -> None:
        try:
            results[r] = fn(ThreadComm(group, r, timeout))
        except BaseException as exc:  # noqa: BLE001
            errors[r] = exc
            group.barrier.abort()

    threads = [
        threading.Thread(target=target, args=(r,), daemon=True) for r in range(n)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout)
    real = [
        e
        for e in errors
        if e is not None and not isinstance(e, threading.BrokenBarrierError)
    ]
    if real or any(e is not None for e in errors):
        raise (real or [e for e in errors if e is not None])[0]
    return results


# ---------------------------------------------------------------------- halos
class HaloExchanger:
    """Update halo cells of cell-centred fields from their owners.

    Works for NumPy and CuPy fields (the backend is taken from the array).  The
    exchanger owns persistent buffers.  Usage::

        halo = HaloExchanger(mesh, comm)
        halo.begin(phi)        # packs + posts non-blocking messages
        ...                    # work on cells < n_inner_cells
        halo.end(phi)          # waits, writes halo rows of ``phi``

    ``phi`` has shape ``(n_cells, ...)``; trailing dimensions are allowed.

    GPU fields: packing and unpacking run on the device.  By default messages
    are staged through pinned host buffers (works with any MPI).  With
    ``cuda_aware=True`` device buffers go straight to the communicator, which
    requires a CUDA-aware MPI (``MpiComm`` only).
    """

    def __init__(
        self, mesh: Mesh, comm: Communicator, tag: int = 7001, cuda_aware: bool = False
    ) -> None:
        if mesh.partition is None:
            raise ValueError("mesh is not partitioned")
        if mesh.partition.rank != comm.rank or mesh.partition.n_ranks != comm.size:
            raise ValueError(
                f"mesh is rank {mesh.partition.rank}/{mesh.partition.n_ranks} "
                f"but communicator is {comm.rank}/{comm.size}"
            )
        if cuda_aware and not isinstance(comm, MpiComm):
            raise ValueError("cuda_aware=True needs MpiComm with a CUDA-aware MPI")
        self.comm, self.tag, self.cuda_aware = comm, tag, cuda_aware
        self._plan = mesh.partition.comm
        self._bufs: dict = {}
        self._dev_idx: dict = {}
        self._pending: list = []

    def _buffers(self, field):
        from .device import backend_of

        be = backend_of(field)
        key = (be.name, be.device_id, field.shape[1:], field.dtype)
        if key not in self._bufs:
            ns, nr = self._plan.send.indices.size, self._plan.recv.indices.size
            shape_s, shape_r = (ns,) + field.shape[1:], (nr,) + field.shape[1:]
            entry = {"backend": be}
            if be.is_gpu:
                import cupyx

                xp = be.xp
                entry["dev"] = (
                    xp.empty(shape_s, field.dtype),
                    xp.empty(shape_r, field.dtype),
                )
                entry["host"] = (
                    cupyx.empty_pinned(shape_s, field.dtype),
                    cupyx.empty_pinned(shape_r, field.dtype),
                )
                entry["idx"] = (
                    be.asarray(self._plan.send.indices),
                    be.asarray(self._plan.recv.indices),
                )
            else:
                entry["host"] = (
                    np.empty(shape_s, field.dtype),
                    np.empty(shape_r, field.dtype),
                )
            self._bufs[key] = entry
        return self._bufs[key]

    def begin(self, field) -> None:
        """Pack the owned cells that neighbours need and post the non-blocking messages."""
        if self._pending:
            raise RuntimeError("begin() called twice without end()")
        e = self._buffers(field)
        be, plan = e["backend"], self._plan
        if be.is_gpu:
            be.use()
            ds, _ = e["dev"]
            be.xp.take(field, e["idx"][0], axis=0, out=ds)
            if self.cuda_aware:
                be.synchronize()
                sbuf, rbuf = e["dev"]
            else:
                ds.get(out=e["host"][0])  # blocking device->host copy
                sbuf, rbuf = e["host"]
        else:
            sbuf, rbuf = e["host"]
            np.take(field, plan.send.indices, axis=0, out=sbuf)
        so, ro = plan.send.offsets, plan.recv.offsets
        reqs = []
        for k, nb in enumerate(plan.neighbor_ranks):
            if ro[k + 1] > ro[k]:
                reqs.append(self.comm.irecv(rbuf[ro[k] : ro[k + 1]], int(nb), self.tag))
        for k, nb in enumerate(plan.neighbor_ranks):
            if so[k + 1] > so[k]:
                reqs.append(self.comm.isend(sbuf[so[k] : so[k + 1]], int(nb), self.tag))
        self._pending = reqs

    def end(self, field) -> None:
        """Wait for the messages and write the received values into the halo rows of ``field``."""
        for r in self._pending:
            r.wait()
        self._pending = []
        e = self._buffers(field)
        be = e["backend"]
        if be.is_gpu:
            be.use()
            dr = e["dev"][1]
            if not self.cuda_aware:
                dr.set(e["host"][1])  # host->device
            field[e["idx"][1]] = dr
        else:
            field[self._plan.recv.indices] = e["host"][1]

    def exchange(self, field) -> None:
        """Update the halo rows of ``field`` (``begin`` followed by ``end``)."""
        self.begin(field)
        self.end(field)


# --------------------------------------------------------------- distribution
def distribute_mesh(
    global_mesh: Mesh | None,
    comm: Communicator,
    *,
    n_halo_layers: int = 1,
    halo_type: str = "face",
    method: str = "auto",
    cell_weights: np.ndarray | None = None,
    root: int = 0,
) -> Mesh:
    """Partition on ``root`` and scatter one local mesh to every rank.

    Non-root ranks pass ``global_mesh=None``.  Simple and fine up to meshes that
    fit on one node; for larger cases pre-decompose and use :func:`load_rank_mesh`.
    """
    from .decompose import decompose
    from .partition import partition_mesh

    chunks = None
    if comm.rank == root:
        parts = partition_mesh(global_mesh, comm.size, method, cell_weights)
        chunks = decompose(
            global_mesh, parts, n_halo_layers=n_halo_layers, halo_type=halo_type
        )
    return comm.scatter(chunks, root)


def save_decomposition(
    locals_: Sequence[Mesh], prefix: str, compress: bool = True
) -> list[str]:
    """Write ``<prefix>.rank<k>.npz`` for every local mesh (``compress=False`` for zlib-free C++ readers)."""
    from .serialization import save_mesh

    paths = []
    for m in locals_:
        path = f"{prefix}.rank{m.partition.rank}.npz"
        save_mesh(m, path, compress=compress)
        paths.append(path)
    return paths


def load_rank_mesh(prefix: str, comm: Communicator) -> Mesh:
    """Each rank loads only its own file; no global mesh ever exists in memory."""
    from .serialization import load_mesh

    mesh = load_mesh(f"{prefix}.rank{comm.rank}.npz")
    if mesh.partition is None or mesh.partition.n_ranks != comm.size:
        raise ValueError(
            f"{prefix}.rank{comm.rank}.npz was written for "
            f"{mesh.partition.n_ranks if mesh.partition else 'no'} ranks, communicator has {comm.size}"
        )
    return mesh


def global_sum_owned(mesh: Mesh, comm: Communicator, values: np.ndarray) -> float:
    """Sum ``values`` (one per cell) over owned cells of all ranks."""
    return comm.allreduce(float(np.sum(values[: mesh.n_owned_cells])), "sum")
