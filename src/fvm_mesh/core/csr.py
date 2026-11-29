"""Flat ragged-array (CSR) container used for all variable-length mesh data.

A :class:`Csr` stores ``offsets`` (``n + 1`` entries) and ``indices``; row ``i``
is ``indices[offsets[i]:offsets[i + 1]]``.  Both are plain contiguous NumPy
arrays, so they can be handed unchanged to CuPy, Numba, or C++.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: dtype of local (per-rank) indices.  int32 halves memory traffic on GPUs.
INDEX_DTYPE = np.int32
#: dtype of CSR offsets and global ids.
LARGE_DTYPE = np.int64

_INT32_MAX = np.iinfo(np.int32).max


def as_index(a: np.ndarray | list) -> np.ndarray:
    """Cast to the local index dtype, raising if a value does not fit."""
    arr = np.asarray(a)
    if arr.size and arr.max() > _INT32_MAX:
        raise OverflowError("local index exceeds int32; partition the mesh further")
    return np.ascontiguousarray(arr, dtype=INDEX_DTYPE)


@dataclass
class Csr:
    """Ragged integer array in compressed-row form."""

    offsets: np.ndarray
    indices: np.ndarray

    def __post_init__(self) -> None:
        self.offsets = np.ascontiguousarray(self.offsets, dtype=LARGE_DTYPE)
        self.indices = np.ascontiguousarray(self.indices)
        if self.offsets.ndim != 1 or self.offsets.size == 0 or self.offsets[0] != 0:
            raise ValueError("offsets must be 1-D and start at 0")
        if self.offsets[-1] != self.indices.size:
            raise ValueError("offsets[-1] must equal len(indices)")

    def __len__(self) -> int:
        return self.offsets.size - 1

    def __getitem__(self, i: int) -> np.ndarray:
        return self.indices[self.offsets[i] : self.offsets[i + 1]]

    @property
    def counts(self) -> np.ndarray:
        """Number of entries in each row."""
        return np.diff(self.offsets)

    @property
    def row_ids(self) -> np.ndarray:
        """Row number of every entry in ``indices`` (length ``len(indices)``)."""
        return np.repeat(np.arange(len(self), dtype=INDEX_DTYPE), self.counts)

    @classmethod
    def from_counts(cls, counts: np.ndarray, indices: np.ndarray) -> Csr:
        """Build from the length of every row and the concatenated entries."""
        off = np.zeros(len(counts) + 1, dtype=LARGE_DTYPE)
        np.cumsum(counts, out=off[1:])
        return cls(off, indices)

    @classmethod
    def from_lists(cls, rows: list, dtype=INDEX_DTYPE) -> Csr:
        """Build from a list of integer sequences."""
        counts = np.fromiter((len(r) for r in rows), dtype=LARGE_DTYPE, count=len(rows))
        flat = np.concatenate([np.asarray(r) for r in rows]) if rows else np.empty(0)
        return cls.from_counts(counts, flat.astype(dtype, copy=False))

    def to_lists(self) -> list[list[int]]:
        """Return the rows as Python lists."""
        return [self[i].tolist() for i in range(len(self))]

    def take(self, rows: np.ndarray) -> Csr:
        """Return a new Csr made of ``rows`` (in that order)."""
        rows = np.asarray(rows, dtype=LARGE_DTYPE)
        counts = self.counts[rows]
        new_off = np.zeros(counts.size + 1, dtype=LARGE_DTYPE)
        np.cumsum(counts, out=new_off[1:])
        total = int(new_off[-1])
        starts = np.repeat(self.offsets[rows], counts)
        within = np.arange(total, dtype=LARGE_DTYPE) - np.repeat(new_off[:-1], counts)
        return Csr(new_off, self.indices[starts + within])

    def reduce_sum(self, values: np.ndarray) -> np.ndarray:
        """Sum ``values`` (one per entry) over each row.  Rows must be non-empty."""
        return np.add.reduceat(values, self.offsets[:-1], axis=0)

    def copy(self) -> Csr:
        """Return an independent copy."""
        return Csr(self.offsets.copy(), self.indices.copy())


def reverse_rows(csr: Csr, mask: np.ndarray) -> Csr:
    """Return ``csr`` with the entries of every row where ``mask`` is True reversed."""
    if not np.any(mask):
        return csr
    rid = csr.row_ids
    j = np.arange(csr.indices.size)
    src = np.where(mask[rid], 2 * csr.offsets[:-1][rid] + csr.counts[rid] - 1 - j, j)
    return Csr(csr.offsets, csr.indices[src])
