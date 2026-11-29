"""Gmsh ``.msh`` reader producing a face-based :class:`Mesh` (needs ``gmsh``)."""

from __future__ import annotations

import numpy as np

from ._winenv import preserve_process_path
from .builder import build_mesh
from .csr import Csr
from .mesh import Mesh


def _lookup(ids: np.ndarray, sorter: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Position in ``ids`` of every ``query`` value; ``sorter = argsort(ids)``."""
    pos = np.clip(np.searchsorted(ids, query, sorter=sorter), 0, ids.size - 1)
    idx = sorter[pos]
    if np.any(ids[idx] != query):
        raise ValueError("element refers to a node that is not in the mesh")
    return idx


def read_gmsh(
    path: str,
    *,
    patch_kinds: dict[str, str] | None = None,
    verbosity: int = 0,
) -> Mesh:
    """Read a Gmsh file.

    Physical groups of dimension ``dim-1`` become boundary patches, physical
    groups of dimension ``dim`` become cell zones.  Boundary faces without a
    physical group end up in the ``defaultFaces`` patch.
    """
    try:
        import gmsh
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "read_gmsh requires the 'gmsh' package (pip install gmsh)"
        ) from exc

    with preserve_process_path():  # gmsh clobbers the Windows PATH, see _winenv
        owns = not gmsh.isInitialized()
        if owns:
            gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Verbosity", verbosity)
            gmsh.open(str(path))
            return _extract(gmsh, patch_kinds)
        finally:
            if owns:
                gmsh.finalize()
            else:
                gmsh.model.remove()


def _extract(gmsh, patch_kinds) -> Mesh:
    ntags, coords, _ = gmsh.model.mesh.getNodes()
    ntags = np.asarray(ntags, dtype=np.int64)
    nodes = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
    nsorter = np.argsort(ntags)

    etypes, etags, enodes = gmsh.model.mesh.getElements()
    dims = {
        int(t): int(gmsh.model.mesh.getElementProperties(int(t))[1]) for t in etypes
    }
    dim = max(dims.values())
    if dim not in (2, 3):
        raise ValueError(f"mesh dimension {dim} is not supported")

    conns, types, cell_tags = [], [], []
    for t, tg, nd in zip(etypes, etags, enodes):
        if dims[int(t)] != dim:
            continue
        n = int(gmsh.model.mesh.getElementProperties(int(t))[3])
        conns.append(
            _lookup(ntags, nsorter, np.asarray(nd, dtype=np.int64)).reshape(-1, n)
        )
        types.append(np.full(conns[-1].shape[0], int(t)))
        cell_tags.append(np.asarray(tg, dtype=np.int64))
    counts = np.concatenate([np.full(c.shape[0], c.shape[1]) for c in conns])
    cell_nodes = Csr.from_counts(counts, np.concatenate([c.ravel() for c in conns]))
    cell_types = np.concatenate(types)
    cell_tags = np.concatenate(cell_tags)
    csorter = np.argsort(cell_tags)

    # boundary faces (physical groups of dim-1)
    names, bf, bt = {}, [], []
    for d, ptag in gmsh.model.getPhysicalGroups(dim - 1):
        names[ptag] = gmsh.model.getPhysicalName(d, ptag) or f"patch{ptag}"
        for ent in gmsh.model.getEntitiesForPhysicalGroup(d, ptag):
            et, _, en = gmsh.model.mesh.getElements(d, ent)
            for t, nd in zip(et, en):
                n = int(gmsh.model.mesh.getElementProperties(int(t))[3])
                rows = _lookup(ntags, nsorter, np.asarray(nd, dtype=np.int64)).reshape(
                    -1, n
                )
                bf.append(rows)
                bt.append(np.full(rows.shape[0], ptag))
    width = max((r.shape[1] for r in bf), default=0)
    boundary_faces = (
        np.concatenate(
            [
                np.pad(r, ((0, 0), (0, width - r.shape[1])), constant_values=-1)
                for r in bf
            ]
        )
        if bf
        else None
    )
    boundary_tags = np.concatenate(bt) if bt else None

    # cell zones (physical groups of dim)
    zones = {}
    for d, ptag in gmsh.model.getPhysicalGroups(dim):
        name = gmsh.model.getPhysicalName(d, ptag) or f"zone{ptag}"
        ids = []
        for ent in gmsh.model.getEntitiesForPhysicalGroup(d, ptag):
            _, et, _ = gmsh.model.mesh.getElements(d, ent)
            for tg in et:
                ids.append(_lookup(cell_tags, csorter, np.asarray(tg, dtype=np.int64)))
        if ids:
            zones[name] = np.sort(np.concatenate(ids))

    return build_mesh(
        nodes,
        cell_nodes,
        cell_types,
        boundary_faces=boundary_faces,
        boundary_tags=boundary_tags,
        patch_names=names,
        patch_kinds=patch_kinds,
        cell_zones=zones,
    )
