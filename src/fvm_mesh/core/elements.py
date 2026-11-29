"""Registry of supported linear cell types (Gmsh numbering).

Face templates list local node indices of each face.  Orientation of the
templates is irrelevant: the mesh builder orients every face geometrically.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ElementType:
    """A supported linear cell type with its Gmsh id, node count and face templates."""

    gmsh_id: int
    name: str
    dim: int
    n_nodes: int
    faces: tuple[tuple[int, ...], ...]


def _e(gid, name, dim, n, faces) -> ElementType:
    return ElementType(gid, name, dim, n, tuple(tuple(f) for f in faces))


ELEMENT_TYPES: dict[int, ElementType] = {
    e.gmsh_id: e
    for e in (
        _e(2, "triangle", 2, 3, [[0, 1], [1, 2], [2, 0]]),
        _e(3, "quadrangle", 2, 4, [[0, 1], [1, 2], [2, 3], [3, 0]]),
        _e(4, "tetrahedron", 3, 4, [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]]),
        _e(
            5,
            "hexahedron",
            3,
            8,
            [
                [0, 3, 2, 1],
                [4, 5, 6, 7],
                [0, 1, 5, 4],
                [1, 2, 6, 5],
                [2, 3, 7, 6],
                [3, 0, 4, 7],
            ],
        ),
        _e(
            6,
            "prism",
            3,
            6,
            [[0, 2, 1], [3, 4, 5], [0, 1, 4, 3], [1, 2, 5, 4], [2, 0, 3, 5]],
        ),
        _e(
            7,
            "pyramid",
            3,
            5,
            [[0, 3, 2, 1], [0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
        ),
    )
}

#: Boundary-face element types (1D lines for 2D meshes, tri/quad for 3D).
FACE_TYPE_IDS = {1: 2, 2: 3, 3: 4}  # gmsh id -> number of nodes


def get_element_type(gmsh_id: int) -> ElementType:
    """Return the :class:`ElementType` for a Gmsh element id; raise ``NotImplementedError`` if unsupported."""
    try:
        return ELEMENT_TYPES[int(gmsh_id)]
    except KeyError:
        raise NotImplementedError(
            f"Element type {gmsh_id} is not supported; supported: "
            + ", ".join(f"{e.gmsh_id}={e.name}" for e in ELEMENT_TYPES.values())
        ) from None
