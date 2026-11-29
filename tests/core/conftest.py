import pytest

from fvm_mesh.core import structured_box


@pytest.fixture(params=[(6, 5), (4, 3, 3)], ids=["2d", "3d"])
def box(request):
    return structured_box(
        request.param, lengths=[1.0 + 0.5 * i for i in range(len(request.param))]
    )


def gmsh_box_mesh(path, kind="tet", size=0.35):
    gmsh = pytest.importorskip("gmsh")
    from fvm_mesh.core._winenv import preserve_process_path

    with preserve_process_path():
        _generate(gmsh, path, kind, size)
    return path


def _generate(gmsh, path, kind, size):
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Verbosity", 0)
        gmsh.model.add("m")
        if kind == "tet":
            v = gmsh.model.occ.addBox(0, 0, 0, 1, 1, 1)
            gmsh.model.occ.synchronize()
            surfs = [s[1] for s in gmsh.model.getBoundary([(3, v)], oriented=False)]
            gmsh.model.addPhysicalGroup(2, surfs[:2], name="inlet")
            gmsh.model.addPhysicalGroup(2, surfs[2:], name="wall")
            gmsh.model.addPhysicalGroup(3, [v], name="fluid")
        elif kind == "prism":  # extruded triangles -> prisms
            r = gmsh.model.occ.addRectangle(0, 0, 0, 1, 1)
            gmsh.model.occ.extrude([(2, r)], 0, 0, 1, numElements=[3], recombine=True)
            gmsh.model.occ.synchronize()
            gmsh.model.addPhysicalGroup(3, [1], name="fluid")
        elif kind == "periodic2d":  # triangles, left/right node-matched for periodicity
            r = gmsh.model.occ.addRectangle(0, 0, 0, 2, 1)
            gmsh.model.occ.synchronize()
            gmsh.model.addPhysicalGroup(2, [r], name="fluid")
            # occ rectangle curves: 1 bottom, 2 right, 3 top, 4 left
            for tag, name in ((1, "bottom"), (2, "right"), (3, "top"), (4, "left")):
                gmsh.model.addPhysicalGroup(1, [tag], name=name)
            gmsh.model.mesh.setPeriodic(
                1, [2], [4], [1, 0, 0, 2, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
            )
        else:  # mixed 2-D
            r = gmsh.model.occ.addRectangle(0, 0, 0, 2, 1)
            c = gmsh.model.occ.addDisk(1.0, 0.5, 0, 0.2, 0.2)
            out, _ = gmsh.model.occ.cut([(2, r)], [(2, c)])
            gmsh.model.occ.synchronize()
            gmsh.model.addPhysicalGroup(2, [e[1] for e in out], name="fluid")
            curves = [e[1] for e in gmsh.model.getBoundary(out, oriented=False)]
            gmsh.model.addPhysicalGroup(1, curves, name="walls")
            gmsh.option.setNumber("Mesh.RecombineAll", 1)
            gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 2)
        gmsh.option.setNumber("Mesh.MeshSizeMax", size)
        gmsh.model.mesh.generate(3 if kind in ("tet", "prism") else 2)
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
