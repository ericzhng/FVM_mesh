fvm_mesh documentation
======================

A pure-Python (NumPy/SciPy) face-based, partition-aware unstructured mesh library for finite-volume
solvers written in Python or C++: 2D/3D, mixed cell types, periodic boundaries, MPI and CuPy support,
VTK/HDF5 output, a header-only C++ reader, and decomposition of meshes too large for one node.

Quick start
-----------

.. code-block:: python

    from fvm_mesh import structured_box, partition_mesh, decompose, check_mesh

    mesh = structured_box((64, 32, 32), lengths=(4, 2, 2), periodic=(True, False, False))
    assert check_mesh(mesh).ok
    locals_ = decompose(mesh, partition_mesh(mesh, 8), n_halo_layers=2)   # one Mesh per rank

See the ``readme.md`` in the repository for parallel, GPU, output and C++ usage.

.. toctree::
   :maxdepth: 2
   :caption: API reference

   fvm_mesh
