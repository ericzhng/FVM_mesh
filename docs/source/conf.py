# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html
import os
import sys

sys.path.insert(0, os.path.abspath("../../src"))  # Adjust path to your src directory

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "fvm_mesh"
copyright = "2025-2026, Eric Zhang"
author = "Eric Zhang"

import fvm_mesh

release = fvm_mesh.__version__
version = ".".join(release.split(".")[:2])

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",  # Optional: if you use Google or NumPy style docstrings
    "sphinx_rtd_theme",  # Optional: if you installed the theme
]

templates_path = ["_templates"]
exclude_patterns = []

# optional heavy dependencies are not needed to build the docs
autodoc_mock_imports = ["cupy", "cupyx", "mpi4py", "h5py", "vtk", "pymetis", "gmsh"]
autodoc_member_order = "bysource"


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "sphinx_rtd_theme"
html_static_path = []
