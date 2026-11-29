"""Test-suite wide setup."""

import matplotlib

matplotlib.use(
    "Agg"
)  # plots go to files; never try to open a Tk/Qt window (headless CI, broken Tcl)
