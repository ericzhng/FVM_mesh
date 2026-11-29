"""Workaround for gmsh corrupting the process ``PATH`` on Windows.

Observed with gmsh 4.15 on Windows: ``gmsh.initialize()``/``finalize()`` rewrites the *real*
(Win32) ``PATH`` of the process to a truncated string (e.g. ``...;C:\\WINDOW;...``), while
``os.environ`` keeps its stale copy and looks unchanged.  Afterwards ``subprocess`` cannot find
programs by name, CuPy cannot load ``nvrtc-builtins*.dll``, MPI launchers fail, etc.

:func:`preserve_process_path` restores the variable on exit.  It is a no-op elsewhere.
"""

from __future__ import annotations

import contextlib
import os
import sys
from typing import Iterator, Optional


def _get_win32_path() -> Optional[str]:
    import ctypes

    buf = ctypes.create_unicode_buffer(32768)
    n = ctypes.windll.kernel32.GetEnvironmentVariableW("PATH", buf, 32768)  # type: ignore[attr-defined]
    return buf.value if n else None


def _set_win32_path(value: str) -> None:
    import ctypes

    ctypes.windll.kernel32.SetEnvironmentVariableW("PATH", value)  # type: ignore[attr-defined]


@contextlib.contextmanager
def preserve_process_path() -> Iterator[None]:
    """Restore the process-level ``PATH`` if the body (gmsh calls) changed it."""
    if sys.platform != "win32":
        yield
        return
    saved = _get_win32_path()
    try:
        yield
    finally:
        if saved is not None and _get_win32_path() != saved:
            _set_win32_path(saved)
            os.environ["PATH"] = saved
