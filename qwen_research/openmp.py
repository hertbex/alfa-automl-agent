"""Ensure the OpenMP runtime is loadable before lightgbm/xgboost import.

Minimal platform images (python:3.12-slim and possibly the contest runner)
ship without the system libgomp that the lightgbm wheel links against; the
import then dies with 'libgomp.so.1: cannot open shared object file'. The
solution ZIP therefore bundles libgomp.so.1 next to the flattened modules
and preloads it globally: when the system already provides libgomp nothing
changes, otherwise the bundled copy satisfies the dependency for every
library loaded afterwards. Windows is a no-op.
"""
from __future__ import annotations

import ctypes
import sys
from pathlib import Path


def ensure_openmp_runtime(module_directory=None) -> bool:
    """Load libgomp globally; returns True when a runtime became available."""
    if sys.platform == "win32":
        return True
    try:
        ctypes.CDLL("libgomp.so.1", mode=ctypes.RTLD_GLOBAL)
        return True
    except OSError:
        pass
    bundled = (Path(module_directory) if module_directory else Path(__file__).resolve().parent) / "libgomp.so.1"
    if bundled.is_file():
        try:
            ctypes.CDLL(str(bundled), mode=ctypes.RTLD_GLOBAL)
            return True
        except OSError:
            return False
    return False
