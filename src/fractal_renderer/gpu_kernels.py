"""CUDA entry points: one per CPU pixel function, each running that function as is.

Imported by :mod:`.gpu` once a CUDA device is known to work.
"""

from __future__ import annotations

import os
import sys

import numpy as np
from numba import cuda

from .bla import _bla_pixel, _ship_pixel
from .coloring import _color_pixel
from .kernels import _STRIPE_RING, _grid_pixel
from .perturbation import _delta_pixel

_RING = (_STRIPE_RING, 2)


def _source_stamp() -> int:
    """Newest change to any module whose code ends up in a kernel."""
    pixels = (_bla_pixel, _color_pixel, _delta_pixel, _grid_pixel)
    files = [sys.modules[p.py_func.__module__].__file__ for p in pixels]
    return max(os.stat(f).st_mtime_ns for f in files)


def build() -> dict:
    """Kernels by pixel function; each takes ``(n, args)`` and runs ``n`` threads."""
    # numba's disk cache notices changes to this file only.  It does hash
    # closure values, so capturing the stamp makes it notice the others.
    stamp = _source_stamp()

    @cuda.jit(cache=True)
    def bla(n, args):
        i = cuda.grid(1)
        if i < n and stamp:
            _bla_pixel(i, cuda.local.array(_RING, np.float64), *args)

    @cuda.jit(cache=True)
    def ship(n, args):
        i = cuda.grid(1)
        if i < n and stamp:
            _ship_pixel(i, cuda.local.array(_RING, np.float64), *args)

    @cuda.jit(cache=True)
    def delta(n, args):
        i = cuda.grid(1)
        if i < n and stamp:
            _delta_pixel(i, cuda.local.array(_RING, np.float64), *args)

    @cuda.jit(cache=True)
    def grid(n, args):
        i = cuda.grid(1)
        if i < n and stamp:
            _grid_pixel(i, cuda.local.array(_RING, np.float64), *args)

    @cuda.jit(cache=True)
    def color(n, args):
        i = cuda.grid(1)
        if i < n and stamp:
            _color_pixel(i, *args)

    return {
        _bla_pixel: bla, _ship_pixel: ship, _delta_pixel: delta, _grid_pixel: grid,
        _color_pixel: color,
    }
