"""Arbitrary-precision helpers (mpmath) for deep-zoom coordinates."""

from __future__ import annotations

import math

import mpmath
import numpy as np

from .config import ViewConfig

mpmath.mp.dps = 50


def to_mpf(v: str | float | int | mpmath.mpf) -> mpmath.mpf:
    """Convert to mpf without losing precision (strings stay exact)."""
    if isinstance(v, mpmath.mpf):
        return v
    if isinstance(v, str):
        return mpmath.mpf(v)
    return mpmath.mpf(v)


def needed_precision(zoom: str | float | mpmath.mpf) -> int:
    """Working decimal digits: ceil(log10(zoom)) + 5, min 30."""
    z = to_mpf(zoom)
    if z <= 0:
        return 30
    digits = int(mpmath.ceil(mpmath.log10(z))) + 5
    return max(30, digits)


def pixel_coords(
    view: ViewConfig, width: int, height: int, aa: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """Exact pixel center coordinates as two float64 arrays.

    Returns ``(cr, ci)`` of length ``width*height*aa*aa``: pixel centers for
    the full sample grid in row-major order over rows, then columns, then AA
    subsample offsets in row-major order (pixel ``(x, y)`` owns its ``aa*aa``
    samples contiguously). Center is resolved at full precision; the
    per-pixel offset is computed in mpf and converted once, so deep-zoom
    coordinates stay accurate to the working precision.

    Half-height of the view is ``1.5 / zoom`` (the classic "zoom 1 shows the
    full set with a small margin" convention: height spans 3.0).  AA
    subsamples sit on a regular ``aa`` grid inside each pixel (rotated-grid
    jitter lives in ``render.py``).
    """
    center_re = to_mpf(view.center_re)
    center_im = to_mpf(view.center_im)
    zoom = to_mpf(view.zoom)
    half_h = mpmath.mpf(3) / (2 * zoom)
    half_w = half_h * width / height

    n = width * height * aa * aa
    cr = np.empty(n, dtype=np.float64)
    ci = np.empty(n, dtype=np.float64)

    dx = 2 * half_w / (width * aa)
    dy = 2 * half_h / (height * aa)

    dps = max(mpmath.mp.dps, needed_precision(zoom))
    with mpmath.workdps(dps):
        # Precompute per-sample offsets once in mpf (exact at working precision).
        ox = [mpmath.mpf(k + 0.5) * dx - half_w for k in range(width * aa)]
        oy = [half_h - mpmath.mpf(k + 0.5) * dy for k in range(height * aa)]
        idx = 0
        for y in range(height):
            for x in range(width):
                re = center_re + ox[x * aa]  # updated below per sx
                for sy in range(aa):
                    im_f = float(center_im + oy[y * aa + sy])
                    for sx in range(aa):
                        re = center_re + ox[x * aa + sx]
                        cr[idx] = float(re)
                        ci[idx] = im_f
                        idx += 1
    return cr, ci
