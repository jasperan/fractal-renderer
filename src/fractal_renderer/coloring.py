"""Per-pixel coloring: PixelStats -> linear RGB (plan §2.3).

Coloring never iterates the fractal.  Kernels run the iteration and populate a
:class:`PixelStats` per sample (filling only the fields the active
:class:`~fractal_renderer.config.ColorMode` needs, as reported by
:func:`needed_stats`); a :class:`Colorizer` from :func:`make_colorizer` maps
those statistics to a linear RGB triple in ``[0, 1]``.

Conventions shared with the kernels
----------------------------------
* **Bailout** is a squared radius (the classic ``4.0``): escape is
  ``|z|^2 > bailout``.  ``smooth_iteration`` takes ``|z|``'s squared value
  implicitly via ``bailout`` and computes, with ``|z|`` the final modulus::

      n + 1 - log2(log(|z|) / log(bailout))

  i.e. ``n + 1 - log(log(|z|)/log(bailout)) / log 2``, which equals the
  plan's ``n + 1 + log(log(bailout)/log|z|)/log 2``.
* **Stripes**: ``stripe_average`` maps an orbit window to ``[0, 1]`` via
  ``0.5 + 0.5 * mean(sin(freq * arg(z) + width * log|z|))``.
* **Orbit trap**: distance from ``z`` to a shape scaled by ``trap_size``
  (see :func:`orbit_trap`).
* **Distance estimate**: ``de = |z| * log(|z|) / |dz| / pixel_scale`` in
  pixel units.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Protocol

import numba
import numpy as np

from .config import ColorConfig, ColorMode, InteriorMode
from .palettes import (
    Palette,
    get_palette,
    linear_to_srgb,
    sample,
    srgb_to_linear,
)

__all__ = [
    "Colorizer",
    "PixelStats",
    "needed_stats",
    "smooth_iteration",
    "stripe_average",
    "orbit_trap",
    "distance_estimate",
    "make_colorizer",
    "colorize_arrays",
    "linear_to_srgb",
    "srgb_to_linear",
    "LN2",
    "DEFAULT_BAILOUT",
]

LN2 = math.log(2.0)
DEFAULT_BAILOUT = 4.0

# Natural palette-coordinate scales per mode (chosen so palette_density=1.0
# yields a pleasing number of palette cycles for a typical scene):
#   smooth / plain : 1 palette cycle per 10 smooth-iteration units
#   distance est.  : 1 palette cycle per 4 octaves of distance estimate
#   orbit trap     : 1 palette cycle per trap_size unit of trap distance
#   interior avg   : the average-z value is already in [0, 1)
SMOOTH_UNIT = 10.0
DE_OCTAVES = 4.0
PLAIN_UNIT = 4.0
# Stripe-average: stripe in [0,1] shifts the palette index by up to
# ±STRIPE_AMPLITUDE smooth-iteration units (half a palette cycle at density 1).
# The stripe weight ramps in over the first STRIPE_RAMP iterations: a 1-step
# orbit has a 1-sample stripe window, which would otherwise jump at the escape
# circle (a visible seam in low-zoom stripe renders).
STRIPE_AMPLITUDE = 8.0
STRIPE_RAMP = 8.0

_MODE_CODES = {
    ColorMode.SMOOTH_ITERATION: 0,
    ColorMode.PLAIN_ITERATION: 1,
    ColorMode.STRIPE_AVERAGE: 2,
    ColorMode.ORBIT_TRAP: 3,
    ColorMode.DISTANCE_ESTIMATION: 4,
    ColorMode.INTERIOR: 5,
}


@dataclass(frozen=True)
class PixelStats:
    """Per-sample iteration statistics produced by kernels/engine."""

    iterations: int  # escaped: exact n; interior: -1
    smooth: float  # smooth iteration count (log-log); NaN when interior
    z_re: float  # final z real part (may be NaN if unused)
    z_im: float
    stripe: float  # stripe average in [0, 1]; NaN when mode != STRIPE_AVERAGE
    trap: float  # orbit-trap distance; NaN when mode != ORBIT_TRAP
    de: float  # exterior distance estimate in pixel units; NaN when unavailable
    interior_avg: float  # average-z interior value; NaN when not interior


def needed_stats(cfg: ColorConfig) -> set[str]:
    """Return the PixelStats keys a kernel must fill for ``cfg.mode``.

    ``"iterations"`` and ``"smooth"`` are always included (every mode needs
    them; interiors are signalled via ``iterations == -1``).  Extra keys:

    * ``STRIPE_AVERAGE`` -> ``"stripe"``
    * ``ORBIT_TRAP`` -> ``"trap"`` (plus ``"z_re"``/``"z_im"`` as the final z)
    * ``DISTANCE_ESTIMATION`` -> ``"de"``
    * ``INTERIOR`` -> ``"interior_avg"`` (when ``cfg.interior_mode == AVERAGE_Z``;
      otherwise no extra key is required)
    * ``SMOOTH_ITERATION`` / ``PLAIN_ITERATION`` -> no extras

    Array dtypes in the kernel ``stats`` mapping: ``"iterations"`` is int32;
    every other key is float64.
    """
    keys = {"iterations", "smooth"}
    mode = ColorMode(cfg.mode)
    if mode is ColorMode.STRIPE_AVERAGE:
        keys.add("stripe")
    elif mode is ColorMode.ORBIT_TRAP:
        keys.add("trap")
    elif mode is ColorMode.DISTANCE_ESTIMATION:
        keys.add("de")
    # Interior average-z coloring applies in every mode (interior pixels are
    # colored by the colorizer regardless of the exterior mode).
    if InteriorMode(cfg.interior_mode) is InteriorMode.AVERAGE_Z:
        keys.add("interior_avg")
    return keys


def smooth_iteration(n: int, zr: float, zi: float, bailout: float) -> float:
    """Smooth (log-log) iteration count for a point that escaped at step ``n``.

    ``bailout`` is the squared escape radius (escape when ``|z|^2 > bailout``);
    ``zr``/``zi`` are the final ``z`` after escaping.  Returns::

        n + 1 - log(log(|z|) / log(bailout)) / log(2)

    which is algebraically ``n + 1 + log(log(bailout) / log|z|) / log 2``.
    Returns NaN when the inputs cannot yield a finite count (``|z| <= 1`` or
    non-positive/non-finite ``bailout``).
    """
    r = math.hypot(zr, zi)
    if not math.isfinite(r) or r <= 1.0 or not math.isfinite(bailout) or bailout <= 1.0:
        return float("nan")
    lb = math.log(bailout)
    return n + 1.0 - math.log(math.log(r) / lb) / LN2


def stripe_average(
    zr_seq, zi_seq, freq: float, stripe_width: float
) -> float:
    """Stripe average over an orbit window, mapped to ``[0, 1]``.

    Consumes ``zr_seq``/``zi_seq`` (any iterable of equal length; the whole
    window is used).  For each sample::

        sin(freq * arg(z) + stripe_width * log|z|)

    and the result is ``0.5 + 0.5 * mean(...)``.  Empty input or all-zero
    samples return ``0.5``.
    """
    total = 0.0
    count = 0
    for zr, zi in zip(zr_seq, zi_seq):
        zr = float(zr)
        zi = float(zi)
        r = math.hypot(zr, zi)
        if r == 0.0 or not math.isfinite(r):
            count += 1
            continue
        total += math.sin(freq * math.atan2(zi, zr) + stripe_width * math.log(r))
        count += 1
    if count == 0:
        return 0.5
    return 0.5 + 0.5 * (total / count)


def orbit_trap(
    kernel_name: str, cfg: ColorConfig, trap_size: float
) -> Callable[[float, float], float]:
    """Return a callable ``f(zr, zi) -> distance`` for the configured trap.

    ``trap_shape`` selects the shape (scaled by ``trap_size``):

    * ``"point"``: Euclidean distance to the origin, ``hypot(zr, zi)``.
    * ``"circle"``: distance to the circle of radius ``trap_size``,
      ``abs(hypot(zr, zi) - trap_size)``.
    * ``"cross"``: distance to the cross (axes) of half-length ``trap_size``:
      distance to the nearer axis segment.
    * ``"diagonal"``: distance to the two diagonals ``y = ±x`` scaled by
      ``trap_size``: distance to the nearer diagonal line segment.

    ``kernel_name`` is accepted for API symmetry (future per-formula traps).
    """
    shape = cfg.trap_shape
    size = float(trap_size)
    if shape == "point":
        def trap_point(zr: float, zi: float) -> float:
            return math.hypot(zr, zi)
        return trap_point
    if shape == "circle":
        def trap_circle(zr: float, zi: float) -> float:
            return abs(math.hypot(zr, zi) - size)
        return trap_circle
    if shape == "cross":
        def trap_cross(zr: float, zi: float) -> float:
            # distance to union of the horizontal and vertical segments
            dx = max(abs(zr) - size, 0.0)
            dy = max(abs(zi) - size, 0.0)
            d_h = math.hypot(dx, zi)  # distance to horizontal segment [-size,size]
            d_v = math.hypot(zr, dy)  # distance to vertical segment
            return min(d_h, d_v)
        return trap_cross
    if shape == "diagonal":
        def trap_diagonal(zr: float, zi: float) -> float:
            # distance to the two diagonal segments y = x and y = -x, each of
            # half-extent size; rotate by 45 deg so they become the axes.
            inv = 1.0 / math.sqrt(2.0)
            u = (zr + zi) * inv
            v = (zr - zi) * inv
            extent = size * math.sqrt(2.0)
            du = max(abs(u) - extent, 0.0)
            dv = max(abs(v) - extent, 0.0)
            d_u = math.hypot(du, v)
            d_v = math.hypot(u, dv)
            return min(d_u, d_v)
        return trap_diagonal
    raise ValueError(f"unknown trap shape: {shape!r}")


def distance_estimate(
    dzr: float, dzi: float, zr: float, zi: float, pixel_scale: float
) -> float:
    """Exterior distance estimate in pixel units.

    ``de = |z| * log(|z|) / |dz| / pixel_scale`` where ``|dz| = hypot(dzr, dzi)``
    and ``pixel_scale`` is the complex-plane width of one pixel.  Returns
    ``inf`` when ``|z| <= 1`` or ``|dz| == 0``, and clamps the log argument via
    ``max(|z|, 1)`` to stay finite.
    """
    r = math.hypot(zr, zi)
    dz = math.hypot(dzr, dzi)
    if dz == 0.0 or not math.isfinite(r) or not math.isfinite(dz):
        return float("inf")
    if r <= 1.0:
        return float("inf")
    if pixel_scale <= 0.0 or not math.isfinite(pixel_scale):
        return float("inf")
    return r * math.log(r) / dz / pixel_scale


class Colorizer(Protocol):
    """Maps one :class:`PixelStats` sample to linear RGB in ``[0, 1]``."""

    def map(
        self, stats: PixelStats, cfg: ColorConfig, x: float, y: float
    ) -> tuple[float, float, float]:
        """Return linear RGB in ``[0, 1]`` for one sample. Pure + deterministic."""
        ...


def _unit_rgb(color: tuple[int, int, int]) -> tuple[float, float, float]:
    """Convert an 0-255 sRGB tuple to linear RGB in [0, 1]."""
    r, g, b = color
    return (
        srgb_to_linear(max(0.0, min(255.0, float(r))) / 255.0),
        srgb_to_linear(max(0.0, min(255.0, float(g))) / 255.0),
        srgb_to_linear(max(0.0, min(255.0, float(b))) / 255.0),
    )


def _clamp01(v: float) -> float:
    if v != v:  # NaN
        return 0.0
    if v < 0.0:
        return 0.0
    if v > 1.0:
        return 1.0
    return v


def _clamp_rgb(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    return (_clamp01(rgb[0]), _clamp01(rgb[1]), _clamp01(rgb[2]))


def _sample_linear(p: Palette, t: float) -> tuple[float, float, float]:
    """Sample a palette and ensure linear output in [0, 1]."""
    return _clamp_rgb(sample(p, t))


class _ColorizerImpl:
    """Concrete Colorizer dispatching on ``cfg.mode`` (scalar reference path)."""

    def __init__(self, cfg: ColorConfig) -> None:
        self._cfg = cfg
        self._mode = ColorMode(cfg.mode)
        self._palette = get_palette(cfg.palette)
        self._interior_solid = _unit_rgb(cfg.interior_color)
        self._background = _unit_rgb(cfg.background_color)

    def _palette_at(self, t: float) -> tuple[float, float, float]:
        return _sample_linear(self._palette, t)

    def map(
        self, stats: PixelStats, cfg: ColorConfig, x: float, y: float
    ) -> tuple[float, float, float]:
        # Interior: iterations == -1.
        if stats.iterations < 0:
            return self._map_interior(stats, cfg)
        mode = ColorMode(cfg.mode)
        if mode is ColorMode.SMOOTH_ITERATION:
            return self._map_smooth(stats, cfg)
        if mode is ColorMode.PLAIN_ITERATION:
            return self._map_plain(stats, cfg)
        if mode is ColorMode.STRIPE_AVERAGE:
            return self._map_stripe(stats, cfg)
        if mode is ColorMode.ORBIT_TRAP:
            return self._map_trap(stats, cfg)
        if mode is ColorMode.DISTANCE_ESTIMATION:
            return self._map_de(stats, cfg)
        if mode is ColorMode.INTERIOR:
            # Exterior pixels under INTERIOR mode use smooth shading; interior
            # pixels are already handled above (iterations < 0).
            return self._map_smooth(stats, cfg)
        return self._background

    # -- interiors ---------------------------------------------------------

    def _map_interior(
        self, stats: PixelStats, cfg: ColorConfig
    ) -> tuple[float, float, float]:
        if InteriorMode(cfg.interior_mode) is InteriorMode.AVERAGE_Z:
            avg = stats.interior_avg
            if avg == avg and math.isfinite(avg):  # not NaN
                t = avg * cfg.interior_density + cfg.interior_shift
                return self._palette_at(t - math.floor(t))
        return _unit_rgb(cfg.interior_color)

    # -- exterior modes ----------------------------------------------------

    def _map_smooth(
        self, stats: PixelStats, cfg: ColorConfig
    ) -> tuple[float, float, float]:
        smooth = stats.smooth
        if smooth != smooth or not math.isfinite(smooth):
            return self._background
        t = smooth * cfg.palette_density / SMOOTH_UNIT + cfg.palette_shift
        return self._palette_at(t - math.floor(t))

    def _map_plain(
        self, stats: PixelStats, cfg: ColorConfig
    ) -> tuple[float, float, float]:
        # Classic iteration bands: one palette cycle per PLAIN_UNIT iterations.
        t = (
            float(stats.iterations) * cfg.palette_density / PLAIN_UNIT
            + cfg.palette_shift
        )
        return self._palette_at(t - math.floor(t))

    def _map_stripe(
        self, stats: PixelStats, cfg: ColorConfig
    ) -> tuple[float, float, float]:
        stripe = stats.stripe
        smooth = stats.smooth
        if stripe != stripe:
            stripe = 0.5
        if smooth != smooth or not math.isfinite(smooth):
            smooth = float(stats.iterations)
        # Classic stripe-average: the stripe value (in [0,1], 0.5 = neutral)
        # shifts the palette index by ±STRIPE_AMPLITUDE iteration units,
        # producing fine filament bands that follow the orbit's argument.  The
        # weight ramps in with orbit length so the 1-sample window of a
        # 1-step escape does not leave a circular seam.
        w = min(1.0, max(0.0, float(stats.iterations) / STRIPE_RAMP))
        idx = smooth + (2.0 * _clamp01(stripe) - 1.0) * STRIPE_AMPLITUDE * w
        t = idx * cfg.palette_density / SMOOTH_UNIT + cfg.palette_shift
        return self._palette_at(t - math.floor(t))

    def _map_trap(
        self, stats: PixelStats, cfg: ColorConfig
    ) -> tuple[float, float, float]:
        trap = stats.trap
        if trap != trap or not math.isfinite(trap):
            return self._background
        # Concentric contour bands by orbit-trap distance.
        scale = max(cfg.trap_size, 1e-12)
        t = (trap / scale) * cfg.palette_density + cfg.palette_shift
        return self._palette_at(t - math.floor(t))

    def _map_de(
        self, stats: PixelStats, cfg: ColorConfig
    ) -> tuple[float, float, float]:
        de = stats.de
        if de != de or not math.isfinite(de):
            # No distance estimate available (e.g. Newton): fall back to
            # smooth iteration shading instead of a flat background.
            return self._map_smooth(stats, cfg)
        # Log-scaled distance-estimate bands (contours of distance to the set).
        octaves = cfg.de_octaves if cfg.de_octaves > 1e-9 else DE_OCTAVES
        t = (
            math.log2(1.0 + max(de, 0.0)) / octaves
        ) * cfg.palette_density + cfg.palette_shift
        return self._palette_at(t - math.floor(t))


def make_colorizer(cfg: ColorConfig) -> Colorizer:
    """Create a :class:`Colorizer` configured for ``cfg``."""
    return _ColorizerImpl(cfg)


# ---------------------------------------------------------------------------
# Vectorized (numba) colorization used by the render pipeline
# ---------------------------------------------------------------------------


STRIPE_RAMP_NB = float(STRIPE_RAMP)


@numba.njit(cache=True, inline="always")
def _srgb_to_linear_nb(c):
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


@numba.njit(cache=True, inline="always")
def _pal_hermite_nb(stops, tang, is_srgb, i, j, width, f):
    """Cubic Hermite (PCHIP) segment evaluation; twin of ``palettes._hermite``."""
    f2 = f * f
    f3 = f2 * f
    h00 = 2.0 * f3 - 3.0 * f2 + 1.0
    h10 = f3 - 2.0 * f2 + f
    h01 = -2.0 * f3 + 3.0 * f2
    h11 = f3 - f2
    r = h00 * stops[i, 0] + h10 * width * tang[i, 0] + h01 * stops[j, 0] + h11 * width * tang[j, 0]
    g = h00 * stops[i, 1] + h10 * width * tang[i, 1] + h01 * stops[j, 1] + h11 * width * tang[j, 1]
    b = h00 * stops[i, 2] + h10 * width * tang[i, 2] + h01 * stops[j, 2] + h11 * width * tang[j, 2]
    if r < 0.0:
        r = 0.0
    elif r > 1.0:
        r = 1.0
    if g < 0.0:
        g = 0.0
    elif g > 1.0:
        g = 1.0
    if b < 0.0:
        b = 0.0
    elif b > 1.0:
        b = 1.0
    if is_srgb:
        r = _srgb_to_linear_nb(r)
        g = _srgb_to_linear_nb(g)
        b = _srgb_to_linear_nb(b)
    return r, g, b


@numba.njit(cache=True)
def _pal_sample_nb(stops, tang, cyclic, is_srgb, t):
    """Vectorized twin of :func:`palettes.sample` (same PCHIP interpolation)."""
    n = stops.shape[0]
    if n == 1:
        r = stops[0, 0]
        g = stops[0, 1]
        b = stops[0, 2]
        if is_srgb:
            r = _srgb_to_linear_nb(r)
            g = _srgb_to_linear_nb(g)
            b = _srgb_to_linear_nb(b)
        return r, g, b
    if cyclic:
        tt = t - math.floor(t)
        last = stops[n - 1, 3]
        if last < 1.0 and tt >= last:
            i = n - 1
            j = 0
            width = 1.0 - last
            f = (tt - last) / width if width > 0.0 else 0.0
            if width <= 0.0:
                r = stops[i, 0]
                g = stops[i, 1]
                b = stops[i, 2]
                if is_srgb:
                    r = _srgb_to_linear_nb(r)
                    g = _srgb_to_linear_nb(g)
                    b = _srgb_to_linear_nb(b)
                return r, g, b
            return _pal_hermite_nb(stops, tang, is_srgb, i, j, width, f)
    else:
        tt = t
        if tt < 0.0:
            tt = 0.0
        elif tt > 1.0:
            tt = 1.0
    idx = -1
    for k in range(n):
        if stops[k, 3] <= tt:
            idx = k
        else:
            break
    i = idx
    if i < 0:
        i = 0
    elif i > n - 2:
        i = n - 2
    j = i + 1
    p0 = stops[i, 3]
    width = stops[j, 3] - p0
    if width <= 0.0:
        r = stops[i, 0]
        g = stops[i, 1]
        b = stops[i, 2]
        if is_srgb:
            r = _srgb_to_linear_nb(r)
            g = _srgb_to_linear_nb(g)
            b = _srgb_to_linear_nb(b)
        return r, g, b
    f = (tt - p0) / width
    if f < 0.0:
        f = 0.0
    elif f > 1.0:
        f = 1.0
    return _pal_hermite_nb(stops, tang, is_srgb, i, j, width, f)


@numba.njit(cache=True, inline="always")
def _clamp01_nb(v):
    if v != v:
        return 0.0
    if v < 0.0:
        return 0.0
    if v > 1.0:
        return 1.0
    return v


@numba.njit(cache=True, inline="always")
def _color_one_nb(
    i,
    mode,
    it,
    smooth,
    stripe,
    trap,
    de,
    iavg,
    stops,
    tang,
    cyclic,
    is_srgb,
    density,
    shift,
    trap_size,
    de_oct,
    int_density,
    int_shift,
    avg_interior,
    interior_r,
    interior_g,
    interior_b,
    bg_r,
    bg_g,
    bg_b,
):
    """Map one sample to clamped linear RGB (shared by scalar/AA colorizers)."""
    r = bg_r
    g = bg_g
    b = bg_b
    if it[i] < 0:
        # Interior pixel: average-z palette value or solid interior color.
        done = False
        if avg_interior:
            avg = iavg[i]
            if avg == avg and math.isfinite(avg):
                t = avg * int_density + int_shift
                r, g, b = _pal_sample_nb(stops, tang, cyclic, is_srgb, t - math.floor(t))
                done = True
        if not done:
            r = interior_r
            g = interior_g
            b = interior_b
    elif mode == 0 or mode == 5:  # SMOOTH_ITERATION (INTERIOR falls back)
        sm = smooth[i]
        if sm == sm and math.isfinite(sm):
            t = sm * density * (1.0 / SMOOTH_UNIT) + shift
            r, g, b = _pal_sample_nb(stops, tang, cyclic, is_srgb, t - math.floor(t))
    elif mode == 1:  # PLAIN_ITERATION: classic iteration bands
        t = float(it[i]) * density * (1.0 / PLAIN_UNIT) + shift
        r, g, b = _pal_sample_nb(stops, tang, cyclic, is_srgb, t - math.floor(t))
    elif mode == 2:  # STRIPE_AVERAGE
        s = stripe[i]
        if s != s:
            s = 0.5
        sm = smooth[i]
        if sm != sm or not math.isfinite(sm):
            sm = float(it[i])
        w = it[i] / STRIPE_RAMP_NB if it[i] < STRIPE_RAMP_NB else 1.0
        if w < 0.0:
            w = 0.0
        idx = sm + (2.0 * _clamp01_nb(s) - 1.0) * STRIPE_AMPLITUDE * w
        t = idx * density * (1.0 / SMOOTH_UNIT) + shift
        r, g, b = _pal_sample_nb(stops, tang, cyclic, is_srgb, t - math.floor(t))
    elif mode == 3:  # ORBIT_TRAP
        tr = trap[i]
        if tr == tr and math.isfinite(tr):
            t = (tr / (trap_size if trap_size > 1e-12 else 1e-12)) * density + shift
            r, g, b = _pal_sample_nb(stops, tang, cyclic, is_srgb, t - math.floor(t))
    elif mode == 4:  # DISTANCE_ESTIMATION
        d = de[i]
        if d == d and math.isfinite(d):
            dd = d if d > 0.0 else 0.0
            inv_de = 1.0 / (de_oct if de_oct > 1e-9 else DE_OCTAVES)
            t = (math.log2(1.0 + dd) * inv_de) * density + shift
            r, g, b = _pal_sample_nb(stops, tang, cyclic, is_srgb, t - math.floor(t))
        else:
            # No DE (e.g. Newton): fall back to smooth shading.
            sm = smooth[i]
            if sm == sm and math.isfinite(sm):
                t = sm * density * (1.0 / SMOOTH_UNIT) + shift
                r, g, b = _pal_sample_nb(stops, tang, cyclic, is_srgb, t - math.floor(t))
    return _clamp01_nb(r), _clamp01_nb(g), _clamp01_nb(b)


@numba.njit(cache=True, parallel=True)
def _colorize_core(
    mode,
    it,
    smooth,
    stripe,
    trap,
    de,
    iavg,
    stops,
    tang,
    cyclic,
    is_srgb,
    density,
    shift,
    trap_size,
    de_oct,
    int_density,
    int_shift,
    avg_interior,
    interior_r,
    interior_g,
    interior_b,
    bg_r,
    bg_g,
    bg_b,
    out,
):
    n = it.size
    for i in numba.prange(n):
        r, g, b = _color_one_nb(
            i, mode, it, smooth, stripe, trap, de, iavg, stops, tang, cyclic,
            is_srgb, density, shift, trap_size, de_oct, int_density, int_shift,
            avg_interior, interior_r, interior_g, interior_b, bg_r, bg_g, bg_b,
        )
        out[i, 0] = r
        out[i, 1] = g
        out[i, 2] = b


@numba.njit(cache=True, parallel=True)
def _colorize_aa_core(
    mode,
    aa,
    tw,
    th,
    it,
    smooth,
    stripe,
    trap,
    de,
    iavg,
    stops,
    tang,
    cyclic,
    is_srgb,
    density,
    shift,
    trap_size,
    de_oct,
    int_density,
    int_shift,
    avg_interior,
    interior_r,
    interior_g,
    interior_b,
    bg_r,
    bg_g,
    bg_b,
    out,
):
    """Fused colorize + aa x aa box downsample: writes (th, tw, 3) float32.

    Sample index for output pixel (py, px) and subsample (sy, sx) is
    ``(py*aa + sy) * (tw*aa) + (px*aa + sx)`` (row-major over the aa-expanded
    sample grid, matching ``_SampleGrid.tile_coords``).  Accumulates in
    float64, identical to colorizing every sample and taking the block mean.
    """
    inv_n = 1.0 / (aa * aa)
    wt = tw * aa
    for py in numba.prange(th):
        for px in range(tw):
            ar = 0.0
            ag = 0.0
            ab = 0.0
            for sy in range(aa):
                base = (py * aa + sy) * wt + px * aa
                for sx in range(aa):
                    i = base + sx
                    r, g, b = _color_one_nb(
                        i, mode, it, smooth, stripe, trap, de, iavg, stops, tang,
                        cyclic, is_srgb, density, shift, trap_size, de_oct,
                        int_density, int_shift, avg_interior, interior_r,
                        interior_g, interior_b, bg_r, bg_g, bg_b,
                    )
                    ar += r
                    ag += g
                    ab += b
            out[py, px, 0] = ar * inv_n
            out[py, px, 1] = ag * inv_n
            out[py, px, 2] = ab * inv_n


def _colorize_args(stats: dict[str, np.ndarray], cfg: ColorConfig):
    """Prepare contiguous stat arrays and palette arguments for the cores."""
    it = np.ascontiguousarray(stats["iterations"], dtype=np.int32)
    n = it.size
    nan = np.full(n, np.nan, dtype=np.float64)

    def arr(key: str) -> np.ndarray:
        a = stats.get(key)
        if a is None:
            return nan
        return np.ascontiguousarray(a, dtype=np.float64)

    pal = get_palette(cfg.palette)
    stops = np.ascontiguousarray(pal.stops, dtype=np.float64)
    tang = np.ascontiguousarray(pal._tangents, dtype=np.float64)
    ir, ig, ib = _unit_rgb(cfg.interior_color)
    br, bg, bb = _unit_rgb(cfg.background_color)
    return (
        _MODE_CODES[ColorMode(cfg.mode)],
        it,
        arr("smooth"),
        arr("stripe"),
        arr("trap"),
        arr("de"),
        arr("interior_avg"),
        stops,
        tang,
        bool(pal.cyclic),
        bool(pal.space == "srgb"),
        float(cfg.palette_density),
        float(cfg.palette_shift),
        float(cfg.trap_size),
        float(cfg.de_octaves),
        float(cfg.interior_density),
        float(cfg.interior_shift),
        bool(InteriorMode(cfg.interior_mode) is InteriorMode.AVERAGE_Z),
        ir,
        ig,
        ib,
        br,
        bg,
        bb,
    )


def colorize_arrays(
    stats: dict[str, np.ndarray], cfg: ColorConfig
) -> np.ndarray:
    """Vectorized colorization: returns ``(n, 3)`` float64 linear RGB in [0,1].

    ``stats`` uses the kernel stats-dict convention (``iterations`` int32 plus
    optional float64 keys).  Missing optional keys are treated as NaN.  The
    result is numerically equivalent to :meth:`Colorizer.map` applied to every
    sample.
    """
    args = _colorize_args(stats, cfg)
    out = np.empty((args[1].size, 3), dtype=np.float64)
    _colorize_core(*args, out)
    return out


def colorize_tile(
    stats: dict[str, np.ndarray], cfg: ColorConfig, tw: int, th: int, aa: int
) -> np.ndarray:
    """Colorize a tile and box-downsample ``aa x aa`` subsamples in one pass.

    Returns ``(th, tw, 3)`` float32 linear RGB.  Numerically identical to
    ``colorize_arrays(...).reshape(th, aa, tw, aa, 3).mean(axis=(1, 3))`` but
    avoids materializing the full ``(th*aa*tw*aa, 3)`` float64 image.
    """
    args = _colorize_args(stats, cfg)
    out = np.empty((th, tw, 3), dtype=np.float32)
    _colorize_aa_core(
        args[0], int(aa), int(tw), int(th), *args[1:], out
    )
    return out
