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

import functools
import math
from dataclasses import dataclass, fields
from typing import Callable, Protocol

import numba
import numpy as np

from . import gpu
from .config import ColorConfig, ColorMode, InteriorMode, IterationScale
from .palettes import Palette, get_palette, linear_to_srgb, srgb_to_linear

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
    nx: float = math.nan  # unit direction away from the set (relief lighting)
    ny: float = math.nan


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
    if cfg.palette_filter > 0.0 or cfg.relief > 0.0 or cfg.edge_strength > 0.0:
        keys.add("de")
    if cfg.relief > 0.0:
        keys |= {"nx", "ny"}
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


class _ColorizerImpl:
    """One-sample front end to the compiled colorizer."""

    def map(
        self, stats: PixelStats, cfg: ColorConfig, x: float, y: float
    ) -> tuple[float, float, float]:
        arrays = {
            f.name: np.array([getattr(stats, f.name)], dtype=np.float64)
            for f in fields(PixelStats)
        }
        r, g, b = colorize_arrays(arrays, cfg)[0]
        return float(r), float(g), float(b)


def make_colorizer(cfg: ColorConfig) -> Colorizer:
    """Create a :class:`Colorizer` configured for ``cfg``."""
    return _ColorizerImpl()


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


# ---------------------------------------------------------------------------
# Iteration scale, palette prefilter, relief
# ---------------------------------------------------------------------------

_SCALE_CODES = {
    IterationScale.LINEAR: 0,
    IterationScale.LOG: 1,
    IterationScale.EQUALIZE: 2,
}
_SAT_SIZE = 4096
_LUT_SIZE = 2048


@numba.njit(cache=True)
def _build_sat(stops, tang, cyclic, is_srgb, sat):
    """Running integral of the linear-light palette over [0, 1]."""
    n = sat.shape[0] - 1
    sat[0] = 0.0
    for k in range(n):
        r, g, b = _pal_sample_nb(stops, tang, cyclic, is_srgb, (k + 0.5) / n)
        sat[k + 1, 0] = sat[k, 0] + r / n
        sat[k + 1, 1] = sat[k, 1] + g / n
        sat[k + 1, 2] = sat[k, 2] + b / n


@numba.njit(cache=True)
def _sat_at(sat, x, ch):
    """Integral of the periodic palette from 0 to ``x``."""
    n = sat.shape[0] - 1
    turns = math.floor(x)
    f = (x - turns) * n
    k = min(int(f), n - 1)
    f -= k
    return turns * sat[n, ch] + sat[k, ch] + (sat[k + 1, ch] - sat[k, ch]) * f


@numba.njit(cache=True)
def _pal_filtered_nb(stops, tang, cyclic, is_srgb, sat, t, width):
    """Mean palette color over ``[t - width/2, t + width/2]``."""
    if not width > 1.0 / 1024.0:
        return _pal_sample_nb(stops, tang, cyclic, is_srgb, t - math.floor(t))
    n = sat.shape[0] - 1
    if width > 64.0:
        return sat[n, 0], sat[n, 1], sat[n, 2]
    t -= math.floor(t)
    lo = t - 0.5 * width
    hi = t + 0.5 * width
    return (
        (_sat_at(sat, hi, 0) - _sat_at(sat, lo, 0)) / width,
        (_sat_at(sat, hi, 1) - _sat_at(sat, lo, 1)) / width,
        (_sat_at(sat, hi, 2) - _sat_at(sat, lo, 2)) / width,
    )


@numba.njit(cache=True)
def _iteration_index_nb(mu, scale, lut):
    """Palette cycles (at density 1) for a smooth count, and the derivative."""
    if scale == 0:
        return mu * (1.0 / SMOOTH_UNIT), 1.0 / SMOOTH_UNIT
    if scale == 1:
        v = max(mu, 0.0) + 1.0
        return math.log2(v), 1.0 / (v * LN2)
    # lut = [mu_min, span of log2(1 + mu - mu_min), samples...]
    n = lut.size - 2
    v = max(mu - lut[0], 0.0) + 1.0
    f = math.log2(v) / lut[1] * (n - 1)
    k = min(int(f), n - 2)
    slope = lut[k + 3] - lut[k + 2]
    return lut[k + 2] + slope * (f - k), slope * (n - 1) / (lut[1] * v * LN2)


def equalizing_lut(smooth: np.ndarray) -> np.ndarray:
    """Transfer that spreads the palette over the counts present in ``smooth``.

    Half histogram equalization, half logarithm: pure equalization hands most
    of the palette to whichever flat area happens to be largest.
    """
    mu = np.sort(smooth[np.isfinite(smooth)])
    if mu.size < 16 or mu[-1] - mu[0] < 1e-9:
        lo = float(mu[0]) if mu.size else 0.0
        return np.concatenate([[lo, 1.0], np.linspace(0.0, 1.0, _LUT_SIZE)])
    # Trim the tails so a few extreme pixels do not stretch the scale.
    lo, hi = np.quantile(mu, [0.0005, 0.995])
    if hi - lo < 1e-9:  # one count fills the image; keep the outliers visible
        lo, hi = mu[0], mu[-1]
    x = np.log2(1.0 + np.maximum(mu - lo, 0.0))
    span = float(np.log2(1.0 + hi - lo))
    grid = np.linspace(0.0, span, _LUT_SIZE)
    cdf = np.searchsorted(x, grid, side="right") / x.size
    # Smooth over a tenth of the range: only the broad distribution matters,
    # and kinks in the transfer would show up as edges in the image.
    radius = _LUT_SIZE // 20
    kernel = np.hanning(2 * radius + 1)
    pad = np.pad(cdf, radius, mode="reflect", reflect_type="odd")
    cdf = np.convolve(pad, kernel / kernel.sum(), mode="valid")
    out = 0.5 * cdf + 0.5 * grid / span
    return np.concatenate([[lo, span], (out - out[0]) / (out[-1] - out[0])])


@numba.njit(cache=True)
def _shade_nb(r, g, b, d, ux, uy, fx):
    """Relief lighting and boundary ink for one exterior sample.

    ``d`` is the distance to the set in pixels and ``(ux, uy)`` the direction
    away from it.  Ink goes on first so it catches the light like the rest of
    the surface.  Slopes narrower than a sample carry no usable direction, so
    they fade to flat instead of sparkling.
    """
    if fx[13] > 0.0:
        e = fx[13] * math.exp(-d / fx[14])
        r += (fx[15] - r) * e
        g += (fx[16] - g) * e
        b += (fx[17] - b) * e
    relief = fx[2]
    if relief > 0.0 and ux == ux:
        c = d * fx[0]
        slope = relief * (c * c / (c * c + 1.0) if c < 1e6 else 1.0)
        if fx[3] > 0.0:
            slope *= fx[3] / (fx[3] + d)
        nz = 1.0 / math.sqrt(1.0 + slope * slope)
        nl = (ux * fx[4] + uy * fx[5]) * slope * nz + fx[6] * nz
        k = fx[7] + (1.0 - fx[7]) * max(nl, 0.0) / fx[6]
        r *= k
        g *= k
        b *= k
        if fx[8] > 0.0:
            nh = (ux * fx[10] + uy * fx[11]) * slope * nz + fx[12] * nz
            s = fx[8] * max(0.0, max(nh, 0.0) ** fx[9] - fx[12] ** fx[9])
            r += s
            g += s
            b += s
    return r, g, b


def _fx_params(cfg: ColorConfig, power: int, aa: int, px_unit: float) -> np.ndarray:
    """Pack filter/relief/ink settings; ``px_unit`` is pixels per 1080p pixel."""
    az, el = math.radians(cfg.light_azimuth), math.radians(cfg.light_elevation)
    light = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    half = light + [0.0, 0.0, 1.0]
    half /= np.linalg.norm(half)
    return np.array([
        float(aa),
        # The smooth count changes by 1 / (ln p * de) per pixel.
        cfg.palette_filter / (aa * math.log(max(power, 2))),
        cfg.relief, cfg.relief_width * px_unit, *light, cfg.ambient, cfg.specular,
        cfg.shininess, *half, cfg.edge_strength, max(cfg.edge_width * px_unit, 1e-6),
        *_unit_rgb(cfg.edge_color),
        px_unit,
    ])


@numba.njit(cache=True, inline="always")
def _stat_nb(a, i):
    """``a[i]``, or NaN if the statistic is absent (zero-length)."""
    return a[i] if a.size else math.nan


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
    nx,
    ny,
    stops,
    tang,
    cyclic,
    is_srgb,
    sat,
    lut,
    scale,
    fx,
    cp,
):
    """Map one sample to clamped linear RGB (shared by scalar/AA colorizers).

    ``cp`` holds the scalar color settings in the order :func:`_colorize_args`
    packs them; ``fx`` comes from :func:`_fx_params`.
    """
    density = cp[0]
    shift = cp[1]
    trap_size = cp[2]
    de_oct = cp[3]
    r = cp[10]
    g = cp[11]
    b = cp[12]
    if it[i] < 0:
        # Interior pixel: average-z palette value or solid interior color.
        done = False
        if cp[6] > 0.0:
            avg = _stat_nb(iavg, i)
            if avg == avg and math.isfinite(avg):
                t = avg * cp[4] + cp[5]
                r, g, b = _pal_sample_nb(stops, tang, cyclic, is_srgb, t - math.floor(t))
                done = True
        if not done:
            r = cp[7]
            g = cp[8]
            b = cp[9]
    else:
        d = _stat_nb(de, i)
        has_d = d == d and math.isfinite(d)
        # Smooth counts per sample width (0 when the filter is off).
        spread = fx[1] / d if has_d and d > 0.0 else 0.0
        sm = _stat_nb(smooth, i)
        if mode == 4 and has_d:  # DISTANCE_ESTIMATION
            inv_de = 1.0 / (de_oct if de_oct > 1e-9 else DE_OCTAVES)
            t = (math.log2(1.0 + max(d, 0.0) / fx[18]) * inv_de) * density + shift
            r, g, b = _pal_sample_nb(stops, tang, cyclic, is_srgb, t - math.floor(t))
        elif mode == 1:  # PLAIN_ITERATION: classic iteration bands
            t = float(it[i]) * density * (1.0 / PLAIN_UNIT) + shift
            r, g, b = _pal_sample_nb(stops, tang, cyclic, is_srgb, t - math.floor(t))
        elif mode == 3:  # ORBIT_TRAP
            tr = _stat_nb(trap, i)
            if tr == tr and math.isfinite(tr):
                t = (tr / (trap_size if trap_size > 1e-12 else 1e-12)) * density + shift
                r, g, b = _pal_sample_nb(stops, tang, cyclic, is_srgb, t - math.floor(t))
        else:  # SMOOTH_ITERATION, STRIPE_AVERAGE; INTERIOR falls back
            finite = sm == sm and math.isfinite(sm)
            if mode == 2:
                # The stripe shifts the index by up to STRIPE_AMPLITUDE counts,
                # ramped in with orbit length.
                if not finite:
                    sm = float(it[i])
                    finite = True
                s = _stat_nb(stripe, i)
                if s != s:
                    s = 0.5
                w = min(1.0, max(0.0, it[i] / STRIPE_RAMP_NB))
                idx = (2.0 * _clamp01_nb(s) - 1.0) * STRIPE_AMPLITUDE * w
            else:
                idx = 0.0
            if finite:
                t, rate = _iteration_index_nb(sm, scale, lut)
                t = (t + idx * (1.0 / SMOOTH_UNIT)) * density + shift
                r, g, b = _pal_filtered_nb(
                    stops, tang, cyclic, is_srgb, sat, t, rate * density * spread
                )
        if has_d and (fx[2] > 0.0 or fx[13] > 0.0):
            r, g, b = _shade_nb(r, g, b, d, _stat_nb(nx, i), _stat_nb(ny, i), fx)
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
    nx,
    ny,
    stops,
    tang,
    cyclic,
    is_srgb,
    sat,
    lut,
    scale,
    fx,
    cp,
    out,
):
    n = it.size
    for i in numba.prange(n):
        r, g, b = _color_one_nb(
            i, mode, it, smooth, stripe, trap, de, iavg, nx, ny, stops, tang, cyclic,
            is_srgb, sat, lut, scale, fx, cp,
        )
        out[i, 0] = r
        out[i, 1] = g
        out[i, 2] = b


@numba.njit(cache=True)
def _color_pixel(
    i, tw, aa, origin, stride,
    mode, it, smooth, stripe, trap, de, iavg, nx, ny,
    stops, tang, cyclic, is_srgb, sat, lut, scale, fx, cp, out,
):
    """Mean color of the ``aa x aa`` samples of output pixel ``i``.

    Sample index for output pixel (py, px) and subsample (sy, sx) is
    ``origin + (py*aa + sy) * stride + (px*aa + sx)`` (row-major over the
    aa-expanded sample grid, matching ``_SampleGrid.tile_coords``).  No
    allocation in here: the GPU backend compiles it as is.
    """
    py = i // tw
    px = i % tw
    ar = 0.0
    ag = 0.0
    ab = 0.0
    for sy in range(aa):
        base = origin + (py * aa + sy) * stride + px * aa
        for sx in range(aa):
            r, g, b = _color_one_nb(
                base + sx, mode, it, smooth, stripe, trap, de, iavg, nx, ny, stops, tang,
                cyclic, is_srgb, sat, lut, scale, fx, cp,
            )
            ar += r
            ag += g
            ab += b
    inv_n = 1.0 / (aa * aa)
    out[py, px, 0] = ar * inv_n
    out[py, px, 1] = ag * inv_n
    out[py, px, 2] = ab * inv_n


@numba.njit(cache=True, parallel=True)
def _colorize_aa_core(
    tw, aa, origin, stride,
    mode, it, smooth, stripe, trap, de, iavg, nx, ny,
    stops, tang, cyclic, is_srgb, sat, lut, scale, fx, cp, out,
):
    """Fused colorize + aa x aa box downsample: writes (th, tw, 3) float32.

    Accumulates in float64, identical to colorizing every sample and taking the
    block mean.
    """
    for i in numba.prange(out.shape[0] * tw):
        _color_pixel(
            i, tw, aa, origin, stride,
            mode, it, smooth, stripe, trap, de, iavg, nx, ny,
            stops, tang, cyclic, is_srgb, sat, lut, scale, fx, cp, out,
        )


@functools.lru_cache(maxsize=16)
def _palette_sat(spec: str | Palette) -> np.ndarray:
    pal = get_palette(spec)
    sat = np.empty((_SAT_SIZE + 1, 3))
    _build_sat(
        np.ascontiguousarray(pal.stops), np.ascontiguousarray(pal._tangents),
        bool(pal.cyclic), bool(pal.space == "srgb"), sat,
    )
    return sat


_NO_LUT = np.zeros(4)
_NO_LUT[1] = 1.0


def _colorize_args(
    stats: dict[str, np.ndarray], cfg: ColorConfig, aa: int, power: int, px_unit: float,
    lut: np.ndarray | None,
):
    """Prepare contiguous stat arrays and palette arguments for the cores."""
    scale = IterationScale(cfg.iteration_scale)
    if scale is IterationScale.EQUALIZE and lut is None:
        lut = equalizing_lut(stats["smooth"])
    it = np.ascontiguousarray(stats["iterations"], dtype=np.int32).reshape(-1)

    def arr(key: str) -> np.ndarray:
        a = stats.get(key)
        if a is None:
            return np.empty(0)
        return np.ascontiguousarray(a, dtype=np.float64).reshape(-1)

    pal = get_palette(cfg.palette)
    stops = np.ascontiguousarray(pal.stops, dtype=np.float64)
    tang = np.ascontiguousarray(pal._tangents, dtype=np.float64)
    sat = _palette_sat(cfg.palette)
    return (
        _MODE_CODES[ColorMode(cfg.mode)],
        it,
        arr("smooth"),
        arr("stripe"),
        arr("trap"),
        arr("de"),
        arr("interior_avg"),
        arr("nx"),
        arr("ny"),
        stops,
        tang,
        bool(pal.cyclic),
        bool(pal.space == "srgb"),
        sat,
        _NO_LUT if lut is None else lut,
        _SCALE_CODES[scale],
        _fx_params(cfg, power, aa, px_unit),
        np.array([
            cfg.palette_density, cfg.palette_shift, cfg.trap_size, cfg.de_octaves,
            cfg.interior_density, cfg.interior_shift,
            float(InteriorMode(cfg.interior_mode) is InteriorMode.AVERAGE_Z),
            *_unit_rgb(cfg.interior_color), *_unit_rgb(cfg.background_color),
        ]),
    )


def colorize_arrays(
    stats: dict[str, np.ndarray], cfg: ColorConfig, power: int = 2, px_unit: float = 1.0
) -> np.ndarray:
    """Vectorized colorization: returns ``(n, 3)`` float64 linear RGB in [0,1].

    ``stats`` uses the kernel stats-dict convention (``iterations`` int32 plus
    optional float64 keys).  Missing optional keys are treated as NaN.  The
    result is numerically equivalent to :meth:`Colorizer.map` applied to every
    sample.
    """
    args = _colorize_args(stats, cfg, 1, power, px_unit, None)
    out = np.empty((args[1].size, 3), dtype=np.float64)
    _colorize_core(*args, out)
    return out


def colorize_tile(
    stats: dict[str, np.ndarray], cfg: ColorConfig, tw: int, th: int, aa: int,
    power: int = 2, px_unit: float = 1.0, lut: np.ndarray | None = None,
    window: tuple[int, int] | None = None,
) -> np.ndarray:
    """Colorize a tile and box-downsample ``aa x aa`` subsamples in one pass.

    Returns ``(th, tw, 3)`` float32 linear RGB.  Numerically identical to
    ``colorize_arrays(...).reshape(th, aa, tw, aa, 3).mean(axis=(1, 3))`` but
    avoids materializing the full ``(th*aa*tw*aa, 3)`` float64 image.

    ``power`` is the formula's degree, ``px_unit`` the size of a 1080p pixel in
    pixels of this image, and ``lut`` the image-wide transfer for the
    ``equalize`` iteration scale (see :func:`equalizing_lut`).

    With ``window = (x, y)`` the tile is the part of a larger sample grid that
    starts at column ``x`` and row ``y``; ``stats`` then holds that whole grid as
    2-D arrays.
    """
    args = _colorize_args(stats, cfg, aa, power, px_unit, lut)
    out = np.empty((th, tw, 3), dtype=np.float32)
    origin, stride = 0, int(tw) * int(aa)
    if window is not None:
        stride = stats["iterations"].shape[1]
        origin = window[1] * stride + window[0]
    gpu.colorize(_colorize_aa_core, _color_pixel, int(tw), int(aa), origin, stride, *args, out)
    return out
