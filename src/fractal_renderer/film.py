"""Deep-zoom films from keyframes.

:mod:`.animate` renders every frame from scratch.  A zoom towards a fixed point
shows the same pixels again and again at slightly different sizes, so a film
iterates one oversampled keyframe per doubling of the zoom and builds every
frame from the two nearest ones.

Keyframes keep the raw iteration data, not colors.  Each frame colors that data
with its own settings, which makes everything continuous across keyframes: the
palette adapts to the depth, ink lines keep their on-screen width, and the light
can move.  Both keyframes of a frame get the same color for the same point, so
the crossfade between them only ever blends sharpness.

The camera is described on screen: its offset from the target, in frame heights.
Holding that offset still while zooming keeps the target at one spot of the
picture, so an offset that eases to zero never whips, however deep the film is.
"""

from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Callable

import mpmath
import numba
import numpy as np

from .animate import AnimationError, open_encoder
from .coloring import _fx_params, _shade_nb, colorize_tile, equalizing_lut, needed_stats
from .config import ColorConfig, Formula, IterationScale, RenderRequest
from .looks import blend_colors
from .perturbation import perturbation_grid, perturbation_orbit
from .precision import coordinate_precision, needed_precision, to_mpf
from .render import (
    DEEP_ZOOM_THRESHOLD, MAX_ZOOM, _iterate_region, _SampleGrid, effective_iterations,
    smooth_degree,
)

__all__ = ["FilmSpec", "glide", "render_film", "render_film_frame"]

# Linear oversampling of a keyframe relative to the frame.  A keyframe is shown
# magnified by 1x to 2x, so 2 leaves at least one sample per pixel.
_OVERSAMPLE = 2
# Long GOPs: an intra frame every second shows as a pulse on the still ending.
_GOP_SECONDS = 5
# Gaussian reconstruction filter: sigma and cutoff in output pixels.
_SIGMA = 0.42
_SUPPORT = 1.3
# Farthest start from the target, in frame heights: keyframes grow with it.
_MAX_AWAY = 3.0
# A drifting camera arrives within this many doublings of the zoom: slowly next
# to the zoom itself, yet before the starting point has left much behind.
_ARRIVAL = 10.0
# Pan speed always allowed, in frame heights per second.  Beyond it a path may
# still move as fast as the zoom itself moves the corners of the picture.
_MAX_PAN = 2.0
# Double-double Newton moves a sample by up to 1e-32 of |center|; this keeps
# that under 0.01 pixels.
_NEWTON_MAX_ZOOM_ROWS = 1e30

# HDR: 1.0 (a flat, fully lit, white surface) is BT.2408 reference white.
_WHITE_NITS = 203.0
_PEAK_NITS = 1000.0
_KNEE_NITS = 700.0  # highlights bend towards the peak from here
# Brightness of the slope facing the light, relative to the flat surface.
_HIGHLIGHT = 3.5
_BT709_TO_BT2020 = np.array([
    [0.627403896, 0.329283038, 0.043313066],
    [0.069097289, 0.919540395, 0.011362316],
    [0.016391439, 0.088013308, 0.895595253],
])


@dataclass(frozen=True)
class FilmSpec:
    duration: float = 30.0  # seconds, including the hold
    fps: int = 60
    zoom_from: str | float = 1.0
    zoom_to: str | float | None = None  # None => the request's zoom
    ramp_in: float = 2.0  # seconds to reach full speed
    ramp_out: float = 5.0  # seconds to come to rest
    hold: float = 2.0  # seconds at rest on the final view
    light_turn: float = 0.0  # degrees the light travels over the film
    # Center of the first frame; None => the request's center throughout.
    center_from: tuple[str, str] | None = None
    sway: float = 0.0  # drift around the path, in frame heights; dies out at the end
    # Color settings to pass through on the way down, evenly spaced in depth.
    # Empty => the request's own colors throughout.
    colors: tuple[ColorConfig, ...] = ()
    hdr: str = "none"  # none, hlg or pq (10-bit BT.2020)
    crf: int = 16
    preset: str = "medium"
    codec: str | None = None  # None => libx264, or libx265 for HDR
    pixel_format: str | None = None  # None => yuv420p, or yuv420p10le for HDR

    @property
    def frame_count(self) -> int:
        return max(1, round(self.duration * self.fps))


def glide(t: float, total: float, ramp_in: float, ramp_out: float) -> float:
    """Distance covered at time ``t``: smooth start, constant speed, smooth stop.

    Speed follows a raised cosine during the ramps, so acceleration has no
    jumps.  Returns 0 at ``t = 0`` and 1 at ``t = total``.
    """
    ramps = ramp_in + ramp_out
    if ramps > total:
        ramp_in *= total / ramps
        ramp_out *= total / ramps

    def ramp(x: float, length: float) -> float:
        """Integral of the raised-cosine speed-up over ``x`` seconds."""
        if length <= 0.0:
            return 0.0
        return 0.5 * (x - length / math.pi * math.sin(math.pi * x / length))

    t = min(max(t, 0.0), total)
    cruise = total - 0.5 * (ramp_in + ramp_out)
    if t < ramp_in:
        s = ramp(t, ramp_in)
    elif t <= total - ramp_out:
        s = 0.5 * ramp_in + (t - ramp_in)
    else:
        s = cruise - ramp(total - t, ramp_out)
    return s / cruise


def _mix_luts(luts: list[np.ndarray], weights: list[float]) -> np.ndarray:
    """Weighted mean of equalizing transfers, as a transfer."""
    n = luts[0].size - 2
    lo = min(lut[0] for lut in luts)
    top = max(lut[0] + 2.0 ** lut[1] for lut in luts)
    span = math.log2(top - lo)
    mu = lo + np.exp2(np.linspace(0.0, span, n)) - 1.0
    acc = np.zeros(n)
    for lut, w in zip(luts, weights):
        x = np.log2(1.0 + np.maximum(mu - lut[0], 0.0)) / lut[1] * (n - 1)
        k = np.minimum(x.astype(np.int64), n - 2)
        v = lut[2:]
        acc += w * (v[k] + (v[k + 1] - v[k]) * (x - k))  # extrapolates like the kernel
    return np.concatenate([[lo, span], acc / sum(weights)])


def _filter_weights(n_out: int, n_in: int, origin: float, ratio: float):
    """Per output pixel: first input sample and normalized Gaussian weights."""
    centers = origin + (np.arange(n_out) + 0.5) * ratio - 0.5
    sigma = _SIGMA * ratio
    reach = _SUPPORT * ratio
    count = int(math.floor(2.0 * reach)) + 1
    first = np.ceil(centers - reach).astype(np.int64)
    x = first[:, None] + np.arange(count)[None, :]
    w = np.exp(-0.5 * ((x - centers[:, None]) / sigma) ** 2)
    w[(x < 0) | (x >= n_in)] = 0.0
    total = w.sum(axis=1, keepdims=True)
    return first, np.divide(w, total, out=np.zeros_like(w), where=total > 0.0)


@numba.njit(parallel=True, cache=True)
def _resample(src, fx, wx, fy, wy, x0, x1, y0, y1, out):
    """Separable resample of ``src`` into ``out[y0:y1, x0:x1]``."""
    for y in numba.prange(y0, y1):
        acc = np.zeros((src.shape[1], 3), dtype=np.float32)
        lo = max(fx[x0], 0)
        hi = min(fx[x1 - 1] + wx.shape[1], src.shape[1])
        for j in range(wy.shape[1]):
            w = wy[y, j]
            if w == 0.0:
                continue
            row = src[fy[y] + j]
            for i in range(lo, hi):
                acc[i, 0] += w * row[i, 0]
                acc[i, 1] += w * row[i, 1]
                acc[i, 2] += w * row[i, 2]
        for x in range(x0, x1):
            r = 0.0
            g = 0.0
            b = 0.0
            for j in range(wx.shape[1]):
                w = wx[x, j]
                if w == 0.0:
                    continue
                i = fx[x] + j
                r += w * acc[i, 0]
                g += w * acc[i, 1]
                b += w * acc[i, 2]
            out[y, x, 0] = r
            out[y, x, 1] = g
            out[y, x, 2] = b


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _ease(x: float) -> float:
    """0 to 1 with speed and acceleration zero at both ends."""
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (10.0 + x * (6.0 * x - 15.0))


class _Camera:
    """Where a film looks: zoom, and offset from the target on screen.

    ``path`` has one row ``(octave, x, y, away)`` per frame.  ``x``/``y`` point
    right and up in frame heights; ``away`` is the share of the way from the
    starting center that is still to go.
    """

    def __init__(
        self, req: RenderRequest, spec: FilmSpec, start: mpmath.mpf, octaves: float,
        also: float | None = None,
    ) -> None:
        self.spec = spec
        self.octaves = octaves
        self.away = (0.0, 0.0)
        if spec.center_from is not None:
            view = req.view
            first = replace(view, center_re=spec.center_from[0], center_im=spec.center_from[1])
            digits = max(map(coordinate_precision, (view, first))) + needed_precision(start)
            with mpmath.workdps(digits):
                self.away = (
                    float((to_mpf(first.center_re) - to_mpf(view.center_re)) * start / 3),
                    float((to_mpf(first.center_im) - to_mpf(view.center_im)) * start / 3),
                )
        times = {i / spec.fps for i in range(spec.frame_count)}
        if also is not None:
            times.add(also)
        self.path = np.array([self.at(t) for t in sorted(times)])

    def at(self, t: float) -> tuple[float, float, float, float]:
        p = _position(t, self.spec)
        away = 1.0 - _ease(p * max(1.0, self.octaves / _ARRIVAL))
        x, y = (away * d for d in self.away)
        if self.spec.sway:
            total = self.spec.duration - self.spec.hold
            turn = 2.0 * math.pi * t / min(12.0, total / 1.5)
            reach = self.spec.sway * _ease(p / 0.15) * _ease((1.0 - p) / 0.5)
            x += reach * math.sin(turn)
            y += 0.6 * reach * math.sin(0.618 * turn + 1.0)  # never repeats the x cycle
        return self.octaves * p, x, y, away

    def away_at(self, k: int) -> float:
        """Share of the way still to go when the zoom passes octave ``k``."""
        return float(np.interp(k, self.path[:, 0], self.path[:, 3]))

    def box(self, k: int, w: int, h: int) -> tuple[int, int, int, int]:
        """Samples ``x0, y0, x1, y1`` of keyframe ``k`` that frames look at.

        Counted on the ``w x h`` grid centered on the target, which they may
        leave.  Without drift or sway this is that grid.
        """
        octave, x, y, _ = self.path.T
        shown = (octave >= k) & (octave < k + 1)
        size = np.append(np.exp2(k - octave[shown]), 1.0)
        cx = 0.5 * w + np.append(x[shown], np.interp(k, octave, x)) * h * size
        cy = 0.5 * h - np.append(y[shown], np.interp(k, octave, y)) * h * size
        return (
            math.floor((cx - 0.5 * w * size).min()), math.floor((cy - 0.5 * h * size).min()),
            math.ceil((cx + 0.5 * w * size).max()), math.ceil((cy + 0.5 * h * size).max()),
        )

    def check(self, start: mpmath.mpf, aspect: float) -> None:
        """Reject paths that would whip past or need enormous keyframes."""
        distance = math.hypot(*self.away)
        if distance > _MAX_AWAY:
            lower = mpmath.nstr(start / (2 * mpmath.mpf(distance)), 2)
            raise AnimationError(
                f"center_from is {distance:.3g} frame heights from the target; "
                f"start wider, at zoom_from {lower} or less"
            )
        if len(self.path) < 2:
            return
        octave, x, y, _ = self.path.T
        zoom = math.log(2.0) * np.gradient(octave) * self.spec.fps
        pan = np.hypot(
            np.gradient(x) * self.spec.fps - x * zoom, np.gradient(y) * self.spec.fps - y * zoom
        ).max()
        if pan > max(_MAX_PAN, 0.5 * math.hypot(aspect, 1.0) * zoom.max()):
            raise AnimationError(
                f"the picture would move {pan:.1f} frame heights per second; make the film "
                "longer, sway less, or start wider with a lower zoom_from"
            )


class _Keyframes:
    """Iteration data at zooms ``start * 2^k``, computed ahead of use.

    ``first`` and ``count`` limit the keyframes that exist, for single frames.
    """

    def __init__(
        self, req: RenderRequest, spec: FilmSpec, camera: _Camera, start: mpmath.mpf,
        first: int = 0, count: int | None = None,
    ) -> None:
        self.req = req
        self.camera = camera
        self.start = start
        self.first = first
        self.count = int(math.ceil(camera.octaves)) + 2
        if count is not None:
            self.count = min(self.count, count)
        self.hdr = spec.hdr != "none"
        self.w = req.render.width * _OVERSAMPLE
        self.h = req.render.height * _OVERSAMPLE
        self.stats_needed = set().union(*map(needed_stats, spec.colors or (req.color,)))
        deepest = self._view(self.count - 1, self.w, self.h)
        self.orbit = perturbation_orbit(deepest)
        # The two Newton engines count steps differently, so a film that needs
        # the deep one uses it from the start.
        self.deep_newton = (
            Formula(req.kernel.formula) is Formula.NEWTON
            and to_mpf(deepest.view.zoom) > DEEP_ZOOM_THRESHOLD
        )
        self.luts, self.away_luts = self._measure() if self._equalize else (None, None)
        self._pool = ThreadPoolExecutor(1)
        self._jobs: dict[int, object] = {}

    @property
    def _equalize(self) -> bool:
        return IterationScale(self.req.color.iteration_scale) is IterationScale.EQUALIZE

    def box(self, k: int) -> tuple[int, int, int, int]:
        return self.camera.box(k, self.w, self.h)

    def _view(self, k: int, w: int, h: int) -> RenderRequest:
        with mpmath.workdps(30):
            zoom = mpmath.nstr(self.start * mpmath.mpf(2) ** k, 25)
        return replace(
            self.req,
            view=replace(self.req.view, zoom=zoom),
            render=replace(self.req.render, width=w, height=h, aa_samples=1),
        )

    def _iterate(
        self, k: int, w: int, h: int, wanted: set[str], box: tuple[int, int, int, int]
    ) -> dict[str, np.ndarray]:
        """Samples ``box`` of keyframe ``k``'s ``w x h`` grid, as 2-D arrays.

        The part inside the grid is iterated apart from the rest, so it comes
        out the same bit for bit wherever the camera has been.
        """
        req = self._view(k, w, h)
        orbit = self.orbit if to_mpf(req.view.zoom) > DEEP_ZOOM_THRESHOLD else None

        def cell(x0: int, x1: int, y0: int, y1: int) -> dict[str, np.ndarray]:
            if self.deep_newton:
                cr, ci = _SampleGrid(req).tile_coords(x0, x1, y0, y1, deltas=True)
                stats = perturbation_grid(req, cr, ci, wanted)
            else:
                stats = _iterate_region(req, x0, y0, x1, y1, wanted, orbit)
            return {key: a.reshape(y1 - y0, x1 - x0) for key, a in stats.items()}

        x0, y0, x1, y1 = box
        xs = sorted({x0, x1, min(max(x0, 0), x1), max(min(x1, w), x0)})
        ys = sorted({y0, y1, min(max(y0, 0), y1), max(min(y1, h), y0)})
        if len(xs) == 2 and len(ys) == 2:
            return cell(x0, x1, y0, y1)
        out: dict[str, np.ndarray] = {}
        for ya, yb in zip(ys, ys[1:]):
            for xa, xb in zip(xs, xs[1:]):
                for key, a in cell(xa, xb, ya, yb).items():
                    if key not in out:
                        out[key] = np.empty((y1 - y0, x1 - x0), dtype=a.dtype)
                    out[key][ya - y0 : yb - y0, xa - x0 : xb - x0] = a
        return out

    def _measure(self) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
        """Equalizing transfers per keyframe, at the target and on the way there."""
        w = 192
        h = max(1, round(w * self.h / self.w))

        def measure(k: int, x: int, y: int) -> np.ndarray:
            box = (x, y, x + w, y + h)
            return equalizing_lut(self._iterate(k, w, h, {"smooth"}, box)["smooth"].ravel())

        luts, away_luts = {}, {}
        for k in range(self.first, self.count):
            luts[k] = measure(k, 0, 0)
            x, y = (round(self.camera.away_at(k) * d * h) for d in self.camera.away)
            away_luts[k] = measure(k, x, -y) if x or y else luts[k]
        return luts, away_luts

    def lut_at(self, octave: float, away: float) -> np.ndarray | None:
        """Transfer for any depth: a cubic B-spline through the keyframes'.

        A drifting camera's own views count for ``away``, the target's for the
        rest: the look ahead of the last frames must not see where they were.

        Interpolating between two at a time would change the exposure's speed
        abruptly at every keyframe, which reads as a pulse.
        """
        if self.luts is None:
            return None
        # Stretched to twice the keyframe spacing to even out single frames.
        near = [(j, abs(octave - j) / 2.0) for j in range(int(octave) - 4, int(octave) + 6)]
        near = [(min(max(j, self.first), self.count - 1), d) for j, d in near if d < 2.0]
        weights = [
            2.0 / 3.0 - d * d * (1.0 - 0.5 * d) if d < 1.0 else (2.0 - d) ** 3 / 6.0
            for _, d in near
        ]
        luts = [self.luts[j] for j, _ in near]
        if away > 0.0 and any(self.camera.away):
            luts += [self.away_luts[j] for j, _ in near]
            weights = [w * (1.0 - away) for w in weights] + [w * away for w in weights]
            luts, weights = zip(*[(lut, w) for lut, w in zip(luts, weights) if w > 0.0])
        return _mix_luts(luts, weights)

    def get(self, k: int) -> dict[str, np.ndarray]:
        """Keyframe ``k``'s box of samples; starts on ``k + 1``, drops older ones."""
        for j in (k, k + 1):
            if j < self.count and j not in self._jobs:
                self._jobs[j] = self._pool.submit(self._compute, j)
        for j in [j for j in self._jobs if j < k - 1]:
            del self._jobs[j]
        return self._jobs[k].result()

    def _compute(self, k: int) -> dict[str, np.ndarray]:
        return self._iterate(k, self.w, self.h, self.stats_needed, self.box(k))

    def close(self) -> None:
        self._pool.shutdown(cancel_futures=True)


@numba.njit(parallel=True, cache=True)
def _light_hdr(base, iterations, de, nx, ny, x0, y0, diffuse, glint, steepest, out):
    """Relief lighting without the ceiling at the flat surface's brightness.

    Shadows and flat areas match the SDR picture.  Surfaces turned towards the
    light, which SDR squeezes in below white, rise to ``_HIGHLIGHT``.  ``base``
    is the window of the 2-D statistics that starts at ``(x0, y0)``.
    """
    for y in numba.prange(base.shape[0]):
        for x in range(base.shape[1]):
            i = (y0 + y, x0 + x)
            k = 1.0
            s = 0.0
            if iterations[i] >= 0 and math.isfinite(de[i]):
                k, _, _ = _shade_nb(1.0, 1.0, 1.0, de[i], nx[i], ny[i], diffuse)
                s, _, _ = _shade_nb(0.0, 0.0, 0.0, de[i], nx[i], ny[i], glint)
                if k > 1.0:
                    f = (k - 1.0) / max(steepest - 1.0, 1e-6)
                    k += max(_HIGHLIGHT - steepest, 0.0) * f * f * f
            for ch in range(3):
                out[y, x, ch] = base[y, x, ch] * k + s * _HIGHLIGHT


def _color_hdr(
    stats: dict[str, np.ndarray], color: ColorConfig, w: int, h: int, aa: int, power: int,
    px_unit: float, lut: np.ndarray | None, window: tuple[int, int],
) -> np.ndarray:
    """:func:`colorize_tile` where 1.0 is white and highlights go beyond.

    The colorizer clamps every sample to 1, so it only supplies the unlit
    surface here: palette, ink and interior, none of which exceeds white.
    ``aa`` must be 1, as it is for keyframes.
    """
    base = colorize_tile(
        stats, replace(color, relief=0.0), w, h, aa, power=power, px_unit=px_unit, lut=lut,
        window=window,
    )
    if color.relief <= 0.0:
        return base
    glint = _fx_params(replace(color, edge_strength=0.0), power, aa, px_unit)
    diffuse = _fx_params(replace(color, edge_strength=0.0, specular=0.0), power, aa, px_unit)
    steepest = color.ambient + (1.0 - color.ambient) / math.sin(math.radians(color.light_elevation))
    out = np.empty_like(base)
    _light_hdr(
        base, stats["iterations"], stats["de"], stats["nx"], stats["ny"], *window, diffuse,
        glint, steepest, out,
    )
    return out


def _compose(frames: _Keyframes, t: float, color: ColorConfig) -> np.ndarray:
    """Linear-light frame at ``t`` seconds."""
    req = frames.req
    width, height = req.render.width, req.render.height
    octave, x, y, away = frames.camera.at(t)
    # Camera offset from the target in output pixels, right and down.
    dx, dy = x * height, -y * height
    k = int(octave)
    mag = 2.0 ** (octave - k)
    lut = frames.lut_at(octave, away)
    degree = smooth_degree(req.kernel)
    colorize = _color_hdr if frames.hdr else colorize_tile
    out = np.empty((height, width, 3), dtype=np.float32)

    def layer(index: int, magnify: float, target: np.ndarray, x0, x1, y0, y1) -> None:
        """Color and resample the part of one keyframe that lands in a window."""
        ratio = _OVERSAMPLE / magnify  # keyframe samples per output pixel
        left, top, right, bottom = frames.box(index)
        w, h = right - left, bottom - top
        fx, wx = _filter_weights(
            width, w, 0.5 * (frames.w - width * ratio) + dx * ratio - left, ratio)
        fy, wy = _filter_weights(
            height, h, 0.5 * (frames.h - height * ratio) + dy * ratio - top, ratio)
        cx0, cx1 = max(int(fx[x0]), 0), min(int(fx[x1 - 1]) + wx.shape[1], w)
        cy0, cy1 = max(int(fy[y0]), 0), min(int(fy[y1 - 1]) + wy.shape[1], h)
        colors = colorize(
            frames.get(index), color, cx1 - cx0, cy1 - cy0, 1, power=degree,
            px_unit=ratio * height / 1080.0, lut=lut, window=(cx0, cy0),
        )
        _resample(
            colors, fx - cx0, wx.astype(np.float32), fy - cy0, wy.astype(np.float32),
            x0, x1, y0, y1, target,
        )

    layer(k, mag, out, 0, width, 0, height)
    if mag == 1.0:
        return out
    # The next keyframe covers the middle at twice the sample density.  It
    # fades in as the frame grows into it and has fully taken over by the time
    # it becomes the outer keyframe itself.
    half = 0.5 * mag  # fraction of the frame its centered grid covers
    margin = 2.0
    ratio = _OVERSAMPLE / half
    left, top, right, bottom = frames.box(k + 1)
    # First pixels it covers, counted from each side; negative: beyond the frame.
    gap_x, gap_y = 0.5 * width * (1.0 - half) + margin, 0.5 * height * (1.0 - half) + margin
    xa = math.ceil(gap_x - dx + left / ratio)
    xb = width - math.ceil(gap_x + dx + (frames.w - right) / ratio)
    ya = math.ceil(gap_y - dy + top / ratio)
    yb = height - math.ceil(gap_y + dy + (frames.h - bottom) / ratio)
    x0, x1, y0, y1 = max(xa, 0), min(xb, width), max(ya, 0), min(yb, height)
    if x1 > x0 and y1 > y0:
        inner = np.empty_like(out)
        layer(k + 1, half, inner, x0, x1, y0, y1)
        feather = max(0.08 * height * (2.0 - mag), 1.0)
        px, py = np.arange(x0, x1), np.arange(y0, y1)
        gx = _smoothstep((np.minimum(px - xa, xb - 1 - px) + 1) / feather)
        gy = _smoothstep((np.minimum(py - ya, yb - 1 - py) + 1) / feather)
        fade = _smoothstep((mag - 1.0) / 0.4)
        weight = (fade * gy[:, None] * gx[None, :]).astype(np.float32)[:, :, None]
        window = out[y0:y1, x0:x1]
        window += (inner[y0:y1, x0:x1] - window) * weight
    return out


@numba.njit(parallel=True, cache=True)
def _encode_srgb16(image, exposure, gamma, out):
    """Linear light to 16-bit sRGB with the still writer's tone curve.

    Sixteen bits let ffmpeg apply its fixed ordered dither, which keeps dark
    gradients from banding without adding noise that moves between frames.
    """
    for y in numba.prange(image.shape[0]):
        for x in range(image.shape[1]):
            for ch in range(3):
                v = min(max(image[y, x, ch] * exposure, 0.0), 1.0)
                if gamma != 1.0:
                    v = v ** (1.0 / gamma)
                v = 12.92 * v if v <= 0.0031308 else 1.055 * v ** (1.0 / 2.4) - 0.055
                out[y, x, ch] = int(v * 65535.0 + 0.5)


@numba.njit(cache=True, inline="always")
def _pq(nits):
    """SMPTE ST 2084 signal for an absolute luminance."""
    v = (nits / 10000.0) ** 0.1593017578125
    return ((0.8359375 + 18.8515625 * v) / (1.0 + 18.6875 * v)) ** 78.84375


@numba.njit(cache=True, inline="always")
def _hlg(e):
    """BT.2100 HLG signal for normalized scene light."""
    if e <= 1.0 / 12.0:
        return math.sqrt(3.0 * e)
    return 0.17883277 * math.log(12.0 * e - 0.28466892) + 0.55991073


@numba.njit(parallel=True, cache=True)
def _encode_hdr16(image, exposure, gamma, hlg, matrix, out):
    """Linear BT.709 light to a 16-bit BT.2020 PQ or HLG signal.

    Highlights bend towards the peak with their hue kept.  HLG is scene light,
    so the system gamma of a 1000-nit display is divided out.  Returns the
    brightest component and the frame average of the brightest components, in
    nits (the frame's share of MaxCLL and MaxFALL).
    """
    height, width = image.shape[:2]
    peaks = np.zeros(height)
    sums = np.zeros(height)
    for y in numba.prange(height):
        for x in range(width):
            r = max(image[y, x, 0] * exposure, 0.0)
            g = max(image[y, x, 1] * exposure, 0.0)
            b = max(image[y, x, 2] * exposure, 0.0)
            if gamma != 1.0:
                r, g, b = r ** (1.0 / gamma), g ** (1.0 / gamma), b ** (1.0 / gamma)
            c0 = _WHITE_NITS * (matrix[0, 0] * r + matrix[0, 1] * g + matrix[0, 2] * b)
            c1 = _WHITE_NITS * (matrix[1, 0] * r + matrix[1, 1] * g + matrix[1, 2] * b)
            c2 = _WHITE_NITS * (matrix[2, 0] * r + matrix[2, 1] * g + matrix[2, 2] * b)
            top = max(c0, c1, c2)
            scale = 1.0
            if top > _KNEE_NITS:
                room = _PEAK_NITS - _KNEE_NITS
                scale = (_PEAK_NITS - room * math.exp((_KNEE_NITS - top) / room)) / top
            peaks[y] = max(peaks[y], top * scale)
            sums[y] += top * scale
            if hlg:
                scale /= _PEAK_NITS
                luma = scale * (0.2627 * c0 + 0.6780 * c1 + 0.0593 * c2)
                if luma > 0.0:
                    scale *= luma ** (1.0 / 1.2 - 1.0)
                # Saturated highlights can ask for more than full signal.
                scale /= max(top * scale, 1.0)
                c0, c1, c2 = _hlg(c0 * scale), _hlg(c1 * scale), _hlg(c2 * scale)
            else:
                c0, c1, c2 = _pq(c0 * scale), _pq(c1 * scale), _pq(c2 * scale)
            out[y, x, 0] = int(min(c0, 1.0) * 65535.0 + 0.5)
            out[y, x, 1] = int(min(c1, 1.0) * 65535.0 + 0.5)
            out[y, x, 2] = int(min(c2, 1.0) * 65535.0 + 0.5)
    return peaks.max(), sums.sum() / (height * width)


def _prepare(
    req: RenderRequest, spec: FilmSpec, also: float | None = None
) -> tuple[RenderRequest, mpmath.mpf, _Camera]:
    if len({IterationScale(c.iteration_scale) for c in spec.colors}) > 1:
        raise AnimationError("all looks of a film must share one iteration scale")
    if spec.colors:
        req = replace(req, color=spec.colors[-1])
    if spec.duration <= 0 or spec.fps < 1:
        raise AnimationError("duration must be > 0 and fps >= 1")
    if spec.hold < 0 or spec.hold >= spec.duration:
        raise AnimationError(f"hold must be in [0, duration), got {spec.hold}")
    if spec.hdr not in ("none", "hlg", "pq"):
        raise AnimationError(f"hdr must be none, hlg or pq, got {spec.hdr!r}")
    if not 0.0 <= spec.sway <= 0.5:
        raise AnimationError(f"sway must be in [0, 0.5], got {spec.sway}")
    start = to_mpf(spec.zoom_from)
    end = to_mpf(req.view.zoom if spec.zoom_to is None else spec.zoom_to)
    if start <= 0 or end < start:
        raise AnimationError("films zoom in: need 0 < zoom_from <= zoom_to")
    if end * 8 > MAX_ZOOM:
        raise AnimationError(f"films reach zoom {mpmath.nstr(MAX_ZOOM / 8, 3)} at most")
    if Formula(req.kernel.formula) is Formula.NEWTON:
        size = max(1, abs(to_mpf(req.view.center_re)), abs(to_mpf(req.view.center_im)))
        limit = mpmath.mpf(_NEWTON_MAX_ZOOM_ROWS) / (req.render.height * size)
        if end > limit:
            raise AnimationError(
                f"Newton films reach zoom {mpmath.nstr(limit, 2)} at this height and center; "
                "its 32-digit arithmetic blurs beyond that"
            )
    octaves = float(mpmath.log(end / start, 2))
    # The deepest view's budget serves the whole film, so nothing pops.
    deepest = replace(req, view=replace(req.view, zoom=mpmath.nstr(end, 25)))
    view = replace(req.view, iterations=effective_iterations(deepest), auto_iterations=False)
    req = replace(req, view=view)
    try:
        camera = _Camera(req, spec, start, octaves, also)
    except ValueError:
        raise AnimationError(f"center_from: not a pair of numbers: {spec.center_from}") from None
    camera.check(start, req.render.width / req.render.height)
    return req, start, camera


def _position(t: float, spec: FilmSpec) -> float:
    return glide(t, spec.duration - spec.hold, spec.ramp_in, spec.ramp_out)


def _color_at(req: RenderRequest, spec: FilmSpec, t: float) -> ColorConfig:
    """Colors at ``t`` seconds: the look for this depth, under the moving light."""
    color = req.color
    if spec.colors:
        x = _position(t, spec) * (len(spec.colors) - 1)
        k = min(int(x), max(len(spec.colors) - 2, 0))
        # Rest on each look; change over the middle half of the way to the next.
        w = float(_smoothstep(2.0 * (x - k) - 0.5))
        color = blend_colors(spec.colors[k], spec.colors[min(k + 1, len(spec.colors) - 1)], w)
    last = max(1, spec.frame_count - 1) / spec.fps
    return replace(color, light_azimuth=color.light_azimuth + spec.light_turn * (t / last - 1.0))


def render_film_frame(req: RenderRequest, spec: FilmSpec, t: float) -> np.ndarray:
    """Linear-light frame at ``t`` seconds (for previews and stills).

    1.0 is white; frames of an HDR film go beyond it.
    """
    req, start, camera = _prepare(req, spec, t)
    at = int(camera.at(t)[0])
    # Exposure looks four keyframes around; load no more than that.
    frames = _Keyframes(req, spec, camera, start, max(0, at - 4), at + 6)
    try:
        return _compose(frames, t, _color_at(req, spec, t))
    finally:
        frames.close()


def render_film(
    req: RenderRequest,
    spec: FilmSpec,
    output: str,
    *,
    on_frame: "Callable[[int, int, float], None] | None" = None,
) -> dict:
    """Render a zoom towards ``req``'s center and encode it to ``output``.

    The light ends at the look's own azimuth, so the last frame matches a still
    rendered with the same settings.  The summary of an HDR film has its measured
    light levels in nits.
    """
    req, start, camera = _prepare(req, spec)
    hdr = spec.hdr != "none"
    if hdr and (spec.codec not in (None, "libx265") or spec.pixel_format not in (None, "yuv420p10le")):
        raise AnimationError("HDR films are encoded with libx265 as yuv420p10le")
    spec = replace(
        spec,
        codec=spec.codec or ("libx265" if hdr else "libx264"),
        pixel_format=spec.pixel_format or ("yuv420p10le" if hdr else "yuv420p"),
    )
    began = time.perf_counter()
    total = spec.frame_count
    frames = _Keyframes(req, spec, camera, start)
    max_cll = max_fall = 0.0
    pixels = np.empty((req.render.height, req.render.width, 3), dtype=np.uint16)
    try:
        with open_encoder(
            req, spec, output, _GOP_SECONDS * spec.fps, input_format="rgb48le",
            hdr=spec.hdr,
        ) as sink:
            for i in range(total):
                t = i / spec.fps
                image = _compose(frames, t, _color_at(req, spec, t))
                if hdr:
                    peak, average = _encode_hdr16(
                        image, req.color.exposure, req.color.gamma, spec.hdr == "hlg",
                        _BT709_TO_BT2020, pixels,
                    )
                    max_cll, max_fall = max(max_cll, peak), max(max_fall, average)
                else:
                    _encode_srgb16(image, req.color.exposure, req.color.gamma, pixels)
                sink.write(pixels.data)
                if on_frame is not None:
                    on_frame(i + 1, total, time.perf_counter() - began)
    finally:
        frames.close()
    summary = {
        "frames": total,
        "keyframes": frames.count,
        "octaves": camera.octaves,
        "seconds": time.perf_counter() - began,
        "output": output,
    }
    if hdr:
        summary |= {"max_cll": max_cll, "max_fall": max_fall}
    return summary
