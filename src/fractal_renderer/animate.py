"""Animation pipeline: zoom/pan keyframes rendered frame by frame and encoded.

Frames are rendered through the normal :func:`fractal_renderer.render.render`
pipeline (so AA, coloring, palettes, perturbation deep zoom all apply) and
piped as raw RGB24 straight into ``ffmpeg`` (libx264, yuv420p, ``+faststart``)
so no intermediate PNG sequence is written to disk.

Motion model
------------
* Zoom: geometric interpolation ``zoom(t) = z0 * (z1/z0) ** ease(t)`` — a
  constant perceptual zoom rate when ``easing="linear"``.
* Center: linear interpolation in the complex plane between ``center_from``
  and ``center_to`` (mpmath, so deep centers keep their digits).
* ``ease(t)`` shapes progress: ``linear``, ``ease_in``, ``ease_out``,
  ``ease_in_out`` (smoothstep, the default: gentle start and stop).

Reference orbit reuse
---------------------
For deep-zoom (perturbation engine) clips whose center is fixed (the common
zoom-only animation), the mpmath reference orbit is computed once at the
maximum iteration budget of the clip and shared by every frame — the per-frame
orbit cost disappears and the high-precision center stays exact.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import time
from dataclasses import dataclass, replace
from typing import Callable, Iterator

import mpmath
import numpy as np

from .config import ColorConfig, RenderRequest, ViewConfig
from .precision import coordinate_precision, to_mpf

__all__ = ["AnimationSpec", "AnimationError", "frame_requests", "ease", "render_animation"]

_EASINGS = ("linear", "ease_in", "ease_out", "ease_in_out")


class AnimationError(RuntimeError):
    """Raised for invalid animation parameters or a missing ffmpeg."""


def ease(t: float, kind: str = "ease_in_out") -> float:
    """Progress curve on [0, 1]."""
    t = 0.0 if t < 0.0 else 1.0 if t > 1.0 else float(t)
    if kind == "linear":
        return t
    if kind == "ease_in":
        return t * t
    if kind == "ease_out":
        return 1.0 - (1.0 - t) * (1.0 - t)
    if kind == "ease_in_out":
        return t * t * (3.0 - 2.0 * t)
    raise AnimationError(f"unknown easing {kind!r}; expected one of {', '.join(_EASINGS)}")


@dataclass(frozen=True)
class AnimationSpec:
    duration: float = 10.0
    fps: int = 60
    zoom_from: str | float | None = None  # None => request's zoom
    zoom_to: str | float | None = None  # None => same as zoom_from (no zoom)
    center_to: tuple[str, str] | None = None  # None => fixed center
    easing: str = "ease_in_out"
    crf: int = 16
    preset: str = "medium"
    codec: str = "libx264"
    pixel_format: str = "yuv420p"
    keyframe_interval: int = 0  # 0 => fps (one keyframe per second)
    max_iterations: int | None = None  # None => request's iterations
    reuse_orbit: bool = True
    # Optional dive path: a sequence of (zoom, center_re, center_im) keyframes
    # (e.g. from fractal_renderer.dive.find_dive_path).  When given, the view
    # interpolates along the path in zoom (log space) instead of the straight
    # zoom_from -> zoom_to / center_to line.
    center_path: tuple[tuple[str, str, str], ...] | None = None

    @property
    def frame_count(self) -> int:
        return max(1, int(round(self.duration * self.fps)))


def frame_requests(req: RenderRequest, spec: AnimationSpec) -> Iterator[RenderRequest]:
    """Yield one :class:`RenderRequest` per output frame (view varies, rest fixed)."""
    if spec.duration <= 0:
        raise AnimationError(f"duration must be > 0, got {spec.duration}")
    if spec.fps < 1:
        raise AnimationError(f"fps must be >= 1, got {spec.fps}")
    if spec.easing not in _EASINGS:
        raise AnimationError(
            f"unknown easing {spec.easing!r}; expected one of {', '.join(_EASINGS)}"
        )
    view = req.view
    # Precision must cover the deepest endpoint and the longest center literal
    # (not just the base view), or deep animations truncate their centers.
    dps = coordinate_precision(view)
    for cand in (spec.zoom_from, spec.zoom_to):
        if cand is not None:
            dps = max(dps, _digits_for_zoom(cand))
    for cand in (view.center_re, view.center_im):
        if isinstance(cand, str):
            dps = max(dps, sum(1 for c in cand if c.isdigit()) + 5)
    if spec.center_to is not None:
        for cand in spec.center_to:
            if isinstance(cand, str):
                dps = max(dps, sum(1 for c in cand if c.isdigit()) + 5)
    if spec.center_path:
        yield from _path_requests(req, spec, dps)
        return
    # zoom_to defaults to the effective start zoom (zoom_from when given),
    # so `--zoom-from 1e6` alone holds that zoom instead of reversing to the
    # base view zoom.
    z0_raw = view.zoom if spec.zoom_from is None else spec.zoom_from
    z1_raw = z0_raw if spec.zoom_to is None else spec.zoom_to
    with mpmath.workdps(dps + 10):
        z0 = to_mpf(z0_raw)
        z1 = to_mpf(z1_raw)
        if z0 <= 0 or z1 <= 0:
            raise AnimationError("zoom_from and zoom_to must be positive")
        c0r = to_mpf(view.center_re)
        c0i = to_mpf(view.center_im)
        if spec.center_to is not None:
            c1r = to_mpf(spec.center_to[0])
            c1i = to_mpf(spec.center_to[1])
        else:
            c1r, c1i = c0r, c0i
        moving_center = (spec.center_to is not None) and (
            c0r != c1r or c0i != c1i
        )
        n = spec.frame_count
        for i in range(n):
            # Last frame lands on t = 1.0 exactly; earlier frames at i/(n-1).
            t = i / (n - 1) if n > 1 else 0.0
            e = ease(t, spec.easing)
            zoom = z0 * (z1 / z0) ** e if (z0 != z1) else z0
            if moving_center:
                cre = c0r + (c1r - c0r) * e
                cim = c0i + (c1i - c0i) * e
                cre_s = mpmath.nstr(cre, dps + 5)
                cim_s = mpmath.nstr(cim, dps + 5)
            else:
                cre_s = view.center_re
                cim_s = view.center_im
            zoom_s = mpmath.nstr(zoom, dps + 5)
            v = replace(view, center_re=cre_s, center_im=cim_s, zoom=zoom_s)
            if spec.max_iterations is not None:
                v = replace(v, iterations=int(spec.max_iterations))
            yield replace(req, view=v)


def _digits_for_zoom(zoom) -> int:
    """Working digits needed to resolve a zoom value."""
    z = to_mpf(zoom)
    if z <= 1:
        return 30
    return int(math.ceil(math.log10(float(z)))) + 8


def _path_requests(
    req: RenderRequest, spec: AnimationSpec, dps: int
) -> Iterator[RenderRequest]:
    """Interpolate the view along a (zoom, re, im) keyframe path in log zoom."""
    path = spec.center_path or ()
    if len(path) < 2:
        raise AnimationError("center_path needs at least two keyframes")
    view = req.view
    with mpmath.workdps(max(dps, 80) + 10):
        zooms = [to_mpf(p[0]) for p in path]
        res = [to_mpf(p[1]) for p in path]
        ims = [to_mpf(p[2]) for p in path]
        logz = [mpmath.log(z) for z in zooms]
        max_digits = max(
            dps,
            max(int(math.ceil(abs(mpmath.log10(z)))) for z in zooms) + 12,
        )
        # Center literal length also sets the required digit count.
        for s in (*[p[1] for p in path], *[p[2] for p in path]):
            if isinstance(s, str):
                max_digits = max(max_digits, sum(1 for c in s if c.isdigit()) + 5)
        ascending = logz[-1] >= logz[0]
        n = spec.frame_count
        for i in range(n):
            t = i / (n - 1) if n > 1 else 0.0
            e = ease(t, spec.easing)
            target = logz[0] + (logz[-1] - logz[0]) * e
            # Pick the last segment whose start is <= target (ascending) so
            # duplicate-zoom keyframes resolve to the later center instead of
            # being skipped; descending paths mirror the same rule.
            seg = 0
            for k in range(len(logz) - 1):
                lo, hi = logz[k], logz[k + 1]
                if ascending:
                    if lo <= target and target <= hi:
                        seg = k
                    if target > hi:
                        seg = k + 1
                else:
                    if hi <= target and target <= lo:
                        seg = k
                    if target < hi:
                        seg = k + 1
            seg = min(max(seg, 0), len(logz) - 2)
            span = logz[seg + 1] - logz[seg]
            f = 0.0 if span == 0 else (target - logz[seg]) / span
            f = 0.0 if f < 0.0 else 1.0 if f > 1.0 else float(f)
            zoom = mpmath.exp(target)
            cre = res[seg] + (res[seg + 1] - res[seg]) * f
            cim = ims[seg] + (ims[seg + 1] - ims[seg]) * f
            v = replace(
                view,
                center_re=mpmath.nstr(cre, max_digits),
                center_im=mpmath.nstr(cim, max_digits),
                zoom=mpmath.nstr(zoom, max_digits),
            )
            if spec.max_iterations is not None:
                v = replace(v, iterations=int(spec.max_iterations))
            yield replace(req, view=v)


def _frame_to_u8(
    image: np.ndarray, exposure: float = 1.0, gamma: float = 1.0
) -> np.ndarray:
    """Linear float32 RGB -> 8-bit sRGB (H, W, 3) uint8.

    Applies the same tone pipeline as the PNG writer (exposure, clamp, gamma,
    sRGB).  Float32 throughout (~4x faster than a float64 conversion).
    Deliberately **no** per-pixel random dither: x264 cannot compress
    frame-to-frame noise, so a 1-LSB dither turns smooth gradients into
    visible hatching and inflates the bitrate ~10x.  The renderer's 16-bit PNG
    path keeps its TPDF dither.
    """
    lin = np.asarray(image, dtype=np.float32) * np.float32(exposure)
    np.clip(lin, 0.0, 1.0, out=lin)
    if gamma != 1.0:
        np.power(lin, np.float32(1.0 / gamma), out=lin)
    srgb = np.where(
        lin <= np.float32(0.0031308),
        np.float32(12.92) * lin,
        np.float32(1.055) * np.power(lin, np.float32(1.0 / 2.4)) - np.float32(0.055),
    )
    return np.clip(np.rint(srgb * np.float32(255.0)), 0.0, 255.0).astype(np.uint8)


def render_animation(
    req: RenderRequest,
    spec: AnimationSpec,
    output: str,
    *,
    on_frame: "Callable[[int, int, float], None] | None" = None,
    ffmpeg: str = "ffmpeg",
    overwrite: bool = True,
) -> dict:
    """Render every frame of the animation and encode it to ``output``.

    Returns a summary dict (frames, seconds, fps, size, engine, ...).
    ``on_frame(done, total, seconds_elapsed)`` is called after each frame.
    """
    from .output import _makedirs
    from .render import effective_iterations, render

    exe = shutil.which(ffmpeg)
    if exe is None:
        raise AnimationError("ffmpeg not found on PATH; install ffmpeg to encode videos")

    width, height = req.render.width, req.render.height
    if spec.pixel_format in ("yuv420p", "yuv422p", "yuv420p10le", "yuv422p10le") and (
        width % 2 or height % 2
    ):
        raise AnimationError(
            f"{spec.pixel_format} needs even dimensions, got {width}x{height}; "
            "use even --width/--height or a 4:4:4 pixel format"
        )

    frames = list(frame_requests(req, spec))
    total = len(frames)
    if spec.max_iterations is not None:
        # Explicit fixed budget: every frame already carries it (set by
        # frame_requests); never auto-raise it.
        max_eff = int(spec.max_iterations)
    else:
        # Auto-iterations grow with zoom; a shared reference orbit and the
        # fixed per-frame budget must cover the deepest frame.
        max_eff = max(effective_iterations(f) for f in frames)
        if max_eff != int(req.view.iterations):
            frames = [
                replace(f, view=replace(f.view, iterations=max_eff)) for f in frames
            ]

    # Orbit reuse: perturbation engine + fixed center => one orbit for all frames.
    # (A moving center — pan or dive path — needs a fresh orbit per frame.)
    orbit = None
    moving = spec.center_path is not None or (
        frames[0].view.center_re != frames[-1].view.center_re
        or frames[0].view.center_im != frames[-1].view.center_im
    )
    from .render import _engine_for

    if spec.reuse_orbit and not moving and _engine_for(frames[0]) == "perturbation":
        from .perturbation import perturbation_orbit

        orbit = perturbation_orbit(frames[0])

    kf = int(spec.keyframe_interval) or int(spec.fps)
    cmd = [
        exe,
        "-y" if overwrite else "-n",
        "-loglevel", "error",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}",
        "-r", str(int(spec.fps)),
        "-i", "-",
        "-an",
        "-c:v", spec.codec,
        "-preset", spec.preset,
        "-crf", str(int(spec.crf)),
        "-pix_fmt", spec.pixel_format,
        "-g", str(kf),
        # Explicit BT.709 matrix + tags: HD players assume BT.709, but ffmpeg
        # would otherwise convert rgb24->yuv420p with the implicit BT.601
        # matrix, shifting hues.
        "-vf", "scale=in_range=full:out_range=tv:out_color_matrix=bt709",
        "-colorspace", "bt709",
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        "-color_range", "tv",
        "-movflags", "+faststart",
        output,
    ]
    _makedirs(output)
    start = time.perf_counter()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    engine = _engine_for(frames[0])
    exposure = float(req.color.exposure)
    gamma = float(req.color.gamma)
    try:
        for idx, frame in enumerate(frames):
            result = render(frame, orbit=orbit)
            proc.stdin.write(
                _frame_to_u8(result.image, exposure=exposure, gamma=gamma).tobytes()
            )
            if on_frame is not None:
                on_frame(idx + 1, total, time.perf_counter() - start)
    except BaseException:
        proc.stdin.close()
        proc.wait()
        raise
    proc.stdin.close()
    code = proc.wait()
    if code != 0:
        raise AnimationError(f"ffmpeg exited with status {code} while encoding {output}")
    return {
        "frames": total,
        "fps": int(spec.fps),
        "duration": total / int(spec.fps),
        "width": width,
        "height": height,
        "seconds": time.perf_counter() - start,
        "engine": engine,
        "output": output,
    }
