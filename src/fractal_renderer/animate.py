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
    dps = coordinate_precision(view)
    if spec.center_path:
        yield from _path_requests(req, spec, dps)
        return
    with mpmath.workdps(dps + 10):
        z0 = to_mpf(view.zoom if spec.zoom_from is None else spec.zoom_from)
        z1 = to_mpf(view.zoom if spec.zoom_to is None else spec.zoom_to)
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


def _path_requests(
    req: RenderRequest, spec: AnimationSpec, dps: int
) -> Iterator[RenderRequest]:
    """Interpolate the view along a (zoom, re, im) keyframe path in log zoom."""
    path = spec.center_path or ()
    if len(path) < 2:
        raise AnimationError("center_path needs at least two keyframes")
    view = req.view
    max_digits = dps
    with mpmath.workdps(max(dps, 80) + 10):
        zooms = [to_mpf(p[0]) for p in path]
        res = [to_mpf(p[1]) for p in path]
        ims = [to_mpf(p[2]) for p in path]
        logz = [mpmath.log(z) for z in zooms]
        max_digits = max(
            max_digits,
            max(int(math.ceil(abs(mpmath.log10(z)))) for z in zooms) + 12,
        )
        n = spec.frame_count
        for i in range(n):
            t = i / (n - 1) if n > 1 else 0.0
            e = ease(t, spec.easing)
            # Locate the keyframe segment by zoom (log space).
            target = logz[0] + (logz[-1] - logz[0]) * e
            seg = 0
            for k in range(len(logz) - 1):
                if logz[k] <= target <= logz[k + 1]:
                    seg = k
                    break
                if target > logz[k + 1]:
                    seg = k + 1
            seg = min(seg, len(logz) - 2)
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


_DITHER_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _dither_tile(height: int, width: int) -> np.ndarray:
    """Deterministic 1-LSB triangular dither (cached per frame size)."""
    key = (height, width)
    tile = _DITHER_CACHE.get(key)
    if tile is None:
        rng = np.random.default_rng(0x5EED)
        tile = (
            rng.random((height, width, 3), dtype=np.float32)
            + rng.random((height, width, 3), dtype=np.float32)
            - 1.0
        )
        _DITHER_CACHE[key] = tile
    return tile


def _frame_to_u8(image: np.ndarray) -> np.ndarray:
    """Linear float32 RGB -> 8-bit sRGB (H, W, 3) uint8 (dithered).

    Float32 throughout with a cached dither tile: ~4x faster than a float64
    conversion, which matters at 60 fps 1080p (36 frames/sec to encode).
    """
    lin = np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0)
    srgb = np.where(
        lin <= np.float32(0.0031308),
        np.float32(12.92) * lin,
        np.float32(1.055) * np.power(lin, np.float32(1.0 / 2.4)) - np.float32(0.055),
    )
    h, w = srgb.shape[:2]
    d = _dither_tile(h, w)
    return np.clip(np.rint(srgb * np.float32(255.0) + d), 0.0, 255.0).astype(np.uint8)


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

    frames = list(frame_requests(req, spec))
    total = len(frames)
    width, height = req.render.width, req.render.height
    # Effective iteration budget: the max across frames (auto-iterations grows
    # with zoom).  A shared reference orbit must cover the longest frame.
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
        "-movflags", "+faststart",
        output,
    ]
    _makedirs(output)
    start = time.perf_counter()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    engine = _engine_for(frames[0])
    try:
        for idx, frame in enumerate(frames):
            result = render(frame, orbit=orbit)
            proc.stdin.write(_frame_to_u8(result.image).tobytes())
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
