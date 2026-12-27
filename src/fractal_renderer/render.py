"""Rendering pipeline: tiling, engine choice, AA, parallelism, progressive previews.

Slice C orchestration. Coordinates are generated per tile in mpmath (half-height =
1.5 / zoom, same semantics as ``precision.pixel_coords`` but without materializing
huge full-image arrays); engines are the direct numba grid kernels for
``|zoom| <= 1e6`` and ``perturbation.perturbation_grid`` beyond.
"""

from __future__ import annotations

import math
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from typing import Callable, Iterator

import mpmath
import numpy as np

from .config import Formula, IterationScale, KernelConfig, RenderConfig, RenderRequest
from .precision import coordinate_precision, offset_unit, to_mpf

__all__ = [
    "RenderResult",
    "effective_iterations",
    "effective_seed",
    "render",
    "render_progressive",
    "tile_iter",
]

DEEP_ZOOM_THRESHOLD = 1e6  # |zoom| above this routes to the perturbation engine
# No numerical limit: past this, one reference orbit already takes minutes.
MAX_ZOOM = mpmath.mpf("1e10000")


def effective_seed(cfg: "RenderConfig") -> int:
    """Resolve the AA jitter seed (P0-5).

    ``aa_jitter_seed`` is the explicit per-render override; when it is left at
    its default 0 the global ``seed`` is used.  Re-rolling ``--seed`` therefore
    changes the AA jitter (and the output) while an explicit
    ``aa_jitter_seed`` keeps renders reproducible across seed changes.
    """
    return cfg.aa_jitter_seed if cfg.aa_jitter_seed != 0 else cfg.seed


def effective_iterations(req: "RenderRequest") -> int:
    """Iteration budget after auto-scaling (P0-9).

    Deep views (``|zoom| > DEEP_ZOOM_THRESHOLD``) need an iteration budget
    that grows with depth; we use 500 per decade of zoom beyond 1e6
    (e.g. zoom 1e20 -> 500 * 20 = 10000).  The configured ``iterations`` is a
    floor: auto-scaling never lowers it, and it is disabled entirely when
    ``ViewConfig.auto_iterations`` is false.
    """
    it = int(req.view.iterations)
    if not req.view.auto_iterations:
        return it
    zoom = to_mpf(req.view.zoom)
    if zoom <= DEEP_ZOOM_THRESHOLD:
        return it
    return max(it, 500 * int(mpmath.ceil(mpmath.log10(zoom))))


def _tier_dims(width: int, height: int, scale: float) -> tuple[int, int]:
    """Aspect-preserving progressive tier dimensions (P0-6).

    Both dimensions are scaled by the same factor, derived from each other to
    keep the tier aspect ratio close to the final image's (|w/h - W/H| is
    kept small; tiny sizes clamp to a 4 px minimum but never exceed the final
    size, so the last tier is always exactly width x height).
    """
    w = max(4, round(width * scale))
    h = max(4, round(height * scale))
    target = width / height
    h = max(4, round(w / target))
    w = max(4, round(h * target))
    return max(1, min(width, w)), max(1, min(height, h))


@dataclass
class RenderResult:
    image: np.ndarray  # (height, width, 3) float32 LINEAR RGB in [0, 1]
    stats_summary: dict  # max_iterations, seconds, engine
    tiles_done: int
    tiles_total: int


def _auto_tile(cfg: RenderConfig) -> int:
    """Tile edge for about 4 million samples (a quarter gigabyte).

    Threads wait for a tile's slowest pixel, so one process wants few, large
    tiles.  A pool balances whole tiles instead and wants many.
    """
    return 256 if cfg.workers > 1 else max(1, 2048 // max(1, cfg.aa_samples))


def tile_iter(req: RenderRequest) -> Iterator[tuple[int, int, int, int]]:
    """(x0, y0, x1, y1) tile generator; edge tiles clamped. Pure; unit-testable."""
    ts = req.render.tile_size or _auto_tile(req.render)
    width, height = req.render.width, req.render.height
    for y0 in range(0, height, ts):
        for x0 in range(0, width, ts):
            yield x0, y0, min(x0 + ts, width), min(y0 + ts, height)


def smooth_degree(kernel: KernelConfig) -> int:
    """Base of the smooth count's logarithm, which ties its slope to ``de``.

    Newton's count and distance are both defined with base 2 for any power.
    """
    fixed = kernel.formula in (Formula.BURNING_SHIP, Formula.NEWTON)
    return 2 if fixed else int(kernel.power)


def _aa_offsets(aa: int, seed: int) -> np.ndarray:
    """NxN rotated-grid supersampling offsets with deterministic jitter.

    Returns ``(aa*aa, 2)`` float64 sub-pixel offsets in [0, 1) (pixel units);
    sample ``s`` pairs column subsample ``sx = s % aa`` with row subsample
    ``sy = s // aa``. The base stratified grid is rotated 45 degrees; each
    sample is then jittered inside its stratum with a seeded PCG64 stream
    (numpy guarantees stream stability across versions/platforms).
    """
    if aa <= 1:
        return np.array([[0.5, 0.5]], dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = aa * aa
    theta = math.pi / 4
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    offs = np.empty((n, 2), dtype=np.float64)
    for s in range(n):
        u = (s % aa + 0.5) / aa - 0.5
        v = (s // aa + 0.5) / aa - 0.5
        gx = ((u * cos_t - v * sin_t) + 0.5) % 1.0
        gy = ((u * sin_t + v * cos_t) + 0.5) % 1.0
        jx = rng.uniform(-0.5, 0.5) / aa
        jy = rng.uniform(-0.5, 0.5) / aa
        offs[s, 0] = (gx + jx) % 1.0
        offs[s, 1] = (gy + jy) % 1.0
    return offs


class _SampleGrid:
    """Full-precision sample coordinates, generated per tile with mpmath.

    Semantics match ``precision.pixel_coords``: half-height ``1.5 / zoom``,
    sample ``s`` sits at ``(x + ox[s]) * dx - half_w`` / ``center_im + half_h
    - (y + oy[s]) * dy`` with ``dx = 2*half_w/width``, ``dy = 2*half_h/height``.
    Row/column axes are computed once in mpf per sample and converted to
    float64 per tile, so deep-zoom centers keep their precision.
    """

    def __init__(self, req: RenderRequest) -> None:
        view = req.view
        self.width = req.render.width
        self.height = req.render.height
        self.aa = max(1, req.render.aa_samples)
        self.offsets = _aa_offsets(self.aa, effective_seed(req.render))
        self.dps = max(coordinate_precision(view), mpmath.mp.dps)
        with mpmath.workdps(self.dps):
            self.zoom = to_mpf(view.zoom)
            if self.zoom > MAX_ZOOM:
                raise ValueError(f"zoom {view.zoom} is beyond the supported 1e10000")
            self.center_re = to_mpf(view.center_re)
            self.center_im = to_mpf(view.center_im)
            self.half_h = mpmath.mpf(3) / (2 * self.zoom)
            self.half_w = self.half_h * self.width / self.height
            self.dx = 2 * self.half_w / self.width
            self.dy = 2 * self.half_h / self.height
            self.unit = mpmath.ldexp(1, -offset_unit(self.zoom))

    def tile_coords(
        self, x0: int, x1: int, y0: int, y1: int, deltas: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        """float64 ``cr``/``ci`` vectors for the tile's aa-expanded sample grid.

        With ``deltas=True`` the values are ``pixel - center`` in complex-plane
        units of ``2^offset_unit(zoom)`` (subtraction done in mpf, then rounded to float64) — the
        perturbation engine's delta-c convention. Otherwise they are absolute
        coordinates (direct-engine convention).
        """
        aa = self.aa
        tw, th = x1 - x0, y1 - y0
        n = aa * aa
        # Per-sample origins and per-pixel steps: computed in mpmath at full
        # precision (so deep-zoom centers keep their digits), then expanded
        # with vectorized float64 arithmetic.  All deltas are the same order
        # as half_w, so float64 accumulation over a tile row/column is exact
        # far below one pixel.
        col0 = np.empty(n, dtype=np.float64)
        row0 = np.empty(n, dtype=np.float64)
        with mpmath.workdps(self.dps):
            for s in range(n):
                ox = mpmath.mpf(float(self.offsets[s, 0]))
                oy = mpmath.mpf(float(self.offsets[s, 1]))
                if deltas:
                    # delta origin at pixel index 0 (center-relative)
                    col0[s] = float((-self.half_w + ox * self.dx) * self.unit)
                    row0[s] = float((self.half_h - oy * self.dy) * self.unit)
                else:
                    col0[s] = float(
                        self.center_re - self.half_w + ox * self.dx
                    )
                    row0[s] = float(
                        self.center_im + self.half_h - oy * self.dy
                    )
            unit = self.unit if deltas else 1
            dxf = float(self.dx * unit)
            dyf = float(self.dy * unit)
        # Absolute pixel index (x0 + i): tile-local and full-image paths use
        # the identical formula, so tiling never changes a coordinate's bits.
        xidx = np.arange(x0, x1, dtype=np.float64)
        yidx = np.arange(y0, y1, dtype=np.float64)
        colvals = col0[:, None] + (xidx * dxf)[None, :]
        rowvals = row0[:, None] - (yidx * dyf)[None, :]
        # Sample grid is (th*aa) rows x (tw*aa) cols; R = y*aa + sy, C = x*aa + sx.
        C = np.arange(tw * aa)
        R = np.arange(th * aa)
        sx, x_idx = C % aa, C // aa
        sy, y_idx = R % aa, R // aa
        s_mat = sy[:, None] * aa + sx[None, :]
        cr = colvals[s_mat, x_idx[None, :]]
        ci = rowvals[s_mat, y_idx[:, None]]
        return cr.ravel(), ci.ravel()


def _engine_for(req: RenderRequest) -> str:
    return "perturbation" if abs(to_mpf(req.view.zoom)) > DEEP_ZOOM_THRESHOLD else "direct"


_GRID_FOR_FORMULA = {
    Formula.MANDELBROT: "mandelbrot_grid",
    Formula.JULIA: "julia_grid",
    Formula.BURNING_SHIP: "burning_ship_grid",
    Formula.NEWTON: "newton_grid",
}


def _iterate_region(
    req: RenderRequest, x0: int, y0: int, x1: int, y1: int, stats_needed: set[str], orbit=None
) -> dict[str, np.ndarray]:
    """Iterate every sample of a pixel rectangle; returns the stats arrays."""
    from .kernels import bailout_for

    engine = _engine_for(req)
    grid = _SampleGrid(req)
    cr, ci = grid.tile_coords(x0, x1, y0, y1, deltas=(engine == "perturbation"))
    n = cr.size

    wanted = stats_needed | {"iterations", "smooth"}
    stats: dict[str, np.ndarray] = {"iterations": np.zeros(n, dtype=np.int32)}
    for key in ("smooth", "stripe", "trap", "de", "nx", "ny", "interior_avg", "z_re", "z_im"):
        if key in wanted:
            stats[key] = np.empty(n, dtype=np.float64)

    if engine == "perturbation":
        from .perturbation import perturbation_grid

        stats = perturbation_grid(req, cr, ci, wanted, orbit=orbit)
    else:
        from . import kernels

        fn = getattr(kernels, _GRID_FOR_FORMULA[req.kernel.formula])
        bailout = bailout_for(req.kernel, req.color)
        pixel_scale = float(2 * grid.half_w / req.render.width)
        kw: dict = {
            "stripe_freq": req.color.stripe_frequency,
            "stripe_width": req.color.stripe_width,
            "trap_size": req.color.trap_size,
            "trap_shape": req.color.trap_shape,
            "pixel_scale": pixel_scale,
        }
        formula = req.kernel.formula
        if formula is Formula.JULIA:
            kw["c_re"] = float(req.kernel.c_re)
            kw["c_im"] = float(req.kernel.c_im)
            kw["power"] = req.kernel.power
        elif formula is Formula.NEWTON:
            kw["power"] = req.kernel.power
            kw["newton_root"] = req.kernel.newton_root
        elif formula is Formula.MANDELBROT:
            kw["power"] = req.kernel.power
        returned = fn(cr, ci, req.view.iterations, bailout, stats, **kw)
        if isinstance(returned, dict):
            stats = returned
    return stats


# Longest edge of the coarse pass that measures the iteration histogram.
_HISTOGRAM_EDGE = 256


def _equalize_lut(req: RenderRequest, orbit) -> np.ndarray:
    """Measure the image's iteration histogram on a coarse grid.

    The grid depends only on the view and aspect ratio, so every output size of
    one view gets the same colors.
    """
    from .coloring import equalizing_lut

    scale = _HISTOGRAM_EDGE / max(req.render.width, req.render.height)
    w = max(1, round(req.render.width * scale))
    h = max(1, round(req.render.height * scale))
    coarse = replace(req, render=replace(req.render, width=w, height=h, aa_samples=1))
    return equalizing_lut(_iterate_region(coarse, 0, 0, w, h, {"smooth"}, orbit)["smooth"])


def _render_tile(
    req: RenderRequest,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    orbit=None,
    lut: np.ndarray | None = None,
) -> tuple:
    """Render one tile; returns (x0, y0, x1, y1, image_chunk, max_iter).

    Executed either in-process (workers <= 1) or in a spawned worker process.
    ``orbit`` is an optional precomputed reference orbit (perturbation engine
    only) and ``lut`` the equalizing transfer, both shared across tiles.  Lazy
    imports keep numba/kernels out of ``--version`` and palettes paths.
    """
    import numba

    numba_num_threads = 1 if os.environ.get("FR_RENDER_NESTED") == "0" else None
    if numba_num_threads is not None:
        numba.set_num_threads(numba_num_threads)

    from .coloring import colorize_tile, needed_stats

    aa = max(1, req.render.aa_samples)
    tw, th = x1 - x0, y1 - y0
    stats = _iterate_region(req, x0, y0, x1, y1, needed_stats(req.color), orbit)
    it = stats["iterations"]
    max_iterations = int(it[it >= 0].max()) if (it >= 0).any() else 0

    # Fused colorization + aa x aa box downsample (one pass, no full-size
    # float64 image).  The sample grid is (th*aa) rows x (tw*aa) cols.
    degree = smooth_degree(req.kernel)
    chunk = colorize_tile(
        stats, req.color, tw, th, aa, power=degree, px_unit=req.render.height / 1080.0, lut=lut
    )
    return x0, y0, x1, y1, chunk, max_iterations


def _worker_init() -> None:
    """Spawned-worker setup: keep numba single-threaded to avoid oversubscription."""
    os.environ["NUMBA_NUM_THREADS"] = "1"
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def render(
    req: RenderRequest,
    on_progress: "Callable[[int, int], None] | None" = None,
    orbit=None,
) -> RenderResult:
    """Render ``req``; tiles are processed in parallel when workers > 1.

    ``orbit`` optionally supplies a precomputed reference orbit (from
    :func:`fractal_renderer.perturbation.perturbation_orbit`) so an animation
    can reuse one high-precision orbit across frames whose centers differ by
    far less than the reference point's distance to the boundary; when None
    it is computed from the view center.
    """
    start = time.perf_counter()
    # Auto-raise the iteration budget for deep views before anything derived
    # from it (reference orbit, tiles) is built (P0-9).
    effective_iterations_ = effective_iterations(req)
    if effective_iterations_ != int(req.view.iterations):
        req = replace(req, view=replace(req.view, iterations=effective_iterations_))
    tiles = list(tile_iter(req))
    tiles_total = len(tiles)
    # workers == 0 (auto): run tiles in one process and let numba's prange
    # saturate all cores — process spawn costs ~0.5-1.5s, which dominates
    # everything except very heavy deep-zoom frames.  workers > 1 forces a
    # spawned process pool (useful for many slow tiles, e.g. high AA + high
    # iteration counts).
    workers = int(req.render.workers) if int(req.render.workers) > 1 else 1
    if workers > 1:
        os.environ["FR_RENDER_NESTED"] = "0"
    else:
        os.environ.pop("FR_RENDER_NESTED", None)

    # Deep zoom: compute the expensive mpmath reference orbit once and share it
    # with every tile (direct engine leaves it None).
    if _engine_for(req) == "perturbation" and orbit is None:
        from .perturbation import perturbation_orbit

        orbit = perturbation_orbit(req)

    lut = None
    if req.color.iteration_scale is IterationScale.EQUALIZE:
        lut = _equalize_lut(req, orbit)

    max_iterations = 0
    image = np.empty((req.render.height, req.render.width, 3), dtype=np.float32)

    if workers > 1:
        ctx = multiprocessing.get_context("spawn")
        os.environ["FR_RENDER_NESTED"] = "0"
        tasks = [(req, x0, y0, x1, y1, orbit, lut) for x0, y0, x1, y1 in tiles]
        done = 0
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=ctx, initializer=_worker_init
        ) as ex:
            for x0, y0, x1, y1, chunk, t_max in ex.map(
                _tile_task, tasks, chunksize=1
            ):
                image[y0:y1, x0:x1] = chunk
                max_iterations = max(max_iterations, t_max)
                done += 1
                if on_progress is not None:
                    on_progress(done, tiles_total)
    else:
        done = 0
        for x0, y0, x1, y1 in tiles:
            _, _, _, _, chunk, t_max = _render_tile(
                req, x0, y0, x1, y1, orbit=orbit, lut=lut
            )
            image[y0:y1, x0:x1] = chunk
            max_iterations = max(max_iterations, t_max)
            done += 1
            if on_progress is not None:
                on_progress(done, tiles_total)

    summary = {
        "max_iterations": max_iterations,
        "effective_iterations": effective_iterations_,
        "seconds": time.perf_counter() - start,
        "engine": _engine_for(req),
    }
    return RenderResult(
        image=image,
        stats_summary=summary,
        tiles_done=tiles_total,
        tiles_total=tiles_total,
    )


def _tile_task(args: tuple) -> tuple:
    return _render_tile(*args)


def render_progressive(req: RenderRequest, path: str) -> Iterator[RenderResult]:
    """Yield coarse-to-fine previews, doubling resolution each tier (P0-6).

    Tiers start at ``1/2**progressive_step`` of the final size; every tier
    preserves the final aspect ratio (see :func:`_tier_dims`) so the preview
    framing never jumps between tiers.  The final tier is always the
    full-resolution render. When ``req.render.progressive`` is set, each tier
    is written as a 16-bit PNG at ``path`` (the preview converges in place).
    """
    from .output import write_png16

    width, height = req.render.width, req.render.height
    step = max(1, int(req.render.progressive_step))
    last: tuple[int, int] | None = None
    for t in range(step, -1, -1):
        w, h = _tier_dims(width, height, 1.0 / 2**t)
        if last is not None and (w, h) == last:
            continue  # minimum-size clamps can produce duplicate tiers
        last = (w, h)
        tier_req = replace(req, render=replace(req.render, width=w, height=h))
        result = render(tier_req)
        if req.render.progressive:
            write_png16(result.image, path, dict(req.output.metadata))
        yield result
        if (w, h) == (width, height):
            break
