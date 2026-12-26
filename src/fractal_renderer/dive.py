"""Boundary dive: find a center path that stays interesting as zoom deepens.

A pure zoom into a fixed point often dissolves into interior or featureless
exterior after a few decades.  Real deep-zoom videos *drift* the target point
along the boundary as they descend: at each zoom decade a small window is
scanned and the most structured sub-window becomes the next keyframe.

The result is a list of ``(zoom, re, im)`` keyframes (high-precision decimal
strings) suitable for :class:`fractal_renderer.animate.AnimationSpec.center_path`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mpmath
import numpy as np

from .config import ColorConfig, Formula, KernelConfig, RenderConfig, RenderRequest, ViewConfig
from .precision import to_mpf

__all__ = ["DiveKeyframe", "find_dive_path", "structure_metrics"]


@dataclass(frozen=True)
class DiveKeyframe:
    zoom: str
    center_re: str
    center_im: str
    interior_fraction: float
    edge: float


def structure_metrics(iterations: np.ndarray, height: int, width: int) -> tuple[float, float]:
    """(interior_fraction, edge_energy) from a 2D iteration-count grid.

    Edge energy is the mean gradient magnitude of log-escape-time (a smooth
    proxy for fractal detail); interior pixels count as 0.
    """
    it = iterations.reshape(height, width)
    interior = float((it < 0).mean())
    f = np.where(it < 0, 0.0, np.log2(np.maximum(it.astype(np.float64), 1.0) + 1.0))
    if height < 2 or width < 2:
        return interior, 0.0
    gy = float(np.abs(np.diff(f, axis=0)).mean())
    gx = float(np.abs(np.diff(f, axis=1)).mean())
    return interior, gx + gy


def _evaluate_probe(
    kernel: KernelConfig,
    cre: str,
    cim: str,
    zoom: str,
    width: int,
    height: int,
    iterations: int,
) -> tuple[float, float, float]:
    """Render a tiny probe with ``kernel``; return (interior, edge, glitched)."""
    from .perturbation import perturbation_grid, perturbation_orbit
    from .render import _SampleGrid, _GRID_FOR_FORMULA

    req = RenderRequest(
        kernel=kernel,
        view=ViewConfig(
            center_re=cre,
            center_im=cim,
            zoom=zoom,
            iterations=iterations,
            auto_iterations=False,
        ),
        color=ColorConfig(),
        render=RenderConfig(width=width, height=height, aa_samples=1),
    )
    grid = _SampleGrid(req)
    if abs(float(to_mpf(zoom))) > 1e6:
        cr, ci = grid.tile_coords(0, width, 0, height, deltas=True)
        stats = perturbation_grid(
            req, cr, ci, {"iterations", "smooth"}, orbit=perturbation_orbit(req)
        )
    else:
        from . import kernels

        fn = getattr(kernels, _GRID_FOR_FORMULA[Formula(kernel.formula)])
        cr, ci = grid.tile_coords(0, width, 0, height)
        stats = {
            "iterations": np.zeros(cr.size, dtype=np.int32),
            "smooth": np.zeros(cr.size),
        }
        kw: dict = {}
        formula = Formula(kernel.formula)
        if formula is Formula.JULIA:
            kw["c_re"] = float(kernel.c_re)
            kw["c_im"] = float(kernel.c_im)
            kw["power"] = kernel.power
        elif formula is Formula.NEWTON:
            kw["power"] = kernel.power
            kw["newton_root"] = kernel.newton_root
        elif formula is Formula.MANDELBROT:
            kw["power"] = kernel.power
        fn(cr, ci, iterations, kernels.bailout_for(kernel, None), stats, **kw)
    it = stats["iterations"]
    interior, edge = structure_metrics(it, height, width)
    glitched = float((it == -2).mean())
    return interior, edge, glitched


def _score(interior: float, edge: float, glitched: float) -> float:
    """Structure score: rich detail balanced between interior and exterior.

    Deep views can be legitimately all-exterior (filaments over the escape
    region, interior == 0), so a low interior fraction is accepted when the
    edge energy is substantial; only a featureless frame is rejected.
    """
    if glitched > 0.0:
        return -1.0
    if interior > 0.97:
        return -1.0
    if interior < 0.03:
        # All-exterior: accept only real structure (edge energy).
        return edge * 0.6 if edge > 0.15 else -1.0
    balance = min(1.0, 4.0 * min(interior, 1.0 - interior))
    return edge * (0.35 + 0.65 * balance)


def find_dive_path(
    center_re: str | float,
    center_im: str | float,
    zoom_start: str | float,
    zoom_end: str | float,
    *,
    kernel: KernelConfig | None = None,
    factor: float = 10.0,
    probe_width: int = 32,
    probe_height: int = 18,
    probe_iterations: int = 4000,
    offsets: tuple[float, ...] = (-0.3, 0.0, 0.3),
    max_levels: int = 40,
) -> list[DiveKeyframe]:
    """Descend from ``zoom_start`` to ``zoom_end``, choosing structured centers.

    At each level the view is probed on a small ``offsets x offsets`` grid of
    sub-windows at ``zoom * factor``; the sub-window with the highest
    structure score becomes the next keyframe.  If no sub-window is viable the
    current center is kept and the zoom still advances (so the path always
    reaches ``zoom_end``).

    Returns keyframes from ``zoom_start`` to ``zoom_end`` inclusive, each with
    the center at which that zoom looks best.
    """
    kernel = kernel or KernelConfig(formula=Formula.MANDELBROT, power=2)
    z0 = to_mpf(zoom_start)
    z1 = to_mpf(zoom_end)
    if z0 <= 0 or z1 <= 0:
        raise ValueError("zoom_start and zoom_end must be positive")
    if z1 < z0:
        z0, z1 = z1, z0
    if not (factor > 1.0):
        raise ValueError(f"factor must be > 1, got {factor}")
    digits = max(50, int(math.ceil(math.log10(max(float(z1), 1.0)))) + 20)
    aspect = probe_width / probe_height
    # Cover the whole range: levels needed at this factor, with headroom for
    # the final partial step.  (Was a fixed cap of 40, which silently stopped
    # short for wide ranges with small factors.)
    needed_levels = int(math.ceil(math.log(max(float(z1) / float(z0), 1.0)) / math.log(factor))) + 2
    max_levels = max(max_levels, needed_levels)

    def _probe_iters_for(zoom_val) -> int:
        # At depth an orbit needs ~500 iterations per decade to resolve; a
        # fixed 4000 budget turns cutoff artifacts into fake "structure".
        dec = max(1, int(math.ceil(math.log10(max(float(zoom_val), 1.0)))))
        return max(int(probe_iterations), 500 * dec)

    with mpmath.workdps(digits):
        cre = to_mpf(center_re)
        cim = to_mpf(center_im)
        zoom = z0
        keyframes: list[DiveKeyframe] = []

        # Probe the start itself for its metrics.
        i0, e0, g0 = _evaluate_probe(
            kernel,
            mpmath.nstr(cre, digits - 2),
            mpmath.nstr(cim, digits - 2),
            mpmath.nstr(zoom, 20),
            probe_width,
            probe_height,
            _probe_iters_for(zoom),
        )
        keyframes.append(
            DiveKeyframe(
                zoom=mpmath.nstr(zoom, 20),
                center_re=mpmath.nstr(cre, digits - 2),
                center_im=mpmath.nstr(cim, digits - 2),
                interior_fraction=i0,
                edge=e0,
            )
        )

        level = 0
        while zoom < z1 and level < max_levels:
            level += 1
            next_zoom = zoom * factor
            if next_zoom > z1:
                next_zoom = z1
            half_h = mpmath.mpf(3) / (2 * zoom)
            half_w = half_h * aspect
            best: tuple[float, object, object, float, float] | None = None
            for oy in offsets:
                for ox in offsets:
                    ncre = cre + half_w * ox
                    ncim = cim + half_h * oy
                    cre_s = mpmath.nstr(ncre, digits - 2)
                    cim_s = mpmath.nstr(ncim, digits - 2)
                    zoom_s = mpmath.nstr(next_zoom, 20)
                    interior, edge, glitched = _evaluate_probe(
                        kernel, cre_s, cim_s, zoom_s, probe_width, probe_height,
                        _probe_iters_for(next_zoom),
                    )
                    s = _score(interior, edge, glitched)
                    if best is None or s > best[0]:
                        best = (s, ncre, ncim, interior, edge)
            if best is not None and best[0] > 0.0:
                cre = best[1]  # type: ignore[assignment]
                cim = best[2]  # type: ignore[assignment]
                interior, edge = best[3], best[4]
            else:
                interior, edge = 0.0, 0.0
            zoom = next_zoom
            keyframes.append(
                DiveKeyframe(
                    zoom=mpmath.nstr(zoom, 20),
                    center_re=mpmath.nstr(cre, digits - 2),
                    center_im=mpmath.nstr(cim, digits - 2),
                    interior_fraction=interior,
                    edge=edge,
                )
            )
        return keyframes
