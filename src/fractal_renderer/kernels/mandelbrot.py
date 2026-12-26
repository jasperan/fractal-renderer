"""Mandelbrot set kernel: z -> z^p + c (default p=2)."""

from __future__ import annotations

from ..coloring import PixelStats
from . import _F_MANDELBROT, _iterate_point, _run_grid

__all__ = ["mandelbrot_grid", "MandelbrotKernel"]


def mandelbrot_grid(
    cr,
    ci,
    max_iter: int,
    bailout: float,
    stats: dict,
    stripe_freq: float = 5.0,
    stripe_width: float = 0.0,
    trap_shape="circle",
    trap_size: float = 1.0,
    pixel_scale: float = 0.0,
    power: int = 2,
) -> None:
    """Direct numba grid kernel for the Mandelbrot set.

    Fills ``stats`` in place; missing ``"iterations"``/``"smooth"`` are
    allocated.  See ``fractal_renderer.kernels`` for the coordinate and stat
    conventions.
    """
    _run_grid(
        _F_MANDELBROT,
        cr,
        ci,
        max_iter,
        bailout,
        stats,
        stripe_freq=stripe_freq,
        stripe_width=stripe_width,
        trap_shape=trap_shape,
        trap_size=trap_size,
        pixel_scale=pixel_scale,
        power=power,
    )


class MandelbrotKernel:
    """Pure float64 ``Kernel`` implementation for z -> z^p + c."""

    name = "mandelbrot"

    def __init__(self, power: int = 2) -> None:
        self.power = int(power)

    def iterate(
        self,
        cr: float,
        ci: float,
        max_iter: int,
        bailout: float,
        stats_needed: set[str],
    ) -> PixelStats:
        res = _iterate_point(
            _F_MANDELBROT,
            float(cr),
            float(ci),
            int(max_iter),
            float(bailout),
            1 if "stripe" in stats_needed else 0,
            1 if "trap" in stats_needed else 0,
            1 if "de" in stats_needed else 0,
            1 if "interior_avg" in stats_needed else 0,
            1 if "z_re" in stats_needed else 0,
            1 if "z_im" in stats_needed else 0,
            5.0,
            0.0,
            1,
            1.0,
            0.0,
            0.0,
            0.0,
            self.power,
            0,
        )
        return PixelStats(
            iterations=int(res[0]),
            smooth=float(res[1]),
            z_re=float(res[2]),
            z_im=float(res[3]),
            stripe=float(res[4]),
            trap=float(res[5]),
            de=float(res[6]),
            interior_avg=float(res[7]),
        )
