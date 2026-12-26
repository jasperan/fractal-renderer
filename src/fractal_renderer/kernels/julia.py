"""Julia set kernel: z -> z^p + c0 (default p=2)."""

from __future__ import annotations

from ..coloring import PixelStats
from . import _F_JULIA, _iterate_point, _run_grid

__all__ = ["julia_grid", "JuliaKernel"]


def julia_grid(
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
    c_re: float = 0.0,
    c_im: float = 0.0,
    power: int = 2,
) -> None:
    """Direct numba grid kernel for the Julia set with parameter ``c0``.

    ``cr``/``ci`` are the starting points ``z_0``.
    """
    _run_grid(
        _F_JULIA,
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
        c_re=c_re,
        c_im=c_im,
        power=power,
    )


class JuliaKernel:
    """Pure float64 ``Kernel`` implementation for z -> z^p + c0."""

    name = "julia"

    def __init__(self, c_re: float = 0.355, c_im: float = 0.355, power: int = 2) -> None:
        self.c_re = float(c_re)
        self.c_im = float(c_im)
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
            _F_JULIA,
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
            self.c_re,
            self.c_im,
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
