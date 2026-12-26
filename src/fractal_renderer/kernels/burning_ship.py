"""Burning Ship kernel: z -> (|Re z| + i|Im z|)^2 + c."""

from __future__ import annotations

from ..coloring import PixelStats
from . import _F_BURNING_SHIP, _iterate_point, _run_grid

__all__ = ["burning_ship_grid", "BurningShipKernel"]


def burning_ship_grid(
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
) -> None:
    """Direct numba grid kernel for the Burning Ship fractal.

    Full-abs iteration: ``z_{n+1} = (|Re z_n| + i|Im z_n|)^2 + c``.  Note the
    dynamics are not conjugate-symmetric, so the rendered ship is asymmetric.
    """
    _run_grid(
        _F_BURNING_SHIP,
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
    )


class BurningShipKernel:
    """Pure float64 ``Kernel`` implementation of the Burning Ship formula."""

    name = "burning_ship"

    def iterate(
        self,
        cr: float,
        ci: float,
        max_iter: int,
        bailout: float,
        stats_needed: set[str],
    ) -> PixelStats:
        res = _iterate_point(
            _F_BURNING_SHIP,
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
            2,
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
