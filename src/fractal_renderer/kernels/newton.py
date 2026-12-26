"""Newton kernel: z -> z - (z^p - 1) / (p z^(p-1))."""

from __future__ import annotations

from ..coloring import PixelStats
from . import _F_NEWTON, _iterate_point, _run_grid

__all__ = ["newton_grid", "NewtonKernel"]


def newton_grid(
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
    newton_root: int = 0,
) -> None:
    """Direct numba grid kernel for Newton's method on ``z^p - 1 = 0``.

    Pixels converging to root ``newton_root % power`` (roots are the ``p``-th
    roots of unity ordered by angle) are reported as escaped with iteration
    count = number of Newton steps; other pixels are interior (``-1``).
    ``bailout`` is unused by Newton (kept for signature uniformity).
    """
    _run_grid(
        _F_NEWTON,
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
        newton_root=newton_root,
    )


class NewtonKernel:
    """Pure float64 ``Kernel`` implementation of Newton's method on z^p - 1."""

    name = "newton"

    def __init__(self, power: int = 2, newton_root: int = 0) -> None:
        self.power = int(power)
        self.newton_root = int(newton_root)

    def iterate(
        self,
        cr: float,
        ci: float,
        max_iter: int,
        bailout: float,
        stats_needed: set[str],
    ) -> PixelStats:
        res = _iterate_point(
            _F_NEWTON,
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
            self.newton_root,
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
