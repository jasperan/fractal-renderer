"""Find the minibrot hidden in a Mandelbrot view.

Every view that touches the boundary contains small copies of the whole set.
The largest is centered on a *nucleus*: a ``c`` whose critical orbit is exactly
periodic.  Three steps find it:

1. **Period**: iterate the whole view as a disc.  The first iteration at which
   the disc contains 0 is the lowest period of any nucleus inside.
2. **Center**: Newton's method on ``z_p(c) = 0`` in fixed-point arithmetic.
3. **Size**: from the derivative along the cycle, so the view can be framed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mpmath

from .precision import coordinate_precision, needed_precision, to_mpf, to_mpf_at
from .config import ViewConfig

__all__ = ["LocateError", "Minibrot", "find_minibrot", "find_period"]


class LocateError(RuntimeError):
    """Raised when no nucleus can be found in the requested view."""


@dataclass(frozen=True)
class Minibrot:
    period: int
    center_re: str
    center_im: str
    size: str  # scale relative to the full set (1 = the main set)

    def zoom_for(self, depth: float = 1.0) -> str:
        """Zoom that frames this copy.

        ``depth`` is the fraction of the way down in log scale.  1 fills the
        frame with the copy; around 0.75 shows the Julia-like ornament that
        surrounds it.
        """
        with mpmath.workdps(20):
            return mpmath.nstr((mpmath.mpf(1) / to_mpf(self.size)) ** mpmath.mpf(depth), 8)


def _fixed(v: mpmath.mpf, bits: int) -> int:
    return mpmath.libmp.to_fixed(v._mpf_, bits)


def find_period(cr: mpmath.mpf, ci: mpmath.mpf, radius: mpmath.mpf, max_period: int, digits: int) -> int:
    """Lowest period of a nucleus within ``radius`` of ``c`` (0 if none).

    Tracks ``z_n(disc)`` as a midpoint and an enclosing radius, both in fixed
    point: at depth the radius is far below any float64.
    """
    bits = int(digits * 3.33) + 64
    one = 1 << bits
    a, b = _fixed(cr, bits), _fixed(ci, bits)
    x = y = 0
    r = 0
    grow = _fixed(radius, bits)
    two = 2 * one

    def size() -> int:
        """|z|, never under by more than 1e-15 of it."""
        mag = math.hypot(x / one, y / one)
        if mag > 1e-100:
            return int(math.ldexp(mag, 60)) << (bits - 60)
        return math.isqrt(x * x + y * y)

    mag = 0
    for n in range(1, max_period + 1):
        r = ((2 * mag + r) * r >> bits) + grow
        x, y = ((x * x - y * y) >> bits) + a, ((x * y) >> (bits - 1)) + b
        mag = size()
        if mag <= r:
            return n
        if mag - r > two:
            return 0  # the whole disc has escaped
    return 0


def _newton(cr, ci, period: int, digits: int, radius: mpmath.mpf):
    """Solve ``z_period(c) = 0`` near ``c``; returns the nucleus as mpf pair."""
    bits = int(digits * 3.33) + 64
    a, b = _fixed(cr, bits), _fixed(ci, bits)
    a0, b0 = a, b
    one = 1 << bits
    tol = 1 << max(8, bits // 8)
    limit = 2 * int(mpmath.ldexp(radius, bits))  # 16:9 frame
    for _ in range(64):
        x = y = u = v = 0
        for _ in range(period):
            u, v = ((x * u - y * v) >> (bits - 1)) + one, (x * v + y * u) >> (bits - 1)
            x, y = ((x * x - y * y) >> bits) + a, ((x * y) >> (bits - 1)) + b
        den = u * u + v * v
        if den == 0:
            break
        da = ((x * u + y * v) << bits) // den
        db = ((y * u - x * v) << bits) // den
        a -= da
        b -= db
        if abs(a - a0) > limit or abs(b - b0) > limit:
            raise LocateError("no minibrot inside this view; move the center closer to the set")
        if abs(da) < tol and abs(db) < tol:
            with mpmath.workprec(bits + 8):
                return mpmath.mpf(a) / one, mpmath.mpf(b) / one
    raise LocateError("Newton iteration did not converge")


def _size(cr, ci, period: int, digits: int) -> mpmath.mpf:
    """Scale of the copy at a nucleus: ``1 / |b l^2|`` along its cycle."""
    bits = int(digits * 3.33) + 64
    one = 1 << bits
    a, b_ = _fixed(cr, bits), _fixed(ci, bits)
    nearly_zero = 1 << (bits // 4)
    x = y = 0
    with mpmath.workdps(20):
        lam = mpmath.mpc(1)
        beta = mpmath.mpc(1)
        for n in range(1, period):
            x, y = ((x * x - y * y) >> bits) + a, ((x * y) >> (bits - 1)) + b_
            if abs(x) + abs(y) < nearly_zero:
                raise LocateError(f"the root found has period {n}, not {period}")
            lam *= mpmath.mpc(2 * x / one, 2 * y / one)
            beta += 1 / lam
        return 1 / abs(beta * lam * lam)


def find_minibrot(
    center_re: str, center_im: str, zoom: str | float, max_period: int = 200_000
) -> Minibrot:
    """Locate the lowest-period minibrot in the view (Mandelbrot, power 2)."""
    digits = coordinate_precision(ViewConfig(center_re=center_re, center_im=center_im, zoom=zoom))
    cr, ci = to_mpf_at(center_re, digits), to_mpf_at(center_im, digits)
    radius = mpmath.mpf(3) / (2 * to_mpf(zoom))
    failure = LocateError("no periodic point in this view: it lies entirely outside the set")
    # The disc test over-estimates, so it can name a nucleus just outside the
    # view that Newton then runs off to.  Tightening the disc skips those.
    for shrink in (1.0, 0.25, 0.0625, 0.015625):
        period = find_period(cr, ci, radius * shrink, max_period, digits)
        if period == 0:
            break
        try:
            return _solve(cr, ci, period, radius, digits)
        except LocateError as e:
            failure = e
    raise failure


def _solve(cr, ci, period: int, radius: mpmath.mpf, digits: int) -> Minibrot:
    """Nucleus and size, at a precision that resolves the copy itself."""
    # A copy is typically the square of the view it sits in; solve for that,
    # then again if it turns out to be smaller still.
    solve = 2 * digits + 10
    while True:
        with mpmath.workdps(solve):
            nr, ni = _newton(cr, ci, period, solve, radius)
            size = _size(nr, ni, period, solve)
        need = needed_precision(1 / size) + 15
        if need <= solve - 10:
            break
        solve = need + 15
    return Minibrot(
        period=period,
        center_re=mpmath.nstr(nr, need, strip_zeros=False),
        center_im=mpmath.nstr(ni, need, strip_zeros=False),
        size=mpmath.nstr(size, 8),
    )
