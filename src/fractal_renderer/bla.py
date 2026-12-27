"""Bivariate linear approximation (BLA): skipping iterations at depth.

Next to a reference orbit ``Z`` the pixel difference obeys
``d' = p Z^(p-1) d + dc + O(d^2)``.  While ``|d|`` is below a small fraction of
``|Z|`` the quadratic term is lost in float64 anyway and the step is linear,
``d' = A d + B dc``.  Linear steps compose, so level ``l`` of the table stores
the composition of ``2^l`` consecutive steps with the largest ``|d|`` for which
all of them stay linear.

``dz/dc`` obeys the same recurrence with ``dc`` replaced by 1, so one ``(A, B)``
pair advances both the value and its derivative.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numba
import numpy as np

from .kernels import (
    _STRIPE_RING,
    _de_normal_nb,
    _smooth_nb,
    _stripe_finish_nb,
)

__all__ = ["BlaTable", "skip_tolerance", "build_bla", "bla_core", "build_ship_bla", "ship_core"]

# Relative size of the dropped quadratic term.  On the deep test views
# 2^-40 shifts no sample by more than 2e-6 pixels; 2^-32 is up to a third faster
# but reaches 2e-3 and visibly changes escape counts in chaotic regions.
BLA_EPS = 2.0**-40




def skip_tolerance(power: int, has_stripe: bool) -> float:
    """Largest |d / Z| to skip at.

    The stripe average needs the last values before escape one by one.  A step
    multiplies d by at most ``p 2^(p-1)`` inside the escape radius, so stopping
    that many factors early leaves the whole window to single steps.
    """
    if not has_stripe:
        return BLA_EPS
    return min(BLA_EPS, float(power * 2 ** (power - 1)) ** -_STRIPE_RING)


# A reference that escapes ends at most this many steps after its pixels do, and
# the stripe average needs their last values one by one.
_TAIL = _STRIPE_RING + 8


@numba.njit(cache=True, inline="always")
def _skippable(m, zr, zi, n_crit, escape):
    """Whether reference step ``m`` may be part of a skip.

    A skip must not leave a segment, land outside the escape radius (it would
    jump over an escape or a rebase) or reach into the tail.
    """
    end = n_crit if m < n_crit else zr.size
    return m + 1 + _TAIL < end and math.hypot(zr[m + 1], zi[m + 1]) < escape


class BlaTable(NamedTuple):
    # (M, 5): A.re, A.im, B.re, B.im, radius; Burning Ship (M, 9): A and B as
    # row-major 2x2 matrices, radius
    coef: np.ndarray
    offset: np.ndarray  # first row of each level; last entry is M
    abs_sum: np.ndarray  # prefix sums of |Z|, for the interior average


@numba.njit(cache=True)
def _build(zr, zi, n_crit, power, has_c, dc_max, escape, eps, coef, offset):
    for k in range(offset[1]):
        m = k + 1  # step k advances reference index m -> m + 1
        ar = 1.0
        ai = 0.0
        for _ in range(power - 1):
            ar, ai = ar * zr[m] - ai * zi[m], ar * zi[m] + ai * zr[m]
        coef[k, 0] = power * ar
        coef[k, 1] = power * ai
        coef[k, 2] = 1.0 if has_c else 0.0
        coef[k, 3] = 0.0
        inside = _skippable(m, zr, zi, n_crit, escape)
        coef[k, 4] = 2.0 * eps * math.hypot(zr[m], zi[m]) / (power - 1) if inside else 0.0
    for level in range(1, offset.size - 1):
        src = offset[level - 1]
        dst = offset[level]
        for k in range(offset[level + 1] - dst):
            x = src + 2 * k
            y = x + 1
            axr, axi, bxr, bxi, rx = (
                coef[x, 0], coef[x, 1], coef[x, 2], coef[x, 3], coef[x, 4]
            )
            ayr, ayi, byr, byi, ry = (
                coef[y, 0], coef[y, 1], coef[y, 2], coef[y, 3], coef[y, 4]
            )
            o = dst + k
            coef[o, 0] = ayr * axr - ayi * axi
            coef[o, 1] = ayr * axi + ayi * axr
            coef[o, 2] = ayr * bxr - ayi * bxi + byr
            coef[o, 3] = ayr * bxi + ayi * bxr + byi
            a = math.hypot(axr, axi)
            r = (ry - math.hypot(bxr, bxi) * dc_max) / a if a > 0.0 else 0.0
            coef[o, 4] = max(0.0, min(rx, r))


def _level_offsets(n_ref: int) -> np.ndarray:
    count = max(0, n_ref - 2)
    offset = [0]
    while count > 0:
        offset.append(offset[-1] + count)
        count >>= 1
    return np.array(offset, dtype=np.int64)


def build_bla(
    zr: np.ndarray, zi: np.ndarray, n_crit: int, power: int, has_c: bool, dc_max: float,
    bailout: float, eps: float = BLA_EPS,
) -> BlaTable:
    """Build the skip table for a reference orbit (see :class:`BlaTable`)."""
    escape = 0.99 * min(2.0, math.sqrt(bailout))
    offsets = _level_offsets(zr.size)
    coef = np.empty((offsets[-1], 5))
    if offsets.size > 1:
        _build(zr, zi, n_crit, power, has_c, dc_max, escape, eps, coef, offsets)
    return BlaTable(coef, offsets, np.cumsum(np.hypot(zr, zi)))


@numba.njit(cache=True, inline="always")
def _shorter_nb(ar, ai, br, bi):
    """``|a| < |b|``, also where the squares would underflow."""
    a = ar * ar + ai * ai
    if a > 1e-200:
        return a < br * br + bi * bi
    return math.hypot(ar, ai) < math.hypot(br, bi)


@numba.njit(cache=True)
def _bla_pixel(
    i, ring,
    has_c, zr_ref, zi_ref, n_crit, start, coef, offset, abs_sum, dc_r, dc_i,
    max_iter, bailout, power, pixel_scale, stripe_freq, stripe_width,
    it, smooth, stripe, de, nx, ny, iavg,
):
    """Iterate pixel ``i``.  ``ring`` is scratch for the stripe window.

    No allocation and no threads in here: the GPU backend compiles it as is.
    """
    n_ref = zr_ref.size
    n_levels = offset.size - 1
    has_stripe = stripe.size > 0
    has_grad = de.size > 0 or nx.size > 0
    has_iavg = iavg.size > 0
    p = power
    ring_n = 0
    x = dc_r[i] if has_c else 0.0
    y = dc_i[i] if has_c else 0.0
    dr = 0.0 if has_c else dc_r[i]
    di = 0.0 if has_c else dc_i[i]
    # Derivative in units of one pixel: stays near 1 at any depth.
    inject = pixel_scale if has_c else 0.0
    jr = 0.0 if has_c else pixel_scale
    ji = 0.0
    m = start
    fr = zr_ref[m] + dr
    fi = zi_ref[m] + di
    sum_abs = 0.0
    iters = 0
    escaped = False
    while iters < max_iter:
        # Largest aligned skip whose radius covers the current delta.
        best = -1
        row = 0
        if m > 0 and n_levels > 0:
            size = abs(dr) + abs(di)
            k = m - 1
            level = 0
            while (
                level < n_levels
                and k < offset[level + 1] - offset[level]
                and size < coef[offset[level] + k, 4]
                and iters + (1 << level) <= max_iter
            ):
                best = level
                row = offset[level] + k
                if k & 1:
                    break
                k >>= 1
                level += 1
        if best > 0:
            ar = coef[row, 0]
            ai = coef[row, 1]
            br = coef[row, 2]
            bi = coef[row, 3]
            dr, di = (
                ar * dr - ai * di + br * x - bi * y,
                ar * di + ai * dr + br * y + bi * x,
            )
            jr, ji = (
                ar * jr - ai * ji + br * inject,
                ar * ji + ai * jr + bi * inject,
            )
            step = 1 << best
            if has_iavg:
                sum_abs += abs_sum[m + step] - abs_sum[m]
            m += step
            iters += step
            ring_n = 0
            fr = zr_ref[m] + dr
            fi = zi_ref[m] + di
        else:
            Zr = zr_ref[m]
            Zi = zi_ref[m]
            if p == 2:
                if has_grad:
                    jr, ji = (
                        2.0 * (fr * jr - fi * ji) + inject,
                        2.0 * (fr * ji + fi * jr),
                    )
                ar = 2.0 * Zr + dr
                ai = 2.0 * Zi + di
            else:
                # f^p - Z^p = d * sum_k f^k Z^(p-1-k)
                ar = 1.0
                ai = 0.0
                qr = 1.0
                qi = 0.0
                for _ in range(p - 1):
                    qr, qi = qr * fr - qi * fi, qr * fi + qi * fr
                    ar, ai = ar * Zr - ai * Zi + qr, ar * Zi + ai * Zr + qi
                if has_grad:
                    jr, ji = (
                        p * (qr * jr - qi * ji) + inject,
                        p * (qr * ji + qi * jr),
                    )
            dr, di = ar * dr - ai * di + x, ar * di + ai * dr + y
            m += 1
            iters += 1
            fr = zr_ref[m] + dr
            fi = zi_ref[m] + di
            if has_stripe:
                ring[ring_n % _STRIPE_RING, 0] = fr
                ring[ring_n % _STRIPE_RING, 1] = fi
                ring_n += 1
            r2 = fr * fr + fi * fi
            if has_iavg:
                sum_abs += math.sqrt(r2)
            if r2 > bailout:
                escaped = True
                break
        if (
            _shorter_nb(fr, fi, dr, di)
            or m == n_ref - 1
            or m == n_crit - 1
        ):
            dr = fr
            di = fi
            m = 0

    if escaped:
        it[i] = iters
        smooth[i] = _smooth_nb(iters, fr, fi, bailout, p)
        if has_grad:
            r = math.hypot(fr, fi)
            d, ux, uy = _de_normal_nb(
                r, (fr * jr + fi * ji) / r, (fi * jr - fr * ji) / r
            )
            if de.size:
                de[i] = d
            if nx.size:
                nx[i] = ux
                ny[i] = uy
        if has_stripe:
            stripe[i] = _stripe_finish_nb(
                ring, ring_n, stripe_freq, stripe_width, smooth[i] - iters, p
            )
    else:
        it[i] = -1
        if has_iavg and iters > 0:
            iavg[i] = sum_abs / (iters * 2.0)


@numba.njit(parallel=True, cache=True)
def bla_core(
    has_c, zr_ref, zi_ref, n_crit, start, coef, offset, abs_sum, dc_r, dc_i,
    max_iter, bailout, power, pixel_scale, stripe_freq, stripe_width,
    it, smooth, stripe, de, nx, ny, iavg,
):
    """Delta iteration with skips for ``z^p + c``.  Empty outputs are skipped."""
    for i in numba.prange(dc_r.size):
        ring = np.empty((_STRIPE_RING if stripe.size > 0 else 0, 2))
        _bla_pixel(
            i, ring,
            has_c, zr_ref, zi_ref, n_crit, start, coef, offset, abs_sum, dc_r, dc_i,
            max_iter, bailout, power, pixel_scale, stripe_freq, stripe_width,
            it, smooth, stripe, de, nx, ny, iavg,
        )


# ---------------------------------------------------------------------------
# Burning Ship
# ---------------------------------------------------------------------------
#
# One step folds both coordinates and then squares: a reflection followed by a
# complex multiplication.  While the difference is too small to carry either
# coordinate across zero the fold is the reference's own, and the step is linear
# with the same relative error |d| / 2|Z| as for z^2 + c.  Reflections do not
# commute with multiplications, so the coefficients are real 2x2 matrices.


@numba.njit(cache=True, inline="always")
def _diffabs_nb(a, b):
    """``|a + b| - |a|`` without subtracting nearly equal numbers."""
    if a >= 0.0:
        return b if a + b >= 0.0 else -(2.0 * a + b)
    return -b if a + b < 0.0 else 2.0 * a + b


@numba.njit(cache=True, inline="always")
def _ship_step_nb(Zr, Zi, dr, di, x, y):
    """Advance the difference ``d`` from ``Z`` by one Burning Ship step."""
    u = _diffabs_nb(Zr, dr)
    v = _diffabs_nb(Zi, di)
    return (
        (2.0 * Zr + dr) * dr - (2.0 * Zi + di) * di + x,
        2.0 * (abs(Zr) * v + u * abs(Zi) + u * v) + y,
    )


@numba.njit(cache=True, inline="always")
def _ship_jacobian_nb(fr, fi, jxx, jxy, jyx, jyy, inject):
    """Chain rule for one Burning Ship step at the full value ``f``."""
    s = 2.0 if (fr >= 0.0) == (fi >= 0.0) else -2.0
    a = 2.0 * fr
    b = -2.0 * fi
    c = s * fi
    d = s * fr
    return (
        a * jxx + b * jyx + inject,
        a * jxy + b * jyy,
        c * jxx + d * jyx,
        c * jxy + d * jyy + inject,
    )


@numba.njit(cache=True)
def _build_ship(zr, zi, n_crit, dc_max, escape, eps, coef, offset):
    for k in range(offset[1]):
        m = k + 1
        s = 2.0 if (zr[m] >= 0.0) == (zi[m] >= 0.0) else -2.0
        coef[k, 0] = 2.0 * zr[m]
        coef[k, 1] = -2.0 * zi[m]
        coef[k, 2] = s * zi[m]
        coef[k, 3] = s * zr[m]
        coef[k, 4] = 1.0
        coef[k, 5] = 0.0
        coef[k, 6] = 0.0
        coef[k, 7] = 1.0
        inside = _skippable(m, zr, zi, n_crit, escape)
        coef[k, 8] = (
            min(2.0 * eps * math.hypot(zr[m], zi[m]), abs(zr[m]), abs(zi[m])) if inside else 0.0
        )
    for level in range(1, offset.size - 1):
        src = offset[level - 1]
        dst = offset[level]
        for k in range(offset[level + 1] - dst):
            x = coef[src + 2 * k]
            y = coef[src + 2 * k + 1]
            o = coef[dst + k]
            for part in (0, 4):
                o[part] = y[0] * x[part] + y[1] * x[part + 2]
                o[part + 1] = y[0] * x[part + 1] + y[1] * x[part + 3]
                o[part + 2] = y[2] * x[part] + y[3] * x[part + 2]
                o[part + 3] = y[2] * x[part + 1] + y[3] * x[part + 3]
            for j in range(4, 8):
                o[j] += y[j]
            a = math.hypot(x[0], x[2])  # exact: A is a scaled rotation or reflection
            b = math.sqrt(x[4] ** 2 + x[5] ** 2 + x[6] ** 2 + x[7] ** 2)
            r = (y[8] - b * dc_max) / a if a > 0.0 else 0.0
            o[8] = max(0.0, min(x[8], r))


def build_ship_bla(
    zr: np.ndarray, zi: np.ndarray, n_crit: int, dc_max: float, bailout: float,
    eps: float = BLA_EPS,
) -> BlaTable:
    """Skip table for a Burning Ship reference orbit."""
    escape = 0.99 * min(2.0, math.sqrt(bailout))
    offsets = _level_offsets(zr.size)
    coef = np.empty((offsets[-1], 9))
    if offsets.size > 1:
        _build_ship(zr, zi, n_crit, dc_max, escape, eps, coef, offsets)
    return BlaTable(coef, offsets, np.cumsum(np.hypot(zr, zi)))


@numba.njit(cache=True)
def _ship_pixel(
    i, ring,
    zr_ref, zi_ref, n_crit, start, coef, offset, abs_sum, dc_r, dc_i,
    max_iter, bailout, pixel_scale, stripe_freq, stripe_width,
    it, smooth, stripe, de, nx, ny, iavg,
):
    """:func:`_bla_pixel` for the Burning Ship."""
    n_ref = zr_ref.size
    n_levels = offset.size - 1
    has_stripe = stripe.size > 0
    has_grad = de.size > 0 or nx.size > 0
    has_iavg = iavg.size > 0
    ring_n = 0
    x = dc_r[i]
    y = dc_i[i]
    dr = 0.0
    di = 0.0
    jxx = 0.0
    jxy = 0.0
    jyx = 0.0
    jyy = 0.0
    m = start
    fr = zr_ref[m]
    fi = zi_ref[m]
    sum_abs = 0.0
    iters = 0
    escaped = False
    while iters < max_iter:
        best = -1
        row = 0
        if m > 0 and n_levels > 0:
            size = abs(dr) + abs(di)
            k = m - 1
            level = 0
            while (
                level < n_levels
                and k < offset[level + 1] - offset[level]
                and size < coef[offset[level] + k, 8]
                and iters + (1 << level) <= max_iter
            ):
                best = level
                row = offset[level] + k
                if k & 1:
                    break
                k >>= 1
                level += 1
        if best > 0:
            a = coef[row, 0]
            b = coef[row, 1]
            c = coef[row, 2]
            d = coef[row, 3]
            dr, di = (
                a * dr + b * di + coef[row, 4] * x + coef[row, 5] * y,
                c * dr + d * di + coef[row, 6] * x + coef[row, 7] * y,
            )
            jxx, jxy, jyx, jyy = (
                a * jxx + b * jyx + coef[row, 4] * pixel_scale,
                a * jxy + b * jyy + coef[row, 5] * pixel_scale,
                c * jxx + d * jyx + coef[row, 6] * pixel_scale,
                c * jxy + d * jyy + coef[row, 7] * pixel_scale,
            )
            step = 1 << best
            if has_iavg:
                sum_abs += abs_sum[m + step] - abs_sum[m]
            m += step
            iters += step
            ring_n = 0
            fr = zr_ref[m] + dr
            fi = zi_ref[m] + di
        else:
            if has_grad:
                jxx, jxy, jyx, jyy = _ship_jacobian_nb(
                    fr, fi, jxx, jxy, jyx, jyy, pixel_scale
                )
            dr, di = _ship_step_nb(zr_ref[m], zi_ref[m], dr, di, x, y)
            m += 1
            iters += 1
            fr = zr_ref[m] + dr
            fi = zi_ref[m] + di
            if has_stripe:
                ring[ring_n % _STRIPE_RING, 0] = fr
                ring[ring_n % _STRIPE_RING, 1] = fi
                ring_n += 1
            r2 = fr * fr + fi * fi
            if has_iavg:
                sum_abs += math.sqrt(r2)
            if r2 > bailout:
                escaped = True
                break
        if _shorter_nb(fr, fi, dr, di) or m == n_ref - 1 or m == n_crit - 1:
            dr = fr
            di = fi
            m = 0

    if escaped:
        it[i] = iters
        smooth[i] = _smooth_nb(iters, fr, fi, bailout, 2)
        if has_grad:
            r = math.hypot(fr, fi)
            dist, ux, uy = _de_normal_nb(
                r, (fr * jxx + fi * jyx) / r, (fr * jxy + fi * jyy) / r
            )
            if de.size:
                de[i] = dist
            if nx.size:
                nx[i] = ux
                ny[i] = uy
        if has_stripe:
            stripe[i] = _stripe_finish_nb(
                ring, ring_n, stripe_freq, stripe_width, smooth[i] - iters, 2
            )
    else:
        it[i] = -1
        if has_iavg and iters > 0:
            iavg[i] = sum_abs / (iters * 2.0)


@numba.njit(parallel=True, cache=True)
def ship_core(
    zr_ref, zi_ref, n_crit, start, coef, offset, abs_sum, dc_r, dc_i,
    max_iter, bailout, pixel_scale, stripe_freq, stripe_width,
    it, smooth, stripe, de, nx, ny, iavg,
):
    """Delta iteration with skips for the Burning Ship.  Empty outputs are skipped."""
    for i in numba.prange(dc_r.size):
        ring = np.empty((_STRIPE_RING if stripe.size > 0 else 0, 2))
        _ship_pixel(
            i, ring,
            zr_ref, zi_ref, n_crit, start, coef, offset, abs_sum, dc_r, dc_i,
            max_iter, bailout, pixel_scale, stripe_freq, stripe_width,
            it, smooth, stripe, de, nx, ny, iavg,
        )
