"""Delta iteration beyond float64's exponent range (zooms past 1e300).

Same algorithm as :mod:`.bla` for ``z^p + c``.  Past 1e308 a pixel offset no
longer fits a float64, and neither do the coefficients of long skips.  Here
those numbers carry an exponent of their own: ``(re, im, e)`` is
``(re + i im) * 2^e``.

That arithmetic is slow, but a difference only stays that small for part of an
orbit.  Every pixel therefore runs in one of two modes: *wide* while its
difference is below ``2^-850``, plain float64 above.  In plain mode ``dc`` is
gone, which is exact as long as it is far below the last bit of the result; the
skip table stores from which ``|d|`` on that holds.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numba
import numpy as np

from .bla import BLA_EPS, _level_offsets, _shorter_nb, _skippable
from .kernels import _STRIPE_RING, _de_normal_nb, _smooth_nb, _stripe_finish_nb

__all__ = ["WideTable", "TinyValues", "TINY_LOG2", "build_wide", "wide_core"]

# Differences below this run in wide mode.
_PLAIN_MIN = 2.0**-850
# References below this are looked up in TinyValues: their squares and products
# with a difference would leave float64.
TINY_LOG2 = -400
_TINY = 2.0**TINY_LOG2
# How far dc has to be below a result (bits) to leave it out.
_NEGLIGIBLE = 70.0
_NEVER = -math.inf


class TinyValues(NamedTuple):
    """Reference values too close to zero for float64, by orbit index."""

    index: np.ndarray
    re: np.ndarray
    im: np.ndarray
    exp: np.ndarray


class WideTable(NamedTuple):
    # (M, 9): A.re, A.im, A.exp, B.re, B.im, B.exp, log2 of the radius, and for
    # plain mode the radius itself and the smallest |d| that hides dc.
    coef: np.ndarray
    offset: np.ndarray
    abs_sum: np.ndarray


@numba.njit(cache=True, inline="always")
def _norm(r, i, e):
    """Bring the larger mantissa to [0.5, 1)."""
    size = max(abs(r), abs(i))
    if size == 0.0:
        return 0.0, 0.0, 0.0
    _, k = math.frexp(size)
    return math.ldexp(r, -k), math.ldexp(i, -k), e + k


@numba.njit(cache=True, inline="always")
def _mul(ar, ai, ae, br, bi, be):
    return _norm(ar * br - ai * bi, ar * bi + ai * br, ae + be)


@numba.njit(cache=True, inline="always")
def _add(ar, ai, ae, br, bi, be):
    if ar == 0.0 and ai == 0.0:
        return br, bi, be
    if br == 0.0 and bi == 0.0:
        return ar, ai, ae
    if ae < be:
        ar, ai, ae, br, bi, be = br, bi, be, ar, ai, ae
    gap = be - ae
    if gap < -120.0:
        return ar, ai, ae
    k = int(gap)
    return _norm(ar + math.ldexp(br, k), ai + math.ldexp(bi, k), ae)


@numba.njit(cache=True, inline="always")
def _log2_abs(r, i, e):
    size = math.hypot(r, i)
    return math.log2(size) + e if size > 0.0 else _NEVER


@numba.njit(cache=True, inline="always")
def _plain(r, i, e):
    """As float64; too small becomes 0."""
    k = int(max(e, -2000.0))
    return math.ldexp(r, k), math.ldexp(i, k)


@numba.njit(cache=True)
def _reference(m, zr_ref, zi_ref, t_index, t_re, t_im, t_exp):
    """Reference value ``m`` with an exponent."""
    if max(abs(zr_ref[m]), abs(zi_ref[m])) < _TINY:
        k = np.searchsorted(t_index, m)
        return t_re[k], t_im[k], t_exp[k]
    return _norm(zr_ref[m], zi_ref[m], 0.0)


@numba.njit(cache=True)
def _build(zr, zi, t_index, t_re, t_im, t_exp, n_crit, power, has_c, dc_log2, escape, eps, coef, offset):
    for k in range(offset[1]):
        m = k + 1
        r, i, e = _reference(m, zr, zi, t_index, t_re, t_im, t_exp)
        size = _log2_abs(r, i, e)
        ar, ai, ae = float(power), 0.0, 0.0
        for _ in range(power - 1):
            ar, ai, ae = _mul(ar, ai, ae, r, i, e)
        coef[k, 0], coef[k, 1], coef[k, 2] = ar, ai, ae
        coef[k, 3], coef[k, 4], coef[k, 5] = (1.0 if has_c else 0.0), 0.0, 0.0
        inside = _skippable(m, zr, zi, n_crit, escape)
        coef[k, 6] = math.log2(2.0 * eps / (power - 1)) + size if inside else _NEVER
    for level in range(1, offset.size - 1):
        src = offset[level - 1]
        dst = offset[level]
        for k in range(offset[level + 1] - dst):
            x = coef[src + 2 * k]
            y = coef[src + 2 * k + 1]
            o = coef[dst + k]
            o[0], o[1], o[2] = _mul(x[0], x[1], x[2], y[0], y[1], y[2])
            br, bi, be = _mul(x[3], x[4], x[5], y[0], y[1], y[2])
            o[3], o[4], o[5] = _add(br, bi, be, y[3], y[4], y[5])
            shift = _log2_abs(x[3], x[4], x[5]) + dc_log2
            grow = _log2_abs(x[0], x[1], x[2])
            r = _NEVER
            if grow > _NEVER and shift < y[6]:
                r = y[6] + math.log2(1.0 - 2.0 ** (shift - y[6])) - grow
            o[6] = min(x[6], r)
    for k in range(coef.shape[0]):
        c = coef[k]
        a = _log2_abs(c[0], c[1], c[2])
        c[7] = 0.0
        c[8] = math.inf
        if abs(a) < 900.0 and c[6] > -850.0:
            c[7] = 2.0 ** min(c[6], 0.0)
            b = _log2_abs(c[3], c[4], c[5])
            least = b + dc_log2 - a + _NEGLIGIBLE if b > _NEVER else _NEVER
            c[8] = 2.0 ** max(least, -1000.0)


def build_wide(
    zr: np.ndarray, zi: np.ndarray, tiny: TinyValues, n_crit: int, power: int, has_c: bool,
    dc_log2: float, bailout: float, eps: float = BLA_EPS,
) -> WideTable:
    """Skip table for a reference orbit; ``dc_log2`` bounds ``log2 |dc|``."""
    escape = 0.99 * min(2.0, math.sqrt(bailout))
    offsets = _level_offsets(zr.size)
    coef = np.empty((offsets[-1], 9))
    if offsets.size > 1:
        _build(zr, zi, *tiny, n_crit, power, has_c, dc_log2, escape, eps, coef, offsets)
    return WideTable(coef, offsets, np.cumsum(np.hypot(zr, zi)))


@numba.njit(cache=True)
def _wide_pixel(
    i, ring,
    has_c, zr_ref, zi_ref, t_index, t_re, t_im, t_exp, n_crit, start, coef, offset, abs_sum,
    dc_r, dc_i, unit, max_iter, bailout, power, pixel_scale, stripe_freq, stripe_width,
    it, smooth, stripe, de, nx, ny, iavg,
):
    n_ref = zr_ref.size
    n_levels = offset.size - 1
    has_stripe = stripe.size > 0
    has_iavg = iavg.size > 0
    p = power
    ring_n = 0
    xr, xi, xe = _norm(dc_r[i], dc_i[i], unit)
    sr, si, se = _norm(pixel_scale, 0.0, unit)  # one pixel
    # Difference and its derivative per pixel: wide (w*, v*) or plain (d*, j*).
    if has_c:
        wr, wi, we = 0.0, 0.0, 0.0
        vr, vi, ve = 0.0, 0.0, 0.0
    else:
        wr, wi, we = xr, xi, xe
        vr, vi, ve = sr, si, se
    dr = 0.0
    di = 0.0
    jr = 0.0
    ji = 0.0
    wide = True
    m = start
    fr = zr_ref[m]
    fi = zi_ref[m]
    sum_abs = 0.0
    iters = 0
    escaped = False
    while iters < max_iter:
        # Find the longest usable skip.
        best = -1
        row = 0
        if m > 0:
            size = _log2_abs(wr, wi, we) + 0.5 if wide else abs(dr) + abs(di)
            k = m - 1
            level = 0
            while (
                level < n_levels
                and k < offset[level + 1] - offset[level]
                and iters + (1 << level) <= max_iter
            ):
                at = offset[level] + k
                if wide:
                    if size >= coef[at, 6]:
                        break
                    best = level
                    row = at
                else:
                    if size >= coef[at, 7]:
                        break
                    if size > coef[at, 8]:
                        best = level
                        row = at
                if k & 1:
                    break
                k >>= 1
                level += 1

        step = 1
        if wide:
            if best >= 0:
                a = coef[row]
                wr, wi, we = _mul(wr, wi, we, a[0], a[1], a[2])
                vr, vi, ve = _mul(vr, vi, ve, a[0], a[1], a[2])
                if has_c:
                    br, bi, be = _mul(xr, xi, xe, a[3], a[4], a[5])
                    wr, wi, we = _add(wr, wi, we, br, bi, be)
                    br, bi, be = _mul(sr, si, se, a[3], a[4], a[5])
                    vr, vi, ve = _add(vr, vi, ve, br, bi, be)
                step = 1 << best
            else:
                # f^p - Z^p = d * sum_k f^k Z^(p-1-k)
                r, q, e = _reference(m, zr_ref, zi_ref, t_index, t_re, t_im, t_exp)
                gr, gi, ge = _add(r, q, e, wr, wi, we)
                ar, ai, ae = 1.0, 0.0, 0.0
                pr, pi, pe = 1.0, 0.0, 0.0
                for _ in range(p - 1):
                    pr, pi, pe = _mul(pr, pi, pe, gr, gi, ge)
                    ar, ai, ae = _mul(ar, ai, ae, r, q, e)
                    ar, ai, ae = _add(ar, ai, ae, pr, pi, pe)
                wr, wi, we = _mul(wr, wi, we, ar, ai, ae)
                vr, vi, ve = _mul(vr, vi, ve, p * pr, p * pi, pe)
                if has_c:
                    wr, wi, we = _add(wr, wi, we, xr, xi, xe)
                    vr, vi, ve = _add(vr, vi, ve, sr, si, se)
        else:
            if best > 0:
                k = int(coef[row, 2])
                ar = math.ldexp(coef[row, 0], k)
                ai = math.ldexp(coef[row, 1], k)
                br = ar
                bi = ai
                step = 1 << best
            else:
                Zr = zr_ref[m]
                Zi = zi_ref[m]
                ar = 1.0
                ai = 0.0
                br = 1.0
                bi = 0.0
                for _ in range(p - 1):
                    br, bi = br * fr - bi * fi, br * fi + bi * fr
                    ar, ai = ar * Zr - ai * Zi + br, ar * Zi + ai * Zr + bi
                br *= p
                bi *= p
            nr = ar * dr - ai * di
            ni = ar * di + ai * dr
            if max(abs(nr), abs(ni)) < _PLAIN_MIN:
                # Too small for float64: take this step again in wide mode.
                wide = True
                wr, wi, we = _norm(dr, di, 0.0)
                vr, vi, ve = _norm(jr, ji, 0.0)
                continue
            dr = nr
            di = ni
            jr, ji = br * jr - bi * ji, br * ji + bi * jr

        if has_iavg and step > 1:
            sum_abs += abs_sum[m + step] - abs_sum[m]
        m += step
        iters += step
        fr = zr_ref[m]
        fi = zi_ref[m]
        if not wide:
            fr += dr
            fi += di
        elif max(abs(fr), abs(fi)) < _TINY:
            # Only next to a tiny reference value can a wide difference matter.
            r, q, e = _reference(m, zr_ref, zi_ref, t_index, t_re, t_im, t_exp)
            gr, gi, ge = _add(r, q, e, wr, wi, we)
            fr, fi = _plain(gr, gi, ge)
            if _log2_abs(gr, gi, ge) < _log2_abs(wr, wi, we):
                wr, wi, we = gr, gi, ge
                m = 0
        if step > 1:
            ring_n = 0
        else:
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

        restart = m == n_ref - 1 or m == n_crit - 1
        if wide:
            if restart:
                r, q, e = _reference(m, zr_ref, zi_ref, t_index, t_re, t_im, t_exp)
                wr, wi, we = _add(r, q, e, wr, wi, we)
                m = 0
            # A margin above the threshold keeps pixels from flipping modes.
            if _log2_abs(wr, wi, we) > -830.0:
                wide = False
                dr, di = _plain(wr, wi, we)
                jr, ji = _plain(vr, vi, ve)
                fr = zr_ref[m] + dr
                fi = zi_ref[m] + di
        elif restart or _shorter_nb(fr, fi, dr, di):
            dr = fr
            di = fi
            m = 0

    if escaped:
        if wide:
            jr, ji = _plain(vr, vi, ve)
        it[i] = iters
        smooth[i] = _smooth_nb(iters, fr, fi, bailout, p)
        if de.size > 0 or nx.size > 0:
            r = math.hypot(fr, fi)
            d, ux, uy = _de_normal_nb(r, (fr * jr + fi * ji) / r, (fi * jr - fr * ji) / r)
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
def wide_core(
    has_c, zr_ref, zi_ref, t_index, t_re, t_im, t_exp, n_crit, start, coef, offset, abs_sum,
    dc_r, dc_i, unit, max_iter, bailout, power, pixel_scale, stripe_freq, stripe_width,
    it, smooth, stripe, de, nx, ny, iavg,
):
    """Delta iteration for ``dc`` and ``pixel_scale`` in units of ``2^unit``."""
    for i in numba.prange(dc_r.size):
        ring = np.empty((_STRIPE_RING if stripe.size > 0 else 0, 2))
        _wide_pixel(
            i, ring,
            has_c, zr_ref, zi_ref, t_index, t_re, t_im, t_exp, n_crit, start,
            coef, offset, abs_sum, dc_r, dc_i, unit, max_iter, bailout, power, pixel_scale,
            stripe_freq, stripe_width, it, smooth, stripe, de, nx, ny, iavg,
        )
