"""Iteration kernels: pure float64 protocol objects and numba grid kernels.

Grid kernels take precomputed coordinate vectors and a ``stats`` mapping of
preallocated arrays (plan §2.4).  ``cr``/``ci`` may be either

* **paired** flat arrays of equal length (``N`` points, ``cr[i]`` paired with
  ``ci[i]``) — the convention used by the render pipeline and by AA-expanded
  grids; or
* **Cartesian axes** (``cr`` of length ``W``, ``ci`` of length ``H``, sizes
  differ) producing ``H*W`` points in row-major order (row slowest).

The ``stats`` mapping always receives ``"iterations"`` (int32) and ``"smooth"``
(float64) — missing entries are allocated and stored back in the mapping.
Extra keys (``"stripe"``, ``"trap"``, ``"de"``, ``"interior_avg"``,
``"z_re"``, ``"z_im"``) are filled only when present.

All formulas share one compiled numba core (:func:`_grid_core`) so the four
grid entry points do not each pay a separate compile.

Conventions (matched to ``coloring.py``):

* escape when ``|z|^2 > bailout`` (``bailout`` is the squared radius);
* ``smooth = n + 1 - log2(log|z| / log(bailout))`` at the final escaped ``z``;
* interior pixels: ``iterations == -1``, ``smooth == NaN``, final ``z`` NaN;
* ``stripe``: ``0.5 + 0.5 * mean(sin(freq*arg(z) + width*log|z|))`` over the
  escaped orbit points ``z_1 .. z_n`` (zeros counted as 0 contribution);
* ``trap``: minimum orbit-trap distance over ``z_0 .. z_n``;
* ``de``: ``|z| * log|z| / |dz| / pixel_scale`` with ``dz`` propagated along
  the orbit (Newton uses its final Newton step length);
* ``interior_avg``: fractional part of the mean real part of the interior
  orbit, in ``[0, 1)``; NaN when not interior or not requested.
"""

from __future__ import annotations

import math
from typing import Protocol

import numba
import numpy as np

from ..coloring import PixelStats
from ..config import ColorConfig, ColorMode, Formula, KernelConfig

__all__ = [
    "Kernel",
    "get_kernel",
    "bailout_for",
    "mandelbrot_grid",
    "julia_grid",
    "burning_ship_grid",
    "newton_grid",
]

# formula codes shared by wrappers and the compiled core
_F_MANDELBROT = 0
_F_JULIA = 1
_F_BURNING_SHIP = 2
_F_NEWTON = 3

_NEWTON_EPS = 1e-12


# ---------------------------------------------------------------------------
# Shared numba helpers
# ---------------------------------------------------------------------------


@numba.njit(cache=True, inline="always")
def _smooth_nb(n, zr, zi, bailout, power):
    """Continuous iteration count: n + 1 - log_p(log|z| / log(bailout)).

    The base must be the map's degree ``p`` (not 2): one iteration multiplies
    log|z| by ~p, so the invariant that stays continuous across iteration
    bands is ``n - log_p(log|z|)``.  Using log 2 for p != 2 makes the count
    jump by log(p)/log(2) per band, leaving a visible circular seam where the
    orbit crosses the escape radius.
    """
    r = math.hypot(zr, zi)
    if not math.isfinite(r) or r <= 1.0 or not math.isfinite(bailout) or bailout <= 1.0:
        return float("nan")
    p = power if power >= 2 else 2
    return n + 1.0 - math.log(math.log(r) / math.log(bailout)) / math.log(p)


@numba.njit(cache=True, inline="always")
def _trap_dist_nb(zr, zi, size, shape):
    # shape: 0 point, 1 circle, 2 cross, 3 diagonal (matches coloring.orbit_trap)
    if shape == 0:
        return math.hypot(zr, zi)
    if shape == 1:
        return abs(math.hypot(zr, zi) - size)
    if shape == 2:
        dx = max(abs(zr) - size, 0.0)
        dy = max(abs(zi) - size, 0.0)
        d_h = math.hypot(dx, zi)
        d_v = math.hypot(zr, dy)
        return min(d_h, d_v)
    inv = 1.0 / math.sqrt(2.0)
    u = (zr + zi) * inv
    v = (zr - zi) * inv
    extent = size * math.sqrt(2.0)
    du = max(abs(u) - extent, 0.0)
    dv = max(abs(v) - extent, 0.0)
    d_u = math.hypot(du, v)
    d_v = math.hypot(u, dv)
    return min(d_u, d_v)


@numba.njit(cache=True, inline="always")
def _de_nb(zr, zi, dzr, dzi, pixel_scale):
    r = math.hypot(zr, zi)
    dz = math.hypot(dzr, dzi)
    if dz == 0.0 or not math.isfinite(r) or not math.isfinite(dz):
        return math.inf
    if r <= 1.0:
        return math.inf
    if pixel_scale <= 0.0 or not math.isfinite(pixel_scale):
        return math.inf
    return r * math.log(r) / dz / pixel_scale


# Periodicity detection (Brent's algorithm): an interior orbit eventually
# repeats; once |z_n - z_ref|^2 < _PERIOD_EPS we stop iterating and reconstruct
# the remaining statistics analytically from the detected cycle.
_PERIOD_EPS = 1e-24


@numba.njit(cache=True, inline="always")
def _step_z_nb(zr, zi, cr_, ci_, p, formula):
    """One iteration of the z-map (no derivative / stats): used to replay a
    detected cycle."""
    if formula == 2:
        u = abs(zr)
        v = abs(zi)
        return u * u - v * v + cr_, 2.0 * u * v + ci_
    if p == 2:
        return zr * zr - zi * zi + cr_, 2.0 * zr * zi + ci_
    # z^p via binary exponentiation
    rr = 1.0
    ri = 0.0
    br = zr
    bi = zi
    e = p
    while e > 0:
        if e & 1:
            nr = rr * br - ri * bi
            ni = rr * bi + ri * br
            rr = nr
            ri = ni
        nr = br * br - bi * bi
        ni = 2.0 * br * bi
        br = nr
        bi = ni
        e >>= 1
    return rr + cr_, ri + ci_


@numba.njit(cache=True, inline="always")
def _confirm_cycle_nb(zr, zi, tr, ti, period, cr_, ci_, p, formula, eps):
    """Advance (z) and (tr) by ``period`` steps; True if they stay within eps.

    A near-parabolic exterior orbit can pass within _PERIOD_EPS of its earlier
    self and then drift away again (e.g. period-998, escaping at n=6039).  One
    full extra cycle of agreement rules those false positives out.
    """
    for _ in range(period):
        zr, zi = _step_z_nb(zr, zi, cr_, ci_, p, formula)
        tr, ti = _step_z_nb(tr, ti, cr_, ci_, p, formula)
        dr = zr - tr
        di = zi - ti
        if dr * dr + di * di >= eps:
            return 0
    return 1


@numba.njit(cache=True, inline="always")
def _stripe_term_nb(zr, zi, freq, width):
    r = math.hypot(zr, zi)
    if r == 0.0 or not math.isfinite(r):
        return 0.0
    return math.sin(freq * math.atan2(zi, zr) + width * math.log(r))


# Stripe average is computed over a sliding window of the most recent orbit
# points (classic "stripe average coloring" convention).  The window length
# grows to _STRIPE_WINDOW as the orbit lengthens; averaging the whole orbit
# instead would wash the stripes out to a flat 0.5 by cancellation.
_STRIPE_WINDOW = 32


@numba.njit(cache=True, inline="always")
def _stripe_mean_nb(ring, pos, count, freq, width, zr, zi, cap):
    """Fold one orbit point into the ring buffer and return the window mean."""
    ring[pos] = _stripe_term_nb(zr, zi, freq, width)
    pos = pos + 1
    if pos >= cap:
        pos = 0
    if count < cap:
        count += 1
    total = 0.0
    for k in range(count):
        total += ring[k]
    return pos, count, total / count


@numba.njit(cache=True)
def _iterate_point(
    formula,
    x,
    y,
    max_iter,
    bailout,
    has_stripe,
    has_trap,
    has_de,
    has_iavg,
    has_zre,
    has_zim,
    stripe_freq,
    stripe_width,
    trap_shape,
    trap_size,
    pixel_scale,
    c_re,
    c_im,
    power,
    newton_root,
):
    """Iterate one point; return (iterations, smooth, zr, zi, stripe, trap, de, iavg)."""
    nan = float("nan")
    trap_min = math.inf
    # Interior shading statistic: mean orbit radius |z| over the interior
    # orbit, normalized by 2 into [0, 1] (smooth field, no wrap discontinuity).
    sum_abs = 0.0
    stripe_ring = np.empty(_STRIPE_WINDOW, dtype=np.float64)
    stripe_pos = 0
    stripe_len = 0
    stripe_mean = 0.0

    # ---------------- Newton ----------------
    if formula == 3:
        p = power
        if p < 1:
            p = 1
        zr = x
        zi = y
        if has_trap and (zr != 0.0 or zi != 0.0):
            trap_min = _trap_dist_nb(zr, zi, trap_size, trap_shape)
        converged = 0
        step = math.inf
        n = 0
        while n < max_iter:
            n += 1
            # z^(p-1)
            pr = 1.0
            pi = 0.0
            k = 0
            while k < p - 1:
                nr = pr * zr - pi * zi
                ni = pr * zi + pi * zr
                pr = nr
                pi = ni
                k += 1
            # f = z^p - 1, d = p z^(p-1)
            fr = pr * zr - pi * zi - 1.0
            fi = pr * zi + pi * zr
            dr = p * pr
            di = p * pi
            d2 = dr * dr + di * di
            if d2 == 0.0:
                break
            qr = (fr * dr + fi * di) / d2
            qi = (fi * dr - fr * di) / d2
            step = math.hypot(qr, qi)
            zr -= qr
            zi -= qi
            if has_stripe:
                stripe_pos, stripe_len, stripe_mean = _stripe_mean_nb(
                    stripe_ring, stripe_pos, stripe_len, stripe_freq, stripe_width,
                    zr, zi, _STRIPE_WINDOW,
                )
            if has_trap:
                td = _trap_dist_nb(zr, zi, trap_size, trap_shape)
                if td < trap_min:
                    trap_min = td
            if has_iavg:
                sum_abs += math.hypot(zr, zi)
            if step < _NEWTON_EPS:
                converged = 1
                break
        if converged:
            ang = math.atan2(zi, zr)
            k_root = int(math.floor(ang * p / (2.0 * math.pi) + 0.5))
            k_root = (k_root % p + p) % p
            # newton_root < 0: all basins are "escaped"; each root gets its own
            # palette band by offsetting the smooth count by root index * p.
            if newton_root < 0:
                all_basins = True
                target = 0
            else:
                all_basins = False
                target = (newton_root % p + p) % p
            if all_basins or k_root == target:
                # Continuous convergence measure: the Newton step shrinks
                # quadratically, so -log2(step) grows linearly with n; adding
                # it to n keeps smooth bands continuous inside each basin
                # instead of collapsing to flat integer bands.
                s_eff = step if step > 0.0 else _NEWTON_EPS
                sm = n - math.log(s_eff / _NEWTON_EPS) / math.log(2.0)
                if all_basins:
                    # Each basin shifts the palette by 1/p cycle so all p
                    # basins get distinct, evenly spaced hues at density 1.
                    sm += k_root * (20.0 / p)
                zre = zr if has_zre else nan
                zim = zi if has_zim else nan
                if has_stripe:
                    st = 0.5 + 0.5 * stripe_mean if stripe_len > 0 else 0.5
                else:
                    st = nan
                tr = trap_min if has_trap else nan
                # Newton has no exterior distance estimate (convergence step
                # is ~1e-12 px); report NaN so DE coloring falls back to
                # smooth iteration shading.
                de = nan
                return n, sm, zre, zim, st, tr, de, nan
        # interior (wrong basin, non-convergent, or pole)
        zre = nan
        zim = nan
        st = nan
        tr = trap_min if has_trap else nan
        # Newton's loop can break before max_iter (converged to another root
        # or a pole), so divide by the actual number of orbit points summed.
        steps = n if n > 0 else max_iter
        if has_iavg and steps > 0:
            iavg = sum_abs / (steps * 2.0)
        else:
            iavg = nan
        return -1, nan, zre, zim, st, tr, nan, iavg

    # ---------------- Mandelbrot / Julia / Burning Ship ----------------
    if formula == 0:
        cr_ = x
        ci_ = y
        zr = 0.0
        zi = 0.0
        dzr = 0.0
        dzi = 0.0
    elif formula == 1:
        cr_ = c_re
        ci_ = c_im
        zr = x
        zi = y
        dzr = 1.0
        dzi = 0.0
    else:
        cr_ = x
        ci_ = y
        zr = 0.0
        zi = 0.0
        dzr = 0.0
        dzi = 0.0

    if has_trap and (zr != 0.0 or zi != 0.0):
        # Seed the trap from z_0 only when it is not the origin: Mandelbrot
        # and Burning Ship start at z_0 = 0, which lies on the point/cross/
        # diagonal traps and would pin trap_min to 0 forever.
        trap_min = _trap_dist_nb(zr, zi, trap_size, trap_shape)

    # Cardioid / period-2 bulb membership (Mandelbrot only): points inside are
    # provably bounded, so skip the full max_iter loop.  Saves ~90% of all
    # iteration work on the classic view.  interior_avg still needs the orbit
    # when the user asked for it (average_z shading).
    if (
        formula == 0
        and power == 2
        and bailout >= 4.0
        and not has_iavg
        and not has_trap
        and cr_ * cr_ + ci_ * ci_ < 4.0
    ):
        q = (cr_ - 0.25) * (cr_ - 0.25) + ci_ * ci_
        if q * (q + (cr_ - 0.25)) < 0.25 * ci_ * ci_ or (
            (cr_ + 1.0) * (cr_ + 1.0) + ci_ * ci_ < 0.0625
        ):
            return -1, nan, nan, nan, nan, nan, nan, nan

    escaped = 0
    n = 0
    p_eff = power if power >= 1 else 1
    # Brent periodicity state: tr/ti holds the tortoise at the last power of 2.
    tort_r = 0.0
    tort_i = 0.0
    cycle_start = 0
    period = 0
    if formula == 2:
        # Burning Ship: z -> (|Re z| + i|Im z|)^2 + c
        while n < max_iter:
            n += 1
            u = abs(zr)
            v = abs(zi)
            if has_de:
                sx = 1.0 if zr >= 0.0 else -1.0
                sy = 1.0 if zi >= 0.0 else -1.0
                a = 2.0 * u * sx
                b = -2.0 * v * sy
                cj = 2.0 * v * sx
                d = 2.0 * u * sy
                ndzr = a * dzr + b * dzi + 1.0
                ndzi = cj * dzr + d * dzi
                dzr = ndzr
                dzi = ndzi
            zr = u * u - v * v + cr_
            zi = 2.0 * u * v + ci_
            r2 = zr * zr + zi * zi
            if has_stripe:
                stripe_pos, stripe_len, stripe_mean = _stripe_mean_nb(
                    stripe_ring, stripe_pos, stripe_len, stripe_freq, stripe_width,
                    zr, zi, _STRIPE_WINDOW,
                )
            if has_trap:
                td = _trap_dist_nb(zr, zi, trap_size, trap_shape)
                if td < trap_min:
                    trap_min = td
            if has_iavg:
                sum_abs += math.hypot(zr, zi)
            if r2 > bailout:
                escaped = 1
                break
            if (n & (n - 1)) == 0:
                tort_r = zr
                tort_i = zi
                cycle_start = n
            else:
                dr = zr - tort_r
                di = zi - tort_i
                if dr * dr + di * di < _PERIOD_EPS and _confirm_cycle_nb(
                    zr, zi, tort_r, tort_i, n - cycle_start, cr_, ci_, 2, 2, _PERIOD_EPS
                ):
                    period = n - cycle_start
                    break
    else:
        p = power
        if p < 1:
            p = 1
        while n < max_iter:
            n += 1
            if p == 2:
                wzr = zr * zr - zi * zi
                wzi = 2.0 * zr * zi
                if has_de:
                    ndzr = 2.0 * (zr * dzr - zi * dzi) + 1.0
                    ndzi = 2.0 * (zr * dzi + zi * dzr)
                    dzr = ndzr
                    dzi = ndzi
            else:
                # z^(p-1)
                pr = 1.0
                pi = 0.0
                k = 0
                while k < p - 1:
                    nr = pr * zr - pi * zi
                    ni = pr * zi + pi * zr
                    pr = nr
                    pi = ni
                    k += 1
                wzr = pr * zr - pi * zi
                wzi = pr * zi + pi * zr
                if has_de:
                    dr = p * pr
                    di = p * pi
                    ndzr = dr * dzr - di * dzi + 1.0
                    ndzi = dr * dzi + di * dzr
                    dzr = ndzr
                    dzi = ndzi
            zr = wzr + cr_
            zi = wzi + ci_
            r2 = zr * zr + zi * zi
            if has_stripe:
                stripe_pos, stripe_len, stripe_mean = _stripe_mean_nb(
                    stripe_ring, stripe_pos, stripe_len, stripe_freq, stripe_width,
                    zr, zi, _STRIPE_WINDOW,
                )
            if has_trap:
                td = _trap_dist_nb(zr, zi, trap_size, trap_shape)
                if td < trap_min:
                    trap_min = td
            if has_iavg:
                sum_abs += math.hypot(zr, zi)
            if r2 > bailout:
                escaped = 1
                break
            if (n & (n - 1)) == 0:
                tort_r = zr
                tort_i = zi
                cycle_start = n
            else:
                dr = zr - tort_r
                di = zi - tort_i
                if dr * dr + di * di < _PERIOD_EPS and _confirm_cycle_nb(
                    zr, zi, tort_r, tort_i, n - cycle_start, cr_, ci_, p_eff, 0, _PERIOD_EPS
                ):
                    period = n - cycle_start
                    break

    if escaped:
        sm = _smooth_nb(n, zr, zi, bailout, p_eff)
        zre = zr if has_zre else nan
        zim = zi if has_zim else nan
        if has_stripe:
            st = 0.5 + 0.5 * stripe_mean if stripe_len > 0 else 0.5
        else:
            st = nan
        tr = trap_min if has_trap else nan
        if has_de:
            de = _de_nb(zr, zi, dzr, dzi, pixel_scale)
        else:
            de = nan
        return n, sm, zre, zim, st, tr, de, nan

    # interior
    st = nan
    tr = trap_min if has_trap else nan
    if has_iavg and max_iter > 0:
        # Periodicity shortcut: if the orbit closed a cycle at iteration n <
        # max_iter, replay the cycle to get its exact sum and extrapolate the
        # remaining iterations analytically (identical to full iteration to
        # ~1e-12, since the detected cycle is accurate to ~1e-12).
        total = sum_abs
        if period > 0 and n < max_iter:
            czr = tort_r
            czi = tort_i
            cs = 0.0
            ct = math.inf
            for _ in range(period):
                czr, czi = _step_z_nb(czr, czi, cr_, ci_, p_eff, formula)
                cs += math.hypot(czr, czi)
                if has_trap:
                    td = _trap_dist_nb(czr, czi, trap_size, trap_shape)
                    if td < ct:
                        ct = td
            rem = max_iter - n
            full_cycles = rem // period
            extra = rem - full_cycles * period
            total += cs * full_cycles
            ezr = tort_r
            ezi = tort_i
            for _ in range(extra):
                ezr, ezi = _step_z_nb(ezr, ezi, cr_, ci_, p_eff, formula)
                total += math.hypot(ezr, ezi)
                if has_trap:
                    td = _trap_dist_nb(ezr, ezi, trap_size, trap_shape)
                    if td < ct:
                        ct = td
            if has_trap and ct < trap_min:
                trap_min = ct
                tr = trap_min
        iavg = total / (max_iter * 2.0)
    else:
        iavg = nan
    return -1, nan, nan, nan, st, tr, nan, iavg


@numba.njit(parallel=True, cache=True)
def _grid_core(
    formula,
    cr,
    ci,
    max_iter,
    bailout,
    it,
    smooth,
    stripe,
    trap,
    de,
    iavg,
    zre,
    zim,
    has_stripe,
    has_trap,
    has_de,
    has_iavg,
    has_zre,
    has_zim,
    stripe_freq,
    stripe_width,
    trap_shape,
    trap_size,
    pixel_scale,
    c_re,
    c_im,
    power,
    newton_root,
    cart_w,
    n,
):
    # One formula per compile: specialize the branch on the formula value via
    # numba.literal_unroll so each grid entry compiles only its own loop.
    for i in numba.prange(n):
        if cart_w == 0:
            x = cr[i]
            y = ci[i]
        else:
            x = cr[i % cart_w]
            y = ci[i // cart_w]
        res = _iterate_point(
            formula,
            x,
            y,
            max_iter,
            bailout,
            has_stripe,
            has_trap,
            has_de,
            has_iavg,
            has_zre,
            has_zim,
            stripe_freq,
            stripe_width,
            trap_shape,
            trap_size,
            pixel_scale,
            c_re,
            c_im,
            power,
            newton_root,
        )
        it[i] = res[0]
        smooth[i] = res[1]
        if has_zre:
            zre[i] = res[2]
        if has_zim:
            zim[i] = res[3]
        if has_stripe:
            stripe[i] = res[4]
        if has_trap:
            trap[i] = res[5]
        if has_de:
            de[i] = res[6]
        if has_iavg:
            iavg[i] = res[7]


# ---------------------------------------------------------------------------
# Python helpers and public API
# ---------------------------------------------------------------------------


def _trap_code(shape) -> int:
    if isinstance(shape, (int, np.integer)):
        code = int(shape)
        if 0 <= code <= 3:
            return code
        raise ValueError(f"unknown trap shape code: {shape!r}")
    mapping = {"point": 0, "circle": 1, "cross": 2, "diagonal": 3}
    s = str(shape)
    if s not in mapping:
        raise ValueError(f"unknown trap shape: {shape!r}")
    return mapping[s]


def _prepare_stats(stats: dict, n: int):
    """Extract/prepare arrays from ``stats`` for the compiled core."""
    if "iterations" not in stats:
        stats["iterations"] = np.zeros(n, dtype=np.int32)
    it = np.asarray(stats["iterations"])
    if it.dtype != np.int32 or not it.flags.c_contiguous:
        it = np.ascontiguousarray(it, dtype=np.int32)
        stats["iterations"] = it
    if "smooth" not in stats:
        stats["smooth"] = np.empty(n, dtype=np.float64)
    smooth = np.asarray(stats["smooth"], dtype=np.float64)
    if not smooth.flags.c_contiguous:
        smooth = np.ascontiguousarray(smooth, dtype=np.float64)
        stats["smooth"] = smooth

    dummy = np.empty(0, dtype=np.float64)

    def opt(key: str):
        if key in stats:
            arr = np.asarray(stats[key], dtype=np.float64)
            if not arr.flags.c_contiguous:
                arr = np.ascontiguousarray(arr, dtype=np.float64)
                stats[key] = arr
            return arr, 1
        return dummy, 0

    stripe, has_stripe = opt("stripe")
    trap, has_trap = opt("trap")
    de, has_de = opt("de")
    iavg, has_iavg = opt("interior_avg")
    zre, has_zre = opt("z_re")
    zim, has_zim = opt("z_im")
    return (
        it,
        smooth,
        stripe,
        trap,
        de,
        iavg,
        zre,
        zim,
        has_stripe,
        has_trap,
        has_de,
        has_iavg,
        has_zre,
        has_zim,
    )


def _run_grid(
    formula_code: int,
    cr,
    ci,
    max_iter: int,
    bailout: float,
    stats: dict,
    *,
    stripe_freq: float = 5.0,
    stripe_width: float = 0.0,
    trap_shape="circle",
    trap_size: float = 1.0,
    pixel_scale: float = 0.0,
    c_re: float = 0.0,
    c_im: float = 0.0,
    power: int = 2,
    newton_root: int = 0,
) -> None:
    """Shared entry point for the four grid kernels."""
    cr_a = np.ascontiguousarray(cr, dtype=np.float64)
    ci_a = np.ascontiguousarray(ci, dtype=np.float64)
    if cr_a.size == ci_a.size:
        cart_w = 0
        n = cr_a.size
    else:
        cart_w = cr_a.size
        n = cr_a.size * ci_a.size
    (
        it,
        smooth,
        stripe,
        trap,
        de,
        iavg,
        zre,
        zim,
        has_stripe,
        has_trap,
        has_de,
        has_iavg,
        has_zre,
        has_zim,
    ) = _prepare_stats(stats, n)
    _grid_core(
        formula_code,
        cr_a,
        ci_a,
        int(max_iter),
        float(bailout),
        it,
        smooth,
        stripe,
        trap,
        de,
        iavg,
        zre,
        zim,
        has_stripe,
        has_trap,
        has_de,
        has_iavg,
        has_zre,
        has_zim,
        float(stripe_freq),
        float(stripe_width),
        _trap_code(trap_shape),
        float(trap_size),
        float(pixel_scale),
        float(c_re),
        float(c_im),
        int(power),
        int(newton_root),
        cart_w,
        n,
    )


class Kernel(Protocol):
    name: str

    def iterate(
        self,
        cr: float,
        ci: float,
        max_iter: int,
        bailout: float,
        stats_needed: set[str],
    ) -> PixelStats: ...


def get_kernel(cfg: KernelConfig) -> Kernel:
    formula = Formula(cfg.formula)
    if formula is Formula.MANDELBROT:
        from .mandelbrot import MandelbrotKernel

        return MandelbrotKernel(power=int(cfg.power))
    if formula is Formula.JULIA:
        from .julia import JuliaKernel

        return JuliaKernel(
            float(cfg.c_re), float(cfg.c_im), power=int(cfg.power)
        )
    if formula is Formula.BURNING_SHIP:
        from .burning_ship import BurningShipKernel

        return BurningShipKernel()
    if formula is Formula.NEWTON:
        from .newton import NewtonKernel

        return NewtonKernel(int(cfg.power), int(cfg.newton_root))
    raise ValueError(f"unknown formula: {cfg.formula!r}")


def bailout_for(cfg: KernelConfig, mode_hint: ColorConfig | None) -> float:
    """Squared escape radius.

    An explicit positive ``cfg.bailout`` wins; otherwise 1e6 for Burning Ship,
    and 256 for everything else (a large escape radius avoids the circular
    iteration-banding rings that a 4.0 radius leaves in smooth coloring).
    """
    if getattr(cfg, "bailout", 0.0) and float(cfg.bailout) > 0.0:
        return float(cfg.bailout)
    if Formula(cfg.formula) is Formula.BURNING_SHIP:
        return 1e6
    return 256.0


# Submodules import helpers from this package; keep these imports at the end.
from .burning_ship import burning_ship_grid  # noqa: E402
from .julia import julia_grid  # noqa: E402
from .mandelbrot import mandelbrot_grid  # noqa: E402
from .newton import newton_grid  # noqa: E402
