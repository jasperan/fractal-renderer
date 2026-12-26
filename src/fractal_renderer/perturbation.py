"""Perturbation-based deep-zoom engine (plan §2.5).

Coordinate convention (important — shared with ``render.py``)
-------------------------------------------------------------
``cr_vec``/``ci_vec`` passed to :func:`perturbation_grid` and
:func:`compute_deltas` are **delta-c offsets from the view center**, in
complex-plane units::

    cr_vec[i] = float(pixel_re[i] - center_re_mpf)
    ci_vec[i] = float(pixel_im[i] - center_im_mpf)

where ``pixel_re``/``pixel_im`` are the exact high-precision pixel centers
computed from ``ViewConfig`` (``half-height = 1.5 / zoom``).  The reference
orbit is built from the full-precision view center
``(to_mpf(view.center_re), to_mpf(view.center_im))``, so the actual pixel
parameter is exactly ``center_mpf + delta``.  Absolute float64 coordinates
cannot carry sub-pixel offsets for zoom beyond ~1e13 (they collapse to one
value), which is why the perturbation entry point takes deltas while the
direct float64 grid kernels take absolute coordinates.

Algorithm
---------
* :func:`reference_orbit` iterates the reference point in ``mpmath`` at
  zoom-aware precision (reallocating upward when the orbit grows too large
  for the current precision budget) and dumps it to float64.
* :func:`compute_deltas` runs a numba-compiled per-pixel delta iteration
  ``z_{n+1} = 2 Z_n z_n + z_n^2 + dc`` with rebasing: when
  ``|Z_n + z_n| < |z_n|`` the delta is replaced by the full value and the
  reference index resets to 0 (the iteration count keeps running).  Points
  whose rebase/continuation needs an orbit index that is out of range or
  marked invalid are flagged glitched (``iterations == -2``).
* :func:`glitch_repair` re-renders glitched pixels against a fresh reference
  orbit placed at a glitched pixel's coordinate with a doubled iteration
  budget.
* :func:`perturbation_grid` orchestrates orbit -> deltas -> repair and
  returns the same stats-dict convention as the direct grid kernels.

Formulas: Mandelbrot (``z -> z^2 + c``, c is the pixel parameter) and Julia
(``z -> z^2 + c0``, the pixel is ``z_0``, reference starts at the view center)
use the delta recurrence directly with rebasing.  Burning Ship (piecewise
anti-holomorphic: the shared sign pattern between a pixel orbit and the
reference orbit is not preserved) and Newton (rational, finitely many roots)
fall back to direct float64 iteration at ``center + delta``; that fallback is
exact to the same ~1e13 zoom limit as the direct path and is documented here
rather than silently claiming deep-zoom accuracy.  ``reference_orbit`` itself
still computes a full mpmath Mandelbrot orbit for any formula.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mpmath
import numba
import numpy as np

from .config import ColorConfig, Formula, KernelConfig, RenderRequest
from .kernels import (
    _F_BURNING_SHIP,
    _F_JULIA,
    _F_MANDELBROT,
    _F_NEWTON,
    _STRIPE_WINDOW,
    _de_nb,
    _iterate_point,
    _smooth_nb,
    _stripe_mean_nb,
    _stripe_term_nb,
    _trap_code,
    _trap_dist_nb,
    bailout_for,
)
from .precision import coordinate_precision, needed_precision, to_mpf, to_mpf_at

__all__ = [
    "ReferenceOrbit",
    "reference_orbit",
    "compute_deltas",
    "glitch_repair",
    "perturbation_grid",
    "perturbation_orbit",
]

# Stop the mpmath reference orbit once |Z| exceeds this.  Escaping reference
# orbits blow up quadratically, so |Z| grows ~1e10 per iteration once it is
# large; dumping those entries to float64 is meaningless for the deltas
# (rebasing always happens near the set, at |Z| of order 1).  1e12 keeps the
# dump exact (|Z|^2 < 1e24) and lets the core mark the tail invalid.
_ORBIT_ABS_LIMIT = 1e12


@dataclass(frozen=True)
class ReferenceOrbit:
    """Reference orbit dumped to float64 (index 0 = initial point)."""

    zr: np.ndarray
    zi: np.ndarray
    final_n: int
    valid: np.ndarray


def _ctx_mpf(ctx, v):
    """Convert any value (str, mpf from any context, number) into ``ctx``.

    mpf values from other MPContexts are not instances of the global
    ``mpmath.mpf`` type, so transfer their exact binary tuple instead of
    falling back to ``float`` (which would silently drop deep-zoom digits).
    """
    if isinstance(v, str):
        return ctx.mpf(v)
    if isinstance(v, mpmath.mpf):
        return ctx.mpf(v)
    tuple_ = getattr(v, "_mpf_", None)
    if tuple_ is not None:
        return ctx.make_mpf(tuple_)
    return ctx.mpf(float(v))


def _mpow(ctx, zr, zi, p: int):
    """Complex integer power in mpmath (binary exponentiation)."""
    rr = ctx.mpf(1)
    ri = ctx.mpf(0)
    br = zr
    bi = zi
    e = int(p)
    while e > 0:
        if e & 1:
            rr, ri = rr * br - ri * bi, rr * bi + ri * br
        br, bi = br * br - bi * bi, 2 * br * bi
        e >>= 1
    return rr, ri


def _compute_orbit(
    z0r,
    z0i,
    cr,
    ci,
    max_iter: int,
    base_prec: int,
    *,
    abs_formula: bool = False,
    min_abs_limit: float = _ORBIT_ABS_LIMIT,
    power: int = 2,
) -> ReferenceOrbit:
    """Compute an mpmath orbit, bumping precision if |Z| outgrows the budget."""
    max_iter = max(0, int(max_iter))
    base = max(50, int(base_prec))
    # Extra headroom so a bounded orbit does not trigger a second pass.
    dps = base + 4
    for _ in range(4):
        ctx = mpmath.MPContext()
        ctx.dps = dps
        zr = _ctx_mpf(ctx, z0r)
        zi = _ctx_mpf(ctx, z0i)
        cr_ = _ctx_mpf(ctx, cr)
        ci_ = _ctx_mpf(ctx, ci)
        zero = ctx.mpf(0)
        zrs = np.empty(max_iter + 1, dtype=np.float64)
        zis = np.empty(max_iter + 1, dtype=np.float64)
        zrs[0] = float(zr)
        zis[0] = float(zi)
        max_abs = float(abs(zr) + abs(zi))
        n = 0
        p = int(power) if int(power) >= 1 else 2
        while n < max_iter:
            if abs_formula:
                u = abs(zr)
                v = abs(zi)
                zr, zi = u * u - v * v + cr_, 2 * u * v + ci_
            elif p == 2:
                zr, zi = zr * zr - zi * zi + cr_, 2 * zr * zi + ci_
            else:
                pr, pi_ = _mpow(ctx, zr, zi, p)
                zr, zi = pr + cr_, pi_ + ci_
            n += 1
            zrs[n] = float(zr)
            zis[n] = float(zi)
            mag = float(abs(zr) + abs(zi))
            if mag > max_abs:
                max_abs = mag
            if not math.isfinite(mag) or mag > min_abs_limit:
                break
        # Orbit roundoff (~10^-dps at step 0) is amplified by ~|Z|^2 by the
        # time |Z| is large.  For the float64 dump to be faithful we need the
        # absolute error < |Z| * 1e-16, i.e. dps > log10|Z| + 16 (+ margin).
        if max_abs > 0.0 and math.isfinite(max_abs):
            need = max(base, int(math.ceil(math.log10(max_abs + 1.0))) + 18)
        else:
            need = base
        if need <= dps:
            zrs = zrs[: n + 1].copy()
            zis = zis[: n + 1].copy()
            valid = np.ones(n + 1, dtype=np.bool_)
            if max_abs > min_abs_limit:
                # The break entry itself is past the trustworthy float64
                # range; flag it so any pixel reaching it is repaired.
                valid[n] = False
            return ReferenceOrbit(zr=zrs, zi=zis, final_n=n, valid=valid)
        dps = need
    # Unreachable in practice; return the last computed orbit.
    zrs = zrs[: n + 1].copy()
    zis = zis[: n + 1].copy()
    valid = np.ones(n + 1, dtype=np.bool_)
    if max_abs > min_abs_limit:
        valid[n] = False
    return ReferenceOrbit(zr=zrs, zi=zis, final_n=n, valid=valid)


def reference_orbit(
    cr: "mpmath.mpf",
    ci: "mpmath.mpf",
    max_iter: int,
    precision: int | None = None,
    power: int = 2,
) -> ReferenceOrbit:
    """High-precision Mandelbrot reference orbit ``Z_0 = 0, Z_{n+1} = Z_n^p + c``.

    Working precision is ``max(50, precision or mp.dps)`` digits, bumped
    upward if the orbit grows past the precision budget (roughly
    ``zoom_digits + 2*log10(max|Z|) + margin``).  The orbit is dumped to
    float64 and stops early when ``|Z| > 1e12`` (entries beyond that are
    useless as float64 reference values; escaping tails are marked invalid
    and any pixel reaching them is flagged glitched for repair).
    """
    base = precision if precision is not None else max(50, mpmath.mp.dps)
    return _compute_orbit(
        0, 0, cr, ci, max_iter, int(base), abs_formula=False, power=power
    )


def _julia_reference_orbit(
    center_re, center_im, c_re: float, c_im: float, max_iter: int, precision: int,
    power: int = 2,
) -> ReferenceOrbit:
    """Reference orbit for Julia: starts at the view center, fixed ``c0``."""
    return _compute_orbit(
        center_re, center_im, c_re, c_im, max_iter, int(precision),
        abs_formula=False, power=power,
    )


# ---------------------------------------------------------------------------
# Numba delta iteration
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Double-double helpers (hi + lo pairs) for deep-zoom direct fallbacks
# (Newton has no polynomial perturbation; Burning Ship/Newton views beyond
# float64 precision use these, covering ~32 decimal digits, i.e. zoom ~1e28)
# ---------------------------------------------------------------------------


@numba.njit(cache=True, inline="always")
def _dd_two_sum(a, b):
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    return s, e


@numba.njit(cache=True, inline="always")
def _dd_quick_two_sum(a, b):
    s = a + b
    e = b - (s - a)
    return s, e


@numba.njit(cache=True, inline="always")
def _dd_two_prod(a, b):
    # Dekker split (no fma available in numba's math): a*b = p + e exactly.
    p = a * b
    ca = 134217729.0 * a  # 2^27 + 1
    ah = ca - (ca - a)
    al = a - ah
    cb = 134217729.0 * b
    bh = cb - (cb - b)
    bl = b - bh
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, e


@numba.njit(cache=True, inline="always")
def _dd_add(ah, al, bh, bl):
    sh, sl = _dd_two_sum(ah, bh)
    th, tl = _dd_two_sum(al, bl)
    sl = sl + th
    sh, sl = _dd_quick_two_sum(sh, sl)
    sl = sl + tl
    return _dd_quick_two_sum(sh, sl)


@numba.njit(cache=True, inline="always")
def _dd_mul(ah, al, bh, bl):
    ph, pl = _dd_two_prod(ah, bh)
    pl = pl + ah * bl + al * bh
    return _dd_quick_two_sum(ph, pl)


@numba.njit(cache=True, inline="always")
def _dd_div(ah, al, bh, bl):
    q1 = ah / bh
    ph, pl = _dd_mul(q1, 0.0, bh, bl)
    rh, rl = _dd_add(ah, al, -ph, -pl)
    q2 = rh / bh
    rh, rl = _dd_add(rh, rl, -q2 * bh, 0.0)
    q3 = rh / bh
    return _dd_add(q1, 0.0, q2, q3)


@numba.njit(cache=True, inline="always")
def _cpow_nb(zr, zi, p):
    """Complex integer power by repeated multiplication (small p)."""
    rr = 1.0
    ri = 0.0
    for _ in range(p):
        rr, ri = rr * zr - ri * zi, rr * zi + ri * zr
    return rr, ri


@numba.njit(cache=True)
def _newton_dd_one(
    cr_h, cr_l, ci_h, ci_l, dcr, dci,
    max_iter, power, newton_root, has_stripe, has_trap, has_iavg,
    stripe_freq, stripe_width, trap_shape, trap_size,
):
    """Newton's method in double-double arithmetic for deep-zoom views.

    Returns (iterations, smooth, stripe, trap, iavg).  ``cr_h + cr_l`` is the
    view center and ``(dcr, dci)`` the pixel offset (float64, exact for
    offsets below the center's float resolution).
    """
    nan = float("nan")
    p = power if power >= 1 else 2
    zr_h, zr_l = _dd_add(cr_h, cr_l, dcr, 0.0)
    zi_h, zi_l = _dd_add(ci_h, ci_l, dci, 0.0)
    stripe_sum = 0.0
    stripe_count = 0
    sum_abs = 0.0
    trap_min = math.inf
    converged = 0
    step = 1e300
    n = 0
    while n < max_iter:
        n += 1
        # z^(p-1) in double-double
        pr_h = 1.0
        pr_l = 0.0
        pi_h = 0.0
        pi_l = 0.0
        for _ in range(p - 1):
            m1h, m1l = _dd_mul(pr_h, pr_l, zr_h, zr_l)
            m2h, m2l = _dd_mul(pi_h, pi_l, -zi_h, -zi_l)
            nr_h, nr_l = _dd_add(m1h, m1l, m2h, m2l)
            m3h, m3l = _dd_mul(pr_h, pr_l, zi_h, zi_l)
            m4h, m4l = _dd_mul(pi_h, pi_l, zr_h, zr_l)
            ni_h, ni_l = _dd_add(m3h, m3l, m4h, m4l)
            pr_h, pr_l, pi_h, pi_l = nr_h, nr_l, ni_h, ni_l
        # f = z^p - 1, d = p z^(p-1)
        m1h, m1l = _dd_mul(pr_h, pr_l, zr_h, zr_l)
        m2h, m2l = _dd_mul(pi_h, pi_l, -zi_h, -zi_l)
        zpr_h, zpr_l = _dd_add(m1h, m1l, m2h, m2l)
        m3h, m3l = _dd_mul(pr_h, pr_l, zi_h, zi_l)
        m4h, m4l = _dd_mul(pi_h, pi_l, zr_h, zr_l)
        zpi_h, zpi_l = _dd_add(m3h, m3l, m4h, m4l)
        fr_h, fr_l = _dd_add(zpr_h, zpr_l, -1.0, 0.0)
        fi_h, fi_l = zpi_h, zpi_l
        dr_h, dr_l = pr_h * p, pr_l * p
        di_h, di_l = pi_h * p, pi_l * p
        a1h, a1l = _dd_mul(dr_h, dr_l, dr_h, dr_l)
        a2h, a2l = _dd_mul(di_h, di_l, di_h, di_l)
        d2_h, d2_l = _dd_add(a1h, a1l, a2h, a2l)
        if d2_h == 0.0:
            break
        b1h, b1l = _dd_mul(fr_h, fr_l, dr_h, dr_l)
        b2h, b2l = _dd_mul(fi_h, fi_l, di_h, di_l)
        numr_h, numr_l = _dd_add(b1h, b1l, b2h, b2l)
        qr_h, qr_l = _dd_div(numr_h, numr_l, d2_h, d2_l)
        c1h, c1l = _dd_mul(fi_h, fi_l, dr_h, dr_l)
        c2h, c2l = _dd_mul(fr_h, fr_l, -di_h, -di_l)
        numi_h, numi_l = _dd_add(c1h, c1l, c2h, c2l)
        qi_h, qi_l = _dd_div(numi_h, numi_l, d2_h, d2_l)
        step = abs(qr_h) + abs(qi_h)
        zr_h, zr_l = _dd_add(zr_h, zr_l, -qr_h, -qr_l)
        zi_h, zi_l = _dd_add(zi_h, zi_l, -qi_h, -qi_l)
        zrf = zr_h + zr_l
        zif = zi_h + zi_l
        if has_stripe:
            stripe_sum += _stripe_term_nb(zrf, zif, stripe_freq, stripe_width)
            stripe_count += 1
        if has_trap:
            td = _trap_dist_nb(zrf, zif, trap_size, trap_shape)
            if td < trap_min:
                trap_min = td
        if has_iavg:
            sum_abs += math.hypot(zrf, zif)
        if step < 1e-24:
            converged = 1
            break
    if converged:
        zrf = zr_h + zr_l
        zif = zi_h + zi_l
        ang = math.atan2(zif, zrf)
        k_root = int(math.floor(ang * p / (2.0 * math.pi) + 0.5))
        k_root = (k_root % p + p) % p
        if newton_root < 0:
            all_basins = True
            target = 0
        else:
            all_basins = False
            target = (newton_root % p + p) % p
        if all_basins or k_root == target:
            s_eff = step if step > 0.0 else 1e-24
            sm = n - math.log(s_eff / 1e-24) / math.log(2.0)
            if all_basins:
                sm += k_root * (20.0 / p)
            st = 0.5 + 0.5 * (stripe_sum / stripe_count) if (has_stripe and stripe_count > 0) else (0.5 if has_stripe else nan)
            tr = trap_min if has_trap else nan
            return n, sm, st, tr, nan
    iavg = nan
    steps = n if n > 0 else max_iter
    if has_iavg and steps > 0:
        iavg = sum_abs / (steps * 2.0)
    tr = trap_min if has_trap else nan
    st = 0.5 + 0.5 * (stripe_sum / stripe_count) if (has_stripe and stripe_count > 0) else (0.5 if has_stripe else nan)
    return -1, nan, st, tr, iavg


@numba.njit(parallel=True, cache=True)
def _newton_dd_core(
    cr_h, cr_l, ci_h, ci_l, dc_r, dc_i,
    max_iter, power, newton_root, has_stripe, has_trap, has_iavg,
    stripe_freq, stripe_width, trap_shape, trap_size,
    it, smooth, stripe, trap, iavg,
):
    n = dc_r.size
    for i in numba.prange(n):
        res = _newton_dd_one(
            cr_h, cr_l, ci_h, ci_l, dc_r[i], dc_i[i],
            max_iter, power, newton_root, has_stripe, has_trap, has_iavg,
            stripe_freq, stripe_width, trap_shape, trap_size,
        )
        it[i] = res[0]
        smooth[i] = res[1]
        if has_stripe:
            stripe[i] = res[2]
        if has_trap:
            trap[i] = res[3]
        if has_iavg:
            iavg[i] = res[4]


@numba.njit(cache=True)
def _delta_one(
    mode,
    zr_ref,
    zi_ref,
    valid,
    dcr,
    dci,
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
    glitch_tol,
    c_re,
    c_im,
    center_re,
    center_im,
    power,
    newton_root,
):
    nan = float("nan")
    n_ref = zr_ref.size
    p = power if power >= 1 else 2

    if mode == 3:
        # Newton (rational, finitely many roots) has no single-reference
        # delta expansion; the caller routes deep Newton views through a
        # higher-precision direct path, and here we iterate at center + delta.
        res = _iterate_point(
            mode,
            center_re + dcr,
            center_im + dci,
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
            0.0,
            0.0,
            power,
            newton_root,
        )
        return res

    if mode == 0 or mode == 2:
        # Mandelbrot / Burning Ship: c is the pixel parameter.
        zr = 0.0
        zi = 0.0
        dzr = 0.0
        dzi = 0.0
        dcr_eff = dcr
        dci_eff = dci
    else:  # Julia: initial delta is the pixel offset from the reference z0
        zr = dcr
        zi = dci
        dzr = 1.0
        dzi = 0.0
        dcr_eff = 0.0
        dci_eff = 0.0

    ref_i = 0
    iters = 0
    trap_min = math.inf
    stripe_sum = 0.0
    stripe_count = 0
    sum_abs = 0.0
    stripe_ring = np.empty(_STRIPE_WINDOW, dtype=np.float64)
    stripe_pos = 0
    stripe_len = 0
    stripe_mean = 0.0

    full_r = zr_ref[0] + zr
    full_i = zi_ref[0] + zi
    if has_trap and (full_r != 0.0 or full_i != 0.0):
        # Skip the origin for Mandelbrot/Burning Ship: z_0 = 0 lies on the
        # point/cross/diagonal traps and would pin trap_min to 0 forever.
        trap_min = _trap_dist_nb(full_r, full_i, trap_size, trap_shape)

    glitch = 0
    escaped = 0
    while iters < max_iter:
        if ref_i >= n_ref or not valid[ref_i]:
            glitch = 1
            break
        Zr = zr_ref[ref_i]
        Zi = zi_ref[ref_i]
        if mode == 2 and ref_i == 0:
            # Reference Z_0 = 0 for Burning Ship: no quadrant signs exist at
            # the origin, but the step is exact: F(delta) = (|dr| + i|di|)^2.
            u0 = abs(zr)
            v0 = abs(zi)
            zr = u0 * u0 - v0 * v0 + dcr_eff
            zi = 2.0 * u0 * v0 + dci_eff
            ref_i += 1
            iters += 1
            if ref_i >= n_ref or not valid[ref_i]:
                glitch = 1
                break
            full_r = zr_ref[ref_i] + zr
            full_i = zi_ref[ref_i] + zi
            if not (math.isfinite(full_r) and math.isfinite(full_i)):
                glitch = 1
                break
            if has_stripe:
                stripe_pos, stripe_len, stripe_mean = _stripe_mean_nb(
                    stripe_ring, stripe_pos, stripe_len, stripe_freq, stripe_width,
                    full_r, full_i, _STRIPE_WINDOW,
                )
            if has_trap:
                td = _trap_dist_nb(full_r, full_i, trap_size, trap_shape)
                if td < trap_min:
                    trap_min = td
            if has_iavg:
                sum_abs += math.hypot(full_r, full_i)
            r2 = full_r * full_r + full_i * full_i
            if r2 > bailout:
                escaped = 1
                break
            zr2 = zr * zr + zi * zi
            if r2 < zr2 * (1.0 + glitch_tol):
                zr = full_r - zr_ref[0]
                zi = full_i - zi_ref[0]
                ref_i = 0
            continue
        if mode == 2:
            # Burning Ship z -> (|x| + i|y|)^2 + c.  Writing Z + d = (Zr+zr,
            # Zi+zi) and the reference signs sr = sign(Zr), si = sign(Zi),
            # srp = sign(Zr+zr), sip = sign(Zi+zi), the exact difference is
            #   Re: (Zr+zr)^2 - (Zi+zi)^2 - (Zr^2 - Zi^2)   (no abs in Re!)
            #   Im: 2*(srp*sip*(Zr+zr)*(Zi+zi) - sr*si*Zr*Zi)
            # which is exact across quadrant kinks (no glitch needed).
            sr = 1.0
            si = 1.0
            if Zr < 0.0:
                sr = -1.0
            if Zi < 0.0:
                si = -1.0
            fr = Zr + zr
            fi = Zi + zi
            srp = 1.0
            sip = 1.0
            if fr < 0.0:
                srp = -1.0
            if fi < 0.0:
                sip = -1.0
            if has_de:
                # dF = 2*(p*|Re| + srp*dzr, q*|Im| + sip*dzi) in complex form.
                p_ = srp * sr
                q_ = sip * si
                fr_abs = abs(fr)
                fi_abs = abs(fi)
                ndzr = 2.0 * (p_ * fr_abs * dzr - q_ * fi_abs * dzi) + 1.0
                ndzi = 2.0 * (p_ * fr_abs * dzi + q_ * fi_abs * dzr)
                dzr = ndzr
                dzi = ndzi
            zr = 2.0 * Zr * zr + zr * zr - 2.0 * Zi * zi - zi * zi + dcr_eff
            zi = 2.0 * (srp * sip * fr * fi - sr * si * Zr * Zi) + dci_eff
        elif p == 2:
            if has_de:
                fr = Zr + zr
                fi = Zi + zi
                ndzr = 2.0 * (fr * dzr - fi * dzi)
                ndzi = 2.0 * (fr * dzi + fi * dzr)
                if mode == 0:
                    ndzr += 1.0
                dzr = ndzr
                dzi = ndzi
            nzr = 2.0 * (Zr * zr - Zi * zi) + (zr * zr - zi * zi) + dcr_eff
            nzi = 2.0 * (Zr * zi + Zi * zr) + 2.0 * zr * zi + dci_eff
            zr = nzr
            zi = nzi
        else:
            # General power p: (Z+delta)^p - Z^p = sum_{k=1..p} C(p,k)
            # Z^{p-k} delta^k, evaluated by Horner in delta.
            if has_de:
                fr = Zr + zr
                fi = Zi + zi
                pr_, pi_ = _cpow_nb(fr, fi, p - 1)
                ndzr = p * (pr_ * dzr - pi_ * dzi)
                ndzi = p * (pr_ * dzi + pi_ * dzr)
                if mode == 0:
                    ndzr += 1.0
                dzr = ndzr
                dzi = ndzi
            acc_r = 1.0
            acc_i = 0.0
            for kk in range(p - 1, 0, -1):
                ar = acc_r * zr - acc_i * zi
                ai = acc_r * zi + acc_i * zr
                zpr, zpi = _cpow_nb(Zr, Zi, p - kk)
                comb = 1.0
                for jj in range(kk):
                    comb = comb * (p - jj) / (jj + 1)
                acc_r = ar + comb * zpr
                acc_i = ai + comb * zpi
            zr = acc_r * zr - acc_i * zi + dcr_eff
            zi = acc_r * zi + acc_i * zr + dci_eff

        ref_i += 1
        iters += 1
        if ref_i >= n_ref or not valid[ref_i]:
            glitch = 1
            break
        full_r = zr_ref[ref_i] + zr
        full_i = zi_ref[ref_i] + zi
        if not (math.isfinite(full_r) and math.isfinite(full_i)):
            glitch = 1
            break
        if has_stripe:
            stripe_pos, stripe_len, stripe_mean = _stripe_mean_nb(
                stripe_ring, stripe_pos, stripe_len, stripe_freq, stripe_width,
                full_r, full_i, _STRIPE_WINDOW,
            )
        if has_trap:
            td = _trap_dist_nb(full_r, full_i, trap_size, trap_shape)
            if td < trap_min:
                trap_min = td
        if has_iavg:
            sum_abs += math.hypot(full_r, full_i)
        r2 = full_r * full_r + full_i * full_i
        if r2 > bailout:
            escaped = 1
            break
        zr2 = zr * zr + zi * zi
        if ref_i != 0 and r2 < zr2 * (1.0 + glitch_tol):
            # Rebase: restart the delta from reference index 0 at the full
            # value (delta = full - Z_0; Z_0 is 0 for Mandelbrot/Burning Ship
            # and the view center for Julia), keeping the iteration count.
            zr = full_r - zr_ref[0]
            zi = full_i - zi_ref[0]
            ref_i = 0

    if glitch:
        return -2, nan, nan, nan, nan, nan, nan, nan
    if escaped:
        sm = _smooth_nb(iters, full_r, full_i, bailout, p if mode != 2 else 2)
        zre = full_r if has_zre else nan
        zim = full_i if has_zim else nan
        if has_stripe:
            st = 0.5 + 0.5 * stripe_mean if stripe_len > 0 else 0.5
        else:
            st = nan
        tr = trap_min if has_trap else nan
        if has_de:
            de = _de_nb(full_r, full_i, dzr, dzi, pixel_scale)
        else:
            de = nan
        return iters, sm, zre, zim, st, tr, de, nan

    # interior
    if has_iavg and iters > 0:
        iavg = sum_abs / (iters * 2.0)
    else:
        iavg = nan
    tr = trap_min if has_trap else nan
    return -1, nan, nan, nan, nan, tr, nan, iavg


@numba.njit(parallel=True, cache=True)
def _delta_fast_core(
    zr_ref,
    zi_ref,
    valid,
    dc_r,
    dc_i,
    max_iter,
    bailout,
    glitch_tol,
    has_iavg,
    it,
    smooth,
    iavg,
):
    """Specialized Mandelbrot (power 2) delta iteration: iterations + smooth
    (+ optional interior_avg).

    Bit-identical to the general ``_delta_core`` path for the common case
    (no stripe/trap/DE/z stats) with the per-iteration option branches and
    tuple returns removed — ~1.5x faster on deep zoom frames.
    """
    n = dc_r.size
    n_ref = zr_ref.size
    for i in numba.prange(n):
        x = dc_r[i]
        y = dc_i[i]
        zr = 0.0
        zi = 0.0
        ref_i = 0
        iters = 0
        glitch = 0
        escaped = 0
        full_r = 0.0
        full_i = 0.0
        sum_abs = 0.0
        while iters < max_iter:
            if ref_i >= n_ref or not valid[ref_i]:
                glitch = 1
                break
            Zr = zr_ref[ref_i]
            Zi = zi_ref[ref_i]
            nzr = 2.0 * (Zr * zr - Zi * zi) + (zr * zr - zi * zi) + x
            nzi = 2.0 * (Zr * zi + Zi * zr) + 2.0 * zr * zi + y
            zr = nzr
            zi = nzi
            ref_i += 1
            iters += 1
            if ref_i >= n_ref or not valid[ref_i]:
                glitch = 1
                break
            full_r = zr_ref[ref_i] + zr
            full_i = zi_ref[ref_i] + zi
            if not (math.isfinite(full_r) and math.isfinite(full_i)):
                glitch = 1
                break
            if has_iavg:
                sum_abs += math.hypot(full_r, full_i)
            r2 = full_r * full_r + full_i * full_i
            if r2 > bailout:
                escaped = 1
                break
            zr2 = zr * zr + zi * zi
            if ref_i != 0 and r2 < zr2 * (1.0 + glitch_tol):
                zr = full_r - zr_ref[0]
                zi = full_i - zi_ref[0]
                ref_i = 0
        if glitch:
            it[i] = -2
            smooth[i] = np.nan
            if has_iavg:
                iavg[i] = np.nan
        elif escaped:
            it[i] = iters
            smooth[i] = _smooth_nb(iters, full_r, full_i, bailout, 2)
            if has_iavg:
                iavg[i] = np.nan
        else:
            it[i] = -1
            smooth[i] = np.nan
            if has_iavg:
                if iters > 0:
                    iavg[i] = sum_abs / (iters * 2.0)
                else:
                    iavg[i] = np.nan


@numba.njit(parallel=True, cache=True)
def _delta_core(
    mode,
    zr_ref,
    zi_ref,
    valid,
    dc_r,
    dc_i,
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
    glitch_tol,
    c_re,
    c_im,
    center_re,
    center_im,
    power,
    newton_root,
):
    n = dc_r.size
    for i in numba.prange(n):
        res = _delta_one(
            mode,
            zr_ref,
            zi_ref,
            valid,
            dc_r[i],
            dc_i[i],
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
            glitch_tol,
            c_re,
            c_im,
            center_re,
            center_im,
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
# Stats helpers
# ---------------------------------------------------------------------------

_FLOAT_KEYS = ("smooth", "stripe", "trap", "de", "interior_avg", "z_re", "z_im")


def _make_stats(n: int, stats_needed: set[str]) -> dict[str, np.ndarray]:
    stats: dict[str, np.ndarray] = {"iterations": np.zeros(n, dtype=np.int32)}
    wanted = set(stats_needed) | {"smooth"}
    for key in _FLOAT_KEYS:
        if key in wanted:
            stats[key] = np.full(n, np.nan, dtype=np.float64)
    return stats


def _call_delta_core(
    mode: int,
    orbit: ReferenceOrbit | None,
    dc_r: np.ndarray,
    dc_i: np.ndarray,
    max_iter: int,
    bailout: float,
    stats_needed: set[str],
    *,
    stripe_freq: float,
    stripe_width: float,
    trap_shape,
    trap_size: float,
    pixel_scale: float,
    glitch_tolerance: float,
    c_re: float,
    c_im: float,
    center_re: float,
    center_im: float,
    power: int,
    newton_root: int,
    stats: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    dc_r = np.ascontiguousarray(dc_r, dtype=np.float64)
    dc_i = np.ascontiguousarray(dc_i, dtype=np.float64)
    n = dc_r.size
    if stats is None:
        stats = _make_stats(n, stats_needed)
    else:
        if "iterations" not in stats:
            stats["iterations"] = np.zeros(n, dtype=np.int32)
        if "smooth" not in stats:
            stats["smooth"] = np.full(n, np.nan, dtype=np.float64)
    if orbit is None:
        zr_ref = np.zeros(0, dtype=np.float64)
        zi_ref = np.zeros(0, dtype=np.float64)
        valid = np.zeros(0, dtype=np.bool_)
    else:
        zr_ref = np.ascontiguousarray(orbit.zr, dtype=np.float64)
        zi_ref = np.ascontiguousarray(orbit.zi, dtype=np.float64)
        valid = np.ascontiguousarray(orbit.valid, dtype=np.bool_)

    it = np.ascontiguousarray(stats["iterations"], dtype=np.int32)
    stats["iterations"] = it
    smooth = np.ascontiguousarray(stats["smooth"], dtype=np.float64)
    stats["smooth"] = smooth

    dummy = np.empty(0, dtype=np.float64)

    def opt(key: str):
        if key in stats:
            arr = np.ascontiguousarray(stats[key], dtype=np.float64)
            stats[key] = arr
            return arr, 1
        return dummy, 0

    stripe, has_stripe = opt("stripe")
    trap, has_trap = opt("trap")
    de, has_de = opt("de")
    iavg, has_iavg = opt("interior_avg")
    zre, has_zre = opt("z_re")
    zim, has_zim = opt("z_im")

    if (
        int(mode) == _F_MANDELBROT
        and int(power) == 2
        and not (has_stripe or has_trap or has_de or has_zre or has_zim)
        and orbit is not None
    ):
        _delta_fast_core(
            zr_ref,
            zi_ref,
            valid,
            dc_r,
            dc_i,
            int(max_iter),
            float(bailout),
            float(glitch_tolerance),
            has_iavg,
            it,
            smooth,
            iavg,
        )
        return stats

    _delta_core(
        int(mode),
        zr_ref,
        zi_ref,
        valid,
        dc_r,
        dc_i,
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
        float(glitch_tolerance),
        float(c_re),
        float(c_im),
        float(center_re),
        float(center_im),
        int(power),
        int(newton_root),
    )
    return stats


def _formula_mode(formula: Formula) -> int:
    formula = Formula(formula)
    if formula is Formula.MANDELBROT:
        return _F_MANDELBROT
    if formula is Formula.JULIA:
        return _F_JULIA
    if formula is Formula.BURNING_SHIP:
        return _F_BURNING_SHIP
    return _F_NEWTON


def compute_deltas(
    orbit: ReferenceOrbit,
    pixel_cr: np.ndarray,
    pixel_ci: np.ndarray,
    max_iter: int,
    bailout: float,
    stats_needed: set[str],
    glitch_tolerance: float = 1e-3,
    *,
    stripe_freq: float = 5.0,
    stripe_width: float = 0.0,
    trap_shape="circle",
    trap_size: float = 1.0,
    pixel_scale: float = 0.0,
    formula: Formula = Formula.MANDELBROT,
    c_re: float = 0.0,
    c_im: float = 0.0,
    center_re: float = 0.0,
    center_im: float = 0.0,
    power: int = 2,
    newton_root: int = 0,
) -> dict[str, np.ndarray]:
    """Numba delta iteration for all pixels against ``orbit``.

    ``pixel_cr``/``pixel_ci`` are delta-c offsets from the reference center
    (for Julia: pixel ``z_0`` offsets from the reference ``z_0``).  Returns
    the stats dict convention of the grid kernels; glitched pixels have
    ``iterations == -2`` and NaN float stats.
    """
    mode = _formula_mode(formula)
    return _call_delta_core(
        mode,
        orbit,
        pixel_cr,
        pixel_ci,
        int(max_iter),
        float(bailout),
        stats_needed,
        stripe_freq=stripe_freq,
        stripe_width=stripe_width,
        trap_shape=trap_shape,
        trap_size=trap_size,
        pixel_scale=pixel_scale,
        glitch_tolerance=glitch_tolerance,
        c_re=c_re,
        c_im=c_im,
        center_re=center_re,
        center_im=center_im,
        power=power,
        newton_root=newton_root,
    )


# ---------------------------------------------------------------------------
# Glitch repair
# ---------------------------------------------------------------------------


def _orbit_for_pixel(
    formula: Formula,
    kcfg: KernelConfig,
    center_re,
    center_im,
    delta_r: float,
    delta_i: float,
    max_iter: int,
    precision: int,
) -> ReferenceOrbit:
    """Build a reference orbit at ``center + delta`` for the given formula."""
    formula = Formula(formula)
    power = int(kcfg.power)
    if formula is Formula.JULIA:
        ctx = mpmath.MPContext()
        ctx.dps = max(50, precision + 4)
        z0r = _ctx_mpf(ctx, center_re) + ctx.mpf(delta_r)
        z0i = _ctx_mpf(ctx, center_im) + ctx.mpf(delta_i)
        return _compute_orbit(
            z0r,
            z0i,
            float(kcfg.c_re),
            float(kcfg.c_im),
            max_iter,
            precision,
            abs_formula=False,
            power=power,
        )
    # Mandelbrot / Burning Ship: the parameter c is the pixel coordinate.
    ctx = mpmath.MPContext()
    ctx.dps = max(50, precision + 4)
    cr = _ctx_mpf(ctx, center_re) + ctx.mpf(delta_r)
    ci = _ctx_mpf(ctx, center_im) + ctx.mpf(delta_i)
    return _compute_orbit(
        0,
        0,
        cr,
        ci,
        max_iter,
        precision,
        abs_formula=(formula is Formula.BURNING_SHIP),
        power=power,
    )


def _pixel_scale_for(cfg: RenderRequest) -> float:
    zoom = to_mpf(cfg.view.zoom)
    height = max(1, int(cfg.render.height))
    with mpmath.workdps(max(50, needed_precision(zoom) + 5)):
        return float(mpmath.mpf(3) / (zoom * height))


def glitch_repair(
    cfg: RenderRequest,
    orbit: ReferenceOrbit,
    cr_vec: np.ndarray,
    ci_vec: np.ndarray,
    stats: dict[str, np.ndarray],
    stats_needed: set[str],
    *,
    max_rounds: int = 8,
    glitch_tolerance: float = 1e-3,
    bailout: float | None = None,
) -> dict[str, np.ndarray]:
    """Repair glitched pixels (``iterations == -2``) with fresh references.

    Each round picks one glitched pixel, builds a reference orbit at its
    coordinate (``view.center + delta``) with the iteration budget doubled,
    and re-runs the delta iteration for all currently glitched pixels relative
    to that reference (their delta relative to the new reference is
    ``old_delta - new_ref_delta``).  Pixels that resolve are written back into
    ``stats``.  Rounds continue until no glitched pixels remain or
    ``max_rounds`` is exhausted (unresolved pixels stay at ``-2``).
    """
    cr_vec = np.ascontiguousarray(cr_vec, dtype=np.float64)
    ci_vec = np.ascontiguousarray(ci_vec, dtype=np.float64)
    formula = Formula(cfg.kernel.formula)
    if formula is Formula.NEWTON:
        return stats  # Newton fallback has no glitches (no orbit)

    view = cfg.view
    kcfg = cfg.kernel
    max_iter = int(view.iterations)
    base_ref_iters = int(view.max_reference_iterations) or max_iter
    zoom = to_mpf(view.zoom)
    precision = coordinate_precision(view)
    center_re = to_mpf_at(view.center_re, precision)
    center_im = to_mpf_at(view.center_im, precision)
    bail = float(bailout) if bailout is not None else bailout_for(kcfg, cfg.color)
    pixel_scale = _pixel_scale_for(cfg)
    c_re = float(kcfg.c_re)
    c_im = float(kcfg.c_im)
    mode = _formula_mode(formula)

    attempted = np.zeros(cr_vec.size, dtype=np.bool_)
    for round_i in range(max_rounds):
        glitched = np.flatnonzero(stats["iterations"] == -2)
        if glitched.size == 0:
            break
        # A repair reference must be long enough to cover the pixel's own
        # orbit, so never start below the view's iteration budget (a small
        # max_reference_iterations must not make repair fail wholesale).
        new_max_iter = min(
            max(base_ref_iters * (2 ** (round_i + 1)), max_iter),
            max_iter * 64 + base_ref_iters,
        )
        # Try each glitched pixel as a seed until one resolves something.
        progress = False
        for seed in glitched:
            seed = int(seed)
            if attempted[seed]:
                continue
            attempted[seed] = True
            new_orbit = _orbit_for_pixel(
                formula,
                kcfg,
                center_re,
                center_im,
                float(cr_vec[seed]),
                float(ci_vec[seed]),
                new_max_iter,
                precision,
            )
            rel_r = cr_vec[glitched] - cr_vec[seed]
            rel_i = ci_vec[glitched] - ci_vec[seed]
            sub = _make_stats(glitched.size, stats_needed)
            _call_delta_core(
                mode,
                new_orbit,
                rel_r,
                rel_i,
                max_iter,
                bail,
                stats_needed,
                stripe_freq=cfg.color.stripe_frequency,
                stripe_width=cfg.color.stripe_width,
                trap_shape=cfg.color.trap_shape,
                trap_size=cfg.color.trap_size,
                pixel_scale=pixel_scale,
                glitch_tolerance=glitch_tolerance,
                c_re=c_re,
                c_im=c_im,
                center_re=float(center_re),
                center_im=float(center_im),
                power=int(kcfg.power),
                newton_root=int(kcfg.newton_root),
                stats=sub,
            )
            resolved = sub["iterations"] != -2
            if resolved.any():
                idx = glitched[resolved]
                for key in stats:
                    stats[key][idx] = sub[key][resolved]
                progress = True
                break
        if not progress:
            break
    return stats


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def perturbation_orbit(cfg: RenderRequest) -> ReferenceOrbit | None:
    """Build the shared reference orbit for ``cfg`` (None for fallback formulas).

    Exposed so the render pipeline can compute the mpmath reference orbit once
    per image and pass it to every tile via ``perturbation_grid(..., orbit=)``
    instead of recomputing it per tile.
    """
    view = cfg.view
    kcfg = cfg.kernel
    formula = Formula(kcfg.formula)
    zoom = to_mpf(view.zoom)
    precision = coordinate_precision(view)
    max_ref = int(view.max_reference_iterations) or int(view.iterations)
    center_re = to_mpf_at(view.center_re, precision)
    center_im = to_mpf_at(view.center_im, precision)
    power = int(kcfg.power)
    if formula is Formula.MANDELBROT:
        return reference_orbit(
            center_re, center_im, max_ref, precision=precision, power=power
        )
    if formula is Formula.JULIA:
        return _julia_reference_orbit(
            center_re, center_im, float(kcfg.c_re), float(kcfg.c_im), max_ref,
            precision, power=power,
        )
    if formula is Formula.BURNING_SHIP:
        return _compute_orbit(
            0, 0, center_re, center_im, max_ref, precision, abs_formula=True
        )
    return None


def perturbation_grid(
    cfg: RenderRequest,
    cr_vec: np.ndarray,
    ci_vec: np.ndarray,
    stats_needed: set[str],
    orbit: ReferenceOrbit | None = None,
) -> dict[str, np.ndarray]:
    """Full perturbation orchestration: orbit -> deltas -> repair.

    ``cr_vec``/``ci_vec`` are **delta-c offsets from the view center**
    (``pixel - center`` in complex-plane units, computed in high precision
    and cast to float64); see the module docstring.  The reference orbit is
    built at ``(to_mpf(view.center_re), to_mpf(view.center_im))`` unless a
    precomputed ``orbit`` (from :func:`perturbation_orbit`) is supplied.
    """
    cr_vec = np.ascontiguousarray(cr_vec, dtype=np.float64)
    ci_vec = np.ascontiguousarray(ci_vec, dtype=np.float64)
    n = cr_vec.size
    stats = _make_stats(n, stats_needed)
    if n == 0:
        return stats

    view = cfg.view
    kcfg = cfg.kernel
    formula = Formula(kcfg.formula)
    zoom = to_mpf(view.zoom)
    precision = coordinate_precision(view)
    max_iter = int(view.iterations)
    max_ref = int(view.max_reference_iterations) or max_iter
    center_re = to_mpf_at(view.center_re, precision)
    center_im = to_mpf_at(view.center_im, precision)
    bail = bailout_for(kcfg, cfg.color)
    pixel_scale = _pixel_scale_for(cfg)
    c_re = float(kcfg.c_re)
    c_im = float(kcfg.c_im)

    if orbit is None:
        power = int(kcfg.power)
        if formula is Formula.MANDELBROT:
            orbit = reference_orbit(
                center_re, center_im, max_ref, precision=precision, power=power
            )
        elif formula is Formula.JULIA:
            orbit = _julia_reference_orbit(
                center_re, center_im, c_re, c_im, max_ref, precision, power=power
            )
        elif formula is Formula.BURNING_SHIP:
            orbit = _compute_orbit(
                0, 0, center_re, center_im, max_ref, precision, abs_formula=True
            )
        else:
            orbit = None

    if formula is Formula.NEWTON:
        # Newton is rational with no polynomial perturbation; run a
        # double-double direct iteration (~32 digits, zoom ~1e28) seeded with
        # the full-precision center split into hi+lo float64 parts.
        with mpmath.workdps(precision + 10):
            hi = float(center_re)
            cr_l = float(center_re - mpmath.mpf(hi))
            hi_i = float(center_im)
            ci_l = float(center_im - mpmath.mpf(hi_i))
        has_stripe = "stripe" in stats_needed
        has_trap = "trap" in stats_needed
        has_iavg = "interior_avg" in stats_needed
        stripe_arr = stats["stripe"] if has_stripe else np.empty(0)
        trap_arr = stats["trap"] if has_trap else np.empty(0)
        iavg_arr = stats["interior_avg"] if has_iavg else np.empty(0)
        _newton_dd_core(
            hi, cr_l, hi_i, ci_l, cr_vec, ci_vec,
            max_iter, int(kcfg.power), int(kcfg.newton_root),
            has_stripe, has_trap, has_iavg,
            float(cfg.color.stripe_frequency), float(cfg.color.stripe_width),
            _trap_code(cfg.color.trap_shape), float(cfg.color.trap_size),
            stats["iterations"], stats["smooth"], stripe_arr, trap_arr, iavg_arr,
        )
        if has_stripe:
            stats["stripe"] = stripe_arr
        if has_trap:
            stats["trap"] = trap_arr
        if has_iavg:
            stats["interior_avg"] = iavg_arr
        return stats

    stats = _call_delta_core(
        _formula_mode(formula),
        orbit,
        cr_vec,
        ci_vec,
        max_iter,
        bail,
        stats_needed,
        stripe_freq=cfg.color.stripe_frequency,
        stripe_width=cfg.color.stripe_width,
        trap_shape=cfg.color.trap_shape,
        trap_size=cfg.color.trap_size,
        pixel_scale=pixel_scale,
        glitch_tolerance=1e-3,
        c_re=c_re,
        c_im=c_im,
        center_re=float(center_re),
        center_im=float(center_im),
        power=int(kcfg.power),
        newton_root=int(kcfg.newton_root),
        stats=stats,
    )

    if orbit is not None and np.any(stats["iterations"] == -2):
        stats = glitch_repair(
            cfg,
            orbit,
            cr_vec,
            ci_vec,
            stats,
            stats_needed,
            bailout=bail,
        )
    return stats
