"""Perturbation-based deep-zoom engine.

Coordinate convention (shared with ``render.py``)
-------------------------------------------------
``cr_vec``/``ci_vec`` passed to :func:`perturbation_grid` and
:func:`compute_deltas` are **offsets from the view center** in complex-plane
units (scaled past zoom 1e280, see :func:`.precision.offset_unit`).  Absolute float64 coordinates collapse to one value beyond zoom ~1e13;
offsets do not.

Algorithm
---------
* One high-precision reference orbit is iterated at the view center in
  fixed-point integer arithmetic and dumped to float64.
* Every pixel iterates only its difference ``d`` from that orbit.  When
  ``|Z + d| < |d|``, or the reference has escaped, the pixel **rebases**:
  ``d`` becomes the full value and continues against the *critical* orbit from
  index 0.  One reference therefore serves every pixel; there is no glitch
  detection or repair pass.
* For ``z^p + c`` the steps where ``d`` is negligible against ``Z`` are linear
  in ``(d, dc)``.  :mod:`.bla` precomputes the composition of 2, 4, 8, ...
  such steps, so a pixel crosses long stretches of its orbit in one
  multiply-add.  The same coefficients advance ``dz/dc``, so distance
  estimates and surface normals come along for free.  The Burning Ship does the
  same with 2x2 matrices.
* Past zoom 1e280 offsets and coefficients leave float64's exponent range;
  :mod:`.deep` carries their exponents separately.

Reference layout: index 0 is always the critical point ``Z = 0``.  Mandelbrot
and Burning Ship pixels start there.  Julia pixels start at ``orbit.start``,
the orbit of the view center, stored after the critical orbit: rebasing onto
the view center instead would round away exactly the digits that distinguish
neighbouring pixels.

Newton is rational and has no such expansion; it runs double-double direct
iteration (~32 digits, zoom ~1e28).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import mpmath
import numba
import numpy as np

from . import gpu
from .bla import (
    BlaTable,
    _bla_pixel,
    _ship_jacobian_nb,
    _ship_pixel,
    _ship_step_nb,
    _shorter_nb,
    bla_core,
    build_bla,
    build_ship_bla,
    ship_core,
    skip_tolerance,
)
from .config import Formula, RenderRequest
from .deep import TINY_LOG2, TinyValues, WideTable, build_wide, wide_core
from .kernels import (
    _F_BURNING_SHIP,
    _F_JULIA,
    _F_MANDELBROT,
    _F_NEWTON,
    _NEWTON_SMOOTH_STEP,
    _STRIPE_RING,
    _de_normal_nb,
    _newton_grad_nb,
    _newton_smooth_nb,
    _smooth_nb,
    _stripe_finish_nb,
    _stripe_term_nb,
    _trap_code,
    _trap_dist_nb,
    bailout_for,
)
from .precision import coordinate_precision, needed_precision, offset_unit, to_mpf, to_mpf_at

__all__ = [
    "ReferenceOrbit",
    "reference_orbit",
    "compute_deltas",
    "perturbation_grid",
    "perturbation_orbit",
]

# Entries past this magnitude are useless as float64 references: every pixel
# near them has long escaped.
_ORBIT_ABS_LIMIT = 1e12


@dataclass(frozen=True)
class ReferenceOrbit:
    """Reference orbit dumped to float64.

    ``zr[:n_crit]`` is the critical orbit (index 0 is ``Z = 0``).  ``start`` is
    where pixels begin: 0, or for Julia the index of the view-center orbit
    appended after the critical one.
    """

    zr: np.ndarray
    zi: np.ndarray
    final_n: int  # last index of the orbit pixels start on
    n_crit: int
    start: int = 0
    tiny: TinyValues | None = None  # values that underflow, for zooms past 1e280
    _bla: dict[tuple, BlaTable | WideTable] = field(default_factory=dict, repr=False, compare=False)

    def _table(self, key: tuple, build):
        table = self._bla.get(key)
        if table is None:
            table = build()
            self._bla.clear()  # animations change dc_max every frame
            self._bla[key] = table
        return table

    def bla(
        self, power: int, has_c: bool, dc_max: float, bailout: float, eps: float
    ) -> BlaTable:
        """Skip table for pixels within ``dc_max`` of the center (cached)."""
        key = (power, has_c, dc_max, bailout, eps)
        return self._table(key, lambda: build_bla(self.zr, self.zi, self.n_crit, *key))

    def ship_bla(self, dc_max: float, bailout: float, eps: float) -> BlaTable:
        """:meth:`bla` for the Burning Ship."""
        return self._table(
            ("ship", dc_max, bailout, eps),
            lambda: build_ship_bla(self.zr, self.zi, self.n_crit, dc_max, bailout, eps),
        )

    def wide_bla(
        self, power: int, has_c: bool, dc_log2: float, bailout: float, eps: float
    ) -> WideTable:
        """:meth:`bla` with extended exponents; ``dc_log2`` is ``log2(dc_max)``."""
        key = (power, has_c, dc_log2, bailout, eps)
        return self._table(
            ("wide", *key), lambda: build_wide(self.zr, self.zi, self.tiny, self.n_crit, *key)
        )


def _iterate_fixed(
    z0r, z0i, cr, ci, max_iter: int, digits: int, power: int, abs_formula: bool
) -> tuple[np.ndarray, np.ndarray, TinyValues]:
    """Iterate ``z -> z^p + c`` in fixed point; return the float64 orbit.

    Python integers with ``bits`` fractional bits: exact products, one shift
    per step.  Same digits as mpmath floats at roughly 20x the speed.
    """
    bits = int(math.ceil(max(digits, 30) * 3.3219281)) + 64
    fix = mpmath.libmp.to_fixed
    x, y = fix(z0r._mpf_, bits), fix(z0i._mpf_, bits)
    a, b = fix(cr._mpf_, bits), fix(ci._mpf_, bits)
    one = 1 << bits
    limit = int(_ORBIT_ABS_LIMIT) << bits
    zr = np.empty(max_iter + 1)
    zi = np.empty(max_iter + 1)
    tiny = []

    def store(n):
        zr[n], zi[n] = x / one, y / one
        if max(x.bit_length(), y.bit_length()) <= tiny_bits:
            k = max(x.bit_length(), y.bit_length())
            tiny.append((n, x / (1 << k), y / (1 << k), k - bits if k else 0))

    tiny_bits = bits + TINY_LOG2 + 1
    n = 0
    store(0)
    while n < max_iter:
        if abs_formula:
            x, y = abs(x), abs(y)
        if power == 2:
            x, y = ((x * x - y * y) >> bits) + a, ((x * y) >> (bits - 1)) + b
        else:
            u, v = x, y
            for _ in range(power - 1):
                u, v = (u * x - v * y) >> bits, (u * y + v * x) >> bits
            x, y = u + a, v + b
        n += 1
        store(n)
        if abs(x) > limit or abs(y) > limit:
            break
    index, *rest = np.array(tiny, dtype=np.float64).reshape(-1, 4).T
    return zr[: n + 1].copy(), zi[: n + 1].copy(), TinyValues(index.astype(np.int64), *rest)


def reference_orbit(
    cr: "mpmath.mpf",
    ci: "mpmath.mpf",
    max_iter: int,
    precision: int | None = None,
    power: int = 2,
    abs_formula: bool = False,
) -> ReferenceOrbit:
    """High-precision critical orbit ``Z_0 = 0, Z_{n+1} = Z_n^p + c``.

    ``precision`` is in decimal digits (default: the current mpmath setting).
    ``abs_formula`` selects the Burning Ship map.  Stops early once the orbit
    passes 1e12.
    """
    digits = max(50, precision if precision is not None else mpmath.mp.dps)
    zero = mpmath.mpf(0)
    zr, zi, tiny = _iterate_fixed(
        zero, zero, to_mpf(cr), to_mpf(ci), int(max_iter), digits, max(1, int(power)),
        abs_formula,
    )
    return ReferenceOrbit(zr=zr, zi=zi, final_n=zr.size - 1, n_crit=zr.size, tiny=tiny)


def _julia_reference_orbit(
    center_re, center_im, c_re, c_im, max_iter: int, precision: int, power: int
) -> ReferenceOrbit:
    """Critical orbit of ``c`` followed by the orbit of the view center."""
    digits = max(50, int(precision))
    crit = reference_orbit(c_re, c_im, max_iter, digits, power)
    zr, zi, tiny = _iterate_fixed(
        center_re, center_im, c_re, c_im, int(max_iter), digits, max(1, int(power)), False
    )
    return ReferenceOrbit(
        zr=np.concatenate([crit.zr, zr]),
        zi=np.concatenate([crit.zi, zi]),
        final_n=crit.n_crit + zr.size - 1,
        n_crit=crit.n_crit,
        start=crit.n_crit,
        tiny=TinyValues(
            np.concatenate([crit.tiny.index, tiny.index + crit.n_crit]),
            *(np.concatenate(pair) for pair in zip(crit.tiny[1:], tiny[1:])),
        ),
    )


# ---------------------------------------------------------------------------
# General delta iteration: Burning Ship, orbit traps, final-z statistics
# ---------------------------------------------------------------------------


@numba.njit(cache=True, inline="always")
def _cpow_nb(zr, zi, p):
    """Complex integer power by repeated multiplication (small p)."""
    rr = 1.0
    ri = 0.0
    for _ in range(p):
        rr, ri = rr * zr - ri * zi, rr * zi + ri * zr
    return rr, ri


@numba.njit(cache=True)
def _delta_pixel(
    i, ring,
    mode, zr_ref, zi_ref, n_crit, start, dc_r, dc_i, max_iter, bailout, power,
    pixel_scale, stripe_freq, stripe_width, trap_shape, trap_size,
    it, smooth, stripe, trap, de, nx, ny, iavg, zre, zim,
):
    """Iterate pixel ``i`` step by step; same ground rules as ``bla._bla_pixel``.

    The derivative is a full 2x2 Jacobian because Burning Ship is not
    holomorphic; it is carried in units of one pixel so it stays near 1 at any
    depth.
    """
    n_ref = zr_ref.size
    p = power if power >= 1 else 1
    has_trap = trap.size > 0
    has_grad = de.size > 0 or nx.size > 0
    has_stripe = stripe.size > 0
    has_iavg = iavg.size > 0
    ring_n = 0
    julia = mode == _F_JULIA
    x = 0.0 if julia else dc_r[i]
    y = 0.0 if julia else dc_i[i]
    zr = dc_r[i] if julia else 0.0
    zi = dc_i[i] if julia else 0.0
    # Jacobian of z with respect to the pixel position (re, im).
    jxx = pixel_scale if julia else 0.0
    jxy = 0.0
    jyx = 0.0
    jyy = pixel_scale if julia else 0.0
    inject = 0.0 if julia else pixel_scale
    m = start
    fr = zr_ref[m] + zr
    fi = zi_ref[m] + zi
    trap_min = math.inf
    if has_trap and (fr != 0.0 or fi != 0.0):
        # z_0 = 0 lies on the point/cross/diagonal traps; skip it.
        trap_min = _trap_dist_nb(fr, fi, trap_size, trap_shape)
    sum_abs = 0.0
    iters = 0
    escaped = False
    while iters < max_iter:
        Zr = zr_ref[m]
        Zi = zi_ref[m]
        if mode == _F_BURNING_SHIP:
            if has_grad:
                jxx, jxy, jyx, jyy = _ship_jacobian_nb(
                    fr, fi, jxx, jxy, jyx, jyy, inject
                )
            zr, zi = _ship_step_nb(Zr, Zi, zr, zi, x, y)
        else:
            if has_grad:
                qr, qi = _cpow_nb(fr, fi, p - 1)
                a = p * qr
                b = p * qi
                jxx, jyx = a * jxx - b * jyx + inject, b * jxx + a * jyx
                jxy, jyy = a * jxy - b * jyy, b * jxy + a * jyy + inject
            if p == 2:
                ar = 2.0 * Zr + zr
                ai = 2.0 * Zi + zi
            else:
                # (Z+d)^p - Z^p = d * sum_k C(p,k) Z^(p-k) d^(k-1), Horner in d
                ar = 1.0
                ai = 0.0
                comb = 1.0
                for k in range(p - 1, 0, -1):
                    comb = comb * (k + 1) / (p - k)
                    qr, qi = _cpow_nb(Zr, Zi, p - k)
                    ar, ai = (
                        ar * zr - ai * zi + comb * qr,
                        ar * zi + ai * zr + comb * qi,
                    )
            zr, zi = ar * zr - ai * zi + x, ar * zi + ai * zr + y
        m += 1
        iters += 1
        fr = zr_ref[m] + zr
        fi = zi_ref[m] + zi
        if has_stripe:
            ring[ring_n % _STRIPE_RING, 0] = fr
            ring[ring_n % _STRIPE_RING, 1] = fi
            ring_n += 1
        if has_trap:
            t = _trap_dist_nb(fr, fi, trap_size, trap_shape)
            if t < trap_min:
                trap_min = t
        r2 = fr * fr + fi * fi
        if has_iavg:
            sum_abs += math.sqrt(r2)
        if r2 > bailout:
            escaped = True
            break
        if _shorter_nb(fr, fi, zr, zi) or m == n_ref - 1 or m == n_crit - 1:
            zr = fr
            zi = fi
            m = 0

    if escaped:
        it[i] = iters
        degree = 2 if mode == _F_BURNING_SHIP else p
        smooth[i] = _smooth_nb(iters, fr, fi, bailout, degree)
        if has_grad:
            r = math.hypot(fr, fi)
            gx = (fr * jxx + fi * jyx) / r
            gy = (fr * jxy + fi * jyy) / r
            d, ux, uy = _de_normal_nb(r, gx, gy)
            if de.size:
                de[i] = d
            if nx.size:
                nx[i] = ux
                ny[i] = uy
        if has_stripe:
            stripe[i] = _stripe_finish_nb(
                ring, ring_n, stripe_freq, stripe_width, smooth[i] - iters, degree
            )
        if zre.size:
            zre[i] = fr
        if zim.size:
            zim[i] = fi
    else:
        it[i] = -1
        if has_iavg and iters > 0:
            iavg[i] = sum_abs / (iters * 2.0)
    if has_trap:
        trap[i] = trap_min


@numba.njit(parallel=True, cache=True)
def _delta_core(
    mode, zr_ref, zi_ref, n_crit, start, dc_r, dc_i, max_iter, bailout, power,
    pixel_scale, stripe_freq, stripe_width, trap_shape, trap_size,
    it, smooth, stripe, trap, de, nx, ny, iavg, zre, zim,
):
    """Step-by-step delta iteration.  Zero-length output arrays are skipped."""
    for i in numba.prange(dc_r.size):
        ring = np.empty((_STRIPE_RING if stripe.size > 0 else 0, 2))
        _delta_pixel(
            i, ring,
            mode, zr_ref, zi_ref, n_crit, start, dc_r, dc_i, max_iter, bailout, power,
            pixel_scale, stripe_freq, stripe_width, trap_shape, trap_size,
            it, smooth, stripe, trap, de, nx, ny, iavg, zre, zim,
        )


# ---------------------------------------------------------------------------
# Newton: double-double direct iteration (hi + lo pairs, ~32 digits)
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


@numba.njit(cache=True)
def _newton_dd_one(
    cr_h, cr_l, ci_h, ci_l, dcr, dci,
    max_iter, power, newton_root, has_stripe, has_trap, has_iavg, has_grad, pixel_scale,
    stripe_freq, stripe_width, trap_shape, trap_size,
):
    """Newton's method in double-double arithmetic for deep-zoom views.

    Returns (iterations, smooth, stripe, trap, iavg, de, nx, ny).  ``cr_h + cr_l`` is the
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
    sm = nan
    de = nan
    ux = nan
    uy = nan
    dzr = pixel_scale
    dzi = 0.0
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
        dr_h, dr_l = _dd_mul(pr_h, pr_l, float(p), 0.0)  # p is no power of two
        di_h, di_l = _dd_mul(pi_h, pi_l, float(p), 0.0)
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
        step = math.hypot(qr_h, qi_h)
        if sm != sm:
            if has_grad:
                dzr, dzi, de, ux, uy = _newton_grad_nb(zr_h, zi_h, qr_h, qi_h, dzr, dzi, p)
            if step < _NEWTON_SMOOTH_STEP:
                sm = _newton_smooth_nb(n, step)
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
            if all_basins:
                sm += k_root * (20.0 / p)
            st = 0.5 + 0.5 * (stripe_sum / stripe_count) if (has_stripe and stripe_count > 0) else (0.5 if has_stripe else nan)
            tr = trap_min if has_trap else nan
            return n, sm, st, tr, nan, de, ux, uy
    iavg = nan
    steps = n if n > 0 else max_iter
    if has_iavg and steps > 0:
        iavg = sum_abs / (steps * 2.0)
    tr = trap_min if has_trap else nan
    st = 0.5 + 0.5 * (stripe_sum / stripe_count) if (has_stripe and stripe_count > 0) else (0.5 if has_stripe else nan)
    return -1, nan, st, tr, iavg, nan, nan, nan


@numba.njit(parallel=True, cache=True)
def _newton_dd_core(
    cr_h, cr_l, ci_h, ci_l, dc_r, dc_i,
    max_iter, power, newton_root, has_stripe, has_trap, has_iavg, pixel_scale,
    stripe_freq, stripe_width, trap_shape, trap_size,
    it, smooth, stripe, trap, iavg, de, nx, ny,
):
    n = dc_r.size
    for i in numba.prange(n):
        res = _newton_dd_one(
            cr_h, cr_l, ci_h, ci_l, dc_r[i], dc_i[i],
            max_iter, power, newton_root, has_stripe, has_trap, has_iavg,
            de.size > 0 or nx.size > 0, pixel_scale,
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
        if de.size:
            de[i] = res[5]
        if nx.size:
            nx[i] = res[6]
            ny[i] = res[7]


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

_FLOAT_KEYS = ("smooth", "stripe", "trap", "de", "nx", "ny", "interior_avg", "z_re", "z_im")
_FORMULA_MODE = {
    Formula.MANDELBROT: _F_MANDELBROT,
    Formula.JULIA: _F_JULIA,
    Formula.BURNING_SHIP: _F_BURNING_SHIP,
    Formula.NEWTON: _F_NEWTON,
}


def _make_stats(n: int, stats_needed: set[str]) -> dict[str, np.ndarray]:
    stats: dict[str, np.ndarray] = {"iterations": np.zeros(n, dtype=np.int32)}
    wanted = set(stats_needed) | {"smooth"}
    for key in _FLOAT_KEYS:
        if key in wanted:
            stats[key] = np.full(n, np.nan, dtype=np.float64)
    return stats


def compute_deltas(
    orbit: ReferenceOrbit,
    pixel_cr: np.ndarray,
    pixel_ci: np.ndarray,
    max_iter: int,
    bailout: float,
    stats_needed: set[str],
    *,
    stripe_freq: float = 5.0,
    stripe_width: float = 0.0,
    trap_shape="circle",
    trap_size: float = 1.0,
    pixel_scale: float = 1.0,
    formula: Formula = Formula.MANDELBROT,
    power: int = 2,
    dc_max: float = 0.0,
    unit: int = 0,
    use_bla: bool = True,
) -> dict[str, np.ndarray]:
    """Iterate all pixels against ``orbit``.

    ``pixel_cr``/``pixel_ci`` are offsets from the reference center (for Julia:
    from the reference ``z_0``).  ``dc_max`` is the largest offset of the whole
    image, so tiles can share one skip table.  All three and ``pixel_scale``
    are in units of ``2^unit`` (see :func:`.precision.offset_unit`).
    ``use_bla=False`` forces the step-by-step path.
    """
    mode = _FORMULA_MODE[Formula(formula)]
    if mode == _F_NEWTON:
        raise ValueError("Newton has no delta iteration; use perturbation_grid")
    dc_r = np.ascontiguousarray(pixel_cr, dtype=np.float64)
    dc_i = np.ascontiguousarray(pixel_ci, dtype=np.float64)
    stats = _make_stats(dc_r.size, stats_needed)
    none = np.empty(0)
    out = {k: stats.get(k, none) for k in _FLOAT_KEYS}
    skips = use_bla and int(power) >= 2 and not any(k in stats for k in ("trap", "z_re", "z_im"))
    if unit and (mode == _F_BURNING_SHIP or not skips):
        raise ValueError(
            "past zoom 1e280 only mandelbrot and julia (power >= 2, no orbit trap) are supported"
        )
    if skips:
        if dc_r.size:
            dc_max = max(dc_max, float(np.hypot(dc_r, dc_i).max()))
        common = (
            float(pixel_scale), float(stripe_freq), float(stripe_width),
            stats["iterations"], out["smooth"], out["stripe"], out["de"], out["nx"],
            out["ny"], out["interior_avg"],
        )
        ref = (orbit.n_crit, orbit.start)
        eps = skip_tolerance(int(power), "stripe" in stats)
        if mode == _F_BURNING_SHIP:
            table = orbit.ship_bla(dc_max, float(bailout), eps)
            gpu.iterate(
                ship_core, _ship_pixel,
                orbit.zr, orbit.zi, *ref, *table, dc_r, dc_i, int(max_iter), float(bailout),
                *common,
            )
            return stats
        has_c = mode == _F_MANDELBROT
        if unit:
            dc_log2 = math.log2(max(dc_max, 1e-300)) + unit
            table = orbit.wide_bla(int(power), has_c, dc_log2, float(bailout), eps)
            wide_core(
                has_c, orbit.zr, orbit.zi, *orbit.tiny, *ref, *table, dc_r, dc_i, float(unit),
                int(max_iter), float(bailout), int(power), *common,
            )
            return stats
        table = orbit.bla(int(power), has_c, dc_max, float(bailout), eps)
        gpu.iterate(
            bla_core, _bla_pixel,
            has_c, orbit.zr, orbit.zi, *ref, *table, dc_r, dc_i,
            int(max_iter), float(bailout), int(power), *common,
        )
        return stats
    gpu.iterate(
        _delta_core, _delta_pixel,
        mode, orbit.zr, orbit.zi, orbit.n_crit, orbit.start, dc_r, dc_i,
        int(max_iter), float(bailout), int(power), float(pixel_scale),
        float(stripe_freq), float(stripe_width), _trap_code(trap_shape), float(trap_size),
        stats["iterations"], out["smooth"], out["stripe"], out["trap"], out["de"],
        out["nx"], out["ny"], out["interior_avg"], out["z_re"], out["z_im"],
    )
    return stats


def perturbation_orbit(cfg: RenderRequest) -> ReferenceOrbit | None:
    """Reference orbit for ``cfg``, shared by all tiles (None for Newton)."""
    view = cfg.view
    kcfg = cfg.kernel
    formula = Formula(kcfg.formula)
    if formula is Formula.NEWTON:
        return None
    precision = coordinate_precision(view)
    # Never shorter than the pixels need: restarting a pixel whose difference is
    # still tiny would round that difference away.
    max_ref = max(int(view.max_reference_iterations), int(view.iterations))
    center_re = to_mpf_at(view.center_re, precision)
    center_im = to_mpf_at(view.center_im, precision)
    if formula is Formula.JULIA:
        return _julia_reference_orbit(
            center_re, center_im, to_mpf_at(kcfg.c_re, precision),
            to_mpf_at(kcfg.c_im, precision), max_ref, precision, int(kcfg.power),
        )
    ship = formula is Formula.BURNING_SHIP
    return reference_orbit(
        center_re, center_im, max_ref, precision, 2 if ship else int(kcfg.power), ship
    )


def _view_scale(cfg: RenderRequest) -> tuple[float, float]:
    """(size of one pixel, half-diagonal of the view) in units of ``2^offset_unit``."""
    zoom = to_mpf(cfg.view.zoom)
    w, h = max(1, int(cfg.render.width)), max(1, int(cfg.render.height))
    with mpmath.workdps(max(50, needed_precision(zoom) + 5)):
        px = float(mpmath.ldexp(mpmath.mpf(3) / (zoom * h), -offset_unit(zoom)))
    return px, 0.5 * px * math.hypot(w + 2, h + 2)


def perturbation_grid(
    cfg: RenderRequest,
    cr_vec: np.ndarray,
    ci_vec: np.ndarray,
    stats_needed: set[str],
    orbit: ReferenceOrbit | None = None,
) -> dict[str, np.ndarray]:
    """Iterate pixels given as offsets from the view center.

    Offsets are in units of ``2^offset_unit(zoom)``: 1 up to zoom 1e280.

    ``orbit`` is an optional precomputed :func:`perturbation_orbit`; it must
    have been built at the same center.
    """
    view = cfg.view
    kcfg = cfg.kernel
    color = cfg.color
    if Formula(kcfg.formula) is Formula.NEWTON:
        return _newton_grid_dd(cfg, cr_vec, ci_vec, stats_needed)
    if orbit is None:
        orbit = perturbation_orbit(cfg)
    pixel_scale, half_diag = _view_scale(cfg)
    return compute_deltas(
        orbit, cr_vec, ci_vec, int(view.iterations), bailout_for(kcfg, color), stats_needed,
        stripe_freq=color.stripe_frequency, stripe_width=color.stripe_width,
        trap_shape=color.trap_shape, trap_size=color.trap_size,
        pixel_scale=pixel_scale, formula=kcfg.formula, power=int(kcfg.power),
        dc_max=half_diag, unit=offset_unit(view.zoom),
    )


def _newton_grid_dd(
    cfg: RenderRequest, cr_vec: np.ndarray, ci_vec: np.ndarray, stats_needed: set[str]
) -> dict[str, np.ndarray]:
    """Double-double Newton iteration seeded with the split view center."""
    cr_vec = np.ascontiguousarray(cr_vec, dtype=np.float64)
    ci_vec = np.ascontiguousarray(ci_vec, dtype=np.float64)
    view = cfg.view
    kcfg = cfg.kernel
    stats = _make_stats(cr_vec.size, stats_needed)
    precision = coordinate_precision(view)
    with mpmath.workdps(precision + 10):
        center_re = to_mpf_at(view.center_re, precision)
        center_im = to_mpf_at(view.center_im, precision)
        re_hi, im_hi = float(center_re), float(center_im)
        re_lo, im_lo = float(center_re - re_hi), float(center_im - im_hi)
    none = np.empty(0)
    _newton_dd_core(
        re_hi, re_lo, im_hi, im_lo, cr_vec, ci_vec,
        int(view.iterations), int(kcfg.power), int(kcfg.newton_root),
        "stripe" in stats, "trap" in stats, "interior_avg" in stats,
        _view_scale(cfg)[0], float(cfg.color.stripe_frequency), float(cfg.color.stripe_width),
        _trap_code(cfg.color.trap_shape), float(cfg.color.trap_size),
        stats["iterations"], stats["smooth"], stats.get("stripe", none),
        stats.get("trap", none), stats.get("interior_avg", none),
        stats.get("de", none), stats.get("nx", none), stats.get("ny", none),
    )
    return stats
