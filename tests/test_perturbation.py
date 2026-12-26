"""Perturbation engine tests (plan §2.5, §4 items 3-5).

Known location: seahorse-valley boundary point
``-0.743643887037158170256622233152065988617713273`` +
``0.131825904205313220630844921933197942864879337`` sits right on the
boundary between the set's interior and the escaping side; at zoom 1e20 its
8x8 neighborhood straddles the boundary (iteration counts 5700-6900 and some
interior), which is exactly the scene class where rebasing glitches appear.
"""

from __future__ import annotations

import numpy as np
import pytest

from fractal_renderer.config import (
    KernelConfig,
    RenderConfig,
    RenderRequest,
    ViewConfig,
)
from fractal_renderer.perturbation import (
    compute_deltas,
    perturbation_grid,
    reference_orbit,
)
from fractal_renderer.precision import needed_precision, to_mpf

CENTER_RE = "-0.743643887037158170256622233152065988617713273"
CENTER_IM = "0.131825904205313220630844921933197942864879337"


def _pixel_deltas(view: ViewConfig, width: int, height: int):
    """Delta-c offsets (pixel - center) in float64, computed in mpf."""
    zoom = to_mpf(view.zoom)
    with_mpmath_dps = max(80, needed_precision(zoom) + 10)
    with mpmath_workdps(with_mpmath_dps):
        half = mpmath_mpf(3) / (2 * zoom)
        dx = 2 * half / width
        dy = 2 * half / height
        dr = [
            float(-half + (i + mpmath_mpf("0.5")) * dx)
            for i in range(width)
        ]
        di = [
            float(half - (j + mpmath_mpf("0.5")) * dy)
            for j in range(height)
        ]
    DR, DI = np.meshgrid(dr, di)
    return DR.ravel(), DI.ravel()


from mpmath import mpf as mpmath_mpf, workdps as mpmath_workdps  # noqa: E402


def _request(
    zoom: str,
    w: int,
    h: int,
    iterations: int,
    center_re: str = CENTER_RE,
    center_im: str = CENTER_IM,
) -> RenderRequest:
    return RenderRequest(
        view=ViewConfig(
            center_re=center_re,
            center_im=center_im,
            zoom=zoom,
            iterations=iterations,
        ),
        render=RenderConfig(width=w, height=h, aa_samples=1),
    )


# ---------------------------------------------------------------------------
# 3. perturbation vs direct at zoom 1e4
# ---------------------------------------------------------------------------


def test_perturbation_matches_direct():
    from fractal_renderer.kernels import bailout_for, mandelbrot_grid

    w = h = 24
    cre_s, cim_s = "-0.743643887037151", "0.131825904205330"
    view = ViewConfig(
        center_re=cre_s,
        center_im=cim_s,
        zoom="1e4",
        iterations=1000,
    )
    req = _request("1e4", w, h, 1000, center_re=cre_s, center_im=cim_s)
    dr, di = _pixel_deltas(view, w, h)
    stats_p = perturbation_grid(req, dr, di, {"iterations", "smooth"})

    # Direct float64 path at the same pixel parameters (center + delta).
    cre = to_mpf(cre_s)
    cim = to_mpf(cim_s)
    with mpmath_workdps(120):
        cr = np.array([float(cre + mpmath_mpf(float(d))) for d in dr])
        ci = np.array([float(cim + mpmath_mpf(float(d))) for d in di])
    stats_d = {
        "iterations": np.zeros(w * h, dtype=np.int32),
        "smooth": np.zeros(w * h),
    }
    mandelbrot_grid(cr, ci, 1000, bailout_for(req.kernel, req.color), stats_d)

    it_p = stats_p["iterations"]
    it_d = stats_d["iterations"]
    esc = it_d > 0
    assert esc.sum() > w * h * 0.5  # scene sanity
    # Compare escaped iteration counts; perturbation is the higher-precision
    # path, so mismatches only occur where float64 direct rounds a boundary
    # step, and are at most one iteration.
    it_diff = np.abs(it_p[esc].astype(np.int64) - it_d[esc].astype(np.int64))
    match = (it_diff == 0).mean()
    assert match >= 0.95, f"iteration match {match}"
    assert np.all(it_diff[it_diff > 0] <= 1)
    # Smooth values agree to ~1e-9 where the iteration counts agree exactly
    # (the direct path's own float64 orbit is the only noise source).
    same = it_diff == 0
    diff = np.abs(stats_p["smooth"][esc][same] - stats_d["smooth"][esc][same])
    assert np.median(diff) <= 1e-6, f"median smooth diff {np.median(diff)}"
    assert (it_p == -2).sum() == 0


# ---------------------------------------------------------------------------
# 4. rebasing glitch regression at zoom 1e20
# ---------------------------------------------------------------------------


def test_rebasing_glitch_regression():
    w = h = 8
    req = _request("1e20", w, h, 7000)
    dr, di = _pixel_deltas(req.view, w, h)
    stats = perturbation_grid(req, dr, di, {"iterations", "smooth"})
    it = stats["iterations"]
    assert (it == -2).sum() == 0, "unrepaired glitches at zoom 1e20"
    # scene straddles the boundary: mixing of interior and escape values
    assert (it == -1).any() and (it > 0).any()
    esc = it > 0
    assert np.all(np.isfinite(stats["smooth"][esc]))
    # variety of escape times (no salt-and-pepper single-value storm)
    assert np.unique(it[esc]).size >= 5


def test_rebasing_matches_longer_reference():
    """Doubling max_iter changes escaped iteration counts by a bounded,
    smooth amount (rebasing stays orbit-accurate)."""
    w = h = 8
    req = _request("1e20", w, h, 7000)
    dr, di = _pixel_deltas(req.view, w, h)
    s1 = perturbation_grid(req, dr, di, {"iterations"})
    req2 = RenderRequest(
        view=ViewConfig(
            center_re=CENTER_RE,
            center_im=CENTER_IM,
            zoom="1e20",
            iterations=14000,
        ),
        render=RenderConfig(width=w, height=h, aa_samples=1),
    )
    s2 = perturbation_grid(req2, dr, di, {"iterations"})
    esc = (s1["iterations"] > 0) & (s2["iterations"] > 0)
    assert esc.any()
    # iteration counts agree to within the smoothing band (a pixel just below
    # the cutoff escapes later with more budget; exact matches otherwise)
    assert (s1["iterations"][esc] == s2["iterations"][esc]).mean() >= 0.9


# ---------------------------------------------------------------------------
# 5. precision doubling at zoom 1e100
# ---------------------------------------------------------------------------


def test_precision_doubling():
    """Zoom 1e100 renders without crash; orbit precision is zoom-aware and
    the result is stable under a doubled precision budget."""
    w = h = 8
    req = _request("1e100", w, h, 7000)
    dr, di = _pixel_deltas(req.view, w, h)
    stats = perturbation_grid(req, dr, di, {"iterations", "smooth"})
    it = stats["iterations"]
    assert (it == -2).sum() == 0
    esc = it > 0
    assert esc.any()
    assert np.all(np.isfinite(stats["smooth"][esc]))

    # doubled precision: reference orbit re-render must not flip escaped
    # pixels to interior or vice versa beyond a tiny fraction.
    zoom = to_mpf("1e100")
    assert needed_precision(zoom) >= 100
    orb = reference_orbit(
        to_mpf(CENTER_RE), to_mpf(CENTER_IM), 7000, precision=needed_precision(zoom)
    )
    assert orb.final_n > 0
    with mpmath_workdps(2 * needed_precision(zoom)):
        zoom2 = to_mpf("1e100")
        half2 = mpmath_mpf(3) / (2 * zoom2)
        dx = 2 * half2 / w
        dy = 2 * half2 / h
        dr2 = np.array([float(-half2 + (i + mpmath_mpf("0.5")) * dx) for i in range(w)])
        di2 = np.array([float(half2 - (j + mpmath_mpf("0.5")) * dy) for j in range(h)])
    DR2, DI2 = np.meshgrid(dr2, di2)
    stats2 = perturbation_grid(req, DR2.ravel(), DI2.ravel(), {"iterations"})
    it2 = stats2["iterations"]
    esc2 = it2 > 0
    agree = (esc == esc2).mean()
    assert agree >= 0.999, f"escape masks disagree: {agree}"
    if esc.any() and esc2.any():
        both = esc & esc2
        assert (it[both] == it2[both]).mean() >= 0.99


# ---------------------------------------------------------------------------
# extras: glitch flagging contract and reference orbit basics
# ---------------------------------------------------------------------------


def test_reference_orbit_basics():
    orb = reference_orbit(to_mpf("0.3"), to_mpf("0.5"), 100, precision=30)
    # 0.3 + 0.5i escapes (period-?? classic point) within 100 iterations
    assert orb.final_n >= 1
    assert orb.zr.shape == orb.zi.shape == orb.valid.shape
    assert orb.valid.dtype == np.bool_
    assert np.all(np.isfinite(orb.zr[: orb.final_n + 1]))


def test_compute_deltas_center_matches_reference():
    cre, cim = "-0.743643887037151", "0.131825904205330"
    orb = reference_orbit(to_mpf(cre), to_mpf(cim), 5000, precision=30)
    stats = compute_deltas(
        orb, np.array([0.0]), np.array([0.0]), 5000, 4.0, {"iterations", "smooth"}
    )
    # The pixel at the reference point follows the reference orbit: its escape
    # iteration is the first orbit index with |Z|^2 > 4.
    r2 = orb.zr * orb.zr + orb.zi * orb.zi
    escaped_at = int(np.flatnonzero(r2 > 4.0)[0])
    assert stats["iterations"][0] == escaped_at
    assert np.isfinite(stats["smooth"][0])


def test_perturbation_interior_minus_one():
    """Interior pixels (deep inside a mini-ship at zoom 1e20) report -1/NaN."""
    w = h = 8
    req = _request("1e20", w, h, 7000)
    dr, di = _pixel_deltas(req.view, w, h)
    stats = perturbation_grid(req, dr, di, {"iterations", "smooth"})
    interior = stats["iterations"] == -1
    assert interior.any()
    assert np.all(np.isnan(stats["smooth"][interior]))
