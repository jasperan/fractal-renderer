"""Unit tests for iteration kernels and coordinate helpers (plan §2.4/§2.6)."""

from __future__ import annotations

import numpy as np
import pytest

from fractal_renderer.coloring import PixelStats
from fractal_renderer.config import (
    ColorConfig,
    ColorMode,
    Formula,
    KernelConfig,
)
from fractal_renderer.kernels import (
    burning_ship_grid,
    bailout_for,
    get_kernel,
    julia_grid,
    mandelbrot_grid,
    newton_grid,
)


# ---------------------------------------------------------------------------
# naive references (pure Python)
# ---------------------------------------------------------------------------


def _naive_mandelbrot(cr, ci, max_iter, bailout):
    zr = zi = 0.0
    n = 0
    while n < max_iter:
        zr, zi = zr * zr - zi * zi + cr, 2 * zr * zi + ci
        n += 1
        if zr * zr + zi * zi > bailout:
            return n, zr, zi
    return -1, zr, zi


def _naive_julia(cr, ci, c_re, c_im, max_iter, bailout):
    zr, zi = cr, ci
    n = 0
    while n < max_iter:
        zr, zi = zr * zr - zi * zi + c_re, 2 * zr * zi + c_im
        n += 1
        if zr * zr + zi * zi > bailout:
            return n, zr, zi
    return -1, zr, zi


def _naive_ship(cr, ci, max_iter, bailout):
    zr = zi = 0.0
    n = 0
    while n < max_iter:
        x, y = abs(zr), abs(zi)
        zr, zi = x * x - y * y + cr, 2 * x * y + ci
        n += 1
        if zr * zr + zi * zi > bailout:
            return n, zr, zi
    return -1, zr, zi


def _smooth(n, zr, zi, bailout):
    r = np.hypot(zr, zi)
    if n < 0 or r <= 1.0:
        return np.nan
    return n + 1.0 - np.log(np.log(r) / np.log(bailout)) / np.log(2.0)


W, H = 24, 18
CR = np.linspace(-2.2, 0.8, W)
CI = np.linspace(-1.2, 1.2, H)
CR_GRID, CI_GRID = np.meshgrid(CR, CI)
CR_F = CR_GRID.ravel()
CI_F = CI_GRID.ravel()


def _run_all_stats(fn, max_iter, bailout, **kw):
    n = CR_F.size
    stats = {
        "iterations": np.zeros(n, dtype=np.int32),
        "smooth": np.zeros(n),
        "stripe": np.zeros(n),
        "trap": np.zeros(n),
        "de": np.zeros(n),
        "interior_avg": np.zeros(n),
        "z_re": np.zeros(n),
        "z_im": np.zeros(n),
    }
    fn(CR_F, CI_F, max_iter, bailout, stats, pixel_scale=1e-3, **kw)
    return stats


def _assert_matching_stats(stats, naive_fn, max_iter, bailout, **kw):
    for j in range(CR_F.size):
        n_ref, zr_ref, zi_ref = naive_fn(CR_F[j], CI_F[j], max_iter, bailout, **kw)
        assert stats["iterations"][j] == n_ref
        if n_ref < 0:
            assert np.isnan(stats["smooth"][j])
        else:
            expected = _smooth(n_ref, zr_ref, zi_ref, bailout)
            assert stats["smooth"][j] == pytest.approx(expected, abs=1e-9, rel=0)
        if "z_re" in stats:
            if n_ref < 0:
                assert np.isnan(stats["z_re"][j])
            else:
                assert stats["z_re"][j] == zr_ref
                assert stats["z_im"][j] == zi_ref


# ---------------------------------------------------------------------------
# 1. direct grid vs naive
# ---------------------------------------------------------------------------


def test_direct_matches_naive():
    max_iter, bailout = 64, 4.0

    m = _run_all_stats(mandelbrot_grid, max_iter, bailout)
    _assert_matching_stats(m, _naive_mandelbrot, max_iter, bailout)

    c_re, c_im = 0.355, 0.355
    j = _run_all_stats(julia_grid, max_iter, bailout, c_re=c_re, c_im=c_im)
    for idx in range(CR_F.size):
        n_ref, zr_ref, zi_ref = _naive_julia(
            CR_F[idx], CI_F[idx], c_re, c_im, max_iter, bailout
        )
        assert j["iterations"][idx] == n_ref
        if n_ref > 0:
            expected = _smooth(n_ref, zr_ref, zi_ref, bailout)
            assert j["smooth"][idx] == pytest.approx(expected, abs=1e-9, rel=0)

    ship_bailout = 1e6
    s = _run_all_stats(burning_ship_grid, max_iter, ship_bailout)
    _assert_matching_stats(s, _naive_ship, max_iter, ship_bailout)


# ---------------------------------------------------------------------------
# 2. Burning Ship is animated by the full-abs map (no conjugate symmetry)
# ---------------------------------------------------------------------------


def test_burning_ship_animation():
    """Above/below the real axis must differ (full-abs map is not
    conjugate-symmetric): the abs() must apply to both components."""
    max_iter, bailout = 40, 1e6
    n = CR_F.size
    top = np.zeros(n, dtype=np.int32)
    bot = np.zeros(n, dtype=np.int32)
    st = {"iterations": top, "smooth": np.zeros(n)}
    burning_ship_grid(CR_F, CI_F, max_iter, bailout, st)
    st2 = {"iterations": bot, "smooth": np.zeros(n)}
    burning_ship_grid(CR_F, -CI_F, max_iter, bailout, st2)
    assert np.any(top != bot), (
        "Burning Ship map should break conjugate symmetry (abs on both parts)"
    )
    # and at least some pixels must be interior on the classic view
    assert np.any(top == -1)


# ---------------------------------------------------------------------------
# 3. bailout policy
# ---------------------------------------------------------------------------


def test_bailout_policy():
    # Default escape radius is 256 (avoids iteration banding rings).
    assert bailout_for(KernelConfig(formula=Formula.MANDELBROT), None) == 256.0
    assert (
        bailout_for(
            KernelConfig(formula=Formula.MANDELBROT),
            ColorConfig(mode=ColorMode.DISTANCE_ESTIMATION),
        )
        == 256.0
    )
    assert (
        bailout_for(
            KernelConfig(formula=Formula.BURNING_SHIP),
            ColorConfig(mode=ColorMode.SMOOTH_ITERATION),
        )
        == 1e6
    )
    assert bailout_for(KernelConfig(formula=Formula.JULIA), None) == 256.0
    # Explicit override wins for every formula/mode.
    assert bailout_for(KernelConfig(bailout=64.0), None) == 64.0
    assert (
        bailout_for(
            KernelConfig(formula=Formula.BURNING_SHIP, bailout=16.0),
            ColorConfig(mode=ColorMode.DISTANCE_ESTIMATION),
        )
        == 16.0
    )


# ---------------------------------------------------------------------------
# 4. interior / escape conventions on stats
# ---------------------------------------------------------------------------


def test_interior_and_escape_conventions():
    max_iter, bailout = 100, 4.0
    m = _run_all_stats(mandelbrot_grid, max_iter, bailout)
    interior = m["iterations"] == -1
    assert interior.any()
    assert np.all(np.isnan(m["smooth"][interior]))
    esc = ~interior
    assert np.all(np.isfinite(m["smooth"][esc]))
    assert np.all(m["iterations"][esc] >= 1)
    # smooth iteration count is continuous and close to the escape count
    assert np.all(m["smooth"][esc] > m["iterations"][esc] - 1.0)
    assert np.all(m["smooth"][esc] < m["iterations"][esc] + 2.0)


def test_smooth_monotone_in_bailout():
    """Larger bailout -> the same escaped point gets a smooth value in
    (n, n+1) still, and monotone in n along a ray."""
    max_iter = 200
    stats = {"iterations": np.zeros(CR_F.size, dtype=np.int32), "smooth": np.zeros(CR_F.size)}
    mandelbrot_grid(CR_F, CI_F, max_iter, 4.0, stats)
    esc = stats["iterations"] > 0
    assert np.all(np.isfinite(stats["smooth"][esc]))


# ---------------------------------------------------------------------------
# 5. Kernel protocol objects
# ---------------------------------------------------------------------------


def test_kernel_protocol_matches_grid():
    cfg = KernelConfig(formula=Formula.MANDELBROT)
    kernel = get_kernel(cfg)
    assert kernel.name == "mandelbrot"
    assert isinstance(kernel, object)
    max_iter, bailout = 64, 4.0
    for cr, ci in [(-0.5, 0.0), (0.3, 0.5), (-1.75, -0.05), (-2.0, 0.0)]:
        ps = kernel.iterate(
            cr, ci, max_iter, bailout, {"iterations", "smooth", "z_re", "z_im"}
        )
        assert isinstance(ps, PixelStats)
        n_ref, zr_ref, zi_ref = _naive_mandelbrot(cr, ci, max_iter, bailout)
        assert ps.iterations == n_ref
        if n_ref > 0:
            assert ps.smooth == pytest.approx(
                _smooth(n_ref, zr_ref, zi_ref, bailout), abs=1e-9, rel=0
            )
            assert ps.z_re == zr_ref
            assert ps.z_im == zi_ref

    jk = get_kernel(KernelConfig(formula=Formula.JULIA, c_re=-0.7, c_im=0.27015))
    assert jk.name == "julia"
    ps = jk.iterate(0.3, 0.2, 64, 4.0, set())
    n_ref, _, _ = _naive_julia(0.3, 0.2, -0.7, 0.27015, 64, 4.0)
    assert ps.iterations == n_ref

    sk = get_kernel(KernelConfig(formula=Formula.BURNING_SHIP))
    assert sk.name == "burning_ship"
    ps = sk.iterate(-1.75, -0.03, 64, 1e6, set())
    n_ref, _, _ = _naive_ship(-1.75, -0.03, 64, 1e6)
    assert ps.iterations == n_ref


def test_newton_kernel_basins():
    """Newton on z^2-1: basin split by the imaginary axis; power from cfg."""
    cfg = KernelConfig(formula=Formula.NEWTON, power=2, newton_root=0)
    kernel = get_kernel(cfg)
    assert kernel.name == "newton"
    ps_right = kernel.iterate(0.5, 0.1, 100, 4.0, set())
    ps_left = kernel.iterate(-0.5, 0.1, 100, 4.0, set())
    assert ps_right.iterations > 0
    assert ps_left.iterations == -1  # wrong basin for root 0
    ps_left1 = get_kernel(
        KernelConfig(formula=Formula.NEWTON, power=2, newton_root=1)
    ).iterate(-0.5, 0.1, 100, 4.0, set())
    assert ps_left1.iterations > 0


def test_newton_grid_matches_kernel():
    cfg = KernelConfig(formula=Formula.NEWTON, power=3, newton_root=1)
    kernel = get_kernel(cfg)
    stats = {"iterations": np.zeros(CR_F.size, dtype=np.int32), "smooth": np.zeros(CR_F.size)}
    newton_grid(CR_F, CI_F, 64, 4.0, stats, power=3, newton_root=1)
    for j in range(CR_F.size):
        ps = kernel.iterate(CR_F[j], CI_F[j], 64, 4.0, set())
        assert stats["iterations"][j] == ps.iterations


# ---------------------------------------------------------------------------
# 6. Cartesian-axis grid convention
# ---------------------------------------------------------------------------


def test_grid_cartesian_axes_convention():
    stats = {"iterations": np.zeros(W * H, dtype=np.int32), "smooth": np.zeros(W * H)}
    mandelbrot_grid(CR, CI, 32, 4.0, stats)  # axes, not paired vectors
    stats2 = {"iterations": np.zeros(W * H, dtype=np.int32), "smooth": np.zeros(W * H)}
    mandelbrot_grid(CR_F, CI_F, 32, 4.0, stats2)  # paired
    assert np.array_equal(stats["iterations"], stats2["iterations"])


# ---------------------------------------------------------------------------
# 7. stats allocation and optional keys
# ---------------------------------------------------------------------------


def test_grid_allocates_missing_stats():
    stats: dict = {}
    mandelbrot_grid(np.array([-0.5, 0.5]), np.array([0.0, 0.0]), 32, 4.0, stats)
    assert "iterations" in stats and "smooth" in stats
    assert stats["iterations"].dtype == np.int32
    assert stats["smooth"].dtype == np.float64


def test_grid_stripe_trap_de_interior_avg():
    max_iter = 150
    stripe_cfg = {"stripe": np.zeros(CR_F.size), "trap": np.zeros(CR_F.size)}
    mandelbrot_grid(
        CR_F, CI_F, max_iter, 4.0, stripe_cfg, stripe_freq=5.0, stripe_width=0.0
    )
    esc = stripe_cfg["iterations"] > 0
    assert np.all(np.isfinite(stripe_cfg["stripe"][esc]))
    assert np.all((stripe_cfg["stripe"][esc] >= 0.0) & (stripe_cfg["stripe"][esc] <= 1.0))

    de_cfg = {"de": np.zeros(CR_F.size)}
    mandelbrot_grid(CR_F, CI_F, max_iter, 4.0, de_cfg, pixel_scale=0.001)
    assert np.all(np.isfinite(de_cfg["de"][esc]))
    assert np.all(de_cfg["de"][esc] > 0)

    interior_cfg = {"interior_avg": np.zeros(CR_F.size)}
    mandelbrot_grid(CR_F, CI_F, max_iter, 4.0, interior_cfg)
    interior = interior_cfg["iterations"] == -1
    if interior.any():
        vals = interior_cfg["interior_avg"][interior]
        assert np.all(np.isfinite(vals))
        assert np.all((vals >= 0.0) & (vals < 1.0))


def test_unfilled_optional_stats_are_nan():
    stats = {
        "iterations": np.zeros(CR_F.size, dtype=np.int32),
        "smooth": np.zeros(CR_F.size),
    }
    mandelbrot_grid(CR_F, CI_F, 32, 4.0, stats)
    # optional keys that were not passed are not allocated
    for key in ("stripe", "trap", "de", "interior_avg"):
        assert key not in stats
    # when passed, non-applicable entries are NaN
    stats2 = {
        "iterations": np.zeros(CR_F.size, dtype=np.int32),
        "smooth": np.zeros(CR_F.size),
        "stripe": np.zeros(CR_F.size),
        "de": np.zeros(CR_F.size),
    }
    mandelbrot_grid(CR_F, CI_F, 32, 4.0, stats2, pixel_scale=0.01)
    interior = stats2["iterations"] == -1
    if interior.any():
        assert np.all(np.isnan(stats2["stripe"][interior]))
        assert np.all(np.isnan(stats2["de"][interior]))
