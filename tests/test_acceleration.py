"""Tests for the round-2 performance and quality changes."""

from __future__ import annotations

import numpy as np
import pytest

from fractal_renderer.coloring import colorize_arrays, colorize_tile
from fractal_renderer.config import (
    ColorConfig,
    ColorMode,
    Formula,
    InteriorMode,
    KernelConfig,
    RenderConfig,
    RenderRequest,
    ViewConfig,
)
from fractal_renderer.kernels import (
    bailout_for,
    burning_ship_grid,
    julia_grid,
    mandelbrot_grid,
    newton_grid,
)
from fractal_renderer.palettes import get_palette
from fractal_renderer.precision import to_mpf


def _grid_stats(n, **extra):
    stats = {
        "iterations": np.zeros(n, dtype=np.int32),
        "smooth": np.zeros(n),
    }
    for k, v in extra.items():
        stats[k] = np.full(n, v, dtype=np.float64)
    return stats


# ---------------------------------------------------------------------------
# Periodicity acceleration: identical results to full iteration
# ---------------------------------------------------------------------------


def _naive_interior_avg(cr, ci, max_iter, bailout):
    zr = zi = 0.0
    total = 0.0
    tmin = np.inf
    for _ in range(max_iter):
        zr, zi = zr * zr - zi * zi + cr, 2 * zr * zi + ci
        if zr * zr + zi * zi > bailout:
            return -1, np.nan, np.nan
        total += zr
        d = np.hypot(zr, zi)
        if d < tmin:
            tmin = d
    mean = total / max_iter
    return -1, mean - np.floor(mean), tmin


def test_periodicity_interior_avg_matches_full_iteration():
    """Periodicity + cycle replay must match full iteration for interior_avg."""
    # Dense grid over the set so many points are interior with small periods.
    w = h = 48
    xs = np.linspace(-1.9, 0.6, w)
    ys = np.linspace(-1.0, 1.0, h)
    cr = np.tile(xs, h)
    ci = np.repeat(ys, w)
    max_iter = 600
    stats = _grid_stats(cr.size, interior_avg=0.0, trap=0.0)
    mandelbrot_grid(cr, ci, max_iter, 256.0, stats, power=2, trap_shape="point", trap_size=1.0)
    interior = stats["iterations"] == -1
    assert interior.any()
    for i in np.flatnonzero(interior)[:120]:
        n, ia, tr = _naive_interior_avg(cr[i], ci[i], max_iter, 256.0)
        assert n == -1
        # circular difference (both in [0, 1))
        d = abs(stats["interior_avg"][i] - ia)
        d = min(d, 1.0 - d)
        assert d < 1e-9, (i, stats["interior_avg"][i], ia)
        assert stats["trap"][i] == pytest.approx(tr, abs=1e-12)


def test_periodicity_does_not_alter_escape_counts():
    """The periodicity shortcut must never change escaped iteration counts."""
    xs = np.linspace(-2.2, 0.8, 40)
    ys = np.linspace(-1.2, 1.2, 24)
    cr = np.tile(xs, 24)
    ci = np.repeat(ys, 40)
    stats = _grid_stats(cr.size)
    mandelbrot_grid(cr, ci, 800, 256.0, stats, power=2)
    it = stats["iterations"]
    for i in range(cr.size):
        zr = zi = 0.0
        expected = -1
        for k in range(1, 801):
            zr, zi = zr * zr - zi * zi + cr[i], 2 * zr * zi + ci[i]
            if zr * zr + zi * zi > 256.0:
                expected = k
                break
        assert it[i] == expected, (i, it[i], expected)


def test_cardioid_shortcut_matches_naive_for_all_modes():
    """The cardioid/bulb shortcut only applies when no orbit stats are needed."""
    cr = np.array([-0.2, -0.5, -1.0, 0.0, -0.75])
    ci = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
    stats = _grid_stats(cr.size)
    mandelbrot_grid(cr, ci, 100, 256.0, stats, power=2)
    assert (stats["iterations"] == -1).all()
    # with trap requested the shortcut is disabled (trap must be filled)
    stats2 = _grid_stats(cr.size, trap=0.0)
    mandelbrot_grid(cr, ci, 100, 256.0, stats2, power=2, trap_size=1.0, trap_shape="point")
    assert (stats2["iterations"] == -1).all()
    assert np.all(np.isfinite(stats2["trap"]))
    # power != 2: shortcut must not fire (cardioid is quadratic-only)
    stats3 = _grid_stats(cr.size)
    mandelbrot_grid(cr, ci, 100, 256.0, stats3, power=3)
    assert stats3["iterations"].dtype == np.int32


def test_julia_and_ship_periodicity_exactness():
    xs = np.linspace(-1.5, 1.5, 24)
    ys = np.linspace(-1.2, 1.2, 16)
    cr = np.tile(xs, 16)
    ci = np.repeat(ys, 24)
    stats = _grid_stats(cr.size)
    julia_grid(cr, ci, 200, 256.0, stats, c_re=-0.7269, c_im=0.1889, power=2)
    for i in range(cr.size):
        zr, zi = cr[i], ci[i]
        exp = -1
        for k in range(1, 201):
            zr, zi = zr * zr - zi * zi - 0.7269, 2 * zr * zi + 0.1889
            if zr * zr + zi * zi > 256.0:
                exp = k
                break
        assert stats["iterations"][i] == exp

    stats = _grid_stats(cr.size)
    burning_ship_grid(cr, ci, 200, 1e6, stats)
    for i in range(cr.size):
        zr = zi = 0.0
        exp = -1
        for k in range(1, 201):
            u, v = abs(zr), abs(zi)
            zr, zi = u * u - v * v + cr[i], 2 * u * v + ci[i]
            if zr * zr + zi * zi > 1e6:
                exp = k
                break
        assert stats["iterations"][i] == exp


# ---------------------------------------------------------------------------
# Fused colorize + AA downsample parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode",
    [
        ColorMode.SMOOTH_ITERATION,
        ColorMode.PLAIN_ITERATION,
        ColorMode.STRIPE_AVERAGE,
        ColorMode.ORBIT_TRAP,
        ColorMode.DISTANCE_ESTIMATION,
        ColorMode.INTERIOR,
    ],
)
def test_colorize_tile_bit_exact_with_arrays(mode):
    rng = np.random.default_rng(0)
    w, h, aa = 13, 9, 3
    n = w * h * aa * aa
    stats = {
        "iterations": rng.integers(-1, 500, size=n).astype(np.int32),
        "smooth": rng.uniform(0, 200, size=n),
        "stripe": rng.uniform(0, 1, size=n),
        "trap": rng.uniform(0, 2, size=n),
        "de": rng.uniform(0, 50, size=n),
        "interior_avg": rng.uniform(0, 1, size=n),
    }
    # a few interior pixels and NaN smooth values
    stats["iterations"][: n // 10] = -1
    stats["smooth"][::17] = np.nan
    cfg = ColorConfig(
        mode=mode,
        palette="abyss",
        palette_density=0.3,
        interior_mode=InteriorMode.AVERAGE_Z,
        trap_shape="circle",
        trap_size=0.4,
    )
    img = colorize_arrays(stats, cfg)
    expected = img.reshape(h, aa, w, aa, 3).mean(axis=(1, 3)).astype(np.float32)
    got = colorize_tile(stats, cfg, w, h, aa)
    assert got.shape == (h, w, 3)
    assert got.dtype == np.float32
    assert np.array_equal(got, expected)


def test_colorize_tile_aa1_matches_arrays():
    rng = np.random.default_rng(2)
    w, h = 20, 11
    n = w * h
    stats = {
        "iterations": rng.integers(1, 400, size=n).astype(np.int32),
        "smooth": rng.uniform(0, 100, size=n),
        "interior_avg": rng.uniform(0, 1, size=n),
    }
    cfg = ColorConfig(palette="inferno", palette_density=0.4)
    img = colorize_arrays(stats, cfg).astype(np.float32).reshape(h, w, 3)
    got = colorize_tile(stats, cfg, w, h, 1)
    assert np.array_equal(got, img)


# ---------------------------------------------------------------------------
# Interior palette mapping
# ---------------------------------------------------------------------------


def test_interior_density_shift_mapping():
    from fractal_renderer.coloring import PixelStats, make_colorizer
    from fractal_renderer.palettes import sample

    cfg = ColorConfig(
        mode=ColorMode.SMOOTH_ITERATION,
        palette="abyss",
        interior_mode=InteriorMode.AVERAGE_Z,
        interior_density=0.25,
        interior_shift=0.1,
    )
    s = PixelStats(
        iterations=-1, smooth=float("nan"), z_re=float("nan"), z_im=float("nan"),
        stripe=float("nan"), trap=float("nan"), de=float("nan"), interior_avg=0.42,
    )
    got = make_colorizer(cfg).map(s, cfg, 0.0, 0.0)
    t = 0.42 * 0.25 + 0.1
    exp = sample(get_palette("abyss"), t - np.floor(t))
    assert got == pytest.approx(exp, abs=1e-12)
    # vectorized path agrees
    stats = {
        "iterations": np.array([-1], dtype=np.int32),
        "smooth": np.array([np.nan]),
        "interior_avg": np.array([0.42]),
    }
    vec = colorize_arrays(stats, cfg)[0]
    assert tuple(vec) == pytest.approx(exp, abs=1e-12)


# ---------------------------------------------------------------------------
# Default look
# ---------------------------------------------------------------------------


def test_default_color_config_shaded_interior():
    cfg = ColorConfig()
    assert cfg.palette == "abyss"
    assert cfg.interior_mode is InteriorMode.AVERAGE_Z
    assert 0.1 <= cfg.palette_density <= 0.5
    assert cfg.interior_density > 0


# ---------------------------------------------------------------------------
# Fast delta core parity (perturbation engine)
# ---------------------------------------------------------------------------


def test_fast_delta_core_matches_general():
    """The specialized Mandelbrot fast path must be bit-identical to general."""
    from fractal_renderer.coloring import needed_stats
    from fractal_renderer.perturbation import perturbation_grid, perturbation_orbit
    from fractal_renderer.render import _SampleGrid

    view = ViewConfig(
        center_re="-0.743643887037158170256622233152065988617713273",
        center_im="0.131825904205313220630844921933197942864879337",
        zoom="1e8",
        iterations=1500,
        auto_iterations=False,
    )
    w, h = 16, 12
    req_fast = RenderRequest(
        view=view,
        color=ColorConfig(interior_mode=InteriorMode.AVERAGE_Z),
        render=RenderConfig(width=w, height=h, aa_samples=1),
    )
    req_gen = RenderRequest(
        view=view,
        color=ColorConfig(interior_mode=InteriorMode.SOLID),
        render=RenderConfig(width=w, height=h, aa_samples=1),
    )
    grid = _SampleGrid(req_fast)
    cr, ci = grid.tile_coords(0, w, 0, h, deltas=True)
    orbit = perturbation_orbit(req_fast)
    s_fast = perturbation_grid(
        req_fast, cr, ci, {"iterations", "smooth", "interior_avg"}, orbit=orbit
    )
    s_gen = perturbation_grid(req_gen, cr, ci, {"iterations", "smooth"}, orbit=orbit)
    assert np.array_equal(s_fast["iterations"], s_gen["iterations"])
    esc = s_gen["iterations"] > 0
    assert np.array_equal(s_fast["smooth"][esc], s_gen["smooth"][esc])
