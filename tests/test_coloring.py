"""Tests for fractal_renderer.coloring (plan §4 items 10-12)."""

from __future__ import annotations

import math

import pytest

from fractal_renderer.coloring import (
    DEFAULT_BAILOUT,
    LN2,
    Colorizer,
    PixelStats,
    distance_estimate,
    make_colorizer,
    needed_stats,
    orbit_trap,
    smooth_iteration,
    stripe_average,
)
from fractal_renderer.config import ColorConfig, ColorMode, InteriorMode


def _stats(**overrides) -> PixelStats:
    base = dict(
        iterations=10,
        smooth=10.5,
        z_re=1.5,
        z_im=0.5,
        stripe=0.3,
        trap=0.2,
        de=1.5,
        interior_avg=0.4,
    )
    base.update(overrides)
    return PixelStats(**base)


def test_smooth_iteration_analytic():
    # closed-form from plan §4 #10: n + 1 + log(log(bailout)/log|z|)/log 2
    n = 7
    bailout = 4.0
    zr, zi = 1.3, -0.7
    r = math.hypot(zr, zi)
    expected = n + 1 + math.log(math.log(bailout) / math.log(r)) / math.log(2)
    got = smooth_iteration(n, zr, zi, bailout)
    assert got == pytest.approx(expected, abs=1e-9)
    # equivalent convention: n + 1 - log2(log(r)/log(bailout))
    expected2 = n + 1 - math.log(math.log(r) / math.log(bailout)) / LN2
    assert got == pytest.approx(expected2, abs=1e-12)
    # continuity: |z| == bailout gives n + 1 (log(bailout)=log(|z|))
    assert smooth_iteration(n, bailout, 0.0, bailout) == pytest.approx(n + 1.0, abs=1e-12)
    # degenerate inputs yield NaN rather than raising
    assert math.isnan(smooth_iteration(n, 0.0, 0.0, bailout))
    assert math.isnan(smooth_iteration(n, 1.0, 0.0, bailout))
    assert math.isnan(smooth_iteration(n, 2.0, 0.0, 0.0))
    assert DEFAULT_BAILOUT == 4.0


def test_stripe_average():
    # single sample: 0.5 + 0.5*sin(freq*arg)
    assert stripe_average([1.0], [0.0], 5.0, 0.0) == pytest.approx(0.5)
    assert stripe_average([0.0], [1.0], 5.0, 0.0) == pytest.approx(0.5 + 0.5 * math.sin(5.0 * math.pi / 2))
    # in [0, 1] over a range of inputs
    for k in range(1, 20):
        zr = math.cos(k)
        zi = math.sin(k)
        s = stripe_average([zr, zi], [zi, zr], 3.0, 0.5)
        assert 0.0 <= s <= 1.0
    # empty / zero samples are safe
    assert stripe_average([], [], 5.0, 0.0) == 0.5
    assert stripe_average([0.0, 0.0], [0.0, 0.0], 5.0, 0.0) == 0.5


def test_orbit_trap_shapes_finite():
    cfg_base = dict(mode=ColorMode.ORBIT_TRAP, trap_size=1.0)
    for shape in ("point", "circle", "cross", "diagonal"):
        cfg = ColorConfig(trap_shape=shape, trap_size=1.0)
        trap = orbit_trap("mandelbrot", cfg, 1.0)
        for zr, zi in ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (2.0, -3.0), (0.5, 0.5)):
            d = trap(zr, zi)
            assert math.isfinite(d)
            assert d >= 0.0
    # exact analytic values
    point = orbit_trap("mandelbrot", ColorConfig(trap_shape="point", trap_size=1.0), 1.0)
    assert point(3.0, 4.0) == pytest.approx(5.0)
    circle = orbit_trap("mandelbrot", ColorConfig(trap_shape="circle", trap_size=1.0), 1.0)
    assert circle(3.0, 4.0) == pytest.approx(4.0)  # |5 - 1|
    assert circle(0.0, 0.0) == pytest.approx(1.0)
    cross = orbit_trap("mandelbrot", ColorConfig(trap_shape="cross", trap_size=1.0), 1.0)
    assert cross(0.5, 0.0) == pytest.approx(0.0)  # on the segment
    assert cross(0.0, 0.5) == pytest.approx(0.0)
    assert cross(0.0, 2.0) == pytest.approx(1.0)  # beyond the tip
    diagonal = orbit_trap("mandelbrot", ColorConfig(trap_shape="diagonal", trap_size=1.0), 1.0)
    assert diagonal(0.5, 0.5) == pytest.approx(0.0)  # on y = x
    assert diagonal(0.5, -0.5) == pytest.approx(0.0)  # on y = -x
    with pytest.raises(ValueError):
        orbit_trap("mandelbrot", ColorConfig(trap_shape="bogus"), 1.0)  # type: ignore[arg-type]


def test_distance_estimate():
    # de = |z| * log|z| / |dz| / pixel_scale
    de = distance_estimate(1.0, 0.0, 2.0, 0.0, 0.5)
    assert de == pytest.approx(2.0 * math.log(2.0) / 1.0 / 0.5)
    # degenerate cases -> inf
    assert math.isinf(distance_estimate(0.0, 0.0, 2.0, 0.0, 1.0))
    assert math.isinf(distance_estimate(1.0, 0.0, 1.0, 0.0, 1.0))


def test_mode_dispatch():
    # Each mode consumes its field and ignores decoys (NaN in unrelated fields).
    nan = float("nan")

    # SMOOTH_ITERATION: depends only on smooth; decoys NaN elsewhere.
    s = _stats(smooth=12.25, stripe=nan, trap=nan, de=nan, interior_avg=nan)
    c = make_colorizer(ColorConfig(mode=ColorMode.SMOOTH_ITERATION, palette="ultra"))
    rgb = c.map(s, ColorConfig(mode=ColorMode.SMOOTH_ITERATION, palette="ultra"), 0.0, 0.0)
    assert all(0.0 <= v <= 1.0 for v in rgb)
    # shift changes the result (smooth is consumed)
    cfg_shift = ColorConfig(mode=ColorMode.SMOOTH_ITERATION, palette="ultra", palette_shift=0.3)
    rgb2 = make_colorizer(cfg_shift).map(s, cfg_shift, 0.0, 0.0)
    assert rgb2 != rgb

    # PLAIN_ITERATION: consumes iterations only.
    s_plain = _stats(iterations=7, smooth=nan, stripe=nan, trap=nan, de=nan, interior_avg=nan)
    c_plain = make_colorizer(ColorConfig(mode=ColorMode.PLAIN_ITERATION, palette="fire"))
    rgb_plain = c_plain.map(s_plain, ColorConfig(mode=ColorMode.PLAIN_ITERATION, palette="fire"), 0.0, 0.0)
    assert all(0.0 <= v <= 1.0 for v in rgb_plain)

    # STRIPE_AVERAGE: consumes stripe + smooth; NaN trap/de/avg decoys.
    s_stripe = _stats(stripe=0.8, smooth=5.0, trap=nan, de=nan, interior_avg=nan)
    cfg_stripe = ColorConfig(mode=ColorMode.STRIPE_AVERAGE, palette="ice")
    rgb_stripe = make_colorizer(cfg_stripe).map(s_stripe, cfg_stripe, 0.0, 0.0)
    assert all(0.0 <= v <= 1.0 for v in rgb_stripe)
    # different stripe -> different color
    s_stripe2 = _stats(stripe=0.2, smooth=5.0, trap=nan, de=nan, interior_avg=nan)
    rgb_stripe2 = make_colorizer(cfg_stripe).map(s_stripe2, cfg_stripe, 0.0, 0.0)
    assert rgb_stripe2 != rgb_stripe

    # ORBIT_TRAP: consumes trap; NaN decoys elsewhere.
    s_trap = _stats(trap=0.25, smooth=nan, stripe=nan, de=nan, interior_avg=nan)
    cfg_trap = ColorConfig(mode=ColorMode.ORBIT_TRAP, palette="coral")
    rgb_trap = make_colorizer(cfg_trap).map(s_trap, cfg_trap, 0.0, 0.0)
    assert all(0.0 <= v <= 1.0 for v in rgb_trap)
    # NaN trap -> background color (handled)
    s_trap_nan = _stats(trap=nan, smooth=nan, stripe=nan, de=nan, interior_avg=nan)
    rgb_bg = make_colorizer(cfg_trap).map(s_trap_nan, cfg_trap, 0.0, 0.0)
    assert all(0.0 <= v <= 1.0 for v in rgb_bg)

    # DISTANCE_ESTIMATION: consumes de; NaN decoys elsewhere.
    s_de = _stats(de=0.5, smooth=nan, stripe=nan, trap=nan, interior_avg=nan)
    cfg_de = ColorConfig(mode=ColorMode.DISTANCE_ESTIMATION, palette="sky")
    rgb_de = make_colorizer(cfg_de).map(s_de, cfg_de, 0.0, 0.0)
    assert all(0.0 <= v <= 1.0 for v in rgb_de)

    # NaN smooth in SMOOTH mode -> background, no crash.
    s_nan_smooth = _stats(smooth=nan, iterations=5)
    cfg_smooth = ColorConfig(mode=ColorMode.SMOOTH_ITERATION, palette="ultra")
    rgb_ns = make_colorizer(cfg_smooth).map(s_nan_smooth, cfg_smooth, 0.0, 0.0)
    assert all(0.0 <= v <= 1.0 for v in rgb_ns)

    # Colorizer protocol conformance: map returns a 3-tuple of floats.
    assert isinstance(rgb, tuple) and len(rgb) == 3
    assert all(isinstance(v, float) for v in rgb)


def test_interior_solid():
    cfg = ColorConfig(
        mode=ColorMode.SMOOTH_ITERATION,
        interior_mode=InteriorMode.SOLID,
        interior_color=(255, 128, 0),
        background_color=(0, 0, 255),
    )
    s = _stats(iterations=-1, smooth=float("nan"), interior_avg=float("nan"))
    c = make_colorizer(cfg)
    rgb = c.map(s, cfg, 12.0, 34.0)
    # interior_color is sRGB; map returns linear RGB
    from fractal_renderer.palettes import srgb_to_linear
    expected = (
        srgb_to_linear(1.0),
        srgb_to_linear(128 / 255.0),
        srgb_to_linear(0.0),
    )
    assert rgb == pytest.approx(expected, abs=1e-12)
    # same for every interior pixel regardless of x/y
    assert c.map(s, cfg, 0.0, 0.0) == rgb
    assert c.map(s, cfg, 999.0, -5.0) == rgb


def test_interior_average_z():
    cfg = ColorConfig(
        mode=ColorMode.SMOOTH_ITERATION,
        interior_mode=InteriorMode.AVERAGE_Z,
        interior_color=(0, 0, 0),
    )
    s = _stats(iterations=-1, smooth=float("nan"), interior_avg=0.42)
    c = make_colorizer(cfg)
    rgb = c.map(s, cfg, 0.0, 0.0)
    assert all(0.0 <= v <= 1.0 for v in rgb)
    from fractal_renderer.palettes import get_palette, sample
    t = 0.42 * cfg.interior_density + cfg.interior_shift
    assert rgb == pytest.approx(sample(get_palette(cfg.palette), t - math.floor(t)), abs=1e-12)
    # NaN interior_avg falls back to solid interior_color
    s_nan = _stats(iterations=-1, smooth=float("nan"), interior_avg=float("nan"))
    rgb_fallback = c.map(s_nan, cfg, 0.0, 0.0)
    assert rgb_fallback == pytest.approx((0.0, 0.0, 0.0))


def test_needed_stats():
    solid = dict(interior_mode=InteriorMode.SOLID)
    assert needed_stats(ColorConfig(mode=ColorMode.SMOOTH_ITERATION, **solid)) == {
        "iterations", "smooth"
    }
    assert needed_stats(ColorConfig(mode=ColorMode.PLAIN_ITERATION, **solid)) == {
        "iterations", "smooth"
    }
    assert needed_stats(ColorConfig(mode=ColorMode.STRIPE_AVERAGE, **solid)) == {
        "iterations", "smooth", "stripe"
    }
    assert needed_stats(ColorConfig(mode=ColorMode.ORBIT_TRAP, **solid)) == {
        "iterations", "smooth", "trap"
    }
    assert needed_stats(ColorConfig(mode=ColorMode.DISTANCE_ESTIMATION, **solid)) == {
        "iterations", "smooth", "de"
    }
    # Default interior mode is average_z: every mode also needs interior_avg.
    assert "interior_avg" in needed_stats(ColorConfig(mode=ColorMode.SMOOTH_ITERATION))
    assert needed_stats(
        ColorConfig(mode=ColorMode.INTERIOR, interior_mode=InteriorMode.SOLID)
    ) == {"iterations", "smooth"}
    assert needed_stats(
        ColorConfig(mode=ColorMode.INTERIOR, interior_mode=InteriorMode.AVERAGE_Z)
    ) == {"iterations", "smooth", "interior_avg"}
