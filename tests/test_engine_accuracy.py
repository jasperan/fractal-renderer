"""The engines against independent ground truth: an mpmath oracle and finite
differences."""

from __future__ import annotations

import math
from dataclasses import replace

import mpmath
import numpy as np
import pytest

from fractal_renderer.config import (
    Formula,
    KernelConfig,
    RenderConfig,
    RenderRequest,
    ViewConfig,
)
from fractal_renderer.kernels import (
    burning_ship_grid,
    julia_grid,
    mandelbrot_grid,
    newton_grid,
)
from fractal_renderer.precision import offset_unit
from fractal_renderer.render import _SampleGrid
from fractal_renderer.perturbation import (
    compute_deltas,
    perturbation_grid,
    perturbation_orbit,
)

DPS = 70
JULIA_C = ("-0.12", "0.74")


def _oracle(formula: str, re, im, max_iter: int, bailout: float) -> float:
    """Smooth count by plain high-precision iteration (NaN = never escaped)."""
    x, y, cr, ci = mpmath.mpf(0), mpmath.mpf(0), re, im
    if formula == "julia":
        x, y, cr, ci = re, im, mpmath.mpf(JULIA_C[0]), mpmath.mpf(JULIA_C[1])
    for n in range(1, max_iter + 1):
        if formula == "burning_ship":
            x, y = abs(x), abs(y)
        x, y = x * x - y * y + cr, 2 * x * y + ci
        r2 = x * x + y * y
        if r2 > bailout:
            return n + 1 - math.log2(0.5 * math.log(r2) / math.log(bailout))
    return math.nan


def _boundary(formula, inside, outside, digits, max_iter, bailout):
    a, b = ([mpmath.mpf(v) for v in p] for p in (inside, outside))
    for _ in range(int(digits * 3.4)):
        mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]
        if math.isnan(_oracle(formula, *mid, max_iter, bailout)):
            a = mid
        else:
            b = mid
    return b


@pytest.mark.parametrize("zoom_digits", [13, 20, 30])
@pytest.mark.parametrize(
    "formula, inside, outside, bisect_iter",
    [
        ("mandelbrot", ("-0.1", "0.65"), ("-0.3", "0.95"), 150),
        ("julia", ("0", "0"), ("1.1", "1.3"), 400),
        ("burning_ship", ("-1.0", "-0.02"), ("-1.62", "-0.35"), 90),
    ],
)
def test_deep_views_match_high_precision(formula, inside, outside, bisect_iter, zoom_digits):
    bailout = 1e6 if formula == "burning_ship" else 256.0
    max_iter = 600
    with mpmath.workdps(DPS):
        # Bisect at another bailout, or the view would sit exactly on one of the
        # tiny steps the smooth count has between iteration bands.
        re, im = _boundary(formula, inside, outside, zoom_digits + 3, bisect_iter, 0.3 * bailout)
        req = RenderRequest(
            kernel=KernelConfig(formula=Formula(formula), c_re=JULIA_C[0], c_im=JULIA_C[1]),
            view=ViewConfig(
                center_re=mpmath.nstr(re, DPS - 5), center_im=mpmath.nstr(im, DPS - 5),
                zoom=f"1e{zoom_digits}", iterations=max_iter,
            ),
            render=RenderConfig(width=160, height=90),
        )
        rng = np.random.default_rng(3)
        half = 1.5 * 10.0**-zoom_digits
        dr, di = rng.uniform(-1.7, 1.7, 40) * half, rng.uniform(-1, 1, 40) * half
        got = perturbation_grid(req, dr, di, {"smooth"})["smooth"]

        def truth(nudge):
            k = 1 + mpmath.mpf(nudge)
            return np.array([
                _oracle(formula, re + mpmath.mpf(a) * k, im + mpmath.mpf(b) * k, max_iter, bailout)
                for a, b in zip(dr, di)
            ])

        expected = truth(0)
        # Some pixels are chaotic beyond any float64 input; skip those the
        # oracle itself cannot reproduce under a 1e-9 pixel nudge.
        stable = np.abs(expected - truth("1e-9")) < 1e-4
    assert stable.sum() >= 15
    np.testing.assert_allclose(got[stable], expected[stable], atol=1e-6)


@pytest.mark.parametrize(
    "formula, power, inside, outside",
    [
        ("mandelbrot", 2, ("-0.1", "0.65"), ("-0.3", "0.95")),
        ("mandelbrot", 3, None, None),
        ("julia", 2, ("0", "0"), ("1.1", "1.3")),
        ("burning_ship", 2, ("-1.0", "-0.02"), ("-1.62", "-0.35")),
    ],
)
def test_skipping_matches_stepping(formula, power, inside, outside):
    """BLA skips change neither counts nor derivatives nor orbit averages."""
    ship = formula == "burning_ship"
    bailout = 1e6 if ship else 256.0
    with mpmath.workdps(100):
        if inside is None:
            c = _landing_point(formula, power, 45)
            center = c.real, c.imag
        else:
            center = _boundary(formula, inside, outside, 63, 230, 0.3 * bailout)
        center = [mpmath.nstr(v, 90) for v in center]
    req = RenderRequest(
        kernel=KernelConfig(
            formula=Formula(formula), power=power, c_re=JULIA_C[0], c_im=JULIA_C[1]
        ),
        view=ViewConfig(*center, zoom="1e60", iterations=600, auto_iterations=False),
    )
    rng = np.random.default_rng(5)
    dr, di = rng.uniform(-2e-60, 2e-60, 300), rng.uniform(-1e-60, 1e-60, 300)
    orbit = perturbation_orbit(req)
    wanted = {"smooth", "de", "nx", "ny", "stripe", "interior_avg"}
    kw = dict(formula=req.kernel.formula, power=power, pixel_scale=3e-63)
    skip = compute_deltas(orbit, dr, di, 600, bailout, wanted, **kw)
    (table,) = orbit._bla.values()
    longer = table.coef[table.offset[1]:table.offset[2], -1]
    assert (longer > 3e-60).sum() > 5  # or this test would compare stepping to itself
    step = compute_deltas(orbit, dr, di, 600, bailout, wanted, use_bla=False, **kw)
    # A pixel that ends up chaotic amplifies the last bit; both engines are
    # right there, so judge the ones a one-bit nudge leaves alone.
    nudged = compute_deltas(
        orbit, dr * (1 + 1e-12), di, 600, bailout, wanted, use_bla=False, **kw
    )
    calm = np.isnan(step["smooth"]) == np.isnan(nudged["smooth"])
    calm &= ~(np.abs(step["smooth"] - nudged["smooth"]) > 1e-8)
    assert calm.sum() > 200
    np.testing.assert_array_equal(skip["iterations"][calm], step["iterations"][calm])
    for key in wanted:
        np.testing.assert_allclose(
            skip[key][calm], step[key][calm], atol=1e-6, rtol=1e-6, err_msg=key
        )


def test_short_reference_setting_cannot_corrupt_the_image():
    view = ViewConfig(
        center_re="-0.743643887037158704752191506114774",
        center_im="0.131825904205311970493132056385139", zoom="1e20", iterations=3000,
    )
    rng = np.random.default_rng(1)
    dr, di = rng.uniform(-2e-20, 2e-20, 200), rng.uniform(-1e-20, 1e-20, 200)
    full = perturbation_grid(RenderRequest(view=view), dr, di, {"smooth"})
    short = RenderRequest(view=replace(view, max_reference_iterations=300))
    np.testing.assert_array_equal(
        full["smooth"], perturbation_grid(short, dr, di, {"smooth"})["smooth"]
    )


@pytest.mark.parametrize("deep", [False, True], ids=["direct", "perturbation"])
@pytest.mark.parametrize("formula", ["mandelbrot", "julia", "burning_ship"])
def test_distance_and_normal_match_finite_differences(formula, deep):
    """``de`` and ``(nx, ny)`` are the gradient of the smooth count.

    With mu the smooth count, ``|grad mu| = 1 / (ln 2 * de)`` and mu falls
    fastest along ``(nx, ny)``.
    """
    rng = np.random.default_rng(9)
    x, y = rng.uniform(-2.0, 1.2, 600), rng.uniform(-1.3, 1.3, 600)
    kernel = KernelConfig(formula=Formula(formula), c_re=JULIA_C[0], c_im=JULIA_C[1])

    def run(x, y):
        wanted = {"smooth", "de", "nx", "ny"}
        if deep:
            req = RenderRequest(kernel=kernel, view=ViewConfig(iterations=300))
            return compute_deltas(
                perturbation_orbit(req), x, y, 300, 1e8, wanted, formula=kernel.formula
            )
        stats = {k: np.full(x.size, np.nan) for k in wanted}
        stats["iterations"] = np.zeros(x.size, dtype=np.int32)
        if formula == "julia":
            julia_grid(x, y, 300, 1e8, stats, pixel_scale=1.0,
                       c_re=float(JULIA_C[0]), c_im=float(JULIA_C[1]))
        else:
            grid = mandelbrot_grid if formula == "mandelbrot" else burning_ship_grid
            grid(x, y, 300, 1e8, stats, pixel_scale=1.0)
        return stats

    h = 1e-7
    s = run(x, y)
    gx = (run(x + h, y)["smooth"] - run(x - h, y)["smooth"]) / (2 * h)
    gy = (run(x, y + h)["smooth"] - run(x, y - h)["smooth"]) / (2 * h)
    ok = (s["iterations"] > 3) & (s["de"] > 1e-3) & np.isfinite(gx) & np.isfinite(gy)
    assert ok.sum() > 100
    slope = np.hypot(gx, gy)
    np.testing.assert_allclose(slope[ok] * math.log(2) * s["de"][ok], 1.0, rtol=2e-3)
    np.testing.assert_allclose(-gx[ok] / slope[ok], s["nx"][ok], atol=3e-3)
    np.testing.assert_allclose(-gy[ok] / slope[ok], s["ny"][ok], atol=3e-3)


def test_stripe_average_has_no_seams_between_iteration_bands():
    x = np.linspace(-2.5, -2.05, 4001)
    y = np.full_like(x, 0.02)
    stats = {"iterations": np.zeros(x.size, np.int32), "smooth": x * 0, "stripe": x * 0}
    mandelbrot_grid(x, y, 500, 1e6, stats)
    assert np.unique(stats["iterations"]).size >= 3
    assert np.abs(np.diff(stats["stripe"])).max() < 0.02


@pytest.mark.parametrize("deep", [False, True], ids=["direct", "double-double"])
def test_newton_count_is_smooth_and_its_gradient_exact(deep):
    rng = np.random.default_rng(4)
    x, y = rng.uniform(-1.5, 1.5, 500), rng.uniform(-1.5, 1.5, 500)

    def run(x, y):
        wanted = {"smooth", "de", "nx", "ny"}
        if deep:
            # Zoom chosen so that one pixel is one unit.
            req = RenderRequest(
                kernel=KernelConfig(formula=Formula.NEWTON, power=3, newton_root=0),
                view=ViewConfig(zoom=3.0, iterations=100), render=RenderConfig(1, 1),
            )
            return perturbation_grid(req, x, y, wanted)
        stats = {k: np.full(x.size, np.nan) for k in wanted}
        stats["iterations"] = np.zeros(x.size, dtype=np.int32)
        newton_grid(x, y, 100, 256.0, stats, pixel_scale=1.0, power=3, newton_root=0)
        return stats

    h = 1e-6
    s = run(x, y)
    gx = (run(x + h, y)["smooth"] - run(x - h, y)["smooth"]) / (2 * h)
    gy = (run(x, y + h)["smooth"] - run(x, y - h)["smooth"]) / (2 * h)
    ok = (s["iterations"] > 0) & (s["de"] > 0.01) & np.isfinite(gx) & np.isfinite(gy)
    # The log-log count is only asymptotically continuous; leave out the few
    # points whose stencil straddles two iteration counts.
    ok &= np.hypot(gx, gy) < 1e3
    assert ok.sum() > 80
    slope = np.hypot(gx, gy)
    np.testing.assert_allclose(slope[ok] * math.log(2) * s["de"][ok], 1.0, rtol=1e-2)
    np.testing.assert_allclose(-gx[ok] / slope[ok], s["nx"][ok], atol=1e-2)
    np.testing.assert_allclose(-gy[ok] / slope[ok], s["ny"][ok], atol=1e-2)


# -- past float64's exponent range -------------------------------------------


def _landing_point(formula, power, digits):
    """A center with structure at every depth, reached in few iterations.

    Mandelbrot: a c whose critical orbit lands on a repelling fixed point after
    four steps.  Julia: a repelling fixed point itself.
    """
    if formula == "julia":
        c = mpmath.mpc(*JULIA_C)
        return (1 + mpmath.sqrt(1 - 4 * c)) / 2

    def gap(c):
        z = c
        for _ in range(3):
            z = z**power + c
        return z**power + c - z

    guess = {2: ("-0.1011", "0.9563"), 3: ("0.05", "1.12")}[power]
    return mpmath.findroot(gap, mpmath.mpc(*guess), tol=mpmath.mpf(10) ** (-2 * digits - 20))


def _deep_request(formula, power, digits, **render):
    with mpmath.workdps(digits + 60):
        c = _landing_point(formula, power, digits)
        center = [mpmath.nstr(v, digits + 40) for v in (c.real, c.imag)]
    return RenderRequest(
        kernel=KernelConfig(
            formula=Formula(formula), power=power, c_re=JULIA_C[0], c_im=JULIA_C[1]
        ),
        view=ViewConfig(*center, zoom=f"1e{digits}", iterations=20000, auto_iterations=False),
        render=RenderConfig(width=16, height=9, aa_samples=1),
    )


@pytest.mark.parametrize("formula, power", [("mandelbrot", 2), ("mandelbrot", 3), ("julia", 2)])
def test_wide_engine_agrees_with_the_plain_one(formula, power):
    """At 1e290 offsets still fit float64, so both engines can run the view."""
    req = _deep_request(formula, power, 290)
    unit = offset_unit(req.view.zoom)
    assert unit
    rng = np.random.default_rng(8)
    dr, di = rng.uniform(-2, 2, 400), rng.uniform(-1, 1, 400)
    orbit = perturbation_orbit(req)
    wanted = ("smooth", "de", "nx", "ny", "stripe", "interior_avg")
    kw = dict(formula=req.kernel.formula, power=power)
    wide = compute_deltas(
        orbit, dr, di, 20000, 256.0, set(wanted), pixel_scale=3e-3, unit=unit, **kw
    )
    k = 2.0**unit
    plain = compute_deltas(
        orbit, dr * k, di * k, 20000, 256.0, set(wanted), pixel_scale=3e-3 * k, **kw
    )
    assert np.unique(plain["iterations"]).size > 3
    np.testing.assert_array_equal(plain["iterations"], wide["iterations"])
    for key in wanted:
        np.testing.assert_allclose(wide[key], plain[key], atol=1e-6, rtol=1e-6, err_msg=key)


@pytest.mark.parametrize("digits", [285, 320, 700])
@pytest.mark.parametrize("formula", ["mandelbrot", "julia"])
def test_zooms_past_float_range_match_high_precision(formula, digits):
    req = _deep_request(formula, 2, digits)
    u, v = _SampleGrid(req).tile_coords(0, 16, 0, 9, deltas=True)
    got = perturbation_grid(req, u, v, {"smooth"})["smooth"][::7]
    with mpmath.workdps(digits + 60):
        scale = mpmath.ldexp(1, offset_unit(req.view.zoom))
        cr, ci = mpmath.mpf(req.view.center_re), mpmath.mpf(req.view.center_im)
        expected = np.array([
            _oracle(formula, cr + mpmath.mpf(a) * scale, ci + mpmath.mpf(b) * scale, 20000, 256.0)
            for a, b in zip(u[::7], v[::7])
        ])
    escaped = ~np.isnan(expected)
    assert escaped.sum() >= 15
    np.testing.assert_allclose(got[escaped], expected[escaped], atol=1e-6)
