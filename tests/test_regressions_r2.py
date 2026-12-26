"""Regression tests for the round-2 critique findings."""

from __future__ import annotations

import math

import numpy as np
import pytest

from fractal_renderer.animate import AnimationError, AnimationSpec, frame_requests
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
from fractal_renderer.dive import _score, find_dive_path
from fractal_renderer.kernels import bailout_for, mandelbrot_grid
from fractal_renderer.precision import to_mpf


def test_periodicity_does_not_misclassify_near_periodic_exterior():
    """A near-parabolic exterior orbit must escape, not be declared interior."""
    cr = np.array([-0.7436438870371597])
    ci = np.array([0.1318259042053135])
    for iters in (10000, 20000):
        stats = {"iterations": np.zeros(1, np.int32), "smooth": np.zeros(1)}
        mandelbrot_grid(cr, ci, iters, 256.0, stats, power=2)
        assert stats["iterations"][0] == 6039
        assert np.isfinite(stats["smooth"][0])


def test_animate_zoom_to_defaults_to_zoom_from():
    req = RenderRequest(view=ViewConfig(zoom="1", iterations=20, auto_iterations=False))
    spec = AnimationSpec(duration=1.0, fps=5, zoom_from="1e6")  # zoom_to omitted
    frames = list(frame_requests(req, spec))
    zs = [float(to_mpf(f.view.zoom)) for f in frames]
    assert all(abs(z - 1e6) < 1e3 for z in zs), zs


def test_animate_explicit_max_iterations_not_overridden():
    from fractal_renderer.animate import _digits_for_zoom  # noqa: F401
    req = RenderRequest(
        view=ViewConfig(center_re="-0.5", center_im="0", zoom="1", iterations=100,
                        auto_iterations=True),
        render=RenderConfig(width=8, height=6, aa_samples=1),
    )
    spec = AnimationSpec(duration=0.05, fps=20, zoom_from="1", zoom_to="1e8",
                         max_iterations=50)
    frames = list(frame_requests(req, spec))
    assert all(f.view.iterations == 50 for f in frames)


def test_animate_precision_covers_endpoints():
    req = RenderRequest(view=ViewConfig(zoom="1", iterations=10, auto_iterations=False))
    spec = AnimationSpec(
        duration=1.0, fps=2, zoom_from="1", zoom_to="1e40",
        center_to=("0.123456789012345678901234567890123456789012345678", "0.0"),
    )
    frames = list(frame_requests(req, spec))
    # last frame's center keeps all 48 digits (not truncated to base precision)
    assert len(frames[-1].view.center_re.replace(".", "").replace("-", "")) >= 46


def test_animate_duplicate_zoom_keyframes_not_skipped():
    req = RenderRequest(view=ViewConfig(zoom="1", iterations=10, auto_iterations=False))
    path = (("1e3", "0.0", "0.0"), ("1e3", "1.0", "0.0"), ("1e4", "2.0", "0.0"))
    spec = AnimationSpec(duration=1.0, fps=2, easing="linear", center_path=path)
    frames = list(frame_requests(req, spec))
    # first frame at zoom 1e3 lands on the later duplicate's center
    assert float(frames[0].view.center_re) == pytest.approx(1.0, abs=1e-6)


def test_dive_rejects_factor_le_one():
    with pytest.raises(ValueError):
        find_dive_path("0", "0", "1e3", "1e6", factor=1.0)
    with pytest.raises(ValueError):
        find_dive_path("0", "0", "1e3", "1e6", factor=0.5)


def test_dive_covers_wide_range_with_small_factor():
    kfs = find_dive_path(
        "-0.743643887037158170256622233152065988617713273",
        "0.131825904205313220630844921933197942864879337",
        "1e6", "1e12", factor=100.0, probe_width=16, probe_height=9,
        probe_iterations=200,
    )
    zs = [float(to_mpf(k.zoom)) for k in kfs]
    assert zs[-1] == pytest.approx(1e12)


def test_dive_score_accepts_structured_all_exterior():
    # all-exterior but detailed is valid at depth
    assert _score(0.0, 0.5, 0.0) > 0.0
    # all-exterior and flat is rejected
    assert _score(0.0, 0.01, 0.0) < 0.0
    # mostly interior is rejected
    assert _score(0.99, 1.0, 0.0) < 0.0
    assert _score(0.5, 1.0, 0.01) < 0.0  # glitched


def test_cardioid_shortcut_respects_small_bailout():
    # with bailout=1, c=-1.1 (inside the period-2 bulb) escapes immediately
    # (|z1|^2 = 1.21 > 1); the cardioid shortcut must not declare it interior.
    cr = np.array([-1.1])
    ci = np.array([0.0])
    stats = {"iterations": np.zeros(1, np.int32), "smooth": np.zeros(1)}
    mandelbrot_grid(cr, ci, 50, 1.0, stats, power=2)
    assert stats["iterations"][0] == 1
    # sanity: with the default bailout it is interior (shortcut path)
    stats2 = {"iterations": np.zeros(1, np.int32), "smooth": np.zeros(1)}
    mandelbrot_grid(cr, ci, 50, 256.0, stats2, power=2)
    assert stats2["iterations"][0] == -1


def test_newton_interior_average_uses_actual_steps():
    # wrong-basin Newton: loop converges to another root at n < max_iter.
    from fractal_renderer.kernels import newton_grid

    cr = np.array([-0.5, 0.5])
    ci = np.array([0.1, 0.1])
    stats = {
        "iterations": np.zeros(2, np.int32),
        "smooth": np.zeros(2),
        "interior_avg": np.zeros(2),
    }
    newton_grid(cr, ci, 100, 4.0, stats, power=2, newton_root=0)
    # left pixel is interior (wrong basin); its average is finite and in [0, 1]
    assert stats["iterations"][0] == -1
    assert 0.0 <= stats["interior_avg"][0] <= 1.0


def test_animate_rejects_odd_dimensions_for_yuv420p(tmp_path):
    from fractal_renderer.animate import render_animation

    req = RenderRequest(
        view=ViewConfig(center_re="0", center_im="0", zoom="1", iterations=10,
                        auto_iterations=False),
        render=RenderConfig(width=33, height=19, aa_samples=1),
    )
    spec = AnimationSpec(duration=0.1, fps=2)
    with pytest.raises(AnimationError):
        render_animation(req, spec, str(tmp_path / "x.mp4"))


def test_animate_applies_exposure_and_gamma():
    from fractal_renderer.animate import _frame_to_u8

    img = np.full((4, 4, 3), 0.1, dtype=np.float32)
    a = _frame_to_u8(img, exposure=1.0, gamma=1.0)
    b = _frame_to_u8(img, exposure=2.0, gamma=1.0)
    c = _frame_to_u8(img, exposure=1.0, gamma=2.2)
    assert not np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert (b > a).all() and (c > a).all()


def test_random_multi_output_paths_unique(tmp_path):
    from typer.testing import CliRunner

    from fractal_renderer.cli import app

    runner = CliRunner()
    out = tmp_path / "pick"  # no extension, no {i}
    res = runner.invoke(
        app,
        ["random", "--count", "2", "--seed", "5", "--candidates", "8",
         "--preview-width", "48", "--preview-height", "27",
         "--width", "48", "--height", "27", "--aa", "1",
         "--output", str(out)],
    )
    assert res.exit_code == 0, res.output
    files = sorted(tmp_path.glob("pick-*"))
    assert len(files) == 2, [f.name for f in files]


def test_random_validates_dimensions(tmp_path):
    from typer.testing import CliRunner

    from fractal_renderer.cli import app

    runner = CliRunner()
    res = runner.invoke(app, ["random", "--width", "0", "--height", "0", "--candidates", "2"])
    assert res.exit_code == 1
    res2 = runner.invoke(app, ["random", "--aa", "0", "--candidates", "2"])
    assert res2.exit_code == 1


def test_dive_toml_roundtrips_into_animate(tmp_path):
    from typer.testing import CliRunner

    from fractal_renderer.cli import app

    runner = CliRunner()
    kf_path = tmp_path / "kf.toml"
    res = runner.invoke(
        app,
        ["dive", "--zoom-from", "1e3", "--zoom-to", "1e4",
         "--center", "-0.7436438870371587,0.131825904205313",
         "--probe-iters", "300", "--output", str(kf_path)],
    )
    assert res.exit_code == 0, res.output
    assert kf_path.is_file()
    res2 = runner.invoke(
        app,
        ["animate", "--center-path", str(kf_path), "--duration", "0.1", "--fps", "2",
         "--width", "16", "--height", "12", "--aa", "1", "--iterations", "50",
         "--output", str(tmp_path / "out.mp4")],
    )
    assert res2.exit_code == 0, res2.output
    assert (tmp_path / "out.mp4").is_file()


def test_png_sub_filter_uint8_wrap(tmp_path):
    """Sub filter with uint8 wrap produces the same decoded image."""
    from fractal_renderer.output import encode_png16

    rng = np.random.default_rng(4)
    arr = rng.integers(0, 65536, size=(3, 5, 3), dtype=np.uint16)
    data = encode_png16(arr, {})
    import struct, zlib

    pos = 8
    idat = b""
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        ctype = data[pos + 4:pos + 8]
        if ctype == b"IDAT":
            idat += data[pos + 8:pos + 8 + length]
        pos += 12 + length
    raw = zlib.decompress(idat)
    rows = np.frombuffer(raw, dtype=np.uint8).reshape(3, 1 + 5 * 6)
    assert (rows[:, 0] == 1).all()
    pix = rows[:, 1:].astype(np.int16)
    for x in range(6, 5 * 6):
        pix[:, x] = (pix[:, x] + pix[:, x - 6]) & 0xFF
    out = np.frombuffer(pix.astype(np.uint8).tobytes(), dtype=">u2").reshape(3, 5, 3)
    assert np.array_equal(out, arr)
