"""Tests for fractal_renderer.animate (keyframe interpolation, encoding)."""

from __future__ import annotations

import math
import shutil

import pytest

from fractal_renderer.animate import (
    AnimationError,
    AnimationSpec,
    ease,
    frame_requests,
    render_animation,
)
from fractal_renderer.config import (
    ColorConfig,
    Formula,
    KernelConfig,
    RenderConfig,
    RenderRequest,
    ViewConfig,
)
from fractal_renderer.precision import to_mpf


def _base(**view_kwargs) -> RenderRequest:
    return RenderRequest(
        view=ViewConfig(
            center_re="-0.7436438870371587",
            center_im="0.131825904205313",
            zoom="10",
            iterations=60,
            auto_iterations=False,
            **view_kwargs,
        ),
        color=ColorConfig(palette="abyss", palette_density=0.3),
        render=RenderConfig(width=16, height=12, aa_samples=1),
    )


def test_ease_curves():
    for kind in ("linear", "ease_in", "ease_out", "ease_in_out"):
        assert ease(0.0, kind) == pytest.approx(0.0)
        assert ease(1.0, kind) == pytest.approx(1.0)
        assert 0.0 <= ease(0.37, kind) <= 1.0
    assert ease(0.5, "linear") == 0.5
    assert ease(0.5, "ease_in_out") == 0.5
    assert ease(0.25, "ease_in") < ease(0.25, "linear")
    assert ease(0.75, "ease_out") > ease(0.75, "linear")
    # clamped outside [0, 1]
    assert ease(-1.0) == 0.0 and ease(2.0) == 1.0
    with pytest.raises(AnimationError):
        ease(0.5, "bogus")


def test_frame_requests_zoom_geometric():
    req = _base()
    spec = AnimationSpec(duration=1.0, fps=10, zoom_from="10", zoom_to="1000", easing="linear")
    frames = list(frame_requests(req, spec))
    assert len(frames) == 10
    zs = [float(to_mpf(f.view.zoom)) for f in frames]
    assert zs[0] == pytest.approx(10.0)
    assert zs[-1] == pytest.approx(1000.0)
    # geometric (constant log-zoom rate) between endpoints
    ratios = [zs[i + 1] / zs[i] for i in range(len(zs) - 1)]
    assert all(r == pytest.approx(ratios[0], rel=1e-6) for r in ratios)
    # everything except the view is unchanged
    assert all(f.color == req.color and f.render == req.render for f in frames)


def test_frame_requests_center_pan():
    req = _base()
    spec = AnimationSpec(
        duration=1.0,
        fps=5,
        zoom_from="1",
        zoom_to="1",
        center_to=("0.25", "-0.5"),
        easing="linear",
    )
    frames = list(frame_requests(req, spec))
    assert len(frames) == 5
    re0, im0 = float(frames[0].view.center_re), float(frames[0].view.center_im)
    re1, im1 = float(frames[-1].view.center_re), float(frames[-1].view.center_im)
    assert re0 == pytest.approx(-0.7436438870371587)
    assert im0 == pytest.approx(0.131825904205313)
    assert re1 == pytest.approx(0.25)
    assert im1 == pytest.approx(-0.5)


def test_frame_requests_center_path_interpolates_log_zoom():
    req = _base()
    path = (
        ("1", "0.0", "0.0"),
        ("10", "1.0", "0.0"),
        ("100", "1.0", "2.0"),
    )
    spec = AnimationSpec(
        duration=1.0, fps=11, easing="linear", center_path=path
    )
    frames = list(frame_requests(req, spec))
    assert len(frames) == 11
    zs = [float(to_mpf(f.view.zoom)) for f in frames]
    assert zs[0] == pytest.approx(1.0, rel=1e-6)
    assert zs[-1] == pytest.approx(100.0, rel=1e-6)
    # midpoint (t=0.5) is zoom 10 exactly, center at the middle keyframe
    mid = frames[5]
    assert float(to_mpf(mid.view.zoom)) == pytest.approx(10.0, rel=1e-6)
    assert float(mid.view.center_re) == pytest.approx(1.0, abs=1e-6)
    assert float(mid.view.center_im) == pytest.approx(0.0, abs=1e-6)


def test_frame_requests_validation():
    req = _base()
    with pytest.raises(AnimationError):
        list(frame_requests(req, AnimationSpec(duration=0.0)))
    with pytest.raises(AnimationError):
        list(frame_requests(req, AnimationSpec(fps=0)))
    with pytest.raises(AnimationError):
        list(frame_requests(req, AnimationSpec(easing="nope")))
    with pytest.raises(AnimationError):
        list(frame_requests(req, AnimationSpec(center_path=(("1", "0", "0"),))))


def test_animation_rejects_bad_zoom():
    req = _base()
    with pytest.raises(AnimationError):
        list(frame_requests(req, AnimationSpec(zoom_from="0", zoom_to="1")))


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_render_animation_smoke(tmp_path):
    req = RenderRequest(
        view=ViewConfig(
            center_re="0.0",
            center_im="0.0",
            zoom="0.6",
            iterations=40,
            auto_iterations=False,
        ),
        color=ColorConfig(palette="abyss", palette_density=0.3),
        render=RenderConfig(width=48, height=32, aa_samples=1),
    )
    spec = AnimationSpec(duration=0.4, fps=10, zoom_from="0.6", zoom_to="1.2")
    out = tmp_path / "clip.mp4"
    calls = []
    summary = render_animation(req, spec, str(out), on_frame=lambda d, t, s: calls.append((d, t)))
    assert out.is_file() and out.stat().st_size > 0
    assert summary["frames"] == 4
    assert summary["fps"] == 10
    assert summary["width"] == 48 and summary["height"] == 32
    assert calls[-1] == (4, 4)


def test_render_animation_missing_ffmpeg(tmp_path):
    req = _base()
    spec = AnimationSpec(duration=0.1, fps=10)
    with pytest.raises(AnimationError):
        render_animation(req, spec, str(tmp_path / "x.mp4"), ffmpeg="/nonexistent/ffmpeg")
