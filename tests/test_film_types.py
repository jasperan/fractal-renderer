"""Films with a moving camera, Newton films and HDR films."""

from __future__ import annotations

import json
import math
import subprocess
from dataclasses import replace

import mpmath
import numpy as np
import pytest

from fractal_renderer.animate import AnimationError
from fractal_renderer.config import (
    ColorConfig,
    ColorMode,
    Formula,
    IterationScale,
    KernelConfig,
    RenderConfig,
    RenderRequest,
    ViewConfig,
)
from fractal_renderer.film import FilmSpec, _prepare, render_film, render_film_frame
from fractal_renderer.looks import apply_look
from fractal_renderer.perturbation import perturbation_grid
from fractal_renderer.render import _SampleGrid

SEAHORSE = ("-0.743642301657885946118597319433777835874198977",
            "0.131826519812594723499193012305519151310169162")
MANDALA = ("-0.775703062747833951318409602983307505595524930544640054268219147729338992",
           "0.136421224779294749875677621581253652662762381041643480634169144085467020")
LOG = replace(apply_look(ColorConfig(), "porcelain"), iteration_scale=IterationScale.LOG)


def _request(zoom: str, look: str = "porcelain", center=SEAHORSE, **kernel) -> RenderRequest:
    return RenderRequest(
        kernel=KernelConfig(**kernel),
        view=ViewConfig(*center, zoom=zoom, iterations=1500),
        color=apply_look(ColorConfig(), look),
        render=RenderConfig(width=96, height=54),
    )


def _newton_cycle(power: int) -> tuple[str, str]:
    """A repelling 3-cycle of Newton's method: detail at every depth around it."""
    z = {3: mpmath.mpc(0.2, 0.6), 6: mpmath.mpc(0.5, 0.4)}[power]
    with mpmath.workdps(60):
        for _ in range(40):
            w, slope = z, mpmath.mpf(1)
            for _ in range(3):
                slope *= (1 - mpmath.mpf(1) / power) * (1 - w ** -power)
                w -= (w**power - 1) / (power * w ** (power - 1))
            z -= (w - z) / (slope - 1)
        assert abs(slope) > 2
        return mpmath.nstr(z.real, 50), mpmath.nstr(z.imag, 50)


def _assert_no_step(req: RenderRequest, spec: FilmSpec, handover: float) -> None:
    """The picture is the same just before and after a keyframe handover.

    Two pixels along the frame's edge switch to the coarser keyframe there, in
    every film, so they do not count.
    """
    before, after, later = (
        render_film_frame(req, spec, handover + dt)[4:-4, 4:-4] for dt in (-1e-7, 1e-7, 0.05)
    )
    assert np.abs(before - after).mean() < 0.002 * np.abs(later - after).mean()


# -- moving camera -----------------------------------------------------------


@pytest.mark.parametrize("zoom_from, zoom_to", [("0.7", "1e40"), ("1e3", "3e3"), ("50", "50")])
def test_camera_never_jumps_on_screen(zoom_from, zoom_to):
    spec = FilmSpec(
        duration=40.0, zoom_from=zoom_from, sway=0.2,
        center_from=tuple(mpmath.nstr(mpmath.mpf(c) + d / mpmath.mpf(zoom_from), 45)
                          for c, d in zip(SEAHORSE, (1.5, -1.0))),
    )
    _, _, camera = _prepare(_request(zoom_to), spec)
    octave, x, y, _ = camera.path.T
    assert (x[0], y[0]) == pytest.approx((0.5, -1.0 / 3.0), rel=1e-12)
    assert camera.path[-1, 1:].tolist() == [0.0, 0.0, 0.0]
    # Velocity of the picture's middle, in frame heights per second.
    zoom = math.log(2.0) * np.diff(octave) * 60
    vx = np.diff(x) * 60 - x[1:] * zoom
    vy = np.diff(y) * 60 - y[1:] * zoom
    assert np.hypot(vx, vy).max() < 2.0
    # At rest at both ends, and no frame changes the speed by more than a sliver.
    assert np.hypot(np.diff(vx, prepend=0.0, append=0.0), np.diff(vy, prepend=0.0, append=0.0)).max() < 0.03


def test_film_starts_at_the_other_center_exactly_at_depth():
    """The centers differ from the 41st digit on, far below any float's reach."""
    with mpmath.workdps(80):  # a third and a sixth of the frame: whole samples
        other = tuple(mpmath.nstr(mpmath.mpf(c) + mpmath.mpf(d) * mpmath.mpf(10) ** -41, 72)
                      for c, d in zip(MANDALA, (2, -1)))
    spec = FilmSpec(duration=4.0, fps=10, hold=0.5, zoom_from="5e40")
    drifting = replace(_request("1e41", center=MANDALA), color=LOG)
    drifting = replace(drifting, view=replace(drifting.view, iterations=58620))
    there = replace(drifting, view=replace(drifting.view, center_re=other[0], center_im=other[1]))
    got = render_film_frame(drifting, replace(spec, center_from=other), 0.0)
    want = render_film_frame(there, spec, 0.0)
    unmoved = render_film_frame(drifting, spec, 0.0)
    assert np.abs(got - want).mean() < 0.01 * np.abs(unmoved - want).mean()


def test_moving_camera_leaves_no_gaps_and_no_steps():
    """Off-target frames reach outside the centered keyframe grid."""
    spec = FilmSpec(
        duration=8.0, fps=10, zoom_from=1.0, ramp_in=0.0, ramp_out=0.0, hold=0.0,
        center_from=("1.9", "1.1"), sway=0.3,
    )
    req = _request("1024")  # a handover every 0.8 s
    _, _, camera = _prepare(req, spec)
    x0, y0, x1, y1 = camera.box(0, 192, 108)
    assert x1 > 192 and y0 < 0
    for t in (0.0, 0.2, 0.79, 1.5, 2.7, 4.0):
        frame = render_film_frame(req, spec, t)
        assert frame.max(axis=2).min() > 0.0  # unfilled pixels are exactly black
    _assert_no_step(req, spec, 1.6)


@pytest.mark.parametrize("zoom", ["3e2", "1e9"])
def test_moving_film_ends_on_the_plain_films_last_frame(zoom):
    spec = FilmSpec(duration=3.0, fps=10, hold=0.5, zoom_from=20.0)
    moving = replace(spec, center_from=("-0.72", "0.18"), sway=0.2)
    req, last = _request(zoom), 2.9
    np.testing.assert_array_equal(
        render_film_frame(req, moving, last), render_film_frame(req, spec, last)
    )


@pytest.mark.parametrize("change, message", [
    (dict(zoom_from="1e4", center_from=("-0.75", "0.13")), "start wider"),
    (dict(duration=0.5, hold=0.1, zoom_from="1e4", center_from=("-0.7433", "0.1318")), "per second"),
    (dict(sway=0.8), "sway"),
    (dict(center_from=("left", "0")), "center_from"),
])
def test_camera_paths_that_cannot_look_good_are_rejected(change, message):
    with pytest.raises(AnimationError, match=message):
        render_film_frame(_request("3e4"), FilmSpec(**change), 0.0)


# -- Newton ------------------------------------------------------------------


def _newton_count(z, power: int) -> float:
    """Smooth count with the root's offset, in exact arithmetic."""
    count, n = None, 0
    while True:
        n += 1
        step = (z**power - 1) / (power * z ** (power - 1))
        if count is None and abs(step) < 1e-4:
            count = n + 1 - math.log2(float(mpmath.log(abs(step)) / math.log(1e-4)))
        z -= step
        if abs(step) < 1e-24:
            return count + round(float(mpmath.arg(z)) * power / (2 * math.pi)) % power * 20 / power


@pytest.mark.parametrize("zoom", ["1e18", "9e26"])
def test_newton_is_accurate_to_the_depth_films_allow(zoom):
    req = replace(
        _request(zoom, center=_newton_cycle(3), formula=Formula.NEWTON, power=3),
        render=RenderConfig(width=1920, height=1080, aa_samples=1),
    )
    _prepare(req, FilmSpec())
    rows, cols = [100, 540, 1000], [150, 700, 1300, 1800]
    with mpmath.workdps(70):
        center = mpmath.mpc(req.view.center_re, req.view.center_im)
        for row in rows:
            for col in cols:
                cr, ci = _SampleGrid(req).tile_coords(col, col + 1, row, row + 1, deltas=True)
                got = perturbation_grid(req, cr, ci, {"smooth", "de"})
                want = _newton_count(center + mpmath.mpc(cr[0], ci[0]), 3)
                # The count's slope turns its error into pixels.
                error = abs(got["smooth"][0] - want) * math.log(2.0) * got["de"][0]
                assert error < 0.01


def test_newton_depth_limit_is_reported():
    req = _request("1e30", center=_newton_cycle(3), formula=Formula.NEWTON, power=3)
    with pytest.raises(AnimationError, match=r"Newton films reach zoom 1\.\de\+28"):
        _prepare(req, FilmSpec())


@pytest.mark.parametrize("root", [-1, 2])
def test_newton_film_has_no_step_at_a_keyframe_handover(root):
    req = _request(str(2**22), center=_newton_cycle(6), formula=Formula.NEWTON, power=6,
                   newton_root=root)
    spec = FilmSpec(duration=1.0, fps=20, zoom_from=2**18, ramp_in=0.0, ramp_out=0.0, hold=0.0)
    _assert_no_step(req, spec, 0.5)


@pytest.mark.parametrize("mode", [ColorMode.PLAIN_ITERATION, ColorMode.STRIPE_AVERAGE])
def test_newton_points_keep_their_color_from_one_keyframe_to_the_next(mode):
    """Keyframes 2^19 and 2^20 lie on both sides of the zoom where stills change
    engines, which count steps and average stripes differently."""
    flat = ColorConfig(mode=mode, palette="porcelain", iteration_scale=IterationScale.LOG,
                       stripe_frequency=3.0)
    req = replace(_request(str(2**22), center=_newton_cycle(6), formula=Formula.NEWTON, power=6),
                  color=flat, render=RenderConfig(width=192, height=128))
    spec = FilmSpec(duration=1.0, fps=20, zoom_from=2**18, ramp_in=0.0, ramp_out=0.0, hold=0.0)
    outer = render_film_frame(req, spec, 0.25)[32:96, 48:144]
    inner = render_film_frame(req, spec, 0.5)
    blocks = [im.reshape(8, n // 8, 8, -1, 3).mean(axis=(1, 3)) for im, n in ((outer, 64), (inner, 128))]
    assert np.abs(blocks[0] - blocks[1]).mean() < 0.01


# -- HDR ---------------------------------------------------------------------

M709_TO_2020 = np.array([[0.6274, 0.3293, 0.0433], [0.0691, 0.9195, 0.0114], [0.0164, 0.0880, 0.8956]])


def _nits(signal: np.ndarray, hdr: str) -> np.ndarray:
    """Display light of a decoded BT.2020 signal, written from BT.2100."""
    if hdr == "pq":
        v = signal ** (1 / 78.84375)
        return 10000 * (np.maximum(v - 0.8359375, 0) / (18.8515625 - 18.6875 * v)) ** (1 / 0.1593017578125)
    a, b, c = 0.17883277, 0.28466892, 0.55991073
    scene = np.where(signal <= 0.5, signal**2 / 3, (np.exp((signal - c) / a) + b) / 12)
    luma = scene @ [0.2627, 0.6780, 0.0593]
    return 1000 * luma[..., None] ** 0.2 * scene


def _film(tmp_path, req: RenderRequest, hdr: str) -> tuple[dict, dict, np.ndarray]:
    """Summary, ffprobe's view and the decoded first frame of a still film."""
    out = tmp_path / f"{hdr}.mp4"
    spec = FilmSpec(duration=0.4, fps=10, hold=0.2, zoom_from=req.view.zoom, hdr=hdr, crf=4,
                    preset="ultrafast")
    summary = render_film(req, spec, str(out))
    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v", "-show_streams", "-show_frames",
         "-read_intervals", "%+#1", "-of", "json", str(out)], capture_output=True, check=True,
    ).stdout)
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(out), "-frames:v", "1", "-vf",
         "scale=in_color_matrix=bt2020:in_range=tv:out_range=full", "-f", "rawvideo",
         "-pix_fmt", "rgb48le", "-"], capture_output=True, check=True,
    ).stdout
    shape = (req.render.height, req.render.width, 3)
    return summary, probe, np.frombuffer(raw, "<u2").reshape(shape) / 65535.0


@pytest.mark.parametrize("hdr, transfer", [("pq", "smpte2084"), ("hlg", "arib-std-b67")])
def test_hdr_film_is_tagged_and_brighter_than_white(tmp_path, hdr, transfer):
    req = _request("3e4", "plaster")
    summary, probe, signal = _film(tmp_path, req, hdr)
    stream = probe["streams"][0]
    assert [stream[k] for k in ("codec_name", "pix_fmt", "color_range", "color_space",
                                "color_transfer", "color_primaries")] == [
        "hevc", "yuv420p10le", "tv", "bt2020nc", transfer, "bt2020"]
    side = {d["side_data_type"]: d for d in probe["frames"][0].get("side_data_list", [])}
    if hdr == "pq":
        light = side["Content light level metadata"]
        assert summary["max_cll"] <= light["max_content"] == 1000
        assert side["Mastering display metadata"]["max_luminance"] == "10000000/10000"
    else:
        assert not any("light" in kind or "Mastering" in kind for kind in side)

    nits = _nits(signal, hdr)
    linear = render_film_frame(req, FilmSpec(zoom_from=req.view.zoom, hdr=hdr), 0.0)
    want = 203.0 * linear @ M709_TO_2020.T
    # Chroma is stored at half resolution, so compare brightness.
    luma = np.array([0.2627, 0.6780, 0.0593])
    # Below the highlight rolloff the file holds the picture's own light levels.
    below = want.max(axis=2) < 700
    ratio = (nits @ luma)[below] / (want @ luma)[below]
    assert np.median(ratio) == pytest.approx(1.0, abs=0.01)
    assert np.quantile(np.abs(ratio - 1.0), 0.9) < 0.05
    # Slopes facing the light are far above white, not SDR in a new container.
    assert np.quantile(nits @ luma, 0.99) > 1.5 * 203
    assert summary["max_cll"] == pytest.approx(want.max(), rel=0.1)


@pytest.mark.parametrize("hdr", ["pq", "hlg"])
def test_hdr_white_is_203_nits_and_the_peak_1000(tmp_path, hdr):
    def flat(exposure: float) -> float:
        color = ColorConfig(palette="inline:255,255,255;255,255,255", interior_color=(255,) * 3,
                            interior_mode="solid", exposure=exposure)
        summary, _, signal = _film(tmp_path, replace(_request("1"), color=color), hdr)
        level = float(np.median(_nits(signal, hdr)))
        assert summary["max_cll"] == pytest.approx(level, rel=0.02)
        assert summary["max_fall"] == pytest.approx(level, rel=0.02)
        return level

    assert flat(1.0) == pytest.approx(203, rel=0.01)
    assert flat(50.0) == pytest.approx(1000, rel=0.01)


def test_hdr_only_changes_what_faces_the_light():
    req, spec = _request("3e4"), FilmSpec(zoom_from="3e4")
    sdr = render_film_frame(req, spec, 0.0)
    hdr = render_film_frame(req, replace(spec, hdr="pq"), 0.0)
    assert (hdr >= sdr - 1e-6).all()
    assert (np.abs(hdr - sdr).max(axis=2) < 1e-6).mean() > 0.2
    # Specular light adds to that instead of being cut off at white.
    shiny = replace(req, color=replace(req.color, specular=0.6, relief_width=40.0))
    dull = replace(shiny, color=replace(shiny.color, specular=0.0))
    gain = [render_film_frame(r, replace(spec, hdr="pq"), 0.0) for r in (shiny, dull)]
    assert (gain[0] - gain[1]).max() > 1.0


def test_hdr_needs_an_encoder_that_can_carry_it(tmp_path):
    with pytest.raises(AnimationError, match="libx265"):
        render_film(_request("3e4"), FilmSpec(hdr="pq", codec="libx264"), str(tmp_path / "x.mp4"))
    with pytest.raises(AnimationError, match="hdr"):
        render_film(_request("3e4"), FilmSpec(hdr="dolby"), str(tmp_path / "x.mp4"))
    assert not list(tmp_path.iterdir())
