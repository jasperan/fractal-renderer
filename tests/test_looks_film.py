"""Looks, palette prefilter, minibrot locator and keyframe films."""

from __future__ import annotations

import json
import subprocess
from dataclasses import replace

import numpy as np
import pytest
from typer.testing import CliRunner

from fractal_renderer.cli import app, build_request
from fractal_renderer.coloring import colorize_arrays
from fractal_renderer.config import (
    ColorConfig,
    ColorMode,
    InteriorMode,
    IterationScale,
    RenderConfig,
    RenderRequest,
    ViewConfig,
)
from fractal_renderer.film import FilmSpec, glide, render_film_frame
from fractal_renderer.locate import LocateError, find_minibrot
from fractal_renderer.looks import LOOKS, apply_look, blend_colors
from fractal_renderer.palettes import get_palette, sample
from fractal_renderer.render import render

SEAHORSE = ("-0.743642301657885946118597319433777835874198977",
            "0.131826519812594723499193012305519151310169162")


def _request(look: str, width: int, zoom: str = "3e4", aa: int = 1) -> RenderRequest:
    return RenderRequest(
        view=ViewConfig(*SEAHORSE, zoom=zoom, iterations=6000),
        color=apply_look(ColorConfig(), look),
        render=RenderConfig(width=width, height=width * 9 // 16, aa_samples=aa),
    )


# -- palette prefilter -------------------------------------------------------


def _colors(de, **color):
    n = len(de)
    cfg = ColorConfig(interior_mode=InteriorMode.SOLID, palette="ultra", **color)
    stats = {
        "iterations": np.full(n, 50, np.int32),
        "smooth": np.linspace(50.0, 51.0, n),
        "de": np.asarray(de, float),
    }
    return colorize_arrays(stats, cfg)


def test_prefilter_converges_to_palette_mean_near_the_set():
    p = get_palette("ultra")
    mean = np.mean([sample(p, (k + 0.5) / 5000) for k in range(5000)], axis=0)
    got = _colors([1e-7] * 5, palette_filter=1.0, palette_density=1.0)
    np.testing.assert_allclose(got, np.broadcast_to(mean, got.shape), atol=1e-3)


def test_prefilter_leaves_smooth_areas_alone():
    np.testing.assert_allclose(
        _colors([1e4] * 5, palette_filter=1.0), _colors([1e4] * 5), atol=1e-9
    )


def test_prefilter_matches_brute_force_average():
    """One filtered sample equals the mean of many samples across its width."""
    de = 0.5
    mu = 50.0
    width = 1.0 / (np.log(2.0) * de)
    cfg = ColorConfig(interior_mode=InteriorMode.SOLID, palette="ultra", palette_density=2.0)
    fine = mu + (np.arange(4000) + 0.5) / 4000 * width - width / 2
    many = colorize_arrays({"iterations": np.full(4000, 50, np.int32), "smooth": fine}, cfg)
    one = colorize_arrays(
        {"iterations": np.array([50], np.int32), "smooth": np.array([mu]), "de": np.array([de])},
        replace(cfg, palette_filter=1.0),
    )
    np.testing.assert_allclose(one[0], many.mean(axis=0), atol=2e-3)


# -- looks -------------------------------------------------------------------


@pytest.mark.parametrize("look", sorted(LOOKS))
def test_look_survives_a_resolution_change(look):
    """A preview shows the colors of the final: same view, 4x the pixels."""
    small = render(_request(look, 128, aa=4)).image
    large = render(_request(look, 512)).image
    h, w = small.shape[:2]
    reduced = large.reshape(h, 4, w, 4, 3).mean(axis=(1, 3))
    assert np.abs(reduced - small).mean() < 0.03
    assert np.abs(reduced.mean((0, 1)) - small.mean((0, 1))).max() < 0.02


def test_light_side_is_brighter():
    """Slopes facing the light are lit, slopes facing away are not."""
    unit = {"iterations": np.array([9], np.int32), "smooth": np.array([9.0]), "de": np.array([50.0])}
    cfg = ColorConfig(palette="#808080:#808080", relief=1.0, light_azimuth=90.0)
    up = colorize_arrays({**unit, "nx": np.array([0.0]), "ny": np.array([1.0])}, cfg)
    down = colorize_arrays({**unit, "nx": np.array([0.0]), "ny": np.array([-1.0])}, cfg)
    assert up[0, 0] > 2 * down[0, 0]


def test_blend_colors_hits_both_ends_and_moves_between():
    a, b = (apply_look(ColorConfig(), n) for n in ("porcelain", "garnet"))
    assert blend_colors(a, b, 0.0) == a
    assert blend_colors(a, b, 1.0) == b
    mid = sample(blend_colors(a, b, 0.5).palette, 0.36)
    ends = [np.array(sample(get_palette(c.palette), 0.36)) for c in (a, b)]
    np.testing.assert_allclose(mid, (ends[0] + ends[1]) / 2, atol=2e-2)


def test_look_precedence_toml_then_flags(tmp_path):
    params = tmp_path / "p.toml"
    params.write_text('[color]\nedge_width = 9.0\nlook = "garnet"\n')
    from_toml = build_request(str(params), {}).color
    assert (from_toml.palette, from_toml.edge_width) == ("garnet", 9.0)
    flags = build_request(str(params), {("color", "relief"): 0.25, ("color", "look"): "plaster"})
    assert (flags.color.palette, flags.color.relief) == ("plaster", 0.25)
    assert CliRunner().invoke(app, ["render", "--look", "nope"]).exit_code == 1


# -- locate ------------------------------------------------------------------


def test_locate_finds_the_known_period_three_copy():
    mini = find_minibrot("-1.75", "0.001", "20")
    assert mini.period == 3
    # Real root of c^3 + 2c^2 + c + 1.
    assert float(mini.center_re) == pytest.approx(-1.7548776662466927, abs=1e-15)
    assert abs(float(mini.center_im)) < 1e-30


def test_located_view_is_filled_by_the_copy():
    mini = find_minibrot(*SEAHORSE, "1e5")
    view = ViewConfig(mini.center_re, mini.center_im, mini.zoom_for(), iterations=20000)
    color = ColorConfig(interior_mode=InteriorMode.SOLID, interior_color=(255, 0, 255),
                        palette="#000000:#000000")
    image = render(RenderRequest(view=view, color=color, render=RenderConfig(96, 54, 1))).image
    inside = image[:, :, 0] > 0.5
    # The full set covers 1.5066 / (3 * 16/3) of a 16:9 frame at zoom 1.
    assert inside[27, 48]
    assert inside.mean() == pytest.approx(0.094, abs=0.02)


def test_locate_rejects_views_outside_the_set():
    with pytest.raises(LocateError):
        find_minibrot("1.0", "1.0", "100")


def test_locate_output_renders(tmp_path):
    out = tmp_path / "mini.toml"
    res = CliRunner().invoke(
        app, ["locate", "--center=-1.75,0", "--zoom", "20", "--look", "gilded", "-o", str(out)]
    )
    assert res.exit_code == 0, res.output
    assert "period 3" in res.output
    req = build_request(str(out), {})
    assert req.color == apply_look(ColorConfig(), "gilded")


# -- film --------------------------------------------------------------------


def test_glide_is_monotonic_and_smooth():
    p = np.array([glide(t, 10.0, 2.0, 4.0) for t in np.linspace(0.0, 10.0, 2001)])
    v = np.diff(p)
    assert p[0] == 0.0 and p[-1] == pytest.approx(1.0)
    assert v.min() >= 0.0
    assert v[0] < 0.01 * v.max() and v[-1] < 0.01 * v.max()
    assert np.abs(np.diff(v)).max() < 0.01 * v.max()
    # Ramps longer than the film shrink to fit.
    assert glide(1.0, 1.0, 5.0, 5.0) == pytest.approx(1.0)


def _film(zoom_to="1e4", **kw) -> tuple[RenderRequest, FilmSpec]:
    spec = FilmSpec(duration=4.0, fps=10, zoom_from=1.0, ramp_in=0.0, ramp_out=0.0, hold=0.0, **kw)
    return _request("porcelain", 160, zoom=zoom_to), spec


def test_film_has_no_step_at_a_keyframe_handover():
    req, spec = _film("1024")  # 10 octaves in 4 s: a handover every 0.4 s
    before = render_film_frame(req, spec, 2.0 - 1e-7)
    after = render_film_frame(req, spec, 2.0 + 1e-7)
    ordinary = render_film_frame(req, spec, 2.1)
    assert np.abs(before - after).mean() < 0.02 * np.abs(ordinary - after).mean()


def test_film_ends_on_the_still():
    req, spec = _film("3e4")
    req = replace(req, color=replace(req.color, iteration_scale=IterationScale.LOG))
    last = render_film_frame(req, spec, spec.duration)
    still = render(replace(req, render=replace(req.render, aa_samples=3))).image
    # The film's reconstruction filter is slightly softer than the still's box.
    assert np.abs(last - still).mean() < 0.03
    assert np.corrcoef(last.ravel(), still.ravel())[0, 1] > 0.97


def test_film_cli_encodes_every_frame(tmp_path):
    params = tmp_path / "p.toml"
    params.write_text(
        f'[view]\ncenter_re = "{SEAHORSE[0]}"\ncenter_im = "{SEAHORSE[1]}"\nzoom = "1e8"\n'
        '[color]\nlook = "porcelain"\n'
    )
    out = tmp_path / "f.mp4"
    res = CliRunner().invoke(app, [
        "film", str(params), "-o", str(out), "--duration", "1", "--fps", "12", "--hold", "0.2",
        "--looks", "porcelain,garnet", "--width", "96", "--height", "54",
    ])
    assert res.exit_code == 0, res.output
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v",
         "-show_entries", "stream=nb_read_frames,width,height,color_range,color_space,"
         "color_transfer,color_primaries", "-of", "json", str(out)],
        capture_output=True, check=True,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    assert (stream["width"], stream["height"], stream["nb_read_frames"]) == (96, 54, "12")
    # Untagged video is shown with whatever colors the player guesses.
    tags = ("color_range", "color_space", "color_transfer", "color_primaries")
    assert [stream.get(k) for k in tags] == ["tv", "bt709", "bt709", "bt709"]


@pytest.mark.parametrize("args", [["--looks", "porcelain,gilded"], ["--zoom-from", "1e9"],
                                  ["--hold", "99"]])
def test_film_rejects_impossible_requests(tmp_path, args):
    params = tmp_path / "p.toml"
    params.write_text('[view]\nzoom = "10"\n')
    res = CliRunner().invoke(app, ["film", str(params), "-o", str(tmp_path / "x.mp4"), *args])
    assert res.exit_code == 2 and not (tmp_path / "x.mp4").exists()


# -- regressions from review -------------------------------------------------


def test_locate_ignores_a_shorter_cycle_outside_the_view():
    """This view's disc test names period 468; the root near it has period 156
    and lies outside, which used to yield a size of 1e408."""
    view = ("-0.74364388703715", "0.13182590420531")
    try:
        mini = find_minibrot(*view, "1e7")
    except LocateError:
        return
    assert float(mini.size) < 1e-7
    assert abs(float(mini.center_re) - float(view[0])) < 4e-7
    assert abs(float(mini.center_im) - float(view[1])) < 4e-7


def test_equalize_handles_a_view_dominated_by_one_count():
    from fractal_renderer.coloring import equalizing_lut

    lut = equalizing_lut(np.concatenate([np.full(999, 5.0), [1000.0]]))
    assert np.isfinite(lut).all() and np.all(np.diff(lut[2:]) >= 0)


@pytest.mark.parametrize("height", [1, 3, 5, 8])
def test_film_frames_of_any_height(height):
    req, spec = _film("50")
    req = replace(req, render=RenderConfig(width=64, height=height))
    assert np.isfinite(render_film_frame(req, spec, 1.3)).all()


def test_zoom_limit_is_reported_not_garbled():
    deep = RenderRequest(view=ViewConfig("0.3", "0.3", "9e9999", 50, auto_iterations=False), render=RenderConfig(8, 8, 1))
    render(deep)
    with pytest.raises(ValueError, match="1e10000"):
        render(replace(deep, view=replace(deep.view, zoom="1e10001")))


def test_looks_do_not_leak_into_each_other():
    plain = ColorConfig()
    for name in LOOKS:
        assert apply_look(apply_look(plain, "garnet"), name) == apply_look(plain, name)


def test_default_look_yields_to_any_description_of_color(tmp_path):
    garnet = apply_look(ColorConfig(), "garnet")
    assert build_request(None, {}).color == garnet
    # A palette alone refines the look; a coloring mode replaces it.
    assert build_request(None, {("color", "palette"): "abyss"}).color == replace(garnet, palette="abyss")
    assert build_request(None, {("color", "mode"): "stripe_average"}).color == ColorConfig(
        mode=ColorMode.STRIPE_AVERAGE
    )
    assert build_request(None, {("color", "look"): "none"}).color == ColorConfig()
    path = tmp_path / "old.toml"
    path.write_text('[color]\npalette = "abyss"\n')
    assert build_request(str(path), {}).color == ColorConfig(palette="abyss")
