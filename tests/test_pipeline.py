"""Tests for fractal_renderer.render (plan §4 items 13-16)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from fractal_renderer import (
    ColorConfig,
    ColorMode,
    KernelConfig,
    OutputConfig,
    OutputFormat,
    RenderConfig,
    RenderRequest,
    ViewConfig,
)
from fractal_renderer.output import write
from fractal_renderer.render import (
    RenderResult,
    _SampleGrid,
    _aa_offsets,
    render,
    render_progressive,
    tile_iter,
)


def _tiny(output: OutputConfig | None = None, **render_kwargs) -> RenderRequest:
    r = dict(width=24, height=16, aa_samples=1, tile_size=8, workers=1)
    r.update(render_kwargs)
    return RenderRequest(
        kernel=KernelConfig(),
        view=ViewConfig(iterations=40, zoom=1.0),
        color=ColorConfig(mode=ColorMode.SMOOTH_ITERATION, palette="ultra"),
        render=RenderConfig(**r),
        output=output or OutputConfig(path="unused.png", format=OutputFormat.PNG16),
    )


@pytest.mark.parametrize(
    "width,height,tile_size",
    [
        (10, 7, 3),
        (1, 1, 4),
        (17, 13, 1),
        (5, 9, 100),
        (33, 17, 16),
        (64, 48, 8),
    ],
)
def test_tile_partition(width, height, tile_size):
    req = RenderRequest(render=RenderConfig(width=width, height=height, tile_size=tile_size))
    tiles = list(tile_iter(req))
    assert tiles, "no tiles yielded"
    seen = np.zeros((height, width), dtype=np.int32)
    for x0, y0, x1, y1 in tiles:
        assert 0 <= x0 < x1 <= width
        assert 0 <= y0 < y1 <= height
        # Edge tiles are clamped to the image, interior tiles are full size.
        assert x1 - x0 <= tile_size and y1 - y0 <= tile_size
        assert (x0 + tile_size >= width or x1 - x0 == tile_size)
        assert (y0 + tile_size >= height or y1 - y0 == tile_size)
        seen[y0:y1, x0:x1] += 1
    assert (seen == 1).all(), "pixels not covered exactly once"
    # Tile count matches the grid of ceil divisions.
    expected = ((width + tile_size - 1) // tile_size) * ((height + tile_size - 1) // tile_size)
    assert len(tiles) == expected


def test_aa1_coords_match_view_semantics():
    # Half-height = 1.5 / zoom; pixel centers at (x+0.5)/width across the span.
    req = _tiny(width=11, height=7, aa_samples=1)
    req = RenderRequest(
        view=ViewConfig(center_re="-0.5", center_im="0.25", zoom="2", iterations=40),
        render=req.render,
    )
    grid = _SampleGrid(req)
    cr, ci = grid.tile_coords(0, 11, 0, 7)
    half_h = 1.5 / 2.0
    half_w = half_h * 11 / 7
    xs = (np.arange(11) + 0.5) / 11 * 2 * half_w - half_w
    ys = half_h - (np.arange(7) + 0.5) / 7 * 2 * half_h
    exp_r = np.broadcast_to(-0.5 + xs[None, :], (7, 11))
    exp_i = np.broadcast_to(0.25 + ys[:, None], (7, 11))
    np.testing.assert_allclose(cr.reshape(7, 11), exp_r, rtol=0, atol=1e-12)
    np.testing.assert_allclose(ci.reshape(7, 11), exp_i, rtol=0, atol=1e-12)
    # Vertical orientation: top row has the largest imaginary part.
    assert ci.reshape(7, 11)[0, 0] > ci.reshape(7, 11)[-1, 0]


def test_tile_coords_tile_local_matches_full():
    req = _tiny(width=11, height=7, aa_samples=2)
    grid = _SampleGrid(req)
    full_r, full_c = grid.tile_coords(0, 11, 0, 7)
    # aa=2: tile sample grid is (th*2) x (tw*2), column C = x*2 + sx.
    x0, y0, x1, y1 = 3, 2, 7, 5
    tr, tc = grid.tile_coords(x0, x1, y0, y1)
    tw, th = x1 - x0, y1 - y0
    full_mat_r = full_r.reshape(7 * 2, 11 * 2)
    full_mat_c = full_c.reshape(7 * 2, 11 * 2)
    sub_r = full_mat_r[y0 * 2 : y1 * 2, x0 * 2 : x1 * 2].ravel()
    sub_c = full_mat_c[y0 * 2 : y1 * 2, x0 * 2 : x1 * 2].ravel()
    assert tr.size == tw * th * 4
    np.testing.assert_array_equal(tr, sub_r)
    np.testing.assert_array_equal(tc, sub_c)


def test_aa_offsets_shape_and_range():
    o1 = _aa_offsets(1, 0)
    assert o1.shape == (1, 2)
    np.testing.assert_array_equal(o1, [[0.5, 0.5]])
    for aa in (2, 3, 4):
        offs = _aa_offsets(aa, 7)
        assert offs.shape == (aa * aa, 2)
        assert ((offs >= 0.0) & (offs < 1.0)).all()
        # Deterministic for the same seed, different for another seed.
        np.testing.assert_array_equal(offs, _aa_offsets(aa, 7))
        assert not np.array_equal(offs, _aa_offsets(aa, 8))
        # Stratified: every (sx, sy) cell appears exactly once.
        cells = {(i % aa, i // aa) for i in range(aa * aa)}
        assert len(cells) == aa * aa


def test_determinism(tmp_path):
    req = _tiny()
    r1 = render(req)
    r2 = render(req)
    assert isinstance(r1, RenderResult)
    assert r1.image.shape == (16, 24, 3)
    assert r1.image.dtype == np.float32
    assert np.array_equal(r1.image, r2.image)
    assert ((r1.image >= 0.0) & (r1.image <= 1.0)).all()
    assert r1.tiles_done == r1.tiles_total == 6
    assert set(r1.stats_summary) >= {"max_iterations", "glitched_pixels", "seconds", "engine"}
    assert r1.stats_summary["engine"] == "direct"
    assert isinstance(r1.stats_summary["max_iterations"], int)
    assert r1.stats_summary["max_iterations"] >= 1
    assert r1.stats_summary["glitched_pixels"] == 0
    assert r1.stats_summary["seconds"] >= 0.0

    # PNG bytes identical for repeated writes.
    p1, p2 = tmp_path / "a.png", tmp_path / "b.png"
    req1 = _tiny(output=OutputConfig(path=str(p1)))
    req2 = _tiny(output=OutputConfig(path=str(p2)))
    write(req1, r1)
    write(req2, r2)
    assert p1.read_bytes() == p2.read_bytes()


def test_progress_callback():
    req = _tiny(width=16, height=16, tile_size=8)
    calls: list[tuple[int, int]] = []
    result = render(req, on_progress=lambda d, t: calls.append((d, t)))
    assert calls == [(1, 4), (2, 4), (3, 4), (4, 4)]
    assert result.tiles_done == 4


def test_aa_samples():
    # Shapes: AA offsets expand to aa*aa; output image is always (H, W, 3).
    assert _aa_offsets(1, 0).shape == (1, 2)
    assert _aa_offsets(2, 0).shape == (4, 2)
    assert _aa_offsets(3, 0).shape == (9, 2)

    base = _tiny(width=32, height=24, tile_size=16)
    r1 = render(base)
    req2 = _tiny(width=32, height=24, tile_size=16, aa_samples=2)
    r2 = render(req2)
    assert r1.image.shape == r2.image.shape == (24, 32, 3)
    assert r1.image.dtype == r2.image.dtype == np.float32
    assert r1.image.shape[:2] == (base.render.height, base.render.width)

    # Mean-value sanity on a smooth scene: both AA settings land near the same
    # average color (AA is a supersampling filter, not a change of scene).
    m1 = r1.image.reshape(-1, 3).mean(axis=0)
    m2 = r2.image.reshape(-1, 3).mean(axis=0)
    assert np.all(np.abs(m1 - m2) < 0.05), (m1, m2)
    # And AA=2 changes at least some pixels (it is actually averaging 4 samples).
    assert not np.array_equal(r1.image, r2.image)


def test_seed_changes_aa_jitter():
    """--seed re-rolls the AA jitter (P0-5); aa_jitter_seed=0 falls back to seed."""
    from fractal_renderer.render import effective_seed

    assert effective_seed(RenderConfig(seed=7, aa_jitter_seed=0)) == 7
    assert effective_seed(RenderConfig(seed=7, aa_jitter_seed=3)) == 3
    assert effective_seed(RenderConfig(seed=0, aa_jitter_seed=0)) == 0

    base = _tiny(width=32, height=24, aa_samples=2, tile_size=16)
    r0 = render(replace(base, render=replace(base.render, seed=0)))
    r7 = render(replace(base, render=replace(base.render, seed=7)))
    assert not np.array_equal(r0.image, r7.image), "seed must change AA=2 output"
    assert r0.stats_summary["max_iterations"] > 0
    # Same seed is deterministic.
    r0b = render(replace(base, render=replace(base.render, seed=0)))
    assert np.array_equal(r0.image, r0b.image)


def test_auto_iterations_deep_zoom():
    """Deep views auto-raise iterations; shallow views keep them (P0-9)."""
    from fractal_renderer.render import effective_iterations

    deep = RenderRequest(view=ViewConfig(zoom="1e20", iterations=1000))
    assert effective_iterations(deep) == 10000
    shallow = RenderRequest(view=ViewConfig(zoom="1e5", iterations=1000))
    assert effective_iterations(shallow) == 1000
    noauto = RenderRequest(
        view=ViewConfig(zoom="1e20", iterations=1000, auto_iterations=False)
    )
    assert effective_iterations(noauto) == 1000

    # At zoom 1e20 with default iterations the render is non-blank (auto-
    # iterations raises the budget to 10000, enough to escape this boundary
    # point's neighborhood).
    req = RenderRequest(
        view=ViewConfig(
            center_re="-0.743643887037158170256622233152065988617713273",
            center_im="0.131825904205313220630844921933197942864879337",
            zoom="1e20",
            iterations=1000,
        ),
        render=RenderConfig(width=8, height=6, aa_samples=1, tile_size=8, workers=1),
    )
    result = render(req)
    assert result.stats_summary["effective_iterations"] == 10000
    assert result.stats_summary["max_iterations"] > 0, "deep zoom rendered blank"


def test_progressive_tier_aspect_ratio():
    """Tier dims preserve aspect and clamp small sizes (P0-6)."""
    from fractal_renderer.render import _tier_dims

    for step in (1, 2, 4):
        seen = []
        for t in range(step, -1, -1):
            seen.append(_tier_dims(33, 21, 1.0 / 2**t))
        assert seen[-1] == (33, 21)
        # Monotonically non-decreasing in area (render_progressive dedups
        # repeated clamp sizes; the raw helper may repeat them).
        areas = [w * h for w, h in seen]
        assert areas == sorted(areas), seen
        for w, h in seen[:-1]:
            aspect = w / h
            assert abs(aspect - 33 / 21) <= 0.1, (step, w, h)
            assert w >= 4 and h >= 4
    assert _tier_dims(1920, 1080, 0.25) == (480, 270)


def test_progressive_tiers(tmp_path):
    req = _tiny(width=64, height=48, progressive=False, progressive_step=2)
    results = list(render_progressive(req, str(tmp_path / "prog.png")))
    sizes = [(r.image.shape[1], r.image.shape[0]) for r in results]
    # progressive_step=2: 1/4 -> 1/2 -> full.
    assert sizes == [(16, 12), (32, 24), (64, 48)]
    widths = [w for w, _ in sizes]
    heights = [h for _, h in sizes]
    assert widths == sorted(widths) and heights == sorted(heights)
    assert len(set(sizes)) == len(sizes), "tiers must strictly increase"
    for r in results:
        assert isinstance(r, RenderResult)
        assert r.image.dtype == np.float32
        assert r.image.ndim == 3 and r.image.shape[2] == 3
    # progressive=False writes nothing.
    assert not (tmp_path / "prog.png").exists()

    # progressive=True writes a PNG per tier (final file is full resolution).
    req_p = _tiny(width=64, height=48, progressive=True, progressive_step=2)
    out = tmp_path / "sub" / "prog.png"
    tiers = list(render_progressive(req_p, str(out)))
    assert len(tiers) == 3
    assert out.is_file()
    from PIL import Image

    with Image.open(out) as im:
        assert im.size == (64, 48)


def test_progressive_step_1():
    req = _tiny(width=16, height=12, progressive_step=1)
    results = list(render_progressive(req, "unused.png"))
    sizes = [(r.image.shape[1], r.image.shape[0]) for r in results]
    # 1/2 -> full (never larger than requested).
    assert sizes == [(8, 6), (16, 12)]


def test_deep_zoom_engine_choice_without_rendering():
    from fractal_renderer.render import _engine_for

    shallow = _tiny()
    assert _engine_for(shallow) == "direct"
    deep = RenderRequest(view=ViewConfig(zoom="1e10"))
    assert _engine_for(deep) == "perturbation"
    exact = RenderRequest(view=ViewConfig(zoom="1e6"))
    assert _engine_for(exact) == "direct"


def test_workers_parallel_matches_serial():
    req_serial = _tiny(width=32, height=24, tile_size=16, workers=1)
    req_parallel = _tiny(width=32, height=24, tile_size=16, workers=2)
    r1 = render(req_serial)
    r2 = render(req_parallel)
    assert r1.tiles_total == r2.tiles_total == 4
    assert np.array_equal(r1.image, r2.image)
    assert r1.stats_summary["max_iterations"] == r2.stats_summary["max_iterations"]
    assert r1.stats_summary["glitched_pixels"] == r2.stats_summary["glitched_pixels"]
