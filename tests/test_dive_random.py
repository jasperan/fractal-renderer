"""Tests for fractal_renderer.dive and fractal_renderer.randomizer."""

from __future__ import annotations

import numpy as np
import pytest

from fractal_renderer.config import Formula, InteriorMode
from fractal_renderer.dive import find_dive_path, structure_metrics
from fractal_renderer.precision import to_mpf
from fractal_renderer.randomizer import (
    PALETTE_CHOICES,
    _fingerprint_distance,
    find_candidates,
    sample_candidate,
    score_image,
)


def test_structure_metrics_flat_vs_detailed():
    flat = np.full((18, 32), 100, dtype=np.int32)
    interior, edge = structure_metrics(flat, 18, 32)
    assert interior == 0.0
    assert edge == 0.0
    # a gradient of escape times has positive edge energy; half interior
    grid = np.tile(np.arange(1, 33, dtype=np.int32), (18, 1))
    grid[:, :16] = -1
    interior, edge = structure_metrics(grid, 18, 32)
    assert interior == pytest.approx(0.5)
    assert edge > 0.0


def test_dive_path_monotonic_zoom_and_viable():
    kfs = find_dive_path(
        "-0.743643887037158170256622233152065988617713273",
        "0.131825904205313220630844921933197942864879337",
        "1e6",
        "1e8",
        factor=10.0,
        probe_width=16,
        probe_height=9,
        probe_iterations=800,
    )
    assert len(kfs) >= 3
    zs = [float(to_mpf(k.zoom)) for k in kfs]
    assert zs[0] == pytest.approx(1e6)
    assert zs[-1] == pytest.approx(1e8)
    assert all(b > a for a, b in zip(zs, zs[1:]))
    # the path stays on the boundary (not swallowed by interior)
    assert all(k.interior_fraction < 0.98 for k in kfs)
    # centers carry full precision digits for deep zooms
    assert len(kfs[-1].center_re.replace("-", "").replace(".", "")) >= 30


def test_dive_path_swapped_bounds_and_validation():
    kfs = find_dive_path(
        "-0.743643887037158170256622233152065988617713273",
        "0.131825904205313220630844921933197942864879337",
        "1e8",
        "1e6",
        factor=10.0,
        probe_width=16,
        probe_height=9,
        probe_iterations=600,
    )
    zs = [float(to_mpf(k.zoom)) for k in kfs]
    assert zs[0] == pytest.approx(1e6) and zs[-1] == pytest.approx(1e8)
    with pytest.raises(ValueError):
        find_dive_path("0", "0", "0", "10")


def test_sample_candidate_is_valid_and_deterministic():
    import random as _r

    a = sample_candidate(_r.Random(123), width=64, height=36)
    b = sample_candidate(_r.Random(123), width=64, height=36)
    assert a == b
    assert a.render.width == 64 and a.render.height == 36
    assert a.color.palette in PALETTE_CHOICES
    # sample a spread of seeds and confirm variety across formulas/palettes
    formulas = set()
    palettes = set()
    for seed in range(120):
        c = sample_candidate(_r.Random(seed))
        formulas.add(c.kernel.formula.value)
        palettes.add(c.color.palette)
        assert c.view.iterations >= 1
        assert float(to_mpf(c.view.zoom)) > 0
    assert len(formulas) >= 3
    assert len(palettes) >= 4


def test_score_image_rewards_structure_and_penalises_flat():
    flat = np.full((36, 64, 3), 0.05, dtype=np.float32)
    s_flat, fp_flat = score_image(flat)
    assert s_flat.total < 0.05
    # a varied, high-contrast pattern scores far higher
    y, x = np.mgrid[0:36, 0:64]
    pat = np.stack(
        [
            0.5 + 0.5 * np.sin(x * 0.35) * np.cos(y * 0.5),
            0.5 + 0.5 * np.cos(x * 0.2 + y * 0.3),
            0.5 + 0.5 * np.sin((x + y) * 0.25),
        ],
        axis=-1,
    ).astype(np.float32)
    s_pat, fp_pat = score_image(pat)
    assert s_pat.total > s_flat.total + 0.3
    assert fp_flat.shape == fp_pat.shape == (64,)
    assert _fingerprint_distance(fp_flat, fp_pat) > 0.2


def test_find_candidates_diverse_and_bounded():
    picks = find_candidates(
        5, seed=3, candidates=30, width=64, height=36, deep_probability=0.0
    )
    assert len(picks) == 5
    totals = [p.score.total for p in picks]
    assert all(t > 0.2 for t in totals)
    # diversity: no two picks share a near-identical fingerprint
    for i in range(len(picks)):
        for j in range(i + 1, len(picks)):
            assert _fingerprint_distance(picks[i].fingerprint, picks[j].fingerprint) >= 0.22
    # all winners are renderable configs
    for p in picks:
        assert p.request.kernel.formula in set(Formula)
        assert p.request.color.interior_mode is InteriorMode.AVERAGE_Z
