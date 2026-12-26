"""Tests for fractal_renderer.palettes (plan §4 items 7-9)."""

from __future__ import annotations

import hashlib
import io
import math

import numpy as np
import pytest
from PIL import Image

from fractal_renderer.palettes import (
    BUILTIN_PALETTES,
    Palette,
    PaletteError,
    get_palette,
    linear_to_srgb,
    parse_palette,
    sample,
    srgb_to_linear,
)

BUILTIN_NAMES = [
    "ultra",
    "sky",
    "fire",
    "ice",
    "monochrome",
    "coral",
    "kali",
    "viridis_like",
    "aurora",
    "inferno",
    "ocean",
    "sunset",
    "twilight",
    "ember",
    "neon",
    "pastel",
    "obsidian",
    "abyss",
    "copper",
]


def test_builtin_palettes_deterministic():
    assert set(BUILTIN_NAMES) <= set(BUILTIN_PALETTES)
    for name in BUILTIN_NAMES:
        p = get_palette(name)
        assert isinstance(p, Palette)
        assert p.name == name
        assert p.stops.dtype == np.float64
        assert p.stops.ndim == 2 and p.stops.shape[1] == 4
        assert p.stops.shape[0] >= 2
        # positions sorted, all entries in [0, 1]
        positions = p.stops[:, 3]
        assert np.all(np.diff(positions) >= 0.0)
        assert np.all(p.stops >= 0.0) and np.all(p.stops <= 1.0)
        # sample is pure + deterministic, values in [0, 1]
        for t in (0.0, 0.1, 0.25, 0.5, 0.77, 0.999):
            a = sample(p, t)
            b = sample(p, t)
            assert a == b
            assert len(a) == 3
            for c in a:
                assert isinstance(c, float)
                assert math.isfinite(c)
                assert 0.0 <= c <= 1.0


def test_builtin_palettes_cyclic_wrap():
    ultra = get_palette("ultra")
    assert ultra.cyclic
    # wrap: t and t + k are identical for cyclic palettes
    for t in (0.0, 0.123, 0.5, 0.987):
        assert sample(ultra, t) == pytest.approx(sample(ultra, t + 1.0), abs=1e-12)
        assert sample(ultra, t) == pytest.approx(sample(ultra, t - 3.0), abs=1e-12)
    # near 1 approaches the start of the cycle
    end = sample(ultra, 0.999999)
    start = sample(ultra, 0.0)
    assert end == pytest.approx(start, abs=1e-2)
    # non-cyclic clamps
    mono = get_palette("monochrome")
    assert not mono.cyclic
    assert sample(mono, 0.0) == pytest.approx((0.0, 0.0, 0.0))
    assert sample(mono, 1.0) == pytest.approx((1.0, 1.0, 1.0))
    assert sample(mono, 2.0) == pytest.approx((1.0, 1.0, 1.0))
    assert sample(mono, -1.0) == pytest.approx((0.0, 0.0, 0.0))


def test_palette_strip():
    p = get_palette("ultra")
    w, h = 256, 8
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    for x in range(w):
        r, g, b = sample(p, x / w)
        arr[:, x, :] = (
            round(linear_to_srgb(r) * 255),
            round(linear_to_srgb(g) * 255),
            round(linear_to_srgb(b) * 255),
        )
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG", optimize=False)
    digest = hashlib.sha256(buf.getvalue()).hexdigest()
    # golden sha256 of the deterministic 256x8 strip; regenerate with
    #   uv run python -c "from tests.test_palettes import _strip_digest; print(_strip_digest())"
    assert digest == GOLDEN_ULTRA_STRIP_SHA256


GOLDEN_ULTRA_STRIP_SHA256 = "3f1050e800f048c773ea69af9bcaf5517c87f1541dd32051348ff32ae812e4df"


def _strip_digest() -> str:
    p = get_palette("ultra")
    w, h = 256, 8
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    for x in range(w):
        r, g, b = sample(p, x / w)
        arr[:, x, :] = (
            round(linear_to_srgb(r) * 255),
            round(linear_to_srgb(g) * 255),
            round(linear_to_srgb(b) * 255),
        )
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG", optimize=False)
    return hashlib.sha256(buf.getvalue()).hexdigest()


def test_parse_palette_forms():
    # inline form: cyclic, evenly spaced
    p = parse_palette("inline:255,0,0;0,255,0;0,0,255")
    assert p.cyclic
    assert p.stops.shape == (3, 4)
    assert p.stops[:, 3].tolist() == pytest.approx([0.0, 0.5, 1.0])
    assert p.stops[0, :3].tolist() == pytest.approx([1.0, 0.0, 0.0])
    assert p.stops[1, :3].tolist() == pytest.approx([0.0, 1.0, 0.0])
    assert p.stops[2, :3].tolist() == pytest.approx([0.0, 0.0, 1.0])

    # hex chain: non-cyclic
    h = parse_palette("#ff0000:#00ff00:#0000ff")
    assert not h.cyclic
    assert h.stops.shape == (3, 4)
    assert h.stops[0, :3].tolist() == pytest.approx([1.0, 0.0, 0.0])
    assert h.stops[2, :3].tolist() == pytest.approx([0.0, 0.0, 1.0])
    assert h.stops[:, 3].tolist() == pytest.approx([0.0, 0.5, 1.0])

    # position syntax on both forms; positions sorted even if given out of order
    ps = parse_palette("inline:255,0,0@0.2;0,0,255@0.8;0,255,0@0.5")
    assert ps.stops[:, 3].tolist() == pytest.approx([0.2, 0.5, 0.8])
    assert ps.stops[1, :3].tolist() == pytest.approx([0.0, 1.0, 0.0])
    hs = parse_palette("#ff0000@0.1:#0000ff@0.9")
    assert hs.stops[:, 3].tolist() == pytest.approx([0.1, 0.9])

    # get_palette accepts inline specs
    g = get_palette("inline:255,0,0;0,0,255")
    assert g.stops.shape == (2, 4)
    assert g.cyclic

    # error cases
    with pytest.raises(PaletteError):
        get_palette("no_such_palette")
    with pytest.raises(PaletteError):
        parse_palette("")
    with pytest.raises(PaletteError):
        parse_palette("bogus")
    with pytest.raises(PaletteError):
        parse_palette("inline:255,0")  # too few channels
    with pytest.raises(PaletteError):
        parse_palette("inline:255,0,0;0,0,0@0.5")  # mixed positions
    with pytest.raises(PaletteError):
        parse_palette("inline:300,0,0")  # channel out of range
    with pytest.raises(PaletteError):
        parse_palette("inline:255,0,0@1.5")  # position out of range
    with pytest.raises(PaletteError):
        parse_palette("#ff0000:#zzzzzz")  # bad hex
    with pytest.raises(PaletteError):
        parse_palette("#ff00")  # wrong hex length
    assert issubclass(PaletteError, ValueError)


def test_palette_space_linear_and_srgb_conversion():
    # linear-space palette interpolates linear values directly
    lin = Palette(
        "lin",
        np.array([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]]),
        cyclic=False,
        space="linear",
    )
    assert sample(lin, 0.5) == pytest.approx((0.5, 0.5, 0.5))
    # srgb-space palette interpolates encoded values, then converts
    srgb = Palette(
        "srgb",
        np.array([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]]),
        cyclic=False,
        space="srgb",
    )
    expected = srgb_to_linear(0.5)
    assert sample(srgb, 0.5) == pytest.approx((expected,) * 3)


def test_srgb_linear_roundtrip():
    for c in np.linspace(0.0, 1.0, 1001):
        lin = srgb_to_linear(float(c))
        back = linear_to_srgb(lin)
        assert back == pytest.approx(c, abs=1e-12)
        assert 0.0 <= lin <= 1.0
    # known anchor points
    assert srgb_to_linear(0.0) == 0.0
    assert srgb_to_linear(1.0) == pytest.approx(1.0)
    assert srgb_to_linear(0.5) == pytest.approx(0.21404114048223255, abs=1e-12)
    assert linear_to_srgb(0.5) == pytest.approx(0.7353569830524491, abs=1e-12)


def test_palette_is_immutable():
    p = get_palette("fire")
    assert p.stops.flags.writeable is False
    with pytest.raises((ValueError, TypeError)):
        p.stops[0, 0] = 0.5
    with pytest.raises(Exception):
        p.name = "other"


def test_new_restrained_cyclic_palettes():
    for name in ("obsidian", "abyss", "copper"):
        p = get_palette(name)
        assert p.cyclic and p.space == "srgb"
        # dark endpoints and identical wrap values
        start = np.array(sample(p, 0.0))
        end = np.array(sample(p, 1.0 - 1e-9))
        assert np.max(start) < 0.05
        assert np.allclose(start, end, atol=1e-4)
        # luminance ramps up and back down smoothly without a bright seam
        lum = [sum(linear_to_srgb(c) for c in sample(p, k / 64)) / 3.0 for k in range(64)]
        assert max(lum) > 0.35
        assert max(lum) < 0.95


def test_cyclic_seam_tangent_continuity():
    # A cyclic palette whose seam has a nonzero slope (channels keep moving
    # through the wrap): one-sided derivatives at t=0 and t=1 must agree.
    ring = parse_palette(
        "inline:80,80,80@0.0;200,60,60@0.25;60,200,60@0.5;60,60,200@0.75"
    )
    eps = 1e-4
    s0 = np.array(sample(ring, 0.0))
    right = (np.array(sample(ring, eps)) - s0) / eps
    left = (s0 - np.array(sample(ring, 1.0 - eps))) / eps
    assert np.linalg.norm(right) > 0.1
    assert np.allclose(right, left, atol=1e-2)

    # Built-in palettes: the seam is a dark local minimum, so the slope there
    # is ~0 on both sides; stepping away in either direction yields a tiny,
    # comparable change (no kink: both scales vanish linearly as eps -> 0).
    for name in ("ultra", "aurora", "pastel", "obsidian", "abyss", "copper"):
        p = get_palette(name)
        s0 = np.array(sample(p, 0.0))
        d_right = np.linalg.norm(np.array(sample(p, 0.001)) - s0)
        d_left = np.linalg.norm(s0 - np.array(sample(p, 0.999)))
        assert max(d_right, d_left) < 0.02
        assert min(d_right, d_left) <= max(d_right, d_left) * 5.0 + 1e-5
