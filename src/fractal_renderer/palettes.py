"""Color palettes: immutable gradient value objects and sampling (plan §2.2).

A :class:`Palette` is an immutable gradient definition: a sorted table of RGBA-
style stops stored as an ``(N, 4)`` float64 array of ``[r, g, b, position]``
rows with all entries in ``[0, 1]``.  :func:`sample` maps a parameter ``t``
(normally a smooth iteration count wrapped to ``[0, 1)``) to a **linear** RGB
triple.  Palettes may interpolate in sRGB space (classic look, the default) or
directly in linear space; sRGB-interpolated results are converted to linear
before returning so every consumer downstream works in linear light.

The IEC 61966-2-1 sRGB transfer functions :func:`srgb_to_linear` and
:func:`linear_to_srgb` are defined here and re-exported by
:mod:`fractal_renderer.coloring` for the rest of the package.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

__all__ = [
    "PaletteError",
    "Palette",
    "get_palette",
    "parse_palette",
    "sample",
    "BUILTIN_PALETTES",
    "srgb_to_linear",
    "linear_to_srgb",
]


class PaletteError(ValueError):
    """Raised for unknown palette names or malformed palette specs/stops."""


def srgb_to_linear(c: float) -> float:
    """IEC 61966-2-1 sRGB electro-optical transfer (sRGB -> linear light)."""
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def linear_to_srgb(c: float) -> float:
    """IEC 61966-2-1 opto-electronic transfer (linear light -> sRGB)."""
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1.0 / 2.4) - 0.055


@dataclass(frozen=True, eq=False)
class Palette:
    """Immutable gradient value object.

    ``stops`` is an ``(N, 4)`` float64 array of ``[r, g, b, position]`` rows,
    sorted by ``position``; rows and the array itself are read-only.  When
    ``cyclic`` is true the gradient wraps: the segment from the last stop back
    to the first spans ``[last_position, 1.0)``.  ``space`` selects the
    interpolation space: ``"srgb"`` interpolates sRGB-encoded values and
    converts the result to linear; ``"linear"`` interpolates linear light
    directly.  :func:`sample` always returns linear RGB.
    """

    name: str
    stops: np.ndarray  # (N, 4) float64: [r, g, b, position], sorted by position
    cyclic: bool
    space: Literal["srgb", "linear"] = "srgb"

    def __post_init__(self) -> None:
        stops = np.array(self.stops, dtype=np.float64, copy=True)
        if stops.ndim != 2 or stops.shape[1] != 4 or stops.shape[0] == 0:
            raise PaletteError(
                f"palette {self.name!r}: stops must be a non-empty (N, 4) array"
            )
        if not np.all(np.isfinite(stops)):
            raise PaletteError(f"palette {self.name!r}: stops must be finite")
        if np.any(stops[:, :3] < 0.0) or np.any(stops[:, :3] > 1.0):
            raise PaletteError(f"palette {self.name!r}: rgb channels must be in [0, 1]")
        if np.any(stops[:, 3] < 0.0) or np.any(stops[:, 3] > 1.0):
            raise PaletteError(f"palette {self.name!r}: positions must be in [0, 1]")
        if self.space not in ("srgb", "linear"):
            raise PaletteError(
                f"palette {self.name!r}: space must be 'srgb' or 'linear', "
                f"got {self.space!r}"
            )
        order = np.argsort(stops[:, 3], kind="stable")
        stops = np.ascontiguousarray(stops[order])
        stops.flags.writeable = False
        object.__setattr__(self, "stops", stops)

    def _key(self) -> tuple:
        return (self.name, self.cyclic, self.space, self.stops.tobytes())

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Palette) and self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())


def sample(p: Palette, t: float) -> tuple[float, float, float]:
    """Sample ``p`` at parameter ``t``; return linear RGB in ``[0, 1]``.

    Pure and deterministic.  For cyclic palettes ``t`` wraps modulo 1
    (negative values included); non-cyclic palettes clamp ``t`` to the stop
    range.  Interpolation happens in the palette's space (see :class:`Palette`).
    """
    stops = p.stops
    n = stops.shape[0]
    if n == 1:
        return _finish(p, float(stops[0, 0]), float(stops[0, 1]), float(stops[0, 2]))

    if p.cyclic:
        tt = t - math.floor(t)  # wrap into [0, 1), also for negative t
        last = float(stops[-1, 3])
        if tt >= last:  # wrap segment: last stop -> first stop over [last, 1)
            span = 1.0 - last
            f = (tt - last) / span if span > 0.0 else 0.0
            return _lerp(p, stops[-1], stops[0], f)
    else:
        tt = min(max(t, 0.0), 1.0)

    i = int(np.searchsorted(stops[:, 3], tt, side="right")) - 1
    if i < 0:
        i = 0
    elif i > n - 2:
        i = n - 2
    p0 = float(stops[i, 3])
    width = float(stops[i + 1, 3]) - p0
    f = 0.0 if width <= 0.0 else min(max((tt - p0) / width, 0.0), 1.0)
    return _lerp(p, stops[i], stops[i + 1], f)


def _lerp(p: Palette, a: np.ndarray, b: np.ndarray, f: float) -> tuple[float, float, float]:
    """Interpolate two stop rows in the palette's space; return linear RGB."""
    if p.space == "srgb":
        # Interpolate the sRGB-encoded channels, then convert to linear.
        return (
            srgb_to_linear(float(a[0]) + f * (float(b[0]) - float(a[0]))),
            srgb_to_linear(float(a[1]) + f * (float(b[1]) - float(a[1]))),
            srgb_to_linear(float(a[2]) + f * (float(b[2]) - float(a[2]))),
        )
    return (
        float(a[0]) + f * (float(b[0]) - float(a[0])),
        float(a[1]) + f * (float(b[1]) - float(a[1])),
        float(a[2]) + f * (float(b[2]) - float(a[2])),
    )


def _finish(p: Palette, r: float, g: float, b: float) -> tuple[float, float, float]:
    if p.space == "srgb":
        return (srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b))
    return (r, g, b)


# ---------------------------------------------------------------------------
# Spec parsing
# ---------------------------------------------------------------------------

_INLINE_PREFIX = "inline:"


def parse_palette(spec: str) -> Palette:
    """Parse an inline palette spec into a :class:`Palette`.

    Two forms are accepted:

    ``"inline:r,g,b[@pos];r,g,b[@pos];..."``
        Comma-separated 0-255 RGB channels per stop, semicolon-separated
        stops, optional ``@position`` per stop (all or none).  Cyclic.
    ``"#rrggbb[@pos]:#rrggbb[@pos]:..."``
        Hex chain separated by colons, optional ``@position`` (all or none).
        Non-cyclic.

    Without explicit positions, stops are spaced evenly over ``[0, 1]``.
    Positions are sorted; out-of-range values, mixed explicit/implicit
    positions, and malformed tokens raise :class:`PaletteError`.
    """
    if not isinstance(spec, str) or not spec.strip():
        raise PaletteError("empty palette spec")
    s = spec.strip()
    if s.startswith(_INLINE_PREFIX):
        return _parse_inline(s)
    if "#" in s:
        return _parse_hex(s)
    raise PaletteError(f"unrecognized palette spec: {spec!r}")


def _parse_number(token: str, what: str) -> float:
    try:
        return float(token)
    except ValueError as exc:
        raise PaletteError(f"invalid {what}: {token!r}") from exc


def _parse_inline(spec: str) -> Palette:
    body = spec[len(_INLINE_PREFIX):]
    tokens = [tok.strip() for tok in body.split(";")]
    if not tokens or any(not tok for tok in tokens):
        raise PaletteError(f"inline palette spec has empty stops: {spec!r}")
    rows: list[list[float]] = []
    positions: list[float | None] = []
    for tok in tokens:
        color_part, _, pos_part = tok.partition("@")
        pos = None
        if pos_part or "@" in tok:
            pos = _parse_number(pos_part.strip(), "stop position")
            if not (0.0 <= pos <= 1.0):
                raise PaletteError(f"stop position out of [0, 1]: {pos!r} in {spec!r}")
        channels = [_parse_number(c.strip(), "rgb channel") for c in color_part.split(",")]
        if len(channels) != 3:
            raise PaletteError(f"stop must have exactly 3 channels: {tok!r}")
        if any(not (0.0 <= c <= 255.0) for c in channels):
            raise PaletteError(f"rgb channels must be in [0, 255]: {tok!r}")
        rows.append([c / 255.0 for c in channels])
        positions.append(pos)
    stops = _build_stops(rows, positions, spec)
    return Palette(name=spec, stops=stops, cyclic=True, space="srgb")


def _parse_hex(spec: str) -> Palette:
    tokens = [tok.strip() for tok in spec.split(":")]
    if not tokens or any(not tok for tok in tokens):
        raise PaletteError(f"hex palette spec has empty stops: {spec!r}")
    rows: list[list[float]] = []
    positions: list[float | None] = []
    for tok in tokens:
        hex_part, _, pos_part = tok.partition("@")
        hex_part = hex_part.strip()
        if not hex_part.startswith("#") or len(hex_part) != 7:
            raise PaletteError(f"expected '#rrggbb', got {hex_part!r}")
        try:
            value = int(hex_part[1:], 16)
        except ValueError as exc:
            raise PaletteError(f"invalid hex color: {hex_part!r}") from exc
        rows.append([
            ((value >> 16) & 0xFF) / 255.0,
            ((value >> 8) & 0xFF) / 255.0,
            (value & 0xFF) / 255.0,
        ])
        pos = None
        if pos_part or "@" in tok:
            pos = _parse_number(pos_part.strip(), "stop position")
            if not (0.0 <= pos <= 1.0):
                raise PaletteError(f"stop position out of [0, 1]: {pos!r} in {spec!r}")
        positions.append(pos)
    stops = _build_stops(rows, positions, spec)
    return Palette(name=spec, stops=stops, cyclic=False, space="srgb")


def _build_stops(
    rows: list[list[float]], positions: list[float | None], spec: str
) -> np.ndarray:
    n = len(rows)
    given = [p for p in positions if p is not None]
    if given and len(given) != n:
        raise PaletteError(
            f"palette spec must give positions for all stops or none: {spec!r}"
        )
    if given:
        pos_list = given
    elif n == 1:
        pos_list = [0.0]
    else:
        pos_list = [i / (n - 1) for i in range(n)]
    stops = np.array([row + [pos] for row, pos in zip(rows, pos_list)], dtype=np.float64)
    order = np.argsort(stops[:, 3], kind="stable")
    return stops[order]


# ---------------------------------------------------------------------------
# Built-in palettes
# ---------------------------------------------------------------------------

def _rgb255_stops(
    stops255: list[tuple[int, int, int, float]]
) -> np.ndarray:
    return np.array(
        [[r / 255.0, g / 255.0, b / 255.0, pos] for r, g, b, pos in stops255],
        dtype=np.float64,
    )


_ULTRA = _rgb255_stops([
    (40, 10, 90, 0.00),
    (120, 20, 140, 0.10),
    (220, 40, 110, 0.20),
    (255, 120, 40, 0.32),
    (255, 220, 90, 0.44),
    (180, 240, 120, 0.55),
    (60, 210, 180, 0.66),
    (40, 140, 230, 0.78),
    (70, 60, 200, 0.90),
    (40, 10, 90, 1.00),
])

_SKY = _rgb255_stops([
    (8, 20, 60, 0.00),
    (30, 80, 160, 0.30),
    (110, 180, 230, 0.55),
    (210, 235, 250, 0.75),
    (255, 255, 255, 0.85),
    (8, 20, 60, 1.00),
])

_FIRE = _rgb255_stops([
    (0, 0, 0, 0.00),
    (120, 10, 0, 0.20),
    (230, 50, 0, 0.40),
    (255, 150, 0, 0.60),
    (255, 240, 150, 0.80),
    (255, 255, 255, 0.90),
    (0, 0, 0, 1.00),
])

_ICE = _rgb255_stops([
    (2, 8, 25, 0.00),
    (15, 60, 120, 0.25),
    (60, 140, 200, 0.50),
    (150, 215, 240, 0.70),
    (235, 250, 255, 0.85),
    (2, 8, 25, 1.00),
])

_MONOCHROME = _rgb255_stops([
    (0, 0, 0, 0.0),
    (255, 255, 255, 1.0),
])

_CORAL = _rgb255_stops([
    (25, 35, 55, 0.00),
    (235, 100, 80, 0.30),
    (255, 185, 150, 0.50),
    (90, 175, 170, 0.72),
    (25, 35, 55, 1.00),
])

_KALI = _rgb255_stops([
    (0, 0, 0, 0.00),
    (40, 25, 90, 0.22),
    (190, 130, 40, 0.45),
    (255, 215, 120, 0.60),
    (160, 70, 25, 0.78),
    (0, 0, 0, 1.00),
])

_VIRIDIS_LIKE = _rgb255_stops([
    (68, 1, 84, 0.00),
    (59, 82, 139, 0.25),
    (33, 145, 140, 0.50),
    (94, 201, 98, 0.75),
    (253, 231, 37, 1.00),
])

# Curated cyclic palettes tuned for fractal shading: smooth luminance
# ramps with restrained saturation and a periodic wrap (no hard seam).
_AURORA = _rgb255_stops([
    (8, 12, 40, 0.00),
    (16, 60, 110, 0.15),
    (30, 160, 150, 0.32),
    (120, 220, 160, 0.48),
    (190, 240, 200, 0.58),
    (80, 150, 210, 0.72),
    (40, 60, 140, 0.86),
    (8, 12, 40, 1.00),
])

_INFERNO = _rgb255_stops([
    (0, 0, 4, 0.00),
    (30, 10, 70, 0.14),
    (100, 20, 100, 0.30),
    (190, 50, 70, 0.46),
    (245, 120, 20, 0.62),
    (255, 200, 60, 0.78),
    (255, 245, 200, 0.90),
    (0, 0, 4, 1.00),
])

_OCEAN = _rgb255_stops([
    (2, 10, 30, 0.00),
    (8, 40, 90, 0.18),
    (20, 100, 160, 0.36),
    (80, 170, 210, 0.54),
    (170, 225, 240, 0.68),
    (230, 248, 255, 0.78),
    (120, 190, 230, 0.88),
    (2, 10, 30, 1.00),
])

_SUNSET = _rgb255_stops([
    (20, 10, 50, 0.00),
    (70, 25, 100, 0.16),
    (150, 45, 110, 0.32),
    (230, 90, 90, 0.48),
    (255, 160, 70, 0.64),
    (255, 220, 140, 0.78),
    (200, 120, 140, 0.90),
    (20, 10, 50, 1.00),
])

_TWILIGHT = _rgb255_stops([
    (10, 10, 35, 0.00),
    (40, 30, 100, 0.18),
    (90, 60, 160, 0.36),
    (150, 100, 200, 0.52),
    (220, 170, 230, 0.66),
    (150, 200, 230, 0.80),
    (40, 70, 140, 0.92),
    (10, 10, 35, 1.00),
])

_EMBER = _rgb255_stops([
    (4, 4, 10, 0.00),
    (40, 12, 20, 0.18),
    (120, 30, 20, 0.36),
    (210, 80, 20, 0.54),
    (255, 150, 40, 0.70),
    (255, 220, 130, 0.84),
    (120, 40, 20, 0.94),
    (4, 4, 10, 1.00),
])

_NEON = _rgb255_stops([
    (10, 0, 30, 0.00),
    (80, 0, 140, 0.16),
    (220, 0, 180, 0.32),
    (0, 200, 255, 0.48),
    (0, 255, 160, 0.62),
    (200, 255, 60, 0.76),
    (255, 100, 200, 0.90),
    (10, 0, 30, 1.00),
])

_PASTEL = _rgb255_stops([
    (240, 225, 235, 0.00),
    (200, 215, 245, 0.16),
    (170, 230, 225, 0.32),
    (215, 240, 200, 0.48),
    (250, 235, 190, 0.64),
    (245, 200, 200, 0.80),
    (210, 190, 230, 0.92),
    (240, 225, 235, 1.00),
])

BUILTIN_PALETTES: dict[str, Palette] = {
    "ultra": Palette("ultra", _ULTRA, cyclic=True, space="srgb"),
    "sky": Palette("sky", _SKY, cyclic=True, space="srgb"),
    "fire": Palette("fire", _FIRE, cyclic=True, space="srgb"),
    "ice": Palette("ice", _ICE, cyclic=True, space="srgb"),
    "monochrome": Palette("monochrome", _MONOCHROME, cyclic=False, space="srgb"),
    "coral": Palette("coral", _CORAL, cyclic=True, space="srgb"),
    "kali": Palette("kali", _KALI, cyclic=True, space="srgb"),
    "viridis_like": Palette("viridis_like", _VIRIDIS_LIKE, cyclic=False, space="srgb"),
    "aurora": Palette("aurora", _AURORA, cyclic=True, space="srgb"),
    "inferno": Palette("inferno", _INFERNO, cyclic=True, space="srgb"),
    "ocean": Palette("ocean", _OCEAN, cyclic=True, space="srgb"),
    "sunset": Palette("sunset", _SUNSET, cyclic=True, space="srgb"),
    "twilight": Palette("twilight", _TWILIGHT, cyclic=True, space="srgb"),
    "ember": Palette("ember", _EMBER, cyclic=True, space="srgb"),
    "neon": Palette("neon", _NEON, cyclic=True, space="srgb"),
    "pastel": Palette("pastel", _PASTEL, cyclic=True, space="srgb"),
}


def get_palette(name: str) -> Palette:
    """Return a built-in palette by name, or parse ``name`` as an inline spec.

    Unknown names raise :class:`PaletteError`.
    """
    palette = BUILTIN_PALETTES.get(name)
    if palette is not None:
        return palette
    stripped = name.strip() if isinstance(name, str) else ""
    if stripped.startswith(_INLINE_PREFIX) or ("#" in stripped and stripped):
        return parse_palette(stripped)
    raise PaletteError(
        f"unknown palette {name!r}; known palettes: {', '.join(sorted(BUILTIN_PALETTES))}, "
        "or an 'inline:...' / '#rrggbb:...' spec"
    )
