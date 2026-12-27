"""Looks: complete color settings that work on any view without tuning.

A look is a set of :class:`~fractal_renderer.config.ColorConfig` overrides.
They light the surface and adapt to the view, by equalizing the iteration scale
or by coloring distance, so none needs a palette density picked by hand.
"""

from __future__ import annotations

from dataclasses import fields, replace

from .config import ColorConfig, ColorMode, InteriorMode, IterationScale
from .palettes import get_palette, mix

__all__ = ["DEFAULT_LOOK", "LOOKS", "apply_look", "blend_colors"]

# What a render gets when nobody says anything about color.
DEFAULT_LOOK = "garnet"

_LIT = dict(
    mode=ColorMode.SMOOTH_ITERATION,
    iteration_scale=IterationScale.EQUALIZE,
    interior_mode=InteriorMode.SOLID,
    palette_filter=1.0,
    palette_density=1.0,
    relief=1.0,
    light_azimuth=125.0,
    light_elevation=48.0,
    ambient=0.3,
    edge_strength=0.85,
    edge_width=1.2,
)

LOOKS: dict[str, dict] = {
    "porcelain": dict(
        _LIT, palette="porcelain", edge_color=(16, 24, 52), interior_color=(9, 12, 26),
    ),
    "verdigris": dict(
        _LIT, palette="verdigris", edge_color=(24, 16, 14), interior_color=(10, 9, 9),
    ),
    "garnet": dict(
        _LIT, palette="garnet", edge_color=(28, 8, 20), interior_color=(8, 4, 8),
    ),
    # Colored by distance to the set rather than by iteration count.
    "gilded": dict(
        _LIT, mode=ColorMode.DISTANCE_ESTIMATION, palette="gilt", de_octaves=12.0,
        iteration_scale=IterationScale.LINEAR, edge_strength=0.0, relief=0.9,
        relief_width=80.0, ambient=0.2, interior_color=(8, 9, 14),
    ),
    "plaster": dict(
        _LIT, palette="plaster", relief=1.8, relief_width=30.0, light_elevation=40.0,
        ambient=0.12, edge_strength=0.5, edge_color=(58, 48, 44), interior_color=(226, 220, 210),
    ),
}

# Defaults of every setting some look uses, so no look inherits from another.
_UNSET = {
    f.name: f.default
    for f in fields(ColorConfig)
    if any(f.name in settings for settings in LOOKS.values())
}


def apply_look(color: ColorConfig, name: str) -> ColorConfig:
    """Return ``color`` with the named look applied (``"none"``: unlit defaults)."""
    if name == "none":
        return ColorConfig()
    if name not in LOOKS:
        raise ValueError(f"unknown look {name!r} (expected one of {', '.join(LOOKS)}, none)")
    return replace(color, **(_UNSET | LOOKS[name]))


def blend_colors(a: ColorConfig, b: ColorConfig, w: float) -> ColorConfig:
    """Color settings between ``a`` (w = 0) and ``b`` (w = 1).

    Numbers, colors and the palette interpolate; everything else (mode,
    iteration scale, ...) is taken from ``a``.
    """
    if w <= 0.0 or a == b:
        return a
    if w >= 1.0:
        return b
    values: dict = {"palette": mix(get_palette(a.palette), get_palette(b.palette), w)}
    for f in fields(ColorConfig):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if isinstance(x, float):
            values[f.name] = x + (y - x) * w
        elif isinstance(x, tuple):
            values[f.name] = tuple(p + (q - p) * w for p, q in zip(x, y))
    return replace(a, **values)
