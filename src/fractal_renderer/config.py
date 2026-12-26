"""Configuration dataclasses and enums for fractal-renderer.

All dataclasses are frozen; use ``dataclasses.replace`` to derive variants.
This module is the frozen contract — every slice codes against it verbatim.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal


class Formula(str, Enum):
    MANDELBROT = "mandelbrot"
    JULIA = "julia"
    BURNING_SHIP = "burning_ship"
    NEWTON = "newton"


class ColorMode(str, Enum):
    SMOOTH_ITERATION = "smooth_iteration"
    STRIPE_AVERAGE = "stripe_average"
    ORBIT_TRAP = "orbit_trap"
    DISTANCE_ESTIMATION = "distance_estimation"
    INTERIOR = "interior"
    PLAIN_ITERATION = "plain_iteration"


class InteriorMode(str, Enum):
    SOLID = "solid"
    AVERAGE_Z = "average_z"


class OutputFormat(str, Enum):
    PNG16 = "png16"
    EXR = "exr"


@dataclass(frozen=True)
class KernelConfig:
    formula: Formula = Formula.MANDELBROT
    c_re: str | float = 0.355
    c_im: str | float = 0.355
    power: int = 2
    # Newton only: basin root to report as escaped. -1 (default) colors every
    # basin (each root gets its own palette region); >= 0 selects one root.
    newton_root: int = -1
    # Squared escape radius; 0 = automatic (4 default, 256 DE, 1e6 ship).
    bailout: float = 0.0


@dataclass(frozen=True)
class ViewConfig:
    center_re: str | float = "0.0"
    center_im: str | float = "0.0"
    zoom: str | float = 1.0
    iterations: int = 1000
    max_reference_iterations: int = 0  # 0 => same as iterations
    # When true, deep views raise the effective iteration budget automatically
    # (floor of 500 iterations per decade of zoom beyond 1e6).
    auto_iterations: bool = True


@dataclass(frozen=True)
class ColorConfig:
    mode: ColorMode = ColorMode.SMOOTH_ITERATION
    palette: str = "abyss"
    palette_shift: float = 0.0
    palette_density: float = 0.5
    stripe_frequency: float = 5.0
    stripe_width: float = 0.0
    trap_shape: Literal["point", "circle", "cross", "diagonal"] = "circle"
    trap_size: float = 1.0
    interior_mode: InteriorMode = InteriorMode.AVERAGE_Z
    interior_color: tuple[int, int, int] = (0, 0, 0)
    background_color: tuple[int, int, int] = (0, 0, 0)
    exposure: float = 1.0       # linear-light multiplier before sRGB encode
    gamma: float = 1.0          # power curve applied after exposure (1 = off)
    de_octaves: float = 4.0     # DE mode: palette cycles per 4 octaves; 0 = auto
    # Interior (average_z) palette mapping: t = interior_avg * interior_density
    # + interior_shift.  Independent of palette_density so the shaded set can
    # use a different slice of the palette than the exterior.
    interior_density: float = 1.0
    interior_shift: float = 0.2


@dataclass(frozen=True)
class RenderConfig:
    width: int = 1920
    height: int = 1080
    aa_samples: int = 2
    aa_jitter_seed: int = 0
    tile_size: int = 256
    workers: int = 0  # 0 => single process with numba prange; >1 => process pool
    progressive: bool = False
    progressive_step: int = 2
    seed: int = 0


@dataclass(frozen=True)
class OutputConfig:
    path: str = "render.png"
    format: OutputFormat = OutputFormat.PNG16
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class RenderRequest:
    kernel: KernelConfig = field(default_factory=KernelConfig)
    view: ViewConfig = field(default_factory=ViewConfig)
    color: ColorConfig = field(default_factory=ColorConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
