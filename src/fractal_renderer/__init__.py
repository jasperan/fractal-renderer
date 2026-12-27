"""fractal-renderer — a professional-grade, deeply customizable fractal renderer."""

from __future__ import annotations

__version__ = "0.2.0"

from .config import (
    ColorConfig,
    ColorMode,
    Formula,
    InteriorMode,
    IterationScale,
    KernelConfig,
    OutputConfig,
    OutputFormat,
    RenderConfig,
    RenderRequest,
    ViewConfig,
)
from .output import write
from .render import RenderResult, render, render_progressive
from .kernels import get_kernel
from .looks import LOOKS, apply_look
from .palettes import get_palette, parse_palette, sample
from .perturbation import perturbation_grid, reference_orbit

__all__ = [
    "__version__",
    # config
    "RenderRequest",
    "KernelConfig",
    "ViewConfig",
    "ColorConfig",
    "RenderConfig",
    "OutputConfig",
    "Formula",
    "ColorMode",
    "InteriorMode",
    "IterationScale",
    "OutputFormat",
    # render / output
    "RenderResult",
    "render",
    "render_progressive",
    "write",
    # looks / palettes
    "LOOKS",
    "apply_look",
    "get_palette",
    "parse_palette",
    "sample",
    # kernels / perturbation
    "get_kernel",
    "reference_orbit",
    "perturbation_grid",
]
