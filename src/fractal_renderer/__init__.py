"""fractal-renderer — a professional-grade, deeply customizable fractal renderer."""

from __future__ import annotations

__version__ = "0.1.0"

from .config import (
    ColorConfig,
    ColorMode,
    Formula,
    InteriorMode,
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
    "OutputFormat",
    # render / output
    "RenderResult",
    "render",
    "render_progressive",
    "write",
    # palettes
    "get_palette",
    "parse_palette",
    "sample",
    # kernels / perturbation
    "get_kernel",
    "reference_orbit",
    "perturbation_grid",
]
