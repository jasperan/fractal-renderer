"""Typer CLI for fractal-renderer.

Config precedence: defaults < TOML file < CLI flags. TOML sections mirror the
config dataclass names (``[kernel] [view] [color] [render] [output]``); field
names are identical and enums are strings. High-precision literals (center,
zoom, Julia c) are kept verbatim as strings when supplied as strings.
"""

from __future__ import annotations

import dataclasses
import os
import tomllib
from typing import Any, NoReturn

import typer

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
from .precision import to_mpf

__all__ = ["app", "main", "build_request"]

_TRAP_SHAPES = ("point", "circle", "cross", "diagonal")


class ConfigError(ValueError):
    """Usage/config error (exit code 1)."""


# ---------------------------------------------------------------------------
# Config loading & validation
# ---------------------------------------------------------------------------

_SECTIONS: dict[str, type] = {
    "kernel": KernelConfig,
    "view": ViewConfig,
    "color": ColorConfig,
    "render": RenderConfig,
    "output": OutputConfig,
}

_INT_FIELDS = {
    ("kernel", "power"),
    ("kernel", "newton_root"),
    ("view", "iterations"),
    ("view", "max_reference_iterations"),
    ("render", "width"),
    ("render", "height"),
    ("render", "aa_samples"),
    ("render", "aa_jitter_seed"),
    ("render", "tile_size"),
    ("render", "workers"),
    ("render", "progressive_step"),
    ("render", "seed"),
}
_FLOAT_FIELDS = {
    ("color", "palette_shift"),
    ("color", "palette_density"),
    ("color", "stripe_frequency"),
    ("color", "stripe_width"),
    ("color", "trap_size"),
}
_BOOL_FIELDS = {("render", "progressive")}
_HP_FIELDS = {
    ("kernel", "c_re"),
    ("kernel", "c_im"),
    ("view", "center_re"),
    ("view", "center_im"),
    ("view", "zoom"),
}
_RGB_FIELDS = {
    ("color", "interior_color"),
    ("color", "background_color"),
}


def _err(msg: str, code: int) -> NoReturn:
    typer.echo(msg, err=True)
    raise typer.Exit(code)


def _coerce(section: str, field: str, value: Any) -> Any:
    key = f"{section}.{field}" if section else field
    if (section, field) in _INT_FIELDS:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{key}: expected an integer, got {value!r}")
        return value
    if (section, field) in _FLOAT_FIELDS:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{key}: expected a number, got {value!r}")
        return float(value)
    if (section, field) in _BOOL_FIELDS:
        if not isinstance(value, bool):
            raise ConfigError(f"{key}: expected true/false, got {value!r}")
        return value
    if (section, field) in _HP_FIELDS:
        if isinstance(value, bool) or not isinstance(value, (str, int, float)):
            raise ConfigError(f"{key}: expected a number or numeric string, got {value!r}")
        try:
            to_mpf(value)
        except Exception as e:
            raise ConfigError(f"{key}: invalid number {value!r} ({e})") from None
        return value
    if (section, field) in _RGB_FIELDS:
        if (
            not isinstance(value, (list, tuple))
            or len(value) != 3
            or any(isinstance(c, bool) or not isinstance(c, int) for c in value)
            or any(not 0 <= c <= 255 for c in value)
        ):
            raise ConfigError(f"{key}: expected [r, g, b] with ints in 0..255, got {value!r}")
        return tuple(int(c) for c in value)
    if (section, field) == ("kernel", "formula"):
        try:
            return Formula(value)
        except ValueError:
            opts = ", ".join(f.value for f in Formula)
            raise ConfigError(f"formula: unknown formula {value!r} (expected one of {opts})") from None
    if (section, field) == ("color", "mode"):
        try:
            return ColorMode(value)
        except ValueError:
            opts = ", ".join(m.value for m in ColorMode)
            raise ConfigError(f"mode: unknown coloring mode {value!r} (expected one of {opts})") from None
    if (section, field) == ("color", "interior_mode"):
        try:
            return InteriorMode(value)
        except ValueError:
            opts = ", ".join(m.value for m in InteriorMode)
            raise ConfigError(
                f"interior_mode: unknown interior mode {value!r} (expected one of {opts})"
            ) from None
    if (section, field) == ("color", "trap_shape"):
        if value not in _TRAP_SHAPES:
            raise ConfigError(
                f"trap_shape: unknown trap shape {value!r} (expected one of {', '.join(_TRAP_SHAPES)})"
            )
        return value
    if (section, field) == ("color", "palette"):
        if not isinstance(value, str):
            raise ConfigError(f"palette: expected a palette name or spec string, got {value!r}")
        from .palettes import PaletteError, get_palette

        try:
            get_palette(value)
        except PaletteError as e:
            raise ConfigError(f"palette: {e}") from None
        return value
    if (section, field) == ("output", "format"):
        try:
            return OutputFormat(value)
        except ValueError:
            opts = ", ".join(f.value for f in OutputFormat)
            raise ConfigError(f"format: unknown output format {value!r} (expected one of {opts})") from None
    if (section, field) == ("output", "path"):
        if not isinstance(value, str) or not value:
            raise ConfigError(f"path: expected a non-empty path string, got {value!r}")
        return value
    if (section, field) == ("output", "metadata"):
        if not isinstance(value, dict):
            raise ConfigError(f"metadata: expected a table of strings, got {value!r}")
        return {str(k): str(v) for k, v in value.items()}
    raise ConfigError(f"{key}: unknown key")


def _section_config(section: str, data: Any) -> Any:
    cls = _SECTIONS[section]
    if not isinstance(data, dict):
        raise ConfigError(f"[{section}]: expected a TOML table")
    field_names = {f.name for f in dataclasses.fields(cls)}
    kwargs = {}
    for k, v in data.items():
        if k not in field_names:
            raise ConfigError(f"{section}.{k}: unknown key")
        kwargs[k] = _coerce(section, k, v)
    return cls(**kwargs)


def _validate_request(req: RenderRequest) -> None:
    if req.render.width < 1:
        raise ConfigError(f"width: must be >= 1, got {req.render.width}")
    if req.render.height < 1:
        raise ConfigError(f"height: must be >= 1, got {req.render.height}")
    if req.render.aa_samples < 1:
        raise ConfigError(f"aa_samples: must be >= 1, got {req.render.aa_samples}")
    if req.render.tile_size < 1:
        raise ConfigError(f"tile_size: must be >= 1, got {req.render.tile_size}")
    if req.render.progressive_step < 1:
        raise ConfigError(f"progressive_step: must be >= 1, got {req.render.progressive_step}")
    if req.render.workers < 0:
        raise ConfigError(f"workers: must be >= 0, got {req.render.workers}")
    if req.view.iterations < 1:
        raise ConfigError(f"iterations: must be >= 1, got {req.view.iterations}")
    if req.view.max_reference_iterations < 0:
        raise ConfigError(
            f"max_reference_iterations: must be >= 0, got {req.view.max_reference_iterations}"
        )
    zoom = to_mpf(req.view.zoom)
    if zoom <= 0:
        raise ConfigError(f"zoom: must be positive, got {req.view.zoom!r}")


def _load_toml(path: str) -> RenderRequest:
    if not os.path.isfile(path):
        raise ConfigError(f"params_toml: file not found: {path}")
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"params_toml: invalid TOML in {path}: {e}") from None
    except OSError as e:
        raise ConfigError(f"params_toml: cannot read {path}: {e}") from None
    kwargs = {}
    for section, value in data.items():
        if section not in _SECTIONS:
            raise ConfigError(f"{section}: unknown config section")
        kwargs[section] = _section_config(section, value)
    return RenderRequest(**kwargs)


def _apply_overrides(req: RenderRequest, overrides: dict[tuple[str, str], Any]) -> RenderRequest:
    sections = {
        "kernel": req.kernel,
        "view": req.view,
        "color": req.color,
        "render": req.render,
        "output": req.output,
    }
    for (section, field), raw in overrides.items():
        if raw is None:
            continue
        value = _coerce(section, field, raw)
        sections[section] = dataclasses.replace(sections[section], **{field: value})
    return RenderRequest(**sections)


def build_request(params_toml: str | None, overrides: dict[tuple[str, str], Any]) -> RenderRequest:
    """Build a validated RenderRequest: defaults < TOML < overrides."""
    req = _load_toml(params_toml) if params_toml else RenderRequest()
    req = _apply_overrides(req, overrides)
    _validate_request(req)
    return req


# ---------------------------------------------------------------------------
# Version helpers
# ---------------------------------------------------------------------------


def _package_version() -> str:
    try:
        from importlib.metadata import PackageNotFoundError, version

        try:
            return version("fractal-renderer")
        except PackageNotFoundError:
            pass
    except Exception:  # pragma: no cover
        pass
    from . import __version__

    return __version__


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"fractal-renderer {_package_version()}")
        raise typer.Exit(0)


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Professional-grade fractal renderer with perturbation-based deep zoom.",
)
palettes_app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Inspect built-in and inline palettes.",
)
app.add_typer(palettes_app, name="palettes")


@app.callback()
def _root(
    version: bool = typer.Option(
        None,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="Show version and exit.",
    ),
) -> None:
    pass


@app.command()
def render(
    params_toml: str | None = typer.Argument(
        None, metavar="PARAMS_TOML", help="Optional TOML parameter file."
    ),
    formula: str | None = typer.Option(None, "--formula", help="mandelbrot|julia|burning_ship|newton"),
    center: str | None = typer.Option(None, "--center", help="Center as RE,IM (decimals preserved as strings)."),
    zoom: str | None = typer.Option(None, "--zoom", help="Magnification factor (accepts 1e300)."),
    iterations: int | None = typer.Option(None, "--iterations", help="Maximum iterations."),
    reference_iters: int | None = typer.Option(
        None, "--reference-iters", help="Max reference orbit iterations (0 = same as iterations)."
    ),
    width: int | None = typer.Option(None, "--width", help="Image width in pixels."),
    height: int | None = typer.Option(None, "--height", help="Image height in pixels."),
    aa: int | None = typer.Option(None, "--aa", help="NxN rotated-grid supersampling (1 = off)."),
    coloring: str | None = typer.Option(None, "--coloring", help="Coloring mode."),
    palette: str | None = typer.Option(None, "--palette", help="Built-in palette name or inline spec."),
    palette_shift: float | None = typer.Option(None, "--palette-shift", help="Palette offset in turns."),
    palette_density: float | None = typer.Option(
        None, "--palette-density", help="Palette cycles per escape-radius unit."
    ),
    stripe_frequency: float | None = typer.Option(
        None, "--stripe-frequency", help="Stripe-average frequency."
    ),
    trap_shape: str | None = typer.Option(
        None, "--trap-shape", help="point|circle|cross|diagonal"
    ),
    interior: str | None = typer.Option(None, "--interior", help="solid|average_z"),
    output: str | None = typer.Option(None, "--output", help="Output file path."),
    format: str | None = typer.Option(None, "--format", help="png16|exr"),
    workers: int | None = typer.Option(None, "--workers", help="Worker processes (0 = all CPUs)."),
    tile: int | None = typer.Option(None, "--tile", help="Tile edge in pixels."),
    progressive: bool | None = typer.Option(
        None, "--progressive/--no-progressive", help="Write coarse-to-fine previews."
    ),
    seed: int | None = typer.Option(None, "--seed", help="Global seed."),
) -> None:
    """Render a fractal image from optional TOML config plus CLI overrides."""
    overrides: dict[tuple[str, str], Any] = {
        ("kernel", "formula"): formula,
        ("view", "zoom"): zoom,
        ("view", "iterations"): iterations,
        ("view", "max_reference_iterations"): reference_iters,
        ("render", "width"): width,
        ("render", "height"): height,
        ("render", "aa_samples"): aa,
        ("color", "mode"): coloring,
        ("color", "palette"): palette,
        ("color", "palette_shift"): palette_shift,
        ("color", "palette_density"): palette_density,
        ("color", "stripe_frequency"): stripe_frequency,
        ("color", "trap_shape"): trap_shape,
        ("color", "interior_mode"): interior,
        ("output", "path"): output,
        ("output", "format"): format,
        ("render", "workers"): workers,
        ("render", "tile_size"): tile,
        ("render", "progressive"): progressive,
        ("render", "seed"): seed,
    }
    if center is not None:
        parts = center.split(",")
        if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
            _err(f"center: expected 'RE,IM', got {center!r}", 1)
        overrides[("view", "center_re")] = parts[0].strip()
        overrides[("view", "center_im")] = parts[1].strip()

    try:
        req = build_request(params_toml, overrides)
    except ConfigError as e:
        _err(str(e), 1)

    from .output import write
    from .render import render as render_fn, render_progressive

    try:
        if req.render.progressive:
            result = None
            for result in render_progressive(req, req.output.path):
                pass
            assert result is not None
        else:
            result = render_fn(req)
        out_path = write(req, result)
    except typer.Exit:
        raise
    except Exception as e:  # render or output failure
        _err(f"render failed: {e}", 2)

    s = result.stats_summary
    typer.echo(
        f"rendered {req.render.width}x{req.render.height} in {s['seconds']:.2f}s "
        f"({s['engine']} engine)"
    )
    typer.echo(
        f"output: {out_path} | max iterations: {s['max_iterations']} | "
        f"glitched pixels: {s['glitched_pixels']}"
    )


@palettes_app.command("list")
def palettes_list() -> None:
    """List built-in palettes."""
    from .palettes import BUILTIN_PALETTES

    for name in sorted(BUILTIN_PALETTES):
        typer.echo(name)


@palettes_app.command("show")
def palettes_show(
    name: str = typer.Argument(..., metavar="NAME", help="Built-in palette name or inline spec."),
    output: str | None = typer.Option(
        None, "--output", "-o", help="Write a 256x32 gradient strip PNG to this path."
    ),
) -> None:
    """Show a palette or write a 256x32 gradient strip."""
    from .coloring import linear_to_srgb
    from .palettes import PaletteError, get_palette, sample

    try:
        p = get_palette(name)
    except PaletteError as e:
        _err(f"palette: {e}", 1)

    if output:
        import numpy as np

        from .output import write_png16

        n = 256
        ts = (np.arange(n, dtype=np.float64) + 0.5) / n
        row = np.array([sample(p, float(t)) for t in ts], dtype=np.float32)
        image = np.broadcast_to(row[None, :, :], (32, n, 3)).copy()
        write_png16(image, output, {"Palette": p.name})
        typer.echo(f"wrote {output} (256x32 gradient strip for palette '{p.name}')")
        return

    typer.echo(f"palette: {p.name} (cyclic={p.cyclic}, stops={len(p.stops)}, space={p.space})")
    swatches = []
    for i in range(16):
        t = (i + 0.5) / 16
        r, g, b = (
            int(round(min(1.0, max(0.0, float(linear_to_srgb(float(c))))) * 255))
            for c in sample(p, t)
        )
        swatches.append(f"#{r:02x}{g:02x}{b:02x}")
    typer.echo(" ".join(swatches))


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(f"fractal-renderer {_package_version()}")


def main() -> None:
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
