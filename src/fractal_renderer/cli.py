"""Typer CLI for fractal-renderer.

Config precedence: defaults < TOML file < CLI flags. TOML sections mirror the
config dataclass names (``[kernel] [view] [color] [render] [output]``); field
names are identical and enums are strings. High-precision literals (center,
zoom, Julia c) are kept verbatim as strings when supplied as strings.
"""

from __future__ import annotations

import dataclasses
import enum
import math
import os
import tomllib
from typing import Any, NoReturn

import typer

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
from .looks import DEFAULT_LOOK, LOOKS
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
    ("color", "exposure"),
    ("color", "gamma"),
    ("color", "de_octaves"),
    ("color", "interior_density"),
    ("color", "interior_shift"),
    ("color", "palette_filter"),
    ("color", "relief"),
    ("color", "relief_width"),
    ("color", "light_azimuth"),
    ("color", "light_elevation"),
    ("color", "ambient"),
    ("color", "specular"),
    ("color", "shininess"),
    ("color", "edge_strength"),
    ("color", "edge_width"),
    ("kernel", "bailout"),
}
_BOOL_FIELDS = {("render", "progressive"), ("view", "auto_iterations")}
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
    ("color", "edge_color"),
}


def _err(msg: str, code: int) -> NoReturn:
    typer.echo(msg, err=True)
    raise typer.Exit(code)


_DEVICE_HELP = (
    "cpu|gpu|auto (NVIDIA, needs the cuda extra; auto uses the GPU where it is faster)."
)


def _use_device(device: str) -> None:
    from . import gpu

    try:
        gpu.use(device)
    except ValueError as e:
        _err(f"device: {e}", 1)
    except gpu.GpuError as e:
        _err(f"device: {e}", 2)


def _pair(label: str, raw: str) -> tuple[str, str]:
    """Split a RE,IM option, keeping the decimals as strings."""
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 2 or not all(parts):
        _err(f"{label}: expected 'RE,IM', got {raw!r}", 1)
    return parts[0], parts[1]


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
    if (section, field) == ("color", "iteration_scale"):
        try:
            return IterationScale(value)
        except ValueError:
            opts = ", ".join(m.value for m in IterationScale)
            raise ConfigError(
                f"iteration_scale: unknown scale {value!r} (expected one of {opts})"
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


def _with_look(color: ColorConfig, name: Any) -> ColorConfig:
    from .looks import apply_look

    try:
        return apply_look(color, name)
    except ValueError as e:
        raise ConfigError(f"look: {e}") from None


def _section_config(section: str, data: Any) -> Any:
    cls = _SECTIONS[section]
    if not isinstance(data, dict):
        raise ConfigError(f"[{section}]: expected a TOML table")
    field_names = {f.name for f in dataclasses.fields(cls)}
    base = cls()
    if section == "color" and "look" in data:
        # `look` is a starting point for the other keys, not a stored field.
        data = dict(data)
        base = _with_look(base, data.pop("look"))
    kwargs = {}
    for k, v in data.items():
        if k not in field_names:
            raise ConfigError(f"{section}.{k}: unknown key")
        kwargs[k] = _coerce(section, k, v)
    return dataclasses.replace(base, **kwargs)


def _validate_request(req: RenderRequest) -> None:
    if req.color.exposure <= 0:
        raise ConfigError(f"exposure: must be > 0, got {req.color.exposure}")
    if req.color.gamma <= 0:
        raise ConfigError(f"gamma: must be > 0, got {req.color.gamma}")
    if req.color.de_octaves < 0:
        raise ConfigError(f"de_octaves: must be >= 0, got {req.color.de_octaves}")
    if not (req.color.interior_density >= 0):
        raise ConfigError(
            f"interior_density: must be >= 0, got {req.color.interior_density}"
        )
    c = req.color
    for name in ("palette_filter", "relief", "relief_width", "specular", "edge_width"):
        if not getattr(c, name) >= 0:
            raise ConfigError(f"{name}: must be >= 0, got {getattr(c, name)}")
    for name in ("ambient", "edge_strength"):
        if not 0 <= getattr(c, name) <= 1:
            raise ConfigError(f"{name}: must be in [0, 1], got {getattr(c, name)}")
    if not 0 < c.light_elevation <= 90:
        raise ConfigError(f"light_elevation: must be in (0, 90], got {c.light_elevation}")
    if not c.shininess > 0:
        raise ConfigError(f"shininess: must be > 0, got {c.shininess}")
    if req.kernel.bailout < 0:
        raise ConfigError(f"bailout: must be >= 0, got {req.kernel.bailout}")
    if req.render.progressive_step < 1:
        raise ConfigError(
            f"progressive_step: must be >= 1, got {req.render.progressive_step}"
        )
    if req.render.width < 1:
        raise ConfigError(f"width: must be >= 1, got {req.render.width}")
    if req.render.height < 1:
        raise ConfigError(f"height: must be >= 1, got {req.render.height}")
    if req.render.aa_samples < 1:
        raise ConfigError(f"aa_samples: must be >= 1, got {req.render.aa_samples}")
    if req.render.tile_size < 0:
        raise ConfigError(f"tile_size: must be >= 0, got {req.render.tile_size}")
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
    if req.kernel.power < 1:
        raise ConfigError(f"power: must be >= 1, got {req.kernel.power}")
    if req.render.aa_jitter_seed < 0:
        raise ConfigError(
            f"aa_jitter_seed: must be >= 0, got {req.render.aa_jitter_seed}"
        )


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


def _apply_overrides(
    req: RenderRequest, overrides: dict[tuple[str, str], Any], default_color: bool
) -> RenderRequest:
    overrides = dict(overrides)
    look = overrides.pop(("color", "look"), None)
    if look is None and default_color and overrides.get(("color", "mode")) is not None:
        look = "none"  # a bare coloring mode means that mode, not a lit version of it
    if look is not None:
        req = dataclasses.replace(req, color=_with_look(req.color, look))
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
    """Build a validated RenderRequest: defaults < TOML < overrides.

    The default look applies only while nothing describes the colors: a
    ``[color]`` table starts from the plain settings unless it names a look.
    """
    default = RenderRequest()
    req = _load_toml(params_toml) if params_toml else default
    req = _apply_overrides(req, overrides, default_color=req.color == default.color)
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

_LOOK_NAMES = "|".join(LOOKS) + "|none"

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
    julia_c: str | None = typer.Option(
        None, "--julia-c", help="Julia constant as RE,IM (decimals preserved as strings)."
    ),
    power: int | None = typer.Option(None, "--power", help="Exponent p for Mandelbrot/Julia/Newton."),
    newton_root: int | None = typer.Option(
        None, "--newton-root", help="Newton basin root to color (-1 = all basins)."
    ),
    zoom: str | None = typer.Option(None, "--zoom", help="Magnification factor (accepts 1e300)."),
    iterations: int | None = typer.Option(None, "--iterations", help="Maximum iterations."),
    reference_iters: int | None = typer.Option(
        None, "--reference-iters", help="Reference orbit length (raised to --iterations if lower)."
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
    stripe_width: float | None = typer.Option(
        None, "--stripe-width", help="Stripe-average log|z| term (0 = default)."
    ),
    trap_shape: str | None = typer.Option(
        None, "--trap-shape", help="point|circle|cross|diagonal"
    ),
    trap_size: float | None = typer.Option(None, "--trap-size", help="Orbit-trap size."),
    interior: str | None = typer.Option(None, "--interior", help="solid|average_z"),
    interior_density: float | None = typer.Option(
        None, "--interior-density", help="Interior average_z palette cycles."
    ),
    interior_shift: float | None = typer.Option(
        None, "--interior-shift", help="Interior average_z palette offset in turns."
    ),
    interior_color: str | None = typer.Option(
        None, "--interior-color", help="Interior sRGB color as R,G,B (0-255)."
    ),
    background_color: str | None = typer.Option(
        None, "--background-color", help="Background sRGB color as R,G,B (0-255)."
    ),
    look: str | None = typer.Option(
        None, "--look", help=f"Complete color settings: {_LOOK_NAMES} (default: {DEFAULT_LOOK}). Other color flags refine it."
    ),
    iteration_scale: str | None = typer.Option(
        None, "--iteration-scale", help="linear|log|equalize"
    ),
    palette_filter: float | None = typer.Option(
        None, "--palette-filter", help="Average the palette over each sample (1 = one sample)."
    ),
    relief: float | None = typer.Option(None, "--relief", help="Surface slope for lighting (0 = off)."),
    relief_width: float | None = typer.Option(
        None, "--relief-width", help="Distance over which slopes flatten, in 1080p pixels (0 = uniform)."
    ),
    light_azimuth: float | None = typer.Option(
        None, "--light-azimuth", help="Light direction in degrees, counter-clockwise from the right."
    ),
    light_elevation: float | None = typer.Option(
        None, "--light-elevation", help="Light height in degrees above the image."
    ),
    ambient: float | None = typer.Option(None, "--ambient", help="Light on slopes facing away (0-1)."),
    specular: float | None = typer.Option(None, "--specular", help="Highlight strength."),
    shininess: float | None = typer.Option(None, "--shininess", help="Highlight sharpness."),
    edge_strength: float | None = typer.Option(
        None, "--edge-strength", help="Boundary ink opacity (0-1)."
    ),
    edge_width: float | None = typer.Option(
        None, "--edge-width", help="Boundary ink width in 1080p pixels."
    ),
    edge_color: str | None = typer.Option(
        None, "--edge-color", help="Boundary ink sRGB color as R,G,B (0-255)."
    ),
    output: str | None = typer.Option(None, "--output", help="Output file path."),
    format: str | None = typer.Option(None, "--format", help="png16|exr"),
    workers: int | None = typer.Option(None, "--workers", help="Worker processes (0 = all CPUs)."),
    tile: int | None = typer.Option(None, "--tile", help="Tile edge in pixels (0 = automatic)."),
    progressive: bool | None = typer.Option(
        None, "--progressive/--no-progressive", help="Write coarse-to-fine previews."
    ),
    progressive_step: int | None = typer.Option(
        None, "--progressive-step", help="Progressive tier count: starts at 1/2^N."
    ),
    seed: int | None = typer.Option(None, "--seed", help="Global AA jitter seed (used when aa-jitter-seed is 0)."),
    aa_jitter_seed: int | None = typer.Option(
        None, "--aa-jitter-seed", help="Explicit AA jitter seed (0 = use --seed)."
    ),
    auto_iterations: bool | None = typer.Option(
        None,
        "--auto-iterations/--no-auto-iterations",
        help="Auto-raise iterations for deep zooms.",
    ),
    bailout: float | None = typer.Option(
        None, "--bailout", help="Squared escape radius (0 = automatic)."
    ),
    exposure: float | None = typer.Option(
        None, "--exposure", help="Linear-light multiplier before sRGB encode."
    ),
    gamma: float | None = typer.Option(
        None, "--gamma", help="Power curve applied after exposure (1 = off)."
    ),
    de_octaves: float | None = typer.Option(
        None, "--de-octaves", help="DE mode palette octaves (0 = auto)."
    ),
    metadata: list[str] | None = typer.Option(
        None, "--metadata", help="PNG/EXR metadata KEY=VALUE (repeatable)."
    ),
    dump_config: bool = typer.Option(
        False, "--dump-config", help="Print the effective config as TOML and exit."
    ),
    device: str = typer.Option("cpu", "--device", help=_DEVICE_HELP),
) -> None:
    """Render a fractal image from optional TOML config plus CLI overrides."""
    overrides: dict[tuple[str, str], Any] = {
        ("kernel", "formula"): formula,
        ("kernel", "power"): power,
        ("kernel", "newton_root"): newton_root,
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
        ("color", "stripe_width"): stripe_width,
        ("color", "trap_shape"): trap_shape,
        ("color", "trap_size"): trap_size,
        ("color", "interior_mode"): interior,
        ("color", "interior_density"): interior_density,
        ("color", "interior_shift"): interior_shift,
        ("output", "path"): output,
        ("output", "format"): format,
        ("render", "workers"): workers,
        ("render", "tile_size"): tile,
        ("render", "progressive"): progressive,
        ("render", "progressive_step"): progressive_step,
        ("render", "seed"): seed,
        ("render", "aa_jitter_seed"): aa_jitter_seed,
        ("view", "auto_iterations"): auto_iterations,
        ("kernel", "bailout"): bailout,
        ("color", "exposure"): exposure,
        ("color", "gamma"): gamma,
        ("color", "de_octaves"): de_octaves,
        ("color", "look"): look,
        ("color", "iteration_scale"): iteration_scale,
        ("color", "palette_filter"): palette_filter,
        ("color", "relief"): relief,
        ("color", "relief_width"): relief_width,
        ("color", "light_azimuth"): light_azimuth,
        ("color", "light_elevation"): light_elevation,
        ("color", "ambient"): ambient,
        ("color", "specular"): specular,
        ("color", "shininess"): shininess,
        ("color", "edge_strength"): edge_strength,
        ("color", "edge_width"): edge_width,
    }
    if metadata:
        meta: dict[str, str] = {}
        for item in metadata:
            key, sep, value = item.partition("=")
            if not sep or not key.strip():
                _err(f"metadata: expected KEY=VALUE, got {item!r}", 1)
            meta[key.strip()] = value
        overrides[("output", "metadata")] = meta
    if center is not None:
        overrides[("view", "center_re")], overrides[("view", "center_im")] = _pair("center", center)
    if julia_c is not None:
        overrides[("kernel", "c_re")], overrides[("kernel", "c_im")] = _pair("julia-c", julia_c)
    for label, raw, key in (
        ("interior-color", interior_color, "interior_color"),
        ("background-color", background_color, "background_color"),
        ("edge-color", edge_color, "edge_color"),
    ):
        if raw is not None:
            parts = raw.split(",")
            try:
                rgb = tuple(int(p.strip()) for p in parts)
            except ValueError:
                rgb = ()
            if len(rgb) != 3 or any(not 0 <= c <= 255 for c in rgb):
                _err(f"{label}: expected 'R,G,B' with ints 0-255, got {raw!r}", 1)
            overrides[("color", key)] = list(rgb)

    try:
        req = build_request(params_toml, overrides)
    except ConfigError as e:
        _err(str(e), 1)

    if dump_config:
        typer.echo(_dump_config_toml(req))
        raise typer.Exit(0)

    from .output import write
    from .render import render as render_fn, render_progressive

    if device == "gpu" and req.render.workers > 1:
        _err("device: gpu renders in one process; leave out --workers", 1)
    _use_device(device)
    try:
        if req.render.progressive:
            result = None
            for i, result in enumerate(render_progressive(req, req.output.path)):
                typer.echo(
                    f"tier {i}: {result.image.shape[1]}x{result.image.shape[0]}",
                    err=True,
                )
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
        f"output: {out_path} | max iterations: {s['max_iterations']}"
    )
    if s["max_iterations"] == 0:
        typer.echo(
            f"warning: all pixels are interior at iterations={req.view.iterations}; "
            f"try --iterations {2 * req.view.iterations}",
            err=True,
        )


def _dump_config_toml(req: RenderRequest) -> str:
    """Serialize the effective RenderRequest as TOML (``--dump-config``)."""
    sections = {
        "kernel": req.kernel,
        "view": req.view,
        "color": req.color,
        "render": req.render,
        "output": req.output,
    }
    lines = []
    for name, section in sections.items():
        lines.append(f"[{name}]")
        # Dict fields become sub-tables ([output.metadata]); emit them after
        # the section's scalar fields so the TOML stays valid.
        subtables: list[tuple[str, dict]] = []
        for f in dataclasses.fields(section):
            v = getattr(section, f.name)
            if isinstance(v, enum.Enum):
                v_toml = repr(v.value)
            elif isinstance(v, bool):
                v_toml = "true" if v else "false"
            elif isinstance(v, dict):
                subtables.append((f.name, v))
                continue
            elif isinstance(v, (list, tuple)):
                v_toml = "[" + ", ".join(str(int(c)) for c in v) + "]"
            else:
                v_toml = repr(v)
            lines.append(f"{f.name} = {v_toml}")
        lines.append("")
        for sub_name, table in subtables:
            lines.append(f"[{name}.{sub_name}]")
            lines.extend(f"{k!r} = {val!r}" for k, val in table.items())
            lines.append("")
    return "\n".join(lines)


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
def animate(
    params_toml: str | None = typer.Argument(
        None, metavar="PARAMS_TOML", help="Optional TOML parameter file (base frame)."
    ),
    output: str = typer.Option("animation.mp4", "--output", "-o", help="Output video path (.mp4)."),
    duration: float = typer.Option(10.0, "--duration", help="Clip length in seconds."),
    fps: int = typer.Option(60, "--fps", help="Frames per second."),
    zoom_from: str | None = typer.Option(None, "--zoom-from", help="Starting zoom (default: view zoom)."),
    zoom_to: str | None = typer.Option(None, "--zoom-to", help="Ending zoom (default: zoom-from)."),
    center_to: str | None = typer.Option(None, "--center-to", help="Ending center RE,IM (default: fixed)."),
    center_path_file: str | None = typer.Option(
        None, "--center-path", help="Keyframe TOML from `dive --output` ([[keyframes]])."
    ),
    dive_to: str | None = typer.Option(
        None,
        "--dive-to",
        help="Target zoom for a boundary-drifting dive (auto-searches centers).",
    ),
    dive_factor: float = typer.Option(10.0, "--dive-factor", help="Zoom factor per dive step."),
    dive_probe_iters: int = typer.Option(4000, "--dive-probe-iters", help="Probe iteration budget."),
    easing: str = typer.Option("ease_in_out", "--easing", help="linear|ease_in|ease_out|ease_in_out"),
    crf: int = typer.Option(16, "--crf", help="x264 quality (lower = better)."),
    preset: str = typer.Option("medium", "--preset", help="x264 preset."),
    codec: str = typer.Option("libx264", "--codec", help="ffmpeg video encoder."),
    keyframe_interval: int = typer.Option(
        0, "--keyframe-interval", help="GOP length in frames (0 = one per second)."
    ),
    max_iterations: int | None = typer.Option(
        None, "--max-iterations", help="Fixed iteration budget for every frame."
    ),
    formula: str | None = typer.Option(None, "--formula", help="mandelbrot|julia|burning_ship|newton"),
    center: str | None = typer.Option(None, "--center", help="Center as RE,IM."),
    julia_c: str | None = typer.Option(None, "--julia-c", help="Julia constant RE,IM."),
    power: int | None = typer.Option(None, "--power", help="Exponent p."),
    zoom: str | None = typer.Option(None, "--zoom", help="Base zoom."),
    iterations: int | None = typer.Option(None, "--iterations", help="Base iteration budget."),
    width: int | None = typer.Option(None, "--width", help="Frame width."),
    height: int | None = typer.Option(None, "--height", help="Frame height."),
    aa: int | None = typer.Option(None, "--aa", help="NxN supersampling (1 = off)."),
    coloring: str | None = typer.Option(None, "--coloring", help="Coloring mode."),
    look: str | None = typer.Option(None, "--look", help=f"Complete color settings: {_LOOK_NAMES}."),
    palette: str | None = typer.Option(None, "--palette", help="Palette name or inline spec."),
    palette_density: float | None = typer.Option(None, "--palette-density", help="Palette cycles."),
    palette_shift: float | None = typer.Option(None, "--palette-shift", help="Palette offset in turns."),
    interior: str | None = typer.Option(None, "--interior", help="solid|average_z"),
    interior_density: float | None = typer.Option(None, "--interior-density", help="Interior palette cycles."),
    interior_shift: float | None = typer.Option(None, "--interior-shift", help="Interior palette offset."),
    bailout: float | None = typer.Option(None, "--bailout", help="Squared escape radius (0 = auto)."),
    auto_iterations: bool | None = typer.Option(
        None, "--auto-iterations/--no-auto-iterations", help="Auto-raise iterations at depth."
    ),
    reuse_orbit: bool = typer.Option(
        True, "--reuse-orbit/--no-reuse-orbit", help="Share the reference orbit across frames."
    ),
    dump_config: bool = typer.Option(
        False, "--dump-config", help="Print the effective base config as TOML and exit."
    ),
) -> None:
    """Render a zoom/pan animation (frames piped directly to ffmpeg)."""
    from .animate import AnimationError, AnimationSpec, render_animation

    overrides: dict[tuple[str, str], Any] = {
        ("kernel", "formula"): formula,
        ("kernel", "power"): power,
        ("view", "zoom"): zoom,
        ("view", "iterations"): iterations,
        ("render", "width"): width,
        ("render", "height"): height,
        ("render", "aa_samples"): aa,
        ("color", "mode"): coloring,
        ("color", "palette"): palette,
        ("color", "look"): look,
        ("color", "palette_density"): palette_density,
        ("color", "palette_shift"): palette_shift,
        ("color", "interior_mode"): interior,
        ("color", "interior_density"): interior_density,
        ("color", "interior_shift"): interior_shift,
        ("kernel", "bailout"): bailout,
        ("view", "auto_iterations"): auto_iterations,
    }
    if center is not None:
        overrides[("view", "center_re")], overrides[("view", "center_im")] = _pair("center", center)
    if julia_c is not None:
        overrides[("kernel", "c_re")], overrides[("kernel", "c_im")] = _pair("julia-c", julia_c)
    try:
        req = build_request(params_toml, overrides)
    except ConfigError as e:
        _err(str(e), 1)

    if dump_config:
        typer.echo(_dump_config_toml(req))
        raise typer.Exit(0)

    center_to_pair: tuple[str, str] | None = None
    if center_to is not None:
        center_to_pair = _pair("center-to", center_to)
    center_path = None
    if center_path_file is not None:
        if not os.path.isfile(center_path_file):
            _err(f"center-path: file not found: {center_path_file}", 1)
        try:
            with open(center_path_file, "rb") as f:
                data = tomllib.load(f)
            kfs = data.get("keyframes")
            if not isinstance(kfs, list) or len(kfs) < 2:
                raise ValueError("expected a [[keyframes]] array with >= 2 entries")
            center_path = tuple(
                (str(k["zoom"]), str(k["center_re"]), str(k["center_im"])) for k in kfs
            )
        except Exception as e:
            _err(f"center-path: invalid keyframe file {center_path_file}: {e}", 1)
    if dive_to is not None:
        from .dive import find_dive_path

        start_zoom = zoom_from or req.view.zoom
        try:
            keyframes = find_dive_path(
                req.view.center_re,
                req.view.center_im,
                start_zoom,
                dive_to,
                kernel=req.kernel,
                factor=dive_factor,
                probe_iterations=dive_probe_iters,
            )
        except Exception as e:
            _err(f"dive: {e}", 2)
        center_path = tuple((k.zoom, k.center_re, k.center_im) for k in keyframes)
        typer.echo(
            f"dive path: {len(center_path)} keyframes, zoom {start_zoom} -> {dive_to}",
            err=True,
        )
    if center_path_file is not None and center_path is not None:
        typer.echo(f"using {len(center_path)} keyframes from {center_path_file}", err=True)
    try:
        spec = AnimationSpec(
            duration=duration,
            fps=fps,
            zoom_from=zoom_from,
            zoom_to=zoom_to,
            center_to=center_to_pair,
            easing=easing,
            crf=crf,
            preset=preset,
            codec=codec,
            keyframe_interval=keyframe_interval,
            max_iterations=max_iterations,
            reuse_orbit=reuse_orbit,
            center_path=center_path,
        )
    except AnimationError as e:
        _err(str(e), 1)

    def _progress(done: int, total: int, elapsed: float) -> None:
        if done == total or done == 1 or done % max(1, total // 10) == 0:
            eta = elapsed / done * (total - done) if done else 0.0
            typer.echo(
                f"frame {done}/{total} ({elapsed:.1f}s elapsed, ~{eta:.0f}s remaining)",
                err=True,
            )

    try:
        summary = render_animation(req, spec, output, on_frame=_progress)
    except AnimationError as e:
        _err(f"animate: {e}", 2)
    except Exception as e:  # render or encode failure
        _err(f"animate failed: {e}", 2)
    typer.echo(
        f"wrote {summary['output']} ({summary['width']}x{summary['height']} @ "
        f"{summary['fps']} fps, {summary['frames']} frames, "
        f"{summary['duration']:.1f}s) in {summary['seconds']:.1f}s "
        f"({summary['engine']} engine)"
    )


@app.command()
def random(
    count: int = typer.Option(1, "--count", "-n", help="How many fractals to keep."),
    output: str = typer.Option("random.png", "--output", "-o", help="Output path (or prefix with {i})."),
    seed: int = typer.Option(0, "--seed", help="Random seed (deterministic)."),
    candidates: int = typer.Option(
        0, "--candidates", help="Preview pool size (0 = 6x count, min 48)."
    ),
    width: int = typer.Option(1920, "--width", help="Final render width."),
    height: int = typer.Option(1080, "--height", help="Final render height."),
    aa: int = typer.Option(2, "--aa", help="Final render supersampling."),
    preview_width: int = typer.Option(160, "--preview-width", help="Preview width for scoring."),
    preview_height: int = typer.Option(90, "--preview-height", help="Preview height for scoring."),
    deep_probability: float = typer.Option(
        0.35, "--deep-probability", help="Chance a Mandelbrot candidate is a deep-zoom anchor."
    ),
    min_distance: float = typer.Option(
        0.22, "--min-distance", help="Fingerprint distance for diversity."
    ),
    toml_out: str | None = typer.Option(
        None, "--toml", help="Write the winning request(s) as TOML ({i} = index)."
    ),
    frames: int = typer.Option(
        0, "--frames", help="If > 0, render a zoom animation of this many seconds per pick."
    ),
    fps: int = typer.Option(60, "--fps", help="Animation fps when --frames > 0."),
) -> None:
    """Discover random fractals, score previews, and render the best ones."""
    from .randomizer import find_candidates
    from .render import render as render_fn
    from .output import write

    if count < 1:
        _err(f"count: must be >= 1, got {count}", 1)
    if width < 1 or height < 1:
        _err(f"width/height must be >= 1, got {width}x{height}", 1)
    if aa < 1:
        _err(f"aa: must be >= 1, got {aa}", 1)

    def _progress(done: int, total: int) -> None:
        if done == total or done % max(1, total // 10) == 0:
            typer.echo(f"scoring {done}/{total}", err=True)

    try:
        picks = find_candidates(
            count,
            seed=seed,
            candidates=candidates or None,
            width=preview_width,
            height=preview_height,
            min_distance=min_distance,
            deep_probability=deep_probability,
            on_progress=_progress,
        )
    except Exception as e:
        _err(f"random: search failed: {e}", 2)
    if not picks:
        _err("random: no candidates produced a renderable image", 2)

    multi = count > 1 or "{i}" in output
    for idx, cand in enumerate(picks):
        req = cand.request
        req = dataclasses.replace(
            req,
            render=dataclasses.replace(
                req.render, width=width, height=height, aa_samples=aa
            ),
        )
        suffix = f"{idx + 1:02d}" if multi else ""
        out_path = _indexed_path(output, suffix, multi)
        req = dataclasses.replace(req, output=dataclasses.replace(req.output, path=out_path))
        if toml_out:
            tpath = _indexed_path(toml_out, suffix, multi)
            parent = os.path.dirname(os.path.abspath(tpath))
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(tpath, "w") as f:
                f.write(_dump_config_toml(req))
        s = cand.score
        typer.echo(
            f"[{idx + 1}/{len(picks)}] score={s.total:.3f} (struct {s.structure:.2f} bal {s.balance:.2f} "
            f"color {s.color:.2f} contrast {s.contrast:.2f}) "
            f"{req.kernel.formula.value} p={req.kernel.power} zoom={req.view.zoom} "
            f"mode={req.color.mode.value} palette={req.color.palette}"
        )
        if frames > 0:
            from .animate import AnimationError, AnimationSpec, render_animation
            from .dive import find_dive_path

            z_start = req.view.zoom
            z_end = _zoom_target(z_start)
            # Dive along the boundary so the clip stays rich as it descends.
            try:
                kfs = find_dive_path(
                    req.view.center_re,
                    req.view.center_im,
                    z_start,
                    z_end,
                    kernel=req.kernel,
                    factor=10.0,
                    probe_iterations=min(4000, int(req.view.iterations)),
                )
                center_path = tuple((k.zoom, k.center_re, k.center_im) for k in kfs)
            except Exception:
                center_path = None
            # Iteration budget for the clip: grow with depth (the renderer's
            # auto-iterations only applies to a single view's zoom).
            z_end_f = float(to_mpf(z_end))
            auto_it = max(
                int(req.view.iterations),
                int(500 * max(1, math.ceil(math.log10(max(z_end_f, 1.0))))),
            )
            spec = AnimationSpec(
                duration=float(frames),
                fps=fps,
                zoom_from=z_start,
                zoom_to=z_end,
                easing="ease_in_out",
                max_iterations=auto_it,
                center_path=center_path,
            )
            vout = out_path.rsplit(".", 1)[0] + ".mp4"
            try:
                summary = render_animation(req, spec, vout)
            except AnimationError as e:
                _err(f"random: animation failed: {e}", 2)
            typer.echo(
                f"    wrote {vout} ({summary['frames']} frames @ {summary['fps']} fps) "
                f"in {summary['seconds']:.1f}s"
            )
        else:
            try:
                result = render_fn(req)
                out_path = write(req, result)
            except Exception as e:
                _err(f"random: render failed: {e}", 2)
            typer.echo(
                f"    wrote {out_path} ({width}x{height}) in {result.stats_summary['seconds']:.2f}s"
            )


@app.command()
def dive(
    zoom_from: str = typer.Option(..., "--zoom-from", help="Starting zoom."),
    zoom_to: str = typer.Option(..., "--zoom-to", help="Ending zoom."),
    center: str | None = typer.Option(None, "--center", help="Start center RE,IM."),
    formula: str = typer.Option("mandelbrot", "--formula", help="Formula for the probes."),
    power: int = typer.Option(2, "--power", help="Exponent p."),
    julia_c: str | None = typer.Option(None, "--julia-c", help="Julia constant RE,IM."),
    factor: float = typer.Option(10.0, "--factor", help="Zoom factor per dive step."),
    probe_iterations: int = typer.Option(4000, "--probe-iters", help="Probe iteration budget."),
    output: str | None = typer.Option(None, "--output", "-o", help="Write keyframes as TOML."),
) -> None:
    """Find a boundary-drifting keyframe path from zoom-from to zoom-to."""
    from .dive import find_dive_path

    center_re, center_im = "0", "0"
    if center is not None:
        center_re, center_im = _pair("center", center)
    kernel = KernelConfig(formula=Formula(formula), power=power)
    if julia_c is not None:
        c_re, c_im = _pair("julia-c", julia_c)
        kernel = dataclasses.replace(kernel, c_re=c_re, c_im=c_im)
    try:
        keyframes = find_dive_path(
            center_re, center_im, zoom_from, zoom_to,
            kernel=kernel, factor=factor, probe_iterations=probe_iterations,
        )
    except Exception as e:
        _err(f"dive: {e}", 2)
    if output:
        parent = os.path.dirname(os.path.abspath(output))
        if parent:
            os.makedirs(parent, exist_ok=True)
        lines = ["# dive keyframes: zoom, center_re, center_im"]
        for k in keyframes:
            lines.append("[[keyframes]]")
            lines.append(f"zoom = {k.zoom!r}")
            lines.append(f"center_re = {k.center_re!r}")
            lines.append(f"center_im = {k.center_im!r}")
            lines.append("")
        with open(output, "w") as f:
            f.write("\n".join(lines))
        typer.echo(f"wrote {len(keyframes)} keyframes to {output}")
    for k in keyframes:
        typer.echo(
            f"zoom={k.zoom} interior={k.interior_fraction:.2f} edge={k.edge:.2f} "
            f"center=({k.center_re}, {k.center_im})"
        )


@app.command()
def locate(
    center: str = typer.Option(..., "--center", help="Center RE,IM of the view to search."),
    zoom: str = typer.Option(..., "--zoom", help="Zoom of the view to search."),
    depth: float = typer.Option(
        1.0, "--depth", help="Framing: 1 fills the frame with the minibrot, ~0.75 shows its ornament."
    ),
    max_period: int = typer.Option(200_000, "--max-period", help="Give up beyond this period."),
    look: str = typer.Option(DEFAULT_LOOK, "--look", help=f"Look for the parameter file: {_LOOK_NAMES}."),
    output: str | None = typer.Option(None, "--output", "-o", help="Write a render-ready TOML file."),
) -> None:
    """Find the minibrot hidden in a Mandelbrot view and frame it."""
    from .locate import LocateError, find_minibrot

    if not depth > 0:
        _err(f"depth: must be > 0, got {depth}", 1)
    center_re, center_im = _pair("center", center)
    try:
        mini = find_minibrot(center_re, center_im, zoom, max_period)
        req = build_request(
            None,
            {
                ("view", "center_re"): mini.center_re,
                ("view", "center_im"): mini.center_im,
                ("view", "zoom"): mini.zoom_for(depth),
                # Enough for the ornament around the copy: many turns of its cycle.
                ("view", "iterations"): max(5000, 60 * mini.period),
                ("color", "look"): look,
            },
        )
    except (LocateError, ConfigError) as e:
        _err(f"locate: {e}", 1)
    except ValueError as e:
        _err(f"locate: invalid number ({e})", 1)
    typer.echo(f"period {mini.period}, size {mini.size}")
    typer.echo(f"--center={mini.center_re},{mini.center_im} --zoom {req.view.zoom}")
    if output:
        os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
        with open(output, "w") as f:
            f.write(_dump_config_toml(req))
        typer.echo(f"wrote {output}")


@app.command()
def film(
    params_toml: str = typer.Argument(..., metavar="PARAMS_TOML", help="Final view of the film."),
    output: str = typer.Option("film.mp4", "--output", "-o", help="Output video path (.mp4)."),
    duration: float = typer.Option(30.0, "--duration", help="Length in seconds, hold included."),
    fps: int = typer.Option(60, "--fps", help="Frames per second."),
    zoom_from: str = typer.Option("0.7", "--zoom-from", help="Zoom of the first frame."),
    looks: str | None = typer.Option(
        None, "--looks", help=f"Comma-separated looks to pass through on the way down: {_LOOK_NAMES}."
    ),
    light_turn: float = typer.Option(
        0.0, "--light-turn", help="Degrees the light travels over the film."
    ),
    center_from: str | None = typer.Option(
        None, "--center-from", metavar="RE,IM", help="Center of the first frame; the camera drifts to the view."
    ),
    sway: float = typer.Option(
        0.0, "--sway", help="Sway around the path, in frame heights (0 to 0.5); settles at the end."
    ),
    hdr: str = typer.Option("none", "--hdr", help="none, hlg or pq: 10-bit BT.2020 HEVC."),
    ramp_in: float = typer.Option(2.0, "--ramp-in", help="Seconds to reach full speed."),
    ramp_out: float = typer.Option(5.0, "--ramp-out", help="Seconds to come to rest."),
    hold: float = typer.Option(2.0, "--hold", help="Seconds at rest on the final view."),
    width: int | None = typer.Option(None, "--width", help="Frame width."),
    height: int | None = typer.Option(None, "--height", help="Frame height."),
    crf: int = typer.Option(16, "--crf", help="Encoder quality (lower = better)."),
    preset: str = typer.Option("medium", "--preset", help="Encoder preset."),
    codec: str | None = typer.Option(
        None, "--codec", help="ffmpeg video encoder (libx264, or libx265 for HDR)."
    ),
    still_at: float | None = typer.Option(
        None, "--still-at", help="Write only the frame at this many seconds, as an SDR PNG."
    ),
    device: str = typer.Option("cpu", "--device", help=_DEVICE_HELP),
) -> None:
    """Zoom from the whole set down to a view, however deep it is."""
    from .animate import AnimationError
    from .film import FilmSpec, render_film, render_film_frame
    from .gpu import GpuError
    from .output import write_png16

    try:
        req = build_request(
            params_toml, {("render", "width"): width, ("render", "height"): height}
        )
        colors = tuple(
            _with_look(req.color, name.strip()) for name in (looks.split(",") if looks else ())
        )
    except ConfigError as e:
        _err(str(e), 1)
    spec = FilmSpec(
        duration=duration, fps=fps, zoom_from=zoom_from, ramp_in=ramp_in, ramp_out=ramp_out,
        hold=hold, light_turn=light_turn, crf=crf, preset=preset, codec=codec, colors=colors,
        center_from=None if center_from is None else _pair("--center-from", center_from),
        sway=sway, hdr="none" if still_at is not None else hdr,
    )
    _use_device(device)

    def _progress(done: int, total: int, elapsed: float) -> None:
        if done % max(1, total // 20) == 0 or done == total:
            left = elapsed / done * (total - done)
            typer.echo(f"frame {done}/{total} ({elapsed:.0f}s elapsed, ~{left:.0f}s left)", err=True)

    try:
        if still_at is not None:
            image = render_film_frame(req, spec, still_at)
            write_png16(image, output, exposure=req.color.exposure, gamma=req.color.gamma)
            typer.echo(f"wrote {output}")
            return
        summary = render_film(req, spec, output, on_frame=_progress)
    except (AnimationError, GpuError) as e:
        _err(f"film: {e}", 2)
    typer.echo(
        f"wrote {summary['output']}: {summary['frames']} frames from {summary['keyframes']} "
        f"keyframes, {summary['octaves']:.0f} doublings, in {summary['seconds']:.0f}s"
        + (f", up to {summary['max_cll']:.0f} nits" if "max_cll" in summary else "")
    )


@app.command()
def explore(
    params_toml: str | None = typer.Argument(
        None, metavar="PARAMS_TOML", help="Parameter file to start from."
    ),
    port: int = typer.Option(8765, "--port", min=0, max=65535, help="Local port (0 = any free one)."),
    no_open: bool = typer.Option(False, "--no-open", help="Print the address without opening a browser."),
) -> None:
    """Explore fractals in the browser, served from this machine only."""
    from .explore import serve

    try:
        serve(params_toml, port, not no_open, typer.echo)
    except ConfigError as e:
        _err(str(e), 1)
    except OSError as e:
        _err(f"explore: cannot listen on port {port}: {e.strerror}", 1)


def _indexed_path(path: str, suffix: str, multi: bool) -> str:
    """Resolve a {i} template or insert an index suffix before the extension."""
    if "{i}" in path:
        return path.replace("{i}", suffix)
    if not multi:
        return path
    root, ext = os.path.splitext(path)
    return f"{root}-{suffix}{ext}"


def _zoom_target(zoom: str, factor: float = 100.0, cap: str = "1e12") -> str:
    """Ending zoom for a random clip: ``zoom * factor``, capped at ``cap``."""
    from .precision import to_mpf as _to_mpf

    z = _to_mpf(zoom)
    z2 = z * factor
    c = _to_mpf(cap)
    if z2 > c:
        z2 = c
    if z2 <= z:
        z2 = z * 2
    return mpmath_nstr(z2, 16)


def mpmath_nstr(v, digits: int = 16) -> str:
    import mpmath

    return mpmath.nstr(v, digits)


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(f"fractal-renderer {_package_version()}")


def main() -> None:
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
