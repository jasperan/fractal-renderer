"""Typer CLI for fractal-renderer.

Config precedence: defaults < TOML file < CLI flags. TOML sections mirror the
config dataclass names (``[kernel] [view] [color] [render] [output]``); field
names are identical and enums are strings. High-precision literals (center,
zoom, Julia c) are kept verbatim as strings when supplied as strings.
"""

from __future__ import annotations

import dataclasses
import enum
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
    ("color", "exposure"),
    ("color", "gamma"),
    ("color", "de_octaves"),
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
    if req.color.exposure <= 0:
        raise ConfigError(f"exposure: must be > 0, got {req.color.exposure}")
    if req.color.gamma <= 0:
        raise ConfigError(f"gamma: must be > 0, got {req.color.gamma}")
    if req.color.de_octaves < 0:
        raise ConfigError(f"de_octaves: must be >= 0, got {req.color.de_octaves}")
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
    stripe_width: float | None = typer.Option(
        None, "--stripe-width", help="Stripe-average log|z| term (0 = default)."
    ),
    trap_shape: str | None = typer.Option(
        None, "--trap-shape", help="point|circle|cross|diagonal"
    ),
    trap_size: float | None = typer.Option(None, "--trap-size", help="Orbit-trap size."),
    interior: str | None = typer.Option(None, "--interior", help="solid|average_z"),
    interior_color: str | None = typer.Option(
        None, "--interior-color", help="Interior sRGB color as R,G,B (0-255)."
    ),
    background_color: str | None = typer.Option(
        None, "--background-color", help="Background sRGB color as R,G,B (0-255)."
    ),
    output: str | None = typer.Option(None, "--output", help="Output file path."),
    format: str | None = typer.Option(None, "--format", help="png16|exr"),
    workers: int | None = typer.Option(None, "--workers", help="Worker processes (0 = all CPUs)."),
    tile: int | None = typer.Option(None, "--tile", help="Tile edge in pixels."),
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
        parts = center.split(",")
        if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
            _err(f"center: expected 'RE,IM', got {center!r}", 1)
        overrides[("view", "center_re")] = parts[0].strip()
        overrides[("view", "center_im")] = parts[1].strip()
    if julia_c is not None:
        parts = julia_c.split(",")
        if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
            _err(f"julia-c: expected 'RE,IM', got {julia_c!r}", 1)
        overrides[("kernel", "c_re")] = parts[0].strip()
        overrides[("kernel", "c_im")] = parts[1].strip()
    for label, raw, key in (
        ("interior-color", interior_color, "interior_color"),
        ("background-color", background_color, "background_color"),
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
        f"output: {out_path} | max iterations: {s['max_iterations']} | "
        f"glitched pixels: {s['glitched_pixels']}"
    )
    if s["max_iterations"] == 0:
        typer.echo(
            f"warning: all pixels are interior at iterations={req.view.iterations}; "
            f"try --iterations {2 * req.view.iterations}",
            err=True,
        )
    if s["glitched_pixels"] > 0:
        typer.echo(
            f"warning: {s['glitched_pixels']} glitched pixel(s) were repaired by "
            "perturbation seed orbits; consider raising --iterations or "
            "--reference-iters",
            err=True,
        )
    ref_iters = int(req.view.max_reference_iterations)
    if ref_iters > 0 and ref_iters < req.view.iterations:
        typer.echo(
            f"warning: max_reference_iterations={ref_iters} is below "
            f"iterations={req.view.iterations}; a short reference orbit can cause "
            "perturbation glitches (and repair may fail) at deep zooms",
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
def version() -> None:
    """Print the package version."""
    typer.echo(f"fractal-renderer {_package_version()}")


def main() -> None:
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
