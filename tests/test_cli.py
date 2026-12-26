"""Tests for fractal_renderer.cli (plan §4 items 18-20)."""

from __future__ import annotations

import numpy as np
import pytest
from typer.testing import CliRunner

from fractal_renderer import (
    ColorConfig,
    KernelConfig,
    OutputConfig,
    RenderConfig,
    RenderRequest,
    ViewConfig,
    __version__,
    write,
)
from fractal_renderer.cli import app, build_request
from fractal_renderer.render import render

runner = CliRunner()


def _parse_png_rgb16(path):
    """Decode our own 16-bit RGB PNG (filter 0 scanlines) to (H, W, 3) uint16."""
    import struct
    import zlib

    data = open(path, "rb").read()
    pos = 8
    idat = b""
    ihdr = None
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        ctype = data[pos + 4 : pos + 8]
        cdata = data[pos + 8 : pos + 8 + length]
        if ctype == b"IHDR":
            w, h, depth, ctype_v = struct.unpack(">IIBB", cdata[:10])
            assert depth == 16 and ctype_v == 2
            ihdr = (w, h)
        elif ctype == b"IDAT":
            idat += cdata
        pos += 12 + length
    w, h = ihdr
    raw = zlib.decompress(idat)
    rows = np.frombuffer(raw, dtype=np.uint8).reshape(h, 1 + w * 6)
    assert (rows[:, 0] == 0).all()
    return np.frombuffer(rows[:, 1:].tobytes(), dtype=">u2").reshape(h, w, 3)


def _tiny_flags(out_path, *extra):
    return [
        "render",
        "--width",
        "24",
        "--height",
        "16",
        "--aa",
        "1",
        "--iterations",
        "40",
        "--tile",
        "8",
        "--workers",
        "1",
        "--output",
        str(out_path),
        *extra,
    ]


def test_render_smoke(tmp_path):
    # Without TOML.
    out1 = tmp_path / "smoke.png"
    res = runner.invoke(app, _tiny_flags(out1))
    assert res.exit_code == 0, res.output
    assert out1.is_file()
    assert "rendered 24x16" in res.output
    assert str(out1) in res.output
    assert "max iterations" in res.output

    # With TOML.
    toml = tmp_path / "params.toml"
    toml.write_text(
        """
[kernel]
formula = "mandelbrot"

[view]
center_re = "-0.5"
center_im = "0.0"
zoom = "1.5"
iterations = 50

[color]
mode = "smooth_iteration"
palette = "fire"
palette_shift = 0.1

[render]
width = 20
height = 14
aa_samples = 1
tile_size = 8
workers = 1

[output]
path = "SHOULD_BE_OVERRIDDEN.png"
format = "png16"
""".replace("SHOULD_BE_OVERRIDDEN.png", str(tmp_path / "from_toml.png"))
    )
    out2 = tmp_path / "from_toml.png"
    res2 = runner.invoke(app, ["render", str(toml)])
    assert res2.exit_code == 0, res2.output
    assert out2.is_file()
    assert "rendered 20x14" in res2.output


def test_flag_overrides_toml(tmp_path):
    toml = tmp_path / "zoom2.toml"
    toml.write_text(
        """
[view]
zoom = "2"
center_re = "0.0"
center_im = "0.0"
iterations = 40

[color]
mode = "smooth_iteration"
palette = "ultra"

[render]
width = 24
height = 16
aa_samples = 1
tile_size = 8
workers = 1
""".replace("width = 24", "width = 24")
    )
    out_cli = tmp_path / "cli.png"
    res = runner.invoke(app, ["render", str(toml), "--zoom", "4", "--output", str(out_cli)])
    assert res.exit_code == 0, res.output

    # Direct request with zoom 4, same everything else.
    direct_path = tmp_path / "direct.png"
    direct_req = RenderRequest(
        kernel=KernelConfig(),
        view=ViewConfig(center_re="0.0", center_im="0.0", zoom="4", iterations=40),
        color=ColorConfig(mode="smooth_iteration", palette="ultra"),
        render=RenderConfig(width=24, height=16, aa_samples=1, tile_size=8, workers=1),
        output=OutputConfig(path=str(direct_path)),
    )
    result = render(direct_req)
    write(direct_req, result)

    assert out_cli.read_bytes() == direct_path.read_bytes()

    # Sanity: the override actually changed the image vs. the TOML's zoom 2.
    out_toml = tmp_path / "toml_only.png"
    res2 = runner.invoke(app, ["render", str(toml), "--output", str(out_toml)])
    assert res2.exit_code == 0, res2.output
    assert out_cli.read_bytes() != out_toml.read_bytes()


def test_flag_overrides_toml_center_and_format(tmp_path):
    toml = tmp_path / "p.toml"
    toml.write_text(
        """
[view]
center_re = "0.0"
center_im = "0.0"
zoom = "1"
iterations = 20

[render]
width = 12
height = 8
aa_samples = 1
workers = 1
tile_size = 12
"""
    )
    req = build_request(
        str(toml),
        {
            ("view", "center_re"): "-0.75",
            ("view", "center_im"): "0.25",
            ("render", "width"): 10,
            ("color", "palette"): "ice",
            ("render", "progressive"): True,
        },
    )
    assert req.view.center_re == "-0.75"
    assert req.view.center_im == "0.25"
    assert req.render.width == 10
    assert req.color.palette == "ice"
    assert req.render.progressive is True


def test_bad_input(tmp_path):
    # Unknown palette.
    out = tmp_path / "x.png"
    res = runner.invoke(app, _tiny_flags(out, "--palette", "definitely_not_a_palette"))
    assert res.exit_code == 1
    assert "palette" in res.output

    # Unknown formula.
    res = runner.invoke(app, _tiny_flags(out, "--formula", "sierpinski"))
    assert res.exit_code == 1
    assert "formula" in res.output

    # Missing TOML.
    missing = tmp_path / "does_not_exist.toml"
    res = runner.invoke(app, ["render", str(missing)])
    assert res.exit_code == 1
    assert "params_toml" in res.output

    # Unknown TOML key names the key.
    bad_toml = tmp_path / "bad.toml"
    bad_toml.write_text("[view]\nzoom = 1\nnonsense_key = 5\n")
    res = runner.invoke(app, ["render", str(bad_toml)])
    assert res.exit_code == 1
    assert "nonsense_key" in res.output

    # Invalid TOML syntax.
    broken = tmp_path / "broken.toml"
    broken.write_text("[view\nzoom = 1\n")
    res = runner.invoke(app, ["render", str(broken)])
    assert res.exit_code == 1
    assert "params_toml" in res.output

    # Bad --center format.
    res = runner.invoke(app, _tiny_flags(out, "--center", "0.0"))
    assert res.exit_code == 1
    assert "center" in res.output

    # Bad enum for coloring.
    res = runner.invoke(app, _tiny_flags(out, "--coloring", "plaid"))
    assert res.exit_code == 1
    assert "mode" in res.output


def test_render_failure_exit_code_2(tmp_path):
    # Output path is an existing directory -> write fails -> exit 2.
    out_dir = tmp_path / "a_directory.png"
    out_dir.mkdir()
    res = runner.invoke(app, _tiny_flags(out_dir))
    assert res.exit_code == 2
    assert "render failed" in res.output

    # EXR without the optional extra -> OutputError -> exit 2.
    try:
        import OpenEXR  # noqa: F401
    except ImportError:
        res = runner.invoke(app, _tiny_flags(tmp_path / "x.exr", "--format", "exr"))
        assert res.exit_code == 2
        assert "render failed" in res.output
        assert "exr extra not installed" in res.output


def test_palettes_list_and_show(tmp_path):
    res = runner.invoke(app, ["palettes", "list"])
    assert res.exit_code == 0, res.output
    names = res.output.split()
    for required in ("ultra", "sky", "fire", "ice", "monochrome"):
        assert required in names

    strip = tmp_path / "palette.png"
    res = runner.invoke(app, ["palettes", "show", "ultra", "--output", str(strip)])
    assert res.exit_code == 0, res.output
    assert strip.is_file()
    arr = _parse_png_rgb16(strip)
    assert arr.shape == (32, 256, 3)
    # Gradient strip: not constant across x.
    assert len(np.unique(arr[0], axis=0)) > 8

    # Inline spec works too.
    inline = tmp_path / "inline.png"
    res = runner.invoke(
        app, ["palettes", "show", "inline:255,0,0;0,255,0;0,0,255", "--output", str(inline)]
    )
    assert res.exit_code == 0, res.output
    assert inline.is_file()

    # Unknown palette -> exit 1.
    res = runner.invoke(app, ["palettes", "show", "no_such_palette"])
    assert res.exit_code == 1
    assert "palette" in res.output


def test_version():
    res = runner.invoke(app, ["version"])
    assert res.exit_code == 0
    assert __version__ in res.output
    res2 = runner.invoke(app, ["--version"])
    assert res2.exit_code == 0
    assert __version__ in res2.output
