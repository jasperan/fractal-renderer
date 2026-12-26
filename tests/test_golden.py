"""Golden-image regression test (plan §4 item 21)."""

from __future__ import annotations

import os
import struct
import zlib
from pathlib import Path

import numpy as np

from fractal_renderer.cli import build_request
from fractal_renderer.output import write
from fractal_renderer.render import render

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"
GOLDEN_PARAMS = GOLDEN_DIR / "params.toml"
GOLDEN_PNG = GOLDEN_DIR / "mandelbrot_ultra_96x64.png"
TOLERANCE_LSB = 2  # 2 / 65535 per channel


def _decode_png16_rgb(path: Path) -> np.ndarray:
    """Decode a 16-bit truecolor PNG (filter 0 or Sub) to (H, W, 3) uint16."""
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    idat = b""
    ihdr = None
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        ctype = data[pos + 4 : pos + 8]
        cdata = data[pos + 8 : pos + 8 + length]
        if ctype == b"IHDR":
            w, h, depth, ctype_v = struct.unpack(">IIBB", cdata[:10])
            assert depth == 16 and ctype_v == 2, (depth, ctype_v)
            ihdr = (w, h)
        elif ctype == b"IDAT":
            idat += cdata
        pos += 12 + length
    assert ihdr is not None
    w, h = ihdr
    raw = zlib.decompress(idat)
    row_bytes = 1 + w * 6
    assert len(raw) == h * row_bytes
    rows = np.frombuffer(raw, dtype=np.uint8).reshape(h, row_bytes)
    ftypes = rows[:, 0]
    assert np.isin(ftypes, (0, 1)).all(), "unsupported PNG filter type"
    pix = rows[:, 1:].astype(np.int16)
    if (ftypes == 1).any():
        # Sub: out[x] = in[x] - in[x - 6] (mod 256), bpp = 6 bytes.
        for x in range(6, w * 6):
            mask = ftypes == 1
            pix[mask, x] = (pix[mask, x] + pix[mask, x - 6]) & 0xFF
    return np.frombuffer(pix.astype(np.uint8).tobytes(), dtype=">u2").reshape(h, w, 3)


def test_golden_image(tmp_path):
    """96x64 ultra-palette Mandelbrot matches the committed golden PNG.

    Regeneration command (see tests/golden/README.md):
        uv run python -m fractal_renderer.cli render tests/golden/params.toml \\
            --output tests/golden/mandelbrot_ultra_96x64.png
    """
    assert GOLDEN_PARAMS.is_file(), "missing tests/golden/params.toml"
    assert GOLDEN_PNG.is_file(), (
        "missing golden PNG; regenerate with: uv run python -m fractal_renderer.cli "
        "render tests/golden/params.toml --output tests/golden/mandelbrot_ultra_96x64.png"
    )

    out = tmp_path / "golden.png"
    req = build_request(str(GOLDEN_PARAMS), {("output", "path"): str(out)})
    assert (req.render.width, req.render.height) == (96, 64)
    assert req.color.palette == "ultra"
    assert req.kernel.formula.value == "mandelbrot"

    result = render(req)
    assert result.image.shape == (64, 96, 3)
    assert result.stats_summary["engine"] == "direct"
    assert result.stats_summary["glitched_pixels"] == 0
    written = write(req, result)
    assert os.path.samefile(written, out)

    got = _decode_png16_rgb(out)
    expected = _decode_png16_rgb(GOLDEN_PNG)
    assert got.shape == expected.shape == (64, 96, 3)
    diff = np.abs(got.astype(np.int32) - expected.astype(np.int32))
    max_diff = int(diff.max())
    assert max_diff <= TOLERANCE_LSB, (
        f"golden mismatch: max |diff| = {max_diff} LSB > {TOLERANCE_LSB} LSB "
        f"(mean {float(diff.mean()):.3f}); regenerate only after an intentional "
        "rendering change (see tests/golden/README.md)"
    )
