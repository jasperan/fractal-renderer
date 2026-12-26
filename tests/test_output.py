"""Tests for fractal_renderer.output (plan §4 item 17)."""

from __future__ import annotations

import struct
import zlib

import numpy as np
import pytest

from fractal_renderer import ColorConfig, OutputConfig, OutputFormat, RenderConfig, RenderRequest
from fractal_renderer.output import OutputError, encode_png16, write, write_exr, write_png16


def _parse_png(data: bytes) -> tuple[dict, list[tuple[bytes, bytes]], bytes]:
    """Minimal PNG chunk parser: returns (IHDR fields, chunks, decompressed scanlines)."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    ihdr = None
    chunks: list[tuple[bytes, bytes]] = []
    idat = b""
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        ctype = data[pos + 4 : pos + 8]
        cdata = data[pos + 8 : pos + 8 + length]
        (crc,) = struct.unpack(">I", data[pos + 8 + length : pos + 12 + length])
        assert crc == (zlib.crc32(ctype + cdata) & 0xFFFFFFFF)
        chunks.append((ctype, cdata))
        if ctype == b"IHDR":
            w, h, depth, ctype_v, comp, filt, interlace = struct.unpack(">IIBBBBB", cdata)
            ihdr = {
                "width": w,
                "height": h,
                "bit_depth": depth,
                "color_type": ctype_v,
                "compression": comp,
                "filter": filt,
                "interlace": interlace,
            }
        elif ctype == b"IDAT":
            idat += cdata
        pos += 12 + length
    assert ihdr is not None
    return ihdr, chunks, zlib.decompress(idat)


def test_png16_bit_depth(tmp_path):
    # Values that map to 0 and 65535 after sRGB encode.
    img = np.zeros((4, 6, 3), dtype=np.float32)
    img[0, 0] = (1.0, 1.0, 1.0)
    img[0, 1] = (0.0, 0.0, 0.0)
    img[1, 2] = (1.0, 0.0, 0.5)
    path = tmp_path / "out.png"
    write_png16(img, str(path), metadata={"Software": "fractal-renderer", "Comment": "hi"})

    data = path.read_bytes()
    ihdr, chunks, raw = _parse_png(data)
    assert ihdr["bit_depth"] == 16
    assert ihdr["color_type"] == 2  # truecolor RGB
    assert (ihdr["width"], ihdr["height"]) == (6, 4)

    # Metadata text chunks present with exact keyword/value.
    texts = {
        cdata.split(b"\x00", 1)[0].decode("latin-1"): cdata.split(b"\x00", 1)[1].decode("latin-1")
        for ctype, cdata in chunks
        if ctype == b"tEXt"
    }
    assert texts == {"Software": "fractal-renderer", "Comment": "hi"}

    # Scanlines: Sub filter (type 1), big-endian uint16 RGB, max 65535 achievable.
    row_bytes = 1 + 6 * 3 * 2
    assert len(raw) == 4 * row_bytes
    pixels = np.frombuffer(raw, dtype=np.uint8).reshape(4, row_bytes)
    assert (pixels[:, 0] == 1).all()
    pix = pixels[:, 1:].astype(np.int16)
    for x in range(6, 6 * 6):
        pix[:, x] = (pix[:, x] + pix[:, x - 6]) & 0xFF
    samples = np.frombuffer(
        pix.astype(np.uint8).tobytes(), dtype=">u2"
    ).reshape(4, 6, 3)
    assert samples[0, 0].tolist() == [65535, 65535, 65535]
    assert samples[0, 1].tolist() == [0, 0, 0]
    assert int(samples.max()) == 65535
    assert samples[1, 2, 0] == 65535
    assert samples[1, 2, 1] == 0
    # 0.5 linear -> sRGB ~0.7354 -> ~48191
    assert abs(int(samples[1, 2, 2]) - 48191) <= 1
    # (Pillow only opens 16-bit RGB PNGs by downconverting to 8-bit, so the
    # raw PNG chunks above are the authoritative check of bit depth.)


def test_png16_deterministic_and_roundtrip(tmp_path):
    rng = np.random.default_rng(1)
    img = rng.random((8, 8, 3), dtype=np.float32)
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    write_png16(img, str(a), {"A": "1"})
    write_png16(img, str(b), {"A": "1"})
    assert a.read_bytes() == b.read_bytes()

    ihdr, _chunks, raw = _parse_png(a.read_bytes())
    assert ihdr["bit_depth"] == 16 and ihdr["color_type"] == 2
    row_bytes = 1 + 8 * 6
    rows = np.frombuffer(raw, dtype=np.uint8).reshape(8, row_bytes)
    pix = rows[:, 1:].astype(np.int16)
    for x in range(6, 8 * 6):
        pix[:, x] = (pix[:, x] + pix[:, x - 6]) & 0xFF
    arr = np.frombuffer(pix.astype(np.uint8).tobytes(), dtype=">u2").reshape(8, 8, 3)
    # Linear -> sRGB encode then quantize, within 1 LSB.
    lin = np.clip(img.astype(np.float64), 0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1 / 2.4) - 0.055)
    expected = np.rint(srgb * 65535).astype(np.uint16)
    assert np.abs(arr.astype(np.int32) - expected.astype(np.int32)).max() <= 1


def test_encode_png16_validates_shape_and_dtype():
    with pytest.raises(ValueError):
        encode_png16(np.zeros((2, 2), dtype=np.uint16))
    with pytest.raises(TypeError):
        encode_png16(np.zeros((2, 2, 3), dtype=np.float32))


def _read_samples(path) -> np.ndarray:
    ihdr, _chunks, raw = _parse_png(path.read_bytes())
    h, w = ihdr["height"], ihdr["width"]
    row_bytes = 1 + w * 6
    rows = np.frombuffer(raw, dtype=np.uint8).reshape(h, row_bytes)
    ftypes = rows[:, 0]
    assert np.isin(ftypes, (0, 1)).all()
    pix = rows[:, 1:].astype(np.int16)
    if (ftypes == 1).any():
        for x in range(6, w * 6):
            mask = ftypes == 1
            pix[mask, x] = (pix[mask, x] + pix[mask, x - 6]) & 0xFF
    return np.frombuffer(pix.astype(np.uint8).tobytes(), dtype=">u2").reshape(h, w, 3)


def test_write_png16_exposure_and_gamma(tmp_path):
    img = np.full((2, 3, 3), 0.1, dtype=np.float32)
    base, expo, gam = tmp_path / "base.png", tmp_path / "expo.png", tmp_path / "gam.png"
    write_png16(img, str(base))
    write_png16(img, str(expo), exposure=2.0)
    write_png16(img, str(gam), gamma=2.2)
    s_base = _read_samples(base).astype(np.float64)
    s_expo = _read_samples(expo).astype(np.float64)
    s_gam = _read_samples(gam).astype(np.float64)
    # exposure multiplies linear light before sRGB encode
    expected_expo = np.rint(
        (lambda lin: np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055))(0.2)
        * 65535
    )
    assert abs(s_expo.mean() - expected_expo) <= 1.0
    assert s_expo.mean() > s_base.mean() + 1000
    # gamma > 1 brightens midtones
    assert s_gam.mean() > s_base.mean() + 1000
    # clipping: exposure 0.25 -> 0.25*4 = 1.0 saturates without overflow
    clip = tmp_path / "clip.png"
    write_png16(np.full((2, 2, 3), 0.25, dtype=np.float32), str(clip), exposure=8.0)
    assert _read_samples(clip).min() >= 65534
    with pytest.raises(ValueError):
        write_png16(img, str(tmp_path / "bad.png"), exposure=0.0)
    with pytest.raises(ValueError):
        write_png16(img, str(tmp_path / "bad.png"), gamma=-1.0)


def test_write_png16_dither_deterministic(tmp_path):
    # Flat mid-tone exposes the dither: identical bytes across runs, and at
    # least two distinct sample values in a region (sub-LSB variation).
    img = np.full((16, 16, 3), 0.25, dtype=np.float32)
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    write_png16(img, str(a))
    write_png16(img, str(b))
    assert a.read_bytes() == b.read_bytes()
    samples = _read_samples(a)
    assert len(np.unique(samples)) >= 2
    # TPDF amplitude is 1 LSB, so the rounded spread is at most 2 codes
    assert np.abs(samples.astype(np.int32) - samples[0, 0, 0].astype(np.int32)).max() <= 2


def test_write_uses_color_exposure_and_gamma(tmp_path):
    img = np.full((2, 2, 3), 0.05, dtype=np.float32)
    req = RenderRequest(
        color=ColorConfig(exposure=4.0, gamma=1.0),
        output=OutputConfig(path=str(tmp_path / "t.png"), format=OutputFormat.PNG16),
    )

    class _R:
        image = img

    write(req, _R())
    got = _read_samples(tmp_path / "t.png")
    expected_lin = 0.2
    expected_srgb = (
        12.92 * expected_lin
        if expected_lin <= 0.0031308
        else 1.055 * expected_lin ** (1 / 2.4) - 0.055
    )
    assert abs(float(got.mean()) - expected_srgb * 65535) <= 1.5


def test_write_dispatch_creates_parents(tmp_path):
    img = np.full((2, 2, 3), 0.25, dtype=np.float32)
    req = RenderRequest(
        output=OutputConfig(path=str(tmp_path / "nested" / "dir" / "x.png"), format=OutputFormat.PNG16)
    )

    class _R:
        image = img

    out = write(req, _R())
    assert out == req.output.path
    assert (tmp_path / "nested" / "dir" / "x.png").is_file()


def test_write_exr_missing_dependency(tmp_path):
    try:
        import OpenEXR  # noqa: F401
    except ImportError:
        with pytest.raises(OutputError, match="exr extra not installed"):
            write_exr(np.zeros((2, 2, 3), dtype=np.float32), str(tmp_path / "x.exr"))
    else:
        # OpenEXR available: verify a lossless linear float round-trip.
        img = np.random.default_rng(0).random((5, 7, 3)).astype(np.float32)
        path = tmp_path / "sub" / "x.exr"
        write_exr(img, str(path))
        assert path.is_file()
        f = OpenEXR.InputFile(str(path))
        chans = f.channels(["R", "G", "B"])
        got = np.stack(
            [np.frombuffer(c, dtype=np.float32).reshape(5, 7) for c in chans], axis=-1
        )
        np.testing.assert_array_equal(got, img)
        f.close()
