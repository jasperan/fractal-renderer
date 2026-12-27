"""Output writers: true 16-bit RGB PNG (hand-rolled, deterministic) and optional EXR.

The internal image buffer is linear float32 RGB in [0, 1]. ``write_png16`` tone-maps
to sRGB and quantizes to 16 bits per channel. Pillow handles 16-bit *RGB* PNG poorly
(it only round-trips 16-bit grayscale), so the PNG is encoded manually with
``zlib`` + ``struct``: color type 2 (truecolor), bit depth 16, deterministic
``zlib`` level 6, metadata embedded as ``tEXt`` chunks.
"""

from __future__ import annotations

import math
import os
import struct
import zlib
from typing import TYPE_CHECKING

import numpy as np

from .config import OutputFormat, RenderRequest

if TYPE_CHECKING:  # pragma: no cover
    from .render import RenderResult

__all__ = ["OutputError", "png16_bytes", "write_png16", "write_exr", "write", "encode_png16"]


class OutputError(RuntimeError):
    """Raised when an output format cannot be written (e.g. missing optional dep)."""


_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_COMPRESS_LEVEL = 3  # fixed for byte-deterministic output (fast, small with Sub)


def _chunk(ctype: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)


def _text_chunk(keyword: str, value: str) -> bytes:
    kw = keyword.strip()
    if not 1 <= len(kw) <= 79 or not all(32 <= ord(c) <= 126 for c in kw):
        raise ValueError(f"invalid PNG text keyword: {keyword!r}")
    return _chunk(b"tEXt", kw.encode("latin-1") + b"\x00" + value.encode("latin-1", "replace"))


def encode_png16(rgb16: np.ndarray, metadata: dict[str, str] | None = None) -> bytes:
    """Encode a (H, W, 3) uint16 sRGB array as a true 16-bit RGB PNG (bytes).

    Deterministic: Sub filter (type 1, byte-wise left difference) on every
    scanline with a fixed compression level.  Sub roughly halves the output
    size on fractal gradients and compresses faster than unfiltered data.
    """
    arr = np.asarray(rgb16)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected (H, W, 3) array, got shape {arr.shape}")
    if arr.dtype != np.uint16:
        raise TypeError(f"expected uint16 samples, got {arr.dtype}")
    h, w = arr.shape[:2]

    ihdr = struct.pack(">IIBBBBB", w, h, 16, 2, 0, 0, 0)

    # PNG samples are big-endian; view native uint16 as big-endian bytes.
    be = np.ascontiguousarray(arr.astype(">u2")).view(np.uint8).reshape(h, w * 6)
    # Sub filter: out[x] = in[x] - in[x - bpp] (mod 256), bpp = 6 bytes (RGB16).
    # uint8 subtraction wraps modulo 256 natively — no int16 temporaries.
    raw = np.empty((h, 1 + w * 6), dtype=np.uint8)
    raw[:, 0] = 1  # filter type: Sub
    raw[:, 1 : 1 + 6] = be[:, :6]
    raw[:, 7:] = be[:, 6:] - be[:, :-6]
    idat = zlib.compress(raw.tobytes(), _COMPRESS_LEVEL)

    parts = [_PNG_SIGNATURE, _chunk(b"IHDR", ihdr)]
    for key in sorted(metadata or {}):
        parts.append(_text_chunk(key, metadata[key]))
    parts.append(_chunk(b"IDAT", idat))
    parts.append(_chunk(b"IEND", b""))
    return b"".join(parts)


def _linear_to_srgb(image: np.ndarray) -> np.ndarray:
    """Vectorized IEC 61966-2-1 opto-electronic transfer (matches coloring)."""

    lin = np.asarray(image, dtype=np.float64)
    srgb = np.empty_like(lin)
    mask = lin <= 0.0031308
    srgb[mask] = 12.92 * lin[mask]
    srgb[~mask] = 1.055 * np.power(lin[~mask], 1.0 / 2.4) - 0.055
    return srgb


_DITHER_M1 = np.uint64(0x9E3779B97F4A7C15)
_DITHER_M2 = np.uint64(0xC2B2AE3D27D4EB4F)


def _dither_offset(h: int, w: int) -> np.ndarray:
    """Deterministic triangular (TPDF) 1-LSB dither in sRGB units, shape (H, W, 1).

    A stateless hash of ``(y, x)`` produces two independent uniform samples in
    ``[-0.5, 0.5]`` whose sum is triangular in ``[-1, 1]`` LSB.  Byte-identical
    across runs and platforms; same spatial pattern on every channel.
    """
    y = np.arange(h, dtype=np.uint64)[:, None]
    x = np.arange(w, dtype=np.uint64)[None, :]
    with np.errstate(over="ignore"):
        a = (x + np.uint64(1)) * _DITHER_M1
        a = (a ^ y) * _DITHER_M2
        a ^= a >> np.uint64(29)
        b = (y + np.uint64(1)) * _DITHER_M2
        b = (b ^ x) * _DITHER_M1
        b ^= b >> np.uint64(29)
        u1 = (a >> np.uint64(11)).astype(np.float64) * (1.0 / 9007199254740992.0)
        u2 = (b >> np.uint64(11)).astype(np.float64) * (1.0 / 9007199254740992.0)
    return ((u1 + u2) - 1.0)[:, :, None]  # [-1, 1] LSB


def png16_bytes(
    image: np.ndarray,
    metadata: dict[str, str] | None = None,
    *,
    exposure: float = 1.0,
    gamma: float = 1.0,
) -> bytes:
    """Encode a linear float32 RGB image in [0, 1] as a 16-bit sRGB PNG.

    Tone pipeline: ``linear *= exposure`` -> clamp to ``[0, 1]`` -> optional
    gamma curve ``linear ** (1 / gamma)`` (gamma > 1 brightens midtones,
    gamma == 1.0 is off) -> sRGB encode -> 1-LSB deterministic TPDF dither ->
    round to uint16.  ``exposure`` and ``gamma`` must be finite and positive.
    """
    exp = float(exposure)
    gam = float(gamma)
    if not (math.isfinite(exp) and exp > 0.0):
        raise ValueError(f"exposure must be finite and > 0, got {exposure!r}")
    if not (math.isfinite(gam) and gam > 0.0):
        raise ValueError(f"gamma must be finite and > 0, got {gamma!r}")
    img = np.asarray(image, dtype=np.float32)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"expected (H, W, 3) image, got shape {img.shape}")
    lin = img.astype(np.float64) * exp
    np.clip(lin, 0.0, 1.0, out=lin)
    if gam != 1.0:
        np.power(lin, 1.0 / gam, out=lin)
    srgb = np.clip(_linear_to_srgb(lin), 0.0, 1.0)
    h, w = srgb.shape[:2]
    dithered = srgb * 65535.0 + _dither_offset(h, w)
    quant = np.clip(np.rint(dithered), 0.0, 65535.0).astype(np.uint16)
    return encode_png16(quant, metadata)


def write_png16(
    image: np.ndarray,
    path: str,
    metadata: dict[str, str] | None = None,
    *,
    exposure: float = 1.0,
    gamma: float = 1.0,
) -> None:
    """Write :func:`png16_bytes` of ``image`` to ``path``."""
    data = png16_bytes(image, metadata, exposure=exposure, gamma=gamma)
    _makedirs(path)
    with open(path, "wb") as f:
        f.write(data)


def write_exr(
    image: np.ndarray, path: str, metadata: dict[str, str] | None = None
) -> None:
    """Write a linear float RGB image as EXR (scene-referred, no tone mapping)."""
    try:
        import OpenEXR
    except ImportError:
        raise OutputError(
            "exr extra not installed — install with: uv sync --extra exr "
            "(or pip install OpenEXR)"
        ) from None
    import numpy as _np

    img = _np.ascontiguousarray(image, dtype=_np.float32)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"expected (H, W, 3) image, got shape {img.shape}")
    h, w = img.shape[:2]
    # The OpenEXR Python header only accepts known attribute names; arbitrary
    # metadata dicts are therefore not embedded in EXR (PNG tEXt covers that).
    header = OpenEXR.Header(w, h)
    _makedirs(path)
    out = OpenEXR.OutputFile(path, header)
    try:
        out.writePixels(
            {
                "R": _np.ascontiguousarray(img[:, :, 0]),
                "G": _np.ascontiguousarray(img[:, :, 1]),
                "B": _np.ascontiguousarray(img[:, :, 2]),
            }
        )
    finally:
        out.close()


def _makedirs(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def write(req: RenderRequest, result: "RenderResult") -> str:
    """Dispatch on ``req.output.format``; returns the written path."""
    path = req.output.path
    metadata = dict(req.output.metadata)
    fmt = OutputFormat(req.output.format)
    if fmt is OutputFormat.PNG16:
        write_png16(
            result.image,
            path,
            metadata,
            exposure=req.color.exposure,
            gamma=req.color.gamma,
        )
    elif fmt is OutputFormat.EXR:
        write_exr(result.image, path, metadata)
    else:  # pragma: no cover - enum is closed
        raise OutputError(f"unsupported output format: {req.output.format!r}")
    return path
