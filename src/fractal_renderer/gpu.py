"""NVIDIA GPU backend (optional extra ``cuda``).

There is no second copy of the math: the GPU runs the same per-pixel functions
as the CPU, compiled for CUDA by numba-cuda.  :func:`iterate` and
:func:`colorize` stand in for the CPU's parallel loops and take the same
arguments; they run the CPU loop unless :func:`use` selected the GPU.

Iteration is float64 on both devices.  The GPU fuses multiply-adds, so results
differ from the CPU in the last bits, which only pixels on chaotic orbits
amplify into a different escape count.

Work goes to the device in bounded batches and every buffer is released
afterwards, because the card may be shared.

Always on the CPU: reference orbits and skip tables, double-double Newton,
zooms past 1e280, and the processes of a worker pool.
"""

from __future__ import annotations

import functools
import importlib.util
import inspect
import sys
from typing import Callable

import numpy as np

__all__ = ["DEVICES", "GpuError", "use", "iterate", "colorize"]

DEVICES = ("cpu", "gpu", "auto")

# Samples on the device at a time: about 50 MB with every statistic of a lit
# look, and short enough kernels to let other users of the card in.
_BATCH = 1 << 19
_BLOCK = 128  # threads per block

# What ``auto`` sends to the GPU, from timings on a busy A10 against 30 busy
# cores.  Smaller jobs do not make up for the launch, and the direct kernels of
# shallow views gain too little to count on.
_AUTO_ITERATE = 1 << 16  # samples of a delta iteration
_AUTO_COLORIZE = 1 << 20  # samples

_POSITIONS = {"dc_r", "dc_i", "cr", "ci"}
_STATS = {"it", "smooth", "stripe", "trap", "de", "nx", "ny", "iavg", "zre", "zim"}

_device = "cpu"


class GpuError(RuntimeError):
    """The GPU was asked for but cannot be used."""


def use(device: str) -> None:
    """Select ``cpu``, ``gpu`` or ``auto`` for this process.

    ``gpu`` raises :class:`GpuError` when the GPU is unusable, now or later.
    ``auto`` uses it only for work that is faster there; if that fails it prints
    one message and carries on with the CPU.
    """
    global _device
    if device not in DEVICES:
        raise ValueError(f"unknown device {device!r} (expected one of {', '.join(DEVICES)})")
    _device = device
    if device == "gpu":
        try:
            _selected(True)
        except GpuError:
            _device = "cpu"
            raise


def _selected(worthwhile: bool) -> bool:
    if _device == "cpu" or (_device == "auto" and not worthwhile):
        return False
    try:
        _kernels()
    except Exception as e:  # a broken driver or toolkit fails in many ways
        _give_up(e)
        return False
    return True


def _give_up(error: Exception) -> None:
    """Raise for ``gpu``; for ``auto`` say so and stay on the CPU from here on."""
    global _device
    reason = str(error).strip().splitlines()[0] if str(error).strip() else repr(error)
    if "OUT_OF_MEMORY" in reason:
        reason = "not enough free GPU memory"
    if _device == "gpu":
        raise GpuError(f"GPU unusable: {reason}") from error
    if _device == "cpu":  # another thread was faster
        return
    _device = "cpu"
    print(f"GPU unusable, continuing on the CPU: {reason}", file=sys.stderr)


@functools.cache
def _kernels() -> dict:
    if importlib.util.find_spec("numba_cuda") is None:
        raise GpuError("numba-cuda is not installed (pip install 'fractal-renderer[cuda]')")
    from numba import cuda

    if not cuda.is_available():
        raise GpuError("no CUDA device or driver found")
    cuda.current_context()  # needs a few hundred MB, so it may fail on a full card
    aliased = not hasattr(np, "row_stack")
    if aliased:  # numba-cuda 0.30 still looks up the alias NumPy 2.5 removed
        np.row_stack = np.vstack
    try:
        import numba.cuda.np.arrayobj  # noqa: F401
    finally:
        if aliased:
            del np.row_stack
    from numba.cuda.core import config

    config.CUDA_LOW_OCCUPANCY_WARNINGS = 0  # the last batch of an image is small
    from .gpu_kernels import build

    return build()


def _launch(pixel, n: int, args: tuple) -> None:
    _kernels()[pixel][(n + _BLOCK - 1) // _BLOCK, _BLOCK](n, args)


def _on_device(worthwhile: bool, run: Callable[[], None], fallback: Callable[[], None]) -> None:
    if _selected(worthwhile):
        from numba import cuda
        from numba.cuda.cudadrv.driver import CudaAPIError

        try:
            run()
            return
        except CudaAPIError as e:
            _give_up(e)
        finally:
            cuda.current_context().deallocations.clear()  # numba would keep them around
    fallback()


@functools.cache
def _parameters(pixel) -> list[str]:
    return list(inspect.signature(pixel.py_func).parameters)


def iterate(core, pixel, *args) -> None:
    """``core(*args)``, or on the GPU ``pixel(i, ring, *args)`` for every sample.

    Statistics a pixel leaves alone come back as NaN.
    """
    names = _parameters(pixel)[2:]
    n = args[names.index("it")].size
    worthwhile = "zr_ref" in names and n >= _AUTO_ITERATE
    _on_device(worthwhile, lambda: _iterate(pixel, names, n, args), lambda: core(*args))


def _iterate(pixel, names: list[str], n: int, args: tuple) -> None:
    from numba import cuda

    size = max(1, min(n, _BATCH))
    buffers = []
    for name, a in zip(names, args):
        if isinstance(a, np.ndarray):
            if name in _POSITIONS or (name in _STATS and a.size):
                a = cuda.device_array(size, a.dtype)
            else:
                a = cuda.to_device(a)
        buffers.append(a)
    for lo in range(0, n, size):
        m = min(size, n - lo)
        batch = list(buffers)
        for k, (name, a) in enumerate(zip(names, args)):
            if name in _POSITIONS:
                batch[k] = cuda.to_device(a[lo : lo + m], to=buffers[k][:m])
            elif name in _STATS and a.size:
                batch[k] = buffers[k][:m]
                cuda.driver.device_memset(batch[k], 0xFF, m * a.itemsize)  # NaN
        _launch(pixel, m, tuple(batch))
        for name, a, b in zip(names, args, batch):
            if name in _STATS and a.size:
                b.copy_to_host(a[lo : lo + m])


def colorize(core, pixel, tw: int, aa: int, *args) -> None:
    """``core(tw, aa, ...)``, or on the GPU ``pixel(i, tw, aa, ...)`` for every pixel."""
    worthwhile = args[-1].shape[0] * tw * aa * aa >= _AUTO_COLORIZE
    _on_device(
        worthwhile, lambda: _colorize(pixel, tw, aa, *args), lambda: core(tw, aa, *args)
    )


def _colorize(pixel, tw: int, aa: int, origin: int, stride: int, *args) -> None:
    from numba import cuda

    names = _parameters(pixel)[5:]
    out = args[-1]
    per_row = aa * stride
    rows = max(1, _BATCH // per_row)
    shared = [
        cuda.to_device(a) if isinstance(a, np.ndarray) and name not in _STATS | {"out"} else a
        for name, a in zip(names, args)
    ]
    image = cuda.device_array((min(rows, out.shape[0]), tw, 3), np.float32)
    for y in range(0, out.shape[0], rows):
        h = min(rows, out.shape[0] - y)
        batch = list(shared)
        batch[-1] = image[:h]
        part = slice(origin + y * per_row, origin + (y + h) * per_row)
        for k, name in enumerate(names):
            if name in _STATS:
                a = args[k][part]
                # Single precision saves transfer time.  Not for the smooth
                # count, whose digits are the color at 1e6 iterations, nor for
                # distances, which can be smaller than it represents.
                if name not in ("it", "smooth", "de"):
                    a = a.astype(np.float32)
                batch[k] = cuda.to_device(a)
        _launch(pixel, h * tw, (tw, aa, 0, stride, *batch))
        batch[-1].copy_to_host(out[y : y + h])
