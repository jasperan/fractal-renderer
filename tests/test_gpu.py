"""GPU backend: agreement with the CPU, device choice and fallback."""

import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest
from typer.testing import CliRunner

from fractal_renderer import gpu
from fractal_renderer.cli import app
from fractal_renderer.coloring import colorize_tile, linear_to_srgb
from fractal_renderer.config import (
    ColorConfig,
    ColorMode,
    Formula,
    InteriorMode,
    KernelConfig,
    RenderConfig,
    RenderRequest,
    ViewConfig,
)
from fractal_renderer.looks import apply_look
from fractal_renderer.perturbation import perturbation_grid
from fractal_renderer.render import _SampleGrid, render


@pytest.fixture(autouse=True)
def _back_to_cpu():
    yield
    gpu.use("cpu")


@pytest.fixture(scope="module")
def cuda():
    try:
        gpu.use("gpu")
    except gpu.GpuError as e:
        pytest.skip(str(e))
    gpu.use("cpu")


STAR = ViewConfig(
    "-0.743646014257429328329836394547710241332698591",
    "0.131822897070354663990499835762364086598059319",
    "2.1685059e16", 22500,
)
MANDALA = ViewConfig(
    "-0.775703062747833951318409602983307505595524930544640054268219147729338992",
    "0.136421224779294749875677621581253652662762381041643480634169144085467020",
    "6.8704976e40", 58620,
)
JULIA = KernelConfig(Formula.JULIA, "-0.8", "0.156")
SHIP = KernelConfig(Formula.BURNING_SHIP)
LIT = apply_look(ColorConfig(), "porcelain")

VIEWS = {
    "shallow": (KernelConfig(), ViewConfig("-0.68", "0", 0.95, 1000), LIT),
    "1e16": (KernelConfig(), STAR, LIT),
    "mandala-1e40": (KernelConfig(), MANDALA, LIT),
    "julia": (JULIA, ViewConfig("0", "0", 1.32, 1000), LIT),
    "julia-deep": (JULIA, ViewConfig("0.0012", "0.0034", "1e9", 3000), LIT),
    "cubic-deep": (
        KernelConfig(power=3), ViewConfig(
            "0.3406250193166066401943942", "1.271229878418706239135613", "1e8", 3000,
        ), LIT,
    ),
    "ship": (SHIP, ViewConfig("-1.762", "-0.033", 24, 500), LIT),
    "newton": (
        KernelConfig(Formula.NEWTON, power=3), ViewConfig("0", "0", 0.8, 100), LIT,
    ),
    "stripe": (KernelConfig(), STAR, ColorConfig(mode=ColorMode.STRIPE_AVERAGE)),
    "trap": (KernelConfig(), STAR, ColorConfig(mode=ColorMode.ORBIT_TRAP)),
    "distance": (KernelConfig(), STAR, apply_look(ColorConfig(), "gilded")),
    "plain": (
        KernelConfig(), ViewConfig("-0.68", "0", 0.95, 1000),
        ColorConfig(mode=ColorMode.PLAIN_ITERATION, interior_mode=InteriorMode.AVERAGE_Z),
    ),
}


def _request(name: str, width: int = 96, height: int = 54) -> RenderRequest:
    kernel, view, color = VIEWS[name]
    return RenderRequest(
        kernel=kernel, view=view, color=color,
        render=RenderConfig(width=width, height=height, aa_samples=2),
    )


def _srgb8(image: np.ndarray) -> np.ndarray:
    return np.vectorize(linear_to_srgb)(image.astype(np.float64)) * 255.0


@pytest.mark.parametrize("name", VIEWS)
def test_images_match(cuda, name):
    req = _request(name)
    want = render(req).image
    gpu.use("gpu")
    got = render(req).image
    off = np.abs(_srgb8(got) - _srgb8(want)).max(axis=2) > 1.0
    # Rounding decides where chaotic orbits escape, on the CPU as well: moving
    # every sample by one ulp changes as many pixels.
    assert off.mean() < 0.01


@pytest.mark.parametrize("name", ["1e16", "mandala-1e40", "julia-deep", "cubic-deep"])
def test_statistics_match(cuda, name, monkeypatch):
    req = _request(name)
    cr, ci = _SampleGrid(req).tile_coords(0, 96, 0, 54, deltas=True)
    wanted = {"smooth", "de", "nx", "ny", "stripe", "interior_avg"}
    want = perturbation_grid(req, cr, ci, wanted)
    gpu.use("gpu")
    monkeypatch.setattr(gpu, "_BATCH", 5000)  # several batches, the last one partial
    got = perturbation_grid(req, cr, ci, wanted)
    same = got["iterations"] == want["iterations"]
    assert same.mean() > 0.99
    assert (want["iterations"] > 0).any()
    for key in wanted:
        a, b = got[key][same], want[key][same]
        assert np.array_equal(np.isnan(a), np.isnan(b)), key
        close = np.isclose(a, b, rtol=1e-4, atol=1e-4, equal_nan=True)
        assert close.mean() > 0.99, key


@pytest.mark.parametrize("aa", [1, 2])
def test_coloring_matches_on_equal_statistics(cuda, aa, monkeypatch):
    """Large counts and tiny distances, where single precision would show."""
    rng = np.random.default_rng(3)
    h, w = 60, 80
    angle = rng.uniform(0.0, 6.28, (h, w))
    smooth = rng.uniform(1e6, 1.001e6, (h, w))
    stats = {
        "iterations": smooth.astype(np.int32), "smooth": smooth,
        "de": 10.0 ** rng.uniform(-60.0, 3.0, (h, w)),
        "nx": np.cos(angle), "ny": np.sin(angle),
    }
    stats["iterations"][:5] = -1
    color = replace(LIT, iteration_scale="linear", palette_filter=1.0)
    tile = (stats, color, 60 // aa, 40 // aa, aa)
    want = colorize_tile(*tile, window=(11, 3))
    gpu.use("gpu")
    monkeypatch.setattr(gpu, "_BATCH", 1000)
    got = colorize_tile(*tile, window=(11, 3))
    assert np.abs(_srgb8(got) - _srgb8(want)).max() < 1.0


def test_window_equals_crop():
    rng = np.random.default_rng(4)
    stats = {"iterations": np.ones((30, 40), np.int32), "smooth": rng.uniform(1, 90, (30, 40))}
    crop = {k: a[4:24, 7:37].ravel() for k, a in stats.items()}
    color = ColorConfig()
    assert np.array_equal(
        colorize_tile(stats, color, 15, 10, 2, window=(7, 4)), colorize_tile(crop, color, 15, 10, 2)
    )


def _fail(message: str):
    def kernels():
        raise RuntimeError(message)

    return kernels


def test_auto_falls_back_once(monkeypatch, capsys):
    want = render(_request("1e16")).image
    monkeypatch.setattr(gpu, "_kernels", _fail("Call to cuMemAlloc: CUDA_ERROR_OUT_OF_MEMORY"))
    monkeypatch.setattr(gpu, "_AUTO_ITERATE", 1)
    monkeypatch.setattr(gpu, "_AUTO_COLORIZE", 1)
    gpu.use("auto")
    assert np.array_equal(render(_request("1e16")).image, want)
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "not enough free GPU memory" in err


def test_out_of_memory_midway(cuda, monkeypatch, capsys):
    """A failure after some batches must not leave a mixed result."""
    from numba.cuda.cudadrv.driver import CudaAPIError

    req = _request("1e16")
    want = render(req).image
    launch, calls = gpu._launch, []

    def flaky(*args):
        calls.append(1)
        if len(calls) == 3:
            raise CudaAPIError(2, "CUDA_ERROR_OUT_OF_MEMORY")
        launch(*args)

    monkeypatch.setattr(gpu, "_launch", flaky)
    monkeypatch.setattr(gpu, "_BATCH", 5000)
    monkeypatch.setattr(gpu, "_AUTO_ITERATE", 10000)  # not the histogram pass
    gpu.use("auto")
    assert np.array_equal(render(req).image, want)
    assert "not enough free GPU memory" in capsys.readouterr().err

    calls.clear()
    gpu.use("gpu")
    with pytest.raises(gpu.GpuError, match="not enough free GPU memory"):
        render(req)


def test_gpu_fails_loudly(monkeypatch, tmp_path):
    monkeypatch.setattr(gpu, "_kernels", _fail("no CUDA device or driver found"))
    out = tmp_path / "x.png"
    result = CliRunner().invoke(app, ["render", "--device", "gpu", "--output", str(out)])
    assert result.exit_code == 2 and "no CUDA device" in result.output
    assert not out.exists()


def test_cpu_never_loads_cuda():
    code = (
        "import sys, fractal_renderer.cli, fractal_renderer.film; from fractal_renderer import gpu;"
        "gpu.use('cpu'); gpu.use('auto');"
        "assert not any(m.startswith('numba_cuda') for m in sys.modules)"
    )
    done = subprocess.run([sys.executable, "-W", "error", "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
