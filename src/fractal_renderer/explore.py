"""Interactive viewer: a loopback web server around the renderer.

The browser never does deep arithmetic.  It sends the last view the server
confirmed, as decimal strings, plus how far the user has moved since: a pan in
fractions of the frame and a zoom factor.  The server applies the move at full
precision, answers with the new view at once, and then streams pictures of it:
coarse, full resolution, antialiased.

Only the newest view matters.  Work is cut into strips of about a tenth of a
second, and a view that has been superseded stops at the next strip, so nothing
queues up behind the user.
"""

from __future__ import annotations

import io
import json
import re
import select
import socket
import threading
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from typing import Any, Callable, Iterator

import mpmath
import numpy as np
from PIL import Image

from .cli import ConfigError, _dump_config_toml, build_request
from .coloring import colorize_tile, equalizing_lut, linear_to_srgb, needed_stats
from .config import Formula, IterationScale, KernelConfig, RenderRequest, ViewConfig
from .film import _encode_srgb16
from .locate import LocateError, find_minibrot
from .looks import DEFAULT_LOOK, LOOKS
from .output import png16_bytes
from .palettes import get_palette, sample
from .perturbation import ReferenceOrbit, perturbation_grid, perturbation_orbit
from .precision import coordinate_precision, offset_unit, to_mpf, to_mpf_at
from .render import (
    _HISTOGRAM_EDGE,
    _SampleGrid,
    _engine_for,
    _iterate_region,
    _tier_dims,
    effective_iterations,
)

__all__ = ["Engine", "ExploreServer", "serve"]

MAX_VIEW_PIXELS = 4_000_000  # the full tier keeps its iteration data in memory
MAX_PNG_PIXELS = 16_000_000
MAX_EDGE = 8192
# One reference orbit is a single uninterruptible step and must stay short.
MAX_ITERATIONS = 200_000
MAX_ZOOM_LOG = MAX_ITERATIONS // 500  # the automatic budget is 500 per decade
MAX_POWER = 32
MAX_PERIOD = 50_000
MIN_ZOOM = 0.01
MAX_BODY = 64 * 1024

_VIEW_AA = 2
_PNG_AA = 2
_STRIP_SECONDS = 0.1
# Show a half-resolution picture first when the full one takes longer than this.
_PATIENCE = 1.0
# A reference orbit serves views up to this many frame heights away...
_REFERENCE_REACH = 4.0
# ...and this much deeper than the one it was made for.
_REFERENCE_HEADROOM = 1e8

# Exponents are bounded because parsing 1e999999999 would build that integer.
_NUMBER = re.compile(r"[+-]?(\d{1,4000}(\.\d{0,4000})?|\.\d{1,4000})([eE][+-]?\d{1,4})?")
_FIELDS = {
    "formula": ("kernel", "formula"),
    "power": ("kernel", "power"),
    "c_re": ("kernel", "c_re"),
    "c_im": ("kernel", "c_im"),
    "center_re": ("view", "center_re"),
    "center_im": ("view", "center_im"),
    "zoom": ("view", "zoom"),
    "iterations": ("view", "iterations"),
    "look": ("color", "look"),
    "light_azimuth": ("color", "light_azimuth"),
    "light_elevation": ("color", "light_elevation"),
    "width": ("render", "width"),
    "height": ("render", "height"),
}
_DECIMALS = {"c_re", "c_im", "center_re", "center_im", "zoom"}
_MOVES = {"dx": 0.0, "dy": 0.0, "factor": 1.0}


class Superseded(Exception):
    """The picture being made is no longer wanted."""


# ---------------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------------


def _finite(name: str, value: Any, limit: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not abs(value) <= limit:
        raise ConfigError(f"{name}: expected a number up to {limit:g}, got {value!r}")
    return float(value)


def resolve(params: Any, toml: str | None, aa: int, max_pixels: int) -> RenderRequest:
    """Validated request for browser parameters, with the pending move applied."""
    if not isinstance(params, dict):
        raise ConfigError("expected an object of parameters")
    overrides: dict[tuple[str, str], Any] = {
        ("render", "aa_samples"): aa,
        ("render", "workers"): 0,
        ("render", "progressive"): False,
    }
    moves = dict(_MOVES)
    for name, value in params.items():
        if name in _MOVES:
            moves[name] = _finite(name, value, 1e12)
            continue
        if name not in _FIELDS:
            raise ConfigError(f"{name}: unknown parameter")
        if name in _DECIMALS and not (isinstance(value, str) and _NUMBER.fullmatch(value)):
            raise ConfigError(f"{name}: expected a decimal number, got {str(value)[:40]!r}")
        if name == "look" and not isinstance(value, str):
            raise ConfigError("look: expected a name")
        if name == "look" and not value:
            continue  # the parameter file's own colors
        if name.startswith("light_"):
            value = _finite(name, value, 1e6)
        overrides[_FIELDS[name]] = value
    req = build_request(toml, overrides)

    for name, value in (
        ("center_re", req.view.center_re), ("center_im", req.view.center_im),
        ("c_re", req.kernel.c_re), ("c_im", req.kernel.c_im),
    ):
        if not abs(to_mpf(value)) <= 1e6:
            raise ConfigError(f"{name}: must be within 1e6 of 0")
    if req.kernel.power > MAX_POWER:
        raise ConfigError(f"power: must be <= {MAX_POWER}, got {req.kernel.power}")
    width, height = req.render.width, req.render.height
    if max(width, height) > MAX_EDGE or width * height > max_pixels:
        raise ConfigError(f"size: {width}x{height} is more than {max_pixels} pixels")
    if not moves["factor"] > 0:
        raise ConfigError(f"factor: must be > 0, got {moves['factor']}")
    if req.view.iterations > MAX_ITERATIONS:
        raise ConfigError(f"iterations: must be <= {MAX_ITERATIONS}, got {req.view.iterations}")
    _check_depth(req.view)
    req = replace(req, view=move(req.view, width / height, **moves))
    _check_depth(req.view)
    return req


def _check_depth(view: ViewConfig) -> None:
    zoom = to_mpf(view.zoom)
    if zoom < MIN_ZOOM:
        raise ConfigError(f"zoom: must be >= {MIN_ZOOM}")
    if zoom > mpmath.mpf(10) ** MAX_ZOOM_LOG:
        raise ConfigError(f"zoom: the explorer stops at 1e{MAX_ZOOM_LOG}")


def move(view: ViewConfig, aspect: float, dx: float, dy: float, factor: float) -> ViewConfig:
    """Shift by fractions of the frame (right, down), then zoom about the new center."""
    if factor != 1.0:
        zoom = mpmath.nstr(to_mpf(view.zoom) * factor, 17)
    else:
        zoom = view.zoom
    if dx == dy == 0.0:
        return replace(view, zoom=zoom)
    # Enough decimals to place a pixel to within a millionth of its size.
    places = max(0, int(mpmath.ceil(mpmath.log10(to_mpf(zoom))))) + 9
    digits = coordinate_precision(view) + places
    with mpmath.workdps(digits):
        frame = mpmath.mpf(3) / to_mpf(view.zoom)
        re_ = to_mpf_at(view.center_re, digits) + frame * aspect * dx
        im = to_mpf_at(view.center_im, digits) - frame * dy
        return replace(view, center_re=_decimal(re_, places), center_im=_decimal(im, places), zoom=zoom)


def _decimal(v: mpmath.mpf, places: int) -> str:
    """Plain decimal with at most ``places`` decimals."""
    n = int(mpmath.nint(v * mpmath.mpf(10) ** places))
    digits = str(abs(n)).rjust(places + 1, "0")
    text = f"{digits[:-places]}.{digits[-places:]}".rstrip("0").rstrip(".")
    return f"-{text}" if n < 0 else text


def describe(req: RenderRequest) -> dict:
    """What the browser needs to show and to send back."""
    return {
        "formula": Formula(req.kernel.formula).value,
        "power": req.kernel.power,
        "c_re": str(req.kernel.c_re),
        "c_im": str(req.kernel.c_im),
        "center_re": str(req.view.center_re),
        "center_im": str(req.view.center_im),
        "zoom": str(req.view.zoom),
        "iterations": req.view.iterations,
        "effective_iterations": effective_iterations(req),
        "light_azimuth": req.color.light_azimuth,
        "light_elevation": req.color.light_elevation,
    }


def locate_minibrot(params: Any, toml: str | None) -> dict:
    """The view framing the lowest-period minibrot in the view ``params`` describe."""
    req = resolve(params, toml, 1, MAX_VIEW_PIXELS)
    if Formula(req.kernel.formula) is not Formula.MANDELBROT or req.kernel.power != 2:
        raise ConfigError("minibrots can only be found in the Mandelbrot set of power 2")
    mini = find_minibrot(
        str(req.view.center_re), str(req.view.center_im), str(req.view.zoom), MAX_PERIOD
    )
    found = replace(
        req.view, center_re=mini.center_re, center_im=mini.center_im, zoom=mini.zoom_for(),
        # The same budget as `fractal-renderer locate`.
        iterations=min(MAX_ITERATIONS, max(5000, 60 * mini.period)),
    )
    _check_depth(found)
    return {"period": mini.period, "view": describe(replace(req, view=found))}


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Reference:
    """A reference orbit and the center, depth and budget it was made for."""

    kernel: KernelConfig
    view: ViewConfig
    orbit: ReferenceOrbit

    def offset(self, req: RenderRequest) -> tuple[float, float] | None:
        """Center of ``req`` seen from here, in offset units; None if out of reach."""
        zoom = to_mpf(req.view.zoom)
        if (
            req.kernel != self.kernel
            or req.view.iterations > self.view.iterations
            or zoom > to_mpf(self.view.zoom)
        ):
            return None
        digits = max(coordinate_precision(req.view), coordinate_precision(self.view)) + 5
        with mpmath.workdps(digits):
            x = to_mpf_at(req.view.center_re, digits) - to_mpf_at(self.view.center_re, digits)
            y = to_mpf_at(req.view.center_im, digits) - to_mpf_at(self.view.center_im, digits)
            if mpmath.hypot(x, y) * zoom > 3 * _REFERENCE_REACH:
                return None
            unit = mpmath.ldexp(1, -offset_unit(zoom))
            return float(x * unit), float(y * unit)


class Engine:
    """Renders views and saves, one strip at a time.

    Every request handler runs in its own thread, but mpmath's precision is
    global and numba's thread pool is shared, so a single worker thread makes
    all calls into either.
    """

    def __init__(self) -> None:
        self._worker = ThreadPoolExecutor(1)
        self._cond = threading.Condition()
        self._newest = 0
        self._active = 0
        self._saving = threading.Lock()
        self._reference: _Reference | None = None
        # Iteration data of the last view: new colors need no iterating.
        self._cache: tuple[tuple, dict[str, dict[str, np.ndarray]], float] = ((), {}, 0.0)
        self.strips = 0  # work done so far

    def run(self, fn: Callable, *args) -> Any:
        return self._worker.submit(fn, *args).result()

    def close(self) -> None:
        self._worker.shutdown(cancel_futures=True)

    # -- scheduling ---------------------------------------------------------

    def begin(self) -> int:
        """Register interactive work: older views stop, saves pause."""
        with self._cond:
            self._newest += 1
            self._active += 1
            return self._newest

    def end(self) -> None:
        with self._cond:
            self._active -= 1
            self._cond.notify_all()

    def is_newest(self, ticket: int) -> bool:
        return ticket == self._newest

    # -- iteration ----------------------------------------------------------

    def _iterate(
        self, req: RenderRequest, y0: int, y1: int, wanted: set[str]
    ) -> dict[str, np.ndarray]:
        """Rows ``y0:y1`` of ``req``; runs on the worker."""
        self.strips += 1
        width = req.render.width
        if _engine_for(req) != "perturbation" or Formula(req.kernel.formula) is Formula.NEWTON:
            return _iterate_region(req, 0, y0, width, y1, wanted)
        grid = _SampleGrid(req)  # raises for views beyond the engine's reach
        offset = self._reference.offset(req) if self._reference else None
        if offset is None:
            self._reference = self._make_reference(req)
            offset = (0.0, 0.0)
        reference = self._reference
        if offset == (0.0, 0.0):
            return _iterate_region(req, 0, y0, width, y1, wanted, reference.orbit)
        cr, ci = grid.tile_coords(0, width, y0, y1, deltas=True)
        anchored = replace(
            req.view, center_re=reference.view.center_re, center_im=reference.view.center_im
        )
        return perturbation_grid(
            replace(req, view=anchored), cr + offset[0], ci + offset[1], wanted, reference.orbit
        )

    @staticmethod
    def _make_reference(req: RenderRequest) -> _Reference:
        deeper = replace(
            req, view=replace(req.view, zoom=mpmath.nstr(to_mpf(req.view.zoom) * _REFERENCE_HEADROOM, 17))
        )
        view = replace(deeper.view, iterations=effective_iterations(deeper))
        return _Reference(req.kernel, view, perturbation_orbit(replace(req, view=view)))

    def _strips(
        self, req: RenderRequest, wanted: set[str], rate: float, check: Callable[[], None]
    ) -> Iterator[tuple[int, int, dict[str, np.ndarray]]]:
        """Iterate ``req`` in strips sized to take about ``_STRIP_SECONDS`` each."""
        height = req.render.height
        per_row = req.render.width * req.render.aa_samples**2
        rows = max(1, int(rate * _STRIP_SECONDS / per_row))
        y0 = 0
        while y0 < height:
            check()
            y1 = min(height, y0 + rows)
            began = time.perf_counter()
            stats = self.run(self._iterate, req, y0, y1, wanted)
            yield y0, y1, stats
            speed = _STRIP_SECONDS / (time.perf_counter() - began)
            rows = max(1, round((y1 - y0) * min(max(speed, 0.25), 4.0)))
            y0 = y1

    def _color(
        self, req: RenderRequest, stats: dict[str, np.ndarray], rows: int, lut: np.ndarray | None
    ) -> np.ndarray:
        kernel = req.kernel
        degree = 2 if Formula(kernel.formula) is Formula.BURNING_SHIP else kernel.power
        return self.run(
            lambda: colorize_tile(
                stats, req.color, req.render.width, rows, req.render.aa_samples, power=degree,
                px_unit=req.render.height / 1080.0, lut=lut,
            )
        )

    def _measure(self, req: RenderRequest, wanted: set[str], check: Callable[[], None]):
        """Iteration data of the coarse pass, and its speed in samples per second."""
        small = _coarse(req)
        check()
        if _engine_for(req) == "perturbation":
            # Makes the reference orbit, which must not count towards the speed.
            self.run(self._iterate, small, 0, 1, wanted)
            check()
        began = time.perf_counter()
        stats = self.run(self._iterate, small, 0, small.render.height, wanted)
        rate = small.render.width * small.render.height / (time.perf_counter() - began)
        return stats, rate

    @staticmethod
    def _lut(req: RenderRequest, stats: dict[str, np.ndarray]) -> np.ndarray | None:
        if IterationScale(req.color.iteration_scale) is not IterationScale.EQUALIZE:
            return None
        return equalizing_lut(stats["smooth"])

    def _full(
        self, req: RenderRequest, wanted: set[str], rate: float, check: Callable[[], None]
    ) -> dict[str, np.ndarray]:
        parts = [stats for _, _, stats in self._strips(req, wanted, rate, check)]
        return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}

    def _antialiased(
        self, req: RenderRequest, wanted: set[str], lut: np.ndarray | None, rate: float,
        check: Callable[[], None], on_progress: Callable[[float], None] = lambda _: None,
    ) -> np.ndarray:
        width, height = req.render.width, req.render.height
        image = np.empty((height, width, 3), dtype=np.float32)
        for y0, y1, stats in self._strips(req, wanted, rate, check):
            image[y0:y1] = self._color(req, stats, y1 - y0, lut)
            on_progress(y1 / height)
        return image

    # -- products -----------------------------------------------------------

    def pictures(
        self, req: RenderRequest, check: Callable[[], None]
    ) -> Iterator[tuple[str, bytes, int, int]]:
        """``(tier, jpeg, width, height)`` from coarse to antialiased."""
        req = _budgeted(req)
        wanted = needed_stats(req.color)
        single = _resized(req, req.render.width, req.render.height)
        key = (req.kernel, req.view, req.render.width, req.render.height, frozenset(wanted))
        cached, tiers, rate = self._cache
        if cached != key:
            tiers = {}
            tiers["coarse"], rate = self._measure(req, wanted, check)
            self._cache = (key, tiers, rate)
        lut = self._lut(req, tiers["coarse"])
        if "full" not in tiers:
            small = _coarse(req)
            colors = self._color(small, tiers["coarse"], small.render.height, lut)
            yield self._picture("coarse", small, colors)
            pixels = req.render.width * req.render.height
            if pixels / rate > _PATIENCE:
                w, h = _tier_dims(req.render.width, req.render.height, 0.5)
                half = _resized(req, w, h)
                stats = self._full(half, wanted, rate, check)
                yield self._picture("half", half, self._color(half, stats, h, lut))
            tiers["full"] = self._full(single, wanted, rate, check)
        check()
        yield self._picture("full", single, self._color(single, tiers["full"], req.render.height, lut))
        yield self._picture("smooth", req, self._antialiased(req, wanted, lut, rate, check))

    def _picture(self, tier: str, req: RenderRequest, image: np.ndarray) -> tuple[str, bytes, int, int]:
        pixels = np.empty(image.shape, dtype=np.uint16)
        self.run(_encode_srgb16, image, req.color.exposure, req.color.gamma, pixels)
        out = io.BytesIO()
        Image.fromarray((pixels >> 8).astype(np.uint8)).save(out, "JPEG", quality=95, subsampling=0)
        return tier, out.getvalue(), req.render.width, req.render.height

    def png(
        self, req: RenderRequest, check: Callable[[], None], on_progress: Callable[[float], None]
    ) -> bytes:
        """The PNG ``fractal-renderer render`` makes of ``req``; gives way to views."""

        def yielding() -> None:
            with self._cond:
                while self._active:
                    self._cond.wait(0.5)
                    check()
            check()

        if not self._saving.acquire(blocking=False):
            raise ConfigError("another picture is being saved; wait for it to finish")
        try:
            req = _budgeted(req)
            wanted = needed_stats(req.color)
            stats, rate = self._measure(req, wanted, yielding)
            lut = self._lut(req, stats)
            image = self._antialiased(req, wanted, lut, rate, yielding, on_progress)
            return png16_bytes(
                image, dict(req.output.metadata), exposure=req.color.exposure, gamma=req.color.gamma
            )
        finally:
            self._saving.release()


def _resized(req: RenderRequest, width: int, height: int) -> RenderRequest:
    return replace(req, render=replace(req.render, width=width, height=height, aa_samples=1))


def _coarse(req: RenderRequest) -> RenderRequest:
    """The grid the still renderer measures its histogram on, so colors agree."""
    width, height = req.render.width, req.render.height
    scale = _HISTOGRAM_EDGE / max(width, height)
    return _resized(req, max(1, round(width * scale)), max(1, round(height * scale)))


def _budgeted(req: RenderRequest) -> RenderRequest:
    return replace(req, view=replace(req.view, iterations=effective_iterations(req)))


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


def _page(toml: str | None) -> bytes:
    """The viewer with its settings filled in."""

    def bands(palette) -> list[str]:
        pal = get_palette(palette)
        return [
            "#" + "".join(
                f"{round(255 * linear_to_srgb(min(max(c, 0.0), 1.0))):02x}" for c in sample(pal, t)
            )
            for t in (0.1, 0.3, 0.5, 0.7, 0.9)
        ]

    req = build_request(toml, {})
    looks = [
        {"name": name, "bands": bands(look["palette"]), "lit": True,
         "azimuth": look["light_azimuth"], "elevation": look["light_elevation"]}
        for name, look in LOOKS.items()
    ]
    if toml:
        looks.insert(0, {
            "name": "", "bands": bands(req.color.palette), "lit": req.color.relief > 0,
            "azimuth": req.color.light_azimuth, "elevation": req.color.light_elevation,
        })
    settings = {
        "looks": looks,
        "look": "" if toml else DEFAULT_LOOK,
        "start": describe(req) if toml else None,
        "defaults": describe(build_request(None, {})),
        "minZoom": MIN_ZOOM,
        "maxZoomLog": MAX_ZOOM_LOG,
        "maxIterations": MAX_ITERATIONS,
        "maxPower": MAX_POWER,
        "maxPixels": MAX_VIEW_PIXELS,
    }
    html = resources.files(__package__).joinpath("explore.html").read_text("utf-8")
    return html.replace("__SETTINGS__", json.dumps(settings).replace("<", "\\u003c")).encode()


class _Handler(BaseHTTPRequestHandler):
    server: "ExploreServer"
    timeout = 30

    def log_message(self, *args) -> None:
        pass

    def handle(self) -> None:
        try:
            super().handle()
        except (ConnectionError, TimeoutError):
            pass  # the browser moved on

    def _reply(self, status: int, body: bytes, ctype: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self._common_headers()
        self.wfile.write(body)

    def _common_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.end_headers()

    def _fail(self, status: int, message: str) -> None:
        self._reply(status, json.dumps({"error": message}).encode())

    def _allowed(self) -> bool:
        """Refuse other sites: rebound host names and cross-origin requests.

        The port is not checked against ours, so an SSH or editor port forward
        works; an Origin has to match the Host it was sent to exactly.
        """
        host = self.headers.get("Host", "")
        name, _, port = host.partition(":")
        origin = self.headers.get("Origin")
        if name not in ("127.0.0.1", "localhost") or not (port.isdigit() or not port):
            self._fail(403, "this server only answers to 127.0.0.1 and localhost")
        elif origin is not None and origin != f"http://{host}":
            self._fail(403, "cross-origin requests are not allowed")
        else:
            return True
        return False

    def do_GET(self) -> None:
        if not self._allowed():
            return
        if self.path.partition("?")[0] != "/":
            self._fail(404, "not found")
            return
        body = self.server.page
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Frame-Options", "DENY")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
            "img-src data: blob:; connect-src 'self'; base-uri 'none'; form-action 'none'; "
            "frame-ancestors 'none'",
        )
        self._common_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if not self._allowed():
            return
        if self.headers.get("Sec-Fetch-Site", "same-origin") != "same-origin":
            self._fail(403, "cross-origin requests are not allowed")
            return
        action = {
            "/view": self._view, "/minibrot": self._minibrot,
            "/toml": self._toml, "/png": self._png,
        }.get(self.path)
        if action is None:
            self._fail(404, "not found")
            return
        if self.headers.get_content_type() != "application/json":
            self._fail(415, "expected application/json")
            return
        length = self.headers.get("Content-Length", "")
        if not length.isdigit():
            self._fail(411, "expected a Content-Length")
            return
        if int(length) > MAX_BODY:
            self._fail(413, "request too large")
            return
        try:
            params = json.loads(self.rfile.read(int(length)))
        except (ValueError, RecursionError):
            self._fail(400, "invalid JSON")
            return
        try:
            action(params)
        except (ConfigError, LocateError) as e:
            self._fail(400, str(e))

    # -- actions ------------------------------------------------------------

    def _resolve(self, params: Any, aa: int, max_pixels: int) -> RenderRequest:
        return self.server.engine.run(resolve, params, self.server.toml, aa, max_pixels)

    def _start_stream(self) -> None:
        """Records follow: a JSON line, then as many bytes as its ``bytes`` says."""
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self._common_headers()

    def _record(self, head: dict, body: bytes = b"") -> None:
        if body:
            head = head | {"bytes": len(body)}
        self.wfile.write(json.dumps(head).encode() + b"\n" + body)

    def _check_connected(self) -> None:
        if select.select([self.connection], [], [], 0)[0]:
            if not self.connection.recv(1, socket.MSG_PEEK):
                raise Superseded

    def _view(self, params: Any) -> None:
        engine = self.server.engine
        ticket = engine.begin()  # before anything else: frees the worker

        def check() -> None:
            if not engine.is_newest(ticket):
                raise Superseded
            self._check_connected()

        try:
            req = self._resolve(params, _VIEW_AA, MAX_VIEW_PIXELS)
            view = engine.run(describe, req)
            self._start_stream()
            self._record({"view": view})
            try:
                for tier, jpeg, width, height in engine.pictures(req, check):
                    self._record({"tier": tier, "width": width, "height": height}, jpeg)
                self._record({"done": True})
            except Superseded:
                self._record({"done": False})
            except ValueError as e:  # a depth this formula cannot reach
                self._record({"error": str(e)})
        finally:
            engine.end()

    def _minibrot(self, params: Any) -> None:
        engine = self.server.engine
        engine.begin()
        try:
            found = engine.run(locate_minibrot, params, self.server.toml)
        finally:
            engine.end()
        self._reply(200, json.dumps(found).encode())

    def _toml(self, params: Any) -> None:
        req = self._resolve(params, _PNG_AA, MAX_PNG_PIXELS)
        self._reply(200, _dump_config_toml(req).encode(), "application/toml; charset=utf-8")

    def _png(self, params: Any) -> None:
        req = self._resolve(params, _PNG_AA, MAX_PNG_PIXELS)
        self._start_stream()
        try:
            png = self.server.engine.png(
                req, self._check_connected, lambda done: self._record({"progress": round(done, 3)})
            )
            self._record({"done": True}, png)
        except Superseded:
            pass
        except ValueError as e:
            self._record({"error": str(e)})


class ExploreServer(ThreadingHTTPServer):
    """The viewer on 127.0.0.1; ``port`` 0 picks a free one."""

    daemon_threads = True

    def __init__(self, toml: str | None = None, port: int = 0) -> None:
        self.toml = toml
        self.page = _page(toml)  # also validates the file before anything listens
        self.engine = Engine()  # first: a failed bind already calls server_close
        super().__init__(("127.0.0.1", port), _Handler)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/"

    def warm_up(self) -> None:
        """Load the compiled kernels, so the first pan or dive does not wait for them."""
        shallow = build_request(None, {("render", "width"): 16, ("render", "height"): 16})
        deep = replace(shallow, view=replace(shallow.view, center_re="-2", zoom="1e7"))
        for req in (shallow, deep):
            for _ in self.engine.pictures(req, lambda: None):
                pass

    def server_close(self) -> None:
        super().server_close()
        self.engine.close()


def serve(toml: str | None, port: int, open_browser: bool, echo: Callable[[str], None]) -> None:
    """Run the viewer until interrupted."""
    with ExploreServer(toml, port) as server:
        threading.Thread(target=server.warm_up, daemon=True).start()
        echo(f"exploring at {server.url} (Ctrl+C to stop)")
        if open_browser:
            webbrowser.open(server.url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
