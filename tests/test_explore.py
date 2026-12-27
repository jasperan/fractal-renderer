"""The explorer's server, driven over real HTTP on a free port."""

from __future__ import annotations

import http.client
import io
import json
import threading
from contextlib import contextmanager
from decimal import Decimal, localcontext

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from fractal_renderer.cli import app, build_request
from fractal_renderer.explore import MAX_ITERATIONS, ExploreServer
from fractal_renderer.film import _encode_srgb16
from fractal_renderer.output import png16_bytes
from fractal_renderer.render import render

DEEP = {
    "center_re": "-0.775703062747833951318409602983307505595524930544640054268219147729338992",
    "center_im": "0.136421224779294749875677621581253652662762381041643480634169144085467020",
    "zoom": "6.8704976e+40",
    "width": 96,
    "height": 64,
}


@pytest.fixture(scope="module")
def server():
    with ExploreServer() as srv:
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        yield srv
        srv.shutdown()


@contextmanager
def request(server, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=60)
    try:
        data = body if body is None or isinstance(body, bytes) else json.dumps(body).encode()
        conn.request(method, path, data, {"Content-Type": "application/json"} | (headers or {}))
        response = conn.getresponse()
        yield response
        response.close()
    finally:
        conn.close()


def records(response):
    while line := response.readline():
        head = json.loads(line)
        yield head, response.read(head.get("bytes", 0))


def post(server, path, **params):
    with request(server, "POST", path, params) as r:
        body = r.read()
        assert r.status == 200, body
        return body


def view(server, **params):
    """The confirmed view and the pictures by tier."""
    with request(server, "POST", "/view", params) as r:
        assert r.status == 200, r.read()
        found = list(records(r))
    assert found[-1][0] == {"done": True}, found[-1][0]
    tiers = {h["tier"]: pixels(b) for h, b in found if "tier" in h}
    return found[0][0]["view"], tiers


def pixels(jpeg):
    return np.asarray(Image.open(io.BytesIO(jpeg)), float)


def rendered(center_re, center_im, zoom, width, height, **kernel):
    """The still renderer's picture, through the same JPEG as the viewer's."""
    req = build_request(None, {
        ("view", "center_re"): center_re, ("view", "center_im"): center_im, ("view", "zoom"): zoom,
        ("render", "width"): width, ("render", "height"): height, ("render", "aa_samples"): 1,
        **{("kernel", k): v for k, v in kernel.items()},
    })
    out = np.empty((height, width, 3), np.uint16)
    _encode_srgb16(render(req).image, 1.0, 1.0, out)
    jpeg = io.BytesIO()
    Image.fromarray((out >> 8).astype(np.uint8)).save(jpeg, "JPEG", quality=95, subsampling=0)
    return pixels(jpeg.getvalue())


def test_pan_and_zoom_at_1e40_are_exact_and_reuse_the_orbit(server):
    before, _ = view(server, **DEEP)
    orbit = server.engine._reference
    after, tiers = view(server, **DEEP, dx=0.25, dy=-0.125, factor=2.5)

    with localcontext() as ctx:
        ctx.prec = 120
        frame = 3 / Decimal(DEEP["zoom"])
        pixel = frame / 64
        want_re = Decimal(DEEP["center_re"]) + frame * Decimal(96) / 64 / 4
        want_im = Decimal(DEEP["center_im"]) + frame / 8  # dy counts downwards
        assert abs(Decimal(after["center_re"]) - want_re) < pixel / 10**6
        assert abs(Decimal(after["center_im"]) - want_im) < pixel / 10**6
        assert abs(Decimal(after["zoom"]) / Decimal(DEEP["zoom"]) - Decimal("2.5")) < Decimal("1e-9")

        # Undoing the move lands on the same spot.
        size = {"width": 96, "height": 64}
        place = {k: after[k] for k in ("center_re", "center_im", "zoom")}
        back, _ = view(server, **place, **size, dx=-0.25 * 2.5, dy=0.125 * 2.5, factor=0.4)
        assert abs(Decimal(back["center_re"]) - Decimal(before["center_re"])) < pixel / 10**5
        assert abs(Decimal(back["center_im"]) - Decimal(before["center_im"])) < pixel / 10**5

    assert server.engine._reference is orbit
    # Pixels taken from the old orbit show what a fresh render of the spot shows.
    fresh = rendered(**place, **size)
    error = np.abs(tiers["full"] - fresh).mean()
    unmoved = np.abs(tiers["full"] - rendered(**DEEP)).mean()
    assert error < 1 < unmoved / 10


@pytest.mark.parametrize("formula, c", [("julia", ("-0.8", "0.156")), ("burning_ship", None)])
def test_deep_pan_matches_a_fresh_render_for_other_formulas(server, formula, c):
    spot = {"width": 96, "height": 64, "formula": formula, "zoom": "1e9", "iterations": 5000}
    kernel = {"formula": formula}
    if c:
        # A repelling fixed point of z^2 + c, on the Julia set.
        root = np.sqrt(1 - 4 * complex(float(c[0]), float(c[1])))
        z = (1 + root) / 2
        spot |= {"center_re": repr(float(z.real)), "center_im": repr(float(z.imag)), "c_re": c[0], "c_im": c[1]}
        kernel |= {"c_re": c[0], "c_im": c[1]}
    else:
        spot |= {"center_re": "-1.7548776662466927", "center_im": "0.0"}
    view(server, **spot)
    orbit = server.engine._reference
    moved, tiers = view(server, **spot, dx=0.3, dy=0.2)
    assert server.engine._reference is orbit
    place = {k: moved[k] for k in ("center_re", "center_im", "zoom")}
    assert np.abs(tiers["full"] - rendered(**place, width=96, height=64, **kernel)).mean() < 1


def test_a_newer_view_stops_all_older_ones(server):
    big = DEEP | {"width": 2400, "height": 1600}  # far longer than the test waits
    endings = []
    confirmed = threading.Semaphore(0)

    def stale(n):
        with request(server, "POST", "/view", big | {"dx": n / 100}) as r:
            stream = records(r)
            next(stream)
            confirmed.release()
            endings.append([head for head, _ in stream][-1])

    threads = [threading.Thread(target=stale, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
        assert confirmed.acquire(timeout=20)
    _, tiers = view(server, width=64, height=48)
    assert tiers["smooth"].shape == (48, 64, 3)
    for t in threads:
        t.join(20)
    assert endings == [{"done": False}] * 4
    strips = server.engine.strips
    view(server, width=64, height=48, look="porcelain")
    assert server.engine.strips - strips < 60  # nothing old is still running


def test_work_stops_when_the_browser_goes_away(server):
    with request(server, "POST", "/view", DEEP | {"width": 2400, "height": 1600}) as r:
        next(records(r))
    with server.engine._cond:
        assert server.engine._cond.wait_for(lambda: server.engine._active == 0, 20)


def test_new_colors_do_not_iterate_again(server):
    spot = {"width": 400, "height": 300}
    _, first = view(server, **spot)
    strips = server.engine.strips
    with request(server, "POST", "/view", spot | {"look": "verdigris", "light_azimuth": 10}) as r:
        stream = records(r)
        next(stream)
        head, _ = next(stream)
        assert head["tier"] == "full"
        list(stream)
    _, again = view(server, **spot)
    assert np.array_equal(first["full"], again["full"])
    assert server.engine.strips > strips  # antialiasing did run


def test_exported_toml_renders_the_saved_picture(server, tmp_path):
    params = {
        "formula": "julia", "c_re": "-0.79", "c_im": "0.15", "zoom": "3", "iterations": 700,
        "look": "plaster", "light_azimuth": 200, "light_elevation": 30, "width": 90, "height": 60,
        "dx": 0.1, "dy": 0.05, "factor": 1.5,
    }
    path = tmp_path / "view.toml"
    path.write_bytes(post(server, "/toml", **params))
    req = build_request(str(path), {})
    assert (req.color.palette, req.color.light_azimuth, req.view.iterations) == ("plaster", 200.0, 700)

    with request(server, "POST", "/png", params) as r:
        *progress, (head, png) = records(r)
    assert head["done"] and progress[-1][0] == {"progress": 1.0}
    assert png == png16_bytes(render(req).image)


def test_exported_toml_keeps_a_deep_view(server, tmp_path):
    path = tmp_path / "deep.toml"
    move = {"dx": 0.1, "dy": 0.2, "factor": 1.25}
    path.write_bytes(post(server, "/toml", **DEEP, **move))
    shown, tiers = view(server, **DEEP, **move)
    exported = build_request(str(path), {}).view
    assert (exported.center_re, exported.center_im, exported.zoom) == (
        shown["center_re"], shown["center_im"], shown["zoom"],
    )
    fresh = rendered(exported.center_re, exported.center_im, exported.zoom, 96, 64)
    assert np.abs(tiers["full"] - fresh).mean() < 1


def test_parameter_file_is_the_starting_point(tmp_path):
    path = tmp_path / "start.toml"
    path.write_text('[view]\ncenter_re = "-1.25"\nzoom = "40"\n[color]\npalette = "</script>"\n')
    with pytest.raises(ValueError, match="palette"):
        ExploreServer(str(path))
    path.write_text('[view]\ncenter_re = "-1.25"\nzoom = "40"\n[color]\npalette = "fire"\n')
    with ExploreServer(str(path)) as srv:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        exported = tmp_path / "out.toml"
        exported.write_bytes(post(srv, "/toml", look="", light_azimuth=90, width=30, height=20))
        srv.shutdown()
    req = build_request(str(exported), {})
    assert (req.view.center_re, req.view.zoom, req.color.palette) == ("-1.25", "40", "fire")
    assert req.color.relief == 0.0  # the file's colors, not the default look


def test_minibrot(server):
    spot = {"center_re": "-1.75", "center_im": "0.001", "zoom": "20", "width": 90, "height": 60}
    found = json.loads(post(server, "/minibrot", **spot))
    assert found["period"] == 3
    assert float(found["view"]["center_re"]) == pytest.approx(-1.7548776662466927, abs=1e-15)
    for bad in ({"center_re": "5"}, {"formula": "julia"}):
        with request(server, "POST", "/minibrot", spot | bad) as r:
            assert r.status == 400 and json.loads(r.read())["error"]


@pytest.mark.parametrize("body", [
    b"{", b"[1]", b"[" * 60000,
    {"formula": "sine"}, {"formula": ["julia"]}, {"look": "nope"}, {"look": ["garnet"]},
    {"zoom": "1e999999999"}, {"zoom": "1e9999", "dx": 0.5}, {"zoom": "0"}, {"zoom": "-1"},
    {"zoom": "nan"}, {"zoom": 5}, {"zoom": "1e399", "factor": 100}, {"center_re": "inf"},
    {"center_re": "1e30"}, {"center_im": "0.1; rm"}, {"center_re": "1" * 5000},
    {"iterations": MAX_ITERATIONS + 1}, {"iterations": 0}, {"iterations": "100"}, {"iterations": True},
    {"width": 0}, {"width": 100000, "height": 1}, {"width": 5000, "height": 5000}, {"width": 10**400},
    {"power": 0}, {"power": 10**6}, {"dx": "1"}, {"factor": 0}, {"factor": -2},
    b'{"factor": NaN}', b'{"dx": Infinity}', b'{"light_azimuth": 1e999}', {"light_elevation": 0},
    {"light_azimuth": 10**400}, {"path": "/tmp/x"}, {"palette": "fire"},
], ids=lambda b: repr(b)[:40])
def test_bad_parameters_are_refused_with_a_reason(server, body):
    if isinstance(body, dict):
        body = {"width": 32, "height": 24} | body
    for path in ("/view", "/toml", "/png", "/minibrot"):
        with request(server, "POST", path, body) as r:
            assert r.status == 400
            assert json.loads(r.read())["error"]


def test_a_depth_the_formula_cannot_reach_is_reported(server):
    with request(server, "POST", "/view", {
        "formula": "burning_ship", "zoom": "1e350", "width": 32, "height": 24,
    }) as r:
        assert "error" in list(records(r))[-1][0]


def test_other_sites_are_refused(server):
    port = server.server_address[1]
    assert server.server_address[0] == "127.0.0.1"
    refused = [
        {"Host": f"evil.example:{port}"},  # DNS rebinding
        {"Host": f"127.0.0.1.evil.example:{port}"},
        {"Origin": "https://evil.example"},
        {"Origin": "null"},
        {"Origin": f"http://localhost:{port + 1}", "Host": f"localhost:{port}"},
    ]
    for headers in refused:
        for method, path in (("GET", "/"), ("POST", "/toml")):
            with request(server, method, path, {}, headers) as r:
                assert r.status == 403, headers
    with request(server, "POST", "/toml", {}, {"Sec-Fetch-Site": "cross-site"}) as r:
        assert r.status == 403
    # What a form on another site can send without asking first.
    with request(server, "POST", "/toml", {}, {"Content-Type": "text/plain"}) as r:
        assert r.status == 415
    allowed = {"Host": f"localhost:{port}", "Origin": f"http://localhost:{port}"}
    with request(server, "POST", "/toml", {"width": 32, "height": 24}, allowed) as r:
        assert r.status == 200


def test_page_is_self_contained_and_nothing_else_is_served(server):
    with request(server, "GET", "/") as r:
        page = r.read().decode()
        assert r.status == 200 and "default-src 'none'" in r.headers["Content-Security-Policy"]
    assert "__SETTINGS__" not in page
    settings = page.split('id="settings">')[1].split("</script>")[0]
    assert {look["name"] for look in json.loads(settings)["looks"]} >= {"garnet", "plaster"}
    for path in ("/explore.py", "/../cli.py", "/view", "//etc/passwd"):
        with request(server, "GET", path) as r:
            assert r.status == 404


def test_a_taken_port_is_reported(server):
    result = CliRunner().invoke(app, ["explore", "--no-open", "--port", str(server.server_address[1])])
    assert result.exit_code == 1 and "cannot listen on port" in result.output
