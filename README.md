# fractal-renderer

A fractal renderer for people who look closely: exact arithmetic at any depth, analytic
anti-aliasing, relief lighting, films that fall forty orders of magnitude in ninety seconds, and a live
explorer in the browser.

![Mandala, 7 × 10⁴⁰ magnification](examples/gallery/01-mandala-1e40.jpg)

*A period-977 minibrot at 7 × 10⁴⁰. If the whole set were drawn at this scale, the picture would be far
larger than the observable universe. Rendered at 1080p with 16 samples per pixel in 14 seconds.*

```bash
uv sync

# Any view, finished: looks adapt to it
uv run fractal-renderer render --look porcelain --output set.png

# Wander around: scroll to zoom, drag to pan
uv run fractal-renderer explore

# Find the minibrot hidden in a view and frame it
uv run fractal-renderer locate --center=-0.7436438870371587,0.131825904205313 --zoom 1e5 \
    --depth 0.8 --look garnet --output found.toml
uv run fractal-renderer render found.toml --output found.png

# Fall from the whole set down to it
uv run fractal-renderer film found.toml --duration 20 --output fall.mp4
```

[![The launch film: enlarge a picture and it blurs, zoom into math and it stays sharp](examples/gallery/launch.webp)](examples/gallery/launch.mp4)

*[Watch the film](examples/gallery/launch.mp4) (56 seconds, with music). Every fractal in it is this renderer's
own output.*

![Forty orders of magnitude](examples/gallery/zoom.webp)

## Gallery

| | | |
|---|---|---|
| ![](examples/gallery/02-gilded-leaves-1e13.jpg) | ![](examples/gallery/03-plaster-spirals-1e13.jpg) | ![](examples/gallery/04-double-star-1e16.jpg) |
| **Gilded leaves**, 6 × 10¹³ · `gilded` | **Plaster spirals**, 2 × 10¹³ · `plaster` | **Eightfold star**, 2 × 10¹⁶ · `verdigris` |
| ![](examples/gallery/05-minibrot-period-39.jpg) | ![](examples/gallery/06-fire-stripes-1e16.jpg) | ![](examples/gallery/07-whole-set.jpg) |
| **Period-39 minibrot** · `garnet` | **Fire**, 9 × 10¹⁵ · `garnet` + stripes | **The whole set** · `porcelain` |
| ![](examples/gallery/08-julia-dragon.jpg) | ![](examples/gallery/09-julia-coils.jpg) | ![](examples/gallery/10-burning-ship-armada.jpg) |
| **Julia dragon**, c = −0.8 + 0.156i · `garnet` | **Julia coils**, c = 0.285 + 0.01i · `verdigris` | **Burning Ship armada** · `garnet` |
| ![](examples/gallery/11-newton-sextic.jpg) | ![](examples/gallery/12-newton-plaster.jpg) | ![](examples/gallery/01-mandala-1e40.jpg) |
| **Newton**, z⁶ − 1 · `porcelain` | **Newton**, z⁵ − 1 · `plaster` | **Mandala**, 7 × 10⁴⁰ · `porcelain` |

![Twelve-armed star, 4 × 10³¹⁶](examples/gallery/13-star-4e316.jpg)

*4 × 10³¹⁶, past the largest number a float64 can hold.*

Every image has a parameter file in [`params/examples/`](params/examples) that reproduces it as a 16-bit
PNG. [`params/classic/`](params/classic) holds recipes for the plain coloring modes.

---

## Features

**Formulas** — Mandelbrot (`z^p + c`), Julia (`z^p + c₀`), Burning Ship, Newton (`z^p − 1 = 0`, all basins
or a single root). Integer powers `p ≥ 1`.

**Looks** — `--look porcelain|verdigris|garnet|gilded|plaster` sets palette, light and ink together. `garnet`
is the default; `--look none`, a coloring mode or a `[color]` table without a look gives the plain colors. Looks
measure the view and adapt to it, so the same flag works on the whole set and at 10⁴⁰, and a small
preview shows the colors of the final. Any other color flag refines them.

**Relief lighting** — The derivative of the orbit gives an exact surface normal at every sample, so the
escape-time landscape can be lit: direction, height, ambient, highlights, and ink along the boundary.
Works for every formula, including Burning Ship (full Jacobian) and Newton.

**Analytic anti-aliasing** — Near the set the palette cycles many times within a pixel, and point
sampling turns that into static no matter how many samples are spent. The distance estimate says exactly
how much palette a sample covers, so `--palette-filter 1` averages over that span in closed form.

**Deep zoom** — Beyond zoom 10⁶ pixels are iterated as differences from one high-precision reference
orbit, for Mandelbrot and Julia of any power and Burning Ship. Bilinear approximation skips long
stretches of the orbit; its error amounts to moving a sample by millionths of a pixel. Mandelbrot and
Julia go past 10³⁰⁰, where offsets no longer fit a float64 and carry their own exponent; the limit is
patience (10¹⁰⁰⁰⁰ is accepted). Burning Ship and orbit traps stop at 10²⁸⁰. The test suite checks against
an independent high-precision oracle: all three formulas at 10¹³, 10²⁰ and 10³⁰, Mandelbrot and Julia also
at 10²⁸⁵, 10³²⁰ and 10⁷⁰⁰. Newton uses double-double arithmetic (~32 digits, to about 10²⁷).

**Explore** — `fractal-renderer explore [PARAMS_TOML]` opens a full-window viewer in the browser. Scroll,
click or pinch to zoom, drag to pan; the picture moves at once and then sharpens. It works the same at
10⁴⁰ as at 1, down to 10⁴⁰⁰. Change formula, look and light, jump to the nearest minibrot, and save a 16-bit
PNG or a TOML that `render` accepts. The address holds the view, so a link restores it.

![The explorer](examples/gallery/explorer.jpg)

**Locate** — `fractal-renderer locate` finds the minibrot in a view: its period, its center to as many
digits as needed, and its size, so it can be framed exactly. `--depth 0.75` stops short of it, where the
ornament is.

**Films** — `fractal-renderer film` zooms from the whole set to a parameter file's view. It iterates one
oversampled keyframe per doubling and recolors that data for every frame, so exposure adapts, ink keeps
its width, looks can change on the way (`--looks a,b,c`) and the light can move (`--light-turn`). The camera can
start elsewhere and drift to the target (`--center-from`), sway on the way (`--sway`), and the film can be
10-bit HDR (`--hdr pq|hlg`), where slopes facing the light rise well above white. Newton films reach about
10²⁷ at 1080p.

**Coloring modes** — `smooth_iteration` (log-log continuous), `plain_iteration`, `stripe_average`
(seam-free sliding-window orbit mean), `orbit_trap` (point / circle / cross / diagonal), `distance_estimation`
(log-scaled pixel-distance contours), `interior` (solid or average-z). Exposure, gamma, palette shift
and density, DE octaves are all configurable.

**Palettes** — 24 built-ins interpolated with monotone cubic (PCHIP) splines; cyclic palettes are
C1-continuous across the wrap seam. Custom palettes inline:
`--palette "inline:255,0,0;0,255,0;0,0,255"` or `--palette "#ff0000:#00ff00:#0000ff"`.
`fractal-renderer palettes list` / `palettes show NAME --output strip.png`.

**Rendering** — Tiled pipeline with deterministic `NxN` rotated-grid supersampling (seeded jitter),
parallel numba kernels (`prange`), optional multi-process pool (`--workers`), progressive
coarse-to-fine previews (`--progressive`), 16-bit sRGB PNG with optional dithering, optional linear
EXR (`--format exr`, needs the `exr` extra).

**Animation** — `fractal-renderer animate` renders a zoom/pan/dive clip frame by frame and pipes raw
RGB straight into `ffmpeg` (libx264, yuv420p, `+faststart`); no PNG sequence hits disk. Frames are
rendered through the full pipeline (AA, coloring, perturbation deep zoom). Zoom interpolates
geometrically (constant perceptual rate), with linear / ease-in / ease-out / smoothstep easing. For
deep-zoom clips with a fixed center the reference orbit is computed once and reused for every frame.

**Dive paths** — `fractal-renderer dive` (also `animate --dive-to ZOOM`) searches along the boundary as
zoom deepens: at each decade a small probe window is rendered, scored for structured detail
(interior fraction + log-escape-time edge energy), and the best sub-window becomes the next keyframe.
This keeps deep videos rich instead of dissolving into interior or empty exterior.

**Random fractal explorer** — `fractal-renderer random` samples the full formula / coloring / palette
space, renders tiny previews, and scores them for structure (multiscale edge energy, noise penalty),
luminance balance, colour variety and contrast; a diversity pass drops near-duplicates and mixes
formulas/palettes. Deterministic given `--seed`; `--frames` turns each winner into a zoom clip.

**Performance** — Bilinear approximation at depth, a fixed-point reference orbit in plain Python integers,
periodicity detection (Brent) in the iteration kernels with exact cycle-sum replay
for interior statistics (2.4–4× faster iteration, ~35× on interior work), a cardioid/period-2-bulb
shortcut, a fused numba colorize + AA-downsample kernel (bit-exact, ~5× faster colorize), vectorized
tile coordinate generation, a PNG Sub filter (about half the file size and faster to encode), and float32 animation frame conversion.

**Ergonomics** — Full TOML config files, CLI flags for every field, `--dump-config` to print the
effective request, auto-scaled iteration budgets at depth, warnings for all-interior frames,
deterministic output (byte-identical for identical inputs).

## Install

Requires Python ≥ 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/jasperan/fractal-renderer
cd fractal-renderer
uv sync                      # installs numba, numpy, mpmath, pillow, typer
uv run fractal-renderer --help
```

The first render compiles the numeric kernels, which can take up to a minute. The result is cached.

Optional extras: `uv sync --extra exr` (OpenEXR output), `uv sync --extra cuda` (NVIDIA backend). Films and
animations need `ffmpeg`, with libx265 for HDR.

## Quick start

```bash
# The whole set in the default look, 1080p with 2x2 AA
uv run fractal-renderer render --output mandelbrot.png

# Zoom into seahorse valley
uv run fractal-renderer render --center -0.7436438870371587,0.131825904205313 \
    --zoom 200 --output seahorse.png

# Deep zoom: 10^12 magnification, perturbation engine kicks in automatically
uv run fractal-renderer render \
    --center -0.743643887037158170256622233152065988617713273,0.131825904205313220630844921933197942864879337 \
    --zoom 1e12 --iterations 40000 --output deep.png

# Animation: 10 s 1080p60 zoom along a boundary-drifting dive path
uv run fractal-renderer animate --output dive.mp4 --duration 10 --fps 60 \
    --center -0.743643887037158170256622233152065988617713273,0.131825904205313220630844921933197942864879337 \
    --zoom 1e6 --dive-to 1e10 --look none --palette-density 0.1

# Find and render random fractals (scored previews, diversity-selected)
uv run fractal-renderer random --count 5 --seed 42 --output "random-{i}.png" --toml "random-{i}.toml"
# ...or turn each winner into a zoom clip
uv run fractal-renderer random --count 3 --seed 42 --output "clip-{i}.png" --frames 10 --fps 60

# Boundary dive keyframe search (prints / writes the keyframe path)
uv run fractal-renderer dive --zoom-from 1e6 --zoom-to 1e10 \
    --center -0.743643887037158170256622233152065988617713273,0.131825904205313220630844921933197942864879337

# Julia set
uv run fractal-renderer render --formula julia --julia-c -0.8,0.156 --palette sunset --output julia.png

# Newton fractal, all basins colored
uv run fractal-renderer render --formula newton --power 3 --palette aurora --output newton.png

# Coloring modes
uv run fractal-renderer render --coloring distance_estimation --palette ocean --zoom 200 \
    --center -0.7436438870371587,0.131825904205313 --output de.png
uv run fractal-renderer render --coloring stripe_average --palette fire --palette-density 0.5 \
    --center -0.7436438870371587,0.131825904205313 --zoom 200 --output stripe.png
uv run fractal-renderer render --coloring orbit_trap --trap-shape circle --trap-size 0.05 \
    --palette aurora --palette-density 1.5 --zoom 200 \
    --center -0.7436438870371587,0.131825904205313 --output trap.png

# From a TOML parameter file (all gallery images ship with one)
uv run fractal-renderer render params/examples/02-gilded-leaves-1e13.toml --output leaves.png

# Print the effective config (TOML) without rendering
uv run fractal-renderer render params/examples/07-whole-set.toml --dump-config
```

## CLI reference

```
fractal-renderer render [PARAMS_TOML] [OPTIONS]
```

Config precedence: **defaults < TOML file < CLI flags**. TOML sections mirror the config dataclasses
(`[kernel] [view] [color] [render] [output]`), field names identical, enums as strings. `[color]` also accepts `look = "NAME"` as a starting point for its other
keys. Without a `[color]` table or a `--coloring` flag, colors start from the default look.

| Flag | Default | Meaning |
|------|---------|---------|
| `--formula` | `mandelbrot` | `mandelbrot`, `julia`, `burning_ship`, `newton` |
| `--center RE,IM` | `0,0` | View center; decimals preserved as strings at full precision |
| `--zoom F` | `1` | Magnification; half-height = 1.5 / zoom; accepts `1e400` and beyond |
| `--iterations N` | `1000` | Maximum iterations |
| `--reference-iters N` | `0` | Reference-orbit length (raised to `--iterations` if lower) |
| `--auto-iterations / --no-auto-iterations` | on | Raise iteration budget at depth (500/decade beyond 10⁶) |
| `--julia-c RE,IM` | `0.355,0.355` | Julia constant (high-precision strings) |
| `--power N` | `2` | Exponent for Mandelbrot / Julia / Newton |
| `--newton-root N` | `-1` | Newton basin to color (−1 = all basins) |
| `--bailout F` | auto | Squared escape radius (auto: 256; 10⁶ for Burning Ship) |
| `--width N` `--height N` | `1920` `1080` | Output resolution |
| `--aa N` | `2` | N×N rotated-grid supersampling (1 = off) |
| `--aa-jitter-seed N` | `0` | AA jitter seed |
| `--seed N` | `0` | Global seed (falls back to `aa_jitter_seed`) |
| `--coloring MODE` | `smooth_iteration` | `smooth_iteration`, `plain_iteration`, `stripe_average`, `orbit_trap`, `distance_estimation`, `interior` |
| `--look NAME` | `garnet` | `porcelain`, `verdigris`, `garnet`, `gilded`, `plaster`, or `none` for the plain colors below |
| `--iteration-scale S` | `linear` | `linear`, `log` (steady color through a zoom), `equalize` (spread the palette over the view's own counts) |
| `--palette-filter F` | `0` | Average the palette over F sample widths; 1 removes static |
| `--relief F` | `0` | Surface slope for lighting (1 = 45°) |
| `--relief-width F` | `0` | Distance over which slopes flatten, in 1080p pixels (0 = uniform) |
| `--light-azimuth F` `--light-elevation F` | `135` `45` | Light direction in degrees |
| `--ambient F` `--specular F` `--shininess F` | `0.25` `0` `24` | Shadow fill and highlights |
| `--edge-strength F` `--edge-width F` `--edge-color R,G,B` | `0` `1.5` `0,0,0` | Boundary ink (width in 1080p pixels) |
| `--palette NAME` | `abyss` | Built-in name or inline spec |
| `--palette-shift F` `--palette-density F` | `0` `0.5` | Palette offset (turns) and cycles per coloring unit |
| `--stripe-frequency F` `--stripe-width F` | `5` `0` | Stripe-average controls |
| `--trap-shape S` `--trap-size F` | `circle` `1` | `point`, `circle`, `cross`, `diagonal` |
| `--interior MODE` | `average_z` | `solid`, `average_z` (shaded by mean orbit radius) |
| `--interior-density F` `--interior-shift F` | `1.0` `0.2` | Interior average_z palette cycles and offset |
| `--interior-color R,G,B` `--background-color R,G,B` | `0,0,0` | sRGB 0–255 |
| `--exposure F` `--gamma F` | `1` `1` | Tone mapping before sRGB encode |
| `--de-octaves F` | `4` | Palette cycles per 4 octaves of distance estimate |
| `--output PATH` `--format F` | `render.png` `png16` | `png16` or `exr` |
| `--metadata KEY=VALUE` | — | Repeatable; embedded as PNG tEXt chunks |
| `--workers N` | `0` | 0 = single process (numba prange); >1 = process pool |
| `--tile N` | `0` | Tile edge in pixels (0 = by sample count) |
| `--device D` | `cpu` | `cpu`, `gpu` (fails if unusable) or `auto` (see [GPU](#gpu)) |
| `--progressive / --no-progressive` | off | Coarse-to-fine previews written in place |
| `--progressive-step N` | `2` | First tier is 1/2^N resolution |
| `--dump-config` | — | Print effective TOML config and exit |

Other commands: `fractal-renderer palettes list`, `fractal-renderer palettes show NAME --output f.png`,
`fractal-renderer version`.

### `fractal-renderer animate [PARAMS_TOML]`

Renders a zoom/pan/dive clip and encodes it with ffmpeg (libx264, yuv420p, BT.709 matrix and
tags, `+faststart`). yuv420p output requires even width/height.

| Flag | Default | Meaning |
|------|---------|---------|
| `--output PATH` | `animation.mp4` | Output video |
| `--duration S` | `10` | Clip length in seconds |
| `--fps N` | `60` | Frames per second |
| `--zoom-from Z` `--zoom-to Z` | view zoom | Geometric (log) zoom endpoints |
| `--center-to RE,IM` | fixed | Linear center pan endpoint |
| `--dive-to Z` | — | Boundary-drifting dive target zoom (auto-searches centers) |
| `--dive-factor F` | `10` | Zoom factor per dive step |
| `--center-path FILE` | — | Keyframe TOML from `dive --output` (replays a boundary-drift path) |
| `--easing` | `ease_in_out` | `linear`, `ease_in`, `ease_out`, `ease_in_out` |
| `--crf N` `--preset P` `--codec C` | `16` `medium` `libx264` | Encoder quality/speed |
| `--keyframe-interval N` | `fps` | GOP length in frames |
| `--max-iterations N` | view iters | Fixed iteration budget for every frame |
| `--reuse-orbit / --no-reuse-orbit` | on | Share one reference orbit across fixed-center frames |

All `render` view/color/kernel flags (`--center`, `--formula`, `--palette`, `--width`, `--aa`, …) are
accepted too; `--dump-config` prints the base frame config.

### `fractal-renderer film PARAMS_TOML`

Zooms from `--zoom-from` to the view in the parameter file. Use this instead of `animate` for long zooms
towards one point; `animate` renders every frame from scratch and also handles pans and drifting paths.

| Flag | Default | Meaning |
|------|---------|---------|
| `--output PATH` | `film.mp4` | Output video |
| `--duration S` `--fps N` | `30` `60` | Length, hold included |
| `--zoom-from Z` | `0.7` | Zoom of the first frame |
| `--looks A,B,...` | — | Looks to pass through on the way down |
| `--light-turn DEG` | `0` | How far the light travels; it ends at the look's own direction |
| `--ramp-in S` `--ramp-out S` `--hold S` | `2` `5` `2` | Ease in, ease out, rest on the final view |
| `--width N` `--height N` | file | Frame size |
| `--center-from RE,IM` | the view's | Center of the first frame; the camera arrives within ten doublings |
| `--sway F` | `0` | Sway around the path in frame heights (0–0.5); settles at the end |
| `--hdr MODE` | `none` | `hlg` or `pq`: 10-bit BT.2020 HEVC, white at 203 nits, peak 1000 |
| `--still-at S` | — | Write one frame as an SDR PNG instead |
| `--device D` | `cpu` | `cpu`, `gpu` or `auto` |
| `--crf N` `--preset P` `--codec C` | `16` `medium` `libx264` | Encoder; HDR always uses `libx265` |

### `fractal-renderer explore [PARAMS_TOML]`

| Flag | Default | Meaning |
|------|---------|---------|
| `--port N` | `8765` | Local port (0 = any free one) |
| `--no-open` | off | Print the address without opening a browser |

The server listens on 127.0.0.1 only, refuses requests from other sites and never writes files. On a remote
machine, forward the port: `ssh -L 8765:127.0.0.1:8765 HOST`. Keys: arrows pan, `+`/`-` zoom, `0` resets, `M`
finds a minibrot, `A` opens the controls, `H` hides everything.

### `fractal-renderer locate`

Finds the lowest-period minibrot in a Mandelbrot view (power 2): `--center RE,IM --zoom Z [--depth F]
[--max-period N] [--look NAME] [--output params.toml]`. `--depth` is the fraction of the way down in log
scale: 1 fills the frame with the copy, about 0.75 shows the Julia-like ornament around it.

### `fractal-renderer random`

Samples and scores random fractals, then renders the best distinct ones.

| Flag | Default | Meaning |
|------|---------|---------|
| `--count N` | `1` | How many winners to keep |
| `--output PATH` | `random.png` | Output path (`{i}` = index, or `-01.png` suffix) |
| `--seed N` | `0` | Deterministic seed |
| `--candidates N` | `6×count` (min 48) | Preview pool size |
| `--width/--height/--aa` | `1920/1080/2` | Final render size |
| `--preview-width/--preview-height` | `160/90` | Scoring preview size |
| `--deep-probability F` | `0.35` | Chance a Mandelbrot pick is a deep anchor |
| `--min-distance F` | `0.22` | Fingerprint distance for diversity |
| `--toml PATH` | — | Write the winning request(s) as TOML |
| `--frames S` `--fps N` | `0` `60` | If `S > 0`, render a dive zoom clip per pick |

### `fractal-renderer dive`

Prints (and optionally writes) the keyframe path `(zoom, center_re, center_im)` found by the boundary
dive search: `--zoom-from Z --zoom-to Z [--center RE,IM] [--formula F] [--power P] [--factor F]
[--probe-iters N] [--output keyframes.toml]`.

## Python API

```python
from fractal_renderer import (
    RenderRequest, KernelConfig, ViewConfig, ColorConfig, RenderConfig, OutputConfig,
    Formula, ColorMode, render, write,
)

req = RenderRequest(
    kernel=KernelConfig(formula=Formula.MANDELBROT),
    view=ViewConfig(center_re="-0.7436438870371587", center_im="0.131825904205313",
                    zoom="200", iterations=1000),
    color=ColorConfig(mode=ColorMode.SMOOTH_ITERATION, palette="inferno", palette_density=0.6),
    render=RenderConfig(width=1920, height=1080, aa_samples=2),
    output=OutputConfig(path="out.png"),
)
result = render(req)
write(req, result)
print(result.stats_summary)  # {'max_iterations': ..., 'seconds': ..., 'engine': 'direct', ...}
```

All config dataclasses are frozen (`dataclasses.replace` to derive variants). `render_progressive(req, path)`
yields coarse-to-fine `RenderResult`s. Animation:

```python
from fractal_renderer.animate import AnimationSpec, render_animation
from fractal_renderer.dive import find_dive_path

kfs = find_dive_path(req.view.center_re, req.view.center_im, "1e6", "1e10")
spec = AnimationSpec(duration=10, fps=60,
                     center_path=tuple((k.zoom, k.center_re, k.center_im) for k in kfs))
summary = render_animation(req, spec, "dive.mp4")
```

Looks, locating and films:

```python
from fractal_renderer import ColorConfig, RenderRequest, ViewConfig, apply_look
from fractal_renderer.film import FilmSpec, render_film
from fractal_renderer.locate import find_minibrot

mini = find_minibrot("-0.7436438870371587", "0.131825904205313", "1e5")
req = RenderRequest(
    view=ViewConfig(mini.center_re, mini.center_im, mini.zoom_for(0.8), iterations=20000),
    color=apply_look(ColorConfig(), "porcelain"),
)
render_film(req, FilmSpec(duration=20), "fall.mp4")
```

Random exploration:

```python
from fractal_renderer.randomizer import find_candidates
picks = find_candidates(5, seed=42, candidates=120)  # list[Candidate], best first
req = picks[0].request
```

## How the deep-zoom engine works

1. **Reference orbit** — the view center is iterated once in fixed point with enough digits for the depth,
   and stored as float64 `Z_0 … Z_N`.
2. **Differences** — each pixel tracks only its offset δ from the reference: `δ' = 2Zδ + δ² + δc` for the
   quadratic map, the binomial form for other powers. Burning Ship's folds are evaluated as `|a+b| − |a|`
   case by case, which never subtracts two nearly equal numbers.
3. **Rebasing** — when `|Z + δ| < |δ|`, or the reference has escaped, δ becomes the full value and the
   pixel restarts on the critical orbit (from `Z = 0`). One reference serves every pixel; there is no
   glitch detection or repair pass. Julia sets carry the critical orbit alongside the view center's.
4. **Skipping** — while δ is negligible against `Z` a step is linear in `(δ, δc)`. The compositions of 2, 4,
   8, … such steps are precomputed with the largest δ they hold for, so a pixel crosses thousands of
   iterations in a few multiply-adds. The same coefficients advance the derivative. A Burning Ship step is a
   fold followed by a squaring; while no fold is crossed it is linear too, with 2×2 matrices as coefficients.
5. **Extended range** — past zoom 10²⁸⁰ δ, δc and the coefficients carry a separate exponent. A pixel returns
   to plain float64 once δ is large enough that δc no longer reaches its last bit.

The derivative, carried in units of one pixel, yields the distance to the set
`d = |z| ln|z| / |∇|z||` and the surface normal. It also bounds the palette: the smooth count changes by
`1 / (d ln p)` per pixel, which is the width the palette filter averages over.

## Project layout

```
src/fractal_renderer/
  config.py        frozen dataclasses + enums (the public contract)
  precision.py     mpmath helpers, zoom-aware precision, coordinate generation
  kernels/         numba grid kernels + pure-float64 Kernel objects
    __init__.py    shared iteration core, stripe window, trap/DE/smooth helpers
    mandelbrot.py julia.py burning_ship.py newton.py
  perturbation.py  reference orbit, delta iteration, rebasing, double-double Newton
  bla.py           bilinear approximation: skip tables and the fast delta cores
  deep.py          the same past float64's exponent range
  gpu.py           NVIDIA backend; runs the CPU's own per-pixel functions
  explore.py       local server behind explore.html, the interactive viewer
  locate.py        minibrot period, center and size
  coloring.py      coloring modes, palette prefilter, relief lighting, fused AA colorizer
  looks.py         named color settings and blending between them
  palettes.py      Palette value object, PCHIP interpolation, 24 built-ins, inline specs
  render.py        tiling, AA, engine choice, parallelism, progressive tiers
  output.py        16-bit PNG encoder (hand-rolled, Sub-filtered, deterministic), optional EXR
  animate.py       zoom/pan/dive keyframes, ffmpeg pipe encode, orbit reuse
  film.py          keyframe zoom films
  dive.py          boundary-drifting keyframe search
  randomizer.py    random fractal sampling, interestingness scoring, diversity selection
  cli.py           typer CLI, TOML loading, precedence, validation, --dump-config
tests/             kernels, accuracy against a high-precision oracle, coloring, looks, films, CLI, golden
params/examples/   the gallery's parameter files
params/classic/    recipes for the plain coloring modes
examples/gallery/  the gallery at 1080p
```

## Performance

Measured on a 30-core x86-64 Linux box (numba `prange` uses all cores; single process). "Default look" here
is the plain coloring, `--look none`:

| Workload | Time |
|----------|------|
| 1920×1080, default look, AA 2×2 | ~1.0 s |
| 1920×1080, default look, AA 1 | ~0.27 s |
| 1920×1080, `porcelain`, whole set, AA 4×4 | ~2 s |
| 1920×1080, `gilded`, zoom 6 × 10¹³, AA 4×4 | ~14 s |
| 1920×1080, `porcelain`, zoom 7 × 10⁴⁰, AA 4×4 | ~14 s |
| 90 s film, 5400 frames, whole set to 7 × 10⁴⁰, 640×360 | ~3.5 min |
| 1920×1080 @ 60 fps animation frame, Newton/Julia shallow | 0.1–0.3 s |
| 1920×1080 @ 60 fps animation frame, Mandelbrot 10⁶, 2500 iters | ~1.2 s |

Optimizations behind these numbers (bit-exact vs the unoptimized paths except where noted):

* **Periodicity detection** (Brent) with exact cycle-sum replay — 2.4–4× faster iteration, ~35× on
  interior-dominated frames; a full-cycle confirmation prevents near-parabolic exterior orbits from
  being misclassified as interior.
* **Cardioid / period-2 bulb shortcut** for quadratic Mandelbrot when no orbit statistics are needed.
* **Fused colorize + AA downsample** numba kernel — ~5× faster colorization, no full-size float64
  intermediate.
* **Vectorized tile coordinate generation** (mpmath origins, float64 expansion) — bit-identical tiling.
* **Bilinear approximation** — 4× faster at 10⁴⁰, growing with depth. On the Burning Ship it helps only next to
  deep copies (up to 3.3× at 10²⁷ in our tests) and changes nothing on shallow views. The tolerance is set so that
  the error stays within millionths of a pixel.
* **PNG Sub filter** — about half the file size of unfiltered scanlines and faster to encode.
* **Animation**: float32 frame conversion (~4× faster), frames piped directly to ffmpeg.

### GPU

`uv sync --extra cuda` adds an NVIDIA backend. `--device gpu` on `render` and `film` runs iteration and
coloring on the card; `--device auto` uses it only where it is usually faster (deep zooms, large frames) and
falls back to the CPU with a message.

| 1080p, AA 2×2, both devices busy with other work | CPU | GPU |
|---|---|---|
| Mandala, 7 × 10⁴⁰ | 8.0 s | 3.3 s |
| Eightfold star, 2 × 10¹⁶ | 16.7 s | 4.9 s |
| Whole set | 1.9 s | 1.1 s |

Medians of five runs on an A10 at 100% load and 30 cores at load 37–72. Both devices iterate in float64 with
the same code, but rounding differs in the last bits, so single pixels in chaotic regions can change. Newton
beyond zoom 10⁶ and zooms past 10²⁸⁰ always iterate on the CPU. The first run compiles for several seconds.

## Development

```bash
uv sync --all-extras --all-groups
uv run pytest
uv run pytest tests/test_perturbation.py -v
```

Golden image regeneration (after an intentional rendering change):

```bash
uv run python -m fractal_renderer.cli render tests/golden/params.toml \
    --output tests/golden/mandelbrot_ultra_96x64.png
```

A release is a tag: `git tag v0.2.0 && git push --tags` tests, builds and uploads to PyPI (needs a trusted
publisher for `release.yml` set up there once).

## License

[MIT](LICENSE)
