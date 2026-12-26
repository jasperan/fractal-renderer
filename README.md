# fractal-renderer

A professional-grade, deeply customizable fractal renderer with **perturbation-based deep zoom**,
six coloring modes, nineteen curated palettes, four formulas, 16-bit output, **animation and dive-path
videos**, a **random fractal explorer**, and a fully scriptable CLI.

```bash
uv sync
uv run fractal-renderer render --width 1920 --height 1080 --aa 2 --output mandelbrot.png

# 10 s 1080p60 zoom animation along a boundary-drifting dive path
uv run fractal-renderer animate --output dive.mp4 --duration 10 --fps 60 \
    --center -0.743643887037158170256622233152065988617713273,0.131825904205313220630844921933197942864879337 \
    --zoom 1e6 --dive-to 1e10 --palette abyss --palette-density 0.1
```

![Gallery](examples/gallery/contact-sheet.jpg)

*All gallery images are rendered at 1920×1080 with 2×2 rotated-grid AA and 16-bit sRGB output from the
TOML files in [`params/examples/`](params/examples). The first image is the default look (no flags).*

| # | Image | What it shows |
|---|-------|---------------|
| 01 | [Classic Mandelbrot](examples/gallery/01-classic-mandelbrot.png) | Default look: `abyss` palette, smooth interior shading |
| 02 | [Seahorse valley](examples/gallery/02-seahorse-valley.png) | Zoom 200, main cardioid boundary |
| 03 | [Deep zoom 10¹²](examples/gallery/03-deep-zoom-1e12.png) | Dive-found boundary point, 40k iterations, zero glitches |
| 04 | [Julia set](examples/gallery/04-julia-sunset.png) | `c = -0.8 + 0.156i`, `sunset` palette |
| 05 | [Burning Ship](examples/gallery/05-burning-ship.png) | `z → (\|Re z\| + i\|Im z\|)² + c` |
| 06 | [Newton cubic](examples/gallery/06-newton-cubic.png) | All three basins of `z³ − 1` |
| 07 | [Distance estimation](examples/gallery/07-distance-estimation.png) | Log-scaled contour bands |
| 08 | [Stripe average](examples/gallery/08-stripe-average.png) | Filaments from the orbit argument |
| 09 | [Orbit trap](examples/gallery/09-orbit-trap.png) | Circle trap, filigree contours |
| 10 | [Interior average-z](examples/gallery/10-interior-average.png) | Interior shaded by mean orbit radius |
| 11 | [Deep spike 10¹²](examples/gallery/11-deep-spike-1e12.png) | Spike-tip filaments at 10¹², perturbation engine |
| 12 | [Deep seahorse 10¹⁴](examples/gallery/12-deep-seahorse-1e14.png) | 50-digit center at 10¹⁴, perturbation engine |

**10 animated clips** (1080p60, 10 s each, random fractal + zoom/dive motion) live outside the repo in
`~/personal/videos/fractals/` (binaries are not committed).

---

## Features

**Formulas** — Mandelbrot (`z^p + c`), Julia (`z^p + c₀`), Burning Ship, Newton (`z^p − 1 = 0`, all basins
or a single root). Integer powers `p ≥ 1`.

**Deep zoom (perturbation engine)** — Beyond zoom 10⁶ the renderer switches automatically to a
perturbation engine: an arbitrary-precision `mpmath` reference orbit is computed once per image, and
every pixel iterates the delta recurrence `δ → 2Zδ + δ² + δc` in float64 with rebasing near zero and
automatic glitch repair against fresh references. Works for Mandelbrot/Julia of any power (general
power-`p` delta expansion), Burning Ship (exact kink-aware delta), and Newton (double-double direct
iteration, ~32 digits). Verified exact against mpmath oracles to zoom 10²⁰+, rendered to 10¹⁰⁰.

**Coloring modes** — `smooth_iteration` (log-log continuous), `plain_iteration`, `stripe_average`
(sliding-window orbit mean), `orbit_trap` (point / circle / cross / diagonal), `distance_estimation`
(log-scaled pixel-distance contours), `interior` (solid or average-z). Exposure, gamma, palette shift
and density, DE octaves are all configurable.

**Palettes** — 19 built-ins interpolated with monotone cubic (PCHIP) splines; cyclic palettes are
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

**Performance** — Periodicity detection (Brent) in the iteration kernels with exact cycle-sum replay
for interior statistics (2.4–4× faster iteration, ~35× on interior work), a cardioid/period-2-bulb
shortcut, a fused numba colorize + AA-downsample kernel (bit-exact, ~5× faster colorize), vectorized
tile coordinate generation, a specialized fast perturbation delta core (~1.5× on deep frames), a PNG
Sub filter (about half the file size and faster to encode), and float32 animation frame conversion.

**Ergonomics** — Full TOML config files, CLI flags for every field, `--dump-config` to print the
effective request, auto-scaled iteration budgets at depth, warnings for all-interior frames and
glitches, deterministic output (byte-identical for identical inputs).

## Install

Requires Python ≥ 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/jasperan/fractal-renderer
cd fractal-renderer
uv sync                      # installs numba, numpy, mpmath, pillow, typer
uv run fractal-renderer --help
```

Optional extras: `uv sync --extra exr` (OpenEXR output), `uv sync --extra cuda` (reserved).

## Quick start

```bash
# Classic view, default look (abyss palette, shaded interior), 1080p with 2x2 AA
uv run fractal-renderer render --output mandelbrot.png

# Zoom into seahorse valley
uv run fractal-renderer render --center -0.7436438870371587,0.131825904205313 \
    --zoom 200 --iterations 1000 --palette inferno --palette-density 0.6 --output seahorse.png

# Deep zoom: 10^12 magnification, perturbation engine kicks in automatically
uv run fractal-renderer render \
    --center -0.743643887037158170256622233152065988617713273,0.131825904205313220630844921933197942864879337 \
    --zoom 1e12 --iterations 40000 --palette abyss --palette-density 0.06 --output deep.png

# Animation: 10 s 1080p60 zoom along a boundary-drifting dive path
uv run fractal-renderer animate --output dive.mp4 --duration 10 --fps 60 \
    --center -0.743643887037158170256622233152065988617713273,0.131825904205313220630844921933197942864879337 \
    --zoom 1e6 --dive-to 1e10 --palette abyss --palette-density 0.1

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
uv run fractal-renderer render params/examples/03-deep-zoom-1e12.toml --output deep.png

# Print the effective config (TOML) without rendering
uv run fractal-renderer render params/examples/01-classic-mandelbrot.toml --dump-config
```

## CLI reference

```
fractal-renderer render [PARAMS_TOML] [OPTIONS]
```

Config precedence: **defaults < TOML file < CLI flags**. TOML sections mirror the config dataclasses
(`[kernel] [view] [color] [render] [output]`), field names identical, enums as strings.

| Flag | Default | Meaning |
|------|---------|---------|
| `--formula` | `mandelbrot` | `mandelbrot`, `julia`, `burning_ship`, `newton` |
| `--center RE,IM` | `0,0` | View center; decimals preserved as strings at full precision |
| `--zoom F` | `1` | Magnification; half-height = 1.5 / zoom; accepts `1e300` |
| `--iterations N` | `1000` | Maximum iterations |
| `--reference-iters N` | `0` | Max reference-orbit iterations (0 = same as iterations) |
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
| `--tile N` | `256` | Tile edge in pixels |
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
print(result.stats_summary)  # {'max_iterations': ..., 'glitched_pixels': 0, 'seconds': ..., 'engine': 'direct'}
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

Random exploration:

```python
from fractal_renderer.randomizer import find_candidates
picks = find_candidates(5, seed=42, candidates=120)  # list[Candidate], best first
req = picks[0].request
```

## How the deep-zoom engine works

Beyond zoom 10⁶ the renderer switches from direct float64 iteration to perturbation:

1. **Reference orbit** — the view center is iterated in `mpmath` at zoom-aware precision
   (≈ `log10(zoom) + 5` digits, bumped if the orbit grows), producing `Z_0 … Z_N` in float64.
2. **Delta iteration** — each pixel tracks only the offset δ from the reference:
   - power-2 Mandelbrot/Julia: `δ' = 2Zδ + δ² + δc` (general power: Horner expansion of `(Z+δ)^p − Z^p`)
   - Burning Ship: exact difference of `(|Re|+i|Im|)²` with the pixel's own signs (no glitch needed)
   - Newton: double-double direct iteration (~32 digits)
3. **Rebasing** — when `|Z + δ| < |δ|`, δ is replaced by the full value and the reference index
   resets to 0 (kills the classic perturbation glitch).
4. **Glitch repair** — any pixel still flagged against an invalid/out-of-range reference index is
   re-rendered against a fresh reference orbit at that pixel, with the iteration budget doubled
   (never below the view's iteration count).

The reference orbit is computed once per image and shared across tiles (and across worker processes).

## Project layout

```
src/fractal_renderer/
  config.py        frozen dataclasses + enums (the public contract)
  precision.py     mpmath helpers, zoom-aware precision, coordinate generation
  kernels/         numba grid kernels + pure-float64 Kernel objects
    __init__.py    shared iteration core, stripe window, trap/DE/smooth helpers
    mandelbrot.py julia.py burning_ship.py newton.py
  perturbation.py  reference orbit, delta iteration, rebasing, glitch repair, double-double Newton
  coloring.py      PixelStats, coloring modes, vectorized + fused AA numba colorizers
  palettes.py      Palette value object, PCHIP interpolation, 19 built-ins, inline specs
  render.py        tiling, AA, engine choice, parallelism, progressive tiers
  output.py        16-bit PNG encoder (hand-rolled, Sub-filtered, deterministic), optional EXR
  animate.py       zoom/pan/dive keyframes, ffmpeg pipe encode, orbit reuse
  dive.py          boundary-drifting keyframe search
  randomizer.py    random fractal sampling, interestingness scoring, diversity selection
  cli.py           typer CLI, TOML loading, precedence, validation, --dump-config
tests/             119 tests (kernels, perturbation, coloring, palettes, pipeline, CLI, golden,
                   animation, dive/random, acceleration parity)
params/examples/   12 gallery TOML files
examples/gallery/  12 rendered 1080p gallery images + contact sheet
```

## Performance

Measured on a 30-core x86-64 Linux box (numba `prange` uses all cores; single process):

| Workload | Time |
|----------|------|
| 1920×1080, default look, AA 2×2 | ~1.0 s |
| 1920×1080, default look, AA 1 | ~0.27 s |
| 1920×1080, zoom 10¹², 6000 iters, AA 1 | ~2.4 s (perturbation engine) |
| 1920×1080, zoom 10¹², 40 000 iters, AA 1 | ~10 s |
| 1920×1080, zoom 10¹², 40 000 iters, AA 2 | ~82 s |
| 1920×1080 @ 60 fps animation frame, Newton/Julia shallow | 0.1–0.3 s |
| 1920×1080 @ 60 fps animation frame, Mandelbrot 10⁶, 2500 iters | ~1.2 s |

Optimizations behind these numbers (all bit-exact vs the unoptimized paths except where noted):

* **Periodicity detection** (Brent) with exact cycle-sum replay — 2.4–4× faster iteration, ~35× on
  interior-dominated frames; a full-cycle confirmation prevents near-parabolic exterior orbits from
  being misclassified as interior.
* **Cardioid / period-2 bulb shortcut** for quadratic Mandelbrot when no orbit statistics are needed.
* **Fused colorize + AA downsample** numba kernel — ~5× faster colorization, no full-size float64
  intermediate.
* **Vectorized tile coordinate generation** (mpmath origins, float64 expansion) — bit-identical tiling.
* **Specialized perturbation delta core** for the common power-2 Mandelbrot case — ~1.5× faster deep
  frames (bit-identical).
* **PNG Sub filter** — about half the file size of unfiltered scanlines and faster to encode.
* **Animation**: float32 frame conversion (~4× faster), frames piped directly to ffmpeg.

## Development

```bash
uv sync --all-extras --all-groups
uv run pytest                # 119 tests, ~9 s
uv run pytest tests/test_perturbation.py -v
```

Golden image regeneration (after an intentional rendering change):

```bash
uv run python -m fractal_renderer.cli render tests/golden/params.toml \
    --output tests/golden/mandelbrot_ultra_96x64.png
```

## License

MIT
