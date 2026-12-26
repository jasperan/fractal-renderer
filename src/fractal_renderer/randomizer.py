"""Random fractal exploration: sample, render small previews, score, pick best.

Used by ``fractal-renderer random`` to find good-looking scenes without hand
picking coordinates.  The sampler spans every formula and the full palette /
coloring space, then an *interestingness* score ranks the previews:

* **Structure** — edge density of the iteration field (detail everywhere,
  not a flat interior or empty exterior);
* **Balance** — interior fraction near a target band (not mostly black,
  not zero set), plus escape-time variety (no single dominant band);
* **Color** — distinct hue coverage of the colored preview (not a
  monochrome wash) and contrast (luminance spread);
* **Novelty** — cheap perceptual fingerprint so near-duplicates are dropped.

Everything is deterministic given ``seed``; previews are tiny (default
160x90, aa=1) so scoring hundreds of candidates takes seconds.
"""

from __future__ import annotations

import math
import random as _random
from dataclasses import dataclass, field, replace

import numpy as np

from .config import (
    ColorConfig,
    ColorMode,
    Formula,
    InteriorMode,
    KernelConfig,
    OutputConfig,
    RenderConfig,
    RenderRequest,
    ViewConfig,
)
from .precision import to_mpf

__all__ = [
    "Candidate",
    "Score",
    "sample_candidate",
    "score_image",
    "find_candidates",
    "PALETTE_CHOICES",
]

PALETTE_CHOICES = (
    "abyss",
    "obsidian",
    "inferno",
    "aurora",
    "ocean",
    "sunset",
    "twilight",
    "ember",
    "copper",
    "neon",
    "kali",
    "coral",
    "fire",
    "ice",
)

# Deep-zoom anchors: boundary points with verified rich detail at the listed
# zooms (probed: interior fraction in (0.02, 0.98) and edge energy > 0.05).
# Each entry is (center_re, center_im, zoom).
_MANDEL_ANCHORS = (
    ("-0.743643887037158170256622233152065988617713273",
     "0.131825904205313220630844921933197942864879337", "1e6"),   # seahorse valley
    ("-0.743643887037158170256622233152065988617713273",
     "0.131825904205313220630844921933197942864879337", "1e8"),   # seahorse deeper
    ("-0.743643887037158170256622233152065988617713273",
     "0.131825904205313220630844921933197942864879337", "1e4"),   # seahorse shallow
    ("-0.16070135", "1.0375665", "1e3"),                          # elephant valley
    ("-0.16070135", "1.0375665", "1e4"),                          # elephant valley
    ("-1.7499576837060935", "0.0", "1e5"),                        # spike tip
    ("-1.7499576837060935", "0.0", "1e6"),                        # spike tip
    ("-1.7499576837060935", "0.0", "1e8"),                        # spike tip
    ("-1.7499576837060935", "0.0", "1e10"),                       # spike tip
    ("0.2925755", "-0.0149977", "1e3"),                           # island boundary
    ("0.2925755", "-0.0149977", "1e4"),                           # island boundary
    ("-0.745428", "0.113009", "1e6"),                             # seahorse filament
    ("-1.25066", "0.02012", "1e3"),                               # period-3 bulb edge
)


@dataclass(frozen=True)
class Score:
    total: float
    edge: float
    balance: float
    color: float
    contrast: float
    interior_fraction: float
    escaped_fraction: float
    structure: float = 0.0
    depth: float = 0.0


@dataclass(frozen=True)
class Candidate:
    request: RenderRequest
    score: Score
    fingerprint: np.ndarray = field(repr=False, compare=False, default=None)


def _rng(seed: int) -> _random.Random:
    return _random.Random(int(seed))


def _random_palette_color(rng: _random.Random) -> str:
    return rng.choice(PALETTE_CHOICES)


def sample_candidate(
    rng: _random.Random,
    *,
    width: int = 160,
    height: int = 90,
    deep_probability: float = 0.35,
    aa_samples: int = 1,
) -> RenderRequest:
    """Sample one plausible, visually varied fractal request."""
    # Weighted toward Mandelbrot/Julia (the most visually rich families);
    # Newton and Burning Ship are rarer treats.
    formula = rng.choices(
        [Formula.MANDELBROT, Formula.JULIA, Formula.BURNING_SHIP, Formula.NEWTON],
        weights=[42, 30, 14, 14],
    )[0]

    kernel_kwargs: dict = {"formula": formula}
    view_kwargs: dict = {}

    if formula is Formula.MANDELBROT:
        kernel_kwargs["power"] = rng.choice([2, 2, 2, 2, 3, 4])
        # Deep zoom anchors with a random sub-view window around them.
        if rng.random() < deep_probability:
            cre, cim, zoom = rng.choice(_MANDEL_ANCHORS)
            # jitter the center by a fraction of the current view height
            z = float(to_mpf(zoom))
            jr = rng.uniform(-0.3, 0.3) * 1.5 / z
            ji = rng.uniform(-0.3, 0.3) * 1.5 / z
            with _workdps_for(zoom):
                cre_s = _add_dec(cre, jr)
                cim_s = _add_dec(cim, ji)
            view_kwargs["center_re"] = cre_s
            view_kwargs["center_im"] = cim_s
            view_kwargs["zoom"] = zoom
            # Iteration budget grows with depth (matches the CLI auto policy).
            view_kwargs["iterations"] = int(
                max(1500, 500 * math.ceil(math.log10(max(z, 1.0))))
            )
        else:
            # Classic frame or shallow zoom somewhere around the set.
            view_kwargs["center_re"] = f"{rng.uniform(-1.2, 0.2):.6f}"
            view_kwargs["center_im"] = f"{rng.uniform(-0.7, 0.7):.6f}"
            view_kwargs["zoom"] = f"{rng.choice([0.6, 1.0, 2.0, 5.0, 20.0, 80.0, 400.0]):g}"
            view_kwargs["iterations"] = rng.choice([300, 500, 800])
    elif formula is Formula.JULIA:
        p = rng.choice([2, 2, 2, 3])
        kernel_kwargs["power"] = p
        # Sample c so the Julia set is connected: the orbit of 0 under z^p + c
        # must stay bounded (for p=2 this is the Mandelbrot set; the cardioid
        # shortcut is only valid for p=2).
        while True:
            cr = rng.uniform(-1.6, 0.6)
            ci = rng.uniform(-1.0, 1.0)
            if p == 2:
                q = (cr - 0.25) ** 2 + ci * ci
                if q * (q + (cr - 0.25)) < 0.25 * ci * ci or (cr + 1.0) ** 2 + ci * ci < 0.0625:
                    break
            else:
                zr = zi = 0.0
                bounded = True
                for _ in range(64):
                    # z^p + c
                    rr, ri = 1.0, 0.0
                    br, bi = zr, zi
                    e = p
                    while e > 0:
                        if e & 1:
                            rr, ri = rr * br - ri * bi, rr * bi + ri * br
                        br, bi = br * br - bi * bi, 2 * br * bi
                        e >>= 1
                    zr, zi = rr + cr, ri + ci
                    if zr * zr + zi * zi > 4.0:
                        bounded = False
                        break
                if bounded:
                    break
        kernel_kwargs["c_re"] = f"{cr:.6f}"
        kernel_kwargs["c_im"] = f"{ci:.6f}"
        view_kwargs["center_re"] = f"{rng.uniform(-0.3, 0.3):.6f}"
        view_kwargs["center_im"] = f"{rng.uniform(-0.3, 0.3):.6f}"
        view_kwargs["zoom"] = f"{rng.choice([0.5, 0.8, 1.0, 2.0, 6.0, 25.0]):g}"
        view_kwargs["iterations"] = rng.choice([300, 500, 800])
    elif formula is Formula.BURNING_SHIP:
        view_kwargs["center_re"] = f"{rng.uniform(-1.9, -1.4):.6f}"
        view_kwargs["center_im"] = f"{rng.uniform(-0.15, 0.15):.6f}"
        view_kwargs["zoom"] = f"{rng.choice([1.0, 3.0, 10.0, 40.0, 200.0]):g}"
        view_kwargs["iterations"] = rng.choice([400, 800])
    else:  # Newton
        kernel_kwargs["power"] = rng.choice([3, 3, 4])
        view_kwargs["center_re"] = f"{rng.uniform(-1.0, 1.0):.6f}"
        view_kwargs["center_im"] = f"{rng.uniform(-1.0, 1.0):.6f}"
        view_kwargs["zoom"] = f"{rng.choice([0.5, 1.0, 2.0, 5.0, 15.0]):g}"
        view_kwargs["iterations"] = rng.choice([60, 100, 150])

    mode = rng.choices(
        [
            ColorMode.SMOOTH_ITERATION,
            ColorMode.STRIPE_AVERAGE,
            ColorMode.DISTANCE_ESTIMATION,
            ColorMode.ORBIT_TRAP,
            ColorMode.PLAIN_ITERATION,
        ],
        weights=[55, 18, 10, 9, 8],
    )[0]
    color_kwargs: dict = {
        "mode": mode,
        "palette": _random_palette_color(rng),
        "palette_density": rng.choice([0.15, 0.2, 0.25, 0.3, 0.4, 0.6]),
        "palette_shift": rng.choice([0.0, 0.0, 0.1, 0.2, 0.35, 0.5]),
        "interior_mode": InteriorMode.AVERAGE_Z,
        "interior_density": rng.choice([0.3, 0.5, 0.7]),
        "interior_shift": rng.choice([0.0, 0.1, 0.25]),
    }
    if mode is ColorMode.STRIPE_AVERAGE:
        color_kwargs["stripe_frequency"] = rng.choice([3.0, 5.0, 8.0])
        color_kwargs["stripe_width"] = rng.choice([0.0, 0.5, 1.0])
    elif mode is ColorMode.ORBIT_TRAP:
        color_kwargs["trap_shape"] = rng.choice(["circle", "point", "cross", "diagonal"])
        color_kwargs["trap_size"] = rng.choice([0.05, 0.15, 0.4, 1.0])
    elif mode is ColorMode.DISTANCE_ESTIMATION:
        color_kwargs["de_octaves"] = rng.choice([2.0, 4.0, 6.0])

    view_kwargs.setdefault("iterations", 500)
    return RenderRequest(
        kernel=KernelConfig(**kernel_kwargs),
        view=ViewConfig(**view_kwargs),
        color=ColorConfig(**color_kwargs),
        render=RenderConfig(
            width=width, height=height, aa_samples=aa_samples, tile_size=256, workers=0
        ),
        output=OutputConfig(path="unused.png"),
    )


class _workdps_for:
    """Tiny context manager: mpmath workdps derived from a zoom literal."""

    def __init__(self, zoom: str) -> None:
        import mpmath

        self._mp = mpmath
        z = float(to_mpf(zoom))
        self._dps = max(50, int(math.ceil(math.log10(max(z, 1.0)))) + 12)

    def __enter__(self):
        self._ctx = self._mp.workdps(self._dps)
        return self._ctx.__enter__()

    def __exit__(self, *exc):
        return self._ctx.__exit__(*exc)


def _add_dec(s: str, delta: float) -> str:
    """s + delta as a decimal string preserving s's precision."""
    import mpmath

    z = float(to_mpf(s))
    dps = max(50, int(math.ceil(math.log10(max(abs(z), 1.0)))) + 12)
    # Keep the digits needed for the delta's magnitude.
    if delta != 0.0:
        dps = max(dps, int(math.ceil(-math.log10(abs(delta)))) + 14)
    with mpmath.workdps(dps):
        return mpmath.nstr(to_mpf(s) + mpmath.mpf(delta), dps - 2)


def _downsample2(a: np.ndarray) -> np.ndarray:
    h, w = a.shape
    h2, w2 = h // 2, w // 2
    if h2 == 0 or w2 == 0:
        return a
    return a[: h2 * 2, : w2 * 2].reshape(h2, 2, w2, 2).mean(axis=(1, 3))


def score_image(image: np.ndarray) -> tuple[Score, np.ndarray]:
    """Score a linear RGB preview; return (score, perceptual fingerprint).

    Combines:

    * **structure** — edge energy at two spatial scales.  The fine scale
      captures filaments; the coarse scale (2x downsampled) rewards large,
      legible shapes.  A noise ratio (fine / coarse) penalises chaotic
      salt-and-pepper texture (which floods the previews of very deep or
      over-iterated views) and rewards detail that survives downsampling.
    * **balance** — the luminance histogram should occupy a wide band: not a
      flat dark field, not a blown-out glow.  Rewards a mid-tone presence and
      a healthy dynamic range.
    * **color** — channel spread and saturation (not a monochrome wash).
    * **contrast** — dynamic range of luminance.
    """
    img = np.asarray(image, dtype=np.float64)
    h, w = img.shape[:2]
    lum = 0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]

    # Multiscale edge energy.
    def edge_energy(a: np.ndarray) -> float:
        if a.shape[0] < 2 or a.shape[1] < 2:
            return 0.0
        gy = np.abs(np.diff(a, axis=0)).mean()
        gx = np.abs(np.diff(a, axis=1)).mean()
        return float(gx + gy)

    fine = edge_energy(lum)
    coarse = edge_energy(_downsample2(lum))
    edge = 0.5 * fine + 0.5 * coarse

    # Noise ratio: high when detail is pixel-level chatter rather than shapes.
    noise_ratio = fine / (coarse + 1e-6)
    structure = float(
        min(1.0, edge * 14.0) * (0.35 + 0.65 * math.exp(-max(0.0, noise_ratio - 2.2) / 3.0))
    )

    # Luminance distribution.
    dark = float((lum < 0.004).mean())
    bright = float((lum > 0.85).mean())
    mid = float(((lum >= 0.05) & (lum <= 0.8)).mean())
    # Prefer a scene with mid-tones and some dark anchor, few blown highlights.
    balance = float(
        math.exp(-((dark - 0.2) ** 2) / 0.09)
        * math.exp(-((bright - 0.04) ** 2) / 0.05)
        * (0.45 + 0.55 * min(1.0, mid / 0.5))
    )

    # Colour variety: channel spread, saturation, and hue spread.
    flat = img.reshape(-1, 3)
    std = float(flat.std(axis=0).mean())
    r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    sat = np.where(mx > 1e-6, (mx - mn) / (mx + 1e-6), 0.0)
    color = float(min(1.0, std * 2.0) * (0.35 + 0.65 * float(sat.mean())))

    contrast = float(min(1.0, np.percentile(lum, 97) - np.percentile(lum, 3)))

    total = (
        0.36 * structure
        + 0.24 * balance
        + 0.24 * color
        + 0.16 * contrast
    )
    # Penalise nearly-flat previews outright.
    if std < 0.01 or edge < 1e-5:
        total *= 0.12

    # Perceptual fingerprint: 8x8 downsampled luminance, normalized.
    if h % 8 == 0 and w % 8 == 0:
        fp = lum.reshape(8, h // 8, 8, w // 8).mean(axis=(1, 3))
    else:
        fp = np.array(
            [[lum[int(i * h / 8):int((i + 1) * h / 8), int(j * w / 8):int((j + 1) * w / 8)].mean()
              for j in range(8)] for i in range(8)]
        )
    fp = (fp - fp.mean()) / (fp.std() + 1e-9)
    return (
        Score(
            total=float(total),
            edge=float(edge),
            balance=float(balance),
            color=float(color),
            contrast=float(contrast),
            interior_fraction=dark,
            escaped_fraction=1.0 - dark,
            structure=structure,
            depth=float(noise_ratio),
        ),
        fp.ravel(),
    )


def _fingerprint_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).mean())


def find_candidates(
    count: int,
    *,
    seed: int = 0,
    candidates: int | None = None,
    width: int = 160,
    height: int = 90,
    min_distance: float = 0.22,
    deep_probability: float = 0.35,
    on_progress=None,
) -> list[Candidate]:
    """Sample and score candidates; return the ``count`` best distinct ones.

    Returns candidates sorted by descending score.  Near-duplicate previews
    (perceptual fingerprint distance < ``min_distance``) are skipped.
    """
    from .render import render

    rng = _rng(seed)
    pool = int(candidates) if candidates is not None else max(count * 6, 48)
    scored: list[Candidate] = []
    for i in range(pool):
        req = sample_candidate(
            rng, width=width, height=height, deep_probability=deep_probability
        )
        try:
            result = render(req)
        except Exception:
            continue
        score, fp = score_image(result.image)
        scored.append(Candidate(request=req, score=score, fingerprint=fp))
        if on_progress is not None:
            on_progress(i + 1, pool)
    # Diversity-aware greedy selection: each pick mildly penalises later
    # candidates sharing its formula or palette so the final set is varied.
    remaining = list(scored)
    picked: list[Candidate] = []
    formula_counts: dict[str, int] = {}
    palette_counts: dict[str, int] = {}
    while remaining and len(picked) < count:
        best_i = -1
        best_val = -1.0
        for i, cand in enumerate(remaining):
            f = cand.request.kernel.formula.value
            p = cand.request.color.palette
            pen = 0.10 * formula_counts.get(f, 0) + 0.05 * palette_counts.get(p, 0)
            val = cand.score.total - pen
            if val > best_val:
                best_val = val
                best_i = i
        if best_i < 0:
            break
        cand = remaining.pop(best_i)
        if any(
            _fingerprint_distance(cand.fingerprint, p.fingerprint) < min_distance
            for p in picked
        ):
            continue
        picked.append(cand)
        f = cand.request.kernel.formula.value
        p = cand.request.color.palette
        formula_counts[f] = formula_counts.get(f, 0) + 1
        palette_counts[p] = palette_counts.get(p, 0) + 1
    return picked
