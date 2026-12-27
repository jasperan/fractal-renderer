# Changelog

## 0.2.0

### Changed

- The default colors are now the `garnet` look. `--look none` brings back the plain ones. Parameter files with a
  `[color]` table and commands with `--coloring` look as before.
- Applying a look resets everything another look may have set.
- `--tile` defaults to automatic.

### Added

- `explore`: an interactive viewer in the browser.
- `film`: keyframe zoom films with changing looks, a drifting or swaying camera, Newton, and 10-bit HDR.
- `locate`: finds and frames the minibrot in a view.
- Looks, relief lighting, boundary ink, analytic palette filtering, equalized iteration scale.
- Mandelbrot and Julia zooms past 1e300.
- `--device gpu|auto` on NVIDIA cards (`cuda` extra).
- Faster deep zooms by skipping iterations, for every escape-time formula.

### Fixed

- Julia sets: distances were off by up to 4x, and `c` was rounded to 50 digits, which changed the picture on zooms
  deeper than that.
- Burning Ship and Julia deep zooms lost precision from about 1e13.
- Newton zooms with a power that is not a power of two lost precision from about 1e12.
