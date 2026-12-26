# Golden image

`mandelbrot_ultra_96x64.png` is the committed reference for
`tests/test_golden.py::test_golden_image`: a 96x64, aa=1, 256-iteration
Mandelbrot render with the built-in `ultra` palette, generated from
`tests/golden/params.toml`.

The test compares the newly rendered PNG against the committed reference with
a tolerance of `2 / 65535` (2 LSB of 16-bit) per channel, so minor libm /
numba / BLAS differences across machines do not cause false failures while any
real regression in coordinates, iteration, smoothing, palette or PNG encoding
still shows up.

## Regenerating the golden

Only regenerate after an intentional, reviewed change to rendering behavior
(kernels, coloring, palettes, coordinates, PNG encoding). Run from the repo root:

```bash
cd /home/ubuntu/personal/fractal-renderer
uv run python -m fractal_renderer.cli render tests/golden/params.toml \
  --output tests/golden/mandelbrot_ultra_96x64.png
```

`params.toml` pins every parameter that affects pixels (`width`, `height`,
`aa_samples=1`, `iterations=256`, `palette="ultra"`, `tile_size=32`,
`workers=1`, `seed=0`), so the output is byte-deterministic on a given machine
and within a couple of LSB across machines. The PNG is written by
`fractal_renderer.output.write_png16` (16-bit RGB, color type 2, deterministic
zlib level 6), with no metadata, so the file is fully reproducible.
