# Evaluation & Regression Image Fixtures

This directory contains 9 PNG test fixtures and the 8-fixture evaluation manifest (`eval_manifest.json`) used across unit tests, parity checks, Milestone 1–7 benchmarks, and cross-platform device verification.

## Fixture Provenance, Checksums & Licensing

| File | Dimensions / Mode | Size (bytes) | SHA-256 | Origin / Generator | License & Notes |
| :--- | :--- | ---: | :--- | :--- | :--- |
| `play_icon.png` | `512 × 512` RGB | 3,779 | `fbba278f914ff9deb42c3c62a29a042c3f5a805643ac5bdeaf1934f5676d5614` | Synthetic blue rounded-square play button icon (`Pillow` geometric drawing; reproducible via `scripts/generate_eval_fixtures.py --include-core`) | Apache-2.0 (this repository) |
| `bar_chart.png` | `640 × 480` RGB | 2,078 | `84149fd5928ad1e7c6da38398ca44bff10623e2db09d28b136fcf0b680b50a77` | Synthetic 4-bar column chart (`Pillow` geometric drawing; reproducible via `scripts/generate_eval_fixtures.py --include-core`) | Apache-2.0 (this repository) |
| `unlimited_svg_logo.png` | `2049 × 376` RGBA | 129,618 | `e1c533934d3d5abaa1666c8ce858d4f2195b14471c7e3b8f3da772972359652d` | Verbatim byte-identical copy of `baidu/Unlimited-SVG/assets/logo.png` (`rev 63a509cb`) displaying the **Baidu 百度 \| ERNIE** brand marks (not `"Unlimited"` / `"SVG"` text) | MIT (`baidu/Unlimited-SVG`, Copyright (c) 2026 Baidu). **Trademark note:** displays Baidu / ERNIE trademarks; MIT does not grant trademark rights. |
| `gradient_badge.png` | `512 × 512` RGB | 91,712 | `c2d04539dfa48dd5f7246d26b1a50caf5128ce1598e43c2ebeefa497e66c275e` | Synthetic multi-stop linear/radial gradient shield SVG rasterized via headless Chrome (`scripts/generate_eval_fixtures.py`) | Apache-2.0 (this repository) |
| `flowchart_diagram.png` | `800 × 520` RGB | 37,412 | `5fdf91bdb8562ec8e46c959499e1bfa0cc69fe28b1045ef13e21608beded24af` | Synthetic Sparse MoE pipeline flowchart SVG with small text labels rasterized via headless Chrome (`scripts/generate_eval_fixtures.py`) | Apache-2.0 (this repository) |
| `annotated_line_chart.png` | `760 × 480` RGB | 28,239 | `84dfb11611f643499a9bc9969c5bb9f3ff92f794118784901e8c3421e7819138` | Synthetic dual-series line chart SVG with axes, gridlines, legend, and annotations rasterized via headless Chrome (`scripts/generate_eval_fixtures.py`) | Apache-2.0 (this repository) |
| `complex_illustration.png` | `800 × 560` RGB | 39,324 | `8c87b869b132f55dcd1acdb69bd78a5b125fe8b71fc1c3b6ed3b64973b2ee9a5` | Synthetic mountain/sunset/lake/sailboat scenic vector illustration SVG rasterized via headless Chrome (`scripts/generate_eval_fixtures.py`) | Apache-2.0 (this repository) |
| `natural_photo_scene.png` | `640 × 480` RGB | 482,946 | `aec5fd0a8188bc4d34baea6e31d861f83986f3600c56a75867e5b831c084d1fe` | **Procedurally generated synthetic landscape** — deterministic NumPy + Pillow coastal sunset scene with multi-octave cloud noise, ocean ripples, and simulated sensor grain (`make_natural_photo_scene` in `scripts/generate_eval_fixtures.py`). **NOT a real photograph.** | Apache-2.0 (this repository) |
| `dense_infographic.png` | `1200 × 900` RGB | 123,578 | `777f9f199ff14786e532bdcf7ae07783f3bff98c23fa66132ea0ff2ef93a1d48` | Synthetic 16-node dashboard infographic used as the Milestone 5 `>8K`-token long-context stress fixture (excluded from the 8-fixture `eval_manifest.json`; reproducible via `scripts/generate_eval_fixtures.py --include-core`) | Apache-2.0 (this repository) |

## Manifest & Regeneration Notes

- `eval_manifest.json` lists the 8 standard Milestone 4 evaluation fixtures (all fixtures above except `dense_infographic.png`, which is evaluated separately in `scripts/benchmark_long_context.py`).
- In `eval_manifest.json`, `unlimited_svg_logo.png` intentionally sets `"expected_labels": []` because the asset renders the `Baidu 百度 | ERNIE` brand marks as vector paths rather than `"Unlimited"` or `"SVG"` text (setting `"SVG"` previously caused a false-positive match against `<svg>` markup).
- Running `uv run python scripts/generate_eval_fixtures.py` regenerates the 5 expanded Milestone 4 fixtures (`gradient_badge.png`, `flowchart_diagram.png`, `annotated_line_chart.png`, `complex_illustration.png`, `natural_photo_scene.png`) and `eval_manifest.json` **without** overwriting the committed core fixtures (`play_icon.png`, `bar_chart.png`, `dense_infographic.png`).
- Pass `--include-core` (ideally with `--out-dir <tmp>`) to also synthesize `play_icon.png`, `bar_chart.png`, and `dense_infographic.png`. Do **not** overwrite committed PNGs unless intentionally re-baselining historical SSIM/PSNR benchmarks.
- Real photographic and multi-domain benchmark images are **not** committed to this repository; fetch the 50-image stratified subset of `ernie-research/Unlimited-SVG-Bench` via `uv run python scripts/fetch_bench_50.py` using `benchmarks/unlimited_svg_bench_50_manifest.json`.
