# Browser WebGPU App (`@litert-lm/core`)

TypeScript web app that runs **`baidu/Unlimited-SVG`** directly on Google's official **`@litert-lm/core`** WebGPU package, with zero custom inference SDK or wrapper. The same build runs locally and as the Hugging Face Static Space [`karthikeyan-ranasthala/Unlimited-SVG-LiteRT-WebGPU`](https://huggingface.co/spaces/karthikeyan-ranasthala/Unlimited-SVG-LiteRT-WebGPU).

## Requirements

- Desktop Chrome or Edge with WebGPU (`shader-f16` recommended) and 16+ GB of RAM. Verified on a physical Apple MacBook Pro M4 Pro, macOS 27.3, with pinned `@litert-lm/core@0.22.0-nightly.20261220`. Mobile browsers are untested.
- A browser-preset, all-inline `.litertlm` model (`max_active_buffer <= 96 MiB`). The app downloads the published ones from [`karthikeyan-ranasthala/Unlimited-SVG-LiteRT-LM`](https://huggingface.co/karthikeyan-ranasthala/Unlimited-SVG-LiteRT-LM) and caches them in the browser, or you can build one from `baidu/Unlimited-SVG`:
  ```sh
  # Recommended 8K browser artifact (2.736 GB, 179.9 tok/s, 10.67 GB 7-proc Chrome peak, SSIM 0.9919)
  uv run python scripts/build_unlimited_svg.py \
    --preset browser \
    --out artifacts/unlimited-svg-m7-browser-8k-int4_b32.litertlm

  # Lower-memory 4K variants (9.99 GB peak @ 193.1 tok/s int4_b32; 9.05 GB peak @ 181.2 tok/s int4_b128)
  uv run python scripts/build_unlimited_svg.py \
    --preset browser --max-seq-len 4096 \
    --out artifacts/unlimited-svg-m7-browser-4k-int4_b32.litertlm
  ```

## Verified Live Browser Results (MacBook Pro M4 Pro, Chrome WebGPU)

- End-to-end Playwright smoke test (`scripts/smoke_test_browser_demo.mjs`): Engine ready in `13.94 s`, `Wall TTFT: 4.24 s`, **`189.5 tok/s`** streaming decode, sanitized SVG rendered via isolated `<img src="blob:image/svg+xml">` at `1024×1024`, Download button active, `0` page errors.

## Run Locally

```sh
cd examples/browser
npm install
npm run dev
```

Open the printed `http://localhost:5173` URL in Chrome, click **Load Model**, then click **Generate SVG**. An example image is already selected.

On localhost, the app uses `artifacts/unlimited-svg-m7-browser-8k-int4_b32.litertlm` from this repository if you have built it. Otherwise it selects the published 8K model. Don't put model files in `public/`: Vite copies that folder into `dist/`, so `npm run build` stops if it finds one there.

## Test

```sh
npm test   # needs Google Chrome; no model or GPU
```

This serves the app source with Vite, replaces `@litert-lm/core` with a stub that streams a fixed SVG, and checks `src/layers.ts` and the Layers panel in headless Chrome. For real inference, use `scripts/smoke_test_browser_demo.mjs`.

## Deploy the Static Space

```sh
npm run build   # writes dist/ with relative URLs, the WASM runtime, and the example images
```

The Space contains the contents of `dist/`, plus [HF_SPACE_README.md](HF_SPACE_README.md) uploaded as `README.md`. No COOP/COEP headers are needed, because this `@litert-lm/core` build doesn't use `SharedArrayBuffer`.

## Implementation Notes

- **Precision:** the app never passes `activationDataType`. The model metadata keeps the decoder in FP32, which it needs to avoid repetition loops.
- **Temperature:** the model metadata sets a `GREEDY` sampler, and sampler fields left unset inherit from it. Setting only `temperature` therefore has no effect. For values above 0, the app also sets `type: TOP_P`, `k: 64`, `p: 0.95`, and a random seed.
- **Compare view:** the model always writes a square canvas with the input letterboxed inside it, so the SVG of a non-square image has empty bands on two sides.
- **Layers panel:** each direct child of `<svg>` that draws something is a layer, which matches the named `<g id="…">` groups the model writes. `src/layers.ts` derives filtered copies of the sanitized SVG as strings, and `src/layers-panel.ts` holds the panel's state. Hover spotlights a layer, a click solos it, the eye hides it, and **Play build** adds layers one at a time. Copy and Download leave out hidden layers. A hidden layer that a visible one references moves into `<defs>`.
- **Streaming preview:** each preview tick closes the elements that are still open, then sanitizes the result, so a layer appears while its `<g>` is being written.
- **Examples:** `public/examples/` holds seven Apache-2.0 images copied from [`tests/fixtures/`](../../tests/fixtures/README.md).

## Security Note on Untrusted Model Output

LLM-generated SVG markup is treated as untrusted input. `src/preprocess.ts` parses the XML with `DOMParser` (rejecting `<!DOCTYPE` / `<!ENTITY`), enforces a **strict static SVG allowlist** of geometry/presentation tags and attributes — stripping `<script>`, `<style>`, `<foreignObject>`, `<iframe>`, `<link>`, `<meta>`, `<base>`, SMIL animation tags (`<animate*>`, `<set>`, `<mpath>`, `<discard>`), `<a>`, `<image>`, `<feImage>`, non-SVG namespaces, `on*` event handlers, non-local `href`/`src`/`xlink:*` references (including custom namespace prefixes), and non-local `url(...)` / `@import` style directives — and renders the sanitized SVG strictly via `<img src="blob:image/svg+xml">` (where browsers block script execution and external subresource fetches). Layer previews follow the same path: every hover, solo, hide, and build step is a new `<img>` blob. Layer names reach the page only as text, and swatches only as `background-color` values.

> **Note on downloaded files:** Even after allowlist sanitization, downloaded standalone `.svg` files should still be treated as untrusted model output. Inspect or re-sanitize them before embedding directly inline in third-party HTML documents or serving from sensitive origins.
