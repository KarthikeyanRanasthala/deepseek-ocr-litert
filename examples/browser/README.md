# Minimal Browser WebGPU Demo (`@litert-lm/core`)

Minimal TypeScript browser demo running **`baidu/Unlimited-SVG`** directly on Google's official **`@litert-lm/core`** WebGPU package — with zero custom inference SDK or wrapper.

## Requirements

- Chromium / Google Chrome with WebGPU enabled (`shader-f16` supported; verified on physical Apple MacBook Pro M4 Pro, macOS 27.3, pinned `@litert-lm/core@0.22.0-nightly.20261220`).
- A browser-preset all-inline `.litertlm` artifact (`max_active_buffer <= 96 MiB`) built directly from `baidu/Unlimited-SVG`:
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
# Optionally symlink your browser-preset artifact into public/ so the default URL works:
mkdir -p public
ln -sf ../../../artifacts/unlimited-svg-m7-browser-8k-int4_b32.litertlm public/
npm run dev
```

Open the printed `http://localhost:5173` URL in Chrome, click **Load Model (WebGPU)** (or pick the local `.litertlm` file directly), upload an image, and click **Generate SVG**.

## Security Note on Untrusted Model Output

LLM-generated SVG markup is treated as untrusted input. `src/preprocess.ts` parses the XML with `DOMParser` (rejecting `<!DOCTYPE` / `<!ENTITY`), enforces a **strict static SVG allowlist** of geometry/presentation tags and attributes — stripping `<script>`, `<style>`, `<foreignObject>`, `<iframe>`, `<link>`, `<meta>`, `<base>`, SMIL animation tags (`<animate*>`, `<set>`, `<mpath>`, `<discard>`), `<a>`, `<image>`, `<feImage>`, non-SVG namespaces, `on*` event handlers, non-local `href`/`src`/`xlink:*` references (including custom namespace prefixes), and non-local `url(...)` / `@import` style directives — and renders the sanitized SVG strictly via `<img src="blob:image/svg+xml">` (where browsers block script execution and external subresource fetches).

> **Note on downloaded files:** Even after allowlist sanitization, downloaded standalone `.svg` files should still be treated as untrusted model output. Inspect or re-sanitize them before embedding directly inline in third-party HTML documents or serving from sensitive origins.
