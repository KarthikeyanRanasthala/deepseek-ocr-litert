# Upstream Issue Draft (`google-ai-edge/LiteRT-LM`): WebGPU `WeightLoader::UploadWeightsOnWeb` Fails on Models with Mixed Inline/Externalized Weights & Retains Duplicate Decoder Host Memory

> **Status:** Draft saved locally per project policy — not yet submitted externally.

## Summary

Running multimodal MoE `.litertlm` models (`baidu/Unlimited-SVG`, 2.5–2.9 GB) in Chrome WebGPU via `@litert-lm/core@0.22.0-nightly.20261220` reveals two actionable issues in the WebGPU runtime:

1. **Bug — Mixed externalized + inline `.litertlm` sections fail during WebGPU init:**
   When a `.litertlm` package externalizes non-MoE FC weights into `TFLiteWeights:tf_lite_prefill_decode` while keeping `CUSTOM "moe"` weights inline inside `TFLiteModel:tf_lite_prefill_decode` (`externalize_moe_weights=False`, required for GPU), `@litert-lm/core` fails at `Engine.create()` inside `WeightLoader::UploadWeightsOnWeb` / `llm_litert_compiled_model_executor.cc:356`:
   ```
   Failed to upload weights on Web
   Failed to create WebGPU weight loader
   ```
   Workaround today: pack all weights inline (`weights_in_model_graph=True`, zero `TFLiteWeights` sections), which passes end-to-end on Chrome WebGPU at **180–193 tok/s** (`SSIM = 0.9919`).

2. **Memory Optimization — Decoder FlatBuffer bytes remain resident in host WASM/JS memory after WebGPU shader compilation:**
   With the all-inline workaround (`2.51–2.74 GB` `.litertlm`), end-to-end Chrome multi-process unified memory (`phys_footprint` across all 7 Chrome processes on Apple M4 Pro) reaches:
   - `8K int4_b32` (`2.736 GB` file): **`10.665 GB` `phys_footprint`** (`7.672 GB` host RSS) — vs `3.70 GB` native macOS `litert-lm==0.21.0`.
   - `4K int4_b32` (`2.734 GB` file): **`9.989 GB` `phys_footprint`** (`7.629 GB` host RSS).
   - `4K int4_b128` (`2.507 GB` file): **`9.052 GB` `phys_footprint`** (`6.909 GB` host RSS).
   The ~`5–6 GB` gap vs native macOS (`3.24–3.70 GB`) stems from retaining CPU-side copies of the inlined FlatBuffer / Emscripten virtual FS slices after WebGPU buffers have been uploaded and compiled, preventing 16 GB consumer laptops from comfortably running 2.5–3 GB browser multimodal models.

## Reproduction

- **Runtime:** `@litert-lm/core@0.22.0-nightly.20261220`
- **Browser / OS / GPU:** Google Chrome (macOS 27.3 `arm64`, Apple M4 Pro 48 GB, WebGPU-over-Metal)
- **Failing artifact (mixed layout):** `unlimited-svg-m4-8k-int4_b32.litertlm` (`2.884 GB`, `TFLiteWeights` sections present for non-MoE FCs, MoE weights inline) -> `Engine.create({ backend: Backend.GPU, visionBackend: Backend.GPU })` fails with `Failed to upload weights on Web`.
- **Passing artifact (all-inline layout):** `unlimited-svg-m7-browser-8k-int4_b32.litertlm` (`2.736 GB`, zero `TFLiteWeights` sections, max active GPU buffer `96.00 MiB`) -> `Engine.create` succeeds (`8.53 s`), runs 2048×2048 DeepEncoder + 12-layer Sparse MoE at `179.9 tok/s`, valid XML SVG (`SSIM = 0.9919`).

## Proposed Upstream Fixes

1. **`WeightLoader::UploadWeightsOnWeb`:** Allow partial/mixed externalized weight sections (`TFLiteWeights` + inline FlatBuffer constant buffers in the same `TFLiteModel` section) instead of assuming all weight buffers reside exclusively in `TFLiteWeights` when a `TFLiteWeights` section is present.
2. **Release host staging buffers after WebGPU compilation:** Stream `TFLiteModel` / `TFLiteWeights` chunks directly into `GPUBuffer`s and drop/unmap the Emscripten/WASM staging `ArrayBuffer` once `CompiledModel` creation completes, cutting browser multi-process memory by ~`2.5–5.0 GB` on 2.5–3.5 GB models.
