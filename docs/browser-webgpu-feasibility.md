# Browser WebGPU Feasibility & Demonstration Report (`@litert-lm/core`)

> **Executive Summary:** Unmodified upstream **`@litert-lm/core@0.22.0-nightly.20261220`** runs our **full `2048 × 2048` `baidu/Unlimited-SVG` multimodal VLM end-to-end LIVE in Google Chrome WebGPU** on Apple M4 Pro at **`179.9–193.1 approx. tok/s (chunks/s)` (`2.1×–2.3×` faster than `linoyts/Unlimited-SVG-ONNX` in the exact same browser)** with **zero custom C++ runtime modifications** and a **maximum estimated static active tensor size of `96.0 MiB` (assuming fused `odml.sdpa_transposed` and FP16 vision activations; enforced `<= 96 MiB` in `tests/test_presets_and_buffers.py`)** via our reproducible `--preset browser` exporter and minimal TypeScript demo ([examples/browser/](../examples/browser/)). Browser-to-browser, Chrome 7-process `phys_footprint` is **`9.99–10.67 GiB`** for recommended `int4_b32` (`9.05 GiB` for `int4_b128`) — currently higher than ONNX WebGPU's `8.24 GiB`.

---

## 1. Verified Hardware & Browser Environment

- **Physical Device Verified:** Apple MacBook Pro M4 Pro (48 GB unified memory, macOS 27.3 `arm64`)
- **Browser:** Google Chrome (ANGLE Metal WebGPU, `shader-f16 = true`, `Subgroups Enabled!`)
- **Official LiteRT-LM Web Package:** `@litert-lm/core@0.22.0-nightly.20261220` (used directly — zero custom inference SDK or wrapper)
- **Reference Browser Baseline:** `linoyts/Unlimited-SVG-ONNX` (`q4f16`, `2.503 GB`) via `@huggingface/transformers@4.3.2` + `onnxruntime-web` on the exact same M4 Pro Chrome instance (`artifacts/bench_onnx_webgpu_scored.json`)
- **Minimal Demo & Automated Smoke Verification:**
  - App: [examples/browser/](../examples/browser/) (`index.html`, `src/main.ts`, `src/preprocess.ts`, `vite.config.ts`)
  - Automated Playwright Chrome WebGPU UI smoke test (`scripts/smoke_test_browser_demo.mjs` → `artifacts/milestone7_browser_demo_smoke.json`):
    - **Status:** `PASS` (`0` page errors)
    - **Load:** `Engine ready on WebGPU in 13.94s (ctx=8192)`
    - **Generation (`play_icon.png`):** `Prep: 58ms | Wall TTFT: 4.24s | Chunks: 241 | Decode: 189.5 approx. tok/s (chunks/s) | Total: 5.51s | Valid XML: true`
    - **Safe Preview & Download:** Sanitized 603-char SVG rendered inside isolated `<img id="svgPreview" src="blob:image/svg+xml">` (`1024×1024` natural dimensions, scripts/event handlers/external URLs stripped in `src/preprocess.ts`), Download SVG enabled.

---

## 2. Milestone 7 Browser Memory Optimization Experiments (Artifact-Level)

Starting from Milestone 6's `allinline_8k_int4_b32` (`2.884 GB`, `11.60 GiB` Chrome 7-process `phys_footprint`, `192.0 MiB` max estimated static active tensor), we ran controlled, reproducible artifact-level experiments (`artifacts/milestone7_browser_mem_experiments.json`) applying:
1. **`--vocab-quant int4_b32`** (`lm_head` + `embed_tokens`: `157.81 MiB` INT8 → `78.91 MiB` weights + `9.86 MiB` FP16 scales = `88.77 MiB` each, `−147 MB` total file & WASM staging delta)
2. **`--vision-chunk-h 2`** (`SAMGlobalBlock` FP16 score estimate `192.0 → 96.0 MiB`, bringing maximum estimated static active tensor size to `<= 96.0 MiB` for 128 MiB-capped WebGPU adapters)
3. **`--max-seq-len 4096`** (`−480 MiB` FP32 KV cache) and **`--moe-quant int4_b128`** (`−227 MB` MoE scales)

### Controlled Head-to-Head Chrome WebGPU Results (Apple M4 Pro, `play_icon.png`, Unmodified Runtimes)

| Artifact & Browser Runtime | Disk Size | Max Est. Active Tensor | Cold Init | Wall TTFT | Streaming Speed (`approx. tok/s` / `chunks/s`) | Wall Total | Chrome 7-Proc `phys_footprint` (RSS) | Delta vs M6 | Strict XML | Rendered SSIM / PSNR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| *M6 baseline: `allinline_8k_int4_b32`* | 2.884 GB | 192.0 MiB | 7.74 s | 4.31 s | 181.3 approx. tok/s | 5.63 s | 11.60 GiB (`8.44 GiB`) | — | Yes | `0.9943 / 34.02 dB` |
| **`m7-browser-8k-int4_b32`** *(Default 8K Web)* | **2.736 GB** | **96.0 MiB** | 8.53 s | 4.42 s | **179.9 approx. tok/s** | 5.75 s | **10.67 GiB** (`7.67 GiB`) | **`−0.93 GiB`** | **Yes (603 B)** | **`0.9919 / 32.29 dB`** |
| **`m7-browser-4k-int4_b32`** *(Low-RAM Web)* | **2.734 GB** | **96.0 MiB** | 8.53 s | 4.25 s | **193.1 approx. tok/s** | **5.49 s** | **9.99 GiB** (`7.63 GiB`) | **`−1.61 GiB`** | **Yes (603 B)** | **`0.9919 / 32.29 dB`** |
| **`m7-browser-4k-int4_b128`** *(Min-RAM Web)* | **2.507 GB** | **96.0 MiB** | **7.93 s** | **4.20 s** | **181.2 approx. tok/s** | 5.53 s | **9.05 GiB** (`6.91 GiB`) | **`−2.55 GiB`** | **Yes (603 B)** | `0.9867 / 29.28 dB` |
| *Reference: ONNX WebGPU (`linoyts` `q4f16`)* | 2.503 GB | — | **2.32 s** | **3.54 s** | 83.8 tok/s | 6.57 s | **8.24 GiB** (`6.47 GiB`) | — | Yes | `0.9819 / 27.49 dB` |

> **Key Takeaways:**
> - Artifact-level optimizations alone cut Chrome 7-process `phys_footprint` by **`−0.93` to `−2.55 GiB`** (`11.60 → 10.67 / 9.99 GiB` for recommended `int4_b32`; `9.05 GiB` for `int4_b128`), established a `<= 96.0 MiB` static active tensor ceiling, and reached **`193.1 approx. tok/s (chunks/s)`** (**`2.30×` faster than ONNX WebGPU**) while retaining `SSIM = 0.9919`.
> - Browser-to-browser, LiteRT-LM currently uses **`0.81–2.43 GiB` more Chrome RAM** than ONNX WebGPU (`9.05–10.67 GiB` vs `8.24 GiB`), and ~`5.8–6.7 GiB` more than native macOS `litert-lm` (`3.24–3.71 GiB`). External decoder weight streaming already exists in `LiteRT-LM` (`engine_advanced_impl.cc:1034–1043`), but the `UploadWeightsOnWeb` mixed inline+external quantized weight bug ([`google-ai-edge/LiteRT#13458`](https://github.com/google-ai-edge/LiteRT/issues/13458), [local copy](upstream/upstream-issue-webgpu-upload-weights-and-host-memory.md)) currently forces all-inline packing; Wasm heap retention is separately tracked in [`google-ai-edge/LiteRT#13030`](https://github.com/google-ai-edge/LiteRT/issues/13030) (our earlier host-memory draft in [upstream-issue-webgpu-decoder-host-memory.md](upstream/upstream-issue-webgpu-decoder-host-memory.md) was archived after confirming `ModelResourcesStreaming::ReleaseWeights` only frees external `TFLiteWeights` storage, not inline `model_buffers_`).

---

## 3. Isolated Probe Matrix (Milestone 6 — Chrome WebGPU Experiments)

*(Full evidence in `artifacts/milestone6_browser_webgpu_probes.json`, `artifacts/milestone6_browser_vision841_probe.json`, `artifacts/milestone6_browser_warm_b32.json`, and `artifacts/milestone7_browser_mem_experiments.json`.)*

| # | Probe | Runtime | Packing | Result | Exact Measured Diagnostic |
| :-: | :--- | :--- | :--- | :---: | :--- |
| 1 | `tiny_moe_{fp32,int8_ch,int4_b32,int4_b128}` inline | `@litertjs/core@2.6.0` | Inline | **FAIL** | Stale parser / Asyncify readback error (`elapsed=103–111 ms`) → `silu` MoE fixed in `@litert-lm/core@0.22.0-nightly`. |
| 2 | `tiny_moe` externalized (`ext_moe=True`) | `@litertjs/core@2.6.0` / `@litert-lm/core` | `ext_moe=True` | **FAIL** | `CUSTOM moe: moe v1 expects constant quantized weights.` (`b/585390762`) → WASM OOB (`elapsed=75–76 ms` / `363–374 ms`). |
| 3 | Real `tf_lite_vision_adapter` (`0.17 MB`) & `tf_lite_embedder` (`165 MB` ext) | `@litertjs/core@2.6.0` | Inline / Ext | **PASS** | `compile=83 ms / 523 ms`, `run=9 ms / 4 ms`, `0` NaNs. |
| 4 | Minimal 2-layer sparse MoE (`int8_ch`, `int4_b32`) | `@litert-lm/core@0.22.0-nightly` | All-inline | **PASS** | **`init=374–378 ms`** (`gen=276–417 ms`), 0 fallback warnings, `silu` MoE + `odml.sdpa_transposed` + inline FP32 RoPE 100% WebGPU. |
| 5 | Existing desktop mixed `.litertlm` (`TFLiteWeights` + inline MoE) | `@litert-lm/core@0.22.0-nightly` | Mixed | **FAIL** | `external_weight_loader_litert.cc:1152: WeightLoader::UploadWeightsOnWeb failed: Could not find WeightInfo for buffer ID.` (`elapsed=1,650–1,672 ms`). |
| 6 | Full `2048×2048` multimodal (`m7-browser-*` presets) | `@litert-lm/core@0.22.0-nightly` | All-inline (`<=96.0 MiB` est.) | **PASS** | `179.9–193.1 approx. tok/s`, `9.05–10.67 GiB` Chrome `phys_footprint`, `SSIM = 0.9867–0.9919`. |

---

## 4. Ranked Remaining Upstream Browser Engineering Changes

| Priority | Change | Layer | Ecosystem Impact | Difficulty | Status |
| :-: | :--- | :---: | :---: | :---: | :--- |
| **1** | `--preset browser` (`all_inline`, `chunk_h=2`, `int4_b32` vocab, `<= 96.0 MiB` static est.) + minimal official-SDK TypeScript demo | **Artifact-level (this repo)** | **Very High** | Low | **DONE & VERIFIED LIVE** (`179.9–193.1 approx. tok/s`, `examples/browser/`) |
| **2** | Fix `SharedMemoryManager` / `UploadWeightsOnWeb` forwarding `kInvalidExternalBufferId` for inline quantized weights when external weights exist | Upstream C++ (`LiteRT`) | **High** | Low–Medium | **FILED:** [`google-ai-edge/LiteRT#13458`](https://github.com/google-ai-edge/LiteRT/issues/13458) ([local copy](upstream/upstream-issue-webgpu-upload-weights-and-host-memory.md)) |
| **3** | Profile per-stage Wasm heap (`HEAPU8.byteLength`) vs GPU allocations once `#13458` unblocks streamed external weights | Upstream C++ (`LiteRT` / `LiteRT-LM`) | **High** | Medium | Tracked upstream via [`google-ai-edge/LiteRT#13030`](https://github.com/google-ai-edge/LiteRT/issues/13030) ([archived local notes](upstream/upstream-issue-webgpu-decoder-host-memory.md)) |
| **4** | Support externalized `CUSTOM "moe"` weights on WebGPU (`b/585390762`) | Upstream C++ (`LiteRT` / ML Drift) | **Very High** (unlocks `int8_ch` & >2 GiB MoE models on Web) | High | Tracked as **`BLK-01`** |
| **5** | Pin stable `@litert-lm/core@0.22.0` once upstream promotes nightly | Upstream Release | Medium | Zero | Waiting on upstream npm promotion |
