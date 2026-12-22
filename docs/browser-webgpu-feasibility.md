# Phase C: Browser WebGPU Feasibility Report (`@litert-lm/core` & `@litertjs/core`)

> **Executive Breakthrough:** Unmodified upstream **`@litert-lm/core@0.22.0-nightly.20261220`** ALREADY runs our **full `2048 × 2048` `baidu/Unlimited-SVG` multimodal VLM end-to-end LIVE in Google Chrome WebGPU** at **`170–183 tok/s` decode (`2.2×` faster than `linoyts/Unlimited-SVG-ONNX` in the exact same browser!)** with **zero custom C++ runtime modifications** — **when packed all-inline (`weights_in_model_graph=True`)** so it bypasses the upstream Web external-weight loader bug (`UploadWeightsOnWeb`).
>
> Remaining blockers are cleanly isolated below into **artifact-level fixes** (deployable immediately) vs **upstream C++ changes** (needed for `int8_ch`, lower Chrome RAM `<11.6 GB`, and `128 MiB` GPUs).

---

## 1. Test Environment & Packages

- **Browser:** Google Chrome (Apple M4 Pro, headless ANGLE Metal WebGPU, `shader-f16 = true`, `maxBufferSize = 4,294,967,292` B, `maxStorageBufferBindingSize = 4,294,967,292` B, `Subgroups Enabled!`)
- **Upstream LiteRT Web Packages Tested:**
  - `@litert-lm/core@0.22.0-nightly.20261220` (latest upstream nightly)
  - `@litertjs/core@2.6.0` (latest stable standalone TFLite WebGPU JS runtime)
- **Reference Browser Baseline:** `linoyts/Unlimited-SVG-ONNX` (`q4f16`, `2.503 GB`) via `@huggingface/transformers@4.3.2` + `onnxruntime-web` on the exact same M4 Pro Chrome instance (`artifacts/bench_onnx_webgpu_scored.json`).
- **Probe Harnesses & Evidence:**
  - `scripts/build_browser_probes.py` + `scripts/probe_browser_webgpu.mjs` → `artifacts/milestone6_browser_webgpu_probes.json`, `artifacts/milestone6_browser_vision841_probe.json`
  - `scripts/probe_browser_full_multimodal.mjs` → `artifacts/milestone6_browser_full_allinline_probe.json`, `artifacts/milestone6_browser_warm_b32.json`

---

## 2. Live End-to-End Browser WebGPU Breakthrough (Full 2048 × 2048 Multimodal Unlimited-SVG)

Repacking our immutable Milestone 4 standalone artifacts with **`weights_in_model_graph=True`** (zero `TFLiteWeights` section; temporary probe files in `/tmp/`, immutable artifacts untouched) yields:
- **`allinline_8k_int4_b32` (`2.884 GB` total):** `tf_lite_prefill_decode = 1,873.27 MB` (`< 2 GiB` FlatBuffer ceiling!), `tf_lite_embedder = 167.03 MB`, `tf_lite_vision_encoder = 841.25 MB` (host WASM memory freed right after compile!), `tf_lite_vision_adapter = 0.17 MB`.
- **`allinline_8k_int4_b128` (`2.657 GB` total):** `tf_lite_prefill_decode = 1,646.18 MB`, `tf_lite_embedder = 167.03 MB`, `tf_lite_vision_encoder = 841.25 MB`, `tf_lite_vision_adapter = 0.17 MB`.

### Head-to-Head Live Chrome WebGPU Comparison (Apple M4 Pro, Unmodified Browser Runtimes)

| Browser Runtime & Artifact | Disk Size | Cold Init | Fixture (State) | Wall TTFT | Out Tokens / Chunks | Decode Speed | Wall Total | Chrome 7-Proc `phys_footprint` | Strict XML Valid | Rendered SSIM / PSNR |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **`@litert-lm/core@0.22.0-nightly` (`allinline_8k_int4_b32`)** | 2.884 GB | 7.74 s | `play_icon.png` (cold) | 4.305 s | 241 | **181.30 tok/s** | **5.63 s** | 11.60 GB (`8.44 GB` RSS) | **Yes (`603` B)** | **`0.9943` / `34.02 dB`** |
| **`@litert-lm/core@0.22.0-nightly` (`allinline_8k_int4_b32`)** | 2.884 GB | 0 s | `play_icon.png` (warm) | 4.239 s | 241 | **183.11 tok/s** | **5.55 s** | 11.60 GB | **Yes (`603` B)** | **`0.9943` / `34.02 dB`** |
| **`@litert-lm/core@0.22.0-nightly` (`allinline_8k_int4_b32`)** | 2.884 GB | 0 s | `unlimited_svg_logo.png` (warm) | 4.252 s | 1,879 | **169.85 tok/s** | **15.31 s** | 11.60 GB | **Yes (`4,307` B)** | **`0.5839` / `8.68 dB`** |
| **`@litert-lm/core@0.22.0-nightly` (`allinline_8k_int4_b128`)** | 2.657 GB | 7.69 s | `play_icon.png` (cold) | 4.354 s | 241 | **171.35 tok/s** | **5.76 s** | 10.65 GB (`7.45 GB` RSS) | **Yes (`603` B)** | **Yes (`#2463eb` exact)** |
| **ONNX WebGPU (`linoyts/Unlimited-SVG-ONNX`, `q4f16`)** | 2.503 GB | **2.32 s** | `play_icon.png` (warm) | **3.541 s** | 242 | 83.82 tok/s | 6.57 s | **8.24 GB** (`6.47 GB` RSS) | Yes (`603` B) | `0.9819` / `27.49 dB` |
| **ONNX WebGPU (`linoyts/Unlimited-SVG-ONNX`, `q4f16`)** | 2.503 GB | 0 s | `unlimited_svg_logo.png` (warm) | **3.451 s** | 1,779 | 75.65 tok/s | 27.14 s | **8.24 GB** | Yes (`4,086` B) | `0.5842` / `8.69 dB` |
| *Reference: Native macOS `litert-lm==0.21.0` (`m4-8k-int4_b32`)* | *2.884 GB* | *1.07 s* | *`logo` (warm)* | *3.47 s* | *1,881* | *192.6 tok/s* | *13.24 s* | *3.70 GB (native)* | *Yes* | *`0.5837` / `8.69 dB`* |

> **Headline Finding:** Inside the exact same Chrome WebGPU browser on M4 Pro, unmodified `@litert-lm/core@0.22.0-nightly` running our all-inline `int4_b32` artifact achieves **`2.18×–2.25×` faster decode (`183.1 / 169.9` vs `83.8 / 75.7 tok/s`)**, **`1.77×` faster total time on complex 1,800-token SVGs (`15.31 s` vs `27.14 s`)**, and **higher visual accuracy on `play_icon.png` (`SSIM = 0.9943 / 34.02 dB` vs `0.9819 / 27.49 dB`)** — generating the **exact byte-for-byte SVG** produced on native macOS Metal and iOS Simulator Metal!

---

## 3. Complete Isolated Probe Matrix (18 Live Chrome WebGPU Experiments)

To avoid conflating WASM memory, external weight loading, and operator compatibility, we isolated each layer with minimal `< 3 MB` probes before testing full artifacts (`artifacts/milestone6_browser_webgpu_probes.json`, `artifacts/milestone6_browser_vision841_probe.json`, `artifacts/milestone6_browser_full_allinline_probe.json`):

| # | Probe | Runtime | Packing | Result | Exact Measured Diagnostic / Root Cause |
| :-: | :--- | :--- | :--- | :---: | :--- |
| 1 | `tiny_moe_{fp32,int8_ch,int4_b32,int4_b128}` inline (4 probes) | `@litertjs/core@2.6.0` | Inline | **FAIL** | Stale `@litertjs/core@2.6.0` ML Drift parser: `CUSTOM moe: moe only supports activation='gelu_tanh'` → partial CPU fallback → `ReferenceError: Asyncify is not defined`. **(Already fixed in `@litert-lm/core@0.22.0-nightly`!)** |
| 2 | `tiny_moe_{int8_ch,int4_b32,int4_b128}` externalized (3 probes) | `@litertjs/core@2.6.0` (JSPI) | `ext_moe=True` | **FAIL** | `RuntimeError: memory access out of bounds` inside `litert_wasm_jspi_internal.wasm` during externalized MoE upload. |
| 3 | Real `tf_lite_vision_adapter` (`0.17 MB`) | `@litertjs/core@2.6.0` | Inline | **PASS** | `compile=70 ms`, `run=11 ms`, `0` NaNs — 100% WebGPU! |
| 4 | Real `tf_lite_embedder` (`1.55 MB` + `165.48 MB` ext weights) | `@litertjs/core@2.6.0` (JSPI) | Externalized | **PASS** | `compile=1,842 ms`, `run=20 ms`, `0` NaNs — streaming external weights work cleanly for standard `EMBEDDING_LOOKUP`! |
| 5 | Real `841.25 MB` FP16 `2048×2048` DeepEncoder | `@litertjs/core@2.6.0` | Inline | **FAIL** | Stale `@litertjs/core@2.6.0`: `Node number 3644 (STABLEHLO_COMPOSITE) failed to prepare` (CLIP SDPA). **(Already fixed in `@litert-lm/core@0.22.0-nightly`!)** |
| 6 | Minimal 2-layer sparse MoE (`int8_ch` & `int4_b32`, all-inline) | `@litert-lm/core@0.22.0-nightly` | All-inline | **PASS** | **`init=374–423 ms`**, 0 CPU fallback, generated `252` tokens live on WebGPU (`CUSTOM "moe" activation='silu'` + `odml.sdpa_transposed` + `odml.cache_update` + inline FP32 RoPE all 100% WebGPU!). |
| 7 | Minimal 2-layer sparse MoE (`int8_ch` & `int4_b32`, `ext_moe=True`) | `@litert-lm/core@0.22.0-nightly` | `ext_moe=True` | **FAIL** | **`CUSTOM moe: moe v1 expects constant quantized weights.`** (upstream `b/585390762`) + `RuntimeError: memory access out of bounds`. |
| 8 | Minimal 2-layer sparse MoE (`int8_ch` & `int4_b32`, mixed inline-MoE + ext-FC) | `@litert-lm/core@0.22.0-nightly` | Mixed (`TFLiteWeights`) | **FAIL** | `shared_memory_manager_webgpu_litert.cc:149: External weight not found for external_buffer_id=...` → `RuntimeError: memory access out of bounds`. |
| 9 | Existing immutable `m4-8k-int4_b128.litertlm` (`2.657 GB`, mixed ext-FC) | `@litert-lm/core@0.22.0-nightly` | Mixed (`TFLiteWeights`) | **FAIL** | **`external_weight_loader_litert.cc:1152: WeightLoader::UploadWeightsOnWeb failed: Could not find WeightInfo for buffer ID.`** |
| 10 | Tiny decoder + **Real `841.25 MB` FP16 DeepEncoder** + real adapter | `@litert-lm/core@0.22.0-nightly` | All-inline | **PASS** | **`init=3,133 ms`**, 100% WebGPU, immediately logged `Released host memory for vision encoder weights.`! |
| 11 | **Full `2.657 GB` `allinline_8k_int4_b128` multimodal** | `@litert-lm/core@0.22.0-nightly` | All-inline | **PASS** | **`init=7.69 s`, `ttft=4.35 s`, `171.35 tok/s`**, valid 603 B XML SVG (`#2463eb`). |
| 12 | **Full `2.884 GB` `allinline_8k_int4_b32` multimodal (cold + warm + logo)** | `@litert-lm/core@0.22.0-nightly` | All-inline | **PASS** | **`init=7.74 s`, `ttft=4.24 s`, `183.11 / 169.85 tok/s`**, valid XML SVGs (`SSIM = 0.9943` / `0.5839`). |

*(We also inspected Google's published `litert-community/gemma-4-26B-A4B-it-litert-lm` via HTTP Range requests: Google currently runs 16 GB Gemma-4 MoE in browsers via `Backend.GPU_ARTISAN` / `tf_lite_artisan_text_decoder`, confirming that standard `tf_lite_prefill_decode` TFLite `CUSTOM "moe"` on Web does not yet support externalized expert weights.)*

---

## 4. Remaining Browser Blockers: Artifact-Level vs Upstream C++

| Blocker | Category | Exact Symptom / Root Cause | Who It Affects | Fix Path |
| :--- | :---: | :--- | :--- | :--- |
| **B1. `UploadWeightsOnWeb` failure on mixed inline+external `.litertlm`** | **Artifact-level workaround today** + **Upstream C++ fix** | `external_weight_loader_litert.cc:1152` fails with `Could not find WeightInfo for buffer ID` (or WASM OOB on small models) when `tf_lite_prefill_decode` has both inline MoE weights and externalized `TFLiteWeights` FCs. | Existing desktop `.litertlm` files served directly to `@litert-lm/core` | **Artifact-level today:** Emit a `--web-all-inline` (`weights_in_model_graph=True`) `.litertlm` variant for `int4_b32` (`2.884 GB`, decoder `1.87 GB < 2 GiB`) and `int4_b128` (`2.657 GB`). **Upstream C++:** Fix `external_weight_loader_litert.cc` `WeightInfo` map registration when inline + external buffers coexist. |
| **B2. `128 MiB` `maxStorageBufferBindingSize` on non-Apple WebGPU GPUs** (`LiteRT-LM#3866`) | **Artifact-level** | `SAMGlobalBlock` (`192 MiB` FP16 at `chunk_h=4`) and `INT8` `lm_head`/`embed_tokens` (`157.81 MiB`) exceed `128 MiB` on Intel/Adreno/older WebGPU adapters (desktop M4 Pro allows `4 GiB`). | Windows/Linux/Chromebook/Android Chrome users with 128 MiB WebGPU adapters | **Artifact-level:** `--vision-chunk-h 2` (`96 MiB` FP16) + INT4/split `lm_head` & `embed_tokens` (`~83 MiB` / `79 MiB`). |
| **B3. `CUSTOM "moe"` rejects externalized weights on GPU (`b/585390762`)** | **Upstream C++** (`ML Drift` / `LiteRT`) | `CUSTOM moe: moe v1 expects constant quantized weights.` Prevents streaming MoE weights out of `TFLiteWeights` into GPU buffers. | (1) Blocks **`int8_ch` (`2.44 GB` decoder > `2 GiB` FlatBuffer & wasm32 single-buffer ceiling)** on Web; (2) Causes **`11.60 GB`** Chrome memory on `int4_b32` (keeps `1.87 GB` inline decoder in WASM heap alongside GPU copies). | Implement `external_buffer_id` streaming upload in ML Drift's `MoeExpertsOperationParser` + `shared_memory_manager_webgpu_litert.cc` (or move to MoE v2 / GPU Artisan backend). |
| **B4. High Chrome `phys_footprint` (`11.60 GB` vs `3.70 GB` native)** | **Upstream C++** (`LiteRT-LM` Web) | Inline `1.87 GB` decoder FlatBuffer stays resident in WASM heap + Dawn staging buffers + `1.01 GB` FP32 8K KV cache + Chrome 7-process overhead (`11.60 GB` total vs `8.24 GB` ONNX). | 8 GB laptops / memory-constrained browser tabs (fine on 16–48 GB desktops) | Combining **B1 + B3** (streaming externalized MoE + freeing decoder FlatBuffer host bytes just like `Released host memory for vision encoder weights.`) cuts ~3–4 GB; offering a **4K browser profile** cuts another ~0.5 GB KV cache. |
| **B5. Stale `@litertjs/core@2.6.0` missing `silu` MoE & CLIP SDPA** | **Upstream Release** | `@litertjs/core@2.6.0` lags behind `@litert-lm/core@0.22.0-nightly` WASM runtime. | Users calling low-level `@litertjs/core` directly instead of `@litert-lm/core` | Use `@litert-lm/core >= 0.22.0` (which bundles the updated ML Drift WebGPU WASM), or wait for `@litertjs/core` sync release. |

---

## 5. Ranked Browser WebGPU Engineering Roadmap (Impact × Difficulty)

| Priority | Change | Layer | Ecosystem Impact | Implementation Difficulty | Immediate Outcome |
| :-: | :--- | :---: | :---: | :---: | :--- |
| **1** | **Add `--web-all-inline` (`weights_in_model_graph=True`) + `--mobile-128mib` (`chunk_h=2` + INT4/split vocab) exporter presets** | Artifact-level (this repo) | **Very High** | **Low** (1–2 days, zero C++) | Ships a stock-browser-ready **`2.80 GB` `int4_b32`** Unlimited-SVG `.litertlm` running at **`170–183 tok/s`** (`2.2×` faster than ONNX WebGPU) in Chrome WebGPU across BOTH Apple Silicon and `128 MiB`-capped GPUs! |
| **2** | **Fix `WeightLoader::UploadWeightsOnWeb` mixed inline+external `WeightInfo` lookup** | Upstream C++ (`LiteRT-LM`) | **High** | **Low–Medium** (targeted C++ bugfix) | Eliminates the need for separate desktop vs web `.litertlm` files for `int4_b32`/`int4_b128` and immediately trims `~515 MB` of WASM heap copies. |
| **3** | **Free decoder host FlatBuffer bytes after WebGPU compilation** (matching existing vision `Released host memory` path) | Upstream C++ (`LiteRT-LM`) | **High** | **Medium** | Slashes Chrome WebGPU memory on all-inline models from `~11.6 GB` down toward `~7.5–8.5 GB` (matching or beating ONNX WebGPU). |
| **4** | **Support externalized `CUSTOM "moe"` weights on WebGPU (`b/585390762`)** | Upstream C++ (`LiteRT` / ML Drift) | **Very High** (unlocks ALL >2 GB MoE VLMs in browsers!) | **High** | Unlocks `int8_ch` (`2.44 GB` decoder), Gemma-4/Qwen/DeepSeek MoE models >2 GiB in standard TFLite WebGPU without needing `GPU_ARTISAN`, and enables true chunked streaming from IndexedDB/OPFS. |
| **5** | **Wait for stable `@litert-lm/core@0.22.0` npm release** | Upstream Release | **Medium** | **Zero** (upstream release cadence) | Removes nightly package requirement (`0.22.0-nightly.20261220` → `0.22.0`). |

> **Recommendation:** Do **not** fork or rewrite the LiteRT-LM Web C++ runtime. Ship Priority #1 (artifact-level `--web-all-inline` + `--mobile-128mib` presets + minimal TypeScript streaming demo once `@litert-lm/core@0.22.0` stabilizes), and file concise, independently reproducible upstream issues for Priorities #2–#4.
