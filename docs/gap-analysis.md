# Gap Analysis & Revised Scope Assessment: Unlimited-SVG & DeepSeek-OCR for LiteRT-LM

**Date:** 2026-12-21  
**Host Tested:** Apple MacBook Pro M4 Pro (14-core CPU, 20-core Metal 4 GPU, 48 GB unified memory, macOS 27.3 `arm64`)  
**Upstream Runtime Tested:** Unmodified `litert-lm==0.21.0` / `litert-lm-api==0.21.0` (Python 3.12.16)

---

## Executive Verdict

**Do NOT duplicate a CPU-only 8K-context dense-expert conversion — `mlboydaisuke/Unlimited-SVG-LiteRT` already ships one that runs on unmodified `litert-lm==0.21.0` CPU.**

**However, DO NOT discontinue the project.** Forensic FlatBuffer inspection, live M4 Pro execution, and upstream LiteRT / LiteRT-LM audits prove that **major, measurable technical gaps remain completely unsolved** by any public LiteRT-LM artifact or repository:

1. **`mlboydaisuke/Unlimited-SVG-LiteRT` evaluates ALL 64 experts densely (zero `CUSTOM "moe"` ops)** — spending **10.67×** more expert compute/bandwidth per token than sparse top-6 execution.
2. **Its decoder hard-fails on GPU (Apple Metal / Dawn WebGPU)** on unmodified `litert-lm==0.21.0` (`EMBEDDING_LOOKUP: Float32 weights must be a constant tensor` from externalized `model.RopeTable_rope`), forcing CPU-only decode at **23–28 tok/s** and **10.9 GB peak RSS** on an M4 Pro (vs **179–181 tok/s** achieved by LiteRT-LM's native `CUSTOM "moe"` on M4 Max GPU and **125–278 tok/s** in MLX).
3. **It is hard-capped at 8,192 total tokens (≤ 7,132 SVG tokens)** vs Unlimited-SVG's native **32,768** context, truncating complex SVGs (>10K tokens).
4. **Its vision encoder ships bloated FP32 weights (`1.68 GB`)** instead of FP16 (`~0.82 GB`), wasting ~865 MB of bundle size and ~2 GB of RAM/cache.
5. **Its conversion recipe is closed/unreproducible** — zero conversion code exists in `mlboydaisuke/Unlimited-SVG-LiteRT` or `john-rocky/hf-to-litertlm` (both owned by the same author, Daisuke Majima).
6. **Browser WebGPU (`@litert-lm/core@0.21.0`) is blocked for both `unlimited-svg.litertlm` AND large inline-weight MoE models** due to upstream ML Drift GPU rejecting `externalize_moe_weights=True` (`b/585390762`) against Emscripten's 4 GiB `wasm32` heap (`LiteRT#13030`).

---

## 1. Audited Artifacts & Repositories

| Artifact / Repo | Revision / Tag (Inspected 2026-12-21) | License | Scope & Architecture |
| :--- | :--- | :--- | :--- |
| **`mlboydaisuke/Unlimited-SVG-LiteRT`** | `b35a1dfe2c80` (2026-12-17) | MIT (Baidu 2026 / DeepSeek 2023) | Closed-recipe `.litertlm` (`3.46 GB`) + 55-line CPU runner `run.py`. Dense all-64-experts INT4-b128, FP32 vision, 8K ctx. |
| **`litert-community/Unlimited-OCR`** | `097bcdfcb0c7` (2026-11-17) | MIT | `.litertlm` (`3.80 GB`), INT8 all-64-experts, FP16 `1024×1024` vision, 128-slot sliding-window ring KV, 4K ctx. |
| **`litert-community/Unlimited-OCR-2`** | `ed17e384e501` (2026-12-16) | MIT | Two `.litertlm` files: `3.81 GB` all-experts (`0.19.0+`) + `3.79 GB` **native sparse `CUSTOM "moe"` INT8** (`0.20.1+`), DASH block-sparse attn, 416-slot ring KV, FP16 `1024×1024` vision, 4K ctx. |
| **`john-rocky/hf-to-litertlm`** | `4a2b1a07b72a` (2026-12-21) | **Apache-2.0** | Standalone PyTorch conversion + FlatBuffer grafting recipes for `Unlimited-OCR` v1 & v2 (`unlimitedocr1_work/`, `unlimitedocr2_work/moeop/`). **Zero `Unlimited-SVG` or `DeepSeek-OCR` code.** Author `john-rocky` == `mlboydaisuke`. |
| **`google-ai-edge/litert-torch`** | `v0.11.1` / `main` `53ff6bb7` | Apache-2.0 | Built-in `moe.moe_experts(..., activation="silu")` (`fp32`/`int8`/`int4`), `torch.ops.tfl.topk_v2`, out-of-tree `ModelExtension` API. Zero DeepSeek-OCR / Unlimited-SVG support. |
| **`google-ai-edge/LiteRT-LM`** & **`@litert-lm/core`** | `v0.21.0` / `main` `41010c80` | Apache-2.0 | Production multimodal runtime (`FastVlm`, `GenericModel`, `HF_Tokenizer_Zlib`, `CUSTOM "moe"` on XNNPACK/YNNPACK/Metal/WebGPU/OpenCL). |

---

## 2. Live Verification of `mlboydaisuke/Unlimited-SVG-LiteRT` on Apple M4 Pro

Downloaded `mlboydaisuke/Unlimited-SVG-LiteRT` (`unlimited-svg.litertlm`, `3,458,793,472` bytes, sha256 `47acb0db...`) into `artifacts/mlboydaisuke-unlimited-svg-litert/` and inspected both its embedded TFLite FlatBuffers (`scripts/inspect_litertlm.py`) and live inference via unmodified `litert-lm==0.21.0` in isolated subprocesses (`enable_benchmark=True`, `max_num_tokens=8192`).

### 2.1 Embedded `.litertlm` Container & TFLite FlatBuffer Forensic Summary

- **Header:** `LITERTLM v1.9.0`, `min_runtime_version: "0.19.0"`, **no `ExecutorMetadataProto`**, `LlmModelType.fast_vlm { image_tensor_height: 2048, image_tensor_width: 2048 }`, `sampler_params { type: GREEDY }`, `max_num_tokens: 8192`, `start_token: [0]`, `stop_tokens: [1]`.
- **9 Sections:**
  - `LlmMetadataProto` (311 B), `HF_Tokenizer_Zlib` (2.05 MB)
  - `TFLiteModel:tf_lite_prefill_decode` (`44.67 MB`, `prefer_activation_type: fp32`) + `TFLiteWeights` (`1,566.51 MB`)
  - `TFLiteModel:tf_lite_embedder` (`1.55 MB`) + `TFLiteWeights` (`165.48 MB`)
  - `TFLiteModel:tf_lite_vision_encoder` (`91.18 MB`) + `TFLiteWeights` (`1,587.28 MB`)
  - `TFLiteModel:tf_lite_vision_adapter` (`0.01 MB`)
- **`tf_lite_prefill_decode` Signatures & Ops:**
  - 2 signatures: `prefill_1060` (`embeddings:FLOAT32[1,1060,1280]`, `input_pos:INT32[1060]`, 24 `kv_cache_{k,v}_0..11` `[1,10,8192,128]` / `[1,10,128,8192]` → `hidden`, `logits`, updated KV) and `decode` (`[1,1,1280]`).
  - **0 `CUSTOM` ops.** Tensor names are `model.Decoder/uocr_decoder.Layer_1..11/uocr_decoder.FusedMoE_mlp` with `22` `TOPK_V2` + `22` `EQUAL` + `212` `FULLY_CONNECTED` ops.
  - Externalized weight tensors include:
    - `lm_head` (`[129280, 1280]`): `165.48 MB` (`INT8` channelwise)
    - 11 × fused `ExpertsGateUp` (`[114688, 1280]` = `64 × 2 × 896`): `73.40 MB` each (`INT4` blockwise-128, `FLOAT16[114688, 10]` scales)
    - 11 × fused `ExpertsDown` (`[1280, 57344]` = `64 × 896`): `36.70 MB` each (`INT4` blockwise-128)
    - `model.Decoder/model.RopeTable_rope` (`FLOAT32[8192, 256]`): **externalized (`ext_id=2147483648` / `2147483755`)** and consumed by `EMBEDDING_LOOKUP`.
- **`tf_lite_vision_encoder` & `tf_lite_vision_adapter`:**
  - Encoder takes `FLOAT32[1, 2048, 2048, 3]` → `FLOAT32[1, 1024, 1280]`; 150 externalized **FP32** weight tensors (`1,587.28 MB`) + `90.58 MB` inline FP32 constants (`sam_patch/1 [1,128,128,768]` = `50.33 MB`, 8 × `[128,128,64]` global rel-pos tables = `33.55 MB`).
  - Adapter takes `FLOAT32[1, 1024, 1280]` → `FLOAT32[1, 1057, 1280]` using `RESHAPE (2)`, `CONCATENATION (2)`, `BROADCAST_TO (1)`.

### 2.2 Live M4 Pro Execution Results (Unmodified `litert-lm==0.21.0`)

| Test Case (Fixture) | Decoder Backend | Vision Backend | Status | Init (s) | Prefill 1060 tok (tok/s) | Wall TTFT (s) | Out Tokens | Decode (tok/s) | Wall Total (s) | Peak RSS (GB) | Disk Cache (GB) | Valid XML SVG |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `play_icon.png` (512×512) | **GPU** (WebGPU/Metal) | **GPU** | **FAIL** | — | — | — | — | — | 1.96 | — | — | No (init failed) |
| `play_icon.png` (512×512) | **GPU** (WebGPU/Metal) | CPU (8t) | **FAIL** | — | — | — | — | — | 1.07 | — | — | No (init failed) |
| `play_icon.png` (512×512) | CPU (4t) | **GPU** (WebGPU/Metal) | **PASS** | 0.74 | 194.8 | **10.54** | 242 | 24.57 | 23.76 | **8.32** | 1.61 | **Yes** (603 chars) |
| `play_icon.png` (512×512) | CPU (4t) | CPU (4t) | **PASS** | 0.76 | 193.2 | 12.68 | 242 | 22.97 | 24.17 | 10.86 | 1.61 | **Yes** (603 chars) |
| `play_icon.png` (512×512) | CPU (10t) | CPU (10t) | **PASS** | 0.78 | 373.7 | 10.03 | 242 | **28.09** | 19.67 | 10.86 | 1.61 | **Yes** (603 chars) |
| `bar_chart.png` (640×480) | CPU (10t) | CPU (10t) | **PASS** | 0.77 | 382.8 | 9.98 | 196 | **28.10** | 17.94 | 10.87 | 1.61 | **Yes** (510 chars) |
| `unlimited_svg_logo.png` (2049×376 RGBA) | CPU (10t) | CPU (10t) | **PASS** | 0.77 | 379.9 | 9.97 | 1,825 | **26.70** | 79.32 | 10.87 | 1.61 | **Yes** (4,160 chars) |

**Exact GPU Decoder Failure Log on M4 Pro (`litert-lm==0.21.0`):**
```text
Selected adapter: Apple M4 Pro, arch=metal-3, vendor=apple, backend=Metal, adapterType=Integrated GPU
ERROR: Following operations are not supported by GPU delegate:
EMBEDDING_LOOKUP: EMBEDDING_LOOKUP: Float32 weights must be a constant tensor.
902 operations will run on the GPU, and the remaining 35 operations will run on the CPU.
ERROR: Hint fully delegated to single delegate is set, but the graph is not fully delegated.
ERROR: [litert_compiled_model.cc:82] Failed to create compiled model: Failed to modify graph with delegate
```

**Important Surprise Discovery:** `tf_lite_vision_encoder` + `tf_lite_vision_adapter` (`2048×2048`) **DID delegate and run cleanly on M4 Pro GPU (WebGPU-over-Metal)** with zero CPU fallback, cutting host RSS by **2.54 GB** (`10.86 → 8.32 GB`) and reducing cold vision encode time by ~2.1 s (`~7.1 s → ~5.0 s`), producing a valid 603-char SVG matching the CPU output within 1 px.

**Verified SVG Quality:** On `play_icon.png` (blue `#2563eb` rounded square, white circle, blue play triangle), it generated clean, semantically grouped XML (`<g id="background">`, `<g id="play-button">`, `<g id="circular-inset">`, `<g id="play-symbol">`) with `#2463eb` fill and accurate coordinates. On `bar_chart.png`, it accurately recovered axes (`#19232e`) and all four colored bars (`#3782f3`, `#0cba83`, `#f5a000`, `#ef4144`). On Baidu's `unlimited_svg_logo.png`, it produced a complete 4,160-char (1,825-token) valid XML SVG in 79.3 s.

---

## 3. Direct Answers to All 10 Assessment Questions

### 1. Does `mlboydaisuke/Unlimited-SVG-LiteRT` use true sparse MoE execution or evaluate all experts?
**It evaluates ALL 64 experts densely on every token (NO sparse MoE).** FlatBuffer inspection proves **0 `CUSTOM "moe"` ops**; it uses `uocr_decoder.FusedMoE` (`[114688, 1280]` and `[1280, 57344]` INT4-b128 dense `FULLY_CONNECTED` + `TOPK_V2` + `EQUAL` masking), doing **10.67×** more expert work per token than top-6 sparse routing.

### 2. Does it preserve the original 2048 × 2048 image preprocessing?
**Yes, when paired with `run.py`'s host preprocessing.** The exported vision encoder takes `2048×2048×3` and produces all `1,057` vision tokens (`32×33 + 1`), matching PyTorch pixel-for-pixel per the model card. However, LiteRT-LM's `FastVlmDataProcessor` (`StbImagePreprocessor`) performs a raw stretch without EXIF orientation, alpha-on-white compositing, or gray `(127, 127, 127)` bicubic padding, so every client app must still run that preprocessing step externally.

### 3. What is its maximum supported output length?
**7,132 output tokens maximum** (`7,000` default in `run.py`), fixed by `max_num_tokens: 8192` and `kv_cache` length `8192` minus `1,060` prompt tokens (`prefill_1060`). Upstream `baidu/Unlimited-SVG` natively supports **32,768 tokens** and notes complex SVGs often exceed 10,000 tokens; any SVG >7,132 tokens truncates without closing `</svg>` and fails.

### 4. Which precisions and quantization formats are supported?
Only **one fixed CPU-oriented recipe**:
- Routed experts: **INT4 blockwise (block 128, FP16 scales)**, externalized (`TFLiteWeights`).
- Dense decoder FCs & `lm_head`: **INT8 channelwise** dynamic range, externalized.
- Token embedder: **INT8 channelwise**, externalized (`165.48 MB`).
- Vision encoder & adapter: **FP32** (`1.68 GB`, 2× larger than FP16).
- Activations & KV cache: **FP32**.

No FP16 vision, no GPU-compatible sparse `CUSTOM "moe"` (INT8 or INT4), no INT4-b32 (Apple GPU-friendly), and no FP16 KV cache options exist.

### 5. Does it run with unmodified upstream LiteRT-LM?
- **CPU (`Backend.CPU`) and `CPU decoder + GPU vision`**: **YES**, verified live on unmodified `litert-lm==0.21.0` (`min_runtime_version: "0.19.0"`).
- **GPU decoder (`Backend.GPU`)**: **NO — hard-fails at engine creation** on unmodified `litert-lm==0.21.0` due to externalized `model.RopeTable_rope` (`EMBEDDING_LOOKUP: Float32 weights must be a constant tensor` → 35 undelegated ops).

### 6. Does inference work entirely inside a browser with WebGPU?
**NO — neither `unlimited-svg.litertlm` nor `Unlimited-OCR-2 (0.20.1 moe)` runs end-to-end inside a browser with `@litert-lm/core@0.21.0` WebGPU today:**
- **`unlimited-svg.litertlm` fails for 3 independent reasons**: (1) identical `EMBEDDING_LOOKUP` GPU delegation failure on `RopeTable_rope`, (2) `1.59 GB` FP32 vision weights buffered into the 4 GiB `wasm32` host heap (`engine_advanced_impl.cc:949-968` + ~6× WebGPU compile heap expansion in `LiteRT#13030`), and (3) `165.48 MB` INT8 `lm_head` exceeding `128 MiB` `maxStorageBufferBindingSize` on constrained WebGPU adapters (`LiteRT-LM#3866`).
- **Native sparse `CUSTOM "moe"` in browser WebGPU is currently blocked upstream**: Although `@litert-lm/core@0.21.0/wasm/litertlm_wasm_internal.wasm` already links `HF_Tokenizer_Zlib`, `FastVlmDataProcessor`, `GenericDataProcessor`, vision executors, and `MoeExpertsOperationParser` (`silu`), **ML Drift GPU rejects `externalize_moe_weights=True` (`b/585390762`)**. Forcing 2.44 GB (INT8) or even 1.22 GB (INT4, once `LiteRT#10175` lands) of MoE weights inline into `TFLiteModel` collides with Emscripten's 4 GiB `wasm32` address space under `LiteRT#13030` heap expansion. (Official browser Gemma 4 26B-A4B uses Google's proprietary `gpu_artisan` backend, not open ML Drift `Backend.GPU`.)
- **Existing browser baseline**: `linoyts/Unlimited-SVG-ONNX` (~2.50 GB `fp16` vision + `q4f16` embed/decoder) already runs in-browser via Transformers.js WebGPU.

### 7. Comparison vs. Strongest MLX, ONNX, and Sparse LiteRT-LM Implementations

| Implementation | Backend / Runtime | MoE Mode | Max Context | Artifact Size | Decode (tok/s) | Prefill / TTFT | Peak Memory | Output Fidelity |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- | :--- |
| **`mlboydaisuke/Unlimited-SVG-LiteRT`** *(measured live, M4 Pro)* | LiteRT-LM 0.21.0 CPU (10t) | Dense (64/64) INT4-b128 | **8,192** | 3.46 GB (+1.61 GB cache) | **26.7–28.1** | 374–383 tok/s; **10.0 s TTFT** | **10.87 GB RSS** | 3/3 valid XML here; 18/18 Xeon / 5/6 Core Ultra (SSIM ≥ 0.95) |
| **`mlboydaisuke/Unlimited-SVG-LiteRT`** *(measured live, M4 Pro)* | LiteRT-LM 0.21.0 CPU (4t) + GPU vis | Dense (64/64) INT4-b128 | **8,192** | 3.46 GB (+1.61 GB cache) | **24.6** | 195 tok/s; **10.5 s TTFT** | **8.32 GB RSS** | Valid XML; matches CPU within 1 px |
| **`mlboydaisuke/Unlimited-SVG-LiteRT`** *(measured live, M4 Pro)* | LiteRT-LM 0.21.0 GPU dec | — | — | — | **FAILED** | **FAILED** | — | Fails engine creation (`EMBEDDING_LOOKUP`) |
| **`litert-community/Unlimited-OCR-2` (`0.20.1 moe`)** *(published)* | LiteRT-LM 0.20.1 M4 Max GPU / iPhone 18 Pro Metal | **Sparse (6/64) `CUSTOM "moe"` INT8** | 4,096 (ring) | 3.79 GB | **179–181 (Mac)** / **95–98 (iPhone)** | **5,450–5,550 tok/s** (Mac) | 4.2–4.4 GiB (iPhone) | 18/19 Mac GPU; beats dense on 5/6 iPhone tests |
| **`Anionex/unlimited-svg-mlx`** *(published, M5 Pro)* | MLX Metal (`OfficialMoE` FP32 + screened `GreedyHead`) | Sparse (6/64) BF16 / Q8 | **32,768** | 6.67 GB / 3.92 GB | **192 (BF16)** / **278 (Q8)** | **0.96–0.99 s TTFT** | — | 16/16 valid SVGs, byte-identical greedy |
| **`dennny123/Unlimited-SVG-mlx-8bit`** *(published, M4 Mac mini)* | MLX Metal (Q8 g64) | Sparse (6/64) Q8 | **32,768** | 3.92 GB | **~125** | — | **~5.0 GB** | High fidelity (Q8) |
| **`Xylolabs/Unlimited-SVG-MLX-4bit`** *(published)* | MLX Metal (mixed 4b experts / 8b dense / BF16 vision) | Sparse (6/64) Q4 | **32,768** | **2.71 GB** | — | — | — | 8/8 valid SVGs, 92.8% top-1 vs BF16, 0.871 SSIM |
| **`linoyts/Unlimited-SVG-ONNX`** *(published)* | Transformers.js WebGPU (browser) | ONNX `q4f16` + `fp16` vision | 32,768 | **2.50 GB** | Browser WebGPU | Browser WebGPU | FP16 KV cache | Runs in browser today |

**Takeaway:** On Apple Silicon, `mlboydaisuke/Unlimited-SVG-LiteRT` is currently **4.5×–10× slower in decode**, **10× slower in TTFT**, **2.2× higher in RAM**, **4× shorter in max context**, and **unable to use the GPU decoder** compared to MLX and compared to what LiteRT-LM's own `CUSTOM "moe"` GPU kernel already achieves on the exact same DeepSeek-V2 MoE decoder (`Unlimited-OCR-2`: 180 tok/s on Mac GPU, 95 tok/s on iPhone Metal)!

### 8. Can the existing `Unlimited-OCR-2` sparse MoE implementation be reused?
**Partially YES (`john-rocky/hf-to-litertlm` is Apache-2.0, fully compatible with MIT/Apache-2.0):**
- **Reusable:** `CUSTOM "moe"` (`activation="silu"`, `renormalized_top_weights=True`), the 2-consumer delegate-fusion guard (`half = y * 0.5; shared + (half + (y - half))`), `rank3_prelint.py`, and FP16 vision quantization (`corr >= 0.99999993`). Even better, because we are on **`litert-torch==0.11.1`** (which natively includes `moe.moe_experts(..., activation="silu")` and `litert-quantizer==0.12.0` `dynamic_wi8_moe_afp32` / `dynamic_wi4_moe_afp32`), we can avoid `hf-to-litertlm`'s fragile dual-venv `litert-torch==0.9.3` shadow hack altogether!
- **Must build/adapt:** Full causal MHA decoder (replacing Unlimited-OCR-2's DASH block-sparse attention, 11 K heads, 2-D RoPE, and 416-slot ring KV), 16K–32K global KV cache, multi-signature / long-context prefill, and `2048×2048` DeepEncoder offline interpolation (`pos_embed` 64→128, global `rel_pos` 127→255, CLIP `pos_embed` 16→32, plus `qsplit` for 16,384-token global attention).

### 9. Is `mlboydaisuke/Unlimited-SVG-LiteRT`'s conversion process reproducible from the original Baidu checkpoint?
**NO.** Neither `mlboydaisuke/Unlimited-SVG-LiteRT`, `john-rocky/hf-to-litertlm`, nor any other public repository/Space of the author publishes conversion scripts or recipes for `Unlimited-SVG-LiteRT`.

### 10. What meaningful capabilities remain missing?
1. **GPU-accelerated sparse `CUSTOM "moe"` execution for `Unlimited-SVG` (and `DeepSeek-OCR`)** on macOS & iOS Metal/WebGPU (and Android CPU/GPU).
2. **Long-context (>8K → 16K–32K) SVG generation** so complex images do not truncate.
3. **FP16 (instead of bloated 1.68 GB FP32) `2048×2048` DeepEncoder** (~865 MB smaller, lower RAM, faster GPU vision encode).
4. **Open, reproducible, single-toolchain `litert-torch==0.11.1` `ModelExtension` conversion pipeline** unifying `Unlimited-SVG`, `DeepSeek-OCR`, and `Unlimited-OCR` (eliminating closed binaries and `0.9.3` shadow-venv hacks).
5. **Upstream LiteRT GPU runtime fixes** needed for **Browser WebGPU (`@litert-lm/core`)** and **12 GB Android Adreno GPUs**: externalized `CUSTOM "moe"` weights (`b/585390762`), blockwise INT4 MoE on GPU (`LiteRT#10175`), WebGPU WASM compile heap / `Conv2D` external weights (`LiteRT#13030`), and splitting/quantizing 165 MB `lm_head` below 128 MiB (`LiteRT-LM#3866`).

---

## 4. Ranked Contribution Opportunities

| Rank | Opportunity | Technical Difficulty | Ecosystem Value | Measurable Performance / Functional Gain | Reuse Strategy |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | **GPU-Accelerated Sparse `CUSTOM "moe"` `Unlimited-SVG` + FP16 `2048×2048` Vision (macOS / iOS / Android CPU)** | **Medium** (proven building blocks in `litert-torch 0.11.1` + `litert-lm 0.21.0`) | **Very High** — fills the #1 missing artifact & gives LiteRT-LM true Apple Silicon/iOS parity with MLX | **~4×–6× faster decode** (target ~120–180 tok/s on M4 Pro GPU vs 28 tok/s CPU), **~10× faster prefill**, **~865 MB smaller vision encoder** (FP16 vs FP32), **working Metal/WebGPU decoder** (fixes `EMBEDDING_LOOKUP` failure), **iPhone Metal support (~95 tok/s)** | Reuse `litert-torch 0.11.1` `moe.moe_experts(activation="silu")`, `rank3_prelint.py` (Apache-2.0), 2-consumer guard, and FP16 vision recipe from `hf-to-litertlm` |
| **2** | **16K / 32K Long-Context `Unlimited-SVG` Export Profiles** | **Low–Medium** (global KV cache + unquantized constant RoPE table) | **High** — fixes the #1 functional failure mode documented by both Baidu and `mlboydaisuke` | Unlocks **15K–31K SVG output tokens** (vs 7,132 hard truncation), enabling complex illustrations, diagrams, and banners that currently crash | Parameterize `max_seq_len` in our decoder & RoPE table (e.g., `8192` mobile / `16384` / `32768` desktop profiles) |
| **3** | **Open, Reproducible Out-of-Tree `litert-torch` `ModelExtension` for the Entire DeepSeek-OCR Family (`Unlimited-SVG`, `DeepSeek-OCR`, `Unlimited-OCR`)** | **Medium** | **Very High** — zero public `Unlimited-SVG` / `DeepSeek-OCR` recipe exists; upstreamable to `litert-samples` / `litert-torch` | Turns a closed binary + fragmented `0.9.3` shadow-venv scripts into a single `uv`-reproducible, parity-tested Apache-2.0 conversion pipeline | Follow `litert-samples` PR #539 + `lfm3_vl_extension.py` + `inkling2_loop` `ModelExtension` patterns |
| **4** | **Upstream `google-ai-edge/LiteRT` C++ Runtime Patches for GPU Externalized MoE Weights (`b/585390762`) & GPU INT4 MoE (`LiteRT#10175`)** | **High** (C++ ML Drift delegate / WebGPU / Metal internals) | **Transformative** — unblocks browser WebGPU (`@litert-lm/core`) AND 12 GB Android Adreno GPUs for *all* MoE VLMs | Cuts MoE decoder weights from **2.44 GB (INT8) → ~1.22 GB (INT4)**, eliminates Galaxy S26 5.95 GB GPU OOM, and enables streaming MoE in `wasm32` browsers | Direct upstream PRs to `google-ai-edge/LiteRT` (`ml_drift_delegate/delegate/composite/moe_experts_parser.cc`) |
| **5** | **Multi-Crop "Gundam" Vision Mode (`DeepSeek-OCR` / `Unlimited-OCR`)** | **Medium–High** (multi-image / host-tiled orchestration) | **Medium** (not needed by `Unlimited-SVG`, which uses single `2048×2048` global view) | Higher dense-document OCR accuracy on multi-column pages | Build on top of the Rank #3 architecture only after single-view milestones pass |

---

## 5. Recommended Next Step (Awaiting Scope Confirmation)

Before writing substantial model code, confirm which revised scope to execute:

- **Recommended Track A (Ranks #1 + #2 + #3 — High-ROI, Zero Upstream C++ Blockers):**
  1. Run a small **Phase 2 Decoder Spike** validating `litert-torch==0.11.1`'s `CUSTOM "moe"` (`activation="silu"`, 64 experts / top-6, unnormalized softmax) + constant RoPE table + KV cache on **M4 Pro GPU (`litert-lm==0.21.0` Dawn WebGPU-over-Metal & `ai-edge-litert` Metal)** across FP32, INT8, and INT4 — confirming both numerical parity and GPU delegation *before* scaling to 12 layers.
  2. Build the clean, reproducible Apache-2.0 **`DeepSeekOCRModelExtension`** supporting `Unlimited-SVG` (`2048×2048` FP16 DeepEncoder, sparse `CUSTOM "moe"` GPU-accelerated decoder, configurable `8K`/`16K`/`32K` context) and `DeepSeek-OCR` (`1024×1024`, `8K`), outputting standard `.litertlm` files that run on **unmodified upstream `litert-lm==0.21.0`**.
  3. Benchmark head-to-head on this M4 Pro against `mlboydaisuke/Unlimited-SVG-LiteRT` (already captured above!), `mlx-vlm` / `Anionex`, and PyTorch reference.
  4. Treat **Browser WebGPU (`@litert-lm/core`)** honestly as an upstream-blocked follow-up (Rank #4), documenting exact blockers (`b/585390762`, `LiteRT#10175`, `LiteRT#13030`, `LiteRT-LM#3866`) or optionally targeting Rank #4 as a dedicated C++ upstream contribution phase once Track A proves GPU sparse MoE parity on macOS.
