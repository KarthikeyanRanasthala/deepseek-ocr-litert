> [!NOTE]
> **Superseded Historical Milestone 4–5 Archive:** This draft documents the intermediate Milestone 4–5 desktop-only release prior to Milestone 6–7 cross-platform presets, physical mobile/browser validation, and the letterbox-aligned visual-scoring fix. Visual SSIM values below (`0.8268`, `0.7515`) reflect the legacy pre-alignment non-square scorer (rescored in `artifacts/aligned_rescore_summary.json` to `0.9485` 5-fixture / `0.9213` 8-fixture for `m4-8k-int4_b32`), native-vs-browser memory comparisons (`3.70 GiB` native vs `8.24 GiB` 7-proc Chrome ONNX) are not apples-to-apples browser comparisons, and browser/mobile status sections are superseded. For current `v0.1.0` publication-ready specs, checksums, and aligned benchmarks, see [hf-model-card-unlimited-svg-litertlm.md](hf-model-card-unlimited-svg-litertlm.md) and [docs/releases/v0.1.0.md](../releases/v0.1.0.md).

# Release Note & Model Card Draft: Standalone Sparse-MoE GPU `Unlimited-SVG` `.litertlm` Artifacts (8K / 16K / 32K)

> **Status:** Local draft — NOT published or uploaded (awaiting user approval).  
> **Source Checkpoint:** [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) (revision `63a509cb`, SHA-256 `d37b9687...`, MIT License)  
> **Runtime Compatibility:** Verified on **unmodified upstream `litert-lm==0.21.0`** (`litert-lm-api==0.21.0`) with **zero GPU→CPU fallback ops** on Apple M4 Pro (macOS 27.3, Dawn WebGPU-over-Metal).

---

## Overview

These standalone `.litertlm` bundles convert [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) (3.34B total / 574M active params, DeepSeek-OCR VLM architecture) directly from Baidu's published BF16 safetensors into high-throughput GPU-accelerated LiteRT-LM packages — with **zero dependency on third-party intermediate `.litertlm` artifacts**.

### Key Architectural & Performance Improvements
1. **Native Sparse Top-6 MoE (`CUSTOM "moe"`):** Evaluates only the 6 active experts per token out of 64 routed experts (+ 2 fused shared experts, FP32 router & weighted reduction, exact unnormalized top-6 softmax `norm_topk_prob=False`, `SiLU` SwiGLU). Available in `int8_ch` (highest fidelity) and `int4_b32` / `int4_b128` (compact footprint).
2. **Fused GPU SDPA & In-Place KV Cache (`odml.sdpa_transposed` + `odml.cache_update`):** Skips unused KV-cache slots during decoding, boosting GPU decode **3.7×** over unfused BMM (`55 → 198–210 tok/s`) and sustaining **~198–206 tok/s** across 8K, 16K, and **32K** context profiles!
3. **Standalone `841 MB` FP16 `2048 × 2048` DeepEncoder Vision Encoder + GPU-Native Vision Adapter:**
   - Cuts vision encoder size **2.00×** (`1,678.5 MB → 841.25 MB`) via `FLOAT_CASTING` FP16 weights (`FULLY_CONNECTED` + `CONV_2D`) + FP16 `DEQUANTIZE` large positional-embedding compression + compact 1D `[255, 64]` global relative-position tables (`64×` smaller than pre-expanded `[128, 128, 64]` tables).
   - Fixes FP16 accumulation collapse in `128 × 128` global attention (`K = 16,384` `P @ V` matmul) via exact K-tiling (`pv_tiles = 64`), simultaneously preventing ML Drift's Dawn WebGPU 6.44 GB buffer-fusion OOM and cutting warm vision latency **`1.58×`** (`5.07 s → 3.20 s`) and full-model unified memory **`−1.52 GB`** (`5.23 GB → 3.70 GB`).
   - Replaces the community vision adapter's CPU-fallback `BROADCAST_TO` op with a pre-tiled `[1, 32, 1, 1280]` constant (`163 KB`) for **100% GPU delegation** (`0.68 ms`).
   - Preserves full `2048 × 2048` global resolution and all `1,057` vision embeddings (`cos = 0.9933` FP16 compute / `0.9999988` FP32 compute vs Baidu's `deepencoder.py`).
4. **8K, 16K, and 32K Long-Context Profiles:** Expands inline FP32 NeoX RoPE tables (`4.19 / 8.39 / 16.78 MB`) and KV caches cleanly up to the model's native `32,768`-token limit (`30,000+` SVG output tokens), unlocking complete valid XML SVGs on complex multi-panel infographics that truncate under 8K.
5. **Decoder Numerical Safety Preserved:** Enforces `prefer_activation_type: fp32` on `tf_lite_prefill_decode` while enabling `prefer_activation_type: fp16` solely on `tf_lite_vision_encoder` (independent per-section precision in `litert-lm==0.21.0`).

---

## Published Profile Matrix & Checksums

| Profile | File | Size | Context | Max SVG Out | Warm Init | Warm Vision | Warm Decode (`play_icon`) | Warm `phys_footprint` | SHA-256 (prefix) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **M4 8K `int8_ch`** | `unlimited-svg-m4-8k-int8_ch.litertlm` | 3.801 GB | 8,192 | ~7,132 | 0.13 s | 3.20 s | 198–203 tok/s | **3.70 GB** | `d9affd301d4ccb58...` |
| **M4 8K `int4_b32`** *(Recommended 8K)* | `unlimited-svg-m4-8k-int4_b32.litertlm` | **2.884 GB** | 8,192 | ~7,132 | **0.11 s** | 3.20 s | **205–210 tok/s** | **3.70 GB** | `1cc94d0b70ae0b21...` |
| **M4 8K `int4_b128`** *(Smallest)* | `unlimited-svg-m4-8k-int4_b128.litertlm` | **2.657 GB** | 8,192 | ~7,132 | **0.11 s** | 3.19 s | 207 tok/s | **3.70 GB** | `585f12b0a391f497...` |
| **M5 16K `int8_ch`** | `unlimited-svg-m5-16k-int8_ch.litertlm` | 3.805 GB | 16,384 | ~15,324 | 0.14 s | 3.24 s | 200 tok/s | 5.14 GB | `7197a196d2886cfd...` |
| **M5 16K `int4_b32`** *(Recommended 16K)* | `unlimited-svg-m5-16k-int4_b32.litertlm` | **2.888 GB** | 16,384 | ~15,324 | **0.13 s** | 3.21 s | **204–206 tok/s** | **5.14 GB** | `e25a2335f43c94a7...` |
| **M5 32K `int8_ch`** | `unlimited-svg-m5-32k-int8_ch.litertlm` | 3.813 GB | 32,768 | ~31,708 | 0.15 s | 3.24 s | 198 tok/s | 8.02 GB | `9ab951c0ac9282d5...` |
| **M5 32K `int4_b32`** *(Recommended 32K)* | `unlimited-svg-m5-32k-int4_b32.litertlm` | **2.896 GB** | 32,768 | ~31,708 | **0.14 s** | 3.23 s | **205–206 tok/s** | **8.02 GB** | `bc762df018415733...` |

Full SHA-256 checksums for every immutable baseline (M1, M3, M4, M5) are recorded in [docs/upstream/checksums.txt](checksums.txt).

---

## Reproduction Instructions

1. Download [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) into `artifacts/baidu-unlimited-svg/`.
2. Build any profile directly from Baidu's safetensors (~30–36 s per decoder profile once the `841 MB` vision encoder is cached):
   ```sh
   # 8K INT4-b32 (2.884 GB, highest 8-fixture mean SSIM 0.7515, 210 tok/s)
   uv run python scripts/build_unlimited_svg.py \
     --moe-quant int4_b32 --max-seq-len 8192 \
     --output artifacts/unlimited-svg-m4-8k-int4_b32.litertlm

   # 16K / 32K long-context profiles
   uv run python scripts/build_unlimited_svg.py \
     --moe-quant int4_b32 --max-seq-len 16384 \
     --output artifacts/unlimited-svg-m5-16k-int4_b32.litertlm

   uv run python scripts/build_unlimited_svg.py \
     --moe-quant int4_b32 --max-seq-len 32768 \
     --output artifacts/unlimited-svg-m5-32k-int4_b32.litertlm
   ```
3. Run the automated parity & validation suite:
   ```sh
   uv run pytest -q
   ```
4. Run inference on unmodified upstream `litert-lm==0.21.0` with `Backend.GPU()` for both `backend` and `vision_backend`, `max_num_images=1`, `max_num_tokens` matching the profile (`8192`, `16384`, or `32768`), a persistent `cache_dir`, and **without overriding decoder activation precision to FP16**.

---

## Head-to-Head Benchmark Summary (Apple M4 Pro, Same 5 Fixtures, Greedy Decoding)

- **Hardware / OS:** Apple MacBook Pro M4 Pro (14-core CPU, 20-core Metal 4 GPU, 48 GB unified memory), macOS 27.3 (`arm64`)
- **Fixtures (5 shared):** `play_icon.png`, `bar_chart.png`, `unlimited_svg_logo.png`, `gradient_badge.png`, `flowchart_diagram.png` (`max_output_tokens=7000`, `temperature=0.0`, identical `2048×2048` preprocessing; MLX `cached_key` cleared between runs so vision always runs)

| Engine & Precision | Disk Size | Cold Init | Warm Vision | Warm Wall TTFT | Warm Decode (`play_icon` / `logo`) | Warm `logo` Wall | Unified `phys_footprint` | Strict XML Valid | Mean 5-Fix SSIM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **LiteRT-LM M4 8K `int4_b32`** *(Stock GPU)* | **2.884 GB** | 1.07 s | 3.20 s | 3.47 s | **209.6 / 192.6 tok/s** | 14.38 s | **3.70 GB** | **5 / 5** | **0.8268** |
| **LiteRT-LM M4 8K `int8_ch`** *(Stock GPU)* | 3.801 GB | 3.28 s | 3.20 s | 3.47 s | **202.8 / 189.4 tok/s** | 13.37 s | **3.71 GB** | **5 / 5** | 0.8200 |
| **MLX Q8** (`unlimited-svg-mlx` + `GreedyHead`) | 3.557 GB | 0.35 s | **1.54 s** | **1.72 s** | **289.5 / 268.6 tok/s** | **8.4 s** | 4.62–4.85 GB | **5 / 5** | **0.8271** |
| **MLX BF16** (`baidu/Unlimited-SVG` native) | 6.673 GB | 0.48 s | **1.47 s** | **1.65 s** | 194.6 / 187.6 tok/s | 11.7 s | 7.25–7.45 GB | **5 / 5** | 0.8203 |
| **Chrome WebGPU ONNX** (`linoyts` `q4f16`) | **2.503 GB** | 2.32 s | ~3.45 s* | 3.45–3.54 s | 83.8 / 75.7 tok/s | 27.14 s | 8.24 GB (7 procs) | 4 / 5† | 0.8238 |
| LiteRT-LM M3 Baseline `int8_ch` (FP32 vis) | 4.638 GB | 4.95 s | 5.07 s | 5.33 s | 202.0 / 188.6 tok/s | 15.30 s | 5.23 GB | 5 / 5 | 0.8207 |
| LiteRT-LM M1 Dense GPU (64 experts, FP32 vis) | 3.467 GB | 3.41 s | 5.00 s | 6.47 s | 42.3 / 41.8 tok/s | 49.89 s | 7.01 GB | — | — |
| Community CPU (`mlboydaisuke` 10t) | 3.459 GB | 0.78 s | ~7.1 s | 10.03 s | 28.1 / 26.7 tok/s | 79.32 s | 10.86 GB (RSS) | — | — |

*\*Chrome ONNX `generate()` reports combined `wall_ttft_s` (vision encode + decoder prefill + first token).*  
*†ONNX `q4f16` emitted an unclosed/mismatched XML tag on `flowchart_diagram.png` line 41 (still rasterized leniently by Chrome at SSIM `0.7478`).*

### Key Takeaways
- **vs Community LiteRT CPU (`mlboydaisuke`):** **`7.5×` faster decode**, **`2.9×` faster TTFT**, **`5.9×` faster `logo` end-to-end wall time**, **`2.9×` lower memory**, and `8K → 32K` context support.
- **vs Chrome WebGPU ONNX (`linoyts/Unlimited-SVG-ONNX`):** **`2.5×` faster decode**, **`2.2×` lower unified memory (`3.70 GB` vs `8.24 GB`)**, `5/5` strict XML validity (vs `4/5`), and higher mean SSIM.
- **vs Native Metal MLX (`unlimited-svg-mlx`):** Outperforms MLX BF16 in decode throughput (`203–210` vs `188–195 tok/s`) at **half the memory** (`3.70` vs `7.25 GB`) and **2.3× smaller size**; uses **`0.9–1.15 GB` less unified memory** than MLX Q8 while matching its 5-fixture SSIM (`0.8268` vs `0.8271`). Remaining MLX Q8 speed gap (`1.54 s` vs `3.20 s` vision; `269–290` vs `190–210 tok/s` decode) is explained by MLX's native BF16 Metal FlashAttention with 4D additive bias and custom Cauchy-Schwarz `GreedyHead` vocabulary screening kernel.

---

## Known Limitations & Safety Warnings

1. **Never override decoder activations to FP16:** Globally forcing FP16 on `tf_lite_prefill_decode` causes infinite repetition loops (`"1 1 1..."`, 0% valid SVGs). Keep decoder `prefer_activation_type: fp32` (vision-only FP16 activation is safe and already enabled via our K-tiled `pv_tiles=64` global attention).
2. **Long-context KV cache memory:** Because KV caches are stored in FP32 to preserve decoder precision, warm unified `phys_footprint` scales linearly with context ceiling: `3.70 GB` (8K), `5.14 GB` (16K), `8.02 GB` (32K).
3. **Browser `@litert-lm/core` WebGPU status:** Currently blocked upstream by `wasm32` 4 GiB heap + `externalize_moe_weights=False` (`b/585390762`, `LiteRT#13030`). Browser deployment currently requires ONNX/Transformers.js or upstream LiteRT-LM externalized-MoE GPU support.
4. **Tested hardware scope:** Verified on Apple M4 Pro (macOS 27.3, Dawn WebGPU-over-Metal and XNNPACK CPU). Android Adreno/Mali GPU and iOS deployment have not been tested on-device yet.

---

## Attribution & Licensing

- **Model Weights & Upstream Architecture:** MIT License
  - [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) — Copyright (c) 2026 Baidu
  - [`deepseek-ai/DeepSeek-OCR`](https://huggingface.co/deepseek-ai/DeepSeek-OCR) — Copyright (c) 2023 DeepSeek
- **Conversion & Export Code (`src/deepseek_ocr_litert/`, `scripts/`):** Apache License 2.0 (see repository `LICENSE` and `THIRD_PARTY_NOTICES.md`).
- **Benchmark Comparison References (evaluated locally, unmodified):**
  - [`Anionex/unlimited-svg-mlx`](https://github.com/Anionex/unlimited-svg-mlx) (MIT License) + [`Blaizzy/mlx-vlm`](https://github.com/Blaizzy/mlx-vlm) (MIT License)
  - [`linoyts/Unlimited-SVG-ONNX`](https://huggingface.co/linoyts/Unlimited-SVG-ONNX) (MIT License) + `@huggingface/transformers` v4 (Apache-2.0 License)
