# DeepSeek-OCR & Unlimited-SVG for LiteRT / LiteRT-LM

Clean-room, architecture-level **LiteRT / LiteRT-LM** conversion tooling, validated `.litertlm` model artifacts, and minimal official-SDK integration examples for **`baidu/Unlimited-SVG`** (DeepSeek-OCR VLM architecture) across **4K, 8K, 16K, and 32K** contexts.

> **Core Project Direction:** We build optimized `.litertlm` artifacts and reproducible conversion tooling targeting **Google's unmodified official LiteRT-LM runtimes** (`litert-lm==0.21.0`, `litertlm-android:0.21.0`, `CLiteRTLM.xcframework v0.21.0`, `@litert-lm/core@0.22.0-nightly.20261220`) — **not** another custom inference runtime or SDK wrapper.  
> **Release Status:** `v0.1.0` release package verified locally across **all four physically tested devices** (MacBook Pro M4 Pro native & Chrome WebGPU, physical iPhone 15, physical iQOO Z10R, and physical OnePlus Pad Lite). **Not published externally yet.**

---

## Verified Physical Hardware Compatibility Matrix

*Every row below executed the full `2048 × 2048` image-to-SVG pipeline end-to-end on physical hardware with zero silent CPU fallback. Untested hardware, emulators, simulators, and MediaTek NPU (audited & rejected due to silent CPU fallback) are explicitly excluded.*

| Physical Device | Hardware / OS | Official Runtime | Recommended Default Profile | Verified Backends | Decode Speed (`play_icon`) | Prefill (`1,060` tok) | Peak Memory |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | :--- |
| **MacBook Pro M4 Pro** | Apple M4 Pro · 48 GB · macOS 27.3 | `litert-lm==0.21.0` | `m5-16k-int4_b32` (`2.888 GB`) *(86% valid all-50)* or `m5-32k-int8_ch` *(98% valid all-50)* | **Metal GPU** (0 fallback) · CPU | **198–224 tok/s** GPU (`73–84` CPU) | **3,922–4,191 tok/s** | `3.24 GB` (4K) / `3.70 GB` (8K) / `5.14–5.79 GB` (16K) / `8.02–8.53 GB` (32K) |
| **MacBook Pro M4 Pro (Browser)** | Chrome WebGPU (`shader-f16`) · macOS 27.3 | `@litert-lm/core@0.22.0-nightly.20261220` | `m7-browser-8k-int4_b32` (`2.736 GB`) or `m7-browser-4k-int4_b32` (`2.734 GB`) | **WebGPU** (0 fallback) | **179.9–193.1 tok/s** (`2.2×` ONNX WebGPU) | — | `9.05–10.67 GB` (7 Chrome procs) |
| **iPhone 15** (`iPhone15,4`) | Apple A16 Bionic · 5.55 GiB RAM (`4,086 MiB` cap*) · iOS 27.3 | `CLiteRTLM.xcframework v0.21.0` | `m7-mobile-4k-int4_b32` (`2.734 GB`, `<=96 MiB` buf) | **Metal GPU** (`residency=false`, 0 fallback) | **11.63 / 4.06 tok/s** (2/2 repeated) | **323.6 / 271.4 tok/s** | `2,327–2,328 MiB` `phys` (`1,768 MiB` free) |
| **iQOO Z10R** (`I2410`) | MediaTek MT6878 Dimensity 7400 · ARM Mali-G615 MC2 · 7.27 GiB RAM · Android 16 | `litertlm-android:0.21.0` | `m7-mobile-4k-int4_b32` (`2.734 GB`, `<=96 MiB` buf) | **Mali-G615 OpenCL GPU** (0 fallback) · **CPU (4t)** | **11.60–12.58 tok/s** GPU · **13.28–13.69 tok/s** CPU | **236.9–243.6 tok/s** GPU (`4.6×` CPU) | `4.47 GiB` GPU + `2.24 GiB` host (`3.46 GiB` CPU) |
| **OnePlus Pad Lite** (`OPD2481`) | MediaTek MT6789 Helio G100 · ARM Mali-G57 MC2 · 7.50 GiB RAM · Android 16 | `litertlm-android:0.21.0` | `m7-mobile-4k-int4_b32` (`2.734 GB`, `<=96 MiB` buf) | **Mali-G57 OpenCL GPU** (0 fallback) · **CPU (6t)** | **8.28–8.33 tok/s** GPU · **8.29–8.34 tok/s** CPU | **75.4–76.4 tok/s** GPU (`1.8×` CPU) | `4.39 GiB` GPU + `2.37 GiB` host (`4.46 GiB` CPU) |

*\*iPhone 15 requires the `com.apple.developer.kernel.increased-memory-limit` entitlement plus `enable_metal_residency_set=false` and `autoreleasepool` per conversation.*

---

## Complete 50-Image Official `Unlimited-SVG-Bench` Results (`8K → 16K → 32K`)

Evaluated across all 50 stratified MIT-licensed images spanning all 15 categories of [`ernie-research/Unlimited-SVG-Bench`](https://huggingface.co/datasets/ernie-research/Unlimited-SVG-Bench) on Apple M4 Pro GPU (`litert-lm==0.21.0`). **Failed and truncated outputs are included in every All-50 denominator (`0` repetition loops, `0` GPU→CPU fallback across all runs):**

| Quant Family & Context Tier | Disk Size | Valid XML (All 50) | Capped | Rep / Fallback | Mean Decode | **Mean SSIM (All 50)** | Mean SSIM (Valid) | **PSNR Score `/25` (All 50)** | Peak `phys_footprint` |
| :--- | ---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `int4_b32` — 8K only | 2.884 GB | 20 / 50 (`40.0%`) | 29 | **0 / No** | 167.7 t/s | 0.2516 | 0.6291 | 4.06 | 4.31 GB |
| `int4_b32` — Up to 16K | 2.888 GB | **43 / 50 (`86.0%`)** | 5 | **0 / No** | 152.3 t/s | **0.4325** | 0.5029 | 5.22 | 5.79 GB |
| **`int4_b32` — Up to 32K** *(Default)* | 2.896 GB | **47 / 50 (`94.0%`)** | 1 | **0 / No** | **150.9 t/s** | **0.4514** | 0.4802 | 5.28 | 8.53 GB |
| `int8_ch` — 8K only | 3.801 GB | 21 / 50 (`42.0%`) | 29 | **0 / No** | 162.1 t/s | 0.2625 | 0.6251 | 4.33 | 4.04 GB |
| `int8_ch` — Up to 16K | 3.805 GB | **44 / 50 (`88.0%`)** | 6 | **0 / No** | 150.0 t/s | **0.4502** | 0.5115 | 5.44 | 5.50 GB |
| **`int8_ch` — Up to 32K** *(High-Prec)* | 3.813 GB | **49 / 50 (`98.0%`)** | **0** | **0 / No** | **148.4 t/s** | **0.4827** | **0.4925** | **5.56** | **8.25 GB** |

---

## Quickstart

### 1. Environment Setup (macOS ARM64, Python 3.12 via `mise` + `uv`)
```sh
uv sync --locked
```

### 2. Export Reproducible `.litertlm` Artifacts Directly From `baidu/Unlimited-SVG`
Download [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) (`model-00001-of-000001.safetensors` + `tokenizer.json`) into `artifacts/baidu-unlimited-svg/`, then build any desktop, browser, or mobile preset directly (zero third-party `.litertlm` dependencies, zero TensorFlow):

```sh
# Desktop presets (externalized non-MoE FCs, 8K / 16K / 32K, int4_b32 or int8_ch)
uv run python scripts/build_unlimited_svg.py \
  --preset desktop --moe-quant int4_b32 --max-seq-len 16384 \
  --out artifacts/unlimited-svg-m5-16k-int4_b32.litertlm

uv run python scripts/build_unlimited_svg.py \
  --preset desktop --moe-quant int8_ch --max-seq-len 32768 \
  --out artifacts/unlimited-svg-m5-32k-int8_ch.litertlm

# Browser WebGPU preset (all-inline weights, <= 96 MiB GPU buffers, 8K or 4K)
uv run python scripts/build_unlimited_svg.py \
  --preset browser \
  --out artifacts/unlimited-svg-m7-browser-8k-int4_b32.litertlm

# Mobile preset for physical iOS & Android (4K ctx, INT4-b32 MoE+vocab, <= 96 MiB GPU buffers)
uv run python scripts/build_unlimited_svg.py \
  --preset mobile \
  --out artifacts/unlimited-svg-m7-mobile-4k-int4_b32.litertlm
```

*(Pass `--no-vision-cache` for a full cold rebuild of the `841 MB` DeepEncoder, verified in `106.1 s` to match all 8 sections SHA-256 byte-for-byte in a clean venv.)*

### 3. Minimal Official-Runtime Examples (Zero Custom SDK Wrappers)
- **macOS Python (`litert-lm==0.21.0`):** [examples/generate_svg.py](examples/generate_svg.py)
  ```sh
  uv run python examples/generate_svg.py \
    --model artifacts/unlimited-svg-m5-16k-int4_b32.litertlm \
    --image tests/fixtures/play_icon.png \
    --out /tmp/play_icon.svg
  ```
- **Browser WebGPU Demo (`@litert-lm/core@0.22.0-nightly.20261220`):** [examples/browser/](examples/browser/) — image upload, streaming sanitized SVG preview, live metrics, SVG download.
- **iOS Physical Device App (`CLiteRTLM.xcframework v0.21.0`):** [examples/ios/](examples/ios/) — verified on physical iPhone 15 Metal GPU.
- **Android Physical Device App (`litertlm-android:0.21.0`):** [examples/android/](examples/android/) — verified on physical iQOO Z10R & OnePlus Pad Lite (CPU + Mali OpenCL GPU).

### 4. Run Automated Parity, Buffer Ceiling, Reliability & Validation Tests
```sh
uv run pytest -q
```

---

## Architecture & Critical Invariants

Verified directly against Baidu's PyTorch reference (`modeling_unlimitedsvg.py`, `modeling_deepseekv2.py`, `deepencoder.py`):

1. **Standard Llama MHA (`use_mla=False`):** 10 Q heads, 10 KV heads, `head_dim=128`, no biases, half-split (NeoX) inline FP32 RoPE (`rope_theta=10000.0`).
2. **Exact DeepSeek-V2 MoE Routing:** 64 routed experts (`moe_intermediate_size=896`), `top_k=6`, 2 fused shared experts (`1792`), `scoring_func="softmax"`, `topk_method="greedy"`, **`norm_topk_prob=False`**, `routed_scaling_factor=1.0`, FP32 router & weighted reduction, `SiLU` SwiGLU, `torch.ops.tfl.topk_v2` (`int32`), and `renormalized_top_weights=True` on `CUSTOM "moe"` so ML Drift does **not** renormalize unnormalized probabilities.
3. **Independent Per-Section Precision:** `tf_lite_prefill_decode` strictly keeps `prefer_activation_type: fp32` (forcing FP16 decoder activations causes infinite repetition loops), while `tf_lite_vision_encoder` safely runs `prefer_activation_type: fp16` thanks to exact K-tiled global `P @ V` (`pv_tiles=64`).
4. **Full `2048 × 2048` DeepEncoder (`<= 96 MiB` mobile/browser buffers):** SAM ViT-B (8 window-14 + 4 global 128×128, `chunk_h=2` for mobile/browser) → neck + 4× conv downsampler → CLIP-L-14-224 (`quick_gelu`, fused `odml.scaled_dot_product_attention`) → linear projector (`2048→1280`) → GPU-native vision adapter (`0` `BROADCAST_TO`) → `1,057` vision embeddings.

---

## Repository Layout & Documentation

- `src/deepseek_ocr_litert/` — Reusable architecture modules: `config.py`, `moe_implementations.py`, `sparse_decoder.py`, `vision_encoder.py`, `vision_export.py`, `litert_runner.py`, `parity.py`, `svg_validation.py`, `visual_eval.py`.
- `scripts/` — End-to-end preset builder (`build_unlimited_svg.py`), decoder builder (`build_sparse_decoder.py`), M1 RoPE repair (`repair_rope_gpu.py`), physical device runners (`run_ios_device_bench.sh`, `run_android_device_bench.sh`), browser smoke test (`smoke_test_browser_demo.mjs`), and complete 50-image benchmark suite (`benchmark_50img_longctx.py`).
- `examples/` — Minimal official-SDK integrations: [generate_svg.py](examples/generate_svg.py), [browser/](examples/browser/), [ios/](examples/ios/), [android/](examples/android/).
- `tests/` — Automated numerical parity, `< 128 MiB` preset buffer audit, vision export, sparse decoder, SVG quality, RoPE repair, and multi-turn reliability suites (`uv run pytest`).
- **Engineering Documentation:**
  - [PROGRESS.md](PROGRESS.md) — Milestone tracker & verified checkpoints
  - [docs/architecture.md](docs/architecture.md) — Operator lowering, stub-grafting, vision K-tiling, and cross-platform packaging architecture
  - [docs/benchmarks.md](docs/benchmarks.md) — Complete M1–M7 benchmarks (50-image `8K→16K→32K`, MLX, ONNX, physical M4 Pro / iPhone 15 / iQOO Z10R / OnePlus Pad Lite / Chrome WebGPU)
  - [docs/mobile-feasibility.md](docs/mobile-feasibility.md) — Physical iPhone 15, iQOO Z10R & OnePlus Pad Lite validation + `< 128 MiB` buffer audit
  - [docs/browser-webgpu-feasibility.md](docs/browser-webgpu-feasibility.md) — Chrome WebGPU live 180–193 tok/s results, memory experiments, and upstream roadmap
  - [docs/feasibility.md](docs/feasibility.md) — Phase 0 architecture & toolchain feasibility research
  - [docs/decisions.md](docs/decisions.md) — Architecture Decision Records (`ADR-001` – `ADR-012`)
  - [docs/blockers.md](docs/blockers.md) — Tracked upstream LiteRT / LiteRT-LM blockers & mitigations
  - [docs/releases/v0.1.0.md](docs/releases/v0.1.0.md) — Final `v0.1.0` release notes
  - [docs/upstream/](docs/upstream/) — Publication-ready HF model card, immutable SHA-256 checksums, and 3 upstream issue drafts + patch

---

## Licensing & Attribution

- **Repository Code (`src/`, `scripts/`, `tests/`, `examples/`):** [Apache License 2.0](LICENSE).
- **Upstream Model Weights & Benchmarks:** MIT License (`baidu/Unlimited-SVG`, `ernie-research/Unlimited-SVG-Bench`, `deepseek-ai/DeepSeek-OCR`, `baidu/Unlimited-OCR`). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for complete attribution.
