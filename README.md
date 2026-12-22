# DeepSeek-OCR & Unlimited-SVG for LiteRT / LiteRT-LM

Clean-room, architecture-level **LiteRT / LiteRT-LM** conversion, verification, and benchmarking toolkit for the **DeepSeek-OCR** VLM family — starting with production-ready, standalone GPU `.litertlm` artifacts for **[`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG)** across **8K, 16K, and 32K** context profiles.

> **Status:** `v0.1.0` Release Candidate ready locally. Runs on **unmodified upstream `litert-lm==0.21.0`** with **zero GPU→CPU fallback ops** on Apple Silicon Metal GPU (`198–210 tok/s` decode, `~4.0K tok/s` prefill, `3.70 GB` unified memory at 8K), verified live on **iOS 27.3 Simulator (`CLiteRTLM v0.21.0`)**, and verified live in **Google Chrome WebGPU (`@litert-lm/core@0.22.0-nightly`)** at **`170–183 tok/s`**.

---

## Key Highlights (Apple M4 Pro, Unmodified `litert-lm==0.21.0`)

| Metric | Community CPU `.litertlm` (`mlboydaisuke`) | **This Repo `m4-8k-int4_b32` (Default)** | **This Repo `m4-8k-int8_ch` (High-Precision)** | **This Repo `m5-32k-int4_b32` (32K Long Context)** |
| :--- | ---: | ---: | ---: | ---: |
| **Disk Size** | 3.459 GB | **2.884 GB** | 3.801 GB | **2.896 GB** |
| **Context / Max SVG Output** | 8K (~7K out) | 8K (~7K out) | 8K (~7K out) | **32K (~31.7K out; verified 18.8K out)** |
| **MoE Execution** | Dense (all 64 experts) | **Sparse Top-6 (`CUSTOM "moe"`)** | **Sparse Top-6 (`CUSTOM "moe"`)** | **Sparse Top-6 (`CUSTOM "moe"`)** |
| **Vision Encoder (`2048×2048`)** | 1,678.6 MB FP32 | **841.25 MB FP16 (standalone)** | **841.25 MB FP16 (standalone)** | **841.25 MB FP16 (standalone)** |
| **GPU Acceleration (0 Fallback)** | Broken on GPU | **100% GPU** | **100% GPU** | **100% GPU** |
| **Warm Vision Latency** | ~7.1 s (CPU) | **3.20 s** | **3.20 s** | **3.23 s** |
| **Warm Decode Speed (`play_icon`)** | 28.1 tok/s | **209.6 tok/s (`7.5×`)** | **202.8 tok/s (`7.2×`)** | **205.8 tok/s (`7.3×`)** |
| **Warm `logo` Total Wall Time** | 79.32 s | **14.38 s (`5.5×`)** | **13.37 s (`5.9×`)** | **14.6 s** |
| **Warm Unified `phys_footprint`** | 10.86 GB (RSS) | **3.70 GB** | **3.71 GB** | **8.02 GB** |
| **Standalone From Baidu Safetensors** | No (closed script) | **Yes (`106 s` clean rebuild)** | **Yes** | **Yes** |

### 50-Image Official `Unlimited-SVG-Bench` Summary (All 15 Categories, MIT)
| Profile (8K, `max_out=7000`) | Size | Valid XML (Non-Capped) | 8K Capped (Photos/Scenes) | Repetitive / GPU Fallback | Mean Vision | Mean Prefill | Mean Decode | Mean Valid SSIM / PSNR | Unified `phys_footprint` |
| :--- | ---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: | :---: |
| **`m4-8k-int4_b32`** *(Default)* | **2.884 GB** | **20 / 21 (`95.2%`)** (`20/50` all) | `29 / 50` (`58%`) | **`0` / `No`** | **3.19 s** | **4,115 t/s** | **167.7 t/s** | **`0.6291` / `14.34 dB`** | `3.87–4.31 GB` |
| **`m4-8k-int8_ch`** *(High-Prec)* | 3.801 GB | **21 / 21 (`100.0%`)** (`21/50` all) | `29 / 50` (`58%`) | **`0` / `No`** | **3.18 s** | **4,041 t/s** | **162.1 t/s** | **`0.6251` / `14.55 dB`** | `3.60–4.04 GB` |

*(Across 100 official benchmark runs: `100%` completion on `infographic`, `figure`, `text`, `wordart` — e.g. `wordart` SSIM `0.965`, `product` SSIM `0.851–0.885` — while complex photographic/artistic scenes cleanly hit the 8K `7,000`-token cap with `0` repetition loops and complete cleanly under our 16K/32K profiles, verified up to **`18,863` output / `19,923` total tokens** on `anime-083.jpg`.)*

---

## Quickstart

### 1. Environment Setup (macOS ARM64, Python 3.12 via `mise` + `uv`)
```sh
uv sync --locked
```

### 2. Build Standalone `.litertlm` Artifacts From `baidu/Unlimited-SVG`
Download [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) (`model-00001-of-000001.safetensors` + `tokenizer.json`) into `artifacts/baidu-unlimited-svg/`, then export any precision & context profile directly (zero third-party `.litertlm` dependencies, zero TensorFlow):

```sh
# Recommended default (8K, INT4-b32, 2.884 GB, 3.70 GB unified memory)
uv run python scripts/build_unlimited_svg.py \
  --moe-quant int4_b32 --max-seq-len 8192 \
  --out artifacts/unlimited-svg-m4-8k-int4_b32.litertlm

# Higher-precision alternative (8K, INT8-ch, 3.801 GB)
uv run python scripts/build_unlimited_svg.py \
  --moe-quant int8_ch --max-seq-len 8192 \
  --out artifacts/unlimited-svg-m4-8k-int8_ch.litertlm

# Long-context profiles for complex scenes & infographics (16K / 32K)
uv run python scripts/build_unlimited_svg.py \
  --moe-quant int4_b32 --max-seq-len 16384 \
  --out artifacts/unlimited-svg-m5-16k-int4_b32.litertlm

uv run python scripts/build_unlimited_svg.py \
  --moe-quant int4_b32 --max-seq-len 32768 \
  --out artifacts/unlimited-svg-m5-32k-int4_b32.litertlm
```

*(Pass `--no-vision-cache` for a full cold rebuild of the `841 MB` DeepEncoder, verified in `106.1 s` to match all 8 sections SHA-256 byte-for-byte in a clean venv.)*

### 3. Generate Streaming SVGs on GPU
```sh
uv run python examples/generate_svg.py \
  --model artifacts/unlimited-svg-m4-8k-int4_b32.litertlm \
  --image tests/fixtures/play_icon.png \
  --out /tmp/play_icon.svg
```

### 4. Run Automated Parity, Reliability & Validation Tests
```sh
uv run pytest -q
```

---

## Architecture & Critical Invariants

Verified directly against Baidu's PyTorch reference (`modeling_unlimitedsvg.py`, `modeling_deepseekv2.py`, `deepencoder.py`):

1. **Standard Llama MHA (`use_mla=False`):** 10 Q heads, 10 KV heads, `head_dim=128`, no biases, half-split (NeoX) inline FP32 RoPE (`rope_theta=10000.0`).
2. **Exact DeepSeek-V2 MoE Routing:** 64 routed experts (`moe_intermediate_size=896`), `top_k=6`, 2 fused shared experts (`1792`), `scoring_func="softmax"`, `topk_method="greedy"`, **`norm_topk_prob=False`**, `routed_scaling_factor=1.0`, FP32 router & weighted reduction, `SiLU` SwiGLU, `torch.ops.tfl.topk_v2` (`int32`), and `renormalized_top_weights=True` on `CUSTOM "moe"` so ML Drift does **not** renormalize unnormalized probabilities.
3. **Independent Per-Section Precision:** `tf_lite_prefill_decode` strictly keeps `prefer_activation_type: fp32` (forcing FP16 decoder activations causes infinite repetition loops), while `tf_lite_vision_encoder` safely runs `prefer_activation_type: fp16` thanks to exact K-tiled global `P @ V` (`chunk_h=4, pv_tiles=64`).
4. **Full `2048 × 2048` DeepEncoder:** SAM ViT-B (8 window-14 + 4 global 128×128) → neck + 4× conv downsampler → CLIP-L-14-224 (`quick_gelu`, fused `odml.scaled_dot_product_attention`) → linear projector (`2048→1280`) → GPU-native vision adapter (`0` `BROADCAST_TO`) → `1,057` vision embeddings.

---

## Repository Layout & Documentation

- `src/deepseek_ocr_litert/` — Reusable architecture modules: `config.py`, `moe_implementations.py`, `sparse_decoder.py`, `vision_encoder.py`, `vision_export.py`, `litert_runner.py`, `parity.py`, `svg_validation.py`, `visual_eval.py`.
- `scripts/` — End-to-end builder (`build_unlimited_svg.py`), decoder builder (`build_sparse_decoder.py`), M1 RoPE repair (`repair_rope_gpu.py`), MoE/vision spikes, benchmarks (`benchmark_litertlm.py`, `benchmark_long_context.py`, `benchmark_50img_bench.py`, `benchmark_mlx.py`, `benchmark_onnx_browser.mjs`), and Phase B/C probes (`ios_sim_probe.c`, `build_browser_probes.py`, `probe_browser_webgpu.mjs`, `probe_browser_full_multimodal.mjs`).
- `examples/` — Standalone streaming inference script ([examples/generate_svg.py](examples/generate_svg.py)).
- `tests/` — Automated numerical parity, vision export, sparse decoder, SVG quality, RoPE repair, and multi-turn release reliability suites (`uv run pytest`).
- **Engineering Documentation:**
  - [PROGRESS.md](PROGRESS.md) — Milestone tracker & verified checkpoints
  - [docs/architecture.md](docs/architecture.md) — Operator lowering, stub-grafting, vision K-tiling, and 8K–32K scaling design
  - [docs/benchmarks.md](docs/benchmarks.md) — Full reproducible benchmark suite (M1–M6, MLX, Chrome WebGPU ONNX, 50-image bench, 32K >18K tokens)
  - [docs/mobile-feasibility.md](docs/mobile-feasibility.md) — Phase B iOS Simulator live results, Android SDK audit, 128 MiB buffer table, mobile RAM matrix
  - [docs/browser-webgpu-feasibility.md](docs/browser-webgpu-feasibility.md) — Phase C Chrome WebGPU live 170–183 tok/s breakthrough, 18 isolated probes, ranked roadmap
  - [docs/feasibility.md](docs/feasibility.md) — Phase 0 architecture & toolchain feasibility research
  - [docs/decisions.md](docs/decisions.md) — Architecture Decision Records (ADR-001 – ADR-010)
  - [docs/blockers.md](docs/blockers.md) — Tracked upstream LiteRT / LiteRT-LM blockers & mitigations
  - [docs/releases/v0.1.0.md](docs/releases/v0.1.0.md) — `v0.1.0` Release Candidate notes
  - [docs/upstream/](docs/upstream/) — Publication-ready HF model card, immutable SHA-256 checksums, and upstream issue drafts + patches

---

## Licensing & Attribution

- **Repository Code (`src/`, `scripts/`, `tests/`, `examples/`):** [Apache License 2.0](LICENSE).
- **Upstream Model Weights & Benchmarks:** MIT License (`baidu/Unlimited-SVG`, `ernie-research/Unlimited-SVG-Bench`, `deepseek-ai/DeepSeek-OCR`, `baidu/Unlimited-OCR`). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for complete attribution.
