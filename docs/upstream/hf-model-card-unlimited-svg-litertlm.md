---
license: mit
library_name: litert-lm
pipeline_tag: image-text-to-text
tags:
  - litert
  - litert-lm
  - tflite
  - deepseek-ocr
  - unlimited-svg
  - svg
  - multimodal
  - moe
  - sparse-moe
  - on-device
base_model: baidu/Unlimited-SVG
---

# Unlimited-SVG for LiteRT-LM (Sparse Top-6 MoE + FP16 2048×2048 DeepEncoder, 8K / 16K / 32K)

> **Draft Status:** Local release candidate model card — **NOT published or uploaded** (awaiting approval).  
> **Base Model:** [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) (`rev 63a509cb`, MIT License, Copyright (c) 2026 Baidu)  
> **Runtime Compatibility:** Verified on **unmodified upstream `litert-lm==0.21.0`** (`litert-lm-api==0.21.0`, `CLiteRTLM.xcframework v0.21.0`) with **zero GPU→CPU fallback ops** on Apple M4 Pro (macOS 27.3, Dawn WebGPU-over-Metal) and verified live on Xcode iOS 27.3 Simulator Metal (`CLiteRTLM v0.21.0`).

## Model Summary

This release provides 100% standalone, clean-room `.litertlm` conversions of [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) (3.34B total / 574M active parameters, DeepSeek-OCR VLM architecture) built directly from Baidu's published BF16 safetensors checkpoint — with **no dependency on third-party intermediate `.litertlm` artifacts**.

Key capabilities:
- **Native Sparse Top-6 MoE (`CUSTOM "moe"`):** Dispatches only the 6 active routed experts out of 64 per token (+ 2 fused shared experts, FP32 router & weighted reduction, exact unnormalized top-6 softmax `norm_topk_prob=False`, `SiLU` SwiGLU).
- **Fused GPU SDPA & In-Place KV Cache (`odml.sdpa_transposed` + `odml.cache_update`):** Sustains **`198–210 tok/s`** GPU decode on Apple M4 Pro from 8K through 32K context (`~4.0K tok/s` prefill).
- **Compact Standalone `841 MB` FP16 `2048 × 2048` DeepEncoder + GPU-Native Vision Adapter:** Preserves the original `2048 × 2048` resolution and all `1,057` vision embeddings while cutting vision weights **2.00×** (`1.68 GB → 841.25 MB`), cutting warm vision latency **`1.58×`** (`5.07 s → 3.20 s`), and saving **`1.52 GB`** unified memory via K-tiled global attention (`pv_tiles=64`) and FP16 constant compression.
- **Native 8K, 16K, and 32K Long-Context Support:** Validated end-to-end up to **`18,863` SVG output tokens (`19,923` total tokens)** on 32K with zero memory drift (`0.4 MB` over 18.8K tokens) and strict XML validity.
- **Preserved Decoder Numerical Precision:** Enforces `prefer_activation_type: fp32` on the decoder while applying `prefer_activation_type: fp16` solely to the vision encoder.

---

## Recommended Artifacts & Selection Guide

> **Default recommendation:** Use **`int4_b32`** (`unlimited-svg-m4-8k-int4_b32.litertlm` for standard SVGs under 7K tokens; `m5-16k-int4_b32` or `m5-32k-int4_b32` for complex scenes/illustrations/infographics). Use **`int8_ch`** when maximum FP32-like MoE weight fidelity is preferred over disk size (`+0.92 GB`).

| Release File | Tier | Context | Max SVG Out | Disk Size | Warm Init | Warm Vision | Warm Decode (`play_icon`) | Warm `phys_footprint` (M4 Pro) | SHA-256 |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`unlimited-svg-m4-8k-int4_b32.litertlm`** | **Recommended Default (8K)** | 8,192 | ~7,132 | **2.884 GB** | 0.11 s | 3.20 s | **209.6 tok/s** | **3.70 GB** | `1cc94d0b70ae0b211fa8d83de006491f8094768a6824d4844b3f487df4684f79` |
| **`unlimited-svg-m4-8k-int8_ch.litertlm`** | **High-Precision Alt (8K)** | 8,192 | ~7,132 | 3.801 GB | 0.13 s | 3.20 s | 202.8 tok/s | **3.71 GB** | `d9affd301d4ccb5818b2f5cfabba83e98992fa374bc08d06c7315db51770aa01` |
| **`unlimited-svg-m5-16k-int4_b32.litertlm`** | **Recommended 16K** | 16,384 | ~15,324 | **2.888 GB** | 0.13 s | 3.21 s | **203.6 tok/s** | 5.14 GB | `e25a2335f43c94a735706d6ca4c0639afecb2db42296297d00b931c35677824e` |
| **`unlimited-svg-m5-16k-int8_ch.litertlm`** | High-Precision Alt (16K) | 16,384 | ~15,324 | 3.805 GB | 0.14 s | 3.25 s | 199.9 tok/s | 5.14 GB | `7197a196d2886cfd5ed686d71bf33404d05faf8bf37296cddf1fa75347868bf8` |
| **`unlimited-svg-m5-32k-int4_b32.litertlm`** | **Recommended 32K** | 32,768 | ~31,708 | **2.896 GB** | 0.14 s | 3.23 s | **205.8 tok/s** | 8.02 GB | `bc762df0184157331032f21ded9e01c7df6b67e93508cafb3e5d89de0a5c2a4d` |
| **`unlimited-svg-m5-32k-int8_ch.litertlm`** | High-Precision Alt (32K) | 32,768 | ~31,708 | 3.813 GB | 0.15 s | 3.25 s | 198.1 tok/s | 8.02 GB | `9ab951c0ac9282d5c2585c416e34a4aa0fedc96c6ca1f3e77d98512f26a470da` |
| `unlimited-svg-m4-8k-int4_b128.litertlm` | Compact Experimental (8K) | 8,192 | ~7,132 | **2.657 GB** | 0.11 s | 3.20 s | 206.9 tok/s | **3.70 GB** | `585f12b0a391f4973308fdbf4b007616df76fc23c38a576932896206fe7737c6` |

*(Note: `int4_b128` saves `227 MB` vs `int4_b32` but loses fine gradient accuracy on `gradient_badge.png` — SSIM `0.8631` vs `0.9609` for `int4_b32` and `0.9679` for `int8_ch`. Prefer `int4_b32` for general use.)*

---

## Quickstart Usage

### Python (`litert-lm==0.21.0`, macOS Apple Silicon GPU)

```python
import tempfile
from pathlib import Path
from PIL import Image, ImageOps
import litert_lm as lm

def preprocess_unlimited_svg(image_path: str, out_png: str) -> str:
    img = ImageOps.exif_transpose(Image.open(image_path))
    if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.getchannel("A"))
        img = bg
    else:
        img = img.convert("RGB")
    img = ImageOps.pad(img, (2048, 2048), method=Image.Resampling.BICUBIC, color=(127, 127, 127))
    img.save(out_png)
    return out_png

with tempfile.TemporaryDirectory() as td:
    prep = preprocess_unlimited_svg("input.png", str(Path(td) / "prepared.png"))
    with lm.Engine(
        "unlimited-svg-m4-8k-int4_b32.litertlm",
        backend=lm.Backend.GPU(),
        vision_backend=lm.Backend.GPU(),
        max_num_images=1,
        max_num_tokens=8192,            # Match profile: 8192, 16384, or 32768
        cache_dir="./litert_cache",     # Persistent shader cache cuts warm init to ~0.11s
    ) as engine:
        msg = lm.Message.user(
            lm.Contents.of(lm.Content.ImageFile(prep), "<image_soft_token> SVG:")
        )
        with engine.create_conversation(max_output_tokens=7000) as chat:
            svg = "".join(str(chunk) for chunk in chat.send_message_stream(msg))
print(svg)
```

> **CRITICAL — Do NOT override `activation_data_type` to `FLOAT16` on the decoder!**  
> Globally overriding decoder activations to FP16 causes catastrophic repetition loops (`"1 1 1..."`, 0% valid SVGs). Each `.litertlm` already encodes safe per-section defaults (`prefer_activation_type: fp16` on `tf_lite_vision_encoder`, `prefer_activation_type: fp32` on `tf_lite_prefill_decode`).

### Standalone CLI Example (Included in Repository)
```sh
uv run python examples/generate_svg.py \
  --model artifacts/unlimited-svg-m4-8k-int4_b32.litertlm \
  --image tests/fixtures/play_icon.png \
  --out output.svg
```

---

## Benchmarks (Apple MacBook Pro M4 Pro, 48 GB, macOS 27.3)

### 1. Official 50-Image `Unlimited-SVG-Bench` Evaluation (All 15 Categories, MIT)
Evaluated across **50 stratified MIT-licensed images spanning all 15 categories** of [`ernie-research/Unlimited-SVG-Bench`](https://huggingface.co/datasets/ernie-research/Unlimited-SVG-Bench) (`rev 7e733a76`, greedy decoding, `ctx=8192`, `max_output_tokens=7000`, `litert-lm==0.21.0` Metal GPU+GPU):

| Profile | Disk Size | Cold Init | Valid XML (Non-Capped) | Valid Overall | 8K Capped | Repetitive / Fallback | Mean Vision | Mean Prefill | Mean Decode | Mean Valid SSIM / PSNR | Unified `phys_footprint` |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: | :---: |
| **`m4-8k-int4_b32`** *(Default)* | **2.884 GB** | **1.10 s** | **20 / 21 (`95.2%`)** | 20 / 50 | 29 / 50 | **0 / No** | 3.185 s | **4,114.9 t/s** | **167.66 t/s** | **0.6291** / 14.34 dB | 3.87–4.31 GB |
| **`m4-8k-int8_ch`** *(High-Prec)* | 3.801 GB | 4.90 s | **21 / 21 (`100.0%`)** | 21 / 50 | 29 / 50 | **0 / No** | 3.183 s | 4,041.2 t/s | 162.10 t/s | 0.6251 / **14.55 dB** | 3.60–4.04 GB |

*Structured vector categories (`infographic` 5/5, `figure` 3/3, `text` 3/3, `wordart` 2/2 SSIM `0.965`, `product` SSIM `0.851–0.885`) complete reliably inside 8K; complex photographs/paintings (`animal`, `anime`, `art`, `building`, `nature`, `scene`) routinely exceed 7K tokens (`29/50` capped, `0` repetition loops) and should use the `16K` or `32K` profiles.*

### 2. Genuinely Long >10K & >18K Output-Token 32K Context Validation (`ernie-research/Unlimited-SVG-Bench`)
Measured in isolated subprocesses on unmodified `litert-lm==0.21.0` (Apple M4 Pro GPU+GPU, `0` CPU fallback):

| Benchmark Image | Profile | Output / Cap Tokens | Total Tokens | Avg Decode Speed | Windowed Speed (`2K → 10K → 18K`) | Strict XML Valid | Rendered SSIM / PSNR | Warm `phys_footprint` |
| :--- | :--- | :---: | ---: | ---: | :---: | :---: | :---: | ---: |
| `scene-052.jpg` | `m4-8k-int4_b32` | `7,000 / 7,000` (**CAP**) | 8,060 | 145.6 tok/s | — | **No (truncated)** | — | 3.70 GB |
| `scene-052.jpg` | `m5-16k-int4_b32` | **`10,188 / 15,000`** | **11,248** | **134.8 tok/s** | `188 → 106` t/s | **Yes** | `0.4046` / `16.0 dB` | 5.74 GB |
| `scene-052.jpg` | `m5-32k-int4_b32` | **`10,188 / 30,000`** | **11,248** | **137.1 tok/s** | `190 → 109` t/s | **Yes** (exact match) | `0.4046` / `16.0 dB` | 8.02 GB |
| `scene-052.jpg` | `m5-32k-int8_ch` | **`9,817 / 30,000`** | **10,877** | **134.1 tok/s** | `186 → 106` t/s | **Yes** | `0.4066` / `16.0 dB` | 8.25 GB |
| `anime-083.jpg` | `m4-8k-int4_b32` | `7,000 / 7,000` (**CAP**) | 8,060 | 147.8 tok/s | — | **No (truncated)** | — | 3.70 GB |
| `anime-083.jpg` | `m5-16k-int4_b32` | `15,000 / 15,000` (**CAP**) | 16,060 | 115.6 tok/s | — | **No (truncated)** | — | 5.14 GB |
| `anime-083.jpg` | **`m5-32k-int4_b32`** | **`18,863 / 30,000`** | **19,923** | **104.4 tok/s** | **`190.1 → 107.0 → 74.1` t/s** | **Yes** (`0` rep) | `0.4316` / `12.6 dB` | **8.03 GB** (`+0.4 MB` drift!) |
| `anime-083.jpg` | **`m5-32k-int8_ch`** | **`18,410 / 30,000`** | **19,470** | **103.7 tok/s** | **`185.2 → 105.7 → 73.3` t/s** | **Yes** (`0` rep) | `0.4270` / `12.4 dB` | **8.26 GB** |

### 3. Head-to-Head vs MLX & Chrome WebGPU ONNX (Same M4 Pro, Same 5 Fixtures)

| Engine & Precision | Disk Size | Cold Init | Warm Wall TTFT | Warm Decode (`play_icon` / `logo`) | Warm `logo` Wall | Unified `phys_footprint` | Strict XML | Mean 5-Fix SSIM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **LiteRT-LM M4 `int4_b32`** (Native Metal GPU) | **2.884 GB** | 1.07 s | 3.47 s | **209.6 / 192.6 tok/s** | 14.38 s | **3.70 GB** | **5 / 5** | **0.8268** |
| **LiteRT-LM M4 `int8_ch`** (Native Metal GPU) | 3.801 GB | 3.28 s | 3.47 s | 202.8 / 189.4 tok/s | 13.37 s | **3.71 GB** | **5 / 5** | 0.8200 |
| **MLX Q8** (`unlimited-svg-mlx` + `GreedyHead`) | 3.557 GB | 0.35 s | **1.72 s** | **289.5 / 268.6 tok/s** | **8.43 s** | 4.62–4.85 GB | **5 / 5** | **0.8271** |
| **MLX BF16** (`baidu/Unlimited-SVG` native) | 6.673 GB | 0.48 s | **1.65 s** | 194.6 / 187.6 tok/s | 11.7 s | 7.25–7.45 GB | **5 / 5** | 0.8203 |
| **Chrome WebGPU ONNX** (`linoyts` `q4f16`) | **2.503 GB** | 2.32 s | 3.45–3.54 s | 83.8 / 75.7 tok/s | 27.14 s | 8.24 GB (7 procs) | 4 / 5 | 0.8238 |
| **Chrome WebGPU LiteRT-LM** (`@litert-lm/core@0.22.0-nightly`, all-inline `int4_b32` probe) | 2.884 GB | 7.74 s | 4.24 s | **183.1 / 169.9 tok/s** | **15.31 s** | 11.60 GB (7 procs) | **2 / 2** | **0.9943** (`play`) / `0.5839` (`logo`) |
| Community LiteRT CPU (`mlboydaisuke` 10t) | 3.459 GB | 0.78 s | 10.03 s | 28.1 / 26.7 tok/s | 79.32 s | 10.86 GB (RSS) | — | — |

---

## Cross-Platform Verification Status

| Platform | Verification Status | Notes |
| :--- | :--- | :--- |
| **macOS Apple Silicon (Metal GPU & CPU)** | **Verified end-to-end** (`litert-lm==0.21.0`) | 0 GPU→CPU fallback, `198–210 tok/s` GPU / `78–84 tok/s` CPU (10t). |
| **iOS 27.3 Simulator (`CLiteRTLM v0.21.0`)** | **Verified end-to-end** (paravirtualized Metal GPU & CPU) | Immutable `m4-8k-int4_b32` ran live (`68.2 tok/s` Metal GPU, `SSIM = 0.9943`, `19.4 tok/s` CPU 6t). Physical iPhone/iPad silicon not yet tested; see `docs/mobile-feasibility.md`. |
| **Chrome Browser WebGPU (`@litert-lm/core@0.22.0-nightly`)** | **Verified with all-inline repack** (`weights_in_model_graph=True`) | `183.1 / 169.9 tok/s` live multimodal in Chrome WebGPU (`2.2×` faster than ONNX). Published mixed-externalized desktop artifacts hit upstream `UploadWeightsOnWeb`; see `docs/browser-webgpu-feasibility.md`. |
| **Android (`litertlm-android:0.21.0`)** | **Not yet verified on physical hardware** | SDK binary symbols & Android 16 ARM64 emulator audited (`libOpenCL.so` absent in emulator; 128 MiB Adreno buffer tuning needed for GPU). See `docs/mobile-feasibility.md`. |

---

## Reproducing From Baidu's Checkpoint

Every artifact is 100% reproducible in a clean virtual environment (`uv sync --locked --no-dev`, `106 s` from scratch, verified 8/8 section SHA-256 byte-identity against the published `m4-8k-int4_b32` artifact):

```sh
uv run python scripts/build_unlimited_svg.py \
  --checkpoint-dir artifacts/baidu-unlimited-svg \
  --moe-quant int4_b32 \
  --max-seq-len 8192 \
  --out artifacts/unlimited-svg-m4-8k-int4_b32.litertlm
```

---

## Licensing & Attribution

- **Model Weights & Upstream Architecture:** MIT License — [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) (Copyright (c) 2026 Baidu) and [`deepseek-ai/DeepSeek-OCR`](https://huggingface.co/deepseek-ai/DeepSeek-OCR) (Copyright (c) DeepSeek).
- **Benchmark Dataset:** MIT License — [`ernie-research/Unlimited-SVG-Bench`](https://huggingface.co/datasets/ernie-research/Unlimited-SVG-Bench) (Copyright (c) 2026 Baidu, arXiv:2612.24780).
- **Conversion & Verification Toolchain:** Apache License 2.0.
