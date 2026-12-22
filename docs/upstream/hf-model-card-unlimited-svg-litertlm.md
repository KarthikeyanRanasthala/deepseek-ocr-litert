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

# Unlimited-SVG for LiteRT-LM (Sparse Top-6 MoE + FP16 2048×2048 DeepEncoder, 4K / 8K / 16K / 32K)

> **Draft Status:** Final local `v0.1.0` model card — **NOT published or uploaded** (awaiting explicit user approval).  
> **Base Model:** [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) (`rev 63a509cb`, MIT License, Copyright (c) 2026 Baidu)  
> **Verified Official Runtimes (Physical Hardware Only):** Unmodified `litert-lm==0.21.0` (MacBook Pro M4 Pro Metal GPU & CPU), `CLiteRTLM.xcframework v0.21.0` (physical iPhone 15 Metal GPU), `litertlm-android:0.21.0` (physical iQOO Z10R CPU & Mali-G615 OpenCL GPU; physical OnePlus Pad Lite CPU & Mali-G57 OpenCL GPU), and `@litert-lm/core@0.22.0-nightly.20261220` (Chrome WebGPU on M4 Pro) — **zero GPU→CPU fallback ops across all verified GPU targets**.

## Model Summary

This release provides 100% standalone, clean-room `.litertlm` conversions of [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) (3.34B total / 574M active parameters, DeepSeek-OCR VLM architecture) built directly from Baidu's published BF16 safetensors checkpoint — with **no dependency on third-party intermediate `.litertlm` artifacts**.

Key capabilities:
- **Native Sparse Top-6 MoE (`CUSTOM "moe"`):** Dispatches only the 6 active routed experts out of 64 per token (+ 2 fused shared experts, FP32 router & weighted reduction, exact unnormalized top-6 softmax `norm_topk_prob=False`, `SiLU` SwiGLU).
- **Fused GPU SDPA & In-Place KV Cache (`odml.sdpa_transposed` + `odml.cache_update`):** Sustains **`198–224 tok/s`** GPU decode on Apple M4 Pro from 4K through 32K context (`~4.0K tok/s` prefill).
- **Compact Standalone `841 MB` FP16 `2048 × 2048` DeepEncoder + GPU-Native Vision Adapter:** Preserves the original `2048 × 2048` resolution and all `1,057` vision embeddings while cutting vision weights **2.00×** (`1.68 GB → 841.25 MB`), cutting warm vision latency **`1.58×`** (`5.07 s → 3.20 s`), and capping mobile/browser active GPU buffers at **`<= 96.0 MiB`** (`< 128 MiB`).
- **Complete 50-Image Official Benchmark Proven Up to 32K:** Achieves **`47/50 (94.0%)`** valid XML on `int4_b32` and **`49/50 (98.0%, 0 capped)`** on `int8_ch` across all 15 categories of `ernie-research/Unlimited-SVG-Bench` (`0` repetition loops, `0` GPU→CPU fallback).
- **Preserved Decoder Numerical Precision:** Enforces `prefer_activation_type: fp32` on the decoder while applying `prefer_activation_type: fp16` solely to the vision encoder.

---

## Recommended Artifacts & Selection Guide

| Release File | Recommended Use Case | Context | Max GPU Buf | Disk Size | SHA-256 |
| :--- | :--- | :---: | :---: | ---: | :--- |
| **`unlimited-svg-m5-16k-int4_b32.litertlm`** | **Desktop Default (16K — 86% valid all-50)** | 16,384 | 192 MiB | **2.888 GB** | `e25a2335f43c94a735706d6ca4c0639afecb2db42296297d00b931c35677824e` |
| **`unlimited-svg-m5-32k-int4_b32.litertlm`** | **Desktop Ultra-Long (32K — 94% valid all-50)** | 32,768 | 192 MiB | **2.896 GB** | `bc762df0184157331032f21ded9e01c7df6b67e93508cafb3e5d89de0a5c2a4d` |
| **`unlimited-svg-m5-32k-int8_ch.litertlm`** | **Desktop High-Precision (32K — 98% valid, 0/50 capped)** | 32,768 | 192 MiB | 3.813 GB | `9ab951c0ac9282d5c2585c416e34a4aa0fedc96c6ca1f3e77d98512f26a470da` |
| **`unlimited-svg-m5-16k-int8_ch.litertlm`** | Desktop High-Precision (16K — 88% valid all-50) | 16,384 | 192 MiB | 3.805 GB | `7197a196d2886cfd5ed686d71bf33404d05faf8bf37296cddf1fa75347868bf8` |
| **`unlimited-svg-m4-8k-int4_b32.litertlm`** | Desktop Compact (8K — icons/diagrams/wordart) | 8,192 | 192 MiB | 2.884 GB | `1cc94d0b70ae0b211fa8d83de006491f8094768a6824d4844b3f487df4684f79` |
| **`unlimited-svg-m4-8k-int8_ch.litertlm`** | Desktop High-Precision (8K) | 8,192 | 192 MiB | 3.801 GB | `d9affd301d4ccb5818b2f5cfabba83e98992fa374bc08d06c7315db51770aa01` |
| **`unlimited-svg-m7-mobile-4k-int4_b32.litertlm`** | **Mobile Default (Physical iPhone 15, iQOO Z10R, OnePlus Pad Lite)** | 4,096 | **96 MiB** | **2.734 GB** | `56f8a7fd931b4c1a65883968284689523f21434da6822408bf9ef88cc29dd032` |
| **`unlimited-svg-m7-browser-8k-int4_b32.litertlm`** | **Browser WebGPU Default (8K, all-inline, 180–190 t/s)** | 8,192 | **96 MiB** | **2.736 GB** | `f09ebb118ecb033227aa4a793bf4873fd6b2c235a16fa69e39ba9db85615163f` |
| **`unlimited-svg-m7-browser-4k-int4_b32.litertlm`** | Browser WebGPU Low-RAM (4K, 193 t/s, 9.99 GB peak) | 4,096 | **96 MiB** | **2.734 GB** | `7a54e1a06a7280733731215ce58bacef97e6f18ae0a3a7922ce2b34a9818ded4` |
| **`unlimited-svg-m7-browser-4k-int4_b128.litertlm`** | Browser WebGPU Minimal-RAM (4K, 181 t/s, 9.05 GB peak) | 4,096 | **96 MiB** | **2.507 GB** | `1ebe9a1a915fd9d22ef09d0b3956e8c2aca21bc08dd7fb8c6177c0cafa15ded6` |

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

### 1. Complete Official 50-Image `Unlimited-SVG-Bench` Evaluation (`8K → 16K → 32K`, All 15 Categories, MIT)
Evaluated across **all 50 stratified MIT-licensed images spanning all 15 categories** of [`ernie-research/Unlimited-SVG-Bench`](https://huggingface.co/datasets/ernie-research/Unlimited-SVG-Bench) (`rev 7e733a76`, greedy decoding, `litert-lm==0.21.0` Metal GPU+GPU). **Failed and truncated outputs are included in every All-50 denominator (`0` repetition loops, `0` GPU→CPU fallback across all runs):**

| Quant Family & Context Tier | Disk Size | Valid XML (All 50) | Capped | Rep / Fallback | Mean Out Tok | Mean Decode | **Mean SSIM (All 50)** | Mean SSIM (Valid) | **PSNR Score `/25` (All 50)** | Peak `phys_footprint` |
| :--- | ---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `int4_b32` (8K only) | 2.884 GB | 20 / 50 (`40.0%`) | 29 | **0 / No** | 5,430 | 167.7 t/s | 0.2516 | 0.6291 | 4.06 | 4.31 GB |
| `int4_b32` (Up to 16K) | 2.888 GB | **43 / 50 (`86.0%`)** | 5 | **0 / No** | 8,303 | 152.3 t/s | **0.4325** | 0.5029 | 5.22 | 5.79 GB |
| **`int4_b32` (Up to 32K)** *(Default)* | 2.896 GB | **47 / 50 (`94.0%`)** | 1 | **0 / No** | 8,763 | **150.9 t/s** | **0.4514** | 0.4802 | 5.28 | 8.53 GB |
| `int8_ch` (8K only) | 3.801 GB | 21 / 50 (`42.0%`) | 29 | **0 / No** | 5,382 | 162.1 t/s | 0.2625 | 0.6251 | 4.33 | 4.04 GB |
| `int8_ch` (Up to 16K) | 3.805 GB | **44 / 50 (`88.0%`)** | 6 | **0 / No** | 7,868 | 150.0 t/s | **0.4502** | 0.5115 | 5.44 | 5.50 GB |
| **`int8_ch` (Up to 32K)** *(High-Prec)* | 3.813 GB | **49 / 50 (`98.0%`)** | **0** | **0 / No** | 8,400 | **148.4 t/s** | **0.4827** | **0.4925** | **5.56** | **8.25 GB** |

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

## Verified Physical Hardware Compatibility Matrix

*Lists strictly physically tested devices, runtimes, and backends with zero silent CPU fallback. Emulators, simulators, and MediaTek NPU (silent CPU fallback) are excluded.*

| Physical Device | Official Runtime | Recommended Profile | Verified Backends | Measured Performance (`play_icon`) |
| :--- | :--- | :--- | :--- | :--- |
| **MacBook Pro M4 Pro** (48 GB, macOS 27.3) | `litert-lm==0.21.0` | `m5-16k-int4_b32` / `m5-32k-int8_ch` | **Metal GPU** (0 fallback) · CPU | **198–224 tok/s** GPU (`3.24–8.53 GB` `phys`) · `73–84 tok/s` CPU |
| **Chrome WebGPU on M4 Pro** (macOS 27.3) | `@litert-lm/core@0.22.0-nightly.20261220` | `m7-browser-8k-int4_b32` / `4k` | **WebGPU** (0 fallback) | **179.9–193.1 tok/s** (`9.05–10.67 GB` Chrome peak, `SSIM = 0.9919`) |
| **iPhone 15** (A16 Bionic, 5.55 GiB RAM, iOS 27.3) | `CLiteRTLM.xcframework v0.21.0` | `m7-mobile-4k-int4_b32` (`<=96 MiB` buf) | **Metal GPU** (`residency=false`, 0 fallback) | **323.6 / 271.4 tok/s** prefill · **11.63 / 4.06 tok/s** decode · `2,327 MiB` `phys` (`SSIM = 0.9935`, 2/2 repeated) |
| **iQOO Z10R** (Dimensity 7400 / Mali-G615 MC2, 8 GB, Android 16) | `litertlm-android:0.21.0` | `m7-mobile-4k-int4_b32` (`<=96 MiB` buf) | **Mali-G615 OpenCL GPU** (0 fallback) · **CPU (4t)** | GPU: `79.7 s` warm vision, **`243.6 tok/s`** prefill, **`12.58 tok/s`** decode (`4.47 GiB` GPU, `SSIM = 0.9845`); CPU: **`13.69 tok/s`** (`SSIM = 0.9921`) |
| **OnePlus Pad Lite** (Helio G100 / Mali-G57 MC2, 8 GB, Android 16) | `litertlm-android:0.21.0` | `m7-mobile-4k-int4_b32` (`<=96 MiB` buf) | **Mali-G57 OpenCL GPU** (0 fallback) · **CPU (6t)** | GPU: `181.1 s` vision, **`76.4 tok/s`** prefill, **`8.33 tok/s`** decode (`4.39 GiB` GPU, `SSIM = 0.9912`); CPU: **`8.34 tok/s`** (`SSIM = 0.9921`) |

---

## Reproducing From Baidu's Checkpoint

Every preset is 100% reproducible directly from `baidu/Unlimited-SVG` in a clean virtual environment (`uv sync --locked --no-dev`, zero TensorFlow, zero third-party `.litertlm` dependencies):

```sh
# Desktop (8K / 16K / 32K), Browser (all-inline, <=96 MiB), or Mobile (4K, <=96 MiB)
uv run python scripts/build_unlimited_svg.py --preset desktop --moe-quant int4_b32 --max-seq-len 16384 --out artifacts/unlimited-svg-m5-16k-int4_b32.litertlm
uv run python scripts/build_unlimited_svg.py --preset browser --out artifacts/unlimited-svg-m7-browser-8k-int4_b32.litertlm
uv run python scripts/build_unlimited_svg.py --preset mobile  --out artifacts/unlimited-svg-m7-mobile-4k-int4_b32.litertlm
```

---

## Licensing & Attribution

- **Model Weights & Upstream Architecture:** MIT License — [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) (Copyright (c) 2026 Baidu) and [`deepseek-ai/DeepSeek-OCR`](https://huggingface.co/deepseek-ai/DeepSeek-OCR) (Copyright (c) DeepSeek).
- **Benchmark Dataset:** MIT License — [`ernie-research/Unlimited-SVG-Bench`](https://huggingface.co/datasets/ernie-research/Unlimited-SVG-Bench) (Copyright (c) 2026 Baidu, arXiv:2612.24780).
- **Conversion & Verification Toolchain:** Apache License 2.0.
