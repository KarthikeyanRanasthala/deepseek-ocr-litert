---
license: mit
library_name: litert-lm
pipeline_tag: image-text-to-text
tags:
  - litert
  - litert-lm
  - litertlm
  - deepseek-ocr
  - unlimited-svg
  - svg
  - vectorization
  - vision-language
  - multimodal
  - moe
  - sparse-moe
  - on-device
  - edge
base_model: baidu/Unlimited-SVG
base_model_relation: quantized
---

# Unlimited-SVG for LiteRT-LM (Sparse Top-6 MoE + FP16 2048×2048 DeepEncoder, 4K / 8K / 16K / 32K)

> **Release:** [`v0.1.1`](https://github.com/KarthikeyanRanasthala/deepseek-ocr-litert/releases/tag/v0.1.1) *(metadata-only Jinja patch for Google AI Edge Gallery CPU compatibility; bytes `>= 32,768` are bit-identical to immutable [`v0.1.0`](https://github.com/KarthikeyanRanasthala/deepseek-ocr-litert/releases/tag/v0.1.0))* · **Source Repo:** [`KarthikeyanRanasthala/deepseek-ocr-litert`](https://github.com/KarthikeyanRanasthala/deepseek-ocr-litert) · **Live Browser WebGPU Demo:** [`karthikeyan-ranasthala/Unlimited-SVG-LiteRT-WebGPU`](https://huggingface.co/spaces/karthikeyan-ranasthala/Unlimited-SVG-LiteRT-WebGPU)  
> **Base Model:** [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) (`rev 63a509cb`, MIT License, Copyright (c) 2026 Baidu)  
> **Verified Official Runtimes (Physical Hardware Only):** Unmodified `litert-lm==0.21.0` (MacBook Pro M4 Pro Dawn WebGPU-over-Metal GPU & CPU), `CLiteRTLM.xcframework v0.21.0` (physical iPhone 15 native Metal GPU, single-fixture smoke), `litertlm-android:0.21.0` (physical iQOO Z10R CPU & Mali-G615 OpenCL GPU; physical OnePlus Pad Lite CPU & Mali-G57 OpenCL GPU — single-fixture smoke), and `@litert-lm/core@0.22.0-nightly.20261220` (Chrome WebGPU on M4 Pro). Primary compute graphs are **100% GPU-delegated** (`prefill_1060` 711/711, `decode` 684/684, `vision_encoder` 6,555/6,555 → `LITERT_CL` on Android Mali; 0 runtime CPU-fallback warnings on macOS/WebGPU; iPhone 15 verified via backend selection & cache serialization); the lightweight 4-node `vision_adapter` and `embedder` run on CPU XNNPACK inside `litert-lm` by design.

## Model Summary

This release provides standalone, direct-from-checkpoint `.litertlm` conversions of [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) (3.34B total / 574M active parameters, DeepSeek-OCR VLM architecture) built directly from Baidu's published BF16 safetensors checkpoint — with **no dependency on third-party intermediate `.litertlm` artifacts**.

Key capabilities:
- **Native Sparse Top-6 MoE (`CUSTOM "moe"`):** Dispatches only the 6 active routed experts out of 64 per token (+ 2 fused shared experts, FP32 router & weighted reduction, exact unnormalized top-6 softmax `norm_topk_prob=False`, `SiLU` SwiGLU).
- **Fused GPU SDPA & In-Place KV Cache (`odml.sdpa_transposed` + `odml.cache_update`):** Sustains **`198–224 tok/s`** short-fixture GPU decode on Apple M4 Pro from 4K through 32K context (`3,062–4,191 tok/s` prefill depending on context length; sustained long-generation speed tapers to `104–151 tok/s` at 7K–19K tokens).
- **Compact Standalone `841.25 MB` FP16 `2048 × 2048` DeepEncoder + Broadcast-Free Vision Adapter:** Preserves the original `2048 × 2048` resolution and all `1,057` vision embeddings while cutting vision weights **2.00×** (`1,678.59 MB → 841.25 MB`), cutting warm vision latency **`1.58×`** (`5.07 s → 3.20 s`), and establishing a maximum estimated static active tensor size of **`96.0 MiB`** on mobile/browser presets (assuming fused `odml.sdpa_transposed` and FP16 vision activations; enforced `<= 96 MiB` in [`tests/test_presets_and_buffers.py`](https://github.com/KarthikeyanRanasthala/deepseek-ocr-litert/blob/main/tests/test_presets_and_buffers.py)). *(The lightweight 4-node vision adapter runs on CPU XNNPACK inside `litert-lm` by design.)*
- **50-Image Stratified Subset Evaluation (`8K → 16K → 32K` Adaptive Escalation):** Achieves **`47/50 (94.0%)`** valid XML (`13.67/25` aligned PSNR) on `int4_b32` and **`49/50 (98.0%, 0 capped)`** (`14.72/25` aligned PSNR) on `int8_ch` across a 50-image (10%) stratified subset spanning all 15 categories of `ernie-research/Unlimited-SVG-Bench` under adaptive `8K → 16K → 32K` escalation on capped outputs (`0` repetition loops, `0` runtime GPU→CPU fallback warnings).
- **Preserved Decoder Numerical Precision:** Enforces `prefer_activation_type: fp32` on the decoder while applying `prefer_activation_type: fp16` solely to the vision encoder.

---

## Recommended Artifacts & Selection Guide

| Release File | Recommended Role | Context | Max Est. Active Tensor* | Disk Size | SHA-256 |
| :--- | :--- | :---: | :---: | ---: | :--- |
| **`unlimited-svg-m5-16k-int4_b32.litertlm`** | **Desktop Default (General-Purpose, 16K)** | 16,384 | 192.0 MiB | **2.888 GB** | `cb9e63efc41523aae7f792199dd6c8f29ef5c82709af2fc3433ffcc8d34ae4be` |
| **`unlimited-svg-m5-32k-int8_ch.litertlm`** | **Desktop Max Fidelity / Complex >16K Scenes (32K)** | 32,768 | 192.0 MiB | 3.813 GB | `1d3ddb586588bd9e7609f3be4f9e53dc1980d20c29ffff6e2632870be0bce678` |
| **`unlimited-svg-m4-8k-int4_b32.litertlm`** | **Desktop Compact (<7K Diagrams/Icons, 8K)** | 8,192 | 192.0 MiB | 2.884 GB | `9d9d611364cd4a577785db0a45f4bd560c3f6e87ec08789a935b17a021eb1ea3` |
| **`unlimited-svg-m5-32k-int4_b32.litertlm`** | Desktop Compact Ultra-Long (32K, `int4_b32`) | 32,768 | 192.0 MiB | 2.896 GB | `de1dd79845a0d35043cbacf23b89e8eb4fd39124e2b642f09b1d8b24783e53b8` |
| **`unlimited-svg-m5-16k-int8_ch.litertlm`** | Desktop High-Precision (16K, `int8_ch`) | 16,384 | 192.0 MiB | 3.805 GB | `71e0da169d8495a8478a6393ef27e1edde5d84164efe29e4f530326fb8a356d0` |
| **`unlimited-svg-m4-8k-int8_ch.litertlm`** | Desktop High-Precision (8K, `int8_ch`) | 8,192 | 192.0 MiB | 3.801 GB | `e65648e313912e3bccc3759ef7b3f4367a42ff5fa6af45b98f7f639e82d06cff` |
| **`unlimited-svg-m7-mobile-4k-int4_b32.litertlm`** | **Mobile Default (4K — Physical iPhone 15, iQOO Z10R, OnePlus Pad Lite)** | 4,096 | **96.0 MiB** | **2.734 GB** | `b3a5a9ad913121b9fe840feef7e5b402fbe542897fa03117426c09de67da070f` |
| **`unlimited-svg-m7-browser-8k-int4_b32.litertlm`** | **Browser WebGPU Default (8K, all-inline, 180–190 approx. tok/s)** | 8,192 | **96.0 MiB** | **2.736 GB** | `b04c32c491aee5b859e57b47d3994e23c86a9eca7c8115fb0fc55b4daa277a18` |
| **`unlimited-svg-m7-browser-4k-int4_b32.litertlm`** | Browser WebGPU Low-RAM (4K, 193 approx. tok/s, 9.99 GiB Chrome) | 4,096 | **96.0 MiB** | **2.734 GB** | `01e6a23377b405417d50b9b60ff6f755c9c97f14c13220006b219d1244220e22` |
| **`unlimited-svg-m7-browser-4k-int4_b128.litertlm`** | Browser WebGPU Minimal-RAM (4K, 181 approx. tok/s, 9.05 GiB Chrome) | 4,096 | **96.0 MiB** | **2.507 GB** | `51d8f5fcba3df16b6f2ce1e270d1cab1fe20496b2af0ecc8cf566b9f4a1bfcba` |

*\*Maximum estimated static active tensor size assuming fused `odml.sdpa_transposed` and FP16 vision activations (enforced `<= 96.0 MiB` on mobile/browser presets in [`tests/test_presets_and_buffers.py`](https://github.com/KarthikeyanRanasthala/deepseek-ocr-litert/blob/main/tests/test_presets_and_buffers.py)).*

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

Path("./litert_cache").mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory() as td:
    prep = preprocess_unlimited_svg("input.png", str(Path(td) / "prepared.png"))
    with lm.Engine(
        "unlimited-svg-m5-16k-int4_b32.litertlm",
        backend=lm.Backend.GPU(),
        vision_backend=lm.Backend.GPU(),
        max_num_images=1,
        max_num_tokens=16384,           # Match profile: 4096, 8192, 16384, or 32768
        cache_dir="./litert_cache",     # Persistent shader cache cuts warm init to ~0.11-0.15s
    ) as engine:
        msg = lm.Message.user(
            lm.Contents.of(lm.Content.ImageFile(prep), "<image_soft_token> SVG:")
        )
        with engine.create_conversation(max_output_tokens=15000) as chat:
            svg = "".join(str(chunk) for chunk in chat.send_message_stream(msg))
print(svg)
```

> **CRITICAL — Do NOT override `activation_data_type` to `FLOAT16` on the decoder!**  
> Globally overriding decoder activations to FP16 causes catastrophic repetition loops (`"1 1 1..."`, 0% valid SVGs). Each `.litertlm` already encodes safe per-section defaults (`prefer_activation_type: fp16` on `tf_lite_vision_encoder`, `prefer_activation_type: fp32` on `tf_lite_prefill_decode`).

### Download a Profile & Run Standalone CLI
```sh
# Desktop default (16K, INT4-b32, 2.888 GB) + checksums + standalone CLI + sample image
hf download karthikeyan-ranasthala/Unlimited-SVG-LiteRT-LM \
  unlimited-svg-m5-16k-int4_b32.litertlm SHA256SUMS.release.txt \
  generate_svg.py samples/play_icon.png \
  --local-dir .

# Verify integrity (macOS)
shasum -a 256 -c --ignore-missing SHA256SUMS.release.txt
# Verify integrity (Linux)
sha256sum -c --ignore-missing SHA256SUMS.release.txt

# Run standalone streaming SVG generation (zero extra repo dependencies)
uv run --no-project --python 3.12 --with litert-lm==0.21.0 --with pillow \
  python generate_svg.py \
  --model unlimited-svg-m5-16k-int4_b32.litertlm \
  --image samples/play_icon.png \
  --out output.svg
```
*(When omitted, `--max-num-tokens` is auto-detected from `.litertlm` metadata and `--max-output-tokens` defaults to `max_num_tokens - 1200`. Full source, browser WebGPU demo, iOS Swift app, and Android Kotlin app live in [`KarthikeyanRanasthala/deepseek-ocr-litert`](https://github.com/KarthikeyanRanasthala/deepseek-ocr-litert).)*

### Official `litert-lm` CLI Note (Multimodal Prompt)
If you invoke the `litert-lm` CLI directly, include the `<image_soft_token>` placeholder in the prompt so the image attachment binds properly (for non-square or alpha-transparent images, prefer `generate_svg.py`, which applies the exact EXIF transpose, white alpha compositing, and `2048 × 2048` RGB(127,127,127) bicubic padding):

```sh
litert-lm run --from-huggingface-repo karthikeyan-ranasthala/Unlimited-SVG-LiteRT-LM \
  unlimited-svg-m5-16k-int4_b32.litertlm \
  --backend gpu --vision-backend gpu \
  --attachment samples/play_icon.png \
  --prompt "<image_soft_token> SVG:"
```

### Google AI Edge Gallery (`1.0.25` Android — CPU Only)

Import `unlimited-svg-m7-mobile-4k-int4_b32.litertlm` (`v0.1.1`) into **Google AI Edge Gallery `1.0.25`** (Android Play Store) with these exact settings **at import time** *(Max tokens is read-only after import)*:

- **Backend:** **CPU only** *(Gallery defaults newly imported models to CPU; selecting **GPU** in Gallery `1.0.25` triggers an upstream ML Drift IR abort at `convert_embedding_lookup.cc:233` tracked in [`google-ai-edge/LiteRT#13459`](https://github.com/google-ai-edge/LiteRT/issues/13459#issuecomment-7991069641) — use standalone `litertlm-android:0.21.0` for Android GPU acceleration)*.
- **Support image:** `ON`
- **Default max tokens:** **`4096`** *(mandatory: drag the slider to `4096` during import; Gallery's default `1024` fails with `1060 >= 1024` because the `2048×2048` image + `SVG:` prompt takes `1,060` input tokens, and `Max tokens` is read-only after import)*
- **Default temperature:** `0.00`
- **Prompt (Ask Image):** Attach an image (pre-padded `2048×2048` for best accuracy) and send `SVG:` *(no need to type `<image_soft_token>`; the `v0.1.1` Jinja template inserts `<image_soft_token> ` automatically)*. Because Gallery's chat bubble renders responses as Markdown/HTML, raw `<svg>...</svg>` XML appears visually blank once finished — tap the **Copy** icon below the response to retrieve the valid SVG XML (verified live on OnePlus Pad Lite CPU at `Temp = 0.00`: `521`-byte valid `<svg>` in `6.3 min`, `0` crashes).
- **macOS Google AI Edge Gallery `0.3.0` (`2026-09-18`):** Unsupported/unverified for these custom MoE `.litertlm` bundles; use `litert-lm` (`0.20.1`/`0.21.0`) or Chrome WebGPU on macOS.

---

## Benchmarks (Apple MacBook Pro M4 Pro, 48 GB, macOS 27.3)

### 1. 50-Image Stratified Subset Evaluation (`8K → 16K → 32K` Adaptive Escalation)
Evaluated on a **50-image stratified subset (10% of the 500-image [`ernie-research/Unlimited-SVG-Bench`](https://huggingface.co/datasets/ernie-research/Unlimited-SVG-Bench), `rev 7e733a76`, spanning all 15 categories; PSNR `/25` component + letterbox-aligned Chrome SSIM; not directly comparable to the full 500-image VQA+LPIPS+PSNR leaderboard)** using greedy decoding on `litert-lm==0.21.0` Dawn WebGPU-over-Metal GPU ([`benchmarks/unlimited_svg_bench_50_manifest.json`](https://github.com/KarthikeyanRanasthala/deepseek-ocr-litert/blob/main/benchmarks/unlimited_svg_bench_50_manifest.json), [`scripts/fetch_bench_50.py`](https://github.com/KarthikeyanRanasthala/deepseek-ocr-litert/blob/main/scripts/fetch_bench_50.py)). `Up to 16K` and `Up to 32K` rows reflect an **adaptive `8K → 16K → 32K` retry policy on capped outputs** (not standalone 32K runs of all 50 images). Invalid outputs are scored `0` in all-50 denominators (`0` repetition loops, `0` runtime GPU→CPU fallback warnings):

| Quant Family & Policy Tier | Context Mix (`8K/16K/32K`) | Valid XML (All 50) | Capped | Mean Out Tok | Mean Decode | Mean Wall (Final / All Attempts*) | **Aligned SSIM (All 50)** | Aligned SSIM (Valid) | **Aligned PSNR `/25` (All 50)** | Sampled `phys_footprint` |
| :--- | :---: | :---: | :---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `int4_b32` (8K only) | `50 / 0 / 0` | 20 / 50 (`40.0%`) | 29 | 5,430 | 167.7 t/s | `37.6 s` / `37.6 s` | 0.3259 | 0.8148 | 7.22 | 4.31 GiB |
| `int4_b32` (Adaptive `8K→16K`) | `21 / 29 / 0` | **43 / 50 (`86.0%`)** | 5 | 8,303 | 152.3 t/s | `66.7 s` / `95.0 s` | **0.5655** | 0.6575 | **12.78** | 5.79 GiB |
| **`int4_b32` (Adaptive `8K→16K→32K`)** | `21 / 24 / 5` | **47 / 50 (`94.0%`)** | 1 | 8,763 | **150.9 t/s** | `74.6 s` / `116.1 s` | **0.5920** | 0.6297 | **13.67** | 8.53 GiB |
| `int8_ch` (8K only) | `50 / 0 / 0` | 21 / 50 (`42.0%`) | 29 | 5,382 | 162.1 t/s | `38.3 s` / `38.3 s` | 0.3397 | 0.8088 | 7.61 | 4.04 GiB |
| `int8_ch` (Adaptive `8K→16K`) | `21 / 29 / 0` | **44 / 50 (`88.0%`)** | 6 | 7,868 | 150.0 t/s | `63.4 s` / `92.5 s` | **0.5881** | 0.6683 | **13.72** | 5.50 GiB |
| **`int8_ch` (Adaptive `8K→16K→32K`)** | `21 / 23 / 6` | **49 / 50 (`98.0%`)** | **0** | 8,400 | **148.4 t/s** | `70.9 s` / `116.2 s` | **0.6285** | **0.6413** | **14.72**† | **8.25 GiB** |

*\*`All Attempts` includes wall time on earlier capped 8K/16K attempts (`116.09 s/image` for `int4_b32`, `116.15 s/image` for `int8_ch`).*  
*†For context only, Baidu reports `14.92/25` for the PSNR component of BF16 `Unlimited-SVG` on the full 500-image benchmark; our `14.72/25` is on a 10% (50-image) stratified subset.*

### 2. Selected Long-Generation Demonstrations (>10K & >18K Output Tokens)
Selected complex images from `ernie-research/Unlimited-SVG-Bench` executed in isolated subprocesses with fresh caches on unmodified `litert-lm==0.21.0` (Apple M4 Pro GPU, `0` runtime GPU→CPU fallback warnings):

| Benchmark Image | Profile | Output / Cap Tokens | Total Tokens | Avg Decode Speed | Windowed Speed (`2K → ...`) | Strict XML Valid | Aligned SSIM / PSNR | Sampled `phys_footprint` |
| :--- | :--- | :---: | ---: | ---: | :---: | :---: | :---: | ---: |
| `scene-052.jpg` | `m4-8k-int4_b32` | `7,000 / 7,000` (**CAP**) | 8,060 | 152.89 tok/s | `192.2 → 135.7` (`2K→6K`) | **No (truncated)** | — | 4.29 GiB |
| `scene-052.jpg` | `m5-16k-int4_b32` | **`10,188 / 15,000`** | **11,248** | **134.76 tok/s** | `190.1 → 105.5` (`2K→10K`) | **Yes** | `0.4046` / `16.00 dB` | 5.74 GiB |
| `scene-052.jpg` | `m5-32k-int4_b32` | **`10,188 / 30,000`** | **11,248** | **137.10 tok/s** | `197.1 → 106.0` (`2K→10K`) | **Yes** (exact match) | `0.4046` / `16.00 dB` | 8.02 GiB |
| `scene-052.jpg` | `m5-32k-int8_ch` | **`9,817 / 30,000`** | **10,877** | **134.10 tok/s** | `185.8 → 115.2` (`2K→8K`) | **Yes** | `0.4066` / **`16.35 dB`** | 8.25 GiB |
| `anime-083.jpg` | `m4-8k-int4_b32` | `7,000 / 7,000` (**CAP**) | 8,060 | 154.95 tok/s | `194.0 → 138.7` (`2K→6K`) | **No (truncated)** | — | 4.29 GiB |
| `anime-083.jpg` | `m5-16k-int4_b32` | `15,000 / 15,000` (**CAP**) | 16,060 | 116.89 tok/s | `193.8 → 107.4 → 87.4` (`2K→10K→14K`) | **No (truncated)** | — | 5.73 GiB |
| `anime-083.jpg` | **`m5-32k-int4_b32`** | **`18,863 / 30,000`** | **19,923** | **104.36 tok/s** | **`190.1 → 107.0 → 74.1`** (`2K→10K→18K`) | **Yes** (`0` rep) | **`0.4137` / `15.30 dB`** *(legacy `0.2845 / 7.71`)* | **8.03 GiB** (`+0.4 MiB` drift) |
| `anime-083.jpg` | **`m5-32k-int8_ch`** | **`18,410 / 30,000`** | **19,470** | **103.70 tok/s** | **`185.2 → 104.6 → 73.3`** (`2K→10K→18K`) | **Yes** (`0` rep) | **`0.3837` / `14.00 dB`** *(legacy `0.2751 / 7.61`)* | **8.26 GiB** |

### 3. Head-to-Head vs MLX & Chrome WebGPU ONNX (Same M4 Pro, Same 5 Fixtures, Aligned Visual Scoring)

| Engine & Precision | Disk Size | Cold Init | Warm Wall TTFT | Warm Decode (`play_icon` / `logo`) | Warm `logo` Wall | Sampled `phys_footprint` | Strict XML | Aligned 5-Fix Mean SSIM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **LiteRT-LM M4 `int4_b32`** (Native Dawn/Metal GPU) | **2.884 GB** | 1.07 s | 3.47 s | **209.6 / 192.6 tok/s** | 14.38 s | **3.71 GiB** | **5 / 5** | **0.9485** (`26.33 dB`) |
| **LiteRT-LM M4 `int8_ch`** (Native Dawn/Metal GPU) | 3.801 GB | 3.28 s | 3.47 s | **202.8 / 189.4 tok/s** | 13.37 s | **3.72 GiB** | **5 / 5** | 0.9354 (`24.05 dB`) |
| **MLX Q8** (`unlimited-svg-mlx` + `GreedyHead`) | 3.557 GB | **0.35 s** | **1.72 s** | **289.5 / 268.6 tok/s** | **8.43 s** | 4.62–4.85 GiB | **5 / 5** | **0.9493** (`26.86 dB`) |
| **MLX BF16** (`baidu/Unlimited-SVG` native) | 6.673 GB | 0.48 s | **1.65 s** | 194.6 / 187.6 tok/s | 11.7 s | 7.25–7.45 GiB | **5 / 5** | 0.9430 (`24.09 dB`) |
| **Chrome WebGPU ONNX** (`linoyts` `q4f16`) | **2.503 GB** | 2.32 s | 3.45–3.54 s | 83.8 / 75.7 tok/s | 27.14 s | 8.24 GiB (7 procs) | 4 / 5* | **0.7675** all-5 (`0.9593` valid 4/5)* |
| **Chrome WebGPU LiteRT-LM** (`m7-browser-8k/4k-int4_b32`, `@litert-lm/core@0.22.0-nightly`) | 2.734–2.736 GB | 8.53 s | 4.25–4.42 s | **179.9–193.1 approx. tok/s** (`play_icon`) | 15.31 s (M6 `b32`) | 9.99–10.67 GiB (7 procs) | **Yes** | **0.9919** (`play_icon`) |
| Community LiteRT CPU (`mlboydaisuke` 10t) | 3.459 GB | 0.78 s | 10.03 s | 28.1 / 26.7 tok/s | 79.32 s | 10.86 GiB (RSS) | — | — |

*\*ONNX `q4f16` emitted an invalid XML mismatched tag on `flowchart_diagram.png` (line 41, col 8; aligned strict text recall `0.0%`). Both valid-only 4/5 (`0.9593`) and invalid-scored-zero all-5 (`0.7675`) are reported transparently.*

---

## Verified Physical Hardware Compatibility Matrix

*Lists strictly physically tested devices, runtimes, and backends. All mobile rows (iPhone 15, iQOO Z10R, OnePlus Pad Lite) are **single-fixture (`play_icon.png`) physical smoke tests** (not yet tested on complex multi-thousand-token SVGs on phones). Emulators, simulators, and MediaTek NPU (silent CPU fallback) are excluded.*

| Physical Device | Official Runtime | Recommended Profile | Verified Backends | Measured Performance (`play_icon`) & Disclosures |
| :--- | :--- | :--- | :--- | :--- |
| **MacBook Pro M4 Pro** (48 GB, macOS 27.3) | `litert-lm==0.21.0` (Dawn WebGPU-over-Metal) | `m5-16k-int4_b32` (default) / `m5-32k-int8_ch` (max fidelity) / `m4-8k-int4_b32` (compact) | **GPU** (all profiles) · **CPU** (`m7-mobile-4k`; historical M3 8K check) | `m4-8k`: `202.8–209.6 t/s`, prefill `3,993–3,997 t/s`, `3.71 GiB`; `m5-16k`: `199.9–203.6 t/s`, prefill `3,679–3,738 t/s`, `5.14–5.79 GiB`; `m5-32k`: `198.1–205.8 t/s`, prefill `3,062–3,183 t/s`, `8.01–8.53 GiB`; `m7-4k`: `202.4–224.1 t/s` GPU (`73.4 t/s` CPU, `3.24–3.27 GiB`) |
| **Chrome WebGPU on M4 Pro** (macOS 27.3) | `@litert-lm/core@0.22.0-nightly.20261220` | `m7-browser-8k-int4_b32` / `4k` | **WebGPU** | `179.9–193.1 approx. tok/s (chunks/s)`, `9.99–10.67 GiB` (`int4_b32`) / `9.05 GiB` (`int4_b128`) across 7 Chrome procs, `SSIM = 0.9919` |
| **iPhone 15** (A16 Bionic, 5.55 GiB RAM, `4,086 MiB` headroom, iOS 27.3) | `CLiteRTLM.xcframework v0.21.0` | `m7-mobile-4k-int4_b32` (`<=96.0 MiB` static est.) | **Native Metal GPU** (`residency=false`, warm cache) | **Single-fixture smoke (3/3 warm-cache pass):** Cool retest: `0.36 s` init, `24.49 s` wall, **`332.0 tok/s`** prefill, **`32.58 tok/s`** decode (clean exit `0`). Back-to-back warm runs: `323.6 / 271.4 tok/s` prefill · `11.63 → 4.06 tok/s` decode (−65% iter 2, wall `54.65 → 103.80 s`, vision `~33.1 → ~47.4 s`) · `2,321–2,328 MiB` post-conv `phys_footprint` (`1,768–1,775 MiB` headroom) · byte-identical `SSIM = 0.9935`. Initial cold launch under default residency hit jetsam (`SIGKILL 9`); cold launch with `residency=false` not yet re-tested. |
| **iQOO Z10R** (Dimensity 7400 / Mali-G615 MC2, 7.27 GiB RAM, Android 16) | `litertlm-android:0.21.0` | `m7-mobile-4k-int4_b32` (`<=96.0 MiB` static est.) | **Mali-G615 OpenCL GPU** · **CPU (4t)** | **Single-fixture smoke:** GPU (`711/711` + `684/684` + `6,555/6,555` → `LITERT_CL`): `86.6 / 84.3 / 79.7 s` vision, `236.9 / 243.6 / 242.8 tok/s` prefill (`4.6×` CPU **prefill-only**), `11.60 / 12.58 / 12.26 tok/s` decode, `4.47 GiB` `dumpsys gpu` & `2.24 GiB` host `VmHWM` (non-additive), SSIM `0.9052 / 0.9845 / 0.9575`, die peak `70.9°C` (`SOC` `58.2°C`). CPU 4t: **`13.28 / 13.69 tok/s`** decode (beats Mali-G615 GPU), byte-identical `SSIM = 0.9921`. |
| **OnePlus Pad Lite** (Helio G100 / Mali-G57 MC2, 7.50 GiB RAM, Android 16) | `litertlm-android:0.21.0` | `m7-mobile-4k-int4_b32` (`<=96.0 MiB` static est.) | **Mali-G57 OpenCL GPU** · **CPU (6t)** | **Single-fixture smoke:** GPU (`711/711` + `684/684` + `6,555/6,555` → `LITERT_CL`): `9.00 s` warm / `59.47 s` cold init, `184.8 / 181.1 / 184.7 s` vision, `75.4 / 76.4 / 75.6 tok/s` prefill (`1.8×` CPU **prefill-only**), `8.33 / 8.28 / 8.89 tok/s` decode, `4.39 GiB` `dumpsys gpu` & `2.33–2.37 GiB` host `VmHWM` (non-additive), SSIM `0.9109 / 0.9912 / 0.9915`, `device xml_valid=true` verified on remediated APK. CPU 6t: `8.29 / 8.34 tok/s`, byte-identical `SSIM = 0.9921`. |

---

## Reproducing From Baidu's Checkpoint

Every preset is reproducible directly from `baidu/Unlimited-SVG` in a clean virtual environment (`mise install && uv sync --locked --no-dev`, zero TensorFlow, zero third-party `.litertlm` dependencies; pass `--source-date-epoch <unix_ts>` for whole-file determinism). Clone the conversion repository and download Baidu's safetensors checkpoint into `artifacts/baidu-unlimited-svg/` (see the [GitHub quickstart](https://github.com/KarthikeyanRanasthala/deepseek-ocr-litert#2-download-prebuilt-litertlm-artifacts-or-export-directly-from-baiduunlimited-svg) for the exact `snapshot_download` command):

```sh
git clone https://github.com/KarthikeyanRanasthala/deepseek-ocr-litert.git
cd deepseek-ocr-litert
mise install && uv sync --locked --no-dev
# After downloading baidu/Unlimited-SVG (rev 63a509cb) into artifacts/baidu-unlimited-svg/:

# Desktop (8K / 16K / 32K), Browser (all-inline, <=96.0 MiB), or Mobile (4K, <=96.0 MiB)
uv run python scripts/build_unlimited_svg.py --preset desktop --moe-quant int4_b32 --max-seq-len 16384 --out artifacts/unlimited-svg-m5-16k-int4_b32.litertlm
uv run python scripts/build_unlimited_svg.py --preset browser --out artifacts/unlimited-svg-m7-browser-8k-int4_b32.litertlm
uv run python scripts/build_unlimited_svg.py --preset mobile  --out artifacts/unlimited-svg-m7-mobile-4k-int4_b32.litertlm
```

---

## Licensing & Attribution

- **Model Weights & Upstream Architecture:** MIT License — [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) (`Copyright (c) 2026 Baidu`) and [`deepseek-ai/DeepSeek-OCR`](https://huggingface.co/deepseek-ai/DeepSeek-OCR) (`Copyright (c) 2023 DeepSeek`). See [`LICENSE`](LICENSE) (MIT) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- **Evaluation Benchmark Dataset:** [`ernie-research/Unlimited-SVG-Bench`](https://huggingface.co/datasets/ernie-research/Unlimited-SVG-Bench) (arXiv:2612.24780; evaluated as a 50-image test subset — not used for training). The dataset repo's [`assets/LICENSE`](https://huggingface.co/datasets/ernie-research/Unlimited-SVG-Bench/blob/main/assets/LICENSE) contains the MIT License (`Copyright (c) 2026 Baidu`), though the dataset card itself omits a top-level license field.
- **Standalone CLI (`generate_svg.py`) & Conversion Toolchain:** Apache License 2.0 — [`KarthikeyanRanasthala/deepseek-ocr-litert`](https://github.com/KarthikeyanRanasthala/deepseek-ocr-litert) (see [`LICENSE-APACHE-2.0`](LICENSE-APACHE-2.0) in this repo and [`LICENSE`](https://github.com/KarthikeyanRanasthala/deepseek-ocr-litert/blob/main/LICENSE) on GitHub).

### Citation

```bibtex
@misc{baidu2026unlimitedsvg,
  title={Unlimited-SVG: Native High-Resolution Scalable Vector Graphics Generation},
  author={Baidu ERNIE Research},
  year={2026},
  eprint={2612.24780},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.24780}
}
```

### MIT License Notice (Required for Derived Model Weights)

```text
MIT License

Copyright (c) 2026 Baidu
Copyright (c) 2023 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
