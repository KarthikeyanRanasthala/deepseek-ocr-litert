# DeepSeek-OCR & Unlimited-SVG for LiteRT / LiteRT-LM

Standalone, direct-from-checkpoint, architecture-level **LiteRT / LiteRT-LM** conversion tooling, validated `.litertlm` model artifacts, and minimal official-SDK integration examples for the **DeepSeek-OCR VLM family**:
- **`baidu/Unlimited-SVG`** (`DeepEncoder` `2048×2048` + sparse MoE decoder, **4K / 8K / 16K / 32K** contexts — released `v0.1.0`; metadata-only Jinja patch `v0.1.1` prepared)
- **`deepseek-ai/DeepSeek-OCR-2`** (`DeepEncoderV2` `1024×1024` SAM ViT-B + Qwen2-0.5B causal flow + sparse MoE decoder, **4K / 8K** single-view single-page global OCR — Milestone 8A, verified on macOS M4 Pro GPU/CPU, Chrome WebGPU, physical iPhone 15 Metal GPU, and physical OnePlus Pad Lite CPU + Mali-G57 OpenCL GPU)

> **Core Project Direction:** We build optimized `.litertlm` artifacts and reproducible conversion tooling targeting **Google's unmodified official LiteRT-LM runtimes** (`litert-lm==0.21.0`, `litertlm-android:0.21.0`, `CLiteRTLM.xcframework v0.21.0`, `@litert-lm/core@0.22.0-nightly.20261220`) — **not** another custom inference runtime or SDK wrapper.  
> **Prebuilt `.litertlm` Models:**
> - **`Unlimited-SVG` (`v0.1.1` / immutable `v0.1.0`, 10 artifacts):** [`karthikeyan-ranasthala/Unlimited-SVG-LiteRT-LM`](https://huggingface.co/karthikeyan-ranasthala/Unlimited-SVG-LiteRT-LM) · **Live WebGPU Demo:** [`karthikeyan-ranasthala/Unlimited-SVG-LiteRT-WebGPU`](https://huggingface.co/spaces/karthikeyan-ranasthala/Unlimited-SVG-LiteRT-WebGPU)
> - **`DeepSeek-OCR-2` (`v0.2.1` / immutable `v0.2.0`, 4 artifacts):** [`karthikeyan-ranasthala/DeepSeek-OCR-2-LiteRT-LM`](https://huggingface.co/karthikeyan-ranasthala/DeepSeek-OCR-2-LiteRT-LM) · **Live WebGPU Demo:** [`karthikeyan-ranasthala/DeepSeek-OCR-2-LiteRT-WebGPU`](https://huggingface.co/spaces/karthikeyan-ranasthala/DeepSeek-OCR-2-LiteRT-WebGPU)
> - **Google AI Edge Gallery (`1.0.25` Android):** **CPU only** (`Support image = ON`, `Max tokens = 4096` set at import time, `Temp = 0.00`). Gallery GPU aborts on inline `FLOAT32` RoPE tables ([`LiteRT#13459`](https://github.com/google-ai-edge/LiteRT/issues/13459#issuecomment-7991069641)); use standalone `litertlm-android:0.21.0` for Android GPU. macOS Gallery `0.3.0` is unsupported.

---

## Recommended Profiles at a Glance

- **Desktop Default (General-Purpose, 16K):** `unlimited-svg-m5-16k-int4_b32.litertlm` (`2.888 GB` disk, `5.14–5.79 GiB` post-generation sampled `phys_footprint`).
- **Desktop Max Fidelity / Complex Scenes (>16K):** `unlimited-svg-m5-32k-int8_ch.litertlm` (`3.813 GB` disk, `8.01–8.26 GiB` `phys_footprint`).
- **Desktop Compact (<7K Diagrams/Icons, 8K):** `unlimited-svg-m4-8k-int4_b32.litertlm` (`2.884 GB` disk, `3.70–4.31 GiB` `phys_footprint`).
- **Browser WebGPU Default:** `unlimited-svg-m7-browser-8k-int4_b32.litertlm` (`2.736 GB` disk, all-inline, `<= 96.0 MiB` static active tensor estimate) or `m7-browser-4k-int4_b32` (`2.734 GB` disk, lower Chrome RAM).
- **Mobile Default (6–8 GB Physical iOS / Android):** `unlimited-svg-m7-mobile-4k-int4_b32.litertlm` (`2.734 GB` disk, 4K context, `<= 96.0 MiB` static active tensor estimate).

---

## Verified Physical Hardware Compatibility Matrix

*Primary graphs are **100% GPU-delegated** (`prefill_1060` 711/711, `decode` 684/684, `vision_encoder` 6,555/6,555 → `LITERT_CL` on Android Mali; 0 runtime CPU-fallback warnings on macOS Dawn WebGPU-over-Metal and Chrome WebGPU; iPhone 15 Metal GPU verified via backend selection and shader-cache serialization without per-subgraph log counts). Inside `litert-lm`, the lightweight 4-node `vision_adapter` and `embedder` execute on CPU XNNPACK by design. All physical iPhone 15, iQOO Z10R, and OnePlus Pad Lite results below are **single-fixture (`play_icon.png`) physical smoke tests** (not yet tested on complex multi-thousand-token SVGs on phones). Untested hardware, simulators, emulators, and MediaTek NPU (audited & rejected due to silent CPU fallback) are excluded.*

| Physical Device & Profile | Hardware / OS / Runtime | Verified Backends | Decode Speed (`play_icon`) | Prefill (`1,060` tok) | Memory (Binary `GiB` / `MiB`) | Notes & Honesty Disclosures |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| **MacBook Pro M4 Pro** — `m4-8k-{int4_b32,int8_ch}` (`2.884 / 3.801 GB`) | Apple M4 Pro · 48 GB · macOS 27.3 · `litert-lm==0.21.0` (Dawn WebGPU-over-Metal) | **GPU** · CPU | **209.6 / 202.8 tok/s** GPU *(historical M3 CPU 10t: `83.8 tok/s`)* | **3,993–3,997 tok/s** | `3.71–3.72 GiB` warm (`4.00–4.31 GiB` cold/50-img) `phys_footprint`* | Compact `<7K` profile. On macOS, **MLX Q8 is faster** (`289.5 tok/s`, `1.72 s` warm TTFT) at higher memory (`4.62–4.85 GiB`). |
| **MacBook Pro M4 Pro** — `m5-16k-{int4_b32,int8_ch}` (`2.888 / 3.805 GB`) | Apple M4 Pro · 48 GB · macOS 27.3 · `litert-lm==0.21.0` (Dawn WebGPU-over-Metal) | **GPU** | **203.6 / 199.9 tok/s** (`150–151 tok/s` @ 7K tok) | **3,679–3,738 tok/s** | `5.14–5.15 GiB` warm (`5.50–5.79 GiB` cold/50-img) `phys_footprint`* | **Default desktop profile** (`m5-16k-int4_b32`). |
| **MacBook Pro M4 Pro** — `m5-32k-{int4_b32,int8_ch}` (`2.896 / 3.813 GB`) | Apple M4 Pro · 48 GB · macOS 27.3 · `litert-lm==0.21.0` (Dawn WebGPU-over-Metal) | **GPU** | **205.8 / 198.1 tok/s** (`103.7–104.4 tok/s` @ 18.4–18.9K tok) | **3,062–3,183 tok/s** | `8.01–8.02 GiB` warm (`8.25–8.53 GiB` cold/50-img) `phys_footprint`* | **Max-fidelity desktop profile** (`m5-32k-int8_ch`). |
| **MacBook Pro M4 Pro** — `m7-mobile-4k-int4_b32` (`2.734 GB`) | Apple M4 Pro · 48 GB · macOS 27.3 · `litert-lm==0.21.0` (Dawn WebGPU-over-Metal) | **GPU** · **CPU (10t)** | **223.3 tok/s** (`202.4–224.1` 5-fix) GPU · **73.4 tok/s** CPU | **4,136 tok/s** (`3,980–4,191` 5-fix) GPU · `1,299 tok/s` CPU | `3.24–3.27 GiB` GPU · `4.20 GiB` CPU `phys_footprint`* | Fastest native LiteRT-LM decode (`INT4-b32` `lm_head`). |
| **MacBook Pro M4 Pro (Chrome WebGPU)** — `m7-browser-{8k,4k}-int4_b32` (`2.736 / 2.734 GB`) & `4k-int4_b128` (`2.507 GB`) | Chrome ANGLE Metal WebGPU (`shader-f16`) · `@litert-lm/core@0.22.0-nightly.20261220` | **WebGPU** | **179.9–193.1 approx. tok/s (chunks/s)** (`2.1×–2.3×` ONNX WebGPU) | — | **`9.99–10.67 GiB`** (`int4_b32`) / `9.05 GiB` (`int4_b128`) across 7 Chrome procs | Higher browser RAM than ONNX WebGPU (`8.24 GiB`, 7 procs); streaming demo passes Playwright smoke (`189.5 approx. tok/s`). |
| **iPhone 15** (`iPhone15,4`) — `m7-mobile-4k-int4_b32` (`2.734 GB`) | Apple A16 Bionic · 5.55 GiB RAM (`4,086 MiB` app headroom†) · iOS 27.3 · `CLiteRTLM v0.21.0` | **Native Metal GPU** (`residency=false`) | **32.58 tok/s** (cool retest) · **11.63 → 4.06 tok/s** (back-to-back i1→i2) | **332.0 tok/s** (cool) · 323.6 / 271.4 tok/s | `2,321–2,328 MiB` post-conv `phys_footprint` (`1,768–1,775 MiB` headroom) | **Single-fixture smoke (`play_icon`, 3/3 warm-cache pass, `SSIM 0.9935`).** Cool retest: `0.36 s` init, `24.49 s` wall, clean exit `0`; prior back-to-back warm runs slowed `54.65 → 103.80 s` (`11.63 → 4.06 tok/s`). Initial cold launch under default residency hit jetsam (`SIGKILL 9`); cold launch with `residency=false` not yet re-tested. |
| **iQOO Z10R** (`I2410`) — `m7-mobile-4k-int4_b32` (`2.734 GB`) | MediaTek Dimensity 7400 (`MT6878`) · ARM Mali-G615 MC2 · 7.27 GiB RAM · Android 16 · `litertlm-android:0.21.0` | **Mali-G615 OpenCL GPU** · **CPU (4t)** | GPU: **11.60 / 12.58 / 12.26 tok/s** (i1/i2/warm) · CPU: **13.28 / 13.69 tok/s** | GPU: **236.9 / 243.6 / 242.8 tok/s** (`4.6×` CPU **prefill-only**) · CPU: `51.5 / 53.2 tok/s` | GPU: `4.47 GiB` (`dumpsys gpu`), `2.24 GiB` host `VmHWM` (unified — non-additive) · CPU: `3.46 GiB` `VmHWM` | **Single-fixture smoke (`play_icon`, GPU 3/3, CPU 2/2).** CPU 4t decode beats Mali-G615 GPU; Mali GPU greedy SSIM varies (`0.9052 / 0.9845 / 0.9575`) vs byte-identical CPU (`0.9921`); die peak `70.9°C` (`SOC` `58.2°C`). |
| **OnePlus Pad Lite** (`OPD2481`) — `m7-mobile-4k-int4_b32` (`2.734 GB`) | MediaTek Helio G100 (`MT6789`) · ARM Mali-G57 MC2 · 7.50 GiB RAM · Android 16 · `litertlm-android:0.21.0` | **Mali-G57 OpenCL GPU** · **CPU (6t)** | GPU: **8.33 / 8.28 / 8.89 tok/s** (i1/i2/warm) · CPU: **8.29 / 8.34 tok/s** | GPU: **75.4 / 76.4 / 75.6 tok/s** (`1.8×` CPU **prefill-only**) · CPU: `42.5 / 42.3 tok/s` | GPU: `4.39 GiB` (`dumpsys gpu`), `2.33–2.37 GiB` host `VmHWM` (unified — non-additive) · CPU: `4.46 GiB` `VmHWM` | **Single-fixture smoke (`play_icon`, GPU 3/3, CPU 2/2).** Warm GPU init `9.00 s` (`59.47 s` cold); Mali GPU greedy SSIM varies (`0.9109 / 0.9912 / 0.9915`) vs byte-identical CPU (`0.9921`); remediated APK verified `device xml_valid=true` on-device. |

*\*macOS `phys_footprint` is sampled post-generation (`task_vm_info`), not continuous transient peak.*  
*†iPhone 15 requires the `com.apple.developer.kernel.increased-memory-limit` entitlement plus `enable_metal_residency_set=false` and `autoreleasepool` per conversation.*

---

## 50-Image Stratified Subset Evaluation (`ernie-research/Unlimited-SVG-Bench`)

Evaluated on a **50-image stratified subset (10% of the 500-image [`ernie-research/Unlimited-SVG-Bench`](https://huggingface.co/datasets/ernie-research/Unlimited-SVG-Bench), spanning all 15 categories; PSNR `/25` component + letterbox-aligned Chrome SSIM; not directly comparable to the full 500-image VQA+LPIPS+PSNR leaderboard)** on Apple M4 Pro GPU (`litert-lm==0.21.0`). Reproduce the exact 50-image selection via the committed manifest [`benchmarks/unlimited_svg_bench_50_manifest.json`](benchmarks/unlimited_svg_bench_50_manifest.json) and [`scripts/fetch_bench_50.py`](scripts/fetch_bench_50.py).

Results for `Up to 16K` and `Up to 32K` are **adaptive `8K → 16K → 32K` retry-policy runs on capped outputs** (not standalone 32K runs of all 50 images). Invalid/truncated outputs are scored `0` in every All-50 denominator (`0` repetition loops, `0` runtime GPU→CPU fallback warnings). All visual metrics use the fixed letterbox-aligned scorer (`artifacts/aligned_rescore_summary.json`):

| Quant Family & Policy Tier | Context Mix (`8K/16K/32K`) | Valid XML (All 50) | Capped | Mean Decode | Mean Wall (Final / All Attempts*) | **Aligned SSIM (All 50)** | Aligned SSIM (Valid) | **Aligned PSNR `/25` (All 50)** | Sampled `phys_footprint` |
| :--- | :---: | :---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `int4_b32` — 8K only | `50 / 0 / 0` | 20 / 50 (`40.0%`) | 29 | 167.7 t/s | `37.6 s` / `37.6 s` | 0.3259 | 0.8148 | 7.22 | 4.31 GiB |
| `int4_b32` — Adaptive `8K→16K` | `21 / 29 / 0` | **43 / 50 (`86.0%`)** | 5 | 152.3 t/s | `66.7 s` / `95.0 s` | **0.5655** | 0.6575 | **12.78** | 5.79 GiB |
| **`int4_b32` — Adaptive `8K→16K→32K`** | `21 / 24 / 5` | **47 / 50 (`94.0%`)** | 1 | **150.9 t/s** | `74.6 s` / **`116.1 s`** | **0.5920** | 0.6297 | **13.67** | 8.53 GiB |
| `int8_ch` — 8K only | `50 / 0 / 0` | 21 / 50 (`42.0%`) | 29 | 162.1 t/s | `38.3 s` / `38.3 s` | 0.3397 | 0.8088 | 7.61 | 4.04 GiB |
| `int8_ch` — Adaptive `8K→16K` | `21 / 29 / 0` | **44 / 50 (`88.0%`)** | 6 | 150.0 t/s | `63.4 s` / `92.5 s` | **0.5881** | 0.6683 | **13.72** | 5.50 GiB |
| **`int8_ch` — Adaptive `8K→16K→32K`** | `21 / 23 / 6` | **49 / 50 (`98.0%`)** | **0** | **148.4 t/s** | `70.9 s` / **`116.2 s`** | **0.6285** | **0.6413** | **14.72**† | **8.25 GiB** |

*\*`All Attempts` includes wall time spent on capped 8K and 16K attempts before escalation (`116.09 s/image` for `int4_b32`, `116.15 s/image` for `int8_ch`).*  
*†For context only, Baidu reports `14.92/25` for the PSNR component of BF16 `Unlimited-SVG` on the full 500-image benchmark; our `14.72/25` is on a 10% (50-image) stratified subset without VQA/LPIPS.*

---

## Quickstart

### 1. Environment Setup (macOS ARM64, Python 3.12 via `mise` + `uv`)
```sh
mise install
uv sync --locked
```

### 2. Download Prebuilt `.litertlm` Artifacts (or Export Directly from `baidu/Unlimited-SVG`)

**Option A — Download prebuilt validated `.litertlm` files from Hugging Face:**
```sh
hf download karthikeyan-ranasthala/Unlimited-SVG-LiteRT-LM \
  unlimited-svg-m5-16k-int4_b32.litertlm \
  --local-dir artifacts/
```

**Option B — Export directly from [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG)** (`model-00001-of-000001.safetensors` + `tokenizer.json` + `config.json`) into `artifacts/baidu-unlimited-svg/`:

```sh
uv run python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    'baidu/Unlimited-SVG',
    revision='63a509cb38ff64917dbc76662bf2fdf4856e47b2',
    allow_patterns=['model-00001-of-000001.safetensors', 'tokenizer.json', 'config.json'],
    local_dir='artifacts/baidu-unlimited-svg',
)
"
```

Then build any desktop, browser, or mobile preset directly from Baidu's safetensors (zero third-party `.litertlm` dependencies, zero TensorFlow):

```sh
# Desktop default (16K, int4_b32) and max-fidelity (32K, int8_ch)
uv run python scripts/build_unlimited_svg.py \
  --preset desktop --moe-quant int4_b32 --max-seq-len 16384 \
  --out artifacts/unlimited-svg-m5-16k-int4_b32.litertlm

uv run python scripts/build_unlimited_svg.py \
  --preset desktop --moe-quant int8_ch --max-seq-len 32768 \
  --out artifacts/unlimited-svg-m5-32k-int8_ch.litertlm

# Browser WebGPU preset (all-inline weights, <= 96.0 MiB static active tensor estimate, 8K or 4K)
uv run python scripts/build_unlimited_svg.py \
  --preset browser \
  --out artifacts/unlimited-svg-m7-browser-8k-int4_b32.litertlm

# Mobile preset for physical iOS & Android (4K ctx, INT4-b32 MoE+vocab, <= 96.0 MiB static active tensor estimate)
uv run python scripts/build_unlimited_svg.py \
  --preset mobile \
  --out artifacts/unlimited-svg-m7-mobile-4k-int4_b32.litertlm
```

*(Pass `--no-vision-cache` for a full cold rebuild of the `841.25 / 841.73 MB` DeepEncoder. At `2c59879`, clean-venv rebuild verification on `m4-8k-int4_b32` matched all 8/8 payload sections byte-for-byte in `106.1 s`; at `v0.2.0` after `f9d5b5a`'s `RMSNorm` rewrite, 7/8 payload sections remain byte-for-byte identical and `tf_lite_prefill_decode` has identical ops and constant buffers differing only in 276 internal debug tensor names with byte-identical GPU SVG output. Cold `DeepSeek-OCR-2` rebuilds with `--source-date-epoch 1797897600` match the published artifacts whole-file SHA-256 byte-for-byte across all 8/8 sections.)*

### 3. Minimal Official-Runtime Examples (Zero Custom SDK Wrappers)
- **macOS Python (`litert-lm==0.21.0`):** [examples/generate_svg.py](examples/generate_svg.py)
  ```sh
  uv run python examples/generate_svg.py \
    --model artifacts/unlimited-svg-m5-16k-int4_b32.litertlm \
    --image tests/fixtures/play_icon.png \
    --max-num-tokens 16384 --max-output-tokens 15000 \
    --out /tmp/play_icon.svg
  ```
  *(When `--max-num-tokens` and `--max-output-tokens` are omitted, `examples/generate_svg.py` auto-detects native `max_context_tokens` from `.litertlm` metadata and defaults `max_output_tokens` to `max_num_tokens - 1200`.)*
- **Browser WebGPU Demos (`@litert-lm/core@0.22.0-nightly.20261220`):**
  - `Unlimited-SVG`: [examples/browser/](examples/browser/) ([live HF Static Space](https://huggingface.co/spaces/karthikeyan-ranasthala/Unlimited-SVG-LiteRT-WebGPU)) — 7 clickable examples, drag/drop/paste upload, cached model presets with download progress, streaming sanitized SVG preview & compare slider, interactive layers panel with layer-by-layer build playback, live metrics, copy & SVG download.
  - `DeepSeek-OCR-2`: [examples/browser-ocr2/](examples/browser-ocr2/) ([live HF Static Space](https://huggingface.co/spaces/karthikeyan-ranasthala/DeepSeek-OCR-2-LiteRT-WebGPU)) — 5 bundled document examples, 5 official prompt modes + custom prompt, 1024×1024 letterbox preprocessing, XSS-safe Markdown/table renderer, interactive `<|det|>` layout overlay, and raw export.
- **iOS Physical Device App (`CLiteRTLM.xcframework v0.21.0`):** [examples/ios/](examples/ios/) — single-fixture smoke verified on physical iPhone 15 Metal GPU.
- **Android Physical Device App (`litertlm-android:0.21.0`):** [examples/android/](examples/android/) — single-fixture smoke verified on physical iQOO Z10R & OnePlus Pad Lite (CPU + Mali OpenCL GPU).

### 4. Run Automated Parity, Buffer Ceiling, Reliability & Validation Tests
```sh
uv run pytest -ra
```
*(115 tests collected: clean-clone unit, parity, preset/buffer-audit, upstream-patch, SVG validation, letterbox visual-eval, Jinja/patcher, and DeepEncoderV2 adaptive-RMSNorm / normalizer / prompt tests run immediately with zero downloaded weights; artifact-gated release checks in `test_presets_and_buffers.py`, `test_vision_encoder.py`, `test_deepencoder_v2.py`, `test_jinja_prompt_template.py`, `test_repair_rope_gpu.py`, `test_moe_spike.py`, and `test_release_reliability.py` automatically skip when local `.litertlm` / checkpoint files are absent and execute once built.)*

---

## Architecture & Critical Invariants

Verified directly against Baidu's PyTorch reference (`modeling_unlimitedsvg.py`, `modeling_deepseekv2.py`, `deepencoder.py`):

1. **Standard Llama MHA (`use_mla=False`):** 10 Q heads, 10 KV heads, `head_dim=128`, no biases, half-split (NeoX) inline FP32 RoPE (`rope_theta=10000.0`).
2. **Exact DeepSeek-V2 MoE Routing:** 64 routed experts (`moe_intermediate_size=896`), `top_k=6`, 2 fused shared experts (`1792`), `scoring_func="softmax"`, `topk_method="greedy"`, **`norm_topk_prob=False`**, `routed_scaling_factor=1.0`, FP32 router & weighted reduction, `SiLU` SwiGLU, `torch.ops.tfl.topk_v2` (`int32`), and `renormalized_top_weights=True` on `CUSTOM "moe"` so ML Drift does **not** renormalize unnormalized probabilities.
3. **Independent Per-Section Precision:** `tf_lite_prefill_decode` strictly keeps `prefer_activation_type: fp32` (forcing FP16 decoder activations causes infinite repetition loops), while `tf_lite_vision_encoder` safely runs `prefer_activation_type: fp16` thanks to exact K-tiled global `P @ V` (`pv_tiles=64`).
4. **Full `2048 × 2048` DeepEncoder (`<= 96.0 MiB` static active tensor estimate on mobile/browser presets):** SAM ViT-B (8 window-14 + 4 global 128×128, `chunk_h=2` for mobile/browser) → neck + 4× conv downsampler → CLIP-L-14-224 (`quick_gelu`, fused `odml.scaled_dot_product_attention`) → linear projector (`2048→1280`) → GPU-native vision adapter (`0` `BROADCAST_TO`) → `1,057` vision embeddings. The maximum estimated static active tensor size (`<= 96.0 MiB`, assuming fused `odml.sdpa_transposed` and FP16 vision activations) is enforced in `tests/test_presets_and_buffers.py`.

---

## Repository Layout & Documentation

- `src/deepseek_ocr_litert/` — Reusable architecture modules: `config.py`, `moe_implementations.py`, `sparse_decoder.py`, `vision_encoder.py`, `vision_encoder_v2.py`, `vision_export.py`, `litert_runner.py`, `parity.py`, `svg_validation.py`, `visual_eval.py`.
- `scripts/` — End-to-end preset builders (`build_unlimited_svg.py`, `build_deepseek_ocr2.py`), decoder builder (`build_sparse_decoder.py`), M1 RoPE repair (`repair_rope_gpu.py`), 50-image dataset fetcher (`fetch_bench_50.py`), physical device runners (`run_ios_device_bench.sh`, `run_android_device_bench.sh`), browser smoke tests (`smoke_test_browser_demo.mjs`, `smoke_test_ocr2_browser_demo.mjs`), aligned rescorer (`rescore_all_saved_svgs.py`), OCR-2 benchmark suite (`benchmark_deepseek_ocr2.py`), and 50-image adaptive benchmark suite (`benchmark_50img_longctx.py`).
- `benchmarks/` — Committed machine-independent 50-image SHA-256 manifest ([unlimited_svg_bench_50_manifest.json](benchmarks/unlimited_svg_bench_50_manifest.json)).
- `examples/` — Minimal official-SDK integrations: [generate_svg.py](examples/generate_svg.py), [run_ocr2.py](examples/run_ocr2.py), [browser/](examples/browser/), [browser-ocr2/](examples/browser-ocr2/), [ios/](examples/ios/), [android/](examples/android/).
- `tests/` — Automated numerical parity, `<= 96 MiB` preset buffer audit, vision export, sparse decoder, SVG quality, aligned visual evaluation, RoPE repair, and multi-turn reliability suites (`uv run pytest -ra`).
- **Engineering Documentation:**
  - [PROGRESS.md](PROGRESS.md) — Milestone tracker & verified checkpoints
  - [docs/architecture.md](docs/architecture.md) — Operator lowering, stub-grafting, vision K-tiling, and cross-platform packaging architecture
  - [docs/benchmarks.md](docs/benchmarks.md) — Complete M1–M7 benchmarks (aligned 50-image `8K→16K→32K`, MLX, ONNX, physical M4 Pro / iPhone 15 / iQOO Z10R / OnePlus Pad Lite / Chrome WebGPU)
  - [docs/mobile-feasibility.md](docs/mobile-feasibility.md) — Physical iPhone 15, iQOO Z10R & OnePlus Pad Lite single-fixture smoke validation + `<= 96 MiB` static buffer audit
  - [docs/browser-webgpu-feasibility.md](docs/browser-webgpu-feasibility.md) — Chrome WebGPU live 180–193 approx. tok/s results, memory experiments, and upstream roadmap
  - [docs/feasibility.md](docs/feasibility.md) — Phase 0 architecture & toolchain feasibility research
  - [docs/decisions.md](docs/decisions.md) — Architecture Decision Records (`ADR-001` – `ADR-014`)
  - [docs/blockers.md](docs/blockers.md) — Tracked upstream LiteRT / LiteRT-LM blockers & mitigations
  - [docs/releases/v0.1.0.md](docs/releases/v0.1.0.md), [docs/releases/v0.1.1.md](docs/releases/v0.1.1.md), [docs/releases/v0.2.0.md](docs/releases/v0.2.0.md) & [docs/releases/v0.2.1.md](docs/releases/v0.2.1.md) — Release notes (`v0.1.0`/`v0.1.1` `Unlimited-SVG`, `v0.2.0`/`v0.2.1` `DeepSeek-OCR-2`)
  - [docs/upstream/](docs/upstream/) — Publication-ready HF model cards (`Unlimited-SVG` & `DeepSeek-OCR-2`), immutable SHA-256 checksums (`checksums.txt`, `SHA256SUMS.release.txt`, `SHA256SUMS.deepseek-ocr-2.txt`), and 4 filed upstream bug reports (`google-ai-edge/LiteRT` [`#13457`](https://github.com/google-ai-edge/LiteRT/issues/13457), [`#13458`](https://github.com/google-ai-edge/LiteRT/issues/13458), [`#13459`](https://github.com/google-ai-edge/LiteRT/issues/13459); `google-ai-edge/gallery` [`#1701`](https://github.com/google-ai-edge/gallery/issues/1701))
  - [examples/run_ocr2.py](examples/run_ocr2.py), [examples/browser-ocr2/](examples/browser-ocr2/), & [scripts/build_deepseek_ocr2.py](scripts/build_deepseek_ocr2.py) — Standalone `DeepSeek-OCR-2` converter, official-SDK streaming OCR CLI, and Chrome WebGPU Static Space (`0.55 s` warm TTFT, `219.0–246.5 tok/s` native GPU on M4 Pro [`99.02%` 5-doc char sim on `8k-int4_b32`]; `208.9 chunks/s` in Chrome WebGPU; verified on physical iPhone 15 Metal GPU & OnePlus Pad Lite CPU/Mali-G57 OpenCL)

---

## Licensing & Attribution

- **Repository Code (`src/`, `scripts/`, `tests/`, `examples/`):** [Apache License 2.0](LICENSE).
- **Upstream Model Weights & Benchmarks:** Apache License 2.0 (`deepseek-ai/DeepSeek-OCR-2`, `Copyright (c) 2023 DeepSeek`) and MIT License (`baidu/Unlimited-SVG`, `ernie-research/Unlimited-SVG-Bench`, `deepseek-ai/DeepSeek-OCR`, `baidu/Unlimited-OCR`). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for complete attribution.
