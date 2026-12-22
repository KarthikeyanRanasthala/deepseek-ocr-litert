# Release Note & Model Card Draft: `unlimited-svg-dense-gpu.litertlm` (Milestone 1 Baseline)

> **Status:** Local draft — NOT published or uploaded (awaiting approval).  
> **Artifact Role:** Immutable Milestone 1 dense-GPU benchmark baseline derived via zero-weight-modification FlatBuffer repair of `mlboydaisuke/Unlimited-SVG-LiteRT`.

---

## Overview

`unlimited-svg-dense-gpu.litertlm` is a surgically repaired repackaging of [`mlboydaisuke/Unlimited-SVG-LiteRT`](https://huggingface.co/mlboydaisuke/Unlimited-SVG-LiteRT) (revision `b35a1dfe2c80276674efbdb42f46b4dd440f535d`, derived from [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) and [`deepseek-ai/DeepSeek-OCR`](https://huggingface.co/deepseek-ai/DeepSeek-OCR)) that fixes GPU delegate initialization failure on unmodified upstream `litert-lm==0.21.0`.

### What Changed (and What Did Not Change)
- **Changed:** Only the two externalized references to `model.Decoder/model.RopeTable_rope` (`FLOAT32[8192, 256]`, `8,388,608` bytes, `ext_id=2147483648` and `2147483755`) in `tf_lite_prefill_decode` were moved back inline into a single deduplicated `BufferT` inside `tf_lite_prefill_decode` (`44.67 MB → 53.05 MB`).
- **Unchanged (SHA-256 verified):**
  - **Every single weight byte** across all 3 `TFLiteWeights` sections (`tf_lite_prefill_decode`, `tf_lite_embedder`, `tf_lite_vision_encoder`), `tf_lite_embedder`, `tf_lite_vision_encoder`, `tf_lite_vision_adapter`, `HF_Tokenizer_Zlib`, and `LlmMetadataProto` is **100% byte-identical** to `mlboydaisuke/Unlimited-SVG-LiteRT`.
  - The inlined `8,388,608`-byte RoPE table is SHA-256 identical (`045ec548354b...`) to offset `0` of `TFLiteWeights:tf_lite_prefill_decode`.
- **Architecture unchanged:** This artifact still evaluates **all 64 MoE experts densely** (INT4 block-128) and remains capped at **8,192 total tokens** (`7,132` max SVG tokens). Sparse top-6 `CUSTOM "moe"` acceleration and 16K/32K long-context profiles are addressed in Milestones 2–6.

---

## Checksums & Artifact Metadata

- **Source artifact (`mlboydaisuke/Unlimited-SVG-LiteRT`, rev `b35a1dfe`):**
  - File: `unlimited-svg.litertlm`
  - Size: `3,458,793,472` bytes (`3.459 GB`)
  - SHA-256: `47acb0dbf79cf276b881834627530bc4b7ede34e1e937535b673f7d03554331c`
- **Repaired dense GPU artifact:**
  - File: `unlimited-svg-dense-gpu.litertlm`
  - Size: `3,467,182,080` bytes (`3.467 GB`)
  - SHA-256: `ee9da3781278957abb0660fcc0f37702cd114f6acda445cf6dd2bca5915a918e`
- **Minimum runtime:** Tested on unmodified upstream `litert-lm==0.21.0` (`litert-lm-api==0.21.0`), `min_runtime_version: "0.19.0"`.

---

## Reproduction Instructions

1. Download the public source artifact (`mlboydaisuke/Unlimited-SVG-LiteRT`, revision `b35a1dfe2c80276674efbdb42f46b4dd440f535d`).
2. Run the deterministic, idempotent repair script:
   ```sh
   uv run python scripts/repair_rope_gpu.py \
     --src artifacts/mlboydaisuke-unlimited-svg-litert/unlimited-svg.litertlm \
     --dst artifacts/unlimited-svg-dense-gpu.litertlm
   ```
3. Run verification tests:
   ```sh
   uv run pytest tests/test_repair_rope_gpu.py tests/test_svg_validation.py
   ```
4. Execute GPU inference on unmodified upstream `litert-lm==0.21.0` (preserving `2048×2048` EXIF + alpha-on-white + gray `(127, 127, 127)` bicubic padding and **keeping default FP32 activations**):
   - Use `lm.Backend.GPU()` for both `backend` and `vision_backend`, `max_num_images=1`, `max_num_tokens=8192`, and a persistent `cache_dir` for warm startup.

---

## Benchmark Methodology & Measured Results

- **Hardware:** Apple MacBook Pro M4 Pro (14-core CPU: 10P + 4E, 20-core Metal 4 GPU, 48 GB unified memory)
- **OS & Runtime:** macOS 27.3 (`arm64`), Python 3.12.16, unmodified `litert-lm==0.21.0` (`litert-lm-api==0.21.0`, Dawn WebGPU-over-Metal GPU delegate)
- **Methodology:** Fresh isolated subprocess per run, `enable_benchmark=True`, greedy decoding (per embedded `LlmMetadataProto`), `max_num_tokens=8192`, `max_output_tokens=7000`. Cold runs start with an empty `cache_dir`; warm runs reuse the compiled cache from the prior run. Note: `Peak Host RSS` measures CPU/host resident memory (`ru_maxrss`) and does **not** equal total Apple Silicon unified memory (GPU allocations live outside host RSS).

| Artifact & Mode | Fixture | Init (s) | Prefill 1,060 tok (tok/s) | Wall TTFT (s) | Out Tokens | Decode (tok/s) | Wall Total (s) | Peak Host RSS (GB) | XML Valid |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Original CPU (10t) | `play_icon.png` | 0.78 | 373.7 | 10.03 | 242 | 28.09 | 19.67 | 10.86 | Yes |
| Original CPU (10t) | `unlimited_svg_logo.png` | 0.77 | 379.9 | 9.97 | 1,825 | 26.70 | 79.32 | 10.87 | Yes |
| **Repaired Dense GPU (cold)** | `play_icon.png` | 1.05 | 725.5 | 6.49 | 242 | **42.40** | 14.60 | 4.04 | **Yes** |
| **Repaired Dense GPU (warm)** | `play_icon.png` | **0.19** | **721.8** | 6.52 | 242 | **42.21** | 13.55 | **2.27** | **Yes** |
| **Repaired Dense GPU (warm)** | `bar_chart.png` | **0.18** | **724.2** | 6.50 | 198 | **42.22** | 12.48 | **2.28** | **Yes** |
| **Repaired Dense GPU (warm)** | `unlimited_svg_logo.png` | **0.18** | **720.9** | 6.51 | 1,761 | **42.18** | **49.56** | **2.27** | **Yes** |

### Parity Distinction (Important)
- **CPU regression check:** On `play_icon.png` (CPU 10 threads), the repaired artifact produced output **byte-identical** to `mlboydaisuke/Unlimited-SVG-LiteRT`. That verifies no unintended CPU regression on this fixture, **not** universal bit-identity across all inputs or hardware.
- **GPU vs CPU outputs:** GPU-generated SVGs differ slightly in token text and 1-pixel coordinates from CPU-generated SVGs due to backend floating-point reduction differences (e.g., `1,761` vs `1,825` tokens on `unlimited_svg_logo.png`), while remaining valid, semantically structured SVGs.

---

## Known Limitations & Warnings

1. **Do NOT override decoder activations to FP16 (`ActivationDataType.FLOAT16`):** Globally forcing FP16 activations caused catastrophic degeneration into infinite token repetition loops (`"1 1 1..."` / `"80 80..."`, hitting the 7,000-token cap with 0/3 valid SVGs). Keep `prefer_activation_type: fp32` (default).
2. **8,192-token context limit (`≤ 7,132` SVG tokens):** Inherited from the source export. Complex images requiring >7,132 tokens truncate without a closing `</svg>`.
3. **Dense all-64-expert evaluation:** Throughput (~42.2 tok/s on M4 Pro GPU) is bounded by reading all 64 experts per token; sparse top-6 `CUSTOM "moe"` is targeted in Milestones 2–3.
4. **FP32 vision encoder (`1.68 GB`):** Vision encoding accounts for ~5.0 s of the 6.5 s TTFT; FP16 vision optimization is targeted in Milestone 4.
5. **Runtime cache:** Writes ~1.67 GB of compiled weight/shader caches into `cache_dir`.
6. **Hardware tested:** Verified only on Apple M4 Pro (macOS 27.3, Dawn WebGPU-over-Metal and XNNPACK CPU). Do not assume Android Adreno GPU, iOS, or browser WebGPU compatibility without testing.

---

## Attribution & License

- **Weights & Model Architecture:** MIT License
  - Original model: [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) — Copyright (c) 2026 Baidu
  - Base architecture: [`deepseek-ai/DeepSeek-OCR`](https://huggingface.co/deepseek-ai/DeepSeek-OCR) — Copyright (c) 2023 DeepSeek
  - Source LiteRT-LM conversion: [`mlboydaisuke/Unlimited-SVG-LiteRT`](https://huggingface.co/mlboydaisuke/Unlimited-SVG-LiteRT) — MIT License
- **Repair Script (`scripts/repair_rope_gpu.py`):** Apache License 2.0 (see repository `LICENSE` and `THIRD_PARTY_NOTICES.md`).
