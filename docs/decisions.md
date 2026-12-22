# Engineering Decisions Log

## ADR-001: Use Standard LiteRT-LM (`Engine` / `.litertlm`) Over LiteRT Omni
- **Date:** 2026-12-21
- **Status:** Accepted
- **Context:** DeepSeek-OCR / Unlimited-SVG / Unlimited-OCR are image+text → text VLMs whose output is text tokens (SVG/Markdown/HTML). Upstream `LiteRT-LM` `v0.21.0` already supports `TF_LITE_VISION_ENCODER`, `TF_LITE_VISION_ADAPTER`, `TF_LITE_EMBEDDER`, `TF_LITE_PREFILL_DECODE`, `HF_Tokenizer_Zlib`, `FastVlm`/`GenericModel`, and `CUSTOM "moe"` across Python, CLI, Swift, Kotlin, and Web. `omni/` is experimental C++-only for streaming non-text pipelines (ASR/TTS/Diffusion).
- **Decision:** Target stock `.litertlm` artifacts via an out-of-tree `litert-torch` `ModelExtension` so unmodified upstream LiteRT-LM runs the models everywhere.

## ADR-002: Pause From-Scratch Port & Pivot Around Verified Community Gaps
- **Date:** 2026-12-21
- **Status:** Proposed (awaiting confirmation)
- **Context:** Live forensic audit of `mlboydaisuke/Unlimited-SVG-LiteRT` (2026-12-17) and `john-rocky/hf-to-litertlm` (Apache-2.0) showed a working CPU-only, 8K-context, dense-64-expert `.litertlm` binary already exists, while GPU sparse `CUSTOM "moe"`, FP16 `2048×2048` vision, 16K–32K context, and open reproducible conversion scripts do NOT exist.
- **Decision:** Do not duplicate CPU-only dense-expert 8K conversion. Focus strictly on high-impact non-overlapping gaps: (1) GPU-accelerated sparse `CUSTOM "moe"` + FP16 `2048×2048` vision, (2) 16K/32K long-context profiles, (3) reproducible Apache-2.0 `litert-torch==0.11.1` `ModelExtension` covering the DeepSeek-OCR family, reusing Apache-2.0 patterns (`rank3_prelint.py`, 2-consumer guard, FP16 vision recipe) from `hf-to-litertlm`.

## ADR-003: Pin Python 3.12 + `litert-torch==0.11.1` + `litert-lm==0.21.0` via `mise` & `uv`
- **Date:** 2026-12-21
- **Status:** Accepted
- **Context:** `litert-torch` `main` drops Python 3.10; `ai-edge-litert`, `litert-converter`, `litert-lm-api`, and `torch` all publish native `macosx_12_0_arm64` / `macosx_14_0_arm64` wheels for Python 3.12. Converter V1 (`litert-converter==0.6.0`) works natively on macOS ARM64 without TensorFlow.
- **Decision:** Pin `python = "3.12.16"` in `mise.toml` and lock `litert-torch==0.11.1` + `litert-lm==0.21.0` in `uv.lock`. Keep MLX baseline tools in a separate optional group/environment to avoid transitive version downgrades.

## ADR-004: Enforce `prefer_activation_type: fp32` for Decoder Activations
- **Date:** 2026-12-21
- **Status:** Accepted
- **Context:** Milestone 1 empirically showed that overriding decoder activations to `FLOAT16` causes catastrophic token repetition loops (`"1 1 1..."`, `"80 80..."`, 0/3 valid SVGs).
- **Decision:** Keep `prefer_activation_type: fp32`, FP32 router weights/softmax, FP32 RMSNorm, and inline FP32 RoPE tables on all decoder exports. Enforce regression checks via `src/deepseek_ocr_litert/svg_validation.py`.

## ADR-005: Use Stock `litert-torch==0.11.1` Stub-Grafting + `odml.sdpa_transposed` + `odml.cache_update`
- **Date:** 2026-12-21
- **Status:** Accepted
- **Context:** Unfused `bmm_4d + dynamic_update_slice` over an 8K FP32 KV cache reads 1.01 GB of KV memory per decode step, capping sparse GPU decode at ~55 tok/s regardless of INT8 vs INT4 MoE weight precision. Switching attention to stock `litert-torch==0.11.1` `odml.cache_update` + `odml.sdpa_transposed` with `param_tensor` skips unused KV slots and fuses Flash-Attention on GPU.
- **Decision:** Default Milestone 3+ sparse GPU decoders to `--gpu-sdpa` (`odml.cache_update` + `odml.sdpa_transposed`, `prefill` omitting `logits` for layer-11 MLP DCE) paired with placeholder-grafted `CUSTOM "moe"` weights and inline `RopeTable`. Verified byte-identical SVG outputs vs unfused BMM on `play_icon.png` at **3.7× higher GPU decode speed (`203–211 tok/s`)** and **1.78 GB lower unified memory**.

## ADR-006: Ship Both `int8_ch-sdpa` (Highest Fidelity) and `int4_b32-sdpa` / `int4_b128-sdpa` (Smallest Footprint) Profiles
- **Date:** 2026-12-21
- **Status:** Accepted
- **Context:** On M4 Pro GPU (`litert-lm==0.21.0`), `int8_ch-sdpa` (`4.64 GB` M3 / `3.80 GB` M4, `202.8 tok/s`, Layer 1 `cos = 0.99993`, exact `#2563eb` color on `play_icon.png`), `int4_b32-sdpa` (`3.72 GB` M3 / `2.88 GB` M4, `210–211 tok/s`, highest 8-fixture mean SSIM `0.7515`), and `int4_b128-sdpa` (`3.49 GB` M3 / `2.66 GB` M4, `206–207 tok/s`, lower SSIM on `gradient_badge.png` `0.8631`) all run with zero CPU fallback and valid XML SVGs.
- **Decision:** Retain all three presets cleanly parameterized via `--moe-quant {int8_ch,int4_b32,int4_b128}` in `scripts/build_unlimited_svg.py`, recommending `int4_b32` as the best overall size/speed/quality profile (`2.88 GB`, `210 tok/s`, mean SSIM `0.7515`) and `int8_ch` for strict fidelity.

## ADR-007: Independent Per-Section Precision (`fp16` Vision Encoder + `fp32` Decoder) with K-Tiled Global `P @ V` (`pv_tiles=64`)
- **Date:** 2026-12-22
- **Status:** Accepted
- **Context:** Profiling showed `4 × SAM global 128×128` blocks accounted for 85% of vision compute (`4,335 ms`). Naive FP16 compute collapsed full DeepEncoder cosine similarity to `0.894` due to `K = 16,384` FP16 accumulation inside `probs @ v`, AND untiled (`pv_tiles=1`) graphs caused ML Drift to fuse chunks into a `6.44 GB` buffer crashing Dawn WebGPU (`> 4 GiB` limit). Meanwhile `litert-lm==0.21.0` supports `prefer_activation_type` independently per TFLite section.
- **Decision:** Use `chunk_h=4, pv_tiles=64` exact K-tiled `P @ V` + `FLOAT_CASTING` FP16 weights + FP16 `DEQUANTIZE` large-constant compression + DFS low-memory scheduling (`841.25 MB` vision encoder, `prefer_activation_type: fp16` on `tf_lite_vision_encoder` ONLY), while strictly keeping `prefer_activation_type: fp32` on `tf_lite_prefill_decode`. Verified `1.58×` faster warm vision (`5.07 → 3.20 s`), `−1.52 GB` unified memory (`5.23 → 3.70 GB`), zero Dawn OOMs, and matched/improved 8-fixture SSIM (`0.7477 / 0.7515` vs `0.7476` M3).

## ADR-008: 100% Standalone Direct-from-Safetensors Pipeline & Native 16K / 32K Context Profiles
- **Date:** 2026-12-22
- **Status:** Accepted
- **Context:** Milestone 3 reused vision/adapter/embedder/metadata sections from the Milestone 1 `.litertlm` container to isolate decoder changes. Milestone 4–5 require full independent reproducibility directly from `baidu/Unlimited-SVG` plus 16K/32K long-context support (`max_position_embeddings = 32768`).
- **Decision:** Export all 5 sections (`tf_lite_vision_encoder`, GPU-native `tf_lite_vision_adapter`, INT8 `tf_lite_embedder`, sparse SDPA `tf_lite_prefill_decode`, `HF_Tokenizer_Zlib`, and `LlmMetadataProto`) directly from `artifacts/baidu-unlimited-svg/` via `scripts/build_unlimited_svg.py` parameterized by `--max-seq-len {8192,16384,32768}`. Verified `198–206 tok/s` decode and zero CPU fallback through 32K, unlocking `7,350`-token (`8,410` total) valid SVG completion on `dense_infographic.png` and `18,863`-token (`19,923` total) valid SVG completion on `anime-083.jpg`.

## ADR-009: `v0.1.0` Release Candidate Artifact Selection (`int4_b32` Default, `int8_ch` High-Precision Alternative)
- **Date:** 2026-12-22
- **Status:** Accepted
- **Context:** Across Milestone 4–6 evaluations (expanded 8-fixture suite, 32K >18K-token tests, and 50-image official `Unlimited-SVG-Bench`), `int4_b32` (`2.884–2.896 GB`) matches or exceeds `int8_ch` (`3.801–3.813 GB`) in visual SSIM and decode speed while saving `0.92 GB` disk space, whereas `int4_b128` (`2.657 GB`) degrades fine gradients (`gradient_badge.png` SSIM `0.8631` vs `0.9609`).
- **Decision:** Select **`int4_b32`** (`8K`, `16K`, `32K`) as the recommended default `v0.1.0` release family and **`int8_ch`** (`8K`, `16K`, `32K`) as the higher-precision alternative; keep `int4_b128` as a compact experimental preset. Keep all 12 baseline `.litertlm` artifacts immutable (`chmod 444`, SHA-256 recorded in `docs/upstream/checksums.txt`).

## ADR-010: Do Not Fork LiteRT-LM Web C++ Runtime; Use Artifact-Level All-Inline Packaging & Targeted Upstream Fixes for Browser WebGPU & Mobile
- **Date:** 2026-12-22
- **Status:** Accepted
- **Context:** Milestone 6 Phase C proved that unmodified `@litert-lm/core@0.22.0-nightly.20261220` already runs full `2048 × 2048` multimodal `Unlimited-SVG` (`int4_b32` and `int4_b128`) live in Chrome WebGPU at `170–183 tok/s` (`2.2×` faster than ONNX WebGPU) when packed all-inline (`weights_in_model_graph=True`), bypassing the upstream `UploadWeightsOnWeb` mixed-section bug. Meanwhile Phase B proved unmodified `CLiteRTLM.xcframework v0.21.0` runs `m4-8k-int4_b32` live on iOS 27.3 Simulator Metal (`68.2 tok/s`, `SSIM = 0.9943`), and audited every `>128 MiB` tensor on mobile (`chunk_h=4` SAM global `192 MiB`, INT8 vocab `157.8 MiB`, 32K KV `160 MiB`).
- **Decision:** Avoid a custom C++ browser runtime fork. For Milestone 7, add artifact-level `--web-all-inline` (`weights_in_model_graph=True`) and `--mobile-128mib` (`--vision-chunk-h 2` + INT4/split vocab) exporter presets while tracking targeted upstream C++ fixes (`UploadWeightsOnWeb`, decoder host-memory release, `b/585390762` externalized MoE) in `google-ai-edge/LiteRT` / `LiteRT-LM`.

## ADR-011: Reproducible Cross-Platform Presets (`desktop`, `browser`, `mobile`) with Strict `<= 96 MiB` Mobile/Browser GPU Buffer Budget
- **Date:** 2026-12-22
- **Status:** Accepted
- **Context:** Mobile GPUs (OpenCL/Adreno/Mali) and non-Apple WebGPU adapters enforce a `128 MiB` `maxStorageBufferBindingSize`, while `@litert-lm/core@0.22.0-nightly` currently requires all-inline `.litertlm` files (`weights_in_model_graph=True`) to avoid `UploadWeightsOnWeb`. Meanwhile 6–8 GB physical mobile devices (iPhone 15 6 GB, OnePlus Pad Lite 8 GB) lack RAM headroom for 8K FP32 KV caches (`+480 MiB`).
- **Decision:** Extend `scripts/build_unlimited_svg.py` with `--preset {desktop,browser,mobile}`, `--weights-layout {external,all_inline}`, `--vocab-quant {int8_ch,int4_b32,int4_ch,split_int8}`, and `--max-seq-len {4096,8192,16384,32768}`. Both `mobile` (4K, externalized) and `browser` (8K/4K, all-inline) use `--vision-chunk-h 2` + `--vocab-quant int4_b32`, cutting max active GPU buffer from `192.0 MiB` → **`96.00 MiB`** (`0` buffers `> 128 MiB`, verified in `tests/test_presets_and_buffers.py`), cutting Chrome WebGPU memory by `−0.93` to `−2.55 GB`, and boosting native macOS M4 Pro GPU decode to `224.1 tok/s` (`3.24 GB` unified memory).

## ADR-012: Direct Official LiteRT-LM SDK Integration & Physical-Hardware-Only Compatibility Policy
- **Date:** 2026-12-22
- **Status:** Accepted
- **Context:** This project provides reusable model architecture support, conversion tooling, and optimized `.litertlm` artifacts for Google's LiteRT ecosystem — not a competing inference runtime or SDK wrapper.
- **Decision:** Provide minimal direct integration examples calling official LiteRT-LM packages directly (`litert-lm==0.21.0`, `com.google.ai.edge.litertlm:litertlm-android:0.21.0`, `CLiteRTLM.xcframework v0.21.0`, `@litert-lm/core@0.22.0-nightly.20261220`) without custom Python/TypeScript/Swift/Kotlin SDK wrappers. List **only physically validated hardware, runtimes, and backends** in public compatibility matrices (excluding simulator/emulator runs, compile-only targets, and backends that silently fall back to CPU such as MediaTek NPU on OnePlus Pad Lite). On 6 GB physical iOS devices (iPhone 15), set `litert_lm_engine_settings_set_gpu_enable_metal_residency_set(s, false)` and wrap conversations in `autoreleasepool` to sustain repeated Metal GPU inference within the `4,086 MiB` `increased-memory-limit` jetsam ceiling.
