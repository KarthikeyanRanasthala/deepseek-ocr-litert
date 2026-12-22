# Engineering Decisions Log

## ADR-001: Use Standard LiteRT-LM (`Engine` / `.litertlm`) Over LiteRT Omni
- **Date:** 2026-12-21
- **Status:** Accepted
- **Context:** DeepSeek-OCR / Unlimited-SVG / Unlimited-OCR are image+text → text VLMs whose output is text tokens (SVG/Markdown/HTML). Upstream `LiteRT-LM` `v0.21.0` already supports `TF_LITE_VISION_ENCODER`, `TF_LITE_VISION_ADAPTER`, `TF_LITE_EMBEDDER`, `TF_LITE_PREFILL_DECODE`, `HF_Tokenizer_Zlib`, `FastVlm`/`GenericModel`, and `CUSTOM "moe"` across Python, CLI, Swift, Kotlin, and Web. `omni/` is experimental C++-only for streaming non-text pipelines (ASR/TTS/Diffusion).
- **Decision:** Target stock `.litertlm` artifacts via standalone `litert-torch` conversion scripts so unmodified upstream LiteRT-LM runs the models everywhere.

## ADR-002: Pivot Around Verified Community Gaps Rather Than Duplicating CPU-Only Dense 8K
- **Date:** 2026-12-21
- **Status:** Accepted
- **Context:** Live forensic audit of `mlboydaisuke/Unlimited-SVG-LiteRT` (2026-12-17) and `john-rocky/hf-to-litertlm` (Apache-2.0) showed a working CPU-only, 8K-context, dense-64-expert `.litertlm` binary already exists, while GPU sparse `CUSTOM "moe"`, FP16 `2048×2048` vision, 16K–32K context, and open reproducible conversion scripts did NOT exist.
- **Decision:** Do not duplicate CPU-only dense-expert 8K conversion. Focus strictly on high-impact non-overlapping gaps: (1) GPU-accelerated sparse `CUSTOM "moe"` + FP16 `2048×2048` vision, (2) 16K/32K long-context profiles, (3) reproducible Apache-2.0 `litert-torch==0.11.1` conversion architecture covering the DeepSeek-OCR family.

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
- **Decision:** Default Milestone 3+ sparse GPU decoders to `--gpu-sdpa` (`odml.cache_update` + `odml.sdpa_transposed`, `prefill` omitting `logits` for layer-11 MLP DCE) paired with placeholder-grafted `CUSTOM "moe"` weights and inline `RopeTable`. Verified byte-identical SVG outputs vs unfused BMM on `play_icon.png` at **3.7× higher GPU decode speed (`203–211 tok/s`)** and **1.78 GiB lower sampled `phys_footprint`**.

## ADR-006: Ship Both `int8_ch-sdpa` (Highest Fidelity) and `int4_b32-sdpa` / `int4_b128-sdpa` (Smallest Footprint) Profiles
- **Date:** 2026-12-21
- **Status:** Accepted
- **Context:** On M4 Pro GPU (`litert-lm==0.21.0`), `int8_ch-sdpa` (`4.64 GB` M3 / `3.80 GB` M4, `202.8 tok/s`, Layer 1 `cos = 0.99993`, aligned 8-fixture mean SSIM `0.9175`), `int4_b32-sdpa` (`3.72 GB` M3 / `2.88 GB` M4, `210–211 tok/s`, aligned 8-fixture mean SSIM `0.9213` [legacy `0.7515`]), and `int4_b128-sdpa` (`3.49 GB` M3 / `2.66 GB` M4, `206–207 tok/s`, aligned 8-fixture SSIM `0.9071` with degradation on `gradient_badge.png` `0.8631`) all execute with 0 runtime GPU→CPU fallback warnings and valid XML SVGs.
- **Decision:** Retain all three presets cleanly parameterized via `--moe-quant {int8_ch,int4_b32,int4_b128}` in `scripts/build_unlimited_svg.py`, using `int4_b32` for compact general-purpose/mobile/browser deployments and `int8_ch` for maximum fidelity on complex scenes.

## ADR-007: Independent Per-Section Precision (`fp16` Vision Encoder + `fp32` Decoder) with K-Tiled Global `P @ V` (`pv_tiles=64`)
- **Date:** 2026-12-22
- **Status:** Accepted
- **Context:** Profiling showed `4 × SAM global 128×128` blocks accounted for 85% of vision compute (`4,335 ms`). Naive FP16 compute collapsed full DeepEncoder cosine similarity to `0.894` due to `K = 16,384` FP16 accumulation inside `probs @ v`, AND untiled (`pv_tiles=1`) graphs caused ML Drift to fuse chunks into a `6.44 GB` buffer crashing Dawn WebGPU (`> 4 GiB` limit). Meanwhile `litert-lm==0.21.0` supports `prefer_activation_type` independently per TFLite section.
- **Decision:** Use `chunk_h=4` (desktop) / `chunk_h=2` (mobile/browser), `pv_tiles=64` exact K-tiled `P @ V` + `FLOAT_CASTING` FP16 weights + FP16 `DEQUANTIZE` large-constant compression + DFS low-memory scheduling (`841.25 MB` vision encoder, `prefer_activation_type: fp16` on `tf_lite_vision_encoder` ONLY), while strictly keeping `prefer_activation_type: fp32` on `tf_lite_prefill_decode`. Verified `1.58×` faster warm vision (`5.07 → 3.20 s`), `−1.52 GiB` sampled `phys_footprint` (`5.23 → 3.71 GiB`), zero Dawn OOMs, and matched/improved aligned 8-fixture SSIM (`0.9175 / 0.9213` vs `0.9141` M3).

## ADR-008: 100% Standalone Direct-from-Safetensors Pipeline & Native 16K / 32K Context Profiles
- **Date:** 2026-12-22
- **Status:** Accepted
- **Context:** Milestone 3 reused vision/adapter/embedder/metadata sections from the Milestone 1 `.litertlm` container to isolate decoder changes. Milestone 4–5 required full independent reproducibility directly from `baidu/Unlimited-SVG` plus 16K/32K long-context support (`max_position_embeddings = 32768`).
- **Decision:** Export all **8 `.litertlm` sections** (`LlmMetadataProto`, `HF_Tokenizer_Zlib`, `tf_lite_prefill_decode` model + external `TFLiteWeights`, `tf_lite_embedder` model + external `TFLiteWeights`, `tf_lite_vision_encoder`, and GPU-native `tf_lite_vision_adapter`; 6 sections for all-inline browser bundles) directly from `artifacts/baidu-unlimited-svg/` via `scripts/build_unlimited_svg.py` parameterized by `--max-seq-len {4096,8192,16384,32768}`. Verified `198–206 tok/s` decode through 32K, unlocking `7,350`-token (`8,410` total) valid SVG completion on `dense_infographic.png` and `18,863`-token (`19,923` total) valid SVG completion on `anime-083.jpg`.

## ADR-009: `v0.1.0` Release Artifact Selection (`m5-16k-int4_b32` Default, `m5-32k-int8_ch` Max Fidelity, `m4-8k-int4_b32` Compact)
- **Date:** 2026-12-22
- **Status:** Accepted
- **Context:** On the expanded 8-fixture suite (`m4-8k`), `int4_b32` (`2.884 GB`) matched/slightly edged `int8_ch` (`3.801 GB`) in aligned SSIM (`0.9213` vs `0.9175`) while saving `0.92 GB` disk space, whereas `int4_b128` (`2.657 GB`) degraded fine gradients (`gradient_badge.png` SSIM `0.8631` vs `0.9609`). However, across the completed Milestone 7 50-image stratified `Unlimited-SVG-Bench` adaptive `8K→16K→32K` evaluation (rescored with letterbox alignment), **`int8_ch` clearly outperformed `int4_b32` on complex scenes**: **`49/50 (98%, 0 capped)`** vs `47/50 (94%, 1 capped)`, aligned all-50 SSIM **`0.6285`** vs `0.5920`, and aligned PSNR **`14.72/25`** vs `13.67/25`.
- **Decision:** Standardize desktop recommendations across all documentation: **`m5-16k-int4_b32`** (`2.888 GB`, 16K) as the default general-purpose desktop artifact, **`m5-32k-int8_ch`** (`3.813 GB`, 32K) for maximum fidelity on complex >16K scenes, and **`m4-8k-int4_b32`** (`2.884 GB`, 8K) for compact <7K diagrams/icons; keep `int4_b128` as a minimal-RAM experimental preset. Lock all **16 immutable baseline `.litertlm` artifacts** (`chmod 444`, SHA-256 recorded in `docs/upstream/checksums.txt`).

## ADR-010: Do Not Fork LiteRT-LM Web C++ Runtime; Use Artifact-Level All-Inline Packaging & Targeted Upstream Fixes for Browser WebGPU & Mobile
- **Date:** 2026-12-22
- **Status:** Accepted
- **Context:** Milestone 6 Phase C proved that unmodified `@litert-lm/core@0.22.0-nightly.20261220` runs full `2048 × 2048` multimodal `Unlimited-SVG` (`int4_b32` and `int4_b128`) live in Chrome WebGPU at `170–183 approx. tok/s (chunks/s)` when packed all-inline (`weights_in_model_graph=True`), bypassing the upstream `UploadWeightsOnWeb` mixed-section bug. Meanwhile Phase B audited every `>128 MiB` static tensor (`chunk_h=4` SAM global `192.0 MiB`, INT8 vocab `157.81 MiB`, 32K KV `160.0 MiB`).
- **Decision:** Avoid a custom C++ browser runtime fork. Implemented in Milestone 7 as first-class exporter presets **`--preset browser`** (`--weights-layout all_inline`, `--vocab-quant int4_b32`, `--vision-chunk-h 2`, `--max-buffer-128mib`) and **`--preset mobile`** (`4K` ctx, `--weights-layout external`, `--vocab-quant int4_b32`, `--vision-chunk-h 2`, `--max-buffer-128mib`), while tracking targeted upstream C++ fixes (`UploadWeightsOnWeb`, decoder host-memory retention hypothesis, `b/585390762` externalized MoE) in `google-ai-edge/LiteRT` / `LiteRT-LM`.

## ADR-011: Reproducible Cross-Platform Presets (`desktop`, `browser`, `mobile`) with Strict `<= 96.0 MiB` Static Active Tensor Ceiling
- **Date:** 2026-12-22
- **Status:** Accepted
- **Context:** Mobile GPUs (OpenCL/Vulkan on Adreno/Mali) and non-Apple WebGPU adapters enforce a `128 MiB` `maxStorageBufferBindingSize`, while `@litert-lm/core@0.22.0-nightly` currently requires all-inline `.litertlm` files (`weights_in_model_graph=True`) to avoid `UploadWeightsOnWeb`. Meanwhile 6–8 GB physical mobile devices (**iPhone 15** 6 GB, **iQOO Z10R** 8 GB, **OnePlus Pad Lite** 8 GB) lack RAM headroom for 8K FP32 KV caches (`+480 MiB`).
- **Decision:** Extend `scripts/build_unlimited_svg.py` with `--preset {desktop,browser,mobile}`, `--weights-layout {external,all_inline}`, `--vocab-quant {int8_ch,int4_b32,int4_ch,split_int8}`, `--max-buffer-128mib`, `--source-date-epoch`, and `--max-seq-len {4096,8192,16384,32768}`. Both `mobile` (4K, externalized) and `browser` (8K/4K, all-inline) use `--vision-chunk-h 2` + `--vocab-quant int4_b32`, establishing a **maximum estimated static active tensor size of `96.0 MiB` (assuming fused `odml.sdpa_transposed` and FP16 vision activations; enforced `<= 96 MiB` in `tests/test_presets_and_buffers.py`)**, cutting Chrome WebGPU memory by `−0.93` to `−2.55 GiB` (`11.60 → 9.05–10.67 GiB`), and boosting native macOS M4 Pro GPU decode to `224.1 tok/s` (`3.24–3.27 GiB` sampled `phys_footprint`).

## ADR-012: Direct Official LiteRT-LM SDK Integration & Physical-Hardware-Only Compatibility Policy
- **Date:** 2026-12-22
- **Status:** Accepted
- **Context:** This project provides reusable model architecture support, conversion tooling, and optimized `.litertlm` artifacts for Google's LiteRT ecosystem — not a competing inference runtime or SDK wrapper.
- **Decision:** Provide minimal direct integration examples calling official LiteRT-LM packages directly (`litert-lm==0.21.0`, `com.google.ai.edge.litertlm:litertlm-android:0.21.0`, `CLiteRTLM.xcframework v0.21.0`, `@litert-lm/core@0.22.0-nightly.20261220`) without custom Python/TypeScript/Swift/Kotlin SDK wrappers. List **only physically validated hardware, runtimes, and backends** in public compatibility matrices (explicitly scoping physical mobile results as single-fixture `play_icon.png` smoke tests, excluding simulator/emulator runs, compile-only targets, and backends that silently fall back to CPU such as MediaTek NPU audited & rejected on both **iQOO Z10R** and **OnePlus Pad Lite**). On 6 GB physical iOS devices (iPhone 15), document the initial default-residency cold jetsam (`SIGKILL 9`) and require `litert_lm_engine_settings_set_gpu_enable_metal_residency_set(s, false)` + per-conversation `autoreleasepool` (verified 2/2 on warm shader cache with `increased-memory-limit`; cold-cache launch with `residency=false` remains to be re-tested).

## ADR-013: Target `deepseek-ai/DeepSeek-OCR-2` First for Milestone 8A (Skipping Already-Covered `Unlimited-OCR`) & Fix Qwen2-0.5B FP16 RMSNorm via Adaptive Max-Normalization
- **Date:** 2026-12-22
- **Status:** Accepted
- **Context:** A Hugging Face and GitHub search on 2026-12-22 found `litert-community/Unlimited-OCR` and `litert-community/Unlimited-OCR-2` (including sparse 6/64 `moe` INT8) already published via `john-rocky/hf-to-litertlm`, whereas no public LiteRT / `.litertlm` conversion of **`deepseek-ai/DeepSeek-OCR-2`** (Apache-2.0) was found, and `DeepSeek-OCR-2` reuses our exact 12-layer / 64-expert / top-6 decoder (`2,234` matching safetensors keys) and SAM ViT-B backbone. During real-weight parity testing on `DeepEncoderV2`, naive FP16 activations collapsed (`cos = 0.0930`) because `Qwen2-0.5B` layers 2–23 exhibit large activation outliers (`295.69 → 649.25`), overflowing `float16` (`649.25² = 421,525.56 > 65,504`) inside `RMSNorm`. An initial fixed scale (`qwen2_var_scale = 0.0625`) resolved real-image overflow, but adversarial review revealed `eps * 0.0625² = 3.91e-9` underflows below the FP16 minimum subnormal (`5.96e-8`), producing `NaN`/`Inf` on constant zero or tiny (`1e-4`–`1e-3`) inputs.
- **Decision:** Skip `Unlimited-OCR` to avoid duplicating existing community work; generalize `src/deepseek_ocr_litert/` (`config.py`, `vision_encoder.py`, `vision_encoder_v2.py`, `vision_export.py`) and add `scripts/build_deepseek_ocr2.py` with `prefill_256` + `decode` and **adaptive max-normalized FP16 RMSNorm** (`m = clamp_min(amax(|x|), sqrt(eps))`, `u = x / m`, `eps_u = sqrt(eps) / m`) in `Qwen2VisualRMSNorm`. This is algebraically identical in FP32, keeps the combined RMS denominator `mean(u²) + eps_u² >= 1/D` strictly in normal FP16 (zero overflow up to `60,000`, zero subnormal/FTZ underflow at `0.0` / `1e-6` / `1e-4` / `1e-3`, verified `max_err <= 8e-5` on constant uniform inputs `0.0..10,000.0` and `<= 7.7e-3` absolute / `~1e-3` relative on sparse/random outlier inputs on Metal FP16), and restores full `DeepEncoderV2` FP16 Metal GPU parity from `cos = 0.0930` to **`cos = 0.9916–0.9989`** across 9 diverse images/canvases (`0.998338` on `fig1.png` at `367.3 ms` warm; `w_fp16/a_fp32` `0.99999987`). Use rank-3 grouped BMM (`[2, 7*S, 64] @ [2, 64, S]`) for Qwen2-0.5B 14Q/2KV GQA to eliminate `BROADCAST_TO`, verified for 100% single-partition GPU delegation on Apple Metal and physical Android ARM Mali-G57 OpenCL (`3,577/3,577` nodes `LITERT_CL`), and end-to-end Chrome WebGPU execution (`<= 78.91 MiB` max static active tensor on mobile/browser presets).
