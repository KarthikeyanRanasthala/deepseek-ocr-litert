# Implementation Plan & Milestone Roadmap

Roadmap for reusable **DeepSeek-OCR VLM family** (`baidu/Unlimited-SVG`, `deepseek-ai/DeepSeek-OCR`, `baidu/Unlimited-OCR`) support on unmodified upstream **LiteRT / LiteRT-LM**.

---

## Completed Milestones (`v0.1.0` Release Package)

| Milestone | Scope | Key Deliverables & Verification | Status |
| :--- | :--- | :--- | :---: |
| **Phase 0** | Architecture & toolchain feasibility research | Verified `use_mla=False`, NeoX RoPE, unnormalized top-6 `MoEGate`, macOS ARM64 `litert-torch==0.11.1` + `litert-lm==0.21.0` toolchain, community gap analysis ([docs/feasibility.md](feasibility.md), [docs/gap-analysis.md](gap-analysis.md)) | **DONE** |
| **Milestone 1** | Fix community GPU init + immutable dense GPU baseline | Repaired externalized FP32 `EMBEDDING_LOOKUP` RoPE (`scripts/repair_rope_gpu.py`), locked `unlimited-svg-dense-gpu.litertlm` (`42.2 tok/s` Dawn/Metal GPU, 0 runtime fallback warnings), enforced decoder `prefer_activation_type: fp32`, prepared upstream issue + patch (`docs/upstream/`) | **DONE** |
| **Milestone 2** | Real-checkpoint sparse MoE correctness & performance spike | Verified all 4 equivalent MoE implementations on real `baidu/Unlimited-SVG` weights & captured activations on native Metal (`ai-edge-litert==2.4.1`: `FP32 cos=1.000000`, `INT8 cos=0.99993–0.99998`, `INT4-b32 cos=0.9970–0.9982`), drafted upstream `constant_tensor_sharing=False` issue | **DONE** |
| **Milestone 3** | Complete sparse GPU decoder (8K context, fused SDPA) | Multi-signature stub-and-graft pipeline (`src/deepseek_ocr_litert/sparse_decoder.py`, `odml.sdpa_transposed` + `odml.cache_update`), **`4.8×–5.0×` faster decode (`201–211 tok/s`)**, **`5.5×` faster prefill (`3,998 tok/s`)**, `−1.78 GiB` sampled `phys_footprint` vs M1 | **DONE** |
| **Milestone 4** | Standalone `841.25 MB` FP16 `2048 × 2048` DeepEncoder + head-to-head vs MLX & ONNX | Direct-from-safetensors vision exporter (`src/deepseek_ocr_litert/vision_encoder.py`, `scripts/build_unlimited_svg.py`), exact K-tiled global `P @ V` (`pv_tiles=64`), GPU-native adapter, **`2.00×` smaller vision (`841.25 MB`)**, **`1.58×` faster warm vision (`3.20 s`)**, **`3.71 GiB` sampled `phys_footprint`**, aligned head-to-head vs MLX Q8/BF16 & Chrome WebGPU ONNX (`m4-8k-int4_b32` 5-fix aligned SSIM `0.9485` vs MLX Q8 `0.9493`) | **DONE** |
| **Milestone 5** | Native 16K & 32K long-context sparse GPU profiles | Locked `m5-{16k,32k}-{int8_ch,int4_b32}`, invariant `198–206 tok/s` decode through 32K (`3,679–3,738` @ 16K and `3,062–3,183 tok/s` @ 32K prefill), linear KV-cache scaling (`3.70–3.71 → 5.14 → 8.02 GiB`), unlocked >8K complex SVGs | **DONE** |
| **Milestone 6** | Public-release readiness (`v0.1.0` RC) & cross-platform feasibility | Clean-venv rebuild of `m4-8k-int4_b32` (`106.1 s`, 8/8 payload section SHA-256 match; whole-file determinism via `--source-date-epoch`), 50-image (10%) stratified `Unlimited-SVG-Bench` 8K eval, selected >18.8K output-token 32K proof (`anime-083.jpg`), lifecycle/reliability tests, HF model card & v0.1.0 release notes, iOS 27.3 Simulator reference & Chrome WebGPU feasibility probes | **DONE** |
| **Milestone 7** | Cross-platform artifact optimization, physical hardware validation, aligned visual rescoring & final `v0.1.0` release package | Exporter presets (`--preset {desktop,browser,mobile}`) with maximum estimated static active tensor size `<= 96.0 MiB` (`tests/test_presets_and_buffers.py`), locked 4 new M7 artifacts (`2.507–2.736 GB`, 16 immutable hashes total), minimal official-SDK apps ([examples/browser/](../examples/browser/), [examples/ios/](../examples/ios/), [examples/android/](../examples/android/)), **physical validation across all 4 owned devices** (MacBook Pro M4 Pro native + Chrome WebGPU; single-fixture `play_icon.png` physical smoke tests on **iPhone 15 native Metal GPU 2/2 warm-cache**, **iQOO Z10R CPU 2/2 + Mali-G615 OpenCL GPU 2/2+warm**, **OnePlus Pad Lite CPU 2/2 + Mali-G57 OpenCL GPU 2/2** — 100% GPU-delegated primary graphs `711/711` + `684/684` + `6,555/6,555` → `LITERT_CL` on both Android Mali devices; lightweight 4-node `vision_adapter` and `embedder` execute on CPU XNNPACK inside `litert-lm` by design), 50-image stratified adaptive `8K → 16K → 32K` benchmark with fixed letterbox-aligned visual scoring (`int8_ch`: `49/50 [98%]`, `14.72/25`; `int4_b32`: `47/50 [94%]`, `13.67/25`; manifest committed in `benchmarks/unlimited_svg_bench_50_manifest.json`), and 4 upstream issue drafts + verified patch | **DONE** |

---

## Recommended Next Engineering Milestone (Milestone 8)

1. **External Publication & Upstream Contributions — COMPLETED (`v0.1.0`):**
   - Published `v0.1.0` on GitHub ([`KarthikeyanRanasthala/deepseek-ocr-litert`](https://github.com/KarthikeyanRanasthala/deepseek-ocr-litert)), Hugging Face Models ([`karthikeyan-ranasthala/Unlimited-SVG-LiteRT-LM`](https://huggingface.co/karthikeyan-ranasthala/Unlimited-SVG-LiteRT-LM)), and Hugging Face Static Spaces ([`karthikeyan-ranasthala/Unlimited-SVG-LiteRT-WebGPU`](https://huggingface.co/spaces/karthikeyan-ranasthala/Unlimited-SVG-LiteRT-WebGPU)).
   - Filed 3 independently verified bug reports on `google-ai-edge/LiteRT`:
     - [`google-ai-edge/LiteRT#13457`](https://github.com/google-ai-edge/LiteRT/issues/13457) — Quantized `CUSTOM "moe"` silent all-zeros (INT8) and compilation failure (INT4) with default `constant_tensor_sharing=False`.
     - [`google-ai-edge/LiteRT#13458`](https://github.com/google-ai-edge/LiteRT/issues/13458) — WebGPU `UploadWeightsOnWeb` failure when inline quantized shared weights coexist with external weights (`106 KB` dense reproducer).
     - [`google-ai-edge/LiteRT#13459`](https://github.com/google-ai-edge/LiteRT/issues/13459) — GPU delegate rejection of externalized `FLOAT32` `EMBEDDING_LOOKUP` weights produced by LiteRT's externalizer.
   - Archived Draft #4 (`upstream-issue-webgpu-decoder-host-memory.md`) and legacy `externalize_tflite_flatbuffer.patch` locally (not submitted after upstream source audit).
2. **Optional Mobile Vision Latency Optimization (`1024 × 1024` Fast Mobile Variant) & Expanded Physical Mobile Eval:**
   - On physical Android hardware, `2048 × 2048` DeepEncoder accounts for `77–81%` of end-to-end wall time (`79.7–86.6 s` Mali-G615 GPU, `181.1–184.8 s` Mali-G57 GPU) while sparse MoE decode already achieves `8.3–13.7 tok/s`.
   - Evaluate an optional `1024 × 1024` (`273`-token, `4×` fewer SAM patches) vision profile and publish exact aligned SSIM/PSNR/text-fidelity trade-offs alongside the full-resolution `2048 × 2048` default.
   - Expand physical mobile validation beyond single-fixture `play_icon.png` smoke tests to multi-thousand-token SVGs, investigate Mali OpenCL greedy variability, and re-test iPhone 15 cold-cache startup with `enable_metal_residency_set=false`.
3. **Architecture Generalization (`deepseek-ai/DeepSeek-OCR` & `baidu/Unlimited-OCR`):**
   - Parameterize `src/deepseek_ocr_litert/` for `1024 × 1024` (`273` vision tokens), dynamic Gundam crop tiling, and checkpoint-specific attention/tokenizer configs with automated PyTorch numerical parity tests.
