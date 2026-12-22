# Implementation Plan & Milestone Roadmap

Roadmap for reusable **DeepSeek-OCR VLM family** (`baidu/Unlimited-SVG`, `deepseek-ai/DeepSeek-OCR`, `baidu/Unlimited-OCR`) support on unmodified upstream **LiteRT / LiteRT-LM**.

---

## Completed Milestones (v0.1.0 Release Candidate)

| Milestone | Scope | Key Deliverables & Verification | Status |
| :--- | :--- | :--- | :---: |
| **Phase 0** | Architecture & toolchain feasibility research | Verified `use_mla=False`, NeoX RoPE, unnormalized top-6 `MoEGate`, macOS ARM64 `litert-torch==0.11.1` + `litert-lm==0.21.0` toolchain, community gap analysis ([docs/feasibility.md](feasibility.md), [docs/gap-analysis.md](gap-analysis.md)) | **DONE** |
| **Milestone 1** | Fix community GPU init + immutable dense GPU baseline | Repaired externalized FP32 `EMBEDDING_LOOKUP` RoPE (`scripts/repair_rope_gpu.py`), locked `unlimited-svg-dense-gpu.litertlm` (`42.2 tok/s` GPU, `0` fallback), enforced decoder `prefer_activation_type: fp32`, prepared upstream issue + patch (`docs/upstream/`) | **DONE** |
| **Milestone 2** | Real-checkpoint sparse MoE correctness & performance spike | Verified all 4 equivalent MoE implementations on real `baidu/Unlimited-SVG` weights & captured activations (`FP32 cos=1.000000`, `INT8 cos=0.99993–0.99998`, `INT4-b32 cos=0.9970–0.9982`), drafted upstream `constant_tensor_sharing=False` issue | **DONE** |
| **Milestone 3** | Complete sparse GPU decoder (8K context, fused SDPA) | Multi-signature stub-and-graft pipeline (`src/deepseek_ocr_litert/sparse_decoder.py`, `odml.sdpa_transposed` + `odml.cache_update`), **`4.8×–5.0×` faster decode (`201–211 tok/s`)**, **`5.5×` faster prefill (`3,998 tok/s`)**, `−1.78 GB` memory vs M1 | **DONE** |
| **Milestone 4** | Standalone `841 MB` FP16 `2048 × 2048` DeepEncoder + head-to-head vs MLX & ONNX | Direct-from-safetensors vision exporter (`src/deepseek_ocr_litert/vision_encoder.py`, `scripts/build_unlimited_svg.py`), exact K-tiled global `P @ V` (`pv_tiles=64`), GPU-native adapter, **`2.00×` smaller vision (`841.25 MB`)**, **`1.58×` faster warm vision (`3.20 s`)**, **`3.70 GB` unified memory**, head-to-head vs MLX Q8/BF16 & Chrome WebGPU ONNX | **DONE** |
| **Milestone 5** | Native 16K & 32K long-context sparse GPU profiles | Locked `m5-{16k,32k}-{int8_ch,int4_b32}`, invariant `198–206 tok/s` decode through 32K, linear KV-cache scaling (`3.70 → 5.14 → 8.02 GB`), unlocked >8K complex SVGs | **DONE** |
| **Milestone 6** | Public-release readiness (`v0.1.0` RC) & cross-platform feasibility | Clean-venv bit-exact rebuild (`106.1 s`, 8/8 section SHA-256 match), 50-image official `Unlimited-SVG-Bench` 8K eval, >18.8K output-token 32K proof, lifecycle/reliability tests, HF model card & v0.1.0 release notes, iOS 27.3 Simulator reference & Chrome WebGPU feasibility probes | **DONE** |
| **Milestone 7** | Cross-platform artifact optimization, physical hardware validation & final `v0.1.0` release package | Exporter presets (`--preset {desktop,browser,mobile}`) with `<= 96 MiB` max GPU buffers (`tests/test_presets_and_buffers.py`), locked 4 new M7 artifacts (`2.51–2.74 GB`), minimal official-SDK apps ([examples/browser/](../examples/browser/), [examples/ios/](../examples/ios/), [examples/android/](../examples/android/)), **physical validation across all 4 owned devices** (MacBook Pro M4 Pro native + Chrome WebGPU, **iPhone 15 Metal GPU 2/2**, **iQOO Z10R CPU 2/2 + Mali-G615 OpenCL GPU 2/2+warm w/ 0 fallback**, **OnePlus Pad Lite CPU 2/2 + Mali-G57 OpenCL GPU 2/2 w/ 0 fallback**), full 50-image `8K → 16K → 32K` benchmark, and 3 upstream issue drafts + patch | **DONE** |

---

## Recommended Next Engineering Milestone (Milestone 8)

1. **External Publication & Upstream Contributions (Pending Explicit User Approval):**
   - Publish `v0.1.0` GitHub repository & Hugging Face model artifacts + SHA-256 checksums once user approves.
   - Submit the three independently verified upstream issue drafts & patch under `docs/upstream/`:
     - `externalize_tflite_flatbuffer.py` externalized `FLOAT32` `EMBEDDING_LOOKUP` GPU failure + verified patch (`google-ai-edge/LiteRT` & `LiteRT-LM`).
     - `GpuOptions.constant_tensor_sharing=False` breaking quantized `CUSTOM "moe"` on Metal (`google-ai-edge/LiteRT`).
     - `WeightLoader::UploadWeightsOnWeb` mixed inline+external sections & post-compile host FlatBuffer memory retention (`google-ai-edge/LiteRT-LM` WebGPU).
2. **Optional Mobile Vision Latency Optimization (`1024 × 1024` Fast Mobile Variant):**
   - On physical Android hardware, `2048 × 2048` DeepEncoder accounts for `77–81%` of end-to-end wall time (`79.7 s` warm Mali-G615 GPU, `181.1 s` Mali-G57 GPU) while sparse MoE decode already achieves `8.3–13.7 tok/s`.
   - Evaluate an optional `1024 × 1024` (`273`-token, `4×` fewer SAM patches) vision profile and publish exact SSIM/PSNR/text-fidelity trade-offs alongside the full-resolution `2048 × 2048` default.
3. **Architecture Generalization (`deepseek-ai/DeepSeek-OCR` & `baidu/Unlimited-OCR`):**
   - Parameterize `src/deepseek_ocr_litert/` for `1024 × 1024` (`273` vision tokens), dynamic Gundam crop tiling, and checkpoint-specific attention/tokenizer configs with automated PyTorch numerical parity tests.
