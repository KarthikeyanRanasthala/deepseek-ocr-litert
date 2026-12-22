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
| **Milestone 6** | Public-release readiness (`v0.1.0` RC) & cross-platform feasibility | Clean-venv bit-exact rebuild (`106.1 s`, 8/8 section SHA-256 match), 50-image official `Unlimited-SVG-Bench` eval, >18.8K output-token 32K proof, lifecycle/reliability tests, HF model card & v0.1.0 release notes, **live iOS 27.3 Simulator Metal GPU (`68.2 tok/s`)**, **live Chrome WebGPU `@litert-lm/core@0.22.0-nightly` (`170–183 tok/s`)**, Android SDK & 128 MiB buffer audit ([docs/mobile-feasibility.md](mobile-feasibility.md), [docs/browser-webgpu-feasibility.md](browser-webgpu-feasibility.md)) | **DONE** |

---

## Recommended Next Engineering Milestone (Milestone 7)

1. **Cross-Platform Packaging Presets (`--web-all-inline` & `--mobile-128mib`) — High Impact, Low Effort:**
   - Add `--web-all-inline` (`weights_in_model_graph=True`) to `scripts/build_unlimited_svg.py` so `int4_b32` (`2.884 GB`) and `int4_b128` (`2.657 GB`) run out-of-the-box in stock `@litert-lm/core >= 0.22.0` Chrome WebGPU at **`170–183 tok/s`** (`2.2×` faster than ONNX WebGPU) without waiting on upstream `UploadWeightsOnWeb`.
   - Add `--mobile-128mib` preset (`--vision-chunk-h 2` → `96 MiB` FP16 SAM global scores, INT4/split `lm_head` + `embed_tokens` `≤ 83 MiB`, optional `4096`-token context ceiling for 8 GB iOS devices) so zero GPU buffers exceed the `128 MiB` Adreno / mobile WebGPU `maxStorageBufferBindingSize` limit.
   - Ship a minimal TypeScript streaming demo once `@litert-lm/core@0.22.0` reaches stable release.
2. **Physical iOS / iPadOS & Android Hardware Validation:**
   - Validate `m4-8k-int4_b32` (and `4K` profile) on physical Apple Silicon iPhone/iPad (`os_proc_available_memory()`, thermal sustained decode, real Metal Residency Sets).
   - Validate the `--mobile-128mib` artifact via `com.google.ai.edge.litertlm:litertlm-android:0.21.0` on a physical 12–16 GB Snapdragon (OpenCL) / Dimensity device.
3. **Architecture Generalization (`deepseek-ai/DeepSeek-OCR` & `baidu/Unlimited-OCR`):**
   - Parameterize `src/deepseek_ocr_litert/` for `1024 × 1024` (`273` vision tokens), dynamic Gundam crop tiling, and checkpoint-specific attention/tokenizer configs with automated parity tests against upstream PyTorch checkpoints.
4. **Upstream Contributions (Pending Explicit User Approval):**
   - Submit [docs/upstream/upstream-issue-externalize-float32-embedding-lookup.md](upstream/upstream-issue-externalize-float32-embedding-lookup.md) + [externalize_tflite_flatbuffer.patch](upstream/externalize_tflite_flatbuffer.patch) to `google-ai-edge/LiteRT` & `LiteRT-LM`.
   - Submit [docs/upstream/upstream-issue-constant-tensor-sharing-quantized-moe.md](upstream/upstream-issue-constant-tensor-sharing-quantized-moe.md) to `google-ai-edge/LiteRT`.
   - File targeted upstream WebGPU issues for `WeightLoader::UploadWeightsOnWeb` mixed inline+external sections and decoder host FlatBuffer release after WebGPU compilation.
