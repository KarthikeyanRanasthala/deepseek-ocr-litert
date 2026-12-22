# Benchmarks Log

## Environment
- **Hardware:** Apple MacBook Pro M4 Pro (14-core CPU: 10P + 4E, 20-core Metal 4 GPU, 48 GB unified memory)
- **OS:** macOS 27.3 (`Darwin 27.3.0 arm64`)
- **Software:** Python 3.12.16, `litert-lm==0.21.0`, `litert-lm-api==0.21.0`, `ai-edge-litert==2.4.1`, `litert-torch==0.11.1`

---

## Baseline 1: `mlboydaisuke/Unlimited-SVG-LiteRT` (`unlimited-svg.litertlm`, 3.46 GB, SHA `b35a1dfe`)

Measured in fresh isolated subprocesses (`enable_benchmark=True`, `max_num_tokens=8192`, cold temp `cache_dir`, `2048×2048` bicubic padded with `(127, 127, 127)`).

| Fixture | Decoder | Vision | Status | Init (s) | Prefill 1,060 tok (tok/s) | Wall TTFT (s) | Output Tokens | Decode (tok/s) | Wall Total (s) | Peak RSS (GB) | Disk Cache (GB) | XML Valid |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `play_icon.png` | GPU (WebGPU/Metal) | GPU | FAIL (`EMBEDDING_LOOKUP`) | — | — | — | — | — | 1.96 | — | — | No |
| `play_icon.png` | GPU (WebGPU/Metal) | CPU (8t) | FAIL (`EMBEDDING_LOOKUP`) | — | — | — | — | — | 1.07 | — | — | No |
| `play_icon.png` | CPU (4t) | GPU (WebGPU/Metal) | PASS | 0.74 | 194.8 | 10.54 | 242 | 24.57 | 23.76 | 8.32 | 1.61 | Yes (603 B) |
| `play_icon.png` | CPU (4t) | CPU (4t) | PASS | 0.76 | 193.2 | 12.68 | 242 | 22.97 | 24.17 | 10.86 | 1.61 | Yes (603 B) |
| `play_icon.png` | CPU (10t) | CPU (10t) | PASS | 0.78 | 373.7 | 10.03 | 242 | 28.09 | 19.67 | 10.86 | 1.61 | Yes (603 B) |
| `bar_chart.png` | CPU (10t) | CPU (10t) | PASS | 0.77 | 382.8 | 9.98 | 196 | 28.10 | 17.94 | 10.87 | 1.61 | Yes (510 B) |
| `unlimited_svg_logo.png` | CPU (10t) | CPU (10t) | PASS | 0.77 | 379.9 | 9.97 | 1,825 | 26.70 | 79.32 | 10.87 | 1.61 | Yes (4,160 B) |

> **Notes:**
> - `unlimited-svg.litertlm` evaluates all 64 experts densely (INT4 block-128) on CPU; vision encoder uses FP32 externalized weights (`1.59 GB`).
> - `Wall TTFT` includes `2048×2048` vision encoding + 1,060-token prefill; `BenchmarkInfo.time_to_first_token_in_second` reports decoder prefill only (`2.80–2.87 s` on 10t CPU, `5.48–5.53 s` on 4t CPU), implying vision encoding takes `~7.1 s` on CPU and `~5.0 s` (cold) on M4 Pro GPU.

---

## Milestone 1: Repaired Dense GPU Artifact (`artifacts/unlimited-svg-dense-gpu.litertlm`, 3.467 GB)

Built with `scripts/repair_rope_gpu.py` (inlines only the duplicate externalized `FLOAT32[8192, 256]` `model.Decoder/model.RopeTable_rope` tensor into a single shared 8.39 MB inline buffer; all other 8 sections and all weight bytes are SHA-256 identical to `mlboydaisuke/Unlimited-SVG-LiteRT`, verified by `tests/test_repair_rope_gpu.py`).

Measured in isolated subprocesses on unmodified `litert-lm==0.21.0` (`enable_benchmark=True`, `max_num_tokens=8192`, persistent `cache_dir` reused for warm runs):

| Run / Fixture | Backend | Act Dtype | Init (s) | Prefill 1,060 tok (tok/s) | Decoder TTFT (s) | Wall TTFT (s) | Out Tokens | Decode (tok/s) | Wall Total (s) | Peak Host RSS (GB) | Disk Cache (GB) | XML Valid |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `play_icon.png` (cold) | GPU + GPU | FP32 (default) | 1.047 | 725.54 | 1.485 | 6.486 | 242 | **42.40** | 14.601 | 4.036 | 1.578 | **Yes** (603 B) |
| `play_icon.png` (warm) | GPU + GPU | FP32 (default) | **0.193** | 721.80 | 1.492 | 6.522 | 242 | **42.21** | 13.545 | **2.274** | 1.674 | **Yes** (603 B) |
| `bar_chart.png` (warm) | GPU + GPU | FP32 (default) | **0.176** | 724.20 | 1.487 | 6.504 | 198 | **42.22** | 12.480 | **2.275** | 1.674 | **Yes** (510 B) |
| `unlimited_svg_logo.png` (warm) | GPU + GPU | FP32 (default) | **0.177** | 720.87 | 1.494 | 6.511 | 1,761 | **42.18** | **49.558** | **2.269** | 1.674 | **Yes** (4,028 B) |
| `play_icon.png` (cold) | GPU + GPU | **FP16 override** | 1.094 | 938.96 | 1.149 | 6.287 | 7,000 (loop) | 50.32 | 147.827 | 4.016 | 1.570 | **No** (repetitive `"1 1 1..."`) |
| `play_icon.png` (warm) | GPU + GPU | **FP16 override** | 0.186 | 944.36 | 1.142 | 6.163 | 7,000 (loop) | 50.45 | 146.334 | 2.273 | 1.665 | **No** (repetitive `"1 1 1..."`) |
| `unlimited_svg_logo.png` (warm) | GPU + GPU | **FP16 override** | 0.173 | 943.77 | 1.143 | 6.153 | 7,000 (loop) | 49.30 | 149.440 | 2.264 | 1.665 | **No** (repetitive `"80 80..."`) |
| `play_icon.png` (CPU reg.) | CPU (10t) | FP32 (default) | 0.762 | 366.88 | 2.927 | 10.222 | 242 | 26.28 | 20.420 | 10.863 | 1.609 | **Yes** (byte-identical to original) |

> **Milestone 1 Key Takeaways:**
> 1. **Full single-delegate GPU execution works** on unmodified `litert-lm==0.21.0` (Apple M4 Pro Dawn WebGPU-over-Metal) with **0 CPU-fallback ops**, delivering **42.2–42.4 tok/s decode** (`1.5×–1.8×` faster than CPU), **721–726 tok/s prefill** (`1.9×–3.7×` faster than CPU), **0.18 s warm init**, and **2.27 GB warm host RSS** (`4.8×` lower than CPU).
> 2. **FP16 activation override breaks correctness** on this graph (degenerates into infinite token repetition loops on all tested images) — `prefer_activation_type: fp32` is mandatory unless explicit FP16-safe scaling is validated.
> 3. **Two clear remaining bottlenecks** motivate Milestones 2–4: (a) dense 64-expert decode caps GPU throughput at ~42.2 tok/s (target: sparse top-6 `CUSTOM "moe"` in Milestones 2–3), and (b) FP32 `2048×2048` vision encode takes ~5.0 s of the 6.5 s TTFT (target: FP16 vision encoder in Milestone 4).

---

## Milestone 2: Single-Layer Sparse MoE Correctness & Dense-vs-Sparse Microbenchmarks

**Inputs:** Real `baidu/Unlimited-SVG` Layer 1 checkpoint weights (`artifacts/baidu-unlimited-svg/model-00001-of-000001.safetensors`, SHA-256 `d37b9687...`, plus Layers 6 & 11 spot-checks) and real activations captured from Baidu's PyTorch FP32 forward pass on `tests/fixtures/play_icon.png` (`artifacts/captured_real_activations.pt`).  
**Runtime:** `ai-edge-litert==2.4.1` (`libLiteRtMetalAccelerator.dylib` Metal GPU with `GpuOptions(enforce_f32=True, constant_tensor_sharing=True)`, isolated subprocess per run, 5 warmup + 30 timed iterations).  
**Raw JSON reports:** `artifacts/milestone2_parity_results.json`, `artifacts/milestone2_benchmark_results.json`, `artifacts/milestone2_graph_inspection.json`.

### 2A. Isolated Component & Routing Parity (Layer 1, Metal GPU `enforce_f32=True`, `is_fully_accelerated=True`)

| Component | Test Case | FP32 GPU Max Abs | FP32 GPU Rel L2 | FP32 GPU Cos | Router Set / Ordered Match | Router Weight Sum Range | INT8 GPU Rel L2 | INT8 GPU Cos |
| :--- | :--- | ---: | ---: | ---: | :---: | :---: | ---: | ---: |
| Routed only (`CUSTOM "moe"`) | `real_decode_s1` | `5.59e-08` | `4.10e-07` | `1.000000` | `1.00 / 1.00` | `[0.498, 0.498]` | `9.56e-03` | `0.999954` |
| Routed only (`CUSTOM "moe"`) | `real_prefill_s64` | `6.10e-05` | `2.82e-07` | `1.000000` | `1.00 / 1.00` | `[0.324, 0.916]` | `6.86e-03` | `0.999977` |
| Routed only (`CUSTOM "moe"`) | `repeated_experts_s16` | `2.24e-07` | `1.67e-06` | `1.000000` | `1.00 / 1.00` | `[0.498, 0.498]` | `9.56e-03` | `0.999954` |
| Routed only (`CUSTOM "moe"`) | `near_ties_s4` | `2.68e-07` | `1.31e-06` | `1.000000` | `1.00 / 1.00` | `[0.495, 0.627]` | `9.09e-03` | `0.999959` |
| Routed only (`CUSTOM "moe"`) | `small_magnitude_s1` | `9.77e-15` | `4.05e-07` | `1.000000` | `1.00 / 1.00` | `[0.094, 0.094]` | `9.87e-03` | `0.999951` |
| Routed only (`CUSTOM "moe"`) | `large_magnitude_s1` | `1.37e-04` | `4.84e-07` | `1.000000` | `1.00 / 1.00` | `[1.000, 1.000]` | `1.15e-02` | `0.999934` |
| Shared only (`1792` SwiGLU) | `real_decode_s1` | `5.96e-08` | `2.25e-07` | `1.000000` | — | — | `1.32e-02` | `0.999913` |
| Combined (`routed + shared`) | `real_decode_s1` | `7.45e-08` | `2.80e-07` | `1.000000` | — | — | `1.19e-02` | `0.999929` |
| Combined (`routed + shared`) | `real_prefill_s64` | `6.10e-05` | `2.79e-07` | `1.000000` | — | — | `6.81e-03` | `0.999977` |
| Cross-layer: Layer 6 (`S=1`) | `real_decode_s1` | — | `4.98e-07` | `1.000000` | — | — | `1.18e-02` | `0.999931` |
| Cross-layer: Layer 11 (`S=1`) | `real_decode_s1` | — | `4.73e-07` | `1.000000` | — | — | `1.11e-02` | `0.999939` |

*(Zero NaNs and zero Infs across all 100% of runs. Unnormalized `norm_topk_prob=False` routing sums from `0.094` to `0.916` are preserved verbatim.)*

### 2B. Controlled Dense-vs-Sparse Single-Layer GPU Microbenchmarks (Layer 1, Real Weights & Activations)

| Workload & Variant | Backend | Full Accel | Size (MB) | Cold Init (s) | Median (ms) | P95 (ms) | Layer Throughput | Rel L2 vs FP32 | Cosine Sim | Peak Host RSS (GB) | Unified `phys_footprint` (GB) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Decode (`S=1`) — Dense INT8-ch** | Metal GPU | Yes | 228.9 | 0.29 | 1.152 | 1.274 | 868.1 tok/s | `1.20e-02` | `0.999928` | 1.54 | 1.27 |
| **Decode (`S=1`) — Sparse INT8-ch** | Metal GPU | Yes | 228.3 | 0.23 | **0.801** | **0.810** | **1,247.8 tok/s** (`1.44×`) | `1.19e-02` | `0.999929` | **1.13** | **0.85** |
| **Decode (`S=1`) — Dense INT4-b32** | Metal GPU | Yes | 131.1 | 0.50 | 0.795 | 1.166 | 1,257.5 tok/s | `5.96e-02` | `0.998230` | 1.06 | 0.88 |
| **Decode (`S=1`) — Sparse INT4-b32** | Metal GPU | Yes | 144.9 | 0.41 | **0.774** | **0.789** | **1,291.4 tok/s** | `5.96e-02` | `0.998230` | **0.86** | **0.67** |
| **Decode (`S=1`) — Dense INT4-b128** | Metal GPU | Yes | 120.8 | 0.33 | 0.753 | 1.075 | 1,327.4 tok/s | `6.91e-02` | `0.997650` | 0.95 | 0.78 |
| **Decode (`S=1`) — Sparse INT4-b128** | Metal GPU | Yes | 124.3 | 0.33 | **0.395** | **0.793** | **2,534.4 tok/s** (`1.91×`) | `6.91e-02` | `0.997650` | **0.80** | **0.62** |
| **Prefill (`S=64`) — Dense INT8-ch** | Metal GPU | Yes | 228.9 | 0.30 | 7.501 | 8.079 | 8,532.2 tok/s | `9.49e-03` | `0.999955` | 1.54 | 1.31 |
| **Prefill (`S=64`) — Sparse INT8-ch** | Metal GPU | Yes | 228.3 | 0.28 | **2.035** | **2.090** | **31,450.6 tok/s** (`3.69×`) | `6.81e-03` | `0.999977` | **1.13** | **0.85** |
| **Prefill (`S=64`) — Dense INT4-b32** | Metal GPU | Yes | 131.1 | 0.44 | 8.032 | 8.122 | 7,967.8 tok/s | `7.73e-02` | `0.997041` | 1.07 | 0.93 |
| **Prefill (`S=64`) — Sparse INT4-b32** | Metal GPU | Yes | 144.9 | 0.40 | **2.058** | **2.150** | **31,095.3 tok/s** (`3.90×`) | `7.73e-02` | `0.997041` | **0.87** | **0.66** |
| **Prefill (`S=64`) — Dense INT4-b128** | Metal GPU | Yes | 120.8 | 0.41 | 7.613 | 7.720 | 8,406.4 tok/s | `8.85e-02` | `0.996176` | 0.95 | 0.82 |
| **Prefill (`S=64`) — Sparse INT4-b128** | Metal GPU | Yes | 124.3 | 0.30 | **2.042** | **2.134** | **31,336.1 tok/s** (`3.73×`) | `8.85e-02` | `0.996176` | **0.80** | **0.62** |

---

## Milestone 3: Full-Model Sparse GPU Decoder Head-to-Head vs Immutable Milestone 1 Dense GPU

All artifacts run on **unmodified upstream `litert-lm==0.21.0`** (`Apple M4 Pro`, Dawn WebGPU-over-Metal, `prefer_activation_type: fp32`, `max_num_tokens=8192`, unchanged FP32 `2048×2048` vision encoder & embedder & tokenizer, isolated subprocess per run, zero GPU→CPU fallback).  
**Raw JSON reports:** `artifacts/milestone3_benchmark_results.json`, `artifacts/milestone3_cpu_compat.json`, `artifacts/m3_smoke_int8.json`, `artifacts/m3_smoke_int4.json`.

### 3A. GPU + GPU End-to-End Comparison (8K Context, FP32 Decoder Activations, Unchanged FP32 Vision)

| Artifact & Run | Size | Cache | Init (s) | Prefill 1,060 tok (tok/s) | Decoder TTFT (s) | Wall TTFT (s) | Out Tokens | Decode (tok/s) | Wall Total (s) | Peak Host RSS (GB) | Unified `phys_footprint` (GB) | XML Valid |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **M1 Dense GPU** — `play_icon` (cold) | 3.47 GB | cold | 3.409 | 729.8 | 1.476 | 6.487 | 242 | 42.18 | 18.781 | 4.04 | 7.36 | Yes |
| **M1 Dense GPU** — `play_icon` (warm) | 3.47 GB | warm | 0.160 | 730.9 | 1.474 | 6.470 | 242 | 42.30 | 13.470 | 2.29 | 7.01 | Yes |
| **M1 Dense GPU** — `bar_chart` (warm) | 3.47 GB | warm | 0.162 | 737.2 | 1.462 | 6.459 | 198 | 42.10 | 12.424 | 2.29 | 7.02 | Yes |
| **M1 Dense GPU** — `logo` (warm) | 3.47 GB | warm | 0.161 | 727.8 | 1.480 | 6.500 | 1,761 | 41.80 | 49.886 | 2.28 | 7.01 | Yes |
| M3 Sparse `int8_ch` (unfused BMM) — `play_icon` (warm) | 4.64 GB | warm | 0.203 | 2,178.4 | 0.505 | 5.633 | 222 | 54.52 | 11.052 | 2.24 | 6.39 | Yes (`#2563eb`) |
| M3 Sparse `int4_b128` (unfused BMM) — `play_icon` (warm) | 3.50 GB | warm | 0.140 | 2,250.3 | 0.489 | 5.463 | 242 | 55.58 | 11.082 | 2.24 | 6.38 | Yes |
| **M3 Sparse `int8_ch-sdpa`** — `play_icon` (cold) | 4.64 GB | cold | 4.959 | 3,889.9 | 0.277 | 5.348 | 222 | **200.91** | 14.565 | 5.17 | 5.60 | **Yes** (`#2563eb`) |
| **M3 Sparse `int8_ch-sdpa`** — `play_icon` (warm) | 4.64 GB | warm | **0.164** | **3,957.7** | **0.273** | **5.282** | 222 | **202.84** | **7.724** | **2.25** | **5.23** | **Yes** (`#2563eb`) |
| **M3 Sparse `int8_ch-sdpa`** — `bar_chart` (warm) | 4.64 GB | warm | **0.164** | **3,928.7** | **0.275** | **5.292** | 197 | **200.94** | **7.592** | **2.25** | **5.24** | **Yes** |
| **M3 Sparse `int8_ch-sdpa`** — `logo` (warm) | 4.64 GB | warm | **0.164** | **3,922.1** | **0.276** | **5.283** | 1,639 | **188.97** | **15.269** | **2.24** | **5.23** | **Yes** (3,782 B) |
| **M3 Sparse `int4_b32-sdpa`** — `play_icon` (cold) | 3.72 GB | cold | 1.133 | 3,997.1 | 0.270 | 5.293 | 242 | **211.60** | 9.061 | 4.29 | 5.85 | **Yes** |
| **M3 Sparse `int4_b32-sdpa`** — `play_icon` (warm) | 3.72 GB | warm | **0.157** | **3,971.0** | **0.272** | **5.286** | 242 | **209.99** | **7.772** | **2.24** | **5.23** | **Yes** |
| **M3 Sparse `int4_b32-sdpa`** — `bar_chart` (warm) | 3.72 GB | warm | **0.156** | **3,997.8** | **0.270** | **5.278** | 200 | **211.24** | **7.531** | **2.24** | **5.24** | **Yes** |
| **M3 Sparse `int4_b32-sdpa`** — `logo` (warm) | 3.72 GB | warm | **0.155** | **3,988.1** | **0.271** | **5.273** | 1,911 | **193.60** | **16.440** | **2.24** | **5.23** | **Yes** (4,378 B) |
| **M3 Sparse `int4_b128-sdpa`** — `play_icon` (cold) | 3.49 GB | cold | 2.934 | 3,996.0 | 0.270 | 5.335 | 242 | **206.27** | 12.752 | 4.08 | 5.64 | **Yes** |
| **M3 Sparse `int4_b128-sdpa`** — `play_icon` (warm) | 3.49 GB | warm | **0.146** | **3,979.1** | **0.271** | **5.319** | 242 | **206.26** | **7.801** | **2.25** | **5.23** | **Yes** |
| **M3 Sparse `int4_b128-sdpa`** — `bar_chart` (warm) | 3.49 GB | warm | **0.146** | **3,973.1** | **0.272** | **5.321** | 198 | **205.26** | **7.575** | **2.24** | **5.23** | **Yes** |
| **M3 Sparse `int4_b128-sdpa`** — `logo` (warm) | 3.49 GB | warm | **0.144** | **3,945.5** | **0.274** | **5.339** | 1,765 | **188.71** | **15.983** | **2.24** | **5.23** | **Yes** (4,036 B) |

### 3B. CPU Compatibility Check (CPU 10 threads, `play_icon.png`)

| Artifact | Prefill (tok/s) | Decoder TTFT (s) | Decode (tok/s) | Wall Total (s) | Peak Host RSS (GB) | Unified `phys_footprint` (GB) | XML Valid |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Original `mlboydaisuke` Dense INT4-b128 (10t) | 373.7 | 2.872 | 28.09 | 19.665 | 10.86 | — | Yes |
| **M3 Sparse `int8_ch-sdpa` (10t, warm)** | **3,681.6** (`9.9×`) | **0.300** | **83.80** (`3.0×`) | **10.375** | 9.84 | 5.60 | **Yes** (`#2563eb`) |
| **M3 Sparse `int4_b128-sdpa` (10t, warm)** | **2,280.0** (`6.1×`) | **0.478** | **77.90** (`2.8×`) | **11.818** | 7.96 | **4.79** | **Yes** |

> **Milestone 3 Key Findings:**
> 1. **Fused SDPA + Sparse MoE unlocks a `4.8×–5.0×` GPU decode speedup and `5.4×–5.5×` GPU prefill speedup over Milestone 1 Dense GPU** (and **`7.2×–7.5×` decode / `10.4×–10.5×` prefill** over the original CPU artifact), while cutting unified memory `phys_footprint` by **1.78 GB** (`7.01 → 5.23 GB`).
> 2. **Exact mathematical equivalence of fused SDPA:** Both `int8_ch-sdpa` and `int4_b128-sdpa` produced **100% byte-identical SVGs** to their unfused `bmm_4d` counterparts (`int8_ch` and `int4_b128`) on `play_icon.png` while running **3.7× faster in decode** (`55 → 203–208 tok/s`).
> 3. **Remaining TTFT bottleneck isolated for Milestone 4:** Decoder prefill now takes only **`0.27 s`**, leaving the unchanged FP32 `2048×2048` vision encoder (`~5.0 s`) responsible for **95% of TTFT** and **33% of total `logo` wall time**.

---

## Milestone 4: Standalone `841 MB` FP16 `2048 × 2048` DeepEncoder Vision Optimization

### 4A. Non-Decoder TTFT Breakdown & Stage-Level GPU Profiling

Measured on Apple M4 Pro (`ai-edge-litert==2.4.1` Metal GPU, `baidu/Unlimited-SVG` Layer weights, `play_icon.png` `2048×2048`).  
**Raw JSON reports:** `artifacts/milestone4_stage_profile.json`, `artifacts/milestone4_stage_ablation.json`, `artifacts/milestone4_dawn_vision_sweep.json`.

- **Host preprocessing & transfers (negligible, ~1% of TTFT):** PIL open (`5.4 ms`) + `2048×2048` bicubic pad (`14.4 ms`) + PNG encode (`26.5 ms`) = `~46 ms`; GPU H2D (`5.4 ms`) + D2H (`0.7 ms`) = `6.1 ms`. Raw BMP vs PNG bytes in `litert-lm` (`5.15 s` vs `5.06 s`) confirmed `StbImagePreprocessor` PNG decoding is not a bottleneck.
- **Vision neural compute (~99% of non-decoder TTFT):**

| DeepEncoder Stage | FP32 Size (MB) | FP16w Size (MB) | FP16w + FP32c Latency | FP16w + FP32c Cos | FP16w + FP16c Latency | FP16w + FP16c Cos | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `sam_patch` (128×128 + pos embed) | 52.70 | 26.35* | 11.02 ms | `1.000000` | **5.77 ms** | `0.999995` | *50.33→25.17 MB after FP16 `DEQUANTIZE` pass |
| `sam_local` (1 of 8 window-14 blocks) | 28.47 | 14.32 | 70.66 ms (`565 ms ×8`) | `1.000000` | **51.16 ms** (`409 ms ×8`) | `0.999357` | Rank-4 window partition; 100% GPU |
| `sam_global` (1 of 4 128×128 blocks, untiled) | 36.78 | 22.63 | 1,083.6 ms (`4,335 ms ×4`) | `1.000000` | 636.0 ms (`2,544 ms ×4`) | **0.95709** (collapse!) | **85% of vision compute!** `K=16,384` FP16 `P@V` error |
| `sam_global` (**K-tiled `pv_tiles=64`**, 1 of 4) | — | 22.65 | — | `1.000000` | **~630 ms** (`ch4_t64`) | **0.999985** (`P@V` op) | **55× lower `P@V` error** + prevents 6.44 GB Dawn OOM! |
| `sam_neck_down` (neck + 4× conv) | 26.76 | 13.39 | 9.24 ms | `1.000000` | **7.85 ms** | `0.999941` | 100% GPU |
| `clip24_sdpa` (24 blocks, `odml.sdpa`) | 1,213.5 | 609.54 | 214.13 ms | `1.000000` | **132.23 ms** | `0.998541` | `1.62×` faster in FP16 compute; 100% GPU |
| `projector` (`2048 → 1280`) | 10.49 | 5.25 | 1.15 ms | `1.000000` | **1.00 ms** | `0.999974` | 100% GPU |
| `vision_adapter_gpu` (`1024 → 1057`) | 0.17 | 0.17 | **0.68 ms** | `1.000000` | 0.77 ms | `1.000000` | Eliminated `BROADCAST_TO` CPU fallback |
| **Full Vision Encoder (`ch4_t64_sdpa1_dfs1`)** | **1,678.59** | **841.25** (`2.00×`) | **5.43 s** (in `litert-lm`) | **`0.999999`** | **3.20 s** (`1.58×` vs M3) | **`0.9933`** (vs `0.894` untiled) | Zero NaNs/Infs, 100% GPU, `3.70 GB` total `phys_footprint` |

### 4B. Expanded 8-Fixture End-to-End Evaluation (Immutable M3 Baseline vs M4 Standalone 8K)

All runs execute in isolated subprocesses on **unmodified `litert-lm==0.21.0`** (Apple M4 Pro GPU + GPU, `max_num_tokens=8192`, `max_output_tokens=7000`, `prefer_activation_type: fp32` on decoder, `fp16` on M4 vision encoder, **36/36 valid XML, 0 GPU→CPU fallback, 0 repetition loops**).  
**Raw JSON report:** `artifacts/milestone4_expanded_eval.json` (SVGs in `artifacts/milestone4_svgs/`, Chrome renders in `artifacts/milestone4_renders/`).

| Profile | Artifact Size | Cold Init | Warm Init | Mean Warm Vision | Mean Prefill (tok/s) | Decode (`play_icon` / `logo` / `photo`) | Warm `phys_footprint` | Peak Host RSS | Strict XML | Flowchart / Line-Chart Text Recall | Mean 8-Fix SSIM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| **M3 Baseline `int8_ch`** (FP32 vis `1.68 GB`) | 4.638 GB | 4.95 s | 0.14 s | 5.07 s | 3,919 | 202.0 / 188.6 / 165.1 | 5.23 GB | 2.24 GB | 8 / 8 | **100% / 100%** | 0.7476 |
| **M4 Standalone `int8_ch`** (`841 MB` vis) | **3.801 GB** | 3.28 s | 0.13 s | **3.21 s** (`1.58×`) | 3,910 | 202.8 / 189.4 / 168.0 | **3.72 GB** (`−1.51 GB`) | **1.40 GB** | **8 / 8** | **100% / 100%** | **0.7477** |
| **M4 Standalone `int4_b32`** (`841 MB` vis) | **2.884 GB** | **1.07 s** | **0.11 s** | **3.21 s** (`1.58×`) | **3,977** | **209.6 / 192.6 / 168.1** | **3.71 GB** (`−1.52 GB`) | **1.39 GB** | **8 / 8** | **100% / 100%** | **0.7515** |
| **M4 Standalone `int4_b128`** (`841 MB` vis) | **2.657 GB** | **0.94 s** | **0.11 s** | **3.20 s** (`1.58×`) | **4,020** | 206.9 / 193.6 / 167.2 | **3.71 GB** (`−1.52 GB`) | **1.39 GB** | **8 / 8** | **100% / 100%** | 0.7357* |

*\*`int4_b128` drops on `gradient_badge.png` (SSIM `0.8631` vs `0.9609` for `int4_b32` and `0.9679` for `int8_ch`); `int4_b32` is the recommended compact profile.*

Per-fixture SSIM (PSNR dB) across all 8 fixtures (warm runs):
- `play_icon.png` (icon): M3 `0.9637 (20.7)` | M4 `int8_ch` `0.9637 (20.7)` | M4 `int4_b32` **`0.9943 (34.0)`** | M4 `int4_b128` `0.9854 (28.6)`
- `bar_chart.png` (simple chart): M3 `0.8424 (12.4)` | M4 `int8_ch` `0.8426 (12.4)` | M4 `int4_b32` `0.8503 (12.5)` | M4 `int4_b128` `0.8507 (12.5)`
- `unlimited_svg_logo.png` (logo): M3 `0.5844 (8.7)` | M4 `int8_ch` `0.5837 (8.7)` | M4 `int4_b32` `0.5837 (8.7)` | M4 `int4_b128` `0.5839 (8.7)`
- `gradient_badge.png` (gradients): M3 `0.9680 (28.0)` | M4 `int8_ch` **`0.9679 (27.8)`** | M4 `int4_b32` `0.9609 (27.1)` | M4 `int4_b128` `0.8631 (12.7)`
- `flowchart_diagram.png` (diagram + small text): M3 `0.7446 (13.4)` | M4 `int8_ch` `0.7420 (13.3)` | M4 `int4_b32` `0.7447 (13.4)` | M4 `int4_b128` `0.7446 (13.4)` (all `7/7 = 100%` text recall)
- `annotated_line_chart.png` (chart + small text): M3 `0.8089 (18.6)` | M4 `int8_ch` `0.8085 (18.6)` | M4 `int4_b32` `0.8078 (18.3)` | M4 `int4_b128` `0.8064 (18.3)` (all `11/11 = 100%` text recall)
- `complex_illustration.png` (complex scene): M3 `0.5085 (5.3)` | M4 `int8_ch` `0.5087 (5.3)` | M4 `int4_b32` `0.5087 (5.3)` | M4 `int4_b128` `0.5069 (5.3)`
- `natural_photo_scene.png` (photo texture, 4,287–4,977 tok): M3 `0.5600 (6.9)` | M4 `int8_ch` **`0.5648 (6.9)`** | M4 `int4_b32` `0.5620 (6.9)` | M4 `int4_b128` `0.5448 (6.7)`

---

## Head-to-Head Comparison: LiteRT-LM vs MLX vs Chrome WebGPU ONNX (Apple M4 Pro)

Identical hardware (Apple M4 Pro, 48 GB unified memory, macOS 27.3), identical 5 fixtures (`play_icon.png`, `bar_chart.png`, `unlimited_svg_logo.png`, `gradient_badge.png`, `flowchart_diagram.png`), greedy decoding (`temperature=0.0`, `max_output_tokens=7000`), identical `2048×2048` preprocessing. MLX's SHA-256 embedding cache (`cached_key`) was cleared before every timed run so vision encoding always executed.  
**Raw JSON reports:** `artifacts/milestone4_expanded_eval.json`, `artifacts/bench_mlx_results.json`, `artifacts/bench_onnx_webgpu_scored.json`.

| Engine & Precision | Runtime | Disk Size | Cold Init | Warm Vision | Warm Wall TTFT | Warm Decode (`play_icon` / `logo`) | Warm `logo` Wall | Unified `phys_footprint` | Host RSS | Strict XML | Mean 5-Fix SSIM |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **LiteRT-LM M4 `int4_b32`** | `litert-lm==0.21.0` (Dawn/Metal) | **2.884 GB** | 1.07 s | 3.20 s | 3.47 s | **209.6 / 192.6 tok/s** | 14.38 s | **3.71 GB** | **1.39 GB** | **5 / 5** | **0.8268** |
| **LiteRT-LM M4 `int8_ch`** | `litert-lm==0.21.0` (Dawn/Metal) | 3.801 GB | 3.28 s | 3.20 s | 3.47 s | **202.8 / 189.4 tok/s** | 13.37 s | **3.72 GB** | **1.40 GB** | **5 / 5** | 0.8200 |
| **MLX Q8** (`unlimited-svg-mlx`*) | `mlx==0.32.5` + `mlx-vlm==0.8.1` | 3.557 GB | **0.35 s** | **1.54 s** | **1.72 s** | **289.5 / 268.6 tok/s** | **8.4 s** | 4.62–4.85 GB (`mlx_pk 4.72`) | 1.24 GB | **5 / 5** | **0.8271** |
| **MLX BF16** (`baidu` native*) | `mlx==0.32.5` + `mlx-vlm==0.8.1` | 6.673 GB | 0.48 s | **1.47 s** | **1.65 s** | 194.6 / 187.6 tok/s | 11.7 s | 7.25–7.45 GB (`mlx_pk 7.61`) | 1.38 GB | **5 / 5** | 0.8203 |
| **Chrome WebGPU ONNX** (`linoyts` `q4f16`) | Chrome Metal WebGPU + `@huggingface/transformers@4.3.2` | **2.503 GB** | 2.32 s | ~3.45 s† | 3.45–3.54 s | 83.8 / 75.7 tok/s | 27.14 s | 8.24 GB (7 Chrome procs) | 6.47 GB | 4 / 5‡ | 0.8238 |

*\*`unlimited-svg-mlx` uses Anionex's custom Metal Cauchy-Schwarz screened `GreedyHead` kernel (skipping ~95% of `lm_head` rows during greedy decode) + BF16 activations + native Metal FlashAttention with 4D additive bias (`mx.fast.scaled_dot_product_attention`). Cold MLX Q8 first-run Metal JIT adds `+1.47 s` vision / `+0.62 s` prefill (`vis=3.01 s`, `dec_ttft=0.80 s`).*  
*†Transformers.js `generate()` combines vision encode + decoder prefill into `wall_ttft_s`.*  
*‡ONNX `q4f16` emitted an invalid XML mismatched tag on `flowchart_diagram.png` line 41 (leniently rasterized by Chrome at SSIM `0.7478`, `100%` text recall).*

---

## Milestone 5: 8K vs 16K vs 32K Long-Context Sparse GPU Scaling

Controlled comparison across identical standalone `841 MB` FP16 vision encoder, unmodified `litert-lm==0.21.0` GPU + GPU, isolated subprocess per run, zero GPU→CPU fallback across all **30/30 runs**.  
**Raw JSON report:** `artifacts/milestone5_long_context_eval.json` (SVGs in `artifacts/milestone5_svgs/`, renders in `artifacts/milestone5_renders/`).

| Profile | Context (Max Out) | Disk Size | Warm Init | Warm Vision | Warm Prefill (`play_icon`) | Warm Decode (`play_icon` / `logo` / `photo` / `infographic`) | `dense_infographic.png` Out Tok | `dense_infographic` Valid XML | Warm Unified `phys_footprint` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **M4 8K `int8_ch`** | 8,192 (7,000) | 3.801 GB | 0.14 s | 3.25 s | 3,631–3,993 t/s | 198.1 / 189.2 / 166.4 / 152.2 t/s | 6,547 / 7,000 | Yes (SSIM `0.3305`) | **3.70 GB** |
| **M5 16K `int8_ch`** | 16,384 (15,000) | 3.805 GB | 0.14 s | 3.25 s | 3,417–3,719 t/s | 199.9 / 182.4 / 165.9 / 151.3 t/s | 6,547 / 15,000 | Yes (SSIM `0.3305`) | **5.14 GB** |
| **M5 32K `int8_ch`** | 32,768 (30,000) | 3.813 GB | 0.15 s | 3.25 s | 3,083–3,183 t/s | 198.1 / 175.9 / 159.7 / 150.7 t/s | 6,547 / 30,000 | Yes (SSIM `0.3305`) | **8.02 GB** |
| **M4 8K `int4_b32`** | 8,192 (7,000) | 2.884 GB | 0.13 s | 3.24 s | 3,944–3,999 t/s | 204.7 / 190.4 / 164.7 / 152.8 t/s | **7,000 / 7,000 (CAP!)** | **No (truncated!)** | **3.70 GB** |
| **M5 16K `int4_b32`** | 16,384 (15,000) | 2.888 GB | 0.13 s | 3.21 s | 3,701–3,738 t/s | 203.6 / 191.5 / 164.5 / 150.1 t/s | **7,350 / 15,000** (`8,410` tot) | **Yes** (SSIM `0.3350`) | **5.14 GB** |
| **M5 32K `int4_b32`** | 32,768 (30,000) | 2.896 GB | 0.14 s | 3.23 s | 3,051–3,300 t/s | **205.8** / 187.4 / 165.1 / **150.9 t/s** | **7,350 / 30,000** (`8,410` tot) | **Yes** (SSIM `0.3350`) | **8.02 GB** |

> **Milestone 5 Key Findings:**
> 1. **Zero throughput penalty from 8K → 32K decode:** Fused `odml.sdpa_transposed` skips unused KV slots, sustaining **`198–206 tok/s`** (`play_icon`) and **`150.7–150.9 tok/s`** (7K-token `dense_infographic`) identically from 8K up to 32K.
> 2. **Exact mathematical invariance across context ceilings:** All non-truncated fixtures produce **identical token counts and identical SSIM** across 8K, 16K, and 32K (`222 / 1665 / 4338 / 6547` for `int8_ch`; `242 / 1881 / 4977` for `int4_b32`).
> 3. **Verified >8K unlock:** `dense_infographic.png` hits the 8K `7,000`-token output cap on `m4_8k_int4b32` (truncated invalid XML), whereas both `m5_16k_int4b32` and `m5_32k_int4b32` finish cleanly at **`7,350` output tokens (`8,410` total tokens)** with valid XML.
> 4. **Linear KV-cache unified memory scaling:** `3.70 GB` (8K) → `5.14 GB` (16K, `+1.44 GB`) → `8.02 GB` (32K, `+2.88 GB`), with negligible disk size overhead (`+4.2 MB` / `+12.6 MB` for inline FP32 NeoX RoPE tables).

---

## Milestone 6: Release-Readiness & Cross-Platform Validation

### 6A. Official 50-Image `ernie-research/Unlimited-SVG-Bench` Evaluation (All 15 Categories, MIT)

Stratified 50-image subset across all 15 categories of [`ernie-research/Unlimited-SVG-Bench`](https://huggingface.co/datasets/ernie-research/Unlimited-SVG-Bench) (`rev 7e733a76`, SHA-256 verified manifest in `artifacts/unlimited_svg_bench_50/manifest.json`), warm resident `lm.Engine` on unmodified `litert-lm==0.21.0` (Apple M4 Pro GPU+GPU, `ctx=8192`, `max_output_tokens=7000`, `0/100` GPU→CPU fallback, `0/100` repetition loops).  
**Raw JSON report:** `artifacts/milestone6_50img_benchmark.json` (SVGs in `artifacts/milestone6_50img_svgs/`, Chrome renders in `artifacts/milestone6_50img_renders/`).

| Profile | Size | Cold Init | Valid XML (Non-Capped) | Valid All-50 | 8K Capped | Repetitive | GPU→CPU Fallback | Mean Vision | Mean Dec TTFT | Mean Prefill | Mean Decode | Mean Valid SSIM / PSNR | Valid PSNR Score (`/25`) | All-50 PSNR Score (`/25`) | Unified `phys_footprint` |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: |
| **`m4-8k-int4_b32`** *(Default)* | **2.884 GB** | **1.096 s** | **20 / 21 (`95.2%`)** | 20 / 50 | 29 / 50 | **0** | **No** | 3.185 s | 0.264 s | **4,114.9 t/s** | **167.66 t/s** | **0.6291** / 14.34 dB | 10.14 | 4.06 | `3.867–4.309 GB` |
| **`m4-8k-int8_ch`** *(High-Prec)* | 3.801 GB | 4.900 s | **21 / 21 (`100.0%`)** | 21 / 50 | 29 / 50 | **0** | **No** | 3.183 s | 0.268 s | 4,041.2 t/s | 162.10 t/s | 0.6251 / **14.55 dB** | **10.32** | **4.33** | `3.601–4.036 GB` |

#### Per-Category Breakdown (15 Categories, 50 Images)

| Category (N) | `int4_b32` Valid / Cap | `int4_b32` Mean Tok | `int4_b32` Valid SSIM / PSNR | `int8_ch` Valid / Cap | `int8_ch` Mean Tok | `int8_ch` Valid SSIM / PSNR |
| :--- | :---: | ---: | :---: | :---: | ---: | :---: |
| `wordart` (2) | **2/2** (`0` cap) | 881.5 | **0.9653** / **24.17 dB** | **2/2** (`0` cap) | 902.0 | 0.9622 / 22.42 dB |
| `product` (3) | **3/3** (`0` cap) | 5,162.0 | 0.8511 / 18.73 dB | 2/3 (`1` cap) | 5,390.0 | **0.8846** / **21.27 dB** |
| `figure` (3) | **3/3** (`0` cap) | 2,105.3 | **0.6402** / 16.85 dB | **3/3** (`0` cap) | 2,143.0 | 0.6390 / **16.96 dB** |
| `infographic` (5) | **5/5** (`0` cap) | 2,735.0 | 0.5347 / 13.29 dB | **5/5** (`0` cap) | 2,860.4 | **0.5399** / **13.32 dB** |
| `text` (3) | **3/3** (`0` cap) | 2,437.0 | 0.5286 / 10.73 dB | **3/3** (`0` cap) | 2,427.0 | **0.5854** / **13.60 dB** |
| `icon` (2) | 1/2 (`0` cap)* | 3,324.5 | 0.2991 / 6.11 dB | **2/2** (`0` cap) | 2,760.5 | **0.5286** / **8.84 dB** |
| `design` (2) | 1/2 (`1` cap) | 5,659.5 | 0.2408 / 3.58 dB | 1/2 (`1` cap) | 5,188.5 | 0.2371 / 3.59 dB |
| `vehicle` (2) | 1/2 (`1` cap) | 6,957.0 | 0.5052 / 9.67 dB | 1/2 (`1` cap) | 6,819.5 | 0.4961 / 9.68 dB |
| `face` (4) | 1/4 (`3` cap) | 6,772.2 | **0.8731** / 13.74 dB | 1/4 (`3` cap) | 6,547.2 | 0.8243 / **22.42 dB** |
| `nature` (4) | 0/4 (`4` cap) | 7,000.0 | — | 1/4 (`3` cap) | 6,844.8 | 0.4450 / 6.43 dB |
| `animal` (3), `anime` (3), `art` (4), `building` (5), `scene` (5) | 0/20 (`20` cap) | 7,000.0 | *(needs 16K/32K)* | 0/20 (`20` cap) | 7,000.0 | *(needs 16K/32K)* |

*\*`icon-004` on `int4_b32` emitted a single mismatched XML closing tag on line 73 (`1,585` tokens); `int8_ch` generated valid XML (`1,514` tokens).*

### 6B. Genuinely Long >10K & >18K Output-Token 32K Validation (`artifacts/milestone6_long32k_10k_report.json`)

| Image (`Unlimited-SVG-Bench`) | Profile | Output / Cap | Total Tok | Avg Decode | Windowed Speed (`2K→10K→18K`) | Strict XML | Rendered SSIM / PSNR | Unified `phys_footprint` |
| :--- | :--- | :---: | ---: | ---: | :---: | :---: | :---: | ---: |
| `scene-052.jpg` | `m4-8k-int4_b32` | 7,000 / 7,000 (**CAP**) | 8,060 | 145.6 t/s | — | No | — | 3.70 GB |
| `scene-052.jpg` | `m5-16k-int4_b32` | **10,188 / 15,000** | **11,248** | **134.8 t/s** | `188 → 106` t/s | **Yes** | `0.4046` / `16.0 dB` | 5.74 GB |
| `scene-052.jpg` | `m5-32k-int4_b32` | **10,188 / 30,000** | **11,248** | **137.1 t/s** | `190 → 109` t/s | **Yes** | `0.4046` / `16.0 dB` | 8.02 GB |
| `scene-052.jpg` | `m5-32k-int8_ch` | **9,817 / 30,000** | **10,877** | **134.1 t/s** | `186 → 106` t/s | **Yes** | `0.4066` / `16.0 dB` | 8.25 GB |
| `anime-083.jpg` | `m4-8k-int4_b32` | 7,000 / 7,000 (**CAP**) | 8,060 | 147.8 t/s | — | No | — | 3.70 GB |
| `anime-083.jpg` | `m5-16k-int4_b32` | 15,000 / 15,000 (**CAP**) | 16,060 | 115.6 t/s | — | No | — | 5.14 GB |
| `anime-083.jpg` | **`m5-32k-int4_b32`** | **18,863 / 30,000** | **19,923** | **104.4 t/s** | **`190.1 → 107.0 → 74.1` t/s** | **Yes** (`0` rep) | `0.4316` / `12.6 dB` | **8.03 GB** (`+0.4 MB` drift) |
| `anime-083.jpg` | **`m5-32k-int8_ch`** | **18,410 / 30,000** | **19,470** | **103.7 t/s** | **`185.2 → 105.7 → 73.3` t/s** | **Yes** (`0` rep) | `0.4270` / `12.4 dB` | **8.26 GB** |

### 6C. Cross-Platform Live Execution Summary (iOS 27.3 Simulator & Chrome WebGPU)

| Platform & Runtime | Artifact | Init | Wall TTFT | Decode (`play_icon` / `logo`) | Memory Accounting | Strict XML | Rendered SSIM / PSNR | Raw Evidence |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | :--- |
| **iOS 27.3 Simulator (`iPad Pro M5`, `CLiteRTLM v0.21.0`, Metal GPU+GPU)** | Immutable `m4-8k-int4_b32` (`2.884 GB`) | 4.69 s cold / **1.18 s warm** | ~4.1 s | **68.19 t/s** warm (`2,949 t/s` prefill) | `0.22 GB` proc* (GPU in host `SimRenderServer`) | **Yes (`603` B)** | **`0.9943` / `34.02 dB`** | `artifacts/milestone6_ios_sim_results.json` |
| **iOS 27.3 Simulator (`CLiteRTLM v0.21.0`, CPU+CPU 6t)** | Immutable `m4-8k-int4_b32` (`2.884 GB`) | 0.34 s | ~10.6 s | 19.40 t/s (`460 t/s` prefill) | **4.10 GB** proc `phys_footprint` | **Yes (`551` B)** | `0.9551` / `18.34 dB` | `artifacts/milestone6_ios_sim_results.json` |
| **Chrome WebGPU (`@litert-lm/core@0.22.0-nightly`, GPU+GPU)** | Temp all-inline `m4-8k-int4_b32` (`2.884 GB`) | 7.74 s cold | **4.24 s** warm | **183.11 / 169.85 t/s** (`2.2×` ONNX!) | 11.60 GB (7 Chrome procs) | **Yes (`2/2`)** | **`0.9943`** / `0.5839` (`logo`) | `artifacts/milestone6_browser_warm_b32.json` |
| **Chrome WebGPU (`@litert-lm/core@0.22.0-nightly`, GPU+GPU)** | Temp all-inline `m4-8k-int4_b128` (`2.657 GB`) | 7.69 s cold | 4.35 s cold | **171.35 t/s** (`play_icon`) | 10.65 GB (7 Chrome procs) | **Yes (`603` B)** | exact `#2463eb` | `artifacts/milestone6_browser_full_allinline_probe.json` |



---

## Milestone 7: Complete 50-Image Long-Context Evaluation & Physical Hardware Benchmarks

### 7A. Complete 50-Image Official `Unlimited-SVG-Bench` Evaluation (`8K → 16K → 32K`, All 50 Images in Every Denominator)

All 29 images capped at 8K in Milestone 6 were re-evaluated on `m5-16k-{int4_b32,int8_ch}` (`max_out=15,000`), and any images still capped at 16K (`5` on `int4_b32`, `6` on `int8_ch`) were escalated to `m5-32k-{int4_b32,int8_ch}` (`max_out=30,000`) on Apple MacBook Pro M4 Pro GPU+GPU (`litert-lm==0.21.0`). **Failed and truncated outputs are never excluded from overall success-rate or quality denominators** (`SSIM = 0` and `PSNR score = 0` for invalid outputs in `All-50` averages).  
**Raw JSON report:** `artifacts/milestone7_50img_complete_benchmark.json`

| Quant Family & Context Tier | Disk Size | Context Mix (`8K/16K/32K`) | Valid XML (All 50) | Capped | Rep / Fallback | Mean Out Tok (Max) | Mean Vision | Mean Prefill | Mean Decode | **Mean SSIM (All 50)** | Mean SSIM (Valid) | Mean PSNR (Valid) | **PSNR Score `/25` (All 50)** | Peak `phys_footprint` |
| :--- | ---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `int4_b32` — **8K only** | 2.884 GB | `50 / 0 / 0` | 20 / 50 (`40.0%`) | 29 | **0 / No** | 5,430 (`7,000`) | 3.185 s | 4,114.9 t/s | 167.66 t/s | 0.2516 | 0.6291 | 14.34 dB | 4.06 | 4.31 GB |
| `int4_b32` — **Up to 16K** | 2.888 GB | `21 / 29 / 0` | **43 / 50 (`86.0%`)** | 5 | **0 / No** | 8,303 (`15,000`) | 3.201 s | 3,994.3 t/s | 152.26 t/s | **0.4325** | 0.5029 | 11.15 dB | **5.22** | 5.79 GB |
| **`int4_b32` — Up to 32K** | 2.896 GB | `21 / 24 / 5` | **47 / 50 (`94.0%`)** | **1** | **0 / No** | 8,763 (`30,000`) | 3.202 s | 3,934.8 t/s | **150.91 t/s** | **0.4514** | 0.4802 | 10.71 dB | **5.28** | 8.53 GB |
| `int8_ch` — **8K only** | 3.801 GB | `50 / 0 / 0` | 21 / 50 (`42.0%`) | 29 | **0 / No** | 5,382 (`7,000`) | 3.183 s | 4,041.2 t/s | 162.10 t/s | 0.2625 | 0.6251 | 14.55 dB | 4.33 | 4.04 GB |
| `int8_ch` — **Up to 16K** | 3.805 GB | `21 / 29 / 0` | **44 / 50 (`88.0%`)** | 6 | **0 / No** | 7,868 (`15,000`) | 3.187 s | 3,872.2 t/s | 150.02 t/s | **0.4502** | 0.5115 | 11.34 dB | **5.44** | 5.50 GB |
| **`int8_ch` — Up to 32K** | 3.813 GB | `21 / 23 / 6` | **49 / 50 (`98.0%`)** | **0** | **0 / No** | 8,400 (`23,210`) | 3.187 s | 3,817.6 t/s | **148.42 t/s** | **0.4827** | **0.4925** | **10.89 dB** | **5.56** | **8.25 GB** |

#### Per-Category Complete 50-Image Breakdown (`Up to 32K`, All 15 Categories)

| Category (N) | `int4_b32` Valid / Cap | `int4_b32` Mean / Max Tok | `int4_b32` SSIM (All / Val) | `int8_ch` Valid / Cap | `int8_ch` Mean / Max Tok | `int8_ch` SSIM (All / Val) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `wordart` (2) | **2/2** (`0`) | 882 / 962 | **0.9653** / **0.9653** | **2/2** (`0`) | 902 / 921 | 0.9622 / 0.9622 |
| `product` (3) | **3/3** (`0`) | 5,162 / 6,953 | **0.8511** / **0.8511** | **3/3** (`0`) | 5,437 / 7,142 | 0.8399 / 0.8399 |
| `figure` (3) | **3/3** (`0`) | 2,105 / 3,468 | **0.6402** / **0.6402** | **3/3** (`0`) | 2,143 / 3,503 | 0.6390 / 0.6390 |
| `face` (4) | **4/4** (`0`) | 9,947 / 14,414 | **0.5888** / **0.5888** | **4/4** (`0`) | 9,356 / 14,294 | 0.5777 / 0.5777 |
| `text` (3) | **3/3** (`0`) | 2,437 / 3,258 | 0.5286 / 0.5286 | **3/3** (`0`) | 2,427 / 3,337 | **0.5854** / **0.5854** |
| `infographic` (5) | **5/5** (`0`) | 2,735 / 3,965 | 0.5347 / 0.5347 | **5/5** (`0`) | 2,860 / 3,560 | **0.5399** / **0.5399** |
| `icon` (2) | 1/2 (`0`)* | 3,325 / 5,064 | 0.1495 / 0.2991 | **2/2** (`0`) | 2,761 / 4,007 | **0.5286** / **0.5286** |
| `art` (4) | 3/4 (`1`)* | 18,248 / 30,000 | 0.2938 / 0.3917 | **4/4** (`0`) | 16,665 / 19,912 | **0.4291** / **0.4291** |
| `vehicle` (2) | **2/2** (`0`) | 8,446 / 9,977 | **0.4103** / **0.4103** | **2/2** (`0`) | 8,285 / 9,930 | 0.4102 / 0.4102 |
| `nature` (4) | 3/4 (`0`)* | 12,068 / 16,389 | 0.2779 / 0.3705 | **4/4** (`0`) | 11,720 / 19,732 | **0.3830** / **0.3830** |
| `anime` (3) | **3/3** (`0`) | 11,171 / 13,701 | 0.3711 / 0.3711 | **3/3** (`0`) | 9,551 / 10,381 | **0.3724** / **0.3724** |
| `animal` (3) | **3/3** (`0`) | 13,048 / 14,461 | **0.3538** / **0.3538** | **3/3** (`0`) | 12,401 / 13,882 | 0.3493 / 0.3493 |
| `scene` (5) | **5/5** (`0`) | 12,550 / 20,127 | **0.3472** / 0.3472 | 4/5 (`0`)* | 13,493 / 23,210 | 0.2926 / **0.3657** |
| `building` (5) | **5/5** (`0`) | 12,409 / 14,035 | 0.3280 / 0.3280 | **5/5** (`0`) | 11,143 / 14,230 | **0.3326** / **0.3326** |
| `design` (2) | **2/2** (`0`) | 5,768 / 7,217 | **0.2969** / **0.2969** | **2/2** (`0`) | 5,896 / 8,414 | 0.2940 / 0.2940 |

*\*Non-valid items (all non-repetitive): `int4_b32` had `art-001` (hit 30K cap), `icon-004` (XML tag mismatch at 1,585 tok), and `nature-016` (XML tag mismatch at 8,715 tok); `int8_ch` had only `scene-001` (XML tag mismatch at 23,210 tok) and `0/50` capped images.*

### 7B. Physical Cross-Platform Hardware Validation Matrix (Strictly Physical Devices Only, `play_icon.png`)

| Physical Device | SoC / GPU / RAM / OS | Official Runtime | Artifact (`<= 96 MiB` buf for Mobile/Web) | Backend | Init | 2048×2048 Vision | Prefill (`1,060` tok) | Decode | Memory | Fallback | Valid XML & SSIM (`play_icon`) |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | :---: | :--- |
| **MacBook Pro M4 Pro** | Apple M4 Pro · 48 GB · macOS 27.3 | `litert-lm==0.21.0` | `m7-mobile-4k-int4_b32` (`2.734 GB`) | **Metal GPU** | 1.08 s cold | **3.11–3.23 s** | **4,136–4,191 t/s** | **202.4–224.1 t/s** | **3.24–3.27 GB** `phys` | **0** | **5/5 valid**, `SSIM = 0.9919` (`play_icon`) |
| **MacBook Pro M4 Pro** | Apple M4 Pro · 48 GB · macOS 27.3 | `litert-lm==0.21.0` | `m5-16k-int4_b32` / `int8_ch` | **Metal GPU** | 0.13–0.14 s warm | 3.21–3.25 s | ~4,000 t/s | **203.6 / 199.9 t/s** | `5.14–5.79 GB` `phys` | **0** | **`43/50` / `44/50` (86–88%)** @ 16K |
| **MacBook Pro M4 Pro** | Apple M4 Pro · 48 GB · macOS 27.3 | `@litert-lm/core@0.22.0-nightly` | `m7-browser-8k-int4_b32` (`2.736 GB`) | **Chrome WebGPU** | 8.53 s cold | ~4.1 s | — | **179.9 t/s** (`189.5` demo) | **10.67 GB** (7 Chrome procs) | **0** | **Valid**, **`SSIM = 0.9919`** (`32.29 dB`) |
| **MacBook Pro M4 Pro** | Apple M4 Pro · 48 GB · macOS 27.3 | `@litert-lm/core@0.22.0-nightly` | `m7-browser-4k-int4_b32` (`2.734 GB`) | **Chrome WebGPU** | 8.15 s cold | ~4.0 s | — | **193.1 t/s** | **9.99 GB** (`−1.61 GB` vs M6) | **0** | **Valid**, **`SSIM = 0.9919`** (`32.29 dB`) |
| **MacBook Pro M4 Pro** | Apple M4 Pro · 48 GB · macOS 27.3 | `@litert-lm/core@0.22.0-nightly` | `m7-browser-4k-int4_b128` (`2.507 GB`) | **Chrome WebGPU** | 7.64 s cold | ~4.0 s | — | **181.2 t/s** | **9.05 GB** (`−2.55 GB` vs M6) | **0** | **Valid**, `SSIM = 0.9867` (`29.28 dB`) |
| **iPhone 15** (`iPhone15,4`) | Apple A16 Bionic · 5.55 GiB (`4,086 MiB` cap) · iOS 27.3 | `CLiteRTLM v0.21.0` | `m7-mobile-4k-int4_b32` (`2.734 GB`) | **Metal GPU** (`residency=false`) | **0.72 s** warm | ~33 s | **323.6 / 271.4 t/s** | **11.63 / 4.06 t/s** | **`2,327–2,328 MiB`** `phys` (`1,768 MiB` free) | **0** | **2/2 valid**, byte-identical, **`SSIM = 0.9935`** |
| **iQOO Z10R** (`I2410`) | MediaTek MT6878 Dimensity 7400 · 7.27 GiB · Android 16 | `litertlm-android:0.21.0` | `m7-mobile-4k-int4_b32` (`2.734 GB`) | **CPU (4t)** | **1.34 s** | 137.1 / 135.7 s | 51.5 / 53.2 t/s | **13.28 / 13.69 t/s** | `VmHWM 3.46 GiB` | N/A | **2/2 valid**, byte-identical, **`SSIM = 0.9921`** |
| **iQOO Z10R** (`I2410`) | MediaTek MT6878 · **ARM Mali-G615 MC2** · Android 16 | `litertlm-android:0.21.0` | `m7-mobile-4k-int4_b32` (`2.734 GB`) | **Mali-G615 GPU (`OpenCL`)** | 30.56 s cold / **6.84 s warm** | **86.6 / 84.3 s** (**79.7 s warm**) | **236.9 / 243.6 t/s** (`4.6×` CPU) | **11.60 / 12.58 t/s** (`12.26` warm) | `VmHWM 2.24 GiB` + **`4.47 GiB` GPU** | **0** (`711/711` + `684/684` + `6555/6555` → `LITERT_CL`) | **3/3 valid**, **`SSIM = 0.9845`** (iter 2) / `0.9575` (warm) |
| **OnePlus Pad Lite** (`OPD2481`) | MediaTek MT6789 Helio G100 · 7.50 GiB · Android 16 | `litertlm-android:0.21.0` | `m7-mobile-4k-int4_b32` (`2.734 GB`) | **CPU (6t)** | **1.64 s** | 227.4 / 227.1 s | 42.5 / 42.3 t/s | **8.29 / 8.34 t/s** | `VmHWM 4.46 GiB` | N/A | **2/2 valid**, byte-identical, **`SSIM = 0.9921`** |
| **OnePlus Pad Lite** (`OPD2481`) | MediaTek MT6789 · **ARM Mali-G57 MC2** · Android 16 | `litertlm-android:0.21.0` | `m7-mobile-4k-int4_b32` (`2.734 GB`) | **Mali-G57 GPU (`OpenCL`)** | 59.47 s cold | **184.8 / 181.1 s** | **75.4 / 76.4 t/s** (`1.8×` CPU) | **8.33 / 8.28 t/s** | `VmHWM 2.37 GiB` + **`4.39 GiB` GPU** | **0** (`711/711` + `684/684` → `LITERT_CL`) | **2/2 valid**, **`SSIM = 0.9912`** (iter 2) |

*(MediaTek NPU on both iQOO Z10R and OnePlus Pad Lite was audited via `Backend.NPU` and explicitly rejected as **Unsupported** because stock `litertlm-android:0.21.0` silently fell back `647/711` decoder + `6,551/6,555` vision nodes to CPU `TfLiteXNNPackDelegate`. Raw JSON evidence: `artifacts/milestone7_iphone15_physical_results.json`, `artifacts/milestone7_iqoo_z10r_results.json`, `artifacts/milestone7_oneplus_pad_lite_results.json`, `artifacts/milestone7_browser_mem_experiments.json`, `artifacts/milestone7_browser_demo_smoke.json`, `artifacts/milestone7_mobile4k_macos_eval.json`.)*
