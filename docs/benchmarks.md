# Benchmarks Log

## Environment & Measurement Conventions
- **Host Desktop Hardware:** Apple MacBook Pro M4 Pro (14-core CPU: 10P + 4E, 20-core Metal 4 GPU, 48 GB unified memory)
- **OS:** macOS 27.3 (`Darwin 27.3.0 arm64`)
- **Software:** Python 3.12.16, `litert-lm==0.21.0` (uses **Dawn WebGPU-over-Metal** on macOS), `litert-lm-api==0.21.0`, `ai-edge-litert==2.4.1` (uses **native Metal** on macOS), `litert-torch==0.11.1`
- **Units:** Disk artifact and cache sizes are reported in decimal **`GB` / `MB`** (`10^9` / `10^6` bytes). All memory footprints (`phys_footprint`, RSS, `VmHWM`, `VmRSS`, GPU memory) are reported in binary **`GiB` / `MiB`** (`1024^3` / `1024^2` bytes). macOS `phys_footprint` is sampled post-generation via `task_vm_info` (not continuous transient peak).
- **GPU Delegation Accounting:** Primary compute graphs are **100% GPU-delegated** (`prefill_1060` 711/711, `decode` 684/684, `vision_encoder` 6,555/6,555 → `LITERT_CL` on physical Android Mali; 0 runtime CPU-fallback warnings on macOS Dawn WebGPU-over-Metal and Chrome WebGPU; iPhone 15 native Metal verified via backend selection and shader-cache serialization without per-subgraph log counts). Inside `litert-lm`, the lightweight 4-node `vision_adapter` and `embedder` execute on CPU XNNPACK by design.
- **Visual Scoring Fix (Letterbox-Aligned Evaluation):** Milestone 6/7's original `visual_eval.py` contained a non-square aspect-ratio alignment bug (rendering the square letterboxed SVG directly onto a non-square viewport without cropping the `PIL.ImageOps.pad` margins) and overly permissive text-matching fallbacks. That bug was fixed in `src/deepseek_ocr_litert/visual_eval.py` (cropping the rasterized SVG to the exact `PIL.ImageOps.pad` content box and matching strict `<text>`/`<tspan>` XML elements only), and all 188 unique saved image/SVG pairs were rescored in `artifacts/aligned_rescore_summary.json`. All visual scores below report the **fixed letterbox-aligned SSIM/PSNR/PSNR-score** (raising 50-image `int8_ch` aligned PSNR from legacy `5.56/25` → **`14.72/25`**, `int4_b32` from `5.28/25` → **`13.67/25`**, and 5-fixture M4 `int4_b32` SSIM to **`0.9485`** matching MLX Q8's **`0.9493`**).

---

## Baseline 1: `mlboydaisuke/Unlimited-SVG-LiteRT` (`unlimited-svg.litertlm`, 3.459 GB, rev `b35a1dfe`, SHA-256 `47acb0db...`)

Measured in fresh isolated subprocesses (`enable_benchmark=True`, `max_num_tokens=8192`, cold temp `cache_dir`, `2048×2048` bicubic padded with `(127, 127, 127)`).

| Fixture | Decoder | Vision | Status | Init (s) | Prefill 1,060 tok (tok/s) | Wall TTFT (s) | Output Tokens | Decode (tok/s) | Wall Total (s) | Peak RSS (GiB) | Disk Cache (GB) | XML Valid |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `play_icon.png` | GPU (Dawn/Metal) | GPU | FAIL (`EMBEDDING_LOOKUP`) | — | — | — | — | — | 1.96 | — | — | No |
| `play_icon.png` | GPU (Dawn/Metal) | CPU (8t) | FAIL (`EMBEDDING_LOOKUP`) | — | — | — | — | — | 1.07 | — | — | No |
| `play_icon.png` | CPU (4t) | GPU (Dawn/Metal) | PASS | 0.74 | 194.8 | 10.54 | 242 | 24.57 | 23.76 | 8.32 | 1.61 | Yes (603 B) |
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

| Run / Fixture | Backend | Act Dtype | Init (s) | Prefill 1,060 tok (tok/s) | Decoder TTFT (s) | Wall TTFT (s) | Out Tokens | Decode (tok/s) | Wall Total (s) | Peak Host RSS (GiB) | Disk Cache (GB) | XML Valid |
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
> 1. **100% GPU-delegated primary graphs work** on unmodified `litert-lm==0.21.0` (Apple M4 Pro Dawn WebGPU-over-Metal) with 0 runtime CPU-fallback warnings, delivering **42.2–42.4 tok/s decode** (`1.5×–1.8×` faster than CPU), **721–726 tok/s prefill** (`1.9×–3.7×` faster than CPU), **0.18 s warm init**, and **2.27 GiB warm host RSS** (`4.8×` lower than CPU).
> 2. **FP16 activation override breaks correctness** on this graph (degenerates into infinite token repetition loops on all tested images) — `prefer_activation_type: fp32` is mandatory unless explicit FP16-safe scaling is validated.
> 3. **Two clear remaining bottlenecks** motivated Milestones 2–4: (a) dense 64-expert decode capped GPU throughput at ~42.2 tok/s, and (b) FP32 `2048×2048` vision encode took ~5.0 s of the 6.5 s TTFT.

---

## Milestone 2: Single-Layer Sparse MoE Correctness & Dense-vs-Sparse Microbenchmarks

**Inputs:** Real `baidu/Unlimited-SVG` Layer 1 checkpoint weights (`artifacts/baidu-unlimited-svg/model-00001-of-000001.safetensors`, SHA-256 `d37b9687...`, plus Layers 6 & 11 spot-checks) and real activations captured from Baidu's PyTorch FP32 forward pass on `tests/fixtures/play_icon.png` (`artifacts/captured_real_activations.pt`).  
**Runtime:** `ai-edge-litert==2.4.1` (`libLiteRtMetalAccelerator.dylib` native Metal GPU with `GpuOptions(enforce_f32=True, constant_tensor_sharing=True)`, isolated subprocess per run, 5 warmup + 30 timed iterations).  
**Raw JSON reports:** `artifacts/milestone2_parity_results.json`, `artifacts/milestone2_benchmark_results.json`, `artifacts/milestone2_graph_inspection.json`.

### 2A. Isolated Component & Routing Parity (Layer 1, Native Metal GPU `enforce_f32=True`, `is_fully_accelerated=True`)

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

*(Zero NaNs and zero Infs across 100% of runs. Unnormalized `norm_topk_prob=False` routing sums from `0.094` to `0.916` are preserved verbatim.)*

### 2B. Controlled Dense-vs-Sparse Single-Layer GPU Microbenchmarks (Layer 1, Real Weights & Activations)

| Workload & Variant | Backend | Full Accel | Size (MB) | Cold Init (s) | Median (ms) | P95 (ms) | Layer Throughput | Rel L2 vs FP32 | Cosine Sim | Peak Host RSS (GiB) | Sampled `phys_footprint` (GiB) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Decode (`S=1`) — Dense INT8-ch** | Native Metal GPU | Yes | 228.9 | 0.29 | 1.152 | 1.274 | 868.1 tok/s | `1.20e-02` | `0.999928` | 1.54 | 1.27 |
| **Decode (`S=1`) — Sparse INT8-ch** | Native Metal GPU | Yes | 228.3 | 0.23 | **0.801** | **0.810** | **1,247.8 tok/s** (`1.44×`) | `1.19e-02` | `0.999929` | **1.13** | **0.85** |
| **Decode (`S=1`) — Dense INT4-b32** | Native Metal GPU | Yes | 131.1 | 0.50 | 0.795 | 1.166 | 1,257.5 tok/s | `5.96e-02` | `0.998230` | 1.06 | 0.88 |
| **Decode (`S=1`) — Sparse INT4-b32** | Native Metal GPU | Yes | 144.9 | 0.41 | **0.774** | **0.789** | **1,291.4 tok/s** | `5.96e-02` | `0.998230` | **0.86** | **0.67** |
| **Decode (`S=1`) — Dense INT4-b128** | Native Metal GPU | Yes | 120.8 | 0.33 | 0.753 | 1.075 | 1,327.4 tok/s | `6.91e-02` | `0.997650` | 0.95 | 0.78 |
| **Decode (`S=1`) — Sparse INT4-b128** | Native Metal GPU | Yes | 124.3 | 0.33 | **0.395** | **0.793** | **2,534.4 tok/s** (`1.91×`) | `6.91e-02` | `0.997650` | **0.80** | **0.62** |
| **Prefill (`S=64`) — Dense INT8-ch** | Native Metal GPU | Yes | 228.9 | 0.30 | 7.501 | 8.079 | 8,532.2 tok/s | `9.49e-03` | `0.999955` | 1.54 | 1.31 |
| **Prefill (`S=64`) — Sparse INT8-ch** | Native Metal GPU | Yes | 228.3 | 0.28 | **2.035** | **2.090** | **31,450.6 tok/s** (`3.69×`) | `6.81e-03` | `0.999977` | **1.13** | **0.85** |
| **Prefill (`S=64`) — Dense INT4-b32** | Native Metal GPU | Yes | 131.1 | 0.44 | 8.032 | 8.122 | 7,967.8 tok/s | `7.73e-02` | `0.997041` | 1.07 | 0.93 |
| **Prefill (`S=64`) — Sparse INT4-b32** | Native Metal GPU | Yes | 144.9 | 0.40 | **2.058** | **2.150** | **31,095.3 tok/s** (`3.90×`) | `7.73e-02` | `0.997041` | **0.87** | **0.66** |
| **Prefill (`S=64`) — Dense INT4-b128** | Native Metal GPU | Yes | 120.8 | 0.41 | 7.613 | 7.720 | 8,406.4 tok/s | `8.85e-02` | `0.996176` | 0.95 | 0.82 |
| **Prefill (`S=64`) — Sparse INT4-b128** | Native Metal GPU | Yes | 124.3 | 0.30 | **2.042** | **2.134** | **31,336.1 tok/s** (`3.73×`) | `8.85e-02` | `0.996176` | **0.80** | **0.62** |

---

## Milestone 3: Full-Model Sparse GPU Decoder Head-to-Head vs Immutable Milestone 1 Dense GPU

All artifacts run on **unmodified upstream `litert-lm==0.21.0`** (`Apple M4 Pro`, Dawn WebGPU-over-Metal, `prefer_activation_type: fp32`, `max_num_tokens=8192`, unchanged FP32 `2048×2048` vision encoder & embedder & tokenizer, isolated subprocess per run, 0 runtime GPU→CPU fallback warnings).  
**Raw JSON reports:** `artifacts/milestone3_benchmark_results.json`, `artifacts/milestone3_cpu_compat.json`, `artifacts/m3_smoke_int8.json`, `artifacts/m3_smoke_int4.json`.

### 3A. GPU + GPU End-to-End Comparison (8K Context, FP32 Decoder Activations, Unchanged FP32 Vision)

| Artifact & Run | Size | Cache | Init (s) | Prefill 1,060 tok (tok/s) | Decoder TTFT (s) | Wall TTFT (s) | Out Tokens | Decode (tok/s) | Wall Total (s) | Peak Host RSS (GiB) | Sampled `phys_footprint` (GiB) | XML Valid |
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

### 3B. Historical M3 CPU Compatibility Check (CPU 10 threads, `play_icon.png`)

| Artifact | Prefill (tok/s) | Decoder TTFT (s) | Decode (tok/s) | Wall Total (s) | Peak Host RSS (GiB) | Sampled `phys_footprint` (GiB) | XML Valid |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Original `mlboydaisuke` Dense INT4-b128 (10t) | 373.7 | 2.872 | 28.09 | 19.665 | 10.86 | — | Yes |
| **M3 Sparse `int8_ch-sdpa` (10t, warm, historical)** | **3,681.6** (`9.9×`) | **0.300** | **83.80** (`3.0×`) | **10.375** | 9.84 | 5.60 | **Yes** (`#2563eb`) |
| **M3 Sparse `int4_b128-sdpa` (10t, warm, historical)** | **2,280.0** (`6.1×`) | **0.478** | **77.90** (`2.8×`) | **11.818** | 7.96 | **4.79** | **Yes** |

> **Milestone 3 Key Findings:**
> 1. **Fused SDPA + Sparse MoE unlocks a `4.8×–5.0×` GPU decode speedup and `5.4×–5.5×` GPU prefill speedup over Milestone 1 Dense GPU** (and **`7.2×–7.5×` decode / `10.4×–10.5×` prefill** over the original CPU artifact), while cutting sampled `phys_footprint` by **1.78 GiB** (`7.01 → 5.23 GiB`).
> 2. **Exact mathematical equivalence of fused SDPA:** Both `int8_ch-sdpa` and `int4_b128-sdpa` produced **100% byte-identical SVGs** to their unfused `bmm_4d` counterparts (`int8_ch` and `int4_b128`) on `play_icon.png` while running **3.7× faster in decode** (`55 → 203–208 tok/s`).
> 3. **Remaining TTFT bottleneck isolated for Milestone 4:** Decoder prefill took only **`0.27 s`**, leaving the unchanged FP32 `2048×2048` vision encoder (`~5.0 s`) responsible for **95% of TTFT**.

---

## Milestone 4: Standalone `841.25 MB` FP16 `2048 × 2048` DeepEncoder Vision Optimization

### 4A. Non-Decoder TTFT Breakdown & Stage-Level GPU Profiling

Measured on Apple M4 Pro (`ai-edge-litert==2.4.1` native Metal GPU, `baidu/Unlimited-SVG` weights, `play_icon.png` `2048×2048`).  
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
| `vision_adapter_gpu` (`1024 → 1057`) | 0.17 | 0.17 | **0.68 ms** | `1.000000` | 0.77 ms | `1.000000` | Eliminated `BROADCAST_TO` (note: inside `litert-lm`, 4-node adapter runs on CPU XNNPACK by design) |
| **Full Vision Encoder (`ch4_t64_sdpa1_dfs1`)** | **1,678.59** | **841.25** (`2.00×`) | **5.43 s** (in `litert-lm`) | **`0.999999`** | **3.20 s** (`1.58×` vs M3) | **`0.9933`** (vs `0.894` untiled) | Zero NaNs/Infs, 100% GPU, `3.71 GiB` total sampled `phys_footprint` |

### 4B. Expanded 8-Fixture End-to-End Evaluation (Immutable M3 Baseline vs M4 Standalone 8K, Aligned Visual Scoring)

All runs execute in isolated subprocesses on **unmodified `litert-lm==0.21.0`** (Apple M4 Pro Dawn WebGPU-over-Metal GPU + GPU, `max_num_tokens=8192`, `max_output_tokens=7000`, `prefer_activation_type: fp32` on decoder, `fp16` on M4 vision encoder, **36/36 valid XML, 0 runtime GPU→CPU fallback warnings, 0 repetition loops**).  
**Raw JSON reports:** `artifacts/milestone4_expanded_eval.json`, `artifacts/aligned_rescore_summary.json`.

| Profile | Artifact Size | Cold Init | Warm Init | Mean Warm Vision | Mean Prefill (tok/s) | Decode (`play_icon` / `logo` / `photo`) | Warm `phys_footprint` | Peak Host RSS | Strict XML | Flowchart / Line-Chart Text Recall | **Aligned 8-Fix Mean SSIM (PSNR)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| **M3 Baseline `int8_ch`** (FP32 vis `1.68 GB`) | 4.638 GB | 4.95 s | 0.14 s | 5.07 s | 3,919 | 202.0 / 188.6 / 165.1 | 5.23 GiB | 2.24 GiB | 8 / 8 | **100% / 100%** | 0.9141 (`24.43 dB`) |
| **M4 Standalone `int8_ch`** (`841 MB` vis) | **3.801 GB** | 3.28 s | 0.13 s | **3.21 s** (`1.58×`) | 3,910 | 202.8 / 189.4 / 168.0 | **3.72 GiB** (`−1.51 GiB`) | **1.40 GiB** | **8 / 8** | **100% / 100%** | **0.9175 (`24.58 dB`)** |
| **M4 Standalone `int4_b32`** (`841 MB` vis) | **2.884 GB** | **1.07 s** | **0.11 s** | **3.21 s** (`1.58×`) | **3,977** | **209.6 / 192.6 / 168.1** | **3.71 GiB** (`−1.52 GiB`) | **1.39 GiB** | **8 / 8** | **100% / 100%** | **0.9213 (`25.95 dB`)** |
| **M4 Standalone `int4_b128`** (`841 MB` vis) | **2.657 GB** | **0.94 s** | **0.11 s** | **3.20 s** (`1.58×`) | **4,020** | 206.9 / 193.6 / 167.2 | **3.71 GiB** (`−1.52 GiB`) | **1.39 GiB** | **8 / 8** | **100% / 100%** | 0.9071 (`22.71 dB`)* |

*\*`int4_b128` drops on `gradient_badge.png` (SSIM `0.8631` vs `0.9609` for `int4_b32` and `0.9679` for `int8_ch`); `int4_b32` is the recommended compact profile. Legacy pre-alignment 8-fixture mean SSIM was `0.7476` / `0.7477` / `0.7515` / `0.7357`.*

Per-fixture **aligned** SSIM (PSNR dB) across all 8 fixtures (warm runs):
- `play_icon.png` (icon): M3 `0.9637 (20.68)` | M4 `int8_ch` `0.9637 (20.68)` | M4 `int4_b32` **`0.9943 (34.03)`** | M4 `int4_b128` `0.9854 (28.55)`
- `bar_chart.png` (simple chart): M3 `0.9790 (35.85)` | M4 `int8_ch` `0.9790 (36.09)` | M4 `int4_b32` `0.9928 (32.87)` | M4 `int4_b128` **`0.9931 (32.96)`**
- `unlimited_svg_logo.png` (logo): M3 `0.8714 (16.04)` | M4 `int8_ch` `0.8631 (15.59)` | M4 `int4_b32` `0.8889 (17.49)` | M4 `int4_b128` **`0.9249 (19.97)`**
- `gradient_badge.png` (gradients): M3 `0.9680 (28.01)` | M4 `int8_ch` **`0.9679 (27.80)`** | M4 `int4_b32` `0.9609 (27.07)` | M4 `int4_b128` `0.8631 (12.73)`
- `flowchart_diagram.png` (diagram + small text): M3 `0.8964 (19.84)` | M4 `int8_ch` `0.9032 (20.11)` | M4 `int4_b32` **`0.9056 (20.17)`** | M4 `int4_b128` `0.8641 (18.60)` (all `7/7 = 100%` strict `<text>`/`<tspan>` recall)
- `annotated_line_chart.png` (chart + small text): M3 `0.9204 (21.31)` | M4 `int8_ch` **`0.9333 (22.18)`** | M4 `int4_b32` `0.9263 (21.83)` | M4 `int4_b128` `0.9122 (21.44)` (all `11/11 = 100%` strict `<text>`/`<tspan>` recall)
- `complex_illustration.png` (complex scene): M3 `0.9711 (29.04)` | M4 `int8_ch` **`0.9720 (29.17)`** | M4 `int4_b32` `0.9667 (29.83)` | M4 `int4_b128` `0.9672 (27.91)`
- `natural_photo_scene.png` (photo texture, 4,287–4,977 tok): M3 `0.7429 (24.66)` | M4 `int8_ch` **`0.7578 (25.03)`** | M4 `int4_b32` `0.7346 (24.31)` | M4 `int4_b128` `0.7466 (19.51)`

---

## Head-to-Head Comparison: LiteRT-LM vs MLX vs Chrome WebGPU ONNX (Apple M4 Pro, Aligned Visual Scoring)

Identical hardware (Apple M4 Pro, 48 GB unified memory, macOS 27.3), identical 5 fixtures (`play_icon.png`, `bar_chart.png`, `unlimited_svg_logo.png`, `gradient_badge.png`, `flowchart_diagram.png`), greedy decoding (`temperature=0.0`, `max_output_tokens=7000`), identical `2048×2048` preprocessing. MLX's SHA-256 embedding cache (`cached_key`) was cleared before every timed run so vision encoding always executed.  
**Raw JSON reports:** `artifacts/milestone4_expanded_eval.json`, `artifacts/bench_mlx_results.json`, `artifacts/bench_onnx_webgpu_scored.json`, `artifacts/aligned_rescore_summary.json`.

| Engine & Precision | Runtime | Disk Size | Cold Init | Warm Vision | Warm Wall TTFT | Warm Decode (`play_icon` / `logo`) | Warm `logo` Wall | Sampled `phys_footprint` | Peak Host RSS | Strict XML | **Aligned 5-Fix Mean SSIM (PSNR)** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **LiteRT-LM M4 `int4_b32`** | `litert-lm==0.21.0` (Dawn/Metal) | **2.884 GB** | 1.07 s | 3.20 s | 3.47 s | **209.6 / 192.6 tok/s** | 14.38 s | **3.71 GiB** | **1.39 GiB** | **5 / 5** | **0.9485 (`26.33 dB`)** |
| **LiteRT-LM M4 `int8_ch`** | `litert-lm==0.21.0` (Dawn/Metal) | 3.801 GB | 3.28 s | 3.20 s | 3.47 s | **202.8 / 189.4 tok/s** | 13.37 s | **3.72 GiB** | **1.40 GiB** | **5 / 5** | 0.9354 (`24.05 dB`) |
| **MLX Q8** (`unlimited-svg-mlx`*) | `mlx==0.32.5` + `mlx-vlm==0.8.1` | 3.557 GB | **0.35 s** | **1.54 s** | **1.72 s** | **289.5 / 268.6 tok/s** | **8.43 s** | 4.62–4.85 GiB (`mlx_pk 4.72`) | 3.61–3.63 GiB | **5 / 5** | **0.9493 (`26.86 dB`)** |
| **MLX BF16** (`baidu` native*) | `mlx==0.32.5` + `mlx-vlm==0.8.1` | 6.673 GB | 0.48 s | **1.47 s** | **1.65 s** | 194.6 / 187.6 tok/s | 11.7 s | 7.25–7.45 GiB (`mlx_pk 7.61`) | 3.42 GiB | **5 / 5** | 0.9430 (`24.09 dB`) |
| **Chrome WebGPU ONNX** (`linoyts` `q4f16`) | Chrome Metal WebGPU + `@huggingface/transformers@4.3.2` | **2.503 GB** | 2.32 s | ~3.45 s† | 3.45–3.54 s | 83.8 / 75.7 tok/s | 27.14 s | 8.24 GiB (7 Chrome procs) | 6.47 GiB | 4 / 5‡ | **0.7675** all-5 (`19.41 dB`) / **0.9593** valid 4/5 (`24.26 dB`)‡ |

*\*`unlimited-svg-mlx` uses Anionex's custom Metal Cauchy-Schwarz screened `GreedyHead` kernel (skipping ~95% of `lm_head` rows during greedy decode) + BF16 activations + native Metal FlashAttention with 4D additive bias (`mx.fast.scaled_dot_product_attention`). Cold MLX Q8 first-run Metal JIT adds `+1.47 s` vision / `+0.62 s` prefill (`vis=3.01 s`, `dec_ttft=0.80 s`).*  
*†Transformers.js `generate()` combines vision encode + decoder prefill into `wall_ttft_s`.*  
*‡ONNX `q4f16` emitted an invalid XML mismatched tag on `flowchart_diagram.png` (line 41, col 8; aligned strict `<text>`/`<tspan>` text recall is `0.0%` because XML parsing fails). Both valid-only (4/5: `0.9593`) and invalid-scored-zero (all 5: `0.7675`) are reported transparently; comparing native `litert-lm` (`3.71 GiB`) against 7-process Chrome ONNX (`8.24 GiB`) is not an apples-to-apples browser memory comparison — browser-to-browser, LiteRT-LM uses `9.05–10.67 GiB` across 7 Chrome processes (see Section 7B).*

---

## Milestone 5: 8K vs 16K vs 32K Long-Context Sparse GPU Scaling

Controlled comparison across identical standalone `841.25 MB` FP16 vision encoder, unmodified `litert-lm==0.21.0` Dawn WebGPU-over-Metal GPU + GPU, isolated subprocess per run, 0 runtime GPU→CPU fallback warnings across all **30/30 runs**.  
**Raw JSON reports:** `artifacts/milestone5_long_context_eval.json`, `artifacts/aligned_rescore_summary.json`.

| Profile | Context (Max Out) | Disk Size | Warm Init | Warm Vision | Warm Prefill (`play_icon` / all 4 fix) | Warm Decode (`play_icon` / `logo` / `photo` / `infographic`) | `dense_infographic.png` Out Tok | `dense_infographic` Valid XML & **Aligned SSIM / PSNR** | Warm Sampled `phys_footprint` |
| :--- | :---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: |
| **M4 8K `int8_ch`** | 8,192 (7,000) | 3.801 GB | 0.14 s | 3.25 s | `3,993` / `3,631–3,993` t/s | 198.1 / 189.2 / 166.4 / 152.2 t/s | 6,547 / 7,000 | Yes (**`0.5802 / 15.63 dB`**) | **3.70 GiB** |
| **M5 16K `int8_ch`** | 16,384 (15,000) | 3.805 GB | 0.14 s | 3.25 s | **`3,679`** / `3,417–3,719` t/s | 199.9 / 182.4 / 165.9 / 151.3 t/s | 6,547 / 15,000 | Yes (**`0.5802 / 15.63 dB`**) | **5.14 GiB** |
| **M5 32K `int8_ch`** | 32,768 (30,000) | 3.813 GB | 0.15 s | 3.25 s | **`3,183`** / `3,083–3,183` t/s | 198.1 / 175.9 / 159.7 / 150.7 t/s | 6,547 / 30,000 | Yes (**`0.5802 / 15.63 dB`**) | **8.02 GiB** |
| **M4 8K `int4_b32`** | 8,192 (7,000) | 2.884 GB | 0.13 s | 3.24 s | `3,964` / `3,944–3,999` t/s | 204.7 / 190.4 / 164.7 / 152.8 t/s | **7,000 / 7,000 (CAP!)** | **No (truncated!)** | **3.71 GiB** |
| **M5 16K `int4_b32`** | 16,384 (15,000) | 2.888 GB | 0.13 s | 3.21 s | **`3,738`** / `3,701–3,738` t/s | 203.6 / 191.5 / 164.5 / 150.1 t/s | **7,350 / 15,000** (`8,410` tot) | **Yes** (**`0.3662 / 7.88 dB`**) | **5.14 GiB** |
| **M5 32K `int4_b32`** | 32,768 (30,000) | 2.896 GB | 0.14 s | 3.23 s | **`3,062`** / `3,051–3,300` t/s | **205.8** / 187.4 / 165.1 / **150.9 t/s** | **7,350 / 30,000** (`8,410` tot) | **Yes** (**`0.3662 / 7.88 dB`**) | **8.02 GiB** |

> **Milestone 5 Key Findings:**
> 1. **Zero throughput penalty from 8K → 32K decode:** Fused `odml.sdpa_transposed` skips unused KV slots, sustaining **`198–206 tok/s`** (`play_icon`) and **`150.7–150.9 tok/s`** (7K-token `dense_infographic`) identically from 8K up to 32K.
> 2. **Exact mathematical invariance across context ceilings:** All non-truncated fixtures produce **identical token counts and identical aligned SSIM** across 8K, 16K, and 32K (`222 / 1665 / 4338 / 6547` for `int8_ch`; `242 / 1881 / 4977` for `int4_b32`).
> 3. **Verified >8K unlock:** `dense_infographic.png` hits the 8K `7,000`-token output cap on `m4_8k_int4b32` (truncated invalid XML), whereas both `m5_16k_int4b32` and `m5_32k_int4b32` finish cleanly at **`7,350` output tokens (`8,410` total tokens)** with valid XML.
> 4. **Linear KV-cache unified memory scaling:** `3.70–3.71 GiB` (8K) → `5.14 GiB` (16K, `+1.44 GiB`) → `8.02 GiB` (32K, `+2.88 GiB`), with negligible disk size overhead (`+4.2 MB` / `+12.6 MB` for inline FP32 NeoX RoPE tables).

---

## Milestone 6: Release-Readiness & Cross-Platform Validation

### 6A. 50-Image Stratified Subset 8K Baseline (`ernie-research/Unlimited-SVG-Bench`, 10% Subset Across All 15 Categories)

Evaluated on a **50-image stratified subset (10% of the 500-image [`ernie-research/Unlimited-SVG-Bench`](https://huggingface.co/datasets/ernie-research/Unlimited-SVG-Bench), `rev 7e733a76`, spanning all 15 categories; PSNR `/25` component + letterbox-aligned Chrome SSIM; not directly comparable to the full 500-image VQA+LPIPS+PSNR leaderboard)** — manifest committed at [`benchmarks/unlimited_svg_bench_50_manifest.json`](../benchmarks/unlimited_svg_bench_50_manifest.json) and fetched via [`scripts/fetch_bench_50.py`](../scripts/fetch_bench_50.py). Warm resident `lm.Engine` on unmodified `litert-lm==0.21.0` (Apple M4 Pro Dawn WebGPU-over-Metal GPU+GPU, `ctx=8192`, `max_output_tokens=7000`, `0/100` runtime GPU→CPU fallback warnings, `0/100` repetition loops).  
**Raw JSON reports:** `artifacts/milestone6_50img_benchmark.json`, `artifacts/aligned_rescore_summary.json`.

| Profile | Size | Cold Init | Valid XML (Non-Capped) | Valid All-50 | 8K Capped | Rep / Fallback | Mean Vision | Mean Dec TTFT | Mean Prefill | Mean Decode | **Aligned Valid SSIM / PSNR** | **Aligned Valid `/25`** | **Aligned All-50 `/25`** | Sampled `phys_footprint` |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: |
| **`m4-8k-int4_b32`** | **2.884 GB** | **1.096 s** | **20 / 21 (`95.2%`)** | 20 / 50 | 29 / 50 | **0 / No** | 3.185 s | 0.264 s | **4,114.9 t/s** | **167.66 t/s** | **0.8148** / 19.89 dB | 18.06 | 7.22 | `3.867–4.309 GiB` |
| **`m4-8k-int8_ch`** | 3.801 GB | 4.900 s | **21 / 21 (`100.0%`)** | 21 / 50 | 29 / 50 | **0 / No** | 3.183 s | 0.268 s | 4,041.2 t/s | 162.10 t/s | 0.8088 / **20.29 dB** | **18.12** | **7.61** | `3.601–4.036 GiB` |

*(Legacy pre-alignment 8K scores were `0.6291 / 14.34 dB` (`4.06/25` all-50) for `int4_b32` and `0.6251 / 14.55 dB` (`4.33/25` all-50) for `int8_ch`.)*

#### Per-Category 8K Breakdown (15 Categories, 50 Images, Aligned Visual Scoring)

| Category (N) | `int4_b32` Valid / Cap | `int4_b32` Mean Tok | `int4_b32` Aligned Valid SSIM / PSNR | `int8_ch` Valid / Cap | `int8_ch` Mean Tok | `int8_ch` Aligned Valid SSIM / PSNR |
| :--- | :---: | ---: | :---: | :---: | ---: | :---: |
| `wordart` (2) | **2/2** (`0` cap) | 881.5 | **0.9732** / **24.68 dB** | **2/2** (`0` cap) | 902.0 | 0.9688 / 22.59 dB |
| `product` (3) | **3/3** (`0` cap) | 5,162.0 | 0.8820 / **21.69 dB** | 2/3 (`1` cap) | 5,390.0 | **0.8846** / 21.27 dB |
| `figure` (3) | **3/3** (`0` cap) | 2,105.3 | 0.8182 / 21.96 dB | **3/3** (`0` cap) | 2,143.0 | **0.8247** / **23.44 dB** |
| `infographic` (5) | **5/5** (`0` cap) | 2,735.0 | 0.8104 / 18.20 dB | **5/5** (`0` cap) | 2,860.4 | **0.8269** / **18.66 dB** |
| `text` (3) | **3/3** (`0` cap) | 2,437.0 | 0.8417 / 20.68 dB | **3/3** (`0` cap) | 2,427.0 | **0.8472** / **21.23 dB** |
| `icon` (2) | 1/2 (`0` cap)* | 3,324.5 | 0.4960 / 17.61 dB | **2/2** (`0` cap) | 2,760.5 | **0.6848** / **18.55 dB** |
| `design` (2) | 1/2 (`1` cap) | 5,659.5 | 0.7145 / 17.81 dB | 1/2 (`1` cap) | 5,188.5 | **0.7719** / **19.82 dB** |
| `vehicle` (2) | 1/2 (`1` cap) | 6,957.0 | 0.5891 / 15.38 dB | 1/2 (`1` cap) | 6,819.5 | **0.6080** / **16.10 dB** |
| `face` (4) | 1/4 (`3` cap) | 6,772.2 | **0.8731** / 13.74 dB | 1/4 (`3` cap) | 6,547.2 | 0.8243 / **22.42 dB** |
| `nature` (4) | 0/4 (`4` cap) | 7,000.0 | — | 1/4 (`3` cap) | 6,844.8 | 0.5547 / 15.70 dB |
| `animal` (3), `anime` (3), `art` (4), `building` (5), `scene` (5) | 0/20 (`20` cap) | 7,000.0 | *(needs 16K/32K)* | 0/20 (`20` cap) | 7,000.0 | *(needs 16K/32K)* |

*\*`icon-004` on `int4_b32` emitted a single mismatched XML closing tag on line 73 (`1,585` tokens); `int8_ch` generated valid XML (`1,514` tokens).*

### 6B. Selected Long-Generation Demonstrations (>10K & >18K Output Tokens)

Selected complex scenes from `ernie-research/Unlimited-SVG-Bench` executed in isolated subprocesses with fresh caches (`artifacts/milestone6_long32k_10k_report.json`, rescored in `artifacts/aligned_rescore_summary.json`):

| Image (`Unlimited-SVG-Bench`) | Profile | Output / Cap | Total Tok | Avg Decode | Windowed Speed (`2K → ...`) | Strict XML | **Aligned SSIM / PSNR** | Sampled `phys_footprint` |
| :--- | :--- | :---: | ---: | ---: | :---: | :---: | :---: | ---: |
| `scene-052.jpg` | `m4-8k-int4_b32` | 7,000 / 7,000 (**CAP**) | 8,060 | 152.89 t/s | `192.2 → 135.7` (`2K→6K`) | No | — | 4.29 GiB |
| `scene-052.jpg` | `m5-16k-int4_b32` | **10,188 / 15,000** | **11,248** | **134.76 t/s** | `190.1 → 105.5` (`2K→10K`) | **Yes** | `0.4046` / `16.00 dB` | 5.74 GiB |
| `scene-052.jpg` | `m5-32k-int4_b32` | **10,188 / 30,000** | **11,248** | **137.10 t/s** | `197.1 → 106.0` (`2K→10K`) | **Yes** | `0.4046` / `16.00 dB` | 8.02 GiB |
| `scene-052.jpg` | `m5-32k-int8_ch` | **9,817 / 30,000** | **10,877** | **134.10 t/s** | `185.8 → 115.2` (`2K→8K`*) | **Yes** | `0.4066` / **`16.35 dB`** | 8.25 GiB |
| `anime-083.jpg` | `m4-8k-int4_b32` | 7,000 / 7,000 (**CAP**) | 8,060 | 154.95 t/s | `194.0 → 138.7` (`2K→6K`) | No | — | 4.29 GiB |
| `anime-083.jpg` | `m5-16k-int4_b32` | 15,000 / 15,000 (**CAP**) | 16,060 | 116.89 t/s | `193.8 → 107.4 → 87.4` (`2K→10K→14K`) | No | — | 5.73 GiB |
| `anime-083.jpg` | **`m5-32k-int4_b32`** | **18,863 / 30,000** | **19,923** | **104.36 t/s** | **`190.1 → 107.0 → 74.1`** (`2K→10K→18K`) | **Yes** (`0` rep) | **`0.4137` / `15.30 dB`** *(legacy `0.2845 / 7.71`)* | **8.03 GiB** (`+0.4 MiB` drift) |
| `anime-083.jpg` | **`m5-32k-int8_ch`** | **18,410 / 30,000** | **19,470** | **103.70 t/s** | **`185.2 → 104.6 → 73.3`** (`2K→10K→18K`) | **Yes** (`0` rep) | **`0.3837` / `14.00 dB`** *(legacy `0.2751 / 7.61`)* | **8.26 GiB** |

*\*`scene-052.jpg` on `m5-32k-int8_ch` completed at `9,817` tokens (before the 10K milestone), so its last 2K window is `115.16 chunks/s` at token `8,000`.*

### 6C. Historical Milestone 6 Reference Probes (iOS 27.3 Simulator & Initial Chrome WebGPU)

*(Simulator runs are NOT counted as physical device support; see Section 7B for physical iPhone 15, iQOO Z10R, OnePlus Pad Lite, and M7 browser artifacts.)*

| Platform & Runtime | Artifact | Init | Wall TTFT | Decode (`play_icon` / `logo`) | Memory Accounting | Strict XML | Rendered SSIM / PSNR | Raw Evidence |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | :--- |
| **iOS 27.3 Simulator (`iPad Pro M5`, `CLiteRTLM v0.21.0`, Metal GPU+GPU)** | Immutable `m4-8k-int4_b32` (`2.884 GB`) | 4.69 s cold / **1.18 s warm** | ~4.1 s | **68.19 t/s** warm (`2,949 t/s` prefill) | `0.22 GiB` proc* (GPU in host `SimRenderServer`) | **Yes (`603` B)** | **`0.9943` / `34.02 dB`** | `artifacts/milestone6_ios_sim_results.json` |
| **iOS 27.3 Simulator (`CLiteRTLM v0.21.0`, CPU+CPU 6t)** | Immutable `m4-8k-int4_b32` (`2.884 GB`) | 0.34 s | ~10.6 s | 19.40 t/s (`460 t/s` prefill) | **4.10 GiB** proc `phys_footprint` | **Yes (`551` B)** | `0.9551` / `18.34 dB` | `artifacts/milestone6_ios_sim_results.json` |
| **Chrome WebGPU (`@litert-lm/core@0.22.0-nightly`, GPU+GPU)** | Temp all-inline `m4-8k-int4_b32` (`2.884 GB`) | 7.74 s cold | **4.24 s** warm | **183.11 / 169.85 approx. tok/s (chunks/s)** | 11.60 GiB (7 Chrome procs) | **Yes (`2/2`)** | **`0.9943`** (`play`) / `0.5839` *(legacy)* (`logo`) | `artifacts/milestone6_browser_warm_b32.json` |

*(An earlier M6 temporary `int4_b128` all-inline probe was superseded by the reproducible M7 browser benchmark in `artifacts/milestone7_browser_mem_experiments.json` and its temporary raw log was not retained.)*

---

## Milestone 7: 50-Image Stratified Adaptive Escalation & Physical Hardware Benchmarks

### 7A. 50-Image Stratified Subset Evaluation (`8K → 16K → 32K` Adaptive Retry Policy, Aligned Visual Scoring)

Evaluated on the **50-image stratified subset (10% of the 500-image `ernie-research/Unlimited-SVG-Bench`, spanning all 15 categories; PSNR `/25` component + letterbox-aligned Chrome SSIM; not directly comparable to the full 500-image VQA+LPIPS+PSNR leaderboard)** — manifest at [`benchmarks/unlimited_svg_bench_50_manifest.json`](../benchmarks/unlimited_svg_bench_50_manifest.json), fetcher [`scripts/fetch_bench_50.py`](../scripts/fetch_bench_50.py).

**Adaptive retry methodology:** All 50 images ran on 8K (`max_out=7,000`); the 29 images capped at 8K were re-evaluated on `m5-16k-{int4_b32,int8_ch}` (`max_out=15,000`); the images still capped at 16K (`5` on `int4_b32`, `6` on `int8_ch`) were escalated to `m5-32k-{int4_b32,int8_ch}` (`max_out=30,000`) on Apple M4 Pro GPU+GPU (`litert-lm==0.21.0`). **Invalid and truncated outputs are scored `0` in every All-50 denominator** (`0` repetition loops, `0` runtime GPU→CPU fallback warnings). Both final-attempt mean wall time and total multi-attempt wall time (including capped retries) are reported.  
**Raw JSON reports:** `artifacts/milestone7_50img_complete_benchmark.json`, `artifacts/aligned_rescore_summary.json`.

| Quant Family & Policy Tier | Disk Size | Context Mix (`8K/16K/32K`) | Valid XML (All 50) | Capped | Mean Out Tok (Max) | Mean Vision | Mean Prefill | Mean Decode | Mean Wall (Final / All Attempts*) | **Aligned SSIM (All 50)** | **Aligned SSIM (Valid)** | **Aligned PSNR (Valid)** | **Aligned PSNR `/25` (All 50)** | Sampled `phys_footprint` |
| :--- | ---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `int4_b32` — **8K only** | 2.884 GB | `50 / 0 / 0` | 20 / 50 (`40.0%`) | 29 | 5,430 (`7,000`) | 3.185 s | 4,114.9 t/s | 167.66 t/s | `37.6 s` / `37.6 s` | 0.3259 | 0.8148 | 19.89 dB | 7.22 | 4.31 GiB |
| `int4_b32` — **Adaptive `8K→16K`** | 2.888 GB | `21 / 29 / 0` | **43 / 50 (`86.0%`)** | 5 | 8,303 (`15,000`) | 3.201 s | 3,994.3 t/s | 152.26 t/s | `66.7 s` / `95.0 s` | **0.5655** | 0.6575 | 17.68 dB | **12.78** | 5.79 GiB |
| **`int4_b32` — Adaptive `8K→16K→32K`** | 2.896 GB | `21 / 24 / 5` | **47 / 50 (`94.0%`)** | **1** | 8,763 (`30,000`) | 3.202 s | 3,934.8 t/s | **150.91 t/s** | `74.6 s` / **`116.1 s`** | **0.5920** | 0.6297 | 17.45 dB | **13.67** | 8.53 GiB |
| `int8_ch` — **8K only** | 3.801 GB | `50 / 0 / 0` | 21 / 50 (`42.0%`) | 29 | 5,382 (`7,000`) | 3.183 s | 4,041.2 t/s | 162.10 t/s | `38.3 s` / `38.3 s` | 0.3397 | 0.8088 | 20.29 dB | 7.61 | 4.04 GiB |
| `int8_ch` — **Adaptive `8K→16K`** | 3.805 GB | `21 / 29 / 0` | **44 / 50 (`88.0%`)** | 6 | 7,868 (`15,000`) | 3.187 s | 3,872.2 t/s | 150.02 t/s | `63.4 s` / `92.5 s` | **0.5881** | 0.6683 | 18.33 dB | **13.72** | 5.50 GiB |
| **`int8_ch` — Adaptive `8K→16K→32K`** | 3.813 GB | `21 / 23 / 6` | **49 / 50 (`98.0%`)** | **0** | 8,400 (`23,210`) | 3.187 s | 3,817.6 t/s | **148.42 t/s** | `70.9 s` / **`116.2 s`** | **0.6285** | **0.6413** | **17.91 dB** | **14.72**† | **8.25 GiB** |

*\*Multi-attempt wall time sums all attempts across the 50 images: `int4_b32` = `1,878.1 s` (50@8K) + `2,869.5 s` (29@16K) + `1,056.7 s` (5@32K) = `5,804.3 s` (`116.09 s/image`; up-to-16K = `94.95 s/image`); `int8_ch` = `1,915.1 s` (50@8K) + `2,707.6 s` (29@16K) + `1,184.9 s` (6@32K) = `5,807.6 s` (`116.15 s/image`; up-to-16K = `92.45 s/image`).*  
*†For context only, Baidu reports `14.92/25` for the PSNR component of BF16 `Unlimited-SVG` on the full 500-image benchmark; our `14.72/25` is on a 10% (50-image) stratified subset without VQA/LPIPS. Legacy pre-alignment scores were `0.4514` (`5.28/25`) for `int4_b32` and `0.4827` (`5.56/25`) for `int8_ch`.*

#### Per-Category 50-Image Breakdown (`Adaptive 8K→16K→32K`, All 15 Categories, Aligned Visual Scoring)

| Category (N) | `int4_b32` Valid / Cap | `int4_b32` Mean / Max Tok | `int4_b32` Aligned SSIM (All / Val) | `int4_b32` Aligned `/25` (All) | `int8_ch` Valid / Cap | `int8_ch` Mean / Max Tok | `int8_ch` Aligned SSIM (All / Val) | `int8_ch` Aligned `/25` (All) |
| :--- | :---: | :---: | :---: | ---: | :---: | :---: | :---: | ---: |
| `wordart` (2) | **2/2** (`0`) | 882 / 962 | **0.9732** / **0.9732** | **25.00** | **2/2** (`0`) | 902 / 921 | 0.9688 / 0.9688 | 20.83 |
| `product` (3) | **3/3** (`0`) | 5,162 / 6,953 | **0.8820** / **0.8820** | **21.30** | **3/3** (`0`) | 5,437 / 7,142 | 0.8724 / 0.8724 | 19.44 |
| `figure` (3) | **3/3** (`0`) | 2,105 / 3,468 | 0.8182 / 0.8182 | 20.37 | **3/3** (`0`) | 2,143 / 3,503 | **0.8247** / **0.8247** | **21.30** |
| `text` (3) | **3/3** (`0`) | 2,437 / 3,258 | 0.8417 / 0.8417 | 19.44 | **3/3** (`0`) | 2,427 / 3,337 | **0.8472** / **0.8472** | **20.37** |
| `infographic` (5) | **5/5** (`0`) | 2,735 / 3,965 | 0.8104 / 0.8104 | 16.11 | **5/5** (`0`) | 2,860 / 3,560 | **0.8269** / **0.8269** | 16.11 |
| `design` (2) | **2/2** (`0`) | 5,768 / 7,217 | 0.6584 / 0.6584 | 11.11 | **2/2** (`0`) | 5,896 / 8,414 | **0.7171** / **0.7171** | **15.28** |
| `face` (4) | **4/4** (`0`) | 9,947 / 14,414 | 0.6734 / 0.6734 | 11.81 | **4/4** (`0`) | 9,356 / 14,294 | **0.6740** / **0.6740** | **14.58** |
| `icon` (2) | 1/2 (`0`)* | 3,325 / 5,064 | 0.2480 / 0.4960 | 6.94 | **2/2** (`0`) | 2,761 / 4,007 | **0.6848** / **0.6848** | **15.28** |
| `anime` (3) | **3/3** (`0`) | 11,171 / 13,701 | 0.5461 / 0.5461 | 12.96 | **3/3** (`0`) | 9,551 / 10,381 | **0.5509** / **0.5509** | **13.89** |
| `vehicle` (2) | **2/2** (`0`) | 8,446 / 9,977 | 0.5222 / 0.5222 | 9.72 | **2/2** (`0`) | 8,285 / 9,930 | **0.5357** / **0.5357** | **13.89** |
| `animal` (3) | **3/3** (`0`) | 13,048 / 14,461 | **0.4924** / **0.4924** | 14.81 | **3/3** (`0`) | 12,401 / 13,882 | 0.4791 / 0.4791 | 14.81 |
| `nature` (4) | 3/4 (`0`)* | 12,068 / 16,389 | 0.3337 / 0.4450 | 9.03 | **4/4** (`0`) | 11,720 / 19,732 | **0.4710** / **0.4710** | **13.19** |
| `art` (4) | 3/4 (`1`)* | 18,248 / 30,000 | 0.3377 / 0.4502 | 9.03 | **4/4** (`0`) | 16,665 / 19,912 | **0.4672** / **0.4672** | **10.42** |
| `building` (5) | **5/5** (`0`) | 12,409 / 14,035 | 0.4397 / 0.4397 | 10.00 | **5/5** (`0`) | 11,143 / 14,230 | **0.4442** / **0.4442** | **11.11** |
| `scene` (5) | **5/5** (`0`) | 12,550 / 20,127 | **0.4847** / 0.4847 | **12.22** | 4/5 (`0`)* | 13,493 / 23,210 | 0.4169 / **0.5211** | 9.44 |

*\*Non-valid items (all non-repetitive): `int4_b32` had `art-001` (hit 30K cap), `icon-004` (XML tag mismatch at 1,585 tok), and `nature-016` (XML tag mismatch at 8,715 tok); `int8_ch` had only `scene-001` (XML tag mismatch at 23,210 tok) and `0/50` capped images.*

### 7B. Physical Cross-Platform Hardware Validation Matrix (Strictly Physical Devices Only)

*All iPhone 15, iQOO Z10R, and OnePlus Pad Lite rows below are **single-fixture (`play_icon.png`) physical smoke tests** (not yet tested on complex multi-thousand-token SVGs on phones). Primary graphs are 100% GPU-delegated (`711/711` + `684/684` + `6,555/6,555` → `LITERT_CL` on both Android Mali devices; 0 runtime CPU-fallback warnings on macOS/WebGPU; iPhone 15 verified via backend selection & cache serialization); lightweight 4-node `vision_adapter` and `embedder` run on CPU XNNPACK inside `litert-lm` by design.*

| Physical Device | SoC / GPU / RAM / OS | Official Runtime | Artifact (`<= 96.0 MiB` static est. for Mobile/Web) | Backend | Init | 2048×2048 Vision | Prefill (`1,060` tok) | Decode | Memory (`GiB` / `MiB`) | Valid XML & SSIM (`play_icon` unless noted) |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| **MacBook Pro M4 Pro** | Apple M4 Pro · 48 GB · macOS 27.3 | `litert-lm==0.21.0` (Dawn/Metal) | `m7-mobile-4k-int4_b32` (`2.734 GB`) | **GPU** | 1.08 s cold | **3.11–3.23 s** | **3,980–4,191 t/s** (`4,136` `play`) | **202.4–224.1 t/s** (`223.3` `play`) | **3.24–3.27 GiB** sampled `phys` | **5/5 valid**, `SSIM = 0.9919` (`play_icon`) |
| **MacBook Pro M4 Pro** | Apple M4 Pro · 48 GB · macOS 27.3 | `litert-lm==0.21.0` | `m7-mobile-4k-int4_b32` (`2.734 GB`) | **CPU (10t)** | 0.17 s | 8.03 s | 1,298.5 t/s | 73.40 t/s | `4.20 GiB` sampled `phys` (`8.30 GiB` RSS) | **Valid**, `SSIM = 0.9919` (`play_icon`) |
| **MacBook Pro M4 Pro** | Apple M4 Pro · 48 GB · macOS 27.3 | `litert-lm==0.21.0` (Dawn/Metal) | `m5-16k-int4_b32` / `int8_ch` | **GPU** | 0.13–0.14 s warm | 3.21–3.25 s | **3,679–3,738 t/s** (`play`) | **203.6 / 199.9 t/s** | `5.14–5.79 GiB` sampled `phys` | **`43/50` / `44/50` (86–88%)** adaptive `8K→16K` |
| **MacBook Pro M4 Pro** | Apple M4 Pro · 48 GB · macOS 27.3 | `litert-lm==0.21.0` (Dawn/Metal) | `m5-32k-int4_b32` / `int8_ch` | **GPU** | 0.14–0.15 s warm | 3.23–3.25 s | **3,062–3,183 t/s** (`play`) | **205.8 / 198.1 t/s** | `8.01–8.53 GiB` sampled `phys` | **`47/50` / `49/50` (94–98%)** adaptive `8K→16K→32K` |
| **MacBook Pro M4 Pro** | Apple M4 Pro · 48 GB · macOS 27.3 | `@litert-lm/core@0.22.0-nightly` | `m7-browser-8k-int4_b32` (`2.736 GB`) | **Chrome WebGPU** | **8.53 s** cold | ~4.1 s (`4.42 s` TTFT) | — | **179.9 approx. tok/s** (`189.5` demo) | **10.67 GiB** (7 Chrome procs) | **Valid**, **`SSIM = 0.9919`** (`32.29 dB`) |
| **MacBook Pro M4 Pro** | Apple M4 Pro · 48 GB · macOS 27.3 | `@litert-lm/core@0.22.0-nightly` | `m7-browser-4k-int4_b32` (`2.734 GB`) | **Chrome WebGPU** | **8.53 s** cold (`8.526 s`) | ~4.0 s (`4.25 s` TTFT) | — | **193.1 approx. tok/s** | **9.99 GiB** (`−1.61 GiB` vs M6) | **Valid**, **`SSIM = 0.9919`** (`32.29 dB`) |
| **MacBook Pro M4 Pro** | Apple M4 Pro · 48 GB · macOS 27.3 | `@litert-lm/core@0.22.0-nightly` | `m7-browser-4k-int4_b128` (`2.507 GB`) | **Chrome WebGPU** | **7.93 s** cold (`7.930 s`) | ~4.0 s (`4.20 s` TTFT) | — | **181.2 approx. tok/s** | **9.05 GiB** (`−2.55 GiB` vs M6) | **Valid**, `SSIM = 0.9867` (`29.28 dB`) |
| **iPhone 15** (`iPhone15,4`) | Apple A16 Bionic · 5.55 GiB (`4,086 MiB` headroom) · iOS 27.3 | `CLiteRTLM v0.21.0` | `m7-mobile-4k-int4_b32` (`2.734 GB`) | **Native Metal GPU** (`residency=false`, warm cache*) | **0.36 s** (retest) / 0.72 s warm | `24.49 s` cool wall · `~33.1 → ~47.4 s` warm back-to-back | **332.0 t/s** (cool) · 323.6 / 271.4 t/s | **32.58 t/s** (cool) · **11.63 → 4.06 t/s** (warm i1→i2) | **`2,321–2,328 MiB`** post-conv `phys` (`1,768–1,775 MiB` free) | **3/3 valid** (2/2 + 1/1 retest, exit `0`), byte-identical, **`SSIM = 0.9935`** |
| **iQOO Z10R** (`I2410`) | MediaTek MT6878 Dimensity 7400 · 7.27 GiB · Android 16 | `litertlm-android:0.21.0` | `m7-mobile-4k-int4_b32` (`2.734 GB`) | **CPU (4t)** | **1.34 s** | 137.1 / 135.7 s | 51.5 / 53.2 t/s | **13.28 / 13.69 t/s** *(beats GPU!)* | `VmHWM 3.46 GiB` (`VmRSS 2.78–3.31 GiB`) | **2/2 valid**, byte-identical, **`SSIM = 0.9921`** |
| **iQOO Z10R** (`I2410`) | MediaTek MT6878 · **ARM Mali-G615 MC2** · Android 16 | `litertlm-android:0.21.0` | `m7-mobile-4k-int4_b32` (`2.734 GB`) | **Mali-G615 GPU (`OpenCL`)** | 30.56 s cold / **6.84 s warm** | **86.6 / 84.3 s** (`79.7 s` warm) | **236.9 / 243.6 / 242.8 t/s** (`4.6×` CPU **prefill-only**) | **11.60 / 12.58 / 12.26 t/s** | `4.47 GiB` `dumpsys gpu`, `2.24 GiB` host `VmHWM` (unified — non-additive) | **3/3 valid**, Mali SSIM **`0.9052 / 0.9845 / 0.9575`**; die `70.9°C` (`SOC` `58.2°C`) |
| **OnePlus Pad Lite** (`OPD2481`) | MediaTek MT6789 Helio G100 · 7.50 GiB · Android 16 | `litertlm-android:0.21.0` | `m7-mobile-4k-int4_b32` (`2.734 GB`) | **CPU (6t)** | **1.64 s** | 227.4 / 227.1 s | 42.5 / 42.3 t/s | **8.29 / 8.34 t/s** | `VmHWM 4.46 GiB` (`VmRSS 3.48–3.62 GiB`) | **2/2 valid**†, byte-identical, **`SSIM = 0.9921`** |
| **OnePlus Pad Lite** (`OPD2481`) | MediaTek MT6789 · **ARM Mali-G57 MC2** · Android 16 | `litertlm-android:0.21.0` | `m7-mobile-4k-int4_b32` (`2.734 GB`) | **Mali-G57 GPU (`OpenCL`)** | 59.47 s cold / **9.00 s warm** | **184.8 / 181.1 / 184.7 s** | **75.4 / 76.4 / 75.6 t/s** (`1.8×` CPU **prefill-only**) | **8.33 / 8.28 / 8.89 t/s** | `4.39 GiB` `dumpsys gpu`, `2.33–2.37 GiB` host `VmHWM` (`2.14–2.17 GiB` `VmRSS`, non-additive) | **3/3 valid**† (`device xml_valid=true` in retest), Mali SSIM **`0.9109 / 0.9912 / 0.9915`** |

*\*iPhone 15 initial cold launch under default residency hit iOS jetsam (`SIGKILL 9`) at the `4,086 MiB` headroom cap; cold-cache launch with `enable_metal_residency_set=false` has not yet been re-tested.*  
*†The initial M7 APK on OnePlus Pad Lite logged `device_xml_valid=false` (Expat quirk) while offline `xmllint`/`svg_validation.py` passed 4/4; the post-remediation `e7344fc` physical re-test confirmed **`device xml_valid=true`** on-device (`SSIM = 0.9915`, `8.89 tok/s`, `9.00 s` warm init).*  
*(MediaTek NPU on both iQOO Z10R and OnePlus Pad Lite was audited via `Backend.NPU` and explicitly rejected as **Unsupported** because stock `litertlm-android:0.21.0` silently fell back `647/711` decoder + `6,551/6,555` vision nodes to CPU `TfLiteXNNPackDelegate`. Raw JSON evidence: `artifacts/milestone7_iphone15_physical_results.json`, `artifacts/milestone7_iqoo_z10r_results.json`, `artifacts/milestone7_oneplus_pad_lite_results.json`, `artifacts/milestone7_post_remediation_mobile_retest.json`, `artifacts/milestone7_browser_mem_experiments.json`, `artifacts/milestone7_browser_demo_smoke.json`, `artifacts/milestone7_mobile4k_macos_eval.json`.)*

---

## Milestone 8A: `deepseek-ai/DeepSeek-OCR-2` (`DeepEncoderV2` + Sparse MoE) Parity & Benchmarks

### 8A.1 Real-Weight PyTorch FP32 & Apple Metal GPU Parity (`artifacts/milestone8a_ocr2_parity_report.json`)

Verified directly against upstream `deepseek-ai/DeepSeek-OCR-2` (`deepencoderv2.py` with explicit 4D causal-flow mask + independent pure-PyTorch Llama-MHA/MoE decoder oracle) on `artifacts/deepseek-ocr-2/assets/fig1.png`, plus a 9-input Metal FP16 sweep (all 5 OCR fixtures + `fig1.png` + solid black/gray/white canvases) and an unscaled RMSNorm ablation:

| Component / Backend | Precision | Full GPU Accel | Size | Cosine Sim | Max Abs Error | Warm Metal Latency |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: |
| **PyTorch `DeepEncoderV2` (`sam_flat`, `qwen2_out`, `projector`, `adapted_257`)** | FP32 | — | — | **`1.00000000`** | `1.26e-05 – 7.53e-05` | — |
| **PyTorch Sparse MoE Decoder (real weights, `seq_len=4`)** | FP32 | — | — | **`1.00000000`** (`top1=True`) | `9.54e-06` | — |
| **LiteRT Metal GPU `DeepEncoderV2`** | `w_fp32 / a_fp32` | **`True`** | `1,828.37 MB` | **`1.00000000`** | `8.19e-05` | `516.9 ms` |
| **LiteRT Metal GPU `DeepEncoderV2`** | `w_fp16 / a_fp32` | **`True`** | **`920.42 MB`** | **`0.99999987`** | `3.87e-03` | `520.5 ms` |
| **LiteRT Metal GPU `DeepEncoderV2`** *(adaptive max-normalized FP16 RMSNorm)* | `w_fp16 / a_fp16` | **`True`** | **`920.42 MB`** | **`0.998338`** on `fig1.png` (**`0.9916–0.9989`** across 9 images/canvases; all `finite=True`) | `2.78e-01` (`fig1`) | **`367.3 ms`** |
| **Ablation: Unscaled Standard RMSNorm on Metal FP16** | `w_fp32 / a_fp16` | `True` | — | `0.092970` *(Qwen2 layers 2–23 reach `max_abs = 649.25`, overflowing FP16)* | — | — |

### 8A.2 End-to-End OCR Quality, Latency & Memory Benchmarks (Desktop, Browser WebGPU & Physical Mobile)

Evaluated with stripped prompts matching upstream `modeling_deepseekocr2.py:251-252` (`<image_soft_token>\n<|grounding|>Convert the document to markdown.`), greedy decoding (`temperature = 0.0`), and symmetric plain-text normalization (`scripts/benchmark_deepseek_ocr2.py`, verified `CER = 0.0000` self-identity across all 5 fixtures).

> **Scope & Limitations Disclosure:** Released 1024 px bundles execute **single-view global OCR (`257` vision tokens)** without upstream's dynamic multi-crop tiling (`crop_mode=True`, 2–6 local crops) or `no_repeat_ngram_size=20`. Single-page-per-turn inference is recommended (passing two images with `max_num_images=2` runs without crashing but only transcribes one page body). Warm TTFT on native M4 Pro averages fixtures `2–5` (excluding cold-pipeline fixture 1); memory reports **max post-conversation `phys_footprint` / peak host RSS** (`artifacts/milestone8a_bench_*.json`, `artifacts/milestone8a_browser_webgpu_ocr2.json`, `artifacts/milestone8a_figure_mode_fig1.json`, `artifacts/milestone8a_iphone15_ocr2_results.json`, `artifacts/milestone8a_oneplus_pad_lite_ocr2_results.json`).

| Device / Profile & Runtime | Disk Size | Max Static Active Tensor | Cold / Warm Init | Warm TTFT / Est. Vision Overhead | Mean Prefill | Mean Decode | Max Post-Conv Footprint / Peak RSS | OCR Accuracy (Symmetric CER / Char Sim) | Notes |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | :--- | :---: | :--- |
| **M4 Pro** — `deepseek-ocr-2-8k-int4_b32` (`litert-lm==0.21.0`, GPU) | `2.963 GB` | `157.81 MiB` | `1.15 s` / **`0.10 s`** | **`0.55 s`** warm (`0.81 s` all-5) | `1,785 t/s` | **`231.2 t/s`** | `3.23 GiB` / `3.35 GiB` | **`0.0099` / `99.02%`** (5-doc) | **`CER = 0.0000` on 3/5 docs** (abstract, table, 2-col news); `code`: `0.0179`; `invoice`: `0.0317` |
| **M4 Pro** — `deepseek-ocr-2-8k-int8_ch` (`litert-lm==0.21.0`, GPU) | `3.880 GB` | `157.81 MiB` | `1.46 s` / `0.12 s` | **`0.56 s`** warm (`0.81 s` all-5) | `1,782 t/s` | `219.0 t/s` | `2.98 GiB` / `4.23 GiB` | `0.0236` / `97.65%` (5-doc) | `CER = 0.0000` on abstract & table; `code`: **`0.0159`**; drops news masthead (`0.0704`) |
| **M4 Pro** — `deepseek-ocr-2-mobile-4k-int4_b32` (`litert-lm==0.21.0`, GPU) | `2.813 GB` | **`78.91 MiB`** | `1.05 s` / **`0.09 s`** | **`0.55 s`** warm (`0.81 s` all-5) | `1,825 t/s` | **`246.5 t/s`** | **`2.61 GiB`** / `3.19 GiB` | **`0.0195` / `98.06%`** (5-doc) | **`CER = 0.0000` on 3/5 docs** (abstract, table, 2-col news); `code`: `0.0657` |
| **M4 Pro** — `deepseek-ocr-2-mobile-4k-int4_b32` (`litert-lm==0.21.0`, CPU 8t) | `2.813 GB` | **`78.91 MiB`** | **`0.13 s`** / `0.11 s` | `1.32 s` warm (`1.42 s` all-5) | `735 t/s` | `85.2 t/s` | `3.46 GiB` / **`7.85 GiB` RSS** | **`0.0195` / `98.06%`** (5-doc) | Matches M4 Pro mobile-profile GPU CER identically across all 5 docs |
| **M4 Pro (Chrome WebGPU)** — `deepseek-ocr-2-browser-8k-int4_b32` (`@litert-lm/core@0.22.0-nightly.20261220`) | `2.815 GB` | **`78.91 MiB`** | `13.87 s` cold | **`0.85 s`** all-5 mean (`0.84 s` warm, `2.06–2.90 s` wall) | — | **`208.9 chunks/s`** | — | **`0.0195` / `98.06%`** (5-doc) | Full 5-fixture live Chrome WebGPU run (`0` page errors); matches mobile-profile native accuracy identically |
| **Physical iPhone 15** (`iPhone15,4`, 5.55 GiB, iOS 27.3) — `mobile-4k-int4_b32` (`CLiteRTLM v0.21.0`, Metal GPU, `--no-residency`) | `2.813 GB` | **`78.91 MiB`** | `23.22 s` cold / **`0.83 s`** warm | `14.24 / 16.69 s` wall (`invoice`) · `16.37 s` (`table` i1*) | `77.8 / 236.8 t/s` (`invoice`) | **`38.18 / 26.78 t/s`** (`invoice`) · `27.41 / 20.73 t/s` (`table`) | **`1,783–1,801 MiB`** `phys` (`2.24–2.26 GiB` proc-avail) | **`0.0000`** (`table`, 2/2) · `0.0317` (`invoice`, 2/2) | **2-fixture physical smoke (4/4 pass, exit `0`, 0 jetsam even on cold-cache launch!)**; byte-identical repeats |
| **Physical OnePlus Pad Lite** (`OPD2481`, Helio G100, 7.50 GiB, Android 16) — `mobile-4k-int4_b32` (`litertlm-android:0.21.0`, CPU 6t) | `2.813 GB` | **`78.91 MiB`** | `2.29 s` | `39.87 / 37.54 s` est. vis (`86.42 / 83.61 s` wall) | `24.4 / 25.2 t/s` | `9.56 / 9.61 t/s` | `VmHWM 4,607 MiB` | `0.0317` (`invoice`, 2/2) | **1-fixture physical smoke (2/2 pass, `thermal 0->0`)**; byte-identical repeats |
| **Physical OnePlus Pad Lite** (`OPD2481`, **ARM Mali-G57 MC2**) — `mobile-4k-int4_b32` (`litertlm-android:0.21.0`, OpenCL GPU) | `2.813 GB` | **`78.91 MiB`** | `59.02 s` cold / **`8.43 s`** warm | `32.30 / 31.64 s` est. vis (`71.92 / 75.75 s` wall) | **`40.5–41.4 t/s`** (`1.65×` CPU) | **`10.16 / 9.05 t/s`** (`invoice`) · `8.67 t/s` (`table`) | **`VmHWM 1,680–1,706 MiB`** (`2.7×` lower host RSS) | **`0.0000`** (`table`, 1/1) · `0.0317` (`invoice`, 2/2) | **2-fixture physical smoke (3/3 pass, `thermal 0->0`, 0 fallbacks):** `711/711` prefill, `684/684` decode, **`3,577/3,577` `DeepEncoderV2`** → 1 `LITERT_CL` partition each |

*\*On iPhone 15, `table` iter 2 ran immediately as the 4th consecutive GPU run under `thermal=2` (`189.46 s` wall, `20.73 tok/s` decode, `thermal 2->0`), still completing cleanly with exit code `0` and byte-identical `CER = 0.0000` output. Android `est. vis` (`vis_s`) is `wall_ttft - dec_ttft` (estimated vision + preprocessing overhead).*
*(Also verified `--mode figure` on official `deepseek-ai/DeepSeek-OCR-2/assets/fig1.png` in `artifacts/milestone8a_figure_mode_fig1.json`: `init = 1.067 s`, `wall = 2.322 s`, `prefill = 1,684.7 tok/s`, `decode = 222.3 tok/s`, `108` tokens.)*
