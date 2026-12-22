# [ARCHIVED — NOT FILED] Upstream Feature / Optimization Request (`google-ai-edge/LiteRT-LM`): Release Main Decoder Host Memory After WebGPU Compilation

> **Status:** **ARCHIVED — NOT FILED UPSTREAM** (withheld after source audit against `google-ai-edge/LiteRT-LM` commit [`fc17a813`](https://github.com/google-ai-edge/LiteRT-LM/commit/fc17a81321127fa4c75e377980af1991c6f475a2)).  
> **Why withheld:**
> 1. **Debunked `ReleaseWeights` premise:** Direct inspection of [`runtime/components/model_resources_streaming.cc#L354-L368`](https://github.com/google-ai-edge/LiteRT-LM/blob/fc17a81321127fa4c75e377980af1991c6f475a2/runtime/components/model_resources_streaming.cc#L354-L368) and [`model_resources_streaming.h#L284-L325`](https://github.com/google-ai-edge/LiteRT-LM/blob/fc17a81321127fa4c75e377980af1991c6f475a2/runtime/components/model_resources_streaming.h#L284-L325) proved that `ModelResourcesStreaming::ReleaseWeights()` only erases external `TFLiteWeights` storage and does **not** touch inline `model_buffers_` (the vision release log line prints even when an all-inline package has zero external storage to reclaim).
> 2. **External decoder streaming already exists:** [`runtime/core/engine_advanced_impl.cc#L1034-L1043`](https://github.com/google-ai-edge/LiteRT-LM/blob/fc17a81321127fa4c75e377980af1991c6f475a2/runtime/core/engine_advanced_impl.cc#L1034-L1043) already streams external decoder weights during GPU compilation; the real blocker preventing external weight streaming on WebGPU is the mixed inline+external quantized weight bug filed separately in [upstream-issue-webgpu-upload-weights-and-host-memory.md](upstream-issue-webgpu-upload-weights-and-host-memory.md).
> 3. **Measurement attribution caveats & existing issue:** Existing [`google-ai-edge/LiteRT#13030`](https://github.com/google-ai-edge/LiteRT/issues/13030) already tracks WebGPU Wasm heap retention. Additionally, the 7-process Chrome measurements below used 500 ms polling (RSS recorded at peak `phys_footprint`, final reading taken after `engine.close()`) and cannot distinguish live model allocations from reusable Wasm heap capacity or GPU staging buffers. Reconsider only after the `UploadWeightsOnWeb` bug lands and per-stage Wasm heap (`HEAPU8.byteLength`) vs GPU process allocation profiling is captured.
>
> *(Preserved below for local benchmark record only.)*

---

## Summary

Running `2.34–2.55 GiB` (`2.51–2.74 GB`) multimodal MoE `.litertlm` models end-to-end in Google Chrome WebGPU via unmodified `@litert-lm/core@0.22.0-nightly.20261220` achieves strong throughput (`179.9–193.1 approx. tok/s [chunks/s]` on Apple M4 Pro), but aggregate Chrome unified memory (`phys_footprint` summed across all 7 Chrome processes) remains **`9.05–10.67 GiB`** (`6.91–7.67 GiB` host RSS), compared to **`3.24–3.70 GiB`** single-process `phys_footprint` on native macOS `litert-lm==0.21.0`.

In the existing `@litert-lm/core` runtime logs, the vision encoder explicitly releases its host weight memory immediately after compilation:

```text
I1221 19:49:38.747000 2527872 engine_advanced_impl.cc:1172] Main model compiled.
...
I1221 19:49:40.990000 2527872 engine_advanced_impl.cc:1230] Vision executor created.
I1221 19:49:40.991000 2527872 engine_advanced_impl.cc:1238] Released host memory for vision encoder weights.
```

No analogous host-memory release log appears for the main decoder model (`tf_lite_prefill_decode`) after `Main model compiled.`.

We request:
1. Heap/allocation profiling of post-compile WebGPU memory ownership for `tf_lite_prefill_decode` (WASM linear memory, cached FlatBuffer / Emscripten staging buffers, and WebGPU `GPUBuffer`s), and
2. Extending the existing post-compile host-weight release mechanism (`engine_advanced_impl.cc:1238`) to the main decoder model once GPU compilation and weight upload complete.

---

## Measured Memory Data (Apple M4 Pro, 48 GB Unified Memory)

All `phys_footprint` and RSS values below are reported in binary **`GiB` (`1 GiB = 1024^3 bytes`)**, measured via macOS `proc_pid_rusage` (`phys_footprint`) on macOS 27.3 (`arm64`), Apple M4 Pro (48 GB).

| Runtime & Configuration | File Size | Scope of Memory Measurement | Peak `phys_footprint` (`GiB`) | End `phys_footprint` (`GiB`) | Peak Host RSS (`GiB`) | Decode Throughput |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `@litert-lm/core@0.22.0-nightly.20261220` (`8K int4_b32`, all-inline) | `2.55 GiB` (`2.736 GB`) | **7-process Chrome aggregate** | **`10.67 GiB`** (`10.665`) | `10.67 GiB` (`10.671`) | `7.67 GiB` (`7.672`) | `179.9 approx. tok/s (chunks/s)` |
| `@litert-lm/core@0.22.0-nightly.20261220` (`4K int4_b32`, all-inline) | `2.55 GiB` (`2.734 GB`) | **7-process Chrome aggregate** | **`9.99 GiB`** (`9.989`) | `9.99 GiB` (`9.989`) | `7.63 GiB` (`7.629`) | `193.1 approx. tok/s (chunks/s)` |
| `@litert-lm/core@0.22.0-nightly.20261220` (`4K int4_b128`, all-inline) | `2.34 GiB` (`2.507 GB`) | **7-process Chrome aggregate** | **`9.05 GiB`** (`9.052`) | `9.05 GiB` (`9.054`) | `6.91 GiB` (`6.909`) | `181.2 approx. tok/s (chunks/s)` |
| Native `litert-lm==0.21.0` (`8K int4_b32` / `int4_b128`, macOS GPU) | `2.47–2.69 GiB` (`2.66–2.88 GB`) | **1-process native** | **`3.70 GiB`** | — | — | `205–210 tok/s` |
| Native `litert-lm==0.21.0` (`4K int4_b32`, macOS GPU) | `2.55 GiB` (`2.734 GB`) | **1-process native** | **`3.24 GiB`** (`3.245`) | — | `3.27 GiB` | `223.3 tok/s` |

### Methodological Caveats
- **7-process Chrome aggregate vs 1-process native:** The Chrome figures sum `phys_footprint` across all 7 Chrome processes (browser, GPU, renderer/worker, and utility processes), whereas the native `litert-lm` baseline is a single process. A portion of the gap is therefore expected Chromium multi-process and Dawn/ANGLE WebGPU overhead rather than `LiteRT-LM` alone.
- **Consumer hardware extrapolation:** All measurements above were collected on a 48 GB MacBook Pro M4 Pro. Any implication that `9.05–10.67 GiB` Chrome footprint limits comfort on 16 GB laptops (once OS and other browser tabs are included) is an **extrapolation** from 48 GB measurements, not a direct measurement on a 16 GB host.

---

## Hypothesis (Pending Heap / Allocation Profiling)

We have **not** yet profiled the per-allocator breakdown inside Emscripten WASM linear memory vs Chromium's GPU process. As a **working hypothesis pending heap/allocation profiling**:

1. Because `WeightLoader::UploadWeightsOnWeb` currently fails on mixed inline + `TFLiteWeights` packages (see [upstream-issue-webgpu-upload-weights-and-host-memory.md](upstream-issue-webgpu-upload-weights-and-host-memory.md)), multimodal MoE models must currently be packed all-inline (`weights_in_model_graph=True`), placing a `1.46–1.68 GiB` (`1.57–1.80 GB`) `tf_lite_prefill_decode` FlatBuffer in host memory during `Engine.create()`.
2. The console logs show `engine_advanced_impl.cc:1238] Released host memory for vision encoder weights.` after `Vision executor created.`, and end-of-run Chrome RSS remains nearly flat relative to peak (`7.675 GiB` vs `7.672 GiB` peak on `8K int4_b32`; `6.916 GiB` vs `6.909 GiB` peak on `4K int4_b128`), suggesting that host-side copies of the main decoder FlatBuffer and/or Emscripten/JS staging buffers may remain resident after WebGPU shader compilation and buffer upload complete.

Before committing to a specific reduction target, heap/allocation profiling should quantify how much of the `6.91–7.67 GiB` Chrome host RSS resides in:
- Emscripten WASM linear memory (retained `TFLiteModel` section bytes / FlatBuffer arena),
- JS-side `ArrayBuffer` / cached section copies, and
- Chromium GPU / Metal staging or driver allocations.

---

## Requested Enhancements

1. **Profile & release main decoder host weight bytes after WebGPU compilation:** Mirror the existing `engine_advanced_impl.cc:1238` vision-encoder host-memory release path for `tf_lite_prefill_decode` (and `tf_lite_embedder` when GPU-compiled) once WebGPU compilation and weight upload succeed.
2. **Enable streaming external weight upload for mixed layouts:** Fixing `WeightLoader::UploadWeightsOnWeb` (linked bug report) would further allow `tf_lite_prefill_decode` to stream `TFLiteWeights` chunks into `GPUBuffer`s without keeping the full decoder weights contiguous in the FlatBuffer.
