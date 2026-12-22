# Phase B: Mobile Feasibility Report (iOS & Android)

> **Scope & Honesty Standard:** This report strictly separates **verified execution on Apple Silicon macOS / Xcode iOS 27.3 Simulator / Android 16 (`android-36`) ARM64 Emulator** from **unverified physical smartphone/tablet silicon**. Physical iPhone/iPad (A17/A18/A19/M-series iPadOS) and physical Android (Snapdragon Adreno / Dimensity Mali) deployments are NOT claimed as verified until run directly on hardware.

---

## 1. Executive Summary

| Platform | Stock SDK Inspected | Verification Level | Existing Immutable `m4-8k-int4_b32` (`2.884 GB`) Status | Key Constraints / Next Requirements |
| :--- | :--- | :--- | :--- | :--- |
| **iOS / iPadOS (Simulator)** | `CLiteRTLM.xcframework v0.21.0` (`ios-arm64-simulator`, C API `1.2.0`) | **VERIFIED LIVE** inside Xcode 27.3 `iPad Pro 13-inch (M5)` Simulator (`iOS 27.3`) | **PASSES END-TO-END** with **zero edits** on BOTH **Metal GPU+GPU** (`68.2 tok/s` warm, `2,949 tok/s` prefill, `0` CPU fallback, `SSIM = 0.9943`) AND **CPU+CPU 6t** (`19.4 tok/s`, `4.10 GB` `phys_footprint`, `SSIM = 0.9551`) | Simulator uses paravirtualized Metal (no Metal Residency Sets) and host RAM; physical iPhone jetsam (~4.0–5.5 GB on 8 GB phones) needs physical device testing + likely 4K context profile on 8 GB phones; 12–16 GB iPhone Pro / M-series iPads fit 8K–16K cleanly. |
| **iOS / iPadOS (Physical Hardware)** | `CLiteRTLM.xcframework v0.21.0` (`ios-arm64`, 51.16 MB) | **Binary symbol audit only** (no physical device attached) | **Untested on physical silicon** (same binary ops verified: `gpu_model_builder_moe_util`, `odml.sdpa_transposed`, `odml.cache_update`, `renormalized_top_weights`, `FastVlm`, `Metal`, `XNNPACK`, `YNNPACK`) | Must test real iOS jetsam headroom (`os_proc_available_memory()`), Metal `maxBufferLength`, thermal throttling, and Xcode `com.apple.developer.kernel.increased-memory-limit` entitlement on physical hardware. |
| **Android (ARM64 Emulator)** | `litertlm-android-0.21.0.aar` (`jni/arm64-v8a/liblitertlm_jni.so`, 10.01 MB) + Android 16 (`android-36`, `arm64-v8a`) AVD | **SDK binary audit + live emulator runtime inspection** (no Gradle/Android build-tools or `litert_lm_main.android_arm64` binary in upstream v0.21.0 release) | **Untested end-to-end on Android** — `android-36` emulator ships **zero `libOpenCL.so`** (ANGLE/Vulkan SwiftShader only), and upstream v0.21.0 ships `litert_lm_main.android_x86_64` (no `arm64` CLI binary) | Android GPU requires physical Adreno/Mali device with `libOpenCL.so` (`<uses-native-library>`) AND a mobile-budgeted artifact clearing `128 MiB` `maxStorageBufferBindingSize` (Section 4). |
| **Android (Physical Hardware)** | `com.google.ai.edge.litertlm:litertlm-android:0.21.0` (`minSdkVersion=24`) | **Theoretical / prior upstream evidence only** | **Not yet tested on physical Android hardware** | 128 MiB Adreno storage buffer limit hits `INT8` `lm_head`/`embed_tokens` (`157.81 MiB`) and `chunk_h=4` SAM global scores (`192.0 MiB` FP16); OpenCL INT4 `CUSTOM "moe"` requires real Adreno/Mali verification. |

---

## 2. Verified Live iOS 27.3 Simulator Results (`CLiteRTLM.xcframework v0.21.0`)

### 2.1 SDK Binary Audit (`ios-arm64` and `ios-arm64-simulator`)
Both device (`ios-arm64`, `51.16 MB`) and simulator (`ios-arm64-simulator`, `47.51 MB`) slices of unmodified stock `CLiteRTLM.xcframework` (`v0.21.0`, C API `1.2.0`) contain all required Unlimited-SVG runtime primitives:
- Sparse MoE GPU builder (`gpu_model_builder_moe_util`), unnormalized top-k routing (`renormalized_top_weights`), fused attention (`odml.sdpa_transposed`, `odml.cache_update`), multimodal vision pipeline (`FastVlm`), Metal GPU delegate (`150` strings), WebGPU delegate (`9`), XNNPACK (`57`), and YNNPACK (`5`).

### 2.2 Live Multimodal Execution (`scripts/ios_sim_probe.c` → `artifacts/milestone6_ios_sim_results.json`)
Compiled as a native `arm64-apple-ios17.0-simulator` Mach-O executable linking stock `CLiteRTLM.framework`, executed inside booted **Xcode 27.3 `iPad Pro 13-inch (M5)` Simulator (`iOS 27.3`)** via `xcrun simctl spawn` against the **immutable, unmodified `artifacts/unlimited-svg-m4-8k-int4_b32.litertlm` (`2.884 GB`)** on `tests/fixtures/play_icon.png` (`2048 × 2048`):

| iOS Simulator Run | Backends (`dec`/`vis`) | `engine_create` | `send_message` Total | Decoder TTFT | Prefill (`1,060` tok) | Decode (`play_icon`) | GPU→CPU Fallback | Process `phys_footprint` | Strict XML Valid | Rendered SSIM / PSNR |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: | :---: |
| **`gpu_gpu_cold`** | Metal GPU / Metal GPU | 4.685 s | 8.544 s | 0.373 s | **2,980.7 tok/s** | 57.49 tok/s (`242` tok) | **No (`0` ops)** | `0.223 GB`* | **Yes (`603` B)** | **`0.9943` / `34.02 dB`** |
| **`gpu_gpu_warm`** | Metal GPU / Metal GPU | **1.176 s** | **7.718 s** | **0.374 s** | **2,949.1 tok/s** | **68.19 tok/s** (`242` tok) | **No (`0` ops)** | `0.220 GB`* | **Yes (`603` B)** | **`0.9943` / `34.02 dB`** |
| **`cpu_cpu_cold`** | CPU 6t / CPU 6t | 0.343 s | 22.095 s | 2.355 s | 460.3 tok/s | 19.40 tok/s (`222` tok) | N/A | **4.099 GB** | **Yes (`551` B)** | `0.9551` / `18.34 dB` |

*\*Important Simulator Measurement Caveat:*
1. **Paravirtualized Metal GPU memory accounting:** Inside iOS Simulator, `MTLBuffer` allocations live in the macOS host `SimRenderServer` / paravirtualized Metal service rather than the spawned iOS simulator child process's `task_vm_info.phys_footprint` (`0.220 GB` reflects only CPU-side overhead). True total memory on a physical iOS device will closely track macOS unified `phys_footprint` (**`3.70 GB` warm / `4.27 GB` cold** for 8K `int4_b32`, matching the Simulator CPU run's `4.099 GB`).
2. **Paravirtualized Metal throughput:** Simulator logs `Failed to create Metal Residency Set: (null)` and routes Metal commands through Simulator paravirtualization, yielding `68.2 tok/s` vs `209.6 tok/s` native macOS Metal on the same M4 Pro. Physical Apple Silicon iPad (M4/M5) and iPhone (A18 Pro/A19 Pro) support hardware Metal natively, so actual speed will depend on physical GPU bandwidth (~120–153 GB/s on M4/M5 iPad Pro vs ~60 GB/s on A18 Pro iPhone).
3. **Byte-identical SVG output:** The iOS Simulator Metal GPU SVG (`#2460ed`, 603 bytes, 9 elements, `SSIM = 0.9943`, `PSNR = 34.02 dB`) is **byte-for-byte identical** to native macOS Metal GPU and Chrome WebGPU output!
4. **C API integration pitfall discovered:** Calling `litert_lm_conversation_create(engine, NULL, &conv)` in C API `1.2.0` fails with `INVALID_ARGUMENT: Vision executor should not be null, please TryLoadingVisionExecutor() first.` because `c/conversation.cc` only calls `EnableConfiguredModalities()` when a non-NULL `LiteRtLmConversationConfig*` is supplied. Passing a default `litert_lm_conversation_config_create(&cfg)` resolves this cleanly.

---

## 3. Android SDK Binary Audit & Android 16 Emulator Inspection

### 3.1 Stock Maven Artifact Inspection (`com.google.ai.edge.litertlm:litertlm-android:0.21.0`)
- **AAR size:** `9.78 MB` (`minSdkVersion = 24`)
- **Native libraries:** `jni/arm64-v8a/liblitertlm_jni.so` (`10.01 MB`), `jni/x86_64/liblitertlm_jni.so` (`11.17 MB`).
- **Verified native symbols in `arm64-v8a/liblitertlm_jni.so`:**
  - `third_party/ml_drift/common/gpu_model_builder_moe_util.cc` (**present**)
  - `odml.sdpa_transposed` (**present**)
  - `OpenCL` (`27` strings — primary Android ML Drift GPU backend), `WebGPU` (`6` strings — Dawn fallback), `Vulkan` (`0` direct ML Drift Vulkan strings).
- **Verified Kotlin public classes in `classes.jar`:** `Engine`, `EngineConfig`, `Backend`, `Conversation`, `ConversationConfig`, `Message`, `Contents`, `Content`, `ActivationDataType`, `ModelInfo`, `BenchmarkInfo`, `ExperimentalFlags`.
- **AndroidManifest requirement:** The stock AAR manifest does **not** declare vendor OpenCL libraries. Apps targeting Android GPU must explicitly declare inside `<application>`:
  ```xml
  <uses-native-library android:name="libOpenCL.so" android:required="false" />
  <uses-native-library android:name="libOpenCL-pixel.so" android:required="false" />
  <uses-native-library android:name="libvndksupport.so" android:required="false" />
  ```

### 3.2 Live Android 16 (`android-36`, `arm64-v8a`) Emulator Environment Inspection
Booted local AVD `medium_phone` (`system-images/android-36/google_apis_playstore/arm64-v8a`, `emulator 37.3.10`, `adb 37.0.3`, `-memory 4096`):
- **OS / Kernel:** Android 16, `Linux 6.6.66-android15 aarch64`, `3,920 MiB` RAM (`1,658 MiB` free at idle; default AVD config is only `2,048 MiB` RAM and `6 GB` `/data` partition — insufficient for a `2.88 GB` model without increasing `-memory 8192` and `-partition-size 12288`).
- **GPU driver check:** `/vendor/lib64/libOpenCL*` and `/system/vendor/lib64/libOpenCL*` **do not exist** in the Android emulator; only virtualized ANGLE OpenGL ES 3.1 / Vulkan 1.3 (`SwiftShader`) is exposed.
- **Why end-to-end Android binary execution was not run locally:** Upstream `google-ai-edge/LiteRT-LM v0.21.0` releases publish `litert_lm_main.android_x86_64` (x86_64 only, no `android_arm64` CLI binary), and the local macOS host has only Android `emulator` + `platform-tools` + `android-36/arm64-v8a` image (no `build-tools`, `platforms`, `ndk`, or `gradle` installed to compile an Android APK wrapping `litertlm-android-0.21.0.aar`).
- **Implication:** Even if an Android APK were built for the emulator, it could only exercise **CPU XNNPACK/YNNPACK** (no OpenCL GPU). Real Android GPU validation **requires a physical Android flagship** (e.g., Snapdragon 8 Elite / Gen 3 Adreno or MediaTek Dimensity Immortalis with `libOpenCL.so` and 12–16 GB RAM).

---

## 4. Mobile GPU Buffer-Size Limit Audit (`128 MiB` Threshold)

Many mobile GPUs (especially Qualcomm Adreno 740/750 OpenCL & mobile WebGPU, tracked in `google-ai-edge/LiteRT-LM#3866`) enforce a **`128 MiB` (`134,217,728` B)** `maxStorageBufferBindingSize` / per-buffer limit, whereas Apple Silicon Metal allows `1–4 GiB+`. Direct inspection of every active GPU-path tensor across our immutable artifacts (`artifacts/milestone6_mobile_buffer_audit.json`, excluding the CPU-only `odml.sdpa_transposed.impl` fallback subgraph):

| Tensor / Buffer | Section | Shape & Dtype | Effective GPU Size | Fits `128 MiB`? | Artifact-Level Fix for Mobile Profile |
| :--- | :--- | :--- | ---: | :---: | :--- |
| **SAM Global Attention Chunk Scores (`chunk_h=4`)** | `tf_lite_vision_encoder` | `[12, 512, 16384]` (`fp16` act) | **192.00 MiB** (`384 MiB` FP32) | **NO** | Export mobile vision profile with **`--vision-chunk-h 2`** → **`96.00 MiB`** (`< 128 MiB`!) |
| **`lm_head` projection weights** | `tf_lite_prefill_decode` | `INT8[129280, 1280]` | **157.81 MiB** | **NO** | Quantize `lm_head` to **INT4-b32** (`~83 MiB`) or split vocab head into 2× `[64640, 1280]` (`78.91 MiB` each) |
| **`embed_tokens` lookup table** | `tf_lite_embedder` | `INT8[129280, 1280]` | **157.81 MiB** | **NO** | Quantize `embed_tokens` to **INT4-b32** (`~83 MiB`) or run `tf_lite_embedder` on CPU |
| **32K KV cache tensors (`24×`)** *(32K profile only)* | `tf_lite_prefill_decode` | `FLOAT32[1, 10, 32768, 128]` | **160.00 MiB** each | **NO** | Use **≤ 16K context** on mobile (`80.00 MiB` @ 16K, `40.00 MiB` @ 8K, `20.00 MiB` @ 4K) |
| **32K prefill mask** *(32K profile only)* | `tf_lite_prefill_decode` | `FLOAT32[1, 1, 1060, 32768]` | **132.50 MiB** | **NO** | Use **≤ 16K context** (`66.25 MiB` @ 16K, `33.13 MiB` @ 8K) |
| **SAM Local Window-14 Scores** | `tf_lite_vision_encoder` | `[100, 12, 196, 196]` (`fp16` act) | **87.92 MiB** | **Yes** | Already `< 128 MiB` |
| **SAM Patch / MLP Activations** | `tf_lite_vision_encoder` | `[1, 128, 128, 3072]` (`fp16` act) | **96.00 MiB** | **Yes** | Already `< 128 MiB` |
| **MoE Expert Weights (`int8_ch`)** | `tf_lite_prefill_decode` | `INT8[896, 64, 1, 1280]` | **70.00 MiB** | **Yes** | Already `< 128 MiB` |
| **MoE Expert Weights (`int4_b32`)** | `tf_lite_prefill_decode` | `INT4[896, 64, 1, 1280]` | **35.00 MiB** (+2.2 MiB scales) | **Yes** | Already `< 128 MiB` |
| **8K / 16K KV Cache Tensors (`24×`)** | `tf_lite_prefill_decode` | `FLOAT32[1, 10, C, 128]` | **40.00 / 80.00 MiB** | **Yes** | Already `< 128 MiB` |

> **Key Insight:** Every single `>128 MiB` buffer in our `8K`/`16K` `int4_b32` artifacts is solvable purely at the **artifact level** (zero C++ runtime changes required) via `--vision-chunk-h 2` + INT4/split vocab tables!

---

## 5. Mobile Memory Headroom & Recommended Context Profiles

Measured unified `phys_footprint` on macOS Apple Silicon (FP32 decoder activations + FP32 KV cache + `841 MB` FP16 vision encoder + `int4_b32` MoE):

| Context Profile | Disk Size (`int4_b32`) | FP32 KV Cache Total | Measured Warm `phys_footprint` (M4 Pro) | Cold Init Peak `phys_footprint` | iOS 8 GB Device (Jetsam ~4.0–5.5 GB*) | iOS / iPadOS 12–16 GB (M-series iPad / Pro iPhone) | Android 12 GB Flagship | Android 16 GB Flagship |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: |
| **4K** *(Proposed Mobile Profile)* | ~2.88 GB | `0.48 GB` | **~3.2 GB** *(est.)* | ~3.7 GB *(est.)* | Tight / Possible* | Comfortable | Comfortable (CPU / mobile-tuned GPU) | Comfortable |
| **8K** (`m4-8k-int4_b32`) | **2.884 GB** | `0.96 GB` | **3.70 GB** *(measured)* | **4.27 GB** *(measured)* | Marginal (risks jetsam during cold shader compile) | **Recommended** (verified on iOS 27.3 Simulator) | Tight on GPU (OOM risk on compile); CPU viable | **Recommended** (with 128 MiB artifact tuning) |
| **16K** (`m5-16k-int4_b32`) | **2.888 GB** | `1.92 GB` | **5.14 GB** *(measured)* | ~5.7 GB *(measured)* | Exceeds jetsam | **Recommended** (16 GB M4/M5 iPad Pro) | Not recommended | Viable (CPU / tuned GPU) |
| **32K** (`m5-32k-int4_b32`) | **2.896 GB** | `3.84 GB` | **8.02 GB** *(measured)* | ~8.5 GB *(measured)* | Exceeds jetsam | 16 GB iPad Pro only (tight) | Exceeds budget | Marginal (desktop/Mac target) |

*\*Requires `com.apple.developer.kernel.increased-memory-limit` entitlement on iOS/iPadOS. Note also that prior upstream testing of `Unlimited-OCR-2` (`int8_ch`) hit `5.95 GB` during GPU engine build and OOM'd on a 12 GB Galaxy S26 — confirming `int4_b32` (`−0.92 GB` smaller than `int8_ch`) is mandatory for mobile.*

---

## 6. Mobile Packaging & Next Steps Checklist

1. **iOS / iPadOS (Highest Readiness):**
   - Existing immutable `unlimited-svg-m4-8k-int4_b32.litertlm` ALREADY runs end-to-end on unmodified `CLiteRTLM.xcframework v0.21.0` in iOS 27.3 Simulator (`Metal GPU+GPU` at `68.2 tok/s`, `SSIM = 0.9943`).
   - Next physical validation step: build a minimal SwiftUI/iOS test app with `com.apple.developer.kernel.increased-memory-limit` + `CLiteRTLM.xcframework` (`ios-arm64`), test on a real 8 GB iPhone and 16 GB M4/M5 iPad Pro, and add a `4096`-token context option (`--max-seq-len 4096`) if 8 GB iPhones hit jetsam at 8K.
2. **Android (Requires Mobile-Budgeted Artifact + Physical Adreno/Mali Test):**
   - Add a `--mobile-128mib` build preset (`--vision-chunk-h 2`, INT4 or split `lm_head`/`embed_tokens`, `max_seq_len <= 8192`) so zero GPU tensors exceed `128 MiB`.
   - Test `com.google.ai.edge.litertlm:litertlm-android:0.21.0` on a physical 12–16 GB Snapdragon (OpenCL) and Dimensity device to verify Adreno/Mali OpenCL `CUSTOM "moe"` INT4-b32 correctness and peak RAM during shader compilation.
