# Mobile Feasibility & Physical Device Validation Report (iOS & Android)

> **Verification & Honesty Standard:** Only **physical hardware** that executed the complete multimodal `2048 × 2048` image-to-SVG pipeline end-to-end without silent CPU fallback qualifies as a supported target. Xcode Simulator runs, Android Emulator runs, binary symbol audits, and compilation alone do **not** count as supported targets. All three mobile devices owned for this project (**iPhone 15**, **iQOO Z10R**, and **OnePlus Pad Lite**) have now been physically tested end-to-end.

---

## 1. Physical Mobile Hardware Compatibility Matrix (Verified Only)

| Physical Device | SoC / GPU / RAM / OS | Stock Runtime | Artifact Profile | Backend | Status | Init | 2048×2048 Vision | Prefill (`1,060` tok) | Decode (`play_icon`) | Memory | Thermal | Visual Fidelity (`play_icon`) |
| :--- | :--- | :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | :--- | :---: | :---: |
| **iPhone 15** (`iPhone15,4`) | Apple A16 Bionic (6c CPU, 5c Metal GPU) · 5.55 GiB RAM (`4,086 MiB` app cap*) · iOS 27.3 | `CLiteRTLM.xcframework v0.21.0` (`ios-arm64`) | `m7-mobile-4k-int4_b32` (`2.734 GB`, `<=96 MiB` buf) | **Metal GPU** (`residency=false`, `autoreleasepool`) | **VERIFIED (2/2)** | 0.72 s (warm) | ~33 s (iter 1) | **323.6 / 271.4 tok/s** | **11.63 / 4.06 tok/s** | `2,327 → 2,328 MiB` `phys` (`1,768 MiB` free) | `0 → 0` | **Strict XML Valid**, **`SSIM = 0.9935` / `33.33 dB`** (byte-identical 2/2) |
| **iQOO Z10R** (`I2410`) | MediaTek MT6878 Dimensity 7400 (4×A78 @ 2.6 GHz + 4×A55 @ 2.0 GHz) · 7.27 GiB RAM · Android 16 | `litertlm-android:0.21.0` | `m7-mobile-4k-int4_b32` (`2.734 GB`, `<=96 MiB` buf) | **CPU (4 threads)** | **VERIFIED (2/2)** | **1.34 s** | 137.1 / 135.7 s | 51.5 / 53.2 tok/s | **13.28 / 13.69 tok/s** | `VmRSS 2.78–3.31 GiB`, `VmHWM 3.46 GiB` | `0 → 1` (`38.6°C`) | **Strict XML Valid**, **`SSIM = 0.9921` / `32.47 dB`** (byte-identical 2/2) |
| **iQOO Z10R** (`I2410`) | MediaTek MT6878 Dimensity 7400 · **ARM Mali-G615 MC2** (`libOpenCL.so`) · 7.27 GiB RAM · Android 16 | `litertlm-android:0.21.0` | `m7-mobile-4k-int4_b32` (`2.734 GB`, `<=96 MiB` buf) | **Mali-G615 MC2 GPU (`OpenCL`)** | **VERIFIED (2/2 + warm, 0 CPU fallback)** | 30.56 s cold / **6.84 s warm** | **86.6 / 84.3 s** (**79.7 s warm**) | **236.9 / 243.6 tok/s** (`4.6×` vs CPU) | **11.60 / 12.58 tok/s** (`12.26` warm) | `VmHWM 2.24 GiB` host + **`4.47 GiB` GPU** (`dumpsys gpu`) | `0 → 2` (`40.1°C` skin, `70.9°C` SoC) | **Strict XML Valid**, `SSIM = 0.9052` (iter 1) / **`0.9845` / `28.69 dB`** (iter 2) / **`0.9575`** (warm) |
| **iQOO Z10R** (`I2410`) | MediaTek MT6878 Dimensity 7400 (NeuroPilot `libneuron_runtime.7.so`) | `litertlm-android:0.21.0` | `m7-mobile-4k-int4_b32` | **MediaTek NPU** | **UNSUPPORTED** | — | — | — | — | — | — | No `TF_LITE_AUX` AOT binary; `npu_registry.cc:34: kLiteRtStatusErrorNotFound` on vision → silent CPU XNNPACK fallback (`647/711` + `6551/6555` nodes); rejected |
| **OnePlus Pad Lite** (`OPD2481`) | MediaTek MT6789 Helio G100 (2×A76 + 6×A55) · ARM Mali-G57 MC2 · 7.50 GiB RAM · Android 16 | `litertlm-android:0.21.0` | `m7-mobile-4k-int4_b32` (`2.734 GB`, `<=96 MiB` buf) | **CPU (6 threads)** | **VERIFIED (2/2)** | **1.64 s** | 227.4 / 227.1 s | 42.5 / 42.3 tok/s | **8.29 / 8.34 tok/s** | `VmRSS 3.57–3.71 GiB`, `VmHWM 4.46 GiB` | `0 → 0` | **Strict XML Valid**, **`SSIM = 0.9921` / `32.47 dB`** (byte-identical 2/2) |
| **OnePlus Pad Lite** (`OPD2481`) | MediaTek MT6789 Helio G100 · **ARM Mali-G57 MC2** (`libOpenCL.so` 3.0.6) · 7.50 GiB RAM · Android 16 | `litertlm-android:0.21.0` | `m7-mobile-4k-int4_b32` (`2.734 GB`, `<=96 MiB` buf) | **Mali-G57 MC2 GPU (`OpenCL`)** | **VERIFIED (2/2, 0 CPU fallback)** | 59.47 s (cold) | **184.8 / 181.1 s** | **75.4 / 76.4 tok/s** (`1.8×` vs CPU) | **8.33 / 8.28 tok/s** | `VmHWM 2.37 GiB` host + **`4.39 GiB` GPU** (`dumpsys gpu`) | `0 → 0` (`43.1°C`) | **Strict XML Valid**, `SSIM = 0.9109` (iter 1) / **`0.9912` / `31.10 dB`** (iter 2) |
| **OnePlus Pad Lite** (`OPD2481`) | MediaTek MT6789 Helio G100 (NeuroPilot `libneuron_runtime.{6,7,8}.so`) | `litertlm-android:0.21.0` | `m7-mobile-4k-int4_b32` | **MediaTek NPU** | **UNSUPPORTED** | — | — | — | — | — | — | `npu_registry.cc:34: kLiteRtStatusErrorNotFound` → silent CPU XNNPACK fallback (`647/711` + `6551/6555` nodes); rejected |

*\*Requires `com.apple.developer.kernel.increased-memory-limit` entitlement on iOS (`app_avail = 4,086 MiB` measured via `os_proc_available_memory()`).*

---

## 2. Physical iPhone 15 Validation Details (`artifacts/milestone7_iphone15_physical_results.json`)

Tested using our minimal official-SDK Swift app ([examples/ios/](../examples/ios/), zero custom SDK wrapper) linking unmodified `CLiteRTLM.xcframework v0.21.0` (`ios-arm64`, C API `1.2.0`) directly on physical **iPhone 15 (`iPhone15,4`, iOS 27.3, A16 Bionic, 5.55 GiB RAM)**.

### Key Physical iOS Findings
1. **Cold-compile jetsam edge on 6 GB iPhones (`4,086 MiB` cap):**
   - On the very first cold launch (`MTLResidencySet = true`), both `prefill_1060` + `decode` (`0.91 s` init, `phys = 662 MiB`) and the `841 MB` FP16 `2048 × 2048` vision encoder compiled and serialized Metal caches with **0 CPU fallback ops**, then hit iOS jetsam (`signal 9`) right at first decode allocation (`~4.1 GiB` transient cold compile peak).
2. **Warm launch with default `MTLResidencySet = true`:**
   - Iter 1/2 **passed** (`init = 0.625 s`, `pre = 264.7 tok/s`, `dec = 10.66 tok/s`, `wall = 72.31 s`, `phys = 2,321 MiB`, `avail = 1,775 MiB`, `SSIM = 0.9935 / 33.33 dB`).
   - Iter 2/2 hit jetsam (`signal 9`) when `MTLResidencySet` kept buffers pinned across conversations without an `autoreleasepool` drain.
3. **Fix that unlocks stable 2/2 repeated inference on 6 GB iPhone 15:**
   - Calling **`litert_lm_engine_settings_set_gpu_enable_metal_residency_set(s, false)`** and wrapping each conversation in **`autoreleasepool { ... }`** eliminated iter-2 jetsam completely:
     - **Iter 1/2:** `init = 0.715 s`, **`pre = 323.6 tok/s`**, **`dec = 11.63 tok/s`**, `dec_ttft = 3.361 s`, `wall = 54.65 s`, `phys = 2,327 MiB`, `avail = 1,769 MiB`, `thermal = 0 → 0`.
     - **Iter 2/2:** `pre = 271.4 tok/s`, `dec = 4.06 tok/s` (sustained paging without pinned residency), `dec_ttft = 4.152 s`, `wall = 103.80 s`, `phys = 2,328 MiB` (**`1 MiB` steady-state drift**), `avail = 1,768 MiB`, `thermal = 0 → 0`.
     - Both iterations produced **byte-identical**, strict XML valid 521-char SVGs (`SSIM = 0.9935`, `PSNR = 33.33 dB`) and tore down cleanly (`DestroyAccelerator: GPU Metal`).
4. **C API integration mandate verified:**
   - Always pass a non-NULL `LiteRtLmConversationConfig*` (`litert_lm_conversation_config_create(&cfg)`) to `litert_lm_conversation_create()` in `CLiteRTLM v0.21.0`; passing `NULL` skips `EnableConfiguredModalities()` and fails multimodal requests.
5. **Recommended profile for 6 GB iPhone 15:** **4K INT4-b32 (`m7-mobile-4k-int4_b32`)** with `increased-memory-limit` entitlement, `enable_metal_residency_set = false`, and `autoreleasepool` per conversation. Do **not** deploy 8K (`+480 MiB` KV cache) on 6 GB iPhones.

*(Historical Milestone 6 Xcode iOS 27.3 Simulator reference runs — paravirtualized Metal GPU `68.2 tok/s` / CPU 6t `19.4 tok/s` — are retained in `artifacts/milestone6_ios_sim_results.json` for reference only and are NOT counted as physical iOS support.)*

---

## 3. Physical OnePlus Pad Lite Validation Details (`artifacts/milestone7_oneplus_pad_lite_results.json`)

Tested using our minimal official-SDK Kotlin app ([examples/android/](../examples/android/), following official Android Knowledge Base LiteRT-LM guidance via `android docs fetch kb://android/agents/skills/device-ai/litert/litert-lm/skill`: single-thread owner executor, never closing an uninitialized `Engine`, `<uses-native-library android:name="libOpenCL.so" android:required="false"/>`, `FLAG_KEEP_SCREEN_ON`, model staged in app-private UFS storage) on physical **OnePlus Pad Lite (`OPD2481`, MediaTek MT6789 Helio G100, 7,680 MiB RAM + 7,679 MiB ZRAM, Android 16 / API 36, ARM Mali-G57 MC2)**.

### Key Physical Android Findings
1. **Zero silent CPU fallback verified on ARM Mali-G57 MC2 OpenCL (`gpu_delegate_audit.log`):**
   - `nativeloader` exposed `/vendor/lib64/libOpenCL.so` (OpenCL 3.0.6 ICD) to our APK.
   - `prefill_1060`: **`Replacing 711 out of 711 node(s) with delegate (LITERT_CL) node, yielding 1 partitions`**.
   - `decode`: **`Replacing 684 out of 684 node(s) with delegate (LITERT_CL) node, yielding 1 partitions`**.
   - `vision_encoder`: Compiled `54.2 MB` OpenCL program cache (`mldrift_program_cache.bin`) + `1.78 GB` weight cache (`mldrift_weight_cache.bin`) and executed end-to-end on Mali-G57 MC2 OpenCL.
   - Prefill jumped **`1.8×`** over CPU (`42.5 → 75.4 / 76.4 tok/s`), vision dropped by **`42–46 s`** (`227.1 → 181.1 s`), decode matched CPU at **`8.33 / 8.28 tok/s`** while halving host RSS (`4,572 → 2,422 MiB` `VmHWM`), GPU memory measured directly via `dumpsys gpu` at **`4.39 GiB`**, and thermal status remained `0 → 0` (`43.1°C` GPU).
2. **CPU (6 threads) is rock-solid and fast to initialize (`1.64 s`):**
   - Passed `2/2` repeated runs with byte-identical valid XML SVGs (`SSIM = 0.9921 / 32.47 dB`), `42.5 / 42.3 tok/s` prefill, `8.29 / 8.34 tok/s` decode, `0` peak memory drift (`VmHWM = 4,572 MiB`), `thermal = 0 → 0`.
   - `2048 × 2048` DeepEncoder vision accounts for **81% of wall time** (`227 s` of `281 s`) on Helio G100's 2×A76 + 6×A55 CPU (and **81%** on the 2-core Mali-G57 MC2 GPU at `181 s` of `224 s`). Preserving full `2048 × 2048` resolution yields `SSIM = 0.991–0.992`; a future `1024 × 1024` vision variant (`4×` fewer SAM patches) would cut mobile vision latency sharply at the cost of fine text/stroke detail, and remains a documented future option rather than altering `v0.1.0`'s exact `2048 × 2048` pipeline.
3. **MediaTek NPU explicitly audited & rejected (no silent fallback reported):**
   - Requesting `Backend.NPU(...)` logged `npu_registry.cc:34: NPU accelerator could not be loaded and registered: kLiteRtStatusErrorNotFound` and silently fell back `647/711` decoder nodes and `6,551/6,555` vision nodes to `TfLiteXNNPackDelegate` (CPU). The run was immediately halted and NPU is recorded as **Unsupported** on OnePlus Pad Lite.
4. **Why 8K was NOT deployed on 8 GB OnePlus Pad Lite:**
   - At 4K GPU, physical RAM reached `7,521 / 7,680 MiB` used + `1,466 MiB` ZRAM swap (`4.39 GiB` GPU + `2.19 GiB` host RSS). Adding `+480 MiB` of 8K FP32 KV cache would push further into ZRAM swap; **4K INT4-b32** is the recommended maximum profile for 8 GB Helio G100 hardware.
5. **Android build tooling notes (`litertlm-android:0.21.0`):**
   - `litertlm-android:0.21.0` ships Java 25 (class major version 69) + Kotlin 2.4.0 metadata. Projects on AGP 8.9.1 + Gradle 8.11.1 + JDK 17 must use Kotlin Gradle Plugin `>= 2.4.0` (with the `compilerOptions { jvmTarget.set(JvmTarget.JVM_17) }` DSL) and R8 `>= 9.6.3` (or upgrade to AGP `9.6.0` + Gradle `9.9.3` per `kb://android/build/releases/agp-9-6-0-release-notes`).
   - Do not stage `.litertlm` files via `adb shell mkdir` inside `/sdcard/Android/data/<pkg>/files/` prior to first launch (FUSE UID mismatch on Android 16); stage into app-private UFS storage (`/data/user/0/<pkg>/files/` via `run-as` in debug benchmarks, or download into `context.filesDir` in production apps).

---

## 4. Physical iQOO Z10R Validation Details (`artifacts/milestone7_iqoo_z10r_results.json`)

Tested with the identical `android docs`-compliant Kotlin app ([examples/android/](../examples/android/), `litertlm-android:0.21.0`) and `unlimited-svg-m7-mobile-4k-int4_b32.litertlm` (`2.734 GB`, `<= 96 MiB` GPU buffers) on physical **iQOO Z10R (`I2410`, MediaTek MT6878 Dimensity 7400, 4× Cortex-A78 @ 2.6 GHz + 4× Cortex-A55 @ 2.0 GHz, ARM Mali-G615 MC2, 7,445 MiB RAM + 8,191 MiB ZRAM, Android 16 / API 36, 54 GB free UFS)**.

### Key Physical Dimensity 7400 Findings
1. **100% Mali-G615 MC2 OpenCL GPU delegation verified (0 CPU fallback across decoder + vision):**
   - `prefill_1060`: **`Replacing 711 out of 711 node(s) with delegate (LITERT_CL) node, yielding 1 partitions`**.
   - `decode`: **`Replacing 684 out of 684 node(s) with delegate (LITERT_CL) node, yielding 1 partitions`**.
   - `vision_encoder` (`2048×2048`): **`Replacing 6555 out of 6555 node(s) with delegate (LITERT_CL) node, yielding 1 partitions`**.
   - Cold OpenCL compilation took `30.56 s` (writing `52 MB` vision + `7.0 MB` decoder program caches + `1.6 GB` weight cache); **warm GPU engine init dropped `4.5×` to `6.84 s`**.
   - Warm `2048 × 2048` vision ran in **`79.73 s`** (`1.70×` faster than Dimensity 7400 CPU `135.7 s` and `2.27×` faster than OnePlus Pad Lite Mali-G57 `181.1 s`), prefill surged **`4.6×`** over CPU (**`236.9 / 243.6 tok/s`**, `4.43 s` decoder TTFT — rivaling iPhone 15 A16 Metal!), and decode sustained **`11.60 / 12.58 tok/s`** (`12.26 tok/s` warm — **exceeding physical iPhone 15 Metal's `11.63 tok/s`**!).
   - Live `dumpsys gpu` telemetry (`artifacts/android_iqoo_z10r/gpu_live_telemetry.log`) recorded **`4.47 GiB`** peak GPU memory (`4.46 GiB` steady-state, `0 B` drift between iter 1 and iter 2) + **`2.24 GiB`** host `VmHWM` (`2,298 MiB`). `SKIN` temperature rose `37.9°C → 40.1°C` (`status 0 → 2`, SoC peak `70.9°C`) with zero throughput throttling across consecutive runs (`109.6 s → 107.8 s` total wall time).
   - Generated strict XML valid SVGs on all 3 runs (`SSIM = 0.9052` iter 1, **`0.9845 / 28.69 dB`** iter 2, **`0.9575 / 20.13 dB`** warm).
2. **CPU (4 threads on 4× Cortex-A78 big cores) excels for zero-warmup & byte-exact output:**
   - Passed `2/2` repeated runs with **`1.34 s`** init, `137.1 / 135.7 s` vision, `51.5 / 53.2 tok/s` prefill, **`13.28 / 13.69 tok/s`** decode, `VmHWM = 3,544 MiB` (`3.46 GiB`), `thermal = 0 → 1` (`38.6°C`), and byte-identical `603 B` valid XML SVGs (**`SSIM = 0.9921 / 32.47 dB`**, matching OnePlus Pad Lite CPU bit-for-bit).
3. **MediaTek NPU explicitly audited & rejected (`artifacts/android_iqoo_z10r/npu_fallback_audit.log`):**
   - Requesting `Backend.NPU` logged `NPU backend requested, but TF_LITE_AUX is not packaged in the model` on the decoder and `npu_registry.cc:34: kLiteRtStatusErrorNotFound` on the vision encoder, silently falling back `647/711` decoder nodes and `6,551/6,555` vision nodes to CPU `TfLiteXNNPackDelegate`. Halted immediately and excluded from support claims.
4. **Recommended profile for 8 GB iQOO Z10R:** **4K INT4-b32 (`m7-mobile-4k-int4_b32`) on Mali-G615 MC2 OpenCL GPU** (`79.7 s` warm vision, `243 tok/s` prefill, `12.6 tok/s` decode; CPU 4t is an equally reliable fallback for deterministic `SSIM = 0.9921` when instant `1.3 s` init is preferred). System RAM reached `7,424 / 7,445 MiB` + `2.1–3.0 GiB` ZRAM at 4K GPU, so 8K is not recommended on the 8 GB SKU.

---

## 5. `< 128 MiB` Mobile GPU Buffer Audit (Resolved in Milestone 7 `--preset mobile`)

Enforced automatically in `tests/test_presets_and_buffers.py` across all 4 Milestone 7 mobile & browser preset artifacts (`0` active signature-subgraph GPU buffers `> 128 MiB`; peak = **`96.00 MiB`**):

| Tensor / Buffer | Desktop Preset (`m4-8k`) | **Mobile & Browser Presets (`m7-mobile-4k` / `m7-browser-*`)** | Fix Applied |
| :--- | ---: | ---: | :--- |
| **SAM Global Attention Chunk Scores** (`fp16` act) | `192.00 MiB` (`chunk_h=4`) | **`96.00 MiB`** (`chunk_h=2`) | `--vision-chunk-h 2` |
| **`lm_head` projection weights** | `157.81 MiB` (`INT8`) | **`83.85 MiB`** (`INT4-b32`) | `--vocab-quant int4_b32` (regex `r".*(lm_head\|logits).*"`) |
| **`embed_tokens` lookup table** | `157.81 MiB` (`INT8`) | **`83.85 MiB`** (`INT4-b32`) | `--vocab-quant int4_b32` (`add_dynamic_config`) |
| **SAM Patch / MLP Activations** (`fp16` act) | `96.00 MiB` | **`96.00 MiB`** | Already `<= 128 MiB` |
| **4K / 8K KV Cache Tensors (`24×`)** (`fp32`) | `40.00 MiB` (8K) | **`20.00 MiB` (4K) / `40.00 MiB` (8K)** | Already `<= 128 MiB` |
| **MoE Expert Weights (`int4_b32`)** | `35.00 MiB` (+2.2 MiB scales) | **`35.00 MiB`** (+2.2 MiB scales) | Already `<= 128 MiB` |

*(Bonus desktop benefit verified on M4 Pro GPU in `artifacts/milestone7_mobile4k_macos_eval.json`: `m7-mobile-4k-int4_b32` also sets our fastest native macOS GPU decode speed at **`202.4–224.1 tok/s`** and lowest unified memory at **`3.24 GB`** because INT4-b32 `lm_head` halves vocabulary bandwidth on every decode step, with `5/5` valid XML SVGs.)*
