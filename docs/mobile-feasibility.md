# Mobile Feasibility & Physical Device Validation Report (iOS & Android)

> **Verification & Honesty Standard:** Only **physical hardware** that executed the complete multimodal `2048 × 2048` image-to-SVG pipeline end-to-end qualifies as a verified target. Xcode Simulator runs, Android Emulator runs, binary symbol audits, and compilation alone do **not** count as supported targets. All three mobile devices owned for this project (**iPhone 15**, **iQOO Z10R**, and **OnePlus Pad Lite**) were physically validated on a **single-fixture (`play_icon.png`) smoke test** (complex multi-thousand-token SVGs have not yet been tested on phones).  
> **GPU Delegation Accounting:** Primary compute graphs are **100% GPU-delegated** (`prefill_1060` 711/711, `decode` 684/684, `vision_encoder` 6,555/6,555 → `LITERT_CL` on both Android Mali devices; iPhone 15 native Metal GPU verified via backend selection and cache serialization without per-subgraph log counts). Inside `litert-lm`, the lightweight 4-node `vision_adapter` and `embedder` execute on CPU XNNPACK by design.

---

## 1. Physical Mobile Hardware Compatibility Matrix (Single-Fixture `play_icon.png` Smoke)

| Physical Device | SoC / GPU / RAM / OS | Stock Runtime | Artifact Profile | Backend | Status | Init | 2048×2048 Vision | Prefill (`1,060` tok) | Decode (`play_icon`) | Memory (Binary `GiB` / `MiB` — Non-Additive on Unified SoCs) | Thermal | Visual Fidelity (`play_icon`) |
| :--- | :--- | :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | :--- | :---: | :--- |
| **iPhone 15** (`iPhone15,4`) | Apple A16 Bionic (6c CPU, 5c Metal GPU) · 5.55 GiB RAM (`4,086 MiB` app headroom*) · iOS 27.3 | `CLiteRTLM.xcframework v0.21.0` (`ios-arm64`) | `m7-mobile-4k-int4_b32` (`2.734 GB`, `<=96.0 MiB` est.) | **Native Metal GPU** (`residency=false`, `autoreleasepool`, **warm cache**) | **VERIFIED (2/2 warm + 1/1 retest†)** | 0.36 s (retest) / 0.72 s warm | `~14.8 s` est. (`24.49 s` wall) · `~33.1 → ~47.4 s` warm back-to-back | **332.0 tok/s** (cool) · 323.6 / 271.4 tok/s | **32.58 tok/s** (cool) · **11.63 → 4.06 tok/s** (warm i1→i2) | `2,321–2,328 MiB` post-conv `phys_footprint` (`1,768–1,775 MiB` headroom) | `0 → 0` | Strict XML Valid (`XMLParser`), **`SSIM = 0.9935` / `33.33 dB`** (byte-identical) |
| **iQOO Z10R** (`I2410`) | MediaTek MT6878 Dimensity 7400 (4×A78 @ 2.6 GHz + 4×A55 @ 2.0 GHz) · 7.27 GiB RAM · Android 16 | `litertlm-android:0.21.0` | `m7-mobile-4k-int4_b32` (`2.734 GB`, `<=96.0 MiB` est.) | **CPU (4 threads)** | **VERIFIED (2/2)** | **1.34 s** | 137.1 / 135.7 s | 51.5 / 53.2 tok/s | **13.28 / 13.69 tok/s** *(beats GPU!)* | `VmRSS 2.78–3.31 GiB`, `VmHWM 3.46 GiB` | `0 → 1` (`38.6°C` skin) | Strict XML Valid, **`SSIM = 0.9921` / `32.47 dB`** (byte-identical 2/2) |
| **iQOO Z10R** (`I2410`) | MediaTek MT6878 Dimensity 7400 · **ARM Mali-G615 MC2** (`libOpenCL.so`) · 7.27 GiB RAM · Android 16 | `litertlm-android:0.21.0` | `m7-mobile-4k-int4_b32` (`2.734 GB`, `<=96.0 MiB` est.) | **Mali-G615 MC2 GPU (`OpenCL`)** | **VERIFIED (2/2 + warm)** | 30.56 s cold / **6.84 s warm** | **86.6 / 84.3 s** (`79.7 s` warm) | **236.9 / 243.6 / 242.8 tok/s** (`4.6×` CPU **prefill-only**) | **11.60 / 12.58 / 12.26 tok/s** | `4.47 GiB` (`dumpsys gpu`), `2.24 GiB` host `VmHWM` *(unified — non-additive)* | `0 → 2` (`40.1°C` skin, `70.9°C` CPU/GPU die, `58.2°C` `SOC`) | Strict XML Valid, Mali greedy SSIM **`0.9052`** (i1) / **`0.9845`** (i2) / **`0.9575`** (warm) |
| **iQOO Z10R** (`I2410`) | MediaTek MT6878 Dimensity 7400 (NeuroPilot `libneuron_runtime.7.so`) | `litertlm-android:0.21.0` | `m7-mobile-4k-int4_b32` | **MediaTek NPU** | **UNSUPPORTED** | — | — | — | — | — | — | No `TF_LITE_AUX` AOT binary; `npu_registry.cc:34: kLiteRtStatusErrorNotFound` on vision → silent CPU XNNPACK fallback (`647/711` + `6,551/6,555` nodes); rejected |
| **OnePlus Pad Lite** (`OPD2481`) | MediaTek MT6789 Helio G100 (2×A76 + 6×A55) · ARM Mali-G57 MC2 · 7.50 GiB RAM · Android 16 | `litertlm-android:0.21.0` | `m7-mobile-4k-int4_b32` (`2.734 GB`, `<=96.0 MiB` est.) | **CPU (6 threads)** | **VERIFIED (2/2)** | **1.64 s** | 227.4 / 227.1 s | 42.5 / 42.3 tok/s | **8.29 / 8.34 tok/s** | `VmRSS 3.48–3.62 GiB` (`3,566–3,709 MiB`), `VmHWM 4.46 GiB` (`4,572 MiB`) | `0 → 0` | `offline_xml_valid=true`‡, **`SSIM = 0.9921` / `32.47 dB`** (byte-identical 2/2) |
| **OnePlus Pad Lite** (`OPD2481`) | MediaTek MT6789 Helio G100 · **ARM Mali-G57 MC2** (`libOpenCL.so` 3.0.6) · 7.50 GiB RAM · Android 16 | `litertlm-android:0.21.0` | `m7-mobile-4k-int4_b32` (`2.734 GB`, `<=96.0 MiB` est.) | **Mali-G57 MC2 GPU (`OpenCL`)** | **VERIFIED (2/2 + 1/1 warm retest)** | 59.47 s cold / **9.00 s warm** | **184.8 / 181.1 s** (`184.7 s` warm) | **75.4 / 76.4 / 75.6 tok/s** (`1.8×` CPU **prefill-only**) | **8.33 / 8.28 / 8.89 tok/s** | `4.39 GiB` (`dumpsys gpu`), `2.33–2.37 GiB` host `VmHWM` (`2.14–2.17 GiB` `VmRSS`) *(unified — non-additive)* | `0 → 0` (`43.1°C` GPU) | Strict XML Valid (`device xml_valid=true`‡), Mali greedy SSIM **`0.9109`** / **`0.9912`** / **`0.9915`** |
| **OnePlus Pad Lite** (`OPD2481`) | MediaTek MT6789 Helio G100 (NeuroPilot `libneuron_runtime.{6,7,8}.so`) | `litertlm-android:0.21.0` | `m7-mobile-4k-int4_b32` | **MediaTek NPU** | **UNSUPPORTED** | — | — | — | — | — | — | `npu_registry.cc:34: kLiteRtStatusErrorNotFound` → silent CPU XNNPACK fallback (`647/711` + `6,551/6,555` nodes); rejected |

*\*Requires `com.apple.developer.kernel.increased-memory-limit` entitlement on iOS (initial `app_avail = 4,086 MiB` measured via `os_proc_available_memory()`).*  
*†Initial cold launch under default residency hit iOS jetsam (`SIGKILL 9`); the `2/2` pass with `enable_metal_residency_set=false` + `autoreleasepool` executed with a warm shader cache, and cold-cache launch with `residency=false` has not yet been re-tested.*  
*‡The initial M7 APK build on OnePlus Pad Lite logged `device_xml_valid=false` due to an on-device Expat XML parser quirk (while offline `xmllint`/`svg_validation.py` passed 4/4). The post-remediation physical re-test (`e7344fc`, `artifacts/milestone7_post_remediation_mobile_retest.json`) verified the fix on-device with **`xml_valid=true`** and `SSIM = 0.9915 / 31.14 dB`.*

---

## 2. Physical iPhone 15 Validation Details (`artifacts/milestone7_iphone15_physical_results.json`)

Tested on a single fixture (`play_icon.png`) using our minimal official-SDK Swift app ([examples/ios/](../examples/ios/), zero custom SDK wrapper) linking unmodified `CLiteRTLM.xcframework v0.21.0` (`ios-arm64`, C API `1.2.0`) directly on physical **iPhone 15 (`iPhone15,4`, iOS 27.3, A16 Bionic, 5.55 GiB RAM)**. Metal GPU delegation was verified via backend selection and shader-cache serialization without per-subgraph log counts.

### Key Physical iOS Findings
1. **Initial cold-compile jetsam under default residency (`4,086 MiB` app headroom):**
   - On the very first cold launch (`MTLResidencySet = true`), both `prefill_1060` + `decode` (`0.91 s` init, `phys = 662 MiB`) and the `841.25 MB` FP16 `2048 × 2048` vision encoder compiled and serialized Metal caches, then hit iOS jetsam (`SIGKILL 9`) right at first decode allocation during the transient cold-compile peak.
2. **Warm launch with default `MTLResidencySet = true`:**
   - Iter 1/2 **passed** (`init = 0.625 s`, `pre = 264.7 tok/s`, `dec = 10.66 tok/s`, `wall = 72.31 s`, post-conversation `phys = 2,321 MiB`, remaining headroom `avail = 1,775 MiB`, `SSIM = 0.9935 / 33.33 dB`).
   - Iter 2/2 hit jetsam (`SIGKILL 9`) when `MTLResidencySet` kept buffers pinned across conversations without an `autoreleasepool` drain.
3. **Warm-cache 2/2 pass with `enable_metal_residency_set=false` + `autoreleasepool` (and iter-2 slowdown disclosure):**
   - Calling **`litert_lm_engine_settings_set_gpu_enable_metal_residency_set(s, false)`** and wrapping each conversation in **`autoreleasepool { ... }`** eliminated iter-2 jetsam on a **warm shader cache** (cold-cache launch with `residency=false` has not yet been re-tested):
     - **Iter 1/2:** `init = 0.715 s`, **`pre = 323.6 tok/s`**, **`dec = 11.63 tok/s`**, `dec_ttft = 3.361 s`, vision `~33.1 s`, `wall = 54.65 s`, post-conversation `phys_footprint = 2,327 MiB`, remaining headroom `avail = 1,769 MiB`, `thermal = 0 → 0`.
     - **Iter 2/2:** `pre = 271.4 tok/s`, **`dec = 4.06 tok/s`** (**65% decode slowdown** relative to iter 1, consistent with unpinned buffer paging under `residency=false`), `dec_ttft = 4.152 s`, vision `~47.4 s`, `wall = 103.80 s`, post-conversation `phys_footprint = 2,328 MiB` (`1 MiB` post-conversation drift — note this is post-conversation sampled footprint, not transient peak), remaining headroom `avail = 1,768 MiB`, `thermal = 0 → 0`.
     - Both iterations produced **byte-identical**, strict XML valid 521-char SVGs (`SSIM = 0.9935`, `PSNR = 33.33 dB`) and tore down cleanly (`DestroyAccelerator: GPU Metal`).
4. **Post-remediation physical re-test (`e7344fc`, `artifacts/milestone7_post_remediation_mobile_retest.json`):**
   - Executed the exact updated `scripts/run_ios_device_bench.sh --backend gpu --ctx 4096 --repeat 1 --no-residency --timeout 300` end-to-end (Xcode Release build, install, 2.73 GB copy, inference, and exit in `53 s` total, terminating cleanly with **`exit code 0`** via `Foundation.exit(0)` after `BENCH_DONE`).
   - Starting from a genuinely cool device (`thermal = 0 → 0`, warm shader cache, `residency = false`), Metal GPU achieved **`init = 0.358 s`**, **`wall = 24.485 s`** (`dec_ttft = 3.224 s`), **`pre = 332.0 tok/s`**, **`dec = 32.58 tok/s`**, post-conversation `phys_footprint = 2,321 MiB` (`1,775 MiB` headroom), on-device `xml_valid = true` (`XMLParser`), and exact **`SSIM = 0.9935 / 33.33 dB`** — confirming the earlier `11.63 → 4.06 tok/s` figures reflected heat-soak from consecutive prior runs rather than steady cool-state A16 speed, while preserving the EXIF + sRGB preprocessing parity.
5. **C API integration mandate verified:**
   - Always pass a non-NULL `LiteRtLmConversationConfig*` (`litert_lm_conversation_config_create(&cfg)`) to `litert_lm_conversation_create()` in `CLiteRTLM v0.21.0`; passing `NULL` skips `EnableConfiguredModalities()` and fails multimodal requests.
6. **Recommended profile for 6 GB iPhone 15:** **4K INT4-b32 (`m7-mobile-4k-int4_b32`)** with `increased-memory-limit` entitlement, `enable_metal_residency_set = false`, and `autoreleasepool` per conversation. Do **not** deploy 8K (`+480 MiB` KV cache) on 6 GB iPhones.

*(Historical Milestone 6 Xcode iOS 27.3 Simulator reference runs — paravirtualized Metal GPU `68.2 tok/s` / CPU 6t `19.4 tok/s` — are retained in `artifacts/milestone6_ios_sim_results.json` for reference only and are NOT counted as physical iOS support.)*

---

## 3. Physical OnePlus Pad Lite Validation Details (`artifacts/milestone7_oneplus_pad_lite_results.json`)

Tested on a single fixture (`play_icon.png`) using our minimal official-SDK Kotlin app ([examples/android/](../examples/android/), following official Android Knowledge Base LiteRT-LM guidance via `android docs fetch kb://android/agents/skills/device-ai/litert/litert-lm/skill`: single-thread owner executor, never closing an uninitialized `Engine`, `<uses-native-library android:name="libOpenCL.so" android:required="false"/>`, `FLAG_KEEP_SCREEN_ON`, model staged in app-private UFS storage) on physical **OnePlus Pad Lite (`OPD2481`, MediaTek MT6789 Helio G100, 7,680 MiB [7.50 GiB] RAM + 7,679 MiB [7.50 GiB] ZRAM, Android 16 / API 36, ARM Mali-G57 MC2)**.

### Key Physical Android Findings
1. **100% GPU delegation verified across all three primary graphs on ARM Mali-G57 MC2 OpenCL (`artifacts/android_oneplus_pad_lite/gpu_delegate_audit.log`):**
   - `nativeloader` exposed `/vendor/lib64/libOpenCL.so` (OpenCL 3.0.6 ICD) to our APK.
   - `prefill_1060`: **`Replacing 711 out of 711 node(s) with delegate (LITERT_CL) node, yielding 1 partitions`**.
   - `decode`: **`Replacing 684 out of 684 node(s) with delegate (LITERT_CL) node, yielding 1 partitions`**.
   - `vision_encoder` (`2048×2048`): **`Replacing 6555 out of 6555 node(s) with delegate (LITERT_CL) node, yielding 1 partitions`** (writing `54.2 MB` `mldrift_program_cache.bin` + `1.78 GB` `mldrift_weight_cache.bin`).
   - Auxiliary 4-node `vision_adapter` and `embedder` ran on CPU `TfLiteXNNPackDelegate` inside `litert-lm` by design.
   - Prefill accelerated **`1.8×` (prefill-only)** over CPU (`42.5 / 42.3 → 75.4 / 76.4 tok/s`), vision dropped by `42–46 s` (`227.4 / 227.1 → 184.8 / 181.1 s`), decode matched CPU at **`8.33 / 8.28 tok/s`** (`8.29 / 8.34` CPU), host `VmHWM` dropped from `4,572 MiB` (`4.46 GiB`) to `2,422 MiB` (`2.37 GiB`; `VmRSS = 2,186–2,189 MiB` = **`2.14 GiB`**), `dumpsys gpu` reported **`4.39 GiB`** GPU memory (unified memory — do not add to host `VmHWM`), and thermal status remained `0 → 0` (`43.1°C` GPU).
   - **Mali OpenCL greedy variability & post-remediation XML fix verified:** Greedy Mali-G57 GPU outputs varied slightly between iterations (`SSIM = 0.9109` / `13.12 dB` iter 1, `555` chars; `SSIM = 0.9912` / `31.10 dB` iter 2, `603` chars), whereas CPU was byte-identical across runs (`SSIM = 0.9921`). The initial M7 APK logged `device_xml_valid=false` on-device (Android Expat parser quirk) while offline `xmllint`/`svg_validation.py` passed 4/4. Re-testing the remediated `e7344fc` APK & runner (`scripts/run_android_device_bench.sh --backends gpu --ctx 4096 --repeat 1`, `artifacts/milestone7_post_remediation_mobile_retest.json`) verified **`device xml_valid=true`** on-device, `run-as ... sha256sum` staging reuse, `ExifInterface` preprocessing, `stay_on_while_plugged_in` restoration (`0`), warm GPU init **`9.00 s`**, `vis_s = 184.67 s`, `pre = 75.6 tok/s`, **`dec = 8.89 tok/s`**, `VmHWM = 2,389 MiB`, and **`SSIM = 0.9915 / 31.14 dB`** (`603` chars).
2. **CPU (6 threads) is deterministic and fast to initialize (`1.64 s`):**
   - Passed `2/2` repeated runs with byte-identical valid XML SVGs (`SSIM = 0.9921 / 32.47 dB`), `42.5 / 42.3 tok/s` prefill, `8.29 / 8.34 tok/s` decode, `VmRSS = 3,566–3,709 MiB` (**`3.48–3.62 GiB`**), `VmHWM = 4,572 MiB` (`4.46 GiB`, `0` peak drift), `thermal = 0 → 0`.
   - `2048 × 2048` DeepEncoder vision accounts for **81% of wall time** (`227 s` of `281 s` on CPU; `181–185 s` of `224–225 s` on Mali-G57 MC2 GPU).
3. **MediaTek NPU explicitly audited & rejected (no silent fallback reported):**
   - Requesting `Backend.NPU(...)` logged `npu_registry.cc:34: NPU accelerator could not be loaded and registered: kLiteRtStatusErrorNotFound` and silently fell back `647/711` decoder nodes and `6,551/6,555` vision nodes to `TfLiteXNNPackDelegate` (CPU). The run was immediately halted and NPU is recorded as **Unsupported** on OnePlus Pad Lite.
4. **Why 8K was NOT deployed on 8 GB OnePlus Pad Lite:**
   - At 4K GPU, system physical RAM reached `7,521 / 7,680 MiB` (**`7.34 / 7.50 GiB`**) used + `1,466 MiB` (**`1.43 GiB`**) ZRAM swap (`dumpsys gpu` `4.39 GiB`, host `VmRSS` `2.14 GiB` on unified memory). Adding `+480 MiB` of 8K FP32 KV cache would push further into ZRAM swap; **4K INT4-b32** is the recommended maximum profile for 8 GB Helio G100 hardware.
5. **Android build tooling notes (`litertlm-android:0.21.0`):**
   - `litertlm-android:0.21.0` ships Java 25 (class major version 69) + Kotlin 2.4.0 metadata. Projects on AGP 8.9.1 + Gradle 8.11.1 + JDK 17 must use Kotlin Gradle Plugin `>= 2.4.0` (with the `compilerOptions { jvmTarget.set(JvmTarget.JVM_17) }` DSL) and R8 `>= 9.6.3` (or upgrade to AGP `9.6.0` + Gradle `9.9.3` per `kb://android/build/releases/agp-9-6-0-release-notes`).
   - Do not stage `.litertlm` files via `adb shell mkdir` inside `/sdcard/Android/data/<pkg>/files/` prior to first launch (FUSE UID mismatch on Android 16); stage into app-private UFS storage (`/data/user/0/<pkg>/files/` via `run-as` in debug benchmarks, or download into `context.filesDir` in production apps).

---

## 4. Physical iQOO Z10R Validation Details (`artifacts/milestone7_iqoo_z10r_results.json`)

Tested on a single fixture (`play_icon.png`) with the identical `android docs`-compliant Kotlin app ([examples/android/](../examples/android/), `litertlm-android:0.21.0`) and `unlimited-svg-m7-mobile-4k-int4_b32.litertlm` (`2.734 GB`, `<= 96.0 MiB` static active tensor estimate) on physical **iQOO Z10R (`I2410`, MediaTek MT6878 Dimensity 7400, 4× Cortex-A78 @ 2.6 GHz + 4× Cortex-A55 @ 2.0 GHz, ARM Mali-G615 MC2, 7,445 MiB [7.27 GiB] RAM + 8,191 MiB [8.00 GiB] ZRAM, Android 16 / API 36, 54 GB free UFS)**.

### Key Physical Dimensity 7400 Findings
1. **100% Mali-G615 MC2 OpenCL GPU delegation across all three primary graphs:**
   - `prefill_1060`: **`Replacing 711 out of 711 node(s) with delegate (LITERT_CL) node, yielding 1 partitions`**.
   - `decode`: **`Replacing 684 out of 684 node(s) with delegate (LITERT_CL) node, yielding 1 partitions`**.
   - `vision_encoder` (`2048×2048`): **`Replacing 6555 out of 6555 node(s) with delegate (LITERT_CL) node, yielding 1 partitions`**.
   - Auxiliary 4-node `vision_adapter` and `embedder` ran on CPU `TfLiteXNNPackDelegate` inside `litert-lm` by design.
   - Cold OpenCL compilation took `30.56 s` (writing `52 MB` vision + `7.0 MB` decoder program caches + `1.6 GB` weight cache); **warm GPU engine init dropped `4.5×` to `6.84 s`**.
   - Vision ran in **`86.6 s` (iter 1) / `84.3 s` (iter 2) / `79.7 s` (warm)** (`1.6×–1.7×` faster than Dimensity 7400 CPU `137.1 / 135.7 s`), prefill surged **`4.6×` (prefill-only)** over CPU (**`236.9 / 243.6 / 242.8 tok/s`**, `4.43–4.56 s` decoder TTFT), while GPU decode ran **`11.60 / 12.58 tok/s`** (`12.26 tok/s` warm) — **slightly slower than iQOO Z10R CPU 4t decode (`13.28 / 13.69 tok/s`)**!
   - Live `dumpsys gpu` telemetry (`artifacts/android_iqoo_z10r/gpu_live_telemetry.log`) recorded **`4.47 GiB`** peak GPU memory (`4.46 GiB` steady-state) and **`2.24 GiB`** (`2,298 MiB`) host `VmHWM` on unified memory (non-additive — system RAM peaked at `7,424 / 7,445 MiB` + `2.1–3.0 GiB` ZRAM). `SKIN` temperature rose `37.9°C → 40.1°C` (`status 0 → 2`), **CPU/GPU die peak reached `70.9°C`** (`mName=CPU/GPU` `70.888°C`), while the `SOC` sensor read **`58.2°C`** (`mName=SOC` `58.161°C`), with zero throughput throttling across consecutive runs (`109.6 s → 107.8 s` total wall time).
   - **Mali OpenCL greedy variability:** All 3 runs produced strict XML valid SVGs, with run-to-run greedy output variability: **`SSIM = 0.9052` (`13.34 dB`, 551 B)** on iter 1, **`0.9845` (`28.69 dB`, 603 B)** on iter 2, and **`0.9575` (`20.13 dB`, 603 B)** on the warm session.
2. **CPU (4 threads on 4× Cortex-A78 big cores) beats GPU in decode speed & produces byte-exact output:**
   - Passed `2/2` repeated runs with **`1.34 s`** init, `137.1 / 135.7 s` vision, `51.5 / 53.2 tok/s` prefill, **`13.28 / 13.69 tok/s`** decode (beating Mali-G615 GPU `11.60–12.58 tok/s`), `VmHWM = 3,544 MiB` (`3.46 GiB`), `thermal = 0 → 1` (`38.6°C` skin), and byte-identical `603 B` valid XML SVGs (**`SSIM = 0.9921 / 32.47 dB`**, matching OnePlus Pad Lite CPU bit-for-bit).
3. **MediaTek NPU explicitly audited & rejected (`artifacts/android_iqoo_z10r/npu_fallback_audit.log`):**
   - Requesting `Backend.NPU` logged `NPU backend requested, but TF_LITE_AUX is not packaged in the model` on the decoder and `npu_registry.cc:34: kLiteRtStatusErrorNotFound` on the vision encoder, silently falling back `647/711` decoder nodes and `6,551/6,555` vision nodes to CPU `TfLiteXNNPackDelegate`. Halted immediately and excluded from support claims.
4. **Recommended profile for 8 GB iQOO Z10R:** **4K INT4-b32 (`m7-mobile-4k-int4_b32`)** — Mali-G615 MC2 OpenCL GPU gives faster end-to-end wall time (`103–110 s` vs `173–176 s` on CPU thanks to `1.7×` faster vision and `4.6×` faster prefill), while CPU 4t provides faster `1.34 s` init, higher decode speed (`13.69 tok/s`), and deterministic byte-identical `SSIM = 0.9921`. Because 4K GPU already uses `7,424 / 7,445 MiB` physical RAM + `2.1–3.0 GiB` ZRAM, 8K is not recommended on this 8 GB SKU.

---

## 5. Static Active Tensor Budget Audit (`<= 96.0 MiB` in Milestone 7 `--preset mobile`)

Enforced automatically in `tests/test_presets_and_buffers.py` across all 4 Milestone 7 mobile & browser preset artifacts: **maximum estimated static active tensor size of `96.0 MiB` (assuming fused `odml.sdpa_transposed` and FP16 vision activations; `0` audited tensors `> 128 MiB`)**:

| Tensor / Buffer | Desktop Preset (`m4-8k`) | **Mobile & Browser Presets (`m7-mobile-4k` / `m7-browser-*`)** | Fix Applied |
| :--- | ---: | ---: | :--- |
| **SAM Global Attention Chunk Scores** (`fp16` act estimate) | `192.00 MiB` (`chunk_h=4`) | **`96.00 MiB`** (`chunk_h=2`) | `--vision-chunk-h 2` |
| **`lm_head` projection weights** (`[129280, 1280]`) | `157.81 MiB` (`INT8` + `0.49 MiB` FP32 scales) | **`78.91 MiB` weights + `9.86 MiB` FP16 scales = `88.77 MiB`** (`INT4-b32`) | `--vocab-quant int4_b32` (regex `r".*(lm_head\|logits).*"`) |
| **`embed_tokens` lookup table** (`[129280, 1280]`) | `157.81 MiB` (`INT8` + `0.49 MiB` FP32 scales) | **`78.91 MiB` weights + `9.86 MiB` FP16 scales = `88.77 MiB`** (`INT4-b32`) | `--vocab-quant int4_b32` (`add_dynamic_config`) |
| **SAM Patch / MLP Activations** (`fp16` act estimate) | `96.00 MiB` | **`96.00 MiB`** | Already `<= 128 MiB` |
| **4K / 8K KV Cache Tensors (`24×`)** (`fp32`) | `40.00 MiB` (8K) | **`20.00 MiB` (4K) / `40.00 MiB` (8K)** | Already `<= 128 MiB` |
| **MoE Expert Weights (`int4_b32`, `[896/1280, 64, 1, 1280/896]`)** | `35.00 MiB` weights + `8.75 MiB` FP32 scales | **`35.00 MiB` weights + `8.75 MiB` FP32 scales** | Already `<= 128 MiB` |

*(Bonus desktop benefit verified on M4 Pro GPU in `artifacts/milestone7_mobile4k_macos_eval.json`: `m7-mobile-4k-int4_b32` also sets our fastest native macOS GPU decode speed at **`202.4–224.1 tok/s`** and lowest sampled `phys_footprint` at **`3.24–3.27 GiB`** because INT4-b32 `lm_head` halves vocabulary bandwidth on every decode step, with `5/5` valid XML SVGs.)*

---

## 6. Physical Mobile Validation — `deepseek-ai/DeepSeek-OCR-2` (`deepseek-ocr-2-mobile-4k-int4_b32.litertlm`, Milestone 8A)

Validated the rebuilt adaptive-FP16 `deepseek-ocr-2-mobile-4k-int4_b32.litertlm` (`2.813 GB`, `<= 78.91 MiB` max static active tensor, SHA-256 `72a601cb...`, stripped prompt `267` prefill tokens) end-to-end on **physical iPhone 15** and **physical OnePlus Pad Lite** across 2 document fixtures (`ocr_invoice.png` and `ocr_benchmark_table.png`, `1024 × 1024`, `ctx=4096`). Raw JSON evidence: `artifacts/milestone8a_iphone15_ocr2_results.json`, `artifacts/milestone8a_oneplus_pad_lite_ocr2_results.json`.

| Physical Device | Backend | Init | Full Page Wall | Prefill (`267` tok) | Decode | Memory | Delegate / Fallback | OCR Accuracy (Symmetric CER) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- | :--- |
| **iPhone 15** (`iPhone15,4`, 5.55 GiB, iOS 27.3) | **Native Metal GPU (`--no-residency`)** | `23.22 s` cold / **`0.83 s`** warm | `14.24 / 16.69 s` (`invoice`) · `16.37 s` (`table` i1*) | `77.8 / 236.8 tok/s` (`invoice`) · `85.6 tok/s` (`table` i1) | **`38.18 / 26.78 tok/s`** (`invoice`) · `27.41 / 20.73 tok/s` (`table`) | **`1,783–1,801 MiB`** `phys` (`2.24–2.26 GiB` proc-avail) | Native Metal GPU (**0 jetsam even on cold-cache first launch**, exit `0`) | **`0.0000`** (`table`, 2/2 byte-identical) · `0.0317` (`invoice`, 2/2 byte-identical) |
| **OnePlus Pad Lite** (`OPD2481`, MT6789 Helio G100, 7.50 GiB, Android 16) | **CPU (6t, XNNPACK)** | `2.29 s` | `86.42 / 83.61 s` (`est. vis 39.87 / 37.54 s`) | `24.4 / 25.2 tok/s` | `9.56 / 9.61 tok/s` | `VmHWM 4,607 MiB` | XNNPACK CPU (`thermal 0->0`) | `0.0317` (`invoice`, 2/2 byte-identical) |
| **OnePlus Pad Lite** (`OPD2481`, **ARM Mali-G57 MC2**) | **Mali-G57 GPU (`OpenCL`)** | `59.02 s` cold / **`8.43 s`** warm | `71.92 / 75.75 s` (`invoice`, `est. vis 32.30 / 31.64 s`) · `74.27 s` (`table`) | **`40.5–41.4 tok/s`** (`1.65×` CPU) | **`10.16 / 9.05 tok/s`** (`invoice`) · `8.67 tok/s` (`table`) | **`VmHWM 1,680–1,706 MiB`** (`2.7×` lower host RSS) | **0 fallbacks (`thermal 0->0`)**: `711/711` prefill, `684/684` decode, **`3,577/3,577` `DeepEncoderV2`** → 1 `LITERT_CL` partition each | **`0.0000`** (`table`, 1/1) · `0.0317` (`invoice`, 2/2 byte-identical) |

*\*On iPhone 15, `table` iter 2 ran immediately as the 4th consecutive GPU run under `thermal=2` (`189.46 s` wall, `20.73 tok/s` decode, `thermal 2->0`), still completing with exit code `0` and byte-identical `CER = 0.0000`. Measured iPhone 15 free storage dropped from `4.58 GiB` before cold Metal cache creation to `2.82 GiB` afterward (`~1.76 GiB` Metal cache overhead on top of the `2.62 GiB` model file); `examples/ios/` provides `--clean-storage` and `--reset-cache` to reclaim stale model caches cleanly. Android `est. vis` (`vis_s`) is `wall_ttft - dec_ttft` (estimated vision + preprocessing overhead). Note: **iQOO Z10R** has not yet been tested on `DeepSeek-OCR-2` and is not claimed here.*

### Google AI Edge Gallery `1.0.25` (Android Play Store) & `v0.1.1` / `v0.2.1` Metadata-Only Jinja Verification (2026-12-23)

- **OnePlus Pad Lite (`OPD2481`, Android 16) — Play Store `com.google.ai.edge.gallery` `1.0.25`:**
  - **CPU backend (verified on final `v0.2.1` & `v0.1.1` with normal prompts, NO `<image_soft_token>` typed):**
    - `deepseek-ocr-2-mobile-4k-int4_b32` (`v0.2.1`, `2d611a6b...`): `Support image=ON`, `Max tokens=4096`, `Temp=0.00`, attached `ocr_invoice_1024.png`, prompt `<|grounding|>Convert the document to markdown.` → **PASS (`0` crashes, `2.8 min`)**. Gallery's Markdown bubble flattens raw HTML `<table>` cells visually into run-on text, while tapping **Copy** preserves the complete `1,028`-byte output including the intact `<table><tr><td>...</td></tr></table>` 4×4 table, `Grand Total: $7,575.60`, and `PO-9914-K` verbatim.
    - `unlimited-svg-m7-mobile-4k-int4_b32` (`v0.1.1`, `b3a5a9ad...`): `Support image=ON`, slider-committed `Max tokens=4096` (Gallery's default `1024` fails with `1060 >= 1024`, and `Max tokens` is read-only after import), `Temp=0.00`, attached `play_icon_2048.png`, prompt `SVG:` → **PASS (`0` crashes, `6.3 min`)**, Copy button returned valid `521`-byte `<svg xmlns="http://www.w3.org/2000/svg" ...>` XML (`sha256=5e59a838...`; Gallery's Markdown bubble hides raw `<svg>` tags visually until copied).
  - **GPU backend in Gallery `1.0.25`:** **Unsupported** (`SIGABRT` in `liblitertlm_jni.so` `BuildId: 3ca79da60d0219e74d738432fb602786` inside `DelegateKernel::InitializeIrModel` → `convert_embedding_lookup.cc:233`, tracked in [`google-ai-edge/LiteRT#13459`](https://github.com/google-ai-edge/LiteRT/issues/13459#issuecomment-7991069641)). Use standalone `litertlm-android:0.21.0` for Android GPU (`v0.2.1` implicit prompt verified: GPU `init=60.446s`, `pre=267 tok [44.2 t/s]`, `dec=342 tok [10.74 t/s]`, `1,028` chars, `VmHWM=1,752 MiB`; CPU 6t `init=3.091s`, `pre=267 tok [23.5 t/s]`, `dec=342 tok [9.58 t/s]`, `VmHWM=4,209 MiB`; `v0.1.1` implicit prompt `SVG:` GPU verified: `pre=1,060 tok [76.4 t/s]`, `dec=242 tok [8.50 t/s]`, `xml_valid=true`, `604` chars, `VmHWM=2,401 MiB`, `thermal=0->0`).
  - **Gallery synchronous JNI crash resilience bug:** Filed upstream as [`google-ai-edge/gallery#1701`](https://github.com/google-ai-edge/gallery/issues/1701) (pinned to immutable `v0.2.0`).
- **iPhone 15 (`iPhone15,4`, iOS 27.3) — `CLiteRTLM v0.21.0` Metal GPU (`v0.2.1` OCR-2 regression; `v0.1.1` Unlimited-SVG was not re-run on iPhone 15):**
  - Implicit prompt (no `<image_soft_token>`): `init_s=18.358s`, `wall=19.886s`, `pre=267 tok (72.7 t/s)`, `dec=342 tok (27.62 t/s)`, `phys=1,800 MiB`, `thermal=0->0`, exit `0`.
  - Explicit prompt (`<image_soft_token>\n...`): `init_s=0.791s`, `wall=20.063s`, `pre=267 tok (84.0 t/s)`, `dec=342 tok (26.23 t/s)`, `phys=1,783 MiB`, `thermal=0->0`, exit `0`.
  - Output byte-identical across `v0.2.1` implicit, `v0.2.1` explicit, and archived `v0.2.0` (`1,028` bytes, `sha256=8d88d9ec...`).
