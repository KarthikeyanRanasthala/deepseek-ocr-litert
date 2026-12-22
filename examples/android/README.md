# Minimal Android Physical-Device Test App (`litertlm-android:0.21.0`)

Minimal Kotlin Android test harness calling Google's official **`com.google.ai.edge.litertlm:litertlm-android:0.21.0`** SDK directly — zero custom inference SDK or wrapper. Built following official Android Knowledge Base LiteRT-LM guidance (`android docs fetch kb://android/agents/skills/device-ai/litert/litert-lm/skill`): dedicated single-thread owner executor for `Engine` + `Conversation`, never closing an uninitialized `Engine`, `<uses-native-library android:name="libOpenCL.so" android:required="false"/>`, `FLAG_KEEP_SCREEN_ON`, and app-private UFS `filesDir` model staging.

## Verified Physical Devices (`unlimited-svg-m7-mobile-4k-int4_b32.litertlm`, `2.734 GB`, `<= 96 MiB` GPU buffers)

| Physical Device | SoC / GPU / RAM / OS | Backend | Init | 2048×2048 Vision | Prefill (`1,060` tok) | Decode (`play_icon`) | Memory | Fallback | SVG Quality |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | :---: | :--- |
| **iQOO Z10R** (`I2410`) | MediaTek MT6878 Dimensity 7400 (4×A78 + 4×A55) · 8 GB (`7,445 MiB`) · Android 16 | **CPU (4t)** | **1.34 s** | 137.1 / 135.7 s | 51.5 / 53.2 t/s | **13.28 / 13.69 t/s** | `VmHWM 3.46 GiB` | N/A | **2/2 valid**, byte-identical, **`SSIM = 0.9921`** |
| **iQOO Z10R** (`I2410`) | MediaTek MT6878 · **ARM Mali-G615 MC2** (`libOpenCL.so`) · Android 16 | **Mali-G615 GPU (`OpenCL`)** | 30.56 s cold / **6.84 s warm** | **86.6 / 84.3 s** (**79.7 s warm**) | **236.9 / 243.6 t/s** (`4.6×` CPU) | **11.60 / 12.58 t/s** (`12.26` warm) | `VmHWM 2.24 GiB` + **`4.47 GiB` GPU** | **0** (`711/711` + `684/684` + `6555/6555` → `LITERT_CL`) | **3/3 valid**, **`SSIM = 0.9845`** (iter 2) / `0.9575` (warm) |
| **OnePlus Pad Lite** (`OPD2481`) | MediaTek MT6789 Helio G100 (2×A76 + 6×A55) · 8 GB (`7,680 MiB`) · Android 16 | **CPU (6t)** | **1.64 s** | 227.4 / 227.1 s | 42.5 / 42.3 t/s | **8.29 / 8.34 t/s** | `VmHWM 4.46 GiB` | N/A | **2/2 valid**, byte-identical, **`SSIM = 0.9921`** |
| **OnePlus Pad Lite** (`OPD2481`) | MediaTek MT6789 · **ARM Mali-G57 MC2** (`libOpenCL.so`) · Android 16 | **Mali-G57 GPU (`OpenCL`)** | 59.47 s cold | **184.8 / 181.1 s** | **75.4 / 76.4 t/s** (`1.8×` CPU) | **8.33 / 8.28 t/s** | `VmHWM 2.37 GiB` + **`4.39 GiB` GPU** | **0** (`711/711` + `684/684` → `LITERT_CL`) | **2/2 valid**, **`SSIM = 0.9912`** (iter 2) |
| Both devices | MediaTek NeuroPilot (`libneuron_runtime*.so`) | **MediaTek NPU** | — | — | — | — | — | **UNSUPPORTED** | Generic `.litertlm` lacks `TF_LITE_AUX`; `npu_registry` fell back to CPU XNNPACK — halted & rejected |

> **Verification policy:** Never claim Android compatibility based on emulators or builds alone. Always run end-to-end on physical devices via ADB in strict order `cpu` → `gpu` → `npu` and audit `logcat` (`Replacing <n> out of <n> node(s) with delegate (LITERT_CL)`) to confirm zero silent CPU fallback.

## Build & Run on Physical Device

1. Export the `< 128 MiB` 4K mobile artifact on your Mac:
   ```sh
   uv run python scripts/build_unlimited_svg.py \
     --preset mobile \
     --out artifacts/unlimited-svg-m7-mobile-4k-int4_b32.litertlm
   ```
2. Enable **Developer Options → USB Debugging** on the Android device and connect via USB.
3. Verify device detection & hardware capabilities via ADB:
   ```sh
   ./scripts/run_android_device_bench.sh --probe-only
   ```
4. Build the APK from the repository root (note: this sample does not bundle a Gradle wrapper, so install **Gradle 8.11.1** with **JDK 17** on your `PATH`; `litertlm-android:0.21.0` ships Java 25 classfile bytecode + Kotlin `2.4.0` metadata, so `build.gradle.kts` pins Kotlin `2.4.0`, R8 `9.6.3`, and `buildToolsVersion = "36.0.0"` under AGP 8.9.1):
   ```sh
   gradle -p examples/android :app:assembleDebug
   ```
5. Stage the model into app-private UFS storage (`filesDir`), install the APK, and run CPU → GPU benchmarks with delegate fallback auditing (`--backends` defaults to `cpu,gpu`; `npu` is opt-in only via `--backends cpu,gpu,npu`, and pass `--serial <id>` when multiple devices are connected):
   ```sh
   ./scripts/run_android_device_bench.sh \
     --model artifacts/unlimited-svg-m7-mobile-4k-int4_b32.litertlm \
     --image tests/fixtures/play_icon.png \
     --apk examples/android/app/build/outputs/apk/debug/app-debug.apk \
     --ctx 4096 --repeat 2 --threads 4 --backends cpu,gpu
   ```
