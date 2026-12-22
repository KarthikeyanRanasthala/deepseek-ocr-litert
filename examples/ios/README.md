# Minimal iOS Physical-Device Test App (`CLiteRTLM.xcframework v0.21.0`)

Minimal Swift/iOS test app calling Google's official **`CLiteRTLM.xcframework`** (`v0.21.0`, C API `1.2.0`) directly — zero custom inference SDK or wrapper.

## Target Physical Device

- **iPhone 15** (`iPhone15,4`, A16 Bionic, 6 GB LPDDR5 RAM, iOS 27.3)

> **Important notes:**
> 1. Never claim iOS compatibility based on Xcode Simulator runs. Run on physical iOS hardware and record `os_proc_available_memory()` + `task_vm_info.phys_footprint` before and during inference.
> 2. Includes the `com.apple.developer.kernel.increased-memory-limit` entitlement (`UnlimitedSvgBench.entitlements`), which is essential for 3B+ MoE models on 6–8 GB iPhones.
> 3. Passes a non-NULL `LiteRtLmConversationConfig*` to `litert_lm_conversation_create()` so `CLiteRTLM` `v0.21.0` enables the multimodal vision executor (`EnableConfiguredModalities()`).
> 4. Does **not** override decoder activation precision to FP16 (`tf_lite_prefill_decode` stays FP32; `tf_lite_vision_encoder` uses FP16).
> 5. On 6 GB iPhones (`4,086 MiB` app memory cap with `increased-memory-limit`), disable Metal residency-set pinning (`litert_lm_engine_settings_set_gpu_enable_metal_residency_set(settings, false)` / `--no-residency`) and wrap each conversation iteration in `autoreleasepool { ... }`. This prevents `signal 9` iOS jetsam across repeated conversations and keeps steady-state `phys_footprint` flat at `~2,327 MiB` (`~1,768 MiB` free headroom).

## Verified Physical iPhone 15 Results (`CLiteRTLM v0.21.0`, Metal GPU, 0 CPU Fallback)

- **Artifact:** `unlimited-svg-m7-mobile-4k-int4_b32.litertlm` (`2.734 GB`, `max_active_buffer <= 96 MiB`)
- **Warm Engine Init (`--no-residency`):** `0.715 s`
- **Repeated 2/2 Inference (`play_icon.png`):**
  - Iter 1: **323.6 tok/s** prefill, **11.63 tok/s** decode, `54.65 s` wall time, `2,327 MiB` `phys_footprint`, `1,768 MiB` free, `thermal = 0 → 0`, valid 521-char XML SVG (**`SSIM = 0.9935` / `33.33 dB`**)
  - Iter 2: **271.4 tok/s** prefill, **4.06 tok/s** decode (sustained clock step-down while thermal status stayed `0`), `2,328 MiB` `phys_footprint` (`+1 MiB` drift), byte-identical valid XML SVG (**`SSIM = 0.9935` / `33.33 dB`**)

## Build & Run on Physical iPhone

1. Export the smallest viable `< 128 MiB` 4K mobile artifact:
   ```sh
   uv run python scripts/build_unlimited_svg.py \
     --preset mobile \
     --out artifacts/unlimited-svg-m7-mobile-4k-int4_b32.litertlm
   ```
2. Download stock `CLiteRTLM.xcframework.zip` (`v0.21.0`) from `google-ai-edge/LiteRT-LM` releases and place `CLiteRTLM.xcframework` into `examples/ios/Frameworks/` (or pass `--xcfw` / `CLITERTLM_XCFW` to `scripts/run_ios_device_bench.sh`).
3. Build, sign, install, and run on your connected iPhone 15 via `xcodebuild` + `xcrun devicectl`:
   ```sh
   ./scripts/run_ios_device_bench.sh \
     --device "$DEVICE_UDID" \
     --model artifacts/unlimited-svg-m7-mobile-4k-int4_b32.litertlm \
     --image tests/fixtures/play_icon.png \
     --repeat 2 \
     --no-residency
   ```
