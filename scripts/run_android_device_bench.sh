#!/usr/bin/env bash
# Physical Android device probe & benchmark helper for iQOO Z10R / OnePlus Pad Lite.
# Verifies actual hardware specs, RAM, storage, OpenCL/Vulkan/NPU availability via ADB,
# deploys the official LiteRT-LM Android test app + mobile `.litertlm` artifact,
# executes CPU -> GPU -> NPU in strict order, saves full logcat for fallback auditing,
# and pulls generated SVGs back to the host for visual evaluation.
set -euo pipefail

ADB="${ADB:-$(command -v adb 2>/dev/null || echo "${ANDROID_HOME:-$HOME/Library/Android/sdk}/platform-tools/adb")}"
PROBE_ONLY=0
MODEL=""
IMAGE="tests/fixtures/play_icon.png"
APK=""
CTX=4096
REPEAT=2
THREADS=6
BACKENDS="cpu,gpu,npu"
OUT_DIR="artifacts/android_device_logs"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --probe-only) PROBE_ONLY=1; shift ;;
    --model) MODEL="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --apk) APK="$2"; shift 2 ;;
    --ctx) CTX="$2"; shift 2 ;;
    --repeat) REPEAT="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --backends) BACKENDS="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

echo "=== 1. ADB Physical Device Check ==="
DEVICES=$("$ADB" devices -l | grep -v "^List of" | grep -E "\bdevice\b" || true)
if [[ -z "$DEVICES" ]]; then
  echo "ERROR: No authorized physical Android device connected via ADB."
  echo "Please connect iQOO Z10R or OnePlus Pad Lite via USB, enable USB Debugging, and accept the RSA prompt."
  exit 1
fi
echo "$DEVICES"

echo "=== 2. Verified Device Specifications ==="
"$ADB" shell '
echo "Manufacturer / Model: $(getprop ro.product.manufacturer) $(getprop ro.product.model) ($(getprop ro.product.device))"
echo "SoC / Board:          $(getprop ro.soc.manufacturer) $(getprop ro.soc.model) / $(getprop ro.board.platform)"
echo "Android / API:        $(getprop ro.build.version.release) (SDK $(getprop ro.build.version.sdk))"
echo "CPU ABI / Cores:      $(getprop ro.product.cpu.abi) / $(nproc) cores"
echo "Memory:"
free -m
echo "Storage (/data):"
df -h /data | tail -n 1
echo "OpenCL / Vulkan / MediaTek NeuroPilot libs:"
ls -la /vendor/lib64/libOpenCL* /system/vendor/lib64/libOpenCL* /vendor/lib64/libGLES_mali* /vendor/lib64/libneuron* /vendor/lib64/libapu* 2>&1 || true
echo "GLES / Vulkan renderer:"
dumpsys SurfaceFlinger 2>/dev/null | grep -iE "GLES:|Vulkan" | head -n 4 || true
'

if [[ "$PROBE_ONLY" -eq 1 ]]; then
  exit 0
fi

if [[ -z "$MODEL" || -z "$APK" ]]; then
  echo "Pass --model <path.litertlm> and --apk <app-debug.apk> to deploy and run benchmarks."
  exit 2
fi

PKG="dev.deepseekocr.unlimitedsvg.bench"
REMOTE_DIR="/data/user/0/${PKG}/files"
EXT_DIR="/sdcard/Android/data/${PKG}/files"
MODEL_NAME="$(basename "$MODEL")"
IMG_NAME="$(basename "$IMAGE")"
LOCAL_SIZE="$(stat -f%z "$MODEL")"
mkdir -p "$OUT_DIR"

echo "=== 3. Install APK & Stage Model + Fixture ==="
"$ADB" install -r "$APK"
# Ensure no shell-owned external dir conflicts with app getExternalFilesDir(null)
"$ADB" shell "rm -rf /sdcard/Android/data/${PKG}" 2>/dev/null || true

REMOTE_SIZE="$("$ADB" shell "run-as ${PKG} stat -c%s files/${MODEL_NAME}" 2>/dev/null | tr -d '\r' || echo 0)"
if [[ "$REMOTE_SIZE" == "$LOCAL_SIZE" ]]; then
  echo "Model already staged in ${REMOTE_DIR}/${MODEL_NAME} (${LOCAL_SIZE} bytes); skipping push."
else
  TMP_STAGE="/data/local/tmp/${MODEL_NAME}"
  TMP_SIZE="$("$ADB" shell stat -c%s "${TMP_STAGE}" 2>/dev/null | tr -d '\r' || echo 0)"
  if [[ "$TMP_SIZE" != "$LOCAL_SIZE" ]]; then
    "$ADB" push "$MODEL" "${TMP_STAGE}"
  fi
  echo "Copying model into app-private UFS storage (${REMOTE_DIR}/${MODEL_NAME})..."
  "$ADB" shell "cat '${TMP_STAGE}' | run-as ${PKG} sh -c 'mkdir -p files && cat > files/${MODEL_NAME}' && rm -f '${TMP_STAGE}'"
fi
"$ADB" push "$IMAGE" "/data/local/tmp/${IMG_NAME}"
"$ADB" shell "cat '/data/local/tmp/${IMG_NAME}' | run-as ${PKG} sh -c 'mkdir -p files && cat > files/${IMG_NAME}' && rm -f '/data/local/tmp/${IMG_NAME}'"

IFS=',' read -r -a BE_LIST <<< "$BACKENDS"
# Keep device awake while USB-powered so Android Doze / cpuset:/restricted doesn't throttle benchmarks
"$ADB" shell svc power stayon usb 2>/dev/null || true
trap '"$ADB" shell svc power stayon false 2>/dev/null || true' EXIT

for BE in "${BE_LIST[@]}"; do
  echo "=== 4. Running backend=${BE} (ctx=${CTX}, repeat=${REPEAT}, threads=${THREADS}) ==="
  "$ADB" logcat -c
  "$ADB" shell am force-stop "$PKG"
  "$ADB" shell input keyevent KEYCODE_WAKEUP 2>/dev/null || true
  "$ADB" shell wm dismiss-keyguard 2>/dev/null || true
  "$ADB" shell am start -W -n "${PKG}/.MainActivity" \
    --es model_path "${REMOTE_DIR}/${MODEL_NAME}" \
    --es image_path "${REMOTE_DIR}/${IMG_NAME}" \
    --es backend "$BE" \
    --ei threads "$THREADS" \
    --ei max_num_tokens "$CTX" \
    --ei repeat "$REPEAT" \
    --ez autorun true

  # Wait until persistent bench_log_${BE}.txt logs BENCH_DONE or RUN_ERROR, or app process exits
  LOG_FILE="${OUT_DIR}/android_${BE}_ctx${CTX}.log"
  APP_LOG_FILE="${OUT_DIR}/bench_log_${BE}_ctx${CTX}.txt"
  : > "$LOG_FILE"
  : > "$APP_LOG_FILE"
  START_TS="$(date +%s)"
  DEAD_SECS=0
  while true; do
    "$ADB" logcat -d -v time > "$LOG_FILE"
    APP_LINES="$("$ADB" shell "run-as ${PKG} cat files/bench_log_${BE}.txt" 2>/dev/null | tr -d '\r' || true)"
    if [[ -z "$APP_LINES" ]]; then
      APP_LINES="$(grep -E "UnlimitedSvgBench" "$LOG_FILE" || true)"
    fi
    printf "%s\n" "$APP_LINES" > "$APP_LOG_FILE"
    RES_CNT="$(printf "%s\n" "$APP_LINES" | grep -c "RUN_RESULT" || true)"
    DONE_CNT="$(printf "%s\n" "$APP_LINES" | grep -c "BENCH_DONE" || true)"
    ERR_CNT="$(printf "%s\n" "$APP_LINES" | grep -c "RUN_ERROR" || true)"
    if [[ "$ERR_CNT" -ge 1 ]]; then
      echo "[${BE}] Completed with RUN_ERROR:"
      printf "%s\n" "$APP_LINES"
      break
    fi
    if [[ "$DONE_CNT" -ge 1 || "$RES_CNT" -ge "$REPEAT" ]]; then
      echo "[${BE}] Completed ${RES_CNT}/${REPEAT} runs:"
      printf "%s\n" "$APP_LINES"
      break
    fi
    PID="$("$ADB" shell pidof "$PKG" 2>/dev/null | tr -d '\r' || true)"
    if [[ -z "$PID" ]]; then
      DEAD_SECS=$((DEAD_SECS + 3))
      if [[ "$DEAD_SECS" -ge 6 ]]; then
        echo "[${BE}] App process exited prematurely (possible OOM/LMK/native crash)."
        printf "%s\n" "$APP_LINES"
        grep -iE "lowmemorykiller|lmkd|Fatal signal|SIGABRT|SIGSEGV|OutOfMemory|litert|OpenCL|fallback|will run on the CPU" "$LOG_FILE" | tail -n 40 || true
        break
      fi
    else
      DEAD_SECS=0
    fi
    NOW_TS="$(date +%s)"
    if (( NOW_TS - START_TS > 1200 )); then
      echo "[${BE}] Timed out after 1200s."
      printf "%s\n" "$APP_LINES"
      break
    fi
    sleep 3
  done

  echo "--- Fallback / Delegate Audit (${BE}) ---"
  grep -iE "will run on the CPU|falling back|fallback|OpenCL|delegate|Metal|WebGPU|NPU|NeuroPilot|GPU|litert" "$LOG_FILE" | tail -n 30 || true

  # Pull generated SVGs from app-private files/ (or external files fallback)
  for ITER in $(seq 1 "$REPEAT"); do
    if "$ADB" shell "run-as ${PKG} test -f files/out_${BE}_iter${ITER}.svg" 2>/dev/null; then
      "$ADB" shell "run-as ${PKG} cat files/out_${BE}_iter${ITER}.svg" > "${OUT_DIR}/out_${BE}_ctx${CTX}_iter${ITER}.svg"
    elif "$ADB" shell "[ -f '${EXT_DIR}/out_${BE}_iter${ITER}.svg' ]" 2>/dev/null; then
      "$ADB" pull "${EXT_DIR}/out_${BE}_iter${ITER}.svg" "${OUT_DIR}/out_${BE}_ctx${CTX}_iter${ITER}.svg"
    fi
  done
done
