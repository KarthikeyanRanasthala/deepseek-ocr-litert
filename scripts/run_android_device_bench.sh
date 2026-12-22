#!/usr/bin/env bash
# Physical Android device probe & benchmark helper for iQOO Z10R / OnePlus Pad Lite.
# Verifies actual hardware specs, RAM, storage, OpenCL/Vulkan/NPU availability via ADB,
# deploys the official LiteRT-LM Android test app + mobile `.litertlm` artifact,
# executes backends in order (default: cpu,gpu; npu is opt-in), saves full logcat for
# fallback auditing, and pulls generated SVGs back to the host for visual evaluation.
set -euo pipefail

ADB="${ADB:-$(command -v adb 2>/dev/null || echo "${ANDROID_HOME:-$HOME/Library/Android/sdk}/platform-tools/adb")}"
SERIAL=""
PROBE_ONLY=0
MODEL=""
IMAGE="tests/fixtures/play_icon.png"
APK=""
CTX=4096
REPEAT=2
THREADS=6
BACKENDS="cpu,gpu"
IMAGE_SIZE=""
TASK_MODE=""
PROMPT=""
SKIP_INSTALL=0
OUT_DIR="artifacts/android_device_logs"

usage() {
  cat <<EOF
Usage: $0 [--probe-only] [--serial <adb-serial>] --model <path.litertlm> --apk <app-debug.apk> [options]

Options:
  --probe-only           Inspect connected device specs and exit
  --serial <id>          Target specific ADB device serial (required when >1 device connected)
  --model <path>         Path to .litertlm artifact
  --image <path>         Input image path (default: tests/fixtures/play_icon.png)
  --apk <path>           Path to built app-debug.apk
  --ctx <tokens>         Context window size (default: 4096)
  --repeat <n>           Iterations per backend >= 1 (default: 2)
  --threads <n>          CPU threads (default: 6)
  --backends <list>      Comma-separated backends (default: cpu,gpu; npu is opt-in)
  --image-size <px>      Preprocess canvas size (default: auto 2048 for SVG, 1024 for OCR-2)
  --task <svg|ocr>       Benchmark mode (default: auto by model filename)
  --prompt <text>        Custom user prompt text
  --skip-install         Skip adb install -r when the APK is already installed on the device
  --out-dir <dir>        Host directory for logs and pulled outputs (default: artifacts/android_device_logs)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --probe-only) PROBE_ONLY=1; shift ;;
    --serial) SERIAL="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --apk) APK="$2"; shift 2 ;;
    --ctx) CTX="$2"; shift 2 ;;
    --repeat) REPEAT="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --backends) BACKENDS="$2"; shift 2 ;;
    --image-size) IMAGE_SIZE="$2"; shift 2 ;;
    --task) TASK_MODE="$2"; shift 2 ;;
    --prompt) PROMPT="$2"; shift 2 ;;
    --skip-install) SKIP_INSTALL=1; shift ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; usage >&2; exit 2 ;;
  esac
done

echo "=== 1. ADB Physical Device Check ==="
DEVICES="$("$ADB" devices -l | grep -v "^List of" | grep -E "[[:space:]]device([[:space:]]|$)" || true)"
if [[ -z "$DEVICES" ]]; then
  echo "ERROR: No authorized physical Android device connected via ADB." >&2
  echo "Connect your device via USB, enable USB Debugging, and accept the RSA prompt." >&2
  exit 1
fi
echo "$DEVICES"

ADB_CMD=("$ADB")
if [[ -n "$SERIAL" ]]; then
  if ! printf "%s\n" "$DEVICES" | awk '{print $1}' | grep -Fxq "$SERIAL"; then
    echo "ERROR: Requested ADB serial '${SERIAL}' is not among authorized connected devices." >&2
    exit 1
  fi
  ADB_CMD+=(-s "$SERIAL")
else
  DEV_COUNT="$(printf "%s\n" "$DEVICES" | grep -c . || true)"
  if [[ "$DEV_COUNT" -gt 1 ]]; then
    echo "ERROR: Multiple Android devices connected (${DEV_COUNT}). Pass --serial <id>." >&2
    exit 2
  fi
fi

echo "=== 2. Verified Device Specifications ==="
"${ADB_CMD[@]}" shell '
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
  echo "ERROR: Pass --model <path.litertlm> and --apk <app-debug.apk> to deploy and run benchmarks." >&2
  exit 2
fi
if [[ ! -f "$MODEL" ]]; then
  echo "ERROR: Model file not found: ${MODEL}" >&2
  exit 1
fi
if [[ ! -f "$IMAGE" ]]; then
  echo "ERROR: Image file not found: ${IMAGE}" >&2
  exit 1
fi
if [[ ! -f "$APK" ]]; then
  echo "ERROR: APK file not found: ${APK}" >&2
  exit 1
fi
if ! [[ "$REPEAT" =~ ^[0-9]+$ ]] || [[ "$REPEAT" -lt 1 ]]; then
  echo "ERROR: --repeat must be an integer >= 1 (got '${REPEAT}')." >&2
  exit 2
fi

PKG="dev.deepseekocr.unlimitedsvg.bench"
REMOTE_DIR="/data/user/0/${PKG}/files"
MODEL_NAME="$(basename "$MODEL")"
IMG_NAME="$(basename "$IMAGE")"
LOCAL_SIZE="$(wc -c < "$MODEL" | tr -d ' ')"
mkdir -p "$OUT_DIR"

echo "=== 3. Install APK & Stage Model + Fixture ==="
if [[ "$SKIP_INSTALL" -eq 0 ]]; then
  "${ADB_CMD[@]}" install -r "$APK"
else
  echo "Skipping adb install -r (--skip-install)."
fi

REMOTE_SIZE="$("${ADB_CMD[@]}" shell "run-as ${PKG} stat -c%s files/${MODEL_NAME}" 2>/dev/null | tr -d '\r' || echo 0)"
NEED_PUSH=1
if [[ "$REMOTE_SIZE" == "$LOCAL_SIZE" ]]; then
  if command -v shasum >/dev/null 2>&1; then
    LOCAL_SHA="$(shasum -a 256 "$MODEL" | awk '{print $1}')"
  else
    LOCAL_SHA="$(sha256sum "$MODEL" | awk '{print $1}')"
  fi
  REMOTE_SHA="$("${ADB_CMD[@]}" shell "run-as ${PKG} sha256sum files/${MODEL_NAME}" 2>/dev/null | awk '{print $1}' | tr -d '\r' || true)"
  if [[ -n "$REMOTE_SHA" && "$REMOTE_SHA" == "$LOCAL_SHA" ]]; then
    echo "Model already staged in ${REMOTE_DIR}/${MODEL_NAME} (SHA-256 verified, ${LOCAL_SIZE} bytes); skipping push."
    NEED_PUSH=0
  else
    echo "Staged model SHA-256 mismatch or unavailable (remote=${REMOTE_SHA:-none}); re-staging ${MODEL_NAME}."
  fi
fi
if [[ "$NEED_PUSH" -eq 1 ]]; then
  TMP_STAGE="/data/local/tmp/${MODEL_NAME}"
  "${ADB_CMD[@]}" push "$MODEL" "${TMP_STAGE}"
  echo "Copying model into app-private UFS storage (${REMOTE_DIR}/${MODEL_NAME})..."
  "${ADB_CMD[@]}" shell "cat '${TMP_STAGE}' | run-as ${PKG} sh -c 'mkdir -p files && cat > files/${MODEL_NAME}' && rm -f '${TMP_STAGE}'"
fi
"${ADB_CMD[@]}" push "$IMAGE" "/data/local/tmp/${IMG_NAME}"
"${ADB_CMD[@]}" shell "cat '/data/local/tmp/${IMG_NAME}' | run-as ${PKG} sh -c 'mkdir -p files && cat > files/${IMG_NAME}' && rm -f '/data/local/tmp/${IMG_NAME}'"

# Preserve prior stay_on_while_plugged_in setting and restore it cleanly on exit
PRIOR_STAY_ON="$("${ADB_CMD[@]}" shell settings get global stay_on_while_plugged_in 2>/dev/null | tr -d '\r' || true)"
restore_stay_on() {
  if [[ "$PRIOR_STAY_ON" =~ ^[0-9]+$ ]]; then
    "${ADB_CMD[@]}" shell settings put global stay_on_while_plugged_in "$PRIOR_STAY_ON" 2>/dev/null || true
  else
    "${ADB_CMD[@]}" shell settings delete global stay_on_while_plugged_in 2>/dev/null || true
  fi
}
trap restore_stay_on EXIT
"${ADB_CMD[@]}" shell svc power stayon usb 2>/dev/null || true

IFS=',' read -r -a BE_LIST <<< "$BACKENDS"
FAILED=0

for BE in "${BE_LIST[@]}"; do
  BE="$(printf '%s' "$BE" | tr '[:upper:]' '[:lower:]' | tr -d '[:space:]')"
  echo "=== 4. Running backend=${BE} (ctx=${CTX}, repeat=${REPEAT}, threads=${THREADS}) ==="
  "${ADB_CMD[@]}" logcat -c
  "${ADB_CMD[@]}" shell am force-stop "$PKG"
  # Clear ONLY previous per-backend logs and generated outputs before launching
  "${ADB_CMD[@]}" shell "run-as ${PKG} sh -c 'rm -f files/bench_log_${BE}.txt files/out_${BE}_iter*.svg files/out_${BE}_iter*.txt files/out_${BE}_iter*.raw.txt'" 2>/dev/null || true
  rm -f "${OUT_DIR}/out_${BE}_ctx${CTX}_iter"*.svg "${OUT_DIR}/out_${BE}_ctx${CTX}_iter"*.txt

  "${ADB_CMD[@]}" shell input keyevent KEYCODE_WAKEUP 2>/dev/null || true
  "${ADB_CMD[@]}" shell wm dismiss-keyguard 2>/dev/null || true
  START_ARGS=(
    am start -W -n "${PKG}/.MainActivity"
    --es model_path "${REMOTE_DIR}/${MODEL_NAME}"
    --es image_path "${REMOTE_DIR}/${IMG_NAME}"
    --es backend "$BE"
    --ei threads "$THREADS"
    --ei max_num_tokens "$CTX"
    --ei repeat "$REPEAT"
    --ez autorun true
  )
  if [[ -n "$IMAGE_SIZE" ]]; then
    START_ARGS+=(--ei image_size "$IMAGE_SIZE")
  fi
  if [[ -n "$TASK_MODE" ]]; then
    START_ARGS+=(--es task "$TASK_MODE")
  fi
  if [[ -n "$PROMPT" ]]; then
    START_ARGS+=(--es prompt "$PROMPT")
  fi
  REMOTE_START_CMD=""
  for ARG in "${START_ARGS[@]}"; do
    REMOTE_START_CMD+="$(printf '%q ' "$ARG")"
  done
  "${ADB_CMD[@]}" shell "$REMOTE_START_CMD"

  # Wait until persistent bench_log_${BE}.txt logs BENCH_DONE or RUN_ERROR, or app process exits
  LOG_FILE="${OUT_DIR}/android_${BE}_ctx${CTX}.log"
  APP_LOG_FILE="${OUT_DIR}/bench_log_${BE}_ctx${CTX}.txt"
  : > "$LOG_FILE"
  : > "$APP_LOG_FILE"
  START_TS="$(date +%s)"
  DEAD_SECS=0
  BE_OK=0

  while true; do
    "${ADB_CMD[@]}" logcat -d -v time > "$LOG_FILE"
    APP_LINES="$("${ADB_CMD[@]}" shell "run-as ${PKG} cat files/bench_log_${BE}.txt" 2>/dev/null | tr -d '\r' || true)"
    if [[ -z "$APP_LINES" ]]; then
      APP_LINES="$(grep -E "UnlimitedSvgBench" "$LOG_FILE" || true)"
    fi
    printf "%s\n" "$APP_LINES" > "$APP_LOG_FILE"
    RES_CNT="$(printf "%s\n" "$APP_LINES" | grep -c "RUN_RESULT" || true)"
    DONE_CNT="$(printf "%s\n" "$APP_LINES" | grep -c "BENCH_DONE" || true)"
    ERR_CNT="$(printf "%s\n" "$APP_LINES" | grep -c "RUN_ERROR" || true)"

    if [[ "$ERR_CNT" -ge 1 ]]; then
      echo "[${BE}] FAILED with RUN_ERROR:" >&2
      printf "%s\n" "$APP_LINES"
      FAILED=1
      break
    fi
    if [[ "$DONE_CNT" -ge 1 ]]; then
      if [[ "$RES_CNT" -ge "$REPEAT" ]]; then
        echo "[${BE}] Completed ${RES_CNT}/${REPEAT} runs:"
        printf "%s\n" "$APP_LINES"
        BE_OK=1
      else
        echo "[${BE}] FAILED: BENCH_DONE logged with incomplete RUN_RESULT count (${RES_CNT}/${REPEAT}):" >&2
        printf "%s\n" "$APP_LINES"
        FAILED=1
      fi
      break
    fi
    PID="$("${ADB_CMD[@]}" shell pidof "$PKG" 2>/dev/null | tr -d '\r' || true)"
    if [[ -z "$PID" ]]; then
      DEAD_SECS=$((DEAD_SECS + 3))
      if [[ "$DEAD_SECS" -ge 6 ]]; then
        echo "[${BE}] FAILED: App process exited prematurely (possible OOM/LMK/native crash)." >&2
        printf "%s\n" "$APP_LINES"
        grep -iE "lowmemorykiller|lmkd|Fatal signal|SIGABRT|SIGSEGV|OutOfMemory|litert|OpenCL|fallback|will run on the CPU" "$LOG_FILE" | tail -n 40 || true
        FAILED=1
        break
      fi
    else
      DEAD_SECS=0
    fi
    NOW_TS="$(date +%s)"
    if (( NOW_TS - START_TS > 1200 )); then
      echo "[${BE}] FAILED: Timed out after 1200s (${RES_CNT}/${REPEAT} completed)." >&2
      printf "%s\n" "$APP_LINES"
      FAILED=1
      break
    fi
    sleep 3
  done

  echo "--- Fallback / Delegate Audit (${BE}) ---"
  grep -iE "will run on the CPU|falling back|fallback|OpenCL|delegate|Metal|WebGPU|NPU|NeuroPilot|GPU|litert" "$LOG_FILE" | tail -n 30 || true

  # Pull generated SVGs or OCR text outputs only when backend succeeded
  if [[ "$BE_OK" -eq 1 ]]; then
    for ITER in $(seq 1 "$REPEAT"); do
      if "${ADB_CMD[@]}" shell "run-as ${PKG} test -f files/out_${BE}_iter${ITER}.txt" 2>/dev/null; then
        "${ADB_CMD[@]}" shell "run-as ${PKG} cat files/out_${BE}_iter${ITER}.txt" > "${OUT_DIR}/out_${BE}_ctx${CTX}_iter${ITER}.txt"
      elif "${ADB_CMD[@]}" shell "run-as ${PKG} test -f files/out_${BE}_iter${ITER}.svg" 2>/dev/null; then
        "${ADB_CMD[@]}" shell "run-as ${PKG} cat files/out_${BE}_iter${ITER}.svg" > "${OUT_DIR}/out_${BE}_ctx${CTX}_iter${ITER}.svg"
      else
        echo "[${BE}] WARNING: Expected output missing for iter=${ITER}." >&2
      fi
    done
  fi
done

exit "$FAILED"
