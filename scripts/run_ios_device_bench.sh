#!/usr/bin/env bash
# Physical iOS device build, install, and validation runner using official CLiteRTLM.xcframework v0.21.0.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IOS_DIR="${REPO_ROOT}/examples/ios"

DEVICE=""
TEAM_ID=""
BUNDLE_ID="dev.deepseekocr.unlimitedsvg.bench"
MODEL=""
IMAGE="tests/fixtures/play_icon.png"
XCFW="${CLITERTLM_XCFW:-}"
BACKEND="gpu"
CTX=4096
REPEAT=2
IMAGE_SIZE=""
TASK_MODE=""
PROMPT=""
SKIP_COPY_MODEL=0
CLEAN_STORAGE=0
RESET_CACHE=0
ENABLE_RESIDENCY=0
USE_CONSOLE=1
CONSOLE_TIMEOUT=600
DERIVED=""

usage() {
  cat <<EOF
Usage: $0 --device <UDID> --model <path.litertlm> [options]

Options:
  --device <UDID>        Physical iOS device identifier (run: xcrun devicectl list devices)
  --model <path>         Path to .litertlm artifact (relative to repo root or absolute)
  --image <path>         Input image path (default: tests/fixtures/play_icon.png)
  --xcfw <path>          Path to CLiteRTLM.xcframework (default: examples/ios/Frameworks or artifacts/...)
  --team <TEAM_ID>       Apple Developer Team ID for code signing
  --bundle-id <id>       App bundle identifier (default: dev.deepseekocr.unlimitedsvg.bench)
  --backend <gpu|cpu>    Execution backend (default: gpu)
  --ctx <tokens>         Context window size (default: 4096)
  --repeat <n>           Number of inference iterations >= 1 (default: 2)
  --image-size <px>      Preprocess canvas size (default: auto 2048 for SVG, 1024 for OCR-2)
  --task <svg|ocr>       Benchmark mode (default: auto by model filename)
  --prompt <text>        Custom user prompt text
  --skip-copy-model      Skip copying the .litertlm file if already staged in app Documents/
  --clean-storage        Remove other staged .litertlm models and caches inside the app container first
  --reset-cache          Clear this model's LiteRT cache directory before engine init
  --no-residency         Disable Metal residency-set pinning (default; required on 6-8 GB iPhones)
  --enable-residency     Enable Metal residency-set pinning
  --no-console           Launch detached without attaching devicectl --console
  --timeout <seconds>    Bounded timeout for --console launch (default: 600)
  --derived-data <dir>   Reuse a specific Xcode DerivedData directory (default: isolated mktemp dir)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --device) DEVICE="$2"; shift 2 ;;
    --team) TEAM_ID="$2"; shift 2 ;;
    --bundle-id) BUNDLE_ID="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --xcfw) XCFW="$2"; shift 2 ;;
    --backend) BACKEND="$2"; shift 2 ;;
    --ctx) CTX="$2"; shift 2 ;;
    --repeat) REPEAT="$2"; shift 2 ;;
    --image-size) IMAGE_SIZE="$2"; shift 2 ;;
    --task) TASK_MODE="$2"; shift 2 ;;
    --prompt) PROMPT="$2"; shift 2 ;;
    --skip-copy-model) SKIP_COPY_MODEL=1; shift ;;
    --clean-storage) CLEAN_STORAGE=1; shift ;;
    --reset-cache) RESET_CACHE=1; shift ;;
    --no-residency) ENABLE_RESIDENCY=0; shift ;;
    --enable-residency) ENABLE_RESIDENCY=1; shift ;;
    --no-console) USE_CONSOLE=0; shift ;;
    --timeout) CONSOLE_TIMEOUT="$2"; shift 2 ;;
    --derived-data) DERIVED="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$DEVICE" || -z "$MODEL" ]]; then
  usage >&2
  exit 2
fi

# Resolve default CLiteRTLM.xcframework location if not specified
if [[ -z "$XCFW" ]]; then
  if [[ -d "${IOS_DIR}/Frameworks/CLiteRTLM.xcframework" ]]; then
    XCFW="${IOS_DIR}/Frameworks/CLiteRTLM.xcframework"
  else
    XCFW="artifacts/mobile_sdk_inspect/ios_xcfw/CLiteRTLM.xcframework"
  fi
fi

# Normalize relative paths against REPO_ROOT while preserving absolute paths
[[ "$XCFW" = /* ]] || XCFW="${REPO_ROOT}/${XCFW}"
[[ "$MODEL" = /* ]] || MODEL="${REPO_ROOT}/${MODEL}"
[[ "$IMAGE" = /* ]] || IMAGE="${REPO_ROOT}/${IMAGE}"

if [[ ! -d "$XCFW" ]]; then
  echo "ERROR: CLiteRTLM.xcframework directory not found at: ${XCFW}" >&2
  exit 1
fi
if [[ ! -f "$MODEL" ]]; then
  echo "ERROR: Model file not found at: ${MODEL}" >&2
  exit 1
fi
if [[ ! -f "$IMAGE" ]]; then
  echo "ERROR: Image file not found at: ${IMAGE}" >&2
  exit 1
fi

mkdir -p "${IOS_DIR}/Frameworks"
FRAMEWORK_DST="${IOS_DIR}/Frameworks/CLiteRTLM.xcframework"
if [[ "$XCFW" != "$FRAMEWORK_DST" ]]; then
  if [[ -L "$FRAMEWORK_DST" || ! -e "$FRAMEWORK_DST" ]]; then
    ln -sfn "$XCFW" "$FRAMEWORK_DST"
  fi
fi

CLEANUP_DERIVED=0
if [[ -z "$DERIVED" ]]; then
  DERIVED="$(mktemp -d "${TMPDIR:-/tmp}/unlimited_svg_ios_derived.XXXXXX")"
  CLEANUP_DERIVED=1
  trap '[[ "$CLEANUP_DERIVED" -eq 1 ]] && rm -rf "$DERIVED"' EXIT
fi

BUILD_ARGS=(
  -project "${IOS_DIR}/UnlimitedSvgBench.xcodeproj"
  -scheme UnlimitedSvgBench
  -configuration Release
  -sdk iphoneos
  -destination "id=${DEVICE}"
  -derivedDataPath "${DERIVED}"
  "PRODUCT_BUNDLE_IDENTIFIER=${BUNDLE_ID}"
  -allowProvisioningUpdates
)
if [[ -n "$TEAM_ID" ]]; then
  BUILD_ARGS+=("DEVELOPMENT_TEAM=${TEAM_ID}")
fi

echo "=== 1. Building & signing UnlimitedSvgBench.app for physical device ${DEVICE} ==="
xcodebuild "${BUILD_ARGS[@]}" build

APP_PATH="${DERIVED}/Build/Products/Release-iphoneos/UnlimitedSvgBench.app"
echo "=== 2. Installing ${APP_PATH} onto physical device ==="
xcrun devicectl device install app --device "${DEVICE}" "${APP_PATH}"

MODEL_NAME="$(basename "${MODEL}")"
IMG_NAME="$(basename "${IMAGE}")"
if [[ "$SKIP_COPY_MODEL" -eq 0 ]]; then
  echo "=== 3. Copying ${MODEL_NAME} and ${IMG_NAME} to app Documents container ==="
  xcrun devicectl device copy to --device "${DEVICE}" --domain-type appDataContainer --domain-identifier "${BUNDLE_ID}" --source "${MODEL}" --destination "Documents/${MODEL_NAME}"
else
  echo "=== 3. Reusing staged ${MODEL_NAME}; copying ${IMG_NAME} to app Documents container ==="
fi
xcrun devicectl device copy to --device "${DEVICE}" --domain-type appDataContainer --domain-identifier "${BUNDLE_ID}" --source "${IMAGE}" --destination "Documents/${IMG_NAME}"

APP_ARGS=(
  --backend "${BACKEND}"
  --model "${MODEL_NAME}"
  --image "${IMG_NAME}"
  --ctx "${CTX}"
  --repeat "${REPEAT}"
  --autorun
)
if [[ -n "$IMAGE_SIZE" ]]; then
  APP_ARGS+=(--image-size "${IMAGE_SIZE}")
fi
if [[ -n "$TASK_MODE" ]]; then
  APP_ARGS+=(--task "${TASK_MODE}")
fi
if [[ -n "$PROMPT" ]]; then
  APP_ARGS+=(--prompt "${PROMPT}")
fi
if [[ "$CLEAN_STORAGE" -eq 1 ]]; then
  APP_ARGS+=(--clean-storage)
fi
if [[ "$RESET_CACHE" -eq 1 ]]; then
  APP_ARGS+=(--reset-cache)
fi
if [[ "$ENABLE_RESIDENCY" -eq 0 ]]; then
  APP_ARGS+=(--no-residency)
else
  APP_ARGS+=(--enable-residency)
fi

echo "=== 4. Launching UnlimitedSvgBench on physical device (backend=${BACKEND}, ctx=${CTX}, residency=${ENABLE_RESIDENCY}) ==="
if [[ "$USE_CONSOLE" -eq 1 ]]; then
  echo "Note: --console streams logs until app exit, Ctrl-C, or --timeout (${CONSOLE_TIMEOUT}s). Pass --no-console to launch detached."
  xcrun devicectl device process launch \
    --device "${DEVICE}" \
    --terminate-existing \
    --console \
    --timeout "${CONSOLE_TIMEOUT}" \
    "${BUNDLE_ID}" \
    -- "${APP_ARGS[@]}"
else
  xcrun devicectl device process launch \
    --device "${DEVICE}" \
    --terminate-existing \
    "${BUNDLE_ID}" \
    -- "${APP_ARGS[@]}"
  echo "Launched detached. Retrieve results with:"
  echo "  xcrun devicectl device copy from --device ${DEVICE} --domain-type appDataContainer --domain-identifier ${BUNDLE_ID} --source Documents/bench_log.txt --destination bench_log.txt"
fi
