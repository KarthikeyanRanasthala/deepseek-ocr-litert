#!/usr/bin/env bash
# Physical iOS device build, install, and validation runner using official CLiteRTLM.xcframework v0.21.0.
set -euo pipefail

DEVICE=""
TEAM_ID=""
BUNDLE_ID="dev.deepseekocr.unlimitedsvg.bench"
MODEL=""
IMAGE="tests/fixtures/play_icon.png"
XCFW="${CLITERTLM_XCFW:-artifacts/mobile_sdk_inspect/ios_xcfw/CLiteRTLM.xcframework}"
BACKEND="gpu"
CTX=4096
REPEAT=2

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
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$DEVICE" || -z "$MODEL" ]]; then
  echo "Usage: $0 --device <UDID> --model <path.litertlm> [--team <TEAM_ID>] [--backend gpu|cpu] [--ctx 4096]"
  exit 2
fi

REPO_ROOT="$(pwd)"
IOS_DIR="${REPO_ROOT}/examples/ios"
mkdir -p "${IOS_DIR}/Frameworks"
if [[ ! -d "${IOS_DIR}/Frameworks/CLiteRTLM.xcframework" ]]; then
  ln -sf "${REPO_ROOT}/${XCFW}" "${IOS_DIR}/Frameworks/CLiteRTLM.xcframework"
fi

DERIVED="/tmp/unlimited_svg_ios_derived"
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
echo "=== 3. Copying ${MODEL_NAME} and ${IMG_NAME} to app Documents container ==="
xcrun devicectl device copy to --device "${DEVICE}" --domain-type appDataContainer --domain-identifier "${BUNDLE_ID}" --source "${MODEL}" --destination "Documents/${MODEL_NAME}"
xcrun devicectl device copy to --device "${DEVICE}" --domain-type appDataContainer --domain-identifier "${BUNDLE_ID}" --source "${IMAGE}" --destination "Documents/${IMG_NAME}"

echo "=== 4. Launching UnlimitedSvgBench on physical device (backend=${BACKEND}, ctx=${CTX}) ==="
xcrun devicectl device process launch --device "${DEVICE}" --console "${BUNDLE_ID}" \
  --backend "${BACKEND}" --model "${MODEL_NAME}" --image "${IMG_NAME}" --ctx "${CTX}" --repeat "${REPEAT}" --autorun
