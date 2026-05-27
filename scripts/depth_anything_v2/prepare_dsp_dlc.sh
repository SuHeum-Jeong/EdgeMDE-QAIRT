#!/usr/bin/env bash
#
# This script performs both DLC conversion and quantization for Depth Anything V2 (ViT-S)
# specifically optimized for the Galaxy S20 (SM8250) DSP backend.
#
# Usage:
#   ./scripts/prepare_dsp_dlc.sh
#

set -e

usage() {
    cat <<'EOF'
Usage:
  ./scripts/prepare_dsp_dlc.sh [options]

Options:
  -r, --res RES              Input resolution, e.g. 252, 224, 70. Default: 252
  -v, --variant NAME         Filename variant after resolution. Default: base
                             Example: depth_anything_v2_vits_${RES}_${VARIANT}.onnx
  --onnx PATH                Override input ONNX path.
  --float-dlc PATH           Override output float DLC path.
  --quant-dlc PATH           Override output quantized DLC path.
  --input-list PATH          Override quantization input list path.
  --qairt-sdk PATH           Override QAIRT SDK path.
  -h, --help                 Show this help.

Examples:
  ./scripts/prepare_dsp_dlc.sh --res 252
  ./scripts/prepare_dsp_dlc.sh --res 70 --variant dsp_quick_gelu
EOF
}

# 1. Path Configuration
# Use the workspace root for local or absolute paths
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

resolve_path() {
    case "$1" in
        /*) printf '%s\n' "$1" ;;
        *) printf '%s/%s\n' "$ROOT_DIR" "$1" ;;
    esac
}

# QAIRT SDK path
# Default to the version in README, but fallback to whatever is in the qairt/ directory
QAIRT_SDK="/workspace/qairt/2.45.0.260326"
INPUT_RES="252"
VARIANT="base"
INPUT_ONNX=""
FLOAT_DLC=""
QUANT_DLC=""
INPUT_LIST=""

while [ "$#" -gt 0 ]; do
    case "$1" in
        -r|--res)
            INPUT_RES="$2"
            shift 2
            ;;
        -v|--variant)
            VARIANT="$2"
            shift 2
            ;;
        --onnx)
            INPUT_ONNX="$(resolve_path "$2")"
            shift 2
            ;;
        --float-dlc)
            FLOAT_DLC="$(resolve_path "$2")"
            shift 2
            ;;
        --quant-dlc)
            QUANT_DLC="$(resolve_path "$2")"
            shift 2
            ;;
        --input-list)
            INPUT_LIST="$(resolve_path "$2")"
            shift 2
            ;;
        --qairt-sdk)
            QAIRT_SDK="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if [ ! -d "${QAIRT_SDK}" ]; then
    # Fallback to local project directory structure
    LOCAL_QAIRT_DIR="${ROOT_DIR}/qairt"
    if [ -d "${LOCAL_QAIRT_DIR}" ]; then
        # Pick the first directory inside qairt/
        DETECTED_SDK=$(ls -d "${LOCAL_QAIRT_DIR}"/* 2>/dev/null | head -n 1)
        if [ -n "${DETECTED_SDK}" ]; then
            QAIRT_SDK="${DETECTED_SDK}"
        fi
    fi
fi

# Model and Data Paths
if [ -z "${INPUT_ONNX}" ]; then
    INPUT_ONNX="${ROOT_DIR}/models/onnx/depth_anything_v2_vits_${INPUT_RES}_${VARIANT}.onnx"
fi
if [ -z "${FLOAT_DLC}" ]; then
    FLOAT_DLC="${ROOT_DIR}/models/dlc/depth_anything_v2_vits_${INPUT_RES}_${VARIANT}_float.dlc"
fi
if [ -z "${QUANT_DLC}" ]; then
    QUANT_DLC="${ROOT_DIR}/models/dlc/depth_anything_v2_vits_${INPUT_RES}_${VARIANT}_quantized_bias8.dlc"
fi
if [ -z "${INPUT_LIST}" ]; then
    INPUT_LIST="${ROOT_DIR}/data/inputs_raw_fmt/depth_anything_v2_vits/input_list_host.txt"
fi

# 2. Environment Setup
if [ -f "${QAIRT_SDK}/bin/envsetup.sh" ]; then
    echo "[INFO] Sourcing QAIRT environment from ${QAIRT_SDK}"
    source "${QAIRT_SDK}/bin/envsetup.sh"
else
    echo "[WARNING] QAIRT SDK not found at ${QAIRT_SDK}. Attempting to use existing environment."
fi

if [ ! -f "${INPUT_ONNX}" ]; then
    echo "[ERROR] ONNX file not found: ${INPUT_ONNX}" >&2
    echo "        Export it first, or pass --onnx PATH." >&2
    exit 1
fi

if [ ! -f "${INPUT_LIST}" ]; then
    echo "[ERROR] Quantization input list not found: ${INPUT_LIST}" >&2
    echo "        Run src/prepare_input.py first, or pass --input-list PATH." >&2
    exit 1
fi

command -v qairt-converter >/dev/null || {
    echo "[ERROR] qairt-converter not found. Check --qairt-sdk or QAIRT environment." >&2
    exit 1
}
command -v qairt-quantizer >/dev/null || {
    echo "[ERROR] qairt-quantizer not found. Check --qairt-sdk or QAIRT environment." >&2
    exit 1
}

# Ensure output directory exists
mkdir -p "$(dirname "${FLOAT_DLC}")"

# Resolution setup (Matching your YAML config)

echo ""
echo "========================================================"
echo " STEP 1: DLC Conversion (Float)"
echo "========================================================"
echo "Input  : ${INPUT_ONNX}"
echo "Output : ${FLOAT_DLC}"
echo "Shape  : 1,3,${INPUT_RES},${INPUT_RES}"
echo "Variant: ${VARIANT}"
echo "Target : DSP"
echo "--------------------------------------------------------"

qairt-converter \
  --input_network "${INPUT_ONNX}" \
  --source_model_input_shape "input" 1,3,${INPUT_RES},${INPUT_RES} \
  --source_model_input_layout "input" NCHW \
  --desired_input_layout "input" NCHW \
  --target_backend DSP \
  --output_path "${FLOAT_DLC}"

echo ""
echo "========================================================"
echo " STEP 2: DLC Quantization (INT8 + Bias8)"
echo "========================================================"
echo "Input  : ${FLOAT_DLC}"
echo "Output : ${QUANT_DLC}"
echo "Config : 8-bit act/weight/bias, per-channel"
echo "--------------------------------------------------------"

qairt-quantizer \
  --input_dlc "${FLOAT_DLC}" \
  --input_list "${INPUT_LIST}" \
  --output_dlc "${QUANT_DLC}" \
  --act_bitwidth 8 \
  --weights_bitwidth 8 \
  --bias_bitwidth 8 \
  --use_per_channel_quantization

echo ""
echo "========================================================"
echo " SUCCESS!"
echo "--------------------------------------------------------"
echo "Final Artifact: ${QUANT_DLC}"
echo "========================================================"
