#!/usr/bin/env bash

set -e

usage() {
    cat <<'EOF'
Usage:
  ./scripts/tinydepth/prepare_dsp_dlc.sh [options]

Options:
  --onnx PATH                Override input ONNX path.
  --float-dlc PATH           Override output float DLC path.
  --quant-dlc PATH           Override output quantized DLC path.
  --input-list PATH          Override quantization input list path.
  -h, --help                 Show this help.
EOF
}

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
QAIRT_SDK="/workspace/qairt/2.44.0.260225"

INPUT_ONNX="${ROOT_DIR}/models/onnx/tinydepth_192x640.onnx"
FLOAT_DLC="${ROOT_DIR}/models/dlc/tinydepth_192x640_float.dlc"
QUANT_DLC="${ROOT_DIR}/models/dlc/tinydepth_192x640_quantized_bias8.dlc"
INPUT_LIST="${ROOT_DIR}/data/inputs_raw_fmt/tinydepth/input_list_host.txt"

while [ "$#" -gt 0 ]; do
    case "$1" in
        --onnx) INPUT_ONNX="$2"; shift 2 ;;
        --float-dlc) FLOAT_DLC="$2"; shift 2 ;;
        --quant-dlc) QUANT_DLC="$2"; shift 2 ;;
        --input-list) INPUT_LIST="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
    esac
done

if [ -f "${QAIRT_SDK}/bin/envsetup.sh" ]; then
    echo "[INFO] Sourcing QAIRT environment from ${QAIRT_SDK}"
    source "${QAIRT_SDK}/bin/envsetup.sh"
fi

if [ ! -f "${INPUT_ONNX}" ]; then
    echo "[ERROR] ONNX file not found: ${INPUT_ONNX}" >&2
    exit 1
fi
if [ ! -f "${INPUT_LIST}" ]; then
    echo "[ERROR] Quantization input list not found: ${INPUT_LIST}" >&2
    exit 1
fi

mkdir -p "$(dirname "${FLOAT_DLC}")"

echo ""
echo "========================================================"
echo " STEP 1: DLC Conversion (Float) - TinyDepth"
echo "========================================================"
echo "Input  : ${INPUT_ONNX}"
echo "Output : ${FLOAT_DLC}"
echo "Shape  : 1,3,192,640"
echo "--------------------------------------------------------"

qairt-converter \
  --input_network "${INPUT_ONNX}" \
  --source_model_input_shape "input" 1,3,192,640 \
  --source_model_input_layout "input" NCHW \
  --desired_input_layout "input" NCHW \
  --target_backend DSP \
  --output_path "${FLOAT_DLC}"

echo ""
echo "========================================================"
echo " STEP 2: DLC Quantization (INT8 + Bias8) - TinyDepth"
echo "========================================================"
echo "Input  : ${FLOAT_DLC}"
echo "Output : ${QUANT_DLC}"
echo "--------------------------------------------------------"

qairt-quantizer \
  --input_dlc "${FLOAT_DLC}" \
  --input_list "${INPUT_LIST}" \
  --output_dlc "${QUANT_DLC}" \
  --act_bitwidth 8 \
  --weights_bitwidth 8 \
  --bias_bitwidth 8 \
  --use_per_channel_quantization \
  --apply_algorithms cle

echo ""
echo "========================================================"
echo " SUCCESS!"
echo "Final Artifact: ${QUANT_DLC}"
echo "========================================================"
