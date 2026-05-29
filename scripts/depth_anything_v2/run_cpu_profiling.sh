#!/usr/bin/env bash
#
# Runs QNN CPU profiling on the host/Docker environment.
#

set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  ./scripts/run_cpu_profiling.sh [options]

Options:
  -r, --res RES          Input resolution. Default: 70
  -v, --variant NAME     Filename variant after resolution. Default: dsp_gatherfix_quick_gelu
  --dlc PATH             Override DLC path.
  --input PATH           Alias for --input-raw.
  --input-raw PATH       Override input raw path and generate a CPU input list from it.
  --input-list PATH      Override QNN input list path.
  --output-dir PATH      Override host output directory.
  --qairt-sdk PATH       Override QAIRT SDK path.
  -h, --help             Show this help.

Examples:
  ./scripts/run_cpu_profiling.sh --res 196 --variant dsp_gatherfix_quick_gelu
  ./scripts/run_cpu_profiling.sh --res 196 \
    --dlc models/dlc/depth_anything_v2_vits_196_dsp_gatherfix_quick_gelu_quantized_bias8.dlc \
    --input data/inputs_raw_fmt/depth_anything_v2_vits/depth_test_196_196.raw
EOF
}

RES="70"
VARIANT="dsp_gatherfix_quick_gelu"
INPUT_DLC=""
INPUT_RAW=""
INPUT_LIST=""
OUTPUT_DIR=""
QAIRT_SDK="/workspace/qairt/2.44.0.260225"

while [ "$#" -gt 0 ]; do
    case "$1" in
        -r|--res)
            RES="$2"
            shift 2
            ;;
        -v|--variant)
            VARIANT="$2"
            shift 2
            ;;
        --dlc)
            INPUT_DLC="$2"
            shift 2
            ;;
        --input|--input-raw)
            INPUT_RAW="$2"
            shift 2
            ;;
        --input-list)
            INPUT_LIST="$2"
            shift 2
            ;;
        --output-dir)
            OUTPUT_DIR="$2"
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

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="${QAIRT_SDK}/bin/x86_64-linux-clang:${PATH}"

resolve_path() {
    case "$1" in
        /*) printf '%s\n' "$1" ;;
        *) printf '%s/%s\n' "$ROOT_DIR" "$1" ;;
    esac
}

if [ -n "${INPUT_DLC}" ]; then
    LOCAL_DLC="$(resolve_path "${INPUT_DLC}")"
else
    LOCAL_DLC="${ROOT_DIR}/models/dlc/depth_anything_v2_vits_${RES}_${VARIANT}_quantized_bias8.dlc"
fi

INPUT_DIR="${ROOT_DIR}/data/inputs_raw_fmt/depth_anything_v2_vits"
if [ -n "${INPUT_RAW}" ]; then
    LOCAL_RAW="$(resolve_path "${INPUT_RAW}")"
else
    LOCAL_RAW="$(find "${INPUT_DIR}" -maxdepth 1 -type f -name "*_${RES}_${RES}.raw" | sort | head -n 1)"
fi

if [ -n "${INPUT_LIST}" ]; then
    QNN_INPUT_LIST="$(resolve_path "${INPUT_LIST}")"
elif [ -n "${LOCAL_RAW}" ]; then
    QNN_INPUT_LIST="${INPUT_DIR}/input_list_host_cpu.txt"
else
    QNN_INPUT_LIST="${INPUT_DIR}/input_list_host.txt"
fi

if [ -n "${OUTPUT_DIR}" ]; then
    HOST_OUTPUT_DIR="$(resolve_path "${OUTPUT_DIR}")"
else
    HOST_OUTPUT_DIR="${ROOT_DIR}/data/outputs/host_cpu/depth_anything_v2_vits_${RES}_${VARIANT}"
fi

if [ ! -f "${LOCAL_DLC}" ]; then
    echo "[ERROR] DLC file not found: ${LOCAL_DLC}" >&2
    exit 1
fi

if [ -n "${LOCAL_RAW}" ]; then
    if [ ! -f "${LOCAL_RAW}" ]; then
        echo "[ERROR] Raw input not found: ${LOCAL_RAW}" >&2
        exit 1
    fi
    printf '%s\n' "${LOCAL_RAW}" > "${QNN_INPUT_LIST}"
elif [ ! -f "${QNN_INPUT_LIST}" ]; then
    echo "[ERROR] Input list not found: ${QNN_INPUT_LIST}" >&2
    echo "        Run scripts/prepare_input.sh first, pass --input PATH, or pass --input-list PATH." >&2
    exit 1
fi

command -v qnn-net-run >/dev/null || {
    echo "[ERROR] qnn-net-run not found. Check --qairt-sdk or QAIRT environment." >&2
    exit 1
}
command -v qnn-profile-viewer >/dev/null || {
    echo "[ERROR] qnn-profile-viewer not found. Check --qairt-sdk or QAIRT environment." >&2
    exit 1
}

echo "====================================="
echo "Running QNN CPU Profiling on Host"
echo "====================================="
echo "DLC       : ${LOCAL_DLC}"
echo "Input list: ${QNN_INPUT_LIST}"
echo "Output    : ${HOST_OUTPUT_DIR}"

rm -rf "${HOST_OUTPUT_DIR}"
mkdir -p "${HOST_OUTPUT_DIR}"

qnn-net-run \
  --backend "${QAIRT_SDK}/lib/x86_64-linux-clang/libQnnCpu.so" \
  --model "${QAIRT_SDK}/lib/x86_64-linux-clang/libQnnModelDlc.so" \
  --dlc_path "${LOCAL_DLC}" \
  --input_list "${QNN_INPUT_LIST}" \
  --output_dir "${HOST_OUTPUT_DIR}" \
  --profiling_level detailed \
  --log_level warn

echo "====================================="
echo "Execution finished. Generating profiling report..."
echo "====================================="

qnn-profile-viewer \
  --input_log "${HOST_OUTPUT_DIR}/qnn-profiling-data.log" \
  --output "${HOST_OUTPUT_DIR}/profiling_result.csv"

echo "Done. CPU profiling results saved to: ${HOST_OUTPUT_DIR}"
