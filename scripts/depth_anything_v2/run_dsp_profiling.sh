#!/bin/bash
#
# Galaxy S20 (SM8250) DSP Profiling Script
# Pushes the latest DLC and input, runs profiling, and pulls results.
#

set -e

usage() {
    cat <<'EOF'
Usage:
  ./scripts/run_dsp_profiling.sh [options]

Options:
  -r, --res RES        Input resolution. Default: 70
  -v, --variant NAME   Filename variant after resolution. Default: dsp_gatherfix_quick_gelu
  --dlc PATH           Override quantized DLC path.
  --input PATH         Alias for --input-raw.
  --input-raw PATH     Override input raw path.
  --qairt-sdk PATH     Override QAIRT SDK path.
  --num-inferences N   Run N inferences. Default: 1.
  --keep-num-outputs N Keep N output sets. Default: qnn-net-run default.
  --perf-profile NAME  Set QNN perf profile, e.g. burst or high_performance.
  --profiling-level L  QNN profiling level. Default: detailed.
  --shared-buffer      Enable qnn-net-run shared I/O buffers.
  --native-input       Read input files in native graph datatype.
  --native-output      Write output files in native graph datatype.
  -h, --help           Show this help.

Example:
  ./scripts/run_dsp_profiling.sh --res 140 --variant dsp_gatherfix_quick_gelu
  ./scripts/run_dsp_profiling.sh --res 196 \
    --dlc models/dlc/depth_anything_v2_vits_196_dsp_gatherfix_quick_gelu_quantized_bias8.dlc \
    --input data/inputs_raw_fmt/depth_anything_v2_vits/depth_test_196_196.raw
EOF
}

RES="70"
VARIANT="dsp_gatherfix_quick_gelu"
INPUT_DLC=""
INPUT_RAW=""
QAIRT_SDK="/workspace/qairt/2.45.0.260326"
NUM_INFERENCES=""
KEEP_NUM_OUTPUTS=""
PERF_PROFILE=""
PROFILING_LEVEL="detailed"
SHARED_BUFFER="false"
NATIVE_INPUT="false"
NATIVE_OUTPUT="false"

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
        --qairt-sdk)
            QAIRT_SDK="$2"
            shift 2
            ;;
        --num-inferences)
            NUM_INFERENCES="$2"
            shift 2
            ;;
        --keep-num-outputs)
            KEEP_NUM_OUTPUTS="$2"
            shift 2
            ;;
        --perf-profile)
            PERF_PROFILE="$2"
            shift 2
            ;;
        --profiling-level)
            PROFILING_LEVEL="$2"
            shift 2
            ;;
        --shared-buffer)
            SHARED_BUFFER="true"
            shift
            ;;
        --native-input)
            NATIVE_INPUT="true"
            shift
            ;;
        --native-output)
            NATIVE_OUTPUT="true"
            shift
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

# 1. Path Setup
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ ! -d "${QAIRT_SDK}" ]; then
    LOCAL_QAIRT_DIR="${ROOT_DIR}/qairt"
    if [ -d "${LOCAL_QAIRT_DIR}" ]; then
        DETECTED_SDK=$(ls -d "${LOCAL_QAIRT_DIR}"/* 2>/dev/null | head -n 1)
        if [ -n "${DETECTED_SDK}" ]; then
            QAIRT_SDK="${DETECTED_SDK}"
        fi
    fi
fi
export PATH="$QAIRT_SDK/bin/x86_64-linux-clang:$PATH"

resolve_path() {
    case "$1" in
        /*) printf '%s\n' "$1" ;;
        *) printf '%s/%s\n' "$ROOT_DIR" "$1" ;;
    esac
}

# Device configuration
export TARGET=/data/local/tmp/depth_anything_v2_vits_dsp

# Model Configuration
if [ -n "${INPUT_DLC}" ]; then
    LOCAL_DLC="$(resolve_path "${INPUT_DLC}")"
else
    LOCAL_DLC="${ROOT_DIR}/models/dlc/depth_anything_v2_vits_${RES}_${VARIANT}_quantized_bias8.dlc"
fi
DLC_NAME="$(basename "${LOCAL_DLC}")"
INPUT_DIR="${ROOT_DIR}/data/inputs_raw_fmt/depth_anything_v2_vits"
if [ -n "${INPUT_RAW}" ]; then
    LOCAL_RAW="$(resolve_path "${INPUT_RAW}")"
else
    LOCAL_RAW="$(find "${INPUT_DIR}" -maxdepth 1 -type f -name "*_${RES}_${RES}.raw" | sort | head -n 1)"
fi

# Output configuration
OUTPUT_DIR_NAME="output_${RES}_${VARIANT}"
HOST_OUTPUT_BASE="${ROOT_DIR}/data/outputs/device_dsp/depth_anything_v2_vits_${RES}_${VARIANT}"

echo "========================================================"
echo " STEP 1: Pushing artifacts to device"
echo "========================================================"
if [ ! -f "${LOCAL_DLC}" ]; then
    echo "[ERROR] DLC file not found: ${LOCAL_DLC}" >&2
    exit 1
fi

if [ -z "${LOCAL_RAW}" ] || [ ! -f "${LOCAL_RAW}" ]; then
    echo "[ERROR] Raw input not found for resolution ${RES}." >&2
    echo "        Run scripts/prepare_input.sh first, or pass --input-raw PATH." >&2
    exit 1
fi
echo "DLC: ${DLC_NAME}"
echo "Input: $(basename "${LOCAL_RAW}")"
echo "QAIRT SDK: ${QAIRT_SDK}"

# Push DLC
adb push "${LOCAL_DLC}" "${TARGET}/"

# Push Raw Input
adb push "${LOCAL_RAW}" "${TARGET}/"

# Generate and push Target Input List
TARGET_LIST="${ROOT_DIR}/data/inputs_raw_fmt/depth_anything_v2_vits/input_list_target_dsp.txt"
echo "$(basename ${LOCAL_RAW})" > "${TARGET_LIST}"
adb push "${TARGET_LIST}" "${TARGET}/input_list_target_dsp.txt"

echo ""
echo "========================================================"
echo " STEP 2: Running QNN NPU Profiling on Device"
echo "========================================================"

RUN_ARGS=""
if [ -n "${NUM_INFERENCES}" ]; then
    RUN_ARGS="${RUN_ARGS} --num_inferences ${NUM_INFERENCES}"
fi
if [ -n "${KEEP_NUM_OUTPUTS}" ]; then
    RUN_ARGS="${RUN_ARGS} --keep_num_outputs ${KEEP_NUM_OUTPUTS}"
fi
if [ -n "${PERF_PROFILE}" ]; then
    RUN_ARGS="${RUN_ARGS} --perf_profile ${PERF_PROFILE}"
fi
if [ "${SHARED_BUFFER}" = "true" ]; then
    RUN_ARGS="${RUN_ARGS} --shared_buffer"
fi
if [ "${NATIVE_INPUT}" = "true" ]; then
    RUN_ARGS="${RUN_ARGS} --use_native_input_files"
fi
if [ "${NATIVE_OUTPUT}" = "true" ]; then
    RUN_ARGS="${RUN_ARGS} --use_native_output_files"
fi

adb shell "cd ${TARGET} && \
  rm -rf ${OUTPUT_DIR_NAME} && mkdir -p ${OUTPUT_DIR_NAME} && \
  export LD_LIBRARY_PATH=${TARGET} && \
  export ADSP_LIBRARY_PATH='${TARGET}/dsp;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp' && \
  ./qnn-net-run \
    --backend libQnnDsp.so \
    --profiling_level ${PROFILING_LEVEL} \
    --model libQnnModelDlc.so \
    --dlc_path ${DLC_NAME} \
    --input_list input_list_target_dsp.txt \
    --output_dir ${OUTPUT_DIR_NAME} \
    --log_level verbose \
    ${RUN_ARGS}"

echo ""
echo "========================================================"
echo " STEP 3: Pulling results and generating report"
echo "========================================================"

mkdir -p "${HOST_OUTPUT_BASE}"
adb pull "${TARGET}/${OUTPUT_DIR_NAME}" "${HOST_OUTPUT_BASE}/"

echo "[INFO] Cleaning up pushed files on device..."
adb shell "rm -rf '${TARGET}/${DLC_NAME}' '${TARGET}/$(basename "${LOCAL_RAW}")' '${TARGET}/input_list_target_dsp.txt' '${TARGET}/${OUTPUT_DIR_NAME}'"

# Convert profiling data to CSV
qnn-profile-viewer \
    --input_log "${HOST_OUTPUT_BASE}/${OUTPUT_DIR_NAME}/qnn-profiling-data"*".log" \
    --output "${HOST_OUTPUT_BASE}/${OUTPUT_DIR_NAME}/profiling_result.csv"

# --- Metrics Extraction ---
CSV_FILE="${HOST_OUTPUT_BASE}/${OUTPUT_DIR_NAME}/profiling_result.csv"

if [ -f "$CSV_FILE" ]; then
    # 1. QNN Execute Time (us -> ms)
    EXEC_TIME_US=$(grep "QNN (execute) time" "$CSV_FILE" | awk -F',' '{sum+=$3; count++} END {if (count > 0) print sum/count; else print 0}')
    EXEC_TIME_MS=$(awk "BEGIN {printf \"%.2f\", $EXEC_TIME_US / 1000}")

    # 2. IPS (Inferences Per Second)
    IPS=$(grep "EXECUTE IPS" "$CSV_FILE" | cut -d',' -f3 | head -n 1)

    # 3. MatMul_1 Average (us -> ms)
    MATMUL_1_AVG_US=$(grep "attn/MatMul_1" "$CSV_FILE" | awk -F',' '{sum+=$3; count++} END {if (count > 0) print sum/count; else print 0}')
    MATMUL_1_AVG_MS=$(awk "BEGIN {printf \"%.2f\", $MATMUL_1_AVG_US / 1000}")

    echo ""
    echo "========================================================"
    echo " 📊 PERFORMANCE SUMMARY (DSP)"
    echo "========================================================"
    echo " Total Execute Time : ${EXEC_TIME_MS} ms"
    echo " Inferences Per Sec : ${IPS} IPS"
    echo " MatMul_1 Avg Time  : ${MATMUL_1_AVG_MS} ms"
    echo "--------------------------------------------------------"
    echo " Results Folder     : ${HOST_OUTPUT_BASE}/${OUTPUT_DIR_NAME}"
    echo " CSV Report         : ${CSV_FILE}"
    echo "========================================================"
else
    echo "Error: Profiling CSV not found at $CSV_FILE"
fi
