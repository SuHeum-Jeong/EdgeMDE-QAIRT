#!/bin/bash
#
# Galaxy S20 (SM8250) DSP Profiling Script for TinyDepth
# Pushes the latest DLC and input, runs profiling, and pulls results.
#

set -e

usage() {
    cat <<'EOF'
Usage:
  ./scripts/tinydepth/run_dsp_profiling.sh [options]

Options:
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
EOF
}

INPUT_DLC=""
INPUT_RAW=""
QAIRT_SDK="/workspace/qairt/2.44.0.260225"
NUM_INFERENCES=""
KEEP_NUM_OUTPUTS=""
PERF_PROFILE=""
PROFILING_LEVEL="detailed"
SHARED_BUFFER="false"
NATIVE_INPUT="false"
NATIVE_OUTPUT="false"

while [ "$#" -gt 0 ]; do
    case "$1" in
        --dlc) INPUT_DLC="$2"; shift 2 ;;
        --input|--input-raw) INPUT_RAW="$2"; shift 2 ;;
        --qairt-sdk) QAIRT_SDK="$2"; shift 2 ;;
        --num-inferences) NUM_INFERENCES="$2"; shift 2 ;;
        --keep-num-outputs) KEEP_NUM_OUTPUTS="$2"; shift 2 ;;
        --perf-profile) PERF_PROFILE="$2"; shift 2 ;;
        --profiling-level) PROFILING_LEVEL="$2"; shift 2 ;;
        --shared-buffer) SHARED_BUFFER="true"; shift ;;
        --native-input) NATIVE_INPUT="true"; shift ;;
        --native-output) NATIVE_OUTPUT="true"; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
    esac
done

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PATH="$QAIRT_SDK/bin/x86_64-linux-clang:$PATH"

resolve_path() {
    case "$1" in
        /*) printf '%s\n' "$1" ;;
        *) printf '%s/%s\n' "$ROOT_DIR" "$1" ;;
    esac
}

# Device configuration
export TARGET=/data/local/tmp/tinydepth_dsp

if [ -n "${INPUT_DLC}" ]; then
    LOCAL_DLC="$(resolve_path "${INPUT_DLC}")"
else
    LOCAL_DLC="${ROOT_DIR}/models/dlc/tinydepth_192x640_quantized_bias8.dlc"
fi
DLC_NAME="$(basename "${LOCAL_DLC}")"
INPUT_DIR="${ROOT_DIR}/data/inputs_raw_fmt/tinydepth"
if [ -n "${INPUT_RAW}" ]; then
    LOCAL_RAW="$(resolve_path "${INPUT_RAW}")"
else
    LOCAL_RAW="$(find "${INPUT_DIR}" -maxdepth 1 -type f -name "*.raw" | sort | head -n 1)"
fi

OUTPUT_DIR_NAME="output_192x640"
HOST_OUTPUT_BASE="${ROOT_DIR}/data/outputs/device_dsp/tinydepth_192x640"

echo "========================================================"
echo " STEP 1: Pushing artifacts to device (TinyDepth)"
echo "========================================================"
if [ ! -f "${LOCAL_DLC}" ]; then
    echo "[ERROR] DLC file not found: ${LOCAL_DLC}" >&2
    exit 1
fi

if [ -z "${LOCAL_RAW}" ] || [ ! -f "${LOCAL_RAW}" ]; then
    echo "[ERROR] Raw input not found." >&2
    exit 1
fi
echo "DLC: ${DLC_NAME}"
echo "Input: $(basename "${LOCAL_RAW}")"
echo "QAIRT SDK: ${QAIRT_SDK}"

adb shell "mkdir -p ${TARGET}"
adb push "${LOCAL_DLC}" "${TARGET}/${DLC_NAME}"
adb push "${LOCAL_RAW}" "${TARGET}/$(basename "${LOCAL_RAW}")"

TARGET_LIST="${ROOT_DIR}/data/inputs_raw_fmt/tinydepth/input_list_target_dsp.txt"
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

qnn-profile-viewer \
    --input_log "${HOST_OUTPUT_BASE}/${OUTPUT_DIR_NAME}/qnn-profiling-data"*".log" \
    --output "${HOST_OUTPUT_BASE}/${OUTPUT_DIR_NAME}/profiling_result.csv"

CSV_FILE="${HOST_OUTPUT_BASE}/${OUTPUT_DIR_NAME}/profiling_result.csv"

if [ -f "$CSV_FILE" ]; then
    EXEC_TIME_US=$(grep "QNN (execute) time" "$CSV_FILE" | awk -F',' '{sum+=$3; count++} END {if (count > 0) print sum/count; else print 0}')
    EXEC_TIME_MS=$(awk "BEGIN {printf \"%.2f\", $EXEC_TIME_US / 1000}")
    IPS=$(grep "EXECUTE IPS" "$CSV_FILE" | cut -d',' -f3 | head -n 1)

    echo ""
    echo "========================================================"
    echo " 📊 PERFORMANCE SUMMARY (DSP)"
    echo "========================================================"
    echo " Total Execute Time : ${EXEC_TIME_MS} ms"
    echo " Inferences Per Sec : ${IPS} IPS"
    echo "--------------------------------------------------------"
    echo " Results Folder     : ${HOST_OUTPUT_BASE}/${OUTPUT_DIR_NAME}"
    echo " CSV Report         : ${CSV_FILE}"
    echo "========================================================"
else
    echo "Error: Profiling CSV not found at $CSV_FILE"
fi
