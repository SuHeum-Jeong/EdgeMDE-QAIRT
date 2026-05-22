#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

usage() {
    cat <<'EOF'
Usage:
  ./scripts/export_onnx.sh [options] [CONFIG]

Options:
  -c, --config PATH   YAML config path.
  -r, --res RES       Override square input resolution.
  --input-shape SHAPE Override full input shape, e.g. 1,3,140,140.
  --checkpoint-path PATH
                      Override model checkpoint path.
  --output-path PATH  Override ONNX output path.
  -h, --help          Show this help.

Examples:
  ./scripts/export_onnx.sh
  ./scripts/export_onnx.sh --config configs/depth_model_dsp_quick_gelu.yaml --res 140 \
    --output-path models/onnx/depth_anything_v2_vits_140_dsp_gatherfix_quick_gelu.onnx
  ./scripts/export_onnx.sh configs/depth_model_dsp_quick_gelu.yaml --input-shape 1,3,70,70 \
    --output-path models/onnx/depth_anything_v2_vits_70_dsp_gatherfix_quick_gelu.onnx
EOF
}

resolve_path() {
    case "$1" in
        /*) printf '%s\n' "$1" ;;
        *) printf '%s/%s\n' "$PROJECT_ROOT" "$1" ;;
    esac
}

CONFIG_PATH="$PROJECT_ROOT/configs/depth_model_dsp_quick_gelu.yaml"
EXTRA_ARGS=()

while [ "$#" -gt 0 ]; do
    case "$1" in
        -c|--config)
            CONFIG_PATH="$(resolve_path "$2")"
            shift 2
            ;;
        -r|--res|--input-shape)
            EXTRA_ARGS+=("$1" "$2")
            shift 2
            ;;
        --checkpoint-path|--output-path)
            EXTRA_ARGS+=("$1" "$(resolve_path "$2")")
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        -*)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
        *)
            CONFIG_PATH="$(resolve_path "$1")"
            shift
            ;;
    esac
done

if [ ! -f "$CONFIG_PATH" ]; then
    echo "[ERROR] Config file not found: $CONFIG_PATH" >&2
    exit 1
fi

cd "$PROJECT_ROOT"
PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}" python3 -m src.export_onnx --config "$CONFIG_PATH" "${EXTRA_ARGS[@]}"
