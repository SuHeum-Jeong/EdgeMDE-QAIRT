#!/usr/bin/env bash

set -euo pipefail

# 스크립트 위치(scripts/tinydepth)를 기준으로 프로젝트 루트(EdgeMDE-QAIRT) 경로 설정
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

usage() {
    cat <<'EOF'
Usage:
  ./scripts/tinydepth/export_onnx.sh [options]

Options:
  -c, --config PATH   YAML config path. 기본값: configs/tiny_depth.yaml
  --input-shape SHAPE 입력 해상도 오버라이드. 예: 1,3,192,640
  --checkpoint-path PATH
                      모델 체크포인트 폴더 경로 오버라이드.
  --output-path PATH  ONNX 출력 경로 오버라이드.
  -h, --help          도움말 출력

Examples:
  ./scripts/tinydepth/export_onnx.sh
  ./scripts/tinydepth/export_onnx.sh --input-shape 1,3,192,640
EOF
}

resolve_path() {
    case "$1" in
        /*) printf '%s\n' "$1" ;;
        *) printf '%s/%s\n' "$PROJECT_ROOT" "$1" ;;
    esac
}

CONFIG_PATH="$PROJECT_ROOT/configs/tiny_depth.yaml"
EXTRA_ARGS=()

while [ "$#" -gt 0 ]; do
    case "$1" in
        -c|--config)
            CONFIG_PATH="$(resolve_path "$2")"
            shift 2
            ;;
        --input-shape)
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
echo "========================================================"
echo " [INFO] Running ONNX Export and CPU Validation for TinyDepth"
echo "========================================================"
PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}" python3 -m src.export_onnx --config "$CONFIG_PATH" "${EXTRA_ARGS[@]}"
