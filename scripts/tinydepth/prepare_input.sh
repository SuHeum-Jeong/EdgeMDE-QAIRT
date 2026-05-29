#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

CONFIG_PATH="$PROJECT_ROOT/configs/tiny_depth.yaml"
EXTRA_ARGS=()

while [ "$#" -gt 0 ]; do
    case "$1" in
        -c|--config)
            CONFIG_PATH="$2"
            shift 2
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

cd "$PROJECT_ROOT"
echo "========================================================"
echo " [INFO] Preparing Raw Inputs for Quantization (TinyDepth)"
echo "========================================================"
PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}" python3 -m src.prepare_input --config "$CONFIG_PATH" --input "data/raw/kitti_sample.png" "${EXTRA_ARGS[@]}"
