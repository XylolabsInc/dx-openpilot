#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# Fetch a published openpilot .dxnn model and run replay or inspection on DEEPX DX-M1.
set -euo pipefail

HERE=$(cd -- "$(dirname -- "$0")/.." && pwd)
REPO="Xylolabs/openpilot-DEEPX"
HF_FILE="driving/springbock/driving_springbock_iqr300.dxnn"
MODEL_PATH=""
INPUTS_DIR=""
OUTPUTS_DIR=""
FRAMES=30
BENCH=0
BACKEND="auto"
INSPECT_ONLY=0
DOWNLOAD_ONLY=0
CACHE_ROOT="${DX_OPENPILOT_CACHE:-$HOME/.cache/dx-openpilot}"

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --model PATH        Local .dxnn file (skips Hugging Face download)
  --repo REPO         Hugging Face repo ID (default: $REPO)
  --file PATH         .dxnn path inside repo (default: $HF_FILE)
  --inputs DIR        Prepared input tensor directory (required for replay)
  --outputs DIR       Output directory for replay tensors (default: ./outputs)
  --frames N          Number of frames to replay (default: $FRAMES)
  --bench N           Run N benchmark iterations with dx_open_rt (requires --inputs)
  --backend MODE      auto | open | dxrt (default: auto; prefers dx_open_rt, falls back to dx_eval_runner)
  --inspect           Inspect the .dxnn graph via dx_open_rt --inspect and exit
  --download-only     Download the .dxnn model to cache and print its path
  --cache-dir DIR     Download cache root (default: $CACHE_ROOT)
  -h, --help          Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) MODEL_PATH="${2:?Missing model path}"; shift 2 ;;
        --repo) REPO="${2:?Missing repo}"; shift 2 ;;
        --file) HF_FILE="${2:?Missing repo file path}"; shift 2 ;;
        --inputs) INPUTS_DIR="${2:?Missing inputs dir}"; shift 2 ;;
        --outputs) OUTPUTS_DIR="${2:?Missing outputs dir}"; shift 2 ;;
        --frames) FRAMES="${2:?Missing frame count}"; shift 2 ;;
        --bench) BENCH="${2:?Missing bench count}"; shift 2 ;;
        --backend) BACKEND="${2:?Missing backend}"; shift 2 ;;
        --inspect) INSPECT_ONLY=1; shift ;;
        --download-only) DOWNLOAD_ONLY=1; shift ;;
        --cache-dir) CACHE_ROOT="${2:?Missing cache dir}"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

case "$BACKEND" in
    auto|open|dxrt) ;;
    *) echo "Unknown --backend '$BACKEND' (expected auto, open, or dxrt)." >&2; exit 2 ;;
esac

if [[ -z "$MODEL_PATH" ]]; then
    MODEL_PATH="$CACHE_ROOT/${REPO//\//__}/$HF_FILE"
    if [[ ! -f "$MODEL_PATH" ]]; then
        mkdir -p "$(dirname "$MODEL_PATH")"
        URL="https://huggingface.co/$REPO/resolve/main/$HF_FILE"
        echo "Downloading $URL -> $MODEL_PATH" >&2
        if command -v curl >/dev/null 2>&1; then
            curl -fsSL "$URL" -o "$MODEL_PATH.tmp"
            mv "$MODEL_PATH.tmp" "$MODEL_PATH"
        elif command -v hf >/dev/null 2>&1; then
            hf download "$REPO" "$HF_FILE" --local-dir "$CACHE_ROOT/${REPO//\//__}"
        else
            echo "Install curl or huggingface_hub, or pass --model PATH." >&2
            exit 1
        fi
    fi
fi

test -f "$MODEL_PATH" || { echo "Model file not found: $MODEL_PATH" >&2; exit 1; }

if [[ $DOWNLOAD_ONLY -eq 1 ]]; then
    echo "$MODEL_PATH"
    exit 0
fi

if [[ $INSPECT_ONLY -eq 1 ]]; then
    command -v dx_open_rt >/dev/null 2>&1 || {
        echo "dx_open_rt not found in PATH. Install dx-open-runtime first." >&2
        exit 1
    }
    exec dx_open_rt --inspect "$MODEL_PATH"
fi

test -n "$INPUTS_DIR" && test -d "$INPUTS_DIR" || {
    echo "Pass --inputs DIR with prepared frame tensors (or use --inspect / --download-only)." >&2
    exit 2
}
OUTPUTS_DIR="${OUTPUTS_DIR:-$HERE/outputs}"
mkdir -p "$OUTPUTS_DIR"

if [[ $BACKEND == "auto" ]]; then
    if command -v dx_open_rt >/dev/null 2>&1; then
        BACKEND="open"
    elif command -v dx_eval_runner >/dev/null 2>&1 || [[ -x "$HERE/dx_eval_runner" ]]; then
        BACKEND="dxrt"
    else
        echo "Neither dx_open_rt nor dx_eval_runner found. Install dx-open-runtime or run ./scripts/install.sh --dxroot DIR." >&2
        exit 1
    fi
fi

if [[ $BACKEND == "open" ]]; then
    command -v dx_open_rt >/dev/null 2>&1 || { echo "dx_open_rt not found in PATH." >&2; exit 1; }
    CMD=(dx_open_rt --model "$MODEL_PATH" --inputs "$INPUTS_DIR" --outputs "$OUTPUTS_DIR" --frames "$FRAMES")
    if [[ $BENCH -gt 0 ]]; then CMD+=(--bench "$BENCH"); fi
    exec "${CMD[@]}"
else
    RUNNER=$(command -v dx_eval_runner 2>/dev/null || echo "$HERE/dx_eval_runner")
    test -x "$RUNNER" || { echo "dx_eval_runner not found. Build with ./scripts/install.sh --dxroot DIR." >&2; exit 1; }
    exec "$RUNNER" "$MODEL_PATH" "$INPUTS_DIR" "$FRAMES" "$OUTPUTS_DIR"
fi
