#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# Set up the Python environment and optional C++ DX-RT replay runners for dx-openpilot.
set -euo pipefail

HERE=$(cd -- "$(dirname -- "$0")/.." && pwd)
VENV="${VENV:-$HERE/.venv}"
PREFIX="${PREFIX:-$HOME/.local}"
BIN_DIR="$PREFIX/bin"
DXROOT_ARG="${DXROOT:-}"
SKIP_PYTHON=0
SKIP_CPP=0

usage() {
    cat <<EOF
Usage: $(basename "$0") [--venv DIR] [--prefix DIR] [--dxroot DIR] [--skip-python] [--skip-cpp]

Options:
  --venv DIR      Python virtual environment path (default: ./.venv)
  --prefix DIR    Install prefix for compiled C++ runners (default: \$HOME/.local)
  --dxroot DIR    Optional DEEPX DX-RT SDK root (default: \$DXROOT) to build dx_eval_runner and dx_closed_loop
  --skip-python   Skip creating the Python virtual environment
  --skip-cpp      Skip building C++ DX-RT runners even when DXROOT is set
  -h, --help      Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --venv) VENV="${2:?Missing venv directory}"; shift 2 ;;
        --prefix)
            PREFIX="${2:?Missing prefix directory}"
            BIN_DIR="$PREFIX/bin"
            shift 2
            ;;
        --dxroot) DXROOT_ARG="${2:?Missing DXROOT directory}"; shift 2 ;;
        --skip-python) SKIP_PYTHON=1; shift ;;
        --skip-cpp) SKIP_CPP=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ $SKIP_PYTHON -eq 0 ]]; then
    if command -v uv >/dev/null 2>&1; then
        [[ -x "$VENV/bin/python" ]] || uv venv "$VENV"
        uv pip install --python "$VENV/bin/python" \
            numpy onnx onnxruntime av opencv-python-headless huggingface-hub
    else
        command -v python3 >/dev/null 2>&1 || { echo "Missing python3." >&2; exit 1; }
        [[ -x "$VENV/bin/python" ]] || python3 -m venv "$VENV"
        "$VENV/bin/python" -m pip install --upgrade pip
        "$VENV/bin/python" -m pip install \
            numpy onnx onnxruntime av opencv-python-headless huggingface-hub
    fi
    "$VENV/bin/python" -m py_compile \
        "$HERE/prepare_models.py" \
        "$HERE/build_comma_datasets.py" \
        "$HERE/compile_dxnn.py" \
        "$HERE/score_accuracy.py"
    echo "Python environment ready: $VENV"
fi

if [[ $SKIP_CPP -eq 0 && -n "$DXROOT_ARG" ]]; then
    command -v g++ >/dev/null 2>&1 || { echo "Missing g++ for DX-RT C++ runners." >&2; exit 1; }
    test -f "$DXROOT_ARG/include/dxrt/dxrt_cxx_api.h" || {
        echo "Missing $DXROOT_ARG/include/dxrt/dxrt_cxx_api.h (check --dxroot / DXROOT)." >&2
        exit 1
    }
    mkdir -p "$BIN_DIR"
    g++ -O2 -std=c++17 "$HERE/dx_eval_runner.cpp" \
        -I"$DXROOT_ARG/include" -L"$DXROOT_ARG/lib" -Wl,-rpath,"$DXROOT_ARG/lib" \
        -ldxrt -o "$BIN_DIR/dx_eval_runner"
    g++ -O2 -std=c++17 "$HERE/dx_closed_loop.cpp" \
        -I"$DXROOT_ARG/include" -L"$DXROOT_ARG/lib" -Wl,-rpath,"$DXROOT_ARG/lib" \
        -ldxrt -o "$BIN_DIR/dx_closed_loop"
    echo "Installed C++ runners under $BIN_DIR: dx_eval_runner, dx_closed_loop"
elif [[ $SKIP_CPP -eq 0 ]]; then
    echo "DXROOT unset: skipped C++ DX-RT runners (use dx_open_rt from dx-open-runtime, or rerun with --dxroot DIR)."
fi

if [[ $SKIP_PYTHON -eq 0 ]]; then
    echo "Activate with: source \"$VENV/bin/activate\""
fi
case ":$PATH:" in
    *":$BIN_DIR:"*) ;;
    *) [[ $SKIP_CPP -eq 0 && -n "$DXROOT_ARG" ]] && echo "Add to PATH: export PATH=\"$BIN_DIR:\$PATH\"" || true ;;
esac
