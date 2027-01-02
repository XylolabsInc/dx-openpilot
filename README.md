<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
    <img src="assets/xylolabs-lockup.svg" alt="Xylolabs" width="320">
  </picture>
</p>

<h1 align="center">dx-openpilot: openpilot models on the DEEPX DX-M1 NPU</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-555555" alt="Apache-2.0 license"></a>
  <img src="https://img.shields.io/badge/language-Python-007ec6" alt="Language Python">
  <a href="https://huggingface.co/collections/Xylolabs/openpilot-6b10e03f57307b60fc128f39"><img src="https://img.shields.io/badge/Hugging%20Face-collection-ffbf00" alt="Hugging Face collection"></a>
  <a href="https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/README.md"><img src="https://img.shields.io/badge/docs-read-007ec6" alt="Documentation"></a>
</p>

Scripts that prepare openpilot's driving and driver-monitoring models for the
DEEPX DX-M1, compile them to INT8 DXNN with DEEPX's DX-COM, replay recorded
frames on the card and score the outputs against the original FP16 model.
The compiled models are on Hugging Face at
[Xylolabs/openpilot-DEEPX](https://huggingface.co/Xylolabs/openpilot-DEEPX).

> **Known issue (2026-12-24): do not rely on the speed output of the driving builds.** In our card simulation v0.11.2 is off by up to 8.4 m/s (0.4 to 2.6 m/s RMS per drive, 17 drives), Springbock and Smoked Cheddar by up to 7.2 m/s (0.5 to 1.4 m/s RMS, 19 drives), Cheddar by up to 4.6 m/s (0.3 to 1.1, same drives), and the MinMax-300 files by up to 15 m/s (2 routes). Their EV6 cosine of 0.997 to 0.999 hides this.

## Install

Requires Ubuntu or Debian on Linux x86-64 with Python 3.12 or newer and a CPU
with AVX2 and FMA. Install `dx_open_rt`, set up the Python environment, and
inspect the default driving model (Springbock INT8, two-part, 93 MiB; no card
needed):

```sh
sudo apt update && sudo apt install -y curl git python3-venv
curl -fsSL https://raw.githubusercontent.com/XylolabsInc/xylo-npu-runtime/main/scripts/install.sh | bash -s -- --prebuilt
export PATH="$HOME/.local/bin:$PATH"

git clone --branch v0.2.0 --depth 1 https://github.com/XylolabsInc/dx-openpilot.git
cd dx-openpilot
./scripts/install.sh
./scripts/run.sh --inspect
```

To install pinned Python packages with `uv` before running `./scripts/install.sh`
(which then keeps them and byte-compiles the four scripts):

```sh
uv venv .venv
uv pip install --python .venv/bin/python numpy==2.5.5 onnx==1.24.0 onnxruntime==1.32.0 \
  av==19.1.0 opencv-python-headless==5.1.0.95 huggingface-hub==2.8.0
./scripts/install.sh
```

`./scripts/install.sh` also accepts `--venv DIR` (default `.venv`), `--dxroot DIR`
(optional DEEPX DX-RT SDK root + `g++` to build `dx_eval_runner` and
`dx_closed_loop`), and `--prefix DIR` (default `~/.local`).

## Replay and compile

- Download and verify the default `.dxnn` without running it:
  `sha256sum "$(./scripts/run.sh --download-only)"` (expected SHA-256:
  `2df09e6e1bb9f1463dc5641eddbea0210f11caaea2fdcc62ad69086cab5f44b7`).
- `./scripts/run.sh` caches models in `~/.cache/dx-openpilot` (`--cache-dir DIR`
  or `DX_OPENPILOT_CACHE` overrides it, and re-downloads when the SHA-256 no
  longer matches `MANIFEST.json`). Pass `--backend open` (`dx_open_rt`) or
  `--backend dxrt` (`dx_eval_runner`), `--model FILE.dxnn` for a local build,
  `--file PATH` for another Hugging Face file, and `--bench N` to time `N` runs.
- Replay on a DX-M1 (only one process can use `/dev/dxrt0` at a time; check
  with `sudo fuser /dev/dxrt0`): prepare upstream ONNX graphs with
  `prepare_models.py`, decode comma 3X `.hevc` segments with
  `build_comma_datasets.py --input-dir inputs`, run
  `./scripts/run.sh --inputs inputs --frames 30 --outputs outputs`, and compare
  against FP16/FP32 with `score_accuracy.py`.
- Compile with `compile_dxnn.py` (requires DEEPX DX-COM 2.5.1 `dx_com` and
  PyTorch separately; `--method iqr` for driving, `--method ema` for
  `--model-type dmonitoring`).

## Documentation

Benchmark results, calibration and evaluation routes, and DX-M1 runtime and
driver documentation are in the
[unified runtime documentation](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/README.md).

## License

Scripts: [Apache-2.0](LICENSE), Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. openpilot models: MIT ([NOTICE](NOTICE)).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
