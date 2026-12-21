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
  <a href="#install"><img src="https://img.shields.io/badge/docs-read-007ec6" alt="Documentation"></a>
</p>

Scripts that prepare openpilot's driving and driver-monitoring models for the
DEEPX DX-M1, compile them to INT8 DXNN with DEEPX's DX-COM, replay recorded
frames on the card and score the outputs against the original FP16 model.
The compiled models are on Hugging Face at
[Xylolabs/openpilot-DEEPX](https://huggingface.co/Xylolabs/openpilot-DEEPX).

## Requirements

- The preparation, dataset and scoring scripts: Python 3. `scripts/install.sh`
  sets up the packages.
- Replay: a Linux host with a DX-M1,
  [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver) and
  `dx_open_rt` from [dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime)
  on `PATH`.
- Compiling your own `.dxnn` (`compile_dxnn.py`): DEEPX DX-COM 2.5.1 (the
  `dx_com` Python package) and PyTorch, installed separately.
- Optional C++ runners for DEEPX's DX-RT (`dx_eval_runner`, `dx_closed_loop`):
  `g++` and a DX-RT SDK.

## Install

```sh
git clone https://github.com/XylolabsInc/dx-openpilot.git
cd dx-openpilot
./scripts/install.sh
```

This creates `.venv` holding `numpy`, `onnx`, `onnxruntime`, `av`,
`opencv-python-headless` and `huggingface-hub`. It uses `uv` when installed;
otherwise it needs `python3 -m venv` (the `python3-venv` package on Debian and
Ubuntu). With
`--dxroot DIR` (or `DXROOT` set) it also builds the two C++ runners into
`~/.local/bin`.

## Fetch and inspect a model

Neither step needs a card. `--download-only` needs only `curl`, and
`--inspect` also needs `dx_open_rt`:

```sh
./scripts/run.sh --download-only
./scripts/run.sh --inspect
```

`run.sh` downloads `driving/springbock/driving_springbock_iqr300.dxnn` into
`~/.cache/dx-openpilot/` and prints its path; `--file` picks another file
from the Hugging Face repository. `--inspect` lists the graph's tensors:

```text
npu=1 cpu=0 commands=1462
input desire_hist FLOAT32 shape=1x33x8 bytes=1056
input feat_hist FLOAT32 shape=1x32x1x512 bytes=65536
input traffic_convention FLOAT32 shape=1x2 bytes=8
input action_t FLOAT32 shape=1x2 bytes=8
input imgs FLOAT32 shape=1x24x128x256 bytes=3145728
output outputs FLOAT32 shape=1x2580 bytes=10320
```

## Replay recorded frames

Replay needs input frames made from the upstream ONNX model and a recorded
drive. Activate the environment and download Springbock's ONNX, which matches
the default `.dxnn`:

```sh
source .venv/bin/activate
mkdir -p raw
curl -fL -o raw/driving_supercombo.onnx \
  https://media.githubusercontent.com/media/commaai/openpilot/83fa09bf8b2979aed56d5e638e4a0d2d3c0aadb8/openpilot/selfdrive/modeld/models/driving_supercombo.onnx
python3 prepare_models.py --src-dir raw --out-dir prepared
```

`build_comma_datasets.py` reads directories that each hold one comma 3X
segment: `fcamera.hevc` and `ecamera.hevc` for driving, `dcamera.hevc` for
monitoring. The segments we used ([BENCHMARKS.md](BENCHMARKS.md#calibration-and-evaluation))
are on comma's public CI storage. Download the held-out Kia EV6 segment, turn
30 of its frames into inputs, replay them on the card and score them:

```sh
base=https://commadataci.blob.core.windows.net/openpilotci
mkdir -p ev6
for f in fcamera.hevc ecamera.hevc; do
  curl -fL -o "ev6/$f" "$base/d545129f3ca90f28/2022-11-07--20-43-08/3/$f"
done
python3 build_comma_datasets.py --route-dir ev6 \
  --dxm1-onnx prepared/driving_supercombo_dxm1.onnx --orig-fp16-onnx raw/driving_supercombo.onnx \
  --n-frames 209 --start 150 --stop 210 --step 2 --out-npz ev6.npz --input-dir inputs
./scripts/run.sh --inputs inputs --frames 30 --outputs outputs
python3 score_accuracy.py --model-type driving --orig-onnx raw/driving_supercombo.onnx \
  --eval-npz ev6.npz --dx-out-dir outputs
```

`score_accuracy.py` compares the card's outputs with FP16 and FP32 ONNX
Runtime. It prints cosine similarity, plus plan and lane errors in meters for
driving models or face-orientation error for monitoring models. Add
`--bench 100` to the `run.sh` line to time 100 runs, or `--model FILE.dxnn`
to replay your own build. Only one process can use the card at a time.

## Compile a model

With DX-COM installed, download the three calibration segments, build a
300-frame calibration set and compile:

```sh
base=https://commadataci.blob.core.windows.net/openpilotci
for pair in tesla:aebd8f1d4ea16066/000002d8--5850d3ea5c/2 \
            rivian:bc095dc92e101734/000000db--ee9fe46e57/1 \
            ram:17fc16d840fe9d21/2023-04-26--13-28-44/5; do
  mkdir -p "${pair%%:*}"
  for f in fcamera.hevc ecamera.hevc; do
    curl -fL -o "${pair%%:*}/$f" "$base/${pair#*:}/$f"
  done
done
python3 build_comma_datasets.py --route-dir tesla rivian ram \
  --dxm1-onnx prepared/driving_supercombo_dxm1.onnx --out-npz calib.npz
python3 compile_dxnn.py --model-type driving --onnx prepared/driving_supercombo_dxm1.onnx \
  --calib-npz calib.npz --method iqr --opt-level 1 --out-dir compiled
```

For driver monitoring, download `dmonitoring_model.onnx` into `raw/` (Super
Leicht 2 is at
`https://media.githubusercontent.com/media/commaai/openpilot/f14f4ca60869cbef5cc3717e0055738917f0d6e9/openpilot/selfdrive/modeld/models/dmonitoring_model.onnx`),
fetch `dcamera.hevc` instead of the two road cameras, and rerun
`prepare_models.py`. Then pass `--model-type dmonitoring` to
`build_comma_datasets.py`, `compile_dxnn.py` and `score_accuracy.py`, use
`prepared/dmonitoring_model_dxm1.onnx` as the ONNX input, and add
`--method ema` for `compile_dxnn.py`. To replay a published monitoring model,
pass `--file dmonitoring/super-leicht-2/dmonitoring_super-leicht-2_ema300.dxnn`
to `run.sh`.

## Models

| Codename | Task | Date | Commit | DXNN | Single FPS | Async FPS | EV6 cosine |
|---|---|---|---:|---|---:|---:|---:|
| Springbock | Driving | 2026-12-09 | [`83fa09bf8b`](https://github.com/commaai/openpilot/commit/83fa09bf8b2979aed56d5e638e4a0d2d3c0aadb8) | [IQR-300](https://huggingface.co/Xylolabs/openpilot-DEEPX/resolve/main/driving/springbock/driving_springbock_iqr300.dxnn) | 77.01 | 240.51 | 0.997109 |
| Springbock | Driving | 2026-12-09 | [`83fa09bf8b`](https://github.com/commaai/openpilot/commit/83fa09bf8b2979aed56d5e638e4a0d2d3c0aadb8) | [MinMax-300](https://huggingface.co/Xylolabs/openpilot-DEEPX/resolve/main/driving/springbock/springbock_minmax300.dxnn) | 83.46 | 240.55 | 0.997062 |
| Crumbly Cheddar | Driving | 2026-11-25 | [`c162fdcc02`](https://github.com/commaai/openpilot/commit/c162fdcc02927c17610716ef47fbd57fc9db0e10) | [IQR-300](https://huggingface.co/Xylolabs/openpilot-DEEPX/resolve/main/driving/crumbly-cheddar/driving_crumbly-cheddar_iqr300.dxnn) | 77.01 | 240.51 | 0.997109 |
| Smoked Cheddar | Driving | 2026-11-24 | [`e170f08049`](https://github.com/commaai/openpilot/commit/e170f08049b4d91f595a0a11378b0cf030f3afb1) | [IQR-300](https://huggingface.co/Xylolabs/openpilot-DEEPX/resolve/main/driving/smoked-cheddar/driving_smoked-cheddar_iqr300.dxnn) | 83.59 | 240.44 | 0.997175 |
| Fairy Tale | Driving | 2026-11-22 | [`af90646a4a`](https://github.com/commaai/openpilot/commit/af90646a4a02a93ab48d34a3fc017a9414ac79b9) | [IQR-300](https://huggingface.co/Xylolabs/openpilot-DEEPX/resolve/main/driving/fairy-tale/driving_fairy-tale_iqr300.dxnn) | 83.19 | 240.86 | 0.991358 |
| Light-speed 2 | Driving | 2026-11-05 | [`b92fc48286`](https://github.com/commaai/openpilot/commit/b92fc4828664f8767bce5e92f1630ed319cbe509) | [IQR-300](https://huggingface.co/Xylolabs/openpilot-DEEPX/resolve/main/driving/light-speed-2/driving_light-speed-2_iqr300.dxnn) | 102.55 | 329.00 | 0.807546 |
| Flip Flop | Driving | 2026-10-24 | [`9fba666fd4`](https://github.com/commaai/openpilot/commit/9fba666fd485983b5849dfc62550fa1fd37fe338) | [IQR-300](https://huggingface.co/Xylolabs/openpilot-DEEPX/resolve/main/driving/flip-flop/driving_flip-flop_iqr300.dxnn) | 102.55 | 329.00 | 0.807546 |
| MD v3 | Driving | 2026-10-14 | [`1e219d7785`](https://github.com/commaai/openpilot/commit/1e219d7785cfb7b7343c7f2366347fc86e7ce5f2) | [IQR-300](https://huggingface.co/Xylolabs/openpilot-DEEPX/resolve/main/driving/md-v3/driving_md-v3_iqr300.dxnn) | 102.55 | 329.00 | 0.807546 |
| Mountain Dew | Driving | 2026-10-10 | [`6f4c0faf1f`](https://github.com/commaai/openpilot/commit/6f4c0faf1f85132734e94aa39c67143f823b9324) | [IQR-300](https://huggingface.co/Xylolabs/openpilot-DEEPX/resolve/main/driving/mountain-dew/driving_mountain-dew_iqr300.dxnn) | 102.55 | 329.00 | 0.807546 |
| Cinque v3 | Driving | 2026-09-18 | [`c6d13eb723`](https://github.com/commaai/openpilot/commit/c6d13eb723e0f6eee47ea7d56e47a700fba21380) | [IQR-300](https://huggingface.co/Xylolabs/openpilot-DEEPX/resolve/main/driving/cinque-v3/driving_cinque-v3_iqr300.dxnn) | 102.55 | 329.00 | 0.807546 |
| Super Leicht 2 | Monitoring | 2026-11-16 | [`f14f4ca608`](https://github.com/commaai/openpilot/commit/f14f4ca60869cbef5cc3717e0055738917f0d6e9) | [EMA-300](https://huggingface.co/Xylolabs/openpilot-DEEPX/resolve/main/dmonitoring/super-leicht-2/dmonitoring_super-leicht-2_ema300.dxnn) | 76.76 | 130.20 | 0.991424 |
| Super Leicht | Monitoring | 2026-09-19 | [`5ae0da0e46`](https://github.com/commaai/openpilot/commit/5ae0da0e465a21cb32b07eac0a987c24b2b7945e) | [EMA-300](https://huggingface.co/Xylolabs/openpilot-DEEPX/resolve/main/dmonitoring/super-leicht/dmonitoring_super-leicht_ema300.dxnn) | 75.82 | 133.09 | 0.991083 |
| Le Mans GT3 | Monitoring | 2026-02-27 | [`04dcdf46bc`](https://github.com/commaai/openpilot/commit/04dcdf46bc7c3d84f8a20f6e81cfb5b38dab8689) | [EMA-300](https://huggingface.co/Xylolabs/openpilot-DEEPX/resolve/main/dmonitoring/le-mans-gt3/dmonitoring_le-mans-gt3_ema300.dxnn) | 78.57 | 124.62 | 0.988466 |

FPS and EV6 cosine come from DEEPX DX-RT 3.5.0 on the stock 2.7.0 driver;
[BENCHMARKS.md](BENCHMARKS.md) has the method, latency and memory. Our open
runtime, in its C++ version (tag `cpp-runtime-3.0.0` of dx-open-runtime) on
`dxm1-open` 3.0.0, ran Springbock at
[95.64 frames/s](https://github.com/XylolabsInc/npu-benchmarks/blob/main/docs/deepx-dx-m1.md#single-stream-vision-and-openpilot-replay-dxm1-open-300)
in a single stream, including DMA and excluding file I/O.

## Inputs

- Driving: 24 camera channels normalized as `(pixels - 127.5) / 63.75`, desire/feature histories, and traffic convention. 33-step models (Springbock through Fairy Tale): `[1,33,8]`, `[1,32,1,512]`, `action_t`, output 2580. 25-step models (Light-speed 2 through Cinque v3): `[1,25,8]`, `[1,24,512]`, output 2576.
- Monitoring: 4x4 space-to-depth luma `[1,16,240,360]` plus `[1,3]` calib; output 553 (Super Leicht/2) or 551 (Le Mans GT3).

## Quickstart for agents

Setup and the off-device checks, then replay on the card (see [AGENTS.md](AGENTS.md)):

```sh
./scripts/install.sh
for f in scripts/install.sh scripts/run.sh; do bash -n "$f"; done
./scripts/run.sh --download-only
./scripts/run.sh --inspect
sudo fuser /dev/dxrt0 || ./scripts/run.sh --inputs inputs --frames 30 --outputs outputs
```

`--download-only` prints the cached `.dxnn` path and `--inspect` exits 0 when
`dx_open_rt` can read it. `run.sh` exits 2 without `--inputs` (build them as in
[Replay recorded frames](#replay-recorded-frames)) and 1 when neither
`dx_open_rt` nor `dx_eval_runner` is found. The last line replays only when
`fuser` finds no process holding the card; it needs `sudo` to see other
users' processes. `--backend open` forces
`dx_open_rt`, and `--backend dxrt` the DX-RT runner.

## License

Scripts: [Apache-2.0](LICENSE), Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. openpilot models: MIT ([NOTICE](NOTICE)).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
