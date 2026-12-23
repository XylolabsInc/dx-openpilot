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
  <a href="#quickstart-for-humans"><img src="https://img.shields.io/badge/docs-read-007ec6" alt="Documentation"></a>
</p>

Scripts that prepare openpilot's driving and driver-monitoring models for the
DEEPX DX-M1, compile them to INT8 DXNN with DEEPX's DX-COM, replay recorded
frames on the card and score the outputs against the original FP16 model.
The compiled models are on Hugging Face at
[Xylolabs/openpilot-DEEPX](https://huggingface.co/Xylolabs/openpilot-DEEPX).

## Quickstart for humans

These steps are for Ubuntu or Debian on x86-64 with Python 3.12 or newer and a CPU with AVX2 and FMA. They install the DX-M1 runtime and the Python packages, then download our compiled driving model (92 MiB) and list its inputs and outputs. No card is needed yet:

```sh
sudo apt install -y curl git python3-venv
curl -fsSL https://raw.githubusercontent.com/XylolabsInc/dx-open-runtime/main/scripts/install.sh | bash -s -- --prebuilt
export PATH="$HOME/.local/bin:$PATH"

git clone --branch v0.2.0 --depth 1 https://github.com/XylolabsInc/dx-openpilot.git
cd dx-openpilot
./scripts/install.sh
./scripts/run.sh --inspect
```

```text
npu=1 cpu=0 commands=1462
input desire_hist FLOAT32 shape=1x33x8 bytes=1056
input feat_hist FLOAT32 shape=1x32x1x512 bytes=65536
input traffic_convention FLOAT32 shape=1x2 bytes=8
input action_t FLOAT32 shape=1x2 bytes=8
input imgs FLOAT32 shape=1x24x128x256 bytes=3145728
output outputs FLOAT32 shape=1x2580 bytes=10320
```

With a DX-M1 and [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver), go on to [Replay recorded frames](#replay-recorded-frames): it feeds a recorded drive to the card and scores the result. [Compile a model](#compile-a-model) builds your own `.dxnn`. [BENCHMARKS.md](BENCHMARKS.md) has the measurement method.

## Quickstart for agents

Start Claude Code, Codex or another coding agent in an empty folder and paste this:

```text
Set up https://github.com/XylolabsInc/dx-openpilot for me.
Read README.md, AGENTS.md and docs/agent-quickstart.md there first, then follow
docs/agent-quickstart.md. Show me the real output of the smoke test. It should end with:
output outputs FLOAT32 shape=1x2580 bytes=10320
Ask me before you use sudo, install a driver or open a card.
```

[docs/agent-quickstart.md](docs/agent-quickstart.md) has the host checks, install steps with fixed versions and fixes for common errors.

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
are on comma's public CI storage. Download the held-out Kia EV6 segment and
turn 30 of its frames into inputs:

```sh
base=https://commadataci.blob.core.windows.net/openpilotci
mkdir -p ev6
for f in fcamera.hevc ecamera.hevc; do
  curl -fL -o "ev6/$f" "$base/d545129f3ca90f28/2022-11-07--20-43-08/3/$f"
done
python3 build_comma_datasets.py --route-dir ev6 \
  --dxm1-onnx prepared/driving_supercombo_dxm1.onnx --orig-fp16-onnx raw/driving_supercombo.onnx \
  --n-frames 209 --start 150 --stop 210 --step 2 --out-npz ev6.npz --input-dir inputs
```

Replay them on the card and score them:

```sh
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

> **Known issue (2026-12-23): do not use the v0.11.2 files, and do not rely on the speed output of the other driving builds.** In our simulation of the card on two routes it is off by up to 31 m/s for v0.11.2, 22 m/s for Cheddar, 16 m/s for Smoked Cheddar and 15 m/s for Springbock. On the card v0.11.2 reaches a cosine of 0.81 against the original model on 30 EV6 frames; the other three reach 0.991 to 0.997, which hides the speed error.

Rows are named by the `driving_supercombo.onnx` or `dmonitoring_model.onnx` they compile. Springbock and Scarab ship the Crumbly Cheddar driving graph, and Fairy Tale ships Cheddar's. Cinque v3, Mountain Dew, MD v3, Flip Flop, Light-speed 2, Fairy Tale and Springbock changed only openpilot's Big Driving model (`big_driving_tinygrad.pkl`), which DX-M1 does not run; the Light-speed 2 binary is the v0.11.2 graph that those five codenames shipped.

| Model graph (codename) | Task | ONNX date | ONNX commit | DXNN | Single FPS | Async FPS | EV6 cosine |
|---|---|---|---:|---|---:|---:|---:|
| Crumbly Cheddar (Springbock), **speed output unreliable** | Driving | 2026-11-25 | [`c162fdcc02`](https://github.com/commaai/openpilot/commit/c162fdcc02927c17610716ef47fbd57fc9db0e10) | [IQR-300](https://huggingface.co/Xylolabs/openpilot-DEEPX/resolve/main/driving/springbock/driving_springbock_iqr300.dxnn) | 77.01 | 240.51 | 0.997109 |
| Crumbly Cheddar (Springbock), **speed output unreliable** | Driving | 2026-11-25 | [`c162fdcc02`](https://github.com/commaai/openpilot/commit/c162fdcc02927c17610716ef47fbd57fc9db0e10) | [MinMax-300](https://huggingface.co/Xylolabs/openpilot-DEEPX/resolve/main/driving/springbock/springbock_minmax300.dxnn) | 83.46 | 240.55 | 0.997062 |
| Smoked Cheddar, **speed output unreliable** | Driving | 2026-11-24 | [`e170f08049`](https://github.com/commaai/openpilot/commit/e170f08049b4d91f595a0a11378b0cf030f3afb1) | [IQR-300](https://huggingface.co/Xylolabs/openpilot-DEEPX/resolve/main/driving/smoked-cheddar/driving_smoked-cheddar_iqr300.dxnn) | 83.59 | 240.44 | 0.997175 |
| Cheddar (Fairy Tale), **speed output unreliable** | Driving | 2026-11-17 | [`b3ab22efe1`](https://github.com/commaai/openpilot/commit/b3ab22efe1) | [IQR-300](https://huggingface.co/Xylolabs/openpilot-DEEPX/resolve/main/driving/fairy-tale/driving_fairy-tale_iqr300.dxnn) | 83.19 | 240.86 | 0.991358 |
| v0.11.2 `65a08adc` (Light-speed 2 and four earlier codenames), **known issue, do not use** | Driving | 2026-09-14 | [`64f9b47b6e`](https://github.com/commaai/openpilot/commit/64f9b47b6e) | [IQR-300](https://huggingface.co/Xylolabs/openpilot-DEEPX/resolve/main/driving/light-speed-2/driving_light-speed-2_iqr300.dxnn) | 102.55 | 329.00 | 0.807546 |
| Super Leicht 2 | Monitoring | 2026-11-15 | [`f14f4ca608`](https://github.com/commaai/openpilot/commit/f14f4ca60869cbef5cc3717e0055738917f0d6e9) | [EMA-300](https://huggingface.co/Xylolabs/openpilot-DEEPX/resolve/main/dmonitoring/super-leicht-2/dmonitoring_super-leicht-2_ema300.dxnn) | 76.76 | 130.20 | 0.991424 |
| Super Leicht | Monitoring | 2026-09-18 | [`5ae0da0e46`](https://github.com/commaai/openpilot/commit/5ae0da0e465a21cb32b07eac0a987c24b2b7945e) | [EMA-300](https://huggingface.co/Xylolabs/openpilot-DEEPX/resolve/main/dmonitoring/super-leicht/dmonitoring_super-leicht_ema300.dxnn) | 75.82 | 133.09 | 0.991083 |
| Le Mans GT3 | Monitoring | 2026-02-26 | [`04dcdf46bc`](https://github.com/commaai/openpilot/commit/04dcdf46bc7c3d84f8a20f6e81cfb5b38dab8689) | [EMA-300](https://huggingface.co/Xylolabs/openpilot-DEEPX/resolve/main/dmonitoring/le-mans-gt3/dmonitoring_le-mans-gt3_ema300.dxnn) | 78.57 | 124.62 | 0.988466 |

FPS and EV6 cosine come from DEEPX DX-RT 3.5.0 on the stock 2.7.0 driver (2026-12-13);
[BENCHMARKS.md](BENCHMARKS.md) has the method, latency, memory and the
v0.11.2 graph's accuracy.

## DX-RT vs dx-open-runtime

The same two files on one card and host (firmware 2.7.6), frame 0 repeated 100
times after 10 warmups, outputs bit-exact over 30 replay frames, 2026-12-14:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/stock-vs-ours-openpilot-dark.png">
  <img src="assets/stock-vs-ours-openpilot-light.png" alt="openpilot single-stream and 3-core FPS on DEEPX DX-M1, DX-RT vs dx-open-runtime on the same DXNN" width="100%">
</picture>

| DXNN | DX-RT 3.5.0 Python, driver 2.7.0 | dx-open-runtime v2 C++, driver 2.7.0 | dx-open-runtime v3 C++, `dxm1-open` 3.0.0 | v3 / DX-RT |
|---|---:|---:|---:|---:|
| Crumbly Cheddar (Springbock) IQR-300 | 12.582 ms / 79.48 FPS | 12.000 ms / 83.33 FPS | 10.456 ms / 95.64 FPS | 1.20x |
| Super Leicht 2 EMA-300 | 12.571 ms / 79.55 FPS | 10.311 ms / 96.98 FPS | 10.157 ms / 98.46 FPS | 1.24x |

NPU time is the same on every stack (6.985 ms and 1.314 ms). The gain is host
time: input packing, DMA submission and the driver's execution path.

With all three cores busy the NPU sets the rate and the two runtimes are level.
Both ran on `dxm1-open` 3.2.2 with inputs already in NPU layout, three
alternating rounds on 2026-12-22:

| DXNN | DX-RT 3.5.1 `dxrun -t 5 -b` | dx-open-runtime, 6 in flight | Ratio |
|---|---:|---:|---:|
| Crumbly Cheddar (Springbock) IQR-300 | 243.00-243.19 FPS | 242.18-242.38 FPS | 1.00x |
| v0.11.2 IQR-300 (known issue) | 335.35-336.47 FPS | 336.76-336.92 FPS | 1.00x |

More rows: [npu-benchmarks](https://github.com/XylolabsInc/npu-benchmarks/blob/main/docs/stock-vs-ours.md#deepx-dx-m1).

## Inputs

- Driving: 24 camera channels normalized as `(pixels - 127.5) / 63.75`, desire/feature histories, and traffic convention. 33-step graphs (Cheddar, Smoked Cheddar, Crumbly Cheddar, Scarab): `[1,33,8]`, `[1,32,1,512]`, `action_t`, output 2580. 25-step graph (v0.11.2 `65a08adc`): `[1,25,8]`, `[1,24,512]`, output 2576.
- Monitoring: 4x4 space-to-depth luma `[1,16,240,360]` plus `[1,3]` calib; output 553 (Super Leicht/2) or 551 (Le Mans GT3).

## License

Scripts: [Apache-2.0](LICENSE), Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. openpilot models: MIT ([NOTICE](NOTICE)).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
