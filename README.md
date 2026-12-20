<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
    <img src="assets/xylolabs-lockup.svg" alt="Xylolabs" width="320">
  </picture>
</p>

<h1 align="center">dx-openpilot</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-555555" alt="Apache-2.0 license"></a>
  <img src="https://img.shields.io/badge/language-Python-007ec6" alt="Language Python">
  <a href="https://huggingface.co/collections/Xylolabs/openpilot-6b10e03f57307b60fc128f39"><img src="https://img.shields.io/badge/Hugging%20Face-collection-ffbf00" alt="Hugging Face collection"></a>
  <a href="#install-and-run"><img src="https://img.shields.io/badge/docs-read-007ec6" alt="Documentation"></a>
</p>

Compile and evaluate INT8 openpilot models on DEEPX DX-M1 using recorded frames. Set up the environment, fetch a published `.dxnn`, and run a replay in three commands:

```sh
git clone https://github.com/XylolabsInc/dx-openpilot.git && cd dx-openpilot
./scripts/install.sh
./scripts/run.sh --inputs inputs --frames 30 --outputs outputs
```

Springbock ran at [95.64 frames/s](https://github.com/XylolabsInc/npu-benchmarks/blob/main/docs/deepx-dx-m1.md#vision-and-openpilot-replay-dxm1-open-300) in a single-stream replay on DX-M1 using `dxm1-open 3.0.0`. The timing includes DMA and excludes file I/O.

[Hugging Face collection](https://huggingface.co/collections/Xylolabs/openpilot-6b10e03f57307b60fc128f39) · [BENCHMARKS.md](BENCHMARKS.md) · [Xylolabs](https://xylolabs.com)

## Install and run

`scripts/install.sh` creates `.venv` with the preparation, dataset, and scoring dependencies (`numpy`, `onnx`, `onnxruntime`, `av`, `opencv-python-headless`, `huggingface-hub`). When `DXROOT` (or `--dxroot DIR`) is set, it also builds `dx_eval_runner` and `dx_closed_loop` into `~/.local/bin`.

```sh
./scripts/install.sh                     # Python venv (uses uv when installed)
./scripts/install.sh --dxroot "$DXROOT"  # also compile C++ DX-RT runners into ~/.local/bin
```

`scripts/run.sh` downloads `driving_springbock_iqr300.dxnn` from [Xylolabs/openpilot-DEEPX](https://huggingface.co/Xylolabs/openpilot-DEEPX) by default and runs replay via `dx_open_rt` ([dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime)) or `dx_eval_runner`:

```sh
./scripts/run.sh --inspect                                       # inspect cached .dxnn via dx_open_rt
./scripts/run.sh --inputs inputs --frames 30 --outputs outputs   # replay 30 prepared frames
./scripts/run.sh --file dmonitoring/super-leicht-2/dmonitoring_super-leicht-2_ema300.dxnn \
  --inputs dm_inputs --frames 30 --outputs dm_outputs
```

## Models

| Codename | Task | Date | Commit | DXNN | Single FPS | Async FPS | EV6 cosine |
|---|---|---|---:|---|---:|---:|---:|
| Springbock | Driving | 2026-12-09 | [`83fa09bf8b`](https://github.com/commaai/openpilot/commit/83fa09bf8b2979aed56d5e638e4a0d2d3c0aadb8) | [IQR-300](https://huggingface.co/Xylolabs/openpilot-DEEPX/resolve/main/driving/springbock/driving_springbock_iqr300.dxnn) | 77.01 | 240.51 | 0.997109 |
| Springbock | Driving | 2026-12-09 | [`83fa09bf8b`](https://github.com/commaai/openpilot/commit/83fa09bf8b2979aed56d5e638e4a0d2d3c0aadb8) | [MinMax-300](https://huggingface.co/Xylolabs/openpilot-DEEPX/resolve/main/driving/springbock/springbock_minmax300.dxnn) | 83.46 | 240.55 | 0.997062 |
| Crumbly Cheddar | Driving | 2026-11-25 | [`c162fdcc02`](https://github.com/commaai/openpilot/commit/c162fdcc02927c17610716ef47fbd57fc9db0e10) | [IQR-300](https://huggingface.co/Xylolabs/openpilot-DEEPX/resolve/main/driving/crumbly-cheddar/driving_crumbly-cheddar_iqr300.dxnn) | 77.01 | 240.51 | 0.997109 |
| Smoked Cheddar | Driving | 2026-11-24 | [`e170f08049`](https://github.com/commaai/openpilot/commit/e170f08049b4d91f595a0a11378b0cf030f3afb1) | [IQR-300](https://huggingface.co/Xylolabs/openpilot-DEEPX/resolve/main/driving/smoked-cheddar/driving_smoked-cheddar_iqr300.dxnn) | 83.59 | 240.44 | 0.997175 |
| Fairy Tale | Driving | 2026-11-22 | [`af90646a4a`](https://github.com/commaai/openpilot/commit/af90646a4a02a93ab48d34a3fc017a9414ac79b9) | [IQR-300](https://huggingface.co/Xylolabs/openpilot-DEEPX/resolve/main/driving/fairy-tale/driving_fairy-tale_iqr300.dxnn) | 83.19 | 240.86 | 0.991358 |
| Light-speed 2 | Driving | 2026-11-05 | [`b92fc48286`](https://github.com/commaai/openpilot/commit/b92fc4828664f8767bce5e92f1630ed319cbe509) | [IQR-300](https://huggingface.co/Xylolabs/openpilot-DEEPX/resolve/main/driving/light-speed-2/driving_light-speed-2_iqr300.dxnn) | 102.55 | 329.00 | 0.807546 |
| Flip Flop | Driving | 2026-10-24 | [`9fba666fd4`](https://github.com/commaai/openpilot/commit/9fba666fd43c7f2366347fc86e7ce5f2) | [IQR-300](https://huggingface.co/Xylolabs/openpilot-DEEPX/resolve/main/driving/flip-flop/driving_flip-flop_iqr300.dxnn) | 102.55 | 329.00 | 0.807546 |
| MD v3 | Driving | 2026-10-14 | [`1e219d7785`](https://github.com/commaai/openpilot/commit/1e219d7785cfb7b7343c7f2366347fc86e7ce5f2) | [IQR-300](https://huggingface.co/Xylolabs/openpilot-DEEPX/resolve/main/driving/md-v3/driving_md-v3_iqr300.dxnn) | 102.55 | 329.00 | 0.807546 |
| Mountain Dew | Driving | 2026-10-10 | [`6f4c0faf1f`](https://github.com/commaai/openpilot/commit/6f4c0faf1f851327343c7f2366347fc86e7ce5f2) | [IQR-300](https://huggingface.co/Xylolabs/openpilot-DEEPX/resolve/main/driving/mountain-dew/driving_mountain-dew_iqr300.dxnn) | 102.55 | 329.00 | 0.807546 |
| Cinque v3 | Driving | 2026-09-18 | [`c6d13eb723`](https://github.com/commaai/openpilot/commit/c6d13eb723e0f6eee47ea7d56e47a700fba21380) | [IQR-300](https://huggingface.co/Xylolabs/openpilot-DEEPX/resolve/main/driving/cinque-v3/driving_cinque-v3_iqr300.dxnn) | 102.55 | 329.00 | 0.807546 |
| Super Leicht 2 | Monitoring | 2026-11-16 | [`f14f4ca608`](https://github.com/commaai/openpilot/commit/f14f4ca60869cbef5cc3717e0055738917f0d6e9) | [EMA-300](https://huggingface.co/Xylolabs/openpilot-DEEPX/resolve/main/dmonitoring/super-leicht-2/dmonitoring_super-leicht-2_ema300.dxnn) | 76.76 | 130.20 | 0.991424 |
| Super Leicht | Monitoring | 2026-09-19 | [`5ae0da0e46`](https://github.com/commaai/openpilot/commit/5ae0da0e465a21cb32b07eac0a987c24b2b7945e) | [EMA-300](https://huggingface.co/Xylolabs/openpilot-DEEPX/resolve/main/dmonitoring/super-leicht/dmonitoring_super-leicht_ema300.dxnn) | 75.82 | 133.09 | 0.991083 |
| Le Mans GT3 | Monitoring | 2026-02-27 | [`04dcdf46bc`](https://github.com/commaai/openpilot/commit/04dcdf46bc7c3d84f8a20f6e81cfb5b38dab8689) | [EMA-300](https://huggingface.co/Xylolabs/openpilot-DEEPX/resolve/main/dmonitoring/le-mans-gt3/dmonitoring_le-mans-gt3_ema300.dxnn) | 78.57 | 124.62 | 0.988466 |

## Inputs

- Driving: 24 camera channels normalized as `(pixels - 127.5) / 63.75`, desire/feature histories, and traffic convention. 33-step models (Springbock through Fairy Tale): `[1,33,8]`, `[1,32,1,512]`, `action_t`, output 2580. 25-step models (Light-speed 2 through Cinque v3): `[1,25,8]`, `[1,24,512]`, output 2576.
- Monitoring: 4x4 space-to-depth luma `[1,16,240,360]` plus `[1,3]` calib; output 553 (Super Leicht/2) or 551 (Le Mans GT3).

## Build and evaluate

```bash
source .venv/bin/activate
python3 prepare_models.py --src-dir raw --out-dir prepared
python3 build_comma_datasets.py --route-dir tesla rivian ram \
  --dxm1-onnx prepared/driving_supercombo_dxm1.onnx --out-npz calib.npz
python3 compile_dxnn.py --model-type driving --onnx prepared/driving_supercombo_dxm1.onnx \
  --calib-npz calib.npz --method iqr --opt-level 1 --out-dir compiled
python3 build_comma_datasets.py --route-dir ev6 --dxm1-onnx prepared/driving_supercombo_dxm1.onnx \
  --orig-fp16-onnx raw/driving_supercombo.onnx --n-frames 209 --start 150 --stop 210 --step 2 \
  --out-npz ev6.npz --input-dir inputs
```

For driver monitoring pass `--model-type dmonitoring --method ema`. On a DX-M1 host:

```bash
./scripts/run.sh --model compiled/driving_supercombo_dxm1.dxnn --inputs inputs --frames 30 --outputs outputs
python3 score_accuracy.py --model-type driving --orig-onnx raw/driving_supercombo.onnx --eval-npz ev6.npz --dx-out-dir outputs
```

## Quickstart for Agents

Non-interactive setup, verification, and replay loop (see [AGENTS.md](AGENTS.md)):

```sh
# 1. Install Python dependencies (and C++ runners if DXROOT is set)
./scripts/install.sh
bash -n scripts/install.sh scripts/run.sh

# 2. Download and inspect a published Springbock .dxnn off-device
./scripts/run.sh --download-only
./scripts/run.sh --inspect

# 3. Replay prepared inputs and score against FP16 ONNX Runtime
fuser /dev/dxrt0 2>/dev/null || echo "idle"
./scripts/run.sh --inputs inputs --frames 30 --outputs outputs
.venv/bin/python score_accuracy.py --model-type driving \
  --orig-onnx raw/driving_supercombo.onnx --eval-npz ev6.npz --dx-out-dir outputs
```

- Prefer `dx_open_rt` (`--backend open`) for open-stack replay; pass `--backend dxrt` when reproducing vendor DX-RT runs.
- Check `fuser /dev/dxrt0` before launching a hardware replay; only one process may hold `/dev/dxrt0` at a time.

## License

Scripts: [Apache-2.0](LICENSE), Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. openpilot models: MIT ([NOTICE](NOTICE)).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
