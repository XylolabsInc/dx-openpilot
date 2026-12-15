<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
    <img src="assets/xylolabs-lockup.svg" alt="Xylolabs" width="360">
  </picture>
</p>

<h1 align="center">dx-openpilot</h1>

<p align="center"><b>INT8 openpilot models for DEEPX NPUs</b></p>

<p align="center">
  <img alt="Driving: 9 models" src="https://img.shields.io/badge/driving-9%20models-41B9B9">
  <img alt="Driver monitoring: 3 models" src="https://img.shields.io/badge/driver%20monitoring-3%20models-41B9B9">
  <img alt="CPU fallback: none" src="https://img.shields.io/badge/CPU%20fallback-none-41B9B9">
  <img alt="Use: offline evaluation only" src="https://img.shields.io/badge/use-offline%20evaluation%20only-D9A441">
  <br>
  <img alt="DEEPX DX-M1" src="https://img.shields.io/badge/DEEPX-DX--M1-0B4F9C">
  <img alt="DX-COM 2.5.1" src="https://img.shields.io/badge/DX--COM-2.5.1-0B4F9C">
  <img alt="DX-RT 3.5.0" src="https://img.shields.io/badge/DX--RT-3.5.0-0B4F9C">
  <img alt="Python 3" src="https://img.shields.io/badge/Python-3-3776AB?logo=python&amp;logoColor=white">
  <img alt="C++17" src="https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&amp;logoColor=white">
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-555555">
</p>

These INT8 models run openpilot driving and driver monitoring on DEEPX NPUs; the current builds target the DX-M1. Each binary runs as one NPU graph with no CPU fallback.

[Weights](https://huggingface.co/Xylolabs/openpilot-DX-M1) · [Benchmarks](BENCHMARKS.md) · [Manifest](MANIFEST.json) · [Open runtime](https://github.com/XylolabsInc/dx-open-runtime) · [Cross-NPU data](https://github.com/XylolabsInc/npu-benchmarks)

**For offline evaluation only.** Light-speed 2, Flip Flop, MD v3, Mountain Dew and Cinque v3 produced the same low agreement with FP16 on the EV6 route. Their shared binary scored 0.807546 cosine, with 9.49 m longitudinal and 0.211 m lateral MAE over 0-3 s. Do not use these builds to control a vehicle.

## Models

| Model Codename | Task | Upstream date | Commit | DXNN | Single FPS | Async FPS | EV6 cosine |
|---|---|---|---|---|---:|---:|---:|
| Springbock | Driving | 2026-12-09 | [`83fa09bf8b`](https://github.com/commaai/openpilot/commit/83fa09bf8b2979aed56d5e638e4a0d2d3c0aadb8) | [IQR-300](https://huggingface.co/Xylolabs/openpilot-DX-M1/resolve/main/driving/springbock/driving_springbock_iqr300.dxnn) | 77.01 | 240.51 | 0.997109 |
| Springbock | Driving | 2026-12-09 | [`83fa09bf8b`](https://github.com/commaai/openpilot/commit/83fa09bf8b2979aed56d5e638e4a0d2d3c0aadb8) | [MinMax-300](https://huggingface.co/Xylolabs/openpilot-DX-M1/resolve/main/driving/springbock/springbock_minmax300.dxnn) | 83.46 | 240.55 | 0.997062 |
| Crumbly Cheddar | Driving | 2026-11-25 | [`c162fdcc02`](https://github.com/commaai/openpilot/commit/c162fdcc02927c17610716ef47fbd57fc9db0e10) | [IQR-300](https://huggingface.co/Xylolabs/openpilot-DX-M1/resolve/main/driving/crumbly-cheddar/driving_crumbly-cheddar_iqr300.dxnn) | 77.01 | 240.51 | 0.997109 |
| Smoked Cheddar | Driving | 2026-11-24 | [`e170f08049`](https://github.com/commaai/openpilot/commit/e170f08049b4d91f595a0a11378b0cf030f3afb1) | [IQR-300](https://huggingface.co/Xylolabs/openpilot-DX-M1/resolve/main/driving/smoked-cheddar/driving_smoked-cheddar_iqr300.dxnn) | 83.59 | 240.44 | 0.997175 |
| Fairy Tale | Driving | 2026-11-22 | [`af90646a4a`](https://github.com/commaai/openpilot/commit/af90646a4a02a93ab48d34a3fc017a9414ac79b9) | [IQR-300](https://huggingface.co/Xylolabs/openpilot-DX-M1/resolve/main/driving/fairy-tale/driving_fairy-tale_iqr300.dxnn) | 83.19 | 240.86 | 0.991358 |
| Light-speed 2 | Driving | 2026-11-05 | [`b92fc48286`](https://github.com/commaai/openpilot/commit/b92fc4828664f8767bce5e92f1630ed319cbe509) | [IQR-300](https://huggingface.co/Xylolabs/openpilot-DX-M1/resolve/main/driving/light-speed-2/driving_light-speed-2_iqr300.dxnn) | 102.55 | 329.00 | 0.807546 |
| Flip Flop | Driving | 2026-10-24 | [`9fba666fd4`](https://github.com/commaai/openpilot/commit/9fba666fd485983b5849dfc62550fa1fd37fe338) | [IQR-300](https://huggingface.co/Xylolabs/openpilot-DX-M1/resolve/main/driving/flip-flop/driving_flip-flop_iqr300.dxnn) | 102.55 | 329.00 | 0.807546 |
| MD v3 | Driving | 2026-10-14 | [`1e219d7785`](https://github.com/commaai/openpilot/commit/1e219d7785cfb7b7343c7f2366347fc86e7ce5f2) | [IQR-300](https://huggingface.co/Xylolabs/openpilot-DX-M1/resolve/main/driving/md-v3/driving_md-v3_iqr300.dxnn) | 102.55 | 329.00 | 0.807546 |
| Mountain Dew | Driving | 2026-10-10 | [`6f4c0faf1f`](https://github.com/commaai/openpilot/commit/6f4c0faf1f85132734e94aa39c67143f823b9324) | [IQR-300](https://huggingface.co/Xylolabs/openpilot-DX-M1/resolve/main/driving/mountain-dew/driving_mountain-dew_iqr300.dxnn) | 102.55 | 329.00 | 0.807546 |
| Cinque v3 | Driving | 2026-09-18 | [`c6d13eb723`](https://github.com/commaai/openpilot/commit/c6d13eb723e0f6eee47ea7d56e47a700fba21380) | [IQR-300](https://huggingface.co/Xylolabs/openpilot-DX-M1/resolve/main/driving/cinque-v3/driving_cinque-v3_iqr300.dxnn) | 102.55 | 329.00 | 0.807546 |
| Super Leicht 2 | Driver monitoring | 2026-11-16 | [`f14f4ca608`](https://github.com/commaai/openpilot/commit/f14f4ca60869cbef5cc3717e0055738917f0d6e9) | [EMA-300](https://huggingface.co/Xylolabs/openpilot-DX-M1/resolve/main/dmonitoring/super-leicht-2/dmonitoring_super-leicht-2_ema300.dxnn) | 76.76 | 130.20 | 0.991424 |
| Super Leicht | Driver monitoring | 2026-09-19 | [`5ae0da0e46`](https://github.com/commaai/openpilot/commit/5ae0da0e465a21cb32b07eac0a987c24b2b7945e) | [EMA-300](https://huggingface.co/Xylolabs/openpilot-DX-M1/resolve/main/dmonitoring/super-leicht/dmonitoring_super-leicht_ema300.dxnn) | 75.82 | 133.09 | 0.991083 |
| Le Mans GT3 | Driver monitoring | 2026-02-27 | [`04dcdf46bc`](https://github.com/commaai/openpilot/commit/04dcdf46bc7c3d84f8a20f6e81cfb5b38dab8689) | [EMA-300](https://huggingface.co/Xylolabs/openpilot-DX-M1/resolve/main/dmonitoring/le-mans-gt3/dmonitoring_le-mans-gt3_ema300.dxnn) | 78.57 | 124.62 | 0.988466 |

Springbock and Crumbly Cheddar share one ONNX file. Light-speed 2, Flip Flop, MD v3, Mountain Dew and Cinque v3 share another. Each group uses one IQR binary and one set of measurements across its download paths.

## Inputs

Driving uses normalized road and wide-camera frames, desire and feature histories, and traffic convention. Only the 33-step DXNN graphs consume `action_t`. Normalize the 24 image channels with `(pixels - 127.5) / 63.75`.

| Driving models | Desire history | Feature history | Output width |
|---|---|---|---:|
| Springbock, Crumbly Cheddar, Smoked Cheddar, Fairy Tale | `[1,33,8]` | `[1,32,1,512]` | 2580 |
| Light-speed 2, Flip Flop, MD v3, Mountain Dew, Cinque v3 | `[1,25,8]` | `[1,24,512]` | 2576 |

Driver monitoring takes a 4×4 space-to-depth luma image in `[1,16,240,360]` and a `[1,3]` calibration vector. Super Leicht 2 and Super Leicht return 553 values. Le Mans GT3 returns 551.

## Build and evaluate

Use Python with ONNX, ONNX Runtime, NumPy, OpenCV, PyAV and DX-COM 2.5.1. Put the original ONNX file in `raw/` and verify its SHA-256 against `MANIFEST.json`. The example uses Springbock and four local comma 3X segments listed in [Benchmarks](BENCHMARKS.md).

```bash
python3 prepare_models.py --src-dir raw --out-dir prepared
model=prepared/driving_supercombo_dxm1.onnx
python3 build_comma_datasets.py --route-dir tesla rivian ram \
  --dxm1-onnx "$model" --out-npz calib.npz
python3 compile_dxnn.py --model-type driving --onnx "$model" \
  --calib-npz calib.npz --method iqr --opt-level 1 --out-dir compiled
python3 build_comma_datasets.py --route-dir ev6 --dxm1-onnx "$model" \
  --orig-fp16-onnx raw/driving_supercombo.onnx --n-frames 209 \
  --start 150 --stop 210 --step 2 --out-npz ev6.npz --input-dir inputs
```

For driver monitoring, pass `--model-type dmonitoring` to the dataset builder and compiler, select `dmonitoring_model.onnx` and `dmonitoring_model_dxm1.onnx`, and compile with `--method ema`. The cabin builder uses the requested sample count and takes every 30th evaluation frame from frame zero.

Set `DXROOT` to the DX-RT installation directory. Run the following commands on the DX-M1 system.

```bash
g++ -O2 -std=c++17 dx_eval_runner.cpp -I"$DXROOT/include" \
  -L"$DXROOT/lib" -Wl,-rpath,"$DXROOT/lib" -ldxrt -o dx_eval_runner
binary=compiled/driving_supercombo_dxm1.dxnn
"$DXROOT/bin/dxrun" -m "$binary" -s -v -l 100 -w 10
"$DXROOT/bin/dxrun" -m "$binary" -b -v -l 200 -w 10
mkdir -p outputs
./dx_eval_runner "$binary" inputs 30 outputs
python3 score_accuracy.py --model-type driving --orig-onnx raw/driving_supercombo.onnx \
  --eval-npz ev6.npz --dx-out-dir outputs
```

The optional `dx_closed_loop.cpp` runner requires a 2580-value output with an action head.

## License

Scripts: [Apache-2.0](LICENSE). The openpilot models and the files built from them keep comma.ai's MIT License ([NOTICE](NOTICE)).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
