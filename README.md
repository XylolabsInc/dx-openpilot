<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
  <img class="mx-auto" alt="Xylolabs" src="assets/xylolabs-lockup.svg" width="256" height="40">
</picture>

<h1>dxm1-openpilot</h1>

</div>

ONNX graph preparation, calibration builders, and C++ `DX-RT` runners for `commaai/openpilot` v0.11.2 on DEEPX DX-M1 (`DX-COM v2.5.1`, `DX-RT v3.5.0`).

[Weights (Hugging Face)](https://huggingface.co/Xylolabs/openpilot-v0.11.2-DX-M1) · [Benchmarks](BENCHMARKS.md) · [Manifest](MANIFEST.json) · [dxm1-open-runtime](https://github.com/XylolabsInc/dxm1-open-runtime) · [Cross-NPU data](https://github.com/XylolabsInc/npu-benchmarks)

## Latency

DX-M1 M.2 PCIe Gen3 x4, 3.92 GiB LPDDR5, 3 cores @ 1000 MHz, FW `v2.7.6`, `DX-RT v3.5.0`, driver `v2.7.0`; 10 warmup, 100 single / 200 async loops.

| Binary | Partition | NPU DRAM | NPU Compute | E2E Latency | Single FPS | Async FPS | Temp |
|---|---|---:|---:|---:|---:|---:|---:|
| `driving_supercombo_iqr300.dxnn` (92.03 MiB) | 420/420 NPU (0 CPU) | 200.9 MB | 6.99 ms | 11.67 ms | 85.46 | 240.61 | 46-50 C |
| `driving_supercombo_minmax300.dxnn` (92.03 MiB) | 420/420 NPU (0 CPU) | 200.9 MB | 7.00 ms | 11.97 ms med (closed-loop) | 82.15 | 239.04 | 50 C |
| `dmonitoring_model_ema300.dxnn` (3.97 MiB) | 248/248 NPU (0 CPU) | 162.1 MB | 1.31 ms | 12.01 ms | 83.17 | 134.05 | 46-50 C |

Sequential runtime for both models is 23.69 ms (50 ms budget at 20 Hz) using 363 MB NPU DRAM (9.0% of 3.92 GiB).

## Accuracy

Live DX-M1 INT8 outputs on a held-out Kia EV6 comma 3X route (1928x1208) vs FP16 ONNX Runtime. Calibration used 300 frames from Tesla Model Y, Rivian R1, and RAM 1500 routes. Full ablations are in [BENCHMARKS.md](BENCHMARKS.md).

| Binary & Test | Raw Cos | Key Metrics vs FP16 ONNX |
|---|---:|---|
| `driving_supercombo_iqr300.dxnn` (30 frames) | 0.99711 | `plan` cos 0.99837; 0-3s path MAE 0.322 m x / 0.060 m y; ego vel MAE 0.408 m/s; `lead` cos 0.99922; `lane_lines` y MAE 0.599 m; `road_edges` y MAE 0.739 m |
| `driving_supercombo_minmax300.dxnn` (30 frames) | 0.99706 | `plan` cos 0.99831; 0-3s path MAE 0.314 m x / 0.062 m y; ego vel MAE 0.396 m/s; `lead` cos 0.99921; `lane_lines` y MAE 0.655 m; `road_edges` y MAE 0.768 m |
| `driving_supercombo_minmax300.dxnn` (200-frame closed-loop) | 0.99401 | Self-fed `hidden_state` & `action` (frames 140-199): `plan` cos 0.99711; 0-3s MAE 0.673 m x / 0.065 m y; ego vel 12.71 vs 12.75 m/s; frame 199 cos 0.99406 |
| `dmonitoring_model_ema300.dxnn` (30 frames) | 0.99142 | `face_descs` cos 0.99987; orient MAE 1.28 deg; pos MAE 0.0029; `face_prob` MAE 0.0033; `left_eye` MAE 0.0091; `sleep_prob` MAE 0.0003 |

## Files

| File | Role |
|---|---|
| `prepare_models.py` | FP16-to-FP32 conversion and ONNX rewrites for 100% NPU partitioning |
| `build_comma_datasets.py` | Comma 3X HEVC decoding and FP32 rollout dataset builder |
| `compile_dxnn.py` | Multi-input `dx_com.compile()` driver (`opt_level=1`) |
| `dx_eval_runner.cpp` | Single-frame `DX-RT` evaluation runner |
| `dx_closed_loop.cpp` | 20 Hz closed-loop `DX-RT` runner with host state ring buffers |
| `score_accuracy.py` | Per-head DX-M1 vs FP16/FP32 ONNX Runtime scorer |
| `MANIFEST.json` | Artifact sizes, SHA-256 checksums, and toolchain versions |

## Usage

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install dx-com==2.5.1 onnx onnxruntime numpy opencv-python av

mkdir -p models_raw models_dxm1
curl -fsSL -o models_raw/driving_supercombo.onnx \
  https://media.githubusercontent.com/media/commaai/openpilot/master/openpilot/selfdrive/modeld/models/driving_supercombo.onnx
curl -fsSL -o models_raw/dmonitoring_model.onnx \
  https://media.githubusercontent.com/media/commaai/openpilot/master/openpilot/selfdrive/modeld/models/dmonitoring_model.onnx

python3 prepare_models.py --src-dir models_raw --out-dir models_dxm1
python3 build_comma_datasets.py --route-dir ./comma_route --dxm1-onnx models_dxm1/driving_supercombo_dxm1.onnx --out-npz ./calib_driving.npz
python3 compile_dxnn.py --model-type driving --onnx models_dxm1/driving_supercombo_dxm1.onnx --calib-npz ./calib_driving.npz --method iqr --opt-level 1 --out-dir ./out_driving
python3 compile_dxnn.py --model-type dmonitoring --onnx models_dxm1/dmonitoring_model_dxm1.onnx --calib-npz ./calib_dm.npz --method ema --opt-level 1 --out-dir ./out_dm
```

Build and run on a DX-M1 host (`DX-RT v3.5.0`):

```bash
export DXROOT=/path/to/dxrt-install
g++ -O2 -std=c++17 dx_eval_runner.cpp -I"$DXROOT/include" -L"$DXROOT/lib" -Wl,-rpath,"$DXROOT/lib" -ldxrt -o dx_eval_runner
g++ -O2 -std=c++17 dx_closed_loop.cpp -I"$DXROOT/include" -L"$DXROOT/lib" -Wl,-rpath,"$DXROOT/lib" -ldxrt -o dx_closed_loop

"$DXROOT/bin/dxrun" -m driving_supercombo_iqr300.dxnn -s -v -l 100 -w 10
"$DXROOT/bin/dxrun" -m driving_supercombo_iqr300.dxnn -b -v -l 200 -w 10
./dx_eval_runner driving_supercombo_iqr300.dxnn ./eval_inputs 30 ./eval_outputs
python3 score_accuracy.py --model-type driving --orig-onnx models_raw/driving_supercombo.onnx --eval-npz ./eval_ev6.npz --dx-out-dir ./eval_outputs
```

## License

MIT ([LICENSE](LICENSE), [NOTICE](NOTICE)).
