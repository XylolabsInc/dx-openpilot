# dxm1-openpilot

Direct ONNX-to-DXNN compilation, real multi-vehicle calibration, C++ inference runners, and held-out accuracy verification for `commaai/openpilot` (`v0.11.2` / `master`) on the DEEPX DX-M1 NPU (`DX-COM v2.5.1`, `DX-RT v3.5.0`, firmware `v2.7.6`). Both `driving_supercombo.onnx` (34.30M params) and `dmonitoring_model.onnx` (3.62M params) compile to single-task 100% NPU `.dxnn` binaries (`0` CPU subgraphs) and run live on DX-M1 silicon at over 83 FPS single-stream.

Pre-compiled `.dxnn` binaries and SHA-256 manifest: [Xylolabs/openpilot-v0.11.2-DX-M1](https://huggingface.co/Xylolabs/openpilot-v0.11.2-DX-M1). Cross-accelerator reference numbers: [XylolabsInc/npu-benchmarks](https://github.com/XylolabsInc/npu-benchmarks).

## Live DX-M1 Silicon Performance

Measured on an x86-64 Linux host with a PCIe Gen3 x4 DEEPX DX-M1 M.2 module (3.92 GiB LPDDR5, 3 NPU cores at 1000 MHz, firmware `v2.7.6`, `DX-RT v3.5.0`, RT/PCIe driver `v2.7.0`), 10 warmup iterations, 100 single-stream and 200 async loops:

| Binary | Partition | NPU DRAM | NPU Compute | E2E Latency | Single FPS | Async FPS (3 cores) | Temp |
|---|---|---:|---:|---:|---:|---:|---:|
| `driving_supercombo_iqr300.dxnn` (92.03 MiB) | 420/420 NPU (0 CPU) | 200.9 MB | 6.99 ms | 11.67 ms | 85.46 | 240.61 | 46 to 50 C |
| `driving_supercombo_minmax300.dxnn` (92.03 MiB) | 420/420 NPU (0 CPU) | 200.9 MB | 7.00 ms | 11.97 ms med (closed-loop) | 82.15 | 239.04 | 50 C |
| `dmonitoring_model_ema300.dxnn` (3.97 MiB) | 248/248 NPU (0 CPU) | 162.1 MB | 1.31 ms | 12.01 ms | 83.17 | 134.05 | 46 to 50 C |

Sequential single-stream execution of both models takes 23.69 ms combined (more than 2x headroom inside openpilot's 50 ms / 20 Hz frame budget) and uses 363 MB total NPU DRAM (9.0% of the 3.92 GiB LPDDR5).

## Held-Out Accuracy vs Original FP16 ONNX Runtime

Evaluated live on DX-M1 silicon on an unseen Kia EV6 comma 3X route (1928x1208, excluded from all calibration; calibration used 300 interleaved steady-state frames from Tesla Model Y, Rivian R1, and RAM 1500 routes):

| Binary & Test | Raw Cosine | Key Physical Metrics vs Original FP16 ONNX |
|---|---:|---|
| `driving_supercombo_iqr300.dxnn` (30 unseen frames) | 0.99711 | `plan` cos 0.99837; 0 to 3 s path MAE 0.322 m x / 0.060 m y; ego vel MAE 0.408 m/s; `lead` cos 0.99922 (prob MAE 0.114); `lane_lines` y MAE 0.599 m; `road_edges` y MAE 0.739 m |
| `driving_supercombo_minmax300.dxnn` (30 unseen frames) | 0.99706 | `plan` cos 0.99831; 0 to 3 s path MAE 0.314 m x / 0.062 m y; ego vel MAE 0.396 m/s; `lead` cos 0.99921 (vel MAE 0.352 m/s); `lane_lines` y MAE 0.655 m; `road_edges` y MAE 0.768 m |
| `driving_supercombo_minmax300.dxnn` (200-frame closed-loop) | 0.99401 | 10 s at 20 Hz with 100% DX-M1 self-fed `hidden_state` and `action` (frames 140 to 199): `plan` cos 0.99711; 0 to 3 s path MAE 0.673 m x / 0.065 m y; ego vel 12.71 vs 12.75 m/s; frame 199 cos 0.99406 |
| `dmonitoring_model_ema300.dxnn` (30 unseen frames) | 0.99142 | `face_descs` cos 0.99987; head orientation MAE 1.28 deg; face pos MAE 0.0029; `face_prob` MAE 0.0033 (0.957 vs 0.960); `left_eye` MAE 0.0091; `sleep_prob` MAE 0.0003 |

Full calibration ablations and pre-optimization baselines are in [BENCHMARKS.md](BENCHMARKS.md).

## Repository Layout

| File | Purpose |
|---|---|
| `prepare_models.py` | FP16-to-FP32 conversion and surgical ONNX graph rewrites yielding 100% NPU execution (`0` CPU subgraphs) |
| `build_comma_datasets.py` | Decodes synchronized comma 3X HEVC camera streams with openpilot intrinsics and autoregressive FP32 rollouts |
| `compile_dxnn.py` | Multi-input `dx_com.compile()` driver (`opt_level=1`, `aggressive_partitioning=True`, HTML graph export) |
| `dx_eval_runner.cpp` | C++ `DX-RT v3.5.0` multi-input single-frame runner for accuracy and latency measurement |
| `dx_closed_loop.cpp` | C++ `DX-RT v3.5.0` 20 Hz closed-loop autoregressive driving runner with host ring buffers |
| `score_accuracy.py` | Head-by-head numerical parity scorer comparing live DX-M1 outputs against original FP16 and FP32 ONNX Runtime |
| `MANIFEST.json` | Exact file sizes, SHA-256 checksums, upstream ONNX hashes, and toolchain metadata |
| `BENCHMARKS.md` | Complete calibration and graph-optimization ablation tables |

## Reproduce End-to-End

### 1. Environment (x86-64 Linux host)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install dx-com==2.5.1 onnx onnxruntime numpy opencv-python av
```

### 2. Fetch Upstream ONNX Models and Apply Graph Rewrites

```bash
mkdir -p models_raw models_dxm1
curl -fsSL -o models_raw/driving_supercombo.onnx \
  https://media.githubusercontent.com/media/commaai/openpilot/master/openpilot/selfdrive/modeld/models/driving_supercombo.onnx
curl -fsSL -o models_raw/dmonitoring_model.onnx \
  https://media.githubusercontent.com/media/commaai/openpilot/master/openpilot/selfdrive/modeld/models/dmonitoring_model.onnx

python3 prepare_models.py --src-dir models_raw --out-dir models_dxm1
```

### 3. Build Real Comma 3X Calibration Data and Compile `.dxnn`

```bash
# Decode a comma 3X route directory containing fcamera.hevc, ecamera.hevc, dcamera.hevc
python3 build_comma_datasets.py \
  --route-dir ./comma_route \
  --dxm1-onnx models_dxm1/driving_supercombo_dxm1.onnx \
  --out-npz ./calib_driving.npz

python3 compile_dxnn.py \
  --model-type driving \
  --onnx models_dxm1/driving_supercombo_dxm1.onnx \
  --calib-npz ./calib_driving.npz \
  --method iqr \
  --opt-level 1 \
  --out-dir ./out_driving

python3 compile_dxnn.py \
  --model-type dmonitoring \
  --onnx models_dxm1/dmonitoring_model_dxm1.onnx \
  --calib-npz ./calib_dm.npz \
  --method ema \
  --opt-level 1 \
  --out-dir ./out_dm
```

### 4. Build and Run on DEEPX DX-M1 (`DX-RT v3.5.0`)

```bash
export DXROOT=/path/to/dxrt-install
g++ -O2 -std=c++17 dx_eval_runner.cpp -I"$DXROOT/include" -L"$DXROOT/lib" -Wl,-rpath,"$DXROOT/lib" -ldxrt -o dx_eval_runner
g++ -O2 -std=c++17 dx_closed_loop.cpp -I"$DXROOT/include" -L"$DXROOT/lib" -Wl,-rpath,"$DXROOT/lib" -ldxrt -o dx_closed_loop

# Latency benchmark
"$DXROOT/bin/dxrun" -m driving_supercombo_iqr300.dxnn -s -v -l 100 -w 10
"$DXROOT/bin/dxrun" -m driving_supercombo_iqr300.dxnn -b -v -l 200 -w 10

# Accuracy evaluation and scoring
./dx_eval_runner driving_supercombo_iqr300.dxnn ./eval_inputs 30 ./eval_outputs
python3 score_accuracy.py \
  --model-type driving \
  --orig-onnx models_raw/driving_supercombo.onnx \
  --eval-npz ./eval_ev6.npz \
  --dx-out-dir ./eval_outputs
```

## License

MIT License (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).
