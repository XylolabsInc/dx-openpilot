# Benchmarks

Hardware: DEEPX DX-M1 M.2 PCIe Gen3 x4, 3.92 GiB LPDDR5, 3 cores @ 1000 MHz, FW `v2.7.6`, `DX-RT v3.5.0`, driver `v2.7.0`, x86-64 Linux host.
Compiler: `DX-COM v2.5.1`, `opt_level=1`, INT8 weights and activations, `aggressive_partitioning=True`.

## Datasets

Synchronized 3-camera (`fcamera.hevc`, `ecamera.hevc`, `dcamera.hevc`) comma 3X CI segments decoded with openpilot camera intrinsics (`_os_config` 1344x760, `_ar_ox_config` 1928x1208) and FP32 autoregressive rollouts:

- Calibration (300 frames, interleaved across 3 vehicles):
  - Tesla Model Y (`aebd8f1d4ea16066/000002d8--5850d3ea5c/2`, 1344x760): 100 frames
  - Rivian R1 (`bc095dc92e101734/000000db--ee9fe46e57/1`, 1928x1208): 100 frames
  - RAM 1500 (`17fc16d840fe9d21/2023-04-26--13-28-44/5`, 1928x1208): 100 frames
- Held-out evaluation (unseen vehicle and route):
  - Kia EV6 (`d545129f3ca90f28/2022-11-07--20-43-08/3`, 1928x1208): 30 driving frames (150-208, stride 2), 30 cabin frames, and 200 consecutive closed-loop frames (10.0 s @ 20 Hz).

## `driving_supercombo.onnx`

30 held-out Kia EV6 frames vs original FP16 `driving_supercombo.onnx` (SHA-256 `962396e7909556af6a9c7bfb7ad6db01a8d2c8da0760379eb71efda004cb3548`). Tight per-layer causal masks use `-40, -28, -24, -24, -22`.

| Variant | Input Range | Causal Masks | Calib Set & Method | NPU (ms) | Raw Cos | `plan` Cos | 0-3s x / y MAE (m) | Ego Vel MAE (m/s) | `lead` Cos | `lane_lines` y MAE (m) | `road_edges` y MAE (m) | `action` Cos |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1-route EMA-200 | `[0, 255]` | `-200` | Tesla (200), EMA | 7.39 | 0.99314 | 0.99659 | 0.681 / 0.083 | 0.821 | 0.99665 | 1.170 | 1.858 | 0.7573 |
| 3-route EMA-300 | `[0, 255]` | tight | 3 routes (300), EMA | 7.39 | 0.98972 | 0.98942 | 1.688 / 0.054 | 2.127 | 0.99501 | 0.925 | 1.403 | 0.7109 |
| 3-route IQR-300 | `[0, 255]` | tight | 3 routes (300), IQR | 7.39 | 0.99712 | 0.99836 | 0.304 / 0.059 | 0.394 | 0.99924 | 0.621 | 0.811 | 0.8561 |
| 3-route MinMax-300 | `[0, 255]` | tight | 3 routes (300), MinMax | 7.39 | 0.99718 | 0.99853 | 0.318 / 0.065 | 0.393 | 0.99931 | 0.691 | 0.837 | 0.8689 |
| **`driving_supercombo_iqr300.dxnn`** | `[-2, +2]` | tight | 3 routes (300), IQR | **6.99** | **0.99711** | **0.99837** | **0.322 / 0.060** | 0.408 | 0.99922 | **0.599** | **0.739** | **0.8678** |
| **`driving_supercombo_minmax300.dxnn`** | `[-2, +2]` | tight | 3 routes (300), MinMax | **7.00** | **0.99706** | **0.99831** | **0.314 / 0.062** | **0.396** | **0.99921** | 0.655 | 0.768 | 0.8532 |

### 200-Frame Closed-Loop (`driving_supercombo_minmax300.dxnn`)

Kia EV6 frames 0-199 (10.0 s @ 20 Hz), self-fed INT8 `hidden_state` and `action` without FP32 resets:

| Metric (Frames 140-199) | Value |
|---|---|
| E2E latency (`dx_closed_loop`, 200 frames) | min 11.31 ms, med 11.97 ms, mean 12.17 ms, p95 13.78 ms (82.15 Hz) |
| Finite outputs | 200 / 200 |
| Raw `[60, 2580]` cosine vs closed-loop FP32 | 0.99401 |
| Frame 199 raw cosine | 0.99406 |
| `plan` / `lead` / `lane_lines` cosine | 0.99711 / 0.99806 / 0.97257 |
| 0-3s plan MAE | 0.673 m x / 0.065 m y |
| Ego velocity (`t = 0`) | 12.71 vs 12.75 m/s FP32 (0.736 m/s MAE) |
| `lane_lines` / `road_edges` y MAE | 0.569 m / 0.720 m |

`driving_supercombo_iqr300.dxnn` 200-frame closed-loop timing: min 11.35 ms, med 11.79 ms, mean 12.02 ms, p95 13.75 ms (83.17 Hz).

## `dmonitoring_model.onnx`

### Graph Rewrite Latency

| Build | Partition | NPU DRAM | NPU Compute | Single E2E | Single FPS | Async FPS |
|---|---|---:|---:|---:|---:|---:|
| Raw FP32 (`input_img [1, 1382400]`) | 1 NPU + 2 CPU | 290.7 MB | 39.35 ms | 53.98 ms | 18.45 | 73.72 |
| **`img_s2d [1, 16, 240, 360]` + tail Gemm pad** | **1 NPU, 0 CPU** | **162.1 MB** | **1.31 ms** | **12.01 ms** | **83.17** | **134.05** |

### Held-Out Kia EV6 Accuracy (30 Frames vs FP16 ONNX Runtime)

| Variant | Raw Cos | `face_descs` Cos | Orient MAE | Pos MAE | `face_prob` MAE | `left_eye` / `right_eye` MAE | `left_blink` / `right_blink` MAE | `sleep_prob` MAE | `features` Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1-route Tesla EMA-120 | 0.98100 | 0.99968 | 1.88 deg | 0.0031 | 0.0124 | 0.0390 / 0.0477 | 0.1546 / 0.1488 | 0.0014 | 0.9383 |
| 3-route IQR-300 | 0.98227 | 0.99983 | 1.99 deg | 0.0025 | 0.0035 | 0.0199 / 0.0263 | 0.0615 / 0.0554 | 0.0006 | 0.9136 |
| 3-route MinMax-300 | 0.98227 | 0.99983 | 1.99 deg | 0.0025 | 0.0035 | 0.0199 / 0.0263 | 0.0615 / 0.0554 | 0.0006 | 0.9136 |
| **`dmonitoring_model_ema300.dxnn`** | **0.99142** | **0.99987** | **1.28 deg** | 0.0029 | **0.0033** | **0.0091 / 0.0154** | 0.0659 / 0.0862 | **0.0003** | **0.9553** |
