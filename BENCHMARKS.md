<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# openpilot on DEEPX DX-M1

Measured on 2026-12-13 on DEEPX DX-M1 (PCIe Gen3 x4) with DX-RT 3.5.0, driver 2.7.0, and firmware 2.7.6, on an AMD Ryzen 5 9600X host. DX-COM 2.5.1 compiled each INT8 graph at `opt_level=1` into one NPU group with zero CPU fallback.

> **Known issue (2026-12-23): do not use the v0.11.2 files, and do not rely on the speed output of the other driving builds.** In our simulation of the card on two routes it is off by up to 31 m/s for v0.11.2, 22 m/s for Cheddar, 16 m/s for Smoked Cheddar and 15 m/s for Springbock. On the card v0.11.2 reaches a cosine of 0.81 against the original model on 30 EV6 frames; the other three reach 0.991 to 0.997, which hides the speed error.

Rows are named by the ONNX graph they compile; the codename in brackets is the openpilot commit the file was fetched at. The v0.11.2 graph scores `0.807546` cosine with `9.49 m` longitudinal and `0.211 m` lateral plan error over 0-3 s. The loss is specific to this graph's INT8 build: the prepared graph matches the original in FP32, the FP16 reference matches FP32, and the evaluation inputs reproduce openpilot's own rollout. Rebuilding it does not help: a same-recipe build, a MinMax build and a rewired graph score 0.816 to 0.822 on the card. Clipping one GELU output (`gelu_2`, p99.9) cuts the longitudinal error to 1.66 m but drops the lane-line cosine from 0.77 to 0.02.

| Model graph (codename) | Build | NPU nodes | DRAM (MiB) | NPU (ms) | E2E (ms) | Single FPS | Async FPS | EV6 cosine | Lateral MAE (m) | Head MAE (°) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Crumbly Cheddar (Springbock) | IQR-300 | 420 | 152.90 | 6.990 | 12.939 | 77.01 | 240.51 | 0.997109 | 0.0697 | - |
| Crumbly Cheddar (Springbock) | MinMax-300 | 420 | 152.90 | 6.995 | 11.952 | 83.46 | 240.55 | 0.997062 | 0.0714 | - |
| Smoked Cheddar, **speed output unreliable** | IQR-300 | 420 | 152.90 | 6.994 | 11.933 | 83.59 | 240.44 | 0.997175 | 0.0682 | - |
| Cheddar (Fairy Tale), **speed output unreliable** | IQR-300 | 420 | 152.90 | 6.994 | 11.990 | 83.19 | 240.86 | 0.991358 | 0.1181 | - |
| v0.11.2 `65a08adc` (Light-speed 2), **known issue, do not use** | IQR-300 | 409 | 148.19 | 5.062 | 9.731 | 102.55 | 329.00 | 0.807546 | 0.2112 | - |
| Super Leicht 2 | EMA-300 | 248 | 162.14 | 1.314 | 12.983 | 76.76 | 130.20 | 0.991424 | - | 1.28 |
| Super Leicht | EMA-300 | 248 | 162.14 | 1.314 | 13.155 | 75.82 | 133.09 | 0.991083 | - | 2.33 |
| Le Mans GT3 | EMA-300 | 222 | 161.88 | 1.283 | 12.700 | 78.57 | 124.62 | 0.988466 | - | 1.30 |

Springbock and Scarab ship the Crumbly Cheddar graph, and Light-speed 2, Flip Flop, MD v3, Mountain Dew and Cinque v3 all ship v0.11.2 `65a08adc`; those codenames changed only openpilot's Big Driving model. Each graph carries one IQR binary and one measurement set across its download paths. Dates are ONNX commit dates: Crumbly Cheddar 2026-11-25, Smoked Cheddar 2026-11-24, Cheddar 2026-11-17, v0.11.2 2026-09-14, Super Leicht 2 2026-11-15, Super Leicht 2026-09-18, Le Mans GT3 2026-02-26.

Timings run 100 sequential and 200 async requests after 10 warmups per mode: NPU and E2E latencies are sequential arithmetic means, Single FPS is 100 divided by the wall time of the 100-request loop (0.2-0.4% below 1000 / E2E), Async FPS is three-core throughput, and DRAM is DX-RT's `NPU memory usage` converted to MiB.

Accuracy compares 30 held-out Kia EV6 frames against each original FP16 graph in ONNX Runtime: flattened output cosine, Lateral MAE over the 18 trajectory samples at or before 3 s, and Head MAE over the three left-hand-drive head angles.

## Calibration and evaluation

- Calibration (300 frames interleaved across 3 vehicles):
  - Tesla Model Y (`aebd8f1d4ea16066/000002d8--5850d3ea5c/2`, 1344x760): 100 frames
  - Rivian R1 (`bc095dc92e101734/000000db--ee9fe46e57/1`, 1928x1208): 100 frames
  - RAM 1500 (`17fc16d840fe9d21/2023-04-26--13-28-44/5`, 1928x1208): 100 frames
- Held-out evaluation (unseen vehicle and route):
  - Kia EV6 (`d545129f3ca90f28/2022-11-07--20-43-08/3`, 1928x1208): 30 driving frames (150-208, stride 2), 30 cabin frames, and 200 consecutive closed-loop frames (10.0 s @ 20 Hz).

Driving builds use IQR with host image normalization (Springbock also ships a MinMax build); 33-step graphs share calibration inputs, while the 25-step graph runs its own FP32 rollout and omits unused `action_t`. Driver monitoring builds use EMA over shared cabin inputs.

Each distinct driving graph runs its own FP32 evaluation rollout so FP16 and DX-M1 compare on identical history inputs: the 33-step replay feeds the first two action-head outputs into the next `action_t`, while the 25-step graph implements L2 normalization via LayerNorm over `[x, -x]` scaled by `1/sqrt(512)` (keeping the first half). Across all models, minimum cosine between the FP32-promoted original graph and the prepared graph exceeded `0.9999` over the 30 frames.

## Earlier Springbock closed-loop replay (`springbock_minmax300.dxnn`)

Kia EV6 frames 0-199 (10.0 s @ 20 Hz), self-fed INT8 `hidden_state` and `action` without FP32 resets:

| Metric (frames 140-199) | Value |
|---|---|
| E2E latency (`dx_closed_loop`, 200 frames) | min 11.31 ms, med 11.97 ms, mean 12.17 ms, p95 13.78 ms (82.15 Hz) |
| Finite outputs | 200 / 200 |
| Raw `[60, 2580]` cosine vs closed-loop FP32 | 0.99401 |
| Frame 199 raw cosine | 0.99406 |
| `plan` / `lead` / `lane_lines` cosine | 0.99711 / 0.99806 / 0.97257 |
| 0-3 s plan MAE | 0.673 m x / 0.065 m y |
| Ego velocity (`t = 0`) | 12.71 vs 12.75 m/s FP32 (0.736 m/s MAE) |
| `lane_lines` / `road_edges` y MAE | 0.569 m / 0.720 m |

`driving_springbock_iqr300.dxnn` 200-frame closed-loop timing: min 11.35 ms, med 11.79 ms, mean 12.02 ms, p95 13.75 ms (83.17 Hz).
