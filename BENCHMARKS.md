<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# openpilot on DEEPX DX-M1

These FPS figures are the model graph alone, which runs on the NPU; camera warp, input preparation and output decoding run on the host CPU and are not included.

Measured on 2026-12-13 on DEEPX DX-M1 (PCIe Gen3 x4) with DX-RT 3.5.0, driver 2.7.0, and firmware 2.7.6, on an AMD Ryzen 5 9600X host. DX-COM 2.5.1 compiled each INT8 graph at `opt_level=1` into one NPU group with zero CPU fallback.

> **Known issue (2026-12-24): do not rely on the speed output of the driving builds.** In our card simulation v0.11.2 is off by up to 8.4 m/s (0.4 to 2.6 m/s RMS per drive, 17 drives), Springbock and Smoked Cheddar by up to 7.2 m/s (0.5 to 1.4 m/s RMS, 19 drives), Cheddar by up to 4.6 m/s (0.3 to 1.1, same drives), and the MinMax-300 files by up to 15 m/s (2 routes). Their EV6 cosine of 0.997 to 0.999 hides this.

Rows are named by the ONNX graph they compile; the codename in brackets is the openpilot commit the file was fetched at. The v0.11.2 build stores six tensors of the vision trunk as two INT8 values each, a coarse and a fine one, and its biases are fitted on 1,360 frames of recorded drives. On the EV6 frames it scores 0.996608 with 0.27 m longitudinal and 0.045 m lateral plan error over 0-3 s. Over 17 one-minute drives (every 4th frame, simulated card, feature history of the FP32 model) its speed output differs from the FP32 model by 0.84 m/s root mean square on average, by less than 1 m/s on 14 drives and by 2.61 m/s on the worst one. On the four of them kept back for one final test it is 0.71 m/s, with none of 1,100 frames more than 5 m/s off. On the card, all outputs for 50 test frames equal the simulation. The average behind the vision trunk (`mean`) has a step 6.7 times coarser than intended, because DX-COM ties it to the trunk's output; all figures here include this.

The Springbock build, which Crumbly Cheddar and Scarab share, stores the same six trunk tensors in two parts. Its biases are fitted on recorded drives too, in the trunk and in 67 of the 77 weighted layers behind it. On the EV6 frames it scores 0.999410 with 0.19 m longitudinal and 0.031 m lateral plan error over 0-3 s. Over 19 one-minute drives (every 4th frame, simulated card, feature history and previous action of the FP32 model) its speed output differs from the FP32 model by 0.82 m/s root mean square on average, by less than 1 m/s on 15 drives and by 1.43 m/s on the worst one; 9 of 5,225 frames are more than 5 m/s off. On the six drives kept back for one final test it is 0.92 m/s, with 3 of 1,650 frames more than 5 m/s off. On the card, all outputs for 50 test frames equal the simulation. The two-part storage adds 0.67 ms of NPU time per frame. DX-COM ties two averages (`mean`, `mean_1`) to the tensor they average, so their steps are 4.2 and 3.1 times coarser than intended; all figures here include this.

Smoked Cheddar has Springbock's vision weights, and its build is made the same way. On the EV6 frames it scores 0.999417 with 0.21 m longitudinal and 0.028 m lateral plan error over 0-3 s. The speed output comes from the images alone, so its errors on the 19 drives are Springbock's: 0.82 m/s root mean square on average, 1.43 m/s on the worst drive, 9 of 5,225 frames more than 5 m/s off. On the card, all outputs for 50 test frames equal the simulation. The two-part storage adds 0.67 ms of NPU time per frame, and `mean` and `mean_1` have the same coarser steps.

Cheddar, which Fairy Tale also ships, has its own vision weights; its build starts from the same steps as Springbock's. In addition, 15 tensors of its vision part are scaled per channel, and the two averages have steps of their own. On the EV6 frames it scores 0.999450 with 0.16 m longitudinal and 0.023 m lateral plan error over 0-3 s. On the same 19 drives its speed output differs from the FP32 model by 0.55 m/s root mean square on average, by less than 1 m/s on 17 drives and by 1.08 m/s on the worst one; the largest error in 5,225 frames is 4.6 m/s. On four more drives, kept back for one final test, it is 0.46 m/s, with none of 1,100 frames more than 5 m/s off. Compared with the build of 2026-12-24, one motorway drive has a larger error over all outputs (0.0252 against 0.0240; road edges 57 % and lane lines 23 % worse), and one of the four final drives is worse in the action (17 %) and in the probability of a car ahead (13 %). On the development drives single outputs also get worse, the plan by up to 12 % and the action by up to 7 %. On the card, all outputs for 70 test frames equal the simulation. The two-part storage and the extra steps add 0.70 ms of NPU time per frame. All two-part builds were timed on `dxm1-open` 3.2.3, firmware 2.8.1.

| Model graph (codename) | Build | NPU nodes | DRAM (MiB) | NPU (ms) | E2E (ms) | Single FPS | Async FPS | EV6 cosine | Lateral MAE (m) | Head MAE (°) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Crumbly Cheddar (Springbock, Scarab), **speed error up to 7.2 m/s** | INT8, two-part | - | - | 7.662 | 9.475 | 105.54 | - | 0.999410 | 0.0309 | - |
| Crumbly Cheddar (Springbock), **speed output unreliable** | MinMax-300 | - | - | - | - | - | - | - | - | - |
| Smoked Cheddar, **speed error up to 7.2 m/s** | INT8, two-part | - | - | 7.665 | 9.465 | 105.66 | - | 0.999417 | 0.0276 | - |
| Cheddar (Fairy Tale), **speed error up to 4.6 m/s** | INT8, two-part | - | - | 7.693 | 9.483 | 105.46 | - | 0.999450 | 0.0232 | - |
| v0.11.2 `65a08adc` (Light-speed 2), **speed error up to 8.4 m/s** | INT8, two-part | - | - | 5.685 | 7.459 | 134.07 | 332.53 | 0.996608 | 0.0450 | - |
| Super Leicht 2 | EMA-300 | 248 | 162.14 | 1.314 | 12.983 | 76.76 | 130.20 | 0.991424 | - | 1.28 |
| Super Leicht | EMA-300 | 248 | 162.14 | 1.314 | 13.155 | 75.82 | 133.09 | 0.991083 | - | 2.33 |
| Le Mans GT3 | EMA-300 | 222 | 161.88 | 1.283 | 12.700 | 78.57 | 124.62 | 0.988466 | - | 1.30 |

Springbock and Scarab ship the Crumbly Cheddar graph, and Light-speed 2, Flip Flop, MD v3, Mountain Dew and Cinque v3 all ship v0.11.2 `65a08adc`; those codenames changed only openpilot's Big Driving model. Each graph carries one binary and one measurement set across its download paths. Dates are ONNX commit dates: Crumbly Cheddar 2026-11-25, Smoked Cheddar 2026-11-24, Cheddar 2026-11-17, v0.11.2 2026-09-14, Super Leicht 2 2026-11-15, Super Leicht 2026-09-18, Le Mans GT3 2026-02-26.

Timings run 100 sequential and 200 async requests after 10 warmups per mode: NPU and E2E latencies are sequential arithmetic means, Single FPS is 100 divided by the wall time of the 100-request loop (0.2-0.4% below 1000 / E2E), Async FPS is three-core throughput, and DRAM is DX-RT's `NPU memory usage` converted to MiB.

Accuracy compares 30 held-out Kia EV6 frames against each original FP16 graph in ONNX Runtime: flattened output cosine, Lateral MAE over the 18 trajectory samples at or before 3 s, and Head MAE over the three left-hand-drive head angles.

## Calibration and evaluation

- Calibration (300 frames interleaved across 3 vehicles):
  - Tesla Model Y (`aebd8f1d4ea16066/000002d8--5850d3ea5c/2`, 1344x760): 100 frames
  - Rivian R1 (`bc095dc92e101734/000000db--ee9fe46e57/1`, 1928x1208): 100 frames
  - RAM 1500 (`17fc16d840fe9d21/2023-04-26--13-28-44/5`, 1928x1208): 100 frames
- Held-out evaluation (unseen vehicle and route):
  - Kia EV6 (`d545129f3ca90f28/2022-11-07--20-43-08/3`, 1928x1208): 30 driving frames (150-208, stride 2), 30 cabin frames, and 200 consecutive closed-loop frames (10.0 s @ 20 Hz).

Driving builds use IQR with host image normalization, except the two-part builds of v0.11.2, Springbock, Smoked Cheddar and Cheddar (MinMax ranges, constants fitted afterwards) and a second Springbock file (MinMax); 33-step graphs share calibration inputs, while the 25-step graph runs its own FP32 rollout and omits unused `action_t`. Driver monitoring builds use EMA over shared cabin inputs.

Each distinct driving graph runs its own FP32 evaluation rollout so FP16 and DX-M1 compare on identical history inputs: the 33-step replay feeds the first two action-head outputs into the next `action_t`, while the 25-step graph implements L2 normalization via LayerNorm over `[x, -x]` scaled by `1/sqrt(512)` (keeping the first half). Across all models, minimum cosine between the FP32-promoted original graph and the prepared graph exceeded `0.9999` over the 30 frames.
