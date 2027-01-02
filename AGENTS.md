<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# AGENTS.md

Guide for automated agents working in `dx-openpilot`.

## Repository map

- `prepare_models.py`: converts upstream FP16 openpilot ONNX graphs into DX-M1-ready FP32 graphs (causal masks, legacy norm lowering, input normalization).
- `build_comma_datasets.py`: decodes comma 3X route HEVC videos into calibration/evaluation `.npz` archives and raw binary frame directories.
- `compile_dxnn.py`: quantizes and compiles prepared ONNX graphs into `.dxnn` binaries using `dx-com` (`--method iqr|minmax|ema`).
- `score_accuracy.py`: compares DX-M1 replay outputs against original FP16 ONNX Runtime outputs (cosine, lateral MAE, head angle MAE).
- `dx_eval_runner.cpp`, `dx_closed_loop.cpp`: multi-input DX-RT C++ replay and 20 Hz closed-loop runners.
- `scripts/install.sh`, `scripts/run.sh`: Python venv + optional C++ runner setup, and `.dxnn` download/inspect/replay wrapper.
- `MANIFEST.json`: model commit hashes and SHA-256 digests (EV6 replay measurements are in [xylo-npu-runtime/docs/performance.md](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/performance.md#openpilot-on-deepx-dx-m1)).

## Standard commands

```sh
./scripts/install.sh
./scripts/run.sh --inspect
python3 -m py_compile prepare_models.py build_comma_datasets.py compile_dxnn.py score_accuracy.py
for f in scripts/install.sh scripts/run.sh; do bash -n "$f"; done
```

## Operational rules

- Verify syntax (`py_compile`, `bash -n`) after script edits before committing.
- Prefer `dx_open_rt` from `dx-open-runtime` (`--backend open`) for open-stack replay; use `dx_eval_runner` (`--backend dxrt`) only when matching vendor `libdxrt.so`.
- Check `fuser /dev/dxrt0` before launching a hardware replay; only one process may hold `/dev/dxrt0` at a time.
- Keep `MANIFEST.json` SHA-256 digests and [performance.md](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/performance.md#openpilot-on-deepx-dx-m1) numbers aligned with published artifacts in `Xylolabs/openpilot-DEEPX`.
- Sign commits (`git commit -S`) and keep the DEEPX trademark notice in `README.md`.
