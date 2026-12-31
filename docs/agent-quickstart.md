<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Set up dx-openpilot with a coding agent

Give your coding agent this prompt:

```text
Set up https://github.com/XylolabsInc/dx-openpilot by following its docs/agent-quickstart.md
```

Start it in an empty folder.

## For the agent

- Ask the user before you use sudo, install or load a driver, or open a card.
- Read [README.md](../README.md) and [AGENTS.md](../AGENTS.md) first. The steps below clone the repository themselves; git may warn that the release tag "is not a commit", which is harmless.
- Run the prerequisite checks. If something is missing, tell the user and ask before you install it. If not, carry on without asking. Skip everything marked "needs the device" unless the user wants to use a card.
- Follow [Steps](#steps) with the release they name, as far as the smoke test. Download the default driving model and list its tensors. Stop there; the rest of the page is for later requests. The last output line should be:

  ```text
  output outputs FLOAT32 shape=1x2580 bytes=10320
  ```

- Show the user the real output, say whether it matches, and list what you installed and where.

## What to ask for next

- "Download the public Kia EV6 segment and build replay inputs from it."
- "Replay those frames on my DX-M1 and compare the outputs with the FP16 model."

Setup, download and `--inspect` need no card. Replay needs a DX-M1, and compiling needs DEEPX's DX-COM.

## Steps

Check the host. Everything before the device block runs on a Linux host
without a card:

```sh
uname -sm                     # Linux x86_64
python3 -c 'import sys; print(sys.version_info >= (3, 12))'  # True (numpy 2.5.5 and av 19.1.0 need 3.12)
uv --version                  # any uv; verified with 0.9.8
command -v curl git sha256sum tar   # four paths
grep -qw avx2 /proc/cpuinfo && grep -qw fma /proc/cpuinfo && echo avx2-fma-ok  # avx2-fma-ok, for the prebuilt dx_open_rt
df -Pk . | awk 'NR==2 {print ($4 >= 2097152) ? "disk-ok" : "need 2 GiB"}'  # disk-ok
dkms status -m dxm1-open      # needs the device: dxm1-open/3.2.3, <kernel>, x86_64: installed
```

Clone the `v0.2.0` tag and install the pinned packages first. `install.sh` then
finds them, leaves them alone and byte-compiles the four Python scripts:

```sh
git clone --branch v0.2.0 --depth 1 https://github.com/XylolabsInc/dx-openpilot.git
cd dx-openpilot
uv venv .venv
uv pip install --python .venv/bin/python numpy==2.5.5 onnx==1.24.0 onnxruntime==1.32.0 \
  av==19.1.0 opencv-python-headless==5.1.0.95 huggingface-hub==2.8.0
./scripts/install.sh          # Python environment ready: <clone>/.venv
```

`dx_open_rt` comes from
[xylo-npu-runtime](https://github.com/XylolabsInc/xylo-npu-runtime). On Linux
x86_64 its v0.7.0 release binaries install without Rust:

```sh
git clone --branch v0.7.0 --depth 1 https://github.com/XylolabsInc/xylo-npu-runtime.git ../dx-open-runtime
(cd ../dx-open-runtime && ./scripts/install.sh --prebuilt --version v0.7.0)
export PATH="$HOME/.local/bin:$PATH"
```

Smoke test, no card. Download the default model (Springbock INT8, two-part, 93 MiB),
check its SHA-256, then list its tensors:

```sh
sha256sum "$(./scripts/run.sh --download-only)" | cut -d' ' -f1
# 2df09e6e1bb9f1463dc5641eddbea0210f11caaea2fdcc62ad69086cab5f44b7
./scripts/run.sh --inspect
```

`--inspect` prints:

```text
npu=1 cpu=0 commands=1548
input desire_hist FLOAT32 shape=1x33x8 bytes=1056
input feat_hist FLOAT32 shape=1x32x1x512 bytes=65536
input traffic_convention FLOAT32 shape=1x2 bytes=8
input action_t FLOAT32 shape=1x2 bytes=8
input imgs FLOAT32 shape=1x24x128x256 bytes=3145728
output outputs FLOAT32 shape=1x2580 bytes=10320
```

The first two blocks of [Replay recorded frames](../README.md#replay-recorded-frames) also
run without a card. They download the upstream ONNX (66 MiB) and one EV6
segment (two 72 MiB files), then build `inputs/` and `ev6.npz` on the CPU in
about two minutes. Their last lines are:

```text
Prepared prepared/driving_supercombo_dxm1.onnx (416 nodes)
Saved ev6.npz: {'imgs': (30, 24, 128, 256), 'desire_hist': (30, 33, 8), 'feat_hist': (30, 32, 1, 512), 'traffic_convention': (30, 2), 'action_t': (30, 2), 'ref_fp32': (30, 2580), 'ref_fp16': (30, 2580)}
```

Needs the device. This is the third block of that section, guarded so it
replays only when no process holds the card (one at a time; `fuser` needs
`sudo` to see other users' processes):

```sh
dx_open_rt --info   # one line with firmware and memory; 2.7.6 and 2.8.1 are tested
sudo fuser /dev/dxrt0 || ./scripts/run.sh --inputs inputs --frames 30 --outputs outputs
.venv/bin/python score_accuracy.py --model-type driving --orig-onnx raw/driving_supercombo.onnx \
  --eval-npz ev6.npz --dx-out-dir outputs
```

`score_accuracy.py` prints an `FP16 {'cosine': ...}` line and an
`FP32 {'cosine': ...}` line. `--backend open` forces `dx_open_rt`, and
`--backend dxrt` the DX-RT runner.

Common failures:

- `dx_open_rt not found in PATH. Install dx-open-runtime first.` → install it as above and put `~/.local/bin` on `PATH`.
- `Pass --inputs DIR with prepared frame tensors (or use --inspect / --download-only).` (exit 2) → build `inputs/` with `build_comma_datasets.py --input-dir inputs` first.
- `Neither dx_open_rt nor dx_eval_runner found. Install dx-open-runtime or run ./scripts/install.sh --dxroot DIR.` (exit 1) → install `dx_open_rt` as above.
- `dx_open_rt: /dev/dxrt0: No such file or directory` → no card or no driver on this host; install [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver).
- `ModuleNotFoundError: No module named 'dx_com'` from `compile_dxnn.py` → install DEEPX DX-COM 2.5.1 (the `dx_com` package) and PyTorch separately.

Outputs:

- `.venv/`: the Python environment. With `--dxroot DIR`, `install.sh` builds `dx_eval_runner` and `dx_closed_loop` (needs `g++` and a DX-RT SDK) into `~/.local/bin` (`--prefix DIR` moves them).
- `~/.cache/dx-openpilot/Xylolabs__openpilot-DEEPX/<file>`: downloaded `.dxnn` files (`--cache-dir DIR` or `DX_OPENPILOT_CACHE` moves them); `run.sh` fetches one again when its SHA-256 is no longer the published one.
- `raw/` and `prepared/`: upstream and DX-M1-ready ONNX. `ev6/`, `ev6.npz` and `inputs/`: the recorded segment, the reference outputs and one `<tensor>_<frame>.bin` per input and frame.
- `outputs/`: replay results as `outputs_<frame>.bin`, which `score_accuracy.py` reads. `compiled/`: `.dxnn` files from `compile_dxnn.py`.
