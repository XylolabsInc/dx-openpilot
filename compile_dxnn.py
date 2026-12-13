#!/usr/bin/env python3
"""Compile openpilot DX-M1 ONNX models into 100%-NPU .dxnn binaries using dx-com==2.5.1."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import dx_com
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class DrivingCalibDataset(Dataset):
    def __init__(self, npz_path: Path, normalize_imgs: bool = True):
        d = np.load(npz_path)
        self.imgs = d["imgs"]
        self.desire_hist = d["desire_hist"]
        self.feat_hist = d["feat_hist"]
        self.traffic_convention = d["traffic_convention"]
        self.action_t = d["action_t"]
        self.normalize_imgs = normalize_imgs

    def __len__(self) -> int:
        return len(self.imgs)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        img = self.imgs[idx].astype(np.float32)
        if self.normalize_imgs:
            img = (img - 127.5) / 63.75
        feed = {
            "imgs": torch.from_numpy(img),
            "desire_hist": torch.from_numpy(self.desire_hist[idx].astype(np.float32)),
            "feat_hist": torch.from_numpy(self.feat_hist[idx].astype(np.float32)),
            "traffic_convention": torch.from_numpy(self.traffic_convention[idx].astype(np.float32)),
        }
        # DX-COM prunes the unused action_t input from the 25-step graphs.
        if self.desire_hist.shape[1] == 33:
            feed["action_t"] = torch.from_numpy(self.action_t[idx].astype(np.float32))
        return feed


class DMonitoringCalibDataset(Dataset):
    def __init__(self, npz_path: Path):
        d = np.load(npz_path)
        self.imgs = d["input_img"]
        self.calib = d["calib"]

    def __len__(self) -> int:
        return len(self.imgs)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        x = self.imgs[idx].astype(np.float32) / 255.0
        x = x.reshape(960, 360, 4).transpose(1, 0, 2).reshape(360, 240, 16).transpose(2, 1, 0)
        return {
            "img_s2d": torch.from_numpy(np.ascontiguousarray(x)),
            "calib": torch.from_numpy(self.calib[idx].astype(np.float32)),
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-type", choices=["driving", "dmonitoring"], required=True)
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--calib-npz", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--method", choices=["ema", "iqr", "minmax"], default="iqr")
    ap.add_argument("--opt-level", type=int, choices=[0, 1], default=1)
    ap.add_argument("--use-gpu", action="store_true")
    args = ap.parse_args()

    if args.model_type == "driving":
        ds = DrivingCalibDataset(args.calib_npz, normalize_imgs=True)
    else:
        ds = DMonitoringCalibDataset(args.calib_npz)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    dx_com.compile(
        model=str(args.onnx),
        output_dir=str(args.out_dir),
        dataloader=DataLoader(ds, batch_size=1, shuffle=False),
        calibration_method=args.method,
        calibration_num=len(ds),
        use_gpu=args.use_gpu,
        opt_level=args.opt_level,
        aggressive_partitioning=True,
        gen_log=True,
        export_html=True,
        verbose=True,
    )
    print(f"Compiled {args.model_type} ({args.method}, opt_level={args.opt_level}) in {time.perf_counter()-t0:.1f}s -> {args.out_dir}")


if __name__ == "__main__":
    main()
