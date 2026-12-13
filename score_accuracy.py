#!/usr/bin/env python3
"""Score live DX-M1 INT8 outputs against original FP16 and FP32 ONNX Runtime outputs."""
from __future__ import annotations

import argparse
import base64
import pickle
from pathlib import Path

import numpy as np
import onnx


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    x, y = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))


def load_slices(orig_onnx: Path) -> dict[str, slice]:
    m = onnx.load(str(orig_onnx), load_external_data=False)
    for p in m.metadata_props:
        if p.key == "output_slices":
            return pickle.loads(base64.b64decode(p.value))
    raise ValueError(f"Missing output_slices metadata in {orig_onnx}")


def metrics(dx: np.ndarray, ref: np.ndarray, slices: dict[str, slice], model_type: str) -> dict[str, float]:
    if dx.shape != ref.shape or not np.isfinite(dx).all() or not np.isfinite(ref).all():
        raise ValueError("Expected matching finite DX-M1 and reference outputs")
    result = {"cosine": cos_sim(dx, ref)}
    if model_type == "driving":
        plan = slices["plan"]
        # Each output packs 33 x 15 means followed by the same number of log scales.
        if dx[:, plan].shape[1] != 990:
            raise ValueError("Expected a single trajectory with 990 plan values")
        diff = (dx[:, plan] - ref[:, plan])[:, :495].reshape(-1, 33, 15)
        times = 10 * (np.arange(33) / 32) ** 2
        result["plan_cosine"] = cos_sim(dx[:, plan], ref[:, plan])
        result["longitudinal_mae_m"] = float(np.abs(diff[:, times <= 3, 0]).mean())
        result["lateral_mae_m"] = float(np.abs(diff[:, times <= 3, 1]).mean())
        for key in ("lead", "lane_lines", "road_edges"):
            a, b = dx[:, slices[key]], ref[:, slices[key]]
            result[key + "_cosine"] = cos_sim(a, b)
            if key != "lead":
                result[key + "_y_mae_m"] = float(np.abs(a - b)[:, :a.shape[1] // 2:2].mean())
    else:
        face = slices["face_descs_lhd"]
        result["face_cosine"] = cos_sim(dx[:, face], ref[:, face])
        result["orientation_mae_deg"] = float(np.degrees(np.abs(dx[:, face] - ref[:, face])[:, :3].mean()))
        for key in ("face_prob_lhd", "left_eye_prob_lhd", "right_eye_prob_lhd",
                    "left_blink_prob_lhd", "right_blink_prob_lhd", "sleep_prob_lhd"):
            if key in slices:
                a, b = dx[:, slices[key]], ref[:, slices[key]]
                result[key + "_mae"] = float(np.abs(np.tanh(a / 2) - np.tanh(b / 2)).mean() / 2)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-type", choices=["driving", "dmonitoring"], required=True)
    ap.add_argument("--orig-onnx", type=Path, required=True)
    ap.add_argument("--eval-npz", type=Path, required=True)
    ap.add_argument("--dx-out-dir", type=Path, required=True)
    args = ap.parse_args()

    ev = np.load(args.eval_npz)
    ref32 = ev["ref_fp32"]
    ref16 = ev["ref_fp16"] if "ref_fp16" in ev else None
    dx = np.stack([np.fromfile(args.dx_out_dir / f"outputs_{i}.bin", dtype=np.float32) for i in range(len(ref32))], axis=0)
    slices = load_slices(args.orig_onnx)

    for name, ref in (("FP16", ref16), ("FP32", ref32)):
        if ref is not None:
            print(name, metrics(dx, ref.astype(np.float32), slices, args.model_type))


if __name__ == "__main__":
    main()
