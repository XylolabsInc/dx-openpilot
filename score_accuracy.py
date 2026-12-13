#!/usr/bin/env python3
"""Score live DX-M1 INT8 outputs against original FP16 and FP32 ONNX Runtime outputs."""
from __future__ import annotations

import argparse
import base64
import pickle
from pathlib import Path

import numpy as np
import onnx


def safe_exp(x: np.ndarray) -> np.ndarray:
    return np.exp(np.clip(x, -np.inf, 11.0))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + safe_exp(-x))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    y = x - np.max(x, axis=axis, keepdims=True)
    e = safe_exp(y)
    return e / np.sum(e, axis=axis, keepdims=True)


def parse_mdn(raw: np.ndarray, in_n: int, out_n: int, out_shape: tuple[int, ...]) -> np.ndarray:
    r = raw.reshape((raw.shape[0], max(in_n, 1), -1))
    n_vals = (r.shape[2] - out_n) // 2
    mu = r[:, :, :n_vals]
    if in_n > 1:
        w = np.zeros((r.shape[0], in_n, out_n), dtype=r.dtype)
        for i in range(out_n):
            w[:, :, i - out_n] = softmax(r[:, :, i - out_n], axis=-1)
        out = np.zeros((r.shape[0], out_n, n_vals), dtype=r.dtype)
        for f in range(w.shape[0]):
            for h in range(out_n):
                best = int(np.argmax(w[f, :, h]))
                out[f, h] = mu[f, best]
        shape = (r.shape[0], out_n) + out_shape if out_n > 1 else (r.shape[0],) + out_shape
        return out.reshape(shape)
    return mu.reshape((r.shape[0],) + out_shape)


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    x, y = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))


def load_slices(orig_onnx: Path) -> dict[str, slice]:
    m = onnx.load(str(orig_onnx), load_external_data=False)
    for p in m.metadata_props:
        if p.key == "output_slices":
            return pickle.loads(base64.b64decode(p.value))
    raise ValueError(f"Missing output_slices metadata in {orig_onnx}")


def score_driving(dx: np.ndarray, ref32: np.ndarray, ref16: np.ndarray | None, slices: dict[str, slice]) -> None:
    print(f"Driving [{dx.shape}]: finite={np.all(np.isfinite(dx))}")
    print(f"  vs FP32: cos={cos_sim(dx, ref32):.6f}, mae={np.abs(dx - ref32).mean():.5f}, rmse={np.sqrt(((dx - ref32) ** 2).mean()):.5f}")
    if ref16 is not None:
        print(f"  vs FP16: cos={cos_sim(dx, ref16):.6f}, mae={np.abs(dx - ref16).mean():.5f}, rmse={np.sqrt(((dx - ref16) ** 2).mean()):.5f}")

    plan_dx = parse_mdn(dx[:, slices["plan"]], 5, 1, (33, 15))
    plan_ref = parse_mdn(ref32[:, slices["plan"]], 5, 1, (33, 15))
    ll_dx = parse_mdn(dx[:, slices["lane_lines"]], 0, 0, (4, 33, 2))
    ll_ref = parse_mdn(ref32[:, slices["lane_lines"]], 0, 0, (4, 33, 2))
    re_dx = parse_mdn(dx[:, slices["road_edges"]], 0, 0, (2, 33, 2))
    re_ref = parse_mdn(ref32[:, slices["road_edges"]], 0, 0, (2, 33, 2))
    lead_dx = parse_mdn(dx[:, slices["lead"]], 2, 3, (6, 4))
    lead_ref = parse_mdn(ref32[:, slices["lead"]], 2, 3, (6, 4))
    lp_dx = sigmoid(dx[:, slices["lead_prob"]])
    lp_ref = sigmoid(ref32[:, slices["lead_prob"]])

    pe = plan_dx[:, :, :3] - plan_ref[:, :, :3]
    ve = plan_dx[:, 0, 3] - plan_ref[:, 0, 3]
    print(f"  plan cos={cos_sim(dx[:, slices['plan']], ref32[:, slices['plan']]):.6f}, 0..3s x_mae={np.abs(pe[:, :17, 0]).mean():.3f}m, y_mae={np.abs(pe[:, :17, 1]).mean():.3f}m")
    print(f"  0..10s x_mae={np.abs(pe[:, :, 0]).mean():.3f}m, y_mae={np.abs(pe[:, :, 1]).mean():.3f}m, ego_v mae={np.abs(ve).mean():.3f} m/s")
    print(f"  lane_lines y_mae={np.abs(ll_dx[..., 0] - ll_ref[..., 0]).mean():.3f}m, road_edges y_mae={np.abs(re_dx[..., 0] - re_ref[..., 0]).mean():.3f}m")
    print(f"  lead cos={cos_sim(dx[:, slices['lead']], ref32[:, slices['lead']]):.6f}, x0_mae={np.abs(lead_dx[:, 0, 0, 0] - lead_ref[:, 0, 0, 0]).mean():.3f}m, v0_mae={np.abs(lead_dx[:, 0, 0, 2] - lead_ref[:, 0, 0, 2]).mean():.3f} m/s, prob_mae={np.abs(lp_dx - lp_ref).mean():.4f}")


def score_dmonitoring(dx: np.ndarray, ref32: np.ndarray, ref16: np.ndarray | None, slices: dict[str, slice]) -> None:
    print(f"DMonitoring [{dx.shape}]: finite={np.all(np.isfinite(dx))}")
    print(f"  vs FP32: cos={cos_sim(dx, ref32):.6f}, mae={np.abs(dx - ref32).mean():.5f}")
    if ref16 is not None:
        print(f"  vs FP16: cos={cos_sim(dx, ref16):.6f}, mae={np.abs(dx - ref16).mean():.5f}")
    fd_a, fd_b = dx[:, slices["face_descs_lhd"]], ref32[:, slices["face_descs_lhd"]]
    print(f"  face_descs_lhd cos={cos_sim(fd_a, fd_b):.5f}, orient_mae={np.degrees(np.abs(fd_a[:, :3] - fd_b[:, :3]).mean()):.2f} deg, pos_mae={np.abs(fd_a[:, 3:5] - fd_b[:, 3:5]).mean():.4f}")
    for k in ("face_prob_lhd", "left_eye_prob_lhd", "right_eye_prob_lhd", "left_blink_prob_lhd", "right_blink_prob_lhd", "sleep_prob_lhd"):
        pa, pb = sigmoid(dx[:, slices[k]]), sigmoid(ref32[:, slices[k]])
        print(f"  {k:22s}: prob_mae={np.abs(pa - pb).mean():.4f} (dx={pa.mean():.3f} vs ref={pb.mean():.3f})")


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

    if args.model_type == "driving":
        score_driving(dx, ref32, ref16, slices)
    else:
        score_dmonitoring(dx, ref32, ref16, slices)


if __name__ == "__main__":
    main()
