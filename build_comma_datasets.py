#!/usr/bin/env python3
"""Decode real comma 3X public CI routes (fcamera/ecamera/dcamera.hevc) into openpilot calibration & held-out sets."""
from __future__ import annotations

import argparse
import base64
import pickle
from pathlib import Path

import av
import cv2
import numpy as np
import onnx
import onnxruntime as ort


MED_W, MED_H, MED_CY = 512, 256, 47.6
MED_K = np.array([[910.0, 0.0, 0.5 * MED_W], [0.0, 910.0, MED_CY], [0.0, 0.0, 1.0]], dtype=np.float64)
SBIG_K = np.array([[455.0, 0.0, 0.5 * MED_W], [0.0, 455.0, 0.5 * (256.0 + MED_CY)], [0.0, 0.0, 1.0]], dtype=np.float64)
DM_W, DM_H = 1440, 960
DM_K = np.array([[567.0, 0.0, DM_W / 2.0], [0.0, 567.0, DM_H / 2.0 - (1208.0 - DM_H) / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def cam_intrinsics(w: int, h: int, fl: float) -> np.ndarray:
    return np.array([[fl, 0.0, w / 2.0], [0.0, fl, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def get_cam_fl(w: int, h: int, kind: str) -> float:
    if w == 1344 and h == 760:
        return 1522.0 * 3.0 / 4.0 if kind == "narrow" else 567.0 / 4.0 * 3.0
    if w == 1928 and h == 1208:
        return 2648.0 if kind == "narrow" else 567.0
    return w * 0.85 if kind == "narrow" else w * 0.35


def warp_yuv420_to_6ch(y_plane: np.ndarray, u_plane: np.ndarray, v_plane: np.ndarray, kind: str) -> np.ndarray:
    h, w = y_plane.shape
    K_cam = cam_intrinsics(w, h, get_cam_fl(w, h, kind))
    K_dst = MED_K if kind == "narrow" else SBIG_K
    M_inv = (K_cam @ np.linalg.inv(K_dst)).astype(np.float32)
    M_inv_uv = (M_inv * np.array([[1.0, 1.0, 0.5], [1.0, 1.0, 0.5], [2.0, 2.0, 1.0]], dtype=np.float32)).astype(np.float32)
    y_w = cv2.warpPerspective(y_plane, M_inv, (MED_W, MED_H), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    u_w = cv2.warpPerspective(u_plane, M_inv_uv, (MED_W // 2, MED_H // 2), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    v_w = cv2.warpPerspective(v_plane, M_inv_uv, (MED_W // 2, MED_H // 2), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    out = np.empty((6, MED_H // 2, MED_W // 2), dtype=np.uint8)
    out[0], out[1] = y_w[0::2, 0::2], y_w[1::2, 0::2]
    out[2], out[3] = y_w[0::2, 1::2], y_w[1::2, 1::2]
    out[4], out[5] = u_w, v_w
    return out


def warp_dm_luma(y_plane: np.ndarray) -> np.ndarray:
    h, w = y_plane.shape
    K_cam = cam_intrinsics(w, h, get_cam_fl(w, h, "cabin"))
    M_inv = (K_cam @ np.linalg.inv(DM_K)).astype(np.float32)
    y_w = cv2.warpPerspective(y_plane, M_inv, (DM_W, DM_H), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=16)
    return y_w.reshape(-1).astype(np.uint8)


def decode_yuv_frames(path: Path, max_frames: int, stride: int = 1) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    c = av.open(str(path))
    frames = []
    for idx, f in enumerate(c.decode(video=0)):
        if idx % stride == 0:
            arr = f.to_ndarray(format="yuv420p")
            h, w = f.height, f.width
            y = arr[:h, :w].copy()
            u = arr[h:h + h // 4, :].reshape(h // 2, w // 2).copy()
            v = arr[h + h // 4:h + h // 2, :].reshape(h // 2, w // 2).copy()
            frames.append((y, u, v))
            if len(frames) >= max_frames:
                break
    c.close()
    return frames


def rollout_driving(route_dir: Path, dxm1_onnx: Path, n_frames: int, keep_indices: list[int], orig_fp16_onnx: Path | None = None) -> dict[str, np.ndarray]:
    f_frames = decode_yuv_frames(route_dir / "fcamera.hevc", n_frames)
    e_frames = decode_yuv_frames(route_dir / "ecamera.hevc", n_frames)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 8
    s_fp32 = ort.InferenceSession(str(dxm1_onnx), opts, providers=["CPUExecutionProvider"])
    s_fp16 = ort.InferenceSession(str(orig_fp16_onnx), opts, providers=["CPUExecutionProvider"]) if orig_fp16_onnx else None

    state_img_q = np.zeros((2, 5, 6, 128, 256), dtype=np.uint8)
    state_desire_q = np.zeros((132, 1, 8), dtype=np.float32)
    state_feat_q = np.zeros((128, 1, 512), dtype=np.float32)
    traffic_conv = np.array([[1.0, 0.0]], dtype=np.float32)
    action_t = np.zeros((1, 2), dtype=np.float32)

    keep_set = set(keep_indices)
    saved: dict[str, list[np.ndarray]] = {k: [] for k in ["imgs", "desire_hist", "feat_hist", "traffic_convention", "action_t", "ref_fp32"]}
    if s_fp16:
        saved["ref_fp16"] = []

    for step in range(min(len(f_frames), len(e_frames))):
        new_img = np.stack([warp_yuv420_to_6ch(*f_frames[step], "narrow"), warp_yuv420_to_6ch(*e_frames[step], "wide")], axis=0)
        next_img_q = np.concatenate([state_img_q[:, 1:, ...], new_img[:, None, ...]], axis=1)
        imgs_24 = np.concatenate([next_img_q[0, ::4].reshape(1, 12, 128, 256), next_img_q[1, ::4].reshape(1, 12, 128, 256)], axis=1).astype(np.float32)
        imgs_norm = (imgs_24 - 127.5) / 63.75

        desire = np.zeros((8,), dtype=np.float32)
        if not s_fp16 and step in (160, 210, 260, 310):
            desire[(step // 50) % 4 + 1] = 1.0
        next_desire_q = np.concatenate([state_desire_q[1:], desire.reshape(1, 1, 8)], axis=0)
        desire_hist = next_desire_q.reshape(-1, 4, 1, 8).max(axis=1).transpose(1, 0, 2).astype(np.float32)
        feat_hist = state_feat_q[::4].transpose(1, 0, 2).reshape(1, 32, 1, 512).astype(np.float32)

        out_fp32 = s_fp32.run(None, {
            "imgs": imgs_norm,
            "desire_hist": desire_hist,
            "feat_hist": feat_hist,
            "traffic_convention": traffic_conv,
            "action_t": action_t,
        })[0]

        if step in keep_set:
            saved["imgs"].append(imgs_24[0].astype(np.uint8))
            saved["desire_hist"].append(desire_hist[0].copy())
            saved["feat_hist"].append(feat_hist[0].copy())
            saved["traffic_convention"].append(traffic_conv[0].copy())
            saved["action_t"].append(action_t[0].copy())
            saved["ref_fp32"].append(out_fp32[0].copy())
            if s_fp16:
                out_fp16 = s_fp16.run(None, {
                    "new_img": new_img,
                    "desire": desire,
                    "traffic_convention": traffic_conv,
                    "action_t": action_t,
                    "state_img_q": state_img_q,
                    "state_desire_q": state_desire_q,
                    "state_feat_q": state_feat_q,
                })[0]
                saved["ref_fp16"].append(out_fp16[0].copy())

        state_img_q = next_img_q
        state_desire_q = next_desire_q
        state_feat_q = np.concatenate([state_feat_q[1:], out_fp32[:, 2066:2578].reshape(1, 1, 512)], axis=0)
        action_t = out_fp32[:, 2062:2064].copy()

    return {k: np.stack(v, axis=0) for k, v in saved.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description="Build calibration/eval datasets from comma 3X HEVC routes.")
    ap.add_argument("--route-dir", type=Path, required=True)
    ap.add_argument("--dxm1-onnx", type=Path, required=True)
    ap.add_argument("--orig-fp16-onnx", type=Path, default=None)
    ap.add_argument("--out-npz", type=Path, required=True)
    ap.add_argument("--n-frames", type=int, default=345)
    ap.add_argument("--start", type=int, default=140)
    ap.add_argument("--stop", type=int, default=340)
    ap.add_argument("--step", type=int, default=2)
    args = ap.parse_args()

    res = rollout_driving(args.route_dir, args.dxm1_onnx, args.n_frames, list(range(args.start, args.stop, args.step)), args.orig_fp16_onnx)
    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out_npz, **res)
    print(f"Saved {args.out_npz}:", {k: v.shape for k, v in res.items()})


if __name__ == "__main__":
    main()
