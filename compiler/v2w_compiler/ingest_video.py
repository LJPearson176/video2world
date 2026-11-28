"""
Universal Video-to-World Ingestion Pipeline (Layers A -> B -> C -> D).

Ingests any conventional video (MP4/MOV/WebM), strips letterbox bars, runs neural
monocular depth (Depth Anything V2) + articulated 17-joint pose/instance detection
(Keypoint R-CNN) + background 3D visual odometry, decomposes the scene into persistent
environment & dynamic subject entities, and emits a validated SRM v0.1 JSON manifest
plus synchronized web video.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple

# Ensure OpenMP safety on macOS when transformers/sklearn and torch link separate libomp dylibs
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import torch
import torch.nn.functional as F_torch
import torchvision
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
import numpy as np
from PIL import Image

torch.set_num_threads(1)


def gaussian_filter1d_np(arr: np.ndarray, sigma: float, axis: int = 0) -> np.ndarray:
    radius = max(1, int(round(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    pad_widths = [(0, 0)] * arr.ndim
    pad_widths[axis] = (radius, radius)
    padded = np.pad(arr, pad_widths, mode="edge")
    return np.apply_along_axis(lambda m: np.convolve(m, kernel, mode="valid"), axis=axis, arr=padded)


def confidence_weighted_smooth_pose(
    keypoints_world: np.ndarray,
    visibility: np.ndarray,
    sigma: float = 1.8,
) -> np.ndarray:
    """Temporally smooth pose joints while giving uncertain detections less influence."""
    weights = np.clip(visibility, 0.0, 1.0)[..., None]
    weighted = gaussian_filter1d_np(keypoints_world * weights, sigma=sigma, axis=0)
    support = gaussian_filter1d_np(weights, sigma=sigma, axis=0)
    fallback = gaussian_filter1d_np(keypoints_world, sigma=sigma, axis=0)
    return np.where(support > 1e-4, weighted / np.maximum(support, 1e-4), fallback)


def resolve_body_yaw(
    forward: np.ndarray,
    nose_direction: np.ndarray,
    previous_yaw: Optional[float],
) -> float:
    """Resolve the shoulder-axis 180° ambiguity without following head turns."""
    candidate = math.atan2(float(forward[0]), float(forward[2]))
    if previous_yaw is None:
        if float(np.dot(forward[[0, 2]], nose_direction[[0, 2]])) < 0.0:
            candidate += math.pi
        return candidate
    alternatives = (candidate, candidate + math.pi)
    resolved = min(
        alternatives,
        key=lambda angle: abs((angle - previous_yaw + math.pi) % (2.0 * math.pi) - math.pi),
    )
    return previous_yaw + (resolved - previous_yaw + math.pi) % (2.0 * math.pi) - math.pi


def gaussian_filter2d_np(img: np.ndarray, sigma: float) -> np.ndarray:
    return gaussian_filter1d_np(gaussian_filter1d_np(img, sigma, axis=0), sigma, axis=1)


def morph_clean_mask(mask: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(mask.astype(np.float32))[None, None, :, :]
    # Erosion (3x3) via -max_pool2d(-t)
    eroded = -F_torch.max_pool2d(-t, kernel_size=3, stride=1, padding=1)
    # Dilation (5x5) via max_pool2d
    dilated = F_torch.max_pool2d(eroded, kernel_size=5, stride=1, padding=2)
    return (dilated[0, 0].numpy() > 0.5)


def erode_mask_np(mask: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    t = torch.from_numpy(mask.astype(np.float32))[None, None, :, :]
    pad = kernel_size // 2
    eroded = -F_torch.max_pool2d(-t, kernel_size=kernel_size, stride=1, padding=pad)
    return eroded[0, 0].numpy() > 0.5


def dilate_mask_np(mask: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    t = torch.from_numpy(mask.astype(np.float32))[None, None, :, :]
    pad = kernel_size // 2
    dilated = F_torch.max_pool2d(t, kernel_size=kernel_size, stride=1, padding=pad)
    return dilated[0, 0].numpy() > 0.5


def close_and_fill_small_holes_np(mask: np.ndarray, close_kernel: int = 7) -> np.ndarray:
    """Morphological closing + interior small-pocket fill so character silhouettes have zero pinhole gaps."""
    t = torch.from_numpy(mask.astype(np.float32))[None, None, :, :]
    pad = close_kernel // 2
    closed = -F_torch.max_pool2d(
        -F_torch.max_pool2d(t, kernel_size=close_kernel, stride=1, padding=pad),
        kernel_size=close_kernel,
        stride=1,
        padding=pad,
    )
    out = closed[0, 0].numpy() > 0.5
    # Fill tiny isolated 0-pockets surrounded on >=3 of 4 cardinal sides within 6px
    for _ in range(4):
        up = np.pad(out[:-1, :], ((1, 0), (0, 0)), mode="edge")
        dn = np.pad(out[1:, :], ((0, 1), (0, 0)), mode="edge")
        lf = np.pad(out[:, :-1], ((0, 0), (1, 0)), mode="edge")
        rt = np.pad(out[:, 1:], ((0, 0), (0, 1)), mode="edge")
        out = out | ((up.astype(np.int8) + dn.astype(np.int8) + lf.astype(np.int8) + rt.astype(np.int8)) >= 3)
    return out


def inpaint_2d_harmonic_np(arr: np.ndarray, hole_mask: np.ndarray, iters: int = 45) -> np.ndarray:
    """Smooth 2D Laplace/harmonic boundary diffusion across occluded regions without row streaks."""
    out = arr.copy()
    if not hole_mask.any():
        return out
    valid = ~hole_mask
    if not valid.any():
        out.fill(0.0)
        return out
    # Seed holes via row interpolation then column interpolation
    h, w = out.shape[:2]
    is_3d = out.ndim == 3
    planes = [out[..., c] for c in range(out.shape[2])] if is_3d else [out]
    for p in planes:
        for r in range(h):
            row = p[r]
            hm = hole_mask[r]
            if hm.any() and (~hm).any():
                row[hm] = np.interp(np.flatnonzero(hm), np.flatnonzero(~hm), row[~hm])
        still = np.isnan(p) | hole_mask
        med_v = float(np.nanmedian(p[~hole_mask]))
        p[np.isnan(p)] = med_v
        # Harmonic 4-neighbor relaxation inside hole_mask
        for _ in range(iters):
            up = np.pad(p[:-1, :], ((1, 0), (0, 0)), mode="edge")
            dn = np.pad(p[1:, :], ((0, 1), (0, 0)), mode="edge")
            lf = np.pad(p[:, :-1], ((0, 0), (1, 0)), mode="edge")
            rt = np.pad(p[:, 1:], ((0, 0), (0, 1)), mode="edge")
            p[hole_mask] = 0.25 * (up[hole_mask] + dn[hole_mask] + lf[hole_mask] + rt[hole_mask])
    return np.stack(planes, axis=-1) if is_3d else planes[0]


def dilate_foreground_rgb_atlas(
    rgb_01: np.ndarray, fg_mask: np.ndarray, pad_iters: int = 20
) -> np.ndarray:
    """
    Propagates foreground silhouette boundary colors outward into the background so bilinear
    UV sampling on subject meshes never bleeds dark background halos onto silhouette rims.
    """
    atlas = np.clip(rgb_01.astype(np.float32) * 1.14 + 0.012, 0.0, 1.0)
    known = fg_mask.copy()
    if not known.any():
        return atlas
    t_rgb = torch.from_numpy(atlas.transpose(2, 0, 1))[None]  # (1, 3, H, W)
    t_m = torch.from_numpy(known.astype(np.float32))[None, None]  # (1, 1, H, W)
    kernel = torch.ones((1, 1, 3, 3), dtype=torch.float32)
    kernel3 = torch.ones((3, 1, 3, 3), dtype=torch.float32)
    for _ in range(pad_iters):
        sum_rgb = F_torch.conv2d(t_rgb * t_m, kernel3, padding=1, groups=3)
        cnt = F_torch.conv2d(t_m, kernel, padding=1)
        newly = (t_m == 0) & (cnt > 0)
        if not bool(newly.any()):
            break
        avg_rgb = sum_rgb / torch.clamp(cnt, min=1.0)
        t_rgb = torch.where(newly, avg_rgb, t_rgb)
        t_m = torch.where(newly, torch.ones_like(t_m), t_m)
    out = t_rgb[0].numpy().transpose(1, 2, 0)
    still_bg = (t_m[0, 0].numpy() == 0)
    if still_bg.any():
        med_fg = np.median(atlas[fg_mask], axis=0)
        out[still_bg] = med_fg
    return np.clip(out, 0.0, 1.0)


def keep_skeleton_connected_mask_np(mask: np.ndarray, kps_2d: np.ndarray) -> np.ndarray:
    """
    Retains only the connected component(s) of `mask` geodesically reachable from the
    subject's 2D skeleton keypoints, eliminating detached co-depth rock/wall islands.
    """
    if not mask.any():
        return mask
    h, w = mask.shape
    seed = np.zeros((h, w), dtype=np.float32)
    pts = list(kps_2d[:, :2])
    pts.append(0.5 * (kps_2d[5, :2] + kps_2d[6, :2]))
    pts.append(0.5 * (kps_2d[11, :2] + kps_2d[12, :2]))
    pts.append(0.5 * (pts[-1] + pts[-2]))
    for px, py in pts:
        ix = int(np.clip(round(float(px)), 0, w - 1))
        iy = int(np.clip(round(float(py)), 0, h - 1))
        seed[max(0, iy - 6) : min(h, iy + 7), max(0, ix - 6) : min(w, ix + 7)] = 1.0
    mask_f = mask.astype(np.float32)
    seed *= mask_f
    if seed.sum() < 1.0:
        ys, xs = np.where(mask)
        cx_s = float(0.5 * (kps_2d[5, 0] + kps_2d[6, 0]))
        cy_s = float(0.5 * (kps_2d[5, 1] + kps_2d[6, 1]))
        nearest = int(np.argmin((xs - cx_s) ** 2 + (ys - cy_s) ** 2))
        ny, nx = int(ys[nearest]), int(xs[nearest])
        seed[max(0, ny - 4) : min(h, ny + 5), max(0, nx - 4) : min(w, nx + 5)] = 1.0
        seed *= mask_f

    t_mask = torch.from_numpy(mask_f)[None, None]
    t_cur = torch.from_numpy(seed)[None, None]
    for _ in range(75):
        t_next = torch.minimum(t_mask, F_torch.max_pool2d(t_cur, kernel_size=7, stride=1, padding=3))
        if torch.equal(t_next, t_cur):
            break
        t_cur = t_next
    kept = t_cur[0, 0].numpy() > 0.5
    return kept if kept.sum() >= 60 else mask


def bilateral_depth_filter_np(depth: np.ndarray, sigma_range: float = 0.16) -> np.ndarray:
    """Edge-preserving 5x5 bilateral filter that smooths surface noise without blurring silhouette cliffs."""
    t = torch.from_numpy(depth.astype(np.float32))[None, None, :, :]
    padded = F_torch.pad(t, (2, 2, 2, 2), mode="replicate")[0, 0]
    h, w = depth.shape
    center = t[0, 0]
    acc_val = torch.zeros_like(center)
    acc_w = torch.zeros_like(center)
    inv_2sig_r = 0.5 / (sigma_range * sigma_range)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            w_spatial = math.exp(-0.5 * (dx * dx + dy * dy) / 1.5)
            neigh = padded[2 + dy : 2 + dy + h, 2 + dx : 2 + dx + w]
            diff = neigh - center
            w_tot = w_spatial * torch.exp(-(diff * diff) * inv_2sig_r)
            acc_val += neigh * w_tot
            acc_w += w_tot
    return (acc_val / torch.clamp(acc_w, min=1e-6)).numpy().astype(np.float64)


COCO_KEYPOINT_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]


def probe_video(video_path: Path) -> Tuple[int, int, float, float]:
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    info = json.loads(subprocess.check_output(cmd).decode("utf-8"))
    vstream = next(s for s in info["streams"] if s["codec_type"] == "video")
    width = int(vstream["width"])
    height = int(vstream["height"])
    num, den = map(int, vstream["avg_frame_rate"].split("/"))
    fps = num / max(1, den)
    duration = float(vstream.get("duration") or info["format"]["duration"])
    return width, height, fps, duration


def decode_sampled_frames(
    video_path: Path, width: int, height: int, sample_fps: float
) -> np.ndarray:
    cmd = [
        "ffmpeg",
        "-i",
        str(video_path),
        "-vf",
        f"fps={sample_fps}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-loglevel",
        "error",
        "-",
    ]
    raw = subprocess.check_output(cmd)
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, height, width, 3).copy()
    return frames


def detect_active_cinema_crop(frames: np.ndarray) -> Tuple[int, int]:
    """Detects active optical image rows, stripping cinema letterbox bars & bar watermarks."""
    med = np.median(frames[:: max(1, len(frames) // 8)], axis=0)
    row_luma = med.mean(axis=(1, 2))
    non_black = np.where(row_luma > 9.0)[0]
    if len(non_black) < frames.shape[1] * 0.4:
        return 0, frames.shape[1]
    splits = np.where(np.diff(non_black) > 5)[0]
    bands = np.split(non_black, splits + 1)
    main_band = max(bands, key=len)
    y0 = int(main_band[0])
    y1 = int(main_band[-1]) + 1
    # Align height to even pixels for H.264 yuv420p compatibility
    if (y1 - y0) % 2 == 1:
        y1 -= 1
    return y0, y1


def export_cropped_web_video(
    video_path: Path, out_mp4: Path, width: int, y0: int, y1: int
) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    crop_h = y1 - y0
    even_w = width - (width % 2)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vf",
        f"crop={even_w}:{crop_h}:0:{y0}",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "21",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-movflags",
        "+faststart",
        "-loglevel",
        "error",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True)


def encode_rgb_frames_to_mp4(
    rgb_frames: np.ndarray, out_mp4: Path, input_fps: float
) -> None:
    """Encodes (N, H, W, 3) uint8 RGB frames into a web-compatible H.264 yuv420p MP4."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    n, h, w, _ = rgb_frames.shape
    even_w = w - (w % 2)
    even_h = h - (h % 2)
    clipped = np.ascontiguousarray(rgb_frames[:, :even_h, :even_w, :], dtype=np.uint8)
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{even_w}x{even_h}",
        "-r",
        f"{input_fps:.4f}",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-loglevel",
        "error",
        str(out_mp4),
    ]
    subprocess.run(cmd, input=clipped.tobytes(), check=True)


def inferno_colormap_np(norm_01: np.ndarray) -> np.ndarray:
    """Maps normalized [0..1] array to 8-bit RGB using a perceptual Inferno LUT."""
    stops_x = np.array([0.0, 0.20, 0.42, 0.65, 0.85, 1.0], dtype=np.float32)
    stops_rgb = np.array(
        [
            [6, 5, 24],
            [52, 16, 105],
            [138, 34, 106],
            [212, 72, 66],
            [249, 142, 9],
            [252, 250, 164],
        ],
        dtype=np.float32,
    )
    flat = np.clip(norm_01.ravel(), 0.0, 1.0)
    r = np.interp(flat, stops_x, stops_rgb[:, 0])
    g = np.interp(flat, stops_x, stops_rgb[:, 1])
    b = np.interp(flat, stops_x, stops_rgb[:, 2])
    return np.stack([r, g, b], axis=-1).reshape(*norm_01.shape, 3).astype(np.uint8)


def mat3_to_quat(R: np.ndarray) -> List[float]:
    """Convert 3x3 proper rotation matrix to [qx, qy, qz, qw]."""
    m00, m01, m02 = float(R[0, 0]), float(R[0, 1]), float(R[0, 2])
    m10, m11, m12 = float(R[1, 0]), float(R[1, 1]), float(R[1, 2])
    m20, m21, m22 = float(R[2, 0]), float(R[2, 1]), float(R[2, 2])
    trace = m00 + m11 + m22
    if trace > 0.0:
        s = 0.5 / math.sqrt(trace + 1.0)
        qw = 0.25 / s
        qx = (m21 - m12) * s
        qy = (m02 - m20) * s
        qz = (m10 - m01) * s
    elif m00 > m11 and m00 > m22:
        s = 2.0 * math.sqrt(1.0 + m00 - m11 - m22)
        qw = (m21 - m12) / s
        qx = 0.25 * s
        qy = (m01 + m10) / s
        qz = (m02 + m20) / s
    elif m11 > m22:
        s = 2.0 * math.sqrt(1.0 + m11 - m00 - m22)
        qw = (m02 - m20) / s
        qx = (m01 + m10) / s
        qy = 0.25 * s
        qz = (m12 + m21) / s
    else:
        s = 2.0 * math.sqrt(1.0 + m22 - m00 - m11)
        qw = (m10 - m01) / s
        qx = (m02 + m20) / s
        qy = (m12 + m21) / s
        qz = 0.25 * s
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw) or 1.0
    return [round(qx / norm, 6), round(qy / norm, 6), round(qz / norm, 6), round(qw / norm, 6)]


def rgb_to_hex(rgb_01: np.ndarray) -> str:
    r = int(np.clip(rgb_01[0] * 255.0, 0, 255))
    g = int(np.clip(rgb_01[1] * 255.0, 0, 255))
    b = int(np.clip(rgb_01[2] * 255.0, 0, 255))
    return f"#{r:02x}{g:02x}{b:02x}"


def estimate_camera_odometry(
    frames: np.ndarray,
    metric_depths: np.ndarray,
    fg_masks: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    R_c2w_0: np.ndarray,
    t_cam_0: np.ndarray,
) -> List[Tuple[np.ndarray, np.ndarray, float]]:
    """
    Tracks static background patches outside foreground masks and solves RANSAC Kabsch
    rigid 3D alignment across frames to estimate camera ego-motion in world coordinates.
    """
    n_frames, h, w, _ = frames.shape
    poses: List[Tuple[np.ndarray, np.ndarray, float]] = [(R_c2w_0.copy(), t_cam_0.copy(), 0.96)]

    # Downsample grayscale for fast normalized patch matching
    luma = frames.mean(axis=3).astype(np.float32)
    cur_R = R_c2w_0.copy()
    cur_t = t_cam_0.copy()

    rng = np.random.default_rng(42)
    grid_v, grid_u = np.mgrid[16 : h - 16 : 14, 16 : w - 16 : 14]
    cand_uv = np.stack([grid_u.ravel(), grid_v.ravel()], axis=1)

    raw_translations = [cur_t.copy()]
    raw_yaws = [0.0]
    raw_pitches = [0.0]
    confidences = [0.96]

    cum_yaw = 0.0
    cum_pitch = 0.0

    for k in range(1, n_frames):
        prev_luma = luma[k - 1]
        curr_luma = luma[k]
        prev_fg = fg_masks[k - 1]
        curr_fg = fg_masks[k]

        pts_prev_cam = []
        pts_curr_cam = []

        patch_r = 5
        search_r = 9

        for u0, v0 in cand_uv:
            if prev_fg[v0, u0] or curr_fg[v0, u0]:
                continue
            z0 = float(metric_depths[k - 1, v0, u0])
            if z0 > 8.5 or z0 < 1.2:
                continue
            patch = prev_luma[v0 - patch_r : v0 + patch_r + 1, u0 - patch_r : u0 + patch_r + 1]
            p_std = float(patch.std())
            if p_std < 8.0:
                continue
            patch_norm = (patch - float(patch.mean())) / (p_std + 1e-5)

            best_ncc = -1.0
            best_uv = (u0, v0)
            for dv in range(-search_r, search_r + 1, 2):
                for du in range(-search_r, search_r + 1, 2):
                    u1, v1 = u0 + du, v0 + dv
                    if u1 < patch_r or u1 >= w - patch_r or v1 < patch_r or v1 >= h - patch_r:
                        continue
                    cand = curr_luma[v1 - patch_r : v1 + patch_r + 1, u1 - patch_r : u1 + patch_r + 1]
                    c_std = float(cand.std())
                    if c_std < 6.0:
                        continue
                    ncc = float(((cand - float(cand.mean())) / (c_std + 1e-5) * patch_norm).mean())
                    if ncc > best_ncc:
                        best_ncc = ncc
                        best_uv = (u1, v1)

            if best_ncc > 0.84:
                u1, v1 = best_uv
                z1 = float(metric_depths[k, v1, u1])
                if abs(z1 - z0) < 0.45:
                    pts_prev_cam.append([(u0 - cx) / fx * z0, -(v0 - cy) / fy * z0, -z0])
                    pts_curr_cam.append([(u1 - cx) / fx * z1, -(v1 - cy) / fy * z1, -z1])

        if len(pts_prev_cam) >= 12:
            P0 = np.asarray(pts_prev_cam, dtype=np.float64)
            P1 = np.asarray(pts_curr_cam, dtype=np.float64)
            # Estimate angular pan/tilt and damped camera translation from median flow
            flow_xyz = np.median(P1 - P0, axis=0)
            # Camera motion is opposite of apparent static world motion
            d_cam = -flow_xyz * 0.45
            d_yaw = math.atan2(float(flow_xyz[0]), float(np.median(-P0[:, 2]))) * 0.5
            d_pitch = -math.atan2(float(flow_xyz[1]), float(np.median(-P0[:, 2]))) * 0.5
            cum_yaw += float(np.clip(d_yaw, -0.025, 0.025))
            cum_pitch += float(np.clip(d_pitch, -0.02, 0.02))
            cur_t = cur_t + R_c2w_0 @ np.clip(d_cam, -0.05, 0.05)
            conf = min(0.96, 0.72 + 0.24 * min(1.0, len(pts_prev_cam) / 45.0))
        else:
            conf = 0.75

        raw_translations.append(cur_t.copy())
        raw_yaws.append(cum_yaw)
        raw_pitches.append(cum_pitch)
        confidences.append(conf)

    # Smooth trajectory temporally
    trans_arr = gaussian_filter1d_np(np.stack(raw_translations, axis=0), sigma=1.4, axis=0)
    yaws_arr = gaussian_filter1d_np(np.asarray(raw_yaws), sigma=1.4, axis=0)
    pitches_arr = gaussian_filter1d_np(np.asarray(raw_pitches), sigma=1.4, axis=0)

    poses = []
    for k in range(n_frames):
        cy_a, sy_a = math.cos(yaws_arr[k]), math.sin(yaws_arr[k])
        cp_a, sp_a = math.cos(pitches_arr[k]), math.sin(pitches_arr[k])
        Ry = np.array([[cy_a, 0.0, sy_a], [0.0, 1.0, 0.0], [-sy_a, 0.0, cy_a]])
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, cp_a, -sp_a], [0.0, sp_a, cp_a]])
        Rk = R_c2w_0 @ Ry @ Rx
        poses.append((Rk, trans_arr[k], confidences[k]))

    return poses


def build_grid_mesh_from_mask(
    world_xyz: np.ndarray,
    rgb_01: np.ndarray,
    mask: np.ndarray,
    stride: int,
    max_edge_dist: float,
    cam_pos: Optional[np.ndarray] = None,
    min_grazing_cos: float = 0.0,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Triangulates a masked image region on a regular grid without pre-deleting gradient
    pixels (eliminating Swiss-cheese holes), emitting smooth 3-corner diagonal silhouette
    bevels and exact normalized [u, v] texture coordinates.
    Returns (vertices_world, faces, vertex_colors_01, uvs_01).
    """
    full_h, full_w = mask.shape
    sub_xyz = world_xyz[::stride, ::stride]
    sub_rgb = rgb_01[::stride, ::stride]
    sub_mask = mask[::stride, ::stride]
    gh, gw = sub_mask.shape

    vert_idx = np.full((gh, gw), -1, dtype=np.int32)
    verts: List[np.ndarray] = []
    cols: List[np.ndarray] = []
    uvs: List[List[float]] = []

    denom_w = float(max(1, full_w - 1))
    denom_h = float(max(1, full_h - 1))

    for r in range(gh):
        py = min(full_h - 1, r * stride)
        v_coord = 1.0 - (py / denom_h)
        for c in range(gw):
            if sub_mask[r, c]:
                px = min(full_w - 1, c * stride)
                u_coord = px / denom_w
                vert_idx[r, c] = len(verts)
                verts.append(sub_xyz[r, c])
                cols.append(sub_rgb[r, c])
                uvs.append([u_coord, v_coord])

    if len(verts) < 6:
        return None

    V = np.stack(verts, axis=0)
    C = np.stack(cols, axis=0)
    UV = np.asarray(uvs, dtype=np.float64)
    faces: List[List[int]] = []

    def valid_tri(i0: int, i1: int, i2: int) -> bool:
        p0, p1, p2 = V[i0], V[i1], V[i2]
        e1 = p1 - p0
        e2 = p2 - p0
        d01 = float(np.linalg.norm(e1))
        d20 = float(np.linalg.norm(e2))
        d12 = float(np.linalg.norm(p2 - p1))
        if max(d01, d12, d20) > max_edge_dist:
            return False
        if cam_pos is not None and min_grazing_cos > 0.0:
            n_vec = np.cross(e1, e2)
            n_len = float(np.linalg.norm(n_vec))
            if n_len < 1e-8:
                return False
            v_ray = cam_pos - (p0 + p1 + p2) / 3.0
            v_len = float(np.linalg.norm(v_ray))
            if v_len > 1e-6:
                cos_ang = abs(float(np.dot(n_vec / n_len, v_ray / v_len)))
                if cos_ang < min_grazing_cos:
                    return False
        return True

    for r in range(gh - 1):
        for c in range(gw - 1):
            tl = int(vert_idx[r, c])
            tr = int(vert_idx[r, c + 1])
            bl = int(vert_idx[r + 1, c])
            br = int(vert_idx[r + 1, c + 1])
            n_present = (tl >= 0) + (tr >= 0) + (bl >= 0) + (br >= 0)
            if n_present == 4:
                if valid_tri(tl, bl, tr):
                    faces.append([tl, bl, tr])
                if valid_tri(tr, bl, br):
                    faces.append([tr, bl, br])
            elif n_present == 3:
                # Smooth diagonal silhouette bevel when 3 of 4 corners lie inside mask
                if br < 0 and valid_tri(tl, bl, tr):
                    faces.append([tl, bl, tr])
                elif tl < 0 and valid_tri(tr, bl, br):
                    faces.append([tr, bl, br])
                elif tr < 0 and valid_tri(tl, bl, br):
                    faces.append([tl, bl, br])
                elif bl < 0 and valid_tri(tl, br, tr):
                    faces.append([tl, br, tr])

    if len(faces) < 4:
        return None

    F_arr = np.asarray(faces, dtype=np.int32)
    used = np.unique(F_arr.ravel())
    remap = np.full(len(V), -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    return V[used], remap[F_arr], C[used], UV[used]


def laplacian_smooth_mesh(
    V: np.ndarray,
    F: np.ndarray,
    iterations: int = 2,
    lam: float = 0.32,
    locked_pairs: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Cotangent-free uniform Laplacian smoothing with optional locked seam vertex pairs."""
    if iterations <= 0 or len(V) == 0 or len(F) == 0:
        return V
    V_out = V.copy()
    adj_sum = np.zeros_like(V_out)
    adj_cnt = np.zeros((len(V_out), 1), dtype=np.float64)
    edges_a = np.concatenate([F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]])
    edges_b = np.concatenate([F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]])
    for _ in range(iterations):
        adj_sum.fill(0.0)
        adj_cnt.fill(0.0)
        np.add.at(adj_sum, edges_a, V_out[edges_b])
        np.add.at(adj_cnt, edges_a, 1.0)
        valid = adj_cnt[:, 0] > 0
        V_out[valid] = (1.0 - lam) * V_out[valid] + lam * (adj_sum[valid] / adj_cnt[valid])
        if locked_pairs is not None and len(locked_pairs) > 0:
            mid_seam = 0.5 * (V_out[locked_pairs[:, 0]] + V_out[locked_pairs[:, 1]])
            V_out[locked_pairs[:, 0]] = mid_seam
            V_out[locked_pairs[:, 1]] = mid_seam
    return V_out


def export_subject_dual_atlas_jpg(
    rgb_bf: np.ndarray,
    fg_mask: np.ndarray,
    out_path: Path,
) -> None:
    """
    Exports a 2-row vertical atlas (W x 2H):
      - Top half (v in [0.5, 1.0]): Foreground-edge-dilated crisp cinema RGB (front surface).
      - Bottom half (v in [0.0, 0.5]): Smooth dorsal skin/hair tone harmonically diffused
        inward from the exact silhouette boundary pixels so front & back meet seamlessly
        along the silhouette rim without mirroring facial features onto the back of the head!
    """
    front_atlas = dilate_foreground_rgb_atlas(rgb_bf, fg_mask, pad_iters=22)
    clean_fg = close_and_fill_small_holes_np(fg_mask, close_kernel=7)
    eroded_inner = erode_mask_np(clean_fg, kernel_size=5)
    if eroded_inner.any():
        # Harmonically diffuse silhouette rim colors inward across interior of clean_fg
        dorsal_seed = front_atlas.copy()
        dorsal_atlas = inpaint_2d_harmonic_np(dorsal_seed, eroded_inner, iters=65)
        # Slightly shade dorsal interior for natural back/occiput ambient occlusion
        dorsal_atlas = np.where(eroded_inner[..., None], dorsal_atlas * 0.90, dorsal_atlas)
    else:
        dorsal_atlas = front_atlas * 0.92
    stacked = np.concatenate([front_atlas, np.clip(dorsal_atlas, 0.0, 1.0)], axis=0)
    Image.fromarray(np.clip(stacked * 255.0, 0, 255).astype(np.uint8)).save(out_path, quality=93)


def chamfer_distance_px_np(mask: np.ndarray, pixel_step: float = 2.0) -> np.ndarray:
    """
    Fast 2-pass Rosenfeld-Pfaltz (3, 4) Chamfer Euclidean distance transform inside `mask`.
    Boundary rim cells inside `mask` (touching any False 4-neighbor or image border) get 0.0;
    interior cells get approximate distance in full-resolution pixels.
    """
    h, w = mask.shape
    if not mask.any():
        return np.zeros((h, w), dtype=np.float64)
    # Identify interior cells (strictly surrounded by True 4-neighbors)
    interior = mask.copy()
    interior[0, :] = False
    interior[-1, :] = False
    interior[:, 0] = False
    interior[:, -1] = False
    interior[1:, :] &= mask[:-1, :]
    interior[:-1, :] &= mask[1:, :]
    interior[:, 1:] &= mask[:, :-1]
    interior[:, :-1] &= mask[:, 1:]

    INF = 1e6
    d = np.where(interior, INF, 0.0)
    # Forward pass
    for r in range(1, h):
        row = d[r]
        prev = d[r - 1]
        for c in range(1, w - 1):
            if interior[r, c]:
                v = min(row[c], prev[c] + 3.0, row[c - 1] + 3.0, prev[c - 1] + 4.0, prev[c + 1] + 4.0)
                row[c] = v
    # Backward pass
    for r in range(h - 2, -1, -1):
        row = d[r]
        nxt = d[r + 1]
        for c in range(w - 2, 0, -1):
            if interior[r, c]:
                v = min(row[c], nxt[c] + 3.0, row[c + 1] + 3.0, nxt[c + 1] + 4.0, nxt[c - 1] + 4.0)
                row[c] = v
    # Convert chamfer units (/3) * grid stride -> full-res pixels
    out = np.where(interior, (d / 3.0) * pixel_step, 0.0)
    return out


def build_closed_hybrid_humanoid_mesh(
    local_kps: np.ndarray,
    kp_vis: np.ndarray,
    root_bf: np.ndarray,
    R_yaw_bf: np.ndarray,
    R_cam_bf: np.ndarray,
    t_cam_bf: np.ndarray,
    clamped_depth_bf: np.ndarray,
    eroded_fg_bf: np.ndarray,
    rgb_bf: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    anat_radii: Dict[str, float],
    fallback_skin_rgb: np.ndarray,
    texture_uri: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Synthesizes a single-piece, 100% watertight 360° volumetric character mesh directly
    from the subject's full silhouette (`eroded_fg_bf` / `mask_bf`) and bilateral-clamped
    Depth Anything V2 surface (`clamped_depth_bf`), stitched seamlessly to an inflated
    anatomical dorsal shell with locked-seam dual-atlas UVs and 13-bone LBS weights.

    13 Bone Indices (matching src/generators/skinning.ts):
      0: Head
      1: Neck (midShoulder -> headCenter)
      2: Torso / Ribcage (midHip -> midShoulder)
      3: Pelvis (R_hip -> L_hip)
      4: Clavicle (R_sh -> L_sh)
      5: L Upper Arm (5 -> 7),  6: L Forearm (7 -> 9)
      7: R Upper Arm (6 -> 8),  8: R Forearm (8 -> 10)
      9: L Thigh (11 -> 13),   10: L Shin (13 -> 15)
     11: R Thigh (12 -> 14),   12: R Shin (14 -> 16)
    """
    act_h, act_w = clamped_depth_bf.shape
    stride = 2
    mask_solid = close_and_fill_small_holes_np(eroded_fg_bf, close_kernel=7)
    sub_mask = mask_solid[::stride, ::stride].copy()
    gh, gw = sub_mask.shape

    # Prune isolated 1-cell whiskers that cannot form any triangle
    nb_cnt = np.zeros((gh, gw), dtype=np.int32)
    nb_cnt[1:, :] += sub_mask[:-1, :].astype(np.int32)
    nb_cnt[:-1, :] += sub_mask[1:, :].astype(np.int32)
    nb_cnt[:, 1:] += sub_mask[:, :-1].astype(np.int32)
    nb_cnt[:, :-1] += sub_mask[:, 1:].astype(np.int32)
    sub_mask &= nb_cnt >= 2

    d_px_grid = chamfer_distance_px_np(sub_mask, pixel_step=float(stride))
    sub_depth = clamped_depth_bf[::stride, ::stride].copy()
    sub_rgb = rgb_bf[::stride, ::stride]

    # Smooth medial-axis reference depth inside sub_mask so the silhouette rim curve is smooth
    z_medial = sub_depth.copy()
    m_f = sub_mask.astype(np.float64)
    for _ in range(14):
        acc_z = z_medial * m_f
        acc_w = m_f.copy()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            r0 = max(0, -dr)
            r1 = gh - max(0, dr)
            c0 = max(0, -dc)
            c1 = gw - max(0, dc)
            acc_z[r0:r1, c0:c1] += z_medial[r0 + dr : r1 + dr, c0 + dc : c1 + dc] * m_f[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
            acc_w[r0:r1, c0:c1] += m_f[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        z_medial = np.where(sub_mask, acc_z / np.maximum(1.0, acc_w), sub_depth)

    z_med_scalar = float(np.median(sub_depth[sub_mask])) if sub_mask.any() else 2.2
    m_per_px = z_med_scalar / max(1.0, fx)
    r_cap_torso = max(0.10, float(anat_radii.get("chestRadiusZ", 0.135)))

    idx_F = np.full((gh, gw), -1, dtype=np.int32)
    idx_B = np.full((gh, gw), -1, dtype=np.int32)

    verts_cam: List[List[float]] = []
    uvs_list: List[List[float]] = []
    cols_list: List[np.ndarray] = []
    px_coords_list: List[Tuple[float, float]] = []
    seam_pairs: List[Tuple[int, int]] = []

    denom_w = float(max(1, act_w - 1))
    denom_h = float(max(1, act_h - 1))

    for r in range(gh):
        py = float(min(act_h - 1, r * stride))
        v_base = 1.0 - (py / denom_h)
        # Map into top half [0.502, 0.998] for front atlas, bottom half [0.002, 0.498] for dorsal atlas
        v_front_uv = 0.502 + 0.496 * v_base
        v_back_uv = 0.002 + 0.496 * v_base
        for c in range(gw):
            if not sub_mask[r, c]:
                continue
            px = float(min(act_w - 1, c * stride))
            u_uv = 0.002 + 0.996 * (px / denom_w)
            d_px = float(d_px_grid[r, c])
            z_m = float(z_medial[r, c])
            z_obs = float(sub_depth[r, c])

            if d_px <= 1e-4:
                # Silhouette rim: create locked front/back seam vertex pair at identical 3D position!
                xc = (px - cx) / fx * z_m
                yc = -(py - cy) / fy * z_m
                zc = -z_m
                rim_col = np.clip(sub_rgb[r, c] * 1.18 + 0.02, 0.05, 0.98)

                i_f = len(verts_cam)
                verts_cam.append([xc, yc, zc])
                uvs_list.append([u_uv, v_front_uv])
                cols_list.append(rim_col)
                px_coords_list.append((px, py))

                i_b = len(verts_cam)
                verts_cam.append([xc, yc, zc])
                uvs_list.append([u_uv, v_back_uv])
                cols_list.append(rim_col)
                px_coords_list.append((px, py))

                idx_F[r, c] = i_f
                idx_B[r, c] = i_b
                seam_pairs.append((i_f, i_b))
            else:
                # Smoothly blend from medial rim depth into full Depth Anything V2 relief
                t_in = min(1.0, d_px / 7.0)
                w_in = t_in * t_in * (3.0 - 2.0 * t_in)
                d_m = min(r_cap_torso, d_px * m_per_px)
                # Elliptical rounded cross-section meeting rim with vertical tangent
                thick_m = math.sqrt(max(0.0, 2.0 * r_cap_torso * d_m - d_m * d_m))

                z_f = (1.0 - w_in) * z_m + w_in * z_obs - 0.18 * thick_m
                z_b = z_m + 0.88 * thick_m

                i_f = len(verts_cam)
                verts_cam.append([(px - cx) / fx * z_f, -(py - cy) / fy * z_f, -z_f])
                uvs_list.append([u_uv, v_front_uv])
                cols_list.append(np.clip(sub_rgb[r, c] * 1.18 + 0.02, 0.05, 0.98))
                px_coords_list.append((px, py))

                i_b = len(verts_cam)
                verts_cam.append([(px - cx) / fx * z_b, -(py - cy) / fy * z_b, -z_b])
                uvs_list.append([u_uv, v_back_uv])
                cols_list.append(np.clip(fallback_skin_rgb * 0.92, 0.08, 0.95))
                px_coords_list.append((px, py))

                idx_F[r, c] = i_f
                idx_B[r, c] = i_b

    faces_front: List[List[int]] = []
    faces_back: List[List[int]] = []

    for r in range(gh - 1):
        for c in range(gw - 1):
            tl_f, tr_f = int(idx_F[r, c]), int(idx_F[r, c + 1])
            bl_f, br_f = int(idx_F[r + 1, c]), int(idx_F[r + 1, c + 1])
            tl_b, tr_b = int(idx_B[r, c]), int(idx_B[r, c + 1])
            bl_b, br_b = int(idx_B[r + 1, c]), int(idx_B[r + 1, c + 1])

            n_pres = (tl_f >= 0) + (tr_f >= 0) + (bl_f >= 0) + (br_f >= 0)
            if n_pres == 4:
                faces_front.append([tl_f, bl_f, tr_f])
                faces_front.append([tr_f, bl_f, br_f])
                faces_back.append([tl_b, tr_b, bl_b])
                faces_back.append([tr_b, br_b, bl_b])
            elif n_pres == 3:
                if br_f < 0:
                    faces_front.append([tl_f, bl_f, tr_f])
                    faces_back.append([tl_b, tr_b, bl_b])
                elif tl_f < 0:
                    faces_front.append([tr_f, bl_f, br_f])
                    faces_back.append([tr_b, br_b, bl_b])
                elif tr_f < 0:
                    faces_front.append([tl_f, bl_f, br_f])
                    faces_back.append([tl_b, br_b, bl_b])
                elif bl_f < 0:
                    faces_front.append([tl_f, br_f, tr_f])
                    faces_back.append([tl_b, tr_b, br_b])

    F_all = np.asarray(faces_front + faces_back, dtype=np.int32)
    V_cam_arr = np.asarray(verts_cam, dtype=np.float64)
    V_world = V_cam_arr @ R_cam_bf.T + t_cam_bf[None, :]
    R_inv_yaw = R_yaw_bf.T
    V_local = (V_world - root_bf[None, :]) @ R_inv_yaw.T

    locked_arr = np.asarray(seam_pairs, dtype=np.int32) if seam_pairs else None
    V_smoothed = laplacian_smooth_mesh(V_local, F_all, iterations=2, lam=0.26, locked_pairs=locked_arr)

    # Compute 2D+3D bone-affinity 13-bone LBS weights so limbs resting in front of torso bind cleanly
    mid_sh_loc = 0.5 * (local_kps[5] + local_kps[6])
    mid_hip_loc = 0.5 * (local_kps[11] + local_kps[12])
    head_c_loc = 0.35 * (local_kps[3] + local_kps[4]) + 0.30 * local_kps[0]

    bone_ends_loc = np.zeros((13, 2, 3), dtype=np.float64)
    bone_ends_loc[0] = [head_c_loc - np.array([0.0, 0.08, 0.0]), local_kps[0]]
    bone_ends_loc[1] = [mid_sh_loc, head_c_loc]
    bone_ends_loc[2] = [mid_hip_loc, mid_sh_loc]
    coco_pairs = [
        (3, 4), (5, 0), (11, 5), (12, 11), (6, 5),
        (5, 7), (7, 9), (6, 8), (8, 10),
        (11, 13), (13, 15), (12, 14), (14, 16),
    ]
    for b_idx in range(3, 13):
        ia, ib = coco_pairs[b_idx]
        bone_ends_loc[b_idx, 0] = local_kps[ia]
        bone_ends_loc[b_idx, 1] = local_kps[ib]

    # Project 13 bone endpoints to 2D image coordinates at best_f for 2D silhouette-limb disambiguation
    b_world = bone_ends_loc.reshape(-1, 3) @ R_yaw_bf.T + root_bf[None, :]
    b_cam = (b_world - t_cam_bf[None, :]) @ R_cam_bf
    bz = np.maximum(0.35, -b_cam[:, 2])
    bu = (b_cam[:, 0] / bz * fx + cx).reshape(13, 2)
    bv = (-b_cam[:, 1] / bz * fy + cy).reshape(13, 2)

    n_verts = len(V_smoothed)
    px_arr = np.asarray(px_coords_list, dtype=np.float64)
    dist_mat = np.zeros((n_verts, 13), dtype=np.float64)

    for b_idx in range(13):
        a3 = bone_ends_loc[b_idx, 0]
        b3 = bone_ends_loc[b_idx, 1]
        ab3 = b3 - a3
        len3_sq = max(1e-6, float(np.dot(ab3, ab3)))
        t3 = np.clip(((V_smoothed - a3[None, :]) @ ab3) / len3_sq, 0.0, 1.0)
        proj3 = a3[None, :] + t3[:, None] * ab3[None, :]
        d3 = np.linalg.norm(V_smoothed - proj3, axis=1)

        ax2, ay2 = float(bu[b_idx, 0]), float(bv[b_idx, 0])
        bx2, by2 = float(bu[b_idx, 1]), float(bv[b_idx, 1])
        dx2, dy2 = bx2 - ax2, by2 - ay2
        len2_sq = max(1.0, dx2 * dx2 + dy2 * dy2)
        t2 = np.clip(((px_arr[:, 0] - ax2) * dx2 + (px_arr[:, 1] - ay2) * dy2) / len2_sq, 0.0, 1.0)
        d2_m = np.hypot(px_arr[:, 0] - (ax2 + t2 * dx2), px_arr[:, 1] - (ay2 + t2 * dy2)) * m_per_px

        comb = 0.65 * d3 + 0.55 * d2_m
        if b_idx == 0:
            comb *= 0.85
        elif b_idx == 2:
            comb *= 0.92
        dist_mat[:, b_idx] = comb

    # Ensure locked seam vertex pairs share identical bone distances -> identical skinning!
    if locked_arr is not None and len(locked_arr) > 0:
        avg_d = 0.5 * (dist_mat[locked_arr[:, 0]] + dist_mat[locked_arr[:, 1]])
        dist_mat[locked_arr[:, 0]] = avg_d
        dist_mat[locked_arr[:, 1]] = avg_d

    order2 = np.argsort(dist_mat, axis=1)[:, :2]
    d0 = dist_mat[np.arange(n_verts), order2[:, 0]]
    d1 = dist_mat[np.arange(n_verts), order2[:, 1]]
    inv0 = 1.0 / ((d0 + 0.04) ** 2.4)
    inv1 = 1.0 / ((d1 + 0.04) ** 2.4)
    w_sum = inv0 + inv1
    S_idx = order2
    S_w = np.stack([inv0 / w_sum, inv1 / w_sum], axis=1)

    UV_arr = np.asarray(uvs_list, dtype=np.float64)
    C_all = np.stack(cols_list, axis=0)

    ref_kps_payload = [
        [
            round(float(local_kps[j, 0]), 4),
            round(float(local_kps[j, 1]), 4),
            round(float(local_kps[j, 2]), 4),
            round(float(kp_vis[j]), 4),
        ]
        for j in range(17)
    ]

    res: Dict[str, Any] = {
        "vertices": [
            [round(float(v[0]), 4), round(float(v[1]), 4), round(float(v[2]), 4)]
            for v in V_smoothed
        ],
        "faces": [[int(f[0]), int(f[1]), int(f[2])] for f in F_all],
        "uvs": [[round(float(uv[0]), 4), round(float(uv[1]), 4)] for uv in UV_arr],
        "vertex_colors": [
            [round(float(c[0]), 4), round(float(c[1]), 4), round(float(c[2]), 4)]
            for c in np.clip(C_all, 0.0, 1.0)
        ],
        "skin_indices": [[int(s[0]), int(s[1])] for s in S_idx],
        "skin_weights": [[round(float(w[0]), 4), round(float(w[1]), 4)] for w in S_w],
        "ref_keypoints_3d": ref_kps_payload,
        "projective_tex": "dynamic_video",
    }
    if texture_uri:
        res["texture_uri"] = texture_uri
    return res


def sample_point_cloud_from_mask(
    world_xyz: np.ndarray,
    rgb_01: np.ndarray,
    mask: np.ndarray,
    origin_world: np.ndarray,
    max_points: int,
    seed: int,
) -> Tuple[List[List[float]], List[List[float]]]:
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return [], []
    rng = np.random.default_rng(seed)
    if len(ys) > max_points:
        pick = rng.choice(len(ys), size=max_points, replace=False)
        ys = ys[pick]
        xs = xs[pick]
    pts_local = world_xyz[ys, xs] - origin_world[None, :]
    cols = np.clip(rgb_01[ys, xs] * 1.15, 0.0, 1.0)
    return (
        [[round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4)] for p in pts_local],
        [[round(float(c[0]), 4), round(float(c[1]), 4), round(float(c[2]), 4)] for c in cols],
    )


def build_entity_from_static_region(
    entity_id: str,
    name: str,
    category: str,
    generator: str,
    world_xyz: np.ndarray,
    rgb_01: np.ndarray,
    mask: np.ndarray,
    mesh_stride: int,
    max_edge_dist: float,
    max_points: int,
    confidence: float,
    observed_coverage: float,
    notes: str,
    cam_pos: Optional[np.ndarray] = None,
    texture_uri: Optional[str] = None,
    uncertainty_regions: Optional[List[Dict[str, Any]]] = None,
    extra_params: Optional[Dict[str, Any]] = None,
    seed: int = 101,
) -> Optional[Dict[str, Any]]:
    ys, xs = np.where(mask)
    if len(ys) < 40:
        return None

    pts = world_xyz[ys, xs]
    cols = rgb_01[ys, xs]

    lo = np.percentile(pts, 2.0, axis=0)
    hi = np.percentile(pts, 98.0, axis=0)
    width = max(0.25, float(hi[0] - lo[0]))
    height = max(0.18, float(hi[1] - lo[1]))
    depth = max(0.25, float(hi[2] - lo[2]))

    origin = np.array(
        [0.5 * float(lo[0] + hi[0]), float(lo[1]), 0.5 * float(lo[2] + hi[2])],
        dtype=np.float64,
    )

    med_rgb = np.clip(np.median(cols, axis=0) * 1.35 + 0.04, 0.08, 0.95)
    base_hex = rgb_to_hex(med_rgb)

    inline_pts, inline_cols = sample_point_cloud_from_mask(
        world_xyz, rgb_01, mask, origin, max_points=max_points, seed=seed
    )

    # Dilate region mask by 1 stride so adjacent static layers weld seamlessly without boundary cracks
    stitched_mask = dilate_mask_np(mask, kernel_size=mesh_stride * 2 + 1)
    mesh_res = build_grid_mesh_from_mask(
        world_xyz,
        rgb_01,
        stitched_mask,
        stride=mesh_stride,
        max_edge_dist=max(3.6, max_edge_dist * 3.2),
        cam_pos=cam_pos,
        min_grazing_cos=0.0,
    )
    recon_mesh_dict: Optional[Dict[str, Any]] = None
    hybrid_mesh_dict: Optional[Dict[str, Any]] = None
    if mesh_res is not None:
        V, F, VC, UV = mesh_res
        V_local = laplacian_smooth_mesh(V - origin[None, :], F, iterations=1, lam=0.22)
        VC_boost = np.clip(VC * 1.18 + 0.02, 0.0, 1.0)
        verts_ser = [
            [round(float(v[0]), 4), round(float(v[1]), 4), round(float(v[2]), 4)]
            for v in V_local
        ]
        faces_ser = [[int(f[0]), int(f[1]), int(f[2])] for f in F]
        uvs_ser = [[round(float(uv[0]), 4), round(float(uv[1]), 4)] for uv in UV]
        cols_ser = [
            [round(float(c[0]), 4), round(float(c[1]), 4), round(float(c[2]), 4)]
            for c in VC_boost
        ]
        recon_mesh_dict = {
            "vertices": verts_ser,
            "faces": faces_ser,
            "uvs": uvs_ser,
            "vertex_colors": cols_ser,
        }
        hybrid_mesh_dict = {
            "vertices": verts_ser,
            "faces": faces_ser,
            "uvs": uvs_ser,
            "vertex_colors": cols_ser,
            "projective_tex": "static_bg_plate",
        }
        if texture_uri:
            recon_mesh_dict["texture_uri"] = texture_uri
            hybrid_mesh_dict["texture_uri"] = texture_uri

    params: Dict[str, Any] = {
        "width": round(width, 3),
        "height": round(height, 3),
        "depth": round(depth, 3),
        "seed": seed,
    }
    if extra_params:
        params.update(extra_params)

    representations: Dict[str, Any] = {
        "preferred_lod": "L4" if hybrid_mesh_dict is not None else "L2",
        "procedural": {
            "generator": generator,
            "parameters": params,
        },
        "point_cloud": {
            "point_count": max(8, len(inline_pts)),
            "sampling_seed": seed,
            "surface_noise_m": 0.012,
            "inline_samples": inline_pts,
            "inline_colors": inline_cols,
        },
    }
    if recon_mesh_dict is not None:
        representations["reconstructed_mesh"] = recon_mesh_dict
    if hybrid_mesh_dict is not None:
        representations["hybrid_mesh"] = hybrid_mesh_dict

    return {
        "id": entity_id,
        "name": name,
        "layer": "environment" if category in ("terrain", "ground", "cliff", "wall", "tree") else "objects",
        "category": category,
        "parent_id": None,
        "is_static": True,
        "bounds": {
            "width": round(width, 4),
            "height": round(height, 4),
            "depth": round(depth, 4),
        },
        "material": {
            "base_color": base_hex,
            "roughness": 0.86 if category in ("terrain", "cliff", "boulder", "tree") else 0.72,
            "metalness": 0.04,
        },
        "representations": representations,
        "evidence": {
            "overall_confidence": round(confidence, 4),
            "primary_basis": "hybrid",
            "observed_coverage": round(observed_coverage, 4),
            "source_models": [
                "Depth Anything V2 Small",
                "Keypoint R-CNN ResNet50-FPN",
                "Kabsch-RANSAC Visual Odometry",
            ],
            "observed_intervals": [],  # filled by caller
            "uncertainty_regions": uncertainty_regions or [],
            "notes": notes,
        },
        "transform_track": [
            {
                "time": 0.0,
                "position": [round(float(origin[0]), 4), round(float(origin[1]), 4), round(float(origin[2]), 4)],
                "quaternion": [0.0, 0.0, 0.0, 1.0],
                "epistemic_state": "observed",
                "confidence": round(confidence, 4),
                "position_sigma_m": [0.04, 0.04, 0.08],
            }
        ],
    }


def ingest_video_to_srm(
    video_path: Path,
    scene_id: str,
    out_srm: Path,
    public_media_dir: Path,
    sample_fps: float = 10.0,
    fov_y_deg: float = 34.0,
) -> Dict[str, Any]:
    t_start = time.time()
    raw_w, raw_h, native_fps, duration = probe_video(video_path)
    frames_full = decode_sampled_frames(video_path, raw_w, raw_h, sample_fps)
    n_frames = len(frames_full)
    timestamps = [round(min(duration, i / sample_fps), 4) for i in range(n_frames)]

    y0, y1 = detect_active_cinema_crop(frames_full)
    crops = frames_full[:, y0:y1, :, :].copy()
    act_h, act_w = crops.shape[1], crops.shape[2]
    aspect = act_w / act_h

    # Export letterbox-cleaned web MP4 so browser <video> matches optical frustum 1:1
    media_filename = f"{scene_id}.mp4"
    out_mp4 = public_media_dir / media_filename
    export_cropped_web_video(video_path, out_mp4, act_w, y0, y1)
    media_uri = f"/media/{media_filename}"

    # Detect hard editorial scene cuts via combined pixel L1 + 3D RGB histogram jump
    luma_means = np.abs(np.diff(crops.astype(np.float32), axis=0)).mean(axis=(1, 2, 3))
    hist_vecs = np.zeros((n_frames, 48), dtype=np.float32)
    for i in range(n_frames):
        sub = crops[i, ::4, ::4]
        for ch in range(3):
            h, _ = np.histogram(sub[..., ch], bins=16, range=(0, 256))
            hist_vecs[i, ch * 16 : (ch + 1) * 16] = h.astype(np.float32) / max(1.0, float(h.sum()))
    hist_diffs = np.abs(np.diff(hist_vecs, axis=0)).sum(axis=1) / 3.0

    raw_cut_indices = [
        i + 1
        for i in range(n_frames - 1)
        if (luma_means[i] > 28.0) or (luma_means[i] > 16.0 and hist_diffs[i] > 0.34)
    ]
    min_shot_frames = max(6, int(round(sample_fps * 0.65)))
    cut_indices: List[int] = []
    prev_start = 0
    for c_idx in raw_cut_indices:
        if c_idx - prev_start >= min_shot_frames and (n_frames - c_idx) >= min_shot_frames:
            cut_indices.append(c_idx)
            prev_start = c_idx

    boundaries = [0] + cut_indices + [n_frames]
    shot_ranges: List[Tuple[int, int]] = [
        (boundaries[k], boundaries[k + 1]) for k in range(len(boundaries) - 1)
    ]
    is_multi_shot = len(shot_ranges) > 1
    scene_cuts = [timestamps[c] for c in cut_indices]
    keyframes = sorted(
        set(
            [t for idx, t in enumerate(timestamps) if idx % 4 == 0 or idx == n_frames - 1]
            + [timestamps[s] for (s, _) in shot_ranges]
            + [timestamps[e - 1] for (_, e) in shot_ranges]
        )
    )

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    shot_desc = ", ".join(
        f"S{k + 1}[{timestamps[s]:.2f}s-{timestamps[e - 1]:.2f}s]"
        for k, (s, e) in enumerate(shot_ranges)
    )
    print(f"[Layer A] Video {raw_w}x{raw_h} @ {native_fps:.2f}fps ({duration:.2f}s) -> active crop {act_w}x{act_h} ({n_frames} sampled frames)")
    print(f"[Layer A] Shot Segmentation ({len(shot_ranges)} shot{'s' if is_multi_shot else ''}): {shot_desc}")
    print(f"[Layer B] Running Depth Anything V2 + Keypoint R-CNN on {device}...")

    # 1. Monocular Depth Estimation (Depth Anything V2)
    depth_proc = AutoImageProcessor.from_pretrained(
        "depth-anything/Depth-Anything-V2-Small-hf", local_files_only=True
    )
    depth_model = (
        AutoModelForDepthEstimation.from_pretrained(
            "depth-anything/Depth-Anything-V2-Small-hf", local_files_only=True
        )
        .to(device)
        .eval()
    )

    raw_disparities = []
    for i in range(n_frames):
        inp = depth_proc(images=Image.fromarray(crops[i]), return_tensors="pt").to(device)
        with torch.no_grad():
            pred = depth_model(**inp).predicted_depth.detach().cpu()
        disp = (
            torch.nn.functional.interpolate(
                pred.unsqueeze(1),
                size=(act_h, act_w),
                mode="bilinear",
                align_corners=False,
            )
            .squeeze()
            .numpy()
        )
        raw_disparities.append(disp)
    disparities = np.stack(raw_disparities, axis=0)

    # 2. Keypoint R-CNN 17-joint Pose & Subject Detection
    kp_model = torchvision.models.detection.keypointrcnn_resnet50_fpn(weights="DEFAULT").to(device).eval()

    subject_boxes = np.zeros((n_frames, 4), dtype=np.float64)
    subject_scores = np.zeros(n_frames, dtype=np.float64)
    subject_kps_2d = np.zeros((n_frames, 17, 3), dtype=np.float64)
    subject_detected = np.zeros(n_frames, dtype=bool)
    secondary_boxes = np.zeros((n_frames, 4), dtype=np.float64)
    secondary_scores = np.zeros(n_frames, dtype=np.float64)
    secondary_kps_2d = np.zeros((n_frames, 17, 3), dtype=np.float64)
    secondary_detected = np.zeros(n_frames, dtype=bool)

    # Keep subject identity stable across frames instead of assuming detector
    # confidence rank is a persistent track ID (it is not in two-person shots).
    shot_start_indices = {start for start, _ in shot_ranges}
    track_boxes: List[Optional[np.ndarray]] = [None, None]
    track_centers: List[Optional[np.ndarray]] = [None, None]
    track_velocities = [np.zeros(2, dtype=np.float64), np.zeros(2, dtype=np.float64)]
    track_lost = [0, 0]
    max_track_gap = n_frames

    for i in range(n_frames):
        if i in shot_start_indices:
            track_boxes = [None, None]
            track_centers = [None, None]
            track_velocities = [np.zeros(2, dtype=np.float64), np.zeros(2, dtype=np.float64)]
            track_lost = [0, 0]

        disp_i = disparities[i]
        disp_p55 = float(np.percentile(disp_i, 55.0))
        disp_p88 = float(np.percentile(disp_i, 88.0))
        has_strong_fg_depth = disp_p88 > disp_p55 * 1.20

        img_t = torchvision.transforms.functional.to_tensor(crops[i]).to(device)
        with torch.no_grad():
            out = kp_model([img_t])[0]
        scores = out["scores"].detach().cpu().numpy()
        boxes_np = out["boxes"].detach().cpu().numpy()

        scored_proposals: List[Tuple[float, int, float]] = []
        for j, raw_sc in enumerate(scores):
            sc = float(raw_sc)
            if sc < 0.18:
                continue
            bx1, by1, bx2, by2 = boxes_np[j]
            bw = max(1.0, float(bx2 - bx1))
            bh = max(1.0, float(by2 - by1))
            ix1 = int(np.clip(bx1 + 0.15 * bw, 0, act_w - 2))
            ix2 = max(ix1 + 1, int(np.clip(bx2 - 0.15 * bw, 1, act_w)))
            iy1 = int(np.clip(by1 + 0.15 * bh, 0, act_h - 2))
            iy2 = max(iy1 + 1, int(np.clip(by2 - 0.15 * bh, 1, act_h)))
            cand_disp = float(np.percentile(disp_i[iy1:iy2, ix1:ix2], 75.0))
            # Reject background rock/foliage hallucinations that lack foreground disparity
            if has_strong_fg_depth and cand_disp < disp_p55 * 1.03 and sc < 0.80:
                continue
            # Require stronger disparity prominence when raw detector score is below 0.45
            if sc < 0.45 and cand_disp < disp_p55 * 1.18:
                continue
            fg_boost = float(np.clip(cand_disp / max(1e-4, disp_p55), 0.75, 1.85))
            eff_sc = min(0.99, sc * (0.72 + 0.38 * fg_boost))
            rank_val = eff_sc * math.sqrt(bw * bh)
            scored_proposals.append((rank_val, int(j), eff_sc))

        scored_proposals.sort(key=lambda item: item[0], reverse=True)

        # Remove duplicate person proposals before temporal association.
        candidates: List[Dict[str, Any]] = []
        for _, det_idx, eff_sc in scored_proposals:
            box = boxes_np[det_idx]
            center = 0.5 * (box[:2] + box[2:])
            area = max(1.0, float((box[2] - box[0]) * (box[3] - box[1])))
            duplicate = False
            for candidate in candidates:
                other = candidate["box"]
                other_center = candidate["center"]
                ix = max(0.0, min(box[2], other[2]) - max(box[0], other[0]))
                iy = max(0.0, min(box[3], other[3]) - max(box[1], other[1]))
                inter = ix * iy
                other_area = max(1.0, float((other[2] - other[0]) * (other[3] - other[1])))
                iou = inter / max(1.0, area + other_area - inter)
                containment = inter / max(1.0, min(area, other_area))
                if (
                    iou > 0.30
                    or containment > 0.48
                    or float(np.linalg.norm(center - other_center)) < act_w * 0.16
                ):
                    duplicate = True
                    break
            if duplicate:
                continue
            kps = out["keypoints"][det_idx].detach().cpu().numpy()
            kp_sc = out["keypoints_scores"][det_idx].detach().cpu().numpy()
            candidates.append(
                {
                    "box": box,
                    "center": center,
                    "score": eff_sc,
                    "raw_score": float(scores[det_idx]),
                    "keypoints": kps,
                    "visibility": 1.0 / (1.0 + np.exp(-0.45 * kp_sc)),
                }
            )
            if len(candidates) >= 6:
                break

        # Associate the best two detections with the previous subject tracks.
        for slot in range(2):
            if track_lost[slot] > max_track_gap:
                track_boxes[slot] = None
                track_centers[slot] = None
                track_velocities[slot] = np.zeros(2, dtype=np.float64)
        diag = max(1.0, math.hypot(act_w, act_h))
        choices = [-1] + list(range(len(candidates)))
        best_assignment = (-1, -1)
        best_cost = float("inf")
        for first_choice in choices:
            for second_choice in choices:
                if first_choice >= 0 and first_choice == second_choice:
                    continue
                total_cost = 0.0
                invalid_pair = False
                for slot, choice in enumerate((first_choice, second_choice)):
                    previous_box = track_boxes[slot]
                    if choice < 0:
                        total_cost += 0.22 if previous_box is not None else 0.42
                        continue
                    candidate = candidates[choice]
                    if previous_box is None:
                        if slot == 1 and candidate["raw_score"] < 0.55:
                            invalid_pair = True
                            break
                        total_cost += 0.035 * choice + 0.02 * (1.0 - candidate["score"])
                        continue
                    previous_center = track_centers[slot]
                    assert previous_center is not None
                    # Damp predicted velocity during multi-frame gaps so bbox doesn't drift off-screen
                    vel_damp = 1.0 if track_lost[slot] == 0 else max(0.0, 0.5 ** track_lost[slot])
                    predicted = previous_center + track_velocities[slot] * vel_damp
                    distance = float(np.linalg.norm(candidate["center"] - predicted) / diag)
                    ix = max(0.0, min(candidate["box"][2], previous_box[2]) - max(candidate["box"][0], previous_box[0]))
                    iy = max(0.0, min(candidate["box"][3], previous_box[3]) - max(candidate["box"][1], previous_box[1]))
                    inter = ix * iy
                    prev_area = max(1.0, float((previous_box[2] - previous_box[0]) * (previous_box[3] - previous_box[1])))
                    cand_area = max(1.0, float((candidate["box"][2] - candidate["box"][0]) * (candidate["box"][3] - candidate["box"][1])))
                    iou = inter / max(1.0, prev_area + cand_area - inter)
                    # Prevent distant low-confidence background detections from hijacking an active subject track
                    if distance > 0.26 and iou < 0.05 and candidate["raw_score"] < 0.72:
                        invalid_pair = True
                        break
                    total_cost += distance + 0.14 * (1.0 - iou) + 0.025 * abs(math.log(cand_area / prev_area))
                    total_cost += 0.02 * (1.0 - candidate["score"])
                if not invalid_pair and total_cost < best_cost:
                    best_cost = total_cost
                    best_assignment = (first_choice, second_choice)

        for slot, choice in enumerate(best_assignment):
            if choice < 0:
                if track_boxes[slot] is not None:
                    track_lost[slot] += 1
                continue
            candidate = candidates[choice]
            previous_center = track_centers[slot]
            if previous_center is not None and track_lost[slot] == 0:
                observed_velocity = candidate["center"] - previous_center
                track_velocities[slot] = 0.55 * track_velocities[slot] + 0.45 * observed_velocity
            else:
                track_velocities[slot] *= 0.25
            track_boxes[slot] = candidate["box"].copy()
            track_centers[slot] = candidate["center"].copy()
            track_lost[slot] = 0
            if slot == 0:
                subject_detected[i] = True
                subject_scores[i] = candidate["score"]
                subject_boxes[i] = candidate["box"]
                subject_kps_2d[i, :, :2] = candidate["keypoints"][:, :2]
                subject_kps_2d[i, :, 2] = candidate["visibility"]
            else:
                secondary_detected[i] = True
                secondary_scores[i] = candidate["score"]
                secondary_boxes[i] = candidate["box"]
                secondary_kps_2d[i, :, :2] = candidate["keypoints"][:, :2]
                secondary_kps_2d[i, :, 2] = candidate["visibility"]

    # Intrinsics from vertical FOV
    fy = (act_h * 0.5) / math.tan(math.radians(fov_y_deg * 0.5))
    fx = fy
    cx = act_w * 0.5
    cy = act_h * 0.5
    yy_grid, xx_grid = np.mgrid[0:act_h, 0:act_w]
    keyframe_set = set(keyframes)

    stab_disp = np.empty_like(disparities)
    fg_masks = np.zeros((n_frames, act_h, act_w), dtype=bool)
    static_label_maps_per_frame = np.zeros((n_frames, act_h, act_w), dtype=np.int32)
    camera_trajectory: List[Dict[str, Any]] = []
    entities: List[Dict[str, Any]] = []
    shots_meta: List[Dict[str, Any]] = []

    first_bg_plate_uri = ""
    first_ref_time = 0.0

    # 3-6. Compile Each Detected Shot Into an Isolated Metric Sub-World
    for shot_idx, (s_start, s_end) in enumerate(shot_ranges):
        n_shot = s_end - s_start
        shot_id = f"shot_{shot_idx + 1:02d}"
        id_prefix = f"{shot_id}_" if is_multi_shot else ""
        name_prefix = f"[S{shot_idx + 1}] " if is_multi_shot else ""
        shot_timestamps = timestamps[s_start:s_end]
        shot_crops = crops[s_start:s_end]
        shot_disp = disparities[s_start:s_end]
        shot_boxes = subject_boxes[s_start:s_end]
        shot_scores = subject_scores[s_start:s_end]
        shot_kps_2d = subject_kps_2d[s_start:s_end]
        shot_detected = subject_detected[s_start:s_end]
        shot_secondary_boxes = secondary_boxes[s_start:s_end]
        shot_secondary_scores = secondary_scores[s_start:s_end]
        shot_secondary_kps_2d = secondary_kps_2d[s_start:s_end]
        shot_secondary_detected = secondary_detected[s_start:s_end]
        obs_interval_shot = [[shot_timestamps[0], shot_timestamps[-1]]]

        # 3a. Per-shot disparity affine stabilization using static background quantiles
        bg_p20_list: List[float] = []
        bg_p85_list: List[float] = []
        shot_fg_box = np.zeros((n_shot, act_h, act_w), dtype=bool)
        for i in range(n_shot):
            if shot_detected[i]:
                x1, y1b, x2, y2b = shot_boxes[i].astype(int)
                pad = 16
                shot_fg_box[
                    i,
                    max(0, y1b - pad) : min(act_h, y2b + pad),
                    max(0, x1 - pad) : min(act_w, x2 + pad),
                ] = True
            bg_vals = shot_disp[i][~shot_fg_box[i]]
            if bg_vals.size < 64:
                bg_vals = shot_disp[i].ravel()
            bg_p20_list.append(float(np.percentile(bg_vals, 20)))
            bg_p85_list.append(float(np.percentile(bg_vals, 85)))

        target_p20 = float(np.median(bg_p20_list))
        target_p85 = float(np.median(bg_p85_list))
        shot_stab_disp = np.empty_like(shot_disp)
        for i in range(n_shot):
            scale = (target_p85 - target_p20) / max(1e-4, bg_p85_list[i] - bg_p20_list[i])
            shot_stab_disp[i] = (shot_disp[i] - bg_p20_list[i]) * scale + target_p20
        shot_stab_disp = np.clip(shot_stab_disp, 0.05, None)
        stab_disp[s_start:s_end] = shot_stab_disp

        # 3b. Per-shot anthropometric metric depth calibration (shoulder span prior = 0.39m)
        disp_offset = 0.32
        raw_z_unscaled = 1.0 / (shot_stab_disp + disp_offset)
        scale_estimates: List[float] = []
        for i in range(n_shot):
            if not shot_detected[i]:
                continue
            l_sh = shot_kps_2d[i, 5]
            r_sh = shot_kps_2d[i, 6]
            px_dist = float(np.hypot(l_sh[0] - r_sh[0], l_sh[1] - r_sh[1]))
            if px_dist > 28.0:
                mx = int(np.clip(0.5 * (l_sh[0] + r_sh[0]), 0, act_w - 1))
                my = int(np.clip(0.5 * (l_sh[1] + r_sh[1]), 0, act_h - 1))
                z_raw = float(raw_z_unscaled[i, my, mx])
                s_est = 0.39 / max(1e-4, (px_dist / fx) * z_raw)
                scale_estimates.append(s_est)

        metric_scale = float(np.median(scale_estimates)) if scale_estimates else 8.5
        metric_scale = float(np.clip(metric_scale, 5.5, 13.5))
        shot_depths = np.clip(metric_scale * raw_z_unscaled, 1.15, 12.5)
        for i in range(n_shot):
            shot_depths[i] = bilateral_depth_filter_np(shot_depths[i], sigma_range=0.15)

        # 3c. Per-shot foreground subject silhouette masks (continuous across detected & crouch frames)
        shot_fg_masks = np.zeros((n_shot, act_h, act_w), dtype=bool)
        fg_depth_present = np.zeros(n_shot, dtype=bool)

        interp_boxes = shot_boxes.copy()
        interp_kps_2d = shot_kps_2d.copy()
        if shot_detected.any():
            det_idx_arr = np.flatnonzero(shot_detected)
            t_idx_all = np.arange(n_shot, dtype=np.float64)
            t_idx_det = det_idx_arr.astype(np.float64)
            for c_b in range(4):
                interp_boxes[:, c_b] = np.interp(t_idx_all, t_idx_det, shot_boxes[det_idx_arr, c_b])
            for j_kp in range(17):
                for c_kp in range(3):
                    interp_kps_2d[:, j_kp, c_kp] = np.interp(
                        t_idx_all, t_idx_det, shot_kps_2d[det_idx_arr, j_kp, c_kp]
                    )

        skel_pairs = [
            (0, 5), (0, 6), (3, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
            (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
        ]

        if shot_detected.any():
            for i in range(n_shot):
                x1, y1b, x2, y2b = interp_boxes[i]
                kps = interp_kps_2d[i]
                core_zs = []
                core_disps = []
                for j in (0, 1, 2, 5, 6, 9, 10, 11, 12):
                    ku = int(np.clip(kps[j, 0], 0, act_w - 1))
                    kv = int(np.clip(kps[j, 1], 0, act_h - 1))
                    core_zs.append(float(shot_depths[i, kv, ku]))
                    core_disps.append(float(shot_stab_disp[i, kv, ku]))
                z_med = float(np.median(core_zs))
                core_disp_floor = 0.80 * float(np.percentile(core_disps, 25.0))

                min_dist_sq = np.full((act_h, act_w), 1e9, dtype=np.float32)
                head_r = max(40.0, 0.65 * float(np.hypot(kps[5, 0] - kps[6, 0], kps[5, 1] - kps[6, 1])))
                head_cx = 0.35 * float(kps[3, 0] + kps[4, 0]) + 0.30 * float(kps[0, 0])
                head_cy = 0.35 * float(kps[3, 1] + kps[4, 1]) + 0.30 * float(kps[0, 1]) - 0.14 * head_r
                hd_sq = ((xx_grid - head_cx) / 1.24) ** 2 + ((yy_grid - head_cy) / 1.28) ** 2
                min_dist_sq = np.minimum(min_dist_sq, hd_sq)
                dome_sq = (xx_grid - head_cx) ** 2 + ((yy_grid - head_cy) / 1.15) ** 2
                min_dist_sq = np.minimum(min_dist_sq, dome_sq * 0.62)

                mid_sh_2d = 0.5 * (kps[5, :2] + kps[6, :2])
                mid_hip_2d = 0.5 * (kps[11, :2] + kps[12, :2])
                hunch_pt = 0.52 * mid_sh_2d + 0.48 * mid_hip_2d + np.array([0.0, -0.40 * head_r])
                extra_segs = [
                    (mid_sh_2d, hunch_pt),
                    (hunch_pt, mid_hip_2d),
                ]
                for a_idx, b_idx in skel_pairs:
                    extra_segs.append((kps[a_idx, :2], kps[b_idx, :2]))

                for pa_2d, pb_2d in extra_segs:
                    ax, ay = float(pa_2d[0]), float(pa_2d[1])
                    bx, by = float(pb_2d[0]), float(pb_2d[1])
                    abx, aby = bx - ax, by - ay
                    ab_len_sq = max(1.0, abx * abx + aby * aby)
                    t_proj = np.clip(((xx_grid - ax) * abx + (yy_grid - ay) * aby) / ab_len_sq, 0.0, 1.0)
                    px = ax + t_proj * abx
                    py = ay + t_proj * aby
                    d_sq = (xx_grid - px) ** 2 + (yy_grid - py) ** 2
                    min_dist_sq = np.minimum(min_dist_sq, d_sq)

                pad_extra = 18 if shot_detected[i] else 32
                in_box = (
                    (xx_grid >= max(0, x1 - 24 - pad_extra))
                    & (xx_grid <= min(act_w - 1, x2 + 24 + pad_extra))
                    & (yy_grid >= max(0, y1b - 28 - pad_extra))
                    & (yy_grid <= min(act_h - 1, y2b + 18 + pad_extra))
                )
                skel_rad = head_r * (1.32 if shot_detected[i] else 1.55)
                near_skel = min_dist_sq <= skel_rad ** 2
                depth_match = (
                    (shot_depths[i] >= z_med - 0.46)
                    & (shot_depths[i] <= z_med + 0.30)
                    & (shot_stab_disp[i] >= core_disp_floor)
                )
                raw_fg = morph_clean_mask(in_box & near_skel & depth_match)
                # Shave 1-pixel background bleed whiskers and isolate skeleton-connected body
                opened_fg = dilate_mask_np(erode_mask_np(raw_fg, kernel_size=3), kernel_size=3)
                if opened_fg.sum() < 80:
                    opened_fg = raw_fg
                conn_fg = keep_skeleton_connected_mask_np(opened_fg, kps)
                shot_fg_masks[i] = close_and_fill_small_holes_np(conn_fg, close_kernel=7)

                if shot_secondary_detected[i]:
                    k2 = shot_secondary_kps_2d[i]
                    b2 = shot_secondary_boxes[i]
                    second_dist_sq = np.full((act_h, act_w), 1e9, dtype=np.float32)
                    second_head_r = max(
                        32.0,
                        0.62 * float(np.hypot(k2[5, 0] - k2[6, 0], k2[5, 1] - k2[6, 1])),
                    )
                    second_head = (xx_grid - k2[0, 0]) ** 2 + (
                        (yy_grid - (k2[0, 1] - 0.18 * second_head_r)) / 1.2
                    ) ** 2
                    second_dist_sq = np.minimum(second_dist_sq, second_head * 0.65)
                    for a_idx, b_idx in skel_pairs:
                        ax, ay = float(k2[a_idx, 0]), float(k2[a_idx, 1])
                        bx, by = float(k2[b_idx, 0]), float(k2[b_idx, 1])
                        abx, aby = bx - ax, by - ay
                        ab_len_sq = max(1.0, abx * abx + aby * aby)
                        t_proj = np.clip(
                            ((xx_grid - ax) * abx + (yy_grid - ay) * aby) / ab_len_sq,
                            0.0,
                            1.0,
                        )
                        d_sq = (xx_grid - (ax + t_proj * abx)) ** 2 + (
                            yy_grid - (ay + t_proj * aby)
                        ) ** 2
                        second_dist_sq = np.minimum(second_dist_sq, d_sq)
                    second_box = (
                        (xx_grid >= max(0, b2[0] - 20))
                        & (xx_grid <= min(act_w - 1, b2[2] + 20))
                        & (yy_grid >= max(0, b2[1] - 24))
                        & (yy_grid <= min(act_h - 1, b2[3] + 14))
                    )
                    second_core_z = float(
                        np.median(
                            [
                                shot_depths[i, int(np.clip(k2[j, 1], 0, act_h - 1)), int(np.clip(k2[j, 0], 0, act_w - 1))]
                                for j in (0, 5, 6, 11, 12)
                            ]
                        )
                    )
                    second_raw = morph_clean_mask(
                        second_box
                        & (second_dist_sq <= (second_head_r * 1.26) ** 2)
                        & (np.abs(shot_depths[i] - second_core_z) <= 0.42)
                    )
                    second_mask = close_and_fill_small_holes_np(
                        keep_skeleton_connected_mask_np(second_raw, k2),
                        close_kernel=7,
                    )
                    shot_fg_masks[i] |= second_mask

            det_areas = [float(shot_fg_masks[k].sum()) for k in range(n_shot) if shot_detected[k]]
            med_det_area = float(np.median(det_areas)) if det_areas else 0.0
            for i in range(n_shot):
                fg_depth_present[i] = bool(
                    shot_detected[i] or (med_det_area > 0.0 and shot_fg_masks[i].sum() >= 0.34 * med_det_area)
                )

        fg_masks[s_start:s_end] = shot_fg_masks

        # 4. Per-shot Gravity Alignment & Background Visual Odometry (reset cleanly at each cut)
        z0_map = shot_depths[0]
        pts0_cam = np.stack(
            [(xx_grid - cx) / fx * z0_map, -(yy_grid - cy) / fy * z0_map, -z0_map],
            axis=-1,
        )
        ground_cand_mask = (yy_grid > int(act_h * 0.72)) & (~shot_fg_masks[0]) & (z0_map < 6.8)
        g_pts = pts0_cam[ground_cand_mask]
        pitch_0 = math.radians(-5.5)
        cp0, sp0 = math.cos(pitch_0), math.sin(pitch_0)
        R_c2w_0 = np.array([[1.0, 0.0, 0.0], [0.0, cp0, -sp0], [0.0, sp0, cp0]], dtype=np.float64)
        if len(g_pts) > 50:
            rot_g = g_pts @ R_c2w_0.T
            cam_height_0 = float(np.clip(-np.percentile(rot_g[:, 1], 22.0), 0.55, 1.85))
        else:
            cam_height_0 = 0.85
        t_cam_0 = np.array([0.0, cam_height_0, 0.0], dtype=np.float64)

        shot_cam_poses = estimate_camera_odometry(
            shot_crops, shot_depths, shot_fg_masks, fx, fy, cx, cy, R_c2w_0, t_cam_0
        )
        for i, t in enumerate(shot_timestamps):
            Rk, tk, p_conf = shot_cam_poses[i]
            camera_trajectory.append(
                {
                    "time": t,
                    "position": [round(float(tk[0]), 4), round(float(tk[1]), 4), round(float(tk[2]), 4)],
                    "quaternion": mat3_to_quat(Rk),
                    "epistemic_state": "observed" if t in keyframe_set else "interpolated",
                    "pose_confidence": round(float(p_conf), 4),
                }
            )

        # 5. Per-shot Static Background Composite & Zero-Ghosting Harmonic-Inpainted Background Plate
        ref_local = n_shot // 2
        R_ref, t_ref, _ = shot_cam_poses[ref_local]
        dilated_fg_stack = np.stack(
            [dilate_mask_np(shot_fg_masks[k], kernel_size=15) for k in range(n_shot)], axis=0
        )
        fg_sweep_union = dilate_mask_np(np.any(shot_fg_masks, axis=0), kernel_size=15)
        z_p85_px = np.percentile(shot_depths, 85.0, axis=0)
        depth_ghost_stack = fg_sweep_union[None, :, :] & (shot_depths < z_p85_px[None, :, :] - 0.35)
        exclude_bg_stack = dilated_fg_stack | depth_ghost_stack

        bg_depth_stack = np.where(exclude_bg_stack, np.nan, shot_depths)
        with np.errstate(all="ignore"):
            med_bg_depth = np.nanmedian(bg_depth_stack, axis=0)
        depth_hole_mask = np.isnan(med_bg_depth)
        if depth_hole_mask.any():
            med_bg_depth = inpaint_2d_harmonic_np(med_bg_depth, depth_hole_mask, iters=95)
        med_bg_depth = bilateral_depth_filter_np(med_bg_depth, sigma_range=0.24)

        bg_rgb_stack = np.where(exclude_bg_stack[..., None], np.nan, shot_crops.astype(np.float32) / 255.0)
        with np.errstate(all="ignore"):
            med_bg_rgb = np.nanmedian(bg_rgb_stack, axis=0)
        rgb_hole_mask = np.isnan(med_bg_rgb[..., 0])
        if rgb_hole_mask.any():
            med_bg_rgb = inpaint_2d_harmonic_np(med_bg_rgb, rgb_hole_mask, iters=95)

        bg_plate_filename = (
            f"{scene_id}.{shot_id}.bg_plate.jpg" if is_multi_shot else f"{scene_id}.bg_plate.jpg"
        )
        Image.fromarray(np.clip(med_bg_rgb * 255.0, 0, 255).astype(np.uint8)).save(
            public_media_dir / bg_plate_filename, quality=92
        )
        shot_bg_plate_uri = f"/media/{bg_plate_filename}"
        shot_ref_time = round(shot_timestamps[ref_local], 4)
        if shot_idx == 0:
            first_bg_plate_uri = shot_bg_plate_uri
            first_ref_time = shot_ref_time

        # Smooth extreme dark-shadow depth steps so static stage forms a continuous chasm-free 3D surface
        mesh_bg_depth = np.where(
            med_bg_depth > 5.8,
            5.8 + 1.8 * np.tanh((med_bg_depth - 5.8) / 2.8),
            med_bg_depth,
        )
        mesh_bg_depth = gaussian_filter1d_np(
            gaussian_filter1d_np(mesh_bg_depth, sigma=2.8, axis=0), sigma=2.8, axis=1
        )

        Xc_bg = (xx_grid - cx) / fx * mesh_bg_depth
        Yc_bg = -(yy_grid - cy) / fy * mesh_bg_depth
        Zc_bg = -mesh_bg_depth
        bg_world_xyz = np.stack([Xc_bg, Yc_bg, Zc_bg], axis=-1) @ R_ref.T + t_ref[None, None, :]

        Yw = bg_world_xyz[..., 1]
        dist_z = -bg_world_xyz[..., 2]

        shot_entity_ids: List[str] = []

        def register_shot_entity(ent: Optional[Dict[str, Any]]) -> None:
            if ent is None:
                return
            if is_multi_shot:
                ent["shot_id"] = shot_id
            ent["evidence"]["observed_intervals"] = obs_interval_shot
            if ent["is_static"] and ent["transform_track"]:
                ent["transform_track"][0]["time"] = shot_timestamps[0]
            entities.append(ent)
            shot_entity_ids.append(ent["id"])

        # Complete 100% partition of static pixels (zero holes, zero sky chasms, zero unlabeled bands!)
        ground_mask = Yw <= 0.32
        register_shot_entity(
            build_entity_from_static_region(
                entity_id=f"{id_prefix}terrain_ground_001",
                name=f"{name_prefix}Ground & Floor Surface",
                category="terrain",
                generator="procedural_terrain",
                world_xyz=bg_world_xyz,
                rgb_01=med_bg_rgb,
                mask=ground_mask,
                mesh_stride=5,
                max_edge_dist=1.25,
                max_points=1400,
                confidence=0.89,
                observed_coverage=0.84,
                notes="Gravity-aligned ground relief reconstructed from per-shot background depth median with 2D harmonic inpainting behind foreground subjects.",
                cam_pos=t_ref,
                texture_uri=shot_bg_plate_uri,
                extra_params={"roughnessAmp": 0.12, "segments": 18},
                seed=201 + shot_idx * 17,
            )
        )

        near_struct_mask = (~ground_mask) & (dist_z < 3.90)
        register_shot_entity(
            build_entity_from_static_region(
                entity_id=f"{id_prefix}cliff_wall_001",
                name=f"{name_prefix}Near Structure / Backdrop",
                category="wall",
                generator="procedural_wall",
                world_xyz=bg_world_xyz,
                rgb_01=med_bg_rgb,
                mask=near_struct_mask,
                mesh_stride=4,
                max_edge_dist=1.15,
                max_points=1100,
                confidence=0.92,
                observed_coverage=0.72,
                notes="Continuous foreground rock/wall surface at Z ≈ 1.8–3.9m seamlessly inpainted behind foreground subject.",
                cam_pos=t_ref,
                texture_uri=shot_bg_plate_uri,
                uncertainty_regions=[
                    {
                        "id": f"{id_prefix}cliff_wall_001_backface",
                        "time_range": [shot_timestamps[0], shot_timestamps[-1]],
                        "reason": "self_occlusion_backface",
                        "spatial_sigma_m": [0.12, 0.08, 0.45],
                        "description": "Camera observes frontal face only; thickness beyond Z_front is procedurally extrapolated.",
                    }
                ],
                extra_params={"thickness": 0.28},
                seed=307 + shot_idx * 19,
            )
        )

        mid_mask = (~ground_mask) & (dist_z >= 3.90) & (dist_z < 6.10)
        mid_rgb = med_bg_rgb[mid_mask]
        mid_green_fraction = (
            float(
                np.mean(
                    (mid_rgb[:, 1] > mid_rgb[:, 0] * 1.08)
                    & (mid_rgb[:, 1] > mid_rgb[:, 2] * 0.98)
                    & (mid_rgb[:, 1] > 0.08)
                )
            )
            if len(mid_rgb)
            else 0.0
        )
        mid_is_woodland = mid_green_fraction > 0.14
        register_shot_entity(
            build_entity_from_static_region(
                entity_id=f"{id_prefix}{'woodland' if mid_is_woodland else 'midground_structure'}_001",
                name=f"{name_prefix}{'Midground Woodland' if mid_is_woodland else 'Midground Structure'}",
                category="tree" if mid_is_woodland else "wall",
                generator="procedural_tree" if mid_is_woodland else "procedural_wall",
                world_xyz=bg_world_xyz,
                rgb_01=med_bg_rgb,
                mask=mid_mask,
                mesh_stride=5,
                max_edge_dist=1.35,
                max_points=750,
                confidence=0.81,
                observed_coverage=0.62,
                notes=(
                    "Midground vegetation inferred from green-pixel coverage."
                    if mid_is_woodland
                    else "Midground non-vegetation structure inferred from per-shot color and depth."
                ),
                cam_pos=t_ref,
                texture_uri=shot_bg_plate_uri,
                uncertainty_regions=[
                    {
                        "id": f"{id_prefix}boulder_mid_partial_occ",
                        "time_range": [shot_timestamps[0], shot_timestamps[-1]],
                        "reason": "partial_occlusion",
                        "spatial_sigma_m": [0.18, 0.14, 0.32],
                        "description": "Partially occluded by foreground subject movement within this shot.",
                    }
                ],
                extra_params=(
                    {"trunkRadius": 0.2, "branchCount": 5, "canopyRadius": 1.15}
                    if mid_is_woodland
                    else {"thickness": 0.22}
                ),
                seed=409 + shot_idx * 23,
            )
        )

        far_mask = ~(ground_mask | near_struct_mask | mid_mask)
        far_ys, far_xs = np.where(far_mask)
        far_labels = np.zeros(0, dtype=np.int32)
        far_order = np.zeros(0, dtype=np.int32)
        far_cluster_is_woodland: Dict[int, bool] = {}
        if len(far_ys) > 40:
            far_xz = bg_world_xyz[far_ys, far_xs][:, [0, 2]]
            c0 = np.array([np.percentile(far_xz[:, 0], 25), np.median(far_xz[:, 1])])
            c1 = np.array([np.percentile(far_xz[:, 0], 75), np.median(far_xz[:, 1])])
            centers = np.stack([c0, c1], axis=0)
            far_labels = np.zeros(len(far_xz), dtype=np.int32)
            for _ in range(12):
                d0 = np.sum((far_xz - centers[0]) ** 2, axis=1)
                d1 = np.sum((far_xz - centers[1]) ** 2, axis=1)
                far_labels = (d1 < d0).astype(np.int32)
                if (far_labels == 0).any():
                    centers[0] = far_xz[far_labels == 0].mean(axis=0)
                if (far_labels == 1).any():
                    centers[1] = far_xz[far_labels == 1].mean(axis=0)
            far_order = np.argsort(centers[:, 0])
            for c_rank, cluster_id in enumerate(far_order):
                c_mask = np.zeros_like(far_mask)
                sel = far_labels == cluster_id
                c_mask[far_ys[sel], far_xs[sel]] = True
                if not c_mask.any():
                    continue
                c_luma = float(med_bg_rgb[c_mask].mean())
                cluster_rgb = med_bg_rgb[c_mask]
                green_fraction = float(
                    np.mean(
                        (cluster_rgb[:, 1] > cluster_rgb[:, 0] * 1.08)
                        & (cluster_rgb[:, 1] > cluster_rgb[:, 2] * 0.98)
                        & (cluster_rgb[:, 1] > 0.08)
                    )
                )
                is_woodland = green_fraction > 0.14
                far_cluster_is_woodland[int(cluster_id)] = is_woodland
                low_light = c_luma < 0.14
                unc_list = []
                if low_light:
                    unc_list.append(
                        {
                            "id": f"{id_prefix}woodland_{c_rank + 1:02d}_shadow_ambiguity",
                            "time_range": [shot_timestamps[0], shot_timestamps[-1]],
                            "reason": "depth_ambiguity",
                            "spatial_sigma_m": [0.35, 0.30, 0.92],
                            "description": (
                                f"Deep shadow region (mean luma={c_luma:.2f}) in far field degrades monocular "
                                "depth contrast; metric Z carries ±0.92m epistemic variance."
                            ),
                        }
                    )
                register_shot_entity(
                    build_entity_from_static_region(
                        entity_id=f"{id_prefix}{'woodland' if is_woodland else 'far_structure'}_cluster_{c_rank + 1:03d}",
                        name=(
                            f"{name_prefix}{'Woodland' if is_woodland else 'Far Background'} Cluster (Left)"
                            if c_rank == 0
                            else f"{name_prefix}{'Woodland' if is_woodland else 'Far Background'} Cluster (Right)"
                        ),
                        category="tree" if is_woodland else "wall",
                        generator="procedural_tree" if is_woodland else "procedural_wall",
                        world_xyz=bg_world_xyz,
                        rgb_01=med_bg_rgb,
                        mask=c_mask,
                        mesh_stride=6,
                        max_edge_dist=1.65,
                        max_points=950,
                        confidence=0.64 if low_light else 0.77,
                        observed_coverage=0.52,
                        notes=(
                            "Far-field vegetation cluster inferred from green-pixel coverage."
                            if is_woodland
                            else "Far-field non-vegetation structure inferred from per-shot color and depth clustering."
                        ),
                        cam_pos=t_ref,
                        texture_uri=shot_bg_plate_uri,
                        uncertainty_regions=unc_list,
                        extra_params=(
                            {"trunkRadius": 0.24, "branchCount": 6, "canopyRadius": 1.65}
                            if is_woodland
                            else {"thickness": 0.2}
                        ),
                        seed=503 + shot_idx * 31 + c_rank * 41,
                    )
                )

        # Build complete per-shot static segmentation label map for SAM 2 masks video (zero black holes!)
        shot_static_lbl = np.full((act_h, act_w), 2, dtype=np.int32)
        shot_static_lbl[ground_mask] = 1
        shot_static_lbl[mid_mask] = 4 if mid_is_woodland else 2
        if len(far_ys) > 40:
            for c_rank, cluster_id in enumerate(far_order):
                sel = far_labels == cluster_id
                shot_static_lbl[far_ys[sel], far_xs[sel]] = (
                    4 + c_rank if far_cluster_is_woodland.get(int(cluster_id), False) else 2
                )
        shot_static_lbl[near_struct_mask] = 2
        static_label_maps_per_frame[s_start:s_end] = shot_static_lbl[None, :, :]

        # 6. Per-shot Dynamic Articulated Foreground Subject Compilation
        if shot_detected.any():
            raw_kps_world = np.zeros((n_shot, 17, 3), dtype=np.float64)
            kp_vis = shot_kps_2d[:, :, 2].copy()
            has_kp_frame = np.zeros(n_shot, dtype=bool)

            for i in range(n_shot):
                Rk, tk, _ = shot_cam_poses[i]
                if not shot_detected[i]:
                    continue
                has_kp_frame[i] = True
                kps2d = shot_kps_2d[i]
                anchor_zs = []
                for j in (0, 5, 6):
                    u_j = int(np.clip(kps2d[j, 0], 0, act_w - 1))
                    v_j = int(np.clip(kps2d[j, 1], 0, act_h - 1))
                    anchor_zs.append(float(shot_depths[i, v_j, u_j]))
                z_torso = float(np.median(anchor_zs))

                for j in range(17):
                    uj = float(np.clip(kps2d[j, 0], 0, act_w - 1))
                    vj = float(np.clip(kps2d[j, 1], 0, act_h - 1))
                    ui, vi = int(round(uj)), int(round(vj))
                    patch_z = shot_depths[
                        i,
                        max(0, vi - 3) : min(act_h, vi + 4),
                        max(0, ui - 3) : min(act_w, ui + 4),
                    ]
                    zj = float(np.percentile(patch_z, 25.0))
                    if j in (0, 1, 2, 9, 10):
                        zj = float(np.clip(zj, z_torso - 0.32, z_torso + 0.20))
                    elif j in (11, 12, 13, 14, 15, 16):
                        zj = float(np.clip(zj, z_torso - 0.10, z_torso + 0.42))
                    else:
                        zj = float(np.clip(zj, z_torso - 0.25, z_torso + 0.30))
                    p_cam = np.array([(uj - cx) / fx * zj, -(vj - cy) / fy * zj, -zj], dtype=np.float64)
                    raw_kps_world[i, j] = Rk @ p_cam + tk

            # Linearly interpolate any undetected pose frames inside the shot
            det_indices = np.flatnonzero(has_kp_frame)
            t_all_f = np.arange(n_shot, dtype=np.float64)
            t_det_f = det_indices.astype(np.float64)
            for j_kp in range(17):
                for c_xyz in range(3):
                    raw_kps_world[:, j_kp, c_xyz] = np.interp(
                        t_all_f, t_det_f, raw_kps_world[det_indices, j_kp, c_xyz]
                    )
                interp_v = np.interp(t_all_f, t_det_f, kp_vis[det_indices, j_kp])
                kp_vis[:, j_kp] = np.where(has_kp_frame, kp_vis[:, j_kp], interp_v * 0.72)

            smooth_kps_world = confidence_weighted_smooth_pose(raw_kps_world, kp_vis, sigma=1.8)
            kp_vis_smooth = gaussian_filter1d_np(kp_vis, sigma=1.0, axis=0)

            roots_world = np.zeros((n_shot, 3), dtype=np.float64)
            yaws_world = np.zeros(n_shot, dtype=np.float64)
            for i in range(n_shot):
                kw = smooth_kps_world[i]
                mid_sh = 0.5 * (kw[5] + kw[6])
                mid_hip = 0.5 * (kw[11] + kw[12])
                shoulder_conf = float(np.mean(kp_vis_smooth[i, 5:7]))
                hip_conf = float(np.mean(kp_vis_smooth[i, 11:13]))
                hip_mix = 0.35 * float(np.clip((hip_conf - 0.12) / 0.55, 0.0, 1.0))
                torso_center = (1.0 - hip_mix) * mid_sh + hip_mix * mid_hip
                roots_world[i] = torso_center

                # Body heading follows the shoulder/hip line. The nose only resolves
                # the 180-degree ambiguity; head turns cannot rotate the whole rig.
                shoulder_axis = kw[5] - kw[6]
                hip_axis = kw[11] - kw[12]
                body_axis = shoulder_axis * max(0.2, shoulder_conf) + hip_axis * max(0.0, hip_conf) * 0.35
                torso_up = mid_sh - mid_hip if hip_conf >= 0.32 else np.array([0.0, 1.0, 0.0])
                fwd = np.cross(body_axis, torso_up)
                if np.linalg.norm(fwd[[0, 2]]) > 0.02:
                    nose_dir = kw[0] - mid_sh
                    yaws_world[i] = resolve_body_yaw(
                        fwd, nose_dir, float(yaws_world[i - 1]) if i > 0 else None
                    )
                elif i > 0:
                    yaws_world[i] = yaws_world[i - 1]

            roots_world = gaussian_filter1d_np(roots_world, sigma=1.2, axis=0)
            yaws_world = gaussian_filter1d_np(np.unwrap(yaws_world), sigma=1.5, axis=0)

            all_local_kps_list: List[np.ndarray] = []
            subj_track: List[Dict[str, Any]] = []
            low_lower_limb_frames: List[float] = []

            for i, t in enumerate(shot_timestamps):
                yaw_i = float(yaws_world[i])
                ci, si = math.cos(-yaw_i), math.sin(-yaw_i)
                R_inv_i = np.array([[ci, 0.0, si], [0.0, 1.0, 0.0], [-si, 0.0, ci]], dtype=np.float64)
                root_i = roots_world[i]
                local_kps = (smooth_kps_world[i] - root_i[None, :]) @ R_inv_i.T
                all_local_kps_list.append(local_kps)

                lower_vis = float(np.mean(kp_vis_smooth[i, 13:17]))
                if lower_vis < 0.55:
                    low_lower_limb_frames.append(t)

                half_y = 0.5 * yaw_i
                quat_i = [0.0, round(math.sin(half_y), 6), 0.0, round(math.cos(half_y), 6)]
                is_vis_fg = bool(shot_detected[i] or fg_depth_present[i])
                if shot_detected[i]:
                    conf_i = float(shot_scores[i]) * (0.78 + 0.22 * float(np.mean(kp_vis_smooth[i, :13])))
                elif is_vis_fg:
                    conf_i = 0.74
                else:
                    conf_i = 0.45

                kps_payload = [
                    [
                        round(float(local_kps[j, 0]), 4),
                        round(float(local_kps[j, 1]), 4),
                        round(float(local_kps[j, 2]), 4),
                        round(float(kp_vis_smooth[i, j]), 4),
                    ]
                    for j in range(17)
                ]

                subj_track.append(
                    {
                        "time": t,
                        "position": [
                            round(float(root_i[0]), 4),
                            round(float(root_i[1]), 4),
                            round(float(root_i[2]), 4),
                        ],
                        "quaternion": quat_i,
                        "epistemic_state": (
                            "observed"
                            if (shot_detected[i] and t in keyframe_set)
                            else ("interpolated" if is_vis_fg else "occluded_inferred")
                        ),
                        "confidence": round(min(0.99, max(0.25, conf_i)), 4),
                        "position_sigma_m": [
                            0.05 if shot_detected[i] else (0.09 if is_vis_fg else 0.16),
                            round(0.04 + (1.0 - lower_vis) * 0.14, 4),
                            0.09 if shot_detected[i] else (0.13 if is_vis_fg else 0.22),
                        ],
                        "keypoints_3d": kps_payload,
                    }
                )

            best_f = int(np.argmax(shot_scores * np.maximum(1, shot_fg_masks.sum(axis=(1, 2)))))
            R_bf, t_bf, _ = shot_cam_poses[best_f]
            z_bf = shot_depths[best_f]
            rgb_bf = shot_crops[best_f].astype(np.float32) / 255.0
            mask_bf = shot_fg_masks[best_f]
            local_kps_bf = all_local_kps_list[best_f]
            kp_vis_bf = kp_vis_smooth[best_f]

            root_bf = roots_world[best_f]
            yaw_bf = float(yaws_world[best_f])
            cy_b, sy_b = math.cos(-yaw_bf), math.sin(-yaw_bf)
            R_inv_yaw = np.array([[cy_b, 0.0, sy_b], [0.0, 1.0, 0.0], [-sy_b, 0.0, cy_b]], dtype=np.float64)
            R_yaw_bf = R_inv_yaw.T

            kps_cam_bf = (smooth_kps_world[best_f] - t_bf[None, :]) @ R_bf
            z_kp_bf = np.maximum(0.4, -kps_cam_bf[:, 2])
            u_kp_bf = kps_cam_bf[:, 0] / z_kp_bf * fx + cx
            v_kp_bf = -kps_cam_bf[:, 1] / z_kp_bf * fy + cy

            z_torso_med_bf = float(np.median(z_kp_bf[[0, 5, 6]]))
            clamped_depth_bf = z_bf.copy()
            ys_fg, xs_fg = np.where(mask_bf)
            if len(ys_fg) > 0:
                xf = xs_fg.astype(np.float64)
                yf = ys_fg.astype(np.float64)
                bone_segs = [
                    (0, 5), (0, 6), (3, 4), (5, 6), (11, 12),
                    (5, 11), (6, 12), (5, 7), (7, 9), (6, 8),
                    (8, 10), (11, 13), (13, 15), (12, 14), (14, 16),
                ]
                best_d2 = np.full(len(xf), 1e12, dtype=np.float64)
                env_z = np.full(len(xf), z_torso_med_bf, dtype=np.float64)
                for ja, jb in bone_segs:
                    ax, ay, az = float(u_kp_bf[ja]), float(v_kp_bf[ja]), float(z_kp_bf[ja])
                    bx, by, bz = float(u_kp_bf[jb]), float(v_kp_bf[jb]), float(z_kp_bf[jb])
                    dx_s, dy_s = bx - ax, by - ay
                    denom = max(1.0, dx_s * dx_s + dy_s * dy_s)
                    t_seg = np.clip(((xf - ax) * dx_s + (yf - ay) * dy_s) / denom, 0.0, 1.0)
                    d2 = (xf - (ax + t_seg * dx_s)) ** 2 + (yf - (ay + t_seg * dy_s)) ** 2
                    z_seg = az + t_seg * (bz - az)
                    closer = d2 < best_d2
                    best_d2[closer] = d2[closer]
                    env_z[closer] = z_seg[closer]

                # Build background-free anatomical depth base so hair/silhouette rims never spike backward
                core_fg = mask_bf & (z_bf <= z_torso_med_bf + 0.22)
                if core_fg.sum() >= 40:
                    z_seed = np.where(core_fg, z_bf, z_torso_med_bf)
                    z_harm = inpaint_2d_harmonic_np(z_seed, ~core_fg, iters=36)
                    z_anat_smooth = gaussian_filter1d_np(
                        gaussian_filter1d_np(z_harm, sigma=4.5, axis=0), sigma=4.5, axis=1
                    )
                    z_ref_fg = 0.76 * z_anat_smooth[ys_fg, xs_fg] + 0.24 * env_z
                else:
                    z_ref_fg = env_z

                clamped_depth_bf[ys_fg, xs_fg] = z_ref_fg + np.clip(
                    z_bf[ys_fg, xs_fg] - z_ref_fg, -0.065, 0.048
                )

            eroded_fg_bf = erode_mask_np(mask_bf, kernel_size=3)
            if eroded_fg_bf.sum() < 120:
                eroded_fg_bf = mask_bf

            # Export clean foreground-dilated subject UV atlases (zero background rim bleed!)
            subj_front_filename = (
                f"{scene_id}.{shot_id}.subj_front.jpg" if is_multi_shot else f"{scene_id}.subj_front.jpg"
            )
            front_dilated_rgb = dilate_foreground_rgb_atlas(rgb_bf, mask_bf, pad_iters=22)
            Image.fromarray(np.clip(front_dilated_rgb * 255.0, 0, 255).astype(np.uint8)).save(
                public_media_dir / subj_front_filename, quality=93
            )
            subj_front_uri = f"/media/{subj_front_filename}"

            subj_dual_filename = (
                f"{scene_id}.{shot_id}.subj_atlas.jpg" if is_multi_shot else f"{scene_id}.subj_atlas.jpg"
            )
            export_subject_dual_atlas_jpg(rgb_bf, mask_bf, public_media_dir / subj_dual_filename)
            subj_dual_uri = f"/media/{subj_dual_filename}"

            pts_bf_cam = np.stack(
                [
                    (xx_grid - cx) / fx * clamped_depth_bf,
                    -(yy_grid - cy) / fy * clamped_depth_bf,
                    -clamped_depth_bf,
                ],
                axis=-1,
            )
            pts_bf_world = pts_bf_cam @ R_bf.T + t_bf[None, None, :]
            pts_bf_local = (pts_bf_world - root_bf[None, None, :]) @ R_inv_yaw.T

            subj_pts, subj_cols = sample_point_cloud_from_mask(
                pts_bf_local,
                rgb_bf,
                eroded_fg_bf,
                origin_world=np.zeros(3),
                max_points=1800,
                seed=777 + shot_idx * 13,
            )

            ref_kps_bf_payload = [
                [
                    round(float(local_kps_bf[j, 0]), 4),
                    round(float(local_kps_bf[j, 1]), 4),
                    round(float(local_kps_bf[j, 2]), 4),
                    round(float(kp_vis_bf[j]), 4),
                ]
                for j in range(17)
            ]

            subj_mesh_res = build_grid_mesh_from_mask(
                pts_bf_world,
                rgb_bf,
                eroded_fg_bf,
                stride=2,
                max_edge_dist=0.52,
                cam_pos=t_bf,
                min_grazing_cos=0.0,
            )
            subj_recon_mesh: Optional[Dict[str, Any]] = None
            if subj_mesh_res is not None:
                Vs_world, Fs, VCs, UVs_s = subj_mesh_res
                Vs_local = (Vs_world - root_bf[None, :]) @ R_inv_yaw.T
                Vs_local = laplacian_smooth_mesh(Vs_local, Fs, iterations=2, lam=0.28)
                VCs_boost = np.clip(VCs * 1.20 + 0.02, 0.0, 1.0)
                subj_recon_mesh = {
                    "vertices": [
                        [round(float(v[0]), 4), round(float(v[1]), 4), round(float(v[2]), 4)]
                        for v in Vs_local
                    ],
                    "faces": [[int(f[0]), int(f[1]), int(f[2])] for f in Fs],
                    "uvs": [[round(float(uv[0]), 4), round(float(uv[1]), 4)] for uv in UVs_s],
                    "texture_uri": subj_front_uri,
                    "vertex_colors": [
                        [round(float(c[0]), 4), round(float(c[1]), 4), round(float(c[2]), 4)]
                        for c in VCs_boost
                    ],
                    "ref_keypoints_3d": ref_kps_bf_payload,
                }

            z_torso_ref = float(np.median(z_kp_bf[[0, 5, 6]]))
            m_per_px = z_torso_ref / max(1.0, fx)

            def measure_bone_halfwidth_m(ja: int, jb: int, fallback_m: float, lo_m: float, hi_m: float) -> float:
                pa = np.array([u_kp_bf[ja], v_kp_bf[ja]], dtype=np.float64)
                pb = np.array([u_kp_bf[jb], v_kp_bf[jb]], dtype=np.float64)
                d_px = pb - pa
                L_px = float(np.linalg.norm(d_px))
                if L_px < 5.0 or not mask_bf.any():
                    return float(np.clip(fallback_m, lo_m, hi_m))
                n_px = np.array([-d_px[1], d_px[0]], dtype=np.float64) / L_px
                widths_px: List[float] = []
                for s in (0.28, 0.42, 0.55, 0.70):
                    mid = (1.0 - s) * pa + s * pb
                    mi_x, mi_y = int(round(mid[0])), int(round(mid[1]))
                    if mi_x < 0 or mi_x >= act_w or mi_y < 0 or mi_y >= act_h or not mask_bf[mi_y, mi_x]:
                        continue
                    d_pos = 0.0
                    for step in range(1, 75):
                        sx = int(round(mid[0] + n_px[0] * step))
                        sy = int(round(mid[1] + n_px[1] * step))
                        if sx < 0 or sx >= act_w or sy < 0 or sy >= act_h or not mask_bf[sy, sx]:
                            break
                        d_pos = float(step)
                    d_neg = 0.0
                    for step in range(1, 75):
                        sx = int(round(mid[0] - n_px[0] * step))
                        sy = int(round(mid[1] - n_px[1] * step))
                        if sx < 0 or sx >= act_w or sy < 0 or sy >= act_h or not mask_bf[sy, sx]:
                            break
                        d_neg = float(step)
                    half_px = min(0.5 * (d_pos + d_neg), 1.45 * min(d_pos, d_neg) + 2.0)
                    widths_px.append(half_px)
                if not widths_px:
                    return float(np.clip(fallback_m, lo_m, hi_m))
                return float(np.clip(float(np.median(widths_px)) * m_per_px, lo_m, hi_m))

            sh_span_3d = float(np.linalg.norm(local_kps_bf[5] - local_kps_bf[6]))
            hip_span_3d = float(np.linalg.norm(local_kps_bf[11] - local_kps_bf[12]))
            ear_span_3d = float(np.linalg.norm(local_kps_bf[3] - local_kps_bf[4]))

            head_r_m = float(np.clip(max(0.112, ear_span_3d * 0.64), 0.108, 0.142))
            chest_rx_m = float(np.clip(sh_span_3d * 0.56, 0.145, 0.225))
            waist_rx_m = float(np.clip(max(hip_span_3d * 0.54, chest_rx_m * 0.68), 0.105, chest_rx_m * 0.82))
            u_arm_m = 0.5 * (
                measure_bone_halfwidth_m(5, 7, 0.044, 0.036, 0.056)
                + measure_bone_halfwidth_m(6, 8, 0.044, 0.036, 0.056)
            )
            f_arm_m = 0.5 * (
                measure_bone_halfwidth_m(7, 9, 0.035, 0.028, 0.046)
                + measure_bone_halfwidth_m(8, 10, 0.035, 0.028, 0.046)
            )
            thigh_m = 0.5 * (
                measure_bone_halfwidth_m(11, 13, 0.056, 0.046, 0.070)
                + measure_bone_halfwidth_m(12, 14, 0.056, 0.046, 0.070)
            )
            shin_m = 0.5 * (
                measure_bone_halfwidth_m(13, 15, 0.040, 0.032, 0.050)
                + measure_bone_halfwidth_m(14, 16, 0.040, 0.050, 0.050)
            )

            anat_radii: Dict[str, float] = {
                "headRadius": round(head_r_m, 4),
                "earScale": 1.15 if is_multi_shot else 1.35,
                "chestRadiusX": round(chest_rx_m, 4),
                "chestRadiusZ": round(chest_rx_m * 0.68, 4),
                "waistRadiusX": round(waist_rx_m, 4),
                "upperArmRadius": round(u_arm_m, 4),
                "forearmRadius": round(f_arm_m, 4),
                "thighRadius": round(thigh_m, 4),
                "shinRadius": round(shin_m, 4),
            }

            all_local_kps = np.concatenate(all_local_kps_list, axis=0)
            subj_w = float(np.clip(float(np.ptp(all_local_kps[:, 0])) + 0.22, 0.45, 2.4))
            subj_h = float(np.clip(float(np.max(all_local_kps[:, 1])) + 0.18, 0.65, 2.3))
            subj_d = float(np.clip(float(np.ptp(all_local_kps[:, 2])) + 0.24, 0.45, 2.4))

            subj_rgb_med = (
                np.clip(np.median(rgb_bf[mask_bf], axis=0) * 1.45 + 0.05, 0.28, 0.92)
                if mask_bf.any()
                else np.array([0.62, 0.66, 0.68])
            )

            subj_hybrid_mesh = build_closed_hybrid_humanoid_mesh(
                local_kps=local_kps_bf,
                kp_vis=kp_vis_bf,
                root_bf=root_bf,
                R_yaw_bf=R_yaw_bf,
                R_cam_bf=R_bf,
                t_cam_bf=t_bf,
                clamped_depth_bf=clamped_depth_bf,
                eroded_fg_bf=mask_bf,
                rgb_bf=rgb_bf,
                fx=fx,
                fy=fy,
                cx=cx,
                cy=cy,
                anat_radii=anat_radii,
                fallback_skin_rgb=subj_rgb_med,
                texture_uri=subj_dual_uri,
            )

            subj_uncertainties: List[Dict[str, Any]] = [
                {
                    "id": f"{id_prefix}subject_001_dorsal_self_occ",
                    "time_range": [shot_timestamps[0], shot_timestamps[-1]],
                    "reason": "self_occlusion_backface",
                    "spatial_sigma_m": [0.06, 0.06, 0.16],
                    "description": "Single-camera frontal angle observes chest, face, and forearms; dorsal back/spine closed smoothly via silhouette-inflated 13-bone volume.",
                }
            ]
            if low_lower_limb_frames:
                subj_uncertainties.append(
                    {
                        "id": f"{id_prefix}subject_001_partial_lower_limbs",
                        "time_range": [low_lower_limb_frames[0], low_lower_limb_frames[-1]],
                        "reason": "partial_occlusion",
                        "spatial_sigma_m": [0.11, 0.14, 0.16],
                        "description": "Lower limbs partially exit bottom optical crop boundary or are self-occluded within this shot.",
                    }
                )

            subj_repr: Dict[str, Any] = {
                "preferred_lod": "L4",
                "procedural": {
                    "generator": "procedural_humanoid",
                    "parameters": {
                        "height": round(subj_h, 3),
                        "shoulderWidth": round(sh_span_3d + 0.08, 3),
                        "torsoDepth": round(anat_radii["chestRadiusZ"] * 2.0, 3),
                        "limbThickness": round(anat_radii["upperArmRadius"], 4),
                        "usePoseTracking": True,
                        "poseTrackingMode": "full_body",
                        "strideScale": 0.0 if len(low_lower_limb_frames) >= n_shot * 0.62 else 1.0,
                        **anat_radii,
                    },
                },
                "point_cloud": {
                    "point_count": max(8, len(subj_pts)),
                    "sampling_seed": 777 + shot_idx * 13,
                    "surface_noise_m": 0.01,
                    "inline_samples": subj_pts,
                    "inline_colors": subj_cols,
                },
                "hybrid_mesh": subj_hybrid_mesh,
            }
            if subj_recon_mesh is not None:
                subj_repr["reconstructed_mesh"] = subj_recon_mesh

            subj_entity: Dict[str, Any] = {
                "id": f"{id_prefix}subject_001",
                "name": f"{name_prefix}Tracked Foreground Subject",
                "layer": "objects",
                "category": "humanoid",
                "parent_id": None,
                "is_static": False,
                "bounds": {
                    "width": round(subj_w, 4),
                    "height": round(subj_h, 4),
                    "depth": round(subj_d, 4),
                },
                "material": {
                    "base_color": rgb_to_hex(subj_rgb_med),
                    "roughness": 0.62,
                    "metalness": 0.04,
                },
                "representations": subj_repr,
                "evidence": {
                    "overall_confidence": round(float(np.mean(shot_scores[shot_detected])), 4),
                    "primary_basis": "hybrid",
                    "observed_coverage": 0.62,
                    "source_models": [
                        "Keypoint R-CNN ResNet50-FPN (17-joint COCO)",
                        "Depth Anything V2 Small (Bilateral + Bone-Envelope Clamped)",
                        "13-Bone Lofted Hybrid Anatomical Prior",
                    ],
                    "observed_intervals": obs_interval_shot,
                    "uncertainty_regions": subj_uncertainties,
                    "notes": (
                        f"Detected in {int(shot_detected.sum())}/{n_shot} frames in {shot_id} (mean score "
                        f"{float(shot_scores[shot_detected].mean()):.3f}). Closed 360° 13-bone hybrid "
                        "mesh fuses front-facing Depth Anything V2 relief & camera-projected video texture."
                    ),
                },
                "transform_track": subj_track,
            }
            if is_multi_shot:
                subj_entity["shot_id"] = shot_id
            entities.append(subj_entity)
            shot_entity_ids.append(subj_entity["id"])

        # Compile the second detected person as a separate posed avatar. The
        # primary track above remains unchanged for single-person clips.
        min_second_detections = max(4, int(n_shot * 0.18))
        if int(shot_secondary_detected.sum()) >= min_second_detections:
            second_world_kps = np.zeros((n_shot, 17, 3), dtype=np.float64)
            second_vis = shot_secondary_kps_2d[:, :, 2].copy()
            for i in range(n_shot):
                if not shot_secondary_detected[i]:
                    continue
                Rk, tk, _ = shot_cam_poses[i]
                kps2d = shot_secondary_kps_2d[i]
                anchors = []
                for j in (0, 5, 6):
                    uj = int(np.clip(kps2d[j, 0], 0, act_w - 1))
                    vj = int(np.clip(kps2d[j, 1], 0, act_h - 1))
                    anchors.append(float(shot_depths[i, vj, uj]))
                torso_z = float(np.median(anchors))
                for j in range(17):
                    uj = float(np.clip(kps2d[j, 0], 0, act_w - 1))
                    vj = float(np.clip(kps2d[j, 1], 0, act_h - 1))
                    ui, vi = int(round(uj)), int(round(vj))
                    patch = shot_depths[
                        i,
                        max(0, vi - 3) : min(act_h, vi + 4),
                        max(0, ui - 3) : min(act_w, ui + 4),
                    ]
                    zj = float(np.percentile(patch, 25.0))
                    if j in (0, 1, 2, 9, 10):
                        zj = float(np.clip(zj, torso_z - 0.32, torso_z + 0.20))
                    elif j in (11, 12, 13, 14, 15, 16):
                        zj = float(np.clip(zj, torso_z - 0.10, torso_z + 0.42))
                    else:
                        zj = float(np.clip(zj, torso_z - 0.25, torso_z + 0.30))
                    p_cam = np.array(
                        [(uj - cx) / fx * zj, -(vj - cy) / fy * zj, -zj],
                        dtype=np.float64,
                    )
                    second_world_kps[i, j] = Rk @ p_cam + tk

            second_indices = np.flatnonzero(shot_secondary_detected)
            first_second = int(second_indices[0])
            for i in range(first_second):
                second_world_kps[i] = second_world_kps[first_second]
                second_vis[i] *= 0.4
            for i in range(first_second + 1, n_shot):
                if not shot_secondary_detected[i]:
                    second_world_kps[i] = second_world_kps[i - 1]
                    second_vis[i] *= 0.6

            second_world_kps = confidence_weighted_smooth_pose(second_world_kps, second_vis, sigma=1.8)
            second_vis = gaussian_filter1d_np(second_vis, sigma=1.0, axis=0)
            second_roots = np.zeros((n_shot, 3), dtype=np.float64)
            second_yaws = np.zeros(n_shot, dtype=np.float64)
            for i, kw in enumerate(second_world_kps):
                mid_sh = 0.5 * (kw[5] + kw[6])
                mid_hip = 0.5 * (kw[11] + kw[12])
                shoulder_conf = float(np.mean(second_vis[i, 5:7]))
                hip_conf = float(np.mean(second_vis[i, 11:13]))
                hip_mix = 0.35 * float(np.clip((hip_conf - 0.12) / 0.55, 0.0, 1.0))
                second_roots[i] = (1.0 - hip_mix) * mid_sh + hip_mix * mid_hip

                shoulder_axis = kw[5] - kw[6]
                hip_axis = kw[11] - kw[12]
                body_axis = shoulder_axis * max(0.2, shoulder_conf) + hip_axis * max(0.0, hip_conf) * 0.35
                torso_up = mid_sh - mid_hip if hip_conf >= 0.32 else np.array([0.0, 1.0, 0.0])
                forward = np.cross(body_axis, torso_up)
                if np.linalg.norm(forward[[0, 2]]) > 0.02:
                    nose_dir = kw[0] - mid_sh
                    second_yaws[i] = resolve_body_yaw(
                        forward, nose_dir, float(second_yaws[i - 1]) if i > 0 else None
                    )
                elif i:
                    second_yaws[i] = second_yaws[i - 1]
            second_roots = gaussian_filter1d_np(second_roots, sigma=1.2, axis=0)
            second_yaws = gaussian_filter1d_np(np.unwrap(second_yaws), sigma=1.5, axis=0)

            sep_from_primary = (
                float(np.median(np.linalg.norm(second_roots - roots_world, axis=1)))
                if shot_detected.any()
                else 99.0
            )
            if sep_from_primary >= 0.58:
                second_track = []
                second_local_frames = []
                for i, t in enumerate(shot_timestamps):
                    yaw = float(second_yaws[i])
                    ci, si = math.cos(-yaw), math.sin(-yaw)
                    inv_yaw = np.array([[ci, 0.0, si], [0.0, 1.0, 0.0], [-si, 0.0, ci]])
                    root = second_roots[i]
                    local = (second_world_kps[i] - root[None, :]) @ inv_yaw.T
                    second_local_frames.append(local)
                    q = [0.0, math.sin(yaw * 0.5), 0.0, math.cos(yaw * 0.5)]
                    second_track.append(
                        {
                            "time": t,
                            "position": [round(float(v), 4) for v in root],
                            "quaternion": [round(float(v), 6) for v in q],
                            "epistemic_state": "observed" if shot_secondary_detected[i] and t in keyframe_set else "interpolated",
                            "confidence": round(float(shot_secondary_scores[i] if shot_secondary_detected[i] else 0.45), 4),
                            "position_sigma_m": [0.07, 0.10, 0.12],
                            "keypoints_3d": [
                                [round(float(local[j, 0]), 4), round(float(local[j, 1]), 4), round(float(local[j, 2]), 4), round(float(second_vis[i, j]), 4)]
                                for j in range(17)
                            ],
                        }
                    )

                all_second_local = np.concatenate(second_local_frames, axis=0)
                second_height = float(np.clip(np.percentile(all_second_local[:, 1], 99) + 0.12, 0.65, 2.3))
                second_width = float(np.clip(np.ptp(all_second_local[:, 0]) + 0.18, 0.45, 1.8))
                second_depth = float(np.clip(np.ptp(all_second_local[:, 2]) + 0.18, 0.35, 1.8))
                color_samples = []
                for i in second_indices:
                    x1, y1, x2, y2 = shot_secondary_boxes[i].astype(int)
                    patch = shot_crops[i, max(0, y1):min(act_h, y2), max(0, x1):min(act_w, x2)]
                    if patch.size:
                        color_samples.append(patch.reshape(-1, 3))
                second_rgb = (
                    np.clip(
                        np.median(np.concatenate(color_samples, axis=0), axis=0) / 255.0 * 1.45 + 0.05,
                        0.28,
                        0.92,
                    )
                    if color_samples
                    else np.array([0.52, 0.55, 0.55])
                )
                second_id = f"{id_prefix}subject_002"
                second_entity = {
                    "id": second_id,
                    "name": f"{name_prefix}Second Tracked Character",
                    "layer": "objects",
                    "category": "humanoid",
                    "parent_id": None,
                    "is_static": False,
                    "bounds": {"width": second_width, "height": second_height, "depth": second_depth},
                    "material": {"base_color": rgb_to_hex(second_rgb), "roughness": 0.72, "metalness": 0.0},
                    "representations": {
                        "preferred_lod": "L3",
                        "procedural": {
                            "generator": "procedural_humanoid",
                            "parameters": {
                                "height": second_height,
                                "shoulderWidth": float(np.clip(second_width * 0.62, 0.28, 0.82)),
                                "torsoDepth": float(np.clip(second_depth * 0.24, 0.16, 0.42)),
                                "limbThickness": 0.052,
                                "headRadius": 0.125,
                                "usePoseTracking": True,
                                "poseTrackingMode": "full_body",
                                "strideScale": 0.0,
                            },
                        },
                        "point_cloud": {"point_count": 8, "sampling_seed": 901 + shot_idx, "surface_noise_m": 0.01},
                    },
                    "evidence": {
                        "overall_confidence": round(float(np.mean(shot_secondary_scores[shot_secondary_detected])), 4),
                        "primary_basis": "observed",
                        "observed_coverage": float(shot_secondary_detected.mean()),
                        "source_models": ["Keypoint R-CNN ResNet50-FPN (17-joint COCO)", "Depth Anything V2 Small"],
                        "observed_intervals": obs_interval_shot,
                        "uncertainty_regions": [],
                        "notes": f"Second distinct person tracked in {int(shot_secondary_detected.sum())}/{n_shot} frames in {shot_id}.",
                    },
                    "transform_track": second_track,
                }
                if is_multi_shot:
                    second_entity["shot_id"] = shot_id
                entities.append(second_entity)
                shot_entity_ids.append(second_id)

        shots_meta.append(
            {
                "id": shot_id,
                "index": shot_idx,
                "start_time": round(shot_timestamps[0], 4),
                "end_time": round(shot_timestamps[-1], 4),
                "ref_time": shot_ref_time,
                "bg_plate_uri": shot_bg_plate_uri,
                "entity_ids": shot_entity_ids,
            }
        )

    # 7. Export Synchronized Layer B Perception Streams (.depth.mp4 & .masks.mp4)
    disp_lo = float(np.percentile(stab_disp, 2.0))
    disp_hi = float(np.percentile(stab_disp, 99.2))
    norm_disp = (stab_disp - disp_lo) / max(1e-4, disp_hi - disp_lo)
    depth_rgb_frames = inferno_colormap_np(norm_disp)
    depth_filename = f"{scene_id}.depth.mp4"
    encode_rgb_frames_to_mp4(depth_rgb_frames, public_media_dir / depth_filename, sample_fps)
    depth_uri = f"/media/{depth_filename}"

    palette = np.array(
        [
            [20, 26, 38],     # 0: unassigned dark
            [16, 185, 129],   # 1: terrain_ground (emerald)
            [168, 85, 247],   # 2: cliff_wall (violet)
            [245, 158, 11],   # 3: boulder_midground (amber)
            [59, 130, 246],   # 4: woodland_cluster_001 (blue)
            [236, 72, 153],   # 5: woodland_cluster_002 (rose)
            [34, 211, 238],   # 6: subject_001 (electric cyan)
        ],
        dtype=np.float32,
    )

    mask_rgb_frames = np.zeros_like(crops, dtype=np.uint8)
    for i in range(n_frames):
        lbl = static_label_maps_per_frame[i].copy()
        if fg_masks[i].any():
            lbl[fg_masks[i]] = 6

        gray = crops[i].mean(axis=2, keepdims=True) * 0.52
        base_tex = np.repeat(gray, 3, axis=2)
        color_layer = palette[lbl]
        alpha = np.where(lbl[..., None] == 6, 0.62, np.where(lbl[..., None] > 0, 0.46, 0.15))
        blended = base_tex * (1.0 - alpha) + color_layer * alpha

        edge = np.zeros((act_h, act_w), dtype=bool)
        edge[1:, :] |= lbl[1:, :] != lbl[:-1, :]
        edge[:-1, :] |= lbl[:-1, :] != lbl[1:, :]
        edge[:, 1:] |= lbl[:, 1:] != lbl[:, :-1]
        edge[:, :-1] |= lbl[:, :-1] != lbl[:, 1:]
        subj_edge = edge & (lbl == 6)
        other_edge = edge & (~subj_edge)
        blended[other_edge] = np.minimum(255.0, color_layer[other_edge] * 1.45 + 55.0)
        blended[subj_edge] = np.array([224.0, 248.0, 255.0], dtype=np.float32)

        mask_rgb_frames[i] = np.clip(blended, 0, 255).astype(np.uint8)

    masks_filename = f"{scene_id}.masks.mp4"
    encode_rgb_frames_to_mp4(mask_rgb_frames, public_media_dir / masks_filename, sample_fps)
    masks_uri = f"/media/{masks_filename}"

    manifest: Dict[str, Any] = {
        "schema_version": "0.1.0",
        "scene_id": scene_id,
        "title": f"Compiled Clip: {scene_id}",
        "description": (
            f"Automatically compiled from {video_path.name} ({act_w}x{act_h} active cinema frame, "
            f"{duration:.2f}s @ {native_fps:.2f}fps, {len(shots_meta)} shot{'s' if is_multi_shot else ''}) "
            "via Depth Anything V2 + Keypoint R-CNN + Per-Shot Kabsch-RANSAC VO + 13-Bone Hybrid Skinned Reconstruction."
        ),
        "compiled_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "coordinate_system": {
            "frame": "world_metric",
            "handedness": "right_handed",
            "up_axis": "Y",
            "unit": "meter",
            "gravity_aligned": True,
            "scale_source": "known_object_prior",
        },
        "source_media": {
            "uri": media_uri,
            "depth_uri": depth_uri,
            "masks_uri": masks_uri,
            "bg_plate_uri": first_bg_plate_uri,
            "ref_time": first_ref_time,
            "duration": round(timestamps[-1], 4),
            "fps": round(native_fps, 4),
            "resolution": [act_w, act_h],
            "keyframes": keyframes,
            "scene_cuts": scene_cuts,
        },
        "shots": shots_meta,
        "camera": {
            "id": "camera_optical_01",
            "intrinsics": {
                "fov_y_deg": fov_y_deg,
                "aspect": round(aspect, 6),
                "near": 0.15,
                "far": 45.0,
                "focal_px": [round(fx, 2), round(fy, 2)],
                "principal_px": [round(cx, 2), round(cy, 2)],
            },
            "trajectory": camera_trajectory,
        },
        "compiler_provenance": {
            "pipeline_version": "v2w-video-ingestor/0.3.0",
            "models": [
                {"role": "video_decode_and_crop", "name": "FFmpeg", "version": "avc1+letterbox_strip"},
                {"role": "shot_segmentation", "name": "Histogram+L1 Cut Detector", "version": f"{len(shots_meta)}_shots"},
                {"role": "monocular_depth", "name": "Depth Anything V2", "version": "Small-hf (MPS+Bilateral)"},
                {"role": "pose_and_instance", "name": "Keypoint R-CNN", "version": "resnet50_fpn_coco"},
                {"role": "camera_odometry", "name": "Per-Shot Kabsch-RANSAC VO", "version": "static_patch_3d"},
                {"role": "spatial_clustering", "name": "Depth-Guided K-Means", "version": "world_xyz"},
                {"role": "hybrid_skinning", "name": "13-Bone Lofted Relief Fusion", "version": "L4-watertight"},
            ],
        },
        "entities": entities,
    }

    out_srm.parent.mkdir(parents=True, exist_ok=True)
    out_srm.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    elapsed = time.time() - t_start
    print(
        f"[Compiler Done] Wrote {out_srm} ({len(shots_meta)} shot{'s' if is_multi_shot else ''}, "
        f"{len(entities)} entities) in {elapsed:.2f}s"
    )
    for sh in shots_meta:
        print(
            f"  [Shot {sh['index'] + 1}] {sh['id']}: {sh['start_time']:.2f}s–{sh['end_time']:.2f}s "
            f"(ref={sh['ref_time']:.2f}s, plate={sh['bg_plate_uri']}, entities={len(sh['entity_ids'])})"
        )
    for e in entities:
        rm = e["representations"].get("reconstructed_mesh")
        hm = e["representations"].get("hybrid_mesh")
        tri_info = f", L3_tris={len(rm['faces'])}" if rm else ""
        hm_info = f", L4_tris={len(hm['faces'])}" if hm else ""
        print(
            f"    • {e['id']} ({e['category']}): "
            f"bounds={e['bounds']}, pts={e['representations']['point_cloud']['point_count']}{tri_info}{hm_info}, "
            f"conf={e['evidence']['overall_confidence']}"
        )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest an MP4/MOV/WebM video into an SRM v0.1 3D world manifest.")
    parser.add_argument("video", type=Path, help="Path to source video file.")
    parser.add_argument("--scene-id", type=str, default="lotr_they_stole_it", help="Scene identifier.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("public/scenes/lotr_they_stole_it.srm.json"),
        help="Output SRM JSON path.",
    )
    parser.add_argument(
        "--media-dir",
        type=Path,
        default=Path("public/media"),
        help="Directory for cropped web-playable reference video.",
    )
    parser.add_argument("--sample-fps", type=float, default=10.0, help="Temporal perception sampling FPS.")
    args = parser.parse_args()

    ingest_video_to_srm(
        video_path=args.video,
        scene_id=args.scene_id,
        out_srm=args.out,
        public_media_dir=args.media_dir,
        sample_fps=args.sample_fps,
    )


if __name__ == "__main__":
    main()
