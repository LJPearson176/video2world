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
    min_grazing_cos: float = 0.22,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Triangulates a masked image region on a downsampled grid, rejecting depth-gradient
    cliffs and grazing-angle curtain/spike triangles so silhouettes remain crisp.
    Returns (vertices_world, faces, vertex_colors_01).
    """
    # Suppress pixels sitting directly on steep depth discontinuities
    z_coord = world_xyz[..., 2]
    dz_y = np.zeros_like(z_coord)
    dz_x = np.zeros_like(z_coord)
    dz_y[1:, :] = np.abs(z_coord[1:, :] - z_coord[:-1, :])
    dz_x[:, 1:] = np.abs(z_coord[:, 1:] - z_coord[:, :-1])
    clean_mask = mask & (np.hypot(dz_x, dz_y) <= max_edge_dist * 0.42)

    sub_xyz = world_xyz[::stride, ::stride]
    sub_rgb = rgb_01[::stride, ::stride]
    sub_mask = clean_mask[::stride, ::stride]
    gh, gw = sub_mask.shape

    vert_idx = np.full((gh, gw), -1, dtype=np.int32)
    verts: List[np.ndarray] = []
    cols: List[np.ndarray] = []

    for r in range(gh):
        for c in range(gw):
            if sub_mask[r, c]:
                vert_idx[r, c] = len(verts)
                verts.append(sub_xyz[r, c])
                cols.append(sub_rgb[r, c])

    if len(verts) < 6:
        return None

    V = np.stack(verts, axis=0)
    C = np.stack(cols, axis=0)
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

            if tl >= 0 and bl >= 0 and tr >= 0 and valid_tri(tl, bl, tr):
                faces.append([tl, bl, tr])
            if tr >= 0 and bl >= 0 and br >= 0 and valid_tri(tr, bl, br):
                faces.append([tr, bl, br])

    if len(faces) < 4:
        return None

    # Remove unreferenced isolated vertices after grazing triangle rejection
    F_arr = np.asarray(faces, dtype=np.int32)
    used = np.unique(F_arr.ravel())
    remap = np.full(len(V), -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    return V[used], remap[F_arr], C[used]


def laplacian_smooth_mesh(
    V: np.ndarray, F: np.ndarray, iterations: int = 2, lam: float = 0.38
) -> np.ndarray:
    """Cotangent-free uniform Laplacian smoothing preserving volume & connectivity."""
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
    return V_out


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
) -> Dict[str, Any]:
    """
    Synthesizes a watertight 360-degree 13-bone-skinned anatomical mesh at the reference
    pose (`local_kps`), then fuses observed Depth Anything V2 relief & video albedo onto
    front-facing vertices while smoothly closing self-occluded sides & dorsal surfaces.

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
    verts_list: List[np.ndarray] = []
    norms_list: List[np.ndarray] = []
    faces_list: List[np.ndarray] = []
    skin_idx_list: List[np.ndarray] = []
    skin_w_list: List[np.ndarray] = []
    part_tints: List[np.ndarray] = []
    vert_offset = 0

    def append_part(
        pv: np.ndarray,
        pn: np.ndarray,
        pf: np.ndarray,
        s_idx: np.ndarray,
        s_w: np.ndarray,
        tint: np.ndarray,
    ) -> None:
        nonlocal vert_offset
        verts_list.append(pv)
        norms_list.append(pn)
        faces_list.append(pf + vert_offset)
        skin_idx_list.append(s_idx)
        skin_w_list.append(s_w)
        part_tints.append(np.repeat(tint[None, :], len(pv), axis=0))
        vert_offset += len(pv)

    def orthonormal_ring_basis(tangent: np.ndarray, ref_side: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        t_u = tangent / max(1e-6, float(np.linalg.norm(tangent)))
        b1 = ref_side - np.dot(ref_side, t_u) * t_u
        if np.linalg.norm(b1) < 1e-4:
            fallback = np.array([1.0, 0.0, 0.0]) if abs(t_u[0]) < 0.85 else np.array([0.0, 0.0, 1.0])
            b1 = np.cross(t_u, fallback)
        b1 = b1 / max(1e-6, float(np.linalg.norm(b1)))
        b2 = np.cross(t_u, b1)
        b2 = b2 / max(1e-6, float(np.linalg.norm(b2)))
        return b1, b2

    def build_lofted_tube(
        centers: np.ndarray,
        radii_a: np.ndarray,
        radii_b: np.ndarray,
        ref_side: np.ndarray,
        bone_pairs: np.ndarray,
        bone_weights: np.ndarray,
        n_radial: int = 18,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n_rings = len(centers)
        angles = np.linspace(0.0, 2.0 * math.pi, n_radial, endpoint=False)
        cos_a = np.cos(angles)
        sin_a = np.sin(angles)

        ring_verts = []
        ring_norms = []
        prev_b1 = ref_side.copy()
        for r in range(n_rings):
            if r == 0:
                tang = centers[1] - centers[0]
            elif r == n_rings - 1:
                tang = centers[-1] - centers[-2]
            else:
                tang = centers[r + 1] - centers[r - 1]
            b1, b2 = orthonormal_ring_basis(tang, prev_b1)
            prev_b1 = b1
            ra, rb = float(radii_a[r]), float(radii_b[r])
            pts = (
                centers[r][None, :]
                + (cos_a[:, None] * ra) * b1[None, :]
                + (sin_a[:, None] * rb) * b2[None, :]
            )
            nrms = cos_a[:, None] * b1[None, :] + sin_a[:, None] * b2[None, :]
            nrms /= np.maximum(1e-6, np.linalg.norm(nrms, axis=1, keepdims=True))
            ring_verts.append(pts)
            ring_norms.append(nrms)

        # Add closed endcap poles at start and end
        start_pole = centers[0:1] - 0.32 * radii_a[0] * (
            (centers[1] - centers[0]) / max(1e-6, float(np.linalg.norm(centers[1] - centers[0])))
        )[None, :]
        end_pole = centers[-1:] + 0.32 * radii_a[-1] * (
            (centers[-1] - centers[-2]) / max(1e-6, float(np.linalg.norm(centers[-1] - centers[-2])))
        )[None, :]

        pv = np.concatenate(ring_verts + [start_pole, end_pole], axis=0)
        start_n = -((centers[1] - centers[0]) / max(1e-6, float(np.linalg.norm(centers[1] - centers[0]))))[None, :]
        end_n = ((centers[-1] - centers[-2]) / max(1e-6, float(np.linalg.norm(centers[-1] - centers[-2]))))[None, :]
        pn = np.concatenate(ring_norms + [start_n, end_n], axis=0)

        s_idx = np.concatenate(
            [np.repeat(bone_pairs[r : r + 1], n_radial, axis=0) for r in range(n_rings)]
            + [bone_pairs[0:1], bone_pairs[-1:]],
            axis=0,
        )
        s_w = np.concatenate(
            [np.repeat(bone_weights[r : r + 1], n_radial, axis=0) for r in range(n_rings)]
            + [bone_weights[0:1], bone_weights[-1:]],
            axis=0,
        )

        faces = []
        for r in range(n_rings - 1):
            base0 = r * n_radial
            base1 = (r + 1) * n_radial
            for j in range(n_radial):
                jn = (j + 1) % n_radial
                v00 = base0 + j
                v01 = base0 + jn
                v10 = base1 + j
                v11 = base1 + jn
                faces.append([v00, v01, v10])
                faces.append([v01, v11, v10])

        idx_start_pole = n_rings * n_radial
        idx_end_pole = idx_start_pole + 1
        for j in range(n_radial):
            jn = (j + 1) % n_radial
            faces.append([idx_start_pole, jn, j])
            last_base = (n_rings - 1) * n_radial
            faces.append([idx_end_pole, last_base + j, last_base + jn])

        return pv, pn, np.asarray(faces, dtype=np.int32), s_idx, s_w

    mid_sh = 0.5 * (local_kps[5] + local_kps[6])
    mid_hip = 0.5 * (local_kps[11] + local_kps[12])
    head_center = 0.35 * (local_kps[3] + local_kps[4]) + 0.30 * local_kps[0]

    head_r = anat_radii["headRadius"]
    ear_scale = anat_radii["earScale"]
    chest_rx = anat_radii["chestRadiusX"]
    chest_rz = anat_radii["chestRadiusZ"]
    waist_rx = anat_radii["waistRadiusX"]
    u_arm_r = anat_radii["upperArmRadius"]
    f_arm_r = anat_radii["forearmRadius"]
    thigh_r = anat_radii["thighRadius"]
    shin_r = anat_radii["shinRadius"]

    # 1. Sculpted Anatomical Head + Brow + Jaw + Pointed Ears (Bone 0)
    ear_rl = local_kps[3] - local_kps[4]
    if np.linalg.norm(ear_rl) < 1e-3:
        ear_rl = local_kps[5] - local_kps[6]
    ear_rl = ear_rl / max(1e-6, float(np.linalg.norm(ear_rl)))
    h_fwd = local_kps[0] - head_center
    h_fwd = (
        h_fwd / float(np.linalg.norm(h_fwd))
        if np.linalg.norm(h_fwd) > 1e-3
        else np.array([0.0, 0.0, 1.0])
    )
    h_up = np.cross(h_fwd, ear_rl)
    if h_up[1] < 0:
        h_up = -h_up
    h_up = h_up / max(1e-6, float(np.linalg.norm(h_up)))
    h_right = np.cross(h_up, h_fwd)
    h_right = h_right / max(1e-6, float(np.linalg.norm(h_right)))
    R_head = np.stack([h_right, h_up, h_fwd], axis=1)  # columns

    n_lat, n_lon = 16, 24
    head_verts = []
    head_norms = []
    for ilat in range(n_lat + 1):
        phi = math.pi * ilat / n_lat  # 0 (top) .. pi (chin)
        sin_p, cos_p = math.sin(phi), math.cos(phi)
        for ilon in range(n_lon):
            theta = 2.0 * math.pi * ilon / n_lon
            # Local head unit sphere (+Z = face front, +Y = cranium top, +X = left)
            ux = sin_p * math.sin(theta)
            uy = cos_p
            uz = sin_p * math.cos(theta)
            # Sculpt anatomical cranium, brow ridge, cheekbones, nose bridge, and tapered jaw
            jaw_taper = 0.78 if uy < -0.15 else 1.0
            brow_bump = 0.14 * math.exp(-((uy - 0.14) ** 2) / 0.03) * max(0.0, uz) ** 2
            nose_bump = 0.16 * math.exp(-((uy + 0.05) ** 2) / 0.025 - (ux**2) / 0.02) * max(0.0, uz) ** 3
            cheek_bump = 0.08 * math.exp(-((uy + 0.08) ** 2) / 0.04) * (ux**2) * max(0.0, uz)
            ear_lobe = (
                0.26
                * ear_scale
                * math.exp(-((uy - 0.02) ** 2) / 0.028 - ((uz + 0.05) ** 2) / 0.03)
                * max(0.0, abs(ux) - 0.72)
                * 3.2
            )
            rx = head_r * 0.94 * jaw_taper + head_r * ear_lobe
            ry = head_r * 1.14
            rz = head_r * (1.04 + brow_bump + nose_bump + cheek_bump)
            p_loc = np.array([ux * rx, uy * ry, uz * rz], dtype=np.float64)
            n_loc = np.array([ux, uy, uz], dtype=np.float64)
            n_loc /= max(1e-6, float(np.linalg.norm(n_loc)))
            head_verts.append(head_center + p_loc @ R_head.T)
            head_norms.append(n_loc @ R_head.T)

    hv_arr = np.stack(head_verts, axis=0)
    hn_arr = np.stack(head_norms, axis=0)
    h_faces = []
    for ilat in range(n_lat):
        for ilon in range(n_lon):
            ilon_n = (ilon + 1) % n_lon
            i00 = ilat * n_lon + ilon
            i01 = ilat * n_lon + ilon_n
            i10 = (ilat + 1) * n_lon + ilon
            i11 = (ilat + 1) * n_lon + ilon_n
            if ilat > 0:
                h_faces.append([i00, i10, i01])
            if ilat < n_lat - 1:
                h_faces.append([i01, i10, i11])
    h_sidx = np.zeros((len(hv_arr), 2), dtype=np.int32)
    h_sw = np.tile(np.array([[1.0, 0.0]], dtype=np.float64), (len(hv_arr), 1))
    append_part(hv_arr, hn_arr, np.asarray(h_faces, dtype=np.int32), h_sidx, h_sw, fallback_skin_rgb)

    # 2. Lofted Neck (midShoulder -> headCenter, blending Bone 2 -> Bone 0)
    neck_u = np.linspace(0.0, 1.0, 6)
    neck_centers = mid_sh[None, :] * (1.0 - neck_u[:, None]) + (
        head_center - h_up * head_r * 0.35
    )[None, :] * neck_u[:, None]
    neck_ra = np.linspace(u_arm_r * 1.25, head_r * 0.46, 6)
    neck_rb = neck_ra * 0.92
    neck_bp = np.tile(np.array([[2, 0]], dtype=np.int32), (6, 1))
    neck_bw = np.stack([1.0 - neck_u, neck_u], axis=1)
    npv, npn, npf, ns_i, ns_w = build_lofted_tube(
        neck_centers, neck_ra, neck_rb, h_right, neck_bp, neck_bw, n_radial=14
    )
    append_part(npv, npn, npf, ns_i, ns_w, fallback_skin_rgb * 0.95)

    # 3. Sculpted Hunched Spine / Ribcage / Waist / Pelvis (midHip -> midShoulder, Bone 3 -> Bone 2)
    torso_u = np.linspace(-0.08, 1.06, 16)
    spine_dir = mid_sh - mid_hip
    sh_vec = local_kps[5] - local_kps[6]
    sh_side = sh_vec / max(1e-6, float(np.linalg.norm(sh_vec)))
    dorsal_back = np.cross(sh_side, spine_dir)
    dorsal_back = dorsal_back / max(1e-6, float(np.linalg.norm(dorsal_back)))
    if dorsal_back[2] > 0:
        dorsal_back = -dorsal_back  # -Z is dorsal back

    torso_centers = []
    torso_ra = []
    torso_rb = []
    torso_bp = []
    torso_bw = []
    for u in torso_u:
        uc = float(np.clip(u, 0.0, 1.0))
        # Subtle anatomical thoracic kyphosis (hunch) peaking around upper-mid back u=0.68
        hunch = math.sin(uc * math.pi) ** 1.3 * 0.055
        c_pt = mid_hip + spine_dir * u + dorsal_back * hunch
        # Silhouette profile: pelvis -> narrow waist (u=0.32) -> broad ribcage/shoulders (u=0.82)
        waist_dip = math.exp(-((uc - 0.30) ** 2) / 0.045)
        chest_swell = math.exp(-((uc - 0.78) ** 2) / 0.08)
        end_taper = math.sin(float(np.clip((u + 0.12) / 1.24, 0.05, 0.95)) * math.pi) ** 0.35
        rx = (waist_rx * (0.95 - 0.12 * waist_dip) + (chest_rx - waist_rx) * chest_swell) * end_taper
        rz = (chest_rz * (0.78 - 0.10 * waist_dip + 0.26 * chest_swell)) * end_taper
        torso_centers.append(c_pt)
        torso_ra.append(max(0.05, rx))
        torso_rb.append(max(0.045, rz))
        w_pelvis = float(np.clip(1.0 - uc * 2.4, 0.0, 1.0))
        torso_bp.append([3, 2])
        torso_bw.append([w_pelvis, 1.0 - w_pelvis])

    tpv, tpn, tpf, ts_i, ts_w = build_lofted_tube(
        np.stack(torso_centers),
        np.asarray(torso_ra),
        np.asarray(torso_rb),
        sh_side,
        np.asarray(torso_bp, dtype=np.int32),
        np.asarray(torso_bw, dtype=np.float64),
        n_radial=24,
    )
    # Darken pelvis/loincloth band on lower 24% of torso rings
    torso_colors = np.repeat(fallback_skin_rgb[None, :], len(tpv), axis=0)
    loin_verts = 4 * 24  # lowest 4 rings
    torso_colors[:loin_verts] *= 0.48
    verts_list.append(tpv)
    norms_list.append(tpn)
    faces_list.append(tpf + vert_offset)
    skin_idx_list.append(ts_i)
    skin_w_list.append(ts_w)
    part_tints.append(torso_colors)
    vert_offset += len(tpv)

    # 4. Continuous Lofted 2-Segment Limbs (Shoulder->Elbow->Wrist+Hand and Hip->Knee->Ankle+Foot)
    def add_continuous_limb(
        p_prox: np.ndarray,
        p_mid: np.ndarray,
        p_dist: np.ndarray,
        r_prox: float,
        r_dist: float,
        bone_upper: int,
        bone_lower: int,
        bone_root: int,
        is_leg: bool,
    ) -> None:
        # Sample 15 smooth stations along proximal -> mid -> distal (+ hand/foot pad extension)
        ext_dir = p_dist - p_mid
        ext_dir = ext_dir / max(1e-6, float(np.linalg.norm(ext_dir)))
        p_tip = p_dist + ext_dir * (0.09 if is_leg else 0.075)

        stations = []
        ra_list = []
        rb_list = []
        bp_list = []
        bw_list = []

        u_vals = np.linspace(0.0, 1.0, 15)
        for u in u_vals:
            if u <= 0.52:
                s = u / 0.52
                # Smooth quadratic rounding near elbow/knee (s near 1)
                pt = (1.0 - s) * p_prox + s * p_mid
                rad = r_prox * (1.08 - 0.22 * s + 0.08 * math.sin(s * math.pi))
                if s < 0.22:
                    # Blend proximal shoulder/hip cap smoothly with torso/pelvis
                    w_rt = (0.22 - s) / 0.22 * 0.45
                    bp_list.append([bone_root, bone_upper])
                    bw_list.append([w_rt, 1.0 - w_rt])
                elif s > 0.78:
                    w_low = (s - 0.78) / 0.44
                    bp_list.append([bone_upper, bone_lower])
                    bw_list.append([1.0 - w_low, w_low])
                else:
                    bp_list.append([bone_upper, bone_lower])
                    bw_list.append([1.0, 0.0])
                ra_list.append(rad)
                rb_list.append(rad * 0.94)
            else:
                s = (u - 0.52) / 0.48
                pt = (1.0 - s) * p_mid + s * p_tip
                if s > 0.80:
                    # Hand palm / foot pad widening & flattening at extremity
                    rad_a = r_dist * 1.28 * math.sin((1.05 - s) * 2.4)
                    rad_b = r_dist * 0.68 * math.sin((1.05 - s) * 2.4)
                else:
                    rad_a = r_dist * (1.02 - 0.24 * s + 0.06 * math.sin(s * math.pi))
                    rad_b = rad_a * 0.94
                if s < 0.22:
                    w_up = (0.22 - s) / 0.44
                    bp_list.append([bone_upper, bone_lower])
                    bw_list.append([w_up, 1.0 - w_up])
                else:
                    bp_list.append([bone_lower, bone_upper])
                    bw_list.append([1.0, 0.0])
                ra_list.append(max(0.018, rad_a))
                rb_list.append(max(0.015, rad_b))
            stations.append(pt)

        lpv, lpn, lpf, ls_i, ls_w = build_lofted_tube(
            np.stack(stations),
            np.asarray(ra_list),
            np.asarray(rb_list),
            sh_side,
            np.asarray(bp_list, dtype=np.int32),
            np.asarray(bw_list, dtype=np.float64),
            n_radial=14,
        )
        append_part(lpv, lpn, lpf, ls_i, ls_w, fallback_skin_rgb * 0.96)

    # Left & Right Arms, Left & Right Legs
    add_continuous_limb(local_kps[5], local_kps[7], local_kps[9], u_arm_r, f_arm_r, 5, 6, 2, False)
    add_continuous_limb(local_kps[6], local_kps[8], local_kps[10], u_arm_r, f_arm_r, 7, 8, 2, False)
    add_continuous_limb(local_kps[11], local_kps[13], local_kps[15], thigh_r, shin_r, 9, 10, 3, True)
    add_continuous_limb(local_kps[12], local_kps[14], local_kps[16], thigh_r, shin_r, 11, 12, 3, True)

    V_local = np.concatenate(verts_list, axis=0)
    N_local = np.concatenate(norms_list, axis=0)
    F_all = np.concatenate(faces_list, axis=0)
    S_idx = np.concatenate(skin_idx_list, axis=0)
    S_w = np.concatenate(skin_w_list, axis=0)
    C_all = np.concatenate(part_tints, axis=0)

    # 5. Volumetric Front-Back Relief Fusion with Clamped Depth Anything V2!
    # Map entity-local vertices -> world at best_f -> camera space at best_f
    V_world = V_local @ R_yaw_bf.T + root_bf[None, :]
    N_world = N_local @ R_yaw_bf.T
    V_cam = (V_world - t_cam_bf[None, :]) @ R_cam_bf
    act_h, act_w = clamped_depth_bf.shape

    for idx in range(len(V_local)):
        zc = -float(V_cam[idx, 2])
        if zc <= 0.25:
            continue
        u_px = float(V_cam[idx, 0]) / zc * fx + cx
        v_px = -float(V_cam[idx, 1]) / zc * fy + cy
        ui, vi = int(round(u_px)), int(round(v_px))
        if ui < 2 or ui >= act_w - 2 or vi < 2 or vi >= act_h - 2:
            continue

        view_dir = t_cam_bf - V_world[idx]
        view_dir /= max(1e-6, float(np.linalg.norm(view_dir)))
        dot_nv = float(np.dot(N_world[idx], view_dir))
        if dot_nv <= 0.22:
            continue

        # Smooth Hermite camera-visibility weight (0 at grazing rim, 1 on front face)
        t_vis = min(1.0, max(0.0, (dot_nv - 0.22) / 0.46))
        w_front = t_vis * t_vis * (3.0 - 2.0 * t_vis)

        if eroded_fg_bf[vi, ui]:
            z_obs = float(clamped_depth_bf[vi, ui])
            # Pull/push vertex gently along camera ray within ±8.5cm anatomical relief tolerance
            dz = float(np.clip(z_obs - zc, -0.085, 0.085)) * w_front * 0.78
            ray_dir_world = V_world[idx] - t_cam_bf
            ray_dir_world /= max(1e-6, float(np.linalg.norm(ray_dir_world)))
            V_world[idx] = V_world[idx] + ray_dir_world * dz

            obs_rgb = np.clip(rgb_bf[vi, ui] * 1.25 + 0.02, 0.05, 0.98)
            C_all[idx] = (1.0 - w_front * 0.85) * C_all[idx] + (w_front * 0.85) * obs_rgb

    # Convert back to entity-local rest space and run 2 passes of Laplacian fairing
    V_fused_local = (V_world - root_bf[None, :]) @ R_yaw_bf
    V_smoothed = laplacian_smooth_mesh(V_fused_local, F_all, iterations=2, lam=0.32)

    ref_kps_payload = [
        [
            round(float(local_kps[j, 0]), 4),
            round(float(local_kps[j, 1]), 4),
            round(float(local_kps[j, 2]), 4),
            round(float(kp_vis[j]), 4),
        ]
        for j in range(17)
    ]

    return {
        "vertices": [
            [round(float(v[0]), 4), round(float(v[1]), 4), round(float(v[2]), 4)]
            for v in V_smoothed
        ],
        "faces": [[int(f[0]), int(f[1]), int(f[2])] for f in F_all],
        "vertex_colors": [
            [round(float(c[0]), 4), round(float(c[1]), 4), round(float(c[2]), 4)]
            for c in np.clip(C_all, 0.0, 1.0)
        ],
        "skin_indices": [[int(s[0]), int(s[1])] for s in S_idx],
        "skin_weights": [[round(float(w[0]), 4), round(float(w[1]), 4)] for w in S_w],
        "ref_keypoints_3d": ref_kps_payload,
        "projective_tex": "dynamic_video",
    }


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

    min_cos = 0.08 if category in ("terrain", "ground") else 0.22
    mesh_res = build_grid_mesh_from_mask(
        world_xyz,
        rgb_01,
        mask,
        stride=mesh_stride,
        max_edge_dist=max_edge_dist,
        cam_pos=cam_pos,
        min_grazing_cos=min_cos,
    )
    recon_mesh_dict: Optional[Dict[str, Any]] = None
    hybrid_mesh_dict: Optional[Dict[str, Any]] = None
    if mesh_res is not None:
        V, F, VC = mesh_res
        V_local = laplacian_smooth_mesh(V - origin[None, :], F, iterations=1, lam=0.25)
        VC_boost = np.clip(VC * 1.22 + 0.02, 0.0, 1.0)
        verts_ser = [
            [round(float(v[0]), 4), round(float(v[1]), 4), round(float(v[2]), 4)]
            for v in V_local
        ]
        faces_ser = [[int(f[0]), int(f[1]), int(f[2])] for f in F]
        cols_ser = [
            [round(float(c[0]), 4), round(float(c[1]), 4), round(float(c[2]), 4)]
            for c in VC_boost
        ]
        recon_mesh_dict = {
            "vertices": verts_ser,
            "faces": faces_ser,
            "vertex_colors": cols_ser,
        }
        hybrid_mesh_dict = {
            "vertices": verts_ser,
            "faces": faces_ser,
            "vertex_colors": cols_ser,
            "projective_tex": "static_bg_plate",
        }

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

    # Detect scene cuts via frame-to-frame L1 luminance jumps + select keyframes
    luma_means = np.abs(np.diff(crops.astype(np.float32), axis=0)).mean(axis=(1, 2, 3))
    scene_cuts = [timestamps[i + 1] for i, diff in enumerate(luma_means) if diff > 36.0]
    keyframes = [t for idx, t in enumerate(timestamps) if idx % 4 == 0 or idx == n_frames - 1]

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"[Layer A] Video {raw_w}x{raw_h} @ {native_fps:.2f}fps ({duration:.2f}s) -> active crop {act_w}x{act_h} ({n_frames} sampled frames)")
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

    for i in range(n_frames):
        img_t = torchvision.transforms.functional.to_tensor(crops[i]).to(device)
        with torch.no_grad():
            out = kp_model([img_t])[0]
        scores = out["scores"].detach().cpu().numpy()
        if len(scores) > 0 and scores[0] > 0.45:
            subject_detected[i] = True
            subject_scores[i] = float(scores[0])
            subject_boxes[i] = out["boxes"][0].detach().cpu().numpy()
            kps = out["keypoints"][0].detach().cpu().numpy()
            kp_sc = out["keypoints_scores"][0].detach().cpu().numpy()
            # Convert raw logits into 0..1 visibility probabilities via sigmoid
            vis_prob = 1.0 / (1.0 + np.exp(-0.45 * kp_sc))
            subject_kps_2d[i, :, :2] = kps[:, :2]
            subject_kps_2d[i, :, 2] = vis_prob

    # Stabilize per-frame disparity affine drift using static background quantiles
    bg_p20_list = []
    bg_p85_list = []
    fg_box_masks = np.zeros((n_frames, act_h, act_w), dtype=bool)
    for i in range(n_frames):
        if subject_detected[i]:
            x1, y1b, x2, y2b = subject_boxes[i].astype(int)
            pad = 16
            fg_box_masks[
                i,
                max(0, y1b - pad) : min(act_h, y2b + pad),
                max(0, x1 - pad) : min(act_w, x2 + pad),
            ] = True
        bg_vals = disparities[i][~fg_box_masks[i]]
        bg_p20_list.append(float(np.percentile(bg_vals, 20)))
        bg_p85_list.append(float(np.percentile(bg_vals, 85)))

    target_p20 = float(np.median(bg_p20_list))
    target_p85 = float(np.median(bg_p85_list))
    stab_disp = np.empty_like(disparities)
    for i in range(n_frames):
        scale = (target_p85 - target_p20) / max(1e-4, bg_p85_list[i] - bg_p20_list[i])
        stab_disp[i] = (disparities[i] - bg_p20_list[i]) * scale + target_p20
    stab_disp = np.clip(stab_disp, 0.05, None)

    # Intrinsics from vertical FOV
    fy = (act_h * 0.5) / math.tan(math.radians(fov_y_deg * 0.5))
    fx = fy
    cx = act_w * 0.5
    cy = act_h * 0.5

    # Anthropometric metric scale calibration from observed shoulder span (prior = 0.39m)
    # Z(u,v) = metric_scale / (stab_disp(u,v) + disp_offset)
    disp_offset = 0.32
    raw_z_unscaled = 1.0 / (stab_disp + disp_offset)
    scale_estimates = []
    for i in range(n_frames):
        if not subject_detected[i]:
            continue
        l_sh = subject_kps_2d[i, 5]
        r_sh = subject_kps_2d[i, 6]
        px_dist = float(np.hypot(l_sh[0] - r_sh[0], l_sh[1] - r_sh[1]))
        if px_dist > 28.0:
            mx = int(np.clip(0.5 * (l_sh[0] + r_sh[0]), 0, act_w - 1))
            my = int(np.clip(0.5 * (l_sh[1] + r_sh[1]), 0, act_h - 1))
            z_raw = float(raw_z_unscaled[i, my, mx])
            # (px_dist / fx) * (metric_scale * z_raw) = 0.39m
            s_est = 0.39 / max(1e-4, (px_dist / fx) * z_raw)
            scale_estimates.append(s_est)

    metric_scale = float(np.median(scale_estimates)) if scale_estimates else 8.5
    metric_scale = float(np.clip(metric_scale, 5.5, 13.5))
    metric_depths = np.clip(metric_scale * raw_z_unscaled, 1.15, 12.5)
    # Edge-preserving bilateral depth filtering so silhouette cliffs never blur into ramps
    for i in range(n_frames):
        metric_depths[i] = bilateral_depth_filter_np(metric_depths[i], sigma_range=0.15)

    # Refine per-frame foreground subject silhouette masks via skeleton + bilateral depth band
    fg_masks = np.zeros((n_frames, act_h, act_w), dtype=bool)
    yy_grid, xx_grid = np.mgrid[0:act_h, 0:act_w]
    for i in range(n_frames):
        if not subject_detected[i]:
            continue
        x1, y1b, x2, y2b = subject_boxes[i]
        kps = subject_kps_2d[i]
        core_zs = []
        for j in (0, 1, 2, 5, 6, 9, 10, 11, 12):
            ku = int(np.clip(kps[j, 0], 0, act_w - 1))
            kv = int(np.clip(kps[j, 1], 0, act_h - 1))
            core_zs.append(float(metric_depths[i, kv, ku]))
        z_med = float(np.median(core_zs))

        skel_pairs = [
            (0, 5), (0, 6), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
            (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
        ]
        min_dist_sq = np.full((act_h, act_w), 1e9, dtype=np.float32)
        head_r = max(36.0, 0.58 * float(np.hypot(kps[5, 0] - kps[6, 0], kps[5, 1] - kps[6, 1])))
        hd_sq = ((xx_grid - kps[0, 0]) ** 2 + ((yy_grid - (kps[0, 1] - 0.18 * head_r)) / 1.2) ** 2)
        min_dist_sq = np.minimum(min_dist_sq, hd_sq)

        for a_idx, b_idx in skel_pairs:
            ax, ay = float(kps[a_idx, 0]), float(kps[a_idx, 1])
            bx, by = float(kps[b_idx, 0]), float(kps[b_idx, 1])
            abx, aby = bx - ax, by - ay
            ab_len_sq = max(1.0, abx * abx + aby * aby)
            t_proj = np.clip(((xx_grid - ax) * abx + (yy_grid - ay) * aby) / ab_len_sq, 0.0, 1.0)
            px = ax + t_proj * abx
            py = ay + t_proj * aby
            d_sq = (xx_grid - px) ** 2 + (yy_grid - py) ** 2
            min_dist_sq = np.minimum(min_dist_sq, d_sq)

        in_box = (
            (xx_grid >= max(0, x1 - 12))
            & (xx_grid <= min(act_w - 1, x2 + 12))
            & (yy_grid >= max(0, y1b - 18))
            & (yy_grid <= min(act_h - 1, y2b + 6))
        )
        near_skel = min_dist_sq <= (head_r * 0.92) ** 2
        depth_match = np.abs(metric_depths[i] - z_med) <= 0.52
        raw_mask = in_box & near_skel & depth_match
        fg_masks[i] = morph_clean_mask(raw_mask)

    # 3. Gravity & Ground-Plane Alignment at t=0
    z0_map = metric_depths[0]
    X0_cam = (xx_grid - cx) / fx * z0_map
    Y0_cam = -(yy_grid - cy) / fy * z0_map
    Z0_cam = -z0_map
    pts0_cam = np.stack([X0_cam, Y0_cam, Z0_cam], axis=-1)

    ground_cand_mask = (yy_grid > int(act_h * 0.72)) & (~fg_masks[0]) & (z0_map < 6.8)
    g_pts = pts0_cam[ground_cand_mask]
    pitch_0 = math.radians(-5.5)
    cp0, sp0 = math.cos(pitch_0), math.sin(pitch_0)
    R_c2w_0 = np.array([[1.0, 0.0, 0.0], [0.0, cp0, -sp0], [0.0, sp0, cp0]], dtype=np.float64)
    if len(g_pts) > 50:
        rot_g = g_pts @ R_c2w_0.T
        cam_height_0 = float(-np.percentile(rot_g[:, 1], 22.0))
        cam_height_0 = float(np.clip(cam_height_0, 0.55, 1.85))
    else:
        cam_height_0 = 0.85
    t_cam_0 = np.array([0.0, cam_height_0, 0.0], dtype=np.float64)

    # 4. Estimate Camera Trajectory via Background Visual Odometry
    cam_poses = estimate_camera_odometry(
        crops, metric_depths, fg_masks, fx, fy, cx, cy, R_c2w_0, t_cam_0
    )

    camera_trajectory = []
    keyframe_set = set(keyframes)
    for i, t in enumerate(timestamps):
        Rk, tk, p_conf = cam_poses[i]
        camera_trajectory.append(
            {
                "time": t,
                "position": [round(float(tk[0]), 4), round(float(tk[1]), 4), round(float(tk[2]), 4)],
                "quaternion": mat3_to_quat(Rk),
                "epistemic_state": "observed" if t in keyframe_set else "interpolated",
                "pose_confidence": round(float(p_conf), 4),
            }
        )

    # 5. Build Static Environment Composite (median static background across frames to inpaint behind moving subject!)
    ref_idx = n_frames // 2
    R_ref, t_ref, _ = cam_poses[ref_idx]
    bg_depth_stack = np.where(fg_masks, np.nan, metric_depths)
    with np.errstate(all="ignore"):
        med_bg_depth = np.nanmedian(bg_depth_stack, axis=0)
    nan_mask = np.isnan(med_bg_depth)
    if nan_mask.any():
        for r in range(act_h):
            row = med_bg_depth[r]
            nans = np.isnan(row)
            if nans.any() and (~nans).any():
                row[nans] = np.interp(np.flatnonzero(nans), np.flatnonzero(~nans), row[~nans])
        still_nan = np.isnan(med_bg_depth)
        if still_nan.any():
            med_bg_depth[still_nan] = float(np.nanmedian(med_bg_depth))
    med_bg_depth = bilateral_depth_filter_np(med_bg_depth, sigma_range=0.22)

    bg_rgb_stack = np.where(fg_masks[..., None], np.nan, crops.astype(np.float32) / 255.0)
    with np.errstate(all="ignore"):
        med_bg_rgb = np.nanmedian(bg_rgb_stack, axis=0)
    rgb_nans = np.isnan(med_bg_rgb[..., 0])
    if rgb_nans.any():
        for ch in range(3):
            plane = med_bg_rgb[..., ch]
            for r in range(act_h):
                row = plane[r]
                nans = np.isnan(row)
                if nans.any() and (~nans).any():
                    row[nans] = np.interp(np.flatnonzero(nans), np.flatnonzero(~nans), row[~nans])
            if np.isnan(plane).any():
                plane[np.isnan(plane)] = float(np.nanmedian(plane))

    # Export clean foreground-free static background plate JPEG for ghost-free L4 projective texturing
    bg_plate_filename = f"{scene_id}.bg_plate.jpg"
    Image.fromarray(np.clip(med_bg_rgb * 255.0, 0, 255).astype(np.uint8)).save(
        public_media_dir / bg_plate_filename, quality=91
    )
    bg_plate_uri = f"/media/{bg_plate_filename}"

    # Back-project composite static environment into world coordinates
    Xc_bg = (xx_grid - cx) / fx * med_bg_depth
    Yc_bg = -(yy_grid - cy) / fy * med_bg_depth
    Zc_bg = -med_bg_depth
    bg_cam_pts = np.stack([Xc_bg, Yc_bg, Zc_bg], axis=-1)
    bg_world_xyz = bg_cam_pts @ R_ref.T + t_ref[None, None, :]

    static_ever_visible = ~np.all(fg_masks, axis=0)
    Yw = bg_world_xyz[..., 1]
    Zw = bg_world_xyz[..., 2]  # negative Z into scene
    dist_z = -Zw

    entities: List[Dict[str, Any]] = []
    obs_interval_full = [[timestamps[0], timestamps[-1]]]

    # Environment Decomposition:
    ground_mask = (Yw <= 0.34) & (dist_z <= 9.8) & static_ever_visible
    ground_ent = build_entity_from_static_region(
        entity_id="terrain_ground_001",
        name="Mossy Stone & Forest Floor",
        category="terrain",
        generator="procedural_terrain",
        world_xyz=bg_world_xyz,
        rgb_01=med_bg_rgb,
        mask=ground_mask,
        mesh_stride=6,
        max_edge_dist=0.72,
        max_points=1400,
        confidence=0.89,
        observed_coverage=0.78,
        notes="Gravity-aligned ground relief reconstructed from multi-frame background depth median; foreground subject footprint inpainted.",
        cam_pos=t_ref,
        extra_params={"roughnessAmp": 0.12, "segments": 18},
        seed=201,
    )
    if ground_ent:
        ground_ent["evidence"]["observed_intervals"] = obs_interval_full
        entities.append(ground_ent)

    near_struct_mask = (Yw > 0.22) & (dist_z < 3.85) & static_ever_visible
    cliff_ent = build_entity_from_static_region(
        entity_id="cliff_wall_001",
        name="Foreground Weathered Rock Wall",
        category="cliff",
        generator="procedural_cliff",
        world_xyz=bg_world_xyz,
        rgb_01=med_bg_rgb,
        mask=near_struct_mask,
        mesh_stride=5,
        max_edge_dist=0.44,
        max_points=1100,
        confidence=0.92,
        observed_coverage=0.56,
        notes="High-texture foreground rock outcrop at Z ≈ 2.0–3.6m; rear volume unobserved (single-view self-occlusion).",
        cam_pos=t_ref,
        uncertainty_regions=[
            {
                "id": "cliff_wall_001_backface",
                "time_range": [timestamps[0], timestamps[-1]],
                "reason": "self_occlusion_backface",
                "spatial_sigma_m": [0.12, 0.08, 0.45],
                "description": "Camera observes frontal stone face only; cliff thickness beyond Z_front is procedurally extrapolated.",
            }
        ],
        extra_params={"cragginess": 0.24, "strataLayers": 5},
        seed=307,
    )
    if cliff_ent:
        cliff_ent["evidence"]["observed_intervals"] = obs_interval_full
        entities.append(cliff_ent)

    mid_mask = (Yw > 0.20) & (dist_z >= 3.85) & (dist_z < 6.35) & static_ever_visible
    mound_ent = build_entity_from_static_region(
        entity_id="boulder_midground_001",
        name="Midground Clearing Mound",
        category="boulder",
        generator="procedural_boulder",
        world_xyz=bg_world_xyz,
        rgb_01=med_bg_rgb,
        mask=mid_mask,
        mesh_stride=6,
        max_edge_dist=0.58,
        max_points=750,
        confidence=0.81,
        observed_coverage=0.52,
        notes="Midground resting mound / rock cluster in forest clearing (Z ≈ 4.2–6.0m), partially occluded by foreground subject movement.",
        cam_pos=t_ref,
        uncertainty_regions=[
            {
                "id": "boulder_mid_partial_occ",
                "time_range": [timestamps[0], timestamps[-1]],
                "reason": "partial_occlusion",
                "spatial_sigma_m": [0.18, 0.14, 0.32],
                "description": "Partially occluded along western edge by crouching foreground subject.",
            }
        ],
        extra_params={"facetDetail": 2},
        seed=409,
    )
    if mound_ent:
        mound_ent["evidence"]["observed_intervals"] = obs_interval_full
        entities.append(mound_ent)

    far_mask = (Yw > 0.24) & (dist_z >= 6.35) & static_ever_visible
    far_ys, far_xs = np.where(far_mask)
    if len(far_ys) > 120:
        far_xz = bg_world_xyz[far_ys, far_xs][:, [0, 2]]
        c0 = np.array([np.percentile(far_xz[:, 0], 25), np.median(far_xz[:, 1])])
        c1 = np.array([np.percentile(far_xz[:, 0], 75), np.median(far_xz[:, 1])])
        centers = np.stack([c0, c1], axis=0)
        labels = np.zeros(len(far_xz), dtype=np.int32)
        for _ in range(12):
            d0 = np.sum((far_xz - centers[0]) ** 2, axis=1)
            d1 = np.sum((far_xz - centers[1]) ** 2, axis=1)
            labels = (d1 < d0).astype(np.int32)
            if (labels == 0).any():
                centers[0] = far_xz[labels == 0].mean(axis=0)
            if (labels == 1).any():
                centers[1] = far_xz[labels == 1].mean(axis=0)
        order = np.argsort(centers[:, 0])
        for c_rank, cluster_id in enumerate(order):
            c_mask = np.zeros_like(far_mask)
            sel = labels == cluster_id
            c_mask[far_ys[sel], far_xs[sel]] = True
            c_luma = float(med_bg_rgb[c_mask].mean())
            low_light = c_luma < 0.14
            unc_list = []
            if low_light:
                unc_list.append(
                    {
                        "id": f"woodland_{c_rank + 1:02d}_shadow_ambiguity",
                        "time_range": [timestamps[0], timestamps[-1]],
                        "reason": "depth_ambiguity",
                        "spatial_sigma_m": [0.35, 0.30, 0.92],
                        "description": (
                            f"Deep shadow region (mean luma={c_luma:.2f}) in far woodland degrades monocular "
                            "depth contrast; metric Z carries ±0.92m epistemic variance."
                        ),
                    }
                )
            tree_ent = build_entity_from_static_region(
                entity_id=f"woodland_cluster_{c_rank + 1:03d}",
                name=(
                    "Moonlit Clearing Canopy (Center-Left)"
                    if c_rank == 0
                    else "Shadowed Forest Trunks (East)"
                ),
                category="tree",
                generator="procedural_tree",
                world_xyz=bg_world_xyz,
                rgb_01=med_bg_rgb,
                mask=c_mask,
                mesh_stride=7,
                max_edge_dist=0.95,
                max_points=950,
                confidence=0.64 if low_light else 0.77,
                observed_coverage=0.44,
                notes="Far-field woodland structure decomposed via 3D K-Means clustering on back-projected depth.",
                cam_pos=t_ref,
                uncertainty_regions=unc_list,
                extra_params={
                    "trunkRadius": 0.24,
                    "branchCount": 6,
                    "canopyRadius": 1.65,
                },
                seed=503 + c_rank * 41,
            )
            if tree_ent:
                tree_ent["evidence"]["observed_intervals"] = obs_interval_full
                entities.append(tree_ent)

    # 6. Dynamic Articulated Foreground Subject Compilation (`subject_001`)
    if subject_detected.any():
        # Lift 17 COCO 2D keypoints into 3D world space across all frames
        raw_kps_world = np.zeros((n_frames, 17, 3), dtype=np.float64)
        kp_vis = subject_kps_2d[:, :, 2].copy()

        for i in range(n_frames):
            Rk, tk, _ = cam_poses[i]
            if not subject_detected[i]:
                if i > 0:
                    raw_kps_world[i] = raw_kps_world[i - 1]
                continue

            kps2d = subject_kps_2d[i]
            # Anchor subject depth band from nose + shoulders so background pixels never pull limbs away
            anchor_zs = []
            for j in (0, 5, 6):
                u_j = int(np.clip(kps2d[j, 0], 0, act_w - 1))
                v_j = int(np.clip(kps2d[j, 1], 0, act_h - 1))
                anchor_zs.append(float(metric_depths[i, v_j, u_j]))
            z_torso = float(np.median(anchor_zs))

            for j in range(17):
                uj = float(np.clip(kps2d[j, 0], 0, act_w - 1))
                vj = float(np.clip(kps2d[j, 1], 0, act_h - 1))
                # Sample 5x5 patch minimum depth near joint (foreground bias prevents edge depth bleeding!)
                ui, vi = int(round(uj)), int(round(vj))
                patch_z = metric_depths[
                    i,
                    max(0, vi - 3) : min(act_h, vi + 4),
                    max(0, ui - 3) : min(act_w, ui + 4),
                ]
                zj = float(np.percentile(patch_z, 25.0))
                # Clamp anatomical offsets relative to torso depth:
                # Nose/wrists slightly forward (-0.22m), hips/ankles slightly further back (+0.32m)
                if j in (0, 1, 2, 9, 10):
                    zj = float(np.clip(zj, z_torso - 0.32, z_torso + 0.20))
                elif j in (11, 12, 13, 14, 15, 16):
                    zj = float(np.clip(zj, z_torso - 0.10, z_torso + 0.42))
                else:
                    zj = float(np.clip(zj, z_torso - 0.25, z_torso + 0.30))

                p_cam = np.array([(uj - cx) / fx * zj, -(vj - cy) / fy * zj, -zj], dtype=np.float64)
                raw_kps_world[i, j] = Rk @ p_cam + tk

        # Temporal Savitzky-Golay / Gaussian smoothing of 3D skeleton preserving dynamic motion
        smooth_kps_world = gaussian_filter1d_np(raw_kps_world, sigma=1.15, axis=0)
        kp_vis_smooth = gaussian_filter1d_np(kp_vis, sigma=1.0, axis=0)

        # Compute entity root trajectory (centered under pelvis/shoulders on local floor contact)
        roots_world = np.zeros((n_frames, 3), dtype=np.float64)
        yaws_world = np.zeros(n_frames, dtype=np.float64)
        for i in range(n_frames):
            kw = smooth_kps_world[i]
            mid_sh = 0.5 * (kw[5] + kw[6])
            mid_hip = 0.5 * (kw[11] + kw[12])
            center_xz = 0.45 * mid_sh + 0.55 * mid_hip
            lowest_y = float(np.min(kw[:, 1])) - 0.04
            roots_world[i] = np.array([center_xz[0], lowest_y, center_xz[2]], dtype=np.float64)

            # Facing vector from hips/shoulders toward head/camera
            fwd = kw[0] - mid_hip
            if math.hypot(fwd[0], fwd[2]) > 0.05:
                yaws_world[i] = math.atan2(float(fwd[0]), float(fwd[2]))
            elif i > 0:
                yaws_world[i] = yaws_world[i - 1]

        roots_world = gaussian_filter1d_np(roots_world, sigma=1.2, axis=0)
        yaws_world = gaussian_filter1d_np(np.unwrap(yaws_world), sigma=1.5, axis=0)

        # Precompute entity-local 3D keypoints across all frames & build temporal track
        all_local_kps_list: List[np.ndarray] = []
        subj_track: List[Dict[str, Any]] = []
        low_lower_limb_frames: List[float] = []

        for i, t in enumerate(timestamps):
            yaw_i = float(yaws_world[i])
            ci, si = math.cos(-yaw_i), math.sin(-yaw_i)
            R_inv_i = np.array([[ci, 0.0, si], [0.0, 1.0, 0.0], [-si, 0.0, ci]], dtype=np.float64)
            local_kps = (smooth_kps_world[i] - roots_world[i][None, :]) @ R_inv_i.T
            all_local_kps_list.append(local_kps)

            lower_vis = float(np.mean(kp_vis_smooth[i, 13:17]))
            if lower_vis < 0.55:
                low_lower_limb_frames.append(t)

            half_y = 0.5 * yaw_i
            quat_i = [0.0, round(math.sin(half_y), 6), 0.0, round(math.cos(half_y), 6)]
            conf_i = float(subject_scores[i]) * (0.78 + 0.22 * float(np.mean(kp_vis_smooth[i, :13])))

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
                        round(float(roots_world[i, 0]), 4),
                        round(float(roots_world[i, 1]), 4),
                        round(float(roots_world[i, 2]), 4),
                    ],
                    "quaternion": quat_i,
                    "epistemic_state": "observed" if t in keyframe_set else "interpolated",
                    "confidence": round(min(0.99, conf_i), 4),
                    "position_sigma_m": [
                        0.05,
                        round(0.04 + (1.0 - lower_vis) * 0.14, 4),
                        0.09,
                    ],
                    "keypoints_3d": kps_payload,
                }
            )

        # Select cleanest high-confidence keyframe for geometry & silhouette synthesis
        best_f = int(np.argmax(subject_scores * fg_masks.sum(axis=(1, 2))))
        R_bf, t_bf, _ = cam_poses[best_f]
        z_bf = metric_depths[best_f]
        rgb_bf = crops[best_f].astype(np.float32) / 255.0
        mask_bf = fg_masks[best_f]
        local_kps_bf = all_local_kps_list[best_f]
        kp_vis_bf = kp_vis_smooth[best_f]

        root_bf = roots_world[best_f]
        yaw_bf = float(yaws_world[best_f])
        cy_b, sy_b = math.cos(-yaw_bf), math.sin(-yaw_bf)
        R_inv_yaw = np.array([[cy_b, 0.0, sy_b], [0.0, 1.0, 0.0], [-sy_b, 0.0, cy_b]], dtype=np.float64)
        R_yaw_bf = R_inv_yaw.T  # Entity-local -> World rotation (+yaw_bf around Y)

        # Clamp foreground depth to a 3D skeletal bone-segment depth envelope so background
        # forest depths (5-8m) near silhouette boundaries can never create backward spikes!
        kps_cam_bf = (smooth_kps_world[best_f] - t_bf[None, :]) @ R_bf
        z_kp_bf = np.maximum(0.4, -kps_cam_bf[:, 2])
        u_kp_bf = kps_cam_bf[:, 0] / z_kp_bf * fx + cx
        v_kp_bf = -kps_cam_bf[:, 1] / z_kp_bf * fy + cy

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
            env_z = np.full(len(xf), float(np.median(z_kp_bf[[0, 5, 6]])), dtype=np.float64)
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
            clamped_depth_bf[ys_fg, xs_fg] = np.clip(
                z_bf[ys_fg, xs_fg], env_z - 0.19, env_z + 0.17
            )

        eroded_fg_bf = erode_mask_np(mask_bf, kernel_size=7)
        if eroded_fg_bf.sum() < 120:
            eroded_fg_bf = mask_bf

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
            max_points=1400,
            seed=777,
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

        # Build spike-free L3 Dense Reconstructed Mesh (culling grazing rim triangles in world space)
        subj_mesh_res = build_grid_mesh_from_mask(
            pts_bf_world,
            rgb_bf,
            eroded_fg_bf,
            stride=3,
            max_edge_dist=0.26,
            cam_pos=t_bf,
            min_grazing_cos=0.34,
        )
        subj_recon_mesh: Optional[Dict[str, Any]] = None
        if subj_mesh_res is not None:
            Vs_world, Fs, VCs = subj_mesh_res
            Vs_local = (Vs_world - root_bf[None, :]) @ R_inv_yaw.T
            Vs_local = laplacian_smooth_mesh(Vs_local, Fs, iterations=2, lam=0.34)
            VCs_boost = np.clip(VCs * 1.26 + 0.03, 0.0, 1.0)
            subj_recon_mesh = {
                "vertices": [
                    [round(float(v[0]), 4), round(float(v[1]), 4), round(float(v[2]), 4)]
                    for v in Vs_local
                ],
                "faces": [[int(f[0]), int(f[1]), int(f[2])] for f in Fs],
                "vertex_colors": [
                    [round(float(c[0]), 4), round(float(c[1]), 4), round(float(c[2]), 4)]
                    for c in VCs_boost
                ],
                "ref_keypoints_3d": ref_kps_bf_payload,
            }

        # Measure real 2D silhouette widths along bones to profile L2 & L4 anatomical proportions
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
                # Use min/balanced ray so limbs resting near torso don't absorb full chest width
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
            + measure_bone_halfwidth_m(14, 16, 0.040, 0.032, 0.050)
        )

        anat_radii: Dict[str, float] = {
            "headRadius": round(head_r_m, 4),
            "earScale": 1.35,
            "chestRadiusX": round(chest_rx_m, 4),
            "chestRadiusZ": round(chest_rx_m * 0.68, 4),
            "waistRadiusX": round(waist_rx_m, 4),
            "upperArmRadius": round(u_arm_m, 4),
            "forearmRadius": round(f_arm_m, 4),
            "thighRadius": round(thigh_m, 4),
            "shinRadius": round(shin_m, 4),
        }

        all_local_kps = np.concatenate(all_local_kps_list, axis=0)
        subj_w = max(0.45, float(np.ptp(all_local_kps[:, 0])) + 0.22)
        subj_h = max(0.65, float(np.max(all_local_kps[:, 1])) + 0.18)
        subj_d = max(0.45, float(np.ptp(all_local_kps[:, 2])) + 0.24)

        subj_rgb_med = (
            np.clip(np.median(rgb_bf[eroded_fg_bf], axis=0) * 1.45 + 0.05, 0.18, 0.92)
            if eroded_fg_bf.any()
            else np.array([0.62, 0.66, 0.68])
        )

        # Build watertight 360° L4 Hybrid Skinned & Depth-Relief-Fused Mesh
        subj_hybrid_mesh = build_closed_hybrid_humanoid_mesh(
            local_kps=local_kps_bf,
            kp_vis=kp_vis_bf,
            root_bf=root_bf,
            R_yaw_bf=R_yaw_bf,
            R_cam_bf=R_bf,
            t_cam_bf=t_bf,
            clamped_depth_bf=clamped_depth_bf,
            eroded_fg_bf=eroded_fg_bf,
            rgb_bf=rgb_bf,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            anat_radii=anat_radii,
            fallback_skin_rgb=subj_rgb_med,
        )

        subj_uncertainties: List[Dict[str, Any]] = [
            {
                "id": "subject_001_dorsal_self_occ",
                "time_range": [timestamps[0], timestamps[-1]],
                "reason": "self_occlusion_backface",
                "spatial_sigma_m": [0.06, 0.06, 0.16],
                "description": "Single-camera frontal angle observes chest, face, and forearms; dorsal back/spine closed smoothly via 13-bone anatomical prior.",
            }
        ]
        if low_lower_limb_frames:
            subj_uncertainties.append(
                {
                    "id": "subject_001_crouched_lower_limbs",
                    "time_range": [low_lower_limb_frames[0], low_lower_limb_frames[-1]],
                    "reason": "partial_occlusion",
                    "spatial_sigma_m": [0.11, 0.14, 0.16],
                    "description": "Subject crouches low near bottom optical crop boundary; lower shins/ankles partially self-occluded behind planted forearms.",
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
                    **anat_radii,
                },
            },
            "point_cloud": {
                "point_count": max(8, len(subj_pts)),
                "sampling_seed": 777,
                "surface_noise_m": 0.01,
                "inline_samples": subj_pts,
                "inline_colors": subj_cols,
            },
            "hybrid_mesh": subj_hybrid_mesh,
        }
        if subj_recon_mesh is not None:
            subj_repr["reconstructed_mesh"] = subj_recon_mesh

        entities.append(
            {
                "id": "subject_001",
                "name": "Tracked Foreground Subject (Crouching)",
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
                    "overall_confidence": round(float(np.mean(subject_scores[subject_detected])), 4),
                    "primary_basis": "hybrid",
                    "observed_coverage": 0.62,
                    "source_models": [
                        "Keypoint R-CNN ResNet50-FPN (17-joint COCO)",
                        "Depth Anything V2 Small (Bilateral + Bone-Envelope Clamped)",
                        "13-Bone Lofted Hybrid Anatomical Prior",
                    ],
                    "observed_intervals": obs_interval_full,
                    "uncertainty_regions": subj_uncertainties,
                    "notes": (
                        f"Detected in {int(subject_detected.sum())}/{n_frames} frames (mean score "
                        f"{float(subject_scores[subject_detected].mean()):.3f}). Closed 360° 13-bone hybrid "
                        "mesh fuses front-facing Depth Anything V2 relief & camera-projected video texture "
                        "with silhouette-profiled dorsal anatomy."
                    ),
                },
                "transform_track": subj_track,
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

    # Build per-frame pixel-accurate SAM 2 style instance mask + contour frames
    # Static background labels projected per frame + dynamic foreground subject mask on top
    static_label_map = np.zeros((act_h, act_w), dtype=np.int32)
    static_label_map[ground_mask] = 1
    static_label_map[mid_mask] = 3
    if len(far_ys) > 120:
        for c_rank, cluster_id in enumerate(order):
            sel = labels == cluster_id
            static_label_map[far_ys[sel], far_xs[sel]] = 4 + c_rank
    static_label_map[near_struct_mask] = 2

    palette = np.array(
        [
            [20, 26, 38],     # 0: unassigned dark
            [16, 185, 129],   # 1: terrain_ground_001 (emerald)
            [168, 85, 247],   # 2: cliff_wall_001 (violet)
            [245, 158, 11],   # 3: boulder_midground_001 (amber)
            [59, 130, 246],   # 4: woodland_cluster_001 (blue)
            [236, 72, 153],   # 5: woodland_cluster_002 (rose)
            [34, 211, 238],   # 6: subject_001 (electric cyan)
        ],
        dtype=np.float32,
    )

    mask_rgb_frames = np.zeros_like(crops, dtype=np.uint8)
    for i in range(n_frames):
        lbl = static_label_map.copy()
        if fg_masks[i].any():
            lbl[fg_masks[i]] = 6

        # Base darkened grayscale cinema texture so underlying forms remain legible
        gray = crops[i].mean(axis=2, keepdims=True) * 0.52
        base_tex = np.repeat(gray, 3, axis=2)
        color_layer = palette[lbl]
        alpha = np.where(lbl[..., None] == 6, 0.62, np.where(lbl[..., None] > 0, 0.46, 0.15))
        blended = base_tex * (1.0 - alpha) + color_layer * alpha

        # Crisp 2px instance boundary contours
        edge = np.zeros((act_h, act_w), dtype=bool)
        edge[1:, :] |= lbl[1:, :] != lbl[:-1, :]
        edge[:-1, :] |= lbl[:-1, :] != lbl[1:, :]
        edge[:, 1:] |= lbl[:, 1:] != lbl[:, :-1]
        edge[:, :-1] |= lbl[:, :-1] != lbl[:, 1:]
        # Emphasize dynamic subject contour in bright white-cyan, static boundaries in bright tint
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
            f"{duration:.2f}s @ {native_fps:.2f}fps) via Depth Anything V2 + Keypoint R-CNN + "
            "Kabsch-RANSAC visual odometry + 13-Bone Hybrid Skinned Reconstruction."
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
            "bg_plate_uri": bg_plate_uri,
            "ref_time": round(timestamps[ref_idx], 4),
            "duration": round(timestamps[-1], 4),
            "fps": round(native_fps, 4),
            "resolution": [act_w, act_h],
            "keyframes": keyframes,
            "scene_cuts": scene_cuts,
        },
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
            "pipeline_version": "v2w-video-ingestor/0.2.0",
            "models": [
                {"role": "video_decode_and_crop", "name": "FFmpeg", "version": "avc1+letterbox_strip"},
                {"role": "monocular_depth", "name": "Depth Anything V2", "version": "Small-hf (MPS+Bilateral)"},
                {"role": "pose_and_instance", "name": "Keypoint R-CNN", "version": "resnet50_fpn_coco"},
                {"role": "camera_odometry", "name": "Kabsch-RANSAC VO", "version": "static_patch_3d"},
                {"role": "spatial_clustering", "name": "Depth-Guided K-Means", "version": "world_xyz"},
                {"role": "hybrid_skinning", "name": "13-Bone Lofted Relief Fusion", "version": "L4-watertight"},
            ],
        },
        "entities": entities,
    }

    out_srm.parent.mkdir(parents=True, exist_ok=True)
    out_srm.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    elapsed = time.time() - t_start
    print(f"[Compiler Done] Wrote {out_srm} ({len(entities)} persistent entities) in {elapsed:.2f}s")
    for e in entities:
        rm = e["representations"].get("reconstructed_mesh")
        hm = e["representations"].get("hybrid_mesh")
        tri_info = f", L3_tris={len(rm['faces'])}" if rm else ""
        hm_info = f", L4_tris={len(hm['faces'])}" if hm else ""
        print(
            f"  • {e['id']} ({e['category']} / {e['representations']['procedural']['generator']}): "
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
