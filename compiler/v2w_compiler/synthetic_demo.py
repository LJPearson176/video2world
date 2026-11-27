"""
Generates a complete SRM v0.1 scene by simulating Layer A/B visual observations
(including genuine camera frustum checks and foreground ray-box occlusion) and
running the Layer C/D temporal compiler pass.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

from .manifest import EntityBlueprint, compile_observations_to_manifest
from .observations import (
    CameraIntrinsics,
    CameraObservation,
    FrameObservation,
    Quat,
    TrackedObjectObservation,
    Vec3,
    VideoSourceMetadata,
)


def yaw_quat(yaw_rad: float) -> Quat:
    """Right-handed rotation around +Y axis: [0, sin(yaw/2), 0, cos(yaw/2)]."""
    half = 0.5 * yaw_rad
    return (0.0, round(math.sin(half), 6), 0.0, round(math.cos(half), 6))


def normalize(v: Vec3) -> Vec3:
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) or 1.0
    return (v[0] / n, v[1] / n, v[2] / n)


def cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def mat3_to_quat(x_axis: Vec3, y_axis: Vec3, z_axis: Vec3) -> Quat:
    """Convert orthonormal 3x3 column basis [x_axis | y_axis | z_axis] to [qx, qy, qz, qw]."""
    m00, m01, m02 = x_axis[0], y_axis[0], z_axis[0]
    m10, m11, m12 = x_axis[1], y_axis[1], z_axis[1]
    m20, m21, m22 = x_axis[2], y_axis[2], z_axis[2]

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
    return (round(qx / norm, 6), round(qy / norm, 6), round(qz / norm, 6), round(qw / norm, 6))


def look_at_camera_quat(eye: Vec3, target: Vec3, up: Vec3 = (0.0, 1.0, 0.0)) -> Tuple[Quat, Vec3, Vec3, Vec3]:
    """Three.js/OpenGL camera convention: local -Z points toward target, +Y up, +X right."""
    z_cam = normalize((eye[0] - target[0], eye[1] - target[1], eye[2] - target[2]))
    x_cam = normalize(cross(up, z_cam))
    y_cam = cross(z_cam, x_cam)
    return mat3_to_quat(x_cam, y_cam, z_cam), x_cam, y_cam, z_cam


def segment_intersects_aabb_xz(
    p0: Vec3,
    p1: Vec3,
    box_center: Vec3,
    box_dims: Vec3,
    margin: float = 0.0,
) -> bool:
    """2.5D slab intersection test between camera-to-target ray segment and an occluder AABB."""
    min_x = box_center[0] - 0.5 * box_dims[0] - margin
    max_x = box_center[0] + 0.5 * box_dims[0] + margin
    min_y = box_center[1]
    max_y = box_center[1] + box_dims[1]
    min_z = box_center[2] - 0.5 * box_dims[2] - margin
    max_z = box_center[2] + 0.5 * box_dims[2] + margin

    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    dz = p1[2] - p0[2]

    t_min = 0.02
    t_max = 0.98
    for origin, delta, lo, hi in ((p0[0], dx, min_x, max_x), (p0[1], dy, min_y, max_y), (p0[2], dz, min_z, max_z)):
        if abs(delta) < 1e-8:
            if origin < lo or origin > hi:
                return False
        else:
            t1 = (lo - origin) / delta
            t2 = (hi - origin) / delta
            if t1 > t2:
                t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
            if t_min > t_max:
                return False
    return True


def visibility_against_occluders(
    cam_pos: Vec3,
    cam_basis: Tuple[Vec3, Vec3, Vec3],
    intrinsics: CameraIntrinsics,
    target_pos: Vec3,
    target_bounds: Vec3,
    occluders: List[Tuple[Vec3, Vec3]],
) -> Tuple[bool, float]:
    """
    Computes whether an object is inside the camera frustum and what fraction of horizontal
    sample rays across its width clear foreground architectural occluders.
    """
    x_cam, y_cam, z_cam = cam_basis
    center = (target_pos[0], target_pos[1] + 0.55 * target_bounds[1], target_pos[2])
    rel = (center[0] - cam_pos[0], center[1] - cam_pos[1], center[2] - cam_pos[2])

    depth = -(rel[0] * z_cam[0] + rel[1] * z_cam[1] + rel[2] * z_cam[2])
    if depth <= intrinsics.near or depth >= intrinsics.far:
        return False, 0.0

    half_h = math.tan(math.radians(intrinsics.fov_y_deg * 0.5)) * depth
    half_w = half_h * intrinsics.aspect
    proj_x = rel[0] * x_cam[0] + rel[1] * x_cam[1] + rel[2] * x_cam[2]
    proj_y = rel[0] * y_cam[0] + rel[1] * y_cam[1] + rel[2] * y_cam[2]

    # Check if object body has exited horizontal/vertical frustum
    body_half = 0.35 * max(target_bounds[0], target_bounds[2])
    if abs(proj_x) > half_w + body_half or abs(proj_y) > half_h + 0.5 * target_bounds[1]:
        return False, 0.0

    # Multi-ray visibility across target horizontal span
    sample_offsets = (-0.38, -0.19, 0.0, 0.19, 0.38)
    unblocked = 0
    for s in sample_offsets:
        sample_pt = (
            center[0] + x_cam[0] * s * target_bounds[0],
            center[1],
            center[2] + x_cam[2] * s * target_bounds[2],
        )
        blocked = any(
            segment_intersects_aabb_xz(cam_pos, sample_pt, occ_pos, occ_dims, margin=0.05)
            for occ_pos, occ_dims in occluders
        )
        if not blocked:
            unblocked += 1

    vis_fraction = unblocked / len(sample_offsets)
    # Require at least 2 of 5 rays unblocked for reliable SAM 2 + tracker detection
    return (unblocked >= 2), round(vis_fraction, 3)


def build_demo_scene() -> Dict:
    duration = 16.0
    sample_dt = 0.4  # 41 temporal samples (0.0s .. 16.0s)
    timestamps = [round(i * sample_dt, 4) for i in range(int(round(duration / sample_dt)) + 1)]
    keyframes = [t for i, t in enumerate(timestamps) if i % 4 == 0]  # Every 1.6s is a geometry keyframe

    intrinsics = CameraIntrinsics(
        fov_y_deg=50.0,
        aspect=16.0 / 9.0,
        near=0.15,
        far=75.0,
        focal_px=(1371.0, 1371.0),
        principal_px=(960.0, 540.0),
    )

    source_media = VideoSourceMetadata(
        duration=duration,
        fps=30.0,
        resolution=(1920, 1080),
        keyframes=keyframes,
        scene_cuts=[],
    )

    blueprints: Dict[str, EntityBlueprint] = {
        "ground_001": EntityBlueprint(
            id="ground_001",
            name="Courtyard Stone Slab",
            layer="environment",
            category="ground",
            is_static=True,
            base_color="#6d747e",
            roughness=0.88,
            metalness=0.04,
            generator="procedural_ground",
            parameters={"width": 18.0, "depth": 14.0, "thickness": 0.18, "tileGrid": 1.5},
            preferred_lod="L2",
            point_count=900,
            surface_noise_m=0.012,
            primary_basis="observed",
            notes="Gravity-aligned ground plane fit via RANSAC on metric depth cloud (y = 0.0m).",
        ),
        "wall_north_001": EntityBlueprint(
            id="wall_north_001",
            name="North Gallery Facade",
            layer="environment",
            category="wall",
            is_static=True,
            base_color="#c8ced6",
            roughness=0.78,
            metalness=0.06,
            generator="procedural_wall",
            parameters={
                "width": 16.5,
                "height": 3.8,
                "thickness": 0.36,
                "windowBays": 4,
                "sillHeight": 0.95,
            },
            preferred_lod="L2",
            point_count=760,
            surface_noise_m=0.016,
            primary_basis="hybrid",
            notes="Planar architectural facade with inferred 0.36m structural thickness.",
        ),
        "wall_west_002": EntityBlueprint(
            id="wall_west_002",
            name="West Colonnade Partition",
            layer="environment",
            category="wall",
            is_static=True,
            base_color="#b8c0cb",
            roughness=0.80,
            metalness=0.05,
            generator="procedural_wall",
            parameters={
                "width": 0.38,
                "height": 3.4,
                "thickness": 6.4,
                "windowBays": 0,
                "sillHeight": 1.1,
            },
            preferred_lod="L2",
            point_count=480,
            surface_noise_m=0.018,
            primary_basis="observed",
            notes="Side architectural partition anchoring western depth boundary.",
        ),
        "pillar_001": EntityBlueprint(
            id="pillar_001",
            name="Central Occluding Pier",
            layer="environment",
            category="pillar",
            is_static=True,
            base_color="#9ba4b0",
            roughness=0.72,
            metalness=0.08,
            generator="procedural_pillar",
            parameters={"width": 1.32, "height": 3.8, "depth": 1.12, "chamfer": 0.10, "fluted": True},
            preferred_lod="L2",
            point_count=520,
            surface_noise_m=0.015,
            primary_basis="hybrid",
            notes="Foreground load-bearing pier at (0.0, 0.0, 1.55) causing full dynamic occlusion of person_001.",
        ),
        "pillar_002": EntityBlueprint(
            id="pillar_002",
            name="East Colonnade Column",
            layer="environment",
            category="pillar",
            is_static=True,
            base_color="#a3acb8",
            roughness=0.74,
            metalness=0.08,
            generator="procedural_pillar",
            parameters={"width": 0.86, "height": 3.8, "depth": 0.86, "chamfer": 0.16, "fluted": False},
            preferred_lod="L2",
            point_count=380,
            surface_noise_m=0.016,
            primary_basis="hybrid",
            notes="Secondary structural column on east walkway.",
        ),
        "planter_001": EntityBlueprint(
            id="planter_001",
            name="Architectural Stone Planter",
            layer="environment",
            category="planter",
            is_static=True,
            base_color="#7f8792",
            roughness=0.84,
            metalness=0.04,
            generator="procedural_planter",
            parameters={"width": 2.1, "height": 0.58, "depth": 2.1, "rimThickness": 0.14},
            preferred_lod="L2",
            point_count=310,
            surface_noise_m=0.018,
            primary_basis="procedural_inferred",
            notes="Parametric stone basin supporting tree_001.",
        ),
        "tree_001": EntityBlueprint(
            id="tree_001",
            name="Courtyard Olive Tree",
            layer="environment",
            category="tree",
            is_static=True,
            base_color="#4f7c56",
            roughness=0.86,
            metalness=0.02,
            generator="procedural_tree",
            parameters={
                "height": 3.35,
                "canopyRadius": 1.28,
                "trunkRadius": 0.16,
                "branchCount": 5,
                "foliageClusters": 7,
            },
            preferred_lod="L2",
            point_count=680,
            surface_noise_m=0.045,
            primary_basis="hybrid",
            notes="Trunk fit procedurally; irregular canopy approximated as multi-lobe low-poly clusters with higher depth variance.",
        ),
        "table_001": EntityBlueprint(
            id="table_001",
            name="Patio Teak Table",
            layer="objects",
            category="table",
            is_static=True,
            base_color="#b07d52",
            roughness=0.62,
            metalness=0.08,
            generator="procedural_table",
            parameters={"width": 1.65, "height": 0.76, "depth": 0.92, "topThickness": 0.06, "legInset": 0.1},
            preferred_lod="L2",
            point_count=340,
            surface_noise_m=0.014,
            primary_basis="procedural_inferred",
            notes="Parameterized table inferred from horizontal slab + 4 vertical support clusters.",
        ),
        "chair_001": EntityBlueprint(
            id="chair_001",
            name="Patio Chair West",
            layer="objects",
            category="chair",
            is_static=True,
            base_color="#3f6a8a",
            roughness=0.58,
            metalness=0.14,
            generator="procedural_chair",
            parameters={
                "width": 0.54,
                "height": 0.88,
                "depth": 0.54,
                "seatHeight": 0.45,
                "legThickness": 0.045,
                "backrestTilt": 0.08,
            },
            preferred_lod="L2",
            point_count=240,
            surface_noise_m=0.015,
            primary_basis="procedural_inferred",
            notes="Category-specific procedural chair parameterized from segmented point cluster.",
        ),
        "chair_002": EntityBlueprint(
            id="chair_002",
            name="Patio Chair East",
            layer="objects",
            category="chair",
            is_static=True,
            base_color="#3f6a8a",
            roughness=0.58,
            metalness=0.14,
            generator="procedural_chair",
            parameters={
                "width": 0.54,
                "height": 0.88,
                "depth": 0.54,
                "seatHeight": 0.45,
                "legThickness": 0.045,
                "backrestTilt": 0.08,
            },
            preferred_lod="L2",
            point_count=240,
            surface_noise_m=0.018,
            primary_basis="procedural_inferred",
            notes="Partially occluded by table_001; lower legs inferred via category symmetry prior.",
        ),
        "person_001": EntityBlueprint(
            id="person_001",
            name="Pedestrian Subject A (Primary)",
            layer="objects",
            category="humanoid",
            is_static=False,
            base_color="#e06d44",
            roughness=0.52,
            metalness=0.06,
            generator="procedural_humanoid",
            parameters={"height": 1.76, "shoulderWidth": 0.46, "torsoDepth": 0.24, "strideScale": 1.0},
            preferred_lod="L2",
            point_count=460,
            surface_noise_m=0.022,
            primary_basis="hybrid",
            notes="Walks west-to-east across atrium; undergoes full foreground occlusion behind pillar_001 before DINOv2 + TAPNext++ re-identification.",
        ),
        "person_002": EntityBlueprint(
            id="person_002",
            name="Pedestrian Subject B (Colonnade)",
            layer="objects",
            category="humanoid",
            is_static=False,
            base_color="#2a9d8f",
            roughness=0.54,
            metalness=0.06,
            generator="procedural_humanoid",
            parameters={"height": 1.70, "shoulderWidth": 0.43, "torsoDepth": 0.23, "strideScale": 0.9},
            preferred_lod="L2",
            point_count=420,
            surface_noise_m=0.024,
            primary_basis="hybrid",
            notes="Departs seating zone at t=3.6s toward east colonnade; experiences brief partial occlusion near pillar_002.",
        ),
        "vehicle_001": EntityBlueprint(
            id="vehicle_001",
            name="Autonomous Delivery Rover",
            layer="objects",
            category="vehicle",
            is_static=False,
            base_color="#e9b44c",
            roughness=0.38,
            metalness=0.32,
            generator="procedural_vehicle",
            parameters={
                "width": 0.92,
                "height": 0.78,
                "length": 1.48,
                "wheelRadius": 0.18,
                "cabinRatio": 0.55,
            },
            preferred_lod="L2",
            point_count=510,
            surface_noise_m=0.016,
            primary_basis="procedural_inferred",
            notes="Traverses foreground service lane east-to-west and exits left camera frustum around t=13.2s.",
        ),
    }

    static_transforms: Dict[str, Tuple[Vec3, Quat, Vec3, float, float]] = {
        # track_id -> (pos, quat, bounds(w,h,d), conf, vis_fraction)
        "ground_001": ((0.0, -0.18, 0.5), yaw_quat(0.0), (18.0, 0.18, 14.0), 0.97, 0.92),
        "wall_north_001": ((0.0, 0.0, -4.6), yaw_quat(0.0), (16.5, 3.8, 0.36), 0.94, 0.85),
        "wall_west_002": ((-6.8, 0.0, -1.2), yaw_quat(0.0), (0.38, 3.4, 6.4), 0.91, 0.78),
        "pillar_001": ((0.0, 0.0, 1.55), yaw_quat(0.0), (1.32, 3.8, 1.12), 0.96, 0.64),
        "pillar_002": ((4.35, 0.0, 0.85), yaw_quat(0.0), (0.86, 3.8, 0.86), 0.93, 0.62),
        "planter_001": ((4.6, 0.0, -2.55), yaw_quat(0.0), (2.1, 0.58, 2.1), 0.89, 0.74),
        "tree_001": ((4.6, 0.52, -2.55), yaw_quat(0.4), (2.56, 3.35, 2.56), 0.76, 0.58),
        "table_001": ((-3.35, 0.0, -1.55), yaw_quat(0.14), (1.65, 0.76, 0.92), 0.91, 0.82),
        "chair_001": ((-4.42, 0.0, -1.68), yaw_quat(1.68), (0.54, 0.88, 0.54), 0.88, 0.80),
        "chair_002": ((-2.28, 0.0, -1.42), yaw_quat(-1.46), (0.54, 0.88, 0.54), 0.83, 0.61),
    }

    # Foreground architectural occluders for raycast line-of-sight
    occluder_volumes: List[Tuple[Vec3, Vec3]] = [
        ((0.0, 0.0, 1.55), (1.32, 3.8, 1.12)),  # pillar_001
        ((4.35, 0.0, 0.85), (0.86, 3.8, 0.86)),  # pillar_002
    ]

    observations: List[FrameObservation] = []
    keyframe_set = set(keyframes)

    for t in timestamps:
        u = t / duration  # 0..1
        # Smooth handheld camera walk: gentle lateral arc + subtle breathing bob
        cam_x = -0.95 + 1.90 * u + 0.18 * math.sin(u * math.pi)
        cam_y = 1.76 + 0.03 * math.sin(t * 1.7)
        cam_z = 7.75 - 0.65 * u
        cam_pos: Vec3 = (round(cam_x, 4), round(cam_y, 4), round(cam_z, 4))
        cam_target: Vec3 = (round(0.25 * (u - 0.5), 4), 1.18, -0.4)
        cam_quat, x_cam, y_cam, z_cam = look_at_camera_quat(cam_pos, cam_target)

        frame_objs: List[TrackedObjectObservation] = []

        # Static entities observed in frustum
        for tid, (s_pos, s_quat, s_bounds, s_conf, s_vis) in static_transforms.items():
            frame_objs.append(
                TrackedObjectObservation(
                    track_id=tid,
                    semantic_class=blueprints[tid].category,
                    position=s_pos,
                    quaternion=s_quat,
                    estimated_bounds=s_bounds,
                    confidence=s_conf,
                    visible_fraction=s_vis,
                )
            )

        # Dynamic 1: person_001 walking west (-4.8, -0.35) -> east (+4.8, -0.15)
        # Crosses x = 0 right behind pillar_001 (z=1.55) around t = 8.0s!
        p1_speed = 0.60  # m/s
        p1_x = -4.80 + p1_speed * t
        p1_z = -0.35 + 0.18 * math.sin(t * 0.28)
        p1_dx = p1_speed
        p1_dz = 0.18 * 0.28 * math.cos(t * 0.28)
        p1_yaw = math.atan2(p1_dx, p1_dz)
        p1_pos: Vec3 = (round(p1_x, 4), 0.0, round(p1_z, 4))
        p1_bounds: Vec3 = (0.52, 1.76, 0.36)
        p1_vis_ok, p1_vis_frac = visibility_against_occluders(
            cam_pos, (x_cam, y_cam, z_cam), intrinsics, p1_pos, p1_bounds, occluder_volumes
        )
        if p1_vis_ok:
            frame_objs.append(
                TrackedObjectObservation(
                    track_id="person_001",
                    semantic_class="humanoid",
                    position=p1_pos,
                    quaternion=yaw_quat(p1_yaw),
                    estimated_bounds=p1_bounds,
                    confidence=round(0.74 + 0.21 * p1_vis_frac, 4),
                    visible_fraction=p1_vis_frac,
                    articulation={
                        "stride_phase": round(t * 3.4, 4),
                        "walk_speed": round(math.hypot(p1_dx, p1_dz), 4),
                        "head_yaw": round(0.16 * math.sin(t * 0.9), 4),
                    },
                )
            )

        # Dynamic 2: person_002 stands near patio table until t=3.2s, then strolls northeast
        if t <= 3.2:
            p2_x, p2_z = -3.15, -2.42
            p2_yaw = 0.25
            p2_speed = 0.0
            p2_phase = 0.0
        else:
            dt2 = t - 3.2
            p2_speed = 0.56
            p2_x = -3.15 + p2_speed * dt2
            p2_z = -2.42 + 0.09 * dt2
            p2_yaw = math.atan2(p2_speed, 0.09)
            p2_phase = dt2 * 3.1
        p2_pos: Vec3 = (round(p2_x, 4), 0.0, round(p2_z, 4))
        p2_bounds: Vec3 = (0.48, 1.70, 0.34)
        p2_vis_ok, p2_vis_frac = visibility_against_occluders(
            cam_pos, (x_cam, y_cam, z_cam), intrinsics, p2_pos, p2_bounds, occluder_volumes
        )
        if p2_vis_ok:
            frame_objs.append(
                TrackedObjectObservation(
                    track_id="person_002",
                    semantic_class="humanoid",
                    position=p2_pos,
                    quaternion=yaw_quat(p2_yaw),
                    estimated_bounds=p2_bounds,
                    confidence=round(0.72 + 0.20 * p2_vis_frac, 4),
                    visible_fraction=p2_vis_frac,
                    articulation={
                        "stride_phase": round(p2_phase, 4),
                        "walk_speed": round(p2_speed, 4),
                        "head_yaw": round(-0.14 * math.cos(t * 0.7), 4),
                    },
                )
            )

        # Dynamic 3: vehicle_001 autonomous delivery rover cruising foreground lane (+3.9 -> -5.4 at z=3.55)
        # Exits left camera frustum around t = 12.8s!
        v_speed = -0.62  # moving west (-X)
        v_x = 3.65 + v_speed * t
        v_z = 3.55 + 0.12 * math.sin(t * 0.35)
        v_dz = 0.12 * 0.35 * math.cos(t * 0.35)
        v_yaw = math.atan2(v_speed, v_dz)
        v_pos: Vec3 = (round(v_x, 4), 0.0, round(v_z, 4))
        v_bounds: Vec3 = (0.92, 0.78, 1.48)
        v_vis_ok, v_vis_frac = visibility_against_occluders(
            cam_pos, (x_cam, y_cam, z_cam), intrinsics, v_pos, v_bounds, occluder_volumes
        )
        if v_vis_ok:
            frame_objs.append(
                TrackedObjectObservation(
                    track_id="vehicle_001",
                    semantic_class="vehicle",
                    position=v_pos,
                    quaternion=yaw_quat(v_yaw),
                    estimated_bounds=v_bounds,
                    confidence=round(0.78 + 0.18 * v_vis_frac, 4),
                    visible_fraction=v_vis_frac,
                    articulation={
                        "wheel_spin": round(abs(v_speed) * t / 0.18, 4),
                        "steering_angle": round(0.18 * math.cos(t * 0.35), 4),
                    },
                )
            )

        observations.append(
            FrameObservation(
                timestamp=t,
                camera_pose=CameraObservation(
                    camera_id="camera_main",
                    position=cam_pos,
                    quaternion=cam_quat,
                    pose_confidence=0.97 if t in keyframe_set else 0.94,
                    is_keyframe=(t in keyframe_set),
                ),
                objects=frame_objs,
                depth_map_ref=f"cache://depth_anything_v2/frame_{int(round(t * 30)):04d}.exr",
            )
        )

    manifest = compile_observations_to_manifest(
        scene_id="atrium_walkthrough_001",
        title="Courtyard Atrium Walkthrough — Occlusion & Epistemic Benchmark",
        description=(
            "16.0s handheld capture of an architectural courtyard with two moving pedestrians and an "
            "autonomous delivery rover. Demonstrates persistent metric scene graph compilation, L0-L3 "
            "procedural abstraction switching, foreground pier occlusion (person_001), and frustum exit "
            "tracking (vehicle_001)."
        ),
        source_media=source_media,
        camera_intrinsics=intrinsics,
        observations=observations,
        blueprints=blueprints,
    )
    return manifest.to_dict()


def basic_schema_sanity_check(manifest_dict: Dict, schema_path: Path) -> None:
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    for req_key in schema["required"]:
        if req_key not in manifest_dict:
            raise ValueError(f"Manifest missing required top-level key: {req_key}")
    entity_req = schema["$defs"]["entity"]["required"]
    for ent in manifest_dict["entities"]:
        for k in entity_req:
            if k not in ent:
                raise ValueError(f"Entity {ent.get('id')} missing required key: {k}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile synthetic Layer B observations into SRM v0.1 JSON.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("public/scenes/atrium_walkthrough.srm.json"),
        help="Output path for compiled SRM v0.1 JSON manifest.",
    )
    parser.add_argument(
        "--schema",
        type=Path,
        default=Path("schema/srm.v0.1.schema.json"),
        help="Path to SRM v0.1 JSON Schema.",
    )
    args = parser.parse_args()

    manifest_dict = build_demo_scene()
    if args.schema.exists():
        basic_schema_sanity_check(manifest_dict, args.schema)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest_dict, indent=2) + "\n", encoding="utf-8")

    # Summarize epistemic intervals discovered by the compiler
    print(f"Compiled {manifest_dict['scene_id']} -> {args.out} ({len(manifest_dict['entities'])} entities)")
    for ent in manifest_dict["entities"]:
        if not ent["is_static"]:
            states: Dict[str, int] = {}
            for s in ent["transform_track"]:
                states[s["epistemic_state"]] = states.get(s["epistemic_state"], 0) + 1
            print(
                f"  - {ent['id']} ({ent['name']}): samples={states}, "
                f"uncertainty_regions={[r['id'] + ':' + r['reason'] + str(r['time_range']) for r in ent['evidence']['uncertainty_regions']]}"
            )


if __name__ == "__main__":
    main()
