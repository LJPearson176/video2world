"""Layer A & Layer B contracts: structured visual observations decoupled from mesh generation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

Vec3 = Tuple[float, float, float]
Quat = Tuple[float, float, float, float]


@dataclass(frozen=True)
class VideoSourceMetadata:
    duration: float
    fps: float
    resolution: Tuple[int, int]
    keyframes: List[float]
    scene_cuts: List[float] = field(default_factory=list)
    uri: Optional[str] = None


@dataclass(frozen=True)
class CameraIntrinsics:
    fov_y_deg: float
    aspect: float
    near: float = 0.1
    far: float = 80.0
    focal_px: Optional[Tuple[float, float]] = None
    principal_px: Optional[Tuple[float, float]] = None


@dataclass(frozen=True)
class CameraObservation:
    camera_id: str
    position: Vec3
    quaternion: Quat
    pose_confidence: float = 0.96
    is_keyframe: bool = True


@dataclass(frozen=True)
class TrackedObjectObservation:
    """Per-frame sensory observation produced by SAM 2 + Depth Anything + TAPNext++ / MonST3R."""

    track_id: str
    semantic_class: str
    position: Vec3
    quaternion: Quat
    estimated_bounds: Vec3  # (width, height, depth) in canonical metric meters
    confidence: float
    visible_fraction: float  # 0..1 fraction unoccluded in camera frame
    articulation: Dict[str, float] = field(default_factory=dict)
    mask_rle_ref: Optional[str] = None


@dataclass(frozen=True)
class FrameObservation:
    """Canonical Layer B output per sampled frame."""

    timestamp: float
    camera_pose: CameraObservation
    objects: List[TrackedObjectObservation]
    depth_map_ref: Optional[str] = None
