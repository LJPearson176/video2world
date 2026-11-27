"""Layer C & Layer D: Spatial-temporal compiler pass emitting SRM v0.1 JSON manifests."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import math
from typing import Any, Dict, List, Optional, Tuple

from .observations import (
    CameraIntrinsics,
    FrameObservation,
    TrackedObjectObservation,
    Vec3,
    Quat,
    VideoSourceMetadata,
)


def quat_slerp(q0: Quat, q1: Quat, alpha: float) -> Quat:
    """Spherical linear interpolation on SO(3) unit quaternions [x, y, z, w]."""
    x0, y0, z0, w0 = q0
    x1, y1, z1, w1 = q1
    dot = x0 * x1 + y0 * y1 + z0 * z1 + w0 * w1
    if dot < 0.0:
        dot = -dot
        x1, y1, z1, w1 = -x1, -y1, -z1, -w1

    if dot > 0.9995:
        rx = x0 + alpha * (x1 - x0)
        ry = y0 + alpha * (y1 - y0)
        rz = z0 + alpha * (z1 - z0)
        rw = w0 + alpha * (w1 - w0)
    else:
        theta_0 = math.acos(max(-1.0, min(1.0, dot)))
        theta = theta_0 * alpha
        sin_theta = math.sin(theta)
        sin_theta_0 = math.sin(theta_0)
        s0 = math.cos(theta) - dot * sin_theta / sin_theta_0
        s1 = sin_theta / sin_theta_0
        rx = s0 * x0 + s1 * x1
        ry = s0 * y0 + s1 * y1
        rz = s0 * z0 + s1 * z1
        rw = s0 * w0 + s1 * w1

    norm = math.sqrt(rx * rx + ry * ry + rz * rz + rw * rw) or 1.0
    return (round(rx / norm, 6), round(ry / norm, 6), round(rz / norm, 6), round(rw / norm, 6))


def vec3_lerp(a: Vec3, b: Vec3, alpha: float) -> Vec3:
    return (
        round(a[0] + (b[0] - a[0]) * alpha, 4),
        round(a[1] + (b[1] - a[1]) * alpha, 4),
        round(a[2] + (b[2] - a[2]) * alpha, 4),
    )


@dataclass
class UncertaintyRegion:
    id: str
    time_range: Tuple[float, float]
    reason: str
    spatial_sigma_m: Vec3
    description: str


@dataclass
class EntityEvidence:
    overall_confidence: float
    primary_basis: str
    observed_coverage: float
    source_models: List[str]
    observed_intervals: List[Tuple[float, float]]
    uncertainty_regions: List[UncertaintyRegion]
    notes: str


@dataclass
class TransformSample:
    time: float
    position: Vec3
    quaternion: Quat
    epistemic_state: str
    confidence: float
    scale: Optional[Vec3] = None
    position_sigma_m: Optional[Vec3] = None
    articulation: Optional[Dict[str, float]] = None

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "time": round(self.time, 4),
            "position": list(self.position),
            "quaternion": list(self.quaternion),
            "epistemic_state": self.epistemic_state,
            "confidence": round(self.confidence, 4),
        }
        if self.scale is not None:
            payload["scale"] = list(self.scale)
        if self.position_sigma_m is not None:
            payload["position_sigma_m"] = [round(v, 4) for v in self.position_sigma_m]
        if self.articulation:
            payload["articulation"] = {k: round(v, 4) for k, v in self.articulation.items()}
        return payload


@dataclass
class EntityBlueprint:
    """Semantic & procedural priors used by Layer C/E when lifting tracked observations."""

    id: str
    name: str
    layer: str  # "environment" | "objects"
    category: str
    is_static: bool
    base_color: str
    roughness: float
    metalness: float
    generator: str
    parameters: Dict[str, Any]
    preferred_lod: str = "L2"
    point_count: int = 420
    surface_noise_m: float = 0.018
    primary_basis: str = "hybrid"
    source_models: List[str] = field(
        default_factory=lambda: ["SAM 2.1", "Depth Anything V2", "MonST3R", "TAPNext++"]
    )
    notes: str = ""
    parent_id: Optional[str] = None


@dataclass
class ReconstructedEntity:
    id: str
    name: str
    layer: str
    category: str
    parent_id: Optional[str]
    is_static: bool
    bounds: Dict[str, float]
    material: Dict[str, Any]
    representations: Dict[str, Any]
    evidence: EntityEvidence
    transform_track: List[TransformSample]

    def to_dict(self) -> Dict[str, Any]:
        ev_dict = asdict(self.evidence)
        ev_dict["overall_confidence"] = round(self.evidence.overall_confidence, 4)
        ev_dict["observed_coverage"] = round(self.evidence.observed_coverage, 4)
        ev_dict["observed_intervals"] = [
            [round(a, 4), round(b, 4)] for a, b in self.evidence.observed_intervals
        ]
        for reg in ev_dict["uncertainty_regions"]:
            reg["time_range"] = [round(reg["time_range"][0], 4), round(reg["time_range"][1], 4)]
            reg["spatial_sigma_m"] = [round(x, 4) for x in reg["spatial_sigma_m"]]

        return {
            "id": self.id,
            "name": self.name,
            "layer": self.layer,
            "category": self.category,
            "parent_id": self.parent_id,
            "is_static": self.is_static,
            "bounds": {k: round(v, 4) for k, v in self.bounds.items()},
            "material": self.material,
            "representations": self.representations,
            "evidence": ev_dict,
            "transform_track": [s.to_dict() for s in self.transform_track],
        }


@dataclass
class SceneReconstructionManifest:
    scene_id: str
    title: str
    description: str
    source_media: VideoSourceMetadata
    camera_id: str
    camera_intrinsics: CameraIntrinsics
    camera_trajectory: List[Dict[str, Any]]
    entities: List[ReconstructedEntity]
    scale_source: str = "metric_depth_prior"
    compiled_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )

    def to_dict(self) -> Dict[str, Any]:
        media_dict: Dict[str, Any] = {
            "duration": round(self.source_media.duration, 4),
            "fps": self.source_media.fps,
            "resolution": list(self.source_media.resolution),
            "keyframes": [round(t, 4) for t in self.source_media.keyframes],
            "scene_cuts": [round(t, 4) for t in self.source_media.scene_cuts],
        }
        if self.source_media.uri:
            media_dict["uri"] = self.source_media.uri

        intrinsics_dict: Dict[str, Any] = {
            "fov_y_deg": self.camera_intrinsics.fov_y_deg,
            "aspect": round(self.camera_intrinsics.aspect, 6),
            "near": self.camera_intrinsics.near,
            "far": self.camera_intrinsics.far,
        }
        if self.camera_intrinsics.focal_px:
            intrinsics_dict["focal_px"] = list(self.camera_intrinsics.focal_px)
        if self.camera_intrinsics.principal_px:
            intrinsics_dict["principal_px"] = list(self.camera_intrinsics.principal_px)

        return {
            "schema_version": "0.1.0",
            "scene_id": self.scene_id,
            "title": self.title,
            "description": self.description,
            "compiled_at": self.compiled_at,
            "coordinate_system": {
                "frame": "world_metric",
                "handedness": "right_handed",
                "up_axis": "Y",
                "unit": "meter",
                "gravity_aligned": True,
                "scale_source": self.scale_source,
            },
            "source_media": media_dict,
            "camera": {
                "id": self.camera_id,
                "intrinsics": intrinsics_dict,
                "trajectory": self.camera_trajectory,
            },
            "compiler_provenance": {
                "pipeline_version": "v2w-compiler/0.1.0",
                "models": [
                    {"role": "segmentation", "name": "SAM 2.1", "version": "sam2.1_hiera_large"},
                    {"role": "monocular_depth", "name": "Depth Anything V2", "version": "metric-vitl"},
                    {"role": "camera_and_motion_3d", "name": "MonST3R", "version": "0.2"},
                    {"role": "point_tracking", "name": "TAPNext++", "version": "1.0"},
                    {"role": "reidentification_features", "name": "DINOv2", "version": "vitl14-reg"},
                ],
            },
            "entities": [e.to_dict() for e in self.entities],
        }


def compile_observations_to_manifest(
    scene_id: str,
    title: str,
    description: str,
    source_media: VideoSourceMetadata,
    camera_intrinsics: CameraIntrinsics,
    observations: List[FrameObservation],
    blueprints: Dict[str, EntityBlueprint],
) -> SceneReconstructionManifest:
    """
    Compiles per-frame visual observations into a persistent temporal world manifest,
    explicitly preserving occlusion uncertainty and unobserved intervals rather than
    silently hallucinating ground-truth trajectories.
    """
    sorted_obs = sorted(observations, key=lambda f: f.timestamp)
    keyframe_set = {round(t, 4) for t in source_media.keyframes}
    all_timestamps = [round(f.timestamp, 4) for f in sorted_obs]

    # 1. Camera trajectory compilation
    camera_traj: List[Dict[str, Any]] = []
    camera_id = sorted_obs[0].camera_pose.camera_id if sorted_obs else "camera_main"
    for frame in sorted_obs:
        t = round(frame.timestamp, 4)
        cam = frame.camera_pose
        camera_traj.append(
            {
                "time": t,
                "position": [round(v, 4) for v in cam.position],
                "quaternion": [round(v, 6) for v in cam.quaternion],
                "epistemic_state": "observed" if (cam.is_keyframe or t in keyframe_set) else "interpolated",
                "pose_confidence": round(cam.pose_confidence, 4),
            }
        )

    # 2. Group observations per tracked entity
    obs_by_track: Dict[str, Dict[float, TrackedObjectObservation]] = {tid: {} for tid in blueprints}
    for frame in sorted_obs:
        t = round(frame.timestamp, 4)
        for obj in frame.objects:
            if obj.track_id in obs_by_track:
                obs_by_track[obj.track_id][t] = obj

    reconstructed_entities: List[ReconstructedEntity] = []
    for idx, (tid, bp) in enumerate(blueprints.items()):
        track_map = obs_by_track[tid]
        seen_times = sorted(track_map.keys())
        if not seen_times:
            continue

        # Aggregate canonical bounds from median/mean of visible observations
        avg_w = sum(track_map[t].estimated_bounds[0] for t in seen_times) / len(seen_times)
        avg_h = sum(track_map[t].estimated_bounds[1] for t in seen_times) / len(seen_times)
        avg_d = sum(track_map[t].estimated_bounds[2] for t in seen_times) / len(seen_times)

        observed_intervals: List[Tuple[float, float]] = []
        uncertainty_regions: List[UncertaintyRegion] = []
        transform_track: List[TransformSample] = []

        if bp.is_static:
            first_obs = track_map[seen_times[0]]
            mean_conf = sum(track_map[t].confidence for t in seen_times) / len(seen_times)
            mean_vis = sum(track_map[t].visible_fraction for t in seen_times) / len(seen_times)
            observed_intervals.append((all_timestamps[0], all_timestamps[-1]))
            if mean_vis < 0.72:
                uncertainty_regions.append(
                    UncertaintyRegion(
                        id=f"{tid}_backface_01",
                        time_range=(all_timestamps[0], all_timestamps[-1]),
                        reason="self_occlusion_backface",
                        spatial_sigma_m=(0.08, 0.08, 0.14),
                        description=(
                            f"Single-corridor camera trajectory observes ~{int(mean_vis * 100)}% of "
                            f"{bp.name}; rear geometry completed via symmetry/procedural prior."
                        ),
                    )
                )
            transform_track.append(
                TransformSample(
                    time=all_timestamps[0],
                    position=tuple(round(v, 4) for v in first_obs.position),  # type: ignore[arg-type]
                    quaternion=tuple(round(v, 6) for v in first_obs.quaternion),  # type: ignore[arg-type]
                    epistemic_state="observed",
                    confidence=mean_conf,
                    position_sigma_m=(0.02, 0.01, 0.03),
                )
            )
            overall_conf = mean_conf
            coverage = min(0.95, round(mean_vis * 0.85, 4))
        else:
            # Build contiguous observed intervals + detect occlusion & frustum-exit gaps
            dt_nominal = (
                round(all_timestamps[1] - all_timestamps[0], 4)
                if len(all_timestamps) > 1
                else 0.4
            )
            seg_start = seen_times[0]
            prev_t = seen_times[0]
            for t in seen_times[1:]:
                if t - prev_t > dt_nominal * 1.6:
                    observed_intervals.append((seg_start, prev_t))
                    # Gap between prev_t and t -> dynamic occlusion!
                    gap_dur = t - prev_t
                    peak_sigma = (
                        round(0.14 + 0.16 * gap_dur, 3),
                        0.08,
                        round(0.12 + 0.13 * gap_dur, 3),
                    )
                    uncertainty_regions.append(
                        UncertaintyRegion(
                            id=f"{tid}_occ_{len(uncertainty_regions) + 1:02d}",
                            time_range=(prev_t, t),
                            reason="full_occlusion",
                            spatial_sigma_m=peak_sigma,
                            description=(
                                f"{bp.name} loses direct visual contact for {gap_dur:.1f}s behind "
                                f"foreground structure; re-associated at t={t:.1f}s via DINOv2 + TAPNext++."
                            ),
                        )
                    )
                    seg_start = t
                prev_t = t
            observed_intervals.append((seg_start, prev_t))

            # Check leading or trailing unobserved intervals (e.g. out of frustum)
            if seen_times[0] > all_timestamps[0] + dt_nominal * 0.5:
                uncertainty_regions.append(
                    UncertaintyRegion(
                        id=f"{tid}_pre_frustum",
                        time_range=(all_timestamps[0], seen_times[0]),
                        reason="out_of_frustum",
                        spatial_sigma_m=(0.85, 0.1, 0.85),
                        description=f"{bp.name} enters camera frustum at t={seen_times[0]:.1f}s; prior state unobserved.",
                    )
                )
            if seen_times[-1] < all_timestamps[-1] - dt_nominal * 0.5:
                uncertainty_regions.append(
                    UncertaintyRegion(
                        id=f"{tid}_post_frustum",
                        time_range=(seen_times[-1], all_timestamps[-1]),
                        reason="out_of_frustum",
                        spatial_sigma_m=(0.95, 0.1, 0.95),
                        description=f"{bp.name} exits camera frustum after t={seen_times[-1]:.1f}s; subsequent trajectory unobserved.",
                    )
                )

            # Emit time-indexed TransformSamples across all scene timestamps
            for t in all_timestamps:
                if t in track_map:
                    obs = track_map[t]
                    is_kf = t in keyframe_set
                    # Partial occlusion raises spatial uncertainty slightly
                    vis = max(0.15, obs.visible_fraction)
                    sigma_xz = round(0.03 + (1.0 - vis) * 0.22, 4)
                    if obs.visible_fraction < 0.55:
                        # Record partial occlusion note if not already covered
                        if not any(
                            r.reason == "partial_occlusion"
                            and r.time_range[0] - 0.6 <= t <= r.time_range[1] + 0.6
                            for r in uncertainty_regions
                        ):
                            uncertainty_regions.append(
                                UncertaintyRegion(
                                    id=f"{tid}_partial_{len(uncertainty_regions) + 1:02d}",
                                    time_range=(t, t + dt_nominal),
                                    reason="partial_occlusion",
                                    spatial_sigma_m=(sigma_xz, 0.05, sigma_xz),
                                    description=f"Partial occlusion / depth grazing on {bp.name} (visible={int(vis*100)}%).",
                                )
                            )
                    transform_track.append(
                        TransformSample(
                            time=t,
                            position=tuple(round(v, 4) for v in obs.position),  # type: ignore[arg-type]
                            quaternion=tuple(round(v, 6) for v in obs.quaternion),  # type: ignore[arg-type]
                            epistemic_state="observed" if is_kf else "interpolated",
                            confidence=obs.confidence,
                            position_sigma_m=(sigma_xz, 0.02, sigma_xz),
                            articulation=obs.articulation,
                        )
                    )
                elif t < seen_times[0]:
                    first = track_map[seen_times[0]]
                    dt_out = seen_times[0] - t
                    sig = round(min(1.4, 0.25 + 0.35 * dt_out), 4)
                    transform_track.append(
                        TransformSample(
                            time=t,
                            position=tuple(round(v, 4) for v in first.position),  # type: ignore[arg-type]
                            quaternion=tuple(round(v, 6) for v in first.quaternion),  # type: ignore[arg-type]
                            epistemic_state="unobserved",
                            confidence=0.12,
                            position_sigma_m=(sig, 0.1, sig),
                            articulation=first.articulation,
                        )
                    )
                elif t > seen_times[-1]:
                    # Constant-velocity kinematic hold with decaying confidence & growing sigma
                    last_t = seen_times[-1]
                    last = track_map[last_t]
                    dt_out = t - last_t
                    if len(seen_times) >= 2:
                        prev_seen_t = seen_times[-2]
                        prev_seen = track_map[prev_seen_t]
                        dt_v = max(1e-3, last_t - prev_seen_t)
                        vx = (last.position[0] - prev_seen.position[0]) / dt_v
                        vz = (last.position[2] - prev_seen.position[2]) / dt_v
                    else:
                        vx, vz = 0.0, 0.0
                    extrap_pos = (
                        round(last.position[0] + vx * dt_out, 4),
                        round(last.position[1], 4),
                        round(last.position[2] + vz * dt_out, 4),
                    )
                    sig = round(min(1.6, 0.22 + 0.42 * dt_out), 4)
                    transform_track.append(
                        TransformSample(
                            time=t,
                            position=extrap_pos,
                            quaternion=tuple(round(v, 6) for v in last.quaternion),  # type: ignore[arg-type]
                            epistemic_state="unobserved",
                            confidence=max(0.08, round(0.38 - 0.12 * dt_out, 4)),
                            position_sigma_m=(sig, 0.08, sig),
                            articulation=last.articulation,
                        )
                    )
                else:
                    # Inside an occlusion bridge [t_before, t_after]
                    t_before = max(ts for ts in seen_times if ts < t)
                    t_after = min(ts for ts in seen_times if ts > t)
                    obs_a = track_map[t_before]
                    obs_b = track_map[t_after]
                    span = max(1e-4, t_after - t_before)
                    alpha = (t - t_before) / span
                    # Brownian-bridge uncertainty envelope peaks at alpha = 0.5
                    bridge_arch = 4.0 * alpha * (1.0 - alpha)
                    sig_x = round(0.08 + bridge_arch * (0.15 + 0.16 * span), 4)
                    sig_z = round(0.08 + bridge_arch * (0.12 + 0.14 * span), 4)
                    conf = round(
                        max(0.22, (1.0 - 0.62 * bridge_arch) * min(obs_a.confidence, obs_b.confidence)),
                        4,
                    )
                    interp_art: Dict[str, float] = {}
                    for k in set(obs_a.articulation) | set(obs_b.articulation):
                        va = obs_a.articulation.get(k, 0.0)
                        vb = obs_b.articulation.get(k, 0.0)
                        interp_art[k] = va + (vb - va) * alpha

                    transform_track.append(
                        TransformSample(
                            time=t,
                            position=vec3_lerp(obs_a.position, obs_b.position, alpha),
                            quaternion=quat_slerp(obs_a.quaternion, obs_b.quaternion, alpha),
                            epistemic_state="occluded_inferred",
                            confidence=conf,
                            position_sigma_m=(sig_x, round(0.04 + 0.06 * bridge_arch, 4), sig_z),
                            articulation=interp_art,
                        )
                    )

            overall_conf = sum(s.confidence for s in transform_track) / len(transform_track)
            coverage = round(
                (len(seen_times) / max(1, len(all_timestamps))) * 0.78,
                4,
            )

        reconstructed_entities.append(
            ReconstructedEntity(
                id=tid,
                name=bp.name,
                layer=bp.layer,
                category=bp.category,
                parent_id=bp.parent_id,
                is_static=bp.is_static,
                bounds={"width": avg_w, "height": avg_h, "depth": avg_d},
                material={
                    "base_color": bp.base_color,
                    "roughness": bp.roughness,
                    "metalness": bp.metalness,
                },
                representations={
                    "preferred_lod": bp.preferred_lod,
                    "procedural": {
                        "generator": bp.generator,
                        "parameters": bp.parameters,
                    },
                    "point_cloud": {
                        "point_count": bp.point_count,
                        "sampling_seed": 1009 + idx * 97,
                        "surface_noise_m": bp.surface_noise_m,
                    },
                    "mesh_asset": {
                        "subdivision_level": 2,
                        "bevel_radius": 0.025,
                    },
                },
                evidence=EntityEvidence(
                    overall_confidence=overall_conf,
                    primary_basis=bp.primary_basis,
                    observed_coverage=coverage,
                    source_models=bp.source_models,
                    observed_intervals=observed_intervals,
                    uncertainty_regions=uncertainty_regions,
                    notes=bp.notes,
                ),
                transform_track=transform_track,
            )
        )

    return SceneReconstructionManifest(
        scene_id=scene_id,
        title=title,
        description=description,
        source_media=source_media,
        camera_id=camera_id,
        camera_intrinsics=camera_intrinsics,
        camera_trajectory=camera_traj,
        entities=reconstructed_entities,
        scale_source="metric_depth_prior",
    )
