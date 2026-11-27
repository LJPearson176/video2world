import * as THREE from 'three';
import type {
  CameraPoseSample,
  EpistemicState,
  Keypoint3D,
  ReconstructedEntity,
  TransformSample,
  Vec3,
} from '../schema/srm';

export interface EvaluatedEntityState {
  position: THREE.Vector3;
  quaternion: THREE.Quaternion;
  scale: THREE.Vector3;
  matrix: THREE.Matrix4;
  epistemicState: EpistemicState;
  confidence: number;
  positionSigma: Vec3;
  articulation: Record<string, number>;
  keypoints3d?: Keypoint3D[];
  lastObservedPosition: THREE.Vector3 | null;
}

export interface EvaluatedCameraState {
  position: THREE.Vector3;
  quaternion: THREE.Quaternion;
  epistemicState: 'observed' | 'interpolated';
  poseConfidence: number;
}

const _posA = new THREE.Vector3();
const _posB = new THREE.Vector3();
const _quatA = new THREE.Quaternion();
const _quatB = new THREE.Quaternion();

function findBracketingIndices<T extends { time: number }>(
  samples: readonly T[],
  time: number,
): [number, number, number] {
  if (samples.length === 1 || time <= samples[0].time) {
    return [0, 0, 0];
  }
  const lastIdx = samples.length - 1;
  if (time >= samples[lastIdx].time) {
    return [lastIdx, lastIdx, 0];
  }

  let lo = 0;
  let hi = lastIdx;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (samples[mid].time <= time) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  const dt = samples[hi].time - samples[lo].time;
  const alpha = dt > 1e-6 ? (time - samples[lo].time) / dt : 0;
  return [lo, hi, THREE.MathUtils.clamp(alpha, 0, 1)];
}

function resolveInterpolatedEpistemicState(
  a: TransformSample,
  b: TransformSample,
  alpha: number,
): EpistemicState {
  if (alpha < 0.02) return a.epistemic_state;
  if (alpha > 0.98) return b.epistemic_state;
  if (a.epistemic_state === 'unobserved' || b.epistemic_state === 'unobserved') {
    return 'unobserved';
  }
  if (
    a.epistemic_state === 'occluded_inferred' ||
    b.epistemic_state === 'occluded_inferred'
  ) {
    return 'occluded_inferred';
  }
  return 'interpolated';
}

export function evaluateEntityAtTime(
  entity: ReconstructedEntity,
  time: number,
): EvaluatedEntityState {
  const track = entity.transform_track;
  const [i0, i1, alpha] = findBracketingIndices(track, time);
  const s0 = track[i0];
  const s1 = track[i1];

  _posA.set(s0.position[0], s0.position[1], s0.position[2]);
  _posB.set(s1.position[0], s1.position[1], s1.position[2]);
  const position = new THREE.Vector3().lerpVectors(_posA, _posB, alpha);

  _quatA.set(s0.quaternion[0], s0.quaternion[1], s0.quaternion[2], s0.quaternion[3]);
  _quatB.set(s1.quaternion[0], s1.quaternion[1], s1.quaternion[2], s1.quaternion[3]);
  const quaternion = new THREE.Quaternion().slerpQuaternions(_quatA, _quatB, alpha);

  const sc0 = s0.scale ?? [1, 1, 1];
  const sc1 = s1.scale ?? [1, 1, 1];
  const scale = new THREE.Vector3(
    THREE.MathUtils.lerp(sc0[0], sc1[0], alpha),
    THREE.MathUtils.lerp(sc0[1], sc1[1], alpha),
    THREE.MathUtils.lerp(sc0[2], sc1[2], alpha),
  );

  const matrix = new THREE.Matrix4().compose(position, quaternion, scale);

  const sig0 = s0.position_sigma_m ?? [0.02, 0.02, 0.02];
  const sig1 = s1.position_sigma_m ?? [0.02, 0.02, 0.02];
  const positionSigma: Vec3 = [
    THREE.MathUtils.lerp(sig0[0], sig1[0], alpha),
    THREE.MathUtils.lerp(sig0[1], sig1[1], alpha),
    THREE.MathUtils.lerp(sig0[2], sig1[2], alpha),
  ];

  const articulation: Record<string, number> = {};
  const keys = new Set([
    ...Object.keys(s0.articulation ?? {}),
    ...Object.keys(s1.articulation ?? {}),
  ]);
  for (const key of keys) {
    const v0 = s0.articulation?.[key] ?? 0;
    const v1 = s1.articulation?.[key] ?? v0;
    articulation[key] = THREE.MathUtils.lerp(v0, v1, alpha);
  }

  let keypoints3d: Keypoint3D[] | undefined;
  if (s0.keypoints_3d && s1.keypoints_3d && s0.keypoints_3d.length === s1.keypoints_3d.length) {
    keypoints3d = s0.keypoints_3d.map((kp0, idx) => {
      const kp1 = s1.keypoints_3d![idx];
      return [
        THREE.MathUtils.lerp(kp0[0], kp1[0], alpha),
        THREE.MathUtils.lerp(kp0[1], kp1[1], alpha),
        THREE.MathUtils.lerp(kp0[2], kp1[2], alpha),
        THREE.MathUtils.lerp(kp0[3], kp1[3], alpha),
      ];
    });
  } else if (s0.keypoints_3d) {
    keypoints3d = s0.keypoints_3d;
  }

  const epistemicState =
    i0 === i1 ? s0.epistemic_state : resolveInterpolatedEpistemicState(s0, s1, alpha);
  const confidence = THREE.MathUtils.lerp(s0.confidence, s1.confidence, alpha);

  let lastObservedPosition: THREE.Vector3 | null = null;
  for (let k = i0; k >= 0; k--) {
    const st = track[k].epistemic_state;
    if (st === 'observed' || st === 'interpolated') {
      lastObservedPosition = new THREE.Vector3(...track[k].position);
      break;
    }
  }

  return {
    position,
    quaternion,
    scale,
    matrix,
    epistemicState,
    confidence,
    positionSigma,
    articulation,
    keypoints3d,
    lastObservedPosition,
  };
}

export function evaluateCameraAtTime(
  trajectory: readonly CameraPoseSample[],
  time: number,
): EvaluatedCameraState {
  const [i0, i1, alpha] = findBracketingIndices(trajectory, time);
  const c0 = trajectory[i0];
  const c1 = trajectory[i1];

  _posA.set(c0.position[0], c0.position[1], c0.position[2]);
  _posB.set(c1.position[0], c1.position[1], c1.position[2]);
  const position = new THREE.Vector3().lerpVectors(_posA, _posB, alpha);

  _quatA.set(c0.quaternion[0], c0.quaternion[1], c0.quaternion[2], c0.quaternion[3]);
  _quatB.set(c1.quaternion[0], c1.quaternion[1], c1.quaternion[2], c1.quaternion[3]);
  const quaternion = new THREE.Quaternion().slerpQuaternions(_quatA, _quatB, alpha);

  const epistemicState =
    alpha < 0.03
      ? c0.epistemic_state
      : alpha > 0.97
        ? c1.epistemic_state
        : 'interpolated';

  return {
    position,
    quaternion,
    epistemicState,
    poseConfidence: THREE.MathUtils.lerp(c0.pose_confidence, c1.pose_confidence, alpha),
  };
}
