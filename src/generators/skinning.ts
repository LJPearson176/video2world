import * as THREE from 'three';
import type { Keypoint3D } from '../schema/srm';
import type { ArticulationRig } from './types';

export type ProjectiveTexMode = 'none' | 'dynamic_video' | 'static_bg_plate';

export interface ProjectiveShaderUniforms {
  uProjTex: { value: THREE.Texture | null };
  uProjViewProj: { value: THREE.Matrix4 };
  uProjCamPos: { value: THREE.Vector3 };
  uProjStrength: { value: number };
  uProjMinCos: { value: number };
  uProjCosRamp: { value: number };
}

const BONE_SEGMENTS_COCO: ReadonlyArray<[number, number]> = [
  [3, 4],   // 0: Head (fallback segment; uses 3D head basis)
  [5, 0],   // 1: Neck (midShoulder -> headCenter handled specially)
  [11, 5],  // 2: Torso / Ribcage (midHip -> midShoulder)
  [12, 11], // 3: Pelvis (R_hip -> L_hip)
  [6, 5],   // 4: Clavicle (R_sh -> L_sh)
  [5, 7],   // 5: L Upper Arm
  [7, 9],   // 6: L Forearm
  [6, 8],   // 7: R Upper Arm
  [8, 10],  // 8: R Forearm
  [11, 13], // 9: L Thigh
  [13, 15], // 10: L Shin
  [12, 14], // 11: R Thigh
  [14, 16], // 12: R Shin
];

const NUM_BONES = 13;

function extractJointVecs(kps: ReadonlyArray<Keypoint3D>, out: THREE.Vector3[]): void {
  for (let i = 0; i < 17; i++) {
    const kp = kps[i];
    out[i].set(kp[0], kp[1], kp[2]);
  }
}

function computeHeadMatrix(j: ReadonlyArray<THREE.Vector3>, outMat: THREE.Matrix4): void {
  const headCenter = new THREE.Vector3()
    .copy(j[3])
    .add(j[4])
    .multiplyScalar(0.35)
    .addScaledVector(j[0], 0.3);

  const shRL = new THREE.Vector3().subVectors(j[5], j[6]);
  if (shRL.lengthSq() < 1e-6) shRL.set(1, 0, 0);
  else shRL.normalize();

  const earRL = new THREE.Vector3().subVectors(j[3], j[4]);
  if (earRL.lengthSq() < 1e-4) {
    earRL.copy(shRL);
  } else {
    earRL.normalize();
    if (earRL.dot(shRL) < 0) earRL.negate();
    earRL.lerp(shRL, 0.45).normalize();
  }

  const hFwd = new THREE.Vector3().subVectors(j[0], headCenter);
  if (hFwd.lengthSq() < 1e-5) {
    hFwd.set(0, 0, 1);
  } else {
    hFwd.normalize();
  }

  const hUp = new THREE.Vector3().crossVectors(hFwd, earRL);
  if (hUp.lengthSq() < 1e-6) {
    hUp.set(0, 1, 0);
  } else {
    hUp.normalize();
    if (hUp.y < 0) hUp.negate();
  }

  const hRight = new THREE.Vector3().crossVectors(hUp, hFwd).normalize();
  outMat.makeBasis(hRight, hUp, hFwd);
  outMat.setPosition(headCenter);
}

function computeTorsoMatrix(
  j: ReadonlyArray<THREE.Vector3>,
  outMat: THREE.Matrix4,
): { spineLen: number } {
  const midSh = new THREE.Vector3().addVectors(j[5], j[6]).multiplyScalar(0.5);
  const midHip = new THREE.Vector3().addVectors(j[11], j[12]).multiplyScalar(0.5);
  const center = new THREE.Vector3().addVectors(midHip, midSh).multiplyScalar(0.5);

  const spineVec = new THREE.Vector3().subVectors(midSh, midHip);
  const spineLen = Math.max(0.1, spineVec.length());
  const tUp = spineVec.divideScalar(spineLen);

  const shRL = new THREE.Vector3().subVectors(j[5], j[6]);
  if (shRL.lengthSq() < 1e-5) shRL.set(1, 0, 0);
  else shRL.normalize();

  const tFwd = new THREE.Vector3().crossVectors(shRL, tUp);
  if (tFwd.lengthSq() < 1e-5) tFwd.set(0, 0, 1);
  else tFwd.normalize();

  const tLeft = new THREE.Vector3().crossVectors(tUp, tFwd).normalize();
  outMat.makeBasis(tLeft, tUp, tFwd);
  outMat.setPosition(center);
  return { spineLen };
}

function computePelvisMatrix(j: ReadonlyArray<THREE.Vector3>, outMat: THREE.Matrix4): void {
  const midSh = new THREE.Vector3().addVectors(j[5], j[6]).multiplyScalar(0.5);
  const midHip = new THREE.Vector3().addVectors(j[11], j[12]).multiplyScalar(0.5);
  const spineUp = new THREE.Vector3().subVectors(midSh, midHip);
  if (spineUp.lengthSq() < 1e-5) spineUp.set(0, 1, 0);
  else spineUp.normalize();

  const hipRL = new THREE.Vector3().subVectors(j[11], j[12]);
  if (hipRL.lengthSq() < 1e-5) hipRL.set(1, 0, 0);
  else hipRL.normalize();

  const pFwd = new THREE.Vector3().crossVectors(hipRL, spineUp);
  if (pFwd.lengthSq() < 1e-5) pFwd.set(0, 0, 1);
  else pFwd.normalize();

  const pUp = new THREE.Vector3().crossVectors(pFwd, hipRL).normalize();
  outMat.makeBasis(hipRL, pUp, pFwd);
  outMat.setPosition(midHip);
}

function getBoneEndpoints(
  boneIdx: number,
  j: ReadonlyArray<THREE.Vector3>,
  outA: THREE.Vector3,
  outB: THREE.Vector3,
): void {
  if (boneIdx === 0) {
    const hc = new THREE.Vector3()
      .copy(j[3])
      .add(j[4])
      .multiplyScalar(0.35)
      .addScaledVector(j[0], 0.3);
    outA.copy(hc).addScaledVector(new THREE.Vector3(0, -0.08, 0), 1);
    outB.copy(j[0]);
    return;
  }
  if (boneIdx === 1) {
    outA.addVectors(j[5], j[6]).multiplyScalar(0.5);
    outB
      .copy(j[3])
      .add(j[4])
      .multiplyScalar(0.35)
      .addScaledVector(j[0], 0.3);
    return;
  }
  if (boneIdx === 2) {
    outA.addVectors(j[11], j[12]).multiplyScalar(0.5);
    outB.addVectors(j[5], j[6]).multiplyScalar(0.5);
    return;
  }
  const [ia, ib] = BONE_SEGMENTS_COCO[boneIdx];
  outA.copy(j[ia]);
  outB.copy(j[ib]);
}

/**
 * Computes 2-bone inverse-distance skinning weights automatically for dense meshes
 * (`L3` reconstructed_mesh) that do not carry explicit lofted `skin_indices`.
 */
function buildAutomaticBoneSkinning(
  restPositions: Float32Array,
  refJoints: ReadonlyArray<THREE.Vector3>,
): { indices: Uint8Array; weights: Float32Array } {
  const nVerts = Math.floor(restPositions.length / 3);
  const indices = new Uint8Array(nVerts * 2);
  const weights = new Float32Array(nVerts * 2);

  const segA = Array.from({ length: NUM_BONES }, () => new THREE.Vector3());
  const segB = Array.from({ length: NUM_BONES }, () => new THREE.Vector3());
  for (let b = 0; b < NUM_BONES; b++) {
    getBoneEndpoints(b, refJoints, segA[b], segB[b]);
  }

  const p = new THREE.Vector3();
  const ab = new THREE.Vector3();
  const ap = new THREE.Vector3();

  for (let v = 0; v < nVerts; v++) {
    p.set(restPositions[v * 3], restPositions[v * 3 + 1], restPositions[v * 3 + 2]);
    let bestB0 = 2;
    let bestD0 = Infinity;
    let bestB1 = 2;
    let bestD1 = Infinity;

    for (let b = 0; b < NUM_BONES; b++) {
      ab.subVectors(segB[b], segA[b]);
      ap.subVectors(p, segA[b]);
      const denom = Math.max(1e-6, ab.lengthSq());
      const t = THREE.MathUtils.clamp(ap.dot(ab) / denom, 0, 1);
      const cx = segA[b].x + ab.x * t - p.x;
      const cy = segA[b].y + ab.y * t - p.y;
      const cz = segA[b].z + ab.z * t - p.z;
      let dist = Math.sqrt(cx * cx + cy * cy + cz * cz);
      // Slight bias favoring torso/head volume capture within anatomical radius
      if (b === 0) dist *= 0.88;
      if (b === 2) dist *= 0.92;

      if (dist < bestD0) {
        bestD1 = bestD0;
        bestB1 = bestB0;
        bestD0 = dist;
        bestB0 = b;
      } else if (dist < bestD1) {
        bestD1 = dist;
        bestB1 = b;
      }
    }

    const inv0 = 1 / Math.pow(bestD0 + 0.035, 2.2);
    const inv1 = 1 / Math.pow(bestD1 + 0.035, 2.2);
    const sum = inv0 + inv1;
    indices[v * 2] = bestB0;
    indices[v * 2 + 1] = bestB1;
    weights[v * 2] = inv0 / sum;
    weights[v * 2 + 1] = inv1 / sum;
  }

  return { indices, weights };
}

/**
 * Creates a real-time 13-bone Linear Blend Skinning (LBS) articulation rig driven
 * directly by tracked 3D COCO keypoints relative to `refKeypoints3d`.
 */
export function createKeypointSkinnedMeshRig(
  geom: THREE.BufferGeometry,
  restPositions: Float32Array,
  refKeypoints3d: ReadonlyArray<Keypoint3D>,
  explicitIndices?: ReadonlyArray<[number, number]>,
  explicitWeights?: ReadonlyArray<[number, number]>,
): ArticulationRig {
  const nVerts = Math.floor(restPositions.length / 3);
  const refJoints = Array.from({ length: 17 }, () => new THREE.Vector3());
  const curJoints = Array.from({ length: 17 }, () => new THREE.Vector3());
  extractJointVecs(refKeypoints3d, refJoints);

  let skinIndices: Uint8Array;
  let skinWeights: Float32Array;
  if (
    explicitIndices &&
    explicitWeights &&
    explicitIndices.length === nVerts &&
    explicitWeights.length === nVerts
  ) {
    skinIndices = new Uint8Array(nVerts * 2);
    skinWeights = new Float32Array(nVerts * 2);
    for (let i = 0; i < nVerts; i++) {
      skinIndices[i * 2] = explicitIndices[i][0];
      skinIndices[i * 2 + 1] = explicitIndices[i][1];
      const w0 = explicitWeights[i][0];
      const w1 = explicitWeights[i][1];
      const s = Math.max(1e-5, w0 + w1);
      skinWeights[i * 2] = w0 / s;
      skinWeights[i * 2 + 1] = w1 / s;
    }
  } else {
    const auto = buildAutomaticBoneSkinning(restPositions, refJoints);
    skinIndices = auto.indices;
    skinWeights = auto.weights;
  }

  // Precompute reference inverse matrices for orthonormal frame bones (0: Head, 2: Torso, 3: Pelvis)
  const refHeadInv = new THREE.Matrix4();
  computeHeadMatrix(refJoints, refHeadInv);
  refHeadInv.invert();

  const refTorsoMat = new THREE.Matrix4();
  const { spineLen: refSpineLen } = computeTorsoMatrix(refJoints, refTorsoMat);
  const refTorsoInv = refTorsoMat.clone().invert();

  const refPelvisInv = new THREE.Matrix4();
  computePelvisMatrix(refJoints, refPelvisInv);
  refPelvisInv.invert();

  // Precompute reference midpoints, unit directions, and lengths for segment bones
  const refSegMid = Array.from({ length: NUM_BONES }, () => new THREE.Vector3());
  const refSegDir = Array.from({ length: NUM_BONES }, () => new THREE.Vector3(0, 1, 0));
  const refSegLen = new Float64Array(NUM_BONES);
  {
    const a = new THREE.Vector3();
    const b = new THREE.Vector3();
    for (let k = 0; k < NUM_BONES; k++) {
      if (k === 0 || k === 2 || k === 3) continue;
      getBoneEndpoints(k, refJoints, a, b);
      refSegMid[k].addVectors(a, b).multiplyScalar(0.5);
      refSegDir[k].subVectors(b, a);
      const len = Math.max(0.03, refSegDir[k].length());
      refSegLen[k] = len;
      refSegDir[k].divideScalar(len);
    }
  }

  // Per-frame reusable scratch transforms (zero GC churn during 60fps playback)
  const boneDeltaMats = Array.from({ length: NUM_BONES }, () => new THREE.Matrix4());
  const tmpMat = new THREE.Matrix4();
  const tmpScaleMat = new THREE.Matrix4();
  const tmpQuat = new THREE.Quaternion();
  const curA = new THREE.Vector3();
  const curB = new THREE.Vector3();
  const curMid = new THREE.Vector3();
  const curDir = new THREE.Vector3();
  let normalFrameCounter = 0;

  return {
    update(_articulation, keypoints3d?: Keypoint3D[]) {
      if (!keypoints3d || keypoints3d.length < 17) return;
      extractJointVecs(keypoints3d, curJoints);

      // Bone 0: Head
      computeHeadMatrix(curJoints, tmpMat);
      boneDeltaMats[0].multiplyMatrices(tmpMat, refHeadInv);

      // Bone 2: Torso / Ribcage with subtle clamped axial compression/extension
      const { spineLen: curSpineLen } = computeTorsoMatrix(curJoints, tmpMat);
      const spineStretch = THREE.MathUtils.clamp(curSpineLen / refSpineLen, 0.88, 1.12);
      tmpScaleMat.makeScale(1, spineStretch, 1);
      tmpMat.multiply(tmpScaleMat);
      boneDeltaMats[2].multiplyMatrices(tmpMat, refTorsoInv);

      // Bone 3: Pelvis
      computePelvisMatrix(curJoints, tmpMat);
      boneDeltaMats[3].multiplyMatrices(tmpMat, refPelvisInv);

      // Segment Bones (1, 4, 5..12): twist-free shortest-arc rotation + clamped axial stretch
      for (let k = 0; k < NUM_BONES; k++) {
        if (k === 0 || k === 2 || k === 3) continue;
        getBoneEndpoints(k, curJoints, curA, curB);
        curMid.addVectors(curA, curB).multiplyScalar(0.5);
        curDir.subVectors(curB, curA);
        const curLen = Math.max(0.03, curDir.length());
        curDir.divideScalar(curLen);

        tmpQuat.setFromUnitVectors(refSegDir[k], curDir);
        const stretch = THREE.MathUtils.clamp(curLen / refSegLen[k], 0.86, 1.14);

        // Build M_k(t) = T(curMid) * R(tmpQuat) * S_along_refDir(stretch) * T(-refMid)
        // First: R(tmpQuat)
        tmpMat.makeRotationFromQuaternion(tmpQuat);
        // Apply rank-1 axial stretch along refSegDir before rotation:
        // R * (I + (s - 1) d d^T)
        const dx = refSegDir[k].x;
        const dy = refSegDir[k].y;
        const dz = refSegDir[k].z;
        const sm1 = stretch - 1.0;
        tmpScaleMat.set(
          1 + sm1 * dx * dx, sm1 * dx * dy, sm1 * dx * dz, 0,
          sm1 * dy * dx, 1 + sm1 * dy * dy, sm1 * dy * dz, 0,
          sm1 * dz * dx, sm1 * dz * dy, 1 + sm1 * dz * dz, 0,
          0, 0, 0, 1,
        );
        boneDeltaMats[k].multiplyMatrices(tmpMat, tmpScaleMat);

        const me = boneDeltaMats[k].elements;
        const rmx = refSegMid[k].x;
        const rmy = refSegMid[k].y;
        const rmz = refSegMid[k].z;
        me[12] = curMid.x - (me[0] * rmx + me[4] * rmy + me[8] * rmz);
        me[13] = curMid.y - (me[1] * rmx + me[5] * rmy + me[9] * rmz);
        me[14] = curMid.z - (me[2] * rmx + me[6] * rmy + me[10] * rmz);
      }

      const posAttr = geom.getAttribute('position') as THREE.BufferAttribute;
      const outArr = posAttr.array as Float32Array;

      for (let v = 0; v < nVerts; v++) {
        const vx = restPositions[v * 3];
        const vy = restPositions[v * 3 + 1];
        const vz = restPositions[v * 3 + 2];

        const b0 = skinIndices[v * 2];
        const b1 = skinIndices[v * 2 + 1];
        const w0 = skinWeights[v * 2];
        const w1 = skinWeights[v * 2 + 1];

        const m0 = boneDeltaMats[b0].elements;
        const p0x = m0[0] * vx + m0[4] * vy + m0[8] * vz + m0[12];
        const p0y = m0[1] * vx + m0[5] * vy + m0[9] * vz + m0[13];
        const p0z = m0[2] * vx + m0[6] * vy + m0[10] * vz + m0[14];

        let sx: number;
        let sy: number;
        let sz: number;
        if (w1 < 1e-4 || b0 === b1) {
          sx = p0x;
          sy = p0y;
          sz = p0z;
        } else {
          const m1 = boneDeltaMats[b1].elements;
          const p1x = m1[0] * vx + m1[4] * vy + m1[8] * vz + m1[12];
          const p1y = m1[1] * vx + m1[5] * vy + m1[9] * vz + m1[13];
          const p1z = m1[2] * vx + m1[6] * vy + m1[10] * vz + m1[14];

          sx = w0 * p0x + w1 * p1x;
          sy = w0 * p0y + w1 * p1y;
          sz = w0 * p0z + w1 * p1z;
        }

        const dx = sx - vx;
        const dy = sy - vy;
        const dz = sz - vz;
        const dLen = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (dLen > 0.24) {
          const sClamp = (0.24 + 0.08 * Math.tanh((dLen - 0.24) / 0.08)) / dLen;
          outArr[v * 3] = vx + dx * sClamp;
          outArr[v * 3 + 1] = vy + dy * sClamp;
          outArr[v * 3 + 2] = vz + dz * sClamp;
        } else {
          outArr[v * 3] = sx;
          outArr[v * 3 + 1] = sy;
          outArr[v * 3 + 2] = sz;
        }
      }

      posAttr.needsUpdate = true;
      normalFrameCounter = (normalFrameCounter + 1) & 1;
      if (normalFrameCounter === 0) {
        geom.computeVertexNormals();
      }
    },
  };
}

// Shared fallback 1x1 white data texture so uProjTex always has a valid sampler unit bound
const FALLBACK_WHITE_TEX = (() => {
  const data = new Uint8Array([255, 255, 255, 255]);
  const tex = new THREE.DataTexture(data, 1, 1, THREE.RGBAFormat);
  tex.needsUpdate = true;
  return tex;
})();

/**
 * Upgrades a `MeshStandardMaterial` with camera-space projective texture mapping
 * (`dynamic_video` for articulated subjects, `static_bg_plate` for inpainted background
 * geometry), smoothly feathering grazing angles and frustum borders into vertex colors.
 */
export function applyProjectiveCameraShader(
  material: THREE.MeshStandardMaterial,
  mode: Exclude<ProjectiveTexMode, 'none'>,
): ProjectiveShaderUniforms {
  const uniforms: ProjectiveShaderUniforms = {
    uProjTex: { value: FALLBACK_WHITE_TEX },
    uProjViewProj: { value: new THREE.Matrix4() },
    uProjCamPos: { value: new THREE.Vector3(0, 1.2, 3) },
    uProjStrength: { value: 0.0 },
    uProjMinCos: { value: mode === 'dynamic_video' ? 0.50 : 0.06 },
    uProjCosRamp: { value: mode === 'dynamic_video' ? 0.30 : 0.20 },
  };

  material.userData.projectiveMode = mode;
  material.userData.projectiveUniforms = uniforms;
  material.customProgramCacheKey = () => `v2w-proj-${mode}`;

  material.onBeforeCompile = (shader) => {
    shader.uniforms.uProjTex = uniforms.uProjTex;
    shader.uniforms.uProjViewProj = uniforms.uProjViewProj;
    shader.uniforms.uProjCamPos = uniforms.uProjCamPos;
    shader.uniforms.uProjStrength = uniforms.uProjStrength;
    shader.uniforms.uProjMinCos = uniforms.uProjMinCos;
    shader.uniforms.uProjCosRamp = uniforms.uProjCosRamp;

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
varying vec3 vProjWorldPos;
varying vec3 vProjWorldNorm;`,
      )
      .replace(
        '#include <worldpos_vertex>',
        `#include <worldpos_vertex>
vProjWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;
vProjWorldNorm = normalize(mat3(modelMatrix) * vec3(normal));`,
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
uniform sampler2D uProjTex;
uniform mat4 uProjViewProj;
uniform vec3 uProjCamPos;
uniform float uProjStrength;
uniform float uProjMinCos;
uniform float uProjCosRamp;
varying vec3 vProjWorldPos;
varying vec3 vProjWorldNorm;`,
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
float v2wProjW = 0.0;
vec3 v2wProjLinear = vec3(0.0);
if (uProjStrength > 0.005) {
  vec4 clipP = uProjViewProj * vec4(vProjWorldPos, 1.0);
  if (clipP.w > 0.15) {
    vec2 uvP = clipP.xy / clipP.w * 0.5 + 0.5;
    if (uvP.x > 0.002 && uvP.x < 0.998 && uvP.y > 0.002 && uvP.y < 0.998) {
      vec3 viewRay = normalize(uProjCamPos - vProjWorldPos);
      vec3 surfN = normalize(vProjWorldNorm);
      // Double-sided static relief meshes face the camera; use abs(dot) on static plates, strict front-face dot on closed dynamic bodies
      float dotNV = ${mode === 'static_bg_plate' ? 'abs(dot(surfN, viewRay))' : 'dot(surfN, viewRay)'};
      float angleW = smoothstep(uProjMinCos, uProjMinCos + uProjCosRamp, dotNV);
      float borderW = smoothstep(0.002, 0.03, uvP.x) * smoothstep(0.998, 0.97, uvP.x)
                    * smoothstep(0.002, 0.03, uvP.y) * smoothstep(0.998, 0.97, uvP.y);
      v2wProjW = angleW * borderW * uProjStrength;
      if (v2wProjW > 0.002) {
        v2wProjLinear = texture2D(uProjTex, uvP).rgb;
        diffuseColor.rgb = mix(diffuseColor.rgb, clamp(v2wProjLinear * 1.35 + vec3(0.006), 0.0, 1.0), v2wProjW);
      }
    }
  }
}`,
      )
      .replace(
        '#include <emissivemap_fragment>',
        `#include <emissivemap_fragment>
if (v2wProjW > 0.002) {
  totalEmissiveRadiance += v2wProjLinear * (0.38 * v2wProjW);
}`,
      );
  };

  return uniforms;
}
