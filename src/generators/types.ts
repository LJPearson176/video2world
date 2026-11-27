import * as THREE from 'three';
import type { Keypoint3D, LodLevel, ReconstructedEntity } from '../schema/srm';

export type ShadingMode = 'material' | 'epistemic' | 'confidence' | 'wireframe';
export type OcclusionPolicy = 'hypothesis_with_uncertainty' | 'strict_observed_only';

export interface ArticulationRig {
  update(articulation: Record<string, number>, keypoints3d?: Keypoint3D[]): void;
}

export interface GeneratedEntityVisual {
  root: THREE.Group;
  rig?: ArticulationRig;
  vertexCount: number;
  triangleCount: number;
}

export function numParam(
  params: Record<string, number | string | boolean>,
  key: string,
  fallback: number,
): number {
  const val = params[key];
  return typeof val === 'number' && Number.isFinite(val) ? val : fallback;
}

export function boolParam(
  params: Record<string, number | string | boolean>,
  key: string,
  fallback: boolean,
): boolean {
  const val = params[key];
  return typeof val === 'boolean' ? val : fallback;
}

export function createEntityMaterial(
  entity: ReconstructedEntity,
  tintFactor = 1.0,
): THREE.MeshStandardMaterial {
  const color = new THREE.Color(entity.material.base_color);
  if (tintFactor !== 1.0) {
    color.multiplyScalar(tintFactor);
  }
  const mat = new THREE.MeshStandardMaterial({
    color,
    roughness: entity.material.roughness,
    metalness: entity.material.metalness,
    transparent: (entity.material.opacity ?? 1) < 1,
    opacity: entity.material.opacity ?? 1,
  });
  mat.userData.baseColorHex = color.getHex();
  mat.userData.baseRoughness = entity.material.roughness;
  mat.userData.baseMetalness = entity.material.metalness;
  return mat;
}

export function countGeometryStats(root: THREE.Object3D): {
  vertexCount: number;
  triangleCount: number;
} {
  let vertexCount = 0;
  let triangleCount = 0;
  root.traverse((obj) => {
    if (obj instanceof THREE.Mesh) {
      const geom = obj.geometry as THREE.BufferGeometry;
      const pos = geom.getAttribute('position');
      if (pos) {
        vertexCount += pos.count;
        if (geom.index) {
          triangleCount += Math.floor(geom.index.count / 3);
        } else {
          triangleCount += Math.floor(pos.count / 3);
        }
      }
    } else if (obj instanceof THREE.Points) {
      const pos = (obj.geometry as THREE.BufferGeometry).getAttribute('position');
      if (pos) vertexCount += pos.count;
    }
  });
  return { vertexCount, triangleCount };
}

export interface GeneratorBuildOptions {
  lod: Exclude<LodLevel, 'POINTS' | 'L0'>;
}
