import * as THREE from 'three';
import type { LodLevel, ReconstructedEntity } from '../schema/srm';
import { buildProceduralHumanoid, buildProceduralVehicle } from './agents';
import {
  buildProceduralBuilding,
  buildProceduralCliff,
  buildProceduralGround,
  buildProceduralPillar,
  buildProceduralTerrain,
  buildProceduralWall,
} from './architecture';
import {
  buildHybridMeshFromData,
  buildL0BoundingVolume,
  buildObservedPointCloudFromGroup,
  buildReconstructedMeshFromData,
} from './evidence';
import {
  buildProceduralBoulder,
  buildProceduralBox,
  buildProceduralChair,
  buildProceduralPlanter,
  buildProceduralTable,
  buildProceduralTree,
} from './furniture';
import {
  applyProjectiveCameraShader,
  createKeypointSkinnedMeshRig,
} from './skinning';
import {
  type ArticulationRig,
  countGeometryStats,
  type GeneratedEntityVisual,
  type GeneratorBuildOptions,
} from './types';

function invokePolygonGenerator(
  entity: ReconstructedEntity,
  opts: GeneratorBuildOptions,
): { root: THREE.Group; rig?: ArticulationRig } {
  // Normalize L4 procedural fallback to L3 max procedural detail
  const normalizedOpts: GeneratorBuildOptions =
    opts.lod === 'L4' ? { lod: 'L3' } : opts;
  const gen = entity.representations.procedural.generator;
  switch (gen) {
    case 'procedural_ground':
      return { root: buildProceduralGround(entity, normalizedOpts) };
    case 'procedural_terrain':
      return { root: buildProceduralTerrain(entity, normalizedOpts) };
    case 'procedural_wall':
      return { root: buildProceduralWall(entity, normalizedOpts) };
    case 'procedural_cliff':
      return { root: buildProceduralCliff(entity, normalizedOpts) };
    case 'procedural_pillar':
      return { root: buildProceduralPillar(entity, normalizedOpts) };
    case 'procedural_building':
      return { root: buildProceduralBuilding(entity, normalizedOpts) };
    case 'procedural_boulder':
      return { root: buildProceduralBoulder(entity, normalizedOpts) };
    case 'procedural_chair':
      return { root: buildProceduralChair(entity, normalizedOpts) };
    case 'procedural_table':
      return { root: buildProceduralTable(entity, normalizedOpts) };
    case 'procedural_planter':
      return { root: buildProceduralPlanter(entity, normalizedOpts) };
    case 'procedural_tree':
      return { root: buildProceduralTree(entity, normalizedOpts) };
    case 'procedural_humanoid':
      return buildProceduralHumanoid(entity, normalizedOpts);
    case 'procedural_vehicle':
      return buildProceduralVehicle(entity, normalizedOpts);
    case 'procedural_box':
    default:
      return { root: buildProceduralBox(entity, normalizedOpts) };
  }
}

export function buildEntityRepresentation(
  entity: ReconstructedEntity,
  lod: LodLevel,
): GeneratedEntityVisual {
  if (lod === 'L0') {
    const root = buildL0BoundingVolume(entity);
    const stats = countGeometryStats(root);
    return { root, ...stats };
  }

  if (lod === 'POINTS') {
    const hasInline = Boolean(entity.representations.point_cloud.inline_samples?.length);
    const ref = hasInline ? undefined : invokePolygonGenerator(entity, { lod: 'L2' }).root;
    const root = buildObservedPointCloudFromGroup(entity, ref);
    const stats = countGeometryStats(root);
    return { root, ...stats };
  }

  if (lod === 'L4') {
    const hybrid = buildHybridMeshFromData(entity, {
      createSkinRig: createKeypointSkinnedMeshRig,
      applyProjectiveShader: applyProjectiveCameraShader,
    });
    if (hybrid) {
      const stats = countGeometryStats(hybrid.root);
      return { root: hybrid.root, rig: hybrid.rig, ...stats };
    }
    const reconFallback = buildReconstructedMeshFromData(
      entity,
      createKeypointSkinnedMeshRig,
    );
    if (reconFallback) {
      const stats = countGeometryStats(reconFallback.root);
      return { root: reconFallback.root, rig: reconFallback.rig, ...stats };
    }
  }

  if (lod === 'L3') {
    // Prefer real Depth-Anything-V2 triangulated surface mesh when available
    const recon = buildReconstructedMeshFromData(
      entity,
      // A single-view depth shell is not a watertight body and should not be
      // bent by a full-body skeleton; track its root and reproject the live frame.
      undefined,
      applyProjectiveCameraShader,
    );
    if (recon) {
      const stats = countGeometryStats(recon.root);
      return { root: recon.root, rig: recon.rig, ...stats };
    }
    // For tracked people, do not invent a complete avatar when the clip did not
    // produce a measured surface. Keep only observed samples, if any.
    if (entity.category === 'humanoid') {
      const samples = entity.representations.point_cloud.inline_samples;
      const root = samples?.length
        ? buildObservedPointCloudFromGroup(entity)
        : new THREE.Group();
      const stats = countGeometryStats(root);
      return { root, ...stats };
    }
  }

  const built = invokePolygonGenerator(entity, { lod });
  const stats = countGeometryStats(built.root);
  return {
    root: built.root,
    rig: built.rig,
    ...stats,
  };
}
