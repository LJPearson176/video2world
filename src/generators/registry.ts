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
  type ArticulationRig,
  countGeometryStats,
  type GeneratedEntityVisual,
  type GeneratorBuildOptions,
} from './types';

function invokePolygonGenerator(
  entity: ReconstructedEntity,
  opts: GeneratorBuildOptions,
): { root: THREE.Group; rig?: ArticulationRig } {
  const gen = entity.representations.procedural.generator;
  switch (gen) {
    case 'procedural_ground':
      return { root: buildProceduralGround(entity, opts) };
    case 'procedural_terrain':
      return { root: buildProceduralTerrain(entity, opts) };
    case 'procedural_wall':
      return { root: buildProceduralWall(entity, opts) };
    case 'procedural_cliff':
      return { root: buildProceduralCliff(entity, opts) };
    case 'procedural_pillar':
      return { root: buildProceduralPillar(entity, opts) };
    case 'procedural_building':
      return { root: buildProceduralBuilding(entity, opts) };
    case 'procedural_boulder':
      return { root: buildProceduralBoulder(entity, opts) };
    case 'procedural_chair':
      return { root: buildProceduralChair(entity, opts) };
    case 'procedural_table':
      return { root: buildProceduralTable(entity, opts) };
    case 'procedural_planter':
      return { root: buildProceduralPlanter(entity, opts) };
    case 'procedural_tree':
      return { root: buildProceduralTree(entity, opts) };
    case 'procedural_humanoid':
      return buildProceduralHumanoid(entity, opts);
    case 'procedural_vehicle':
      return buildProceduralVehicle(entity, opts);
    case 'procedural_box':
    default:
      return { root: buildProceduralBox(entity, opts) };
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

  if (lod === 'L3') {
    // Prefer real Depth-Anything-V2 triangulated surface mesh when available
    const reconMesh = buildReconstructedMeshFromData(entity);
    if (reconMesh) {
      const stats = countGeometryStats(reconMesh);
      return { root: reconMesh, ...stats };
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
