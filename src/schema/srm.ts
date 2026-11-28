import { z } from 'zod';

export const Vec3Schema = z.tuple([z.number(), z.number(), z.number()]);
export const QuatSchema = z.tuple([z.number(), z.number(), z.number(), z.number()]);
export const Keypoint3DSchema = z.tuple([
  z.number(),
  z.number(),
  z.number(),
  z.number(),
]);

export const EpistemicStateSchema = z.enum([
  'observed',
  'interpolated',
  'occluded_inferred',
  'unobserved',
]);

export const LodLevelSchema = z.enum(['POINTS', 'L0', 'L1', 'L2', 'L3', 'L4']);
export const PreferredLodSchema = z.enum(['L0', 'L1', 'L2', 'L3', 'L4']);

export const EntityCategorySchema = z.enum([
  'ground',
  'terrain',
  'wall',
  'cliff',
  'pillar',
  'building',
  'boulder',
  'chair',
  'table',
  'tree',
  'planter',
  'humanoid',
  'vehicle',
  'prop',
]);

export const ProceduralGeneratorIdSchema = z.enum([
  'procedural_ground',
  'procedural_terrain',
  'procedural_wall',
  'procedural_cliff',
  'procedural_pillar',
  'procedural_building',
  'procedural_boulder',
  'procedural_chair',
  'procedural_table',
  'procedural_tree',
  'procedural_planter',
  'procedural_humanoid',
  'procedural_vehicle',
  'procedural_box',
]);

export const UncertaintyRegionSchema = z.object({
  id: z.string(),
  time_range: z.tuple([z.number().min(0), z.number().min(0)]),
  reason: z.enum([
    'full_occlusion',
    'partial_occlusion',
    'out_of_frustum',
    'depth_ambiguity',
    'self_occlusion_backface',
  ]),
  spatial_sigma_m: Vec3Schema,
  description: z.string(),
});

export const EntityEvidenceSchema = z.object({
  overall_confidence: z.number().min(0).max(1),
  primary_basis: z.enum([
    'observed',
    'procedural_inferred',
    'hybrid',
    'prior_hallucinated',
  ]),
  observed_coverage: z.number().min(0).max(1),
  source_models: z.array(z.string()),
  observed_intervals: z.array(z.tuple([z.number().min(0), z.number().min(0)])),
  uncertainty_regions: z.array(UncertaintyRegionSchema),
  notes: z.string(),
});

export const TransformSampleSchema = z.object({
  time: z.number().min(0),
  position: Vec3Schema,
  quaternion: QuatSchema,
  scale: Vec3Schema.optional(),
  epistemic_state: EpistemicStateSchema,
  confidence: z.number().min(0).max(1),
  position_sigma_m: Vec3Schema.optional(),
  articulation: z.record(z.string(), z.number()).optional(),
  keypoints_3d: z.array(Keypoint3DSchema).optional(),
});

export const ReconstructedMeshSchema = z.object({
  vertices: z.array(Vec3Schema),
  faces: z.array(
    z.tuple([z.number().int().min(0), z.number().int().min(0), z.number().int().min(0)]),
  ),
  uvs: z.array(z.tuple([z.number(), z.number()])).optional(),
  texture_uri: z.string().optional(),
  vertex_colors: z.array(Vec3Schema).optional(),
  ref_keypoints_3d: z.array(Keypoint3DSchema).optional(),
});

export const HybridMeshSchema = z.object({
  vertices: z.array(Vec3Schema),
  faces: z.array(
    z.tuple([z.number().int().min(0), z.number().int().min(0), z.number().int().min(0)]),
  ),
  uvs: z.array(z.tuple([z.number(), z.number()])).optional(),
  texture_uri: z.string().optional(),
  vertex_colors: z.array(Vec3Schema).optional(),
  skin_indices: z.array(z.tuple([z.number().int().min(0), z.number().int().min(0)])).optional(),
  skin_weights: z.array(z.tuple([z.number(), z.number()])).optional(),
  ref_keypoints_3d: z.array(Keypoint3DSchema).optional(),
  projective_tex: z.enum(['dynamic_video', 'static_bg_plate', 'none']).optional(),
});

export const ReconstructedEntitySchema = z.object({
  id: z.string().min(1),
  name: z.string().min(1),
  shot_id: z.string().min(1).optional(),
  layer: z.enum(['environment', 'objects']),
  category: EntityCategorySchema,
  parent_id: z.string().nullable(),
  is_static: z.boolean(),
  bounds: z.object({
    width: z.number().positive(),
    height: z.number().positive(),
    depth: z.number().positive(),
  }),
  material: z.object({
    base_color: z.string(),
    roughness: z.number().min(0).max(1),
    metalness: z.number().min(0).max(1),
    opacity: z.number().min(0).max(1).optional(),
  }),
  representations: z.object({
    preferred_lod: PreferredLodSchema,
    procedural: z.object({
      generator: ProceduralGeneratorIdSchema,
      parameters: z.record(z.string(), z.union([z.number(), z.string(), z.boolean()])),
    }),
    point_cloud: z.object({
      point_count: z.number().int().min(8),
      sampling_seed: z.number().int(),
      surface_noise_m: z.number().min(0),
      external_uri: z.string().optional(),
      inline_samples: z.array(Vec3Schema).optional(),
      inline_colors: z.array(Vec3Schema).optional(),
    }),
    reconstructed_mesh: ReconstructedMeshSchema.optional(),
    hybrid_mesh: HybridMeshSchema.optional(),
    mesh_asset: z
      .object({
        glb_uri: z.string().optional(),
        subdivision_level: z.number().int().min(1).max(5).optional(),
        bevel_radius: z.number().min(0).optional(),
      })
      .optional(),
  }),
  evidence: EntityEvidenceSchema,
  transform_track: z.array(TransformSampleSchema).min(1),
});

export const ShotSegmentSchema = z.object({
  id: z.string().min(1),
  index: z.number().int().min(0),
  start_time: z.number().min(0),
  end_time: z.number().min(0),
  ref_time: z.number().min(0),
  bg_plate_uri: z.string().optional(),
  entity_ids: z.array(z.string()),
});

export const CameraPoseSampleSchema = z.object({
  time: z.number().min(0),
  position: Vec3Schema,
  quaternion: QuatSchema,
  epistemic_state: z.enum(['observed', 'interpolated']),
  pose_confidence: z.number().min(0).max(1),
});

export const SceneReconstructionManifestSchema = z.object({
  schema_version: z.literal('0.1.0'),
  scene_id: z.string().min(1),
  title: z.string().min(1),
  description: z.string().optional(),
  compiled_at: z.string(),
  coordinate_system: z.object({
    frame: z.literal('world_metric'),
    handedness: z.literal('right_handed'),
    up_axis: z.enum(['Y', 'Z']),
    unit: z.literal('meter'),
    gravity_aligned: z.boolean(),
    scale_source: z.enum([
      'metric_depth_prior',
      'ground_plane_ransac',
      'known_object_prior',
      'multi_view_colmap',
      'synthetic_ground_truth',
    ]),
  }),
  source_media: z.object({
    uri: z.string().optional(),
    depth_uri: z.string().optional(),
    masks_uri: z.string().optional(),
    bg_plate_uri: z.string().optional(),
    ref_time: z.number().min(0).optional(),
    duration: z.number().positive(),
    fps: z.number().positive(),
    resolution: z.tuple([z.number().int().positive(), z.number().int().positive()]),
    keyframes: z.array(z.number().min(0)),
    scene_cuts: z.array(z.number().min(0)),
  }),
  shots: z.array(ShotSegmentSchema).optional(),
  camera: z.object({
    id: z.string(),
    intrinsics: z.object({
      fov_y_deg: z.number().gt(0).lt(180),
      aspect: z.number().positive(),
      near: z.number().positive(),
      far: z.number().positive(),
      focal_px: z.tuple([z.number(), z.number()]).optional(),
      principal_px: z.tuple([z.number(), z.number()]).optional(),
    }),
    trajectory: z.array(CameraPoseSampleSchema).min(1),
  }),
  compiler_provenance: z.object({
    pipeline_version: z.string(),
    models: z.array(
      z.object({
        role: z.string(),
        name: z.string(),
        version: z.string(),
      }),
    ),
  }),
  entities: z.array(ReconstructedEntitySchema),
});

export type Vec3 = z.infer<typeof Vec3Schema>;
export type Quat = z.infer<typeof QuatSchema>;
export type Keypoint3D = z.infer<typeof Keypoint3DSchema>;
export type EpistemicState = z.infer<typeof EpistemicStateSchema>;
export type LodLevel = z.infer<typeof LodLevelSchema>;
export type PreferredLod = z.infer<typeof PreferredLodSchema>;
export type EntityCategory = z.infer<typeof EntityCategorySchema>;
export type ProceduralGeneratorId = z.infer<typeof ProceduralGeneratorIdSchema>;
export type UncertaintyRegion = z.infer<typeof UncertaintyRegionSchema>;
export type EntityEvidence = z.infer<typeof EntityEvidenceSchema>;
export type TransformSample = z.infer<typeof TransformSampleSchema>;
export type ReconstructedMesh = z.infer<typeof ReconstructedMeshSchema>;
export type HybridMesh = z.infer<typeof HybridMeshSchema>;
export type ReconstructedEntity = z.infer<typeof ReconstructedEntitySchema>;
export type ShotSegment = z.infer<typeof ShotSegmentSchema>;
export type CameraPoseSample = z.infer<typeof CameraPoseSampleSchema>;
export type SceneReconstructionManifest = z.infer<typeof SceneReconstructionManifestSchema>;

export function parseSceneManifest(raw: unknown): SceneReconstructionManifest {
  return SceneReconstructionManifestSchema.parse(raw);
}
