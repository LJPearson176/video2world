import * as THREE from 'three';
import type { EpistemicState, ReconstructedEntity, Vec3 } from '../schema/srm';

/** Mulberry32 deterministic PRNG so point clouds stay temporally stable across rebuilds. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Renders an entity's observed 3D point cloud. When real back-projected RGB samples
 * (`inline_samples` + `inline_colors`) are present in the manifest, renders those exact
 * observed world points; otherwise samples the procedural surface geometry.
 */
export function buildObservedPointCloudFromGroup(
  entity: ReconstructedEntity,
  referenceGroup?: THREE.Group,
): THREE.Group {
  const group = new THREE.Group();
  group.name = `${entity.id}_points`;

  const pcSpec = entity.representations.point_cloud;
  const baseColor = new THREE.Color(entity.material.base_color);

  if (pcSpec.inline_samples && pcSpec.inline_samples.length > 0) {
    const samples = pcSpec.inline_samples;
    const cols = pcSpec.inline_colors;
    const n = samples.length;
    const positions = new Float32Array(n * 3);
    const colors = new Float32Array(n * 3);

    for (let i = 0; i < n; i++) {
      positions[i * 3] = samples[i][0];
      positions[i * 3 + 1] = samples[i][1];
      positions[i * 3 + 2] = samples[i][2];

      if (cols && cols[i]) {
        colors[i * 3] = cols[i][0];
        colors[i * 3 + 1] = cols[i][1];
        colors[i * 3 + 2] = cols[i][2];
      } else {
        colors[i * 3] = baseColor.r;
        colors[i * 3 + 1] = baseColor.g;
        colors[i * 3 + 2] = baseColor.b;
      }
    }

    const ptGeom = new THREE.BufferGeometry();
    ptGeom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    ptGeom.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    const ptMat = new THREE.PointsMaterial({
      size: entity.category === 'terrain' || entity.category === 'ground' ? 0.085 : 0.065,
      vertexColors: true,
      sizeAttenuation: true,
    });
    const points = new THREE.Points(ptGeom, ptMat);
    points.userData.isPointCloud = true;
    group.add(points);
    return group;
  }

  const rng = mulberry32(pcSpec.sampling_seed);
  const triangles: Array<{
    a: THREE.Vector3;
    b: THREE.Vector3;
    c: THREE.Vector3;
    normalZ: number;
    normalY: number;
    area: number;
    color: THREE.Color;
  }> = [];

  if (referenceGroup) {
    referenceGroup.updateMatrixWorld(true);
    const vA = new THREE.Vector3();
    const vB = new THREE.Vector3();
    const vC = new THREE.Vector3();
    const e1 = new THREE.Vector3();
    const e2 = new THREE.Vector3();
    const norm = new THREE.Vector3();

    referenceGroup.traverse((child) => {
      if (!(child instanceof THREE.Mesh)) return;
      const geom = child.geometry as THREE.BufferGeometry;
      const pos = geom.getAttribute('position');
      if (!pos) return;
      const matColor =
        child.material instanceof THREE.MeshStandardMaterial
          ? child.material.color.clone()
          : baseColor.clone();

      const index = geom.getIndex();
      const triCount = index ? Math.floor(index.count / 3) : Math.floor(pos.count / 3);

      for (let i = 0; i < triCount; i++) {
        const i0 = index ? index.getX(i * 3) : i * 3;
        const i1 = index ? index.getX(i * 3 + 1) : i * 3 + 1;
        const i2 = index ? index.getX(i * 3 + 2) : i * 3 + 2;

        vA.fromBufferAttribute(pos, i0).applyMatrix4(child.matrixWorld);
        vB.fromBufferAttribute(pos, i1).applyMatrix4(child.matrixWorld);
        vC.fromBufferAttribute(pos, i2).applyMatrix4(child.matrixWorld);

        e1.subVectors(vB, vA);
        e2.subVectors(vC, vA);
        norm.crossVectors(e1, e2);
        const area = 0.5 * norm.length();
        if (area < 1e-6) continue;
        norm.normalize();

        const coverage = entity.evidence.observed_coverage;
        const rearPenalty = norm.z < -0.35 && coverage < 0.82 ? 0.18 : 1.0;

        triangles.push({
          a: vA.clone(),
          b: vB.clone(),
          c: vC.clone(),
          normalZ: norm.z,
          normalY: norm.y,
          area: area * rearPenalty,
          color: matColor,
        });
      }
    });
  }

  const count = pcSpec.point_count;
  const positions = new Float32Array(count * 3);
  const colors = new Float32Array(count * 3);
  const totalArea = triangles.reduce((acc, t) => acc + t.area, 0);

  if (triangles.length > 0 && totalArea > 0) {
    const cdf = new Float64Array(triangles.length);
    let running = 0;
    for (let i = 0; i < triangles.length; i++) {
      running += triangles[i].area / totalArea;
      cdf[i] = running;
    }

    for (let p = 0; p < count; p++) {
      const r = rng();
      let lo = 0;
      let hi = triangles.length - 1;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (cdf[mid] < r) lo = mid + 1;
        else hi = mid;
      }
      const tri = triangles[lo];
      let u = rng();
      let v = rng();
      if (u + v > 1) {
        u = 1 - u;
        v = 1 - v;
      }
      const w = 1 - u - v;
      const noise = pcSpec.surface_noise_m;
      const jx = (rng() - 0.5) * 2 * noise;
      const jy = (rng() - 0.5) * 2 * noise;
      const jz = (rng() - 0.5) * 2 * noise;

      positions[p * 3] = tri.a.x * w + tri.b.x * u + tri.c.x * v + jx;
      positions[p * 3 + 1] = tri.a.y * w + tri.b.y * u + tri.c.y * v + jy;
      positions[p * 3 + 2] = tri.a.z * w + tri.b.z * u + tri.c.z * v + jz;

      const shade = 0.85 + 0.15 * Math.max(0, tri.normalY) + (rng() - 0.5) * 0.08;
      colors[p * 3] = THREE.MathUtils.clamp(tri.color.r * shade, 0, 1);
      colors[p * 3 + 1] = THREE.MathUtils.clamp(tri.color.g * shade, 0, 1);
      colors[p * 3 + 2] = THREE.MathUtils.clamp(tri.color.b * shade, 0, 1);
    }
  } else {
    const { width, height, depth } = entity.bounds;
    for (let p = 0; p < count; p++) {
      positions[p * 3] = (rng() - 0.5) * width;
      positions[p * 3 + 1] = rng() * height;
      positions[p * 3 + 2] = (rng() - 0.5) * depth;
      colors[p * 3] = baseColor.r;
      colors[p * 3 + 1] = baseColor.g;
      colors[p * 3 + 2] = baseColor.b;
    }
  }

  const ptGeom = new THREE.BufferGeometry();
  ptGeom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  ptGeom.setAttribute('color', new THREE.BufferAttribute(colors, 3));

  const ptMat = new THREE.PointsMaterial({
    size: entity.category === 'ground' ? 0.075 : 0.055,
    vertexColors: true,
    sizeAttenuation: true,
  });

  const points = new THREE.Points(ptGeom, ptMat);
  points.userData.isPointCloud = true;
  group.add(points);
  return group;
}

const sharedTextureLoader = new THREE.TextureLoader();
const sharedAtlasCache = new Map<string, THREE.Texture>();

function loadCachedAtlasTexture(uri: string): THREE.Texture {
  const existing = sharedAtlasCache.get(uri);
  if (existing) return existing;
  const tex = sharedTextureLoader.load(uri);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.anisotropy = 4;
  tex.generateMipmaps = false;
  tex.userData.sharedAtlas = true;
  sharedAtlasCache.set(uri, tex);
  return tex;
}

/**
 * Builds a UV-textured or vertex-colored Three.js mesh directly from Depth Anything V2 + RGB
 * triangulated surface observations (`reconstructed_mesh`), optionally attaching
 * 13-bone LBS articulation when `ref_keypoints_3d` is available.
 */
export function buildReconstructedMeshFromData(
  entity: ReconstructedEntity,
  createSkinRig?: (
    geom: THREE.BufferGeometry,
    restPositions: Float32Array,
    refKps: NonNullable<NonNullable<ReconstructedEntity['representations']['reconstructed_mesh']>['ref_keypoints_3d']>,
  ) => import('./types').ArticulationRig,
  applyProjectiveShader?: (
    material: THREE.MeshStandardMaterial,
    mode: 'dynamic_video' | 'static_bg_plate',
  ) => unknown,
): { root: THREE.Group; rig?: import('./types').ArticulationRig } | null {
  const rm = entity.representations.reconstructed_mesh;
  if (!rm || rm.vertices.length < 3 || rm.faces.length < 1) {
    return null;
  }

  const group = new THREE.Group();
  const nVerts = rm.vertices.length;
  const positions = new Float32Array(nVerts * 3);
  for (let i = 0; i < nVerts; i++) {
    positions[i * 3] = rm.vertices[i][0];
    positions[i * 3 + 1] = rm.vertices[i][1];
    positions[i * 3 + 2] = rm.vertices[i][2];
  }
  const restPositions = positions.slice();

  const indices = new Uint32Array(rm.faces.length * 3);
  for (let f = 0; f < rm.faces.length; f++) {
    indices[f * 3] = rm.faces[f][0];
    indices[f * 3 + 1] = rm.faces[f][1];
    indices[f * 3 + 2] = rm.faces[f][2];
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geom.setIndex(new THREE.BufferAttribute(indices, 1));

  const hasUvs = Boolean(rm.uvs) && rm.uvs!.length === nVerts;
  if (hasUvs && rm.uvs) {
    const uvs = new Float32Array(nVerts * 2);
    for (let i = 0; i < nVerts; i++) {
      uvs[i * 2] = rm.uvs[i][0];
      uvs[i * 2 + 1] = rm.uvs[i][1];
    }
    geom.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  }

  const atlasTex = hasUvs && rm.texture_uri ? loadCachedAtlasTexture(rm.texture_uri) : null;

  const hasVertexColors =
    !atlasTex && Boolean(rm.vertex_colors) && rm.vertex_colors!.length === nVerts;
  if (rm.vertex_colors && rm.vertex_colors.length === nVerts) {
    const colors = new Float32Array(nVerts * 3);
    for (let i = 0; i < nVerts; i++) {
      colors[i * 3] = rm.vertex_colors[i][0];
      colors[i * 3 + 1] = rm.vertex_colors[i][1];
      colors[i * 3 + 2] = rm.vertex_colors[i][2];
    }
    geom.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  }
  geom.computeVertexNormals();

  const mat = new THREE.MeshStandardMaterial({
    color: atlasTex || hasVertexColors ? 0xffffff : new THREE.Color(entity.material.base_color),
    map: atlasTex,
    emissive: atlasTex ? new THREE.Color(0xffffff) : new THREE.Color(0x000000),
    emissiveMap: atlasTex,
    emissiveIntensity: atlasTex ? 0.30 : 0.0,
    vertexColors: hasVertexColors,
    roughness: entity.material.roughness,
    metalness: entity.material.metalness,
    side: THREE.DoubleSide,
  });
  mat.userData.baseColorHex =
    atlasTex || hasVertexColors
      ? 0xffffff
      : new THREE.Color(entity.material.base_color).getHex();
  mat.userData.hasVertexColors = hasVertexColors;
  mat.userData.baseMap = atlasTex;
  mat.userData.baseEmissiveIntensity = atlasTex ? 0.30 : 0.0;

  if (!entity.is_static) {
    applyProjectiveShader?.(mat, 'dynamic_video');
  } else if (!atlasTex) {
    applyProjectiveShader?.(mat, 'static_bg_plate');
  }

  const mesh = new THREE.Mesh(geom, mat);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  group.add(mesh);

  const rig =
    createSkinRig && rm.ref_keypoints_3d && rm.ref_keypoints_3d.length >= 17
      ? createSkinRig(geom, restPositions, rm.ref_keypoints_3d)
      : undefined;

  return { root: group, rig };
}

/**
 * Builds an L4 Hybrid Skinned & UV-Atlas / Camera-Projected Three.js mesh (`hybrid_mesh`),
 * combining watertight 360-degree silhouette-inflated Depth Anything V2 relief + 13-bone LBS
 * + full-resolution front/dorsal UV atlas + live video facial/body projection.
 */
export function buildHybridMeshFromData(
  entity: ReconstructedEntity,
  hooks: {
    createSkinRig: typeof import('./skinning').createKeypointSkinnedMeshRig;
    applyProjectiveShader: typeof import('./skinning').applyProjectiveCameraShader;
  },
): { root: THREE.Group; rig?: import('./types').ArticulationRig } | null {
  const hm = entity.representations.hybrid_mesh;
  if (!hm || hm.vertices.length < 3 || hm.faces.length < 1) {
    return null;
  }

  const group = new THREE.Group();
  const nVerts = hm.vertices.length;
  const positions = new Float32Array(nVerts * 3);
  for (let i = 0; i < nVerts; i++) {
    positions[i * 3] = hm.vertices[i][0];
    positions[i * 3 + 1] = hm.vertices[i][1];
    positions[i * 3 + 2] = hm.vertices[i][2];
  }
  const restPositions = positions.slice();

  const indices = new Uint32Array(hm.faces.length * 3);
  for (let f = 0; f < hm.faces.length; f++) {
    indices[f * 3] = hm.faces[f][0];
    indices[f * 3 + 1] = hm.faces[f][1];
    indices[f * 3 + 2] = hm.faces[f][2];
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geom.setIndex(new THREE.BufferAttribute(indices, 1));

  const hasUvs = Boolean(hm.uvs) && hm.uvs!.length === nVerts;
  if (hasUvs && hm.uvs) {
    const uvs = new Float32Array(nVerts * 2);
    for (let i = 0; i < nVerts; i++) {
      uvs[i * 2] = hm.uvs[i][0];
      uvs[i * 2 + 1] = hm.uvs[i][1];
    }
    geom.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  }

  const atlasTex = hasUvs && hm.texture_uri ? loadCachedAtlasTexture(hm.texture_uri) : null;

  const hasVertexColors =
    !atlasTex && Boolean(hm.vertex_colors) && hm.vertex_colors!.length === nVerts;
  if (hm.vertex_colors && hm.vertex_colors.length === nVerts) {
    const colors = new Float32Array(nVerts * 3);
    for (let i = 0; i < nVerts; i++) {
      colors[i * 3] = hm.vertex_colors[i][0];
      colors[i * 3 + 1] = hm.vertex_colors[i][1];
      colors[i * 3 + 2] = hm.vertex_colors[i][2];
    }
    geom.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  }
  geom.computeVertexNormals();

  const isClosedCharacter = hm.projective_tex === 'dynamic_video';
  const mat = new THREE.MeshStandardMaterial({
    color: atlasTex || hasVertexColors ? 0xffffff : new THREE.Color(entity.material.base_color),
    map: atlasTex,
    emissive: atlasTex ? new THREE.Color(0xffffff) : new THREE.Color(0x000000),
    emissiveMap: atlasTex,
    emissiveIntensity: atlasTex ? 0.30 : 0.0,
    vertexColors: hasVertexColors,
    roughness: entity.material.roughness,
    metalness: entity.material.metalness,
    side: isClosedCharacter ? THREE.FrontSide : THREE.DoubleSide,
  });
  mat.userData.baseColorHex =
    atlasTex || hasVertexColors
      ? 0xffffff
      : new THREE.Color(entity.material.base_color).getHex();
  mat.userData.hasVertexColors = hasVertexColors;
  mat.userData.baseMap = atlasTex;
  mat.userData.baseEmissiveIntensity = atlasTex ? 0.30 : 0.0;

  if (hm.projective_tex === 'dynamic_video') {
    hooks.applyProjectiveShader(mat, 'dynamic_video');
  } else if (hm.projective_tex === 'static_bg_plate' && !atlasTex) {
    hooks.applyProjectiveShader(mat, 'static_bg_plate');
  }

  const mesh = new THREE.Mesh(geom, mat);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  group.add(mesh);

  const rig =
    hm.ref_keypoints_3d && hm.ref_keypoints_3d.length >= 17
      ? hooks.createSkinRig(
          geom,
          restPositions,
          hm.ref_keypoints_3d,
          hm.skin_indices as Array<[number, number]> | undefined,
          hm.skin_weights as Array<[number, number]> | undefined,
        )
      : undefined;

  return { root: group, rig };
}

export function buildL0BoundingVolume(entity: ReconstructedEntity): THREE.Group {
  const group = new THREE.Group();
  const { width, height, depth } = entity.bounds;
  const boxGeom = new THREE.BoxGeometry(width, height, depth);
  const color = new THREE.Color(entity.material.base_color);

  const fillMat = new THREE.MeshStandardMaterial({
    color,
    roughness: 0.7,
    metalness: 0.05,
    transparent: true,
    opacity: entity.category === 'ground' || entity.category === 'terrain' ? 0.45 : 0.28,
    depthWrite: entity.category === 'ground' || entity.category === 'terrain',
  });
  fillMat.userData.baseColorHex = color.getHex();
  fillMat.userData.baseOpacity = fillMat.opacity;

  const fillMesh = new THREE.Mesh(boxGeom, fillMat);
  fillMesh.position.y = height * 0.5;
  group.add(fillMesh);

  const edgesGeom = new THREE.EdgesGeometry(boxGeom);
  const lineMat = new THREE.LineBasicMaterial({
    color: color.clone().lerp(new THREE.Color('#ffffff'), 0.28),
  });
  const wire = new THREE.LineSegments(edgesGeom, lineMat);
  wire.position.y = height * 0.5;
  group.add(wire);

  return group;
}

export function epistemicColorHex(state: EpistemicState, primaryBasis?: string): number {
  switch (state) {
    case 'observed':
      return primaryBasis === 'procedural_inferred' ? 0x6366f1 : 0x10b981;
    case 'interpolated':
      return 0x0ea5e9;
    case 'occluded_inferred':
      return 0xf59e0b;
    case 'unobserved':
      return 0xf43f5e;
  }
}

export function confidenceColor(conf: number): THREE.Color {
  const c = THREE.MathUtils.clamp(conf, 0, 1);
  const low = new THREE.Color(0xf43f5e);
  const mid = new THREE.Color(0xf59e0b);
  const high = new THREE.Color(0x10b981);
  if (c < 0.55) {
    return low.lerp(mid, c / 0.55);
  }
  return mid.lerp(high, (c - 0.55) / 0.45);
}

/** Builds a 3D 1-sigma positional uncertainty ellipsoid + equatorial ring for occluded/uncertain tracks. */
export function createUncertaintyEnvelopeMesh(): THREE.Group {
  const group = new THREE.Group();
  const sphereGeom = new THREE.SphereGeometry(1, 20, 14);
  const sphereMat = new THREE.MeshBasicMaterial({
    color: 0xf59e0b,
    transparent: true,
    opacity: 0.16,
    wireframe: false,
    depthWrite: false,
  });
  const shell = new THREE.Mesh(sphereGeom, sphereMat);
  group.add(shell);

  const wireGeom = new THREE.SphereGeometry(1.005, 12, 8);
  const wireMat = new THREE.MeshBasicMaterial({
    color: 0xfbbf24,
    transparent: true,
    opacity: 0.42,
    wireframe: true,
    depthWrite: false,
  });
  const wire = new THREE.Mesh(wireGeom, wireMat);
  group.add(wire);

  group.visible = false;
  return group;
}

export function updateUncertaintyEnvelope(
  envelope: THREE.Group,
  sigma: Vec3,
  entityHeight: number,
  epistemicState: EpistemicState,
  visible: boolean,
): void {
  const maxSigma = Math.max(sigma[0], sigma[1], sigma[2]);
  if (!visible || maxSigma < 0.11) {
    envelope.visible = false;
    return;
  }
  envelope.visible = true;
  envelope.position.set(0, entityHeight * 0.5, 0);
  envelope.scale.set(
    Math.max(0.18, sigma[0] * 2.0),
    Math.max(0.22, entityHeight * 0.55 + sigma[1] * 2.0),
    Math.max(0.18, sigma[2] * 2.0),
  );
  const hex = epistemicState === 'unobserved' ? 0xf43f5e : 0xf59e0b;
  envelope.traverse((obj) => {
    if (obj instanceof THREE.Mesh && obj.material instanceof THREE.MeshBasicMaterial) {
      obj.material.color.setHex(hex);
    }
  });
}
