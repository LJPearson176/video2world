import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFExporter } from 'three/addons/exporters/GLTFExporter.js';
import {
  confidenceColor,
  createUncertaintyEnvelopeMesh,
  epistemicColorHex,
  updateUncertaintyEnvelope,
} from '../generators/evidence';
import { buildEntityRepresentation } from '../generators/registry';
import type {
  ProjectiveShaderUniforms,
  ProjectiveTexMode,
} from '../generators/skinning';
import type {
  ArticulationRig,
  OcclusionPolicy,
  ShadingMode,
} from '../generators/types';
import type {
  LodLevel,
  ReconstructedEntity,
  SceneReconstructionManifest,
  ShotSegment,
} from '../schema/srm';
import {
  type EvaluatedCameraState,
  type EvaluatedEntityState,
  evaluateCameraAtTime,
  evaluateEntityAtTime,
} from '../timeline/evaluator';
import type { ReferenceFeed } from './ReferenceFeed';

const SAM2_INSTANCE_PALETTE = [
  0x22d3ee, // electric cyan
  0xa855f7, // violet
  0xf59e0b, // amber
  0x10b981, // emerald
  0xec4899, // rose
  0x3b82f6, // royal blue
  0xf97316, // orange
  0x84cc16, // lime
];

function hashEntityPaletteHex(id: string, category: string): number {
  if (category === 'ground' || category === 'terrain') return 0x10b981;
  let h = 0;
  for (let i = 0; i < id.length; i++) {
    h = (h * 31 + id.charCodeAt(i)) >>> 0;
  }
  return SAM2_INSTANCE_PALETTE[h % SAM2_INSTANCE_PALETTE.length];
}

interface EntityRuntime {
  entity: ReconstructedEntity;
  anchor: THREE.Group;
  visualRoot: THREE.Group;
  rig?: ArticulationRig;
  uncertaintyEnvelope: THREE.Group;
  lastKnownGhost: THREE.Mesh;
  maskMaterial: THREE.MeshBasicMaterial;
  vertexCount: number;
  triangleCount: number;
  lodOverride?: LodLevel;
}

export type CameraViewMode = 'free_orbit' | 'source_pov';

export interface StageStats {
  totalVertices: number;
  totalTriangles: number;
  entityCount: number;
  activeCameraState: EvaluatedCameraState | null;
}

export class WorldStage {
  public readonly scene: THREE.Scene;
  public readonly renderer: THREE.WebGLRenderer;
  public readonly orbitCamera: THREE.PerspectiveCamera;
  public readonly sourceCamera: THREE.PerspectiveCamera;
  public readonly controls: OrbitControls;

  private readonly container: HTMLElement;
  private readonly worldExportGroup = new THREE.Group();
  private readonly environmentGroup = new THREE.Group();
  private readonly objectsGroup = new THREE.Group();
  private readonly gizmoGroup = new THREE.Group();
  private readonly trajectoriesGroup = new THREE.Group();
  private readonly cameraRigGizmo = new THREE.Group();
  private gridHelper: THREE.GridHelper;
  private selectionBox: THREE.Box3Helper;
  private selectionBounds = new THREE.Box3();

  private manifest: SceneReconstructionManifest | null = null;
  private runtimes = new Map<string, EntityRuntime>();
  private evaluatedStates = new Map<string, EvaluatedEntityState>();
  private currentCameraState: EvaluatedCameraState | null = null;

  private readonly textureLoader = new THREE.TextureLoader();
  private readonly sceneBackdrop = new THREE.Color(0x0b101b);
  private liveVideoTexture: THREE.VideoTexture | null = null;
  private bgPlateTexture: THREE.Texture | null = null;
  private bgPlateLoaded = false;
  private readonly refCamera = new THREE.PerspectiveCamera(50, 16 / 9, 0.15, 75);
  private readonly refViewProj = new THREE.Matrix4();
  private readonly liveViewProj = new THREE.Matrix4();

  private activeShot: ShotSegment | null = null;

  private globalLod: LodLevel = 'L2';
  private shadingMode: ShadingMode = 'material';
  private occlusionPolicy: OcclusionPolicy = 'hypothesis_with_uncertainty';
  private cameraViewMode: CameraViewMode = 'free_orbit';
  private showTrajectories = true;
  private showUncertainty = true;
  private showCameraFrustum = true;

  private selectedEntityId: string | null = null;
  private currentTime = 0;
  private isPlaying = true;
  private playbackSpeed = 1.0;
  private lastFrameClock = performance.now();

  private readonly raycaster = new THREE.Raycaster();
  private readonly pointerNdc = new THREE.Vector2();
  private pointerDownPos = { x: 0, y: 0 };

  private referenceFeed: ReferenceFeed | null = null;
  private onSelectEntity?: (entityId: string | null) => void;
  private onTimeTick?: (
    time: number,
    states: Map<string, EvaluatedEntityState>,
    stats: StageStats,
  ) => void;
  private colorSchemeMql: MediaQueryList;

  constructor(
    container: HTMLElement,
    callbacks: {
      onSelectEntity?: (entityId: string | null) => void;
      onTimeTick?: (
        time: number,
        states: Map<string, EvaluatedEntityState>,
        stats: StageStats,
      ) => void;
    } = {},
  ) {
    this.container = container;
    this.onSelectEntity = callbacks.onSelectEntity;
    this.onTimeTick = callbacks.onTimeTick;

    this.scene = new THREE.Scene();
    this.worldExportGroup.name = 'WORLD';
    this.environmentGroup.name = 'ENVIRONMENT';
    this.objectsGroup.name = 'OBJECTS';
    this.worldExportGroup.add(this.environmentGroup, this.objectsGroup);
    this.scene.add(this.worldExportGroup, this.gizmoGroup);

    this.gizmoGroup.add(this.trajectoriesGroup, this.cameraRigGizmo);

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.06;
    this.container.appendChild(this.renderer.domElement);

    this.orbitCamera = new THREE.PerspectiveCamera(48, 16 / 9, 0.1, 180);
    this.orbitCamera.position.set(-7.6, 7.2, 11.4);

    this.sourceCamera = new THREE.PerspectiveCamera(50, 16 / 9, 0.15, 75);

    this.controls = new OrbitControls(this.orbitCamera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.065;
    this.controls.target.set(0, 1.1, 0.2);
    this.controls.maxPolarAngle = Math.PI * 0.495;
    this.controls.minDistance = 2.0;
    this.controls.maxDistance = 42.0;

    // Lighting rig
    const hemi = new THREE.HemisphereLight(0xdbeafe, 0x334155, 0.88);
    this.scene.add(hemi);

    const sun = new THREE.DirectionalLight(0xfff7ed, 1.85);
    sun.position.set(8.5, 14.5, 9.5);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    sun.shadow.camera.near = 1;
    sun.shadow.camera.far = 42;
    sun.shadow.camera.left = -12;
    sun.shadow.camera.right = 12;
    sun.shadow.camera.top = 12;
    sun.shadow.camera.bottom = -12;
    sun.shadow.bias = -0.0005;
    this.scene.add(sun);

    const fill = new THREE.DirectionalLight(0x93c5fd, 0.45);
    fill.position.set(-9, 6, -7);
    this.scene.add(fill);

    this.gridHelper = new THREE.GridHelper(22, 22, 0x475569, 0x1e293b);
    this.gridHelper.position.y = 0.004;
    this.gizmoGroup.add(this.gridHelper);

    this.selectionBox = new THREE.Box3Helper(this.selectionBounds, new THREE.Color(0x38bdf8));
    this.selectionBox.visible = false;
    this.gizmoGroup.add(this.selectionBox);

    this.buildCameraFrustumGizmo();

    // Adapt 3D canvas backdrop to OS color scheme & live runtime changes
    this.colorSchemeMql = window.matchMedia('(prefers-color-scheme: dark)');
    this.applyThemeBackdrop(this.colorSchemeMql.matches);
    this.colorSchemeMql.addEventListener('change', (e) => {
      this.applyThemeBackdrop(e.matches);
    });

    this.bindInteractionEvents();
    this.handleResize();

    const resizeObserver = new ResizeObserver(() => this.handleResize());
    resizeObserver.observe(this.container);

    this.renderer.setAnimationLoop(() => this.frameLoop());
  }

  public attachReferenceFeed(feed: ReferenceFeed): void {
    this.referenceFeed = feed;
    if (this.liveVideoTexture) {
      this.liveVideoTexture.dispose();
    }
    const vidEl = feed.getRgbVideoElement();
    const vTex = new THREE.VideoTexture(vidEl);
    vTex.colorSpace = THREE.SRGBColorSpace;
    vTex.minFilter = THREE.LinearFilter;
    vTex.magFilter = THREE.LinearFilter;
    vTex.generateMipmaps = false;
    this.liveVideoTexture = vTex;
    if (this.cameraViewMode === 'source_pov') {
      this.scene.background = vTex;
    }
  }

  private applyThemeBackdrop(isDark: boolean): void {
    const bgHex = isDark ? 0x0b101b : 0xeaf0f7;
    this.sceneBackdrop.setHex(bgHex);
    this.scene.background = this.sceneBackdrop;
    this.scene.fog = new THREE.FogExp2(bgHex, 0.016);

    this.gizmoGroup.remove(this.gridHelper);
    this.gridHelper.dispose();
    this.gridHelper = new THREE.GridHelper(
      22,
      22,
      isDark ? 0x475569 : 0x94a3b8,
      isDark ? 0x1e293b : 0xcbd5e1,
    );
    this.gridHelper.position.y = 0.004;
    this.gizmoGroup.add(this.gridHelper);
  }

  private buildCameraFrustumGizmo(): void {
    this.cameraRigGizmo.clear();
    const body = new THREE.Mesh(
      new THREE.BoxGeometry(0.28, 0.18, 0.22),
      new THREE.MeshBasicMaterial({ color: 0x38bdf8 }),
    );
    this.cameraRigGizmo.add(body);

    // Frustum pyramid pointing down -Z
    const conePts = [
      new THREE.Vector3(0, 0, 0),
      new THREE.Vector3(-0.95, 0.54, -1.6),
      new THREE.Vector3(0, 0, 0),
      new THREE.Vector3(0.95, 0.54, -1.6),
      new THREE.Vector3(0, 0, 0),
      new THREE.Vector3(0.95, -0.54, -1.6),
      new THREE.Vector3(0, 0, 0),
      new THREE.Vector3(-0.95, -0.54, -1.6),
      new THREE.Vector3(-0.95, 0.54, -1.6),
      new THREE.Vector3(0.95, 0.54, -1.6),
      new THREE.Vector3(0.95, 0.54, -1.6),
      new THREE.Vector3(0.95, -0.54, -1.6),
      new THREE.Vector3(0.95, -0.54, -1.6),
      new THREE.Vector3(-0.95, -0.54, -1.6),
      new THREE.Vector3(-0.95, -0.54, -1.6),
      new THREE.Vector3(-0.95, 0.54, -1.6),
    ];
    const frustumGeom = new THREE.BufferGeometry().setFromPoints(conePts);
    const frustumLines = new THREE.LineSegments(
      frustumGeom,
      new THREE.LineBasicMaterial({
        color: 0x38bdf8,
        transparent: true,
        opacity: 0.78,
      }),
    );
    this.cameraRigGizmo.add(frustumLines);
  }

  public loadManifest(manifest: SceneReconstructionManifest): void {
    this.clearSceneEntities();
    this.manifest = manifest;

    const intr = manifest.camera.intrinsics;
    this.sourceCamera.fov = intr.fov_y_deg;
    this.sourceCamera.aspect = intr.aspect;
    this.sourceCamera.near = intr.near;
    this.sourceCamera.far = intr.far;
    this.sourceCamera.updateProjectionMatrix();

    // Configure static background-plate reference camera at ref_time
    this.refCamera.fov = intr.fov_y_deg;
    this.refCamera.aspect = intr.aspect;
    this.refCamera.near = intr.near;
    this.refCamera.far = intr.far;
    this.refCamera.updateProjectionMatrix();
    const refCamState = evaluateCameraAtTime(
      manifest.camera.trajectory,
      manifest.source_media.ref_time ?? 0,
    );
    this.refCamera.position.copy(refCamState.position);
    this.refCamera.quaternion.copy(refCamState.quaternion);
    this.refCamera.updateMatrixWorld(true);
    this.refViewProj.multiplyMatrices(
      this.refCamera.projectionMatrix,
      this.refCamera.matrixWorldInverse,
    );

    // Load foreground-free inpainted background plate for static L4 projection
    if (this.bgPlateTexture) {
      this.bgPlateTexture.dispose();
      this.bgPlateTexture = null;
    }
    this.bgPlateLoaded = false;
    const bgPlateUri = manifest.source_media.bg_plate_uri;
    if (bgPlateUri) {
      this.bgPlateTexture = this.textureLoader.load(bgPlateUri, (tex) => {
        tex.colorSpace = THREE.SRGBColorSpace;
        tex.minFilter = THREE.LinearFilter;
        tex.magFilter = THREE.LinearFilter;
        tex.generateMipmaps = false;
        this.bgPlateLoaded = true;
      });
    }

    for (const entity of manifest.entities) {
      this.createEntityRuntime(entity);
    }

    this.rebuildTrajectoryLines();
    this.referenceFeed?.applyAspect(intr.aspect);
    this.referenceFeed?.attachMediaBundle({
      rgbUri: manifest.source_media.uri ?? null,
      depthUri: manifest.source_media.depth_uri ?? null,
      masksUri: manifest.source_media.masks_uri ?? null,
    });
    this.referenceFeed?.resetTrails();
    this.currentTime = 0;

    // Default select primary dynamic subject if present
    const defaultTarget =
      manifest.entities.find((e) => !e.is_static) ??
      manifest.entities[0] ??
      null;
    this.setSelectedEntity(defaultTarget ? defaultTarget.id : null);
    this.evaluateAtCurrentTime();

    // Frame OrbitCamera around primary subject / scene center automatically
    if (defaultTarget) {
      const st = this.evaluatedStates.get(defaultTarget.id);
      const cam0 = this.currentCameraState;
      if (st && cam0) {
        const lookAt = st.position
          .clone()
          .add(new THREE.Vector3(0, defaultTarget.bounds.height * 0.55, -0.4));
        this.controls.target.copy(lookAt);
        // Offset orbit camera to an informative 3/4 elevated vantage relative to source camera
        const offset = cam0.position
          .clone()
          .sub(lookAt)
          .multiplyScalar(1.25)
          .add(new THREE.Vector3(-2.6, 1.9, 1.1));
        this.orbitCamera.position.copy(lookAt).add(offset);
        this.controls.update();
      }
    }
  }

  public getManifest(): SceneReconstructionManifest | null {
    return this.manifest;
  }

  private clearSceneEntities(): void {
    for (const rt of this.runtimes.values()) {
      this.disposeObject3D(rt.anchor);
      this.disposeObject3D(rt.lastKnownGhost);
      rt.maskMaterial.dispose();
    }
    this.runtimes.clear();
    this.environmentGroup.clear();
    this.objectsGroup.clear();
    this.disposeObject3D(this.trajectoriesGroup);
    this.trajectoriesGroup.clear();
  }

  private disposeObject3D(root: THREE.Object3D): void {
    root.traverse((obj) => {
      if (obj instanceof THREE.Mesh || obj instanceof THREE.Points || obj instanceof THREE.Line) {
        obj.geometry?.dispose();
        if (Array.isArray(obj.material)) {
          for (const m of obj.material) m.dispose();
        } else if (obj.material) {
          obj.material.dispose();
        }
      }
    });
  }

  private createEntityRuntime(entity: ReconstructedEntity, lodOverride?: LodLevel): void {
    const effectiveLod = lodOverride ?? this.globalLod;
    const built = buildEntityRepresentation(entity, effectiveLod);

    const anchor = new THREE.Group();
    anchor.name = entity.id;
    anchor.userData.entityId = entity.id;
    built.root.userData.entityId = entity.id;

    const uncertaintyEnvelope = createUncertaintyEnvelopeMesh();
    anchor.add(built.root, uncertaintyEnvelope);

    if (entity.layer === 'environment') {
      this.environmentGroup.add(anchor);
    } else {
      this.objectsGroup.add(anchor);
    }

    const ghostGeom = new THREE.BoxGeometry(
      entity.bounds.width * 0.85,
      entity.bounds.height * 0.92,
      entity.bounds.depth * 0.85,
    );
    const ghostMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      wireframe: true,
      transparent: true,
      opacity: 0.45,
    });
    const lastKnownGhost = new THREE.Mesh(ghostGeom, ghostMat);
    lastKnownGhost.visible = false;
    this.gizmoGroup.add(lastKnownGhost);

    const maskMaterial = new THREE.MeshBasicMaterial({
      color: hashEntityPaletteHex(entity.id, entity.category),
      side: THREE.DoubleSide,
    });

    this.runtimes.set(entity.id, {
      entity,
      anchor,
      visualRoot: built.root,
      rig: built.rig,
      uncertaintyEnvelope,
      lastKnownGhost,
      maskMaterial,
      vertexCount: built.vertexCount,
      triangleCount: built.triangleCount,
      lodOverride,
    });
  }

  public rebuildEntity(entityId: string): void {
    const existing = this.runtimes.get(entityId);
    if (!existing) return;
    const { entity, lodOverride } = existing;

    existing.anchor.parent?.remove(existing.anchor);
    existing.lastKnownGhost.parent?.remove(existing.lastKnownGhost);
    this.disposeObject3D(existing.anchor);
    this.disposeObject3D(existing.lastKnownGhost);
    existing.maskMaterial.dispose();
    this.runtimes.delete(entityId);

    this.createEntityRuntime(entity, lodOverride);
    this.evaluateAtCurrentTime();
  }

  public rebuildAllEntities(): void {
    if (!this.manifest) return;
    const overrides = new Map<string, LodLevel | undefined>();
    for (const [id, rt] of this.runtimes.entries()) {
      overrides.set(id, rt.lodOverride);
    }

    for (const rt of this.runtimes.values()) {
      rt.anchor.parent?.remove(rt.anchor);
      rt.lastKnownGhost.parent?.remove(rt.lastKnownGhost);
      this.disposeObject3D(rt.anchor);
      this.disposeObject3D(rt.lastKnownGhost);
      rt.maskMaterial.dispose();
    }
    this.runtimes.clear();

    for (const entity of this.manifest.entities) {
      this.createEntityRuntime(entity, overrides.get(entity.id));
    }
    this.evaluateAtCurrentTime();
  }

  private rebuildTrajectoryLines(): void {
    this.disposeObject3D(this.trajectoriesGroup);
    this.trajectoriesGroup.clear();
    if (!this.manifest) return;

    // 1. Source Camera path
    const camPts = this.manifest.camera.trajectory.map(
      (c) => new THREE.Vector3(...c.position),
    );
    if (camPts.length > 1) {
      const camGeom = new THREE.BufferGeometry().setFromPoints(camPts);
      const camLine = new THREE.Line(
        camGeom,
        new THREE.LineBasicMaterial({
          color: 0x38bdf8,
          transparent: true,
          opacity: 0.65,
        }),
      );
      this.trajectoriesGroup.add(camLine);
    }

    // 2. Dynamic object trajectories segmented by epistemic state
    for (const entity of this.manifest.entities) {
      if (entity.is_static || entity.transform_track.length < 2) continue;

      const track = entity.transform_track;
      let segStart = 0;
      while (segStart < track.length - 1) {
        const stateType = track[segStart + 1].epistemic_state;
        let segEnd = segStart + 1;
        while (
          segEnd + 1 < track.length &&
          track[segEnd + 1].epistemic_state === stateType
        ) {
          segEnd++;
        }

        const pts: THREE.Vector3[] = [];
        for (let k = segStart; k <= segEnd; k++) {
          pts.push(
            new THREE.Vector3(
              track[k].position[0],
              track[k].position[1] + 0.06,
              track[k].position[2],
            ),
          );
        }

        const geom = new THREE.BufferGeometry().setFromPoints(pts);
        if (stateType === 'occluded_inferred' || stateType === 'unobserved') {
          const mat = new THREE.LineDashedMaterial({
            color: stateType === 'unobserved' ? 0xf43f5e : 0xf59e0b,
            dashSize: 0.22,
            gapSize: 0.14,
            transparent: true,
            opacity: 0.9,
          });
          const line = new THREE.Line(geom, mat);
          line.computeLineDistances();
          this.trajectoriesGroup.add(line);
        } else {
          const mat = new THREE.LineBasicMaterial({
            color: 0x10b981,
            transparent: true,
            opacity: 0.85,
          });
          const line = new THREE.Line(geom, mat);
          this.trajectoriesGroup.add(line);
        }

        segStart = segEnd;
      }
    }

    this.trajectoriesGroup.visible = this.showTrajectories;
  }

  public setGlobalLod(lod: LodLevel): void {
    this.globalLod = lod;
    for (const rt of this.runtimes.values()) {
      rt.lodOverride = undefined;
    }
    this.rebuildAllEntities();
  }

  public setGlobalLodQuiet(lod: LodLevel): void {
    this.globalLod = lod;
  }

  public getGlobalLod(): LodLevel {
    return this.globalLod;
  }

  public setEntityLodOverride(entityId: string, lod: LodLevel | undefined): void {
    const rt = this.runtimes.get(entityId);
    if (!rt) return;
    rt.lodOverride = lod;
    this.rebuildEntity(entityId);
  }

  public getEntityLodOverride(entityId: string): LodLevel | undefined {
    return this.runtimes.get(entityId)?.lodOverride;
  }

  public setShadingMode(mode: ShadingMode): void {
    this.shadingMode = mode;
    this.evaluateAtCurrentTime();
  }

  public setOcclusionPolicy(policy: OcclusionPolicy): void {
    this.occlusionPolicy = policy;
    this.evaluateAtCurrentTime();
  }

  public setCameraViewMode(mode: CameraViewMode): void {
    this.cameraViewMode = mode;
    this.controls.enabled = mode === 'free_orbit';
    this.cameraRigGizmo.visible = this.showCameraFrustum && mode === 'free_orbit';
    this.environmentGroup.visible = mode === 'free_orbit';
    this.scene.background =
      mode === 'source_pov' && this.liveVideoTexture
        ? this.liveVideoTexture
        : this.sceneBackdrop;
  }

  public setShowTrajectories(show: boolean): void {
    this.showTrajectories = show;
    this.trajectoriesGroup.visible = show;
  }

  public setShowUncertainty(show: boolean): void {
    this.showUncertainty = show;
    this.evaluateAtCurrentTime();
  }

  public setShowCameraFrustum(show: boolean): void {
    this.showCameraFrustum = show;
    this.cameraRigGizmo.visible = show && this.cameraViewMode === 'free_orbit';
  }

  public setPlaying(playing: boolean): void {
    this.isPlaying = playing;
    this.referenceFeed?.syncVideoTime(this.currentTime, playing);
  }

  public getPlaying(): boolean {
    return this.isPlaying;
  }

  public setPlaybackSpeed(speed: number): void {
    this.playbackSpeed = speed;
  }

  public setTime(time: number): void {
    const dur = this.manifest?.source_media.duration ?? 16;
    this.currentTime = THREE.MathUtils.clamp(time, 0, dur);
    this.referenceFeed?.syncVideoTime(this.currentTime, this.isPlaying);
    if (this.liveVideoTexture) {
      this.liveVideoTexture.needsUpdate = true;
    }
    this.evaluateAtCurrentTime();
  }

  public getTime(): number {
    return this.currentTime;
  }

  public setSelectedEntity(entityId: string | null): void {
    this.selectedEntityId = entityId;
    this.updateSelectionHighlight();
    this.onSelectEntity?.(entityId);
  }

  public getSelectedEntityId(): string | null {
    return this.selectedEntityId;
  }

  public focusEntity(entityId: string): void {
    const state = this.evaluatedStates.get(entityId);
    const rt = this.runtimes.get(entityId);
    if (!state || !rt) return;
    this.setCameraViewMode('free_orbit');
    this.controls.target.copy(state.position).add(new THREE.Vector3(0, rt.entity.bounds.height * 0.5, 0));
    this.controls.update();
  }

  public getStageStats(): StageStats {
    let totalVertices = 0;
    let totalTriangles = 0;
    for (const rt of this.runtimes.values()) {
      if (!rt.anchor.visible) continue;
      totalVertices += rt.vertexCount;
      totalTriangles += rt.triangleCount;
    }
    return {
      totalVertices,
      totalTriangles,
      entityCount: this.runtimes.size,
      activeCameraState: this.currentCameraState,
    };
  }

  public evaluateAtCurrentTime(): void {
    if (!this.manifest) return;

    // Each cut is reconstructed in its own camera-relative coordinate frame. Only
    // show entities belonging to the shot active at this timestamp.
    const shots = this.manifest.shots ?? [];
    const nextShot =
      shots.find(
        (shot) =>
          this.currentTime >= shot.start_time && this.currentTime <= shot.end_time,
      ) ??
      (shots.length
        ? shots.reduce((nearest, shot) => {
            const distance = Math.min(
              Math.abs(this.currentTime - shot.start_time),
              Math.abs(this.currentTime - shot.end_time),
            );
            const nearestDistance = Math.min(
              Math.abs(this.currentTime - nearest.start_time),
              Math.abs(this.currentTime - nearest.end_time),
            );
            return distance < nearestDistance ? shot : nearest;
          })
        : null);
    const shotChanged = nextShot?.id !== this.activeShot?.id;
    this.activeShot = nextShot;
    const shotEntityIds = nextShot ? new Set(nextShot.entity_ids) : null;
    if (shotChanged && shotEntityIds && this.selectedEntityId && !shotEntityIds.has(this.selectedEntityId)) {
      const target =
        nextShot?.entity_ids.find((id) => id.includes('subject')) ??
        nextShot?.entity_ids[0] ??
        null;
      this.selectedEntityId = target;
      this.onSelectEntity?.(target);
    }

    // 1. Evaluate source camera pose & live projective ViewProj matrix
    const camState = evaluateCameraAtTime(
      this.manifest.camera.trajectory,
      this.currentTime,
    );
    this.currentCameraState = camState;
    this.sourceCamera.position.copy(camState.position);
    this.sourceCamera.quaternion.copy(camState.quaternion);
    this.sourceCamera.updateMatrixWorld(true);
    this.liveViewProj.multiplyMatrices(
      this.sourceCamera.projectionMatrix,
      this.sourceCamera.matrixWorldInverse,
    );

    this.cameraRigGizmo.position.copy(camState.position);
    this.cameraRigGizmo.quaternion.copy(camState.quaternion);
    this.cameraRigGizmo.visible =
      this.showCameraFrustum && this.cameraViewMode === 'free_orbit';

    // 2. Evaluate all reconstructed entities
    this.evaluatedStates.clear();
    for (const [id, rt] of this.runtimes.entries()) {
      const inActiveShot = !shotEntityIds || shotEntityIds.has(id);
      rt.anchor.visible = inActiveShot;
      rt.uncertaintyEnvelope.visible = inActiveShot && this.showUncertainty && !rt.entity.is_static;
      rt.lastKnownGhost.visible = false;
      const state = evaluateEntityAtTime(rt.entity, this.currentTime);
      this.evaluatedStates.set(id, state);

      rt.anchor.position.copy(state.position);
      rt.anchor.quaternion.copy(state.quaternion);
      rt.anchor.scale.copy(state.scale);

      rt.rig?.update(state.articulation, state.keypoints3d);

      const isSpeculative =
        state.epistemicState === 'occluded_inferred' ||
        state.epistemicState === 'unobserved';

      if (!inActiveShot) {
        rt.visualRoot.visible = false;
      } else if (isSpeculative && this.occlusionPolicy === 'strict_observed_only') {
        rt.visualRoot.visible = false;
        if (state.lastObservedPosition) {
          rt.lastKnownGhost.visible = true;
          rt.lastKnownGhost.position
            .copy(state.lastObservedPosition)
            .add(new THREE.Vector3(0, rt.entity.bounds.height * 0.46, 0));
        } else {
          rt.lastKnownGhost.visible = false;
        }
      } else {
        rt.visualRoot.visible = true;
        rt.lastKnownGhost.visible = false;
      }

      this.applyEntityShading(rt, state, isSpeculative);

      updateUncertaintyEnvelope(
        rt.uncertaintyEnvelope,
        state.positionSigma,
        rt.entity.bounds.height,
        state.epistemicState,
        inActiveShot && this.showUncertainty && !rt.entity.is_static,
      );
    }

    // Each shot is reconstructed in a fresh world frame. Carrying the orbit
    // target from the previous shot leaves the new characters off-screen.
    if (shotChanged && nextShot) {
      const shotSubjects = nextShot.entity_ids
        .map((id) => this.runtimes.get(id))
        .filter((rt): rt is EntityRuntime => Boolean(rt && !rt.entity.is_static));
      if (shotSubjects.length > 0) {
        const center = new THREE.Vector3();
        let avgHeight = 0;
        for (const rt of shotSubjects) {
          const state = this.evaluatedStates.get(rt.entity.id);
          if (!state) continue;
          center.add(state.position);
          avgHeight += rt.entity.bounds.height;
        }
        center.divideScalar(shotSubjects.length);
        avgHeight /= shotSubjects.length;
        center.y += avgHeight * 0.48;

        const orbitOffset = this.orbitCamera.position.clone().sub(this.controls.target);
        const distance = Math.max(2.8, avgHeight * 2.1);
        if (orbitOffset.length() > 1e-3) orbitOffset.setLength(distance);
        else orbitOffset.set(-2.6, 1.9, 1.1).setLength(distance);
        this.controls.target.copy(center);
        this.orbitCamera.position.copy(center).add(orbitOffset);
        this.orbitCamera.lookAt(center);
        this.controls.update();
      }
    }

    this.updateSelectionHighlight();
    this.syncProjectiveUniforms();
    this.onTimeTick?.(this.currentTime, this.evaluatedStates, this.getStageStats());
  }

  private syncProjectiveUniforms(): void {
    const allowProj = this.shadingMode === 'material';
    const rgbEl = this.referenceFeed?.getRgbVideoElement();
    const videoReady = Boolean(
      allowProj &&
        this.referenceFeed?.hasVideo() &&
        rgbEl &&
        rgbEl.readyState >= 2 &&
        this.liveVideoTexture,
    );
    if (videoReady && this.liveVideoTexture) {
      this.liveVideoTexture.needsUpdate = true;
    }

    const plateReady = Boolean(allowProj && this.bgPlateLoaded && this.bgPlateTexture);

    for (const [id, rt] of this.runtimes.entries()) {
      const st = this.evaluatedStates.get(id);
      const isSpec =
        st?.epistemicState === 'occluded_inferred' ||
        st?.epistemicState === 'unobserved';

      rt.visualRoot.traverse((obj) => {
        if (!(obj instanceof THREE.Mesh) || !(obj.material instanceof THREE.MeshStandardMaterial)) {
          return;
        }
        const mat = obj.material;
        const projMode = mat.userData.projectiveMode as ProjectiveTexMode | undefined;
        const uniforms = mat.userData.projectiveUniforms as ProjectiveShaderUniforms | undefined;
        if (!projMode || projMode === 'none' || !uniforms) return;

        if (!allowProj || isSpec) {
          uniforms.uProjStrength.value = 0.0;
          return;
        }

        if (projMode === 'dynamic_video') {
          if (videoReady && this.liveVideoTexture) {
            uniforms.uProjTex.value = this.liveVideoTexture;
            uniforms.uProjViewProj.value.copy(this.liveViewProj);
            uniforms.uProjCamPos.value.copy(this.sourceCamera.position);
            uniforms.uProjStrength.value = mat.userData.baseMap ? 0.0 : 0.92;
          } else {
            uniforms.uProjStrength.value = 0.0;
          }
        } else if (projMode === 'static_bg_plate') {
          if (plateReady && this.bgPlateTexture) {
            uniforms.uProjTex.value = this.bgPlateTexture;
            uniforms.uProjViewProj.value.copy(this.refViewProj);
            uniforms.uProjCamPos.value.copy(this.refCamera.position);
            uniforms.uProjStrength.value = mat.userData.baseMap ? 0.35 : 0.88;
          } else {
            uniforms.uProjStrength.value = 0.0;
          }
        }
      });
    }
  }

  private applyEntityShading(
    rt: EntityRuntime,
    state: EvaluatedEntityState,
    isSpeculative: boolean,
  ): void {
    const mode = this.shadingMode;
    const epHex = epistemicColorHex(state.epistemicState, rt.entity.evidence.primary_basis);
    const confCol = confidenceColor(state.confidence);

    rt.visualRoot.traverse((obj) => {
      if (obj instanceof THREE.Mesh && obj.material instanceof THREE.MeshStandardMaterial) {
        const mat = obj.material;
        const baseHex = (mat.userData.baseColorHex as number | undefined) ?? 0x94a3b8;
        const baseOpacity = (mat.userData.baseOpacity as number | undefined) ?? 1.0;
        const baseMap = (mat.userData.baseMap as THREE.Texture | null | undefined) ?? null;
        const baseEmissive = (mat.userData.baseEmissiveIntensity as number | undefined) ?? 0;

        const wantMap = Boolean(baseMap) && mode === 'material' && !isSpeculative;
        const nextMap = wantMap ? baseMap : null;
        if (mat.map !== nextMap || mat.emissiveMap !== nextMap) {
          mat.map = nextMap;
          mat.emissiveMap = nextMap;
          mat.needsUpdate = true;
        }
        mat.emissive.setHex(wantMap ? 0xffffff : 0x000000);
        mat.emissiveIntensity = wantMap ? baseEmissive : 0;

        const hasVC = Boolean(mat.userData.hasVertexColors);
        const wantVC = hasVC && !wantMap && (mode === 'material' || mode === 'wireframe');
        if (mat.vertexColors !== wantVC) {
          mat.vertexColors = wantVC;
          mat.needsUpdate = true;
        }

        if (mode === 'wireframe') {
          mat.color.setHex(baseHex);
          mat.wireframe = true;
          mat.transparent = baseOpacity < 1;
          mat.opacity = baseOpacity;
        } else if (mode === 'epistemic') {
          mat.color.setHex(epHex);
          mat.wireframe = isSpeculative;
          mat.transparent = isSpeculative || baseOpacity < 1;
          mat.opacity = isSpeculative ? 0.55 : baseOpacity;
        } else if (mode === 'confidence') {
          mat.color.copy(confCol);
          mat.wireframe = isSpeculative;
          mat.transparent = isSpeculative || baseOpacity < 1;
          mat.opacity = isSpeculative ? 0.55 : baseOpacity;
        } else {
          mat.color.setHex(wantMap ? 0xffffff : baseHex);
          mat.wireframe = isSpeculative;
          mat.transparent = isSpeculative || baseOpacity < 1;
          mat.opacity = isSpeculative ? 0.48 : baseOpacity;
        }
      }
    });
  }

  private updateSelectionHighlight(): void {
    if (!this.selectedEntityId) {
      this.selectionBox.visible = false;
      return;
    }
    const rt = this.runtimes.get(this.selectedEntityId);
    if (!rt) {
      this.selectionBox.visible = false;
      return;
    }
    rt.anchor.updateMatrixWorld(true);
    this.selectionBounds.setFromObject(rt.visualRoot);
    if (this.selectionBounds.isEmpty()) {
      this.selectionBox.visible = false;
    } else {
      this.selectionBounds.expandByScalar(0.05);
      this.selectionBox.visible = true;
    }
  }

  private frameLoop(): void {
    const now = performance.now();
    const dt = Math.min(0.1, (now - this.lastFrameClock) / 1000);
    this.lastFrameClock = now;

    if (this.manifest && this.isPlaying) {
      const dur = this.manifest.source_media.duration;
      this.currentTime = (this.currentTime + dt * this.playbackSpeed) % dur;
      this.evaluateAtCurrentTime();
    } else if (this.manifest) {
      this.syncProjectiveUniforms();
    }

    if (this.cameraViewMode === 'free_orbit') {
      this.controls.update();
    }

    // 1. Render synchronized 3-window Layer B Perception Stack
    if (this.manifest && this.referenceFeed) {
      const hiddenObjs: Array<{ obj: THREE.Object3D; prev: boolean }> = [];
      const savedMaterials: Array<{
        mesh: THREE.Mesh;
        prevMat: THREE.Material | THREE.Material[];
      }> = [];

      this.referenceFeed.render(
        this.renderer,
        this.scene,
        this.sourceCamera,
        this.manifest,
        this.evaluatedStates,
        this.selectedEntityId,
        this.currentTime,
        this.isPlaying,
        {
          beforeSensorPass: () => {
            this.gizmoGroup.visible = false;
            for (const [id, rt] of this.runtimes.entries()) {
              hiddenObjs.push({
                obj: rt.uncertaintyEnvelope,
                prev: rt.uncertaintyEnvelope.visible,
              });
              rt.uncertaintyEnvelope.visible = false;

              // Hide speculative unobserved/occluded hypotheses in raw camera sensor passes
              const st = this.evaluatedStates.get(id);
              if (
                st &&
                (st.epistemicState === 'occluded_inferred' ||
                  st.epistemicState === 'unobserved')
              ) {
                hiddenObjs.push({
                  obj: rt.visualRoot,
                  prev: rt.visualRoot.visible,
                });
                rt.visualRoot.visible = false;
              }
            }
          },
          afterSensorPass: () => {
            this.gizmoGroup.visible = true;
            for (let i = hiddenObjs.length - 1; i >= 0; i--) {
              hiddenObjs[i].obj.visible = hiddenObjs[i].prev;
            }
          },
          enterInstanceMaskMaterials: () => {
            for (const [, rt] of this.runtimes.entries()) {
              rt.visualRoot.traverse((obj) => {
                if (obj instanceof THREE.Mesh) {
                  savedMaterials.push({ mesh: obj, prevMat: obj.material });
                  obj.material = rt.maskMaterial;
                }
              });
            }
          },
          exitInstanceMaskMaterials: () => {
            for (const item of savedMaterials) {
              item.mesh.material = item.prevMat;
            }
            savedMaterials.length = 0;
          },
        },
      );
    }

    // 2. Render primary 3D viewport
    const activeCam =
      this.cameraViewMode === 'source_pov' ? this.sourceCamera : this.orbitCamera;
    if (this.cameraViewMode === 'source_pov') {
      const size = this.renderer.getSize(new THREE.Vector2());
      const targetAspect = this.sourceCamera.aspect;
      let x = 0;
      let y = 0;
      let width = size.x;
      let height = size.y;
      if (size.x / size.y > targetAspect) {
        width = size.y * targetAspect;
        x = (size.x - width) * 0.5;
      } else {
        height = size.x / targetAspect;
        y = (size.y - height) * 0.5;
      }

      // Keep the calibrated camera image undistorted when the 3D viewport has
      // a different shape from the source video; leave letterbox bars around it.
      this.renderer.setScissorTest(false);
      this.renderer.setViewport(0, 0, size.x, size.y);
      this.renderer.clear(true, true, true);
      this.renderer.setScissor(x, y, width, height);
      this.renderer.setViewport(x, y, width, height);
      this.renderer.setScissorTest(true);
      this.renderer.render(this.scene, activeCam);
      this.renderer.setScissorTest(false);
      this.renderer.setViewport(0, 0, size.x, size.y);
    } else {
      const size = this.renderer.getSize(new THREE.Vector2());
      this.renderer.setScissorTest(false);
      this.renderer.setViewport(0, 0, size.x, size.y);
      this.renderer.render(this.scene, activeCam);
    }
  }

  private bindInteractionEvents(): void {
    const dom = this.renderer.domElement;

    dom.addEventListener('pointerdown', (ev) => {
      this.pointerDownPos = { x: ev.clientX, y: ev.clientY };
    });

    dom.addEventListener('pointerup', (ev) => {
      const dist = Math.hypot(
        ev.clientX - this.pointerDownPos.x,
        ev.clientY - this.pointerDownPos.y,
      );
      if (dist > 5) return; // Dragged orbit camera, not a click

      const rect = dom.getBoundingClientRect();
      this.pointerNdc.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
      this.pointerNdc.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;

      const cam =
        this.cameraViewMode === 'source_pov' ? this.sourceCamera : this.orbitCamera;
      this.raycaster.setFromCamera(this.pointerNdc, cam);

      const targets: THREE.Object3D[] = [this.objectsGroup, this.environmentGroup];
      const hits = this.raycaster.intersectObjects(targets, true);
      for (const hit of hits) {
        let cur: THREE.Object3D | null = hit.object;
        while (cur) {
          const eid = cur.userData?.entityId as string | undefined;
          if (eid) {
            this.setSelectedEntity(eid);
            return;
          }
          cur = cur.parent;
        }
      }
    });
  }

  public handleResize(): void {
    const width = Math.max(1, this.container.clientWidth);
    const height = Math.max(1, this.container.clientHeight);
    this.orbitCamera.aspect = width / height;
    this.orbitCamera.updateProjectionMatrix();
    this.renderer.setSize(width, height, false);
  }

  public async exportGLB(): Promise<Blob> {
    const exporter = new GLTFExporter();
    // Temporarily ensure solid materials for clean asset export
    const prevMode = this.shadingMode;
    this.setShadingMode('material');

    const glbBuffer = await new Promise<ArrayBuffer>((resolve, reject) => {
      exporter.parse(
        this.worldExportGroup,
        (result) => {
          if (result instanceof ArrayBuffer) {
            resolve(result);
          } else {
            reject(new Error('Expected binary ArrayBuffer from GLTFExporter'));
          }
        },
        (err) => reject(err),
        { binary: true },
      );
    });

    this.setShadingMode(prevMode);
    return new Blob([glbBuffer], { type: 'model/gltf-binary' });
  }
}
