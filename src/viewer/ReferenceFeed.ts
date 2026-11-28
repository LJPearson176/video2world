import * as THREE from 'three';
import type { SceneReconstructionManifest } from '../schema/srm';
import type { EvaluatedEntityState } from '../timeline/evaluator';

const SKEL_EDGES: ReadonlyArray<[number, number]> = [
  [0, 1],
  [0, 2],
  [1, 3],
  [2, 4],
  [5, 6],
  [5, 7],
  [7, 9],
  [6, 8],
  [8, 10],
  [5, 11],
  [6, 12],
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
];

/** Precomputed 256-entry perceptual Inferno LUT matching ingest_video.py */
const INFERNO_LUT = (() => {
  const stopsX = [0.0, 0.2, 0.42, 0.65, 0.85, 1.0];
  const stopsRgb = [
    [6, 5, 24],
    [52, 16, 105],
    [138, 34, 106],
    [212, 72, 66],
    [249, 142, 9],
    [252, 250, 164],
  ];
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const u = i / 255;
    let seg = 0;
    while (seg < stopsX.length - 2 && u > stopsX[seg + 1]) {
      seg++;
    }
    const t =
      (u - stopsX[seg]) / Math.max(1e-5, stopsX[seg + 1] - stopsX[seg]);
    lut[i * 3] = Math.round(
      THREE.MathUtils.lerp(stopsRgb[seg][0], stopsRgb[seg + 1][0], t),
    );
    lut[i * 3 + 1] = Math.round(
      THREE.MathUtils.lerp(stopsRgb[seg][1], stopsRgb[seg + 1][1], t),
    );
    lut[i * 3 + 2] = Math.round(
      THREE.MathUtils.lerp(stopsRgb[seg][2], stopsRgb[seg + 1][2], t),
    );
  }
  return lut;
})();

export interface SensorMediaBundle {
  rgbUri?: string | null;
  depthUri?: string | null;
  masksUri?: string | null;
}

export interface SensorRenderHooks {
  beforeSensorPass: () => void;
  afterSensorPass: () => void;
  enterInstanceMaskMaterials: () => void;
  exitInstanceMaskMaterials: () => void;
}

export class ReferenceFeed {
  private readonly canvasRgb: HTMLCanvasElement;
  private readonly canvasDepth: HTMLCanvasElement;
  private readonly canvasMasks: HTMLCanvasElement;
  private readonly ctxRgb: CanvasRenderingContext2D;
  private readonly ctxDepth: CanvasRenderingContext2D;
  private readonly ctxMasks: CanvasRenderingContext2D;

  private readonly videoRgb: HTMLVideoElement;
  private readonly videoDepth: HTMLVideoElement;
  private readonly videoMasks: HTMLVideoElement;

  private readonly syncBadgeEl: HTMLElement | null;
  private readonly kfBadgeEl: HTMLElement | null;

  private width = 384;
  private height = 216;
  private renderTarget: THREE.WebGLRenderTarget;
  private rgbBuf: Uint8Array;
  private depthBuf: Uint8Array;
  private maskBuf: Uint8Array;
  private imgRgb: ImageData;
  private imgDepth: ImageData;
  private imgMasks: ImageData;

  private readonly depthOverrideMat: THREE.MeshDepthMaterial;

  private hasRgbVideo = false;
  private hasDepthVideo = false;
  private hasMasksVideo = false;
  private tapTrails = new Map<string, Array<{ x: number; y: number }>>();

  constructor(opts: {
    canvasRgb: HTMLCanvasElement;
    canvasDepth: HTMLCanvasElement;
    canvasMasks: HTMLCanvasElement;
    videoRgb: HTMLVideoElement;
    videoDepth: HTMLVideoElement;
    videoMasks: HTMLVideoElement;
    syncBadgeEl?: HTMLElement | null;
    kfBadgeEl?: HTMLElement | null;
  }) {
    this.canvasRgb = opts.canvasRgb;
    this.canvasDepth = opts.canvasDepth;
    this.canvasMasks = opts.canvasMasks;

    const cRgb = this.canvasRgb.getContext('2d');
    const cDepth = this.canvasDepth.getContext('2d');
    const cMasks = this.canvasMasks.getContext('2d');
    if (!cRgb || !cDepth || !cMasks) {
      throw new Error('2D canvas contexts unavailable for ReferenceFeed stack');
    }
    this.ctxRgb = cRgb;
    this.ctxDepth = cDepth;
    this.ctxMasks = cMasks;

    this.videoRgb = opts.videoRgb;
    this.videoDepth = opts.videoDepth;
    this.videoMasks = opts.videoMasks;
    for (const v of [this.videoRgb, this.videoDepth, this.videoMasks]) {
      v.loop = true;
    }

    this.syncBadgeEl = opts.syncBadgeEl ?? null;
    this.kfBadgeEl = opts.kfBadgeEl ?? null;

    this.renderTarget = new THREE.WebGLRenderTarget(this.width, this.height, {
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      format: THREE.RGBAFormat,
      type: THREE.UnsignedByteType,
      depthBuffer: true,
    });
    this.rgbBuf = new Uint8Array(this.width * this.height * 4);
    this.depthBuf = new Uint8Array(this.width * this.height * 4);
    this.maskBuf = new Uint8Array(this.width * this.height * 4);
    this.imgRgb = this.ctxRgb.createImageData(this.width, this.height);
    this.imgDepth = this.ctxDepth.createImageData(this.width, this.height);
    this.imgMasks = this.ctxMasks.createImageData(this.width, this.height);

    this.depthOverrideMat = new THREE.MeshDepthMaterial({
      depthPacking: THREE.BasicDepthPacking,
    });

    this.applyAspect(16 / 9);
  }

  public applyAspect(aspect: number): void {
    const safeAspect = THREE.MathUtils.clamp(aspect || 16 / 9, 1.2, 2.65);
    const nextW = 384;
    const nextH = Math.max(144, Math.min(240, Math.round(nextW / safeAspect)));

    for (const c of [this.canvasRgb, this.canvasDepth, this.canvasMasks]) {
      c.style.aspectRatio = `${nextW} / ${nextH}`;
    }

    if (nextW === this.width && nextH === this.height) return;
    this.width = nextW;
    this.height = nextH;

    for (const c of [this.canvasRgb, this.canvasDepth, this.canvasMasks]) {
      c.width = nextW;
      c.height = nextH;
    }

    this.renderTarget.setSize(nextW, nextH);
    const byteLen = nextW * nextH * 4;
    this.rgbBuf = new Uint8Array(byteLen);
    this.depthBuf = new Uint8Array(byteLen);
    this.maskBuf = new Uint8Array(byteLen);
    this.imgRgb = this.ctxRgb.createImageData(nextW, nextH);
    this.imgDepth = this.ctxDepth.createImageData(nextW, nextH);
    this.imgMasks = this.ctxMasks.createImageData(nextW, nextH);
  }

  private bindSingleVideo(el: HTMLVideoElement, url?: string | null): boolean {
    if (!url) {
      el.pause();
      el.removeAttribute('src');
      return false;
    }
    el.src = url;
    el.currentTime = 0;
    el.load();
    void el.play().catch(() => {});
    return true;
  }

  public attachMediaBundle(bundle: SensorMediaBundle): void {
    this.hasRgbVideo = this.bindSingleVideo(this.videoRgb, bundle.rgbUri);
    this.hasDepthVideo = this.bindSingleVideo(this.videoDepth, bundle.depthUri);
    this.hasMasksVideo = this.bindSingleVideo(this.videoMasks, bundle.masksUri);
    if (this.hasDepthVideo) {
      this.ctxDepth.fillStyle = '#090817';
      this.ctxDepth.fillRect(0, 0, this.width, this.height);
      this.ctxDepth.fillStyle = '#c4b5fd';
      this.ctxDepth.font = '12px sans-serif';
      this.ctxDepth.textAlign = 'center';
      this.ctxDepth.fillText('Loading depth…', this.width / 2, this.height / 2);
    }
  }

  public attachVideoFile(url: string | null): void {
    this.attachMediaBundle({ rgbUri: url, depthUri: null, masksUri: null });
  }

  public hasVideo(): boolean {
    return this.hasRgbVideo;
  }

  public getRgbVideoElement(): HTMLVideoElement {
    return this.videoRgb;
  }

  public setMuted(muted: boolean): void {
    this.videoRgb.muted = muted;
  }

  public getMuted(): boolean {
    return this.videoRgb.muted;
  }

  public syncVideoTime(time: number, playing: boolean): void {
    const activeVideos: Array<[HTMLVideoElement, boolean]> = [
      [this.videoRgb, this.hasRgbVideo],
      [this.videoDepth, this.hasDepthVideo],
      [this.videoMasks, this.hasMasksVideo],
    ];
    const tol = playing ? 0.12 : 0.02;
    for (const [vid, enabled] of activeVideos) {
      if (!enabled) continue;
      if (Math.abs(vid.currentTime - time) > tol) {
        vid.currentTime = time;
      }
      if (playing && vid.paused) {
        void vid.play().catch(() => {});
      } else if (!playing && !vid.paused) {
        vid.pause();
      }
    }
  }

  public resetTrails(): void {
    this.tapTrails.clear();
  }

  public render(
    renderer: THREE.WebGLRenderer,
    scene: THREE.Scene,
    sourceCamera: THREE.PerspectiveCamera,
    manifest: SceneReconstructionManifest,
    evaluatedStates: Map<string, EvaluatedEntityState>,
    selectedEntityId: string | null,
    time: number,
    playing: boolean,
    hooks: SensorRenderHooks,
  ): void {
    const w = this.width;
    const h = this.height;

    this.syncVideoTime(time, playing);

    // Update header sync badges
    const frameIdx = Math.round(time * manifest.source_media.fps);
    const isKeyframe = manifest.source_media.keyframes.some(
      (kf) => Math.abs(kf - time) < 0.09,
    );
    if (this.syncBadgeEl) {
      this.syncBadgeEl.textContent = `F:${String(frameIdx).padStart(4, '0')} · ${time.toFixed(2)}s`;
    }
    if (this.kfBadgeEl) {
      this.kfBadgeEl.textContent = isKeyframe ? '● KEYFRAME' : '○ INTERP';
      this.kfBadgeEl.dataset.keyframe = isKeyframe ? 'true' : 'false';
    }

    const rgbReady = this.hasRgbVideo && this.videoRgb.readyState >= 2;
    const depthReady = this.hasDepthVideo && this.videoDepth.readyState >= 2;
    const masksReady = this.hasMasksVideo && this.videoMasks.readyState >= 2;

    const needSynthRgb = !rgbReady;
    // A compiled depth stream is a full-frame, time-locked video. During a seek
    // it may briefly report readyState < 2; keep the last decoded depth frame
    // instead of replacing it with an unrelated depth render of the 3D viewport.
    const needSynthDepth = !this.hasDepthVideo;
    const needSynthMasks = !masksReady;

    if (needSynthRgb || needSynthDepth || needSynthMasks) {
      hooks.beforeSensorPass();
      const prevTarget = renderer.getRenderTarget();
      const prevOverride = scene.overrideMaterial;
      const prevToneMapping = renderer.toneMapping;
      const prevBg = scene.background;
      const prevFog = scene.fog;

      renderer.setRenderTarget(this.renderTarget);

      // 1. Offscreen RGB pass (also supplies grayscale texture under synthetic SAM 2 masks)
      if (needSynthRgb || needSynthMasks) {
        renderer.clear();
        renderer.render(scene, sourceCamera);
        renderer.readRenderTargetPixels(this.renderTarget, 0, 0, w, h, this.rgbBuf);
      }

      // 2. Offscreen Metric-Normalized Depth Anything V2 pass
      if (needSynthDepth) {
        const prevNear = sourceCamera.near;
        const prevFar = sourceCamera.far;
        sourceCamera.near = 0.65;
        sourceCamera.far = 15.5;
        sourceCamera.updateProjectionMatrix();

        scene.background = new THREE.Color(0x000000);
        scene.fog = null;
        scene.overrideMaterial = this.depthOverrideMat;
        renderer.toneMapping = THREE.NoToneMapping;

        renderer.clear();
        renderer.render(scene, sourceCamera);
        renderer.readRenderTargetPixels(this.renderTarget, 0, 0, w, h, this.depthBuf);

        sourceCamera.near = prevNear;
        sourceCamera.far = prevFar;
        sourceCamera.updateProjectionMatrix();
        scene.overrideMaterial = prevOverride;
        renderer.toneMapping = prevToneMapping;
        scene.background = prevBg;
        scene.fog = prevFog;
      }

      // 3. Offscreen Per-Entity Silhouette Instance Mask pass
      if (needSynthMasks) {
        scene.background = new THREE.Color(0x000000);
        scene.fog = null;
        renderer.toneMapping = THREE.NoToneMapping;
        hooks.enterInstanceMaskMaterials();

        renderer.clear();
        renderer.render(scene, sourceCamera);
        renderer.readRenderTargetPixels(this.renderTarget, 0, 0, w, h, this.maskBuf);

        hooks.exitInstanceMaskMaterials();
        renderer.toneMapping = prevToneMapping;
        scene.background = prevBg;
        scene.fog = prevFog;
      }

      renderer.setRenderTarget(prevTarget);
      hooks.afterSensorPass();
    }

    // --- WINDOW 1: RGB + Pose / SAM ---
    if (rgbReady) {
      this.ctxRgb.drawImage(this.videoRgb, 0, 0, w, h);
    } else {
      const out = this.imgRgb.data;
      for (let y = 0; y < h; y++) {
        const srcRow = (h - 1 - y) * w * 4;
        const dstRow = y * w * 4;
        for (let x = 0; x < w; x++) {
          const si = srcRow + x * 4;
          const di = dstRow + x * 4;
          out[di] = Math.min(255, Math.round(Math.pow(this.rgbBuf[si] / 255, 1 / 2.15) * 255));
          out[di + 1] = Math.min(
            255,
            Math.round(Math.pow(this.rgbBuf[si + 1] / 255, 1 / 2.15) * 255),
          );
          out[di + 2] = Math.min(
            255,
            Math.round(Math.pow(this.rgbBuf[si + 2] / 255, 1 / 2.15) * 255),
          );
          out[di + 3] = 255;
        }
      }
      this.ctxRgb.putImageData(this.imgRgb, 0, 0);
    }
    this.drawRgbPoseHud(sourceCamera, manifest, evaluatedStates, selectedEntityId);

    // --- WINDOW 2: Depth Anything V2 ---
    if (depthReady) {
      this.ctxDepth.drawImage(this.videoDepth, 0, 0, w, h);
    } else if (!this.hasDepthVideo) {
      const out = this.imgDepth.data;
      for (let y = 0; y < h; y++) {
        const srcRow = (h - 1 - y) * w * 4;
        const dstRow = y * w * 4;
        for (let x = 0; x < w; x++) {
          const si = srcRow + x * 4;
          const di = dstRow + x * 4;
          // BasicDepthPacking stores 1.0 - fragCoordZ (1 = near, 0 = far)
          const rawNear = this.depthBuf[si] / 255;
          const curved = Math.pow(rawNear, 0.72);
          const lutIdx = Math.min(255, Math.max(0, Math.round(curved * 255))) * 3;
          out[di] = INFERNO_LUT[lutIdx];
          out[di + 1] = INFERNO_LUT[lutIdx + 1];
          out[di + 2] = INFERNO_LUT[lutIdx + 2];
          out[di + 3] = 255;
        }
      }
      this.ctxDepth.putImageData(this.imgDepth, 0, 0);
    }
    this.drawDepthScaleLegend();

    // --- WINDOW 3: SAM 2 Instance Masks ---
    if (masksReady) {
      this.ctxMasks.drawImage(this.videoMasks, 0, 0, w, h);
    } else {
      const out = this.imgMasks.data;
      for (let y = 0; y < h; y++) {
        const glY = h - 1 - y;
        const srcRow = glY * w * 4;
        const dstRow = y * w * 4;
        const prevGlRow = Math.max(0, glY - 1) * w * 4;
        for (let x = 0; x < w; x++) {
          const si = srcRow + x * 4;
          const di = dstRow + x * 4;

          const mr = this.maskBuf[si];
          const mg = this.maskBuf[si + 1];
          const mb = this.maskBuf[si + 2];
          const hasMask = mr + mg + mb > 12;

          // Underlying darkened luma from RGB pass (or live video if loaded)
          const lum =
            (0.299 * this.rgbBuf[si] +
              0.587 * this.rgbBuf[si + 1] +
              0.114 * this.rgbBuf[si + 2]) *
            0.55;

          // Detect silhouette edge against right & vertical neighbor
          const rightSi = srcRow + Math.min(w - 1, x + 1) * 4;
          const downSi = prevGlRow + x * 4;
          const isEdge =
            Math.abs(mr - this.maskBuf[rightSi]) +
              Math.abs(mg - this.maskBuf[rightSi + 1]) +
              Math.abs(mb - this.maskBuf[rightSi + 2]) >
              24 ||
            Math.abs(mr - this.maskBuf[downSi]) +
              Math.abs(mg - this.maskBuf[downSi + 1]) +
              Math.abs(mb - this.maskBuf[downSi + 2]) >
              24;

          if (isEdge && hasMask) {
            out[di] = Math.min(255, Math.round(mr * 1.35 + 80));
            out[di + 1] = Math.min(255, Math.round(mg * 1.35 + 80));
            out[di + 2] = Math.min(255, Math.round(mb * 1.35 + 80));
          } else if (hasMask) {
            out[di] = Math.round(lum * 0.42 + mr * 0.58);
            out[di + 1] = Math.round(lum * 0.42 + mg * 0.58);
            out[di + 2] = Math.round(lum * 0.42 + mb * 0.58);
          } else {
            out[di] = Math.round(lum * 0.5 + 10);
            out[di + 1] = Math.round(lum * 0.5 + 14);
            out[di + 2] = Math.round(lum * 0.5 + 22);
          }
          out[di + 3] = 255;
        }
      }
      this.ctxMasks.putImageData(this.imgMasks, 0, 0);
    }
    this.drawMaskInstanceLabels(sourceCamera, manifest, evaluatedStates, selectedEntityId);
  }

  private drawRgbPoseHud(
    sourceCamera: THREE.PerspectiveCamera,
    manifest: SceneReconstructionManifest,
    evaluatedStates: Map<string, EvaluatedEntityState>,
    selectedEntityId: string | null,
  ): void {
    const ctx = this.ctxRgb;
    const w = this.width;
    const h = this.height;
    sourceCamera.updateMatrixWorld(true);
    sourceCamera.updateProjectionMatrix();

    const corners = Array.from({ length: 8 }, () => new THREE.Vector3());
    const projPt = new THREE.Vector3();

    ctx.save();
    ctx.font = '600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace';

    for (const entity of manifest.entities) {
      if (entity.category === 'ground' || entity.category === 'terrain' || entity.category === 'wall') {
        continue;
      }
      const state = evaluatedStates.get(entity.id);
      if (!state) continue;

      if (state.keypoints3d && state.keypoints3d.length >= 17) {
        const kp2d: Array<{ x: number; y: number; vis: number }> = [];
        for (let j = 0; j < 17; j++) {
          const [kx, ky, kz, kv] = state.keypoints3d[j];
          projPt.set(kx, ky, kz).applyMatrix4(state.matrix).project(sourceCamera);
          kp2d.push({
            x: (projPt.x * 0.5 + 0.5) * w,
            y: (-projPt.y * 0.5 + 0.5) * h,
            vis: kv,
          });
        }

        ctx.strokeStyle = 'rgba(56, 189, 248, 0.9)';
        ctx.lineWidth = 1.5;
        for (const [ia, ib] of SKEL_EDGES) {
          const pa = kp2d[ia];
          const pb = kp2d[ib];
          if (pa.vis > 0.25 && pb.vis > 0.25) {
            ctx.beginPath();
            ctx.moveTo(pa.x, pa.y);
            ctx.lineTo(pb.x, pb.y);
            ctx.stroke();
          }
        }

        for (const p of kp2d) {
          if (p.vis > 0.25) {
            ctx.fillStyle = p.vis > 0.6 ? '#10b981' : '#f59e0b';
            ctx.beginPath();
            ctx.arc(p.x, p.y, 2.2, 0, Math.PI * 2);
            ctx.fill();
          }
        }
      }

      const { width: bw, height: bh, depth: bd } = entity.bounds;
      const hw = bw * 0.5;
      const hd = bd * 0.5;
      const localPts: Array<[number, number, number]> = [
        [-hw, 0, -hd],
        [hw, 0, -hd],
        [-hw, bh, -hd],
        [hw, bh, -hd],
        [-hw, 0, hd],
        [hw, 0, hd],
        [-hw, bh, hd],
        [hw, bh, hd],
      ];

      let minX = Infinity;
      let maxX = -Infinity;
      let minY = Infinity;
      let maxY = -Infinity;
      let inFront = 0;

      for (let i = 0; i < 8; i++) {
        corners[i]
          .set(localPts[i][0], localPts[i][1], localPts[i][2])
          .applyMatrix4(state.matrix);
        const camSpace = corners[i].clone().applyMatrix4(sourceCamera.matrixWorldInverse);
        if (camSpace.z < -sourceCamera.near) {
          inFront++;
        }
        corners[i].project(sourceCamera);
        const sx = (corners[i].x * 0.5 + 0.5) * w;
        const sy = (-corners[i].y * 0.5 + 0.5) * h;
        minX = Math.min(minX, sx);
        maxX = Math.max(maxX, sx);
        minY = Math.min(minY, sy);
        maxY = Math.max(maxY, sy);
      }

      if (inFront < 4) continue;
      if (maxX < 0 || minX > w || maxY < 0 || minY > h) continue;

      const cx = (minX + maxX) * 0.5;
      const cy = (minY + maxY) * 0.5;

      if (!entity.is_static && state.epistemicState !== 'unobserved') {
        const trail = this.tapTrails.get(entity.id) ?? [];
        const prev = trail[trail.length - 1];
        if (!prev || Math.hypot(prev.x - cx, prev.y - cy) > 2.5) {
          trail.push({ x: cx, y: cy });
          if (trail.length > 22) trail.shift();
          this.tapTrails.set(entity.id, trail);
        }

        if (trail.length > 1) {
          ctx.beginPath();
          ctx.moveTo(trail[0].x, trail[0].y);
          for (let k = 1; k < trail.length; k++) {
            ctx.lineTo(trail[k].x, trail[k].y);
          }
          ctx.strokeStyle =
            state.epistemicState === 'occluded_inferred'
              ? 'rgba(245, 158, 11, 0.78)'
              : 'rgba(56, 189, 248, 0.85)';
          ctx.lineWidth = 1.4;
          ctx.stroke();
        }
      }

      const isSelected = entity.id === selectedEntityId;
      const isOccluded = state.epistemicState === 'occluded_inferred';
      const isUnobserved = state.epistemicState === 'unobserved';
      if (isUnobserved) continue;
      if (entity.is_static && !isSelected) continue;

      const clampX = Math.max(2, minX);
      const clampY = Math.max(2, minY);
      const boxW = Math.min(w - 2, maxX) - clampX;
      const boxH = Math.min(h - 2, maxY) - clampY;
      if (boxW < 6 || boxH < 6) continue;

      let stroke = '#10b981';
      if (isOccluded) stroke = '#f59e0b';
      else if (isSelected) stroke = '#38bdf8';

      ctx.save();
      if (isOccluded) ctx.setLineDash([4, 3]);
      ctx.strokeStyle = stroke;
      ctx.lineWidth = isSelected ? 1.8 : 1.2;
      ctx.strokeRect(clampX, clampY, boxW, boxH);
      ctx.restore();

      const tag = isOccluded
        ? `${entity.id} · OCCLUDED (σ=${state.positionSigma[0].toFixed(2)}m)`
        : `${entity.id} · ${(state.confidence * 100).toFixed(0)}%`;
      const pillW = ctx.measureText(tag).width + 8;
      // Place pill inside top of box when box sits near top canvas border so text never clips
      const pillY = clampY >= 16 ? clampY - 14 : clampY + 2;
      ctx.fillStyle = 'rgba(9, 13, 22, 0.84)';
      ctx.fillRect(clampX, pillY, pillW, 13);
      ctx.fillStyle = stroke;
      ctx.fillText(tag, clampX + 4, pillY + 9.5);
    }

    ctx.restore();
  }

  private drawDepthScaleLegend(): void {
    const ctx = this.ctxDepth;
    const w = this.width;
    const h = this.height;
    ctx.save();
    const barW = 76;
    const barH = 6;
    const bx = w - barW - 8;
    const by = h - 14;

    ctx.fillStyle = 'rgba(8, 11, 19, 0.72)';
    ctx.fillRect(bx - 34, by - 4, barW + 62, 14);

    const grad = ctx.createLinearGradient(bx, 0, bx + barW, 0);
    grad.addColorStop(0, '#120b38');
    grad.addColorStop(0.38, '#8a226a');
    grad.addColorStop(0.72, '#f98e09');
    grad.addColorStop(1, '#fcfaa4');
    ctx.fillStyle = grad;
    ctx.fillRect(bx, by, barW, barH);

    ctx.font = '600 8.5px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillStyle = '#cbd5e1';
    ctx.fillText('FAR', bx - 28, by + 6);
    ctx.fillText('NEAR', bx + barW + 4, by + 6);
    ctx.restore();
  }

  private drawMaskInstanceLabels(
    sourceCamera: THREE.PerspectiveCamera,
    manifest: SceneReconstructionManifest,
    evaluatedStates: Map<string, EvaluatedEntityState>,
    selectedEntityId: string | null,
  ): void {
    const ctx = this.ctxMasks;
    const w = this.width;
    const h = this.height;
    const center3d = new THREE.Vector3();

    ctx.save();
    ctx.font = '600 9px ui-monospace, SFMono-Regular, Menlo, monospace';

    for (const entity of manifest.entities) {
      if (entity.category === 'ground' || entity.category === 'terrain' || entity.category === 'wall') {
        continue;
      }
      const state = evaluatedStates.get(entity.id);
      if (!state || state.epistemicState === 'unobserved') continue;
      if (state.epistemicState === 'occluded_inferred') continue;

      center3d
        .set(0, entity.bounds.height * 0.52, 0)
        .applyMatrix4(state.matrix);
      const camSpace = center3d.clone().applyMatrix4(sourceCamera.matrixWorldInverse);
      if (camSpace.z >= -sourceCamera.near) continue;

      center3d.project(sourceCamera);
      const sx = (center3d.x * 0.5 + 0.5) * w;
      const sy = (-center3d.y * 0.5 + 0.5) * h;
      if (sx < 14 || sx > w - 14 || sy < 10 || sy > h - 10) continue;

      const isSelected = entity.id === selectedEntityId;
      const label = entity.id;
      const tw = ctx.measureText(label).width + 8;
      const lx = Math.max(3, Math.min(w - tw - 3, sx - tw * 0.5));
      const ly = Math.max(3, Math.min(h - 14, sy - 6));

      ctx.fillStyle = isSelected ? 'rgba(14, 165, 233, 0.9)' : 'rgba(9, 13, 22, 0.76)';
      ctx.fillRect(lx, ly, tw, 12);
      ctx.fillStyle = isSelected ? '#ffffff' : '#e2e8f0';
      ctx.fillText(label, lx + 4, ly + 9);
    }

    ctx.restore();
  }

  public dispose(): void {
    this.renderTarget.dispose();
    this.depthOverrideMat.dispose();
  }
}
