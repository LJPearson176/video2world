import * as THREE from 'three';
import type { SceneReconstructionManifest } from '../schema/srm';
import type { EvaluatedEntityState } from '../timeline/evaluator';

export type SensorOverlayMode = 'rgb_hud' | 'depth' | 'sam2_masks';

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

export class ReferenceFeed {
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private readonly videoEl: HTMLVideoElement;
  private readonly width = 416;
  private readonly height = 234;
  private readonly renderTarget: THREE.WebGLRenderTarget;
  private readonly pixelBuf: Uint8Array;
  private readonly imageData: ImageData;
  private readonly depthOverrideMat: THREE.MeshDepthMaterial;
  private overlayMode: SensorOverlayMode = 'rgb_hud';
  private hasExternalVideo = false;
  private tapTrails = new Map<string, Array<{ x: number; y: number }>>();

  constructor(canvas: HTMLCanvasElement, videoEl: HTMLVideoElement) {
    this.canvas = canvas;
    this.canvas.width = this.width;
    this.canvas.height = this.height;
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      throw new Error('2D canvas context unavailable for ReferenceFeed');
    }
    this.ctx = ctx;
    this.videoEl = videoEl;
    this.videoEl.loop = true;

    this.renderTarget = new THREE.WebGLRenderTarget(this.width, this.height, {
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      format: THREE.RGBAFormat,
      type: THREE.UnsignedByteType,
      depthBuffer: true,
    });
    this.pixelBuf = new Uint8Array(this.width * this.height * 4);
    this.imageData = this.ctx.createImageData(this.width, this.height);

    this.depthOverrideMat = new THREE.MeshDepthMaterial({
      depthPacking: THREE.BasicDepthPacking,
    });
  }

  public setOverlayMode(mode: SensorOverlayMode): void {
    this.overlayMode = mode;
  }

  public attachVideoFile(url: string | null): void {
    if (!url) {
      this.hasExternalVideo = false;
      this.videoEl.pause();
      this.videoEl.removeAttribute('src');
      return;
    }
    this.hasExternalVideo = true;
    this.videoEl.src = url;
    this.videoEl.currentTime = 0;
    this.videoEl.load();
    void this.videoEl.play().catch(() => {});
  }

  public hasVideo(): boolean {
    return this.hasExternalVideo;
  }

  public setMuted(muted: boolean): void {
    this.videoEl.muted = muted;
  }

  public getMuted(): boolean {
    return this.videoEl.muted;
  }

  public syncVideoTime(time: number, playing: boolean): void {
    if (!this.hasExternalVideo) return;
    if (Math.abs(this.videoEl.currentTime - time) > 0.14) {
      this.videoEl.currentTime = time;
    }
    if (playing && this.videoEl.paused) {
      void this.videoEl.play().catch(() => {});
    } else if (!playing && !this.videoEl.paused) {
      this.videoEl.pause();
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
    beforeSensorPass: () => void,
    afterSensorPass: () => void,
  ): void {
    const w = this.width;
    const h = this.height;

    if (this.hasExternalVideo && !this.videoEl.paused) {
      // Keep video clock locked to world timeline clock
      if (Math.abs(this.videoEl.currentTime - time) > 0.18) {
        this.videoEl.currentTime = time;
      }
    }

    const useLiveVideoPixels =
      this.hasExternalVideo &&
      this.videoEl.readyState >= 2 &&
      this.overlayMode !== 'depth';

    if (useLiveVideoPixels) {
      this.ctx.fillStyle = '#05080f';
      this.ctx.fillRect(0, 0, w, h);
      this.ctx.drawImage(this.videoEl, 0, 0, w, h);
      if (this.overlayMode === 'sam2_masks') {
        this.ctx.fillStyle = 'rgba(8, 12, 22, 0.35)';
        this.ctx.fillRect(0, 0, w, h);
      }
    } else {
      // Render from exact reconstructed source camera pose + intrinsics
      beforeSensorPass();
      const prevTarget = renderer.getRenderTarget();
      const prevOverride = scene.overrideMaterial;
      const prevToneMapping = renderer.toneMapping;

      if (this.overlayMode === 'depth') {
        scene.overrideMaterial = this.depthOverrideMat;
        renderer.toneMapping = THREE.NoToneMapping;
      }

      renderer.setRenderTarget(this.renderTarget);
      renderer.clear();
      renderer.render(scene, sourceCamera);
      renderer.readRenderTargetPixels(this.renderTarget, 0, 0, w, h, this.pixelBuf);

      scene.overrideMaterial = prevOverride;
      renderer.toneMapping = prevToneMapping;
      renderer.setRenderTarget(prevTarget);
      afterSensorPass();

      const out = this.imageData.data;
      for (let y = 0; y < h; y++) {
        const srcRow = (h - 1 - y) * w * 4;
        const dstRow = y * w * 4;
        for (let x = 0; x < w; x++) {
          const si = srcRow + x * 4;
          const di = dstRow + x * 4;
          if (this.overlayMode === 'depth') {
            const d = this.pixelBuf[si] / 255;
            const nearness = Math.pow(d, 0.65);
            out[di] = Math.round(255 * Math.min(1, nearness * 1.35));
            out[di + 1] = Math.round(255 * Math.sin(nearness * Math.PI * 0.92));
            out[di + 2] = Math.round(255 * (1 - nearness * 0.75));
            out[di + 3] = 255;
          } else if (this.overlayMode === 'sam2_masks') {
            const r = Math.pow(this.pixelBuf[si] / 255, 1 / 2.1);
            const g = Math.pow(this.pixelBuf[si + 1] / 255, 1 / 2.1);
            const b = Math.pow(this.pixelBuf[si + 2] / 255, 1 / 2.1);
            const lum = 0.299 * r + 0.587 * g + 0.114 * b;
            out[di] = Math.round((lum * 0.65 + r * 0.35) * 195);
            out[di + 1] = Math.round((lum * 0.65 + g * 0.35) * 200);
            out[di + 2] = Math.round((lum * 0.65 + b * 0.35) * 215);
            out[di + 3] = 255;
          } else {
            out[di] = Math.min(255, Math.round(Math.pow(this.pixelBuf[si] / 255, 1 / 2.15) * 255));
            out[di + 1] = Math.min(
              255,
              Math.round(Math.pow(this.pixelBuf[si + 1] / 255, 1 / 2.15) * 255),
            );
            out[di + 2] = Math.min(
              255,
              Math.round(Math.pow(this.pixelBuf[si + 2] / 255, 1 / 2.15) * 255),
            );
            out[di + 3] = 255;
          }
        }
      }
      this.ctx.putImageData(this.imageData, 0, 0);
    }

    this.drawPerceptionHud(sourceCamera, manifest, evaluatedStates, selectedEntityId, time);
  }

  private drawPerceptionHud(
    sourceCamera: THREE.PerspectiveCamera,
    manifest: SceneReconstructionManifest,
    evaluatedStates: Map<string, EvaluatedEntityState>,
    selectedEntityId: string | null,
    time: number,
  ): void {
    const ctx = this.ctx;
    const w = this.width;
    const h = this.height;
    sourceCamera.updateMatrixWorld(true);
    sourceCamera.updateProjectionMatrix();

    const corners = Array.from({ length: 8 }, () => new THREE.Vector3());
    const projPt = new THREE.Vector3();

    ctx.save();
    ctx.font = '600 10px ui-monospace, SFMono-Regular, Menlo, monospace';

    for (const entity of manifest.entities) {
      if (entity.category === 'ground' || entity.category === 'terrain' || entity.category === 'wall') {
        continue;
      }
      const state = evaluatedStates.get(entity.id);
      if (!state) continue;

      // Project 3D COCO skeleton overlay if entity has 3D keypoints!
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

        ctx.strokeStyle = 'rgba(56, 189, 248, 0.88)';
        ctx.lineWidth = 1.6;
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
            ctx.arc(p.x, p.y, 2.4, 0, Math.PI * 2);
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
              ? 'rgba(245, 158, 11, 0.75)'
              : 'rgba(56, 189, 248, 0.85)';
          ctx.lineWidth = 1.5;
          ctx.stroke();
        }
      }

      const isSelected = entity.id === selectedEntityId;
      const isOccluded = state.epistemicState === 'occluded_inferred';
      const isUnobserved = state.epistemicState === 'unobserved';
      if (isUnobserved) continue;

      if (entity.is_static && !isSelected && this.overlayMode !== 'sam2_masks') {
        continue;
      }

      const clampX = Math.max(2, minX);
      const clampY = Math.max(16, minY);
      const boxW = Math.min(w - 2, maxX) - clampX;
      const boxH = Math.min(h - 2, maxY) - clampY;
      if (boxW < 6 || boxH < 6) continue;

      let stroke = '#10b981';
      if (isOccluded) stroke = '#f59e0b';
      else if (isSelected) stroke = '#38bdf8';
      else if (this.overlayMode === 'sam2_masks') stroke = entity.material.base_color;

      ctx.save();
      if (isOccluded) {
        ctx.setLineDash([4, 3]);
      }
      if (this.overlayMode === 'sam2_masks' && !isOccluded) {
        ctx.fillStyle = this.hexWithAlpha(entity.material.base_color, 0.28);
        ctx.fillRect(clampX, clampY, boxW, boxH);
      }
      ctx.strokeStyle = stroke;
      ctx.lineWidth = isSelected ? 2 : 1.25;
      ctx.strokeRect(clampX, clampY, boxW, boxH);
      ctx.restore();

      const tag = isOccluded
        ? `${entity.id} · OCCLUDED (σ=${state.positionSigma[0].toFixed(2)}m)`
        : `${entity.id} · ${(state.confidence * 100).toFixed(0)}%`;
      const metrics = ctx.measureText(tag);
      const pillW = metrics.width + 8;
      ctx.fillStyle = 'rgba(10, 14, 23, 0.82)';
      ctx.fillRect(clampX, clampY - 14, pillW, 14);
      ctx.fillStyle = stroke;
      ctx.fillText(tag, clampX + 4, clampY - 3.5);
    }

    const frameIdx = Math.round(time * manifest.source_media.fps);
    const isKeyframe = manifest.source_media.keyframes.some(
      (kf) => Math.abs(kf - time) < 0.09,
    );
    ctx.fillStyle = 'rgba(9, 13, 22, 0.78)';
    ctx.fillRect(6, 6, 206, 20);
    ctx.fillStyle = '#e2e8f0';
    ctx.fillText(`F:${String(frameIdx).padStart(4, '0')}  t=${time.toFixed(2)}s`, 12, 19);
    ctx.fillStyle = isKeyframe ? '#38bdf8' : '#94a3b8';
    ctx.fillText(isKeyframe ? '● KEYFRAME' : '○ INTERP', 132, 19);

    ctx.restore();
  }

  private hexWithAlpha(hex: string, alpha: number): string {
    const c = new THREE.Color(hex);
    return `rgba(${Math.round(c.r * 255)}, ${Math.round(c.g * 255)}, ${Math.round(c.b * 255)}, ${alpha})`;
  }

  public dispose(): void {
    this.renderTarget.dispose();
    this.depthOverrideMat.dispose();
  }
}
