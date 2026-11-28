import type { OcclusionPolicy, ShadingMode } from './generators/types';
import {
  type LodLevel,
  parseSceneManifest,
  type ReconstructedEntity,
  type SceneReconstructionManifest,
} from './schema/srm';
import type { EvaluatedEntityState } from './timeline/evaluator';
import { ReferenceFeed } from './viewer/ReferenceFeed';
import { type StageStats, WorldStage } from './viewer/WorldStage';

// Load focusgroup polyfill only when native browser support is missing
if (!Object.hasOwn(HTMLElement.prototype, 'focusGroup')) {
  const { polyfill } = await import('@microsoft/focusgroup-polyfill');
  polyfill(document.body);
}

function syncRangeSlider(slider: HTMLInputElement): void {
  slider.style.setProperty('--attr-min', slider.min || '0');
  slider.style.setProperty('--attr-max', slider.max || '100');
  slider.style.setProperty('--control-value', slider.value);
}

function escapeHtml(raw: string): string {
  return raw
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

function announcePolite(message: string): void {
  const region = document.getElementById('live-announcer');
  if (region) {
    region.textContent = message;
  }
}

// Setup accessible tabs (selection follows focus + find-in-page beforematch)
function initInspectorTabs(): void {
  const tablist = document.querySelector<HTMLElement>('.tablist');
  if (!tablist) return;
  const tabs = Array.from(tablist.querySelectorAll<HTMLButtonElement>('button'));
  const panels = Array.from(
    document.querySelectorAll<HTMLElement>('.tabpanels-stack > [role="tabpanel"]'),
  );

  const selectTab = (selectedTab: HTMLButtonElement): void => {
    for (const tab of tabs) {
      const isSelected = tab === selectedTab;
      tab.ariaSelected = String(isSelected);
      tab.toggleAttribute('focusgroupstart', isSelected);
    }
    for (const panel of panels) {
      const isMatch = panel.getAttribute('aria-labelledby') === selectedTab.id;
      if (isMatch) {
        panel.removeAttribute('hidden');
        panel.tabIndex = 0;
      } else {
        panel.setAttribute('hidden', 'until-found');
        panel.removeAttribute('tabindex');
      }
    }
    selectedTab.scrollIntoView({
      block: 'nearest',
      inline: 'nearest',
      container: 'nearest',
    } as ScrollIntoViewOptions);
  };

  for (const tab of tabs) {
    tab.addEventListener('click', () => selectTab(tab));
    tab.addEventListener('focus', () => {
      if (tab.ariaSelected !== 'true') {
        selectTab(tab);
      }
    });
  }

  for (const panel of panels) {
    panel.addEventListener('beforematch', () => {
      const tabId = panel.getAttribute('aria-labelledby');
      const matchingTab = tabs.find((t) => t.id === tabId);
      if (matchingTab) {
        selectTab(matchingTab);
      }
    });
  }
}

initInspectorTabs();

// DOM references
const viewportHost = document.getElementById('viewport-canvas-host') as HTMLElement;
const sensorCanvasRgb = document.getElementById('sensor-canvas-rgb') as HTMLCanvasElement;
const sensorCanvasDepth = document.getElementById('sensor-canvas-depth') as HTMLCanvasElement;
const sensorCanvasMasks = document.getElementById('sensor-canvas-masks') as HTMLCanvasElement;
const sourceVideoRgb = document.getElementById('source-video-rgb') as HTMLVideoElement;
const sourceVideoDepth = document.getElementById('source-video-depth') as HTMLVideoElement;
const sourceVideoMasks = document.getElementById('source-video-masks') as HTMLVideoElement;
const sensorSyncBadge = document.getElementById('sensor-sync-readout');
const sensorKfBadge = document.getElementById('sensor-kf-badge');

const sceneSelect = document.getElementById('scene-select') as HTMLSelectElement;
const lodSelect = document.getElementById('lod-select') as HTMLSelectElement;
const shadingSelect = document.getElementById('shading-select') as HTMLSelectElement;
const occlusionSelect = document.getElementById('occlusion-select') as HTMLSelectElement;
const speedSelect = document.getElementById('speed-select') as HTMLSelectElement;

const btnCamMode = document.getElementById('btn-cam-mode') as HTMLButtonElement;
const btnTrajectories = document.getElementById('btn-trajectories') as HTMLButtonElement;
const btnUncertainty = document.getElementById('btn-uncertainty') as HTMLButtonElement;
const btnVideoAudio = document.getElementById('btn-video-audio') as HTMLButtonElement;
const btnCollapseSensor = document.getElementById('btn-collapse-sensor') as HTMLButtonElement;
const sensorBody = document.getElementById('sensor-body') as HTMLElement;

const btnPlayPause = document.getElementById('btn-play-pause') as HTMLButtonElement;
const btnStepBack = document.getElementById('btn-step-back') as HTMLButtonElement;
const btnStepFwd = document.getElementById('btn-step-fwd') as HTMLButtonElement;
const timelineSlider = document.getElementById('timeline-slider') as HTMLInputElement;
const timelineReadout = document.getElementById('timeline-readout') as HTMLOutputElement;
const timelineStatus = document.getElementById('timeline-epistemic-status') as HTMLElement;
const epistemicRibbon = document.getElementById('epistemic-ribbon') as HTMLElement;
const keyframeTicks = document.getElementById('keyframe-ticks') as HTMLElement;

const hudSceneTitle = document.getElementById('hud-scene-title') as HTMLElement;
const hudGeomStats = document.getElementById('hud-geom-stats') as HTMLElement;
const hudShotPill = document.getElementById('hud-shot-pill') as HTMLElement;
const hudShot = document.getElementById('hud-shot') as HTMLElement;

const entityInspectorEl = document.getElementById('entity-inspector-content') as HTMLElement;
const sceneGraphEl = document.getElementById('scene-graph-content') as HTMLElement;
const epistemicAuditEl = document.getElementById('epistemic-audit-content') as HTMLElement;
const manifestIrEl = document.getElementById('manifest-ir-content') as HTMLElement;

const importInput = document.getElementById('import-srm-input') as HTMLInputElement;
const btnExportSrm = document.getElementById('btn-export-srm') as HTMLButtonElement;
const btnExportGlb = document.getElementById('btn-export-glb') as HTMLButtonElement;

// Dynamic live readout elements inside the Entity Inspector (updated at 60fps without rebuilding DOM sliders)
let liveMatrixCells: HTMLElement[] = [];
let liveEntityStateBadge: HTMLElement | null = null;
let liveEntityConfEl: HTMLElement | null = null;
let liveEntitySigmaEl: HTMLElement | null = null;
let sceneGraphBadges = new Map<string, HTMLElement>();

const referenceFeed = new ReferenceFeed({
  canvasRgb: sensorCanvasRgb,
  canvasDepth: sensorCanvasDepth,
  canvasMasks: sensorCanvasMasks,
  videoRgb: sourceVideoRgb,
  videoDepth: sourceVideoDepth,
  videoMasks: sourceVideoMasks,
  syncBadgeEl: sensorSyncBadge,
  kfBadgeEl: sensorKfBadge,
});

const stage = new WorldStage(viewportHost, {
  onSelectEntity: (entityId) => {
    renderEntityInspector(entityId);
    renderEpistemicRibbon(entityId);
    updateSceneGraphSelection(entityId);
    renderManifestIrPreview(entityId);
  },
  onTimeTick: (time, states, stats) => {
    updateLiveTelemetry(time, states, stats);
  },
});
stage.attachReferenceFeed(referenceFeed);

function updateLiveTelemetry(
  time: number,
  states: Map<string, EvaluatedEntityState>,
  stats: StageStats,
): void {
  const manifest = stage.getManifest();
  if (!manifest) return;

  const dur = manifest.source_media.duration;
  timelineSlider.value = time.toFixed(2);
  syncRangeSlider(timelineSlider);
  timelineReadout.textContent = `${time.toFixed(2)}s / ${dur.toFixed(2)}s`;

  hudGeomStats.textContent = `${stats.totalTriangles.toLocaleString()} tris · ${stats.totalVertices.toLocaleString()} verts`;
  const shot = manifest.shots?.find(
    (candidate) => time >= candidate.start_time && time <= candidate.end_time,
  );
  hudShotPill.hidden = !shot;
  hudShot.textContent = shot ? `${shot.index + 1} / ${manifest.shots?.length ?? 0}` : '—';

  const selectedId = stage.getSelectedEntityId();
  const selState = selectedId ? states.get(selectedId) : undefined;

  if (selState) {
    timelineStatus.textContent = selState.epistemicState;
    timelineStatus.className = `status-badge status-${selState.epistemicState}`;
    timelineSlider.setAttribute(
      'aria-valuetext',
      `${time.toFixed(2)} seconds, ${selectedId} ${selState.epistemicState}`,
    );

    if (liveEntityStateBadge) {
      liveEntityStateBadge.textContent = selState.epistemicState;
      liveEntityStateBadge.className = `status-badge status-${selState.epistemicState}`;
    }
    if (liveEntityConfEl) {
      liveEntityConfEl.textContent = `${(selState.confidence * 100).toFixed(1)}%`;
    }
    if (liveEntitySigmaEl) {
      const [sx, sy, sz] = selState.positionSigma;
      liveEntitySigmaEl.textContent = `±(${sx.toFixed(2)}, ${sy.toFixed(2)}, ${sz.toFixed(2)}) m`;
    }
    if (liveMatrixCells.length === 16) {
      const e = selState.matrix.elements;
      // Three.js stores column-major; display standard row-major T_i(t) = [R | p; 0 | 1]
      const rowMajor = [
        e[0], e[4], e[8], e[12],
        e[1], e[5], e[9], e[13],
        e[2], e[6], e[10], e[14],
        e[3], e[7], e[11], e[15],
      ];
      for (let i = 0; i < 16; i++) {
        liveMatrixCells[i].textContent = rowMajor[i].toFixed(2);
      }
    }
  }

  // Update Scene Graph live status pills
  for (const [id, badge] of sceneGraphBadges.entries()) {
    const st = states.get(id);
    if (st) {
      badge.textContent = st.epistemicState === 'occluded_inferred' ? 'occluded' : st.epistemicState;
      badge.className = `status-badge status-${st.epistemicState}`;
    }
  }
}

function renderKeyframeTicks(manifest: SceneReconstructionManifest): void {
  keyframeTicks.innerHTML = '';
  const dur = manifest.source_media.duration;
  for (const kf of manifest.source_media.keyframes) {
    const tick = document.createElement('span');
    tick.className = 'kf-tick';
    tick.style.insetInlineStart = `${(kf / dur) * 100}%`;
    keyframeTicks.appendChild(tick);
  }
  for (const cut of manifest.source_media.scene_cuts ?? []) {
    const tick = document.createElement('span');
    tick.className = 'cut-tick';
    tick.title = `Shot cut @ ${cut.toFixed(2)}s`;
    tick.style.insetInlineStart = `${(cut / dur) * 100}%`;
    keyframeTicks.appendChild(tick);
  }
}

function renderEpistemicRibbon(entityId: string | null): void {
  epistemicRibbon.innerHTML = '';
  const manifest = stage.getManifest();
  if (!manifest) return;
  const entity =
    manifest.entities.find((e) => e.id === entityId) ??
    manifest.entities.find((e) => !e.is_static) ??
    manifest.entities[0];
  if (!entity) return;

  const track = entity.transform_track;
  if (track.length <= 1) {
    const seg = document.createElement('div');
    seg.className = 'ribbon-seg';
    seg.style.flex = '1';
    seg.style.backgroundColor = 'var(--ep-observed)';
    epistemicRibbon.appendChild(seg);
    return;
  }

  const dur = manifest.source_media.duration;
  for (let i = 0; i < track.length - 1; i++) {
    const dt = track[i + 1].time - track[i].time;
    const st = track[i + 1].epistemic_state;
    const seg = document.createElement('div');
    seg.className = 'ribbon-seg';
    seg.style.flex = `${Math.max(0.001, dt / dur)}`;
    const colorMap: Record<string, string> = {
      observed: 'var(--ep-observed)',
      interpolated: 'var(--ep-interpolated)',
      occluded_inferred: 'var(--ep-occluded)',
      unobserved: 'var(--ep-unobserved)',
    };
    seg.style.backgroundColor = colorMap[st] ?? 'var(--ep-observed)';
    epistemicRibbon.appendChild(seg);
  }
}

function inferParamRange(key: string, val: number): { min: number; max: number; step: number } {
  const lower = key.toLowerCase();
  if (lower.includes('count') || lower.includes('bays') || lower.includes('clusters')) {
    return { min: 0, max: Math.max(10, Math.round(val * 2.5)), step: 1 };
  }
  if (lower.includes('tilt') || lower.includes('ratio')) {
    return { min: 0, max: 1.0, step: 0.02 };
  }
  const baseMax = Math.max(0.5, Number((val * 2.2).toFixed(2)));
  const baseMin = Math.max(0.03, Number((val * 0.25).toFixed(2)));
  return { min: baseMin, max: baseMax, step: val > 3 ? 0.1 : 0.02 };
}

function renderEntityInspector(entityId: string | null): void {
  liveMatrixCells = [];
  liveEntityStateBadge = null;
  liveEntityConfEl = null;
  liveEntitySigmaEl = null;

  const manifest = stage.getManifest();
  if (!manifest || !entityId) {
    entityInspectorEl.innerHTML = `<div class="insp-card"><h2>No Entity Selected</h2><p>Select any object in the 3D viewport or Scene Graph tab to inspect its reconstruction provenance and procedural parameters.</p></div>`;
    return;
  }

  const entity = manifest.entities.find((e) => e.id === entityId);
  if (!entity) return;

  const lodOverride = stage.getEntityLodOverride(entity.id);

  const regionsHtml =
    entity.evidence.uncertainty_regions.length === 0
      ? `<p style="margin:0;color:var(--text-muted);font-size:11.5px;">No dynamic occlusion or frustum-exit gaps recorded.</p>`
      : entity.evidence.uncertainty_regions
          .map((reg) => {
            const midT = ((reg.time_range[0] + reg.time_range[1]) * 0.5).toFixed(2);
            return `
            <div style="border-block-start:1px solid var(--border-subtle);padding-block-start:0.45rem;display:flex;flex-direction:column;gap:0.3rem;">
              <div style="display:flex;align-items:center;justify-content:space-between;gap:0.4rem;">
                <strong style="font-size:11.5px;">${escapeHtml(reg.reason)}</strong>
                <button type="button" class="chip-btn jump-time-btn" data-jump-time="${midT}">
                  t=${reg.time_range[0].toFixed(1)}s–${reg.time_range[1].toFixed(1)}s
                </button>
              </div>
              <span style="font-size:11.5px;color:var(--text-muted);">${escapeHtml(reg.description)}</span>
            </div>`;
          })
          .join('');

  entityInspectorEl.innerHTML = `
    <div class="insp-card">
      <div style="display:flex;align-items:center;justify-content:space-between;gap:0.5rem;">
        <h2>${escapeHtml(entity.name)}</h2>
        <button type="button" id="btn-focus-entity" class="chip-btn">Focus 3D</button>
      </div>
      <div class="kv-grid">
        <span class="kv-key">Track ID</span>
        <span class="kv-val">${escapeHtml(entity.id)}</span>
        <span class="kv-key">Scene Layer</span>
        <span class="kv-val">WORLD / ${escapeHtml(entity.layer.toUpperCase())}</span>
        <span class="kv-key">Category</span>
        <span class="kv-val">${escapeHtml(entity.category)}</span>
        <span class="kv-key">Generator</span>
        <span class="kv-val">${escapeHtml(entity.representations.procedural.generator)}</span>
      </div>
      <div class="control-pair" style="justify-content:space-between;margin-block-start:0.2rem;">
        <label for="entity-lod-override">Entity LOD Override</label>
        <select id="entity-lod-override" class="compact-select">
          <option value="INHERIT" ${!lodOverride ? 'selected' : ''}>Inherit Global (${stage.getGlobalLod()})</option>
          <option value="POINTS" ${lodOverride === 'POINTS' ? 'selected' : ''}>Points Cloud</option>
          <option value="L0" ${lodOverride === 'L0' ? 'selected' : ''}>L0 · Bounds</option>
          <option value="L1" ${lodOverride === 'L1' ? 'selected' : ''}>L1 · Primitives</option>
          <option value="L2" ${lodOverride === 'L2' ? 'selected' : ''}>L2 · Procedural</option>
          <option value="L3" ${lodOverride === 'L3' ? 'selected' : ''}>L3 · Dense Mesh</option>
          <option value="L4" ${lodOverride === 'L4' ? 'selected' : ''}>L4 · Hybrid Skinned</option>
        </select>
      </div>
    </div>

    <div class="insp-card">
      <h3>Temporal State T<sub>i</sub>(t)</h3>
      <div class="kv-grid">
        <span class="kv-key">Epistemic State</span>
        <span class="kv-val"><span id="insp-live-state" class="status-badge status-observed">observed</span></span>
        <span class="kv-key">Instant Confidence</span>
        <span class="kv-val" id="insp-live-conf">—</span>
        <span class="kv-key">Positional 1σ</span>
        <span class="kv-val" id="insp-live-sigma">—</span>
      </div>
      <div class="matrix-grid" id="insp-live-matrix" aria-label="4 by 4 transformation matrix">
        ${Array.from({ length: 16 }, () => `<span>0.00</span>`).join('')}
      </div>
    </div>

    <div class="insp-card" id="procedural-params-card">
      <h3>Procedural Geometry &amp; Material</h3>
      <div class="control-pair" style="justify-content:space-between;">
        <label for="insp-mat-color">Albedo Color</label>
        <input type="color" id="insp-mat-color" value="${escapeHtml(entity.material.base_color)}" />
      </div>
      <div class="param-row">
        <div class="param-header">
          <label for="insp-mat-rough">Roughness</label>
          <span class="param-val" id="val-mat-rough">${entity.material.roughness.toFixed(2)}</span>
        </div>
        <input type="range" id="insp-mat-rough" min="0" max="1" step="0.02" value="${entity.material.roughness}" />
      </div>
      <div id="dynamic-param-controls" style="display:flex;flex-direction:column;gap:0.45rem;"></div>
    </div>

    <div class="insp-card">
      <h3>Epistemic Evidence &amp; Provenance</h3>
      <div class="kv-grid">
        <span class="kv-key">Primary Basis</span>
        <span class="kv-val">${escapeHtml(entity.evidence.primary_basis)}</span>
        <span class="kv-key">Observed Surface</span>
        <span class="kv-val">${(entity.evidence.observed_coverage * 100).toFixed(0)}%</span>
        <span class="kv-key">Mean Confidence</span>
        <span class="kv-val">${(entity.evidence.overall_confidence * 100).toFixed(1)}%</span>
        <span class="kv-key">Models</span>
        <span class="kv-val">${escapeHtml(entity.evidence.source_models.join(', '))}</span>
      </div>
      <p style="margin:0;font-size:11.5px;color:var(--text-muted);">${escapeHtml(entity.evidence.notes)}</p>
      ${regionsHtml}
    </div>
  `;

  liveEntityStateBadge = document.getElementById('insp-live-state');
  liveEntityConfEl = document.getElementById('insp-live-conf');
  liveEntitySigmaEl = document.getElementById('insp-live-sigma');
  const matGrid = document.getElementById('insp-live-matrix');
  if (matGrid) {
    liveMatrixCells = Array.from(matGrid.querySelectorAll('span'));
  }

  document.getElementById('btn-focus-entity')?.addEventListener('click', () => {
    stage.focusEntity(entity.id);
    btnCamMode.setAttribute('aria-pressed', 'false');
  });

  const lodOverrideEl = document.getElementById('entity-lod-override') as HTMLSelectElement;
  lodOverrideEl?.addEventListener('change', () => {
    const v = lodOverrideEl.value;
    stage.setEntityLodOverride(entity.id, v === 'INHERIT' ? undefined : (v as LodLevel));
  });

  const colorInput = document.getElementById('insp-mat-color') as HTMLInputElement;
  colorInput?.addEventListener('input', () => {
    entity.material.base_color = colorInput.value;
    stage.rebuildEntity(entity.id);
    renderManifestIrPreview(entity.id);
  });

  const roughSlider = document.getElementById('insp-mat-rough') as HTMLInputElement;
  const roughVal = document.getElementById('val-mat-rough') as HTMLElement;
  if (roughSlider) {
    syncRangeSlider(roughSlider);
    roughSlider.addEventListener('input', () => {
      syncRangeSlider(roughSlider);
      const val = Number(roughSlider.value);
      entity.material.roughness = val;
      if (roughVal) roughVal.textContent = val.toFixed(2);
      stage.rebuildEntity(entity.id);
      renderManifestIrPreview(entity.id);
    });
  }

  // Build dynamic procedural parameter sliders
  const paramHost = document.getElementById('dynamic-param-controls');
  if (paramHost) {
    const params = entity.representations.procedural.parameters;
    for (const [key, rawVal] of Object.entries(params)) {
      if (typeof rawVal === 'number') {
        const { min, max, step } = inferParamRange(key, rawVal);
        const inputId = `param-${entity.id}-${key}`;
        const row = document.createElement('div');
        row.className = 'param-row';
        row.innerHTML = `
          <div class="param-header">
            <label for="${escapeHtml(inputId)}">${escapeHtml(key)}</label>
            <span class="param-val">${rawVal}</span>
          </div>
          <input type="range" id="${escapeHtml(inputId)}" min="${min}" max="${max}" step="${step}" value="${rawVal}" />
        `;
        const slider = row.querySelector('input') as HTMLInputElement;
        const readout = row.querySelector('.param-val') as HTMLElement;
        syncRangeSlider(slider);
        slider.addEventListener('input', () => {
          syncRangeSlider(slider);
          const num = Number(slider.value);
          params[key] = num;
          // Keep AABB bounds aligned when editing canonical width/height/depth/length
          if (key === 'width') entity.bounds.width = num;
          if (key === 'height') entity.bounds.height = num;
          if (key === 'depth' || key === 'length') entity.bounds.depth = num;
          if (key === 'canopyRadius') {
            entity.bounds.width = num * 2;
            entity.bounds.depth = num * 2;
          }
          readout.textContent = step >= 1 ? String(Math.round(num)) : num.toFixed(2);
          stage.rebuildEntity(entity.id);
          renderManifestIrPreview(entity.id);
        });
        paramHost.appendChild(row);
      }
    }
  }

  bindJumpTimeButtons(entityInspectorEl);
  stage.evaluateAtCurrentTime();
}

function bindJumpTimeButtons(container: HTMLElement): void {
  for (const btn of container.querySelectorAll<HTMLButtonElement>('.jump-time-btn')) {
    btn.addEventListener('click', () => {
      const t = Number(btn.dataset.jumpTime ?? '0');
      stage.setPlaying(false);
      btnPlayPause.textContent = 'Play';
      btnPlayPause.setAttribute('aria-pressed', 'false');
      stage.setTime(t);
      announcePolite(`Jumped timeline to ${t.toFixed(2)} seconds`);
    });
  }
}

function renderSceneGraph(manifest: SceneReconstructionManifest): void {
  sceneGraphBadges.clear();
  const envEntities = manifest.entities.filter((e) => e.layer === 'environment');
  const objEntities = manifest.entities.filter((e) => e.layer === 'objects');

  const renderGroup = (title: string, items: ReconstructedEntity[]): string => `
    <div class="insp-card">
      <h2 class="tree-group-title">${escapeHtml(title)}</h2>
      <ul class="entity-list" role="list">
        ${items
          .map(
            (e) => `
          <li>
            <button type="button" class="entity-item-btn" data-entity-id="${escapeHtml(e.id)}" aria-current="${e.id === stage.getSelectedEntityId() ? 'true' : 'false'}">
              <span>${escapeHtml(e.name)}</span>
              <span class="entity-meta"><span id="sg-badge-${escapeHtml(e.id)}" class="status-badge status-observed">observed</span></span>
            </button>
          </li>`,
          )
          .join('')}
      </ul>
    </div>
  `;

  sceneGraphEl.innerHTML =
    renderGroup('WORLD / ENVIRONMENT (Persistent Static)', envEntities) +
    renderGroup('WORLD / OBJECTS (Tracked Entities)', objEntities);

  for (const e of manifest.entities) {
    const badge = document.getElementById(`sg-badge-${e.id}`);
    if (badge) sceneGraphBadges.set(e.id, badge);
  }

  for (const btn of sceneGraphEl.querySelectorAll<HTMLButtonElement>('.entity-item-btn')) {
    btn.addEventListener('click', () => {
      const eid = btn.dataset.entityId ?? null;
      stage.setSelectedEntity(eid);
    });
  }
}

function updateSceneGraphSelection(entityId: string | null): void {
  for (const btn of sceneGraphEl.querySelectorAll<HTMLButtonElement>('.entity-item-btn')) {
    btn.setAttribute('aria-current', btn.dataset.entityId === entityId ? 'true' : 'false');
  }
}

function renderEpistemicAudit(manifest: SceneReconstructionManifest): void {
  const allRegions = manifest.entities.flatMap((e) =>
    e.evidence.uncertainty_regions.map((r) => ({ entity: e, region: r })),
  );

  epistemicAuditEl.innerHTML = `
    <div class="insp-card">
      <h2>Compiler Provenance &amp; Metric Frame</h2>
      <div class="kv-grid">
        <span class="kv-key">Pipeline</span>
        <span class="kv-val">${escapeHtml(manifest.compiler_provenance.pipeline_version)}</span>
        <span class="kv-key">Coordinate Frame</span>
        <span class="kv-val">${escapeHtml(manifest.coordinate_system.frame)} (+${escapeHtml(manifest.coordinate_system.up_axis)} up, ${escapeHtml(manifest.coordinate_system.unit)})</span>
        <span class="kv-key">Scale Calibration</span>
        <span class="kv-val">${escapeHtml(manifest.coordinate_system.scale_source)}</span>
        <span class="kv-key">Keyframes</span>
        <span class="kv-val">${manifest.source_media.keyframes.length} / ${Math.round(manifest.source_media.duration * manifest.source_media.fps)} frames</span>
      </div>
      <ul class="entity-list" role="list" style="margin-block-start:0.35rem;">
        ${manifest.compiler_provenance.models
          .map(
            (m) => `
          <li style="display:flex;justify-content:space-between;font-size:11.5px;padding-block:0.15rem;">
            <span style="color:var(--text-muted);">${escapeHtml(m.role)}</span>
            <strong style="font-family:ui-monospace,monospace;">${escapeHtml(m.name)} (${escapeHtml(m.version)})</strong>
          </li>`,
          )
          .join('')}
      </ul>
    </div>

    <div class="insp-card">
      <h2>Uncertainty &amp; Occlusion Ledger (${allRegions.length})</h2>
      <p style="margin:0;font-size:11.5px;color:var(--text-muted);">
        Visual plausibility ≠ epistemic accuracy. Click any interval below to scrub directly to the unobserved/occluded region.
      </p>
      ${allRegions
        .map(({ entity, region }) => {
          const midT = ((region.time_range[0] + region.time_range[1]) * 0.5).toFixed(2);
          return `
          <div style="border-block-start:1px solid var(--border-subtle);padding-block-start:0.5rem;display:flex;flex-direction:column;gap:0.28rem;">
            <div style="display:flex;align-items:center;justify-content:space-between;gap:0.4rem;">
              <strong>${escapeHtml(entity.id)} · ${escapeHtml(region.reason)}</strong>
              <button type="button" class="chip-btn jump-time-btn" data-jump-time="${midT}" data-select-entity="${escapeHtml(entity.id)}">
                ${region.time_range[0].toFixed(1)}s–${region.time_range[1].toFixed(1)}s
              </button>
            </div>
            <span style="font-size:11.5px;color:var(--text-muted);">${escapeHtml(region.description)}</span>
          </div>`;
        })
        .join('')}
    </div>
  `;

  for (const btn of epistemicAuditEl.querySelectorAll<HTMLButtonElement>('.jump-time-btn')) {
    btn.addEventListener('click', () => {
      const eid = btn.dataset.selectEntity;
      const t = Number(btn.dataset.jumpTime ?? '0');
      if (eid) stage.setSelectedEntity(eid);
      stage.setPlaying(false);
      btnPlayPause.textContent = 'Play';
      btnPlayPause.setAttribute('aria-pressed', 'false');
      stage.setTime(t);
    });
  }
}

function renderManifestIrPreview(selectedEntityId: string | null): void {
  const manifest = stage.getManifest();
  if (!manifest) return;
  const selected = manifest.entities.find((e) => e.id === selectedEntityId);
  const compactRepresentations = selected
    ? {
        preferred_lod: selected.representations.preferred_lod,
        procedural: selected.representations.procedural,
        point_cloud: {
          point_count: selected.representations.point_cloud.point_count,
          sampling_seed: selected.representations.point_cloud.sampling_seed,
          inline_samples: selected.representations.point_cloud.inline_samples
            ? `[${selected.representations.point_cloud.inline_samples.length} observed RGB 3D points]`
            : undefined,
        },
        reconstructed_mesh: selected.representations.reconstructed_mesh
          ? {
              vertices: `[${selected.representations.reconstructed_mesh.vertices.length} vertices]`,
              faces: `[${selected.representations.reconstructed_mesh.faces.length} triangles]`,
              uvs: selected.representations.reconstructed_mesh.uvs
                ? `[${selected.representations.reconstructed_mesh.uvs.length} UV coords]`
                : undefined,
              texture_uri: selected.representations.reconstructed_mesh.texture_uri,
              skinned_to_keypoints: Boolean(
                selected.representations.reconstructed_mesh.ref_keypoints_3d,
              ),
            }
          : undefined,
        hybrid_mesh: selected.representations.hybrid_mesh
          ? {
              vertices: `[${selected.representations.hybrid_mesh.vertices.length} vertices]`,
              faces: `[${selected.representations.hybrid_mesh.faces.length} triangles]`,
              uvs: selected.representations.hybrid_mesh.uvs
                ? `[${selected.representations.hybrid_mesh.uvs.length} UV coords]`
                : undefined,
              texture_uri: selected.representations.hybrid_mesh.texture_uri,
              skinning: selected.representations.hybrid_mesh.skin_indices
                ? '13-bone LBS'
                : 'static',
              projective_tex: selected.representations.hybrid_mesh.projective_tex,
            }
          : undefined,
      }
    : undefined;

  const compactTrack = selected
    ? selected.transform_track.slice(0, 2).map((s) => ({
        ...s,
        keypoints_3d: s.keypoints_3d ? `[${s.keypoints_3d.length} COCO 3D joints]` : undefined,
      }))
    : [];

  const excerpt = {
    schema_version: manifest.schema_version,
    scene_id: manifest.scene_id,
    source_media: {
      uri: manifest.source_media.uri,
      bg_plate_uri: manifest.source_media.bg_plate_uri,
      duration: manifest.source_media.duration,
      fps: manifest.source_media.fps,
      resolution: manifest.source_media.resolution,
    },
    coordinate_system: manifest.coordinate_system,
    selected_entity: selected
      ? {
          id: selected.id,
          name: selected.name,
          layer: selected.layer,
          category: selected.category,
          bounds: selected.bounds,
          material: selected.material,
          representations: compactRepresentations,
          evidence: selected.evidence,
          transform_track_preview: compactTrack,
          total_track_samples: selected.transform_track.length,
        }
      : null,
  };
  manifestIrEl.innerHTML = `
    <div class="insp-card">
      <h2>Canonical SRM v0.1 Intermediate Representation</h2>
      <p style="margin:0;font-size:11.5px;color:var(--text-muted);">
        Live contract decoupling perception models from Three.js rendering. Parametric edits in the Entity tab update this IR directly.
      </p>
      <pre class="code-dump">${escapeHtml(JSON.stringify(excerpt, null, 2))}</pre>
    </div>
  `;
}

async function fetchAndLoadSceneUrl(url: string): Promise<void> {
  const res = await fetch(url);
  const raw: unknown = await res.json();
  const parsed = parseSceneManifest(raw);
  applyLoadedManifest(parsed);
}

// Bind Topbar & Transport Controls
sceneSelect.addEventListener('change', async () => {
  await fetchAndLoadSceneUrl(sceneSelect.value);
  announcePolite(`Loaded scene ${sceneSelect.value}`);
});

lodSelect.addEventListener('change', () => {
  const lod = lodSelect.value as LodLevel;
  stage.setGlobalLod(lod);
  renderEntityInspector(stage.getSelectedEntityId());
  announcePolite(`Switched global abstraction to ${lod}`);
});

shadingSelect.addEventListener('change', () => {
  stage.setShadingMode(shadingSelect.value as ShadingMode);
});

occlusionSelect.addEventListener('change', () => {
  stage.setOcclusionPolicy(occlusionSelect.value as OcclusionPolicy);
});

btnVideoAudio.addEventListener('click', () => {
  const nextUnmuted = referenceFeed.getMuted();
  referenceFeed.setMuted(!nextUnmuted);
  btnVideoAudio.setAttribute('aria-pressed', String(nextUnmuted));
  btnVideoAudio.textContent = nextUnmuted ? 'Mute' : 'Unmute';
  btnVideoAudio.setAttribute(
    'aria-label',
    nextUnmuted ? 'Mute source video audio' : 'Unmute source video audio',
  );
});

btnCollapseSensor.addEventListener('click', () => {
  const expanded = btnCollapseSensor.getAttribute('aria-expanded') === 'true';
  const next = !expanded;
  btnCollapseSensor.setAttribute('aria-expanded', String(next));
  btnCollapseSensor.textContent = next ? '−' : '+';
  sensorBody.hidden = !next;
});

btnCamMode.addEventListener('click', () => {
  const pressed = btnCamMode.getAttribute('aria-pressed') === 'true';
  const next = !pressed;
  btnCamMode.setAttribute('aria-pressed', String(next));
  stage.setCameraViewMode(next ? 'source_pov' : 'free_orbit');
});

btnTrajectories.addEventListener('click', () => {
  const next = btnTrajectories.getAttribute('aria-pressed') !== 'true';
  btnTrajectories.setAttribute('aria-pressed', String(next));
  stage.setShowTrajectories(next);
});

btnUncertainty.addEventListener('click', () => {
  const next = btnUncertainty.getAttribute('aria-pressed') !== 'true';
  btnUncertainty.setAttribute('aria-pressed', String(next));
  stage.setShowUncertainty(next);
});

btnPlayPause.addEventListener('click', () => {
  const next = !stage.getPlaying();
  stage.setPlaying(next);
  btnPlayPause.textContent = next ? 'Pause' : 'Play';
  btnPlayPause.setAttribute('aria-pressed', String(next));
});

speedSelect.addEventListener('change', () => {
  stage.setPlaybackSpeed(Number(speedSelect.value));
});

timelineSlider.addEventListener('input', () => {
  syncRangeSlider(timelineSlider);
  stage.setPlaying(false);
  btnPlayPause.textContent = 'Play';
  btnPlayPause.setAttribute('aria-pressed', 'false');
  stage.setTime(Number(timelineSlider.value));
});

btnStepBack.addEventListener('click', () => {
  const manifest = stage.getManifest();
  if (!manifest) return;
  const cur = stage.getTime();
  const prevKf =
    [...manifest.source_media.keyframes].reverse().find((t) => t < cur - 0.05) ?? 0;
  stage.setPlaying(false);
  btnPlayPause.textContent = 'Play';
  btnPlayPause.setAttribute('aria-pressed', 'false');
  stage.setTime(prevKf);
});

btnStepFwd.addEventListener('click', () => {
  const manifest = stage.getManifest();
  if (!manifest) return;
  const cur = stage.getTime();
  const nextKf =
    manifest.source_media.keyframes.find((t) => t > cur + 0.05) ??
    manifest.source_media.duration;
  stage.setPlaying(false);
  btnPlayPause.textContent = 'Play';
  btnPlayPause.setAttribute('aria-pressed', 'false');
  stage.setTime(nextKf);
});

// Load SRM JSON and/or Reference Video
importInput.addEventListener('change', async () => {
  const files = Array.from(importInput.files ?? []);
  for (const file of files) {
    if (file.name.endsWith('.json')) {
      try {
        const text = await file.text();
        const parsed = parseSceneManifest(JSON.parse(text));
        applyLoadedManifest(parsed);
        announcePolite(`Loaded manifest ${parsed.scene_id}`);
      } catch (err) {
        alert(`Invalid SRM v0.1 manifest: ${(err as Error).message}`);
      }
    } else if (/\.(mp4|webm|mov)$/i.test(file.name)) {
      const url = URL.createObjectURL(file);
      referenceFeed.attachVideoFile(url);
      btnVideoAudio.hidden = false;
      announcePolite(`Attached reference video ${file.name}`);
    }
  }
  importInput.value = '';
});

btnExportSrm.addEventListener('click', () => {
  const manifest = stage.getManifest();
  if (!manifest) return;
  const blob = new Blob([JSON.stringify(manifest, null, 2)], {
    type: 'application/json',
  });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `${manifest.scene_id}.srm.json`;
  a.click();
  URL.revokeObjectURL(url);
});

btnExportGlb.addEventListener('click', async () => {
  const manifest = stage.getManifest();
  if (!manifest) return;
  btnExportGlb.disabled = true;
  btnExportGlb.textContent = 'Exporting…';
  try {
    const glbBlob = await stage.exportGLB();
    const url = URL.createObjectURL(glbBlob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${manifest.scene_id}_${stage.getGlobalLod()}.glb`;
    a.click();
    URL.revokeObjectURL(url);
    announcePolite('Exported GLB binary scene');
  } finally {
    btnExportGlb.disabled = false;
    btnExportGlb.textContent = 'Export GLB';
  }
});

function applyLoadedManifest(manifest: SceneReconstructionManifest): void {
  hudSceneTitle.textContent = manifest.scene_id;
  document.title = `${manifest.title} | Visual-to-World Compiler`;
  timelineSlider.max = String(manifest.source_media.duration);
  syncRangeSlider(timelineSlider);

  const hasSourceVideo = Boolean(manifest.source_media.uri);
  const hasObservedHumanoidSurface = manifest.entities.some(
    (entity) =>
      entity.category === 'humanoid' &&
      Boolean(entity.representations.reconstructed_mesh),
  );
  const hasHybrid = manifest.entities.some((e) => Boolean(e.representations.hybrid_mesh));
  const preferredDefaultLod: LodLevel = hasHybrid
    ? 'L4'
    : hasObservedHumanoidSurface
      ? 'L3'
      : 'L2';
  lodSelect.value = preferredDefaultLod;
  stage.setGlobalLodQuiet(preferredDefaultLod);

  renderKeyframeTicks(manifest);
  renderSceneGraph(manifest);
  renderEpistemicAudit(manifest);
  stage.loadManifest(manifest);
  stage.setCameraViewMode(hasSourceVideo ? 'source_pov' : 'free_orbit');
  btnCamMode.setAttribute('aria-pressed', String(hasSourceVideo));
  stage.setShowTrajectories(!hasSourceVideo);
  btnTrajectories.setAttribute('aria-pressed', String(!hasSourceVideo));
  stage.setShowUncertainty(!hasSourceVideo);
  btnUncertainty.setAttribute('aria-pressed', String(!hasSourceVideo));
  const defaultOcclusionPolicy: OcclusionPolicy = hasSourceVideo
    ? 'strict_observed_only'
    : 'hypothesis_with_uncertainty';
  occlusionSelect.value = defaultOcclusionPolicy;
  stage.setOcclusionPolicy(defaultOcclusionPolicy);
  btnVideoAudio.hidden = !referenceFeed.hasVideo();
  referenceFeed.setMuted(true);
  btnVideoAudio.setAttribute('aria-pressed', 'false');
  btnVideoAudio.textContent = 'Unmute';
  btnVideoAudio.setAttribute('aria-label', 'Unmute source video audio');
  renderEpistemicRibbon(stage.getSelectedEntityId());
}

// Initial bootstrap: probe locally compiled video scenes, hide missing ones, and prefer the newest available
syncRangeSlider(timelineSlider);
const localClipUrls = [
  '/scenes/lotr_they_stole_it.srm.json',
  '/scenes/lotr_worth_fighting_for.srm.json',
  '/scenes/lotr_man_flesh.srm.json',
];
let preferredUrl = '/scenes/atrium_walkthrough.srm.json';
for (const clipUrl of localClipUrls) {
  try {
    const probe = await fetch(clipUrl, { method: 'HEAD' });
    const isJson = probe.ok && (probe.headers.get('content-type') ?? '').includes('json');
    if (isJson) {
      if (preferredUrl === '/scenes/atrium_walkthrough.srm.json') {
        preferredUrl = clipUrl;
      }
    } else {
      const opt = sceneSelect.querySelector<HTMLOptionElement>(`option[value="${clipUrl}"]`);
      if (opt) opt.hidden = true;
    }
  } catch {
    const opt = sceneSelect.querySelector<HTMLOptionElement>(`option[value="${clipUrl}"]`);
    if (opt) opt.hidden = true;
  }
}
sceneSelect.value = preferredUrl;
await fetchAndLoadSceneUrl(sceneSelect.value);
