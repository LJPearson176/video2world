# video2world

**Pixels → Structured Observations → Spatial-Temporal Graph (SRM v0.1) → Procedural Geometry → Interactive Three.js Simulation**

`video2world` is a Universal Visual-to-World Compiler. It decouples visual perception models (`Depth Anything V2`, `Keypoint R-CNN`, with `SAM 2`, `MonST3R`, `TAPNext++`, `DINOv2` as planned replacements) from 3D polygon synthesis via a canonical **Scene Reconstruction Manifest (`SRM v0.1`)** intermediate representation. Rather than forcing raw pixel observations into disconnected per-frame triangle soups, it compiles persistent world entities, multi-level procedural and hybrid geometry (`Points` · `L0`–`L4`), and explicit epistemic uncertainty intervals.

The original design prompt is preserved in [origin_prompt.md](origin_prompt.md).

## Quickstart

```bash
npm install

# 1. Re-compile the synthetic benchmark SRM manifest (Python, no ML deps)
npm run compile:demo

# 2. Launch the interactive Three.js compiler workbench
npm run dev

# 3. Typecheck and build production bundle
npm run build

# 4. Compile your own video (needs ffmpeg, torch, torchvision, transformers,
#    and the Depth-Anything-V2-Small-hf weights in the local HF cache)
npm run ingest -- /path/to/clip.mp4 --scene-id my_clip --out public/scenes/my_clip.srm.json
```

> Source footage and scenes derived from it are intentionally not committed (see `.gitignore`). Add your own scene to the `Scene` dropdown in `index.html` after ingesting.


## Architecture & Directory Structure

| Subsystem | Path | Responsibility |
| --- | --- | --- |
| **Canonical IR Schema** | `schema/srm.v0.1.schema.json`, `src/schema/srm.ts` | JSON Schema (Draft 2020-12) + TypeScript/Zod runtime validator for metric coordinates, camera intrinsics/extrinsics, multi-LOD representations (`Points`, `L0`–`L4`), and epistemic provenance. |
| **Layer B Observations** | `compiler/v2w_compiler/observations.py` | `FrameObservation`, `CameraObservation`, and `TrackedObjectObservation` contracts isolating CV models from mesh generation. |
| **Layer C/D Temporal Compiler** | `compiler/v2w_compiler/manifest.py`, `src/timeline/evaluator.ts` | Compiles frame observations into persistent world tracks $T_i(t) \in SE(3)$, automatically detecting foreground occlusions and frustum exits and synthesizing Brownian-bridge positional uncertainty ($\sigma_{xyz}(t)$). |
| **Layer E Procedural & Hybrid Generators** | `src/generators/` | Live abstraction switching across **Observed Point Clouds**, **L0 Bounding Boxes**, **L1 Primitives**, **L2 Silhouette-Profiled Procedural Geometry**, **L3 Spike-Free Dense Reconstructed Meshes**, and **L4 Hybrid Skinned & Camera-Projected Meshes** (watertight 360° 13-bone LBS anatomy sculpted by Depth Anything V2 front relief + live video / inpainted background-plate projection). |
| **Layer F Three.js Workbench** | `src/viewer/WorldStage.ts`, `src/viewer/ReferenceFeed.ts`, `src/main.ts` | Synchronized 3-window Layer B perception stack (`RGB + Pose / SAM`, `Depth Anything V2`, `SAM 2 Instance Masks`), orbit vs. source-camera POV, live parametric editing, epistemic audit ledger, and binary `.glb` export. |

## Epistemic Reconstruction Principles

1. **Observed vs. Inferred Separation**: Every `TransformSample` carries an explicit `epistemic_state` (`observed` | `interpolated` | `occluded_inferred` | `unobserved`), instantaneous `confidence`, and 3D positional uncertainty `position_sigma_m`.
2. **Occlusion Integrity**: In the built-in benchmark (`atrium_walkthrough_001`), `person_001` passes behind `pillar_001` ($t \in [6.4\text{s}, 9.6\text{s}]$). Toggle between **Hypothesis + 2σ Envelope** (wireframe Brownian bridge + expanding covariance ellipsoid) and **Strict Observed Only** (holding last-known observed anchor without fabricating unobserved motion).
