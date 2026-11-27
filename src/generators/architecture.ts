import * as THREE from 'three';
import type { ReconstructedEntity } from '../schema/srm';
import { mulberry32 } from './evidence';
import {
  boolParam,
  createEntityMaterial,
  type GeneratorBuildOptions,
  numParam,
} from './types';

export function buildProceduralGround(
  entity: ReconstructedEntity,
  opts: GeneratorBuildOptions,
): THREE.Group {
  const group = new THREE.Group();
  const params = entity.representations.procedural.parameters;
  const width = numParam(params, 'width', entity.bounds.width);
  const depth = numParam(params, 'depth', entity.bounds.depth);
  const thickness = numParam(params, 'thickness', entity.bounds.height);
  const tileGrid = Math.max(0.75, numParam(params, 'tileGrid', 1.5));

  const mainMat = createEntityMaterial(entity, 1.0);
  const segX = opts.lod === 'L3' ? 24 : 1;
  const segZ = opts.lod === 'L3' ? 18 : 1;
  const slab = new THREE.Mesh(
    new THREE.BoxGeometry(width, thickness, depth, segX, 1, segZ),
    mainMat,
  );
  slab.position.y = thickness * 0.5;
  slab.receiveShadow = true;
  group.add(slab);

  if (opts.lod === 'L2' || opts.lod === 'L3') {
    const trimMat = createEntityMaterial(entity, 0.82);
    const cols = Math.min(18, Math.max(2, Math.round(width / tileGrid)));
    const rows = Math.min(16, Math.max(2, Math.round(depth / tileGrid)));
    const seamHeight = 0.004;

    for (let i = 1; i < cols; i++) {
      const x = -width * 0.5 + (i * width) / cols;
      const seam = new THREE.Mesh(new THREE.BoxGeometry(0.025, seamHeight, depth), trimMat);
      seam.position.set(x, thickness + seamHeight * 0.5, 0);
      seam.receiveShadow = true;
      group.add(seam);
    }
    for (let j = 1; j < rows; j++) {
      const z = -depth * 0.5 + (j * depth) / rows;
      const seam = new THREE.Mesh(new THREE.BoxGeometry(width, seamHeight, 0.025), trimMat);
      seam.position.set(0, thickness + seamHeight * 0.5, z);
      seam.receiveShadow = true;
      group.add(seam);
    }

    if (opts.lod === 'L3') {
      const curbMat = createEntityMaterial(entity, 1.12);
      const curbW = 0.16;
      const curbH = 0.04;
      const northCurb = new THREE.Mesh(
        new THREE.BoxGeometry(width, curbH, curbW),
        curbMat,
      );
      northCurb.position.set(0, thickness + curbH * 0.5, -depth * 0.5 + curbW * 0.5);
      northCurb.receiveShadow = true;
      group.add(northCurb);

      const southCurb = northCurb.clone();
      southCurb.position.z = depth * 0.5 - curbW * 0.5;
      group.add(southCurb);
    }
  }

  return group;
}

export function buildProceduralTerrain(
  entity: ReconstructedEntity,
  opts: GeneratorBuildOptions,
): THREE.Group {
  const group = new THREE.Group();
  const params = entity.representations.procedural.parameters;
  const width = numParam(params, 'width', entity.bounds.width);
  const height = numParam(params, 'height', entity.bounds.height);
  const depth = numParam(params, 'depth', entity.bounds.depth);
  const roughnessAmp = numParam(params, 'roughnessAmp', 0.12);
  const seed = Math.round(numParam(params, 'seed', 201));

  const mat = createEntityMaterial(entity, 1.0);
  mat.flatShading = true;

  if (opts.lod === 'L1') {
    const slab = new THREE.Mesh(new THREE.BoxGeometry(width, Math.max(0.08, height * 0.5), depth), mat);
    slab.position.y = Math.max(0.04, height * 0.25);
    slab.receiveShadow = true;
    group.add(slab);
    return group;
  }

  const segs = Math.max(6, Math.round(numParam(params, 'segments', opts.lod === 'L3' ? 28 : 16)));
  const geom = new THREE.PlaneGeometry(width, depth, segs, segs);
  geom.rotateX(-Math.PI * 0.5);

  const pos = geom.getAttribute('position');
  const rng = mulberry32(seed);
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const z = pos.getZ(i);
    const undulation =
      Math.sin(x * 0.9 + 0.4) * Math.cos(z * 0.7) * roughnessAmp +
      (rng() - 0.5) * roughnessAmp * 0.85;
    pos.setY(i, Math.max(0, height * 0.35 + undulation));
  }
  geom.computeVertexNormals();

  const terrain = new THREE.Mesh(geom, mat);
  terrain.receiveShadow = true;
  group.add(terrain);

  // Scatter procedural mossy stone slabs / pebbles across terrain
  const stoneMat = createEntityMaterial(entity, 0.78);
  stoneMat.flatShading = true;
  const stoneCount = opts.lod === 'L3' ? 12 : 6;
  for (let s = 0; s < stoneCount; s++) {
    const r = 0.12 + rng() * 0.22;
    const stone = new THREE.Mesh(new THREE.DodecahedronGeometry(r, 0), stoneMat);
    stone.position.set(
      (rng() - 0.5) * width * 0.78,
      height * 0.32,
      (rng() - 0.5) * depth * 0.78,
    );
    stone.scale.set(1.25, 0.42, 1.05);
    stone.rotation.y = rng() * Math.PI;
    stone.castShadow = true;
    stone.receiveShadow = true;
    group.add(stone);
  }

  return group;
}

export function buildProceduralCliff(
  entity: ReconstructedEntity,
  opts: GeneratorBuildOptions,
): THREE.Group {
  const group = new THREE.Group();
  const params = entity.representations.procedural.parameters;
  const width = numParam(params, 'width', entity.bounds.width);
  const height = numParam(params, 'height', entity.bounds.height);
  const depth = numParam(params, 'depth', entity.bounds.depth);
  const cragginess = numParam(params, 'cragginess', 0.24);
  const strataLayers = Math.max(2, Math.round(numParam(params, 'strataLayers', 5)));
  const seed = Math.round(numParam(params, 'seed', 307));

  const rockMat = createEntityMaterial(entity, 1.0);
  rockMat.flatShading = true;

  if (opts.lod === 'L1') {
    const block = new THREE.Mesh(new THREE.BoxGeometry(width, height, depth), rockMat);
    block.position.y = height * 0.5;
    block.castShadow = true;
    block.receiveShadow = true;
    group.add(block);
    return group;
  }

  const rng = mulberry32(seed);
  // Build layered craggy stone strata blocks + displaced rock facets
  for (let layer = 0; layer < strataLayers; layer++) {
    const frac = layer / strataLayers;
    const layerH = (height / strataLayers) * 1.14;
    const taper = 1.0 - frac * 0.16;
    const blockW = width * taper * (0.86 + rng() * 0.22);
    const blockD = depth * taper * (0.84 + rng() * 0.22);

    const geom = new THREE.IcosahedronGeometry(0.5, opts.lod === 'L3' ? 2 : 1);
    const pos = geom.getAttribute('position');
    for (let i = 0; i < pos.count; i++) {
      const vx = pos.getX(i);
      const vy = pos.getY(i);
      const vz = pos.getZ(i);
      const jitter = 1.0 + (rng() - 0.5) * cragginess;
      pos.setXYZ(i, vx * blockW * jitter, vy * layerH * jitter, vz * blockD * jitter);
    }
    geom.computeVertexNormals();

    const shade = 0.86 + 0.22 * (layer % 2 === 0 ? 1 : 0.4);
    const tierMat = createEntityMaterial(entity, shade);
    tierMat.flatShading = true;
    const slab = new THREE.Mesh(geom, tierMat);
    slab.position.set(
      (rng() - 0.5) * width * 0.14,
      frac * height + layerH * 0.45,
      (rng() - 0.5) * depth * 0.14,
    );
    slab.castShadow = true;
    slab.receiveShadow = true;
    group.add(slab);
  }

  return group;
}

export function buildProceduralWall(
  entity: ReconstructedEntity,
  opts: GeneratorBuildOptions,
): THREE.Group {
  const group = new THREE.Group();
  const params = entity.representations.procedural.parameters;
  const width = numParam(params, 'width', entity.bounds.width);
  const height = numParam(params, 'height', entity.bounds.height);
  const thickness = numParam(params, 'thickness', entity.bounds.depth);
  const windowBays = Math.round(numParam(params, 'windowBays', 0));
  const sillHeight = numParam(params, 'sillHeight', 0.95);

  const wallMat = createEntityMaterial(entity, 1.0);
  const trimMat = createEntityMaterial(entity, 0.78);

  if (opts.lod === 'L1' || windowBays <= 0 || width < 2.2) {
    const segs = opts.lod === 'L3' ? 8 : 1;
    const body = new THREE.Mesh(
      new THREE.BoxGeometry(width, height, thickness, segs, segs, 2),
      wallMat,
    );
    body.position.y = height * 0.5;
    body.castShadow = true;
    body.receiveShadow = true;
    group.add(body);

    if (opts.lod !== 'L1') {
      const cap = new THREE.Mesh(
        new THREE.BoxGeometry(width + 0.06, 0.1, thickness + 0.06),
        trimMat,
      );
      cap.position.y = height - 0.05;
      cap.castShadow = true;
      group.add(cap);
    }
    return group;
  }

  const spandrelBottomH = Math.min(height * 0.4, sillHeight);
  const lintelH = 0.62;
  const openingH = Math.max(0.4, height - spandrelBottomH - lintelH);

  const baseWall = new THREE.Mesh(
    new THREE.BoxGeometry(width, spandrelBottomH, thickness),
    wallMat,
  );
  baseWall.position.y = spandrelBottomH * 0.5;
  baseWall.castShadow = true;
  baseWall.receiveShadow = true;
  group.add(baseWall);

  const topLintel = new THREE.Mesh(
    new THREE.BoxGeometry(width, lintelH, thickness),
    wallMat,
  );
  topLintel.position.y = height - lintelH * 0.5;
  topLintel.castShadow = true;
  topLintel.receiveShadow = true;
  group.add(topLintel);

  const pierCount = windowBays + 1;
  const pierW = Math.max(0.38, (width * 0.34) / pierCount);
  const totalOpeningSpan = width - pierCount * pierW;
  const bayW = totalOpeningSpan / windowBays;

  const glassMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#324b63'),
    roughness: 0.18,
    metalness: 0.55,
    transparent: true,
    opacity: 0.72,
  });
  glassMat.userData.baseColorHex = 0x324b63;

  let cursorX = -width * 0.5;
  for (let i = 0; i < pierCount; i++) {
    const pier = new THREE.Mesh(
      new THREE.BoxGeometry(pierW, openingH, thickness),
      wallMat,
    );
    pier.position.set(cursorX + pierW * 0.5, spandrelBottomH + openingH * 0.5, 0);
    pier.castShadow = true;
    pier.receiveShadow = true;
    group.add(pier);
    cursorX += pierW;

    if (i < windowBays) {
      const bayCenterX = cursorX + bayW * 0.5;
      const pane = new THREE.Mesh(
        new THREE.BoxGeometry(bayW, openingH, thickness * 0.22),
        glassMat,
      );
      pane.position.set(bayCenterX, spandrelBottomH + openingH * 0.5, 0);
      group.add(pane);

      const sill = new THREE.Mesh(
        new THREE.BoxGeometry(bayW + 0.06, 0.07, thickness + 0.1),
        trimMat,
      );
      sill.position.set(bayCenterX, spandrelBottomH + 0.02, 0);
      sill.castShadow = true;
      group.add(sill);

      if (opts.lod === 'L3') {
        const mullion = new THREE.Mesh(
          new THREE.BoxGeometry(0.05, openingH, thickness * 0.45),
          trimMat,
        );
        mullion.position.set(bayCenterX, spandrelBottomH + openingH * 0.5, 0);
        group.add(mullion);
      }
      cursorX += bayW;
    }
  }

  const coping = new THREE.Mesh(
    new THREE.BoxGeometry(width + 0.08, 0.1, thickness + 0.1),
    trimMat,
  );
  coping.position.y = height + 0.03;
  coping.castShadow = true;
  group.add(coping);

  return group;
}

export function buildProceduralPillar(
  entity: ReconstructedEntity,
  opts: GeneratorBuildOptions,
): THREE.Group {
  const group = new THREE.Group();
  const params = entity.representations.procedural.parameters;
  const width = numParam(params, 'width', entity.bounds.width);
  const height = numParam(params, 'height', entity.bounds.height);
  const depth = numParam(params, 'depth', entity.bounds.depth);
  const fluted = boolParam(params, 'fluted', false);

  const mainMat = createEntityMaterial(entity, 1.0);
  const trimMat = createEntityMaterial(entity, 0.84);

  if (opts.lod === 'L1') {
    const shaft = new THREE.Mesh(new THREE.BoxGeometry(width, height, depth), mainMat);
    shaft.position.y = height * 0.5;
    shaft.castShadow = true;
    shaft.receiveShadow = true;
    group.add(shaft);
    return group;
  }

  const plinthH = 0.22;
  const capH = 0.2;
  const shaftH = Math.max(0.4, height - plinthH - capH);

  const plinth = new THREE.Mesh(
    new THREE.BoxGeometry(width * 1.08, plinthH, depth * 1.08),
    trimMat,
  );
  plinth.position.y = plinthH * 0.5;
  plinth.castShadow = true;
  plinth.receiveShadow = true;
  group.add(plinth);

  const segs = opts.lod === 'L3' ? 6 : 1;
  const shaft = new THREE.Mesh(
    new THREE.BoxGeometry(width * 0.94, shaftH, depth * 0.94, segs, segs, segs),
    mainMat,
  );
  shaft.position.y = plinthH + shaftH * 0.5;
  shaft.castShadow = true;
  shaft.receiveShadow = true;
  group.add(shaft);

  if (fluted || opts.lod === 'L3') {
    const ribCount = opts.lod === 'L3' ? 4 : 2;
    for (let r = 0; r < ribCount; r++) {
      const u = (r / (ribCount - 1) - 0.5) * width * 0.65;
      const rib = new THREE.Mesh(
        new THREE.BoxGeometry(0.06, shaftH * 0.92, depth * 0.99),
        trimMat,
      );
      rib.position.set(u, plinthH + shaftH * 0.5, 0);
      rib.castShadow = true;
      group.add(rib);
    }
  }

  const capital = new THREE.Mesh(
    new THREE.BoxGeometry(width * 1.1, capH, depth * 1.1),
    trimMat,
  );
  capital.position.y = height - capH * 0.5;
  capital.castShadow = true;
  group.add(capital);

  return group;
}

export function buildProceduralBuilding(
  entity: ReconstructedEntity,
  opts: GeneratorBuildOptions,
): THREE.Group {
  const group = new THREE.Group();
  const { width, height, depth } = entity.bounds;
  const mat = createEntityMaterial(entity, 1.0);
  const seg = opts.lod === 'L3' ? 6 : 1;
  const mass = new THREE.Mesh(new THREE.BoxGeometry(width, height, depth, seg, seg, seg), mat);
  mass.position.y = height * 0.5;
  mass.castShadow = true;
  mass.receiveShadow = true;
  group.add(mass);
  return group;
}
