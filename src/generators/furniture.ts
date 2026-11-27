import * as THREE from 'three';
import type { ReconstructedEntity } from '../schema/srm';
import { mulberry32 } from './evidence';
import {
  createEntityMaterial,
  type GeneratorBuildOptions,
  numParam,
} from './types';

export function buildProceduralBoulder(
  entity: ReconstructedEntity,
  opts: GeneratorBuildOptions,
): THREE.Group {
  const group = new THREE.Group();
  const params = entity.representations.procedural.parameters;
  const width = numParam(params, 'width', entity.bounds.width);
  const height = numParam(params, 'height', entity.bounds.height);
  const depth = numParam(params, 'depth', entity.bounds.depth);
  const seed = Math.round(numParam(params, 'seed', 409));

  const mat = createEntityMaterial(entity, 1.0);
  mat.flatShading = true;

  if (opts.lod === 'L1') {
    const sphere = new THREE.Mesh(new THREE.DodecahedronGeometry(0.5, 0), mat);
    sphere.scale.set(width, height, depth);
    sphere.position.y = height * 0.5;
    sphere.castShadow = true;
    group.add(sphere);
    return group;
  }

  const rng = mulberry32(seed);
  const detail = Math.max(1, Math.round(numParam(params, 'facetDetail', opts.lod === 'L3' ? 2 : 1)));
  const mainGeom = new THREE.IcosahedronGeometry(0.5, detail);
  const pos = mainGeom.getAttribute('position');
  for (let i = 0; i < pos.count; i++) {
    const n = 0.88 + rng() * 0.24;
    pos.setXYZ(
      i,
      pos.getX(i) * width * n,
      Math.max(-height * 0.45, pos.getY(i) * height * n),
      pos.getZ(i) * depth * n,
    );
  }
  mainGeom.computeVertexNormals();

  const mound = new THREE.Mesh(mainGeom, mat);
  mound.position.y = height * 0.46;
  mound.castShadow = true;
  mound.receiveShadow = true;
  group.add(mound);

  // Secondary flanking stones
  const secMat = createEntityMaterial(entity, 0.82);
  secMat.flatShading = true;
  for (const side of [-1, 1]) {
    const sub = new THREE.Mesh(new THREE.DodecahedronGeometry(0.28, 0), secMat);
    sub.scale.set(width * 0.42, height * 0.55, depth * 0.42);
    sub.position.set(side * width * 0.34, height * 0.22, depth * 0.16 * side);
    sub.castShadow = true;
    group.add(sub);
  }

  return group;
}

export function buildProceduralChair(
  entity: ReconstructedEntity,
  opts: GeneratorBuildOptions,
): THREE.Group {
  const group = new THREE.Group();
  const params = entity.representations.procedural.parameters;
  const width = numParam(params, 'width', entity.bounds.width);
  const height = numParam(params, 'height', entity.bounds.height);
  const depth = numParam(params, 'depth', entity.bounds.depth);
  const seatHeight = numParam(params, 'seatHeight', height * 0.5);
  const legThickness = numParam(params, 'legThickness', 0.045);
  const backrestTilt = numParam(params, 'backrestTilt', 0.08);

  const mainMat = createEntityMaterial(entity, 1.0);
  const frameMat = createEntityMaterial(entity, 0.72);

  if (opts.lod === 'L1') {
    const base = new THREE.Mesh(
      new THREE.BoxGeometry(width, seatHeight, depth),
      frameMat,
    );
    base.position.y = seatHeight * 0.5;
    base.castShadow = true;
    group.add(base);

    const back = new THREE.Mesh(
      new THREE.BoxGeometry(width, height - seatHeight, legThickness * 2),
      mainMat,
    );
    back.position.set(0, seatHeight + (height - seatHeight) * 0.5, -depth * 0.5 + legThickness);
    back.castShadow = true;
    group.add(back);
    return group;
  }

  const seatThick = 0.06;
  const seatSegs = opts.lod === 'L3' ? 4 : 1;
  const seat = new THREE.Mesh(
    new THREE.BoxGeometry(width, seatThick, depth, seatSegs, 2, seatSegs),
    mainMat,
  );
  seat.position.y = seatHeight;
  seat.castShadow = true;
  seat.receiveShadow = true;
  group.add(seat);

  const insetX = width * 0.5 - legThickness * 0.85;
  const insetZ = depth * 0.5 - legThickness * 0.85;
  const legRadialSegs = opts.lod === 'L3' ? 12 : 6;

  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      const legGeom =
        opts.lod === 'L3'
          ? new THREE.CylinderGeometry(
              legThickness * 0.55,
              legThickness * 0.42,
              seatHeight,
              legRadialSegs,
            )
          : new THREE.BoxGeometry(legThickness, seatHeight, legThickness);
      const leg = new THREE.Mesh(legGeom, frameMat);
      leg.position.set(sx * insetX, seatHeight * 0.5, sz * insetZ);
      leg.castShadow = true;
      group.add(leg);
    }
  }

  const backH = Math.max(0.22, height - seatHeight);
  const backGroup = new THREE.Group();
  backGroup.position.set(0, seatHeight, -insetZ);
  backGroup.rotation.x = -backrestTilt;

  if (opts.lod === 'L3') {
    for (const sx of [-1, 1]) {
      const post = new THREE.Mesh(
        new THREE.CylinderGeometry(legThickness * 0.48, legThickness * 0.52, backH, 10),
        frameMat,
      );
      post.position.set(sx * insetX, backH * 0.5, 0);
      post.castShadow = true;
      backGroup.add(post);
    }
    const slatCount = 3;
    for (let s = 0; s < slatCount; s++) {
      const frac = 0.38 + (s / slatCount) * 0.56;
      const slat = new THREE.Mesh(
        new THREE.BoxGeometry(width * 0.92, (backH * 0.48) / slatCount, legThickness * 0.7, 4, 1, 1),
        mainMat,
      );
      slat.position.set(0, backH * frac, 0);
      slat.castShadow = true;
      backGroup.add(slat);
    }
  } else {
    const backPanel = new THREE.Mesh(
      new THREE.BoxGeometry(width * 0.96, backH * 0.76, legThickness * 0.95),
      mainMat,
    );
    backPanel.position.set(0, backH * 0.58, 0);
    backPanel.castShadow = true;
    backGroup.add(backPanel);

    for (const sx of [-1, 1]) {
      const post = new THREE.Mesh(
        new THREE.BoxGeometry(legThickness * 0.9, backH, legThickness * 0.9),
        frameMat,
      );
      post.position.set(sx * insetX, backH * 0.5, 0);
      post.castShadow = true;
      backGroup.add(post);
    }
  }

  group.add(backGroup);
  return group;
}

export function buildProceduralTable(
  entity: ReconstructedEntity,
  opts: GeneratorBuildOptions,
): THREE.Group {
  const group = new THREE.Group();
  const params = entity.representations.procedural.parameters;
  const width = numParam(params, 'width', entity.bounds.width);
  const height = numParam(params, 'height', entity.bounds.height);
  const depth = numParam(params, 'depth', entity.bounds.depth);
  const topThickness = numParam(params, 'topThickness', 0.06);
  const legInset = numParam(params, 'legInset', 0.1);

  const topMat = createEntityMaterial(entity, 1.0);
  const frameMat = createEntityMaterial(entity, 0.72);

  if (opts.lod === 'L1') {
    const block = new THREE.Mesh(new THREE.BoxGeometry(width, height, depth), topMat);
    block.position.y = height * 0.5;
    block.castShadow = true;
    group.add(block);
    return group;
  }

  const seg = opts.lod === 'L3' ? 6 : 1;
  const top = new THREE.Mesh(
    new THREE.BoxGeometry(width, topThickness, depth, seg, 2, seg),
    topMat,
  );
  top.position.y = height - topThickness * 0.5;
  top.castShadow = true;
  top.receiveShadow = true;
  group.add(top);

  const legH = height - topThickness;
  const legW = 0.065;
  const lx = Math.max(0.1, width * 0.5 - legInset - legW * 0.5);
  const lz = Math.max(0.1, depth * 0.5 - legInset - legW * 0.5);

  const apronH = 0.075;
  const apronLong = new THREE.Mesh(
    new THREE.BoxGeometry(lx * 2, apronH, 0.035),
    frameMat,
  );
  apronLong.position.set(0, legH - apronH * 0.5, lz);
  group.add(apronLong);
  const apronLongBack = apronLong.clone();
  apronLongBack.position.z = -lz;
  group.add(apronLongBack);

  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      const legGeom =
        opts.lod === 'L3'
          ? new THREE.CylinderGeometry(legW * 0.55, legW * 0.4, legH, 12)
          : new THREE.BoxGeometry(legW, legH, legW);
      const leg = new THREE.Mesh(legGeom, frameMat);
      leg.position.set(sx * lx, legH * 0.5, sz * lz);
      leg.castShadow = true;
      group.add(leg);
    }
  }

  return group;
}

export function buildProceduralPlanter(
  entity: ReconstructedEntity,
  opts: GeneratorBuildOptions,
): THREE.Group {
  const group = new THREE.Group();
  const params = entity.representations.procedural.parameters;
  const width = numParam(params, 'width', entity.bounds.width);
  const height = numParam(params, 'height', entity.bounds.height);
  const depth = numParam(params, 'depth', entity.bounds.depth);
  const rim = numParam(params, 'rimThickness', 0.14);

  const stoneMat = createEntityMaterial(entity, 1.0);

  if (opts.lod === 'L1') {
    const basin = new THREE.Mesh(new THREE.BoxGeometry(width, height, depth), stoneMat);
    basin.position.y = height * 0.5;
    basin.castShadow = true;
    group.add(basin);
    return group;
  }

  const base = new THREE.Mesh(
    new THREE.BoxGeometry(width, height * 0.85, depth),
    stoneMat,
  );
  base.position.y = height * 0.425;
  base.castShadow = true;
  base.receiveShadow = true;
  group.add(base);

  const soilMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#3b2f26'),
    roughness: 0.95,
    metalness: 0.0,
  });
  soilMat.userData.baseColorHex = 0x3b2f26;
  const soil = new THREE.Mesh(
    new THREE.BoxGeometry(
      Math.max(0.2, width - rim * 2),
      0.08,
      Math.max(0.2, depth - rim * 2),
    ),
    soilMat,
  );
  soil.position.y = height * 0.86;
  group.add(soil);

  const rimH = height * 0.18;
  const rimMat = createEntityMaterial(entity, 1.08);
  const north = new THREE.Mesh(new THREE.BoxGeometry(width + 0.04, rimH, rim), rimMat);
  north.position.set(0, height - rimH * 0.5, -depth * 0.5 + rim * 0.5);
  north.castShadow = true;
  group.add(north);

  const south = north.clone();
  south.position.z = depth * 0.5 - rim * 0.5;
  group.add(south);

  const west = new THREE.Mesh(
    new THREE.BoxGeometry(rim, rimH, Math.max(0.1, depth - rim * 2)),
    rimMat,
  );
  west.position.set(-width * 0.5 + rim * 0.5, height - rimH * 0.5, 0);
  west.castShadow = true;
  group.add(west);

  const east = west.clone();
  east.position.x = width * 0.5 - rim * 0.5;
  group.add(east);

  return group;
}

export function buildProceduralTree(
  entity: ReconstructedEntity,
  opts: GeneratorBuildOptions,
): THREE.Group {
  const group = new THREE.Group();
  const params = entity.representations.procedural.parameters;
  const height = numParam(params, 'height', entity.bounds.height);
  const canopyRadius = numParam(params, 'canopyRadius', entity.bounds.width * 0.42);
  const trunkRadius = numParam(params, 'trunkRadius', 0.16);
  const branchCount = Math.max(2, Math.round(numParam(params, 'branchCount', 5)));

  const foliageMat = createEntityMaterial(entity, 1.0);
  const barkMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#4a3b31'),
    roughness: 0.92,
    metalness: 0.02,
    flatShading: opts.lod !== 'L3',
  });
  barkMat.userData.baseColorHex = 0x4a3b31;
  foliageMat.flatShading = opts.lod !== 'L3';

  const trunkH = height * 0.52;
  if (opts.lod === 'L1') {
    const trunk = new THREE.Mesh(
      new THREE.CylinderGeometry(trunkRadius * 0.8, trunkRadius, trunkH, 6),
      barkMat,
    );
    trunk.position.y = trunkH * 0.5;
    trunk.castShadow = true;
    group.add(trunk);

    const crown = new THREE.Mesh(
      new THREE.IcosahedronGeometry(canopyRadius * 0.85, 0),
      foliageMat,
    );
    crown.position.y = trunkH + canopyRadius * 0.55;
    crown.scale.y = 0.72;
    crown.castShadow = true;
    group.add(crown);
    return group;
  }

  const radialSegs = opts.lod === 'L3' ? 14 : 7;
  const trunk = new THREE.Mesh(
    new THREE.CylinderGeometry(trunkRadius * 0.62, trunkRadius * 1.08, trunkH, radialSegs),
    barkMat,
  );
  trunk.position.y = trunkH * 0.5;
  trunk.castShadow = true;
  group.add(trunk);

  const detail = opts.lod === 'L3' ? 2 : 1;
  const centerCrown = new THREE.Mesh(
    new THREE.IcosahedronGeometry(canopyRadius * 0.68, detail),
    foliageMat,
  );
  centerCrown.position.set(0, height - canopyRadius * 0.48, 0);
  centerCrown.scale.set(1.05, 0.72, 1.05);
  centerCrown.castShadow = true;
  group.add(centerCrown);

  for (let i = 0; i < branchCount; i++) {
    const angle = (i / branchCount) * Math.PI * 2 + 0.35;
    const reach = canopyRadius * (0.48 + 0.14 * ((i % 3) - 1));
    const branchLen = reach * 1.15;

    const branch = new THREE.Mesh(
      new THREE.CylinderGeometry(
        trunkRadius * 0.25,
        trunkRadius * 0.45,
        branchLen,
        opts.lod === 'L3' ? 10 : 5,
      ),
      barkMat,
    );
    const bx = Math.cos(angle) * reach * 0.45;
    const bz = Math.sin(angle) * reach * 0.45;
    branch.position.set(bx, trunkH + 0.22, bz);
    branch.rotation.z = -Math.cos(angle) * 0.68;
    branch.rotation.x = Math.sin(angle) * 0.68;
    branch.castShadow = true;
    group.add(branch);

    const lobeRadius = canopyRadius * (0.44 + 0.06 * (i % 2));
    const lobeMat = createEntityMaterial(entity, 0.92 + 0.08 * (i % 3));
    lobeMat.flatShading = opts.lod !== 'L3';
    const lobe = new THREE.Mesh(
      new THREE.IcosahedronGeometry(lobeRadius, detail),
      lobeMat,
    );
    lobe.position.set(
      Math.cos(angle) * reach * 0.85,
      trunkH + 0.42 + (i % 2) * 0.18,
      Math.sin(angle) * reach * 0.85,
    );
    lobe.scale.set(1.0, 0.74, 1.0);
    lobe.castShadow = true;
    group.add(lobe);
  }

  return group;
}

export function buildProceduralBox(
  entity: ReconstructedEntity,
  opts: GeneratorBuildOptions,
): THREE.Group {
  const group = new THREE.Group();
  const { width, height, depth } = entity.bounds;
  const seg = opts.lod === 'L3' ? 4 : 1;
  const mesh = new THREE.Mesh(
    new THREE.BoxGeometry(width, height, depth, seg, seg, seg),
    createEntityMaterial(entity, 1.0),
  );
  mesh.position.y = height * 0.5;
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  group.add(mesh);
  return group;
}
