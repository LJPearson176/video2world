import * as THREE from 'three';
import type { Keypoint3D, ReconstructedEntity } from '../schema/srm';
import {
  type ArticulationRig,
  boolParam,
  createEntityMaterial,
  type GeneratorBuildOptions,
  numParam,
} from './types';

const _upAxis = new THREE.Vector3(0, 1, 0);
const _vStart = new THREE.Vector3();
const _vEnd = new THREE.Vector3();
const _vDir = new THREE.Vector3();
const _vMid = new THREE.Vector3();

function alignSegmentBetween(
  mesh: THREE.Object3D,
  a: THREE.Vector3,
  b: THREE.Vector3,
  radiusX: number,
  radiusZ: number,
): void {
  _vDir.subVectors(b, a);
  const len = Math.max(0.04, _vDir.length());
  _vMid.addVectors(a, b).multiplyScalar(0.5);
  mesh.position.copy(_vMid);
  _vDir.normalize();
  mesh.quaternion.setFromUnitVectors(_upAxis, _vDir);
  mesh.scale.set(radiusX * 2, len, radiusZ * 2);
}

/**
 * Builds a 3D COCO 17-keypoint driven anatomical rig for real-video subjects
 * (crouching, lunging, sitting, reaching, walking).
 */
function buildKeypointDrivenHumanoid(
  entity: ReconstructedEntity,
  opts: GeneratorBuildOptions,
): { root: THREE.Group; rig: ArticulationRig } {
  const root = new THREE.Group();
  const params = entity.representations.procedural.parameters;
  const limbThickness = numParam(params, 'limbThickness', 0.048);
  const headRadius = numParam(params, 'headRadius', 0.125);
  const earScale = numParam(params, 'earScale', 1.0);
  const torsoDepth = numParam(params, 'torsoDepth', 0.24);
  const chestRadiusX = numParam(params, 'chestRadiusX', 0.19);
  const chestRadiusZ = numParam(params, 'chestRadiusZ', torsoDepth * 0.5);
  const waistRadiusX = numParam(params, 'waistRadiusX', chestRadiusX * 0.74);
  const upperArmRadius = numParam(params, 'upperArmRadius', limbThickness * 1.04);
  const forearmRadius = numParam(params, 'forearmRadius', limbThickness * 0.84);
  const thighRadius = numParam(params, 'thighRadius', limbThickness * 1.26);
  const shinRadius = numParam(params, 'shinRadius', limbThickness * 0.96);

  // Keep tracked avatars readable against dark film frames and reconstructed
  // backdrops while retaining each subject's sampled clothing color.
  const skinMat = createEntityMaterial(entity, 1.55);
  const muscleMat = createEntityMaterial(entity, 1.3);
  skinMat.emissive.setHex(0x111717);
  skinMat.emissiveIntensity = 0.45;
  muscleMat.emissive.setHex(0x111717);
  muscleMat.emissiveIntensity = 0.4;
  const faceMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#b9957e'),
    roughness: 0.74,
    metalness: 0.0,
  });
  faceMat.userData.baseColorHex = 0xb9957e;
  const darkMat = createEntityMaterial(entity, 0.42);
  const eyeMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#cbe5f6'),
    roughness: 0.18,
    metalness: 0.1,
  });
  eyeMat.userData.baseColorHex = 0xcbe5f6;

  const highDetail = opts.lod === 'L3' || opts.lod === 'L4';
  const radialSegs = highDetail ? 16 : 10;
  // Unit-height tapered limb & ribcage geometries scaled dynamically between tracked 3D joints
  const unitLimbGeom = new THREE.CylinderGeometry(0.40, 0.50, 1.0, radialSegs);
  const waistRatio = THREE.MathUtils.clamp(waistRadiusX / Math.max(0.08, chestRadiusX), 0.58, 0.92);
  const unitRibcageGeom = new THREE.CylinderGeometry(0.50, 0.50 * waistRatio, 1.0, radialSegs + 4);
  const jointGeom = new THREE.SphereGeometry(1.0, radialSegs, Math.max(6, radialSegs - 2));

  // Anatomical head group (oriented dynamically from nose + eyes + ears)
  const headGroup = new THREE.Group();
  const cranium = new THREE.Mesh(
    new THREE.SphereGeometry(headRadius, radialSegs + 2, radialSegs),
    faceMat,
  );
  cranium.scale.set(0.92, 1.08, 1.02);
  cranium.castShadow = true;
  headGroup.add(cranium);

  // Brow ridge + jaw
  const jaw = new THREE.Mesh(
    new THREE.SphereGeometry(headRadius * 0.68, radialSegs, 6),
    faceMat,
  );
  jaw.position.set(0, -headRadius * 0.42, headRadius * 0.22);
  jaw.scale.set(0.8, 0.78, 0.86);
  headGroup.add(jaw);

  // Expressive eyes on +Z face
  for (const sx of [-1, 1]) {
    const eye = new THREE.Mesh(
      new THREE.SphereGeometry(headRadius * 0.21, 10, 8),
      eyeMat,
    );
    eye.position.set(sx * headRadius * 0.36, headRadius * 0.08, headRadius * 0.82);
    headGroup.add(eye);

    const pupil = new THREE.Mesh(
      new THREE.SphereGeometry(headRadius * 0.095, 8, 6),
      darkMat,
    );
    pupil.position.set(sx * headRadius * 0.36, headRadius * 0.08, headRadius * 0.99);
    headGroup.add(pupil);

    // Sculpted ears
    const ear = new THREE.Mesh(
      new THREE.ConeGeometry(headRadius * 0.22 * earScale, headRadius * 0.55 * earScale, 6),
      skinMat,
    );
    ear.position.set(sx * headRadius * 0.95, headRadius * 0.05, -headRadius * 0.05);
    ear.rotation.z = -sx * 1.15;
    ear.rotation.x = -0.25;
    headGroup.add(ear);
  }
  root.add(headGroup);

  // Spine / tapered ribcage / pelvis / clavicle
  const neckSeg = new THREE.Mesh(unitLimbGeom, skinMat);
  const ribcage = new THREE.Mesh(unitRibcageGeom, skinMat);
  const pelvis = new THREE.Mesh(unitLimbGeom, darkMat);
  const clavicle = new THREE.Mesh(unitLimbGeom, muscleMat);
  ribcage.castShadow = true;
  pelvis.castShadow = true;
  root.add(neckSeg, ribcage, pelvis, clavicle);

  // 8 silhouette-profiled limb segments
  const bonePairs: Array<[number, number, number]> = [
    [5, 7, upperArmRadius], // L upper arm
    [7, 9, forearmRadius],  // L forearm
    [6, 8, upperArmRadius], // R upper arm
    [8, 10, forearmRadius], // R forearm
    [11, 13, thighRadius],  // L thigh
    [13, 15, shinRadius],   // L shin
    [12, 14, thighRadius],  // R thigh
    [14, 16, shinRadius],   // R shin
  ];

  const boneMeshes = bonePairs.map(() => {
    const m = new THREE.Mesh(unitLimbGeom, skinMat);
    m.castShadow = true;
    root.add(m);
    return m;
  });

  // Sculpted hand & foot extremity pads extending past wrists/ankles
  const extremityPairs: Array<[number, number, number, number]> = [
    [7, 9, forearmRadius * 1.15, 0.075],  // L hand
    [8, 10, forearmRadius * 1.15, 0.075], // R hand
    [13, 15, shinRadius * 1.22, 0.095],   // L foot
    [14, 16, shinRadius * 1.22, 0.095],   // R foot
  ];
  const extremityMeshes = extremityPairs.map(() => {
    const m = new THREE.Mesh(jointGeom, muscleMat);
    m.castShadow = true;
    root.add(m);
    return m;
  });

  const jointIndices = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
  const jointMeshes = jointIndices.map((jIdx) => {
    const m = new THREE.Mesh(jointGeom, jIdx === 11 || jIdx === 12 ? darkMat : muscleMat);
    let r = upperArmRadius * 0.92;
    if (jIdx === 7 || jIdx === 8) r = forearmRadius * 1.02;
    else if (jIdx === 9 || jIdx === 10) r = forearmRadius * 0.88;
    else if (jIdx === 11 || jIdx === 12) r = thighRadius * 0.98;
    else if (jIdx === 13 || jIdx === 14) r = shinRadius * 1.05;
    else if (jIdx === 15 || jIdx === 16) r = shinRadius * 0.92;
    m.scale.setScalar(r);
    m.castShadow = true;
    root.add(m);
    return m;
  });

  const pts = Array.from({ length: 17 }, () => new THREE.Vector3());
  const midShoulder = new THREE.Vector3();
  const midHip = new THREE.Vector3();
  const headCenter = new THREE.Vector3();
  const earRightToLeft = new THREE.Vector3();
  const headFwd = new THREE.Vector3();
  const headUp = new THREE.Vector3();
  const extTip = new THREE.Vector3();
  const rotMat = new THREE.Matrix4();

  const rig: ArticulationRig = {
    update(_articulation, keypoints3d?: Keypoint3D[]) {
      if (!keypoints3d || keypoints3d.length < 17) return;
      for (let i = 0; i < 17; i++) {
        pts[i].set(keypoints3d[i][0], keypoints3d[i][1], keypoints3d[i][2]);
      }

      midShoulder.addVectors(pts[5], pts[6]).multiplyScalar(0.5);
      midHip.addVectors(pts[11], pts[12]).multiplyScalar(0.5);

      headCenter
        .copy(pts[3])
        .add(pts[4])
        .multiplyScalar(0.35)
        .addScaledVector(pts[0], 0.3);
      headGroup.position.copy(headCenter);

      earRightToLeft.subVectors(pts[3], pts[4]);
      if (earRightToLeft.lengthSq() < 1e-4) {
        earRightToLeft.subVectors(pts[5], pts[6]);
      }
      earRightToLeft.normalize();

      headFwd.subVectors(pts[0], headCenter);
      if (headFwd.lengthSq() < 1e-4) {
        headFwd.set(0, 0, 1);
      } else {
        headFwd.normalize();
      }
      headUp.crossVectors(headFwd, earRightToLeft).normalize();
      if (headUp.y < 0) headUp.negate();
      const orthoRight = new THREE.Vector3().crossVectors(headUp, headFwd).normalize();
      rotMat.makeBasis(orthoRight, headUp, headFwd);
      headGroup.quaternion.setFromRotationMatrix(rotMat);

      // Torso, neck, clavicle, pelvis profiled to measured silhouette
      alignSegmentBetween(neckSeg, midShoulder, headCenter, headRadius * 0.42, headRadius * 0.38);
      const dynChestRx = Math.max(chestRadiusX * 0.85, pts[5].distanceTo(pts[6]) * 0.48);
      alignSegmentBetween(ribcage, midHip, midShoulder, dynChestRx, chestRadiusZ);
      alignSegmentBetween(clavicle, pts[6], pts[5], upperArmRadius * 0.92, upperArmRadius * 0.92);
      alignSegmentBetween(pelvis, pts[12], pts[11], waistRadiusX * 0.62, chestRadiusZ * 0.82);

      for (let b = 0; b < bonePairs.length; b++) {
        const [iA, iB, rad] = bonePairs[b];
        _vStart.copy(pts[iA]);
        _vEnd.copy(pts[iB]);
        alignSegmentBetween(boneMeshes[b], _vStart, _vEnd, rad, rad * 0.94);
      }

      for (let e = 0; e < extremityPairs.length; e++) {
        const [iMid, iDist, radW, extLen] = extremityPairs[e];
        _vDir.subVectors(pts[iDist], pts[iMid]);
        if (_vDir.lengthSq() > 1e-5) _vDir.normalize();
        else _vDir.set(0, -1, 0);
        extTip.copy(pts[iDist]).addScaledVector(_vDir, extLen);
        alignSegmentBetween(extremityMeshes[e], pts[iDist], extTip, radW * 0.52, radW * 0.32);
      }

      for (let k = 0; k < jointIndices.length; k++) {
        jointMeshes[k].position.copy(pts[jointIndices[k]]);
      }
    },
  };

  return { root, rig };
}

export function buildProceduralHumanoid(
  entity: ReconstructedEntity,
  opts: GeneratorBuildOptions,
): { root: THREE.Group; rig?: ArticulationRig } {
  const has3dKeypoints = Boolean(
    entity.transform_track[0]?.keypoints_3d &&
      entity.transform_track[0].keypoints_3d.length >= 17,
  ) && boolParam(entity.representations.procedural.parameters, 'usePoseTracking', true);

  if (opts.lod === 'L1') {
    const root = new THREE.Group();
    const { width, height, depth } = entity.bounds;
    const radius = Math.min(width, depth) * 0.36;
    const cylLen = Math.max(0.15, height - radius * 2);
    const capsule = new THREE.Mesh(
      new THREE.CapsuleGeometry(radius, cylLen, 4, 8),
      createEntityMaterial(entity, 1.0),
    );
    capsule.position.y = height * 0.5;
    capsule.castShadow = true;
    root.add(capsule);
    return { root };
  }

  if (has3dKeypoints) {
    return buildKeypointDrivenHumanoid(entity, opts);
  }

  // Fallback parametric walking humanoid rig
  const root = new THREE.Group();
  const params = entity.representations.procedural.parameters;
  const height = numParam(params, 'height', entity.bounds.height);
  const shoulderWidth = numParam(params, 'shoulderWidth', 0.45);
  const torsoDepth = numParam(params, 'torsoDepth', 0.24);
  const strideScale = numParam(params, 'strideScale', 1.0);

  const coatMat = createEntityMaterial(entity, 1.45);
  coatMat.emissive.setHex(0x101515);
  coatMat.emissiveIntensity = 0.35;
  const trouserMat = createEntityMaterial(entity, 0.9);
  trouserMat.emissive.setHex(0x101515);
  trouserMat.emissiveIntensity = 0.25;
  const skinMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#e6bea5'),
    roughness: 0.65,
    metalness: 0.02,
  });
  skinMat.userData.baseColorHex = 0xe6bea5;

  const seg = opts.lod === 'L3' ? 14 : 8;
  const legLen = height * 0.47;
  const pelvisY = legLen;
  const torsoH = height * 0.31;
  const headR = height * 0.068;

  const bodyBobGroup = new THREE.Group();
  root.add(bodyBobGroup);

  const pelvis = new THREE.Mesh(
    new THREE.BoxGeometry(shoulderWidth * 0.72, height * 0.08, torsoDepth * 0.88),
    trouserMat,
  );
  pelvis.position.y = pelvisY;
  pelvis.castShadow = true;
  bodyBobGroup.add(pelvis);

  const torsoGeom =
    opts.lod === 'L3'
      ? new THREE.CylinderGeometry(
          shoulderWidth * 0.48,
          shoulderWidth * 0.38,
          torsoH,
          seg,
        )
      : new THREE.BoxGeometry(shoulderWidth * 0.84, torsoH, torsoDepth);
  const torso = new THREE.Mesh(torsoGeom, coatMat);
  torso.position.y = pelvisY + height * 0.04 + torsoH * 0.5;
  if (opts.lod === 'L3') torso.scale.z = torsoDepth / shoulderWidth;
  torso.castShadow = true;
  bodyBobGroup.add(torso);

  const headPivot = new THREE.Group();
  headPivot.position.set(0, pelvisY + height * 0.05 + torsoH + headR * 1.15, 0);
  const head = new THREE.Mesh(
    new THREE.SphereGeometry(headR, seg, Math.max(6, Math.floor(seg * 0.75))),
    skinMat,
  );
  head.scale.set(0.88, 1.06, 0.95);
  head.castShadow = true;
  headPivot.add(head);

  const visorMat = createEntityMaterial(entity, 0.42);
  const visor = new THREE.Mesh(
    new THREE.BoxGeometry(headR * 1.15, headR * 0.32, headR * 0.35),
    visorMat,
  );
  visor.position.set(0, headR * 0.12, headR * 0.82);
  headPivot.add(visor);
  bodyBobGroup.add(headPivot);

  const makeLeg = (side: -1 | 1): { hip: THREE.Group; knee: THREE.Group } => {
    const hip = new THREE.Group();
    hip.position.set(side * shoulderWidth * 0.21, pelvisY, 0);
    const thighLen = legLen * 0.52;
    const shinLen = legLen * 0.48;
    const thigh = new THREE.Mesh(
      opts.lod === 'L3'
        ? new THREE.CylinderGeometry(0.072, 0.058, thighLen, seg)
        : new THREE.BoxGeometry(0.12, thighLen, 0.12),
      trouserMat,
    );
    thigh.position.y = -thighLen * 0.5;
    thigh.castShadow = true;
    hip.add(thigh);

    const knee = new THREE.Group();
    knee.position.y = -thighLen;
    const shin = new THREE.Mesh(
      opts.lod === 'L3'
        ? new THREE.CylinderGeometry(0.056, 0.045, shinLen, seg)
        : new THREE.BoxGeometry(0.1, shinLen, 0.1),
      trouserMat,
    );
    shin.position.y = -shinLen * 0.5;
    shin.castShadow = true;
    knee.add(shin);

    const shoe = new THREE.Mesh(
      new THREE.BoxGeometry(0.11, 0.06, 0.21),
      visorMat,
    );
    shoe.position.set(0, -shinLen + 0.03, 0.045);
    shoe.castShadow = true;
    knee.add(shoe);

    hip.add(knee);
    bodyBobGroup.add(hip);
    return { hip, knee };
  };

  const makeArm = (side: -1 | 1): { shoulder: THREE.Group; elbow: THREE.Group } => {
    const shoulder = new THREE.Group();
    shoulder.position.set(
      side * (shoulderWidth * 0.5 + 0.03),
      pelvisY + height * 0.03 + torsoH * 0.92,
      0,
    );
    const upperLen = height * 0.17;
    const lowerLen = height * 0.16;
    const upper = new THREE.Mesh(
      opts.lod === 'L3'
        ? new THREE.CylinderGeometry(0.05, 0.042, upperLen, seg)
        : new THREE.BoxGeometry(0.09, upperLen, 0.09),
      coatMat,
    );
    upper.position.y = -upperLen * 0.5;
    upper.castShadow = true;
    shoulder.add(upper);

    const elbow = new THREE.Group();
    elbow.position.y = -upperLen;
    const lower = new THREE.Mesh(
      opts.lod === 'L3'
        ? new THREE.CylinderGeometry(0.04, 0.034, lowerLen, seg)
        : new THREE.BoxGeometry(0.075, lowerLen, 0.075),
      skinMat,
    );
    lower.position.y = -lowerLen * 0.5;
    lower.castShadow = true;
    elbow.add(lower);

    shoulder.add(elbow);
    bodyBobGroup.add(shoulder);
    return { shoulder, elbow };
  };

  const leftLeg = makeLeg(1);
  const rightLeg = makeLeg(-1);
  const leftArm = makeArm(1);
  const rightArm = makeArm(-1);

  const rig: ArticulationRig = {
    update(articulation) {
      const phase = articulation.stride_phase ?? 0;
      const speed = articulation.walk_speed ?? 0;
      const headYaw = articulation.head_yaw ?? 0;
      const amp = THREE.MathUtils.clamp(speed / 0.65, 0, 1.35) * strideScale;

      const swing = Math.sin(phase) * 0.46 * amp;
      const oppSwing = Math.sin(phase + Math.PI) * 0.46 * amp;

      leftLeg.hip.rotation.x = -swing;
      rightLeg.hip.rotation.x = -oppSwing;
      leftLeg.knee.rotation.x = Math.max(0, Math.cos(phase) * 0.48 * amp);
      rightLeg.knee.rotation.x = Math.max(0, Math.cos(phase + Math.PI) * 0.48 * amp);

      leftArm.shoulder.rotation.x = -oppSwing * 0.72;
      rightArm.shoulder.rotation.x = -swing * 0.72;
      leftArm.elbow.rotation.x = -0.18 - Math.max(0, oppSwing) * 0.35;
      rightArm.elbow.rotation.x = -0.18 - Math.max(0, swing) * 0.35;

      headPivot.rotation.y = headYaw;
      bodyBobGroup.position.y = Math.abs(Math.cos(phase)) * 0.028 * amp;
    },
  };

  return { root, rig };
}

export function buildProceduralVehicle(
  entity: ReconstructedEntity,
  opts: GeneratorBuildOptions,
): { root: THREE.Group; rig?: ArticulationRig } {
  const root = new THREE.Group();
  const params = entity.representations.procedural.parameters;
  const width = numParam(params, 'width', entity.bounds.width);
  const height = numParam(params, 'height', entity.bounds.height);
  const length = numParam(params, 'length', entity.bounds.depth);
  const wheelRadius = numParam(params, 'wheelRadius', 0.18);
  const cabinRatio = numParam(params, 'cabinRatio', 0.55);

  const bodyMat = createEntityMaterial(entity, 1.0);
  const chassisMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#252a33'),
    roughness: 0.75,
    metalness: 0.25,
  });
  chassisMat.userData.baseColorHex = 0x252a33;

  if (opts.lod === 'L1') {
    const hull = new THREE.Mesh(
      new THREE.BoxGeometry(width, height - wheelRadius * 0.5, length),
      bodyMat,
    );
    hull.position.y = wheelRadius * 0.5 + (height - wheelRadius * 0.5) * 0.5;
    hull.castShadow = true;
    root.add(hull);
    return { root };
  }

  const clearance = wheelRadius * 0.82;
  const deckH = Math.max(0.18, (height - clearance) * 0.46);
  const cabinH = Math.max(0.18, height - clearance - deckH);

  const deckSeg = opts.lod === 'L3' ? 4 : 1;
  const deck = new THREE.Mesh(
    new THREE.BoxGeometry(width * 0.96, deckH, length, deckSeg, 2, deckSeg),
    bodyMat,
  );
  deck.position.y = clearance + deckH * 0.5;
  deck.castShadow = true;
  deck.receiveShadow = true;
  root.add(deck);

  const bumper = new THREE.Mesh(
    new THREE.BoxGeometry(width * 0.99, deckH * 0.42, length * 1.02),
    chassisMat,
  );
  bumper.position.y = clearance + deckH * 0.22;
  bumper.castShadow = true;
  root.add(bumper);

  const cabinLen = length * cabinRatio;
  const cabin = new THREE.Mesh(
    new THREE.BoxGeometry(width * 0.84, cabinH, cabinLen, deckSeg, 2, deckSeg),
    bodyMat,
  );
  cabin.position.set(0, clearance + deckH + cabinH * 0.5, -length * 0.06);
  cabin.castShadow = true;
  root.add(cabin);

  const visorMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#1a2838'),
    roughness: 0.16,
    metalness: 0.65,
  });
  visorMat.userData.baseColorHex = 0x1a2838;
  const visor = new THREE.Mesh(
    new THREE.BoxGeometry(width * 0.76, cabinH * 0.55, 0.05),
    visorMat,
  );
  visor.position.set(0, clearance + deckH + cabinH * 0.54, -length * 0.06 + cabinLen * 0.5 + 0.01);
  root.add(visor);

  const lidar = new THREE.Mesh(
    new THREE.CylinderGeometry(0.08, 0.09, 0.08, opts.lod === 'L3' ? 16 : 8),
    chassisMat,
  );
  lidar.position.set(0, height + 0.04, 0.05);
  root.add(lidar);

  const lightMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#e0f2fe'),
    emissive: new THREE.Color('#38bdf8'),
    emissiveIntensity: 0.55,
    roughness: 0.2,
  });
  lightMat.userData.baseColorHex = 0xe0f2fe;
  const headlight = new THREE.Mesh(
    new THREE.BoxGeometry(width * 0.68, 0.045, 0.03),
    lightMat,
  );
  headlight.position.set(0, clearance + deckH * 0.65, length * 0.5 + 0.01);
  root.add(headlight);

  const wheelThickness = 0.11;
  const wheelSegs = opts.lod === 'L3' ? 18 : 10;
  const wheelGeom = new THREE.CylinderGeometry(
    wheelRadius,
    wheelRadius,
    wheelThickness,
    wheelSegs,
  );
  wheelGeom.rotateZ(Math.PI * 0.5);

  const hubMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#cbd5e1'),
    roughness: 0.35,
    metalness: 0.55,
  });
  hubMat.userData.baseColorHex = 0xcbd5e1;
  const spokeGeom = new THREE.BoxGeometry(wheelThickness + 0.015, wheelRadius * 1.25, 0.035);

  const steerPivots: THREE.Group[] = [];
  const spinMeshes: THREE.Group[] = [];

  const axleX = width * 0.5 - wheelThickness * 0.32;
  const axleZ = length * 0.34;

  for (const sz of [1, -1]) {
    for (const sx of [-1, 1]) {
      const steerGroup = new THREE.Group();
      steerGroup.position.set(sx * axleX, wheelRadius, sz * axleZ);

      const spinGroup = new THREE.Group();
      const tire = new THREE.Mesh(wheelGeom, chassisMat);
      tire.castShadow = true;
      spinGroup.add(tire);

      const spoke = new THREE.Mesh(spokeGeom, hubMat);
      spinGroup.add(spoke);

      steerGroup.add(spinGroup);
      root.add(steerGroup);

      if (sz === 1) steerPivots.push(steerGroup);
      spinMeshes.push(spinGroup);
    }
  }

  const rig: ArticulationRig = {
    update(articulation) {
      const spin = articulation.wheel_spin ?? 0;
      const steer = articulation.steering_angle ?? 0;
      for (const st of steerPivots) {
        st.rotation.y = steer;
      }
      for (const sp of spinMeshes) {
        sp.rotation.x = spin;
      }
    },
  };

  return { root, rig };
}
