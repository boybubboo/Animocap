import * as THREE from 'three';

/**
 * Builds a high-detail, composite PBR articulated humanoid studio rig
 * using a genuine hierarchical THREE.Bone tree (20 bones) with multi-part
 * sculptural mannequin assemblies attached to each bone.
 * Feet soles rest flush on y = 0.0 in T-pose.
 */
export function buildStudioActorRig(accentHex = 0xd98218): {
  root: THREE.Group;
  bones: THREE.Bone[];
  skeletonRoot: THREE.Bone;
} {
  const root = new THREE.Group();
  root.name = 'StudioActor_ActionRig';

  // Calibrated PBR Studio Materials (varied roughness >= 0.25 delta & metalness)
  const ceramicShellMat = new THREE.MeshPhysicalMaterial({
    color: 0xd9dde4,
    roughness: 0.46,
    metalness: 0.06,
    clearcoat: 0.25,
    clearcoatRoughness: 0.35,
  });

  const darkCarbonMat = new THREE.MeshStandardMaterial({
    color: 0x20252f,
    roughness: 0.78,
    metalness: 0.14,
  });

  const titaniumJointMat = new THREE.MeshPhysicalMaterial({
    color: 0x8e99ab,
    roughness: 0.22,
    metalness: 0.9,
  });

  const accentColor = new THREE.Color(accentHex);
  const accentEmissive = accentColor.clone().multiplyScalar(0.25);
  const amberTrimMat = new THREE.MeshPhysicalMaterial({
    color: accentColor,
    roughness: 0.28,
    metalness: 0.62,
    emissive: accentEmissive,
    emissiveIntensity: 0.45,
  });

  const opticGlowMat = new THREE.MeshStandardMaterial({
    color: accentHex === 0xd98218 ? 0xfbbf24 : 0x38bdf8,
    emissive: accentHex === 0xd98218 ? 0xf59e0b : 0x06b6d4,
    emissiveIntensity: 1.15,
    roughness: 0.2,
    metalness: 0.1,
  });

  const pupilMat = new THREE.MeshStandardMaterial({
    color: 0x090d14,
    roughness: 0.15,
    metalness: 0.3,
  });

  const visorGlassMat = new THREE.MeshPhysicalMaterial({
    color: 0x0d131d,
    roughness: 0.08,
    metalness: 0.35,
    clearcoat: 1.0,
    clearcoatRoughness: 0.06,
  });

  const makeBone = (name: string, x: number, y: number, z: number, parent?: THREE.Object3D): THREE.Bone => {
    const b = new THREE.Bone();
    b.name = name;
    b.position.set(x, y, z);
    if (parent) parent.add(b);
    return b;
  };

  // Canonical Humanoid T-Pose Skeleton (~1.74m tall, feet flush at y = 0.0)
  const hips = makeBone('Hips', 0, 0.96, 0, root);
  const spine = makeBone('Spine', 0, 0.14, 0, hips);
  const chest = makeBone('Chest', 0, 0.2, 0, spine);
  const neck = makeBone('Neck', 0, 0.2, 0, chest);
  const head = makeBone('Head', 0, 0.11, 0, neck);

  // Left Arm (Character's Left = +X in standard Three.js humanoid facing +Z)
  const leftShoulder = makeBone('LeftShoulder', 0.065, 0.155, 0, chest);
  const leftUpperArm = makeBone('LeftUpperArm', 0.115, 0, 0, leftShoulder);
  const leftLowerArm = makeBone('LeftLowerArm', 0.28, 0, 0, leftUpperArm);
  const leftHand = makeBone('LeftHand', 0.25, 0, 0, leftLowerArm);

  // Right Arm (Character's Right = -X)
  const rightShoulder = makeBone('RightShoulder', -0.065, 0.155, 0, chest);
  const rightUpperArm = makeBone('RightUpperArm', -0.115, 0, 0, rightShoulder);
  const rightLowerArm = makeBone('RightLowerArm', -0.28, 0, 0, rightUpperArm);
  const rightHand = makeBone('RightHand', -0.25, 0, 0, rightLowerArm);

  // Left Leg (+X)
  const leftUpperLeg = makeBone('LeftUpperLeg', 0.095, -0.04, 0, hips);
  const leftLowerLeg = makeBone('LeftLowerLeg', 0, -0.43, 0, leftUpperLeg);
  const leftFoot = makeBone('LeftFoot', 0, -0.41, 0, leftLowerLeg);

  // Right Leg (-X)
  const rightUpperLeg = makeBone('RightUpperLeg', -0.095, -0.04, 0, hips);
  const rightLowerLeg = makeBone('RightLowerLeg', 0, -0.43, 0, rightUpperLeg);
  const rightFoot = makeBone('RightFoot', 0, -0.41, 0, rightLowerLeg);

  const bones = [
    hips,
    spine,
    chest,
    neck,
    head,
    leftShoulder,
    leftUpperArm,
    leftLowerArm,
    leftHand,
    rightShoulder,
    rightUpperArm,
    rightLowerArm,
    rightHand,
    leftUpperLeg,
    leftLowerLeg,
    leftFoot,
    rightUpperLeg,
    rightLowerLeg,
    rightFoot,
  ];

  const enableShadows = (obj: THREE.Object3D) => {
    obj.traverse((c) => {
      if ((c as THREE.Mesh).isMesh) {
        c.castShadow = true;
        c.receiveShadow = true;
      }
    });
  };

  // --- Helper: Sculpted Beveled Plate ---
  const createPelvisAssembly = () => {
    const g = new THREE.Group();
    const shape = new THREE.Shape();
    shape.moveTo(-0.115, 0.065);
    shape.lineTo(0.115, 0.065);
    shape.lineTo(0.135, -0.01);
    shape.lineTo(0.065, -0.085);
    shape.lineTo(-0.065, -0.085);
    shape.lineTo(-0.135, -0.01);
    shape.closePath();

    const pelvisGeo = new THREE.ExtrudeGeometry(shape, {
      depth: 0.14,
      bevelEnabled: true,
      bevelThickness: 0.022,
      bevelSize: 0.018,
      bevelSegments: 3,
    });
    pelvisGeo.center();
    const mainBlock = new THREE.Mesh(pelvisGeo, ceramicShellMat);
    g.add(mainBlock);

    // Waist belt & titanium ring
    const belt = new THREE.Mesh(new THREE.CylinderGeometry(0.118, 0.126, 0.045, 24), darkCarbonMat);
    belt.scale.set(1.12, 1, 0.78);
    belt.position.y = 0.06;
    g.add(belt);

    const buckle = new THREE.Mesh(new THREE.BoxGeometry(0.065, 0.032, 0.022), amberTrimMat);
    buckle.position.set(0, 0.06, 0.095);
    g.add(buckle);

    // Dual titanium hip socket collars
    for (const side of [-1, 1]) {
      const collar = new THREE.Mesh(new THREE.TorusGeometry(0.052, 0.012, 12, 24), titaniumJointMat);
      collar.position.set(side * 0.095, -0.04, 0);
      collar.rotation.x = Math.PI / 2;
      g.add(collar);
    }

    enableShadows(g);
    return g;
  };

  // --- Helper: Spine Segment ---
  const createSpineAssembly = () => {
    const g = new THREE.Group();
    const core = new THREE.Mesh(new THREE.CylinderGeometry(0.112, 0.105, 0.19, 24), darkCarbonMat);
    core.scale.set(1.08, 1, 0.78);
    core.position.y = 0.09;
    g.add(core);

    // Two articulated abdominal plates
    for (let i = 0; i < 2; i++) {
      const plate = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.052, 0.155), ceramicShellMat);
      plate.position.set(0, 0.045 + i * 0.072, 0.01);
      g.add(plate);
    }
    enableShadows(g);
    return g;
  };

  // --- Helper: Sculpted Thoracic Chest Cuirass ---
  const createChestAssembly = () => {
    const g = new THREE.Group();

    const chestPoints = [
      new THREE.Vector2(0.095, 0.0),
      new THREE.Vector2(0.135, 0.05),
      new THREE.Vector2(0.165, 0.13),
      new THREE.Vector2(0.15, 0.2),
      new THREE.Vector2(0.07, 0.22),
    ];
    const thoraxGeo = new THREE.LatheGeometry(chestPoints, 28);
    const thorax = new THREE.Mesh(thoraxGeo, ceramicShellMat);
    thorax.scale.set(1.12, 1, 0.74);
    g.add(thorax);

    // Sternum optical marker plate
    const sternumShape = new THREE.Shape();
    sternumShape.moveTo(-0.048, 0.05);
    sternumShape.lineTo(0.048, 0.05);
    sternumShape.lineTo(0.032, -0.055);
    sternumShape.lineTo(-0.032, -0.055);
    sternumShape.closePath();

    const sternumGeo = new THREE.ExtrudeGeometry(sternumShape, {
      depth: 0.018,
      bevelEnabled: true,
      bevelThickness: 0.005,
      bevelSize: 0.005,
      bevelSegments: 2,
    });
    sternumGeo.center();
    const sternum = new THREE.Mesh(sternumGeo, darkCarbonMat);
    sternum.position.set(0, 0.125, 0.118);
    sternum.rotation.x = -0.08;
    g.add(sternum);

    // Amber optical mocap beacon bar on chest
    const chestBeacon = new THREE.Mesh(new THREE.BoxGeometry(0.052, 0.012, 0.014), amberTrimMat);
    chestBeacon.position.set(0, 0.145, 0.131);
    g.add(chestBeacon);

    // Scapula dorsal ridge
    const dorsal = new THREE.Mesh(new THREE.BoxGeometry(0.13, 0.14, 0.04), darkCarbonMat);
    dorsal.position.set(0, 0.12, -0.105);
    g.add(dorsal);

    // Clavicle titanium yoke
    const yoke = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.022, 0.34, 16), titaniumJointMat);
    yoke.rotation.z = Math.PI / 2;
    yoke.position.set(0, 0.16, 0);
    g.add(yoke);

    enableShadows(g);
    return g;
  };

  // --- Helper: Neck & Head ---
  const createNeckAssembly = () => {
    const g = new THREE.Group();
    const column = new THREE.Mesh(new THREE.CylinderGeometry(0.042, 0.052, 0.11, 20), darkCarbonMat);
    column.position.y = 0.055;
    g.add(column);

    const ring = new THREE.Mesh(new THREE.TorusGeometry(0.05, 0.009, 10, 24), titaniumJointMat);
    ring.rotation.x = Math.PI / 2;
    ring.position.y = 0.02;
    g.add(ring);

    enableShadows(g);
    return g;
  };

  const createHeadAssembly = () => {
    const g = new THREE.Group();

    // Sculpted ceramic cranium via LatheGeometry
    const headProfile = [
      new THREE.Vector2(0.0, -0.02),
      new THREE.Vector2(0.048, -0.01),
      new THREE.Vector2(0.072, 0.04),
      new THREE.Vector2(0.088, 0.105),
      new THREE.Vector2(0.086, 0.165),
      new THREE.Vector2(0.062, 0.205),
      new THREE.Vector2(0.0, 0.218),
    ];
    const craniumGeo = new THREE.LatheGeometry(headProfile, 30);
    const cranium = new THREE.Mesh(craniumGeo, ceramicShellMat);
    cranium.scale.set(0.92, 1.0, 1.08);
    g.add(cranium);

    // Curved optical visor facing +Z
    const visorGeo = new THREE.CylinderGeometry(0.082, 0.078, 0.064, 24, 1, false, -Math.PI * 0.36, Math.PI * 0.72);
    const visor = new THREE.Mesh(visorGeo, visorGlassMat);
    visor.position.set(0, 0.112, 0.015);
    g.add(visor);

    // Acoustic ear pods
    for (const side of [-1, 1]) {
      const ear = new THREE.Mesh(new THREE.CylinderGeometry(0.024, 0.024, 0.02, 18), titaniumJointMat);
      ear.rotation.z = Math.PI / 2;
      ear.position.set(side * 0.084, 0.105, 0);
      g.add(ear);
    }

    // Precision-machined articulated facial expression assembly (driven by 52 ARKit/OpenXR blendshapes)
    const faceRig = new THREE.Group();
    faceRig.name = 'StudioFaceRig';

    // Articulated Left (+X) and Right (-X) Brow Bars
    const browGeo = new THREE.BoxGeometry(0.032, 0.007, 0.01);
    const browL = new THREE.Mesh(browGeo, amberTrimMat);
    browL.name = 'FaceBrowL';
    browL.position.set(0.026, 0.144, 0.091);
    browL.rotation.y = 0.24;
    faceRig.add(browL);

    const browR = new THREE.Mesh(browGeo, amberTrimMat);
    browR.name = 'FaceBrowR';
    browR.position.set(-0.026, 0.144, 0.091);
    browR.rotation.y = -0.24;
    faceRig.add(browR);

    // Luminous Optical Eye Apertures + Gaze Pupils (scale Y for blinks/wide, offset pupil for gaze)
    const makeEye = (name: string, pupilName: string, side: 1 | -1) => {
      const eyeGroup = new THREE.Group();
      eyeGroup.name = name;
      eyeGroup.position.set(side * 0.026, 0.116, 0.093);
      eyeGroup.rotation.y = side * 0.24;

      const iris = new THREE.Mesh(new THREE.CapsuleGeometry(0.0072, 0.01, 6, 12), opticGlowMat);
      iris.rotation.z = Math.PI / 2;
      iris.scale.set(1, 0.72, 0.45);
      eyeGroup.add(iris);

      const pupil = new THREE.Mesh(new THREE.SphereGeometry(0.0042, 10, 10), pupilMat);
      pupil.name = pupilName;
      pupil.position.set(0, 0, 0.0042);
      pupil.scale.set(1, 1, 0.45);
      eyeGroup.add(pupil);

      return eyeGroup;
    };

    faceRig.add(makeEye('FaceEyeL', 'FacePupilL', 1));
    faceRig.add(makeEye('FaceEyeR', 'FacePupilR', -1));

    // Articulated Jaw Pivot & Expressive Mouth Plate
    const jawPivot = new THREE.Group();
    jawPivot.name = 'FaceJaw';
    jawPivot.position.set(0, 0.056, 0.036);

    const jawGuard = new THREE.Mesh(new THREE.BoxGeometry(0.066, 0.03, 0.048), darkCarbonMat);
    jawGuard.position.set(0, -0.022, 0.022);
    jawPivot.add(jawGuard);

    // Lower expressive mouth lip bar attached to jaw
    const lowerLip = new THREE.Mesh(new THREE.BoxGeometry(0.036, 0.0055, 0.008), amberTrimMat);
    lowerLip.name = 'FaceMouthLower';
    lowerLip.position.set(0, -0.004, 0.048);
    jawPivot.add(lowerLip);

    faceRig.add(jawPivot);

    // Upper mouth lip bar + smile/frown corner actuators
    const upperLip = new THREE.Mesh(new THREE.BoxGeometry(0.038, 0.0055, 0.008), amberTrimMat);
    upperLip.name = 'FaceMouthUpper';
    upperLip.position.set(0, 0.062, 0.084);
    faceRig.add(upperLip);

    const cornerGeo = new THREE.BoxGeometry(0.011, 0.005, 0.008);
    const cornerL = new THREE.Mesh(cornerGeo, amberTrimMat);
    cornerL.name = 'FaceCornerL';
    cornerL.position.set(0.022, 0.06, 0.081);
    cornerL.rotation.y = 0.25;
    faceRig.add(cornerL);

    const cornerR = new THREE.Mesh(cornerGeo, amberTrimMat);
    cornerR.name = 'FaceCornerR';
    cornerR.position.set(-0.022, 0.06, 0.081);
    cornerR.rotation.y = -0.25;
    faceRig.add(cornerR);

    g.add(faceRig);

    enableShadows(g);
    return g;
  };

  // --- Helper: Sculpted Limb Segment along local axis ---
  const createLimbSegment = (
    axis: 'x+' | 'x-' | 'y-',
    length: number,
    rStart: number,
    rMid: number,
    rEnd: number,
    withAccentBand: boolean
  ) => {
    const g = new THREE.Group();

    // Titanium joint ball at origin
    const joint = new THREE.Mesh(new THREE.SphereGeometry(rStart * 1.04, 20, 16), titaniumJointMat);
    g.add(joint);

    // Sculpted ceramic shell via LatheGeometry along +Y, then oriented to axis
    const pts = [
      new THREE.Vector2(rStart * 0.72, length * 0.08),
      new THREE.Vector2(rMid, length * 0.34),
      new THREE.Vector2(rMid * 0.94, length * 0.68),
      new THREE.Vector2(rEnd * 0.85, length * 0.92),
    ];
    const shellGeo = new THREE.LatheGeometry(pts, 22);
    const shell = new THREE.Mesh(shellGeo, ceramicShellMat);

    // Inner dark carbon structural rod
    const rod = new THREE.Mesh(new THREE.CylinderGeometry(rEnd * 0.62, rStart * 0.62, length * 0.9, 14), darkCarbonMat);
    rod.position.y = length * 0.48;

    const orientGroup = new THREE.Group();
    orientGroup.add(shell);
    orientGroup.add(rod);

    if (withAccentBand) {
      const band = new THREE.Mesh(new THREE.TorusGeometry(rMid * 0.99, 0.0055, 10, 24), amberTrimMat);
      band.rotation.x = Math.PI / 2;
      band.position.y = length * 0.5;
      orientGroup.add(band);
    }

    if (axis === 'x+') {
      orientGroup.rotation.z = -Math.PI / 2;
    } else if (axis === 'x-') {
      orientGroup.rotation.z = Math.PI / 2;
    } else if (axis === 'y-') {
      orientGroup.rotation.x = Math.PI;
    }

    g.add(orientGroup);
    enableShadows(g);
    return g;
  };

  // --- Helper: Articulated Hand ---
  const createHandAssembly = (side: 1 | -1) => {
    const g = new THREE.Group();
    const wrist = new THREE.Mesh(new THREE.SphereGeometry(0.028, 16, 14), titaniumJointMat);
    g.add(wrist);

    const palm = new THREE.Mesh(new THREE.BoxGeometry(0.085, 0.024, 0.068), ceramicShellMat);
    palm.position.set(side * 0.055, 0, 0);
    g.add(palm);

    const fingers = new THREE.Mesh(new THREE.BoxGeometry(0.068, 0.018, 0.062), darkCarbonMat);
    fingers.position.set(side * 0.122, -0.004, 0);
    g.add(fingers);

    const thumb = new THREE.Mesh(new THREE.BoxGeometry(0.045, 0.018, 0.02), darkCarbonMat);
    thumb.position.set(side * 0.055, -0.006, 0.045);
    thumb.rotation.y = side * -0.4;
    g.add(thumb);

    enableShadows(g);
    return g;
  };

  // --- Helper: Grounded Studio Boot (sole sits exactly at local y = -0.08 -> world y = 0.0) ---
  const createFootAssembly = () => {
    const g = new THREE.Group();
    // Foot bone is at world y = 0.08 (0.96 - 0.04 - 0.43 - 0.41 = 0.08)
    const ankle = new THREE.Mesh(new THREE.SphereGeometry(0.036, 16, 14), titaniumJointMat);
    g.add(ankle);

    const upperBoot = new THREE.Mesh(new THREE.BoxGeometry(0.086, 0.056, 0.195), ceramicShellMat);
    upperBoot.position.set(0, -0.034, 0.048);
    g.add(upperBoot);

    const toeCap = new THREE.Mesh(new THREE.BoxGeometry(0.082, 0.036, 0.062), darkCarbonMat);
    toeCap.position.set(0, -0.044, 0.158);
    g.add(toeCap);

    // Rubber sole flush with y = -0.08 (so bottom is at -0.08 -> world y = 0.0)
    const sole = new THREE.Mesh(new THREE.BoxGeometry(0.094, 0.018, 0.255), darkCarbonMat);
    sole.position.set(0, -0.071, 0.062);
    g.add(sole);

    enableShadows(g);
    return g;
  };

  // Attach composite sub-assemblies to their bones
  hips.add(createPelvisAssembly());
  spine.add(createSpineAssembly());
  chest.add(createChestAssembly());
  neck.add(createNeckAssembly());
  head.add(createHeadAssembly());

  // Shoulder caps
  for (const [bone, side] of [
    [leftShoulder, 1],
    [rightShoulder, -1],
  ] as const) {
    const pauldron = new THREE.Mesh(new THREE.SphereGeometry(0.056, 18, 14), ceramicShellMat);
    pauldron.scale.set(1.25, 0.85, 0.95);
    pauldron.position.set(side * 0.08, 0.01, 0);
    pauldron.castShadow = true;
    pauldron.receiveShadow = true;
    bone.add(pauldron);
  }

  leftUpperArm.add(createLimbSegment('x+', 0.28, 0.048, 0.05, 0.04, true));
  leftLowerArm.add(createLimbSegment('x+', 0.25, 0.038, 0.041, 0.03, false));
  leftHand.add(createHandAssembly(1));

  rightUpperArm.add(createLimbSegment('x-', 0.28, 0.048, 0.05, 0.04, true));
  rightLowerArm.add(createLimbSegment('x-', 0.25, 0.038, 0.041, 0.03, false));
  rightHand.add(createHandAssembly(-1));

  leftUpperLeg.add(createLimbSegment('y-', 0.43, 0.062, 0.072, 0.05, true));
  leftLowerLeg.add(createLimbSegment('y-', 0.41, 0.048, 0.054, 0.038, false));
  leftFoot.add(createFootAssembly());

  rightUpperLeg.add(createLimbSegment('y-', 0.43, 0.062, 0.072, 0.05, true));
  rightLowerLeg.add(createLimbSegment('y-', 0.41, 0.048, 0.054, 0.038, false));
  rightFoot.add(createFootAssembly());

  root.updateMatrixWorld(true);

  return { root, bones, skeletonRoot: hips };
}

/**
 * Generates a high-sharpness procedural capture-volume floor texture
 * with calibrated meter grid, concentric capture rings, and subtle radial vignette.
 */
export function createMocapStageFloor(maxAnisotropy: number): THREE.Group {
  const stageGroup = new THREE.Group();
  stageGroup.name = 'MocapVolumeStage';

  const size = 1024;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');

  if (ctx) {
    ctx.fillStyle = '#11151d';
    ctx.fillRect(0, 0, size, size);

    // Subtle radial gradient darkening toward edges
    const grad = ctx.createRadialGradient(size / 2, size / 2, 40, size / 2, size / 2, size / 2);
    grad.addColorStop(0, '#191f2b');
    grad.addColorStop(0.55, '#12161f');
    grad.addColorStop(1, '#0b0d11');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, size, size);

    // Fine 0.5m cartesian calibration grid
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.08)';
    ctx.lineWidth = 1;
    const step = size / 16;
    for (let i = 0; i <= 16; i++) {
      const p = i * step;
      ctx.beginPath();
      ctx.moveTo(p, 0);
      ctx.lineTo(p, size);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, p);
      ctx.lineTo(size, p);
      ctx.stroke();
    }

    // Center axes lines
    ctx.strokeStyle = 'rgba(245, 158, 11, 0.24)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(size / 2, size * 0.12);
    ctx.lineTo(size / 2, size * 0.88);
    ctx.stroke();

    ctx.strokeStyle = 'rgba(148, 163, 184, 0.18)';
    ctx.beginPath();
    ctx.moveTo(size * 0.12, size / 2);
    ctx.lineTo(size * 0.88, size / 2);
    ctx.stroke();

    // Concentric capture volume rings
    const radii = [size * 0.12, size * 0.24, size * 0.36];
    radii.forEach((r, idx) => {
      ctx.beginPath();
      ctx.arc(size / 2, size / 2, r, 0, Math.PI * 2);
      ctx.strokeStyle = idx === 0 ? 'rgba(245, 158, 11, 0.32)' : 'rgba(148, 163, 184, 0.14)';
      ctx.lineWidth = idx === 0 ? 2 : 1.2;
      ctx.stroke();
    });

    // Forward direction chevron (+Z)
    ctx.fillStyle = 'rgba(245, 158, 11, 0.45)';
    ctx.beginPath();
    ctx.moveTo(size / 2, size / 2 + size * 0.155);
    ctx.lineTo(size / 2 - 9, size / 2 + size * 0.132);
    ctx.lineTo(size / 2 + 9, size / 2 + size * 0.132);
    ctx.closePath();
    ctx.fill();
  }

  const floorTex = new THREE.CanvasTexture(canvas);
  floorTex.colorSpace = THREE.SRGBColorSpace;
  floorTex.anisotropy = maxAnisotropy;

  const floorGeo = new THREE.CircleGeometry(10, 64);
  floorGeo.rotateX(-Math.PI / 2);
  const floorMat = new THREE.MeshStandardMaterial({
    map: floorTex,
    roughness: 0.72,
    metalness: 0.12,
    polygonOffset: true,
    polygonOffsetFactor: 1,
    polygonOffsetUnits: 1,
  });
  const floor = new THREE.Mesh(floorGeo, floorMat);
  floor.receiveShadow = true;
  stageGroup.add(floor);

  // Radial soft contact shadow directly under the character (y = 0.002 to avoid Z-fighting)
  const shadowCanvas = document.createElement('canvas');
  shadowCanvas.width = 256;
  shadowCanvas.height = 256;
  const sCtx = shadowCanvas.getContext('2d');
  if (sCtx) {
    const sGrad = sCtx.createRadialGradient(128, 128, 10, 128, 128, 122);
    sGrad.addColorStop(0, 'rgba(0, 0, 0, 0.55)');
    sGrad.addColorStop(0.5, 'rgba(0, 0, 0, 0.22)');
    sGrad.addColorStop(1, 'rgba(0, 0, 0, 0)');
    sCtx.fillStyle = sGrad;
    sCtx.fillRect(0, 0, 256, 256);
  }
  const contactTex = new THREE.CanvasTexture(shadowCanvas);
  const contactPlane = new THREE.Mesh(
    new THREE.PlaneGeometry(1.4, 1.4),
    new THREE.MeshBasicMaterial({
      map: contactTex,
      transparent: true,
      depthWrite: false,
      opacity: 0.75,
    })
  );
  contactPlane.rotation.x = -Math.PI / 2;
  contactPlane.position.y = 0.003;
  contactPlane.name = 'ContactShadow';
  stageGroup.add(contactPlane);

  // Subtle architectural studio perimeter ring markers (8 low-profile floor light stanchions)
  const stanchionMat = new THREE.MeshStandardMaterial({
    color: 0x252c39,
    roughness: 0.35,
    metalness: 0.8,
  });
  const lensMat = new THREE.MeshBasicMaterial({ color: 0xf59e0b });
  const radius = 3.2;
  for (let i = 0; i < 8; i++) {
    const angle = (i / 8) * Math.PI * 2 + Math.PI / 8;
    const pod = new THREE.Group();
    const base = new THREE.Mesh(new THREE.CylinderGeometry(0.055, 0.075, 0.045, 16), stanchionMat);
    base.position.y = 0.0225;
    pod.add(base);

    const optic = new THREE.Mesh(new THREE.BoxGeometry(0.028, 0.01, 0.01), lensMat);
    optic.position.set(0, 0.042, -0.042);
    pod.add(optic);

    pod.position.set(Math.sin(angle) * radius, 0, Math.cos(angle) * radius);
    pod.lookAt(0, 0.04, 0);
    stageGroup.add(pod);
  }

  return stageGroup;
}
