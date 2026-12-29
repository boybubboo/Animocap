import * as THREE from 'three';
import type {
  BoneMapping,
  BoneOffsetConfig,
  CanonicalBoneId,
  FaceBlendshapes,
  MotionFrame,
  PoseLandmark3D,
  ReferenceScreenHip,
  RigDiagnostics,
  RigInfo,
  SolverSettings,
  StillPoseCalibration,
} from '../types/mocap';

// ============================================================================
// One-Euro Adaptive Low-Pass Filter (jitter-free when still, crisp when fast)
// ============================================================================

class OneEuroScalar {
  private prevX: number | null = null;
  private prevDx = 0;

  public filter(
    x: number,
    dt: number,
    minCutoff: number,
    beta: number,
    dCutoff = 1.0,
    deadband = 0
  ): number {
    if (this.prevX === null || dt <= 0) {
      this.prevX = x;
      this.prevDx = 0;
      return x;
    }
    // C1-continuous quadratic soft deadband suppresses sub-pixel micro-tremor without stepping
    let effectiveX = x;
    if (deadband > 0) {
      const err = Math.abs(x - this.prevX);
      if (err < deadband) {
        const t = err / deadband;
        effectiveX = this.prevX + (x - this.prevX) * (t * t);
      }
    }
    const clampedDt = Math.max(1 / 240, Math.min(0.15, dt));
    const dx = (effectiveX - this.prevX) / clampedDt;
    const alphaD = this.alpha(clampedDt, dCutoff);
    const dxHat = alphaD * dx + (1 - alphaD) * this.prevDx;
    const cutoff = minCutoff + beta * Math.abs(dxHat);
    const alphaX = this.alpha(clampedDt, cutoff);
    const xHat = alphaX * effectiveX + (1 - alphaX) * this.prevX;
    this.prevX = xHat;
    this.prevDx = dxHat;
    return xHat;
  }

  private alpha(dt: number, cutoff: number): number {
    const tau = 1 / (2 * Math.PI * Math.max(0.01, cutoff));
    return 1 / (1 + tau / dt);
  }

  public reset() {
    this.prevX = null;
    this.prevDx = 0;
  }
}

class OneEuroVec3 {
  private fx = new OneEuroScalar();
  private fy = new OneEuroScalar();
  private fz = new OneEuroScalar();

  public filter(
    target: THREE.Vector3,
    out: THREE.Vector3,
    dt: number,
    minCutoff: number,
    beta: number,
    deadband = 0
  ): THREE.Vector3 {
    out.set(
      this.fx.filter(target.x, dt, minCutoff, beta, 1.0, deadband),
      this.fy.filter(target.y, dt, minCutoff, beta, 1.0, deadband),
      this.fz.filter(target.z, dt, minCutoff, beta, 1.0, deadband)
    );
    return out;
  }

  public filterAnisotropic(
    target: THREE.Vector3,
    out: THREE.Vector3,
    dt: number,
    xyMinCutoff: number,
    xyBeta: number,
    zMinCutoff: number,
    zBeta: number,
    xyDeadband = 0,
    zDeadband = 0
  ): THREE.Vector3 {
    out.set(
      this.fx.filter(target.x, dt, xyMinCutoff, xyBeta, 1.0, xyDeadband),
      this.fy.filter(target.y, dt, xyMinCutoff, xyBeta, 1.0, xyDeadband),
      this.fz.filter(target.z, dt, zMinCutoff, zBeta, 1.0, zDeadband)
    );
    return out;
  }

  public reset() {
    this.fx.reset();
    this.fy.reset();
    this.fz.reset();
  }
}

// ============================================================================
// Universal Humanoid Bone Auto-Mapper (Mixamo, Rigify, Unreal, RPM, VRM, FBX)
// ============================================================================

const BONE_PATTERNS: Record<CanonicalBoneId, RegExp[]> = {
  hips: [/^hips$/i, /mixamorig.*hips$/i, /^pelvis$/i, /root.*hips/i, /def[-_.]?hips/i, /bip01.*pelvis/i, /hip$/i],
  spine: [/^spine$/i, /mixamorig.*spine$/i, /^spine[_.]?0?1$/i, /def[-_.]?spine$/i, /abdomen/i],
  chest: [/^chest$/i, /^upperchest$/i, /mixamorig.*spine2$/i, /mixamorig.*spine1$/i, /^spine[_.]?0?[23]$/i, /thorax/i, /torso/i],
  neck: [/^neck$/i, /mixamorig.*neck$/i, /^neck[_.]?0?1$/i, /def[-_.]?neck/i],
  head: [/^head$/i, /mixamorig.*head$/i, /^head[_.]?0?1$/i, /def[-_.]?head/i],

  leftShoulder: [/left.*shoulder/i, /shoulder.*l$/i, /clavicle.*l$/i, /l[_.]clavicle/i, /left.*clavicle/i, /mixamorig.*leftshoulder/i],
  leftUpperArm: [/left.*upper.*arm/i, /mixamorig.*leftarm$/i, /upper[_.]?arm.*l$/i, /upperarm[_.]?l$/i, /^leftarm$/i, /^l[_.]?upperarm/i, /^arm[_.]l$/i],
  leftLowerArm: [/left.*(lower.*arm|forearm)/i, /mixamorig.*leftforearm$/i, /forearm.*l$/i, /lowerarm[_.]?l$/i, /^leftforearm$/i, /^l[_.]?forearm/i],
  leftHand: [/left.*hand$/i, /mixamorig.*lefthand$/i, /hand[_.]?l$/i, /^l[_.]?hand$/i, /left.*wrist/i],

  rightShoulder: [/right.*shoulder/i, /shoulder.*r$/i, /clavicle.*r$/i, /r[_.]clavicle/i, /right.*clavicle/i, /mixamorig.*rightshoulder/i],
  rightUpperArm: [/right.*upper.*arm/i, /mixamorig.*rightarm$/i, /upper[_.]?arm.*r$/i, /upperarm[_.]?r$/i, /^rightarm$/i, /^r[_.]?upperarm/i, /^arm[_.]r$/i],
  rightLowerArm: [/right.*(lower.*arm|forearm)/i, /mixamorig.*rightforearm$/i, /forearm.*r$/i, /lowerarm[_.]?r$/i, /^rightforearm$/i, /^r[_.]?forearm/i],
  rightHand: [/right.*hand$/i, /mixamorig.*righthand$/i, /hand[_.]?r$/i, /^r[_.]?hand$/i, /right.*wrist/i],

  leftUpperLeg: [/left.*(upper.*leg|upleg|thigh)/i, /mixamorig.*leftupleg$/i, /thigh.*l$/i, /^l[_.]?thigh/i, /left.*hip$/i],
  leftLowerLeg: [/left.*(lower.*leg|leg|shin|calf)/i, /mixamorig.*leftleg$/i, /(shin|calf|lowerleg).*l$/i, /^l[_.]?(calf|shin)/i],
  leftFoot: [/left.*foot$/i, /mixamorig.*leftfoot$/i, /foot[_.]?l$/i, /^l[_.]?foot$/i, /left.*ankle/i],

  rightUpperLeg: [/right.*(upper.*leg|upleg|thigh)/i, /mixamorig.*rightupleg$/i, /thigh.*r$/i, /^r[_.]?thigh/i, /right.*hip$/i],
  rightLowerLeg: [/right.*(lower.*leg|leg|shin|calf)/i, /mixamorig.*rightleg$/i, /(shin|calf|lowerleg).*r$/i, /^r[_.]?(calf|shin)/i],
  rightFoot: [/right.*foot$/i, /mixamorig.*rightfoot$/i, /foot[_.]?r$/i, /^r[_.]?foot$/i, /right.*ankle/i],
};

function stripNamespace(name: string): string {
  const parts = name.split(':');
  return parts[parts.length - 1];
}

export function autoMapHumanoidBones(bones: THREE.Bone[]): {
  mapping: BoneMapping;
  detectedStandard: string;
} {
  const mapping: BoneMapping = {};
  const used = new Set<string>();

  const hasMixamo = bones.some((b) => /mixamorig/i.test(b.name));
  const hasUnreal = bones.some((b) => /thigh_l|upperarm_l|pelvis/i.test(b.name));
  const hasRigify = bones.some((b) => /DEF-|upper_arm\.L/i.test(b.name));
  const detectedStandard = hasMixamo
    ? 'Mixamo Humanoid'
    : hasUnreal
      ? 'Unreal Mannequin'
      : hasRigify
        ? 'Blender Rigify'
        : 'Standard Humanoid';

  for (const canonicalId of Object.keys(BONE_PATTERNS) as CanonicalBoneId[]) {
    const patterns = BONE_PATTERNS[canonicalId];
    let matched: THREE.Bone | undefined;

    for (const pat of patterns) {
      matched = bones.find((b) => {
        if (used.has(b.name)) return false;
        const clean = stripNamespace(b.name);
        if (/finger|thumb|index|middle|ring|pinky|toe|end|twist|roll|ik|target/i.test(clean)) return false;
        return pat.test(b.name) || pat.test(clean);
      });
      if (matched) break;
    }

    if (matched) {
      mapping[canonicalId] = matched.name;
      used.add(matched.name);
    }
  }

  return { mapping, detectedStandard };
}

// ============================================================================
// Calibrated Bone Rest State + 3-Axis Swing-Twist & Global Root Retargeting
// ============================================================================

interface CalibratedBone {
  bone: THREE.Bone;
  restLocalQuat: THREE.Quaternion;
  restWorldQuat: THREE.Quaternion;
  restLocalPos: THREE.Vector3;
  restWorldPos: THREE.Vector3;
  restWorldDir: THREE.Vector3; // Primary bone direction in rest pose
  restWorldPole: THREE.Vector3; // Orthogonalized secondary axis (bend plane / palm / knee pole)
  restBasisInv: THREE.Matrix4; // Inverse of rest orthonormal world frame for fast 3-axis delta
}

// Reusable scratch math objects (Zero GC inside render/retarget loop)
const _vA = new THREE.Vector3();
const _vB = new THREE.Vector3();
const _vC = new THREE.Vector3();
const _vD = new THREE.Vector3();
const _vDir = new THREE.Vector3();
const _vNextDir = new THREE.Vector3();
const _vPole = new THREE.Vector3();
const _vAxisX = new THREE.Vector3();
const _vAxisY = new THREE.Vector3();
const _vAxisZ = new THREE.Vector3();
const _vHipsX = new THREE.Vector3();
const _vHipsZ = new THREE.Vector3();
const _vChestX = new THREE.Vector3();
const _vChestY = new THREE.Vector3();
const _vChestZ = new THREE.Vector3();
const _vSwingPole = new THREE.Vector3();
const _vProjPole = new THREE.Vector3();
const _vCrossScratch = new THREE.Vector3();
const _vIkHip = new THREE.Vector3();
const _vIkKnee = new THREE.Vector3();
const _vIkAnkle = new THREE.Vector3();
const _vIkTarget = new THREE.Vector3();
const _vIkDir = new THREE.Vector3();
const _vIkBend = new THREE.Vector3();
const _vIkNewKnee = new THREE.Vector3();
const _vIkCurDir = new THREE.Vector3();
const _vIkNewDir = new THREE.Vector3();
const _mBasis = new THREE.Matrix4();
const _qWorldTarget = new THREE.Quaternion();
const _qDelta = new THREE.Quaternion();
const _qSwing = new THREE.Quaternion();
const _qTwist = new THREE.Quaternion();
const _qParentWorld = new THREE.Quaternion();
const _qParentInv = new THREE.Quaternion();
const _qLocalTarget = new THREE.Quaternion();
const _qOffset = new THREE.Quaternion();
const _qDirect = new THREE.Quaternion();
const _qIkCurWorld = new THREE.Quaternion();
const _qChestBasis = new THREE.Quaternion();
const _qHeadRel = new THREE.Quaternion();
const _qHeadTarget = new THREE.Quaternion();
const _qCalInv = new THREE.Quaternion();
const _qBoneOffset = new THREE.Quaternion();
const _qAdjustedTarget = new THREE.Quaternion();
const _qRelDelta = new THREE.Quaternion();
const _vRelAxis = new THREE.Vector3();
const _eHead = new THREE.Euler(0, 0, 0, 'YXZ');
const _eCal = new THREE.Euler(0, 0, 0, 'YXZ');
const _eBoneOffset = new THREE.Euler(0, 0, 0, 'YXZ');
const _vHeadRaw = new THREE.Vector3();
const _vHeadFiltered = new THREE.Vector3();
const _vArmElbow = new THREE.Vector3();
const _vArmWrist = new THREE.Vector3();
const _vArmIndex = new THREE.Vector3();
const _vArmPinky = new THREE.Vector3();
const _vArmRel = new THREE.Vector3();
const _vArmDelta = new THREE.Vector3();
const _vScaleTmp = new THREE.Vector3();
const _vHingeAxis = new THREE.Vector3();
const _vHingeFwd = new THREE.Vector3();
const _qArmFwd = new THREE.Quaternion();
const _qUpperOff = new THREE.Quaternion();
const _qUpperWorld = new THREE.Quaternion();
const _qUpperWorldInv = new THREE.Quaternion();
const _qUpperCarry = new THREE.Quaternion();
const _eUpperOff = new THREE.Euler(0, 0, 0, 'YXZ');
const _worldForward = new THREE.Vector3(0, 0, 1);
const _worldBack = new THREE.Vector3(0, 0, -1);
const _worldUp = new THREE.Vector3(0, 1, 0);

// Index lookup map to swap Left <-> Right canonical MediaPipe landmarks cleanly
const LR_SWAP_INDEX: number[] = (() => {
  const arr = Array.from({ length: 33 }, (_, i) => i);
  const pairs: Array<[number, number]> = [
    [1, 4], [2, 5], [3, 6], [7, 8], [9, 10],
    [11, 12], [13, 14], [15, 16], [17, 18], [19, 20], [21, 22],
    [23, 24], [25, 26], [27, 28], [29, 30], [31, 32],
  ];
  for (const [a, b] of pairs) {
    arr[a] = b;
    arr[b] = a;
  }
  return arr;
})();

interface FootPinState {
  locked: boolean;
  lockWeight: number;
  anchorPos: THREE.Vector3;
  prevFkPos: THREE.Vector3;
  hasPrevFk: boolean;
  prevScrX: number;
  prevScrY: number;
  hasPrevScr: boolean;
}

interface HandPinState {
  locked: boolean;
  lockWeight: number;
  anchorPos: THREE.Vector3;
  prevScrX: number;
  prevScrY: number;
  hasPrevScr: boolean;
  palmConf: number;
  prevChestFwd: number;
  hasPrevChestFwd: boolean;
}

// Non-foot anatomical clearances (meters) for kneeling, handstands, and horizontal floorwork
const FLOOR_CONTACT_JOINTS: Array<{ id: CanonicalBoneId; clearance: number }> = [
  { id: 'leftFoot', clearance: 0.08 },
  { id: 'rightFoot', clearance: 0.08 },
  { id: 'leftLowerLeg', clearance: 0.085 },
  { id: 'rightLowerLeg', clearance: 0.085 },
  { id: 'leftHand', clearance: 0.05 },
  { id: 'rightHand', clearance: 0.05 },
  { id: 'leftLowerArm', clearance: 0.075 },
  { id: 'rightLowerArm', clearance: 0.075 },
  { id: 'hips', clearance: 0.125 },
  { id: 'spine', clearance: 0.12 },
  { id: 'chest', clearance: 0.13 },
  { id: 'head', clearance: 0.125 },
];

function safeSetFromUnitVectors(from: THREE.Vector3, to: THREE.Vector3, fallbackAxis: THREE.Vector3, out: THREE.Quaternion) {
  const dot = from.dot(to);
  if (dot < -0.9995) {
    _vCrossScratch.copy(fallbackAxis);
    if (Math.abs(_vCrossScratch.dot(from)) > 0.95) {
      _vCrossScratch.set(0, 0, 1);
      if (Math.abs(_vCrossScratch.dot(from)) > 0.95) _vCrossScratch.set(1, 0, 0);
    }
    _vCrossScratch.crossVectors(from, _vCrossScratch).normalize();
    out.setFromAxisAngle(_vCrossScratch, Math.PI);
  } else {
    out.setFromUnitVectors(from, to);
  }
}

function buildOrthonormalBasis(primary: THREE.Vector3, secondaryHint: THREE.Vector3, outMatrix: THREE.Matrix4): boolean {
  _vAxisX.copy(primary);
  if (_vAxisX.lengthSq() < 1e-6) return false;
  _vAxisX.normalize();

  _vAxisZ.crossVectors(_vAxisX, secondaryHint);
  if (_vAxisZ.lengthSq() < 1e-6) return false;
  _vAxisZ.normalize();

  _vAxisY.crossVectors(_vAxisZ, _vAxisX).normalize();
  outMatrix.makeBasis(_vAxisX, _vAxisY, _vAxisZ);
  return true;
}

export class HumanoidRetargetSolver {
  public root: THREE.Object3D;
  public allBones: THREE.Bone[] = [];
  public mapping: BoneMapping = {};
  public calibrated: Partial<Record<CanonicalBoneId, CalibratedBone>> = {};
  public detectedRestPose: 'T-Pose' | 'A-Pose' = 'T-Pose';
  public detectedStandard = 'Standard Humanoid';
  public rootRestHipHeight = 0.96;
  public rootScale = 1.0;
  public hipsParentWorldScale = 1.0;
  public facingCorrected180 = false;
  public bindElbowPlaneDetected = false;

  private landmarkFilters: OneEuroVec3[] = Array.from({ length: 33 }, () => new OneEuroVec3());
  private filteredPoints: THREE.Vector3[] = Array.from({ length: 33 }, () => new THREE.Vector3());
  private rawPoints: THREE.Vector3[] = Array.from({ length: 33 }, () => new THREE.Vector3());
  private rootOffsetFilter = new OneEuroVec3();
  private filteredRootOffset = new THREE.Vector3();
  private rawRootOffset = new THREE.Vector3();

  // Floor contact, persistent foot & hand pinning, and pelvis anchor memory
  private prevPelvisY = 0;
  private pelvisPinOffsetX = 0;
  private pelvisPinOffsetZ = 0;
  private leftSoleHeight = 0.08;
  private rightSoleHeight = 0.08;
  private liveFloorY = 0;
  private headEulerFilter = new OneEuroVec3();
  private scaleFilter = new OneEuroScalar();
  private leftFootPin: FootPinState = {
    locked: false,
    lockWeight: 0,
    anchorPos: new THREE.Vector3(),
    prevFkPos: new THREE.Vector3(),
    hasPrevFk: false,
    prevScrX: 0,
    prevScrY: 0,
    hasPrevScr: false,
  };
  private rightFootPin: FootPinState = {
    locked: false,
    lockWeight: 0,
    anchorPos: new THREE.Vector3(),
    prevFkPos: new THREE.Vector3(),
    hasPrevFk: false,
    prevScrX: 0,
    prevScrY: 0,
    hasPrevScr: false,
  };
  private leftHandPin: HandPinState = {
    locked: false,
    lockWeight: 0,
    anchorPos: new THREE.Vector3(),
    prevScrX: 0,
    prevScrY: 0,
    hasPrevScr: false,
    palmConf: 0,
    prevChestFwd: 0.12,
    hasPrevChestFwd: false,
  };
  private rightHandPin: HandPinState = {
    locked: false,
    lockWeight: 0,
    anchorPos: new THREE.Vector3(),
    prevScrX: 0,
    prevScrY: 0,
    hasPrevScr: false,
    palmConf: 0,
    prevChestFwd: 0.12,
    hasPrevChestFwd: false,
  };

  // Back-to-camera facing hysteresis & stillness stabilizer memory
  private hasStableFacing = false;
  private stableFacingSign: 1 | -1 = 1;
  private facingFlipHoldSec = 0;
  private prevFacingVec = new THREE.Vector3(0, 0, 1);
  private prevMidShoulder = new THREE.Vector3();
  private hasPrevMidShoulder = false;

  private smoothedQuats: Partial<Record<CanonicalBoneId, THREE.Quaternion>> = {};
  private prevTwistAngles: Partial<Record<CanonicalBoneId, number>> = {};
  private activeBoneOffsets: Partial<Record<CanonicalBoneId, BoneOffsetConfig>> = {};

  // Universal facial morph targets (GLB/FBX ARKit/OpenXR/RPM/CC4) + Built-in StudioFaceRig parts
  private morphMeshes: THREE.Mesh[] = [];
  private morphBindings: Map<string, Array<{ mesh: THREE.Mesh; index: number }>> = new Map();
  private smoothedFace: FaceBlendshapes = {};
  private studioFace: {
    browL?: THREE.Object3D;
    browR?: THREE.Object3D;
    eyeL?: THREE.Object3D;
    eyeR?: THREE.Object3D;
    pupilL?: THREE.Object3D;
    pupilR?: THREE.Object3D;
    jaw?: THREE.Object3D;
    mouthUpper?: THREE.Object3D;
    mouthLower?: THREE.Object3D;
    cornerL?: THREE.Object3D;
    cornerR?: THREE.Object3D;
  } | null = null;

  constructor(root: THREE.Object3D, existingMapping?: BoneMapping) {
    this.root = root;
    this.collectBones();
    this.collectFacialTargets();
    const auto = autoMapHumanoidBones(this.allBones);
    this.detectedStandard = auto.detectedStandard;
    this.mapping = existingMapping ? { ...auto.mapping, ...existingMapping } : auto.mapping;
    this.calibrateRestPose();
  }

  private collectFacialTargets() {
    this.morphMeshes = [];
    this.morphBindings.clear();
    this.studioFace = null;

    const normalizeKey = (raw: string) =>
      raw
        .toLowerCase()
        .replace(/^blendshapes?\./, '')
        .replace(/^arkit[_.-]?/, '')
        .replace(/[^a-z0-9]/g, '');

    const studioParts: NonNullable<HumanoidRetargetSolver['studioFace']> = {};
    let foundStudioFace = false;

    this.root.traverse((obj) => {
      // Detect built-in Studio Mannequin articulated face assembly
      if (obj.name === 'FaceBrowL') { studioParts.browL = obj; foundStudioFace = true; }
      else if (obj.name === 'FaceBrowR') { studioParts.browR = obj; foundStudioFace = true; }
      else if (obj.name === 'FaceEyeL') { studioParts.eyeL = obj; foundStudioFace = true; }
      else if (obj.name === 'FaceEyeR') { studioParts.eyeR = obj; foundStudioFace = true; }
      else if (obj.name === 'FacePupilL') { studioParts.pupilL = obj; foundStudioFace = true; }
      else if (obj.name === 'FacePupilR') { studioParts.pupilR = obj; foundStudioFace = true; }
      else if (obj.name === 'FaceJaw') { studioParts.jaw = obj; foundStudioFace = true; }
      else if (obj.name === 'FaceMouthUpper') { studioParts.mouthUpper = obj; foundStudioFace = true; }
      else if (obj.name === 'FaceMouthLower') { studioParts.mouthLower = obj; foundStudioFace = true; }
      else if (obj.name === 'FaceCornerL') { studioParts.cornerL = obj; foundStudioFace = true; }
      else if (obj.name === 'FaceCornerR') { studioParts.cornerR = obj; foundStudioFace = true; }

      // Detect standard Three.js morph targets on uploaded GLB / FBX characters
      const mesh = obj as THREE.Mesh;
      if (mesh.isMesh && mesh.morphTargetDictionary && mesh.morphTargetInfluences) {
        const dict = mesh.morphTargetDictionary;
        const keys = Object.keys(dict);
        if (keys.length > 0) {
          this.morphMeshes.push(mesh);
          for (const rawKey of keys) {
            const norm = normalizeKey(rawKey);
            const idx = dict[rawKey];
            const list = this.morphBindings.get(norm) || [];
            list.push({ mesh, index: idx });
            this.morphBindings.set(norm, list);
          }
        }
      }
    });

    if (foundStudioFace) {
      this.studioFace = studioParts;
    }
  }

  public getMorphTargetMeshes(): THREE.Mesh[] {
    return this.morphMeshes;
  }

  public getFootPinStatus(): {
    leftLocked: boolean;
    rightLocked: boolean;
    leftAnchor: THREE.Vector3;
    rightAnchor: THREE.Vector3;
  } {
    return {
      leftLocked: this.leftFootPin.locked && this.leftFootPin.lockWeight > 0.35,
      rightLocked: this.rightFootPin.locked && this.rightFootPin.lockWeight > 0.35,
      leftAnchor: this.leftFootPin.anchorPos,
      rightAnchor: this.rightFootPin.anchorPos,
    };
  }

  private collectBones() {
    this.allBones = [];
    const seen = new Set<THREE.Bone>();
    this.root.traverse((obj) => {
      if ((obj as THREE.Bone).isBone && !seen.has(obj as THREE.Bone)) {
        seen.add(obj as THREE.Bone);
        this.allBones.push(obj as THREE.Bone);
      }
      const skinned = obj as THREE.SkinnedMesh;
      if (skinned.isSkinnedMesh && skinned.skeleton) {
        for (const b of skinned.skeleton.bones) {
          if (!seen.has(b)) {
            seen.add(b);
            this.allBones.push(b);
          }
        }
      }
    });
  }

  public updateMapping(newMapping: BoneMapping) {
    this.resetToRestPose();
    this.mapping = { ...newMapping };
    this.calibrateRestPose();
  }

  public calibrateRestPose() {
    this.root.updateMatrixWorld(true);
    this.calibrated = {};
    this.smoothedQuats = {};

    const findBone = (id: CanonicalBoneId): THREE.Bone | undefined => {
      const name = this.mapping[id];
      return name ? this.allBones.find((b) => b.name === name) : undefined;
    };

    const childHint: Partial<Record<CanonicalBoneId, CanonicalBoneId>> = {
      hips: 'spine',
      spine: 'chest',
      chest: 'neck',
      neck: 'head',
      leftShoulder: 'leftUpperArm',
      leftUpperArm: 'leftLowerArm',
      leftLowerArm: 'leftHand',
      rightShoulder: 'rightUpperArm',
      rightUpperArm: 'rightLowerArm',
      rightLowerArm: 'rightHand',
      leftUpperLeg: 'leftLowerLeg',
      leftLowerLeg: 'leftFoot',
      rightUpperLeg: 'rightLowerLeg',
      rightLowerLeg: 'rightFoot',
    };

    const defaultDir: Record<CanonicalBoneId, THREE.Vector3> = {
      hips: new THREE.Vector3(0, 1, 0),
      spine: new THREE.Vector3(0, 1, 0),
      chest: new THREE.Vector3(0, 1, 0),
      neck: new THREE.Vector3(0, 1, 0),
      head: new THREE.Vector3(0, 1, 0),
      leftShoulder: new THREE.Vector3(1, 0, 0),
      leftUpperArm: new THREE.Vector3(1, 0, 0),
      leftLowerArm: new THREE.Vector3(1, 0, 0),
      leftHand: new THREE.Vector3(1, 0, 0),
      rightShoulder: new THREE.Vector3(-1, 0, 0),
      rightUpperArm: new THREE.Vector3(-1, 0, 0),
      rightLowerArm: new THREE.Vector3(-1, 0, 0),
      rightHand: new THREE.Vector3(-1, 0, 0),
      leftUpperLeg: new THREE.Vector3(0, -1, 0),
      leftLowerLeg: new THREE.Vector3(0, -1, 0),
      leftFoot: new THREE.Vector3(0, 0, 1),
      rightUpperLeg: new THREE.Vector3(0, -1, 0),
      rightLowerLeg: new THREE.Vector3(0, -1, 0),
      rightFoot: new THREE.Vector3(0, 0, 1),
    };

    for (const id of Object.keys(BONE_PATTERNS) as CanonicalBoneId[]) {
      const bone = findBone(id);
      if (!bone) continue;

      const restWorldPos = new THREE.Vector3();
      const restWorldQuat = new THREE.Quaternion();
      bone.getWorldPosition(restWorldPos);
      bone.getWorldQuaternion(restWorldQuat);

      const restWorldDir = defaultDir[id].clone();
      const nextId = childHint[id];
      const childBone = nextId ? findBone(nextId) : undefined;
      if (childBone) {
        const childPos = new THREE.Vector3();
        childBone.getWorldPosition(childPos);
        const diff = childPos.sub(restWorldPos);
        if (diff.lengthSq() > 1e-6) {
          restWorldDir.copy(diff.normalize());
        }
      } else if (bone.children.length > 0) {
        const firstBoneChild = bone.children.find((c) => (c as THREE.Bone).isBone);
        if (firstBoneChild) {
          const childPos = new THREE.Vector3();
          firstBoneChild.getWorldPosition(childPos);
          const diff = childPos.sub(restWorldPos);
          if (diff.lengthSq() > 1e-6) {
            restWorldDir.copy(diff.normalize());
          }
        }
      }

      // Compute canonical anatomical rest-pose secondary pole axis (strictly orthogonal to restWorldDir)
      // Uses actual bind-pose pre-bent elbow plane when present on custom rigs!
      const restWorldPole = new THREE.Vector3(0, 0, 1);
      if (id === 'leftUpperArm' || id === 'rightUpperArm') {
        let usedBindBend = false;
        const lowerId: CanonicalBoneId = id === 'leftUpperArm' ? 'leftLowerArm' : 'rightLowerArm';
        const handId: CanonicalBoneId = id === 'leftUpperArm' ? 'leftHand' : 'rightHand';
        const lowerBone = findBone(lowerId);
        const handBone = findBone(handId);
        if (lowerBone && handBone) {
          const pElbow = new THREE.Vector3();
          const pWrist = new THREE.Vector3();
          lowerBone.getWorldPosition(pElbow);
          handBone.getWorldPosition(pWrist);
          const foreDir = pWrist.sub(pElbow);
          if (foreDir.lengthSq() > 1e-6) {
            foreDir.normalize();
            const bendCross = new THREE.Vector3().crossVectors(restWorldDir, foreDir);
            // Only trust bind-pose elbow plane when bind arms have a clear natural forward bend (> ~6°)
            if (bendCross.length() > 0.1) {
              const canonPole = new THREE.Vector3().crossVectors(restWorldDir, _worldForward);
              if (canonPole.lengthSq() > 1e-4 && bendCross.dot(canonPole) > 0) {
                restWorldPole.copy(bendCross).normalize();
                usedBindBend = true;
                this.bindElbowPlaneDetected = true;
              }
            }
          }
        }
        if (!usedBindBend) {
          restWorldPole.crossVectors(restWorldDir, _worldForward);
          if (restWorldPole.lengthSq() < 1e-4) restWorldPole.set(0, -1, 0);
          restWorldPole.normalize();
        }
      } else if (id === 'leftLowerArm' || id === 'rightLowerArm' || id === 'leftHand' || id === 'rightHand') {
        restWorldPole.copy(_worldForward);
      } else if (id === 'leftUpperLeg' || id === 'rightUpperLeg' || id === 'leftLowerLeg' || id === 'rightLowerLeg') {
        restWorldPole.crossVectors(restWorldDir, _worldBack);
        if (restWorldPole.lengthSq() < 1e-4) restWorldPole.set(1, 0, 0);
        restWorldPole.normalize();
      } else if (id === 'leftFoot' || id === 'rightFoot') {
        restWorldPole.copy(_worldUp);
      }

      // Orthogonalize restWorldPole against restWorldDir so swing-twist angle is exact
      restWorldPole.addScaledVector(restWorldDir, -restWorldPole.dot(restWorldDir));
      if (restWorldPole.lengthSq() > 1e-6) {
        restWorldPole.normalize();
      } else {
        restWorldPole.set(0, 0, 1);
      }

      const restBasis = new THREE.Matrix4();
      if (!buildOrthonormalBasis(restWorldDir, restWorldPole, restBasis)) {
        restBasis.identity();
      }
      const restBasisInv = restBasis.clone().invert();

      this.calibrated[id] = {
        bone,
        restLocalQuat: bone.quaternion.clone(),
        restWorldQuat,
        restLocalPos: bone.position.clone(),
        restWorldPos,
        restWorldDir,
        restWorldPole,
        restBasisInv,
      };
    }

    const lArm = this.calibrated.leftUpperArm;
    if (lArm) {
      this.detectedRestPose = lArm.restWorldDir.y < -0.25 ? 'A-Pose' : 'T-Pose';
    }

    const hipsCal = this.calibrated.hips;
    if (hipsCal) {
      this.rootRestHipHeight = hipsCal.restWorldPos.y;
      this.prevPelvisY = hipsCal.restLocalPos.y;
      // Measure TRUE world scale of hips' immediate parent (handles Blender/Mixamo FBX 0.01 Armature nodes!)
      if (hipsCal.bone.parent) {
        hipsCal.bone.parent.getWorldScale(_vScaleTmp);
        const avgScale = (Math.abs(_vScaleTmp.x) + Math.abs(_vScaleTmp.y) + Math.abs(_vScaleTmp.z)) / 3;
        this.hipsParentWorldScale = avgScale > 1e-5 ? avgScale : this.rootScale;
      } else {
        this.hipsParentWorldScale = this.rootScale;
      }
    }

    // Calibrate exact rig ankle-to-floor sole clearance from rest pose (0.08m for Studio Mannequin, exact for custom GLB/FBX)
    const lFootCal = this.calibrated.leftFoot;
    const rFootCal = this.calibrated.rightFoot;
    this.leftSoleHeight = lFootCal ? THREE.MathUtils.clamp(lFootCal.restWorldPos.y, 0.025, 0.22) : 0.08;
    this.rightSoleHeight = rFootCal ? THREE.MathUtils.clamp(rFootCal.restWorldPos.y, 0.025, 0.22) : 0.08;

    this.resetFilters();
  }

  /**
   * Detects if a newly loaded GLB/FBX character was exported facing -Z instead of +Z
   * (in +Z forward Three.js space, actor's Left side sits at +X and actor's Right side sits at -X).
   */
  public isBindFacingBackwards(): boolean {
    const lArm = this.calibrated.leftUpperArm;
    const rArm = this.calibrated.rightUpperArm;
    if (lArm && rArm) {
      const dx = lArm.restWorldPos.x - rArm.restWorldPos.x;
      if (Math.abs(dx) > 0.05) return dx < 0;
    }
    const lLeg = this.calibrated.leftUpperLeg;
    const rLeg = this.calibrated.rightUpperLeg;
    if (lLeg && rLeg) {
      const dx = lLeg.restWorldPos.x - rLeg.restWorldPos.x;
      if (Math.abs(dx) > 0.04) return dx < 0;
    }
    return false;
  }

  public resetToRestPose() {
    for (const cal of Object.values(this.calibrated)) {
      if (!cal) continue;
      cal.bone.quaternion.copy(cal.restLocalQuat);
      cal.bone.position.copy(cal.restLocalPos);
    }
    this.resetFaceToNeutral();
    this.root.updateMatrixWorld(true);
    this.resetFilters();
  }

  public resetFaceToNeutral() {
    this.smoothedFace = {};
    for (const mesh of this.morphMeshes) {
      if (!mesh.morphTargetInfluences) continue;
      for (let i = 0; i < mesh.morphTargetInfluences.length; i++) {
        mesh.morphTargetInfluences[i] = 0;
      }
    }
    if (this.studioFace) {
      const f = this.studioFace;
      if (f.browL) { f.browL.position.set(0.026, 0.144, 0.091); f.browL.rotation.set(0, 0.24, 0); }
      if (f.browR) { f.browR.position.set(-0.026, 0.144, 0.091); f.browR.rotation.set(0, -0.24, 0); }
      if (f.eyeL) f.eyeL.scale.set(1, 1, 1);
      if (f.eyeR) f.eyeR.scale.set(1, 1, 1);
      if (f.pupilL) f.pupilL.position.set(0, 0, 0.0042);
      if (f.pupilR) f.pupilR.position.set(0, 0, 0.0042);
      if (f.jaw) f.jaw.rotation.set(0, 0, 0);
      if (f.mouthUpper) { f.mouthUpper.position.set(0, 0.062, 0.084); f.mouthUpper.scale.set(1, 1, 1); }
      if (f.mouthLower) { f.mouthLower.position.set(0, -0.004, 0.048); f.mouthLower.scale.set(1, 1, 1); }
      if (f.cornerL) { f.cornerL.position.set(0.022, 0.06, 0.081); f.cornerL.rotation.set(0, 0.25, 0); }
      if (f.cornerR) { f.cornerR.position.set(-0.022, 0.06, 0.081); f.cornerR.rotation.set(0, -0.25, 0); }
    }
  }

  public resetFilters() {
    for (const f of this.landmarkFilters) f.reset();
    this.rootOffsetFilter.reset();
    this.headEulerFilter.reset();
    this.scaleFilter.reset();
    this.filteredRootOffset.set(0, 0, 0);
    this.pelvisPinOffsetX = 0;
    this.pelvisPinOffsetZ = 0;
    this.liveFloorY = 0;
    this.leftFootPin.locked = false;
    this.leftFootPin.lockWeight = 0;
    this.leftFootPin.hasPrevFk = false;
    this.leftFootPin.hasPrevScr = false;
    this.rightFootPin.locked = false;
    this.rightFootPin.lockWeight = 0;
    this.rightFootPin.hasPrevFk = false;
    this.rightFootPin.hasPrevScr = false;
    this.leftHandPin.locked = false;
    this.leftHandPin.lockWeight = 0;
    this.leftHandPin.hasPrevScr = false;
    this.leftHandPin.palmConf = 0;
    this.leftHandPin.prevChestFwd = 0.12;
    this.leftHandPin.hasPrevChestFwd = false;
    this.rightHandPin.locked = false;
    this.rightHandPin.lockWeight = 0;
    this.rightHandPin.hasPrevScr = false;
    this.rightHandPin.palmConf = 0;
    this.rightHandPin.prevChestFwd = 0.12;
    this.rightHandPin.hasPrevChestFwd = false;
    this.hasStableFacing = false;
    this.stableFacingSign = 1;
    this.facingFlipHoldSec = 0;
    this.prevFacingVec.set(0, 0, 1);
    this.hasPrevMidShoulder = false;
    this.smoothedQuats = {};
    this.prevTwistAngles = {};
    this.smoothedFace = {};
  }

  public getRigInfo(id: string, name: string, format: 'procedural' | 'glb' | 'fbx'): RigInfo {
    let meshCount = 0;
    let hasSkinning = false;
    this.root.traverse((obj) => {
      if ((obj as THREE.Mesh).isMesh) meshCount++;
      if ((obj as THREE.SkinnedMesh).isSkinnedMesh) hasSkinning = true;
    });

    const coreBones: Array<{ id: CanonicalBoneId; label: string }> = [
      { id: 'hips', label: 'Hips' },
      { id: 'spine', label: 'Spine' },
      { id: 'chest', label: 'Chest' },
      { id: 'head', label: 'Head' },
      { id: 'leftUpperArm', label: 'L Arm' },
      { id: 'leftLowerArm', label: 'L Forearm' },
      { id: 'rightUpperArm', label: 'R Arm' },
      { id: 'rightLowerArm', label: 'R Forearm' },
      { id: 'leftUpperLeg', label: 'L Thigh' },
      { id: 'leftLowerLeg', label: 'L Shin' },
      { id: 'rightUpperLeg', label: 'R Thigh' },
      { id: 'rightLowerLeg', label: 'R Shin' },
    ];
    const unmappedCoreBones = coreBones.filter((b) => !this.calibrated[b.id]).map((b) => b.label);
    const armatureScaleDetected =
      format !== 'procedural' &&
      this.rootScale > 1e-4 &&
      Math.abs(this.hipsParentWorldScale / this.rootScale - 1) > 0.12;

    const notes: string[] = [];
    if (this.facingCorrected180) notes.push('Auto-rotated 180° to face +Z camera');
    if (armatureScaleDetected) {
      notes.push(`Normalized internal Armature scale (${this.hipsParentWorldScale.toFixed(3)}×)`);
    }
    if (this.bindElbowPlaneDetected) notes.push('Calibrated bind-pose elbow plane');
    if (unmappedCoreBones.length > 0) {
      notes.push(`Unmapped: ${unmappedCoreBones.slice(0, 4).join(', ')}`);
    }

    const diagnostics: RigDiagnostics = {
      facingCorrected180: this.facingCorrected180,
      hipsParentWorldScale: this.hipsParentWorldScale,
      armatureScaleDetected,
      bindElbowPlaneDetected: this.bindElbowPlaneDetected,
      unmappedCoreBones,
      notes,
    };

    return {
      id,
      name,
      format,
      boneCount: this.allBones.length,
      mappedCount: Object.keys(this.calibrated).length,
      meshCount,
      hasSkinning,
      detectedStandard: this.detectedStandard,
      detectedRestPose: this.detectedRestPose,
      boneNames: this.allBones.map((b) => b.name),
      morphTargetCount: this.morphBindings.size,
      hasFacialMorphs: this.morphBindings.size > 0 || this.studioFace !== null,
      diagnostics,
    };
  }

  /**
   * Drives facial expressions across BOTH:
   *  - Any custom GLB/FBX character with ARKit / OpenXR / ReadyPlayerMe / CC4 morph targets
   *  - The built-in Studio Mannequin's articulated StudioFaceRig (brows, optical eyes, gaze, jaw/mouth)
   */
  public applyFaceBlendshapes(
    blendshapes: FaceBlendshapes | undefined,
    dt: number,
    settings: SolverSettings
  ) {
    const gain = settings.faceExpressionGain ?? 1.0;
    const rate = dt > 0 ? 1 - Math.exp(-24 * dt) : 1;

    if (!blendshapes) {
      // Smoothly decay expressions back toward neutral if frame has no face data
      const keys = Object.keys(this.smoothedFace);
      if (keys.length === 0) return;
      for (let i = 0; i < keys.length; i++) {
        const k = keys[i];
        const next = this.smoothedFace[k] * (1 - rate * 0.5);
        this.smoothedFace[k] = next < 0.004 ? 0 : next;
      }
    } else {
      for (const k of Object.keys(blendshapes)) {
        const target = THREE.MathUtils.clamp((blendshapes[k] ?? 0) * gain, 0, 1);
        const prev = this.smoothedFace[k] ?? target;
        // Keep blinks extra snappy
        const alpha = k.startsWith('eyeBlink') ? Math.min(1, rate * 1.4) : rate;
        this.smoothedFace[k] = prev + (target - prev) * alpha;
      }
    }

    const s = this.smoothedFace;
    const val = (k: string) => s[k] ?? 0;
    const mirror = settings.mirror;

    // 1. Custom GLB / FBX morph targets
    if (this.morphBindings.size > 0) {
      for (const k of Object.keys(s)) {
        const weight = s[k];
        // Swap Left/Right channel names when actor mirror is enabled
        const effectiveKey = mirror
          ? k.endsWith('Left')
            ? `${k.slice(0, -4)}Right`
            : k.endsWith('Right')
              ? `${k.slice(0, -5)}Left`
              : k
          : k;
        const norm = effectiveKey.toLowerCase().replace(/[^a-z0-9]/g, '');
        const bindings = this.morphBindings.get(norm);
        if (bindings) {
          for (let i = 0; i < bindings.length; i++) {
            const b = bindings[i];
            if (b.mesh.morphTargetInfluences) {
              b.mesh.morphTargetInfluences[b.index] = weight;
            }
          }
        }
      }
    }

    // 2. Built-in Studio Mannequin articulated face assembly
    if (this.studioFace) {
      const f = this.studioFace;
      const blinkL = val(mirror ? 'eyeBlinkRight' : 'eyeBlinkLeft');
      const blinkR = val(mirror ? 'eyeBlinkLeft' : 'eyeBlinkRight');
      const wideL = val(mirror ? 'eyeWideRight' : 'eyeWideLeft');
      const wideR = val(mirror ? 'eyeWideLeft' : 'eyeWideRight');
      const squintL = val(mirror ? 'eyeSquintRight' : 'eyeSquintLeft');
      const squintR = val(mirror ? 'eyeSquintLeft' : 'eyeSquintRight');

      const browInner = val('browInnerUp');
      const browUpL = val(mirror ? 'browOuterUpRight' : 'browOuterUpLeft');
      const browUpR = val(mirror ? 'browOuterUpLeft' : 'browOuterUpRight');
      const browDownL = val(mirror ? 'browDownRight' : 'browDownLeft');
      const browDownR = val(mirror ? 'browDownLeft' : 'browDownRight');

      const jawOpen = val('jawOpen');
      const smileL = val(mirror ? 'mouthSmileRight' : 'mouthSmileLeft');
      const smileR = val(mirror ? 'mouthSmileLeft' : 'mouthSmileRight');
      const frownL = val(mirror ? 'mouthFrownRight' : 'mouthFrownLeft');
      const frownR = val(mirror ? 'mouthFrownLeft' : 'mouthFrownRight');
      const pucker = val('mouthPucker');
      const funnel = val('mouthFunnel');

      const lookInL = val(mirror ? 'eyeLookInRight' : 'eyeLookInLeft');
      const lookOutL = val(mirror ? 'eyeLookOutRight' : 'eyeLookOutLeft');
      const lookUpL = val(mirror ? 'eyeLookUpRight' : 'eyeLookUpLeft');
      const lookDownL = val(mirror ? 'eyeLookDownRight' : 'eyeLookDownLeft');

      const lookInR = val(mirror ? 'eyeLookInLeft' : 'eyeLookInRight');
      const lookOutR = val(mirror ? 'eyeLookOutLeft' : 'eyeLookOutRight');
      const lookUpR = val(mirror ? 'eyeLookUpLeft' : 'eyeLookUpRight');
      const lookDownR = val(mirror ? 'eyeLookDownLeft' : 'eyeLookDownRight');

      // Eye blink / squint / wide aperture scaling
      if (f.eyeL) {
        const syL = THREE.MathUtils.clamp(1.0 - blinkL * 0.9 - squintL * 0.35 + wideL * 0.38, 0.08, 1.42);
        f.eyeL.scale.set(1.0 + squintL * 0.08, syL, 1);
      }
      if (f.eyeR) {
        const syR = THREE.MathUtils.clamp(1.0 - blinkR * 0.9 - squintR * 0.35 + wideR * 0.38, 0.08, 1.42);
        f.eyeR.scale.set(1.0 + squintR * 0.08, syR, 1);
      }

      // Pupil gaze tracking
      if (f.pupilL) {
        const gx = (lookOutL - lookInL) * 0.0045;
        const gy = (lookUpL - lookDownL) * 0.003;
        f.pupilL.position.set(gx, gy, 0.0042);
      }
      if (f.pupilR) {
        const gx = (lookInR - lookOutR) * 0.0045;
        const gy = (lookUpR - lookDownR) * 0.003;
        f.pupilR.position.set(gx, gy, 0.0042);
      }

      // Articulated brow bars (lift, furrow, tilt)
      if (f.browL) {
        const dyL = (browInner * 0.55 + browUpL * 0.65 - browDownL * 0.75) * 0.014;
        const rzL = (browUpL - browInner * 0.6) * 0.25 + browDownL * 0.28;
        f.browL.position.set(0.026 - browDownL * 0.0025, 0.144 + dyL, 0.091);
        f.browL.rotation.set(0, 0.24, rzL);
      }
      if (f.browR) {
        const dyR = (browInner * 0.55 + browUpR * 0.65 - browDownR * 0.75) * 0.014;
        const rzR = -(browUpR - browInner * 0.6) * 0.25 - browDownR * 0.28;
        f.browR.position.set(-0.026 + browDownR * 0.0025, 0.144 + dyR, 0.091);
        f.browR.rotation.set(0, -0.24, rzR);
      }

      // Articulated jaw hinge + lip width/pucker
      if (f.jaw) {
        f.jaw.rotation.x = THREE.MathUtils.clamp((jawOpen * 0.44 + funnel * 0.14), 0, 0.52);
      }
      const mouthWidthScale = THREE.MathUtils.clamp(
        1.0 + (smileL + smileR) * 0.14 - pucker * 0.42 - funnel * 0.22,
        0.52,
        1.28
      );
      if (f.mouthUpper) {
        f.mouthUpper.position.set(0, 0.062 + funnel * 0.003, 0.084 + pucker * 0.005);
        f.mouthUpper.scale.set(mouthWidthScale, 1 + funnel * 0.25, 1);
      }
      if (f.mouthLower) {
        f.mouthLower.position.set(0, -0.004 - jawOpen * 0.004, 0.048 + pucker * 0.005);
        f.mouthLower.scale.set(mouthWidthScale, 1 + funnel * 0.25, 1);
      }

      // Smile / frown mouth corners
      if (f.cornerL) {
        const liftL = (smileL - frownL) * 0.009;
        const pullL = smileL * 0.005 - pucker * 0.007;
        f.cornerL.position.set(0.022 + pullL, 0.06 + liftL - jawOpen * 0.004, 0.081 + pucker * 0.003);
        f.cornerL.rotation.set(0, 0.25, (smileL - frownL) * 0.55);
      }
      if (f.cornerR) {
        const liftR = (smileR - frownR) * 0.009;
        const pullR = smileR * 0.005 - pucker * 0.007;
        f.cornerR.position.set(-0.022 - pullR, 0.06 + liftR - jawOpen * 0.004, 0.081 + pucker * 0.003);
        f.cornerR.rotation.set(0, -0.25, -(smileR - frownR) * 0.55);
      }
    }
  }

  /**
   * Captures a neutral Still-Pose Calibration from any paused video frame or live pose.
   * Records torso pitch/yaw/roll bias (corrects camera tilt & posture lean), neutral head angle,
   * standing floor baseline (floorY), and actor torso scale so subsequent motion is zeroed accurately.
   */
  public captureStillPoseCalibration(
    frame: Pick<MotionFrame, 'worldLandmarks' | 'landmarks' | 'headRotation'>,
    settings: SolverSettings,
    label: string,
    aspect = 16 / 9
  ): StillPoseCalibration | null {
    const wl = frame.worldLandmarks;
    if (!wl || wl.length < 33) return null;
    const mirrorSign = settings.mirror ? -1 : 1;
    const iLSh = settings.mirror ? 12 : 11;
    const iRSh = settings.mirror ? 11 : 12;
    const iLHip = settings.mirror ? 24 : 23;
    const iRHip = settings.mirror ? 23 : 24;
    const iLEar = settings.mirror ? 8 : 7;
    const iREar = settings.mirror ? 7 : 8;
    const iLEye = settings.mirror ? 5 : 2;
    const iREye = settings.mirror ? 2 : 5;

    const scr = frame.landmarks && frame.landmarks.length >= 33 ? frame.landmarks : null;
    let floorY: number | undefined;
    let torsoHeight: number | undefined;

    // 1. Measure standing 2D floor line and torso scale
    let isTrue2D = false;
    if (scr) {
      const mHipX = (scr[iLHip].x + scr[iRHip].x) * 0.5;
      const mHipY = (scr[iLHip].y + scr[iRHip].y) * 0.5;
      const mShX = (scr[iLSh].x + scr[iRSh].x) * 0.5;
      const mShY = (scr[iLSh].y + scr[iRSh].y) * 0.5;
      const tLen = Math.hypot((mShX - mHipX) * aspect, mShY - mHipY);
      isTrue2D = Math.hypot(mHipX, mHipY) > 0.12 && tLen > 0.05;
      if (isTrue2D) {
        torsoHeight = tLen;
        let maxFootY = -Infinity;
        for (const idx of [27, 28, 29, 30, 31, 32]) {
          if ((scr[idx].visibility ?? 1) > 0.25 && scr[idx].y > maxFootY) {
            maxFootY = scr[idx].y;
          }
        }
        if (Number.isFinite(maxFootY)) floorY = maxFootY;
      }
    }

    // 2. Measure neutral torso pitch / yaw / roll relative to upright camera-facing stance
    const midHip = new THREE.Vector3(
      (wl[iLHip].x + wl[iRHip].x) * 0.5 * mirrorSign,
      -(wl[iLHip].y + wl[iRHip].y) * 0.5,
      -(wl[iLHip].z + wl[iRHip].z) * 0.5
    );
    const midSh = new THREE.Vector3(
      (wl[iLSh].x + wl[iRSh].x) * 0.5 * mirrorSign,
      -(wl[iLSh].y + wl[iRSh].y) * 0.5,
      -(wl[iLSh].z + wl[iRSh].z) * 0.5
    );
    const up = midSh.clone().sub(midHip);
    let torsoPitchOffset = 0;
    let torsoRollOffset = 0;
    let torsoYawOffset = 0;

    if (up.lengthSq() > 1e-5) {
      up.normalize();
      // Pitch (forward/back lean) & Roll (sideways tilt)
      torsoPitchOffset = THREE.MathUtils.clamp(Math.atan2(up.z, Math.max(0.2, up.y)), -0.45, 0.45);
      torsoRollOffset = THREE.MathUtils.clamp(-Math.atan2(up.x, Math.max(0.2, up.y)), -0.45, 0.45);
    }

    const shX = new THREE.Vector3(
      (wl[iLSh].x - wl[iRSh].x) * mirrorSign,
      -(wl[iLSh].y - wl[iRSh].y),
      -(wl[iLSh].z - wl[iRSh].z)
    );
    if (shX.lengthSq() > 1e-5) {
      shX.normalize();
      // Only zero modest standing camera-angle yaw bias (< 35 deg) so back-to-camera isn't inverted
      if (shX.x > 0.5) {
        torsoYawOffset = THREE.MathUtils.clamp(Math.atan2(-shX.z, shX.x), -0.6, 0.6);
      }
    }

    // 3. Measure neutral head pitch / yaw / roll
    let headPitchOffset = 0;
    let headYawOffset = 0;
    let headRollOffset = 0;
    if (frame.headRotation) {
      headPitchOffset = THREE.MathUtils.clamp(frame.headRotation[0], -0.6, 0.6);
      headYawOffset = THREE.MathUtils.clamp(frame.headRotation[1] * mirrorSign, -0.7, 0.7);
      headRollOffset = THREE.MathUtils.clamp(frame.headRotation[2] * mirrorSign, -0.5, 0.5);
    } else if (isTrue2D && scr) {
      const sNose = scr[0];
      const sLEar = scr[iLEar];
      const sREar = scr[iREar];
      const sLEye = scr[iLEye];
      const sREye = scr[iREye];
      const earDx = (sLEar.x - sREar.x) * aspect;
      const earDy = sLEar.y - sREar.y;
      const earSpan = Math.hypot(earDx, earDy);
      const eyeDx = (sLEye.x - sREye.x) * aspect;
      const eyeDy = sLEye.y - sREye.y;
      const eyeSpan = Math.hypot(eyeDx, eyeDy);
      const headScale = Math.max(earSpan, eyeSpan * 1.95, (torsoHeight ?? 0.28) * 0.34, 0.035);
      if (earSpan > 0.015) {
        const axX = earDx / earSpan;
        const axY = earDy / earSpan;
        const midEarX = (sLEar.x + sREar.x) * 0.5;
        const midEarY = (sLEar.y + sREar.y) * 0.5;
        const nRelX = (sNose.x - midEarX) * aspect;
        const nRelY = sNose.y - midEarY;
        const dnX = -axY;
        const dnY = axX;
        const signDn = dnY >= 0 ? 1 : -1;
        headYawOffset = THREE.MathUtils.clamp(((nRelX * axX + nRelY * axY) / headScale) * 1.95, -0.65, 0.65);
        headPitchOffset = THREE.MathUtils.clamp(
          (((nRelX * dnX * signDn + nRelY * dnY * signDn) / headScale) - 0.07) * 2.15,
          -0.55,
          0.55
        );
      }
      if (eyeSpan > 0.015) {
        headRollOffset = THREE.MathUtils.clamp(-Math.atan2(eyeDy, eyeDx) * mirrorSign, -0.45, 0.45);
      }
    }

    return {
      capturedAt: Date.now(),
      label,
      torsoPitchOffset,
      torsoRollOffset,
      torsoYawOffset,
      headPitchOffset,
      headYawOffset,
      headRollOffset,
      floorY,
      torsoHeight,
    };
  }

  /**
   * Renders the rig in its calibrated neutral Rest Pose WITH all Rig Structure & Per-Bone Offsets applied.
   * Lets users sculpt exact shoulder clearance, stance width, spine posture, floor height, and individual bone angles live.
   */
  public applyPreviewRestPose(settings: SolverSettings) {
    this.activeBoneOffsets = settings.boneOffsets || {};
    const rigStruct = settings.rigStructure;
    const armRad = THREE.MathUtils.degToRad((settings.armOffsetDeg || 0) + (rigStruct?.armSpreadDeg || 0));
    const armFwdRad = THREE.MathUtils.degToRad(rigStruct?.armForwardDeg || 0);
    const legRad = THREE.MathUtils.degToRad(rigStruct?.legSpreadDeg || 0);
    const spineRad = THREE.MathUtils.degToRad(rigStruct?.spinePitchDeg || 0);
    const floorShiftM = (rigStruct?.floorOffsetCm || 0) * 0.01;

    const order: CanonicalBoneId[] = [
      'hips',
      'spine',
      'chest',
      'neck',
      'head',
      'leftShoulder',
      'leftUpperArm',
      'leftLowerArm',
      'leftHand',
      'rightShoulder',
      'rightUpperArm',
      'rightLowerArm',
      'rightHand',
      'leftUpperLeg',
      'leftLowerLeg',
      'leftFoot',
      'rightUpperLeg',
      'rightLowerLeg',
      'rightFoot',
    ];

    for (const id of order) {
      const cal = this.calibrated[id];
      if (!cal) continue;
      cal.bone.position.copy(cal.restLocalPos);
      _qDelta.identity();
      if (id === 'spine' && Math.abs(spineRad) > 1e-4) {
        _qDelta.setFromAxisAngle(_vHipsX.set(1, 0, 0), spineRad * 0.45);
      } else if (id === 'chest' && Math.abs(spineRad) > 1e-4) {
        _qDelta.setFromAxisAngle(_vHipsX.set(1, 0, 0), spineRad * 0.55);
      } else if (id === 'leftUpperArm') {
        if (Math.abs(armRad) > 1e-4) _qDelta.setFromAxisAngle(_worldForward, armRad);
        if (Math.abs(armFwdRad) > 1e-4) {
          _qArmFwd.setFromAxisAngle(_vHipsX.set(1, 0, 0), -armFwdRad);
          _qDelta.premultiply(_qArmFwd);
        }
      } else if (id === 'rightUpperArm') {
        if (Math.abs(armRad) > 1e-4) _qDelta.setFromAxisAngle(_worldForward, -armRad);
        if (Math.abs(armFwdRad) > 1e-4) {
          _qArmFwd.setFromAxisAngle(_vHipsX.set(1, 0, 0), -armFwdRad);
          _qDelta.premultiply(_qArmFwd);
        }
      } else if (id === 'leftUpperLeg' && Math.abs(legRad) > 1e-4) {
        _qDelta.setFromAxisAngle(_worldForward, legRad);
      } else if (id === 'rightUpperLeg' && Math.abs(legRad) > 1e-4) {
        _qDelta.setFromAxisAngle(_worldForward, -legRad);
      }
      this.applyWorldDeltaToBone(id, cal, _qDelta, 1.0, 0, 0);
      cal.bone.updateMatrixWorld(true);
    }

    const hipsCal = this.calibrated.hips;
    if (hipsCal) {
      const invScale = this.hipsParentWorldScale > 1e-5 ? 1 / this.hipsParentWorldScale : 1;
      hipsCal.bone.position.y = hipsCal.restLocalPos.y + floorShiftM * invScale;
      hipsCal.bone.updateMatrixWorld(true);
    }
  }

  /**
   * Retargeting Engine v2 Pose Solver:
   *  1) Direct 6-DoF Meta ActionMesh v2 / SMPL-X / Google GNM per-joint quaternions & root position
   *  2) True 1-DOF Anatomical Elbow & Knee Hinges + Continuous Unwrapped Swing-Twist (zero 140° snap cutoffs)
   *  3) Chest-Relative Signed Cross-Body Continuity + Elliptical Torso Clearance Shield
   *  4) Phase-Matched One-Euro Filtering + Auto-Measured Actor Limb Ratios + IK-Synced Leg Memory
   */
  public applyPoseFrame(
    frame: Pick<
      MotionFrame,
      'worldLandmarks' | 'landmarks' | 'jointQuaternions' | 'rootPosition' | 'faceBlendshapes' | 'headRotation'
    >,
    dt: number,
    settings: SolverSettings,
    referenceScreenHip?: ReferenceScreenHip
  ) {
    this.activeBoneOffsets = settings.boneOffsets || {};

    // Static Rest Pose Sculpting Preview (applies structure + all per-bone offsets live)
    if (settings.previewRestPose) {
      this.applyPreviewRestPose(settings);
      return;
    }

    // Drive facial morph targets / StudioFaceRig whenever face blendshapes exist (or decay cleanly to neutral)
    this.applyFaceBlendshapes(frame.faceBlendshapes, dt, settings);

    // Fast-path: Native 6-DoF per-joint quaternions from Meta ActionMesh v2 / SMPL-X CUDA bridge
    if (frame.jointQuaternions && Object.keys(frame.jointQuaternions).length >= 6) {
      this.applyDirect6DoF(frame.jointQuaternions, frame.rootPosition, dt, settings);
      return;
    }

    const worldLandmarks = frame.worldLandmarks;
    if (!worldLandmarks || worldLandmarks.length < 33) return;

    const mirrorSign = settings.mirror ? -1 : 1;

    // 0. Real-Time Back-to-Camera Facing Hysteresis Guard
    // Detects instantaneous wide-shoulder 180° Necker-cube flips before they reach the One-Euro filters
    let flipCompensate = false;
    if (settings.backFacingStabilizer) {
      const rawLSh = worldLandmarks[settings.mirror ? 12 : 11];
      const rawRSh = worldLandmarks[settings.mirror ? 11 : 12];
      const rawLHip = worldLandmarks[settings.mirror ? 24 : 23];
      const rawRHip = worldLandmarks[settings.mirror ? 23 : 24];

      _vAxisX.set(
        (rawLSh.x - rawRSh.x) * mirrorSign,
        -(rawLSh.y - rawRSh.y),
        -(rawLSh.z - rawRSh.z)
      );
      _vAxisY.set(
        ((rawLSh.x + rawRSh.x) * 0.5 - (rawLHip.x + rawRHip.x) * 0.5) * mirrorSign,
        -(((rawLSh.y + rawRSh.y) * 0.5) - ((rawLHip.y + rawRHip.y) * 0.5)),
        -(((rawLSh.z + rawRSh.z) * 0.5) - ((rawLHip.z + rawRHip.z) * 0.5))
      );

      if (_vAxisX.lengthSq() > 1e-5 && _vAxisY.lengthSq() > 1e-5) {
        _vAxisX.normalize();
        _vAxisY.normalize();
        _vAxisZ.crossVectors(_vAxisX, _vAxisY);
        if (_vAxisZ.lengthSq() > 1e-5) {
          _vAxisZ.normalize();
          if (!this.hasStableFacing) {
            this.hasStableFacing = true;
            this.stableFacingSign = _vAxisZ.z >= 0 ? 1 : -1;
            this.prevFacingVec.copy(_vAxisZ);
            this.facingFlipHoldSec = 0;
          } else if (_vAxisZ.z * this.stableFacingSign < -0.22 && dt > 0) {
            // Did the actor pass naturally through side profile, or instantaneously flip front <-> back?
            const throughSide = Math.abs(this.prevFacingVec.x) > 0.62 || Math.abs(_vAxisZ.x) > 0.72;
            this.facingFlipHoldSec += throughSide ? dt * 3.2 : dt;
            if (this.facingFlipHoldSec >= 0.42) {
              this.stableFacingSign = _vAxisZ.z >= 0 ? 1 : -1;
              this.facingFlipHoldSec = 0;
              this.prevFacingVec.copy(_vAxisZ);
            } else {
              flipCompensate = true;
            }
          } else {
            this.facingFlipHoldSec = Math.max(0, this.facingFlipHoldSec - dt * 2.5);
            this.prevFacingVec.lerp(_vAxisZ, dt > 0 ? Math.min(1, dt * 10) : 1).normalize();
          }
        }
      }
    }

    const iLShoulder = settings.mirror ? 12 : 11;
    const iRShoulder = settings.mirror ? 11 : 12;
    const iLElbow = settings.mirror ? 14 : 13;
    const iRElbow = settings.mirror ? 13 : 14;
    const iLWrist = settings.mirror ? 16 : 15;
    const iRWrist = settings.mirror ? 15 : 16;
    const iLPinky = settings.mirror ? 18 : 17;
    const iRPinky = settings.mirror ? 17 : 18;
    const iLIndex = settings.mirror ? 20 : 19;
    const iRIndex = settings.mirror ? 19 : 20;
    const iLHip = settings.mirror ? 24 : 23;
    const iRHip = settings.mirror ? 23 : 24;
    const iLKnee = settings.mirror ? 26 : 25;
    const iRKnee = settings.mirror ? 25 : 26;
    const iLAnkle = settings.mirror ? 28 : 27;
    const iRAnkle = settings.mirror ? 27 : 28;
    const iLHeel = settings.mirror ? 30 : 29;
    const iRHeel = settings.mirror ? 29 : 30;
    const iLFoot = settings.mirror ? 32 : 31;
    const iRFoot = settings.mirror ? 31 : 32;
    const iLEar = settings.mirror ? 8 : 7;
    const iREar = settings.mirror ? 7 : 8;
    const iLEye = settings.mirror ? 5 : 2;
    const iREye = settings.mirror ? 2 : 5;

    // 0b. 2D-Locked 3D Skeleton Fusion!
    // Video 2D landmarks (the dots & bones overlaid on the video) are pixel-accurate & rock-steady,
    // whereas monocular 3D worldLandmarks have noisy Z-depth & drifting X/Y.
    // Fusing pixel-accurate 2D (X, Y) with heavily damped, bone-length-constrained 3D Z makes the
    // 3D mannequin match the video overlay cleanly while eliminating whole-body monocular jitter.
    const screenAspect = referenceScreenHip?.aspect ?? 16 / 9;
    const scrLms = frame.landmarks && frame.landmarks.length >= 33 ? frame.landmarks : null;
    const getScr = (idx: number) => scrLms![flipCompensate ? LR_SWAP_INDEX[idx] : idx];

    let isTrueScreen2D = false;
    let sMidHipX = 0.5;
    let sMidHipY = 0.5;
    let curScrTorsoH = referenceScreenHip?.torsoHeight ?? 0.28;
    let metersPerScreenUnit = 1.7;

    if (scrLms) {
      const sLH = getScr(iLHip);
      const sRH = getScr(iRHip);
      const sLS = getScr(iLShoulder);
      const sRS = getScr(iRShoulder);
      sMidHipX = (sLH.x + sRH.x) * 0.5;
      sMidHipY = (sLH.y + sRH.y) * 0.5;
      const measuredT = Math.hypot(
        ((sLS.x + sRS.x) * 0.5 - sMidHipX) * screenAspect,
        (sLS.y + sRS.y) * 0.5 - sMidHipY
      );
      if (measuredT > 0.05) curScrTorsoH = measuredT;

      // True normalized 2D image landmarks sit near [0..1] (unlike hip-centered metric worldLandmarks near 0,0)
      isTrueScreen2D =
        Math.hypot(sMidHipX, sMidHipY) > 0.12 &&
        sMidHipX > -0.35 &&
        sMidHipX < 1.35 &&
        sMidHipY > -0.35 &&
        sMidHipY < 1.35 &&
        curScrTorsoH > 0.05;

      if (isTrueScreen2D) {
        const targetTorsoScale = referenceScreenHip
          ? Math.max(referenceScreenHip.torsoHeight * 0.88, curScrTorsoH)
          : curScrTorsoH;
        const smoothTorsoScale =
          dt > 0 ? this.scaleFilter.filter(targetTorsoScale, dt, 0.8, 0.15) : targetTorsoScale;
        metersPerScreenUnit = 0.48 / Math.max(0.08, smoothTorsoScale);
      }
    }

    const wLHipRaw = worldLandmarks[flipCompensate ? LR_SWAP_INDEX[iLHip] : iLHip];
    const wRHipRaw = worldLandmarks[flipCompensate ? LR_SWAP_INDEX[iRHip] : iRHip];
    const wMidHipZ = (wLHipRaw.z + wRHipRaw.z) * 0.5;
    const depthGain = THREE.MathUtils.clamp(settings.rigStructure?.depthGain ?? 0.85, 0, 1.5);

    // Phase-Matched One-Euro Landmark Filtering (Retargeting Engine v2):
    // Keeps X, Y, and Z moving in lockstep so forward arm swings & cross-body reaches never lag behind X
    // and accidentally cut through the chest before Z catches up!
    const xyMinCutoff = THREE.MathUtils.lerp(2.8, 0.58, settings.smoothing);
    const xyBeta = THREE.MathUtils.lerp(1.15, 0.18, settings.smoothing);
    const zMinCutoff = xyMinCutoff * 0.88;
    const zBeta = xyBeta * 0.85;
    const xyDeadband = THREE.MathUtils.lerp(0.001, 0.0055, settings.smoothing);
    const zDeadband = THREE.MathUtils.lerp(0.003, 0.013, settings.smoothing);

    for (let i = 0; i < 33; i++) {
      const srcIdx = flipCompensate ? LR_SWAP_INDEX[i] : i;
      const wLm = worldLandmarks[srcIdx];
      const wx = wLm.x * mirrorSign;
      const wy = -wLm.y;
      const wz = -(wLm.z - wMidHipZ) * depthGain;

      let rx = wx;
      let ry = wy;
      if (isTrueScreen2D) {
        const sLm = scrLms![srcIdx];
        const vis2d = sLm.visibility ?? 1;
        const x2d = (sLm.x - sMidHipX) * screenAspect * metersPerScreenUnit * mirrorSign;
        const y2d = -(sLm.y - sMidHipY) * metersPerScreenUnit;
        // Trust pixel-accurate 2D landmarks strongly whenever visible (90% 2D / 10% 3D)
        const w2d = THREE.MathUtils.smoothstep(vis2d, 0.18, 0.52) * 0.9;
        rx = THREE.MathUtils.lerp(wx, x2d, w2d);
        ry = THREE.MathUtils.lerp(wy, y2d, w2d);
      }

      this.rawPoints[i].set(rx, ry, wz);
      const isFingerOrFootTip = (i >= 17 && i <= 22) || (i >= 29 && i <= 32);
      if (dt > 0 && settings.smoothing > 0.01) {
        const mult = isFingerOrFootTip ? 0.72 : 1.0;
        this.landmarkFilters[i].filterAnisotropic(
          this.rawPoints[i],
          this.filteredPoints[i],
          dt,
          xyMinCutoff * mult,
          xyBeta * mult,
          zMinCutoff * mult,
          zBeta * mult,
          xyDeadband,
          zDeadband
        );
      } else {
        this.filteredPoints[i].copy(this.rawPoints[i]);
      }
    }

    const p = this.filteredPoints;

    // 0c. Auto-Proportioned Kinematic Bone-Length Z-Consistency (uses real measured actor limb ratios!)
    if (isTrueScreen2D) {
      const ratios = referenceScreenHip?.actorLimbRatios;
      const refHipW = ratios?.hipWidth ?? 0.23;
      const refShW = ratios?.shoulderWidth ?? 0.36;
      const refUArm = ratios?.upperArm ?? 0.29;
      const refFArm = ratios?.forearm ?? 0.26;
      const refThigh = ratios?.thigh ?? 0.43;
      const refShin = ratios?.shin ?? 0.41;

      const clampPairZ = (idxA: number, idxB: number, refWidth: number, floorZ: number) => {
        const pa = p[idxA];
        const pb = p[idxB];
        const w2d = Math.hypot(pa.x - pb.x, pa.y - pb.y);
        const dzMax = Math.max(
          floorZ,
          Math.sqrt(Math.max(0, refWidth * refWidth - Math.min(w2d, refWidth) ** 2))
        );
        const dz = pa.z - pb.z;
        const clamped = THREE.MathUtils.clamp(dz, -dzMax, dzMax);
        const targetDz = THREE.MathUtils.lerp(dz, clamped, 0.8);
        const midZ = (pa.z + pb.z) * 0.5;
        pa.z = midZ + targetDz * 0.5;
        pb.z = midZ - targetDz * 0.5;
      };
      clampPairZ(iLHip, iRHip, refHipW, 0.045);
      clampPairZ(iLShoulder, iRShoulder, refShW, 0.065);

      const enforceLimbZ = (parentIdx: number, childIdx: number, refLen: number, downstream: number[]) => {
        const pa = p[parentIdx];
        const pb = p[childIdx];
        const len2d = Math.hypot(pb.x - pa.x, pb.y - pa.y);
        const effRef = Math.max(refLen, len2d * 1.03);
        const dzMax = Math.sqrt(Math.max(0.0036, effRef * effRef - Math.min(len2d, effRef * 0.98) ** 2));
        const dz = pb.z - pa.z;
        const clamped = THREE.MathUtils.clamp(dz, -dzMax * 1.06, dzMax * 1.06);
        const shiftZ = (clamped - dz) * 0.78;
        pb.z += shiftZ;
        for (let k = 0; k < downstream.length; k++) {
          p[downstream[k]].z += shiftZ;
        }
      };

      enforceLimbZ(iLShoulder, iLElbow, refUArm, [iLWrist, iLIndex, iLPinky]);
      enforceLimbZ(iLElbow, iLWrist, refFArm, [iLIndex, iLPinky]);
      enforceLimbZ(iRShoulder, iRElbow, refUArm, [iRWrist, iRIndex, iRPinky]);
      enforceLimbZ(iRElbow, iRWrist, refFArm, [iRIndex, iRPinky]);

      enforceLimbZ(iLHip, iLKnee, refThigh, [iLAnkle, iLHeel, iLFoot]);
      enforceLimbZ(iLKnee, iLAnkle, refShin, [iLHeel, iLFoot]);
      enforceLimbZ(iRHip, iRKnee, refThigh, [iRAnkle, iRHeel, iRFoot]);
      enforceLimbZ(iRKnee, iRAnkle, refShin, [iRHeel, iRFoot]);
    }

    const midHip = _vA.copy(p[iLHip]).add(p[iRHip]).multiplyScalar(0.5);
    const midShoulder = _vB.copy(p[iLShoulder]).add(p[iRShoulder]).multiplyScalar(0.5);

    // Measure torso stillness so standing still back-to-camera receives extra anti-wobble damping
    let torsoSpeed = 1.0;
    if (this.hasPrevMidShoulder && dt > 0.001) {
      torsoSpeed = midShoulder.distanceTo(this.prevMidShoulder) / dt;
    }
    this.prevMidShoulder.copy(midShoulder);
    this.hasPrevMidShoulder = true;

    const isBackToCamera = settings.backFacingStabilizer && this.hasStableFacing && this.stableFacingSign < 0;
    const backStillBoost = isBackToCamera && torsoSpeed < 0.16 ? 0.3 : isBackToCamera ? 0.12 : 0;
    const torsoSmoothing = Math.min(0.94, settings.smoothing + backStillBoost);

    // 1. Fuse Screen-Space Global Root Trajectory (Walk X, Drop/Jump Y, Depth Z) — rotation-invariant for floorwork!
    this.rawRootOffset.set(0, 0, 0);
    if (settings.rootMotionScale > 0) {
      if (settings.globalRootTracking && frame.landmarks && frame.landmarks.length >= 25 && referenceScreenHip) {
        const aspect = referenceScreenHip.aspect ?? 16 / 9;
        const sLHip = frame.landmarks[iLHip];
        const sRHip = frame.landmarks[iRHip];
        const sLSh = frame.landmarks[iLShoulder];
        const sRSh = frame.landmarks[iRShoulder];
        const hipScrX = (sLHip.x + sRHip.x) * 0.5;
        const hipScrY = (sLHip.y + sRHip.y) * 0.5;
        const shScrX = (sLSh.x + sRSh.x) * 0.5;
        const shScrY = (sLSh.y + sRSh.y) * 0.5;
        const curTorsoLen = Math.max(0.06, Math.hypot((hipScrX - shScrX) * aspect, hipScrY - shScrY));
        const metersPerScreenUnit = 0.48 / Math.max(0.08, referenceScreenHip.torsoHeight);

        const dxScreen = (hipScrX - referenceScreenHip.x) * mirrorSign * aspect;
        const dyScreen = referenceScreenHip.y - hipScrY;
        const scaleRatio = THREE.MathUtils.clamp(curTorsoLen / Math.max(0.08, referenceScreenHip.torsoHeight), 0.65, 1.55);
        const dzMeters = (scaleRatio - 1.0) * 1.1;

        this.rawRootOffset.set(
          THREE.MathUtils.clamp(dxScreen * metersPerScreenUnit, -1.8, 1.8),
          THREE.MathUtils.clamp(dyScreen * metersPerScreenUnit, -1.05, 0.85),
          THREE.MathUtils.clamp(dzMeters, -1.2, 1.2)
        );
      } else {
        this.rawRootOffset.set(midHip.x * 0.45, 0, midHip.z * 0.35);
      }
      if (dt > 0) {
        this.rootOffsetFilter.filter(this.rawRootOffset, this.filteredRootOffset, dt, 1.6, 0.4);
      } else {
        this.filteredRootOffset.copy(this.rawRootOffset);
      }
    } else {
      this.filteredRootOffset.set(0, 0, 0);
    }

    // 2. Solve Hips (Pelvis) orthonormal basis — lock +Y spine axis FIRST so horizontal/inverted bodies align 100%!
    const hipsCal = this.calibrated.hips;
    _vHipsX.set(1, 0, 0);
    _vHipsZ.set(0, 0, 1);
    let torsoUprightness = 1.0;

    if (hipsCal) {
      _vAxisY.copy(midShoulder).sub(midHip);
      if (_vAxisY.lengthSq() > 1e-6) {
        _vAxisY.normalize();
        torsoUprightness = _vAxisY.y;

        _vAxisX.copy(p[iLHip]).sub(p[iRHip]);
        if (_vAxisX.lengthSq() < 0.015) {
          _vC.copy(p[iLShoulder]).sub(p[iRShoulder]);
          if (_vC.lengthSq() > 1e-5) _vAxisX.addScaledVector(_vC, 0.6);
        }
        if (_vAxisX.lengthSq() > 1e-6) {
          _vAxisX.normalize();
          _vAxisZ.crossVectors(_vAxisX, _vAxisY);
          if (_vAxisZ.lengthSq() < 1e-4) {
            _vAxisZ.set(0, 0, isBackToCamera ? -1 : 1);
          } else {
            _vAxisZ.normalize();
          }
          _vAxisX.crossVectors(_vAxisY, _vAxisZ).normalize();
          _vHipsX.copy(_vAxisX);
          _vHipsZ.copy(_vAxisZ);

          _mBasis.makeBasis(_vAxisX, _vAxisY, _vAxisZ);
          _qDelta.setFromRotationMatrix(_mBasis);

          // Apply captured Still-Pose neutral torso calibration (zeroes out camera tilt / posture bias)
          const stillCal = settings.stillPoseCalibration;
          if (stillCal) {
            _eCal.set(-stillCal.torsoPitchOffset, -stillCal.torsoYawOffset, -stillCal.torsoRollOffset, 'YXZ');
            _qCalInv.setFromEuler(_eCal);
            _qDelta.premultiply(_qCalInv);
          }

          this.applyWorldDeltaToBone('hips', hipsCal, _qDelta, 1.0, dt, torsoSmoothing);
        }
      }

      const invScale = this.hipsParentWorldScale > 1e-5 ? 1 / this.hipsParentWorldScale : 1;
      hipsCal.bone.position.x =
        hipsCal.restLocalPos.x + (this.filteredRootOffset.x * settings.rootMotionScale + this.pelvisPinOffsetX) * invScale;
      hipsCal.bone.position.z =
        hipsCal.restLocalPos.z + (this.filteredRootOffset.z * settings.rootMotionScale + this.pelvisPinOffsetZ) * invScale;
      hipsCal.bone.updateMatrixWorld(true);
    }

    // 3. Solve Spine & Chest twist/lean from shoulder-line vs hip-line (locking true torso +Y axis)
    const spineCal = this.calibrated.spine;
    const chestCal = this.calibrated.chest;
    _vChestX.copy(_vHipsX);
    _vChestY.set(0, 1, 0);
    _vChestZ.copy(_vHipsZ);

    _vAxisY.copy(midShoulder).sub(midHip);
    _vAxisX.copy(p[iLShoulder]).sub(p[iRShoulder]);
    if (_vAxisY.lengthSq() > 1e-6 && _vAxisX.lengthSq() > 1e-6) {
      _vAxisY.normalize();
      _vAxisX.normalize();
      _vAxisZ.crossVectors(_vAxisX, _vAxisY);
      if (_vAxisZ.lengthSq() > 1e-5) {
        _vAxisZ.normalize();
        _vAxisX.crossVectors(_vAxisY, _vAxisZ).normalize();

        _vChestX.copy(_vAxisX);
        _vChestY.copy(_vAxisY);
        _vChestZ.copy(_vAxisZ);

        _mBasis.makeBasis(_vAxisX, _vAxisY, _vAxisZ);
        _qDelta.setFromRotationMatrix(_mBasis);

        const stillCal = settings.stillPoseCalibration;
        if (stillCal) {
          _eCal.set(-stillCal.torsoPitchOffset, -stillCal.torsoYawOffset, -stillCal.torsoRollOffset, 'YXZ');
          _qCalInv.setFromEuler(_eCal);
          _qDelta.premultiply(_qCalInv);
        }

        const spinePitchRad = THREE.MathUtils.degToRad(settings.rigStructure?.spinePitchDeg ?? 0);
        if (Math.abs(spinePitchRad) > 1e-4) {
          _qOffset.setFromAxisAngle(_vChestX, spinePitchRad);
          _qDelta.premultiply(_qOffset);
        }

        if (spineCal) {
          this.applyWorldDeltaToBone('spine', spineCal, _qDelta, 0.5, dt, torsoSmoothing);
          spineCal.bone.updateMatrixWorld(true);
        }
        if (chestCal) {
          this.applyWorldDeltaToBone('chest', chestCal, _qDelta, 0.95, dt, torsoSmoothing);
          chestCal.bone.updateMatrixWorld(true);
        }
      }
    }

    // 4. Solve Chest-Relative Clavicles / Shoulder Shrug (safe at all 360° & horizontal body angles)
    if (settings.poleVectorTwist) {
      this.solveClavicle('leftShoulder', p[iLShoulder], p[iLElbow], 1, dt, settings.smoothing);
      this.solveClavicle('rightShoulder', p[iRShoulder], p[iRElbow], -1, dt, settings.smoothing);
    }

    // 5. Expressive 3-Axis Neck & Head Solver (Nod / Turn / Tilt — works on BOTH Google GNM & Meta ActionMesh v2!)
    const headCal = this.calibrated.head;
    const neckCal = this.calibrated.neck;
    const noseVis = worldLandmarks[0]?.visibility ?? 0.8;
    const midEar = _vC.copy(p[iLEar]).add(p[iREar]).multiplyScalar(0.5);
    const noseFwdDot = _vD.copy(p[0]).sub(midEar).dot(_vChestZ);
    const headOccludedBack = isBackToCamera && (noseVis < 0.52 || noseFwdDot < 0.002);

    _mBasis.makeBasis(_vChestX, _vChestY, _vChestZ);
    _qChestBasis.setFromRotationMatrix(_mBasis);

    if (headOccludedBack) {
      // Face is turned away from camera — align head/neck smoothly with chest heading
      if (neckCal) {
        this.applyWorldDeltaToBone('neck', neckCal, _qChestBasis, 0.4, dt, torsoSmoothing);
        neckCal.bone.updateMatrixWorld(true);
      }
      if (headCal) {
        this.applyWorldDeltaToBone('head', headCal, _qChestBasis, 0.85, dt, torsoSmoothing);
        headCal.bone.updateMatrixWorld(true);
      }
    } else {
      let targetPitch = 0;
      let targetYaw = 0;
      let targetRoll = 0;
      let isWorldSpaceHead = false;

      if (frame.headRotation) {
        // Priority A: Exact 478-landmark 3D face mesh head pose (Google GNM + Face)
        targetPitch = THREE.MathUtils.clamp(frame.headRotation[0], -0.88, 0.92);
        targetYaw = THREE.MathUtils.clamp(frame.headRotation[1] * mirrorSign, -1.25, 1.25);
        targetRoll = THREE.MathUtils.clamp(frame.headRotation[2] * mirrorSign, -0.72, 0.72);
        isWorldSpaceHead = true;
      } else if (scrLms) {
        // Priority B: Universal 2D+3D Projective Head Pose (works on Meta ActionMesh v2, Browser GPU & distant full-body shots!)
        const sNose = getScr(0);
        const sLEar = getScr(iLEar);
        const sREar = getScr(iREar);
        const sLEye = getScr(iLEye);
        const sREye = getScr(iREye);
        const sLSh = getScr(iLShoulder);
        const sRSh = getScr(iRShoulder);
        const sLHip = getScr(iLHip);
        const sRHip = getScr(iRHip);

        const midEarX = (sLEar.x + sREar.x) * 0.5;
        const midEarY = (sLEar.y + sREar.y) * 0.5;
        const earDx = (sLEar.x - sREar.x) * screenAspect;
        const earDy = sLEar.y - sREar.y;
        const earSpan = Math.hypot(earDx, earDy);

        const eyeDx = (sLEye.x - sREye.x) * screenAspect;
        const eyeDy = sLEye.y - sREye.y;
        const eyeSpan = Math.hypot(eyeDx, eyeDy);

        const shDx = (sLSh.x - sRSh.x) * screenAspect;
        const shDy = sLSh.y - sRSh.y;
        const shSpan = Math.hypot(shDx, shDy);

        // Robust head width scale that never collapses during side-profile turns
        const headScale = Math.max(earSpan, eyeSpan * 1.95, shSpan * 0.42, curScrTorsoH * 0.34, 0.035);

        // Oriented 2D head-left axis (earR -> earL, falling back to eyeR -> eyeL or shR -> shL)
        let axX = earSpan > headScale * 0.35 ? earDx : eyeSpan > 0.015 ? eyeDx : shDx;
        let axY = earSpan > headScale * 0.35 ? earDy : eyeSpan > 0.015 ? eyeDy : shDy;
        const axLen = Math.hypot(axX, axY);

        if (axLen > 1e-4) {
          axX /= axLen;
          axY /= axLen;

          // Build 2D face-down axis aligned with torso-down direction
          let dnX = -axY;
          let dnY = axX;
          const torsoDownX = ((sLHip.x + sRHip.x) * 0.5 - (sLSh.x + sRSh.x) * 0.5) * screenAspect;
          const torsoDownY = (sLHip.y + sRHip.y) * 0.5 - (sLSh.y + sRSh.y) * 0.5;
          if (dnX * torsoDownX + dnY * torsoDownY < 0) {
            dnX = -dnX;
            dnY = -dnY;
          }

          // Project Nose relative to MidEar onto head-left (Yaw) and head-down (Pitch)
          const noseRelX = (sNose.x - midEarX) * screenAspect;
          const noseRelY = sNose.y - midEarY;
          const yawProj = (noseRelX * axX + noseRelY * axY) / headScale;
          const pitchProj = (noseRelX * dnX + noseRelY * dnY) / headScale;

          // Also include 3D ear-axis yaw delta relative to chest for smooth 3D reinforcement
          _vAxisX.copy(p[iLEar]).sub(p[iREar]);
          let yaw3d = 0;
          if (_vAxisX.lengthSq() > 1e-5) {
            _vAxisX.normalize();
            const cDot = THREE.MathUtils.clamp(_vAxisX.dot(_vChestX), -1, 1);
            const sDot = THREE.MathUtils.clamp(-_vAxisX.dot(_vChestZ), -1, 1);
            yaw3d = Math.atan2(sDot, cDot);
          }

          // Neutral standing gaze puts nose ~0.07 headWidths below ear-midpoint line
          const rawYaw2d = THREE.MathUtils.clamp(yawProj * 1.95, -1.25, 1.25);
          targetYaw = THREE.MathUtils.clamp(rawYaw2d * 0.78 + yaw3d * 0.22, -1.25, 1.25);
          targetPitch = THREE.MathUtils.clamp((pitchProj - 0.07) * 2.15, -0.82, 0.88);

          // Relative Head Roll = eye-line angle minus shoulder-line angle
          if (eyeSpan > 0.015 && shSpan > 0.03) {
            const eyeAng = Math.atan2(eyeDy, eyeDx);
            const shAng = Math.atan2(shDy, shDx);
            let relRoll = eyeAng - shAng;
            while (relRoll > Math.PI) relRoll -= Math.PI * 2;
            while (relRoll < -Math.PI) relRoll += Math.PI * 2;
            // Convert 2D screen CW angle (+Y down) into right-handed +Z roll
            targetRoll = THREE.MathUtils.clamp(-relRoll * mirrorSign, -0.65, 0.65);
          }
        }
      } else {
        // Fallback: 3D ear/nose basis when no 2D landmarks exist
        _vAxisX.copy(p[iLEar]).sub(p[iREar]);
        _vAxisZ.copy(p[0]).sub(midEar);
        if (_vAxisX.lengthSq() > 1e-6 && _vAxisZ.lengthSq() > 1e-6) {
          _vAxisX.normalize();
          _vAxisZ.normalize();
          targetYaw = THREE.MathUtils.clamp(Math.atan2(_vAxisZ.dot(_vChestX), Math.max(0.05, _vAxisZ.dot(_vChestZ))), -1.2, 1.2);
          targetPitch = THREE.MathUtils.clamp(Math.asin(THREE.MathUtils.clamp(-_vAxisZ.dot(_vChestY), -0.85, 0.85)), -0.8, 0.85);
        }
      }

      // Subtract captured Still-Pose head neutral bias so looking straight ahead = 0°
      const headCalRef = settings.stillPoseCalibration;
      if (headCalRef) {
        targetPitch = THREE.MathUtils.clamp(targetPitch - headCalRef.headPitchOffset, -0.95, 0.95);
        targetYaw = THREE.MathUtils.clamp(targetYaw - headCalRef.headYawOffset, -1.3, 1.3);
        targetRoll = THREE.MathUtils.clamp(targetRoll - headCalRef.headRollOffset, -0.75, 0.75);
      }

      // Smooth head Euler angles with dedicated adaptive One-Euro filter (crisp nods/turns, zero micro-shake)
      _vHeadRaw.set(targetPitch, targetYaw, targetRoll);
      if (dt > 0 && settings.smoothing > 0.01) {
        const hCutoff = THREE.MathUtils.lerp(3.8, 0.85, settings.smoothing);
        const hBeta = THREE.MathUtils.lerp(1.4, 0.2, settings.smoothing);
        this.headEulerFilter.filter(_vHeadRaw, _vHeadFiltered, dt, hCutoff, hBeta);
      } else {
        _vHeadFiltered.copy(_vHeadRaw);
      }

      _eHead.set(_vHeadFiltered.x, _vHeadFiltered.y, _vHeadFiltered.z, 'YXZ');
      _qHeadRel.setFromEuler(_eHead);

      if (isWorldSpaceHead) {
        // World-space head target from 478-point face tracker, gently anchored toward chest heading if extreme
        _qHeadTarget.copy(_qHeadRel);
      } else {
        // Chest-relative head nod/turn/tilt composed on top of current torso world orientation
        _qHeadTarget.copy(_qChestBasis).multiply(_qHeadRel);
      }

      const headSmooth = Math.max(0.18, settings.smoothing * 0.72);
      if (neckCal) {
        // Neck smoothly carries 40% of the head's turn/nod/tilt relative to chest
        _qDelta.copy(_qChestBasis).slerp(_qHeadTarget, 0.42);
        this.applyWorldDeltaToBone('neck', neckCal, _qDelta, 1.0, dt, headSmooth);
        neckCal.bone.updateMatrixWorld(true);
      }
      if (headCal) {
        // Head completes the full 100% target nod/turn/tilt cleanly
        this.applyWorldDeltaToBone('head', headCal, _qHeadTarget, 1.0, dt, headSmooth);
        headCal.bone.updateMatrixWorld(true);
      }
    }

    // 6. Anatomically Clamped Swing-Twist Limbs + Arm Forward Bias + Torso Clearance Shield
    const armOffsetRad = THREE.MathUtils.degToRad(
      (settings.armOffsetDeg || 0) + (settings.rigStructure?.armSpreadDeg || 0)
    );
    const armForwardRad = THREE.MathUtils.degToRad(settings.rigStructure?.armForwardDeg || 0);
    const torsoClearanceM = THREE.MathUtils.clamp((settings.rigStructure?.torsoClearanceCm ?? 10) * 0.01, 0, 0.35);
    const legSpreadRad = THREE.MathUtils.degToRad(settings.rigStructure?.legSpreadDeg || 0);
    const shoulderWidth = Math.max(0.24, p[iLShoulder].distanceTo(p[iRShoulder]));
    const torsoLen = Math.max(0.32, midShoulder.distanceTo(midHip));

    // Detect if both wrists are simultaneously crossing in front of the torso so we stagger them slightly
    const lWristLat = _vArmRel.copy(p[iLWrist]).sub(midHip).dot(_vChestX);
    const rWristLat = _vArmRel.copy(p[iRWrist]).sub(midHip).dot(_vChestX);
    const bothCrossed = lWristLat < shoulderWidth * 0.15 && rWristLat > -shoulderWidth * 0.15;

    this.solveArmChain(
      'leftUpperArm',
      'leftLowerArm',
      'leftHand',
      this.leftHandPin,
      1,
      midHip,
      torsoLen,
      shoulderWidth,
      p[iLShoulder],
      p[iLElbow],
      p[iLWrist],
      p[iLIndex],
      p[iLPinky],
      worldLandmarks[flipCompensate ? LR_SWAP_INDEX[iLWrist] : iLWrist]?.visibility ?? 0.7,
      worldLandmarks[flipCompensate ? LR_SWAP_INDEX[iLIndex] : iLIndex]?.visibility ?? 0.5,
      worldLandmarks[flipCompensate ? LR_SWAP_INDEX[iLPinky] : iLPinky]?.visibility ?? 0.5,
      armOffsetRad,
      armForwardRad,
      torsoClearanceM,
      bothCrossed ? 0.026 : 0,
      settings,
      dt
    );

    this.solveArmChain(
      'rightUpperArm',
      'rightLowerArm',
      'rightHand',
      this.rightHandPin,
      -1,
      midHip,
      torsoLen,
      shoulderWidth,
      p[iRShoulder],
      p[iRElbow],
      p[iRWrist],
      p[iRIndex],
      p[iRPinky],
      worldLandmarks[flipCompensate ? LR_SWAP_INDEX[iRWrist] : iRWrist]?.visibility ?? 0.7,
      worldLandmarks[flipCompensate ? LR_SWAP_INDEX[iRIndex] : iRIndex]?.visibility ?? 0.5,
      worldLandmarks[flipCompensate ? LR_SWAP_INDEX[iRPinky] : iRPinky]?.visibility ?? 0.5,
      -armOffsetRad,
      armForwardRad,
      torsoClearanceM,
      0,
      settings,
      dt
    );

    this.solveLegChain(
      'leftUpperLeg',
      'leftLowerLeg',
      'leftFoot',
      p[iLHip],
      p[iLKnee],
      p[iLAnkle],
      p[iLHeel],
      p[iLFoot],
      legSpreadRad,
      settings,
      dt
    );

    this.solveLegChain(
      'rightUpperLeg',
      'rightLowerLeg',
      'rightFoot',
      p[iRHip],
      p[iRKnee],
      p[iRAnkle],
      p[iRHeel],
      p[iRFoot],
      -legSpreadRad,
      settings,
      dt
    );

    // 7. Stateless Single-Pass Zero-Bounce Floor Grounding + Dual-Foot Pinning & Smooth 2-Bone Leg IK
    if (hipsCal) {
      const invScale = this.hipsParentWorldScale > 1e-5 ? 1 / this.hipsParentWorldScale : 1;
      const floorOffsetM = (settings.rigStructure?.floorOffsetCm ?? 0) * 0.01;
      if (settings.footLock) {
        const lFoot = this.calibrated.leftFoot;
        const rFoot = this.calibrated.rightFoot;
        const lFootClearance = this.leftSoleHeight + floorOffsetM;
        const rFootClearance = this.rightSoleHeight + floorOffsetM;

        // Gather pixel-accurate 2D screen foot positions (+Y is down in image coordinates)
        let has2dFeet = false;
        let lScrFootY = 0;
        let rScrFootY = 0;
        let lScrFootX = 0;
        let rScrFootX = 0;
        let refFloorY = settings.stillPoseCalibration?.floorY ?? referenceScreenHip?.floorY ?? 0;

        if (isTrueScreen2D && scrLms) {
          const sLA = getScr(iLAnkle);
          const sLH = getScr(iLHeel);
          const sLT = getScr(iLFoot);
          const sRA = getScr(iRAnkle);
          const sRH = getScr(iRHeel);
          const sRT = getScr(iRFoot);
          const lVis = Math.max(sLA.visibility ?? 0, sLH.visibility ?? 0, sLT.visibility ?? 0);
          const rVis = Math.max(sRA.visibility ?? 0, sRH.visibility ?? 0, sRT.visibility ?? 0);
          if (lVis > 0.25 && rVis > 0.25) {
            has2dFeet = true;
            lScrFootY = Math.max(sLA.y, sLH.y, sLT.y);
            rScrFootY = Math.max(sRA.y, sRH.y, sRT.y);
            lScrFootX = sLA.x;
            rScrFootX = sRA.x;
            const lowestNow = Math.max(lScrFootY, rScrFootY);
            if (refFloorY <= 0.01) {
              this.liveFloorY = Math.max(this.liveFloorY, lowestNow);
              refFloorY = this.liveFloorY;
            }
          }
        }

        // Only apply airborne jumpLift when BOTH feet genuinely rise well above the 2D standing floor line
        let jumpLift = 0;
        if (torsoUprightness > 0.58 && has2dFeet && refFloorY > 0.05) {
          const lowestFootY = Math.max(lScrFootY, rScrFootY);
          const airborneScr = (refFloorY - lowestFootY) / Math.max(0.08, curScrTorsoH);
          if (airborneScr > 0.28) {
            jumpLift = THREE.MathUtils.clamp((airborneScr - 0.28) * 0.48, 0, 0.75);
          }
        }

        // CRITICAL: Measure lowest body contact from STATELESS restLocalPos.y so previous-frame IK drops NEVER cause vertical pogo-stick oscillation!
        hipsCal.bone.position.y = hipsCal.restLocalPos.y;
        this.root.updateMatrixWorld(true);

        let minBodySurfaceY = Infinity;
        if (torsoUprightness > 0.55 && lFoot && rFoot) {
          lFoot.bone.getWorldPosition(_vA);
          rFoot.bone.getWorldPosition(_vB);
          minBodySurfaceY = Math.min(_vA.y - lFootClearance, _vB.y - rFootClearance);
        } else {
          for (const entry of FLOOR_CONTACT_JOINTS) {
            const cal = this.calibrated[entry.id];
            if (!cal) continue;
            cal.bone.getWorldPosition(_vA);
            const clearance =
              entry.id === 'leftFoot'
                ? lFootClearance
                : entry.id === 'rightFoot'
                  ? rFootClearance
                  : entry.clearance;
            const surfaceY = _vA.y - clearance;
            if (surfaceY < minBodySurfaceY) {
              minBodySurfaceY = surfaceY;
            }
          }
        }

        const floorDeltaY = Number.isFinite(minBodySurfaceY)
          ? -minBodySurfaceY + jumpLift * settings.rootMotionScale
          : 0;

        // Clean baseline grounded pelvis Y (stateless)
        const baseGroundedLocalY = hipsCal.restLocalPos.y + floorDeltaY * invScale;
        hipsCal.bone.position.y = baseGroundedLocalY;
        hipsCal.bone.updateMatrixWorld(true);

        const canPinFeet = torsoUprightness > 0.55 && jumpLift < 0.02;
        let desiredLocalY = baseGroundedLocalY;

        if (lFoot && rFoot && dt > 0) {
          lFoot.bone.getWorldPosition(_vA);
          rFoot.bone.getWorldPosition(_vB);

          const lowestScrY = has2dFeet ? Math.max(lScrFootY, rScrFootY) : 0;
          const lScrGap = has2dFeet ? Math.max(0, lowestScrY - lScrFootY) / Math.max(0.08, curScrTorsoH) : null;
          const rScrGap = has2dFeet ? Math.max(0, lowestScrY - rScrFootY) / Math.max(0.08, curScrTorsoH) : null;

          this.updateFootPinState(
            this.leftFootPin,
            _vA,
            lFootClearance,
            canPinFeet,
            dt,
            has2dFeet ? lScrFootX : null,
            has2dFeet ? lScrFootY : null,
            lScrGap,
            curScrTorsoH,
            screenAspect
          );
          this.updateFootPinState(
            this.rightFootPin,
            _vB,
            rFootClearance,
            canPinFeet,
            dt,
            has2dFeet ? rScrFootX : null,
            has2dFeet ? rScrFootY : null,
            rScrGap,
            curScrTorsoH,
            screenAspect
          );

          // Stage A: Smoothly couple pelvis X/Z toward active locked foot anchor(s)
          let corrX = 0;
          let corrZ = 0;
          let weightSum = 0;
          if (this.leftFootPin.lockWeight > 0.05) {
            corrX += (this.leftFootPin.anchorPos.x - _vA.x) * this.leftFootPin.lockWeight;
            corrZ += (this.leftFootPin.anchorPos.z - _vA.z) * this.leftFootPin.lockWeight;
            weightSum += this.leftFootPin.lockWeight;
          }
          if (this.rightFootPin.lockWeight > 0.05) {
            corrX += (this.rightFootPin.anchorPos.x - _vB.x) * this.rightFootPin.lockWeight;
            corrZ += (this.rightFootPin.anchorPos.z - _vB.z) * this.rightFootPin.lockWeight;
            weightSum += this.rightFootPin.lockWeight;
          }

          if (weightSum > 0.05) {
            const avgCorrX = THREE.MathUtils.clamp(corrX / weightSum, -0.35, 0.35);
            const avgCorrZ = THREE.MathUtils.clamp(corrZ / weightSum, -0.35, 0.35);
            const pinAlpha = 1 - Math.exp(-12 * dt);
            this.pelvisPinOffsetX = THREE.MathUtils.clamp(this.pelvisPinOffsetX + avgCorrX * pinAlpha, -0.7, 0.7);
            this.pelvisPinOffsetZ = THREE.MathUtils.clamp(this.pelvisPinOffsetZ + avgCorrZ * pinAlpha, -0.7, 0.7);
          } else {
            const decay = Math.exp(-4.5 * dt);
            this.pelvisPinOffsetX *= decay;
            this.pelvisPinOffsetZ *= decay;
          }

          hipsCal.bone.position.x =
            hipsCal.restLocalPos.x + (this.filteredRootOffset.x * settings.rootMotionScale + this.pelvisPinOffsetX) * invScale;
          hipsCal.bone.position.z =
            hipsCal.restLocalPos.z + (this.filteredRootOffset.z * settings.rootMotionScale + this.pelvisPinOffsetZ) * invScale;
          hipsCal.bone.updateMatrixWorld(true);

          // Stage A2: Compute dual-foot reach deficit BEFORE damping pelvis Y (single-pass, zero bounce!)
          const reachDeficit = Math.max(
            this.computeLegReachDeficit('leftUpperLeg', 'leftLowerLeg', 'leftFoot', this.leftFootPin),
            this.computeLegReachDeficit('rightUpperLeg', 'rightLowerLeg', 'rightFoot', this.rightFootPin)
          );
          if (reachDeficit > 0.002) {
            desiredLocalY = baseGroundedLocalY - Math.min(0.22, reachDeficit + 0.008) * invScale;
          }
        }

        // Apply ONE single smooth damper to pelvis Y (completely eliminates 60 FPS vertical shaking!)
        const dampAlpha = dt > 0 ? 1 - Math.exp(-16 * dt) : 1;
        this.prevPelvisY = THREE.MathUtils.lerp(this.prevPelvisY, desiredLocalY, dampAlpha);
        hipsCal.bone.position.y = this.prevPelvisY;
        hipsCal.bone.updateMatrixWorld(true);

        // Stage B: Exact Analytic 2-Bone Leg IK pins BOTH planted feet cleanly to y = 0 (unless leg is manually locked)
        if (lFoot && rFoot && dt > 0) {
          const leftLegLocked = Boolean(
            this.activeBoneOffsets.leftUpperLeg?.locked || this.activeBoneOffsets.leftLowerLeg?.locked
          );
          const rightLegLocked = Boolean(
            this.activeBoneOffsets.rightUpperLeg?.locked || this.activeBoneOffsets.rightLowerLeg?.locked
          );
          if (!leftLegLocked && this.leftFootPin.lockWeight > 0.01) {
            this.solveTwoBoneLegIK(
              'leftUpperLeg',
              'leftLowerLeg',
              'leftFoot',
              this.leftFootPin.anchorPos,
              this.leftFootPin.lockWeight,
              _vHipsZ
            );
          }
          if (!rightLegLocked && this.rightFootPin.lockWeight > 0.01) {
            this.solveTwoBoneLegIK(
              'rightUpperLeg',
              'rightLowerLeg',
              'rightFoot',
              this.rightFootPin.anchorPos,
              this.rightFootPin.lockWeight,
              _vHipsZ
            );
          }
        }
      } else {
        this.leftFootPin.locked = false;
        this.leftFootPin.lockWeight = 0;
        this.rightFootPin.locked = false;
        this.rightFootPin.lockWeight = 0;
        this.pelvisPinOffsetX = 0;
        this.pelvisPinOffsetZ = 0;
        hipsCal.bone.position.y =
          hipsCal.restLocalPos.y + (this.filteredRootOffset.y * settings.rootMotionScale + floorOffsetM) * invScale;
      }
      hipsCal.bone.updateMatrixWorld(true);
    }
  }

  private computeLegReachDeficit(
    thighId: CanonicalBoneId,
    shinId: CanonicalBoneId,
    footId: CanonicalBoneId,
    pin: FootPinState
  ): number {
    if (pin.lockWeight < 0.05) return 0;
    const thighCal = this.calibrated[thighId];
    const shinCal = this.calibrated[shinId];
    const footCal = this.calibrated[footId];
    if (!thighCal || !shinCal || !footCal) return 0;

    thighCal.bone.getWorldPosition(_vIkHip);
    shinCal.bone.getWorldPosition(_vIkKnee);
    footCal.bone.getWorldPosition(_vIkAnkle);

    const maxReach = (_vIkHip.distanceTo(_vIkKnee) + _vIkKnee.distanceTo(_vIkAnkle)) * 0.985;
    _vIkTarget.lerpVectors(_vIkAnkle, pin.anchorPos, pin.lockWeight);
    const needed = _vIkHip.distanceTo(_vIkTarget);
    return Math.max(0, needed - maxReach);
  }

  /**
   * 2D-Verified Hysteresis Stance-Foot Lock Detector.
   * Uses pixel-accurate 2D screen-space foot elevation & velocity (when available) so BOTH standing feet
   * lock cleanly onto y = 0 even when monocular 3D depth guesses one leg slightly higher than the other.
   */
  private updateFootPinState(
    pin: FootPinState,
    fkWorldPos: THREE.Vector3,
    floorClearance: number,
    canPin: boolean,
    dt: number,
    scrX: number | null,
    scrY: number | null,
    scrGapTorso: number | null,
    torsoH: number,
    aspect: number
  ) {
    const heightAboveFloor = fkWorldPos.y - floorClearance;
    const speed3d = pin.hasPrevFk && dt > 0.001 ? fkWorldPos.distanceTo(pin.prevFkPos) / dt : 0;
    pin.prevFkPos.copy(fkWorldPos);
    pin.hasPrevFk = true;

    let speed2d: number | null = null;
    if (scrX !== null && scrY !== null) {
      if (pin.hasPrevScr && dt > 0.001) {
        const distScr = Math.hypot((scrX - pin.prevScrX) * aspect, scrY - pin.prevScrY);
        speed2d = distScr / (Math.max(0.08, torsoH) * dt);
      } else {
        speed2d = 0;
      }
      pin.prevScrX = scrX;
      pin.prevScrY = scrY;
      pin.hasPrevScr = true;
    }

    if (!canPin) {
      pin.locked = false;
    } else if (!pin.locked) {
      // Engage firm foot pin using pixel-accurate 2D stance signal (or 3D fallback)
      const nearFloor2d = scrGapTorso !== null && scrGapTorso < 0.22 && (speed2d ?? 0) < 0.62;
      const nearFloor3d = scrGapTorso === null && heightAboveFloor < 0.11 && speed3d < 0.42;
      if (nearFloor2d || nearFloor3d) {
        pin.locked = true;
        pin.anchorPos.set(fkWorldPos.x, floorClearance, fkWorldPos.z);
      }
    } else {
      // Generous hysteresis holds the planted foot rock-solid until it genuinely lifts or steps
      const horizDrift = Math.hypot(fkWorldPos.x - pin.anchorPos.x, fkWorldPos.z - pin.anchorPos.z);
      const lifted2d = scrGapTorso !== null && (scrGapTorso > 0.34 || (speed2d ?? 0) > 1.35);
      const lifted3d = scrGapTorso === null && (heightAboveFloor > 0.18 || speed3d > 0.85);
      if (lifted2d || lifted3d || horizDrift > 0.36) {
        pin.locked = false;
      } else {
        pin.anchorPos.y = floorClearance;
      }
    }

    const targetWeight = pin.locked ? 1.0 : 0.0;
    const rate = pin.locked ? 26 : 14;
    pin.lockWeight = THREE.MathUtils.lerp(pin.lockWeight, targetWeight, 1 - Math.exp(-rate * dt));
    if (pin.lockWeight < 0.005) pin.lockWeight = 0;
  }

  /**
   * Exact Analytic 2-Bone Leg IK (Law of Cosines) + Floor-Flat Sole Leveling.
   * Locks a planted foot to its exact world-space floor anchor while bending the knee naturally forward.
   */
  private solveTwoBoneLegIK(
    thighId: CanonicalBoneId,
    shinId: CanonicalBoneId,
    footId: CanonicalBoneId,
    anchorPos: THREE.Vector3,
    weight: number,
    hipsForward: THREE.Vector3
  ) {
    const thighCal = this.calibrated[thighId];
    const shinCal = this.calibrated[shinId];
    const footCal = this.calibrated[footId];
    if (!thighCal || !shinCal || !footCal) return;

    thighCal.bone.getWorldPosition(_vIkHip);
    shinCal.bone.getWorldPosition(_vIkKnee);
    footCal.bone.getWorldPosition(_vIkAnkle);

    const len1 = _vIkHip.distanceTo(_vIkKnee);
    const len2 = _vIkKnee.distanceTo(_vIkAnkle);
    if (len1 < 0.05 || len2 < 0.05) return;

    _vIkTarget.lerpVectors(_vIkAnkle, anchorPos, weight);
    _vIkDir.copy(_vIkTarget).sub(_vIkHip);
    const rawDist = _vIkDir.length();
    if (rawDist < 1e-4) return;
    _vIkDir.divideScalar(rawDist);

    // Clamp target reach cleanly inside anatomical leg extension (prevents knee lock snap)
    const minDist = Math.abs(len1 - len2) + 0.025;
    const maxDist = (len1 + len2) * 0.994;
    const d = THREE.MathUtils.clamp(rawDist, minDist, maxDist);

    // Build forward-facing knee bend plane perpendicular to hip->target
    _vIkBend.copy(hipsForward).addScaledVector(_vIkDir, -hipsForward.dot(_vIkDir));
    if (_vIkBend.lengthSq() < 1e-4) {
      _vIkBend.set(0, 0, 1).addScaledVector(_vIkDir, -_vIkDir.z);
    }
    _vIkBend.normalize();

    // Respect natural FK knee turnout while strictly preventing backward knee inversion
    _vIkCurDir.copy(_vIkKnee).sub(_vIkHip);
    _vIkCurDir.addScaledVector(_vIkDir, -_vIkCurDir.dot(_vIkDir));
    if (_vIkCurDir.lengthSq() > 0.0006) {
      _vIkCurDir.normalize();
      if (_vIkCurDir.dot(_vIkBend) > 0.05) {
        _vIkBend.lerp(_vIkCurDir, 0.65).normalize();
      }
    }

    // Exact Law of Cosines triangle for knee joint position
    const cosAlpha = THREE.MathUtils.clamp((len1 * len1 + d * d - len2 * len2) / (2 * len1 * d), -1, 1);
    const sinAlpha = Math.sqrt(Math.max(0, 1 - cosAlpha * cosAlpha));
    _vIkNewKnee
      .copy(_vIkHip)
      .addScaledVector(_vIkDir, len1 * cosAlpha)
      .addScaledVector(_vIkBend, len1 * sinAlpha);

    // 1. Rotate Thigh so hip->knee aligns with hip->ikKnee
    _vIkCurDir.copy(_vIkKnee).sub(_vIkHip).normalize();
    _vIkNewDir.copy(_vIkNewKnee).sub(_vIkHip).normalize();
    safeSetFromUnitVectors(_vIkCurDir, _vIkNewDir, _vHipsX, _qDelta);
    thighCal.bone.getWorldQuaternion(_qIkCurWorld);
    _qWorldTarget.copy(_qDelta).multiply(_qIkCurWorld);
    if (thighCal.bone.parent) {
      thighCal.bone.parent.getWorldQuaternion(_qParentWorld);
      _qParentInv.copy(_qParentWorld).invert();
      thighCal.bone.quaternion.copy(_qParentInv).multiply(_qWorldTarget);
    } else {
      thighCal.bone.quaternion.copy(_qWorldTarget);
    }
    thighCal.bone.updateMatrixWorld(true);

    // 2. Rotate Shin so updated knee->ankle aligns cleanly with knee->target
    shinCal.bone.getWorldPosition(_vIkKnee);
    footCal.bone.getWorldPosition(_vIkAnkle);
    _vIkCurDir.copy(_vIkAnkle).sub(_vIkKnee);
    _vIkNewDir.copy(_vIkTarget).sub(_vIkKnee);
    if (_vIkCurDir.lengthSq() > 1e-6 && _vIkNewDir.lengthSq() > 1e-6) {
      _vIkCurDir.normalize();
      _vIkNewDir.normalize();
      safeSetFromUnitVectors(_vIkCurDir, _vIkNewDir, _vHipsX, _qDelta);
      shinCal.bone.getWorldQuaternion(_qIkCurWorld);
      _qWorldTarget.copy(_qDelta).multiply(_qIkCurWorld);
      if (shinCal.bone.parent) {
        shinCal.bone.parent.getWorldQuaternion(_qParentWorld);
        _qParentInv.copy(_qParentWorld).invert();
        shinCal.bone.quaternion.copy(_qParentInv).multiply(_qWorldTarget);
      } else {
        shinCal.bone.quaternion.copy(_qWorldTarget);
      }
      shinCal.bone.updateMatrixWorld(true);
    }

    // 3. Level planted foot sole flat against floor plane (y = 0) while keeping toe yaw natural
    footCal.bone.getWorldQuaternion(_qIkCurWorld);
    _qParentInv.copy(footCal.restWorldQuat).invert();
    _qDelta.copy(_qIkCurWorld).multiply(_qParentInv);
    _vIkCurDir.copy(_worldUp).applyQuaternion(_qDelta).normalize();
    if (_vIkCurDir.y > 0.35) {
      safeSetFromUnitVectors(_vIkCurDir, _worldUp, _vHipsX, _qTwist);
      _qDelta.identity().slerp(_qTwist, weight * 0.88);
      _qWorldTarget.copy(_qDelta).multiply(_qIkCurWorld);
      if (footCal.bone.parent) {
        footCal.bone.parent.getWorldQuaternion(_qParentWorld);
        _qParentInv.copy(_qParentWorld).invert();
        footCal.bone.quaternion.copy(_qParentInv).multiply(_qWorldTarget);
      } else {
        footCal.bone.quaternion.copy(_qWorldTarget);
      }
      footCal.bone.updateMatrixWorld(true);
    }

    // Sync IK-solved thigh/shin/foot rotations back into smoothedQuats so foot lift-off is 100% pop-free!
    if (this.smoothedQuats[thighId]) this.smoothedQuats[thighId]!.copy(thighCal.bone.quaternion);
    if (this.smoothedQuats[shinId]) this.smoothedQuats[shinId]!.copy(shinCal.bone.quaternion);
    if (this.smoothedQuats[footId]) this.smoothedQuats[footId]!.copy(footCal.bone.quaternion);
  }

  /** Backward-compatible convenience wrapper for landmark + optional live face callers */
  public applyPose(
    worldLandmarks: PoseLandmark3D[],
    dt: number,
    settings: SolverSettings,
    faceBlendshapes?: FaceBlendshapes
  ) {
    this.applyPoseFrame({ worldLandmarks, landmarks: worldLandmarks, faceBlendshapes }, dt, settings);
  }

  private applyDirect6DoF(
    jointQuaternions: Partial<Record<CanonicalBoneId, [number, number, number, number]>>,
    rootPosition: [number, number, number] | undefined,
    dt: number,
    settings: SolverSettings
  ) {
    const order: CanonicalBoneId[] = [
      'hips',
      'spine',
      'chest',
      'neck',
      'head',
      'leftShoulder',
      'leftUpperArm',
      'leftLowerArm',
      'leftHand',
      'rightShoulder',
      'rightUpperArm',
      'rightLowerArm',
      'rightHand',
      'leftUpperLeg',
      'leftLowerLeg',
      'leftFoot',
      'rightUpperLeg',
      'rightLowerLeg',
      'rightFoot',
    ];

    for (const id of order) {
      const cal = this.calibrated[id];
      const qArr = jointQuaternions[id];
      if (!cal || !qArr) continue;
      _qDirect.set(qArr[0], qArr[1], qArr[2], qArr[3]).normalize();
      this.applyWorldDeltaToBone(id, cal, _qDirect, 1.0, dt, settings.smoothing * 0.5);
      cal.bone.updateMatrixWorld(true);
    }

    const hipsCal = this.calibrated.hips;
    if (hipsCal && rootPosition && settings.rootMotionScale > 0) {
      const invScale = this.hipsParentWorldScale > 1e-5 ? 1 / this.hipsParentWorldScale : 1;
      hipsCal.bone.position.set(
        hipsCal.restLocalPos.x + rootPosition[0] * settings.rootMotionScale * invScale,
        hipsCal.restLocalPos.y + rootPosition[1] * settings.rootMotionScale * invScale,
        hipsCal.restLocalPos.z + rootPosition[2] * settings.rootMotionScale * invScale
      );
      hipsCal.bone.updateMatrixWorld(true);
    }
  }

  /**
   * Chest-relative clavicle shrug & protraction (max ~18°).
   * Works cleanly at any body yaw/roll/horizontal angle because it never compares against T-pose world axes.
   */
  private solveClavicle(
    boneId: CanonicalBoneId,
    shoulderPt: THREE.Vector3,
    elbowPt: THREE.Vector3,
    side: 1 | -1,
    dt: number,
    smoothing: number
  ) {
    const cal = this.calibrated[boneId];
    if (!cal) return;

    _vDir.copy(elbowPt).sub(shoulderPt);
    if (_vDir.lengthSq() < 1e-6) return;
    _vDir.normalize();

    const armRaise = Math.max(0, _vDir.dot(_vChestY));
    const armForward = THREE.MathUtils.clamp(_vDir.dot(_vChestZ), -0.4, 0.85);

    // Base clavicle axis in current chest frame
    _vD.copy(_vChestX).multiplyScalar(side);
    // Subtle anatomical shrug (+Y) & forward reach (+Z)
    _vNextDir
      .copy(_vD)
      .addScaledVector(_vChestY, armRaise * 0.22)
      .addScaledVector(_vChestZ, armForward * 0.12)
      .normalize();

    // Small relative delta rotation applied on top of chest's current world rotation
    safeSetFromUnitVectors(_vD, _vNextDir, _vChestZ, _qTwist);
    if (cal.bone.parent) {
      cal.bone.parent.getWorldQuaternion(_qParentWorld);
      _qWorldTarget.copy(_qTwist).multiply(_qParentWorld).multiply(cal.restLocalQuat);
      _qParentInv.copy(_qParentWorld).invert();
      _qLocalTarget.copy(_qParentInv).multiply(_qWorldTarget);
    } else {
      _qLocalTarget.copy(cal.restLocalQuat);
    }

    this.applySmoothedLocalQuat(boneId, cal, _qLocalTarget, dt, smoothing);
    cal.bone.updateMatrixWorld(true);
  }

  private applyTorsoClearanceToArm(
    side: 1 | -1,
    handPin: HandPinState,
    midHip: THREE.Vector3,
    torsoLen: number,
    shoulderWidth: number,
    shoulderPt: THREE.Vector3,
    elbowOut: THREE.Vector3,
    wristOut: THREE.Vector3,
    indexOut: THREE.Vector3,
    pinkyOut: THREE.Vector3,
    wristVis: number,
    armForwardRad: number,
    torsoClearanceM: number,
    layerStaggerM: number,
    dt: number
  ) {
    // 1. Arm Forward Bias: cleanly pivots whole arm chain forward/back around chest lateral axis (_vChestX)
    if (Math.abs(armForwardRad) > 1e-4) {
      _qArmFwd.setFromAxisAngle(_vChestX, -armForwardRad);
      elbowOut.sub(shoulderPt).applyQuaternion(_qArmFwd).add(shoulderPt);
      wristOut.sub(shoulderPt).applyQuaternion(_qArmFwd).add(shoulderPt);
      indexOut.sub(shoulderPt).applyQuaternion(_qArmFwd).add(shoulderPt);
      pinkyOut.sub(shoulderPt).applyQuaternion(_qArmFwd).add(shoulderPt);
    }

    const torsoHalfW = Math.max(0.11, shoulderWidth * 0.48);
    const upperLen = Math.max(0.18, elbowOut.distanceTo(shoulderPt));
    const foreLen = Math.max(0.16, wristOut.distanceTo(elbowOut));

    // 2. Shoulder Anatomical Cone Guard (prevents upper arm from crossing deeply behind back while crossing inward)
    _vArmRel.copy(elbowOut).sub(shoulderPt);
    if (_vArmRel.lengthSq() > 1e-5) {
      const shLat = _vArmRel.dot(_vChestX);
      const shFwd = _vArmRel.dot(_vChestZ);
      const shInward = -shLat * side;
      if (shInward > 0.02 && shFwd < 0.02) {
        const pushFront = Math.min(0.24, (0.04 + torsoClearanceM * 0.45) - shFwd);
        if (pushFront > 0) {
          elbowOut.addScaledVector(_vChestZ, pushFront);
          _vArmRel.copy(elbowOut).sub(shoulderPt).normalize().multiplyScalar(upperLen);
          _vArmDelta.copy(shoulderPt).add(_vArmRel).sub(elbowOut);
          elbowOut.add(_vArmDelta);
          wristOut.add(_vArmDelta);
          indexOut.add(_vArmDelta);
          pinkyOut.add(_vArmDelta);
        }
      }
    }

    // 3. Chest-Relative Signed Cross-Body Continuity + Elliptical Torso Clearance Shield
    const effectiveClearance = Math.max(0, torsoClearanceM);
    const resolvePoint = (pt: THREE.Vector3, extraFwd: number, isWrist: boolean): boolean => {
      _vArmRel.copy(pt).sub(midHip);
      const h = _vArmRel.dot(_vChestY);
      const vMask =
        THREE.MathUtils.smoothstep(h, -0.14, 0.03) *
        (1 - THREE.MathUtils.smoothstep(h, torsoLen + 0.06, torsoLen + 0.22));
      if (vMask <= 0.005) return false;

      const lat = _vArmRel.dot(_vChestX);
      const fwd = _vArmRel.dot(_vChestZ);
      const inwardLat = -lat * side;
      const crossFactor = THREE.MathUtils.smoothstep(
        inwardLat,
        isWrist ? -torsoHalfW * 0.38 : -torsoHalfW * 0.18,
        torsoHalfW * 0.14
      );

      let targetFwd = fwd;

      // Guard A: Signed Front-Hemisphere Continuity during Cross-Body Gestures
      // When a wrist crosses toward/past chest center while previously in front (or occluded), it CANNOT flip to the back!
      const frontContinuityLock =
        isWrist &&
        crossFactor > 0.08 &&
        ((handPin.hasPrevChestFwd && handPin.prevChestFwd >= -0.025) || wristVis < 0.68);
      if (crossFactor > 0.01 && (effectiveClearance > 0.002 || frontContinuityLock)) {
        const baseCrossDepth = Math.max(effectiveClearance, frontContinuityLock ? 0.085 : 0);
        const minCrossFwd = (baseCrossDepth + extraFwd + (isWrist ? 0.038 : 0.018)) * crossFactor * vMask;
        if (fwd < minCrossFwd) {
          targetFwd = Math.max(targetFwd, minCrossFwd);
        }
      }

      // Guard B: Elliptical Chest/Belly Capsule — keeps arms clear of bulky/stylized character chests
      if (effectiveClearance > 0.002) {
        const rx = torsoHalfW * 0.9 + effectiveClearance * 0.35;
        const rz = effectiveClearance + extraFwd + (isWrist ? 0.042 : 0.02);
        const nLat = lat / Math.max(0.08, rx);
        const nFwd = fwd / Math.max(0.05, rz);
        const r2 = nLat * nLat + nFwd * nFwd;
        if (r2 < 1.0 && (fwd > -0.08 || crossFactor > 0.12)) {
          const surfaceFwd = rz * Math.sqrt(Math.max(0, 1 - Math.min(1, nLat * nLat)));
          const pushedFwd = THREE.MathUtils.lerp(fwd, surfaceFwd, vMask);
          if (pushedFwd > targetFwd) {
            targetFwd = pushedFwd;
          }
        }
      }

      const pushZ = targetFwd - fwd;
      if (pushZ > 1e-4) {
        pt.addScaledVector(_vChestZ, pushZ);
        return true;
      }
      return false;
    };

    // Resolve Elbow first (preserving upper-arm length), then Wrist (carrying fingers along)
    _vArmDelta.copy(elbowOut);
    if (resolvePoint(elbowOut, 0, false)) {
      _vArmRel.copy(elbowOut).sub(shoulderPt);
      if (_vArmRel.lengthSq() > 1e-5) {
        _vArmRel.normalize().multiplyScalar(upperLen);
        elbowOut.copy(shoulderPt).add(_vArmRel);
      }
      _vArmDelta.subVectors(elbowOut, _vArmDelta);
      wristOut.add(_vArmDelta);
      indexOut.add(_vArmDelta);
      pinkyOut.add(_vArmDelta);
    }

    _vArmDelta.copy(wristOut);
    if (resolvePoint(wristOut, layerStaggerM, true)) {
      _vArmRel.copy(wristOut).sub(elbowOut);
      if (_vArmRel.lengthSq() > 1e-5) {
        _vArmRel.normalize().multiplyScalar(foreLen);
        wristOut.copy(elbowOut).add(_vArmRel);
      }
      _vArmDelta.subVectors(wristOut, _vArmDelta);
      indexOut.add(_vArmDelta);
      pinkyOut.add(_vArmDelta);
    }

    // Update signed chest-relative wrist forward memory for smooth front-hemisphere continuity
    const finalWristFwd = _vArmRel.copy(wristOut).sub(midHip).dot(_vChestZ);
    const memAlpha = dt > 0 ? 1 - Math.exp(-10 * dt) : 1;
    handPin.prevChestFwd = handPin.hasPrevChestFwd
      ? THREE.MathUtils.lerp(handPin.prevChestFwd, finalWristFwd, memAlpha)
      : finalWristFwd;
    handPin.hasPrevChestFwd = true;
  }

  private solveArmChain(
    upperId: CanonicalBoneId,
    lowerId: CanonicalBoneId,
    handId: CanonicalBoneId,
    handPin: HandPinState,
    side: 1 | -1,
    midHip: THREE.Vector3,
    torsoLen: number,
    shoulderWidth: number,
    shoulderPt: THREE.Vector3,
    elbowPtRaw: THREE.Vector3,
    wristPtRaw: THREE.Vector3,
    indexPtRaw: THREE.Vector3,
    pinkyPtRaw: THREE.Vector3,
    wristVis: number,
    indexVis: number,
    pinkyVis: number,
    zOffsetRad: number,
    armForwardRad: number,
    torsoClearanceM: number,
    layerStaggerM: number,
    settings: SolverSettings,
    dt: number
  ) {
    // Work on scratch copies so One-Euro filtered landmarks are never mutated
    _vArmElbow.copy(elbowPtRaw);
    _vArmWrist.copy(wristPtRaw);
    _vArmIndex.copy(indexPtRaw);
    _vArmPinky.copy(pinkyPtRaw);

    this.applyTorsoClearanceToArm(
      side,
      handPin,
      midHip,
      torsoLen,
      shoulderWidth,
      shoulderPt,
      _vArmElbow,
      _vArmWrist,
      _vArmIndex,
      _vArmPinky,
      wristVis,
      armForwardRad,
      torsoClearanceM,
      layerStaggerM,
      dt
    );

    const elbowPt = _vArmElbow;
    const wristPt = _vArmWrist;
    const indexPt = _vArmIndex;
    const pinkyPt = _vArmPinky;

    // 1. Upper Arm: shoulder->elbow swing + continuous unwrapped elbow-hinge twist (zero 140° snap cutoffs!)
    const upperCal = this.calibrated[upperId];
    let hasUpperCarry = false;
    let hasUpperDir = false;
    if (upperCal) {
      _vDir.copy(elbowPt).sub(shoulderPt);
      if (_vDir.lengthSq() > 1e-6) {
        _vDir.normalize();
        hasUpperDir = true;
        if (Math.abs(zOffsetRad) > 1e-4) {
          _qOffset.setFromAxisAngle(_vChestZ, zOffsetRad);
          _vDir.applyQuaternion(_qOffset).normalize();
        }

        if (settings.poleVectorTwist) {
          _vNextDir.copy(wristPt).sub(elbowPt);
          const nextLen = _vNextDir.length();
          if (nextLen > 1e-4) _vNextDir.divideScalar(nextLen);

          // Enforce anatomical 1-DOF elbow bend ceiling (0°..148° — prevents folded-back / hyperextended forearms)
          const cosBend = THREE.MathUtils.clamp(_vDir.dot(_vNextDir), -1, 1);
          if (cosBend < -0.848) {
            // > 148° bend: clamp cleanly back to 148° along current bend plane
            _vPole.crossVectors(_vDir, _vNextDir);
            if (_vPole.lengthSq() > 1e-5) {
              _vPole.normalize();
              _vHingeFwd.crossVectors(_vPole, _vDir).normalize();
              _vNextDir.copy(_vDir).multiplyScalar(-0.848).addScaledVector(_vHingeFwd, 0.53).normalize();
            }
          }

          _vPole.crossVectors(_vDir, _vNextDir);
          const bendSin = _vPole.length();

          if (bendSin > 0.16) {
            _vPole.divideScalar(bendSin);
            const twistStrength = THREE.MathUtils.smoothstep(bendSin, 0.16, 0.44);
            this.solveSwingTwistBone(upperId, upperCal, _vDir, _vPole, 1.55, twistStrength, dt, settings.smoothing);
          } else {
            this.solveSwingOnlyBone(upperId, upperCal, _vDir, dt, settings.smoothing);
          }
        } else {
          this.solveSwingOnlyBone(upperId, upperCal, _vDir, dt, settings.smoothing);
        }

        // FK Offset Carry-Through: when user tweaks Upper Arm Pitch/Yaw/Roll, carry forearm & hand cleanly with it!
        const upperOff = this.activeBoneOffsets[upperId];
        if (
          upperOff &&
          (Math.abs(upperOff.pitchDeg) > 0.05 ||
            Math.abs(upperOff.yawDeg) > 0.05 ||
            Math.abs(upperOff.rollDeg) > 0.05)
        ) {
          _eUpperOff.set(
            THREE.MathUtils.degToRad(upperOff.pitchDeg),
            THREE.MathUtils.degToRad(upperOff.yawDeg),
            THREE.MathUtils.degToRad(upperOff.rollDeg),
            'YXZ'
          );
          _qUpperOff.setFromEuler(_eUpperOff);
          upperCal.bone.getWorldQuaternion(_qUpperWorld);
          _qUpperWorldInv.copy(_qUpperWorld).invert();
          _qUpperCarry.copy(_qUpperWorld).multiply(_qUpperOff).multiply(_qUpperWorldInv);
          hasUpperCarry = true;
        }
      }
    }

    // 2. Forearm: 1-DOF Anatomical Elbow Hinge Clamp + smooth palm pronation/supination
    const lowerCal = this.calibrated[lowerId];
    const palmSpan = _vPole.copy(indexPt).sub(pinkyPt).length();
    const rawPalmTarget =
      settings.poleVectorTwist && indexVis > 0.55 && pinkyVis > 0.55 && palmSpan > 0.035 && palmSpan < 0.22
        ? THREE.MathUtils.clamp(Math.min(indexVis, pinkyVis), 0, 1)
        : 0;
    const confAlpha = dt > 0 ? 1 - Math.exp(-8 * dt) : 1;
    handPin.palmConf = THREE.MathUtils.lerp(handPin.palmConf, rawPalmTarget, confAlpha);

    if (lowerCal) {
      _vDir.copy(wristPt).sub(elbowPt);
      if (_vDir.lengthSq() > 1e-6) {
        _vDir.normalize();

        // 1-DOF Elbow Hinge Projection: project forearm target into the solved upper arm's true anatomical bend plane!
        if (upperCal && hasUpperDir && settings.poleVectorTwist) {
          upperCal.bone.getWorldQuaternion(_qUpperWorld);
          _qUpperWorldInv.copy(upperCal.restWorldQuat).invert();
          _qDelta.copy(_qUpperWorld).multiply(_qUpperWorldInv);

          // Solved world upper-arm axis and true elbow hinge axis
          _vNextDir.copy(upperCal.restWorldDir).applyQuaternion(_qDelta).normalize();
          _vHingeAxis.copy(upperCal.restWorldPole).applyQuaternion(_qDelta).normalize();
          // Anatomical forward-bend direction perpendicular to upper arm & hinge axis
          _vHingeFwd.crossVectors(_vHingeAxis, _vNextDir).normalize();

          const alongUpper = _vDir.dot(_vNextDir);
          const alongBend = _vDir.dot(_vHingeFwd);
          const outOfPlane = _vDir.dot(_vHingeAxis);

          // Suppress sideways rubber-noodle bend (softly keep 88% in-plane) and strictly forbid backward hyperextension (< 0°)
          const clampedBend = Math.max(0, alongBend);
          const bendAngle = THREE.MathUtils.clamp(Math.atan2(clampedBend, alongUpper), 0, 2.58); // 0°..148°
          const residualSide = outOfPlane * 0.14;
          _vDir
            .copy(_vNextDir)
            .multiplyScalar(Math.cos(bendAngle))
            .addScaledVector(_vHingeFwd, Math.sin(bendAngle))
            .addScaledVector(_vHingeAxis, residualSide)
            .normalize();
        }

        if (hasUpperCarry) _vDir.applyQuaternion(_qUpperCarry).normalize();
        if (handPin.palmConf > 0.08 && palmSpan > 0.025) {
          _vPole.divideScalar(palmSpan);
          if (hasUpperCarry) _vPole.applyQuaternion(_qUpperCarry).normalize();
          this.solveSwingTwistBone(
            lowerId,
            lowerCal,
            _vDir,
            _vPole,
            1.1,
            0.55 * handPin.palmConf,
            dt,
            settings.smoothing
          );
        } else {
          this.solveSwingOnlyBone(lowerId, lowerCal, _vDir, dt, settings.smoothing);
        }
      }
    }

    // 3. Hand / Wrist: anatomically clamped alignment to forearm (max ~52° flex, smooth, never flips or snaps!)
    const handCal = this.calibrated[handId];
    if (handCal) {
      const handSmooth = Math.min(0.92, settings.smoothing + 0.15);
      _vNextDir.copy(wristPt).sub(elbowPt);
      if (_vNextDir.lengthSq() > 1e-6) {
        _vNextDir.normalize();
        if (hasUpperCarry) _vNextDir.applyQuaternion(_qUpperCarry).normalize();
      }

      if (indexVis > 0.5 && pinkyVis > 0.5) {
        _vC.copy(indexPt).add(pinkyPt).multiplyScalar(0.5);
        _vDir.copy(_vC).sub(wristPt);
        if (_vDir.lengthSq() > 1e-5) {
          _vDir.normalize();
          if (hasUpperCarry) _vDir.applyQuaternion(_qUpperCarry).normalize();
          const alignDot = _vDir.dot(_vNextDir);
          if (alignDot < 0.62) {
            _vDir.lerp(_vNextDir, THREE.MathUtils.clamp((0.62 - alignDot) / 1.1, 0, 0.85)).normalize();
          }
          if (handPin.palmConf > 0.12 && palmSpan > 0.025) {
            _vPole.copy(indexPt).sub(pinkyPt).normalize();
            if (hasUpperCarry) _vPole.applyQuaternion(_qUpperCarry).normalize();
            this.solveSwingTwistBone(handId, handCal, _vDir, _vPole, 0.78, 0.58 * handPin.palmConf, dt, handSmooth);
          } else {
            this.solveSwingOnlyBone(handId, handCal, _vDir, dt, handSmooth, 0.78);
          }
        }
      } else {
        // Occluded fingers: align hand cleanly along forearm axis
        this.solveSwingOnlyBone(handId, handCal, _vNextDir, dt, handSmooth, 0.75);
      }
    }
  }

  private solveLegChain(
    thighId: CanonicalBoneId,
    shinId: CanonicalBoneId,
    footId: CanonicalBoneId,
    hipPt: THREE.Vector3,
    kneePt: THREE.Vector3,
    anklePt: THREE.Vector3,
    heelPt: THREE.Vector3,
    footTipPt: THREE.Vector3,
    legSpreadRad: number,
    settings: SolverSettings,
    dt: number
  ) {
    // 1. Thigh: hip -> knee swing + stance spread offset + knee bend plane twist clamped to natural hip rotation
    const thighCal = this.calibrated[thighId];
    let hasThighDir = false;
    if (thighCal) {
      _vDir.copy(kneePt).sub(hipPt);
      if (_vDir.lengthSq() > 1e-6) {
        _vDir.normalize();
        hasThighDir = true;
        if (Math.abs(legSpreadRad) > 1e-4) {
          _qOffset.setFromAxisAngle(_vHipsZ, legSpreadRad);
          _vDir.applyQuaternion(_qOffset).normalize();
        }
        if (settings.poleVectorTwist) {
          _vNextDir.copy(anklePt).sub(kneePt);
          if (_vNextDir.lengthSq() > 1e-6) _vNextDir.normalize();
          _vPole.crossVectors(_vDir, _vNextDir);
          const bendSin = _vPole.length();

          if (bendSin > 0.16) {
            _vPole.divideScalar(bendSin);
            if (_vPole.dot(_vHipsX) < 0) {
              _vPole.copy(_vHipsX);
            }
            const twistStrength = THREE.MathUtils.smoothstep(bendSin, 0.16, 0.4);
            this.solveSwingTwistBone(thighId, thighCal, _vDir, _vPole, 0.95, twistStrength, dt, settings.smoothing);
          } else {
            this.solveSwingTwistBone(thighId, thighCal, _vDir, _vHipsX, 0.6, 0.45, dt, settings.smoothing);
          }
        } else {
          this.solveSwingOnlyBone(thighId, thighCal, _vDir, dt, settings.smoothing);
        }
      }
    }

    // 2. Shin: 1-DOF Anatomical Knee Hinge Guard (0°..150° backward flexion only — zero hyperextension or sideways buckle!)
    const shinCal = this.calibrated[shinId];
    if (shinCal) {
      _vDir.copy(anklePt).sub(kneePt);
      if (_vDir.lengthSq() > 1e-6) {
        _vDir.normalize();

        if (thighCal && hasThighDir && settings.poleVectorTwist) {
          thighCal.bone.getWorldQuaternion(_qUpperWorld);
          _qUpperWorldInv.copy(thighCal.restWorldQuat).invert();
          _qDelta.copy(_qUpperWorld).multiply(_qUpperWorldInv);

          _vNextDir.copy(thighCal.restWorldDir).applyQuaternion(_qDelta).normalize();
          _vHingeAxis.copy(thighCal.restWorldPole).applyQuaternion(_qDelta).normalize();
          if (_vHingeAxis.dot(_vHipsX) < 0) _vHingeAxis.negate();
          // Anatomical knee bend folds backward/downward by right-hand rule (+hipsX x thighDir) at every thigh angle
          _vHingeFwd.crossVectors(_vHingeAxis, _vNextDir).normalize();

          const alongThigh = _vDir.dot(_vNextDir);
          const alongBackBend = _vDir.dot(_vHingeFwd);
          const outOfPlane = _vDir.dot(_vHingeAxis);
          const clampedFlex = Math.max(0, alongBackBend);
          const kneeAngle = THREE.MathUtils.clamp(Math.atan2(clampedFlex, alongThigh), 0, 2.62); // 0°..150°
          _vDir
            .copy(_vNextDir)
            .multiplyScalar(Math.cos(kneeAngle))
            .addScaledVector(_vHingeFwd, Math.sin(kneeAngle))
            .addScaledVector(_vHingeAxis, outOfPlane * 0.16)
            .normalize();
        }

        if (settings.poleVectorTwist) {
          _vNextDir.copy(footTipPt).sub(heelPt);
          if (_vNextDir.lengthSq() > 1e-5) {
            _vNextDir.normalize();
            _vPole.crossVectors(_vNextDir, _vDir);
            if (_vPole.lengthSq() > 0.04) {
              _vPole.normalize();
              if (_vPole.dot(_vHipsX) < 0) _vPole.negate();
            } else {
              _vPole.copy(_vHipsX);
            }
          } else {
            _vPole.copy(_vHipsX);
          }
          this.solveSwingTwistBone(shinId, shinCal, _vDir, _vPole, 0.75, 0.65, dt, settings.smoothing);
        } else {
          this.solveSwingOnlyBone(shinId, shinCal, _vDir, dt, settings.smoothing);
        }
      }
    }

    // 3. Foot: heel -> toe with shin-relative up axis (stays anatomically natural even when lying horizontally!)
    const footCal = this.calibrated[footId];
    if (footCal) {
      _vDir.copy(footTipPt).sub(heelPt);
      if (_vDir.lengthSq() > 1e-5) {
        _vDir.normalize();
        if (settings.poleVectorTwist) {
          _vPole.copy(kneePt).sub(anklePt);
          if (_vPole.lengthSq() > 1e-5) _vPole.normalize();
          else _vPole.copy(_worldUp);
          this.solveSwingTwistBone(footId, footCal, _vDir, _vPole, 0.85, 0.8, dt, settings.smoothing);
        } else {
          this.solveSwingOnlyBone(footId, footCal, _vDir, dt, settings.smoothing, 0.9);
        }
      }
    }
  }

  private solveSwingOnlyBone(
    boneId: CanonicalBoneId,
    cal: CalibratedBone,
    liveDir: THREE.Vector3,
    dt: number,
    smoothing: number,
    weight = 1.0
  ) {
    safeSetFromUnitVectors(cal.restWorldDir, liveDir, cal.restWorldPole, _qDelta);
    this.applyWorldDeltaToBone(boneId, cal, _qDelta, weight, dt, smoothing);
    cal.bone.updateMatrixWorld(true);
  }

  /**
   * Continuous Unwrapped Swing-Twist Solver (Retargeting Engine v2):
   *  - Eliminates the old 140° -> 0° hard discontinuity snap!
   *  - Unwraps twist angle continuously against previous frame memory and applies smooth tanh saturation.
   */
  private solveSwingTwistBone(
    boneId: CanonicalBoneId,
    cal: CalibratedBone,
    liveDir: THREE.Vector3,
    livePole: THREE.Vector3,
    maxTwistRad: number,
    twistStrength: number,
    dt: number,
    smoothing: number
  ) {
    safeSetFromUnitVectors(cal.restWorldDir, liveDir, cal.restWorldPole, _qSwing);

    _vSwingPole.copy(cal.restWorldPole).applyQuaternion(_qSwing);
    _vSwingPole.addScaledVector(liveDir, -_vSwingPole.dot(liveDir));

    _vProjPole.copy(livePole).addScaledVector(liveDir, -livePole.dot(liveDir));

    if (_vSwingPole.lengthSq() > 1e-5 && _vProjPole.lengthSq() > 1e-5 && twistStrength > 0.01) {
      _vSwingPole.normalize();
      _vProjPole.normalize();

      const cosT = THREE.MathUtils.clamp(_vSwingPole.dot(_vProjPole), -1, 1);
      const sinT = _vCrossScratch.crossVectors(_vSwingPole, _vProjPole).dot(liveDir);
      let rawAngle = Math.atan2(sinT, cosT);

      // Continuous shortest-arc unwrapping prevents sudden ±180° shoulder/forearm flips!
      const prevAngle = this.prevTwistAngles[boneId];
      if (prevAngle !== undefined) {
        let diff = rawAngle - prevAngle;
        while (diff > Math.PI) diff -= Math.PI * 2;
        while (diff < -Math.PI) diff += Math.PI * 2;
        rawAngle = prevAngle + diff;
      }

      // Smooth C1 saturation into [-maxTwistRad, +maxTwistRad] (no cliff edge!)
      const targetTwist = maxTwistRad * Math.tanh((rawAngle * twistStrength) / Math.max(0.15, maxTwistRad));
      const twistAlpha = dt > 0 ? 1 - Math.exp(-16 * dt) : 1;
      const smoothTwist =
        prevAngle !== undefined ? THREE.MathUtils.lerp(prevAngle, targetTwist, twistAlpha) : targetTwist;
      this.prevTwistAngles[boneId] = smoothTwist;

      _qTwist.setFromAxisAngle(liveDir, smoothTwist);
      _qDelta.copy(_qTwist).multiply(_qSwing);
    } else {
      const prevAngle = this.prevTwistAngles[boneId] ?? 0;
      const decayed = dt > 0 ? prevAngle * Math.exp(-8 * dt) : 0;
      this.prevTwistAngles[boneId] = decayed;
      if (Math.abs(decayed) > 1e-4) {
        _qTwist.setFromAxisAngle(liveDir, decayed);
        _qDelta.copy(_qTwist).multiply(_qSwing);
      } else {
        _qDelta.copy(_qSwing);
      }
    }

    this.applyWorldDeltaToBone(boneId, cal, _qDelta, 1.0, dt, smoothing);
    cal.bone.updateMatrixWorld(true);
  }

  private applySmoothedLocalQuat(
    boneId: CanonicalBoneId,
    cal: CalibratedBone,
    localTarget: THREE.Quaternion,
    dt: number,
    smoothing: number
  ) {
    // Apply per-bone Lock, Motion Gain (0%..150%), and local Euler (Pitch/Yaw/Roll) offsets
    _qAdjustedTarget.copy(localTarget);
    const boneOff = this.activeBoneOffsets[boneId];
    if (boneOff) {
      if (boneOff.locked) {
        _qAdjustedTarget.copy(cal.restLocalQuat);
      } else if (Math.abs(boneOff.gain - 1.0) > 0.005) {
        _qRelDelta.copy(cal.restLocalQuat).invert().multiply(_qAdjustedTarget);
        if (_qRelDelta.w < 0) {
          _qRelDelta.set(-_qRelDelta.x, -_qRelDelta.y, -_qRelDelta.z, -_qRelDelta.w);
        }
        const halfAngle = Math.acos(THREE.MathUtils.clamp(_qRelDelta.w, -1, 1));
        const sinHalf = Math.sin(halfAngle);
        if (sinHalf > 1e-4) {
          _vRelAxis.set(_qRelDelta.x / sinHalf, _qRelDelta.y / sinHalf, _qRelDelta.z / sinHalf);
          const scaledAngle = THREE.MathUtils.clamp(halfAngle * 2 * boneOff.gain, -Math.PI * 0.96, Math.PI * 0.96);
          _qRelDelta.setFromAxisAngle(_vRelAxis, scaledAngle);
          _qAdjustedTarget.copy(cal.restLocalQuat).multiply(_qRelDelta);
        } else {
          _qAdjustedTarget.copy(cal.restLocalQuat);
        }
      }

      if (
        Math.abs(boneOff.pitchDeg) > 0.05 ||
        Math.abs(boneOff.yawDeg) > 0.05 ||
        Math.abs(boneOff.rollDeg) > 0.05
      ) {
        _eBoneOffset.set(
          THREE.MathUtils.degToRad(boneOff.pitchDeg),
          THREE.MathUtils.degToRad(boneOff.yawDeg),
          THREE.MathUtils.degToRad(boneOff.rollDeg),
          'YXZ'
        );
        _qBoneOffset.setFromEuler(_eBoneOffset);
        _qAdjustedTarget.multiply(_qBoneOffset);
      }
    }

    if (dt > 0 && smoothing > 0.02) {
      let prev = this.smoothedQuats[boneId];
      if (!prev) {
        prev = _qAdjustedTarget.clone();
        this.smoothedQuats[boneId] = prev;
      } else {
        // Light rotational polish (landmarks are already One-Euro filtered — avoids double-damping lag!)
        const angDiff = prev.angleTo(_qAdjustedTarget);
        const microSuppress = THREE.MathUtils.smoothstep(angDiff, 0.004, 0.035);
        const baseLambda = THREE.MathUtils.lerp(34, 13, smoothing);
        const lambda = baseLambda * (0.45 + 0.55 * microSuppress);
        const alpha = 1 - Math.exp(-lambda * dt);
        prev.slerp(_qAdjustedTarget, alpha);
      }
      cal.bone.quaternion.copy(prev);
    } else {
      cal.bone.quaternion.copy(_qAdjustedTarget);
    }
  }

  private applyWorldDeltaToBone(
    boneId: CanonicalBoneId,
    cal: CalibratedBone,
    worldDelta: THREE.Quaternion,
    weight: number,
    dt: number,
    smoothing: number
  ) {
    _qWorldTarget.copy(worldDelta).multiply(cal.restWorldQuat);

    if (cal.bone.parent) {
      cal.bone.parent.getWorldQuaternion(_qParentWorld);
      _qParentInv.copy(_qParentWorld).invert();
      _qLocalTarget.copy(_qParentInv).multiply(_qWorldTarget);
    } else {
      _qLocalTarget.copy(_qWorldTarget);
    }

    if (weight < 0.999) {
      _qLocalTarget.copy(cal.restLocalQuat).slerp(_qLocalTarget, weight);
    }

    this.applySmoothedLocalQuat(boneId, cal, _qLocalTarget, dt, smoothing);
  }
}
