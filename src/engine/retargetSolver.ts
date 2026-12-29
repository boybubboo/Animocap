import * as THREE from 'three';
import type {
  BoneMapping,
  CanonicalBoneId,
  MotionFrame,
  PoseLandmark3D,
  RigInfo,
  SolverSettings,
} from '../types/mocap';

// ============================================================================
// One-Euro Adaptive Low-Pass Filter (jitter-free when still, crisp when fast)
// ============================================================================

class OneEuroScalar {
  private prevX: number | null = null;
  private prevDx = 0;

  public filter(x: number, dt: number, minCutoff: number, beta: number, dCutoff = 1.0): number {
    if (this.prevX === null || dt <= 0) {
      this.prevX = x;
      this.prevDx = 0;
      return x;
    }
    const clampedDt = Math.max(1 / 240, Math.min(0.15, dt));
    const dx = (x - this.prevX) / clampedDt;
    const alphaD = this.alpha(clampedDt, dCutoff);
    const dxHat = alphaD * dx + (1 - alphaD) * this.prevDx;
    const cutoff = minCutoff + beta * Math.abs(dxHat);
    const alphaX = this.alpha(clampedDt, cutoff);
    const xHat = alphaX * x + (1 - alphaX) * this.prevX;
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

  public filter(target: THREE.Vector3, out: THREE.Vector3, dt: number, minCutoff: number, beta: number): THREE.Vector3 {
    out.set(
      this.fx.filter(target.x, dt, minCutoff, beta),
      this.fy.filter(target.y, dt, minCutoff, beta),
      this.fz.filter(target.z, dt, minCutoff, beta)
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
}

// Full-body anatomical contact clearances (meters) for standing, kneeling, handstands, and horizontal floorwork
const FLOOR_CONTACT_JOINTS: Array<{ id: CanonicalBoneId; clearance: number }> = [
  { id: 'leftFoot', clearance: 0.065 },
  { id: 'rightFoot', clearance: 0.065 },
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

  private landmarkFilters: OneEuroVec3[] = Array.from({ length: 33 }, () => new OneEuroVec3());
  private filteredPoints: THREE.Vector3[] = Array.from({ length: 33 }, () => new THREE.Vector3());
  private rawPoints: THREE.Vector3[] = Array.from({ length: 33 }, () => new THREE.Vector3());
  private rootOffsetFilter = new OneEuroVec3();
  private filteredRootOffset = new THREE.Vector3();
  private rawRootOffset = new THREE.Vector3();

  // Floor contact, persistent foot pinning & pelvis anchor memory
  private prevPelvisY = 0;
  private pelvisPinOffsetX = 0;
  private pelvisPinOffsetZ = 0;
  private leftFootPin: FootPinState = {
    locked: false,
    lockWeight: 0,
    anchorPos: new THREE.Vector3(),
    prevFkPos: new THREE.Vector3(),
    hasPrevFk: false,
  };
  private rightFootPin: FootPinState = {
    locked: false,
    lockWeight: 0,
    anchorPos: new THREE.Vector3(),
    prevFkPos: new THREE.Vector3(),
    hasPrevFk: false,
  };

  // Back-to-camera facing hysteresis & stillness stabilizer memory
  private hasStableFacing = false;
  private stableFacingSign: 1 | -1 = 1;
  private facingFlipHoldSec = 0;
  private prevFacingVec = new THREE.Vector3(0, 0, 1);
  private prevMidShoulder = new THREE.Vector3();
  private hasPrevMidShoulder = false;

  private smoothedQuats: Partial<Record<CanonicalBoneId, THREE.Quaternion>> = {};

  constructor(root: THREE.Object3D, existingMapping?: BoneMapping) {
    this.root = root;
    this.collectBones();
    const auto = autoMapHumanoidBones(this.allBones);
    this.detectedStandard = auto.detectedStandard;
    this.mapping = existingMapping ? { ...auto.mapping, ...existingMapping } : auto.mapping;
    this.calibrateRestPose();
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
      const restWorldPole = new THREE.Vector3(0, 0, 1);
      if (id === 'leftUpperArm' || id === 'rightUpperArm') {
        restWorldPole.crossVectors(restWorldDir, _worldForward);
        if (restWorldPole.lengthSq() < 1e-4) restWorldPole.set(0, -1, 0);
        restWorldPole.normalize();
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
    }

    this.resetFilters();
  }

  public resetToRestPose() {
    for (const cal of Object.values(this.calibrated)) {
      if (!cal) continue;
      cal.bone.quaternion.copy(cal.restLocalQuat);
      cal.bone.position.copy(cal.restLocalPos);
    }
    this.root.updateMatrixWorld(true);
    this.resetFilters();
  }

  public resetFilters() {
    for (const f of this.landmarkFilters) f.reset();
    this.rootOffsetFilter.reset();
    this.filteredRootOffset.set(0, 0, 0);
    this.pelvisPinOffsetX = 0;
    this.pelvisPinOffsetZ = 0;
    this.leftFootPin.locked = false;
    this.leftFootPin.lockWeight = 0;
    this.leftFootPin.hasPrevFk = false;
    this.rightFootPin.locked = false;
    this.rightFootPin.lockWeight = 0;
    this.rightFootPin.hasPrevFk = false;
    this.hasStableFacing = false;
    this.stableFacingSign = 1;
    this.facingFlipHoldSec = 0;
    this.prevFacingVec.set(0, 0, 1);
    this.hasPrevMidShoulder = false;
    this.smoothedQuats = {};
  }

  public getRigInfo(id: string, name: string, format: 'procedural' | 'glb' | 'fbx'): RigInfo {
    let meshCount = 0;
    let hasSkinning = false;
    this.root.traverse((obj) => {
      if ((obj as THREE.Mesh).isMesh) meshCount++;
      if ((obj as THREE.SkinnedMesh).isSkinnedMesh) hasSkinning = true;
    });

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
    };
  }

  /**
   * High-accuracy pose solver supporting:
   *  1) Direct 6-DoF Meta ActionMesh v2 / SMPL-X per-joint quaternions & root position (if provided)
   *  2) Anatomically Clamped Swing-Twist Limb Solving (eliminates elbow/forearm 180° inversion & crossover)
   *  3) Full 3D Orientation Support (upright, crouching, rolling, handstands, horizontal floorwork)
   *  4) Screen-to-World Global Root Trajectory Fusion + Whole-Body Floor Contact Grounding
   */
  public applyPoseFrame(
    frame: Pick<MotionFrame, 'worldLandmarks' | 'landmarks' | 'jointQuaternions' | 'rootPosition'>,
    dt: number,
    settings: SolverSettings,
    referenceScreenHip?: { x: number; y: number; torsoHeight: number; aspect?: number }
  ) {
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

    const minCutoff = THREE.MathUtils.lerp(4.6, 0.55, settings.smoothing);
    const beta = THREE.MathUtils.lerp(1.8, 0.12, settings.smoothing);

    for (let i = 0; i < 33; i++) {
      const srcIdx = flipCompensate ? LR_SWAP_INDEX[i] : i;
      const lm = worldLandmarks[srcIdx];
      this.rawPoints[i].set(lm.x * mirrorSign, -lm.y, -lm.z);
      if (dt > 0 && settings.smoothing > 0.01) {
        this.landmarkFilters[i].filter(this.rawPoints[i], this.filteredPoints[i], dt, minCutoff, beta);
      } else {
        this.filteredPoints[i].copy(this.rawPoints[i]);
      }
    }

    const p = this.filteredPoints;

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

          this.applyWorldDeltaToBone('hips', hipsCal, _qDelta, 1.0, dt, torsoSmoothing);
        }
      }

      const invScale = this.rootScale > 0 ? 1 / this.rootScale : 1;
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

    // 5. Solve Neck & Head orientation (with back-to-camera occluded-face guard so head never snaps backward!)
    const headCal = this.calibrated.head;
    const neckCal = this.calibrated.neck;
    const noseVis = worldLandmarks[0]?.visibility ?? 0.8;
    const midEar = _vC.copy(p[iLEar]).add(p[iREar]).multiplyScalar(0.5);
    const noseFwdDot = _vD.copy(p[0]).sub(midEar).dot(_vChestZ);
    const headOccludedBack = isBackToCamera && (noseVis < 0.58 || noseFwdDot < 0.005);

    if (headOccludedBack) {
      // Face is hidden away from camera — align head/neck smoothly with chest heading instead of noisy nose depth
      _mBasis.makeBasis(_vChestX, _vChestY, _vChestZ);
      _qDelta.setFromRotationMatrix(_mBasis);
      if (neckCal) {
        this.applyWorldDeltaToBone('neck', neckCal, _qDelta, 0.4, dt, torsoSmoothing);
        neckCal.bone.updateMatrixWorld(true);
      }
      if (headCal) {
        this.applyWorldDeltaToBone('head', headCal, _qDelta, 0.85, dt, torsoSmoothing);
        headCal.bone.updateMatrixWorld(true);
      }
    } else {
      _vAxisX.copy(p[iLEar]).sub(p[iREar]);
      if (_vAxisX.lengthSq() > 1e-6) {
        _vAxisX.normalize();
        _vAxisZ.copy(p[0]).sub(midEar);
        if (_vAxisZ.lengthSq() > 1e-6) {
          _vAxisZ.normalize();
          _vAxisY.crossVectors(_vAxisZ, _vAxisX);
          if (_vAxisY.lengthSq() > 1e-5) {
            _vAxisY.normalize();
            _vAxisZ.crossVectors(_vAxisX, _vAxisY).normalize();
            _mBasis.makeBasis(_vAxisX, _vAxisY, _vAxisZ);
            _qDelta.setFromRotationMatrix(_mBasis);

            if (neckCal) {
              this.applyWorldDeltaToBone('neck', neckCal, _qDelta, 0.44, dt, torsoSmoothing);
              neckCal.bone.updateMatrixWorld(true);
            }
            if (headCal) {
              this.applyWorldDeltaToBone('head', headCal, _qDelta, 0.95, dt, torsoSmoothing);
              headCal.bone.updateMatrixWorld(true);
            }
          }
        }
      }
    }

    // 6. Anatomically Clamped Swing-Twist Limbs (zero 180° elbow/forearm inversions!)
    const armOffsetRad = THREE.MathUtils.degToRad(settings.armOffsetDeg);

    this.solveArmChain(
      'leftUpperArm',
      'leftLowerArm',
      'leftHand',
      p[iLShoulder],
      p[iLElbow],
      p[iLWrist],
      p[iLIndex],
      p[iLPinky],
      worldLandmarks[flipCompensate ? LR_SWAP_INDEX[iLIndex] : iLIndex]?.visibility ?? 0.5,
      worldLandmarks[flipCompensate ? LR_SWAP_INDEX[iLPinky] : iLPinky]?.visibility ?? 0.5,
      armOffsetRad,
      settings,
      dt
    );

    this.solveArmChain(
      'rightUpperArm',
      'rightLowerArm',
      'rightHand',
      p[iRShoulder],
      p[iRElbow],
      p[iRWrist],
      p[iRIndex],
      p[iRPinky],
      worldLandmarks[flipCompensate ? LR_SWAP_INDEX[iRIndex] : iRIndex]?.visibility ?? 0.5,
      worldLandmarks[flipCompensate ? LR_SWAP_INDEX[iRPinky] : iRPinky]?.visibility ?? 0.5,
      -armOffsetRad,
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
      settings,
      dt
    );

    // 7. Whole-Body Floor Contact Grounding + Persistent Stance-Foot Pinning & Analytic 2-Bone Leg IK
    if (hipsCal) {
      const invScale = this.rootScale > 0 ? 1 / this.rootScale : 1;
      if (settings.footLock) {
        this.root.updateMatrixWorld(true);

        // Scan lowest surface contact point across feet, knees, hands, elbows, hips, chest, and head
        let minBodySurfaceY = Infinity;
        for (const entry of FLOOR_CONTACT_JOINTS) {
          const cal = this.calibrated[entry.id];
          if (!cal) continue;
          cal.bone.getWorldPosition(_vA);
          const surfaceY = _vA.y - entry.clearance;
          if (surfaceY < minBodySurfaceY) {
            minBodySurfaceY = surfaceY;
          }
        }

        // Only apply airborne jump-lift when dancer is upright (not lying on the floor)
        const jumpLift =
          settings.globalRootTracking && torsoUprightness > 0.55
            ? Math.max(0, this.filteredRootOffset.y - 0.12)
            : 0;

        const floorDeltaY = Number.isFinite(minBodySurfaceY)
          ? -minBodySurfaceY + jumpLift * settings.rootMotionScale
          : 0;

        // Ground pelvis Y smoothly first so feet sit flush on floor plane
        const targetLocalY = hipsCal.bone.position.y + floorDeltaY * invScale;
        const dampAlpha = dt > 0 ? 1 - Math.exp(-24 * dt) : 1;
        this.prevPelvisY = THREE.MathUtils.lerp(this.prevPelvisY, targetLocalY, dampAlpha);
        hipsCal.bone.position.y = this.prevPelvisY;
        hipsCal.bone.updateMatrixWorld(true);

        // Update persistent stance-foot lock pins when upright/crouching
        const canPinFeet = torsoUprightness > 0.55 && jumpLift < 0.04;
        const lFoot = this.calibrated.leftFoot;
        const rFoot = this.calibrated.rightFoot;
        const lFootClearance = lFoot ? Math.max(0.05, lFoot.restWorldPos.y) : 0.065;
        const rFootClearance = rFoot ? Math.max(0.05, rFoot.restWorldPos.y) : 0.065;

        if (lFoot && rFoot && dt > 0) {
          lFoot.bone.getWorldPosition(_vA);
          rFoot.bone.getWorldPosition(_vB);

          this.updateFootPinState(this.leftFootPin, _vA, lFootClearance, canPinFeet, dt);
          this.updateFootPinState(this.rightFootPin, _vB, rFootClearance, canPinFeet, dt);

          // Stage A: Couple pelvis X/Z gently toward active locked foot anchor(s) so macro drift doesn't pull legs out of reach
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
            const pinAlpha = 1 - Math.exp(-16 * dt);
            this.pelvisPinOffsetX = THREE.MathUtils.clamp(this.pelvisPinOffsetX + avgCorrX * pinAlpha, -0.65, 0.65);
            this.pelvisPinOffsetZ = THREE.MathUtils.clamp(this.pelvisPinOffsetZ + avgCorrZ * pinAlpha, -0.65, 0.65);
          } else {
            // Smooth decay when airborne or horizontal
            const decay = Math.exp(-4.5 * dt);
            this.pelvisPinOffsetX *= decay;
            this.pelvisPinOffsetZ *= decay;
          }

          hipsCal.bone.position.x =
            hipsCal.restLocalPos.x + (this.filteredRootOffset.x * settings.rootMotionScale + this.pelvisPinOffsetX) * invScale;
          hipsCal.bone.position.z =
            hipsCal.restLocalPos.z + (this.filteredRootOffset.z * settings.rootMotionScale + this.pelvisPinOffsetZ) * invScale;
          hipsCal.bone.updateMatrixWorld(true);

          // Stage B: Exact Analytic 2-Bone Leg IK pins BOTH planted feet to their exact world (X, floorY, Z) spot!
          if (this.leftFootPin.lockWeight > 0.01) {
            this.solveTwoBoneLegIK(
              'leftUpperLeg',
              'leftLowerLeg',
              'leftFoot',
              this.leftFootPin.anchorPos,
              this.leftFootPin.lockWeight,
              _vHipsZ
            );
          }
          if (this.rightFootPin.lockWeight > 0.01) {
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
          hipsCal.restLocalPos.y + this.filteredRootOffset.y * settings.rootMotionScale * invScale;
      }
      hipsCal.bone.updateMatrixWorld(true);
    }
  }

  /**
   * Hysteresis stance-foot lock detector.
   * Captures a persistent world-space floor anchor when a foot plants low and slow, holds it firmly
   * while standing/squatting/pivoting, and releases smoothly when the foot genuinely lifts or steps.
   */
  private updateFootPinState(
    pin: FootPinState,
    fkWorldPos: THREE.Vector3,
    floorClearance: number,
    canPin: boolean,
    dt: number
  ) {
    const heightAboveFloor = fkWorldPos.y - floorClearance;
    const speed = pin.hasPrevFk && dt > 0.001 ? fkWorldPos.distanceTo(pin.prevFkPos) / dt : 0;
    pin.prevFkPos.copy(fkWorldPos);
    pin.hasPrevFk = true;

    if (!canPin) {
      pin.locked = false;
    } else if (!pin.locked) {
      // Engage firm foot pin when foot is close to floor and nearly stationary
      if (heightAboveFloor < 0.09 && speed < 0.36) {
        pin.locked = true;
        pin.anchorPos.set(fkWorldPos.x, floorClearance, fkWorldPos.z);
      }
    } else {
      // Hold lock with generous hysteresis so mocap jitter never breaks the stance pin
      const horizDrift = Math.hypot(fkWorldPos.x - pin.anchorPos.x, fkWorldPos.z - pin.anchorPos.z);
      if (heightAboveFloor > 0.15 || speed > 0.78 || horizDrift > 0.3) {
        pin.locked = false;
      } else {
        pin.anchorPos.y = floorClearance;
      }
    }

    const targetWeight = pin.locked ? 1.0 : 0.0;
    const rate = pin.locked ? 24 : 14;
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
  }

  /** Backward-compatible convenience wrapper for landmark-only callers */
  public applyPose(worldLandmarks: PoseLandmark3D[], dt: number, settings: SolverSettings) {
    this.applyPoseFrame({ worldLandmarks, landmarks: worldLandmarks }, dt, settings);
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
      const invScale = this.rootScale > 0 ? 1 / this.rootScale : 1;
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

  private solveArmChain(
    upperId: CanonicalBoneId,
    lowerId: CanonicalBoneId,
    handId: CanonicalBoneId,
    shoulderPt: THREE.Vector3,
    elbowPt: THREE.Vector3,
    wristPt: THREE.Vector3,
    indexPt: THREE.Vector3,
    pinkyPt: THREE.Vector3,
    indexVis: number,
    pinkyVis: number,
    zOffsetRad: number,
    settings: SolverSettings,
    dt: number
  ) {
    // 1. Upper Arm: exact shoulder->elbow swing + anatomically clamped elbow-bend twist (eliminates 180° flips!)
    const upperCal = this.calibrated[upperId];
    if (upperCal) {
      _vDir.copy(elbowPt).sub(shoulderPt);
      if (_vDir.lengthSq() > 1e-6) {
        _vDir.normalize();
        if (Math.abs(zOffsetRad) > 1e-4) {
          // Rotate arm offset around current chest forward axis so it stays intuitive even when horizontal
          _qOffset.setFromAxisAngle(_vChestZ, zOffsetRad);
          _vDir.applyQuaternion(_qOffset).normalize();
        }

        if (settings.poleVectorTwist) {
          _vNextDir.copy(wristPt).sub(elbowPt);
          const nextLen = _vNextDir.length();
          if (nextLen > 1e-4) _vNextDir.divideScalar(nextLen);

          _vPole.crossVectors(_vDir, _vNextDir);
          const bendSin = _vPole.length();

          if (bendSin > 0.2) {
            _vPole.divideScalar(bendSin);
            const twistStrength = THREE.MathUtils.smoothstep(bendSin, 0.2, 0.48);
            this.solveSwingTwistBone(upperId, upperCal, _vDir, _vPole, 1.45, twistStrength, dt, settings.smoothing);
          } else {
            // Nearly straight arm: pure minimal-arc swing (zero pole singularity!)
            this.solveSwingOnlyBone(upperId, upperCal, _vDir, dt, settings.smoothing);
          }
        } else {
          this.solveSwingOnlyBone(upperId, upperCal, _vDir, dt, settings.smoothing);
        }
      }
    }

    // 2. Forearm: exact elbow->wrist swing + strictly gated, clamped palm pronation/supination
    const lowerCal = this.calibrated[lowerId];
    const palmSpan = _vPole.copy(indexPt).sub(pinkyPt).length();
    const hasReliablePalm =
      settings.poleVectorTwist && indexVis > 0.62 && pinkyVis > 0.62 && palmSpan > 0.032 && palmSpan < 0.22;

    if (lowerCal) {
      _vDir.copy(wristPt).sub(elbowPt);
      if (_vDir.lengthSq() > 1e-6) {
        _vDir.normalize();
        if (hasReliablePalm) {
          _vPole.divideScalar(palmSpan);
          this.solveSwingTwistBone(lowerId, lowerCal, _vDir, _vPole, 1.25, 0.72, dt, settings.smoothing);
        } else {
          this.solveSwingOnlyBone(lowerId, lowerCal, _vDir, dt, settings.smoothing);
        }
      }
    }

    // 3. Hand: wrist -> mid(index, pinky) with gentle clamped palm roll
    const handCal = this.calibrated[handId];
    if (handCal && (indexVis > 0.45 || pinkyVis > 0.45)) {
      _vC.copy(indexPt).add(pinkyPt).multiplyScalar(0.5);
      _vDir.copy(_vC).sub(wristPt);
      if (_vDir.lengthSq() > 1e-5) {
        _vDir.normalize();
        if (hasReliablePalm) {
          _vPole.copy(indexPt).sub(pinkyPt).normalize();
          this.solveSwingTwistBone(handId, handCal, _vDir, _vPole, 1.05, 0.75, dt, settings.smoothing);
        } else {
          this.solveSwingOnlyBone(handId, handCal, _vDir, dt, settings.smoothing, 0.85);
        }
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
    settings: SolverSettings,
    dt: number
  ) {
    // 1. Thigh: hip -> knee swing + knee bend plane twist clamped to natural hip rotation
    const thighCal = this.calibrated[thighId];
    if (thighCal) {
      _vDir.copy(kneePt).sub(hipPt);
      if (_vDir.lengthSq() > 1e-6) {
        _vDir.normalize();
        if (settings.poleVectorTwist) {
          _vNextDir.copy(anklePt).sub(kneePt);
          if (_vNextDir.lengthSq() > 1e-6) _vNextDir.normalize();
          _vPole.crossVectors(_vDir, _vNextDir);
          const bendSin = _vPole.length();

          if (bendSin > 0.18) {
            _vPole.divideScalar(bendSin);
            // Prevent backward knee inversion by ensuring knee hinge agrees with pelvis +X
            if (_vPole.dot(_vHipsX) < 0) {
              _vPole.copy(_vHipsX);
            }
            const twistStrength = THREE.MathUtils.smoothstep(bendSin, 0.18, 0.42);
            this.solveSwingTwistBone(thighId, thighCal, _vDir, _vPole, 0.95, twistStrength, dt, settings.smoothing);
          } else {
            this.solveSwingTwistBone(thighId, thighCal, _vDir, _vHipsX, 0.6, 0.45, dt, settings.smoothing);
          }
        } else {
          this.solveSwingOnlyBone(thighId, thighCal, _vDir, dt, settings.smoothing);
        }
      }
    }

    // 2. Shin: knee -> ankle swing + pelvis/foot lateral pole
    const shinCal = this.calibrated[shinId];
    if (shinCal) {
      _vDir.copy(anklePt).sub(kneePt);
      if (_vDir.lengthSq() > 1e-6) {
        _vDir.normalize();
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
          // Use shin up-vector (knee - ankle) instead of world +Y so horizontal / kicked-up legs orient feet accurately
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
   * Swing-Twist decomposition with anatomical axial twist clamping:
   *  - Primary direction (swing) hits liveDir with 100% precision.
   *  - Secondary pole computes axial twist around liveDir, scaled by twistStrength and clamped to [-maxTwistRad, +maxTwistRad].
   *  - Mathematically prevents 180° elbow inversions and corkscrew forearms from noisy monocular landmarks.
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

    // Where the rest pole naturally lands after minimal-arc swing
    _vSwingPole.copy(cal.restWorldPole).applyQuaternion(_qSwing);
    _vSwingPole.addScaledVector(liveDir, -_vSwingPole.dot(liveDir));

    // Project target pole perpendicular to liveDir
    _vProjPole.copy(livePole).addScaledVector(liveDir, -livePole.dot(liveDir));

    if (_vSwingPole.lengthSq() > 1e-5 && _vProjPole.lengthSq() > 1e-5 && twistStrength > 0.01) {
      _vSwingPole.normalize();
      _vProjPole.normalize();

      const cosT = THREE.MathUtils.clamp(_vSwingPole.dot(_vProjPole), -1, 1);
      const sinT = _vCrossScratch.crossVectors(_vSwingPole, _vProjPole).dot(liveDir);
      let twistAngle = Math.atan2(sinT, cosT);

      // Ignore sudden near-180° noisy pole reversals; clamp strictly to human anatomical range
      if (Math.abs(twistAngle) > Math.PI * 0.78) {
        twistAngle = 0;
      } else {
        twistAngle = THREE.MathUtils.clamp(twistAngle * twistStrength, -maxTwistRad, maxTwistRad);
      }

      _qTwist.setFromAxisAngle(liveDir, twistAngle);
      _qDelta.copy(_qTwist).multiply(_qSwing);
    } else {
      _qDelta.copy(_qSwing);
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
    if (dt > 0 && smoothing > 0.02) {
      let prev = this.smoothedQuats[boneId];
      if (!prev) {
        prev = localTarget.clone();
        this.smoothedQuats[boneId] = prev;
      } else {
        const lambda = THREE.MathUtils.lerp(42, 10, smoothing);
        const alpha = 1 - Math.exp(-lambda * dt);
        prev.slerp(localTarget, alpha);
      }
      cal.bone.quaternion.copy(prev);
    } else {
      cal.bone.quaternion.copy(localTarget);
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
