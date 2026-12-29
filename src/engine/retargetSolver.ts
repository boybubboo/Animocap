import * as THREE from 'three';
import type { BoneMapping, CanonicalBoneId, PoseLandmark3D, RigInfo, SolverSettings } from '../types/mocap';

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
  neck: [/^neck$/i, /mixamorig.*neck/i, /^neck[_.]?0?1$/i, /def[-_.]?neck/i],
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
        // Reject finger/toe/twist/end bones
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
// Calibrated Bone Rest State + Quaternion Retargeting Engine
// ============================================================================

interface CalibratedBone {
  bone: THREE.Bone;
  restLocalQuat: THREE.Quaternion;
  restWorldQuat: THREE.Quaternion;
  restLocalPos: THREE.Vector3;
  restWorldPos: THREE.Vector3;
  restWorldDir: THREE.Vector3; // Direction from this bone to its primary child in rest pose
}

// Reusable scratch math objects (Zero GC inside render/retarget loop)
const _vA = new THREE.Vector3();
const _vB = new THREE.Vector3();
const _vC = new THREE.Vector3();
const _vDir = new THREE.Vector3();
const _vAxisX = new THREE.Vector3();
const _vAxisY = new THREE.Vector3();
const _vAxisZ = new THREE.Vector3();
const _mBasis = new THREE.Matrix4();
const _qWorldTarget = new THREE.Quaternion();
const _qDelta = new THREE.Quaternion();
const _qParentWorld = new THREE.Quaternion();
const _qParentInv = new THREE.Quaternion();
const _qLocalTarget = new THREE.Quaternion();
const _qOffset = new THREE.Quaternion();
const _eulerScratch = new THREE.Euler();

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
  private prevPelvisY = 0;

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

      this.calibrated[id] = {
        bone,
        restLocalQuat: bone.quaternion.clone(),
        restWorldQuat,
        restLocalPos: bone.position.clone(),
        restWorldPos,
        restWorldDir,
      };
    }

    // Detect A-Pose vs T-Pose from LeftUpperArm rest direction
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
   * Solves and applies a single 33-landmark world pose frame onto the calibrated skeleton.
   * Zero per-frame heap allocations.
   */
  public applyPose(worldLandmarks: PoseLandmark3D[], dt: number, settings: SolverSettings) {
    if (!worldLandmarks || worldLandmarks.length < 33) return;

    // 1. Convert MediaPipe/ActionMesh world coordinates (+Y down, -Z toward camera)
    //    into Three.js world space (+Y up, +Z forward, +X character left).
    //    If mirror is enabled (default for webcam acting), swap left/right X & landmarks cleanly.
    const mirrorSign = settings.mirror ? -1 : 1;
    const minCutoff = THREE.MathUtils.lerp(4.2, 0.45, settings.smoothing);
    const beta = THREE.MathUtils.lerp(1.4, 0.08, settings.smoothing);

    for (let i = 0; i < 33; i++) {
      const lm = worldLandmarks[i];
      this.rawPoints[i].set(lm.x * mirrorSign, -lm.y, -lm.z);
      if (dt > 0 && settings.smoothing > 0.01) {
        this.landmarkFilters[i].filter(this.rawPoints[i], this.filteredPoints[i], dt, minCutoff, beta);
      } else {
        this.filteredPoints[i].copy(this.rawPoints[i]);
      }
    }

    const p = this.filteredPoints;

    // Pick left/right landmark indices respecting mirror mode
    const iLShoulder = settings.mirror ? 12 : 11;
    const iRShoulder = settings.mirror ? 11 : 12;
    const iLElbow = settings.mirror ? 14 : 13;
    const iRElbow = settings.mirror ? 13 : 14;
    const iLWrist = settings.mirror ? 16 : 15;
    const iRWrist = settings.mirror ? 15 : 16;
    const iLIndex = settings.mirror ? 20 : 19;
    const iRIndex = settings.mirror ? 19 : 20;
    const iLHip = settings.mirror ? 24 : 23;
    const iRHip = settings.mirror ? 23 : 24;
    const iLKnee = settings.mirror ? 26 : 25;
    const iRKnee = settings.mirror ? 25 : 26;
    const iLAnkle = settings.mirror ? 28 : 27;
    const iRAnkle = settings.mirror ? 27 : 28;
    const iLFoot = settings.mirror ? 32 : 31;
    const iRFoot = settings.mirror ? 31 : 32;
    const iLEar = settings.mirror ? 8 : 7;
    const iREar = settings.mirror ? 7 : 8;

    const midHip = _vA.copy(p[iLHip]).add(p[iRHip]).multiplyScalar(0.5);
    const midShoulder = _vB.copy(p[iLShoulder]).add(p[iRShoulder]).multiplyScalar(0.5);

    // 2. Solve Hips (Pelvis) orthonormal orientation frame
    const hipsCal = this.calibrated.hips;
    if (hipsCal) {
      // +X = Left hip - Right hip
      _vAxisX.copy(p[iLHip]).sub(p[iRHip]);
      if (_vAxisX.lengthSq() > 1e-6) {
        _vAxisX.normalize();
        // +Y = MidShoulder - MidHip
        _vAxisY.copy(midShoulder).sub(midHip).normalize();
        // +Z = X cross Y (points forward)
        _vAxisZ.crossVectors(_vAxisX, _vAxisY).normalize();
        // Re-orthogonalize Y = Z cross X
        _vAxisY.crossVectors(_vAxisZ, _vAxisX).normalize();

        _mBasis.makeBasis(_vAxisX, _vAxisY, _vAxisZ);
        _qDelta.setFromRotationMatrix(_mBasis);

        this.applyWorldDeltaToBone(hipsCal, _qDelta, 0.92);
      }

      // Root hip lateral/vertical motion
      if (settings.rootMotionScale > 0) {
        const localScale = this.rootScale > 0 ? 1 / this.rootScale : 1;
        const hipShiftX = midHip.x * 0.45 * settings.rootMotionScale * localScale;
        const hipShiftZ = midHip.z * 0.35 * settings.rootMotionScale * localScale;
        hipsCal.bone.position.x = hipsCal.restLocalPos.x + hipShiftX;
        hipsCal.bone.position.z = hipsCal.restLocalPos.z + hipShiftZ;
      } else {
        hipsCal.bone.position.x = hipsCal.restLocalPos.x;
        hipsCal.bone.position.z = hipsCal.restLocalPos.z;
      }

      hipsCal.bone.updateMatrixWorld(true);
    }

    // 3. Solve Spine & Chest twist/lean from shoulder-line vs hip-line
    const spineCal = this.calibrated.spine;
    const chestCal = this.calibrated.chest;
    _vAxisX.copy(p[iLShoulder]).sub(p[iRShoulder]);
    if (_vAxisX.lengthSq() > 1e-6) {
      _vAxisX.normalize();
      _vAxisY.copy(midShoulder).sub(midHip).normalize();
      _vAxisZ.crossVectors(_vAxisX, _vAxisY).normalize();
      _vAxisY.crossVectors(_vAxisZ, _vAxisX).normalize();
      _mBasis.makeBasis(_vAxisX, _vAxisY, _vAxisZ);
      _qDelta.setFromRotationMatrix(_mBasis);

      if (spineCal) {
        this.applyWorldDeltaToBone(spineCal, _qDelta, 0.55);
        spineCal.bone.updateMatrixWorld(true);
      }
      if (chestCal) {
        this.applyWorldDeltaToBone(chestCal, _qDelta, 0.85);
        chestCal.bone.updateMatrixWorld(true);
      }
    }

    // 4. Solve Neck & Head orientation from Ear-line + Nose forward vector
    const headCal = this.calibrated.head;
    const neckCal = this.calibrated.neck;
    _vAxisX.copy(p[iLEar]).sub(p[iREar]);
    if (_vAxisX.lengthSq() > 1e-6) {
      _vAxisX.normalize();
      const midEar = _vC.copy(p[iLEar]).add(p[iREar]).multiplyScalar(0.5);
      _vAxisZ.copy(p[0]).sub(midEar);
      if (_vAxisZ.lengthSq() > 1e-6) {
        _vAxisZ.normalize();
        _vAxisY.crossVectors(_vAxisZ, _vAxisX).normalize();
        _vAxisZ.crossVectors(_vAxisX, _vAxisY).normalize();
        _mBasis.makeBasis(_vAxisX, _vAxisY, _vAxisZ);
        _qDelta.setFromRotationMatrix(_mBasis);

        if (neckCal) {
          this.applyWorldDeltaToBone(neckCal, _qDelta, 0.45);
          neckCal.bone.updateMatrixWorld(true);
        }
        if (headCal) {
          this.applyWorldDeltaToBone(headCal, _qDelta, 0.92);
          headCal.bone.updateMatrixWorld(true);
        }
      }
    }

    // 5. Solve Limbs sequentially down each kinematic chain (parent world matrix updates after each joint!)
    const armOffsetRad = THREE.MathUtils.degToRad(settings.armOffsetDeg);

    // Left Arm Chain
    this.solveLimbDirection('leftUpperArm', p[iLShoulder], p[iLElbow], armOffsetRad, 1);
    this.solveLimbDirection('leftLowerArm', p[iLElbow], p[iLWrist], 0, 1);
    this.solveLimbDirection('leftHand', p[iLWrist], p[iLIndex], 0, 1);

    // Right Arm Chain
    this.solveLimbDirection('rightUpperArm', p[iRShoulder], p[iRElbow], -armOffsetRad, -1);
    this.solveLimbDirection('rightLowerArm', p[iRElbow], p[iRWrist], 0, -1);
    this.solveLimbDirection('rightHand', p[iRWrist], p[iRIndex], 0, -1);

    // Left Leg Chain
    this.solveLimbDirection('leftUpperLeg', p[iLHip], p[iLKnee], 0, 0);
    this.solveLimbDirection('leftLowerLeg', p[iLKnee], p[iLAnkle], 0, 0);
    this.solveLimbDirection('leftFoot', p[iLAnkle], p[iLFoot], 0, 0);

    // Right Leg Chain
    this.solveLimbDirection('rightUpperLeg', p[iRHip], p[iRKnee], 0, 0);
    this.solveLimbDirection('rightLowerLeg', p[iRKnee], p[iRAnkle], 0, 0);
    this.solveLimbDirection('rightFoot', p[iRAnkle], p[iRFoot], 0, 0);

    // 6. Foot Grounding Lock (keeps lowest foot planted smoothly at y = 0.0)
    if (hipsCal) {
      if (settings.footLock) {
        this.root.updateMatrixWorld(true);
        const lFoot = this.calibrated.leftFoot;
        const rFoot = this.calibrated.rightFoot;
        let lowestFootDeltaY = 0;

        if (lFoot && rFoot) {
          lFoot.bone.getWorldPosition(_vA);
          rFoot.bone.getWorldPosition(_vB);
          const minCurrentY = Math.min(_vA.y, _vB.y);
          const minRestY = Math.min(lFoot.restWorldPos.y, rFoot.restWorldPos.y);
          lowestFootDeltaY = minRestY - minCurrentY;
        }

        const invScale = this.rootScale > 0 ? 1 / this.rootScale : 1;
        const targetLocalY = hipsCal.restLocalPos.y + lowestFootDeltaY * invScale;
        const dampAlpha = dt > 0 ? 1 - Math.exp(-18 * dt) : 1;
        this.prevPelvisY = THREE.MathUtils.lerp(this.prevPelvisY, targetLocalY, dampAlpha);
        hipsCal.bone.position.y = this.prevPelvisY;
      } else {
        hipsCal.bone.position.y = hipsCal.restLocalPos.y;
      }
      hipsCal.bone.updateMatrixWorld(true);
    }
  }

  private solveLimbDirection(
    boneId: CanonicalBoneId,
    fromPt: THREE.Vector3,
    toPt: THREE.Vector3,
    zOffsetRad: number,
    _side: number
  ) {
    const cal = this.calibrated[boneId];
    if (!cal) return;

    _vDir.copy(toPt).sub(fromPt);
    if (_vDir.lengthSq() < 1e-6) return;
    _vDir.normalize();

    if (Math.abs(zOffsetRad) > 1e-4) {
      _eulerScratch.set(0, 0, zOffsetRad);
      _qOffset.setFromEuler(_eulerScratch);
      _vDir.applyQuaternion(_qOffset).normalize();
    }

    // Minimal-arc world rotation from restWorldDir -> live target direction
    _qDelta.setFromUnitVectors(cal.restWorldDir, _vDir);
    this.applyWorldDeltaToBone(cal, _qDelta, 1.0);
    cal.bone.updateMatrixWorld(true);
  }

  private applyWorldDeltaToBone(cal: CalibratedBone, worldDelta: THREE.Quaternion, weight: number) {
    // Target world quaternion = worldDelta * restWorldQuat
    _qWorldTarget.copy(worldDelta).multiply(cal.restWorldQuat);

    // Convert into parent's current live world space
    if (cal.bone.parent) {
      cal.bone.parent.getWorldQuaternion(_qParentWorld);
      _qParentInv.copy(_qParentWorld).invert();
      _qLocalTarget.copy(_qParentInv).multiply(_qWorldTarget);
    } else {
      _qLocalTarget.copy(_qWorldTarget);
    }

    if (weight < 0.999) {
      cal.bone.quaternion.copy(cal.restLocalQuat).slerp(_qLocalTarget, weight);
    } else {
      cal.bone.quaternion.copy(_qLocalTarget);
    }
  }
}
