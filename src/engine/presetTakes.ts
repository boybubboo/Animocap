import * as THREE from 'three';
import type { FaceBlendshapes, MotionFrame, MotionTake, PoseLandmark3D } from '../types/mocap';

/**
 * Generates expressive, anatomically grounded 33-landmark 3D acting reference takes
 * in MediaPipe/ActionMesh canonical world coordinates:
 *   MediaPipe World Coords: +X = actor's LEFT (viewer's right when facing camera? No: in MP worldLandmarks
 *   when facing camera: left shoulder (11) has +X, right shoulder (12) has -X, +Y is DOWN, -Z is TOWARD camera).
 * Our RetargetSolver converts these exact coordinates cleanly into Three.js right-handed space!
 */

interface SkeletonAngles {
  pelvisY: number;
  pelvisX: number;
  pelvisZ: number;
  pelvisYaw: number;
  pelvisTilt: number;
  spineYaw: number;
  spinePitch: number;
  spineRoll: number;
  headYaw: number;
  headPitch: number;
  headRoll: number;
  lShoulderPitch: number; // + forward
  lShoulderRoll: number;  // 0 = down, +PI/2 = out left, +PI = up
  lElbowBend: number;     // + bends forearm forward/up
  rShoulderPitch: number;
  rShoulderRoll: number;
  rElbowBend: number;
  lHipPitch: number;      // + forward lift
  lHipRoll: number;
  lKneeBend: number;      // + bends shin back
  rHipPitch: number;
  rHipRoll: number;
  rKneeBend: number;
}

function buildWorldLandmarksFromAngles(a: SkeletonAngles): PoseLandmark3D[] {
  // Build in Three.js world space (+Y up, +Z forward, +X actor left) first, then convert to MediaPipe world (+Y down, -Z forward)
  const pts: THREE.Vector3[] = Array.from({ length: 33 }, () => new THREE.Vector3());

  const pelvisPos = new THREE.Vector3(a.pelvisX, a.pelvisY, a.pelvisZ);
  const pelvisQ = new THREE.Quaternion().setFromEuler(new THREE.Euler(a.pelvisTilt, a.pelvisYaw, 0, 'YXZ'));

  const hipHalf = 0.095;
  const lHip = new THREE.Vector3(hipHalf, 0, 0).applyQuaternion(pelvisQ).add(pelvisPos);
  const rHip = new THREE.Vector3(-hipHalf, 0, 0).applyQuaternion(pelvisQ).add(pelvisPos);

  const spineQ = pelvisQ
    .clone()
    .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(a.spinePitch, a.spineYaw, a.spineRoll, 'YXZ')));

  const shoulderCenter = new THREE.Vector3(0, 0.46, 0).applyQuaternion(spineQ).add(pelvisPos);
  const shoulderHalf = 0.175;
  const lShoulder = new THREE.Vector3(shoulderHalf, 0, 0).applyQuaternion(spineQ).add(shoulderCenter);
  const rShoulder = new THREE.Vector3(-shoulderHalf, 0, 0).applyQuaternion(spineQ).add(shoulderCenter);

  // Head & Face landmarks (0 nose, 2 left eye, 5 right eye, 7 left ear, 8 right ear, 9/10 mouth)
  const headQ = spineQ
    .clone()
    .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(a.headPitch, a.headYaw, a.headRoll, 'YXZ')));
  const headCenter = new THREE.Vector3(0, 0.19, 0).applyQuaternion(spineQ).add(shoulderCenter);
  const nose = new THREE.Vector3(0, 0.01, 0.1).applyQuaternion(headQ).add(headCenter);
  const lEye = new THREE.Vector3(0.032, 0.035, 0.082).applyQuaternion(headQ).add(headCenter);
  const rEye = new THREE.Vector3(-0.032, 0.035, 0.082).applyQuaternion(headQ).add(headCenter);
  const lEar = new THREE.Vector3(0.078, 0.015, 0.0).applyQuaternion(headQ).add(headCenter);
  const rEar = new THREE.Vector3(-0.078, 0.015, 0.0).applyQuaternion(headQ).add(headCenter);
  const lMouth = new THREE.Vector3(0.025, -0.035, 0.08).applyQuaternion(headQ).add(headCenter);
  const rMouth = new THREE.Vector3(-0.025, -0.035, 0.08).applyQuaternion(headQ).add(headCenter);

  // Left Arm
  const lUpperLen = 0.285;
  const lForeLen = 0.255;
  const lArmQ = spineQ
    .clone()
    .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(-a.lShoulderPitch, 0, a.lShoulderRoll, 'XYZ')));
  const lElbow = new THREE.Vector3(0, -lUpperLen, 0).applyQuaternion(lArmQ).add(lShoulder);
  const lForeQ = lArmQ.clone().multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(-a.lElbowBend, 0, 0, 'XYZ')));
  const lWrist = new THREE.Vector3(0, -lForeLen, 0).applyQuaternion(lForeQ).add(lElbow);
  const lIndex = new THREE.Vector3(0.02, -0.1, 0.03).applyQuaternion(lForeQ).add(lWrist);
  const lPinky = new THREE.Vector3(-0.02, -0.095, -0.02).applyQuaternion(lForeQ).add(lWrist);
  const lThumb = new THREE.Vector3(0.03, -0.055, 0.045).applyQuaternion(lForeQ).add(lWrist);

  // Right Arm
  const rArmQ = spineQ
    .clone()
    .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(-a.rShoulderPitch, 0, -a.rShoulderRoll, 'XYZ')));
  const rElbow = new THREE.Vector3(0, -lUpperLen, 0).applyQuaternion(rArmQ).add(rShoulder);
  const rForeQ = rArmQ.clone().multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(-a.rElbowBend, 0, 0, 'XYZ')));
  const rWrist = new THREE.Vector3(0, -lForeLen, 0).applyQuaternion(rForeQ).add(rElbow);
  const rIndex = new THREE.Vector3(-0.02, -0.1, 0.03).applyQuaternion(rForeQ).add(rWrist);
  const rPinky = new THREE.Vector3(0.02, -0.095, -0.02).applyQuaternion(rForeQ).add(rWrist);
  const rThumb = new THREE.Vector3(-0.03, -0.055, 0.045).applyQuaternion(rForeQ).add(rWrist);

  // Left Leg
  const thighLen = 0.43;
  const shinLen = 0.42;
  const lLegQ = pelvisQ
    .clone()
    .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(-a.lHipPitch, 0, a.lHipRoll, 'XYZ')));
  const lKnee = new THREE.Vector3(0, -thighLen, 0).applyQuaternion(lLegQ).add(lHip);
  const lShinQ = lLegQ.clone().multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(a.lKneeBend, 0, 0, 'XYZ')));
  const lAnkle = new THREE.Vector3(0, -shinLen, 0).applyQuaternion(lShinQ).add(lKnee);
  const lHeel = new THREE.Vector3(0, -0.06, -0.04).applyQuaternion(lShinQ).add(lAnkle);
  const lFootIndex = new THREE.Vector3(0, -0.06, 0.16).applyQuaternion(lShinQ).add(lAnkle);

  // Right Leg
  const rLegQ = pelvisQ
    .clone()
    .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(-a.rHipPitch, 0, -a.rHipRoll, 'XYZ')));
  const rKnee = new THREE.Vector3(0, -thighLen, 0).applyQuaternion(rLegQ).add(rHip);
  const rShinQ = rLegQ.clone().multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(a.rKneeBend, 0, 0, 'XYZ')));
  const rAnkle = new THREE.Vector3(0, -shinLen, 0).applyQuaternion(rShinQ).add(rKnee);
  const rHeel = new THREE.Vector3(0, -0.06, -0.04).applyQuaternion(rShinQ).add(rAnkle);
  const rFootIndex = new THREE.Vector3(0, -0.06, 0.16).applyQuaternion(rShinQ).add(rAnkle);

  pts[0] = nose;
  pts[1] = lEye;
  pts[2] = lEye;
  pts[3] = lEye;
  pts[4] = rEye;
  pts[5] = rEye;
  pts[6] = rEye;
  pts[7] = lEar;
  pts[8] = rEar;
  pts[9] = lMouth;
  pts[10] = rMouth;
  pts[11] = lShoulder;
  pts[12] = rShoulder;
  pts[13] = lElbow;
  pts[14] = rElbow;
  pts[15] = lWrist;
  pts[16] = rWrist;
  pts[17] = lPinky;
  pts[18] = rPinky;
  pts[19] = lIndex;
  pts[20] = rIndex;
  pts[21] = lThumb;
  pts[22] = rThumb;
  pts[23] = lHip;
  pts[24] = rHip;
  pts[25] = lKnee;
  pts[26] = rKnee;
  pts[27] = lAnkle;
  pts[28] = rAnkle;
  pts[29] = lHeel;
  pts[30] = rHeel;
  pts[31] = lFootIndex;
  pts[32] = rFootIndex;

  // Center at hips and convert Three.js (+X left, +Y up, +Z front) -> MediaPipe World (+X left, +Y down, -Z front)
  const midHip = lHip.clone().add(rHip).multiplyScalar(0.5);
  return pts.map((p) => ({
    x: p.x - midHip.x,
    y: -(p.y - midHip.y),
    z: -(p.z - midHip.z),
    visibility: 0.99,
  }));
}

const PRESET_ASPECT = 16 / 9;
const PRESET_SCALE_Y = 0.44;
const PRESET_SCALE_X = PRESET_SCALE_Y / PRESET_ASPECT;

function projectToScreenLandmarks(
  world: PoseLandmark3D[],
  pelvisX: number,
  pelvisY: number
): PoseLandmark3D[] {
  return world.map((w) => ({
    // Real MediaPipe image coords: actor's left (+w.x) appears on viewer's right (x > 0.5)
    x: 0.5 + (w.x + pelvisX) * PRESET_SCALE_X,
    y: 0.52 + (w.y - (pelvisY - 0.94)) * PRESET_SCALE_Y,
    z: w.z,
    visibility: w.visibility ?? 0.99,
  }));
}

function generateTake(
  id: string,
  name: string,
  duration: number,
  fps: number,
  evaluator: (t: number, phase: number) => SkeletonAngles,
  faceEvaluator?: (t: number, phase: number) => FaceBlendshapes
): MotionTake {
  const count = Math.floor(duration * fps);
  const frames: MotionFrame[] = [];
  const floorSamples: number[] = [];

  for (let i = 0; i <= count; i++) {
    const t = i / fps;
    const phase = (t / duration) * Math.PI * 2;
    const angles = evaluator(t, phase);
    const worldLandmarks = buildWorldLandmarksFromAngles(angles);
    const landmarks = projectToScreenLandmarks(worldLandmarks, angles.pelvisX, angles.pelvisY);
    const faceBlendshapes = faceEvaluator ? faceEvaluator(t, phase) : undefined;

    const lowestFootY = Math.max(
      landmarks[27].y,
      landmarks[28].y,
      landmarks[29].y,
      landmarks[30].y,
      landmarks[31].y,
      landmarks[32].y
    );
    floorSamples.push(lowestFootY);

    frames.push({
      time: t,
      worldLandmarks,
      landmarks,
      source: 'preset',
      confidence: 0.99,
      faceBlendshapes,
      faceConfidence: faceBlendshapes ? 0.98 : undefined,
    });
  }

  floorSamples.sort((a, b) => a - b);
  const floorY = floorSamples[Math.floor(floorSamples.length * 0.85)] ?? 0.92;

  return {
    id,
    name,
    duration,
    fps,
    frames,
    source: 'preset',
    engineLabel: faceEvaluator ? 'Studio Demo + Face' : 'Studio Demo',
    hasFaceCapture: Boolean(faceEvaluator),
    createdAt: Date.now(),
    referenceScreenHip: {
      x: 0.5,
      y: 0.52,
      torsoHeight: 0.46 * PRESET_SCALE_Y,
      aspect: PRESET_ASPECT,
      floorY,
    },
  };
}

export function createPresetActingTakes(): MotionTake[] {
  const monologue = generateTake('preset-monologue', 'Stage Monologue', 5.0, 30, (_t, p) => {
    const sway = Math.sin(p);
    const gesture = Math.sin(p * 2);
    const accent = Math.max(0, Math.sin(p * 2 - 0.6));
    return {
      pelvisY: 0.94 + Math.sin(p * 2) * 0.012,
      pelvisX: sway * 0.06,
      pelvisZ: 0,
      pelvisYaw: sway * 0.16,
      pelvisTilt: 0.03,
      spineYaw: sway * 0.18,
      spinePitch: 0.05 + accent * 0.07,
      spineRoll: -sway * 0.05,
      headYaw: Math.sin(p * 1.0 + 0.5) * 0.28,
      headPitch: -0.05 + Math.sin(p * 3) * 0.08,
      headRoll: Math.sin(p * 2) * 0.07,
      lShoulderPitch: 0.45 + accent * 0.55,
      lShoulderRoll: 0.28 + Math.max(0, gesture) * 0.35,
      lElbowBend: 1.05 + accent * 0.55,
      rShoulderPitch: 0.35 + Math.max(0, -gesture) * 0.62,
      rShoulderRoll: 0.22 + Math.max(0, -gesture) * 0.32,
      rElbowBend: 0.95 + Math.max(0, -gesture) * 0.6,
      lHipPitch: 0.06 + Math.max(0, sway) * 0.06,
      lHipRoll: 0.07,
      lKneeBend: 0.12 + Math.max(0, sway) * 0.08,
      rHipPitch: 0.06 + Math.max(0, -sway) * 0.06,
      rHipRoll: 0.07,
      rKneeBend: 0.12 + Math.max(0, -sway) * 0.08,
    };
  }, (t, p) => {
    // Expressive monologue speech syllables, subtle emphasis brows, natural blinks
    const speech =
      Math.max(0, Math.sin(t * 7.5)) * 0.42 +
      Math.max(0, Math.sin(t * 13.2 + 0.7)) * 0.24;
    const phraseMask = Math.max(0, Math.sin(p * 2 - 0.25));
    const jawOpen = Math.min(0.72, speech * (0.35 + phraseMask * 0.65));
    const blinkCycle = t % 2.45;
    const blink = blinkCycle < 0.14 ? Math.sin((blinkCycle / 0.14) * Math.PI) : 0;
    const browUp = Math.max(0, Math.sin(p * 2 - 0.4)) * 0.55;
    const smile = 0.2 + Math.max(0, Math.sin(p - 0.5)) * 0.35;
    const lookSide = Math.sin(p * 1.0 + 0.4) * 0.35;
    return {
      jawOpen,
      mouthSmileLeft: smile,
      mouthSmileRight: smile * 0.96,
      mouthFunnel: jawOpen * 0.35,
      mouthPucker: Math.max(0, Math.sin(t * 4.5 + 1.1)) * 0.25 * phraseMask,
      eyeBlinkLeft: blink,
      eyeBlinkRight: blink,
      browInnerUp: browUp,
      browOuterUpLeft: browUp * 0.75,
      browOuterUpRight: browUp * 0.75,
      browDownLeft: Math.max(0, -Math.sin(p * 2)) * 0.22,
      browDownRight: Math.max(0, -Math.sin(p * 2)) * 0.22,
      eyeLookOutLeft: Math.max(0, lookSide),
      eyeLookInRight: Math.max(0, lookSide),
      eyeLookInLeft: Math.max(0, -lookSide),
      eyeLookOutRight: Math.max(0, -lookSide),
    };
  });

  const walkCycle = generateTake('preset-walk', 'Confident Stride', 3.2, 30, (_t, p) => {
    const stride = p * 2;
    const lLegSwing = Math.sin(stride);
    const rLegSwing = Math.sin(stride + Math.PI);
    const bounce = Math.abs(Math.sin(stride)) * 0.035;
    return {
      pelvisY: 0.91 + bounce,
      pelvisX: Math.cos(stride) * 0.03,
      pelvisZ: 0,
      pelvisYaw: -lLegSwing * 0.14,
      pelvisTilt: 0.04,
      spineYaw: lLegSwing * 0.22,
      spinePitch: 0.07,
      spineRoll: -Math.cos(stride) * 0.04,
      headYaw: Math.sin(p) * 0.22,
      headPitch: -0.02 + Math.sin(stride * 2) * 0.03,
      headRoll: 0,
      lShoulderPitch: rLegSwing * 0.52 + 0.08,
      lShoulderRoll: 0.12,
      lElbowBend: 0.38 + Math.max(0, rLegSwing) * 0.35,
      rShoulderPitch: lLegSwing * 0.52 + 0.08,
      rShoulderRoll: 0.12,
      rElbowBend: 0.38 + Math.max(0, lLegSwing) * 0.35,
      lHipPitch: lLegSwing * 0.52,
      lHipRoll: 0.03,
      lKneeBend: Math.max(0.06, -Math.cos(stride) * 0.65 + 0.32),
      rHipPitch: rLegSwing * 0.52,
      rHipRoll: 0.03,
      rKneeBend: Math.max(0.06, -Math.cos(stride + Math.PI) * 0.65 + 0.32),
    };
  });

  const actionStrike = generateTake('preset-action', 'Combat Guard & Strike', 3.6, 30, (_t, p) => {
    const punchEnv = Math.pow(Math.max(0, Math.sin(p)), 3);
    const guardBob = Math.sin(p * 4) * 0.02;
    return {
      pelvisY: 0.84 + guardBob,
      pelvisX: -punchEnv * 0.08,
      pelvisZ: punchEnv * 0.14,
      pelvisYaw: -0.45 + punchEnv * 0.85,
      pelvisTilt: 0.1,
      spineYaw: -0.25 + punchEnv * 0.65,
      spinePitch: 0.16 + punchEnv * 0.1,
      spineRoll: -0.06 + punchEnv * 0.12,
      headYaw: 0.55 - punchEnv * 0.95,
      headPitch: -0.1,
      headRoll: 0.04,
      lShoulderPitch: 0.95 - punchEnv * 0.35,
      lShoulderRoll: 0.32,
      lElbowBend: 1.65,
      rShoulderPitch: 0.85 + punchEnv * 0.72,
      rShoulderRoll: 0.28 + punchEnv * 0.12,
      rElbowBend: 1.65 - punchEnv * 1.48,
      lHipPitch: 0.42 + punchEnv * 0.15,
      lHipRoll: 0.18,
      lKneeBend: 0.62,
      rHipPitch: -0.12,
      rHipRoll: 0.16,
      rKneeBend: 0.45,
    };
  });

  const waveGreet = generateTake('preset-wave', 'Hero Wave & Turn', 4.0, 30, (_t, p) => {
    const raise = Math.min(1, Math.max(0, Math.sin(p * 0.5) * 1.4));
    const wave = Math.sin(p * 5) * raise;
    return {
      pelvisY: 0.94 + Math.sin(p * 2) * 0.01,
      pelvisX: Math.sin(p) * 0.04,
      pelvisZ: 0,
      pelvisYaw: Math.sin(p) * 0.22,
      pelvisTilt: 0.02,
      spineYaw: Math.sin(p) * 0.16,
      spinePitch: -0.03,
      spineRoll: -raise * 0.08,
      headYaw: -Math.sin(p) * 0.15,
      headPitch: -0.06,
      headRoll: 0.08 * raise,
      lShoulderPitch: 0.12,
      lShoulderRoll: 0.14,
      lElbowBend: 0.35,
      rShoulderPitch: 0.25 * raise,
      rShoulderRoll: 0.2 + raise * 2.15 + wave * 0.22,
      rElbowBend: 0.35 + raise * 0.65 - wave * 0.28,
      lHipPitch: 0.04,
      lHipRoll: 0.06,
      lKneeBend: 0.08,
      rHipPitch: 0.04,
      rHipRoll: 0.06,
      rKneeBend: 0.08,
    };
  }, (t, p) => {
    const raise = Math.min(1, Math.max(0, Math.sin(p * 0.5) * 1.4));
    const blinkCycle = (t + 0.8) % 2.2;
    const blink = blinkCycle < 0.13 ? Math.sin((blinkCycle / 0.13) * Math.PI) : 0;
    const warmSmile = 0.25 + raise * 0.62;
    return {
      jawOpen: raise * 0.28 * Math.max(0, Math.sin(p * 2.5)),
      mouthSmileLeft: warmSmile,
      mouthSmileRight: warmSmile,
      eyeBlinkLeft: blink,
      eyeBlinkRight: blink,
      browInnerUp: raise * 0.35,
      browOuterUpLeft: raise * 0.45,
      browOuterUpRight: raise * 0.45,
    };
  });

  return [monologue, walkCycle, actionStrike, waveGreet];
}
