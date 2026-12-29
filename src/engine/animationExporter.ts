import * as THREE from 'three';
import { GLTFExporter } from 'three/addons/exporters/GLTFExporter.js';
import type { CanonicalBoneId, MotionFrame, MotionTake, SolverSettings } from '../types/mocap';
import type { HumanoidRetargetSolver } from './retargetSolver';

/**
 * Samples the active MotionTake through the calibrated HumanoidRetargetSolver
 * at the target export FPS to produce an optimized THREE.AnimationClip ready
 * for GLB embedding or Three.js AnimationMixer playback.
 */
export function bakeTakeToAnimationClip(
  solver: HumanoidRetargetSolver,
  take: MotionTake,
  settings: SolverSettings,
  clipName: string,
  targetFps = 30
): THREE.AnimationClip {
  const duration = Math.max(0.1, take.duration);
  const frameCount = Math.max(2, Math.round(duration * targetFps) + 1);
  const dt = 1 / targetFps;

  // Prepare per-bone track storage
  const mappedEntries = Object.entries(solver.calibrated).filter(([, cal]) => Boolean(cal)) as Array<
    [CanonicalBoneId, NonNullable<HumanoidRetargetSolver['calibrated'][CanonicalBoneId]>]
  >;

  const times: number[] = [];
  const quatValues = new Map<string, number[]>();
  const hipsPosValues: number[] = [];
  const hipsBoneName = solver.calibrated.hips?.bone.name;

  for (const [, cal] of mappedEntries) {
    quatValues.set(cal.bone.name, []);
  }

  // Collect custom GLB/FBX facial morph target meshes for baking
  const morphMeshes = take.hasFaceCapture ? solver.getMorphTargetMeshes() : [];
  const morphValues = new Map<string, { count: number; values: number[] }>();
  for (const mesh of morphMeshes) {
    if (mesh.name && mesh.morphTargetInfluences && mesh.morphTargetInfluences.length > 0) {
      morphValues.set(mesh.name, { count: mesh.morphTargetInfluences.length, values: [] });
    }
  }

  // Save current pose before baking, reset filters for clean deterministic pass
  solver.resetToRestPose();

  for (let i = 0; i < frameCount; i++) {
    const t = Math.min(i * dt, duration);
    times.push(t);

    const frame = sampleInterpolatedFrame(take, t);
    solver.applyPoseFrame(frame, dt, settings, take.referenceScreenHip);

    for (const [, cal] of mappedEntries) {
      const q = cal.bone.quaternion;
      const arr = quatValues.get(cal.bone.name);
      if (arr) {
        arr.push(q.x, q.y, q.z, q.w);
      }
      if (hipsBoneName && cal.bone.name === hipsBoneName) {
        const pos = cal.bone.position;
        hipsPosValues.push(pos.x, pos.y, pos.z);
      }
    }

    for (const mesh of morphMeshes) {
      const entry = morphValues.get(mesh.name);
      if (entry && mesh.morphTargetInfluences) {
        for (let m = 0; m < entry.count; m++) {
          entry.values.push(mesh.morphTargetInfluences[m] ?? 0);
        }
      }
    }
  }

  // Restore pristine bind/rest pose on the rig so GLB export stores clean rest geometry
  solver.resetToRestPose();

  const tracks: THREE.KeyframeTrack[] = [];

  if (hipsBoneName && hipsPosValues.length === times.length * 3) {
    tracks.push(new THREE.VectorKeyframeTrack(`${hipsBoneName}.position`, times, hipsPosValues));
  }

  for (const [boneName, values] of quatValues.entries()) {
    if (values.length === times.length * 4) {
      tracks.push(new THREE.QuaternionKeyframeTrack(`${boneName}.quaternion`, times, values));
    }
  }

  for (const [meshName, entry] of morphValues.entries()) {
    if (entry.values.length === times.length * entry.count) {
      tracks.push(new THREE.NumberKeyframeTrack(`${meshName}.morphTargetInfluences`, times, entry.values));
    }
  }

  const clip = new THREE.AnimationClip(clipName || take.name || 'ActionMesh_Take', duration, tracks);
  clip.optimize();
  return clip;
}

/**
 * Exports the user's actual rigged character (GLB/FBX/StudioRig) with the baked
 * acting AnimationClip embedded into a binary .glb file.
 */
export async function exportAnimatedGlb(
  solver: HumanoidRetargetSolver,
  take: MotionTake,
  settings: SolverSettings,
  clipName: string,
  targetFps = 30
): Promise<void> {
  const clip = bakeTakeToAnimationClip(solver, take, settings, clipName, targetFps);
  const exporter = new GLTFExporter();

  const buffer = await new Promise<ArrayBuffer>((resolve, reject) => {
    exporter.parse(
      solver.root,
      (result) => {
        if (result instanceof ArrayBuffer) {
          resolve(result);
        } else {
          const jsonStr = JSON.stringify(result);
          resolve(new TextEncoder().encode(jsonStr).buffer);
        }
      },
      (err) => reject(err),
      {
        binary: true,
        animations: [clip],
        onlyVisible: true,
      }
    );
  });

  const safeName = sanitizeFilename(clipName || take.name || 'animated_character');
  triggerDownload(new Blob([buffer], { type: 'model/gltf-binary' }), `${safeName}.glb`);
}

/**
 * Exports standard BioVision Hierarchy (.bvh) motion capture file compatible with
 * Blender, Maya, MotionBuilder, Unreal Engine, and FBX retargeting workflows.
 */
export function exportMotionBvh(
  solver: HumanoidRetargetSolver,
  take: MotionTake,
  settings: SolverSettings,
  clipName: string,
  targetFps = 30
): void {
  const duration = Math.max(0.1, take.duration);
  const frameCount = Math.max(2, Math.round(duration * targetFps));
  const dt = 1 / targetFps;

  // Canonical BVH hierarchy matching mapped humanoid bones (units in cm for Blender/FBX)
  const bvhOrder: CanonicalBoneId[] = [
    'hips',
    'spine',
    'chest',
    'neck',
    'head',
    'leftUpperArm',
    'leftLowerArm',
    'leftHand',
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

  const header = `HIERARCHY
ROOT Hips
{
  OFFSET 0.00 96.00 0.00
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT Spine
  {
    OFFSET 0.00 14.00 0.00
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT Chest
    {
      OFFSET 0.00 20.00 0.00
      CHANNELS 3 Zrotation Xrotation Yrotation
      JOINT Neck
      {
        OFFSET 0.00 20.00 0.00
        CHANNELS 3 Zrotation Xrotation Yrotation
        JOINT Head
        {
          OFFSET 0.00 11.00 0.00
          CHANNELS 3 Zrotation Xrotation Yrotation
          End Site
          {
            OFFSET 0.00 18.00 0.00
          }
        }
      }
      JOINT LeftUpperArm
      {
        OFFSET 18.00 15.50 0.00
        CHANNELS 3 Zrotation Xrotation Yrotation
        JOINT LeftLowerArm
        {
          OFFSET 28.00 0.00 0.00
          CHANNELS 3 Zrotation Xrotation Yrotation
          JOINT LeftHand
          {
            OFFSET 25.00 0.00 0.00
            CHANNELS 3 Zrotation Xrotation Yrotation
            End Site
            {
              OFFSET 12.00 0.00 0.00
            }
          }
        }
      }
      JOINT RightUpperArm
      {
        OFFSET -18.00 15.50 0.00
        CHANNELS 3 Zrotation Xrotation Yrotation
        JOINT RightLowerArm
        {
          OFFSET -28.00 0.00 0.00
          CHANNELS 3 Zrotation Xrotation Yrotation
          JOINT RightHand
          {
            OFFSET -25.00 0.00 0.00
            CHANNELS 3 Zrotation Xrotation Yrotation
            End Site
            {
              OFFSET -12.00 0.00 0.00
            }
          }
        }
      }
    }
  }
  JOINT LeftUpperLeg
  {
    OFFSET 9.50 -4.00 0.00
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT LeftLowerLeg
    {
      OFFSET 0.00 -43.00 0.00
      CHANNELS 3 Zrotation Xrotation Yrotation
      JOINT LeftFoot
      {
        OFFSET 0.00 -41.00 0.00
        CHANNELS 3 Zrotation Xrotation Yrotation
        End Site
        {
          OFFSET 0.00 -8.00 16.00
        }
      }
    }
  }
  JOINT RightUpperLeg
  {
    OFFSET -9.50 -4.00 0.00
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT RightLowerLeg
    {
      OFFSET 0.00 -43.00 0.00
      CHANNELS 3 Zrotation Xrotation Yrotation
      JOINT RightFoot
      {
        OFFSET 0.00 -41.00 0.00
        CHANNELS 3 Zrotation Xrotation Yrotation
        End Site
        {
          OFFSET 0.00 -8.00 16.00
        }
      }
    }
  }
}
MOTION
Frames: ${frameCount}
Frame Time: ${dt.toFixed(6)}
`;

  solver.resetToRestPose();
  const euler = new THREE.Euler(0, 0, 0, 'ZXY');
  const qRel = new THREE.Quaternion();
  const qRestInv = new THREE.Quaternion();
  const lines: string[] = [];

  for (let i = 0; i < frameCount; i++) {
    const t = Math.min(i * dt, duration);
    const frame = sampleInterpolatedFrame(take, t);
    solver.applyPoseFrame(frame, dt, settings, take.referenceScreenHip);

    const row: string[] = [];
    const hipsCal = solver.calibrated.hips;
    if (hipsCal) {
      const dx = (hipsCal.bone.position.x - hipsCal.restLocalPos.x) * 100 * solver.rootScale;
      const dy = (96 + (hipsCal.bone.position.y - hipsCal.restLocalPos.y) * 100 * solver.rootScale);
      const dz = (hipsCal.bone.position.z - hipsCal.restLocalPos.z) * 100 * solver.rootScale;
      row.push(dx.toFixed(3), dy.toFixed(3), dz.toFixed(3));
    } else {
      row.push('0.000', '96.000', '0.000');
    }

    for (const id of bvhOrder) {
      const cal = solver.calibrated[id];
      if (cal) {
        qRestInv.copy(cal.restLocalQuat).invert();
        qRel.copy(qRestInv).multiply(cal.bone.quaternion);
        euler.setFromQuaternion(qRel, 'ZXY');
        row.push(
          THREE.MathUtils.radToDeg(euler.z).toFixed(3),
          THREE.MathUtils.radToDeg(euler.x).toFixed(3),
          THREE.MathUtils.radToDeg(euler.y).toFixed(3)
        );
      } else {
        row.push('0.000', '0.000', '0.000');
      }
    }

    lines.push(row.join(' '));
  }

  solver.resetToRestPose();
  const safeName = sanitizeFilename(clipName || take.name || 'actionmesh_mocap');
  triggerDownload(new Blob([header + lines.join('\n') + '\n'], { type: 'text/plain;charset=utf-8' }), `${safeName}.bvh`);
}

/**
 * Exports the baked Three.js AnimationClip JSON (loadable via THREE.AnimationClip.parse)
 * along with bone mapping metadata.
 */
export function exportAnimationClipJson(
  solver: HumanoidRetargetSolver,
  take: MotionTake,
  settings: SolverSettings,
  clipName: string,
  targetFps = 30
): void {
  const clip = bakeTakeToAnimationClip(solver, take, settings, clipName, targetFps);
  const payload = {
    generator: 'ActionRig Studio',
    source: take.source,
    engineLabel: take.engineLabel || take.source,
    hasFaceCapture: Boolean(take.hasFaceCapture),
    fps: targetFps,
    boneMapping: solver.mapping,
    clip: THREE.AnimationClip.toJSON(clip),
    faceBlendshapeFrames: take.hasFaceCapture
      ? take.frames
          .filter((f) => Boolean(f.faceBlendshapes))
          .map((f) => ({ time: Number(f.time.toFixed(4)), weights: f.faceBlendshapes }))
      : undefined,
  };
  const safeName = sanitizeFilename(clipName || take.name || 'actionmesh_clip');
  triggerDownload(new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' }), `${safeName}.clip.json`);
}

const _qa = new THREE.Quaternion();
const _qb = new THREE.Quaternion();

export function sampleInterpolatedFrame(
  take: MotionTake,
  timeSec: number
): Pick<
  MotionFrame,
  'worldLandmarks' | 'landmarks' | 'jointQuaternions' | 'rootPosition' | 'faceBlendshapes' | 'headRotation'
> {
  const frames = take.frames;
  if (frames.length === 0) return { worldLandmarks: [], landmarks: [] };
  if (frames.length === 1 || timeSec <= frames[0].time) return frames[0];
  const last = frames[frames.length - 1];
  if (timeSec >= last.time) return last;

  let lo = 0;
  let hi = frames.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].time <= timeSec) lo = mid;
    else hi = mid;
  }

  const f0 = frames[lo];
  const f1 = frames[hi];
  const span = Math.max(1e-5, f1.time - f0.time);
  const alpha = THREE.MathUtils.clamp((timeSec - f0.time) / span, 0, 1);

  const worldLandmarks = f0.worldLandmarks.map((a, idx) => {
    const b = f1.worldLandmarks[idx] || a;
    return {
      x: a.x + (b.x - a.x) * alpha,
      y: a.y + (b.y - a.y) * alpha,
      z: a.z + (b.z - a.z) * alpha,
      visibility: (a.visibility ?? 1) * (1 - alpha) + (b.visibility ?? 1) * alpha,
    };
  });

  const landmarks = f0.landmarks.map((a, idx) => {
    const b = f1.landmarks[idx] || a;
    return {
      x: a.x + (b.x - a.x) * alpha,
      y: a.y + (b.y - a.y) * alpha,
      z: a.z + (b.z - a.z) * alpha,
      visibility: (a.visibility ?? 1) * (1 - alpha) + (b.visibility ?? 1) * alpha,
    };
  });

  let jointQuaternions: MotionFrame['jointQuaternions'];
  if (f0.jointQuaternions && f1.jointQuaternions) {
    jointQuaternions = {};
    for (const k of Object.keys(f0.jointQuaternions) as CanonicalBoneId[]) {
      const qa = f0.jointQuaternions[k];
      const qb = f1.jointQuaternions[k];
      if (qa && qb) {
        _qa.set(qa[0], qa[1], qa[2], qa[3]);
        _qb.set(qb[0], qb[1], qb[2], qb[3]);
        _qa.slerp(_qb, alpha);
        jointQuaternions[k] = [_qa.x, _qa.y, _qa.z, _qa.w];
      } else if (qa) {
        jointQuaternions[k] = qa;
      }
    }
  }

  let rootPosition: [number, number, number] | undefined;
  if (f0.rootPosition && f1.rootPosition) {
    rootPosition = [
      f0.rootPosition[0] + (f1.rootPosition[0] - f0.rootPosition[0]) * alpha,
      f0.rootPosition[1] + (f1.rootPosition[1] - f0.rootPosition[1]) * alpha,
      f0.rootPosition[2] + (f1.rootPosition[2] - f0.rootPosition[2]) * alpha,
    ];
  }

  let faceBlendshapes: MotionFrame['faceBlendshapes'];
  if (f0.faceBlendshapes || f1.faceBlendshapes) {
    const aFace = f0.faceBlendshapes;
    const bFace = f1.faceBlendshapes;
    faceBlendshapes = {};
    const keys = new Set<string>([
      ...(aFace ? Object.keys(aFace) : []),
      ...(bFace ? Object.keys(bFace) : []),
    ]);
    keys.forEach((k) => {
      const va = aFace?.[k] ?? 0;
      const vb = bFace?.[k] ?? 0;
      faceBlendshapes![k] = va + (vb - va) * alpha;
    });
  }

  let headRotation: [number, number, number] | undefined;
  if (f0.headRotation && f1.headRotation) {
    headRotation = [
      f0.headRotation[0] + (f1.headRotation[0] - f0.headRotation[0]) * alpha,
      f0.headRotation[1] + (f1.headRotation[1] - f0.headRotation[1]) * alpha,
      f0.headRotation[2] + (f1.headRotation[2] - f0.headRotation[2]) * alpha,
    ];
  } else {
    headRotation = f0.headRotation || f1.headRotation;
  }

  return { worldLandmarks, landmarks, jointQuaternions, rootPosition, faceBlendshapes, headRotation };
}

export function sampleInterpolatedLandmarks(take: MotionTake, timeSec: number) {
  return sampleInterpolatedFrame(take, timeSec).worldLandmarks;
}

function sanitizeFilename(raw: string): string {
  return raw.trim().replace(/[^a-zA-Z0-9_-]+/g, '_').replace(/^_+|_+$/g, '') || 'actionrig_export';
}

export function triggerDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  window.setTimeout(() => URL.revokeObjectURL(url), 1500);
}
