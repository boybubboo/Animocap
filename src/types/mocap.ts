export type CanonicalBoneId =
  | 'hips'
  | 'spine'
  | 'chest'
  | 'neck'
  | 'head'
  | 'leftShoulder'
  | 'leftUpperArm'
  | 'leftLowerArm'
  | 'leftHand'
  | 'rightShoulder'
  | 'rightUpperArm'
  | 'rightLowerArm'
  | 'rightHand'
  | 'leftUpperLeg'
  | 'leftLowerLeg'
  | 'leftFoot'
  | 'rightUpperLeg'
  | 'rightLowerLeg'
  | 'rightFoot';

export const CANONICAL_BONE_LIST: { id: CanonicalBoneId; label: string; group: 'Core' | 'Left Arm' | 'Right Arm' | 'Left Leg' | 'Right Leg' }[] = [
  { id: 'hips', label: 'Hips (Root)', group: 'Core' },
  { id: 'spine', label: 'Spine', group: 'Core' },
  { id: 'chest', label: 'Chest', group: 'Core' },
  { id: 'neck', label: 'Neck', group: 'Core' },
  { id: 'head', label: 'Head', group: 'Core' },
  { id: 'leftShoulder', label: 'Left Shoulder', group: 'Left Arm' },
  { id: 'leftUpperArm', label: 'Left Upper Arm', group: 'Left Arm' },
  { id: 'leftLowerArm', label: 'Left Forearm', group: 'Left Arm' },
  { id: 'leftHand', label: 'Left Hand', group: 'Left Arm' },
  { id: 'rightShoulder', label: 'Right Shoulder', group: 'Right Arm' },
  { id: 'rightUpperArm', label: 'Right Upper Arm', group: 'Right Arm' },
  { id: 'rightLowerArm', label: 'Right Forearm', group: 'Right Arm' },
  { id: 'rightHand', label: 'Right Hand', group: 'Right Arm' },
  { id: 'leftUpperLeg', label: 'Left Thigh', group: 'Left Leg' },
  { id: 'leftLowerLeg', label: 'Left Shin', group: 'Left Leg' },
  { id: 'leftFoot', label: 'Left Foot', group: 'Left Leg' },
  { id: 'rightUpperLeg', label: 'Right Thigh', group: 'Right Leg' },
  { id: 'rightLowerLeg', label: 'Right Shin', group: 'Right Leg' },
  { id: 'rightFoot', label: 'Right Foot', group: 'Right Leg' },
];

export type BoneMapping = Partial<Record<CanonicalBoneId, string>>;

export interface PoseLandmark3D {
  x: number;
  y: number;
  z: number;
  visibility?: number;
}

export type MotionSourceType = 'browser-gpu' | 'actionmesh-v2-cuda' | 'preset';

export interface MotionFrame {
  time: number;
  landmarks: PoseLandmark3D[]; // Normalized 2D/depth screen landmarks (for overlay + global root trajectory)
  worldLandmarks: PoseLandmark3D[]; // Metric 3D world landmarks (meters, hip-centered)
  source: MotionSourceType;
  confidence?: number;
  // Optional native 6-DoF rotations & global root translation from Meta ActionMesh v2 / SMPL-X CUDA bridge
  jointQuaternions?: Partial<Record<CanonicalBoneId, [number, number, number, number]>>;
  rootPosition?: [number, number, number];
}

export interface MotionTake {
  id: string;
  assetId?: string;
  name: string;
  duration: number;
  fps: number;
  frames: MotionFrame[];
  source: MotionSourceType;
  createdAt: number;
  videoUrl?: string;
  videoBlob?: Blob;
  // Baseline screen-space calibration computed from first clear standing frames
  referenceScreenHip?: { x: number; y: number; torsoHeight: number; aspect?: number };
}

export interface UploadedAssetMeta {
  id: string;
  name: string;
  kind: 'character' | 'video';
  format: string; // e.g. 'GLB', 'FBX', 'MP4', 'WEBM'
  sizeBytes: number;
  createdAt: number;
  inBuffer: boolean;
  inStorage: boolean;
}

export interface GpuCapabilities {
  rendererName: string;
  vendor: string;
  isNvidia: boolean;
  isSoftwareGl: boolean;
  hasWebGpu: boolean;
  webGpuAdapterName: string | null;
  maxTextureSize: number;
}

export type SolverEngineMode = 'browser-gpu' | 'actionmesh-v2-cuda';

export interface SolverSettings {
  engine: SolverEngineMode;
  cudaEndpoint: string;
  smoothing: number; // 0 to 1 (One-Euro temporal smoothing intensity)
  footLock: boolean;
  rootMotionScale: number; // 0 to 1.5
  armOffsetDeg: number; // -25 to +25 deg shoulder fine-tune
  mirror: boolean;
  restPoseMode: 'auto' | 't-pose' | 'a-pose';
  temporalConsistency: number; // 0 to 1 ActionMesh temporal stability blend
  poleVectorTwist: boolean; // Full 3-axis swing-twist + clavicle + wrist/foot plane solving
  globalRootTracking: boolean; // Fuse screen-space hip travel & apparent scale for walking/crouching/jumping
  backFacingStabilizer: boolean; // Prevent 180-deg front/back flips when standing still with back to camera
}

export interface RigInfo {
  id: string;
  name: string;
  format: 'procedural' | 'glb' | 'fbx';
  boneCount: number;
  mappedCount: number;
  meshCount: number;
  hasSkinning: boolean;
  detectedStandard: string;
  detectedRestPose: 'T-Pose' | 'A-Pose';
  boneNames: string[];
}

export type CameraPreset = 'front' | 'three-quarter' | 'side' | 'upper-body';

export interface CudaServerStatus {
  connected: boolean;
  checking: boolean;
  gpuName: string | null;
  vramGb: number | null;
  modelLoaded: string | null;
  error: string | null;
}
