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

export type MotionSourceType =
  | 'browser-gpu'
  | 'actionmesh-v2-cuda'
  | 'google-gnm-gpu'
  | 'google-gnm-cuda'
  | 'preset';

/** Canonical ARKit / OpenXR facial blendshape weights (0..1) */
export type FaceBlendshapes = Record<string, number>;

export interface MotionFrame {
  time: number;
  landmarks: PoseLandmark3D[]; // Normalized 2D/depth screen landmarks (for overlay + global root trajectory)
  worldLandmarks: PoseLandmark3D[]; // Metric 3D world landmarks (meters, hip-centered)
  source: MotionSourceType;
  confidence?: number;
  // Optional native 6-DoF rotations & global root translation from Meta ActionMesh v2 / SMPL-X / GNM CUDA bridge
  jointQuaternions?: Partial<Record<CanonicalBoneId, [number, number, number, number]>>;
  rootPosition?: [number, number, number];
  // Optional 52 ARKit / OpenXR facial blendshapes, confidence & 6-DoF head rotation [pitch, yaw, roll] rad
  faceBlendshapes?: FaceBlendshapes;
  faceConfidence?: number;
  headRotation?: [number, number, number];
}

export interface ActorLimbRatios {
  shoulderWidth: number;
  hipWidth: number;
  upperArm: number;
  forearm: number;
  thigh: number;
  shin: number;
}

export interface ReferenceScreenHip {
  x: number;
  y: number;
  torsoHeight: number;
  aspect?: number;
  floorY?: number;
  actorLimbRatios?: ActorLimbRatios;
}

export interface MotionTake {
  id: string;
  assetId?: string;
  sourceVideoKey?: string; // Shared key linking takes extracted from the same source video for 1-click compare
  name: string;
  duration: number;
  fps: number;
  frames: MotionFrame[];
  source: MotionSourceType;
  engineLabel?: string;
  hasFaceCapture?: boolean;
  createdAt: number;
  videoUrl?: string;
  videoBlob?: Blob;
  // Baseline screen-space calibration & auto-measured actor limb proportions
  referenceScreenHip?: ReferenceScreenHip;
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

export type SolverEngineMode = 'google-gnm' | 'actionmesh-v2-cuda' | 'browser-gpu';

export type ModelQualityTier = 'lite' | 'full' | 'heavy' | 'cuda-full';

export type CompareMode = 'off' | 'side-by-side' | 'ghost';

export interface BoneOffsetConfig {
  pitchDeg: number; // -180 to +180 local X offset
  yawDeg: number; // -180 to +180 local Y offset
  rollDeg: number; // -180 to +180 local Z offset
  gain: number; // 0 to 1.5 motion multiplier (0 = locked/rigid, 1 = 100% capture)
  locked: boolean; // When true, freezes bone at rest pose + manual Euler offset
}

export interface RigStructureOffsets {
  armSpreadDeg: number; // -60 to +60 shoulder/arm outward clearance from torso
  armForwardDeg: number; // -45 to +90 forward arm plane shift in front of chest
  torsoClearanceCm: number; // 0 to 30 automatic chest/torso anti-clipping shield radius (cm)
  legSpreadDeg: number; // -40 to +40 hip/stance width adjustment
  spinePitchDeg: number; // -45 to +45 upright posture / camera tilt lean correction
  floorOffsetCm: number; // -15 to +15 vertical sole contact height fine-tune (cm)
  depthGain: number; // 0 to 1.5 monocular 3D Z depth intensity multiplier
}

export interface StillPoseCalibration {
  capturedAt: number;
  label: string;
  torsoPitchOffset: number; // rad
  torsoRollOffset: number; // rad
  torsoYawOffset: number; // rad
  headPitchOffset: number; // rad
  headYawOffset: number; // rad
  headRollOffset: number; // rad
  floorY?: number;
  torsoHeight?: number;
}

export const DEFAULT_RIG_STRUCTURE: RigStructureOffsets = {
  armSpreadDeg: 0,
  armForwardDeg: 0,
  torsoClearanceCm: 10,
  legSpreadDeg: 0,
  spinePitchDeg: 0,
  floorOffsetCm: 0,
  depthGain: 0.85,
};

export const DEFAULT_BONE_OFFSET: BoneOffsetConfig = {
  pitchDeg: 0,
  yawDeg: 0,
  rollDeg: 0,
  gain: 1.0,
  locked: false,
};

export interface SolverSettings {
  engine: SolverEngineMode;
  modelTier: ModelQualityTier; // Lite -> Full -> Heavy (Browser GPU) -> Local CUDA Full Neural
  cudaEndpoint: string;
  smoothing: number; // 0 to 1 (One-Euro temporal smoothing intensity)
  footLock: boolean;
  rootMotionScale: number; // 0 to 1.5
  armOffsetDeg: number; // -25 to +25 deg shoulder fine-tune
  mirror: boolean;
  restPoseMode: 'auto' | 't-pose' | 'a-pose';
  temporalConsistency: number; // 0 to 1 temporal stability blend
  poleVectorTwist: boolean; // Full 3-axis swing-twist + clavicle + wrist/foot plane solving
  globalRootTracking: boolean; // Fuse screen-space hip travel & apparent scale for walking/crouching/jumping
  backFacingStabilizer: boolean; // Prevent 180-deg front/back flips when standing still with back to camera
  captureFace: boolean; // Capture 52 ARKit/OpenXR facial blendshapes with Google GNM engine
  faceExpressionGain: number; // 0.5 to 1.6 facial expression intensity multiplier
  rigStructure: RigStructureOffsets; // Global body shape, stance & floor clearance offsets
  boneOffsets: Partial<Record<CanonicalBoneId, BoneOffsetConfig>>; // Per-bone local Euler offsets, gain & lock
  stillPoseCalibration: StillPoseCalibration | null; // Captured neutral stance calibration reference
  previewRestPose: boolean; // Hold rig in calibrated rest pose + bone offsets for live sculpting
}

export interface RigDiagnostics {
  facingCorrected180: boolean;
  hipsParentWorldScale: number;
  armatureScaleDetected: boolean;
  bindElbowPlaneDetected: boolean;
  unmappedCoreBones: string[];
  notes: string[];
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
  morphTargetCount: number;
  hasFacialMorphs: boolean;
  diagnostics?: RigDiagnostics;
}

export type CameraPreset = 'front' | 'three-quarter' | 'side' | 'upper-body' | 'face';

export interface BrowserModelRuntimeStatus {
  poseState: 'idle' | 'loading' | 'loaded' | 'error';
  loadedPoseTier: 'lite' | 'full' | 'heavy' | null;
  loadingPoseTier: 'lite' | 'full' | 'heavy' | null;
  delegate: 'GPU' | 'CPU' | null;
  faceState: 'idle' | 'loading' | 'loaded' | 'error';
  statusMessage: string | null;
  error: string | null;
}

export interface CudaServerStatus {
  connected: boolean;
  checking: boolean;
  gpuName: string | null;
  vramGb: number | null;
  modelLoaded: string | null;
  availableEngines?: string[];
  installedModels?: {
    gnmV4: boolean;
    actionMeshV2: boolean;
  };
  diagnostics?: {
    pythonVersion?: string;
    gitAvailable?: boolean;
    hfAuthConfigured?: boolean;
    gnmPkgInstalled?: boolean;
    actionMeshRepoPresent?: boolean;
    actionMeshCudaOps?: boolean;
    gnmReason?: string;
    actionMeshReason?: string;
  };
  error: string | null;
  lastCheckedAt?: number | null;
  latencyMs?: number | null;
}
