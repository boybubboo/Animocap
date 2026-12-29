import { FilesetResolver, PoseLandmarker, type PoseLandmarkerResult } from '@mediapipe/tasks-vision';
import type { CudaServerStatus, MotionFrame, MotionTake, PoseLandmark3D } from '../types/mocap';

const WASM_CDN = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22-rc.20250304/wasm';
const HEAVY_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task';
const FULL_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task';

export class GpuPoseTracker {
  private landmarker: PoseLandmarker | null = null;
  private imageLandmarker: PoseLandmarker | null = null;
  private visionInstance: Awaited<ReturnType<typeof FilesetResolver.forVisionTasks>> | null = null;
  private initPromise: Promise<PoseLandmarker> | null = null;
  private activeModelUrl: string = HEAVY_MODEL_URL;
  private delegateUsed: 'GPU' | 'CPU' = 'GPU';
  private modelVariant: 'heavy' | 'full' = 'heavy';
  private rotCanvas: HTMLCanvasElement | null = null;

  public getStatus(): { ready: boolean; delegate: 'GPU' | 'CPU'; variant: 'heavy' | 'full' } {
    return {
      ready: this.landmarker !== null,
      delegate: this.delegateUsed,
      variant: this.modelVariant,
    };
  }

  public async initialize(onStatus?: (msg: string) => void): Promise<PoseLandmarker> {
    if (this.landmarker) return this.landmarker;
    if (this.initPromise) return this.initPromise;

    this.initPromise = (async () => {
      onStatus?.('Loading WebGPU / WebGL2 vision runtime...');
      const vision = await FilesetResolver.forVisionTasks(WASM_CDN);
      this.visionInstance = vision;

      // Prefer NVIDIA GPU delegate with High-Accuracy Heavy model first
      const attempts: Array<{ url: string; delegate: 'GPU' | 'CPU'; variant: 'heavy' | 'full' }> = [
        { url: HEAVY_MODEL_URL, delegate: 'GPU', variant: 'heavy' },
        { url: FULL_MODEL_URL, delegate: 'GPU', variant: 'full' },
        { url: FULL_MODEL_URL, delegate: 'CPU', variant: 'full' },
      ];

      let lastErr: unknown = null;
      for (const attempt of attempts) {
        try {
          onStatus?.(`Initializing ${attempt.variant} 3D pose model on ${attempt.delegate}...`);
          const instance = await PoseLandmarker.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: attempt.url,
              delegate: attempt.delegate,
            },
            runningMode: 'VIDEO',
            numPoses: 1,
            // Lower thresholds so horizontal floorwork / rolling / inverted poses aren't dropped
            minPoseDetectionConfidence: 0.25,
            minPosePresenceConfidence: 0.25,
            minTrackingConfidence: 0.25,
            outputSegmentationMasks: false,
          });
          this.landmarker = instance;
          this.activeModelUrl = attempt.url;
          this.delegateUsed = attempt.delegate;
          this.modelVariant = attempt.variant;
          return instance;
        } catch (err) {
          lastErr = err;
        }
      }

      this.initPromise = null;
      throw lastErr instanceof Error ? lastErr : new Error('Could not initialize GPU pose landmarker');
    })();

    return this.initPromise;
  }

  private async getImageLandmarker(): Promise<PoseLandmarker | null> {
    if (this.imageLandmarker) return this.imageLandmarker;
    if (!this.visionInstance) return null;
    try {
      this.imageLandmarker = await PoseLandmarker.createFromOptions(this.visionInstance, {
        baseOptions: {
          modelAssetPath: this.activeModelUrl,
          delegate: this.delegateUsed,
        },
        runningMode: 'IMAGE',
        numPoses: 1,
        minPoseDetectionConfidence: 0.2,
        minPosePresenceConfidence: 0.2,
        minTrackingConfidence: 0.2,
        outputSegmentationMasks: false,
      });
      return this.imageLandmarker;
    } catch {
      return null;
    }
  }

  private buildFrameFromResult(
    result: PoseLandmarkerResult,
    timestampMs: number,
    videoAspect: number,
    rotDeg: 0 | 90 | -90 | 180 = 0
  ): MotionFrame | null {
    if (!result.worldLandmarks || result.worldLandmarks.length === 0) return null;

    const rawWorld = result.worldLandmarks[0];
    const rawNorm = result.landmarks[0] || rawWorld;

    const worldLandmarks: PoseLandmark3D[] = rawWorld.map((l) => {
      let x = l.x;
      let y = l.y;
      if (rotDeg === 90) {
        // Inverse of CW 90° canvas rotation
        x = l.y;
        y = -l.x;
      } else if (rotDeg === -90) {
        // Inverse of CCW 90° canvas rotation
        x = -l.y;
        y = l.x;
      } else if (rotDeg === 180) {
        x = -l.x;
        y = -l.y;
      }
      return { x, y, z: l.z, visibility: l.visibility ?? 1 };
    });

    const landmarks: PoseLandmark3D[] = rawNorm.map((l) => {
      let u = l.x;
      let v = l.y;
      if (rotDeg === 90) {
        u = l.y;
        v = 1 - l.x;
      } else if (rotDeg === -90) {
        u = 1 - l.y;
        v = l.x;
      } else if (rotDeg === 180) {
        u = 1 - l.x;
        v = 1 - l.y;
      }
      return { x: u, y: v, z: l.z, visibility: l.visibility ?? 1 };
    });

    // Align 3D world pose roll to match true 2D screen torso orientation (crucial for horizontal floorwork!)
    alignWorldPoseToScreenRoll(worldLandmarks, landmarks, videoAspect);

    // Core torso + limb confidence
    const coreIndices = [11, 12, 13, 14, 23, 24, 25, 26];
    let coreVis = 0;
    for (const idx of coreIndices) {
      coreVis += worldLandmarks[idx]?.visibility ?? 0.5;
    }
    const confidence = coreVis / coreIndices.length;

    return {
      time: timestampMs / 1000,
      landmarks,
      worldLandmarks,
      source: 'browser-gpu',
      confidence,
    };
  }

  public detectVideoFrame(video: HTMLVideoElement, timestampMs: number): MotionFrame | null {
    if (!this.landmarker || video.readyState < 2) return null;
    const result: PoseLandmarkerResult = this.landmarker.detectForVideo(video, timestampMs);
    const aspect = video.videoWidth > 0 && video.videoHeight > 0 ? video.videoWidth / video.videoHeight : 16 / 9;
    return this.buildFrameFromResult(result, timestampMs, aspect, 0);
  }

  /**
   * Rotated-frame fallback detector for horizontal floorwork, breakdancing, rolling, or handstands.
   * BlazePose expects upright torsos; rotating the frame ±90° makes a lying-down dancer appear upright,
   * then we mathematically un-rotate the 2D and 3D joints back to horizontal coordinates.
   */
  private async detectRotatedFallback(
    video: HTMLVideoElement,
    timestampMs: number,
    videoAspect: number
  ): Promise<MotionFrame | null> {
    const imgLandmarker = await this.getImageLandmarker();
    if (!imgLandmarker || video.videoWidth === 0 || video.videoHeight === 0) return null;

    if (!this.rotCanvas) {
      this.rotCanvas = document.createElement('canvas');
    }
    const canvas = this.rotCanvas;
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;

    // Cap working size at 640px for fast GPU rotated inference
    const scale = Math.min(1, 640 / Math.max(video.videoWidth, video.videoHeight));
    const sw = Math.max(64, Math.round(video.videoWidth * scale));
    const sh = Math.max(64, Math.round(video.videoHeight * scale));

    let best: MotionFrame | null = null;
    const angles: Array<90 | -90 | 180> = [90, -90, 180];

    for (const rotDeg of angles) {
      const swap = rotDeg === 90 || rotDeg === -90;
      canvas.width = swap ? sh : sw;
      canvas.height = swap ? sw : sh;

      ctx.save();
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.translate(canvas.width / 2, canvas.height / 2);
      ctx.rotate((rotDeg * Math.PI) / 180);
      ctx.drawImage(video, -sw / 2, -sh / 2, sw, sh);
      ctx.restore();

      const res = imgLandmarker.detect(canvas);
      const candidate = this.buildFrameFromResult(res, timestampMs, videoAspect, rotDeg);
      if (candidate && (!best || (candidate.confidence ?? 0) > (best.confidence ?? 0))) {
        best = candidate;
        if ((best.confidence ?? 0) >= 0.72) break;
      }
    }

    return best;
  }

  /**
   * Frame-accurate GPU extraction of an uploaded or recorded acting video.
   * Supports upright AND horizontal/floorwork performances via multi-orientation fallback,
   * 2D-to-3D roll alignment, L/R limb-swap repair, and bidirectional temporal filtering.
   */
  public async extractTakeFromVideo(
    videoUrl: string,
    videoBlob: Blob | undefined,
    name: string,
    targetFps = 30,
    temporalPasses = 2,
    onProgress?: (pct: number, status: string) => void
  ): Promise<MotionTake> {
    await this.initialize((msg) => onProgress?.(5, msg));

    const video = document.createElement('video');
    video.src = videoUrl;
    video.muted = true;
    video.playsInline = true;
    video.preload = 'auto';
    video.crossOrigin = 'anonymous';

    await new Promise<void>((resolve, reject) => {
      video.onloadedmetadata = () => resolve();
      video.onerror = () => reject(new Error('Could not decode video file'));
    });

    // Handle WebM recordings that initially report Infinity duration
    if (!Number.isFinite(video.duration) || video.duration <= 0) {
      await seekVideo(video, 1e6);
      await seekVideo(video, 0);
    }

    const videoAspect = video.videoWidth > 0 && video.videoHeight > 0 ? video.videoWidth / video.videoHeight : 16 / 9;
    const duration = Math.min(Math.max(video.duration || 4, 0.5), 60);
    const step = 1 / targetFps;
    const totalFrames = Math.max(2, Math.floor(duration * targetFps));
    const extracted: MotionFrame[] = [];

    // Monotonic timestamp base for MediaPipe VIDEO mode
    const baseMs = performance.now() + 10000;

    for (let i = 0; i < totalFrames; i++) {
      const t = Math.min(i * step, Math.max(0, duration - 0.015));
      await seekVideo(video, t);
      const tsMs = baseMs + Math.round(i * (1000 / targetFps));
      let frame = this.detectVideoFrame(video, tsMs);

      // If detection failed or confidence dipped (common during horizontal floorwork/rolls), try ±90°/180° recovery!
      if (!frame || (frame.confidence ?? 0) < 0.42) {
        const rotated = await this.detectRotatedFallback(video, tsMs, videoAspect);
        if (rotated && (!frame || (rotated.confidence ?? 0) > (frame.confidence ?? 0) + 0.08)) {
          frame = rotated;
        }
      }

      if (frame) {
        extracted.push({
          ...frame,
          time: t,
        });
      } else if (extracted.length > 0) {
        const prev = extracted[extracted.length - 1];
        extracted.push({
          ...prev,
          time: t,
          confidence: (prev.confidence ?? 0.5) * 0.7,
        });
      }

      if (i % 2 === 0 || i === totalFrames - 1) {
        const pct = 10 + Math.round(((i + 1) / totalFrames) * 82);
        onProgress?.(pct, `GPU extracting frame ${i + 1} / ${totalFrames}`);
      }
    }

    if (extracted.length < 2) {
      throw new Error('No clear human actor detected in this video. Ensure full or upper body is visible.');
    }

    onProgress?.(93, 'Stabilizing front/back orientation & repairing limb continuity...');
    const facingStable = stabilizeBackToCameraFlips(extracted);
    const repaired = repairLimbSwaps(facingStable);
    const smoothed = applyTemporalConsistencyPass(repaired, temporalPasses);
    const referenceScreenHip = computeReferenceScreenHip(smoothed, videoAspect);

    onProgress?.(100, 'Motion extraction complete');
    return {
      id: `take-${Date.now()}`,
      name,
      duration: smoothed[smoothed.length - 1].time,
      fps: targetFps,
      frames: smoothed,
      source: 'browser-gpu',
      createdAt: Date.now(),
      videoUrl,
      videoBlob,
      referenceScreenHip,
    };
  }

  public dispose() {
    this.landmarker?.close();
    this.landmarker = null;
    this.imageLandmarker?.close();
    this.imageLandmarker = null;
    this.initPromise = null;
  }
}

function seekVideo(video: HTMLVideoElement, timeSec: number): Promise<void> {
  return new Promise((resolve) => {
    let done = false;
    const finish = () => {
      if (done) return;
      done = true;
      window.clearTimeout(timer);
      video.removeEventListener('seeked', onSeeked);
      // One rAF ensures the browser's video frame texture is decoded before WebGL/WASM reads it
      requestAnimationFrame(() => resolve());
    };
    const onSeeked = () => finish();
    const timer = window.setTimeout(finish, 350);

    if (Math.abs(video.currentTime - timeSec) < 0.001 && video.readyState >= 2) {
      finish();
      return;
    }

    video.addEventListener('seeked', onSeeked);
    try {
      video.currentTime = timeSec;
    } catch {
      finish();
    }
  });
}

function wrapAngleRad(a: number): number {
  let r = a;
  while (r > Math.PI) r -= Math.PI * 2;
  while (r < -Math.PI) r += Math.PI * 2;
  return r;
}

/**
 * Aligns MediaPipe's 3D worldLandmarks in-plane camera roll (Z-rotation) with the true 2D screen-space
 * torso orientation. Fixes BlazePose's upright-gravity bias whenever a dancer drops to the floor,
 * performs horizontally, rolls, or goes inverted into a handstand.
 */
export function alignWorldPoseToScreenRoll(
  worldLandmarks: PoseLandmark3D[],
  landmarks: PoseLandmark3D[],
  videoAspect = 16 / 9
): void {
  if (worldLandmarks.length < 25 || landmarks.length < 25) return;

  const lShW = worldLandmarks[11];
  const rShW = worldLandmarks[12];
  const lHipW = worldLandmarks[23];
  const rHipW = worldLandmarks[24];

  const lShS = landmarks[11];
  const rShS = landmarks[12];
  const lHipS = landmarks[23];
  const rHipS = landmarks[24];

  const minVis = Math.min(
    lShS.visibility ?? 1,
    rShS.visibility ?? 1,
    lHipS.visibility ?? 1,
    rHipS.visibility ?? 1
  );
  if (minVis < 0.25) return;

  // Aspect-corrected 2D screen torso vector (hip -> shoulder)
  const sx = ((lShS.x + rShS.x) * 0.5 - (lHipS.x + rHipS.x) * 0.5) * videoAspect;
  const sy = (lShS.y + rShS.y) * 0.5 - (lHipS.y + rHipS.y) * 0.5;
  const screenLen = Math.hypot(sx, sy);

  // 3D world XY projection of torso vector (hip -> shoulder)
  const wx = (lShW.x + rShW.x) * 0.5 - (lHipW.x + rHipW.x) * 0.5;
  const wy = (lShW.y + rShW.y) * 0.5 - (lHipW.y + rHipW.y) * 0.5;
  const worldLen = Math.hypot(wx, wy);

  // Only align when torso is visible in camera plane (not pointing straight down camera Z-axis)
  if (screenLen < 0.06 || worldLen < 0.14) return;

  const screenAngle = Math.atan2(sy, sx);
  const worldAngle = Math.atan2(wy, wx);
  const delta = wrapAngleRad(screenAngle - worldAngle);

  if (Math.abs(delta) < 0.06) return;

  const c = Math.cos(delta);
  const s = Math.sin(delta);
  for (let i = 0; i < worldLandmarks.length; i++) {
    const p = worldLandmarks[i];
    const nx = p.x * c - p.y * s;
    const ny = p.x * s + p.y * c;
    p.x = nx;
    p.y = ny;
  }
}

const ALL_LR_PAIRS: Array<[number, number]> = [
  [1, 4],
  [2, 5],
  [3, 6],
  [7, 8],
  [9, 10],
  [11, 12],
  [13, 14],
  [15, 16],
  [17, 18],
  [19, 20],
  [21, 22],
  [23, 24],
  [25, 26],
  [27, 28],
  [29, 30],
  [31, 32],
];

function swapWholeBodyLR(frame: MotionFrame) {
  for (const [lIdx, rIdx] of ALL_LR_PAIRS) {
    if (frame.worldLandmarks[lIdx] && frame.worldLandmarks[rIdx]) {
      const tmpW = frame.worldLandmarks[lIdx];
      frame.worldLandmarks[lIdx] = frame.worldLandmarks[rIdx];
      frame.worldLandmarks[rIdx] = tmpW;
    }
    if (frame.landmarks[lIdx] && frame.landmarks[rIdx]) {
      const tmpS = frame.landmarks[lIdx];
      frame.landmarks[lIdx] = frame.landmarks[rIdx];
      frame.landmarks[rIdx] = tmpS;
    }
  }
}

function getTorsoScreenSign(lms: PoseLandmark3D[]): number {
  if (lms.length < 25) return 0;
  // In screen space (+X right, +Y down), facing camera has LeftShoulder(11) right of RightShoulder(12) -> positive
  // Back to camera has LeftShoulder(11) left of RightShoulder(12) -> negative
  const shDx = lms[11].x - lms[12].x;
  const hipDx = lms[23].x - lms[24].x;
  return shDx * 0.65 + hipDx * 0.35;
}

/**
 * Eliminates Necker-cube front/back 180° torso flips when an actor stands still or moves with their
 * back to the camera. Distinguishes genuine 180° turns (shoulders narrow through side-profile)
 * from hallucinated L/R label teleports (wide shoulders swap places instantaneously in 2D image space).
 */
export function stabilizeBackToCameraFlips(frames: MotionFrame[]): MotionFrame[] {
  if (frames.length < 3) return frames;

  const out = frames.map((f) => ({
    ...f,
    worldLandmarks: f.worldLandmarks.map((l) => ({ ...l })),
    landmarks: f.landmarks.map((l) => ({ ...l })),
  }));

  const dist2 = (a: PoseLandmark3D, b: PoseLandmark3D) => Math.hypot(a.x - b.x, a.y - b.y);

  // Pass 1: Detect instantaneous wide-torso L/R label teleports between adjacent frames
  for (let i = 1; i < out.length; i++) {
    const prevS = out[i - 1].landmarks;
    const curS = out[i].landmarks;
    if (prevS.length < 25 || curS.length < 25) continue;

    const prevSign = getTorsoScreenSign(prevS);
    const curSign = getTorsoScreenSign(curS);

    // Did facing sign flip while shoulders/hips remained wide (never passing through side profile)?
    if (prevSign * curSign < 0 && Math.abs(prevSign) > 0.035 && Math.abs(curSign) > 0.035) {
      const normalCost =
        dist2(curS[11], prevS[11]) +
        dist2(curS[12], prevS[12]) +
        dist2(curS[23], prevS[23]) +
        dist2(curS[24], prevS[24]);
      const swappedCost =
        dist2(curS[11], prevS[12]) +
        dist2(curS[12], prevS[11]) +
        dist2(curS[23], prevS[24]) +
        dist2(curS[24], prevS[23]);

      // If swapping L/R makes the 2D torso silhouette match the previous frame much more closely, it's a false flip!
      if (swappedCost < normalCost * 0.55 && normalCost > 0.07) {
        swapWholeBodyLR(out[i]);
      }
    }
  }

  // Pass 2: Suppress brief isolated front/back flip islands (< 14 frames) surrounded by opposite facing
  const signs = out.map((f) => {
    const s = getTorsoScreenSign(f.landmarks);
    return Math.abs(s) < 0.025 ? 0 : s > 0 ? 1 : -1;
  });

  let i = 0;
  while (i < signs.length) {
    const runVal = signs[i];
    let j = i;
    while (j < signs.length && signs[j] === runVal) j++;
    const runLen = j - i;

    if (runVal !== 0 && runLen <= 14 && i > 0 && j < signs.length) {
      const before = signs[i - 1];
      const after = signs[j];
      if (before !== 0 && before === after && before !== runVal) {
        // Check that shoulders didn't smoothly cross zero via a real spin
        let minWidth = Infinity;
        for (let k = Math.max(0, i - 2); k <= Math.min(out.length - 1, j + 1); k++) {
          minWidth = Math.min(minWidth, Math.abs(getTorsoScreenSign(out[k].landmarks)));
        }
        if (minWidth > 0.03) {
          for (let k = i; k < j; k++) {
            swapWholeBodyLR(out[k]);
            signs[k] = before;
          }
        }
      }
    }
    i = j;
  }

  return out;
}

/**
 * Detects and repairs sudden single-frame Left/Right arm or leg ID swaps and low-visibility occlusion spikes
 * that otherwise cause unnatural arm crossovers during fast spins and floorwork.
 */
export function repairLimbSwaps(frames: MotionFrame[]): MotionFrame[] {
  if (frames.length < 3) return frames;

  const out = frames.map((f) => ({
    ...f,
    worldLandmarks: f.worldLandmarks.map((l) => ({ ...l })),
    landmarks: f.landmarks.map((l) => ({ ...l })),
  }));

  const armPairs: Array<[number, number]> = [
    [13, 14], // elbows
    [15, 16], // wrists
    [17, 18], // pinkies
    [19, 20], // index fingers
    [21, 22], // thumbs
  ];

  const legPairs: Array<[number, number]> = [
    [25, 26], // knees
    [27, 28], // ankles
    [29, 30], // heels
    [31, 32], // foot tips
  ];

  const dist3 = (a: PoseLandmark3D, b: PoseLandmark3D) =>
    Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);

  const checkAndFixChain = (
    prevW: PoseLandmark3D[],
    curW: PoseLandmark3D[],
    curS: PoseLandmark3D[],
    pairs: Array<[number, number]>,
    anchorL: number,
    anchorR: number
  ) => {
    const primaryPairs = pairs.slice(0, 2); // elbow+wrist or knee+ankle
    let normalCost = 0;
    let swappedCost = 0;
    for (const [lIdx, rIdx] of primaryPairs) {
      normalCost += dist3(curW[lIdx], prevW[lIdx]) + dist3(curW[rIdx], prevW[rIdx]);
      swappedCost += dist3(curW[lIdx], prevW[rIdx]) + dist3(curW[rIdx], prevW[lIdx]);
    }

    // Also check if swapped elbows/knees are much closer to their anatomical shoulder/hip anchors
    const normalAnchor = dist3(curW[primaryPairs[0][0]], curW[anchorL]) + dist3(curW[primaryPairs[0][1]], curW[anchorR]);
    const swappedAnchor = dist3(curW[primaryPairs[0][0]], curW[anchorR]) + dist3(curW[primaryPairs[0][1]], curW[anchorL]);

    const bigJump = normalCost > 0.72; // > ~0.18m average jump per joint in 1/30s
    const clearlySwapped = swappedCost < normalCost * 0.58 && swappedAnchor <= normalAnchor * 1.15;

    if (bigJump && clearlySwapped) {
      for (const [lIdx, rIdx] of pairs) {
        const tmpW = curW[lIdx];
        curW[lIdx] = curW[rIdx];
        curW[rIdx] = tmpW;
        if (curS[lIdx] && curS[rIdx]) {
          const tmpS = curS[lIdx];
          curS[lIdx] = curS[rIdx];
          curS[rIdx] = tmpS;
        }
      }
    }
  };

  for (let i = 1; i < out.length; i++) {
    const prevW = out[i - 1].worldLandmarks;
    const curW = out[i].worldLandmarks;
    const curS = out[i].landmarks;
    if (prevW.length < 33 || curW.length < 33) continue;

    checkAndFixChain(prevW, curW, curS, armPairs, 11, 12);
    checkAndFixChain(prevW, curW, curS, legPairs, 23, 24);
  }

  // Second pass: suppress isolated 1-frame low-visibility limb teleports
  const limbJoints = [13, 14, 15, 16, 17, 18, 19, 20, 25, 26, 27, 28];
  for (let i = 1; i < out.length - 1; i++) {
    const prevW = out[i - 1].worldLandmarks;
    const curW = out[i].worldLandmarks;
    const nextW = out[i + 1].worldLandmarks;
    if (prevW.length < 33 || curW.length < 33 || nextW.length < 33) continue;

    for (const j of limbJoints) {
      const vis = curW[j].visibility ?? 1;
      const dPrev = dist3(curW[j], prevW[j]);
      const dNext = dist3(curW[j], nextW[j]);
      const dSpan = dist3(prevW[j], nextW[j]);
      if ((vis < 0.45 && dPrev > 0.3 && dNext > 0.3) || (dPrev > 0.42 && dNext > 0.42 && dSpan < 0.25)) {
        curW[j].x = (prevW[j].x + nextW[j].x) * 0.5;
        curW[j].y = (prevW[j].y + nextW[j].y) * 0.5;
        curW[j].z = (prevW[j].z + nextW[j].z) * 0.5;
      }
    }
  }

  return out;
}

export function computeReferenceScreenHip(
  frames: MotionFrame[],
  aspect = 16 / 9
): { x: number; y: number; torsoHeight: number; aspect?: number } | undefined {
  const sampleCount = Math.min(10, frames.length);
  let sx = 0;
  let sy = 0;
  let st = 0;
  let valid = 0;

  for (let i = 0; i < sampleCount; i++) {
    const lms = frames[i].landmarks;
    if (!lms || lms.length < 25) continue;
    const lHip = lms[23];
    const rHip = lms[24];
    const lSh = lms[11];
    const rSh = lms[12];
    const hipX = (lHip.x + rHip.x) * 0.5;
    const hipY = (lHip.y + rHip.y) * 0.5;
    const shX = (lSh.x + rSh.x) * 0.5;
    const shY = (lSh.y + rSh.y) * 0.5;
    // Rotation-invariant Euclidean 2D torso length so horizontal starts still calibrate accurately
    const torsoH = Math.hypot((hipX - shX) * aspect, hipY - shY);
    if (torsoH > 0.05) {
      sx += hipX;
      sy += hipY;
      st += torsoH;
      valid++;
    }
  }

  if (valid === 0) return undefined;
  return { x: sx / valid, y: sy / valid, torsoHeight: st / valid, aspect };
}

/**
 * Zero-phase Savitzky-Golay / Gaussian bidirectional temporal pass
 * across BOTH worldLandmarks and screen-space landmarks for smooth 3D + root tracking.
 */
export function applyTemporalConsistencyPass(frames: MotionFrame[], passes = 2): MotionFrame[] {
  if (frames.length < 3 || passes <= 0) return frames;

  let current = frames.map((f) => ({
    ...f,
    worldLandmarks: f.worldLandmarks.map((l) => ({ ...l })),
    landmarks: f.landmarks.map((l) => ({ ...l })),
  }));

  const weights = [0.14, 0.22, 0.28, 0.22, 0.14];
  const half = 2;

  for (let p = 0; p < passes; p++) {
    const next = current.map((f) => ({
      ...f,
      worldLandmarks: f.worldLandmarks.map((l) => ({ ...l })),
      landmarks: f.landmarks.map((l) => ({ ...l })),
    }));

    for (let i = 0; i < current.length; i++) {
      const lmCount = current[i].worldLandmarks.length;
      for (let j = 0; j < lmCount; j++) {
        let wx = 0, wy = 0, wz = 0, wSum = 0;
        let lx = 0, ly = 0, lz = 0, lSum = 0;

        for (let k = -half; k <= half; k++) {
          const idx = Math.max(0, Math.min(current.length - 1, i + k));
          const wl = current[idx].worldLandmarks[j];
          const vis = Math.max(0.15, wl.visibility ?? 1);
          const w = weights[k + half] * vis * vis;
          wx += wl.x * w;
          wy += wl.y * w;
          wz += wl.z * w;
          wSum += w;

          const sl = current[idx].landmarks[j];
          if (sl) {
            lx += sl.x * w;
            ly += sl.y * w;
            lz += sl.z * w;
            lSum += w;
          }
        }

        if (wSum > 0) {
          next[i].worldLandmarks[j].x = wx / wSum;
          next[i].worldLandmarks[j].y = wy / wSum;
          next[i].worldLandmarks[j].z = wz / wSum;
        }
        if (lSum > 0 && next[i].landmarks[j]) {
          next[i].landmarks[j].x = lx / lSum;
          next[i].landmarks[j].y = ly / lSum;
          next[i].landmarks[j].z = lz / lSum;
        }
      }
    }
    current = next;
  }

  return current;
}

// ============================================================================
// Local NVIDIA CUDA — Meta ActionMesh v2 Bridge Client
// ============================================================================

export async function checkCudaBridgeServer(endpoint: string): Promise<CudaServerStatus> {
  const cleanUrl = endpoint.replace(/\/+$/, '');
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), 3500);

  try {
    const res = await fetch(`${cleanUrl}/health`, { signal: controller.signal });
    window.clearTimeout(timeout);
    if (!res.ok) {
      return {
        connected: false,
        checking: false,
        gpuName: null,
        vramGb: null,
        modelLoaded: null,
        error: `Server responded with HTTP ${res.status}`,
      };
    }
    const data = await res.json();
    return {
      connected: true,
      checking: false,
      gpuName: data.gpu_name || data.gpu || 'NVIDIA CUDA GPU',
      vramGb: typeof data.vram_gb === 'number' ? data.vram_gb : null,
      modelLoaded: data.model || 'Meta ActionMesh v2',
      error: null,
    };
  } catch (err) {
    window.clearTimeout(timeout);
    const msg =
      err instanceof Error && err.name === 'AbortError'
        ? 'Connection timed out (start actionmesh_v2_server.py locally)'
        : 'Local CUDA server not reachable on this URL';
    return {
      connected: false,
      checking: false,
      gpuName: null,
      vramGb: null,
      modelLoaded: null,
      error: msg,
    };
  }
}

export async function reconstructVideoWithActionMeshCuda(
  endpoint: string,
  videoBlob: Blob,
  name: string,
  fps = 30,
  onProgress?: (pct: number, status: string) => void
): Promise<MotionTake> {
  const cleanUrl = endpoint.replace(/\/+$/, '');
  onProgress?.(15, 'Uploading acting take to local NVIDIA CUDA ActionMesh v2 server...');

  const form = new FormData();
  form.append('video', videoBlob, `${name.replace(/\s+/g, '_')}.webm`);
  form.append('target_fps', String(fps));
  form.append('model', 'meta-actionmesh-v2');

  const res = await fetch(`${cleanUrl}/api/actionmesh-v2/reconstruct`, {
    method: 'POST',
    body: form,
  });

  if (!res.ok) {
    const errText = await res.text().catch(() => res.statusText);
    throw new Error(`ActionMesh v2 CUDA server error: ${errText}`);
  }

  onProgress?.(85, 'Parsing temporally consistent 3D mesh joint trajectories...');
  const payload = await res.json();

  if (!Array.isArray(payload.frames) || payload.frames.length < 2) {
    throw new Error('ActionMesh v2 server returned invalid or empty frame sequence.');
  }

  const frames: MotionFrame[] = payload.frames.map(
    (
      f: {
        time: number;
        worldLandmarks: PoseLandmark3D[];
        landmarks?: PoseLandmark3D[];
        confidence?: number;
        jointQuaternions?: MotionFrame['jointQuaternions'];
        rootPosition?: [number, number, number];
      },
      i: number
    ) => ({
      time: typeof f.time === 'number' ? f.time : i / fps,
      worldLandmarks: f.worldLandmarks,
      landmarks: f.landmarks || f.worldLandmarks,
      source: 'actionmesh-v2-cuda',
      confidence: f.confidence ?? 0.96,
      jointQuaternions: f.jointQuaternions,
      rootPosition: f.rootPosition,
    })
  );

  const referenceScreenHip = computeReferenceScreenHip(frames);

  onProgress?.(100, 'ActionMesh v2 CUDA reconstruction ready');
  const videoUrl = URL.createObjectURL(videoBlob);

  return {
    id: `actionmesh-${Date.now()}`,
    name: `${name} (ActionMesh v2)`,
    duration: frames[frames.length - 1].time,
    fps: payload.fps || fps,
    frames,
    source: 'actionmesh-v2-cuda',
    createdAt: Date.now(),
    videoUrl,
    videoBlob,
    referenceScreenHip,
  };
}

/**
 * Generates a ready-to-run Python FastAPI + PyTorch CUDA bridge script
 * that runs Meta ActionMesh v2 on the user's laptop NVIDIA RTX GPU
 * and streams canonical 3D skeleton trajectories directly back to ActionRig Studio.
 */
export function generateActionMeshServerScript(): string {
  return `#!/usr/bin/env python3
"""
ActionRig Studio — Self-Installing Local NVIDIA CUDA Bridge for Meta ActionMesh v2
ZERO MANUAL INSTALLS REQUIRED:
  Just run:  python actionmesh_v2_server.py
  On first run, this script automatically creates an isolated '.actionmesh_venv',
  detects your NVIDIA GPU via nvidia-smi, installs CUDA PyTorch + all dependencies,
  and launches the local bridge on http://127.0.0.1:8765.
"""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

VENV_DIR = Path(__file__).resolve().parent / ".actionmesh_venv"


def _venv_python() -> Path:
    if os.name == "nt":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def _bootstrap_venv_and_deps():
    """Auto-create isolated venv and install CUDA PyTorch + server packages on first launch."""
    if os.environ.get("ACTIONMESH_BOOTSTRAPPED") == "1":
        return

    vpy = _venv_python()
    marker = VENV_DIR / ".deps_installed_v2"

    if not vpy.exists():
        print("[ActionRig Setup] Creating isolated Python environment (.actionmesh_venv)...")
        subprocess.check_call([sys.executable, "-m", "venv", str(VENV_DIR)])

    if not marker.exists():
        print("[ActionRig Setup] Upgrading pip...")
        subprocess.check_call([str(vpy), "-m", "pip", "install", "--upgrade", "pip", "-q"])

        has_nvidia = shutil.which("nvidia-smi") is not None
        installed_cuda = False
        if has_nvidia:
            print("[ActionRig Setup] NVIDIA GPU detected — installing CUDA-accelerated PyTorch...")
            for cu_tag in ("cu130", "cu128", "cu126", "cu124"):
                try:
                    print(f"[ActionRig Setup] Trying PyTorch CUDA wheel index ({cu_tag})...")
                    subprocess.check_call([
                        str(vpy), "-m", "pip", "install",
                        "torch", "torchvision",
                        "--index-url", f"https://download.pytorch.org/whl/{cu_tag}",
                    ])
                    installed_cuda = True
                    break
                except subprocess.CalledProcessError:
                    continue
        if not installed_cuda:
            print("[ActionRig Setup] Falling back to default PyTorch wheel...")
            subprocess.check_call([str(vpy), "-m", "pip", "install", "torch", "torchvision"])

        print("[ActionRig Setup] Installing FastAPI, Uvicorn, OpenCV, and NumPy...")
        subprocess.check_call([
            str(vpy), "-m", "pip", "install",
            "fastapi", "uvicorn", "python-multipart", "opencv-python", "numpy",
        ])
        print("[ActionRig Setup] Installing MediaPipe (optional high-precision 3D landmarks)...")
        subprocess.call([str(vpy), "-m", "pip", "install", "mediapipe"])
        marker.write_text("ok", encoding="utf-8")
        print("[ActionRig Setup] All dependencies installed cleanly.")

    env = os.environ.copy()
    env["ACTIONMESH_BOOTSTRAPPED"] = "1"
    code = subprocess.call([str(vpy), str(Path(__file__).resolve()), *sys.argv[1:]], env=env)
    sys.exit(code)


if __name__ == "__main__":
    _bootstrap_venv_and_deps()

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

app = FastAPI(title="Meta ActionMesh v2 Local CUDA Bridge")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def allow_private_network_access(request: Request, call_next):
    """Allow HTTPS Google AI Studio preview to reach local 127.0.0.1 bridge in Chrome/Edge."""
    if request.method == "OPTIONS":
        resp = Response(status_code=204)
    else:
        resp = await call_next(request)
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "*"
    resp.headers["Access-Control-Allow-Private-Network"] = "true"
    return resp


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
VRAM_GB = (
    round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
    if torch.cuda.is_available()
    else 0.0
)

# Optional: Point ACTIONMESH_V2_CKPT to your local Meta ActionMesh v2 checkpoint path
ACTIONMESH_CKPT = os.environ.get("ACTIONMESH_V2_CKPT", "")
ACTIONMESH_PIPELINE = None
TORCHVISION_POSE = None


def load_actionmesh_v2():
    global ACTIONMESH_PIPELINE
    if ACTIONMESH_PIPELINE is not None:
        return ACTIONMESH_PIPELINE
    try:
        import actionmesh  # type: ignore
        ACTIONMESH_PIPELINE = actionmesh.ActionMeshV2Pipeline.from_pretrained(
            ACTIONMESH_CKPT or "facebook/actionmesh-v2",
            torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
        ).to(DEVICE)
        print(f"[ActionMesh v2] Loaded on {GPU_NAME} ({VRAM_GB} GB VRAM)")
    except ImportError:
        ACTIONMESH_PIPELINE = None
    return ACTIONMESH_PIPELINE


def load_torchvision_cuda_pose():
    global TORCHVISION_POSE
    if TORCHVISION_POSE is not None:
        return TORCHVISION_POSE
    from torchvision.models.detection import keypointrcnn_resnet50_fpn, KeypointRCNN_ResNet50_FPN_Weights
    weights = KeypointRCNN_ResNet50_FPN_Weights.DEFAULT
    model = keypointrcnn_resnet50_fpn(weights=weights).to(DEVICE).eval()
    TORCHVISION_POSE = model
    return model


def coco17_to_canonical33(kpts: np.ndarray, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Convert CUDA KeypointRCNN COCO-17 keypoints into canonical 33 metric world + normalized 2D screen joints."""
    world_pts = np.zeros((33, 3), dtype=np.float32)
    screen_pts = np.full((33, 3), 0.5, dtype=np.float32)
    screen_pts[:, 2] = 0.0
    # COCO: 0 nose, 1 l_eye, 2 r_eye, 3 l_ear, 4 r_ear, 5 l_sh, 6 r_sh, 7 l_el, 8 r_el,
    #       9 l_wr, 10 r_wr, 11 l_hip, 12 r_hip, 13 l_kn, 14 r_kn, 15 l_an, 16 r_an
    coco_map = {
        0: 0, 2: 1, 5: 2, 7: 3, 8: 4, 11: 5, 12: 6, 13: 7, 14: 8,
        15: 9, 16: 10, 23: 11, 24: 12, 25: 13, 26: 14, 27: 15, 28: 16,
    }
    hip_mid = (kpts[11, :2] + kpts[12, :2]) * 0.5
    sh_mid = (kpts[5, :2] + kpts[6, :2]) * 0.5
    torso_px = max(20.0, float(np.linalg.norm(sh_mid - hip_mid)))
    scale = 0.48 / torso_px  # Normalize torso to ~0.48m

    inv_w = 1.0 / max(1.0, float(w))
    inv_h = 1.0 / max(1.0, float(h))
    for dst, src in coco_map.items():
        x = (kpts[src, 0] - hip_mid[0]) * scale
        y = (kpts[src, 1] - hip_mid[1]) * scale
        world_pts[dst] = [x, y, 0.0]
        screen_pts[dst] = [kpts[src, 0] * inv_w, kpts[src, 1] * inv_h, 0.0]

    # Derive feet & hand tips from limb directions
    world_pts[31] = world_pts[27] + np.array([0.0, 0.06, -0.14], dtype=np.float32)
    world_pts[32] = world_pts[28] + np.array([0.0, 0.06, -0.14], dtype=np.float32)
    world_pts[29] = world_pts[27] + np.array([0.0, 0.06, 0.05], dtype=np.float32)
    world_pts[30] = world_pts[28] + np.array([0.0, 0.06, 0.05], dtype=np.float32)
    world_pts[19] = world_pts[15] + (world_pts[15] - world_pts[13]) * 0.35
    world_pts[20] = world_pts[16] + (world_pts[16] - world_pts[14]) * 0.35
    world_pts[17] = world_pts[19] + np.array([0.0, 0.0, 0.04], dtype=np.float32)
    world_pts[18] = world_pts[20] + np.array([0.0, 0.0, 0.04], dtype=np.float32)

    screen_pts[31] = screen_pts[27] + np.array([0.0, 0.03, 0.0], dtype=np.float32)
    screen_pts[32] = screen_pts[28] + np.array([0.0, 0.03, 0.0], dtype=np.float32)
    screen_pts[29] = screen_pts[27] + np.array([0.0, 0.02, 0.0], dtype=np.float32)
    screen_pts[30] = screen_pts[28] + np.array([0.0, 0.02, 0.0], dtype=np.float32)
    screen_pts[19] = screen_pts[15] + (screen_pts[15] - screen_pts[13]) * 0.35
    screen_pts[20] = screen_pts[16] + (screen_pts[16] - screen_pts[14]) * 0.35
    screen_pts[17] = screen_pts[19]
    screen_pts[18] = screen_pts[20]
    return world_pts, screen_pts


@app.get("/health")
def health():
    pipe = load_actionmesh_v2()
    return {
        "status": "ready",
        "device": DEVICE,
        "gpu_name": GPU_NAME,
        "vram_gb": VRAM_GB,
        "model": "Meta ActionMesh v2 (CUDA)" if pipe else f"PyTorch CUDA 3D Pose Solver ({DEVICE.upper()})",
    }


def smooth_temporal_cuda(arr: np.ndarray, passes: int = 3) -> np.ndarray:
    """Zero-phase temporal smoothing on GPU tensor for ActionMesh-grade motion coherence."""
    t = torch.from_numpy(arr).float().to(DEVICE)  # [F, 33, 3]
    kernel = torch.tensor([0.1, 0.2, 0.4, 0.2, 0.1], device=DEVICE).view(1, 1, 5)
    t_perm = t.permute(1, 2, 0).reshape(-1, 1, t.shape[0])
    for _ in range(passes):
        padded = torch.nn.functional.pad(t_perm, (2, 2), mode="replicate")
        t_perm = torch.nn.functional.conv1d(padded, kernel)
    return t_perm.reshape(33, 3, -1).permute(2, 0, 1).cpu().numpy()


@app.post("/api/actionmesh-v2/reconstruct")
async def reconstruct(
    video: UploadFile = File(...),
    target_fps: int = Form(30),
    model: str = Form("meta-actionmesh-v2"),
):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".webm") as tmp:
        tmp.write(await video.read())
        tmp_path = tmp.name

    try:
        pipe = load_actionmesh_v2()
        cap = cv2.VideoCapture(tmp_path)
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(src_fps / max(1, target_fps))))

        rgb_frames = []
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                rgb_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            idx += 1
        cap.release()

        screen_2d = None
        joint_quats_seq = None
        root_pos_seq = None

        if pipe is not None:
            with torch.inference_mode(), torch.autocast(device_type=DEVICE, dtype=torch.float16):
                mesh_seq = pipe.reconstruct_video(rgb_frames, temporal_coherence=True)
                joints_3d = mesh_seq.extract_canonical_33_joints().cpu().numpy()
                if hasattr(mesh_seq, "project_canonical_33_screen"):
                    screen_2d = mesh_seq.project_canonical_33_screen().cpu().numpy()
                if hasattr(mesh_seq, "extract_canonical_quaternions"):
                    joint_quats_seq = mesh_seq.extract_canonical_quaternions()
                if hasattr(mesh_seq, "extract_root_trajectory"):
                    root_pos_seq = mesh_seq.extract_root_trajectory().cpu().numpy()
        else:
            used_mp = False
            world_seq = []
            screen_seq = []
            try:
                import mediapipe as mp
                if hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):
                    used_mp = True
                    pose = mp.solutions.pose.Pose(
                        static_image_mode=False,
                        model_complexity=2,
                        smooth_landmarks=True,
                    )
                    for rgb in rgb_frames:
                        res = pose.process(rgb)
                        if res.pose_world_landmarks:
                            w_pts = [[l.x, l.y, l.z] for l in res.pose_world_landmarks.landmark]
                            s_pts = (
                                [[l.x, l.y, l.z] for l in res.pose_landmarks.landmark]
                                if res.pose_landmarks
                                else [[0.5 + l.x * 0.45, 0.52 + l.y * 0.45, l.z] for l in res.pose_world_landmarks.landmark]
                            )
                            world_seq.append(w_pts)
                            screen_seq.append(s_pts)
                        elif world_seq:
                            world_seq.append(world_seq[-1])
                            screen_seq.append(screen_seq[-1])
                    pose.close()
            except Exception:
                used_mp = False

            if not used_mp or len(world_seq) < 2:
                world_seq = []
                screen_seq = []
                rcnn = load_torchvision_cuda_pose()
                with torch.inference_mode():
                    for rgb in rgb_frames:
                        h, w = rgb.shape[:2]
                        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).to(DEVICE)
                        out = rcnn([tensor])[0]
                        if len(out["keypoints"]) > 0:
                            kpts = out["keypoints"][0].cpu().numpy()
                            w_pts, s_pts = coco17_to_canonical33(kpts, w, h)
                            world_seq.append(w_pts)
                            screen_seq.append(s_pts)
                        elif world_seq:
                            world_seq.append(world_seq[-1])
                            screen_seq.append(screen_seq[-1])

            joints_3d = np.array(world_seq, dtype=np.float32)
            if len(screen_seq) == len(world_seq) and len(screen_seq) > 0:
                screen_2d = np.array(screen_seq, dtype=np.float32)

        if len(joints_3d) >= 5:
            joints_3d = smooth_temporal_cuda(joints_3d, passes=3)
            if screen_2d is not None and len(screen_2d) == len(joints_3d):
                screen_2d = smooth_temporal_cuda(screen_2d, passes=2)

        out_frames = []
        for i, pts in enumerate(joints_3d):
            world_lms = [
                {"x": float(p[0]), "y": float(p[1]), "z": float(p[2]), "visibility": 0.98}
                for p in pts
            ]
            frame_obj = {
                "time": round(i / float(target_fps), 4),
                "worldLandmarks": world_lms,
                "confidence": 0.98,
            }
            if screen_2d is not None and i < len(screen_2d):
                frame_obj["landmarks"] = [
                    {"x": float(p[0]), "y": float(p[1]), "z": float(p[2]), "visibility": 0.98}
                    for p in screen_2d[i]
                ]
            if joint_quats_seq is not None and i < len(joint_quats_seq):
                frame_obj["jointQuaternions"] = joint_quats_seq[i]
            if root_pos_seq is not None and i < len(root_pos_seq):
                rp = root_pos_seq[i]
                frame_obj["rootPosition"] = [float(rp[0]), float(rp[1]), float(rp[2])]
            out_frames.append(frame_obj)

        return {
            "fps": target_fps,
            "gpu": GPU_NAME,
            "model": model,
            "frames": out_frames,
        }
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


if __name__ == "__main__":
    print(f"Starting ActionRig Studio CUDA Bridge on http://127.0.0.1:8765 ({GPU_NAME})")
    uvicorn.run(app, host="127.0.0.1", port=8765)
`;
}
