import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { StageViewport, type Mesh4dInfo, type StageViewportHandle } from './components/StageViewport';
import { ActingMonitor } from './components/ActingMonitor';
import { FaceMonitor } from './components/FaceMonitor';
import { CompareBar } from './components/CompareBar';
import { ControlDock, type DockTab } from './components/ControlDock';
import { RigControlWings } from './components/RigControlWings';
import { LocalBridgeMenu } from './components/LocalBridgeMenu';
import { TimelineTransport } from './components/TimelineTransport';
import { createPresetActingTakes } from './engine/presetTakes';
import { detectWebGlCapabilities, probeWebGpuAdapter } from './engine/gpuDetect';
import {
  applyFaceBlendshapeSmoothing,
  applyTemporalConsistencyPass,
  checkCudaBridgeServer,
  computeReferenceScreenHip,
  generateActionMesh4dGlb,
  generateActionMeshServerScript,
  generateFullModelDownloaderScript,
  GpuPoseTracker,
  reconstructVideoWithActionMeshCuda,
  reconstructVideoWithGoogleGnmCuda,
  repairLimbSwaps,
  requestCudaBridgeShutdown,
  requestCudaModelDownload,
  stabilizeBackToCameraFlips,
  type BrowserModelVariant,
} from './engine/poseTracker';
import {
  exportAnimatedGlb,
  exportAnimationClipJson,
  exportMotionBvh,
  sampleInterpolatedFrame,
  triggerDownload,
} from './engine/animationExporter';
import {
  clearAllAssetsFromStorage,
  deleteAssetFromStorage,
  listStoredAssets,
  readAssetBlobFromStorage,
  saveAssetToStorage,
} from './engine/assetStorage';
import {
  DEFAULT_BONE_OFFSET,
  DEFAULT_RIG_STRUCTURE,
  type BoneMapping,
  type BoneOffsetConfig,
  type BrowserModelRuntimeStatus,
  type CameraPreset,
  type CanonicalBoneId,
  type CompareMode,
  type CudaServerStatus,
  type FaceBlendshapes,
  type GpuCapabilities,
  type MotionFrame,
  type MotionTake,
  type PoseLandmark3D,
  type RigInfo,
  type RigStructureOffsets,
  type SolverEngineMode,
  type SolverSettings,
  type UploadedAssetMeta,
} from './types/mocap';

export default function App() {
  // Preset takes ready immediately on launch
  const initialTakes = useMemo(() => createPresetActingTakes(), []);
  const [takes, setTakes] = useState<MotionTake[]>(initialTakes);
  const [activeTakeId, setActiveTakeId] = useState<string>(initialTakes[0].id);

  // Playback state (paused by default until user explicitly plays)
  const [isPlaying, setIsPlaying] = useState(false);
  const [isLooping, setIsLooping] = useState(true);
  const [playbackSpeed, setPlaybackSpeed] = useState(1);
  const [currentTime, setCurrentTime] = useState(0);
  const [seekVersion, setSeekVersion] = useState(0);
  const currentTimeRef = useRef(0);

  // Dock & Viewport Controls
  const [dockCollapsed, setDockCollapsed] = useState(false);
  const [rigControlsVisible, setRigControlsVisible] = useState(true);
  const [activeTab, setActiveTab] = useState<DockTab>('capture');
  const [cameraPreset, setCameraPreset] = useState<CameraPreset>('three-quarter');
  const [cameraPresetTrigger, setCameraPresetTrigger] = useState(0);
  const [showSkeleton, setShowSkeleton] = useState(false);
  const [xrayMesh, setXrayMesh] = useState(false);
  const [isDraggingFile, setIsDraggingFile] = useState(false);

  // Character Rig State
  const [rigInfo, setRigInfo] = useState<RigInfo | null>(null);
  const [boneMapping, setBoneMapping] = useState<BoneMapping>({});
  const viewportHandleRef = useRef<StageViewportHandle | null>(null);

  // Uploaded Files (IndexedDB storage + active in-memory buffer registry)
  const [uploadedAssets, setUploadedAssets] = useState<UploadedAssetMeta[]>([]);
  const bufferBlobsRef = useRef<Map<string, { blob: Blob; objectUrl?: string }>>(new Map());

  // GPU & Solver State
  const [gpuCaps, setGpuCaps] = useState<GpuCapabilities>(() => detectWebGlCapabilities());
  const [solverSettings, setSolverSettings] = useState<SolverSettings>({
    engine: 'google-gnm',
    modelTier: 'heavy',
    cudaEndpoint: 'http://127.0.0.1:8765',
    smoothing: 0.58,
    footLock: true,
    rootMotionScale: 0.85,
    armOffsetDeg: 0,
    mirror: false,
    restPoseMode: 'auto',
    temporalConsistency: 0.75,
    poleVectorTwist: true,
    globalRootTracking: true,
    backFacingStabilizer: true,
    captureFace: true,
    faceExpressionGain: 1.0,
    rigStructure: { ...DEFAULT_RIG_STRUCTURE },
    boneOffsets: {},
    stillPoseCalibration: null,
    previewRestPose: false,
  });
  const solverSettingsRef = useRef(solverSettings);
  solverSettingsRef.current = solverSettings;
  const [downloadingModelId, setDownloadingModelId] = useState<'google-gnm-v4' | 'meta-actionmesh-v2' | null>(null);

  // Dual-Engine Compare State
  const [compareMode, setCompareMode] = useState<CompareMode>('off');
  const [compareTakeId, setCompareTakeId] = useState<string | null>(null);
  const compareDeltaCmRef = useRef<number | null>(null);

  // ActionMesh v2 4D Mesh Preview State
  const [mesh4dInfo, setMesh4dInfo] = useState<Mesh4dInfo | null>(null);
  const [mesh4dVisible, setMesh4dVisible] = useState(true);
  const [mesh4dSideBySide, setMesh4dSideBySide] = useState(true);
  const [isGenerating4d, setIsGenerating4d] = useState(false);

  const [cudaStatus, setCudaStatus] = useState<CudaServerStatus>({
    connected: false,
    checking: false,
    gpuName: null,
    vramGb: null,
    modelLoaded: null,
    error: null,
    lastCheckedAt: null,
    latencyMs: null,
  });
  const [cudaAutoRetry, setCudaAutoRetry] = useState(false);
  const isLocalHttp = useMemo(
    () =>
      typeof window !== 'undefined' &&
      window.location.protocol === 'http:' &&
      (window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1'),
    []
  );
  const [bridgeWaiting, setBridgeWaiting] = useState(isLocalHttp);
  const [studioStopped, setStudioStopped] = useState(false);

  const [browserModelStatus, setBrowserModelStatus] = useState<BrowserModelRuntimeStatus>({
    poseState: 'idle',
    loadedPoseTier: null,
    loadingPoseTier: null,
    delegate: null,
    faceState: 'idle',
    statusMessage: null,
    error: null,
  });

  // Webcam & Video Capture State
  const poseTrackerRef = useRef<GpuPoseTracker | null>(null);
  const trackerUnsubRef = useRef<(() => void) | null>(null);
  const monitorVideoRef = useRef<HTMLVideoElement | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const recordedChunksRef = useRef<Blob[]>([]);
  const liveRecordedFramesRef = useRef<MotionFrame[]>([]);
  const liveFrameRef = useRef<MotionFrame | null>(null);
  const activeFaceRef = useRef<FaceBlendshapes | null>(null);
  const webcamLoopIdRef = useRef<number>(0);
  const recordStartMsRef = useRef<number>(0);
  const isRecordingRef = useRef(false);

  const [isWebcamActive, setIsWebcamActive] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [countdown, setCountdown] = useState<number | null>(null);
  const [recordingSeconds, setRecordingSeconds] = useState(0);
  const [overlayLandmarks, setOverlayLandmarks] = useState<PoseLandmark3D[] | null>(null);
  const [monitorVisible, setMonitorVisible] = useState(false);
  const [monitorMode, setMonitorMode] = useState<'webcam' | 'video'>('webcam');

  // Video extraction progress & notifications
  const [isProcessingVideo, setIsProcessingVideo] = useState(false);
  const [processingPct, setProcessingPct] = useState(0);
  const [processingStatus, setProcessingStatus] = useState('');
  const [notice, setNotice] = useState<{ kind: 'info' | 'error'; text: string } | null>(null);

  // Export state
  const [exportFps, setExportFps] = useState<30 | 60>(30);
  const [exportClipName, setExportClipName] = useState('ActingPerformance_01');
  const [isExporting, setIsExporting] = useState(false);

  const activeTake = useMemo(
    () => takes.find((t) => t.id === activeTakeId) || takes[0] || null,
    [takes, activeTakeId]
  );

  // Resolve paired comparison take (prefers another engine take from the exact same source video)
  const compareTake = useMemo(() => {
    if (!activeTake) return null;
    const explicit = compareTakeId ? takes.find((t) => t.id === compareTakeId && t.id !== activeTake.id) : null;
    if (explicit) return explicit;
    if (activeTake.sourceVideoKey) {
      const sibling = takes.find((t) => t.id !== activeTake.id && t.sourceVideoKey === activeTake.sourceVideoKey);
      if (sibling) return sibling;
    }
    return takes.find((t) => t.id !== activeTake.id) || null;
  }, [activeTake, compareTakeId, takes]);

  const hasMatchingEnginePair = useMemo(() => {
    if (!activeTake?.sourceVideoKey) return false;
    return takes.some((t) => t.id !== activeTake.id && t.sourceVideoKey === activeTake.sourceVideoKey);
  }, [activeTake, takes]);

  const showNotice = useCallback((kind: 'info' | 'error', text: string) => {
    setNotice({ kind, text });
  }, []);

  // Auto-dismiss transient info notices
  useEffect(() => {
    if (!notice || notice.kind === 'error') return;
    const t = window.setTimeout(() => setNotice(null), 4200);
    return () => window.clearTimeout(t);
  }, [notice]);

  // Probe WebGPU adapter, load persisted files, and auto-connect silently when running locally on http://localhost
  useEffect(() => {
    let disposed = false;
    let retryTimer: number | null = null;
    probeWebGpuAdapter().then((caps) => {
      if (!disposed) setGpuCaps(caps);
    });
    listStoredAssets().then((stored) => {
      if (!disposed && stored.length > 0) setUploadedAssets(stored);
    });

    const isLocalHttp =
      typeof window !== 'undefined' &&
      window.location.protocol === 'http:' &&
      (window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1');

    if (isLocalHttp) {
      let attempts = 0;
      const tryLocalConnect = async () => {
        if (disposed) return;
        if (attempts >= 15) {
          setBridgeWaiting(false);
          return;
        }
        attempts += 1;
        const res = await checkCudaBridgeServer(solverSettingsRef.current.cudaEndpoint);
        if (disposed) return;
        if (res.connected) {
          setCudaStatus(res);
          setBridgeWaiting(false);
          showNotice(
            'info',
            `Connected to local RTX bridge (${res.gpuName || 'CUDA GPU'}${res.latencyMs ? ` · ${res.latencyMs} ms` : ''}).`
          );
          return;
        }
        retryTimer = window.setTimeout(tryLocalConnect, 3000);
      };
      tryLocalConnect();
    } else {
      setBridgeWaiting(false);
    }

    const blobMap = bufferBlobsRef.current;
    return () => {
      disposed = true;
      if (retryTimer !== null) window.clearTimeout(retryTimer);
      trackerUnsubRef.current?.();
      trackerUnsubRef.current = null;
      poseTrackerRef.current?.dispose();
      for (const entry of blobMap.values()) {
        if (entry.objectUrl) URL.revokeObjectURL(entry.objectUrl);
      }
      blobMap.clear();
    };
  }, [showNotice]);

  // Keyboard shortcuts (H = toggle Dock, B = toggle Rig Control Wings, Space = Play/Pause)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
      if (e.key === 'h' || e.key === 'H') {
        setDockCollapsed((c) => !c);
      } else if (e.key === 'b' || e.key === 'B') {
        setRigControlsVisible((v) => !v);
      } else if (e.code === 'Space' && !isWebcamActive) {
        e.preventDefault();
        setIsPlaying((p) => !p);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [isWebcamActive]);

  const getTracker = useCallback(() => {
    if (!poseTrackerRef.current) {
      const tracker = new GpuPoseTracker();
      poseTrackerRef.current = tracker;
      trackerUnsubRef.current = tracker.onStatusChange((status) => {
        setBrowserModelStatus(status);
      });
    }
    return poseTrackerRef.current;
  }, []);

  // ============================================================================
  // Webcam Live GPU Capture & Acting Take Recording
  // ============================================================================

  const stopWebcam = useCallback(() => {
    cancelAnimationFrame(webcamLoopIdRef.current);
    isRecordingRef.current = false;
    setIsRecording(false);
    setCountdown(null);
    setIsWebcamActive(false);
    liveFrameRef.current = null;
    setOverlayLandmarks(null);

    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
      try {
        mediaRecorderRef.current.stop();
      } catch {
        // ignore
      }
    }
    mediaRecorderRef.current = null;

    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((tr) => tr.stop());
      mediaStreamRef.current = null;
    }
    if (monitorVideoRef.current) {
      monitorVideoRef.current.srcObject = null;
    }
    setMonitorVisible(false);
  }, []);

  const startWebcam = useCallback(async () => {
    setNotice(null);
    try {
      setIsProcessingVideo(true);
      setProcessingPct(15);
      setProcessingStatus('Requesting camera access...');

      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: 'user',
          width: { ideal: 1280 },
          height: { ideal: 720 },
          frameRate: { ideal: 30 },
        },
        audio: false,
      });
      mediaStreamRef.current = stream;

      const tracker = getTracker();
      const browserTier: BrowserModelVariant =
        solverSettingsRef.current.modelTier === 'cuda-full' ? 'heavy' : solverSettingsRef.current.modelTier;
      await tracker.initialize((msg) => {
        setProcessingPct(55);
        setProcessingStatus(msg);
      }, browserTier);
      if (solverSettingsRef.current.captureFace) {
        await tracker.initializeFace((msg) => {
          setProcessingPct(82);
          setProcessingStatus(msg);
        });
      }

      setIsProcessingVideo(false);
      setMonitorMode('webcam');
      setMonitorVisible(true);
      setIsWebcamActive(true);
      setSolverSettings((prev) => ({ ...prev, mirror: true }));

      // Wait one tick so <video> element mounts inside ActingMonitor
      window.setTimeout(() => {
        const videoEl = monitorVideoRef.current;
        if (!videoEl) return;
        videoEl.srcObject = stream;
        videoEl.play().catch(() => {});

        let lastTs = 0;
        const loop = () => {
          if (!mediaStreamRef.current) return;
          const now = performance.now();
          if (videoEl.readyState >= 2 && now - lastTs >= 24) {
            lastTs = now;
            const wantFace = solverSettingsRef.current.captureFace;
            const frame = tracker.detectVideoFrame(videoEl, now, wantFace);
            if (frame) {
              liveFrameRef.current = frame;
              setOverlayLandmarks(frame.landmarks);

              if (isRecordingRef.current) {
                const relTime = (now - recordStartMsRef.current) / 1000;
                liveRecordedFramesRef.current.push({
                  ...frame,
                  time: relTime,
                });
                setRecordingSeconds(relTime);
              }
            }
          }
          webcamLoopIdRef.current = requestAnimationFrame(loop);
        };
        webcamLoopIdRef.current = requestAnimationFrame(loop);
      }, 60);
    } catch (err) {
      setIsProcessingVideo(false);
      stopWebcam();
      showNotice(
        'error',
        err instanceof Error
          ? `Camera error: ${err.message}`
          : 'Could not open webcam. Check camera permissions or upload a recorded acting video instead.'
      );
    }
  }, [getTracker, showNotice, stopWebcam]);

  const startRecordTake = useCallback(() => {
    if (!mediaStreamRef.current) return;
    setCountdown(3);
    let remaining = 3;

    const timer = window.setInterval(() => {
      remaining -= 1;
      if (remaining > 0) {
        setCountdown(remaining);
      } else {
        window.clearInterval(timer);
        setCountdown(null);

        liveRecordedFramesRef.current = [];
        recordedChunksRef.current = [];
        recordStartMsRef.current = performance.now();
        setRecordingSeconds(0);
        isRecordingRef.current = true;
        setIsRecording(true);

        try {
          const candidates = ['video/webm;codecs=vp9', 'video/webm', 'video/mp4'];
          const supported = candidates.find((m) => typeof MediaRecorder !== 'undefined' && MediaRecorder.isTypeSupported(m));
          const recorder = supported
            ? new MediaRecorder(mediaStreamRef.current!, { mimeType: supported })
            : new MediaRecorder(mediaStreamRef.current!);
          recorder.ondataavailable = (ev) => {
            if (ev.data.size > 0) recordedChunksRef.current.push(ev.data);
          };
          recorder.start(250);
          mediaRecorderRef.current = recorder;
        } catch {
          // Live landmark recording still succeeds even if MediaRecorder is unavailable
        }
      }
    }, 1000);
  }, []);

  const stopRecordTake = useCallback(async () => {
    if (countdown !== null) {
      setCountdown(null);
      return;
    }

    isRecordingRef.current = false;
    setIsRecording(false);

    const capturedFrames = [...liveRecordedFramesRef.current];
    let recordedBlob: Blob | undefined;
    let recordedUrl: string | undefined;

    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
      recordedBlob = await new Promise<Blob>((resolve) => {
        const rec = mediaRecorderRef.current!;
        rec.onstop = () => {
          resolve(new Blob(recordedChunksRef.current, { type: rec.mimeType || 'video/webm' }));
        };
        rec.stop();
      });
      recordedUrl = URL.createObjectURL(recordedBlob);
    }

    stopWebcam();

    const takeNumber = takes.filter((t) => t.source !== 'preset').length + 1;
    const takeName = `Recorded Acting #${takeNumber}`;
    const videoAssetId = recordedBlob ? `vid-${Date.now()}` : undefined;

    if (recordedBlob && videoAssetId) {
      const ext = recordedBlob.type.includes('mp4') ? 'MP4' : 'WEBM';
      const meta: UploadedAssetMeta = {
        id: videoAssetId,
        name: `${takeName}.${ext.toLowerCase()}`,
        kind: 'video',
        format: ext,
        sizeBytes: recordedBlob.size,
        createdAt: Date.now(),
        inBuffer: true,
        inStorage: true,
      };
      bufferBlobsRef.current.set(videoAssetId, { blob: recordedBlob, objectUrl: recordedUrl });
      setUploadedAssets((prev) => [meta, ...prev]);
      saveAssetToStorage(meta, recordedBlob);
    }

    // If local NVIDIA CUDA bridge is connected AND user selected Local CUDA / ActionMesh v2, run CUDA inference
    const useLocalCudaForRecording =
      cudaStatus.connected &&
      Boolean(recordedBlob) &&
      (solverSettings.engine === 'actionmesh-v2-cuda' ||
        (solverSettings.engine === 'google-gnm' && solverSettings.modelTier === 'cuda-full'));

    if (useLocalCudaForRecording && recordedBlob) {
      try {
        setIsProcessingVideo(true);
        const cudaTake =
          solverSettings.engine === 'google-gnm'
            ? await reconstructVideoWithGoogleGnmCuda(
                solverSettings.cudaEndpoint,
                recordedBlob,
                takeName,
                30,
                solverSettings.captureFace,
                (pct, msg) => {
                  setProcessingPct(pct);
                  setProcessingStatus(msg);
                },
                videoAssetId
              )
            : await reconstructVideoWithActionMeshCuda(
                solverSettings.cudaEndpoint,
                recordedBlob,
                takeName,
                30,
                (pct, msg) => {
                  setProcessingPct(pct);
                  setProcessingStatus(msg);
                },
                videoAssetId
              );
        const taggedTake: MotionTake = { ...cudaTake, assetId: videoAssetId, sourceVideoKey: videoAssetId };
        if (videoAssetId && taggedTake.videoUrl && taggedTake.videoUrl !== recordedUrl) {
          if (recordedUrl) URL.revokeObjectURL(recordedUrl);
          bufferBlobsRef.current.set(videoAssetId, { blob: recordedBlob, objectUrl: taggedTake.videoUrl });
        }
        setIsProcessingVideo(false);
        setTakes((prev) => [taggedTake, ...prev]);
        setActiveTakeId(taggedTake.id);
        setExportClipName(taggedTake.name.replace(/\s+/g, '_'));
        viewportHandleRef.current?.resetAllFilters();
        currentTimeRef.current = 0;
        setCurrentTime(0);
        setSeekVersion((v) => v + 1);
        setIsPlaying(false);
        if (taggedTake.videoUrl) {
          setMonitorMode('video');
          setMonitorVisible(true);
        }
        showNotice('info', `Converted "${taggedTake.name}" via local NVIDIA CUDA.`);
        return;
      } catch (err) {
        setIsProcessingVideo(false);
        showNotice(
          'error',
          err instanceof Error ? `${err.message} Falling back to Browser GPU capture.` : 'CUDA bridge failed.'
        );
      }
    }

    if (capturedFrames.length < 3) {
      showNotice('error', 'Recording was too short or no body landmarks were detected. Try stepping back so your torso is visible.');
      return;
    }

    const facingStable = stabilizeBackToCameraFlips(capturedFrames);
    const repaired = repairLimbSwaps(facingStable);
    const bodySmoothed = applyTemporalConsistencyPass(repaired, 3);
    const hasFace = bodySmoothed.some((f) => Boolean(f.faceBlendshapes));
    const smoothed = hasFace ? applyFaceBlendshapeSmoothing(bodySmoothed, 1) : bodySmoothed;
    const duration = Math.max(0.2, smoothed[smoothed.length - 1].time);
    const isGoogleGnm = solverSettings.engine === 'google-gnm' || hasFace;
    const newTake: MotionTake = {
      id: `take-${Date.now()}`,
      assetId: videoAssetId,
      sourceVideoKey: videoAssetId,
      name: isGoogleGnm ? `${takeName} (Google GNM${hasFace ? ' + Face' : ''})` : takeName,
      duration,
      fps: Math.round(smoothed.length / duration) || 30,
      frames: smoothed,
      source: isGoogleGnm ? 'google-gnm-gpu' : 'browser-gpu',
      engineLabel: isGoogleGnm ? (hasFace ? 'Google GNM + Face' : 'Google GNM') : 'Browser GPU',
      hasFaceCapture: hasFace,
      createdAt: Date.now(),
      videoUrl: recordedUrl,
      videoBlob: recordedBlob,
      referenceScreenHip: computeReferenceScreenHip(smoothed),
    };

    setTakes((prev) => [newTake, ...prev]);
    setActiveTakeId(newTake.id);
    setExportClipName(`ActingTake_${String(takeNumber).padStart(2, '0')}`);
    viewportHandleRef.current?.resetAllFilters();
    currentTimeRef.current = 0;
    setCurrentTime(0);
    setSeekVersion((v) => v + 1);
    setIsPlaying(false);
    if (recordedUrl) {
      setMonitorMode('video');
      setMonitorVisible(true);
    }
    showNotice(
      'info',
      `Captured ${smoothed.length} 3D frames${hasFace ? ' + 52 facial channels' : ''} (${duration.toFixed(1)}s).`
    );
  }, [
    countdown,
    cudaStatus.connected,
    showNotice,
    solverSettings.captureFace,
    solverSettings.cudaEndpoint,
    solverSettings.engine,
    stopWebcam,
    takes,
  ]);

  // ============================================================================
  // Upload Acting Video File (MP4 / WebM / MOV) — Supports Google GNM + Meta ActionMesh v2
  // ============================================================================

  const handleUploadVideoFile = useCallback(
    async (file: File | Blob, overrideName?: string, existingAssetId?: string) => {
      stopWebcam();
      setNotice(null);
      const fileName = overrideName || (file instanceof File ? file.name : 'acting_video.mp4');
      setIsProcessingVideo(true);
      setProcessingPct(5);
      setProcessingStatus(`Preparing "${fileName}"...`);

      const baseName = fileName.replace(/\.[^.]+$/, '');
      const ext = (fileName.split('.').pop() || 'MP4').toUpperCase();
      const assetId = existingAssetId || `vid-${Date.now()}`;
      const videoUrl = URL.createObjectURL(file);

      // Register in active buffer and persist to IndexedDB storage
      const assetMeta: UploadedAssetMeta = {
        id: assetId,
        name: fileName,
        kind: 'video',
        format: ext,
        sizeBytes: file.size,
        createdAt: Date.now(),
        inBuffer: true,
        inStorage: true,
      };
      bufferBlobsRef.current.set(assetId, { blob: file, objectUrl: videoUrl });
      setUploadedAssets((prev) => [assetMeta, ...prev.filter((a) => a.id !== assetId)]);
      if (!existingAssetId) {
        saveAssetToStorage(assetMeta, file);
      }

      try {
        let take: MotionTake;
        const browserTier: BrowserModelVariant =
          solverSettings.modelTier === 'cuda-full' ? 'heavy' : solverSettings.modelTier;
        const tierLabel = browserTier === 'lite' ? 'Lite' : browserTier === 'full' ? 'Full' : 'Heavy';

        if (solverSettings.engine === 'actionmesh-v2-cuda' && cudaStatus.connected) {
          take = await reconstructVideoWithActionMeshCuda(
            solverSettings.cudaEndpoint,
            file,
            baseName,
            30,
            (pct, msg) => {
              setProcessingPct(pct);
              setProcessingStatus(msg);
            },
            assetId
          );
          if (take.videoUrl && take.videoUrl !== videoUrl) {
            URL.revokeObjectURL(videoUrl);
            bufferBlobsRef.current.set(assetId, { blob: file, objectUrl: take.videoUrl });
          }
        } else if (
          solverSettings.engine === 'google-gnm' &&
          solverSettings.modelTier === 'cuda-full' &&
          cudaStatus.connected
        ) {
          take = await reconstructVideoWithGoogleGnmCuda(
            solverSettings.cudaEndpoint,
            file,
            baseName,
            30,
            solverSettings.captureFace,
            (pct, msg) => {
              setProcessingPct(pct);
              setProcessingStatus(msg);
            },
            assetId
          );
          if (take.videoUrl && take.videoUrl !== videoUrl) {
            URL.revokeObjectURL(videoUrl);
            bufferBlobsRef.current.set(assetId, { blob: file, objectUrl: take.videoUrl });
          }
        } else {
          const tracker = getTracker();
          const useGoogleGnm = solverSettings.engine === 'google-gnm';
          const wantFace = useGoogleGnm && solverSettings.captureFace;
          take = await tracker.extractTakeFromVideo(
            videoUrl,
            file,
            useGoogleGnm
              ? `${baseName} (Google GNM ${tierLabel}${wantFace ? ' + Face' : ''})`
              : `${baseName} (Browser ${tierLabel})`,
            30,
            3,
            (pct, msg) => {
              setProcessingPct(pct);
              setProcessingStatus(msg);
            },
            {
              includeFace: wantFace,
              sourceType: useGoogleGnm ? 'google-gnm-gpu' : 'browser-gpu',
              engineLabel: useGoogleGnm
                ? `Google GNM${wantFace ? ' + Face' : ''} · Browser ${tierLabel}`
                : `Browser GPU · ${tierLabel}`,
              sourceVideoKey: assetId,
              modelTier: browserTier,
            }
          );
        }

        const taggedTake: MotionTake = { ...take, assetId, sourceVideoKey: assetId };
        setTakes((prev) => [taggedTake, ...prev]);
        setActiveTakeId(taggedTake.id);
        setExportClipName(baseName.replace(/\s+/g, '_'));
        viewportHandleRef.current?.resetAllFilters();
        currentTimeRef.current = 0;
        setCurrentTime(0);
        setSeekVersion((v) => v + 1);
        setIsPlaying(false);
        setMonitorMode('video');
        setMonitorVisible(true);
        showNotice(
          'info',
          `Extracted ${taggedTake.frames.length} 3D frames${taggedTake.hasFaceCapture ? ' + 52 facial channels' : ''} via ${taggedTake.engineLabel || 'GPU'}.`
        );
      } catch (err) {
        showNotice('error', err instanceof Error ? err.message : 'Failed to extract motion from video.');
      } finally {
        setIsProcessingVideo(false);
      }
    },
    [
      cudaStatus.connected,
      getTracker,
      showNotice,
      solverSettings.captureFace,
      solverSettings.cudaEndpoint,
      solverSettings.engine,
      solverSettings.modelTier,
      stopWebcam,
    ]
  );

  // 1-Click Cross-Engine Extraction on the exact same source video -> launches Side-by-Side Compare!
  const handleRunCompareEngine = useCallback(
    async (targetEngine: SolverEngineMode) => {
      if (!activeTake?.videoBlob) return;
      const sourceTake = activeTake;
      const videoBlob = activeTake.videoBlob;
      const sharedKey = sourceTake.sourceVideoKey || sourceTake.assetId || sourceTake.id;
      const cleanName = sourceTake.name.replace(/\s*\((Meta ActionMesh v2|ActionMesh v2|Google GNM[^)]*|Browser GPU)\)$/, '');

      setIsProcessingVideo(true);
      setProcessingPct(10);
      setProcessingStatus(
        targetEngine === 'actionmesh-v2-cuda'
          ? 'Extracting comparison take via Meta ActionMesh v2 CUDA...'
          : 'Extracting comparison take via Google GNM + 52-Blendshape Face...'
      );

      try {
        let newTake: MotionTake;
        if (targetEngine === 'actionmesh-v2-cuda') {
          newTake = await reconstructVideoWithActionMeshCuda(
            solverSettings.cudaEndpoint,
            videoBlob,
            cleanName,
            30,
            (pct, msg) => {
              setProcessingPct(pct);
              setProcessingStatus(msg);
            },
            sharedKey
          );
        } else if (
          targetEngine === 'google-gnm' &&
          solverSettings.modelTier === 'cuda-full' &&
          cudaStatus.connected
        ) {
          newTake = await reconstructVideoWithGoogleGnmCuda(
            solverSettings.cudaEndpoint,
            videoBlob,
            cleanName,
            30,
            solverSettings.captureFace,
            (pct, msg) => {
              setProcessingPct(pct);
              setProcessingStatus(msg);
            },
            sharedKey
          );
        } else {
          const tracker = getTracker();
          const browserTier: BrowserModelVariant =
            solverSettings.modelTier === 'cuda-full' ? 'heavy' : solverSettings.modelTier;
          const tierLabel = browserTier === 'lite' ? 'Lite' : browserTier === 'full' ? 'Full' : 'Heavy';
          const videoUrl = sourceTake.videoUrl || URL.createObjectURL(videoBlob);
          newTake = await tracker.extractTakeFromVideo(
            videoUrl,
            videoBlob,
            `${cleanName} (Google GNM ${tierLabel} + Face)`,
            30,
            3,
            (pct, msg) => {
              setProcessingPct(pct);
              setProcessingStatus(msg);
            },
            {
              includeFace: true,
              sourceType: 'google-gnm-gpu',
              engineLabel: `Google GNM + Face · Browser ${tierLabel}`,
              sourceVideoKey: sharedKey,
              modelTier: browserTier,
            }
          );
        }

        const taggedTake: MotionTake = {
          ...newTake,
          assetId: sourceTake.assetId,
          sourceVideoKey: sharedKey,
        };

        // Ensure original take also carries the shared sourceVideoKey
        setTakes((prev) => [
          taggedTake,
          ...prev.map((t) => (t.id === sourceTake.id ? { ...t, sourceVideoKey: sharedKey } : t)),
        ]);
        setActiveTakeId(taggedTake.id);
        setCompareTakeId(sourceTake.id);
        setCompareMode('side-by-side');
        viewportHandleRef.current?.resetAllFilters();
        currentTimeRef.current = 0;
        setCurrentTime(0);
        setSeekVersion((v) => v + 1);
        setIsPlaying(false);
        if (taggedTake.videoUrl) {
          setMonitorMode('video');
          setMonitorVisible(true);
        }
        showNotice(
          'info',
          `Comparing ${taggedTake.engineLabel || 'Engine A'} vs ${sourceTake.engineLabel || sourceTake.name} side-by-side.`
        );
      } catch (err) {
        showNotice('error', err instanceof Error ? err.message : 'Failed to extract comparison take.');
      } finally {
        setIsProcessingVideo(false);
      }
    },
    [
      activeTake,
      cudaStatus.connected,
      getTracker,
      showNotice,
      solverSettings.captureFace,
      solverSettings.cudaEndpoint,
      solverSettings.modelTier,
    ]
  );

  // ============================================================================
  // Rigged GLB / FBX Character Loading & Buffer/Storage Management
  // ============================================================================

  const handleUploadRigFile = useCallback(
    async (file: File | Blob, overrideName?: string, existingAssetId?: string) => {
      if (!viewportHandleRef.current) return;
      setNotice(null);
      const fileName = overrideName || (file instanceof File ? file.name : 'character.glb');
      const assetId = existingAssetId || `rig-${Date.now()}`;
      const ext = (fileName.split('.').pop() || 'GLB').toUpperCase();

      try {
        await viewportHandleRef.current.loadRigFile(file, fileName, assetId);
        const assetMeta: UploadedAssetMeta = {
          id: assetId,
          name: fileName,
          kind: 'character',
          format: ext,
          sizeBytes: file.size,
          createdAt: Date.now(),
          inBuffer: true,
          inStorage: true,
        };
        bufferBlobsRef.current.set(assetId, { blob: file });
        setUploadedAssets((prev) =>
          [assetMeta, ...prev.filter((a) => a.id !== assetId)].map((a) =>
            a.kind === 'character' && a.id !== assetId ? { ...a, inBuffer: false } : a
          )
        );
        if (!existingAssetId) {
          saveAssetToStorage(assetMeta, file);
        }
        showNotice('info', `Loaded rigged character "${fileName}" and auto-mapped skeleton.`);
      } catch (err) {
        showNotice(
          'error',
          err instanceof Error ? err.message : `Could not load "${fileName}". Ensure it is a valid rigged GLB or FBX.`
        );
      }
    },
    [showNotice]
  );

  const handleLoadStoredAsset = useCallback(
    async (assetId: string) => {
      const asset = uploadedAssets.find((a) => a.id === assetId);
      if (!asset) return;

      if (asset.kind === 'video') {
        // If already extracted into takes buffer, switch immediately
        const existingTake = takes.find((t) => t.assetId === assetId);
        if (existingTake) {
          setActiveTakeId(existingTake.id);
          currentTimeRef.current = 0;
          setCurrentTime(0);
          setSeekVersion((v) => v + 1);
          setIsPlaying(false);
          if (existingTake.videoUrl) {
            setMonitorMode('video');
            setMonitorVisible(true);
          }
          return;
        }
      }

      const cached = bufferBlobsRef.current.get(assetId)?.blob;
      const blob = cached || (await readAssetBlobFromStorage(assetId));
      if (!blob) {
        showNotice('error', `Could not read "${asset.name}" from storage.`);
        return;
      }

      if (asset.kind === 'character') {
        await handleUploadRigFile(blob, asset.name, assetId);
      } else {
        await handleUploadVideoFile(blob, asset.name, assetId);
      }
    },
    [handleUploadRigFile, handleUploadVideoFile, showNotice, takes, uploadedAssets]
  );

  const handleDeleteUploadedAsset = useCallback(
    async (assetId: string) => {
      const asset = uploadedAssets.find((a) => a.id === assetId);

      // 1. Revoke ObjectURL and clear in-memory Blob buffer
      const bufEntry = bufferBlobsRef.current.get(assetId);
      if (bufEntry?.objectUrl) {
        URL.revokeObjectURL(bufEntry.objectUrl);
      }
      bufferBlobsRef.current.delete(assetId);

      // 2. If it's the active rigged character on stage, dispose Three.js GPU buffers & revert to Studio Mannequin
      if (rigInfo?.id === assetId) {
        viewportHandleRef.current?.resetToStudioRig();
      }

      // 3. Remove any extracted takes tied to this video asset and revoke their video URLs
      const remainingTakes = takes.filter((t) => {
        if (t.assetId === assetId) {
          if (t.videoUrl && t.videoUrl !== bufEntry?.objectUrl) {
            URL.revokeObjectURL(t.videoUrl);
          }
          return false;
        }
        return true;
      });
      setTakes(remainingTakes);
      if (activeTake?.assetId === assetId) {
        const fallback = remainingTakes[0];
        if (fallback) {
          setActiveTakeId(fallback.id);
          currentTimeRef.current = 0;
          setCurrentTime(0);
        }
        if (monitorMode === 'video') {
          setMonitorVisible(false);
        }
      }

      // 4. Delete permanently from IndexedDB storage & update asset list
      await deleteAssetFromStorage(assetId);
      setUploadedAssets((prev) => prev.filter((a) => a.id !== assetId));
      showNotice('info', `Deleted "${asset?.name || 'file'}" from active buffer and browser storage.`);
    },
    [activeTake?.assetId, monitorMode, rigInfo?.id, showNotice, takes, uploadedAssets]
  );

  const handlePurgeAllAssets = useCallback(async () => {
    // 1. Revoke all active Blob object URLs & drop memory references
    for (const entry of bufferBlobsRef.current.values()) {
      if (entry.objectUrl) URL.revokeObjectURL(entry.objectUrl);
    }
    bufferBlobsRef.current.clear();

    // 2. Dispose custom Three.js character from GPU memory if loaded
    if (rigInfo && rigInfo.format !== 'procedural') {
      viewportHandleRef.current?.resetToStudioRig();
    }

    // 3. Drop all user-uploaded / recorded takes from memory buffer, keeping only built-in presets
    const presetOnly = takes.filter((t) => {
      if (t.source !== 'preset') {
        if (t.videoUrl) URL.revokeObjectURL(t.videoUrl);
        return false;
      }
      return true;
    });
    setTakes(presetOnly);
    if (presetOnly[0]) {
      setActiveTakeId(presetOnly[0].id);
      currentTimeRef.current = 0;
      setCurrentTime(0);
    }
    if (monitorMode === 'video') {
      setMonitorVisible(false);
    }

    // 4. Wipe IndexedDB storage
    await clearAllAssetsFromStorage();
    setUploadedAssets([]);
    showNotice('info', 'Cleared all uploaded files from memory buffer, GPU scene, and browser storage.');
  }, [monitorMode, rigInfo, showNotice, takes]);

  const handleBoneMappingChange = useCallback(
    (boneId: CanonicalBoneId, rigBoneName: string) => {
      const next: BoneMapping = { ...boneMapping };
      if (rigBoneName) next[boneId] = rigBoneName;
      else delete next[boneId];
      setBoneMapping(next);
      viewportHandleRef.current?.updateBoneMapping(next);
    },
    [boneMapping]
  );

  // ============================================================================
  // Local CUDA Bridge Diagnostics & Script Download
  // ============================================================================

  const handlePreloadBrowserModel = useCallback(async () => {
    const tracker = getTracker();
    const s = solverSettingsRef.current;
    const targetTier: BrowserModelVariant = s.modelTier === 'cuda-full' ? 'heavy' : s.modelTier;
    const wantFace = s.engine === 'google-gnm' && s.captureFace;
    const tierLabel = targetTier === 'lite' ? 'Lite (5 MB)' : targetTier === 'full' ? 'Full (9 MB)' : 'Heavy (30 MB)';

    try {
      await tracker.initialize(undefined, targetTier);
      if (wantFace) {
        await tracker.initializeFace();
      }
      const st = tracker.getStatus();
      showNotice(
        'info',
        `Loaded ${tierLabel} browser pose model on ${st.delegate}${wantFace && st.faceReady ? ' + 52-Blendshape Face' : ''}.`
      );
    } catch (err) {
      showNotice(
        'error',
        err instanceof Error ? `Could not load ${tierLabel} model: ${err.message}` : `Could not load ${tierLabel} model.`
      );
    }
  }, [getTracker, showNotice]);

  const handleTestCudaBridge = useCallback(async () => {
    const endpoint = solverSettings.cudaEndpoint.trim();
    setCudaStatus((prev) => ({ ...prev, checking: true, error: null }));
    const minFeedbackDelay = new Promise((resolve) => window.setTimeout(resolve, 260));
    const [res] = await Promise.all([checkCudaBridgeServer(endpoint), minFeedbackDelay]);
    setCudaStatus(res);
    if (res.connected) {
      setCudaAutoRetry(false);
      showNotice(
        'info',
        `Connected to local CUDA bridge (${res.gpuName || 'NVIDIA GPU'}${res.latencyMs ? ` · ${res.latencyMs} ms` : ''}).`
      );
    } else {
      showNotice('error', res.error || `Local CUDA bridge not reachable at ${endpoint}.`);
    }
  }, [showNotice, solverSettings.cudaEndpoint]);

  const handleShutdownStudio = useCallback(async () => {
    setCudaAutoRetry(false);
    setBridgeWaiting(false);
    await requestCudaBridgeShutdown(solverSettings.cudaEndpoint);
    setCudaStatus((prev) => ({
      ...prev,
      connected: false,
      checking: false,
      gpuName: null,
      vramGb: null,
      modelLoaded: null,
      error: null,
    }));
    if (isLocalHttp) {
      try {
        await fetch('/__actionrig/shutdown', { method: 'POST' });
      } catch {
        // Server may close the socket right as it exits.
      }
    }
    setStudioStopped(true);
  }, [isLocalHttp, solverSettings.cudaEndpoint]);

  // Quiet background Auto-Connect polling while user starts actionrig_dual_bridge.py locally
  useEffect(() => {
    if (!cudaAutoRetry || cudaStatus.connected) return;
    let cancelled = false;
    let inFlight = false;

    const probeOnce = async () => {
      if (cancelled || inFlight) return;
      inFlight = true;
      const endpoint = solverSettingsRef.current.cudaEndpoint.trim();
      setCudaStatus((prev) => ({ ...prev, checking: true }));
      const res = await checkCudaBridgeServer(endpoint);
      inFlight = false;
      if (cancelled) return;
      setCudaStatus(res);
      if (res.connected) {
        setCudaAutoRetry(false);
        showNotice(
          'info',
          `Connected to local CUDA bridge (${res.gpuName || 'NVIDIA GPU'}${res.latencyMs ? ` · ${res.latencyMs} ms` : ''}).`
        );
      }
    };

    probeOnce();
    const timer = window.setInterval(probeOnce, 3000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [cudaAutoRetry, cudaStatus.connected, showNotice]);

  const handleDownloadCudaScript = useCallback(() => {
    const script = generateActionMeshServerScript();
    triggerDownload(new Blob([script], { type: 'text/x-python' }), 'actionrig_dual_bridge.py');
    showNotice(
      'info',
      'Downloaded actionrig_dual_bridge.py — run "python actionrig_dual_bridge.py" to host both Meta ActionMesh v2 and Google GNM v4.'
    );
  }, [showNotice]);

  const handleDownloadFullModel = useCallback(
    async (modelId: 'google-gnm-v4' | 'meta-actionmesh-v2') => {
      const label = modelId === 'google-gnm-v4' ? 'Google GNM v4' : 'Meta ActionMesh v2';

      // If local CUDA bridge is already connected, avoid re-downloading cached weights
      if (cudaStatus.connected) {
        const alreadyCached =
          modelId === 'google-gnm-v4'
            ? Boolean(cudaStatus.installedModels?.gnmV4)
            : Boolean(cudaStatus.installedModels?.actionMeshV2);
        if (alreadyCached) {
          const extra =
            modelId === 'meta-actionmesh-v2' && !cudaStatus.diagnostics?.actionMeshCudaOps
              ? ` ${cudaStatus.diagnostics?.actionMeshReason || 'Install CUDA C++ Build Tools to compile diso & gsplat.'}`
              : '';
          showNotice('info', `${label} weights are already cached locally — no re-download needed.${extra}`);
          return;
        }
        setDownloadingModelId(modelId);
        showNotice('info', `Downloading full ${label} weights into your local CUDA bridge...`);
        try {
          const res = await requestCudaModelDownload(solverSettings.cudaEndpoint, modelId);
          setCudaStatus((prev) => ({
            ...prev,
            installedModels: res.installedModels ?? prev.installedModels,
          }));
          showNotice(res.ok ? 'info' : 'error', res.message);
        } catch (err) {
          showNotice(
            'error',
            err instanceof Error
              ? `Could not download ${label}: ${err.message}`
              : `Could not download ${label} on local bridge.`
          );
        } finally {
          setDownloadingModelId(null);
        }
        return;
      }

      // Otherwise download the one-click self-installing model downloader + CUDA bridge script
      const filename =
        modelId === 'google-gnm-v4' ? 'install_google_gnm_v4.py' : 'install_meta_actionmesh_v2.py';
      const script = generateFullModelDownloaderScript(modelId);
      triggerDownload(new Blob([script], { type: 'text/x-python' }), filename);
      setSolverSettings((prev) => ({ ...prev, modelTier: 'cuda-full' }));
      showNotice(
        'info',
        `Downloaded ${filename} — run "python ${filename}" to automatically pull full ${label} weights and start your local CUDA bridge.`
      );
    },
    [
      cudaStatus.connected,
      cudaStatus.diagnostics?.actionMeshCudaOps,
      cudaStatus.diagnostics?.actionMeshReason,
      cudaStatus.installedModels?.actionMeshV2,
      cudaStatus.installedModels?.gnmV4,
      showNotice,
      solverSettings.cudaEndpoint,
    ]
  );

  const handleLoadMesh4dFile = useCallback(
    async (file: File) => {
      try {
        await viewportHandleRef.current?.loadMesh4dFile(file, file.name);
        setMesh4dVisible(true);
        setMesh4dSideBySide(true);
        setIsPlaying(false);
        showNotice('info', `Loaded 4D mesh preview: ${file.name}`);
      } catch (err) {
        showNotice(
          'error',
          err instanceof Error ? `Could not load 4D mesh: ${err.message}` : 'Could not load 4D mesh file.'
        );
      }
    },
    [showNotice]
  );

  const handleGenerateActionMesh4d = useCallback(async () => {
    if (!activeTake?.videoBlob) {
      showNotice('error', 'Load or record a video take first to generate an ActionMesh v2 4D mesh.');
      return;
    }
    setIsGenerating4d(true);
    showNotice('info', 'Running Meta ActionMesh v2 video_to_4d.py on your local GPU…');
    try {
      const glbBlob = await generateActionMesh4dGlb(solverSettings.cudaEndpoint, activeTake.videoBlob, true);
      await viewportHandleRef.current?.loadMesh4dFile(glbBlob, `${activeTake.name}_actionmesh4d.glb`);
      setMesh4dVisible(true);
      setMesh4dSideBySide(true);
      setIsPlaying(false);
      showNotice('info', 'Generated and loaded ActionMesh v2 4D mesh beside your rigged character.');
    } catch (err) {
      showNotice(
        'error',
        err instanceof Error ? err.message : 'ActionMesh v2 4D generation failed.'
      );
    } finally {
      setIsGenerating4d(false);
    }
  }, [activeTake, showNotice, solverSettings.cudaEndpoint]);

  const handleClearMesh4d = useCallback(() => {
    viewportHandleRef.current?.clearMesh4d();
    setMesh4dInfo(null);
  }, []);

  // ============================================================================
  // Rig Structure, Per-Bone Offsets & Still-Pose Calibration
  // ============================================================================

  const MIRROR_BONE_PAIR_MAP: Partial<Record<CanonicalBoneId, CanonicalBoneId>> = useMemo(
    () => ({
      leftShoulder: 'rightShoulder',
      rightShoulder: 'leftShoulder',
      leftUpperArm: 'rightUpperArm',
      rightUpperArm: 'leftUpperArm',
      leftLowerArm: 'rightLowerArm',
      rightLowerArm: 'leftLowerArm',
      leftHand: 'rightHand',
      rightHand: 'leftHand',
      leftUpperLeg: 'rightUpperLeg',
      rightUpperLeg: 'leftUpperLeg',
      leftLowerLeg: 'rightLowerLeg',
      rightLowerLeg: 'leftLowerLeg',
      leftFoot: 'rightFoot',
      rightFoot: 'leftFoot',
    }),
    []
  );

  const handleUpdateStructure = useCallback((patch: Partial<RigStructureOffsets>) => {
    setSolverSettings((prev) => ({
      ...prev,
      rigStructure: { ...prev.rigStructure, ...patch },
    }));
  }, []);

  const handleResetStructure = useCallback(() => {
    setSolverSettings((prev) => ({
      ...prev,
      rigStructure: { ...DEFAULT_RIG_STRUCTURE },
    }));
  }, []);

  const handleUpdateBoneOffset = useCallback(
    (boneId: CanonicalBoneId, patch: Partial<BoneOffsetConfig>, mirrorPair: boolean) => {
      setSolverSettings((prev) => {
        const nextOffsets = { ...prev.boneOffsets };
        const current = { ...DEFAULT_BONE_OFFSET, ...(nextOffsets[boneId] || {}) };
        nextOffsets[boneId] = { ...current, ...patch };

        if (mirrorPair) {
          const partner = MIRROR_BONE_PAIR_MAP[boneId];
          if (partner) {
            const partnerCurrent = { ...DEFAULT_BONE_OFFSET, ...(nextOffsets[partner] || {}) };
            const mirroredPatch: Partial<BoneOffsetConfig> = {};
            if (patch.pitchDeg !== undefined) mirroredPatch.pitchDeg = patch.pitchDeg;
            if (patch.yawDeg !== undefined) mirroredPatch.yawDeg = -patch.yawDeg;
            if (patch.rollDeg !== undefined) mirroredPatch.rollDeg = -patch.rollDeg;
            if (patch.gain !== undefined) mirroredPatch.gain = patch.gain;
            if (patch.locked !== undefined) mirroredPatch.locked = patch.locked;
            nextOffsets[partner] = { ...partnerCurrent, ...mirroredPatch };
          }
        }

        return { ...prev, boneOffsets: nextOffsets };
      });
    },
    [MIRROR_BONE_PAIR_MAP]
  );

  const handleResetBoneOffset = useCallback(
    (boneId: CanonicalBoneId, mirrorPair: boolean) => {
      setSolverSettings((prev) => {
        const nextOffsets = { ...prev.boneOffsets };
        delete nextOffsets[boneId];
        if (mirrorPair) {
          const partner = MIRROR_BONE_PAIR_MAP[boneId];
          if (partner) delete nextOffsets[partner];
        }
        return { ...prev, boneOffsets: nextOffsets };
      });
    },
    [MIRROR_BONE_PAIR_MAP]
  );

  const handleResetAllBones = useCallback(() => {
    setSolverSettings((prev) => ({
      ...prev,
      boneOffsets: {},
    }));
    showNotice('info', 'Reset all per-bone offsets to neutral.');
  }, [showNotice]);

  const handleCaptureStillPose = useCallback(() => {
    const solver = viewportHandleRef.current?.getSolver();
    if (!solver) return;

    const frame =
      isWebcamActive && liveFrameRef.current
        ? liveFrameRef.current
        : activeTake && activeTake.frames.length > 0
          ? sampleInterpolatedFrame(activeTake, currentTimeRef.current)
          : null;

    if (!frame) {
      showNotice('error', 'No active pose frame available to calibrate.');
      return;
    }

    const vid = monitorVideoRef.current;
    const aspect =
      vid && vid.videoWidth > 0 && vid.videoHeight > 0 ? vid.videoWidth / vid.videoHeight : 16 / 9;

    const t = Math.max(0, currentTimeRef.current);
    const mins = Math.floor(t / 60);
    const secs = Math.floor(t % 60);
    const frames = Math.floor((t % 1) * 30);
    const label = isWebcamActive
      ? 'Live Neutral'
      : `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}.${String(frames).padStart(2, '0')}`;

    const cal = solver.captureStillPoseCalibration(frame, solverSettingsRef.current, label, aspect);
    if (!cal) {
      showNotice('error', 'Could not detect a clear full-body pose in this frame for calibration.');
      return;
    }

    setSolverSettings((prev) => ({
      ...prev,
      stillPoseCalibration: cal,
      previewRestPose: false,
    }));
    viewportHandleRef.current?.resetAllFilters();
    showNotice(
      'info',
      `Calibrated still pose at ${label} (zeroed torso tilt, head center & floor baseline).`
    );
  }, [activeTake, isWebcamActive, showNotice]);

  const handleClearStillPose = useCallback(() => {
    setSolverSettings((prev) => ({
      ...prev,
      stillPoseCalibration: null,
    }));
    viewportHandleRef.current?.resetAllFilters();
    showNotice('info', 'Cleared still-pose calibration.');
  }, [showNotice]);

  const handleTogglePreviewRestPose = useCallback(() => {
    setSolverSettings((prev) => ({
      ...prev,
      previewRestPose: !prev.previewRestPose,
    }));
    viewportHandleRef.current?.resetAllFilters();
  }, []);

  // ============================================================================
  // Bake & Export (Animated GLB / BVH / Clip JSON)
  // ============================================================================

  const handleExportGlb = useCallback(async () => {
    const solver = viewportHandleRef.current?.getSolver();
    if (!solver || !activeTake) return;
    setIsExporting(true);
    try {
      const exportSettings: SolverSettings = { ...solverSettings, previewRestPose: false };
      await exportAnimatedGlb(solver, activeTake, exportSettings, exportClipName, exportFps);
      showNotice('info', `Exported animated character "${exportClipName}.glb" (${exportFps} FPS).`);
    } catch (err) {
      showNotice('error', err instanceof Error ? `GLB export error: ${err.message}` : 'Failed to export GLB.');
    } finally {
      setIsExporting(false);
    }
  }, [activeTake, exportClipName, exportFps, showNotice, solverSettings]);

  const handleExportBvh = useCallback(() => {
    const solver = viewportHandleRef.current?.getSolver();
    if (!solver || !activeTake) return;
    setIsExporting(true);
    try {
      const exportSettings: SolverSettings = { ...solverSettings, previewRestPose: false };
      exportMotionBvh(solver, activeTake, exportSettings, exportClipName, exportFps);
      showNotice('info', `Exported "${exportClipName}.bvh" ready for FBX/Blender/Maya retargeting.`);
    } catch (err) {
      showNotice('error', err instanceof Error ? `BVH export error: ${err.message}` : 'Failed to export BVH.');
    } finally {
      setIsExporting(false);
    }
  }, [activeTake, exportClipName, exportFps, showNotice, solverSettings]);

  const handleExportJson = useCallback(() => {
    const solver = viewportHandleRef.current?.getSolver();
    if (!solver || !activeTake) return;
    const exportSettings: SolverSettings = { ...solverSettings, previewRestPose: false };
    exportAnimationClipJson(solver, activeTake, exportSettings, exportClipName, exportFps);
    showNotice('info', `Exported Three.js AnimationClip "${exportClipName}.clip.json".`);
  }, [activeTake, exportClipName, exportFps, showNotice, solverSettings]);

  // Drag-and-drop GLB / FBX / Video directly onto stage
  const handleDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      setIsDraggingFile(false);
      const file = e.dataTransfer.files?.[0];
      if (!file) return;
      const ext = file.name.split('.').pop()?.toLowerCase() || '';
      if (ext === 'glb' || ext === 'gltf' || ext === 'fbx') {
        handleUploadRigFile(file);
      } else if (ext === 'mp4' || ext === 'webm' || ext === 'mov') {
        handleUploadVideoFile(file);
      } else {
        showNotice('error', 'Drop a rigged .glb/.fbx character or an .mp4/.webm/.mov acting video.');
      }
    },
    [handleUploadRigFile, handleUploadVideoFile, showNotice]
  );

  return (
    <main
      className="relative w-screen h-[100dvh] overflow-hidden bg-[#0b0d11] touch-none"
      onDragOver={(e) => {
        e.preventDefault();
        if (!isDraggingFile) setIsDraggingFile(true);
      }}
      onDragLeave={(e) => {
        if (e.currentTarget === e.target) setIsDraggingFile(false);
      }}
      onDrop={handleDrop}
    >
      {studioStopped && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-[#0b0d11]/95 backdrop-blur-sm px-6">
          <div className="max-w-sm text-center space-y-2">
            <h2 className="font-display text-lg font-semibold text-slate-100">ActionRig Studio stopped</h2>
            <p className="text-xs leading-relaxed text-slate-400">
              Both the local GPU bridge and app server have shut down cleanly. You can close this browser tab now.
            </p>
          </div>
        </div>
      )}

      {/* Full-Viewport Unobstructed 3D Stage */}
      <StageViewport
        activeTake={activeTake}
        compareTake={compareTake}
        compareMode={compareMode}
        mesh4dVisible={mesh4dVisible}
        mesh4dSideBySide={mesh4dSideBySide}
        isPlaying={isPlaying}
        isLooping={isLooping}
        playbackSpeed={playbackSpeed}
        currentTimeRef={currentTimeRef}
        masterVideoRef={monitorVideoRef}
        syncToVideo={monitorVisible && monitorMode === 'video' && Boolean(activeTake?.videoUrl)}
        liveFrameRef={liveFrameRef}
        activeFaceRef={activeFaceRef}
        compareDeltaCmRef={compareDeltaCmRef}
        isLiveTracking={isWebcamActive}
        solverSettings={solverSettings}
        showSkeleton={showSkeleton}
        xrayMesh={xrayMesh}
        cameraPreset={cameraPreset}
        cameraPresetTrigger={cameraPresetTrigger}
        onTimeUpdate={setCurrentTime}
        onPlaybackEnd={() => setIsPlaying(false)}
        onRigLoaded={(info, mapping) => {
          setRigInfo(info);
          setBoneMapping(mapping);
        }}
        onRigError={(msg) => showNotice('error', msg)}
        onMesh4dLoaded={setMesh4dInfo}
        viewportHandleRef={viewportHandleRef}
      />

      {/* Minimal Top-Left Brand + Quiet Unboxed Metadata (Zero Pills, Zero Pulsing Dots) */}
      <header
        className="pointer-events-none fixed top-0 left-4 right-4 sm:left-5 sm:right-5 z-20 flex items-start justify-between gap-4"
        style={{ paddingTop: 'calc(env(safe-area-inset-top, 0px) + 14px)' }}
      >
        <div className="pointer-events-auto flex flex-col gap-0.5">
          <h1 className="font-display text-base font-semibold tracking-tight text-slate-100 whitespace-nowrap">
            ActionRig Studio
          </h1>
          <div className="flex flex-wrap items-center gap-2 text-xs text-slate-400">
            <span>{rigInfo?.name || 'Studio Mannequin Rig'}</span>
            <span aria-hidden="true">·</span>
            <span className="font-mono-tabular">
              {rigInfo ? `${rigInfo.mappedCount} joints` : 'Calibrating'}
            </span>
            <span aria-hidden="true">·</span>
            <span className="truncate max-w-[300px]">
              {activeTake?.engineLabel ||
                (solverSettings.engine === 'google-gnm'
                  ? 'Google GNM + Face'
                  : solverSettings.engine === 'actionmesh-v2-cuda'
                    ? 'Meta ActionMesh v2'
                    : gpuCaps.rendererName)}
            </span>
            <span aria-hidden="true">·</span>
            <span
              className={`font-mono-tabular ${
                cudaStatus.connected &&
                (solverSettings.engine === 'actionmesh-v2-cuda' ||
                  (solverSettings.engine === 'google-gnm' && solverSettings.modelTier === 'cuda-full'))
                  ? 'text-emerald-400'
                  : solverSettings.modelTier === 'cuda-full'
                    ? 'text-amber-400'
                    : 'text-cyan-300'
              }`}
            >
              {cudaStatus.connected &&
              (solverSettings.engine === 'actionmesh-v2-cuda' ||
                (solverSettings.engine === 'google-gnm' && solverSettings.modelTier === 'cuda-full'))
                ? 'Local CUDA'
                : solverSettings.modelTier === 'lite'
                  ? 'Browser · Lite'
                  : solverSettings.modelTier === 'full'
                    ? 'Browser · Full'
                    : 'Browser · Heavy'}
            </span>
            {(isLocalHttp || cudaStatus.connected) && (
              <>
                <span aria-hidden="true">·</span>
                <LocalBridgeMenu
                  cudaStatus={cudaStatus}
                  endpoint={solverSettings.cudaEndpoint}
                  isLocalHttp={isLocalHttp}
                  isWaitingOnStartup={bridgeWaiting}
                  downloadingModelId={downloadingModelId}
                  onDownloadModel={handleDownloadFullModel}
                  onReconnect={handleTestCudaBridge}
                  onShutdownStudio={handleShutdownStudio}
                />
              </>
            )}
          </div>
        </div>

        {/* Transient Toast / Error Notice */}
        {notice && (
          <div
            role="status"
            className={`pointer-events-auto flex items-center gap-3 rounded-lg border px-3.5 py-2 text-xs shadow-lg max-w-md ${
              notice.kind === 'error'
                ? 'border-red-500/40 bg-[#1a1114] text-red-200'
                : 'border-slate-700 bg-[#0e1117] text-slate-200'
            }`}
          >
            <span>{notice.text}</span>
            <button
              type="button"
              onClick={() => setNotice(null)}
              className="text-slate-400 hover:text-white shrink-0"
            >
              Dismiss
            </button>
          </div>
        )}
      </header>

      {/* Contextual Dual-Engine Compare Bar (only surfaces when comparing or when a matching engine pair exists) */}
      <CompareBar
        activeTake={activeTake}
        compareTake={compareTake}
        takes={takes}
        compareMode={compareMode}
        compareDeltaCmRef={compareDeltaCmRef}
        hasMatchingEnginePair={hasMatchingEnginePair}
        onChangeCompareMode={(mode) => {
          setCompareMode(mode);
          viewportHandleRef.current?.resetAllFilters();
        }}
        onSelectCompareTake={(id) => {
          setCompareTakeId(id);
          viewportHandleRef.current?.resetAllFilters();
        }}
      />

      {/* Contextual Google GNM Face Monitor (only shown when facial capture is active) */}
      <FaceMonitor
        visible={
          Boolean(
            (isWebcamActive && solverSettings.captureFace) ||
              activeTake?.hasFaceCapture ||
              (compareMode !== 'off' && compareTake?.hasFaceCapture)
          )
        }
        engineLabel={
          isWebcamActive
            ? 'Google GNM Live'
            : activeTake?.hasFaceCapture
              ? activeTake.engineLabel || 'Google GNM'
              : compareTake?.engineLabel || 'Google GNM'
        }
        activeFaceRef={activeFaceRef}
        onFocusFaceCamera={() => {
          setCameraPreset('face');
          setCameraPresetTrigger((n) => n + 1);
        }}
      />

      {/* Dismissible Corner Acting Monitor (only shown during camera capture or video review) */}
      <ActingMonitor
        visible={monitorVisible}
        mode={monitorMode}
        videoRef={monitorVideoRef}
        videoUrl={activeTake?.videoUrl}
        overlayLandmarks={
          monitorMode === 'webcam'
            ? overlayLandmarks
            : activeTake
              ? activeTake.frames[
                  Math.min(
                    activeTake.frames.length - 1,
                    Math.max(0, Math.floor((currentTime / Math.max(0.01, activeTake.duration)) * (activeTake.frames.length - 1)))
                  )
                ]?.landmarks || null
              : null
        }
        mirror={monitorMode === 'webcam' ? true : solverSettings.mirror}
        isRecording={isRecording}
        countdown={countdown}
        recordingSeconds={recordingSeconds}
        isPlaying={isPlaying}
        isLooping={isLooping}
        playbackSpeed={playbackSpeed}
        currentTimeRef={currentTimeRef}
        seekVersion={seekVersion}
        onPlaybackEnd={() => setIsPlaying(false)}
        onClose={() => {
          if (isWebcamActive) stopWebcam();
          else setMonitorVisible(false);
        }}
      />

      {/* Drag-and-Drop Overlay */}
      {isDraggingFile && (
        <div className="pointer-events-none fixed inset-0 z-30 flex items-center justify-center bg-[#0b0d11]/85 border-2 border-dashed border-amber-500/70 m-4 rounded-2xl">
          <div className="text-center">
            <p className="font-display text-lg font-semibold text-white">Drop Rigged Character or Acting Video</p>
            <p className="mt-1 text-xs text-slate-300">
              Supports rigged .glb, .gltf, .fbx characters and .mp4, .webm, .mov acting videos
            </p>
          </div>
        </div>
      )}

      {/* Left & Right Bottom-Half Rig Calibration, Shape & Per-Bone Control Wings */}
      <RigControlWings
        visible={rigControlsVisible}
        rigInfo={rigInfo}
        solverSettings={solverSettings}
        boneMapping={boneMapping}
        canCaptureStillPose={Boolean((isWebcamActive && liveFrameRef.current) || (activeTake && activeTake.frames.length > 0))}
        onUpdateStructure={handleUpdateStructure}
        onResetStructure={handleResetStructure}
        onUpdateBoneOffset={handleUpdateBoneOffset}
        onResetBoneOffset={handleResetBoneOffset}
        onResetAllBones={handleResetAllBones}
        onCaptureStillPose={handleCaptureStillPose}
        onClearStillPose={handleClearStillPose}
        onTogglePreviewRestPose={handleTogglePreviewRestPose}
      />

      {/* Docked Controls Drawer stacked above the always-visible lean Timeline Controller */}
      <div
        className="fixed bottom-3 sm:bottom-4 inset-x-0 mx-auto z-20 flex flex-col"
        style={{
          width: 'min(780px, 95vw)',
          paddingBottom: 'env(safe-area-inset-bottom, 0px)',
        }}
      >
      <ControlDock
        collapsed={dockCollapsed}
        onToggleCollapsed={() => setDockCollapsed((c) => !c)}
        rigControlsVisible={rigControlsVisible}
        onToggleRigControls={() => setRigControlsVisible((v) => !v)}
        activeTab={activeTab}
        onTabChange={setActiveTab}
        takes={takes}
        activeTake={activeTake}
        onSelectTake={(id) => {
          setActiveTakeId(id);
          viewportHandleRef.current?.resetAllFilters();
          currentTimeRef.current = 0;
          setCurrentTime(0);
          setSeekVersion((v) => v + 1);
          setIsPlaying(false);
          const chosen = takes.find((t) => t.id === id);
          if (chosen?.videoUrl) {
            setMonitorMode('video');
            setMonitorVisible(true);
          } else {
            setMonitorVisible(false);
          }
        }}
        isWebcamActive={isWebcamActive}
        isRecording={isRecording}
        countdown={countdown}
        isProcessingVideo={isProcessingVideo}
        processingPct={processingPct}
        processingStatus={processingStatus}
        onStartWebcam={startWebcam}
        onStopWebcam={stopWebcam}
        onStartRecordTake={startRecordTake}
        onStopRecordTake={stopRecordTake}
        onUploadVideoFile={handleUploadVideoFile}
        onRunCompareEngine={handleRunCompareEngine}
        compareMode={compareMode}
        canCompare={takes.length >= 2 && !isWebcamActive}
        onToggleCompareMode={() => {
          setCompareMode((prev) => (prev === 'off' ? 'side-by-side' : 'off'));
          viewportHandleRef.current?.resetAllFilters();
        }}
        rigInfo={rigInfo}
        boneMapping={boneMapping}
        showSkeleton={showSkeleton}
        xrayMesh={xrayMesh}
        onUploadRigFile={handleUploadRigFile}
        onResetStudioRig={() => {
          viewportHandleRef.current?.resetToStudioRig();
          showNotice('info', 'Switched back to Studio Mannequin Rig.');
        }}
        onChangeBoneMapping={handleBoneMappingChange}
        onToggleSkeleton={() => setShowSkeleton((s) => !s)}
        onToggleXray={() => setXrayMesh((x) => !x)}
        onRecalibratePose={() => {
          viewportHandleRef.current?.recalibrateRestPose();
          showNotice('info', 'Recalibrated rest pose from bind skeleton.');
        }}
        cameraPreset={cameraPreset}
        onSelectCameraPreset={(preset) => {
          setCameraPreset(preset);
          setCameraPresetTrigger((n) => n + 1);
        }}
        gpuCaps={gpuCaps}
        solverSettings={solverSettings}
        onUpdateSolver={(patch) => {
          setSolverSettings((prev) => {
            const next = { ...prev, ...patch };
            if (patch.engine === 'actionmesh-v2-cuda' && !patch.modelTier) {
              next.modelTier = 'cuda-full';
            } else if (patch.engine === 'browser-gpu' && next.modelTier === 'cuda-full') {
              next.modelTier = 'heavy';
            }
            return next;
          });
          if (patch.captureFace && isWebcamActive) {
            getTracker().initializeFace().catch(() => {});
          }
          if (patch.modelTier && patch.modelTier !== 'cuda-full' && isWebcamActive) {
            getTracker()
              .initialize(undefined, patch.modelTier)
              .catch(() => {});
          }
        }}
        cudaStatus={cudaStatus}
        cudaAutoRetry={cudaAutoRetry}
        onToggleCudaAutoRetry={() => setCudaAutoRetry((v) => !v)}
        browserModelStatus={browserModelStatus}
        onPreloadBrowserModel={handlePreloadBrowserModel}
        onTestCudaBridge={handleTestCudaBridge}
        onDownloadCudaScript={handleDownloadCudaScript}
        downloadingModelId={downloadingModelId}
        onDownloadFullModel={handleDownloadFullModel}
        exportFps={exportFps}
        onChangeExportFps={setExportFps}
        exportClipName={exportClipName}
        onChangeExportClipName={setExportClipName}
        isExporting={isExporting}
        onExportGlb={handleExportGlb}
        onExportBvh={handleExportBvh}
        onExportJson={handleExportJson}
        uploadedAssets={uploadedAssets}
        activeCharacterAssetId={rigInfo?.format !== 'procedural' ? rigInfo?.id || null : null}
        onLoadStoredAsset={handleLoadStoredAsset}
        onDeleteUploadedAsset={handleDeleteUploadedAsset}
        onPurgeAllAssets={handlePurgeAllAssets}
        mesh4dInfo={mesh4dInfo}
        mesh4dVisible={mesh4dVisible}
        mesh4dSideBySide={mesh4dSideBySide}
        isGenerating4d={isGenerating4d}
        onLoadMesh4dFile={handleLoadMesh4dFile}
        onGenerateActionMesh4d={handleGenerateActionMesh4d}
        onToggleMesh4dVisible={() => setMesh4dVisible((v) => !v)}
        onToggleMesh4dSideBySide={() => setMesh4dSideBySide((s) => !s)}
        onClearMesh4d={handleClearMesh4d}
      />

      <TimelineTransport
        activeTake={activeTake}
        isWebcamActive={isWebcamActive}
        isPlaying={isPlaying}
        onTogglePlay={() => setIsPlaying((p) => !p)}
        isLooping={isLooping}
        onToggleLoop={() => setIsLooping((l) => !l)}
        playbackSpeed={playbackSpeed}
        onChangeSpeed={setPlaybackSpeed}
        currentTime={currentTime}
        onSeek={(t) => {
          if (Math.abs(currentTimeRef.current - t) > 0.25) {
            viewportHandleRef.current?.resetAllFilters();
          }
          currentTimeRef.current = t;
          setCurrentTime(t);
          setSeekVersion((v) => v + 1);
        }}
        attachedBelowDrawer={!dockCollapsed}
      />
      </div>
    </main>
  );
}
