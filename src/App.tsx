import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { StageViewport, type StageViewportHandle } from './components/StageViewport';
import { ActingMonitor } from './components/ActingMonitor';
import { ControlDock, type DockTab } from './components/ControlDock';
import { createPresetActingTakes } from './engine/presetTakes';
import { detectWebGlCapabilities, probeWebGpuAdapter } from './engine/gpuDetect';
import {
  applyTemporalConsistencyPass,
  checkCudaBridgeServer,
  generateActionMeshServerScript,
  GpuPoseTracker,
  reconstructVideoWithActionMeshCuda,
} from './engine/poseTracker';
import {
  exportAnimatedGlb,
  exportAnimationClipJson,
  exportMotionBvh,
  triggerDownload,
} from './engine/animationExporter';
import type {
  BoneMapping,
  CameraPreset,
  CanonicalBoneId,
  CudaServerStatus,
  GpuCapabilities,
  MotionFrame,
  MotionTake,
  PoseLandmark3D,
  RigInfo,
  SolverSettings,
} from './types/mocap';

export default function App() {
  // Preset takes ready immediately on launch
  const initialTakes = useMemo(() => createPresetActingTakes(), []);
  const [takes, setTakes] = useState<MotionTake[]>(initialTakes);
  const [activeTakeId, setActiveTakeId] = useState<string>(initialTakes[0].id);

  // Playback state
  const [isPlaying, setIsPlaying] = useState(true);
  const [isLooping, setIsLooping] = useState(true);
  const [playbackSpeed, setPlaybackSpeed] = useState(1);
  const [currentTime, setCurrentTime] = useState(0);
  const currentTimeRef = useRef(0);

  // Dock & Viewport Controls
  const [dockCollapsed, setDockCollapsed] = useState(false);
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

  // GPU & Solver State
  const [gpuCaps, setGpuCaps] = useState<GpuCapabilities>(() => detectWebGlCapabilities());
  const [solverSettings, setSolverSettings] = useState<SolverSettings>({
    engine: 'browser-gpu',
    cudaEndpoint: 'http://127.0.0.1:8765',
    smoothing: 0.45,
    footLock: true,
    rootMotionScale: 0.85,
    armOffsetDeg: 0,
    mirror: false,
    restPoseMode: 'auto',
    temporalConsistency: 0.75,
  });
  const [cudaStatus, setCudaStatus] = useState<CudaServerStatus>({
    connected: false,
    checking: false,
    gpuName: null,
    vramGb: null,
    modelLoaded: null,
    error: null,
  });

  // Webcam & Video Capture State
  const poseTrackerRef = useRef<GpuPoseTracker | null>(null);
  const monitorVideoRef = useRef<HTMLVideoElement | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const recordedChunksRef = useRef<Blob[]>([]);
  const liveRecordedFramesRef = useRef<MotionFrame[]>([]);
  const liveLandmarksRef = useRef<PoseLandmark3D[] | null>(null);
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

  const showNotice = useCallback((kind: 'info' | 'error', text: string) => {
    setNotice({ kind, text });
  }, []);

  // Auto-dismiss transient info notices
  useEffect(() => {
    if (!notice || notice.kind === 'error') return;
    const t = window.setTimeout(() => setNotice(null), 4200);
    return () => window.clearTimeout(t);
  }, [notice]);

  // Probe WebGPU adapter once on mount
  useEffect(() => {
    probeWebGpuAdapter().then(setGpuCaps);
    return () => {
      poseTrackerRef.current?.dispose();
    };
  }, []);

  // Keyboard shortcuts (H = toggle HUD, Space = Play/Pause)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
      if (e.key === 'h' || e.key === 'H') {
        setDockCollapsed((c) => !c);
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
      poseTrackerRef.current = new GpuPoseTracker();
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
    liveLandmarksRef.current = null;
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
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } },
        audio: false,
      });
      mediaStreamRef.current = stream;

      const tracker = getTracker();
      await tracker.initialize((msg) => {
        setProcessingPct(60);
        setProcessingStatus(msg);
      });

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
            const frame = tracker.detectVideoFrame(videoEl, now);
            if (frame) {
              liveLandmarksRef.current = frame.worldLandmarks;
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
          const mimeType = MediaRecorder.isTypeSupported('video/webm;codecs=vp9')
            ? 'video/webm;codecs=vp9'
            : 'video/webm';
          const recorder = new MediaRecorder(mediaStreamRef.current!, { mimeType });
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

    // If user selected ActionMesh v2 CUDA and server is connected, process via CUDA automatically!
    if (solverSettings.engine === 'actionmesh-v2-cuda' && cudaStatus.connected && recordedBlob) {
      try {
        setIsProcessingVideo(true);
        const cudaTake = await reconstructVideoWithActionMeshCuda(
          solverSettings.cudaEndpoint,
          recordedBlob,
          takeName,
          30,
          (pct, msg) => {
            setProcessingPct(pct);
            setProcessingStatus(msg);
          }
        );
        setIsProcessingVideo(false);
        setTakes((prev) => [cudaTake, ...prev]);
        setActiveTakeId(cudaTake.id);
        setExportClipName(cudaTake.name.replace(/\s+/g, '_'));
        currentTimeRef.current = 0;
        setCurrentTime(0);
        setIsPlaying(true);
        showNotice('info', `Converted "${cudaTake.name}" via local NVIDIA CUDA ActionMesh v2.`);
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

    const smoothed = applyTemporalConsistencyPass(capturedFrames, 2);
    const duration = Math.max(0.2, smoothed[smoothed.length - 1].time);
    const newTake: MotionTake = {
      id: `take-${Date.now()}`,
      name: takeName,
      duration,
      fps: Math.round(smoothed.length / duration) || 30,
      frames: smoothed,
      source: 'browser-gpu',
      createdAt: Date.now(),
      videoUrl: recordedUrl,
      videoBlob: recordedBlob,
    };

    setTakes((prev) => [newTake, ...prev]);
    setActiveTakeId(newTake.id);
    setExportClipName(`ActingTake_${String(takeNumber).padStart(2, '0')}`);
    currentTimeRef.current = 0;
    setCurrentTime(0);
    setIsPlaying(true);
    if (recordedUrl) {
      setMonitorMode('video');
      setMonitorVisible(true);
    }
    showNotice('info', `Captured ${smoothed.length} GPU-tracked 3D frames (${duration.toFixed(1)}s) and retargeted to active rig.`);
  }, [countdown, cudaStatus.connected, showNotice, solverSettings.cudaEndpoint, solverSettings.engine, stopWebcam, takes]);

  // ============================================================================
  // Upload Acting Video File (MP4 / WebM / MOV)
  // ============================================================================

  const handleUploadVideoFile = useCallback(
    async (file: File) => {
      stopWebcam();
      setNotice(null);
      setIsProcessingVideo(true);
      setProcessingPct(5);
      setProcessingStatus(`Preparing "${file.name}"...`);

      const baseName = file.name.replace(/\.[^.]+$/, '');
      const videoUrl = URL.createObjectURL(file);

      try {
        let take: MotionTake;
        if (solverSettings.engine === 'actionmesh-v2-cuda' && cudaStatus.connected) {
          take = await reconstructVideoWithActionMeshCuda(
            solverSettings.cudaEndpoint,
            file,
            baseName,
            30,
            (pct, msg) => {
              setProcessingPct(pct);
              setProcessingStatus(msg);
            }
          );
        } else {
          const tracker = getTracker();
          take = await tracker.extractTakeFromVideo(
            videoUrl,
            file,
            baseName,
            30,
            2,
            (pct, msg) => {
              setProcessingPct(pct);
              setProcessingStatus(msg);
            }
          );
        }

        setTakes((prev) => [take, ...prev]);
        setActiveTakeId(take.id);
        setExportClipName(baseName.replace(/\s+/g, '_'));
        currentTimeRef.current = 0;
        setCurrentTime(0);
        setIsPlaying(true);
        setMonitorMode('video');
        setMonitorVisible(true);
        showNotice('info', `Extracted ${take.frames.length} 3D frames from "${file.name}".`);
      } catch (err) {
        showNotice('error', err instanceof Error ? err.message : 'Failed to extract motion from video.');
      } finally {
        setIsProcessingVideo(false);
      }
    },
    [cudaStatus.connected, getTracker, showNotice, solverSettings.cudaEndpoint, solverSettings.engine, stopWebcam]
  );

  const handleReprocessWithCuda = useCallback(async () => {
    if (!activeTake?.videoBlob) return;
    setIsProcessingVideo(true);
    setProcessingPct(10);
    setProcessingStatus('Sending take to local NVIDIA CUDA ActionMesh v2...');
    try {
      const cudaTake = await reconstructVideoWithActionMeshCuda(
        solverSettings.cudaEndpoint,
        activeTake.videoBlob,
        activeTake.name.replace(/\s*\(ActionMesh v2\)$/, ''),
        30,
        (pct, msg) => {
          setProcessingPct(pct);
          setProcessingStatus(msg);
        }
      );
      setTakes((prev) => [cudaTake, ...prev]);
      setActiveTakeId(cudaTake.id);
      currentTimeRef.current = 0;
      setCurrentTime(0);
      setIsPlaying(true);
      showNotice('info', `Refined "${cudaTake.name}" using local NVIDIA CUDA ActionMesh v2.`);
    } catch (err) {
      showNotice('error', err instanceof Error ? err.message : 'Failed to refine via CUDA bridge.');
    } finally {
      setIsProcessingVideo(false);
    }
  }, [activeTake, showNotice, solverSettings.cudaEndpoint]);

  // ============================================================================
  // Rigged GLB / FBX Character Loading & Bone Remapping
  // ============================================================================

  const handleUploadRigFile = useCallback(
    async (file: File) => {
      if (!viewportHandleRef.current) return;
      setNotice(null);
      try {
        await viewportHandleRef.current.loadRigFile(file);
        showNotice('info', `Loaded rigged character "${file.name}" and auto-mapped skeleton.`);
      } catch (err) {
        showNotice(
          'error',
          err instanceof Error ? err.message : `Could not load "${file.name}". Ensure it is a valid rigged GLB or FBX.`
        );
      }
    },
    [showNotice]
  );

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

  const handleTestCudaBridge = useCallback(async () => {
    setCudaStatus((prev) => ({ ...prev, checking: true, error: null }));
    const res = await checkCudaBridgeServer(solverSettings.cudaEndpoint);
    setCudaStatus(res);
  }, [solverSettings.cudaEndpoint]);

  const handleDownloadCudaScript = useCallback(() => {
    const script = generateActionMeshServerScript();
    triggerDownload(new Blob([script], { type: 'text/x-python' }), 'actionmesh_v2_server.py');
    showNotice('info', 'Downloaded actionmesh_v2_server.py — run it locally on your NVIDIA RTX laptop.');
  }, [showNotice]);

  // ============================================================================
  // Bake & Export (Animated GLB / BVH / Clip JSON)
  // ============================================================================

  const handleExportGlb = useCallback(async () => {
    const solver = viewportHandleRef.current?.getSolver();
    if (!solver || !activeTake) return;
    setIsExporting(true);
    try {
      await exportAnimatedGlb(solver, activeTake, solverSettings, exportClipName, exportFps);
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
      exportMotionBvh(solver, activeTake, solverSettings, exportClipName, exportFps);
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
    exportAnimationClipJson(solver, activeTake, solverSettings, exportClipName, exportFps);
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
      className="relative w-screen h-screen overflow-hidden bg-[#0b0d11]"
      onDragOver={(e) => {
        e.preventDefault();
        if (!isDraggingFile) setIsDraggingFile(true);
      }}
      onDragLeave={(e) => {
        if (e.currentTarget === e.target) setIsDraggingFile(false);
      }}
      onDrop={handleDrop}
    >
      {/* Full-Viewport Unobstructed 3D Stage */}
      <StageViewport
        activeTake={activeTake}
        isPlaying={isPlaying}
        isLooping={isLooping}
        playbackSpeed={playbackSpeed}
        currentTimeRef={currentTimeRef}
        liveLandmarksRef={liveLandmarksRef}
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
        viewportHandleRef={viewportHandleRef}
      />

      {/* Minimal Top-Left Brand + Quiet Unboxed Metadata (Zero Pills, Zero Pulsing Dots) */}
      <header className="pointer-events-none fixed top-4 left-5 right-5 z-20 flex items-center justify-between gap-6">
        <div className="pointer-events-auto flex flex-col gap-0.5">
          <h1 className="font-display text-base font-semibold tracking-tight text-slate-100 whitespace-nowrap">
            ActionRig Studio
          </h1>
          <div className="flex flex-wrap items-center gap-2 text-xs text-slate-400">
            <span>{rigInfo?.name || 'Studio Mannequin Rig'}</span>
            <span aria-hidden="true">·</span>
            <span className="font-mono-tabular">
              {rigInfo ? `${rigInfo.mappedCount} joints retargeted` : 'Calibrating'}
            </span>
            <span aria-hidden="true">·</span>
            <span className="truncate max-w-[260px]">
              {cudaStatus.connected && solverSettings.engine === 'actionmesh-v2-cuda'
                ? `${cudaStatus.gpuName} · ActionMesh v2`
                : gpuCaps.rendererName}
            </span>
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

      {/* Unified Collapsible Bottom Control Dock */}
      <ControlDock
        collapsed={dockCollapsed}
        onToggleCollapsed={() => setDockCollapsed((c) => !c)}
        activeTab={activeTab}
        onTabChange={setActiveTab}
        takes={takes}
        activeTake={activeTake}
        onSelectTake={(id) => {
          setActiveTakeId(id);
          currentTimeRef.current = 0;
          setCurrentTime(0);
          setIsPlaying(true);
          const chosen = takes.find((t) => t.id === id);
          if (chosen?.videoUrl) {
            setMonitorMode('video');
            setMonitorVisible(true);
          } else {
            setMonitorVisible(false);
          }
        }}
        isPlaying={isPlaying}
        onTogglePlay={() => setIsPlaying((p) => !p)}
        isLooping={isLooping}
        onToggleLoop={() => setIsLooping((l) => !l)}
        playbackSpeed={playbackSpeed}
        onChangeSpeed={setPlaybackSpeed}
        currentTime={currentTime}
        onSeek={(t) => {
          currentTimeRef.current = t;
          setCurrentTime(t);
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
        onReprocessWithActionMeshCuda={handleReprocessWithCuda}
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
        onUpdateSolver={(patch) => setSolverSettings((prev) => ({ ...prev, ...patch }))}
        cudaStatus={cudaStatus}
        onTestCudaBridge={handleTestCudaBridge}
        onDownloadCudaScript={handleDownloadCudaScript}
        exportFps={exportFps}
        onChangeExportFps={setExportFps}
        exportClipName={exportClipName}
        onChangeExportClipName={setExportClipName}
        isExporting={isExporting}
        onExportGlb={handleExportGlb}
        onExportBvh={handleExportBvh}
        onExportJson={handleExportJson}
      />
    </main>
  );
}
