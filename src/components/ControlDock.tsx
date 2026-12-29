import { useRef, useState } from 'react';
import {
  AlertCircle,
  Box,
  Camera,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  CircleDashed,
  Columns2,
  Copy,
  Cpu,
  Download,
  ExternalLink,
  Eye,
  Film,
  FolderOpen,
  Loader2,
  RefreshCw,
  RotateCcw,
  Sliders,
  Smile,
  Square,
  Trash2,
  Upload,
  User,
  Video,
} from 'lucide-react';
import { formatBytes } from '../engine/assetStorage';
import {
  CANONICAL_BONE_LIST,
  type BoneMapping,
  type BrowserModelRuntimeStatus,
  type CameraPreset,
  type CanonicalBoneId,
  type CompareMode,
  type CudaServerStatus,
  type GpuCapabilities,
  type ModelQualityTier,
  type MotionTake,
  type RigInfo,
  type SolverEngineMode,
  type SolverSettings,
  type UploadedAssetMeta,
} from '../types/mocap';

export type DockTab = 'capture' | 'character' | 'mesh4d' | 'files' | 'solver' | 'export';

interface ControlDockProps {
  collapsed: boolean;
  onToggleCollapsed: () => void;
  rigControlsVisible: boolean;
  onToggleRigControls: () => void;
  activeTab: DockTab;
  onTabChange: (tab: DockTab) => void;

  // Takes
  takes: MotionTake[];
  activeTake: MotionTake | null;
  onSelectTake: (id: string) => void;

  // Capture & Webcam / Video
  isWebcamActive: boolean;
  isRecording: boolean;
  countdown: number | null;
  isProcessingVideo: boolean;
  processingPct: number;
  processingStatus: string;
  onStartWebcam: () => void;
  onStopWebcam: () => void;
  onStartRecordTake: () => void;
  onStopRecordTake: () => void;
  onUploadVideoFile: (file: File) => void;
  onRunCompareEngine: (targetEngine: SolverEngineMode) => void;
  compareMode: CompareMode;
  canCompare: boolean;
  onToggleCompareMode: () => void;

  // Character Rig
  rigInfo: RigInfo | null;
  boneMapping: BoneMapping;
  showSkeleton: boolean;
  xrayMesh: boolean;
  onUploadRigFile: (file: File) => void;
  onResetStudioRig: () => void;
  onChangeBoneMapping: (boneId: CanonicalBoneId, rigBoneName: string) => void;
  onToggleSkeleton: () => void;
  onToggleXray: () => void;
  onRecalibratePose: () => void;

  // Camera
  cameraPreset: CameraPreset;
  onSelectCameraPreset: (preset: CameraPreset) => void;

  // Solver & GPU / CUDA Bridge
  gpuCaps: GpuCapabilities;
  solverSettings: SolverSettings;
  onUpdateSolver: (patch: Partial<SolverSettings>) => void;
  cudaStatus: CudaServerStatus;
  cudaAutoRetry: boolean;
  onToggleCudaAutoRetry: () => void;
  browserModelStatus: BrowserModelRuntimeStatus;
  onPreloadBrowserModel: () => void;
  onTestCudaBridge: () => void;
  onDownloadCudaScript: () => void;
  downloadingModelId: 'google-gnm-v4' | 'meta-actionmesh-v2' | null;
  onDownloadFullModel: (modelId: 'google-gnm-v4' | 'meta-actionmesh-v2') => void;

  // Export
  exportFps: 30 | 60;
  onChangeExportFps: (fps: 30 | 60) => void;
  exportClipName: string;
  onChangeExportClipName: (name: string) => void;
  isExporting: boolean;
  onExportGlb: () => void;
  onExportBvh: () => void;
  onExportJson: () => void;

  // Uploaded Files (Buffer & Storage)
  uploadedAssets: UploadedAssetMeta[];
  activeCharacterAssetId: string | null;
  onLoadStoredAsset: (assetId: string) => void;
  onDeleteUploadedAsset: (assetId: string) => void;
  onPurgeAllAssets: () => void;

  // ActionMesh v2 4D Mesh Preview
  mesh4dInfo: { name: string; duration: number; clipCount: number } | null;
  mesh4dVisible: boolean;
  mesh4dSideBySide: boolean;
  isGenerating4d: boolean;
  onLoadMesh4dFile: (file: File) => void;
  onGenerateActionMesh4d: () => void;
  onToggleMesh4dVisible: () => void;
  onToggleMesh4dSideBySide: () => void;
  onClearMesh4d: () => void;
}

export function ControlDock(props: ControlDockProps) {
  const {
    collapsed,
    onToggleCollapsed,
    rigControlsVisible,
    onToggleRigControls,
    activeTab,
    onTabChange,
    takes,
    activeTake,
    onSelectTake,
    isWebcamActive,
    isRecording,
    countdown,
    isProcessingVideo,
    processingPct,
    processingStatus,
    onStartWebcam,
    onStopWebcam,
    onStartRecordTake,
    onStopRecordTake,
    onUploadVideoFile,
    onRunCompareEngine,
    compareMode,
    canCompare,
    onToggleCompareMode,
    rigInfo,
    boneMapping,
    showSkeleton,
    xrayMesh,
    onUploadRigFile,
    onResetStudioRig,
    onChangeBoneMapping,
    onToggleSkeleton,
    onToggleXray,
    onRecalibratePose,
    cameraPreset,
    onSelectCameraPreset,
    gpuCaps,
    solverSettings,
    onUpdateSolver,
    cudaStatus,
    cudaAutoRetry,
    onToggleCudaAutoRetry,
    browserModelStatus,
    onPreloadBrowserModel,
    onTestCudaBridge,
    onDownloadCudaScript,
    downloadingModelId,
    onDownloadFullModel,
    exportFps,
    onChangeExportFps,
    exportClipName,
    onChangeExportClipName,
    isExporting,
    onExportGlb,
    onExportBvh,
    onExportJson,
    uploadedAssets,
    activeCharacterAssetId,
    onLoadStoredAsset,
    onDeleteUploadedAsset,
    onPurgeAllAssets,
    mesh4dInfo,
    mesh4dVisible,
    mesh4dSideBySide,
    isGenerating4d,
    onLoadMesh4dFile,
    onGenerateActionMesh4d,
    onToggleMesh4dVisible,
    onToggleMesh4dSideBySide,
    onClearMesh4d,
  } = props;

  const videoInputRef = useRef<HTMLInputElement | null>(null);
  const rigInputRef = useRef<HTMLInputElement | null>(null);
  const mesh4dInputRef = useRef<HTMLInputElement | null>(null);
  const [showBoneMapper, setShowBoneMapper] = useState(false);
  const [showCudaSetup, setShowCudaSetup] = useState(false);
  const [copiedCmd, setCopiedCmd] = useState(false);
  const [copiedTunnel, setCopiedTunnel] = useState(false);
  const [confirmPurge, setConfirmPurge] = useState(false);

  const totalBytes = uploadedAssets.reduce((sum, a) => sum + a.sizeBytes, 0);
  const activeTakeAssetId = activeTake?.assetId || null;

  const isRunningLocalCuda =
    cudaStatus.connected &&
    (solverSettings.engine === 'actionmesh-v2-cuda' ||
      (solverSettings.engine === 'google-gnm' && solverSettings.modelTier === 'cuda-full'));

  const selectedBrowserTier: 'lite' | 'full' | 'heavy' =
    solverSettings.modelTier === 'cuda-full' ? 'heavy' : solverSettings.modelTier;

  const formatTierShort = (t: 'lite' | 'full' | 'heavy') =>
    t === 'lite' ? 'Lite (5 MB)' : t === 'full' ? 'Full (9 MB)' : 'Heavy (30 MB)';

  const formatCheckedClock = (ts?: number | null) => {
    if (!ts) return '';
    return new Date(ts).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
  };

  const wantFaceModel = solverSettings.engine === 'google-gnm' && solverSettings.captureFace;
  const isSelectedBrowserLoaded =
    browserModelStatus.poseState === 'loaded' &&
    browserModelStatus.loadedPoseTier === selectedBrowserTier &&
    (!wantFaceModel || browserModelStatus.faceState === 'loaded');
  const isBrowserLoading =
    browserModelStatus.poseState === 'loading' || browserModelStatus.faceState === 'loading';
  const showCudaPanel =
    showCudaSetup ||
    solverSettings.engine === 'actionmesh-v2-cuda' ||
    solverSettings.modelTier === 'cuda-full' ||
    cudaStatus.connected;

  const isEmbeddedIframe = (() => {
    try {
      return typeof window !== 'undefined' && window.self !== window.top;
    } catch {
      return true;
    }
  })();
  const isLoopbackEndpoint = /^http:\/\/(127\.0\.0\.1|localhost)(:\d+)?(\/|$)/i.test(
    solverSettings.cudaEndpoint.trim()
  );
  const safeAppTabHref =
    typeof window !== 'undefined' &&
    (window.location.protocol === 'https:' || window.location.protocol === 'http:')
      ? window.location.href
      : null;

  const safeHealthHref = (() => {
    try {
      const parsed = new URL(solverSettings.cudaEndpoint.trim());
      if (parsed.protocol === 'http:' || parsed.protocol === 'https:') {
        return `${parsed.origin}${parsed.pathname.replace(/\/+$/, '')}/health`;
      }
    } catch {
      // ignore invalid URL
    }
    return null;
  })();

  const activeTierTag = isRunningLocalCuda
    ? solverSettings.engine === 'actionmesh-v2-cuda'
      ? 'Local CUDA · ActionMesh v2'
      : 'Local CUDA · GNM v4'
    : solverSettings.modelTier === 'cuda-full'
      ? 'CUDA Offline · Browser Heavy'
      : isBrowserLoading
        ? `Loading · ${selectedBrowserTier === 'lite' ? 'Lite' : selectedBrowserTier === 'full' ? 'Full' : 'Heavy'}...`
        : isSelectedBrowserLoaded
          ? `Loaded · ${selectedBrowserTier === 'lite' ? 'Lite' : selectedBrowserTier === 'full' ? 'Full' : 'Heavy'}`
          : `Standby · ${selectedBrowserTier === 'lite' ? 'Lite' : selectedBrowserTier === 'full' ? 'Full' : 'Heavy'}`;

  return (
    <div className="w-full">
      {/* Hidden File Inputs */}
      <input
        ref={videoInputRef}
        type="file"
        accept="video/mp4,video/webm,video/quicktime,.mp4,.webm,.mov"
        className="hidden"
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) onUploadVideoFile(file);
          e.target.value = '';
        }}
      />
      <input
        ref={rigInputRef}
        type="file"
        accept=".glb,.gltf,.fbx"
        className="hidden"
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) onUploadRigFile(file);
          e.target.value = '';
        }}
      />
      <input
        ref={mesh4dInputRef}
        type="file"
        accept=".glb,.gltf"
        className="hidden"
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) onLoadMesh4dFile(file);
          e.target.value = '';
        }}
      />

      {/* Collapse / Expand & Rig Wings Handles */}
      <div className="flex justify-center gap-1.5">
        <button
          type="button"
          onClick={onToggleCollapsed}
          className="flex items-center gap-1.5 rounded-t-lg border border-b-0 border-slate-800 bg-[#0e1117] px-3.5 py-1.5 text-xs font-medium text-slate-300 hover:text-white transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-amber-500"
        >
          {collapsed ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
          <span>{collapsed ? 'Show Controls' : 'Hide Controls'}</span>
          <span className="text-slate-500 font-mono-tabular">(H)</span>
        </button>
        <button
          type="button"
          onClick={onToggleRigControls}
          className={`flex items-center gap-1.5 rounded-t-lg border border-b-0 px-3.5 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-amber-500 ${
            rigControlsVisible
              ? 'border-amber-500/40 bg-[#151821] text-amber-300 hover:text-amber-200'
              : 'border-slate-800 bg-[#0e1117] text-slate-400 hover:text-white'
          }`}
        >
          <Sliders className="w-3.5 h-3.5" />
          <span>{rigControlsVisible ? 'Hide Rig Wings' : 'Rig Controls'}</span>
          <span className="text-slate-500 font-mono-tabular">(B)</span>
        </button>
      </div>

      {/* Unified Studio Dock Panel (Solid dark surface, NO backdrop-filter over WebGL) */}
      {!collapsed && (
      <div className="rounded-t-xl border border-b-0 border-slate-800 bg-[#0e1117] shadow-2xl overflow-hidden">
        {/* Top Row: Workflow Tabs + Compact Camera Angles */}
        <div className="flex flex-wrap items-center justify-between gap-2 sm:gap-3 border-b border-slate-800/90 px-3 sm:px-4 py-2">
          <div className="studio-scroll flex items-center gap-1 rounded-lg bg-[#151a23] p-1 overflow-x-auto max-w-full">
            {(
              [
                { id: 'capture', label: 'Capture & Video', icon: Video },
                { id: 'character', label: 'Rigged Character', icon: User },
                { id: 'mesh4d', label: mesh4dInfo ? '4D Mesh •' : '4D Mesh', icon: Box },
                {
                  id: 'files',
                  label: uploadedAssets.length > 0 ? `Files (${uploadedAssets.length})` : 'Files',
                  icon: FolderOpen,
                },
                { id: 'solver', label: 'Engines & Solver', icon: Cpu },
                { id: 'export', label: 'Bake & Export', icon: Download },
              ] as const
            ).map(({ id, label, icon: Icon }) => (
              <button
                key={id}
                type="button"
                onClick={() => onTabChange(id)}
                className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-amber-500 ${
                  activeTab === id
                    ? 'bg-[#222938] text-white shadow-sm'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                <span>{label}</span>
              </button>
            ))}
          </div>

          {/* Camera Viewpoint Switcher */}
          <div className="flex items-center gap-1.5 text-xs">
            <span className="text-slate-500 hidden sm:inline">View</span>
            {(
              [
                { id: 'three-quarter', label: '3/4' },
                { id: 'front', label: 'Front' },
                { id: 'side', label: 'Side' },
                { id: 'upper-body', label: 'Upper' },
                { id: 'face', label: 'Face' },
              ] as const
            ).map((v) => (
              <button
                key={v.id}
                type="button"
                onClick={() => onSelectCameraPreset(v.id)}
                className={`rounded px-2 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                  cameraPreset === v.id
                    ? 'bg-amber-500/15 text-amber-400'
                    : 'text-slate-400 hover:bg-slate-800 hover:text-slate-200'
                }`}
              >
                {v.label}
              </button>
            ))}
          </div>
        </div>

        {/* Active Tab Body */}
        <div className="studio-scroll px-3 sm:px-4 py-3 max-h-[38dvh] sm:max-h-none overflow-y-auto">
          {/* TAB 1: CAPTURE & VIDEO */}
          {activeTab === 'capture' && (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex flex-wrap items-center gap-2">
                  {!isWebcamActive ? (
                    <button
                      type="button"
                      onClick={onStartWebcam}
                      disabled={isProcessingVideo}
                      className="flex items-center gap-2 rounded-lg bg-amber-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-amber-400 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
                    >
                      <Camera className="w-3.5 h-3.5" />
                      <span>Open Camera</span>
                    </button>
                  ) : !isRecording && countdown === null ? (
                    <>
                      <button
                        type="button"
                        onClick={onStartRecordTake}
                        className="flex items-center gap-2 rounded-lg bg-red-600 px-4 py-2 text-xs font-semibold text-white hover:bg-red-500 transition-colors whitespace-nowrap shrink-0"
                      >
                        <Video className="w-3.5 h-3.5" />
                        <span>Record Acting (3s)</span>
                      </button>
                      <button
                        type="button"
                        onClick={onStopWebcam}
                        className="rounded-lg border border-slate-700 bg-[#151a23] px-3 py-2 text-xs font-medium text-slate-300 hover:text-white transition-colors whitespace-nowrap shrink-0"
                      >
                        Stop Camera
                      </button>
                    </>
                  ) : (
                    <button
                      type="button"
                      onClick={onStopRecordTake}
                      className="flex items-center gap-2 rounded-lg bg-red-600 px-4 py-2 text-xs font-semibold text-white hover:bg-red-500 transition-colors whitespace-nowrap shrink-0"
                    >
                      <Square className="w-3.5 h-3.5 fill-current" />
                      <span>{countdown !== null ? `Starting in ${countdown}...` : 'Stop & Convert Take'}</span>
                    </button>
                  )}

                  <button
                    type="button"
                    onClick={() => videoInputRef.current?.click()}
                    disabled={isProcessingVideo}
                    className="flex items-center gap-2 rounded-lg border border-slate-700 bg-[#151a23] px-3.5 py-2 text-xs font-medium text-slate-200 hover:border-slate-500 hover:text-white disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
                  >
                    <Upload className="w-3.5 h-3.5" />
                    <span>Upload Acting Video</span>
                  </button>

                  {/* Contextual 1-Click Engine Cross-Extract for Side-by-Side Comparison */}
                  {activeTake?.videoBlob && activeTake.source !== 'google-gnm-gpu' && activeTake.source !== 'google-gnm-cuda' && (
                    <button
                      type="button"
                      onClick={() => onRunCompareEngine('google-gnm')}
                      disabled={isProcessingVideo}
                      className="flex items-center gap-1.5 rounded-lg border border-cyan-500/40 bg-cyan-500/10 px-3 py-2 text-xs font-medium text-cyan-300 hover:bg-cyan-500/20 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
                    >
                      <Smile className="w-3.5 h-3.5" />
                      <span>Run Google GNM + Face</span>
                    </button>
                  )}

                  {activeTake?.videoBlob && cudaStatus.connected && activeTake.source !== 'actionmesh-v2-cuda' && (
                    <button
                      type="button"
                      onClick={() => onRunCompareEngine('actionmesh-v2-cuda')}
                      disabled={isProcessingVideo}
                      className="flex items-center gap-1.5 rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-xs font-medium text-amber-300 hover:bg-amber-500/20 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
                    >
                      <Cpu className="w-3.5 h-3.5" />
                      <span>Run Meta ActionMesh v2</span>
                    </button>
                  )}

                  {canCompare && (
                    <button
                      type="button"
                      onClick={onToggleCompareMode}
                      className={`flex items-center gap-1.5 rounded-lg border px-3 py-2 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                        compareMode !== 'off'
                          ? 'border-cyan-500/50 bg-cyan-500/15 text-cyan-300'
                          : 'border-slate-700 bg-[#151a23] text-slate-300 hover:text-white'
                      }`}
                    >
                      <Columns2 className="w-3.5 h-3.5" />
                      <span>{compareMode !== 'off' ? 'Comparing' : 'Compare'}</span>
                    </button>
                  )}
                </div>

                {/* Engine Quick-Pick + Lite-to-Heavy Tier + Take Selector */}
                <div className="flex flex-wrap items-center gap-2">
                  <select
                    aria-label="Active capture engine"
                    value={solverSettings.engine}
                    onChange={(e) => onUpdateSolver({ engine: e.target.value as SolverEngineMode })}
                    className="rounded-lg border border-slate-700 bg-[#151a23] px-2.5 py-1.5 text-xs text-cyan-300 focus:border-cyan-400 focus:outline-none"
                  >
                    <option value="google-gnm">Engine: Google GNM + Face</option>
                    <option value="actionmesh-v2-cuda">Engine: Meta ActionMesh v2</option>
                    <option value="browser-gpu">Engine: Browser GPU (Body)</option>
                  </select>
                  {solverSettings.engine !== 'actionmesh-v2-cuda' && (
                    <select
                      aria-label="Model weight tier"
                      value={solverSettings.modelTier}
                      onChange={(e) => onUpdateSolver({ modelTier: e.target.value as ModelQualityTier })}
                      className="rounded-lg border border-slate-700 bg-[#151a23] px-2 py-1.5 text-xs text-slate-200 focus:border-amber-500 focus:outline-none"
                    >
                      <option value="lite">Lite · Browser (5 MB)</option>
                      <option value="full">Full · Browser (9 MB)</option>
                      <option value="heavy">Heavy · Browser (30 MB)</option>
                      {solverSettings.engine === 'google-gnm' && (
                        <option value="cuda-full">Full Neural · Local CUDA</option>
                      )}
                    </select>
                  )}
                  <span
                    className={`text-[11px] font-mono-tabular whitespace-nowrap hidden md:inline pl-2 ml-0.5 mr-1 border-l border-slate-700/80 ${
                      isRunningLocalCuda
                        ? 'text-emerald-400'
                        : solverSettings.modelTier === 'cuda-full'
                          ? 'text-amber-400'
                          : 'text-slate-400'
                    }`}
                  >
                    {activeTierTag}
                  </span>
                  <label htmlFor="take-select" className="text-xs text-slate-400 whitespace-nowrap pl-1">
                    Take
                  </label>
                  <select
                    id="take-select"
                    value={activeTake?.id || ''}
                    onChange={(e) => onSelectTake(e.target.value)}
                    className="rounded-lg border border-slate-700 bg-[#151a23] px-3 py-1.5 text-xs text-slate-100 focus:border-amber-500 focus:outline-none max-w-[220px]"
                  >
                    {takes.map((t) => (
                      <option key={t.id} value={t.id}>
                        {t.name} ({t.duration.toFixed(1)}s)
                      </option>
                    ))}
                  </select>
                  {activeTakeAssetId && (
                    <button
                      type="button"
                      onClick={() => onDeleteUploadedAsset(activeTakeAssetId)}
                      title="Delete take from buffer and storage"
                      aria-label="Delete selected take from buffer and storage"
                      className="flex h-7 w-7 items-center justify-center rounded-lg border border-slate-800 bg-[#151a23] text-slate-400 hover:border-red-500/40 hover:text-red-300 transition-colors shrink-0"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  )}
                </div>
              </div>

              {/* Extraction Progress Bar */}
              {isProcessingVideo && (
                <div className="space-y-1.5 pt-1">
                  <div className="flex items-center justify-between text-xs text-slate-300">
                    <span>{processingStatus}</span>
                    <span className="font-mono-tabular text-amber-400">{processingPct}%</span>
                  </div>
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                    <div
                      className="h-full bg-amber-500 transition-all duration-150"
                      style={{ width: `${processingPct}%` }}
                    />
                  </div>
                </div>
              )}
            </div>
          )}

          {/* TAB 2: RIGGED CHARACTER (GLB / FBX) */}
          {activeTab === 'character' && (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() => rigInputRef.current?.click()}
                    className="flex items-center gap-2 rounded-lg bg-amber-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-amber-400 transition-colors whitespace-nowrap shrink-0"
                  >
                    <Upload className="w-3.5 h-3.5" />
                    <span>Load Rigged GLB / FBX</span>
                  </button>

                  {rigInfo?.format !== 'procedural' && (
                    <button
                      type="button"
                      onClick={onResetStudioRig}
                      className="flex items-center gap-1.5 rounded-lg border border-slate-700 bg-[#151a23] px-3 py-2 text-xs font-medium text-slate-300 hover:text-white transition-colors whitespace-nowrap shrink-0"
                    >
                      <RotateCcw className="w-3.5 h-3.5" />
                      <span>Use Studio Mannequin</span>
                    </button>
                  )}

                  <button
                    type="button"
                    onClick={onToggleSkeleton}
                    className={`flex items-center gap-1.5 rounded-lg border px-3 py-2 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                      showSkeleton
                        ? 'border-amber-500/50 bg-amber-500/10 text-amber-300'
                        : 'border-slate-700 bg-[#151a23] text-slate-300 hover:text-white'
                    }`}
                  >
                    <Eye className="w-3.5 h-3.5" />
                    <span>Skeleton Overlay</span>
                  </button>

                  <button
                    type="button"
                    onClick={onToggleXray}
                    className={`rounded-lg border px-3 py-2 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                      xrayMesh
                        ? 'border-amber-500/50 bg-amber-500/10 text-amber-300'
                        : 'border-slate-700 bg-[#151a23] text-slate-300 hover:text-white'
                    }`}
                  >
                    X-Ray Mesh
                  </button>

                  <button
                    type="button"
                    onClick={() => setShowBoneMapper((v) => !v)}
                    className={`flex items-center gap-1.5 rounded-lg border px-3 py-2 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                      showBoneMapper
                        ? 'border-slate-500 bg-[#222938] text-white'
                        : 'border-slate-700 bg-[#151a23] text-slate-300 hover:text-white'
                    }`}
                  >
                    <Sliders className="w-3.5 h-3.5" />
                    <span>{showBoneMapper ? 'Hide Bone Map' : 'Edit Bone Map'}</span>
                  </button>
                </div>

                {rigInfo && (
                  <div className="flex flex-wrap items-center gap-2 text-xs text-slate-400">
                    <span className="text-slate-200 font-medium truncate max-w-[170px]">{rigInfo.name}</span>
                    <span aria-hidden="true">·</span>
                    <span className="font-mono-tabular">
                      {rigInfo.mappedCount}/{CANONICAL_BONE_LIST.length} joints
                    </span>
                    <span aria-hidden="true">·</span>
                    <span>{rigInfo.detectedRestPose}</span>
                    {rigInfo.hasFacialMorphs && (
                      <>
                        <span aria-hidden="true">·</span>
                        <span className="text-cyan-400">
                          {rigInfo.morphTargetCount > 0
                            ? `${rigInfo.morphTargetCount} face morphs`
                            : 'Studio Face Ready'}
                        </span>
                      </>
                    )}
                  </div>
                )}
              </div>

              {/* Expandable Bone Mapping Table */}
              {showBoneMapper && rigInfo && (
                <div className="border-t border-slate-800 pt-3">
                  <div className="flex items-center justify-between mb-2">
                    <p className="text-xs text-slate-400">
                      Detected {rigInfo.detectedStandard} ({rigInfo.boneCount} bones). Remap any bone below if your custom rig uses non-standard naming.
                    </p>
                    <button
                      type="button"
                      onClick={onRecalibratePose}
                      className="flex items-center gap-1.5 text-xs font-medium text-amber-400 hover:text-amber-300 whitespace-nowrap shrink-0"
                    >
                      <RefreshCw className="w-3 h-3" />
                      <span>Recalibrate Bind Pose</span>
                    </button>
                  </div>
                  <div className="studio-scroll grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2 max-h-44 overflow-y-auto pr-1">
                    {CANONICAL_BONE_LIST.map((item) => (
                      <div key={item.id} className="flex items-center justify-between gap-2 text-xs">
                        <label htmlFor={`bone-${item.id}`} className="text-slate-300 truncate">
                          {item.label}
                        </label>
                        <select
                          id={`bone-${item.id}`}
                          value={boneMapping[item.id] || ''}
                          onChange={(e) => onChangeBoneMapping(item.id, e.target.value)}
                          className="w-36 rounded border border-slate-700 bg-[#151a23] px-2 py-1 text-xs text-slate-200 focus:border-amber-500 focus:outline-none truncate"
                        >
                          <option value="">Unmapped</option>
                          {rigInfo.boneNames.map((bn) => (
                            <option key={bn} value={bn}>
                              {bn}
                            </option>
                          ))}
                        </select>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {!showBoneMapper && (
                <p className="text-xs text-slate-400">
                  Drag and drop any rigged Mixamo, Ready Player Me, Blender Rigify, or Unreal humanoid <span className="text-slate-200">.glb</span> or <span className="text-slate-200">.fbx</span> directly onto the 3D stage to retarget immediately.
                </p>
              )}
            </div>
          )}

          {/* TAB 3: UPLOADED FILES (BUFFER & STORAGE) */}
          {activeTab === 'files' && (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex flex-wrap items-center gap-2 text-xs text-slate-400">
                  <span className="font-medium text-slate-200">
                    {uploadedAssets.length} {uploadedAssets.length === 1 ? 'uploaded file' : 'uploaded files'}
                  </span>
                  <span aria-hidden="true">·</span>
                  <span className="font-mono-tabular">{formatBytes(totalBytes)} total</span>
                  <span aria-hidden="true">·</span>
                  <span>IndexedDB storage &amp; active GPU/memory buffer</span>
                </div>

                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => rigInputRef.current?.click()}
                    className="rounded-lg border border-slate-700 bg-[#151a23] px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-slate-500 hover:text-white transition-colors whitespace-nowrap shrink-0"
                  >
                    Upload GLB / FBX
                  </button>
                  <button
                    type="button"
                    onClick={() => videoInputRef.current?.click()}
                    disabled={isProcessingVideo}
                    className="rounded-lg border border-slate-700 bg-[#151a23] px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-slate-500 hover:text-white disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
                  >
                    Upload Video
                  </button>

                  {uploadedAssets.length > 0 && (
                    confirmPurge ? (
                      <div className="flex items-center gap-1.5">
                        <button
                          type="button"
                          onClick={() => {
                            onPurgeAllAssets();
                            setConfirmPurge(false);
                          }}
                          className="rounded-lg bg-red-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-red-500 transition-colors whitespace-nowrap shrink-0"
                        >
                          Confirm Purge All
                        </button>
                        <button
                          type="button"
                          onClick={() => setConfirmPurge(false)}
                          className="rounded-lg border border-slate-700 px-2.5 py-1.5 text-xs text-slate-300 hover:text-white whitespace-nowrap shrink-0"
                        >
                          Cancel
                        </button>
                      </div>
                    ) : (
                      <button
                        type="button"
                        onClick={() => setConfirmPurge(true)}
                        className="flex items-center gap-1.5 rounded-lg border border-red-500/30 bg-red-500/10 px-3 py-1.5 text-xs font-medium text-red-300 hover:bg-red-500/20 transition-colors whitespace-nowrap shrink-0"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                        <span>Clear All Buffer &amp; Storage</span>
                      </button>
                    )
                  )}
                </div>
              </div>

              {uploadedAssets.length === 0 ? (
                <div className="border-t border-slate-800/80 pt-3 text-xs text-slate-400">
                  No uploaded characters or acting videos in storage yet. Any <span className="text-slate-200">.glb</span>, <span className="text-slate-200">.fbx</span>, or acting video you upload or record appears here so you can reload or permanently delete it from memory and browser storage.
                </div>
              ) : (
                <div className="studio-scroll divide-y divide-slate-800/80 border-t border-slate-800/80 max-h-40 overflow-y-auto pr-1">
                  {uploadedAssets.map((asset) => {
                    const isActiveRig = asset.kind === 'character' && activeCharacterAssetId === asset.id;
                    const isActiveTake = asset.kind === 'video' && activeTakeAssetId === asset.id;
                    const isActive = isActiveRig || isActiveTake;
                    const residency =
                      asset.inBuffer && asset.inStorage
                        ? isActive
                          ? 'Active in buffer · Stored'
                          : 'In buffer · Stored'
                        : asset.inBuffer
                          ? 'In buffer only'
                          : 'Stored on disk';

                    return (
                      <div key={asset.id} className="flex items-center justify-between gap-3 py-2 text-xs">
                        <div className="min-w-0 flex-1">
                          <div className="flex items-center gap-2">
                            <span className="font-medium text-slate-100 truncate">{asset.name}</span>
                            {isActive && <span className="text-amber-400 shrink-0">Active</span>}
                          </div>
                          <div className="flex flex-wrap items-center gap-1.5 text-slate-400 mt-0.5">
                            <span>{asset.kind === 'character' ? 'Character' : 'Acting Video'}</span>
                            <span aria-hidden="true">·</span>
                            <span>{asset.format}</span>
                            <span aria-hidden="true">·</span>
                            <span className="font-mono-tabular">{formatBytes(asset.sizeBytes)}</span>
                            <span aria-hidden="true">·</span>
                            <span>{residency}</span>
                          </div>
                        </div>

                        <div className="flex items-center gap-2 shrink-0">
                          {!isActive && (
                            <button
                              type="button"
                              onClick={() => onLoadStoredAsset(asset.id)}
                              disabled={isProcessingVideo}
                              className="rounded-md border border-slate-700 bg-[#151a23] px-2.5 py-1 text-xs font-medium text-slate-200 hover:border-amber-500/60 hover:text-white disabled:opacity-50 transition-colors whitespace-nowrap"
                            >
                              {asset.kind === 'character' ? 'Load Rig' : 'Load Take'}
                            </button>
                          )}
                          <button
                            type="button"
                            onClick={() => onDeleteUploadedAsset(asset.id)}
                            aria-label={`Delete ${asset.name} from buffer and storage`}
                            className="flex items-center gap-1 rounded-md border border-slate-800 bg-[#151a23] px-2.5 py-1 text-xs font-medium text-slate-300 hover:border-red-500/40 hover:bg-red-500/10 hover:text-red-300 transition-colors whitespace-nowrap"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                            <span>Delete</span>
                          </button>
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          )}

          {/* TAB 4: ENGINES & SOLVER (LIVE LOAD STATUS + MODEL TIER + LOCAL CUDA BRIDGE) */}
          {activeTab === 'solver' && (
            <div className="space-y-3.5">
              {/* 1. Live Loaded Model Status Strip (reflects Local CUDA when active, else Browser models) */}
              <div className="grid grid-cols-1 sm:grid-cols-2 divide-y sm:divide-y-0 sm:divide-x divide-slate-800/80 rounded-lg border border-slate-800/80 bg-[#121721]">
                {/* Column A: Active Body Pose Engine */}
                <div className="px-3 py-2 flex items-center justify-between gap-2 min-w-0">
                  <div className="min-w-0">
                    <div className="text-[11px] text-slate-400">
                      {isRunningLocalCuda ? 'Body Pose Engine (Local RTX)' : 'Body Pose Model'}
                    </div>
                    <div className="mt-0.5 flex items-center gap-1.5 text-xs font-medium min-w-0">
                      {isRunningLocalCuda ? (
                        <>
                          <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                          <span className="text-emerald-300 truncate">
                            {solverSettings.engine === 'actionmesh-v2-cuda'
                              ? cudaStatus.diagnostics?.actionMeshCudaOps
                                ? 'ActionMesh v2 (CUDA)'
                                : 'MediaPipe CUDA (ActionMesh ops pending)'
                              : 'MediaPipe CUDA · Ready'}
                          </span>
                        </>
                      ) : browserModelStatus.poseState === 'loading' ? (
                        <>
                          <Loader2 className="w-3.5 h-3.5 text-cyan-400 animate-spin shrink-0" />
                          <span className="text-cyan-300 truncate">
                            Loading {formatTierShort(browserModelStatus.loadingPoseTier || selectedBrowserTier)}...
                          </span>
                        </>
                      ) : browserModelStatus.poseState === 'error' ? (
                        <>
                          <AlertCircle className="w-3.5 h-3.5 text-red-400 shrink-0" />
                          <span className="text-red-300 truncate">Load failed</span>
                        </>
                      ) : browserModelStatus.poseState === 'loaded' && browserModelStatus.loadedPoseTier ? (
                        <>
                          <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                          <span className="text-emerald-300 truncate">
                            {formatTierShort(browserModelStatus.loadedPoseTier)} · {browserModelStatus.delegate || 'GPU'}
                          </span>
                        </>
                      ) : (
                        <>
                          <CircleDashed className="w-3.5 h-3.5 text-slate-500 shrink-0" />
                          <span className="text-slate-300 truncate">
                            Not loaded · {formatTierShort(selectedBrowserTier)}
                          </span>
                        </>
                      )}
                    </div>
                  </div>

                  {!isRunningLocalCuda && !isSelectedBrowserLoaded && (
                    <button
                      type="button"
                      disabled={isBrowserLoading}
                      onClick={onPreloadBrowserModel}
                      className="rounded-md border border-cyan-500/40 bg-cyan-500/10 px-2.5 py-1 text-[11px] font-medium text-cyan-200 hover:bg-cyan-500/20 disabled:opacity-45 transition-colors whitespace-nowrap shrink-0"
                    >
                      {browserModelStatus.poseState === 'loaded' &&
                      browserModelStatus.loadedPoseTier !== selectedBrowserTier
                        ? 'Switch'
                        : 'Load'}
                    </button>
                  )}
                </div>

                {/* Column B: Face Engine / 52-Blendshape Model */}
                <div className="px-3 py-2 flex items-center justify-between gap-2 min-w-0">
                  <div className="min-w-0">
                    <div className="text-[11px] text-slate-400">
                      {isRunningLocalCuda ? 'Face Engine (Local RTX)' : 'Face Model (52 Blendshapes)'}
                    </div>
                    <div className="mt-0.5 flex items-center gap-1.5 text-xs font-medium min-w-0">
                      {!wantFaceModel ? (
                        <>
                          <CircleDashed className="w-3.5 h-3.5 text-slate-600 shrink-0" />
                          <span className="text-slate-500 truncate">Off</span>
                        </>
                      ) : isRunningLocalCuda ? (
                        <>
                          <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                          <span className="text-emerald-300 truncate">
                            {cudaStatus.installedModels?.gnmV4 && cudaStatus.diagnostics?.gnmPkgInstalled
                              ? 'Google GNM v4 HEAD + OpenXR'
                              : 'MediaPipe FaceMesh · Ready'}
                          </span>
                        </>
                      ) : browserModelStatus.faceState === 'loading' ? (
                        <>
                          <Loader2 className="w-3.5 h-3.5 text-cyan-400 animate-spin shrink-0" />
                          <span className="text-cyan-300 truncate">Loading Face...</span>
                        </>
                      ) : browserModelStatus.faceState === 'loaded' ? (
                        <>
                          <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                          <span className="text-emerald-300 truncate">Loaded · Ready</span>
                        </>
                      ) : browserModelStatus.faceState === 'error' ? (
                        <>
                          <AlertCircle className="w-3.5 h-3.5 text-amber-400 shrink-0" />
                          <span className="text-amber-300 truncate">Unavailable</span>
                        </>
                      ) : (
                        <>
                          <CircleDashed className="w-3.5 h-3.5 text-slate-500 shrink-0" />
                          <span className="text-slate-300 truncate">Standby (on capture)</span>
                        </>
                      )}
                    </div>
                  </div>
                </div>
              </div>

              {/* Live loading detail line when browser model weights are actively downloading/initializing */}
              {isBrowserLoading && browserModelStatus.statusMessage && (
                <div className="flex items-center gap-2 text-xs text-cyan-300">
                  <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0" />
                  <span className="truncate">{browserModelStatus.statusMessage}</span>
                </div>
              )}

              {/* 2. Engine & Weight Tier Selection */}
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="studio-scroll flex items-center gap-1 rounded-lg bg-[#151a23] p-1 overflow-x-auto max-w-full">
                  <button
                    type="button"
                    onClick={() => onUpdateSolver({ engine: 'google-gnm', captureFace: true })}
                    className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                      solverSettings.engine === 'google-gnm'
                        ? 'bg-[#222938] text-cyan-300'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    Google GNM + Face
                  </button>
                  <button
                    type="button"
                    onClick={() => onUpdateSolver({ engine: 'actionmesh-v2-cuda', modelTier: 'cuda-full' })}
                    className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                      solverSettings.engine === 'actionmesh-v2-cuda'
                        ? 'bg-[#222938] text-amber-300'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    Meta ActionMesh v2
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      onUpdateSolver({
                        engine: 'browser-gpu',
                        modelTier: solverSettings.modelTier === 'cuda-full' ? 'heavy' : solverSettings.modelTier,
                      })
                    }
                    className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                      solverSettings.engine === 'browser-gpu'
                        ? 'bg-[#222938] text-white'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    Browser GPU (Body Only)
                  </button>
                </div>

                <div className="flex items-center gap-2 text-xs text-slate-400 min-w-0">
                  <span className="truncate max-w-[220px]">{gpuCaps.rendererName}</span>
                </div>
              </div>

              {/* Weight Tier Selector + Local CUDA Toggle */}
              <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-800/80 pt-3">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-xs text-slate-400 whitespace-nowrap">Weight Tier</span>
                  <div className="studio-scroll flex items-center gap-1 rounded-lg bg-[#151a23] p-1 overflow-x-auto max-w-full">
                    {(
                      [
                        { id: 'lite', label: 'Lite', hint: '5 MB', allowOnActionMesh: false },
                        { id: 'full', label: 'Full', hint: '9 MB', allowOnActionMesh: false },
                        { id: 'heavy', label: 'Heavy', hint: '30 MB · Best', allowOnActionMesh: false },
                        { id: 'cuda-full', label: 'Local CUDA', hint: cudaStatus.connected ? 'RTX' : 'Optional', allowOnActionMesh: true },
                      ] as const
                    ).map((tier) => {
                      const disabled =
                        (solverSettings.engine === 'browser-gpu' && tier.id === 'cuda-full') ||
                        (solverSettings.engine === 'actionmesh-v2-cuda' && !tier.allowOnActionMesh);
                      const selected = solverSettings.modelTier === tier.id;
                      const isThisBrowserTierHot =
                        tier.id !== 'cuda-full' &&
                        browserModelStatus.poseState === 'loaded' &&
                        browserModelStatus.loadedPoseTier === tier.id;
                      const isThisCudaHot = tier.id === 'cuda-full' && cudaStatus.connected;

                      return (
                        <button
                          key={tier.id}
                          type="button"
                          disabled={disabled}
                          onClick={() => onUpdateSolver({ modelTier: tier.id })}
                          className={`flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs transition-colors whitespace-nowrap shrink-0 disabled:opacity-35 ${
                            selected
                              ? tier.id === 'cuda-full'
                                ? 'bg-amber-500/20 text-amber-300 font-medium'
                                : 'bg-[#222938] text-white font-medium'
                              : 'text-slate-400 hover:text-slate-200'
                          }`}
                        >
                          {(isThisBrowserTierHot || isThisCudaHot) && (
                            <Check className="w-3 h-3 text-emerald-400 shrink-0" />
                          )}
                          <span>{tier.label}</span>
                          <span className="text-[10px] text-slate-500 font-mono-tabular hidden sm:inline">
                            {tier.hint}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </div>

                <button
                  type="button"
                  onClick={() => setShowCudaSetup((v) => !v)}
                  className="text-xs font-medium text-slate-500 hover:text-amber-300 transition-colors whitespace-nowrap"
                >
                  {cudaStatus.connected
                    ? showCudaSetup
                      ? 'Hide Bridge Settings'
                      : 'Bridge Settings'
                    : showCudaPanel && solverSettings.modelTier !== 'cuda-full'
                      ? 'Hide Optional Local Bridge'
                      : showCudaPanel
                        ? 'Optional Local Bridge'
                        : 'Optional: Local Python Bridge'}
                </button>
              </div>

              {/* 3. Local NVIDIA CUDA Connection & Full Offline Weights */}
              {showCudaPanel && (
                <div className="space-y-2.5 border-t border-slate-800/80 pt-3">
                  {(!cudaStatus.connected || showCudaSetup) && (
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2 flex-1 min-w-[260px]">
                      <label htmlFor="cuda-url" className="text-xs text-slate-400 whitespace-nowrap">
                        Bridge URL
                      </label>
                      <input
                        id="cuda-url"
                        type="text"
                        value={solverSettings.cudaEndpoint}
                        placeholder="http://127.0.0.1:8765 or https://...trycloudflare.com"
                        onChange={(e) => onUpdateSolver({ cudaEndpoint: e.target.value })}
                        className="flex-1 min-w-[165px] rounded-lg border border-slate-700 bg-[#151a23] px-3 py-1.5 text-xs font-mono-tabular text-slate-100 placeholder:text-slate-500 focus:border-amber-500 focus:outline-none"
                      />
                      <button
                        type="button"
                        onClick={onTestCudaBridge}
                        disabled={cudaStatus.checking}
                        className="flex items-center gap-1.5 rounded-lg bg-amber-500/90 hover:bg-amber-400 px-3 py-1.5 text-xs font-semibold text-slate-950 disabled:opacity-60 transition-colors whitespace-nowrap shrink-0"
                      >
                        {cudaStatus.checking ? (
                          <Loader2 className="w-3.5 h-3.5 animate-spin" />
                        ) : (
                          <RefreshCw className="w-3.5 h-3.5" />
                        )}
                        <span>{cudaStatus.checking ? 'Testing...' : 'Test Connection'}</span>
                      </button>
                      {!cudaStatus.connected && (
                        <button
                          type="button"
                          onClick={onToggleCudaAutoRetry}
                          className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                            cudaAutoRetry
                              ? 'border-amber-500/50 bg-amber-500/15 text-amber-200'
                              : 'border-slate-700 bg-[#151a23] text-slate-300 hover:border-slate-500 hover:text-white'
                          }`}
                        >
                          {cudaAutoRetry && <Loader2 className="w-3 h-3 animate-spin" />}
                          <span>{cudaAutoRetry ? 'Watching...' : 'Auto-Connect'}</span>
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={onDownloadCudaScript}
                        className="flex items-center gap-1.5 rounded-lg border border-slate-700 bg-[#151a23] px-2.5 py-1.5 text-xs font-medium text-slate-200 hover:border-slate-500 hover:text-white whitespace-nowrap shrink-0"
                      >
                        <Download className="w-3.5 h-3.5" />
                        <span>Bridge Script</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          navigator.clipboard?.writeText('python actionrig_dual_bridge.py').catch(() => {});
                          setCopiedCmd(true);
                          window.setTimeout(() => setCopiedCmd(false), 2000);
                        }}
                        className="flex items-center gap-1.5 rounded-lg border border-slate-700 bg-[#151a23] px-2.5 py-1.5 text-xs font-medium text-slate-300 hover:text-white whitespace-nowrap shrink-0"
                      >
                        {copiedCmd ? (
                          <Check className="w-3.5 h-3.5 text-emerald-400" />
                        ) : (
                          <Copy className="w-3.5 h-3.5" />
                        )}
                        <span>{copiedCmd ? 'Copied' : 'Copy Run Cmd'}</span>
                      </button>
                    </div>
                  </div>
                  )}

                  {/* Unmistakable Connection Test Result Bar + Contextual 3-Step Setup Checklist */}
                  <div
                    role="status"
                    aria-live="polite"
                    className={`rounded-lg border px-3 py-2 text-xs space-y-2 ${
                      cudaStatus.checking
                        ? 'border-amber-500/30 bg-amber-500/5 text-amber-200'
                        : cudaStatus.connected
                          ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-200'
                          : cudaStatus.lastCheckedAt
                            ? 'border-amber-500/30 bg-amber-500/10 text-amber-200'
                            : 'border-slate-800 bg-[#121721] text-slate-400'
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2 min-w-0 flex-1">
                        {cudaStatus.checking ? (
                          <>
                            <Loader2 className="w-3.5 h-3.5 text-amber-400 animate-spin shrink-0" />
                            <span className="truncate">
                              Contacting <span className="font-mono-tabular">{solverSettings.cudaEndpoint}</span>...
                            </span>
                          </>
                        ) : cudaStatus.connected ? (
                          <>
                            <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                            <span className="truncate">
                              Connected to <strong className="font-medium text-white">{cudaStatus.gpuName}</strong>
                              {cudaStatus.vramGb ? ` · ${cudaStatus.vramGb} GB VRAM` : ''}
                            </span>
                          </>
                        ) : cudaStatus.lastCheckedAt ? (
                          <>
                            <AlertCircle className="w-3.5 h-3.5 text-amber-400 shrink-0" />
                            <span className="truncate">
                              {cudaStatus.error || `Not reachable at ${solverSettings.cudaEndpoint}`}
                            </span>
                          </>
                        ) : (
                          <>
                            <CircleDashed className="w-3.5 h-3.5 text-slate-500 shrink-0" />
                            <span className="truncate">
                              Local CUDA bridge offline — follow the 3 steps below to connect your NVIDIA GPU.
                            </span>
                          </>
                        )}
                      </div>

                      {cudaStatus.lastCheckedAt && !cudaStatus.checking && (
                        <span className="font-mono-tabular text-[11px] opacity-80 whitespace-nowrap shrink-0">
                          {cudaStatus.connected && cudaStatus.latencyMs
                            ? `${cudaStatus.latencyMs} ms · `
                            : ''}
                          Checked {formatCheckedClock(cudaStatus.lastCheckedAt)}
                        </span>
                      )}
                    </div>

                    {!cudaStatus.connected && (
                      <div className="border-t border-slate-800/70 pt-2 space-y-1.5 text-[11px] text-slate-300">
                        <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                          <div className="flex items-start gap-1.5">
                            <span className="font-mono-tabular text-amber-400 shrink-0">1.</span>
                            <span>
                              Save <span className="font-mono-tabular text-slate-100">actionrig_dual_bridge.py</span> to a folder.
                            </span>
                          </div>
                          <div className="flex items-start gap-1.5">
                            <span className="font-mono-tabular text-amber-400 shrink-0">2.</span>
                            <span>
                              Run <span className="font-mono-tabular text-slate-100">python actionrig_dual_bridge.py</span> and wait for <span className="font-mono-tabular text-slate-100">:8765</span>.
                            </span>
                          </div>
                          <div className="flex items-start gap-1.5">
                            <span className="font-mono-tabular text-amber-400 shrink-0">3.</span>
                            <span>
                              Leave that terminal open and click <strong className="font-medium text-white">Test Connection</strong> or <strong className="font-medium text-white">Auto-Connect</strong>.
                            </span>
                          </div>
                        </div>
                        <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5 text-[10px]">
                          <span className="text-slate-400">
                            {isEmbeddedIframe && isLoopbackEndpoint
                              ? 'Chrome blocks http://127.0.0.1 inside HTTPS pages (often with no Allow popup). Easiest fix: run a free HTTPS tunnel in a second terminal and paste its https:// URL above.'
                              : 'Chrome blocking localhost with no popup? Run a free HTTPS tunnel and paste its https:// URL above, or allow Insecure content in Chrome Site settings.'}
                          </span>
                          <div className="flex items-center gap-2 shrink-0">
                            <button
                              type="button"
                              onClick={() => {
                                navigator.clipboard
                                  ?.writeText('cloudflared tunnel --url http://127.0.0.1:8765')
                                  .catch(() => {});
                                setCopiedTunnel(true);
                                window.setTimeout(() => setCopiedTunnel(false), 2000);
                              }}
                              className="inline-flex items-center gap-1 rounded-md bg-amber-500/90 hover:bg-amber-400 px-2.5 py-1 text-[10px] font-semibold text-slate-950 transition-colors whitespace-nowrap"
                            >
                              {copiedTunnel ? <Check className="w-3 h-3" /> : <Copy className="w-3 h-3" />}
                              <span>{copiedTunnel ? 'Copied Tunnel Cmd' : 'Copy HTTPS Tunnel Cmd'}</span>
                            </button>
                            {safeHealthHref && (
                              <a
                                href={safeHealthHref}
                                target="_blank"
                                rel="noopener noreferrer"
                                className="inline-flex items-center gap-1 font-medium text-cyan-300 hover:text-cyan-200 underline underline-offset-2 text-[10px] whitespace-nowrap"
                              >
                                <span>Check /health</span>
                                <ExternalLink className="w-3 h-3" />
                              </a>
                            )}
                          </div>
                        </div>
                        {isEmbeddedIframe && safeAppTabHref && (
                          <div className="text-[10px] text-slate-500">
                            Want to try standalone Chrome instead? Use the Share link / open in a new tab, click the tune icon left of the address bar → <span className="text-slate-300">Site settings</span> → set <span className="text-slate-300">Insecure content</span> to <span className="text-slate-300">Allow</span>.
                          </div>
                        )}
                      </div>
                    )}
                  </div>

                  {/* Full Local Weight Status / Installers (kept contextually inside Local CUDA section) */}
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <span className="text-slate-400">
                      Full local weights (CUDA bridge):
                    </span>
                    <div className="flex flex-wrap items-center gap-3">
                      {cudaStatus.installedModels?.gnmV4 ? (
                        <span
                          className="flex items-center gap-1.5 text-xs font-medium text-emerald-300 whitespace-nowrap"
                          title={cudaStatus.diagnostics?.gnmReason || 'Google GNM v4 weights cached locally'}
                        >
                          <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                          <span>
                            {cudaStatus.diagnostics?.gnmPkgInstalled
                              ? 'GNM v4 Engine Ready'
                              : 'GNM v4 Weights Cached'}
                          </span>
                        </span>
                      ) : (
                        <button
                          type="button"
                          disabled={downloadingModelId !== null}
                          onClick={() => onDownloadFullModel('google-gnm-v4')}
                          className="flex items-center gap-1.5 rounded-lg border border-cyan-500/40 bg-cyan-500/10 px-2.5 py-1 text-xs font-medium text-cyan-300 hover:bg-cyan-500/20 transition-colors whitespace-nowrap shrink-0 disabled:opacity-50"
                        >
                          {downloadingModelId === 'google-gnm-v4' ? (
                            <Loader2 className="w-3.5 h-3.5 animate-spin" />
                          ) : (
                            <Download className="w-3.5 h-3.5" />
                          )}
                          <span>
                            {downloadingModelId === 'google-gnm-v4'
                              ? 'Downloading GNM v4...'
                              : 'Download Full GNM v4'}
                          </span>
                        </button>
                      )}

                      <span className="text-slate-700 hidden sm:inline" aria-hidden="true">|</span>

                      {cudaStatus.installedModels?.actionMeshV2 ? (
                        <span
                          className={`flex items-center gap-1.5 text-xs font-medium whitespace-nowrap ${
                            cudaStatus.diagnostics?.actionMeshRepoPresent &&
                            cudaStatus.diagnostics?.actionMeshCudaOps
                              ? 'text-emerald-300'
                              : 'text-amber-300'
                          }`}
                          title={
                            cudaStatus.diagnostics?.actionMeshReason ||
                            'ActionMesh v2 weights cached locally'
                          }
                        >
                          <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                          <span>
                            {cudaStatus.diagnostics?.actionMeshRepoPresent &&
                            cudaStatus.diagnostics?.actionMeshCudaOps
                              ? 'ActionMesh v2 Engine Ready'
                              : 'ActionMesh v2 Weights Cached · Run Setup_ActionMesh4D.bat'}
                          </span>
                        </span>
                      ) : (
                        <button
                          type="button"
                          disabled={downloadingModelId !== null}
                          onClick={() => onDownloadFullModel('meta-actionmesh-v2')}
                          className="flex items-center gap-1.5 rounded-lg border border-amber-500/40 bg-amber-500/10 px-2.5 py-1 text-xs font-medium text-amber-300 hover:bg-amber-500/20 transition-colors whitespace-nowrap shrink-0 disabled:opacity-50"
                        >
                          {downloadingModelId === 'meta-actionmesh-v2' ? (
                            <Loader2 className="w-3.5 h-3.5 animate-spin" />
                          ) : (
                            <Download className="w-3.5 h-3.5" />
                          )}
                          <span>
                            {downloadingModelId === 'meta-actionmesh-v2'
                              ? 'Downloading ActionMesh v2...'
                              : 'Download ActionMesh v2'}
                          </span>
                        </button>
                      )}
                    </div>
                  </div>
                </div>
              )}

              {/* Retargeting Accuracy Sliders & Toggles */}
              <div className="grid grid-cols-1 sm:grid-cols-4 gap-4 border-t border-slate-800/80 pt-3">
                <div className="space-y-1">
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-400">One-Euro Smoothing</span>
                    <span className="font-mono-tabular text-slate-200">{Math.round(solverSettings.smoothing * 100)}%</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={solverSettings.smoothing}
                    onChange={(e) => onUpdateSolver({ smoothing: Number(e.target.value) })}
                    className="studio-slider w-full"
                  />
                </div>

                <div className="space-y-1">
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-400">Root Hip Motion</span>
                    <span className="font-mono-tabular text-slate-200">{Math.round(solverSettings.rootMotionScale * 100)}%</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={1.5}
                    step={0.05}
                    value={solverSettings.rootMotionScale}
                    onChange={(e) => onUpdateSolver({ rootMotionScale: Number(e.target.value) })}
                    className="studio-slider w-full"
                  />
                </div>

                <div className="space-y-1">
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-400">Arm Offset</span>
                    <span className="font-mono-tabular text-slate-200">
                      {solverSettings.armOffsetDeg > 0 ? `+${solverSettings.armOffsetDeg}°` : `${solverSettings.armOffsetDeg}°`}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={-25}
                    max={25}
                    step={1}
                    value={solverSettings.armOffsetDeg}
                    onChange={(e) => onUpdateSolver({ armOffsetDeg: Number(e.target.value) })}
                    className="studio-slider w-full"
                  />
                </div>

                <div className="space-y-1">
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-400">Face Expression Gain</span>
                    <span className="font-mono-tabular text-cyan-300">
                      {Math.round(solverSettings.faceExpressionGain * 100)}%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.5}
                    max={1.6}
                    step={0.05}
                    value={solverSettings.faceExpressionGain}
                    onChange={(e) => onUpdateSolver({ faceExpressionGain: Number(e.target.value) })}
                    className="studio-slider w-full"
                  />
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-x-5 gap-y-2 pt-0.5 text-xs text-slate-300">
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={solverSettings.captureFace}
                    onChange={(e) => onUpdateSolver({ captureFace: e.target.checked })}
                    className="accent-cyan-400 rounded"
                  />
                  <span>Google Face Capture (52 Blendshapes)</span>
                </label>

                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={solverSettings.poleVectorTwist}
                    onChange={(e) => onUpdateSolver({ poleVectorTwist: e.target.checked })}
                    className="accent-amber-500 rounded"
                  />
                  <span>3-Axis Twist &amp; Clavicles</span>
                </label>

                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={solverSettings.globalRootTracking}
                    onChange={(e) => onUpdateSolver({ globalRootTracking: e.target.checked })}
                    className="accent-amber-500 rounded"
                  />
                  <span>Global Root Motion</span>
                </label>

                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={solverSettings.footLock}
                    onChange={(e) => onUpdateSolver({ footLock: e.target.checked })}
                    className="accent-amber-500 rounded"
                  />
                  <span>Foot Pin IK &amp; Floor Lock</span>
                </label>

                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={solverSettings.backFacingStabilizer}
                    onChange={(e) => onUpdateSolver({ backFacingStabilizer: e.target.checked })}
                    className="accent-amber-500 rounded"
                  />
                  <span>Back-to-Camera Stabilizer</span>
                </label>

                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={solverSettings.mirror}
                    onChange={(e) => onUpdateSolver({ mirror: e.target.checked })}
                    className="accent-amber-500 rounded"
                  />
                  <span>Mirror Actor Left/Right</span>
                </label>
              </div>
            </div>
          )}

          {/* TAB 4: BAKE & EXPORT */}
          {activeTab === 'export' && (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex flex-wrap items-center gap-3">
                  <div className="flex items-center gap-2">
                    <label htmlFor="clip-name" className="text-xs text-slate-400 whitespace-nowrap">
                      Clip Name
                    </label>
                    <input
                      id="clip-name"
                      type="text"
                      value={exportClipName}
                      onChange={(e) => onChangeExportClipName(e.target.value)}
                      placeholder="ActingTake_01"
                      className="w-44 rounded-lg border border-slate-700 bg-[#151a23] px-3 py-1.5 text-xs text-slate-100 focus:border-amber-500 focus:outline-none"
                    />
                  </div>

                  <div className="flex items-center gap-1 rounded-lg bg-[#151a23] p-1 text-xs">
                    {([30, 60] as const).map((fps) => (
                      <button
                        key={fps}
                        type="button"
                        onClick={() => onChangeExportFps(fps)}
                        className={`rounded px-2.5 py-1 font-mono-tabular transition-colors ${
                          exportFps === fps ? 'bg-[#222938] text-white' : 'text-slate-400 hover:text-slate-200'
                        }`}
                      >
                        {fps} FPS
                      </button>
                    ))}
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={onExportGlb}
                    disabled={isExporting || !activeTake}
                    className="flex items-center gap-2 rounded-lg bg-amber-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-amber-400 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
                  >
                    <Download className="w-3.5 h-3.5" />
                    <span>{isExporting ? 'Baking...' : 'Export Animated GLB'}</span>
                  </button>

                  <button
                    type="button"
                    onClick={onExportBvh}
                    disabled={isExporting || !activeTake}
                    className="flex items-center gap-1.5 rounded-lg border border-slate-700 bg-[#151a23] px-3.5 py-2 text-xs font-medium text-slate-200 hover:border-slate-500 hover:text-white disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
                  >
                    <Film className="w-3.5 h-3.5" />
                    <span>Export BVH (FBX / Blender)</span>
                  </button>

                  <button
                    type="button"
                    onClick={onExportJson}
                    disabled={isExporting || !activeTake}
                    className="rounded-lg border border-slate-700 bg-[#151a23] px-3 py-2 text-xs font-medium text-slate-300 hover:text-white disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
                  >
                    Clip JSON
                  </button>
                </div>
              </div>

              <p className="text-xs text-slate-400">
                Bakes every retargeted bone track into an optimized <span className="text-slate-200">THREE.AnimationClip</span> and embeds it cleanly into your rigged <span className="text-slate-200">.glb</span>, or exports <span className="text-slate-200">.bvh</span> for FBX pipelines in Blender, Maya, and Unreal Engine.
              </p>
            </div>
          )}

          {/* TAB: 4D MESH PREVIEW (META ACTIONMESH V2) */}
          {activeTab === 'mesh4d' && (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2.5">
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() => mesh4dInputRef.current?.click()}
                    className="flex items-center gap-2 rounded-lg bg-amber-500 px-3.5 py-2 text-xs font-semibold text-slate-950 hover:bg-amber-400 transition-colors whitespace-nowrap shrink-0"
                  >
                    <Upload className="w-3.5 h-3.5" />
                    <span>Load 4D Mesh (.glb)</span>
                  </button>

                  <button
                    type="button"
                    onClick={onGenerateActionMesh4d}
                    disabled={
                      isGenerating4d ||
                      !activeTake?.videoBlob ||
                      !cudaStatus.connected ||
                      !(
                        cudaStatus.diagnostics?.actionMeshRepoPresent &&
                        cudaStatus.diagnostics?.actionMeshCudaOps
                      )
                    }
                    className="flex items-center gap-1.5 rounded-lg border border-slate-700 bg-[#151a23] px-3 py-2 text-xs font-medium text-slate-200 hover:text-white disabled:opacity-45 transition-colors whitespace-nowrap shrink-0"
                    title="Run Meta ActionMesh v2 inference/video_to_4d.py on the active take's video"
                  >
                    {isGenerating4d ? (
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    ) : (
                      <Box className="w-3.5 h-3.5" />
                    )}
                    <span>{isGenerating4d ? 'Generating 4D…' : 'Generate via ActionMesh v2'}</span>
                  </button>
                </div>

                {mesh4dInfo && (
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={onToggleMesh4dVisible}
                      className={`rounded-lg border px-2.5 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                        mesh4dVisible
                          ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300'
                          : 'border-slate-700 bg-[#151a23] text-slate-400 hover:text-white'
                      }`}
                    >
                      {mesh4dVisible ? 'Visible' : 'Hidden'}
                    </button>
                    <button
                      type="button"
                      onClick={onToggleMesh4dSideBySide}
                      className={`rounded-lg border px-2.5 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                        mesh4dSideBySide
                          ? 'border-amber-500/40 bg-amber-500/15 text-amber-300'
                          : 'border-slate-700 bg-[#151a23] text-slate-400 hover:text-white'
                      }`}
                    >
                      {mesh4dSideBySide ? 'Beside Rig' : 'Overlap Rig'}
                    </button>
                    <button
                      type="button"
                      onClick={onClearMesh4d}
                      aria-label="Clear 4D mesh"
                      className="rounded-lg border border-slate-700 bg-[#151a23] p-1.5 text-slate-400 hover:text-red-300 transition-colors"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                )}
              </div>

              {mesh4dInfo ? (
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-800 bg-[#12161e] px-3 py-2 text-xs">
                  <span className="font-medium text-slate-200 truncate max-w-[340px]">{mesh4dInfo.name}</span>
                  <span className="font-mono-tabular text-slate-400">
                    {mesh4dInfo.clipCount > 0
                      ? `${mesh4dInfo.clipCount} clip · ${mesh4dInfo.duration.toFixed(2)}s · synced to Timeline`
                      : 'Static mesh (no animation clip)'}
                  </span>
                </div>
              ) : (
                <div className="rounded-lg border border-slate-800/90 bg-[#12161e] px-3 py-2.5 text-xs text-slate-400 leading-relaxed">
                  Preview any animated <span className="text-slate-200">.glb / .gltf</span> generated by{' '}
                  <span className="text-slate-200">Meta ActionMesh v2</span> right beside your rigged character, synced directly to the bottom Timeline.
                  {cudaStatus.connected && cudaStatus.diagnostics?.actionMeshReason && (
                    <span className="block mt-1 text-[11px] font-mono-tabular text-amber-300/90">
                      Local bridge: {cudaStatus.diagnostics.actionMeshReason}
                      {!(cudaStatus.diagnostics.actionMeshCudaOps) && (
                        <> — double-click <span className="text-slate-100">Setup_ActionMesh4D.bat</span> in your Animocap folder, then restart Studio.</>
                      )}
                    </span>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      </div>
      )}
    </div>
  );
}
