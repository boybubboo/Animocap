import { useEffect, useRef, useState } from 'react';
import { Download, Loader2, Power, RefreshCw } from 'lucide-react';
import type { CudaServerStatus } from '../types/mocap';

interface LocalBridgeMenuProps {
  cudaStatus: CudaServerStatus;
  endpoint: string;
  isLocalHttp: boolean;
  isWaitingOnStartup: boolean;
  downloadingModelId: 'google-gnm-v4' | 'meta-actionmesh-v2' | null;
  onDownloadModel: (modelId: 'google-gnm-v4' | 'meta-actionmesh-v2') => void;
  onReconnect: () => void;
  onShutdownStudio: () => void;
}

export function LocalBridgeMenu({
  cudaStatus,
  endpoint,
  isLocalHttp,
  isWaitingOnStartup,
  downloadingModelId,
  onDownloadModel,
  onReconnect,
  onShutdownStudio,
}: LocalBridgeMenuProps) {
  const [open, setOpen] = useState(false);
  const [confirmShutdown, setConfirmShutdown] = useState(false);
  const rootRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!open) {
      setConfirmShutdown(false);
      return;
    }
    const onPointerDown = (e: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    window.addEventListener('mousedown', onPointerDown);
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('mousedown', onPointerDown);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [open]);

  if (!isLocalHttp && !cudaStatus.connected) return null;

  const isConnected = cudaStatus.connected;
  const isWaiting = !isConnected && (isWaitingOnStartup || cudaStatus.checking);

  const dotColor = isConnected
    ? 'bg-emerald-400'
    : isWaiting
      ? 'bg-amber-400'
      : 'bg-slate-500';

  const statusLabel = isConnected
    ? 'Bridge Ready'
    : isWaiting
      ? 'Starting Bridge…'
      : 'Bridge Offline';

  const amInstalled = Boolean(cudaStatus.installedModels?.actionMeshV2);
  const gnmInstalled = Boolean(cudaStatus.installedModels?.gnmV4);
  const diag = cudaStatus.diagnostics;
  const [dlProgress, setDlProgress] = useState<{ active: boolean; label: string | null; mb: number } | null>(null);

  useEffect(() => {
    if (!open || !cudaStatus.connected || downloadingModelId === null) {
      setDlProgress(null);
      return;
    }
    let cancelled = false;
    const poll = async () => {
      try {
        const cleanUrl = endpoint.trim().replace(/\/+$/, '');
        const res = await fetch(`${cleanUrl}/api/models/download-status`, { cache: 'no-store' });
        if (!res.ok || cancelled) return;
        const data = await res.json();
        if (cancelled) return;
        setDlProgress({
          active: Boolean(data.active),
          label: data.label || null,
          mb: typeof data.mb_downloaded === 'number' ? data.mb_downloaded : 0,
        });
      } catch {
        // ignore transient poll errors while bridge downloads
      }
    };
    poll();
    const timer = window.setInterval(poll, 1800);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [open, cudaStatus.connected, downloadingModelId, endpoint]);

  return (
    <div ref={rootRef} className="relative inline-flex items-center">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        aria-haspopup="menu"
        className="inline-flex items-center gap-1.5 text-xs text-slate-300 hover:text-white transition-colors focus:outline-none"
        title="Local GPU bridge status and shutdown"
      >
        <span className={`h-1.5 w-1.5 rounded-full shrink-0 ${dotColor}`} aria-hidden="true" />
        <span className="font-mono-tabular whitespace-nowrap">{statusLabel}</span>
      </button>

      {open && (
        <div
          role="menu"
          className="absolute left-0 top-full mt-2 w-80 rounded-xl border border-slate-700/80 bg-[#0e1117]/95 backdrop-blur-md shadow-2xl p-3.5 text-xs text-slate-200 z-40"
        >
          <div className="flex items-start justify-between gap-2 pb-2.5 border-b border-slate-800">
            <div className="min-w-0">
              <div className="flex items-center gap-1.5 font-medium text-slate-100">
                <span className={`h-1.5 w-1.5 rounded-full shrink-0 ${dotColor}`} aria-hidden="true" />
                <span>
                  {isConnected
                    ? 'Local RTX Bridge Connected'
                    : isWaiting
                      ? 'Waiting for GPU Bridge…'
                      : 'Local Bridge Offline'}
                </span>
              </div>
              <p className="mt-1 text-[11px] text-slate-400 truncate font-mono-tabular">
                {isConnected
                  ? `${cudaStatus.gpuName || 'CUDA GPU'}${cudaStatus.vramGb ? ` · ${cudaStatus.vramGb} GB` : ''}`
                  : endpoint}
              </p>
              {isConnected && diag?.pythonVersion && (
                <p className="mt-0.5 text-[10px] text-slate-500 font-mono-tabular">
                  Python {diag.pythonVersion} · Ready
                </p>
              )}
              {isConnected && diag && !(amInstalled && gnmInstalled) && (
                <p className={`mt-0.5 text-[10px] font-mono-tabular ${diag.hfAuthConfigured ? 'text-emerald-400' : 'text-slate-500'}`}>
                  {diag.hfAuthConfigured ? 'HuggingFace: Fast Auth Active' : 'HuggingFace: Guest (run Optional_Set_HF_Token once for faster pulls)'}
                </p>
              )}
              {dlProgress?.active && (
                <p className="mt-1 text-[10px] font-mono-tabular text-cyan-300">
                  Pulling {dlProgress.label || 'weights'} · {dlProgress.mb.toFixed(1)} MB cached
                </p>
              )}
            </div>
          </div>

          {isConnected ? (
            <div className="py-2.5 space-y-2.5 border-b border-slate-800 text-[11px]">
              <div className="space-y-1">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-slate-200 font-medium">Meta ActionMesh v2</span>
                  <div className="flex items-center gap-2 shrink-0">
                    <span
                      className={`font-mono-tabular ${
                        amInstalled && diag?.actionMeshRepoPresent && diag?.actionMeshCudaOps
                          ? 'text-emerald-400'
                          : 'text-amber-300'
                      }`}
                    >
                      {amInstalled
                        ? diag?.actionMeshRepoPresent && diag?.actionMeshCudaOps
                          ? 'Engine Ready'
                          : 'Weights Cached'
                        : 'Fallback Active'}
                    </span>
                    {!amInstalled && (
                      <button
                        type="button"
                        disabled={downloadingModelId !== null}
                        onClick={() => onDownloadModel('meta-actionmesh-v2')}
                        className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-800/80 hover:bg-slate-700 px-1.5 py-0.5 text-[10px] font-medium text-slate-200 disabled:opacity-50"
                      >
                        {downloadingModelId === 'meta-actionmesh-v2' ? (
                          <Loader2 className="h-2.5 w-2.5 animate-spin" />
                        ) : (
                          <Download className="h-2.5 w-2.5" />
                        )}
                        <span>{downloadingModelId === 'meta-actionmesh-v2' ? 'Pulling…' : 'Get'}</span>
                      </button>
                    )}
                  </div>
                </div>
                {diag?.actionMeshReason && (
                  <p className="text-[10px] leading-snug text-slate-400">{diag.actionMeshReason}</p>
                )}
              </div>

              <div className="space-y-1 pt-2 border-t border-slate-800/70">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-slate-200 font-medium">Google GNM v4</span>
                  <div className="flex items-center gap-2 shrink-0">
                    <span
                      className={`font-mono-tabular ${
                        gnmInstalled && diag?.gnmPkgInstalled ? 'text-emerald-400' : 'text-amber-300'
                      }`}
                    >
                      {gnmInstalled
                        ? diag?.gnmPkgInstalled
                          ? 'Engine Ready'
                          : 'Weights Cached'
                        : 'Fallback Active'}
                    </span>
                    {!gnmInstalled && (
                      <button
                        type="button"
                        disabled={downloadingModelId !== null}
                        onClick={() => onDownloadModel('google-gnm-v4')}
                        className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-800/80 hover:bg-slate-700 px-1.5 py-0.5 text-[10px] font-medium text-slate-200 disabled:opacity-50"
                      >
                        {downloadingModelId === 'google-gnm-v4' ? (
                          <Loader2 className="h-2.5 w-2.5 animate-spin" />
                        ) : (
                          <Download className="h-2.5 w-2.5" />
                        )}
                        <span>{downloadingModelId === 'google-gnm-v4' ? 'Pulling…' : 'Get'}</span>
                      </button>
                    )}
                  </div>
                </div>
                {diag?.gnmReason && (
                  <p className="text-[10px] leading-snug text-slate-400">{diag.gnmReason}</p>
                )}
              </div>
            </div>
          ) : (
            <p className="py-2.5 border-b border-slate-800 text-[11px] leading-relaxed text-slate-400">
              {isWaiting
                ? 'Your local GPU bridge is starting in the background. ActionRig will connect automatically as soon as it responds.'
                : 'Using the built-in browser Heavy engine right now. Click Reconnect once the local bridge finishes starting.'}
            </p>
          )}

          <div className="pt-2.5 flex flex-col gap-2">
            {!isConnected && (
              <button
                type="button"
                onClick={onReconnect}
                disabled={cudaStatus.checking}
                className="w-full inline-flex items-center justify-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800/70 hover:bg-slate-700/80 disabled:opacity-50 px-3 py-1.5 text-xs font-medium text-slate-100 transition-colors"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${cudaStatus.checking ? 'animate-spin' : ''}`} />
                <span>{cudaStatus.checking ? 'Checking…' : 'Reconnect'}</span>
              </button>
            )}

            {isLocalHttp && !confirmShutdown && (
              <button
                type="button"
                onClick={() => setConfirmShutdown(true)}
                className="w-full inline-flex items-center justify-center gap-1.5 rounded-lg border border-red-500/30 bg-red-500/10 hover:bg-red-500/20 px-3 py-1.5 text-xs font-medium text-red-200 transition-colors"
              >
                <Power className="h-3.5 w-3.5" />
                <span>Shut Down Studio</span>
              </button>
            )}

            {isLocalHttp && confirmShutdown && (
              <div className="rounded-lg border border-red-500/35 bg-red-950/30 p-2 space-y-2">
                <p className="text-[11px] text-red-100 leading-snug">
                  Stop both the local GPU bridge and this app server?
                </p>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => {
                      setOpen(false);
                      setConfirmShutdown(false);
                      onShutdownStudio();
                    }}
                    className="flex-1 rounded-md bg-red-600 hover:bg-red-500 px-2.5 py-1.5 text-[11px] font-medium text-white transition-colors"
                  >
                    Confirm Shut Down
                  </button>
                  <button
                    type="button"
                    onClick={() => setConfirmShutdown(false)}
                    className="rounded-md border border-slate-700 hover:bg-slate-800 px-2.5 py-1.5 text-[11px] text-slate-300 transition-colors"
                  >
                    Cancel
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
