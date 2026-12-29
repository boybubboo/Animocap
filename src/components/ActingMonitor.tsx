import { useEffect, useRef } from 'react';
import { X, Video } from 'lucide-react';
import type { PoseLandmark3D } from '../types/mocap';

interface ActingMonitorProps {
  visible: boolean;
  mode: 'webcam' | 'video';
  videoRef: React.RefObject<HTMLVideoElement | null>;
  videoUrl?: string;
  overlayLandmarks: PoseLandmark3D[] | null;
  mirror: boolean;
  isRecording: boolean;
  countdown: number | null;
  recordingSeconds: number;
  onClose: () => void;
}

const POSE_CONNECTIONS: [number, number][] = [
  [11, 12],
  [11, 23],
  [12, 24],
  [23, 24],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
  [23, 25],
  [25, 27],
  [24, 26],
  [26, 28],
  [27, 31],
  [28, 32],
  [0, 11],
  [0, 12],
];

export function ActingMonitor({
  visible,
  mode,
  videoRef,
  videoUrl,
  overlayLandmarks,
  mirror,
  isRecording,
  countdown,
  recordingSeconds,
  onClose,
}: ActingMonitorProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!overlayLandmarks || overlayLandmarks.length < 33) return;

    const w = canvas.width;
    const h = canvas.height;

    const toPt = (lm: PoseLandmark3D) => ({
      x: (mirror ? 1 - lm.x : lm.x) * w,
      y: lm.y * h,
      vis: lm.visibility ?? 1,
    });

    ctx.lineWidth = 2;
    ctx.strokeStyle = 'rgba(245, 158, 11, 0.9)';
    for (const [a, b] of POSE_CONNECTIONS) {
      const pa = toPt(overlayLandmarks[a]);
      const pb = toPt(overlayLandmarks[b]);
      if (pa.vis < 0.25 || pb.vis < 0.25) continue;
      ctx.beginPath();
      ctx.moveTo(pa.x, pa.y);
      ctx.lineTo(pb.x, pb.y);
      ctx.stroke();
    }

    ctx.fillStyle = '#f8fafc';
    for (const idx of [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]) {
      const p = toPt(overlayLandmarks[idx]);
      if (p.vis < 0.25) continue;
      ctx.beginPath();
      ctx.arc(p.x, p.y, 3, 0, Math.PI * 2);
      ctx.fill();
    }
  }, [overlayLandmarks, mirror]);

  if (!visible) return null;

  return (
    <div className="fixed top-16 right-5 z-20 w-72 overflow-hidden rounded-xl border border-slate-700/80 bg-[#0e1117] shadow-2xl">
      <div className="flex items-center justify-between px-3 py-2 border-b border-slate-800">
        <div className="flex items-center gap-2 text-xs text-slate-300">
          <Video className="w-3.5 h-3.5 text-amber-400" />
          <span className="font-medium">
            {mode === 'webcam' ? (isRecording ? `Recording ${recordingSeconds.toFixed(1)}s` : 'Camera Capture') : 'Acting Reference'}
          </span>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close acting monitor"
          className="p-1 text-slate-400 hover:text-white rounded transition-colors"
        >
          <X className="w-3.5 h-3.5" />
        </button>
      </div>

      <div className="relative aspect-video bg-black">
        <video
          ref={videoRef}
          src={mode === 'video' ? videoUrl : undefined}
          muted
          playsInline
          autoPlay={mode === 'webcam'}
          loop={mode === 'video'}
          className={`w-full h-full object-cover ${mirror ? '-scale-x-100' : ''}`}
        />
        <canvas
          ref={canvasRef}
          width={320}
          height={180}
          className="pointer-events-none absolute inset-0 w-full h-full"
        />

        {countdown !== null && (
          <div className="absolute inset-0 flex items-center justify-center bg-black/65">
            <span className="font-display text-5xl font-bold text-amber-400 font-mono-tabular">{countdown}</span>
          </div>
        )}
      </div>
    </div>
  );
}
