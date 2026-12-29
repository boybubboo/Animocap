import { useEffect, useRef, useState } from 'react';
import { Eye, EyeOff, Maximize2, Minimize2, Video, X } from 'lucide-react';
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
  isPlaying: boolean;
  isLooping: boolean;
  playbackSpeed: number;
  currentTimeRef: React.MutableRefObject<number>;
  seekVersion: number;
  onPlaybackEnd: () => void;
  onClose: () => void;
}

const POSE_CONNECTIONS: [number, number][] = [
  [11, 12],
  [11, 23],
  [12, 24],
  [23, 24],
  [11, 13],
  [13, 15],
  [15, 19],
  [15, 17],
  [12, 14],
  [14, 16],
  [16, 20],
  [16, 18],
  [23, 25],
  [25, 27],
  [27, 29],
  [27, 31],
  [24, 26],
  [26, 28],
  [28, 30],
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
  isPlaying,
  isLooping,
  playbackSpeed,
  currentTimeRef,
  seekVersion,
  onPlaybackEnd,
  onClose,
}: ActingMonitorProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [expanded, setExpanded] = useState(false);
  const [showOverlay, setShowOverlay] = useState(true);

  // Effect 1: Control play / pause / speed ONLY — never forcibly seek video.currentTime during continuous playback
  useEffect(() => {
    if (!visible || mode !== 'video') return;
    const video = videoRef.current;
    if (!video || !videoUrl) return;

    const syncPlayState = () => {
      video.playbackRate = playbackSpeed;
      if (isPlaying) {
        if (video.ended) {
          try {
            video.currentTime = 0;
          } catch {
            // ignore
          }
        }
        if (video.paused) {
          video.play().catch(() => {});
        }
      } else if (!video.paused) {
        video.pause();
      }
    };

    if (video.readyState >= 1) {
      syncPlayState();
    } else {
      const onLoaded = () => syncPlayState();
      video.addEventListener('loadedmetadata', onLoaded, { once: true });
      return () => video.removeEventListener('loadedmetadata', onLoaded);
    }
  }, [visible, mode, videoRef, videoUrl, isPlaying, playbackSpeed]);

  // Effect 2: Explicit seek ONLY when user drags the timeline scrubber or switches/loads a take (seekVersion)
  useEffect(() => {
    if (!visible || mode !== 'video') return;
    const video = videoRef.current;
    if (!video || video.readyState < 1) return;
    const target = currentTimeRef.current;
    const dur = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : target;
    const clamped = Math.max(0, Math.min(target, Math.max(0, dur - 0.02)));
    if (Math.abs(video.currentTime - clamped) > 0.03) {
      try {
        video.currentTime = clamped;
      } catch {
        // ignore
      }
    }
  }, [seekVersion, visible, mode, videoRef, currentTimeRef]);

  // Draw pixel-accurate 2D skeleton aligned to the actual object-contain video rectangle
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    if (!showOverlay || !overlayLandmarks || overlayLandmarks.length < 33) return;

    let rx = 0;
    let ry = 0;
    let rw = w;
    let rh = h;
    const video = videoRef.current;
    if (video && video.videoWidth > 0 && video.videoHeight > 0) {
      const vAspect = video.videoWidth / video.videoHeight;
      const cAspect = w / h;
      if (vAspect > cAspect) {
        rw = w;
        rh = w / vAspect;
        ry = (h - rh) * 0.5;
      } else {
        rh = h;
        rw = h * vAspect;
        rx = (w - rw) * 0.5;
      }
    }

    const toPt = (lm: PoseLandmark3D) => ({
      x: rx + (mirror ? 1 - lm.x : lm.x) * rw,
      y: ry + lm.y * rh,
      vis: lm.visibility ?? 1,
    });

    ctx.lineWidth = 2;
    ctx.strokeStyle = 'rgba(245, 158, 11, 0.92)';
    for (const [a, b] of POSE_CONNECTIONS) {
      const pa = toPt(overlayLandmarks[a]);
      const pb = toPt(overlayLandmarks[b]);
      if (pa.vis < 0.2 || pb.vis < 0.2) continue;
      ctx.beginPath();
      ctx.moveTo(pa.x, pa.y);
      ctx.lineTo(pb.x, pb.y);
      ctx.stroke();
    }

    ctx.fillStyle = '#f8fafc';
    for (const idx of [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 31, 32]) {
      const p = toPt(overlayLandmarks[idx]);
      if (p.vis < 0.2) continue;
      ctx.beginPath();
      ctx.arc(p.x, p.y, 2.8, 0, Math.PI * 2);
      ctx.fill();
    }
  }, [overlayLandmarks, mirror, videoRef, expanded, showOverlay]);

  if (!visible) return null;

  return (
    <div
      className={`fixed top-14 right-3 sm:top-16 sm:right-5 z-20 overflow-hidden rounded-xl border border-slate-700/80 bg-[#0e1117] shadow-2xl transition-all duration-200 ${
        expanded ? 'w-[min(420px,90vw)]' : 'w-44 sm:w-72'
      }`}
    >
      <div className="flex items-center justify-between px-3 py-2 border-b border-slate-800">
        <div className="flex items-center gap-2 text-xs text-slate-300 min-w-0">
          <Video className="w-3.5 h-3.5 text-amber-400 shrink-0" />
          <span className="font-medium truncate">
            {mode === 'webcam'
              ? isRecording
                ? `Recording ${recordingSeconds.toFixed(1)}s`
                : 'Camera Capture'
              : 'Acting Reference'}
          </span>
        </div>
        <div className="flex items-center gap-1 shrink-0">
          <button
            type="button"
            onClick={() => setShowOverlay((s) => !s)}
            aria-label={showOverlay ? 'Hide 2D skeleton overlay' : 'Show 2D skeleton overlay'}
            title={showOverlay ? 'Hide 2D overlay' : 'Show 2D overlay'}
            className={`p-1 rounded transition-colors ${showOverlay ? 'text-amber-400 hover:text-amber-300' : 'text-slate-500 hover:text-slate-200'}`}
          >
            {showOverlay ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
          </button>
          <button
            type="button"
            onClick={() => setExpanded((e) => !e)}
            aria-label={expanded ? 'Compact monitor' : 'Expand monitor'}
            title={expanded ? 'Compact view' : 'Expand side-by-side view'}
            className="p-1 text-slate-400 hover:text-white rounded transition-colors"
          >
            {expanded ? <Minimize2 className="w-3.5 h-3.5" /> : <Maximize2 className="w-3.5 h-3.5" />}
          </button>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close acting monitor"
            className="p-1 text-slate-400 hover:text-white rounded transition-colors"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      <div className={`relative bg-black ${expanded ? 'aspect-[4/3]' : 'aspect-video'}`}>
        <video
          key={mode === 'video' ? videoUrl || 'video-empty' : 'webcam-live'}
          ref={videoRef}
          src={mode === 'video' ? videoUrl : undefined}
          muted
          playsInline
          autoPlay={mode === 'webcam' || (mode === 'video' && isPlaying)}
          loop={mode === 'video' && isLooping}
          preload="auto"
          onLoadedData={(e) => {
            if (mode !== 'video') return;
            const v = e.currentTarget;
            v.playbackRate = playbackSpeed;
            const target = currentTimeRef.current;
            const dur = Number.isFinite(v.duration) && v.duration > 0 ? v.duration : target;
            try {
              v.currentTime = Math.max(0, Math.min(target, Math.max(0, dur - 0.02)));
            } catch {
              // ignore
            }
            if (isPlaying && v.paused) {
              v.play().catch(() => {});
            }
          }}
          onEnded={() => {
            if (mode === 'video' && !isLooping) {
              onPlaybackEnd();
            }
          }}
          className={`w-full h-full object-contain ${mirror ? '-scale-x-100' : ''}`}
        />
        <canvas
          ref={canvasRef}
          width={expanded ? 480 : 320}
          height={expanded ? 360 : 180}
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
