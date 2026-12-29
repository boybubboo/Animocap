import { useEffect, useRef, useState } from 'react';
import { ChevronDown, ChevronUp, Focus, Smile } from 'lucide-react';
import type { FaceBlendshapes } from '../types/mocap';

interface FaceMonitorProps {
  visible: boolean;
  engineLabel: string;
  activeFaceRef: React.MutableRefObject<FaceBlendshapes | null>;
  onFocusFaceCamera: () => void;
}

/**
 * Contextual Google GNM / 52-Blendshape Face Performance Monitor.
 * Only renders when facial capture is active (Google GNM take or live face tracking).
 * Draws a crisp 60fps parametric expression preview on HTML5 Canvas directly from activeFaceRef
 * to keep React re-renders at zero during playback.
 */
export function FaceMonitor({
  visible,
  engineLabel,
  activeFaceRef,
  onFocusFaceCamera,
}: FaceMonitorProps) {
  const [collapsed, setCollapsed] = useState(false);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const barRefs = useRef<Record<string, HTMLDivElement | null>>({});
  const valRefs = useRef<Record<string, HTMLSpanElement | null>>({});

  useEffect(() => {
    if (!visible || collapsed) return;
    let rafId = 0;

    const draw = () => {
      const face = activeFaceRef.current;
      const val = (k: string) => Math.max(0, Math.min(1, face?.[k] ?? 0));

      const jaw = val('jawOpen');
      const smile = (val('mouthSmileLeft') + val('mouthSmileRight')) * 0.5;
      const frown = (val('mouthFrownLeft') + val('mouthFrownRight')) * 0.5;
      const pucker = val('mouthPucker');
      const blinkL = val('eyeBlinkLeft');
      const blinkR = val('eyeBlinkRight');
      const wideL = val('eyeWideLeft');
      const wideR = val('eyeWideRight');
      const browUp = Math.max(val('browInnerUp'), (val('browOuterUpLeft') + val('browOuterUpRight')) * 0.5);
      const browDown = (val('browDownLeft') + val('browDownRight')) * 0.5;
      const lookX = (val('eyeLookOutLeft') - val('eyeLookInLeft') + val('eyeLookInRight') - val('eyeLookOutRight')) * 0.5;
      const lookY = (val('eyeLookUpLeft') - val('eyeLookDownLeft') + val('eyeLookUpRight') - val('eyeLookDownRight')) * 0.5;

      // Update metric bars directly (zero React re-render overhead)
      const metrics: Record<string, number> = {
        jaw,
        smile,
        blink: Math.max(blinkL, blinkR),
        brow: Math.max(browUp, browDown),
      };
      for (const [k, v] of Object.entries(metrics)) {
        const bar = barRefs.current[k];
        if (bar) bar.style.width = `${Math.round(v * 100)}%`;
        const label = valRefs.current[k];
        if (label) label.textContent = `${Math.round(v * 100)}%`;
      }

      // Draw crisp industrial-design facial wireframe readout
      const canvas = canvasRef.current;
      if (canvas) {
        const ctx = canvas.getContext('2d');
        if (ctx) {
          const w = canvas.width;
          const h = canvas.height;
          ctx.clearRect(0, 0, w, h);

          const cx = w * 0.5;
          const cy = h * 0.48;

          // Subtle head silhouette contour
          ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
          ctx.lineWidth = 1.25;
          ctx.beginPath();
          ctx.ellipse(cx, cy, 42, 52, 0, 0, Math.PI * 2);
          ctx.stroke();

          // Articulated Brows
          const browBaseY = cy - 18;
          const browLift = (browUp * 7) - (browDown * 6);
          const browTilt = browDown * 4 - val('browInnerUp') * 3;
          ctx.strokeStyle = face ? '#22d3ee' : 'rgba(148, 163, 184, 0.35)';
          ctx.lineWidth = 2.2;
          ctx.lineCap = 'round';
          // Left viewer / right actor side
          ctx.beginPath();
          ctx.moveTo(cx - 28, browBaseY - browLift + browTilt * 0.3);
          ctx.quadraticCurveTo(cx - 18, browBaseY - browLift - 3, cx - 8, browBaseY - browLift + browTilt);
          ctx.stroke();
          ctx.beginPath();
          ctx.moveTo(cx + 8, browBaseY - browLift + browTilt);
          ctx.quadraticCurveTo(cx + 18, browBaseY - browLift - 3, cx + 28, browBaseY - browLift + browTilt * 0.3);
          ctx.stroke();

          // Eyes + Pupils
          const drawEye = (ex: number, blink: number, wide: number) => {
            const ry = Math.max(1.1, 6.2 * (1 - blink * 0.9 + wide * 0.3));
            ctx.strokeStyle = face ? '#f59e0b' : 'rgba(148, 163, 184, 0.4)';
            ctx.lineWidth = 1.6;
            ctx.beginPath();
            ctx.ellipse(ex, cy - 5, 9.5, ry, 0, 0, Math.PI * 2);
            ctx.stroke();

            if (ry > 2.2) {
              ctx.fillStyle = face ? '#fbbf24' : 'rgba(148, 163, 184, 0.35)';
              ctx.beginPath();
              ctx.arc(ex + lookX * 3.5, cy - 5 - lookY * 2.2, Math.min(2.6, ry * 0.65), 0, Math.PI * 2);
              ctx.fill();
            }
          };
          drawEye(cx - 17, blinkR, wideR);
          drawEye(cx + 17, blinkL, wideL);

          // Expressive Mouth & Jaw Contour
          const mouthY = cy + 21;
          const halfW = 16 * (1 + smile * 0.2 - pucker * 0.42);
          const cornerLift = (smile - frown) * 6.5;
          const openH = 1.5 + jaw * 17;

          ctx.strokeStyle = face ? '#f59e0b' : 'rgba(148, 163, 184, 0.4)';
          ctx.fillStyle = face ? 'rgba(245, 158, 11, 0.14)' : 'rgba(148, 163, 184, 0.06)';
          ctx.lineWidth = 1.8;
          ctx.beginPath();
          ctx.moveTo(cx - halfW, mouthY - cornerLift);
          ctx.quadraticCurveTo(cx, mouthY - 2 - jaw * 2, cx + halfW, mouthY - cornerLift);
          ctx.quadraticCurveTo(cx, mouthY + openH, cx - halfW, mouthY - cornerLift);
          ctx.closePath();
          ctx.fill();
          ctx.stroke();
        }
      }

      rafId = requestAnimationFrame(draw);
    };

    rafId = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(rafId);
  }, [activeFaceRef, collapsed, visible]);

  if (!visible) return null;

  return (
    <aside
      aria-label="Google GNM Facial Performance Monitor"
      className="fixed left-4 top-20 z-20 w-52 overflow-hidden rounded-xl border border-slate-800/90 bg-[#0d1016]/95 shadow-2xl"
    >
      <div className="flex items-center justify-between border-b border-slate-800/80 px-2.5 py-1.5">
        <div className="flex items-center gap-1.5 min-w-0">
          <Smile className="w-3.5 h-3.5 text-cyan-400 shrink-0" />
          <span className="text-[11px] font-medium text-slate-200 truncate">Face · {engineLabel}</span>
        </div>
        <div className="flex items-center gap-1 shrink-0">
          <button
            type="button"
            onClick={onFocusFaceCamera}
            title="Zoom camera to character face"
            aria-label="Zoom camera to character face"
            className="flex h-6 w-6 items-center justify-center rounded text-slate-400 hover:bg-slate-800 hover:text-amber-300 transition-colors"
          >
            <Focus className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setCollapsed((c) => !c)}
            aria-label={collapsed ? 'Expand face monitor' : 'Collapse face monitor'}
            className="flex h-6 w-6 items-center justify-center rounded text-slate-400 hover:bg-slate-800 hover:text-slate-200 transition-colors"
          >
            {collapsed ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronUp className="w-3.5 h-3.5" />}
          </button>
        </div>
      </div>

      {!collapsed && (
        <div className="p-2.5 space-y-2">
          <div className="flex items-center justify-center rounded-lg bg-[#121721] border border-slate-800/70 py-1">
            <canvas ref={canvasRef} width={160} height={112} className="w-[160px] h-[112px]" />
          </div>

          <div className="space-y-1.5 text-[11px]">
            {(
              [
                { key: 'jaw', label: 'Jaw Open' },
                { key: 'smile', label: 'Smile' },
                { key: 'blink', label: 'Blink' },
                { key: 'brow', label: 'Brow' },
              ] as const
            ).map(({ key, label }) => (
              <div key={key} className="space-y-0.5">
                <div className="flex items-center justify-between text-slate-400">
                  <span>{label}</span>
                  <span
                    ref={(el) => {
                      valRefs.current[key] = el;
                    }}
                    className="font-mono-tabular text-slate-200"
                  >
                    0%
                  </span>
                </div>
                <div className="h-1 w-full rounded-sm bg-slate-800 overflow-hidden">
                  <div
                    ref={(el) => {
                      barRefs.current[key] = el;
                    }}
                    className="h-full bg-cyan-400 transition-[width] duration-75"
                    style={{ width: '0%' }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </aside>
  );
}
