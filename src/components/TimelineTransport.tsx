import { Pause, Play, Repeat } from 'lucide-react';
import type { MotionTake } from '../types/mocap';

interface TimelineTransportProps {
  activeTake: MotionTake | null;
  isWebcamActive: boolean;
  isPlaying: boolean;
  onTogglePlay: () => void;
  isLooping: boolean;
  onToggleLoop: () => void;
  playbackSpeed: number;
  onChangeSpeed: (speed: number) => void;
  currentTime: number;
  onSeek: (timeSec: number) => void;
  attachedBelowDrawer: boolean;
}

function formatTimecode(sec: number): string {
  const safe = Number.isFinite(sec) && sec > 0 ? sec : 0;
  const mins = Math.floor(safe / 60);
  const secs = Math.floor(safe % 60);
  const frames = Math.floor((safe % 1) * 30);
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}.${String(frames).padStart(2, '0')}`;
}

export function TimelineTransport({
  activeTake,
  isWebcamActive,
  isPlaying,
  onTogglePlay,
  isLooping,
  onToggleLoop,
  playbackSpeed,
  onChangeSpeed,
  currentTime,
  onSeek,
  attachedBelowDrawer,
}: TimelineTransportProps) {
  const duration = activeTake?.duration ?? 0;
  const disabled = !activeTake || isWebcamActive;

  return (
    <div
      className={`flex flex-wrap sm:flex-nowrap items-center gap-x-2.5 gap-y-2 sm:gap-3 border border-slate-800 bg-[#0e1117] px-3 sm:px-4 py-2 shadow-2xl ${
        attachedBelowDrawer ? 'rounded-b-xl border-t-slate-800/80' : 'rounded-xl'
      }`}
    >
      <button
        type="button"
        onClick={onTogglePlay}
        disabled={disabled}
        aria-label={isPlaying ? 'Pause' : 'Play'}
        title={isPlaying ? 'Pause (Space)' : 'Play (Space)'}
        className={`flex h-8 w-8 items-center justify-center rounded-lg transition-colors shrink-0 disabled:opacity-40 focus-visible:outline-2 focus-visible:outline-amber-500 ${
          isPlaying
            ? 'bg-amber-500/20 text-amber-300 hover:bg-amber-500/30'
            : 'bg-[#19202d] text-slate-100 hover:bg-[#232c3d]'
        }`}
      >
        {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5 ml-0.5" />}
      </button>

      <span className="font-mono-tabular text-xs text-slate-300 shrink-0 w-[58px]">
        {formatTimecode(currentTime)}
      </span>

      <input
        type="range"
        min={0}
        max={Math.max(0.1, duration)}
        step={0.01}
        value={Math.min(currentTime, duration)}
        disabled={disabled}
        onChange={(e) => onSeek(Number(e.target.value))}
        aria-label="Timeline scrubber"
        className="studio-slider flex-1 min-w-[96px] w-full"
      />

      <span className="font-mono-tabular text-xs text-slate-500 text-right shrink-0 w-[58px]">
        {formatTimecode(duration)}
      </span>

      <div className="flex items-center gap-1.5 ml-auto sm:ml-0 shrink-0">
        <button
          type="button"
          onClick={onToggleLoop}
          aria-label="Toggle loop"
          title={isLooping ? 'Loop on' : 'Loop off'}
          className={`flex h-8 w-8 items-center justify-center rounded-lg transition-colors shrink-0 focus-visible:outline-2 focus-visible:outline-amber-500 ${
            isLooping ? 'bg-amber-500/15 text-amber-400' : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/70'
          }`}
        >
          <Repeat className="w-3.5 h-3.5" />
        </button>

        <select
          aria-label="Playback speed"
          value={playbackSpeed}
          onChange={(e) => onChangeSpeed(Number(e.target.value))}
          className="rounded-lg border border-slate-800 bg-[#151a23] px-2 py-1.5 text-xs font-mono-tabular text-slate-300 focus:border-amber-500 focus:outline-none"
        >
          <option value={0.25}>0.25x</option>
          <option value={0.5}>0.5x</option>
          <option value={1}>1.0x</option>
          <option value={1.5}>1.5x</option>
        </select>
      </div>
    </div>
  );
}
