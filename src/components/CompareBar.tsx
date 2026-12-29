import { useEffect, useState } from 'react';
import { Columns2, Layers, X } from 'lucide-react';
import type { CompareMode, MotionTake } from '../types/mocap';

interface CompareBarProps {
  activeTake: MotionTake | null;
  compareTake: MotionTake | null;
  takes: MotionTake[];
  compareMode: CompareMode;
  compareDeltaCmRef: React.MutableRefObject<number | null>;
  hasMatchingEnginePair: boolean;
  onChangeCompareMode: (mode: CompareMode) => void;
  onSelectCompareTake: (takeId: string) => void;
}

/**
 * Contextual top-center Engine Compare HUD.
 * Appears ONLY when Compare Mode is active OR when two takes share the same source video,
 * keeping the viewport completely uncluttered during normal solo editing.
 */
export function CompareBar({
  activeTake,
  compareTake,
  takes,
  compareMode,
  compareDeltaCmRef,
  hasMatchingEnginePair,
  onChangeCompareMode,
  onSelectCompareTake,
}: CompareBarProps) {
  const [deltaCm, setDeltaCm] = useState<number | null>(null);

  useEffect(() => {
    if (compareMode === 'off') {
      setDeltaCm(null);
      return;
    }
    const id = window.setInterval(() => {
      setDeltaCm(compareDeltaCmRef.current);
    }, 120);
    return () => window.clearInterval(id);
  }, [compareDeltaCmRef, compareMode]);

  const otherTakes = takes.filter((t) => t.id !== activeTake?.id);
  const shouldShow = compareMode !== 'off' || (hasMatchingEnginePair && otherTakes.length > 0);
  if (!shouldShow || !activeTake || otherTakes.length === 0) return null;

  return (
    <div className="fixed top-4 left-1/2 -translate-x-1/2 z-20 flex flex-wrap items-center justify-center gap-2 rounded-xl border border-slate-800/90 bg-[#0d1016]/95 px-2.5 py-1.5 shadow-2xl max-w-[calc(100vw-2rem)]">
      {/* Mode selector */}
      <div className="flex items-center gap-1 rounded-lg bg-[#151a23] p-0.5 text-xs">
        <button
          type="button"
          onClick={() => onChangeCompareMode('side-by-side')}
          className={`flex items-center gap-1.5 rounded-md px-2.5 py-1 font-medium transition-colors whitespace-nowrap ${
            compareMode === 'side-by-side'
              ? 'bg-[#222938] text-white'
              : 'text-slate-400 hover:text-slate-200'
          }`}
        >
          <Columns2 className="w-3.5 h-3.5" />
          <span>Side-by-Side</span>
        </button>
        <button
          type="button"
          onClick={() => onChangeCompareMode('ghost')}
          className={`flex items-center gap-1.5 rounded-md px-2.5 py-1 font-medium transition-colors whitespace-nowrap ${
            compareMode === 'ghost'
              ? 'bg-[#222938] text-white'
              : 'text-slate-400 hover:text-slate-200'
          }`}
        >
          <Layers className="w-3.5 h-3.5" />
          <span>Ghost Overlay</span>
        </button>
      </div>

      {/* Engine A (Amber) vs Engine B (Cyan) Legend & Selector */}
      {compareMode !== 'off' && (
        <>
          <div className="flex items-center gap-1.5 text-xs text-slate-300 pl-1">
            <span className="h-2 w-2 rounded-xs bg-amber-400 shrink-0" aria-hidden="true" />
            <span className="max-w-[130px] truncate">{activeTake.engineLabel || activeTake.name}</span>
          </div>

          <span className="text-xs text-slate-600">vs</span>

          <div className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-xs bg-cyan-400 shrink-0" aria-hidden="true" />
            <select
              aria-label="Compare engine take"
              value={compareTake?.id || otherTakes[0]?.id || ''}
              onChange={(e) => onSelectCompareTake(e.target.value)}
              className="rounded-md border border-slate-700 bg-[#151a23] px-2 py-1 text-xs text-slate-100 focus:border-cyan-400 focus:outline-none max-w-[180px]"
            >
              {otherTakes.map((t) => (
                <option key={t.id} value={t.id}>
                  {t.name}
                </option>
              ))}
            </select>
          </div>

          {deltaCm !== null && (
            <span
              title="Average 3D joint divergence between Engine A and Engine B"
              className="font-mono-tabular text-xs text-slate-300 border-l border-slate-800 pl-2 whitespace-nowrap"
            >
              Δ {deltaCm.toFixed(1)} cm
            </span>
          )}

          <button
            type="button"
            onClick={() => onChangeCompareMode('off')}
            aria-label="Exit compare mode"
            className="flex h-6 w-6 items-center justify-center rounded-md text-slate-400 hover:bg-slate-800 hover:text-white transition-colors"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </>
      )}
    </div>
  );
}
