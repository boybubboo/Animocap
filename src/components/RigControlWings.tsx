import { useState } from 'react';
import {
  ChevronDown,
  ChevronUp,
  Crosshair,
  FlipHorizontal2,
  Lock,
  PersonStanding,
  RotateCcw,
  SlidersHorizontal,
  Unlock,
} from 'lucide-react';
import {
  CANONICAL_BONE_LIST,
  DEFAULT_BONE_OFFSET,
  DEFAULT_RIG_STRUCTURE,
  type BoneMapping,
  type BoneOffsetConfig,
  type CanonicalBoneId,
  type RigInfo,
  type RigStructureOffsets,
  type SolverSettings,
} from '../types/mocap';

interface RigControlWingsProps {
  visible: boolean;
  rigInfo: RigInfo | null;
  solverSettings: SolverSettings;
  boneMapping: BoneMapping;
  canCaptureStillPose: boolean;
  onUpdateStructure: (patch: Partial<RigStructureOffsets>) => void;
  onResetStructure: () => void;
  onUpdateBoneOffset: (boneId: CanonicalBoneId, patch: Partial<BoneOffsetConfig>, mirrorPair: boolean) => void;
  onResetBoneOffset: (boneId: CanonicalBoneId, mirrorPair: boolean) => void;
  onResetAllBones: () => void;
  onCaptureStillPose: () => void;
  onClearStillPose: () => void;
  onTogglePreviewRestPose: () => void;
}

const MIRROR_BONE_PAIR: Partial<Record<CanonicalBoneId, CanonicalBoneId>> = {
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
};

// Interactive front-facing humanoid rig node positions (Viewer Left = Character Right, Viewer Right = Character Left)
const BONE_MAP_NODES: Array<{ id: CanonicalBoneId; x: number; y: number; r: number }> = [
  { id: 'head', x: 90, y: 18, r: 6.5 },
  { id: 'neck', x: 90, y: 34, r: 4.5 },
  { id: 'chest', x: 90, y: 53, r: 6 },
  { id: 'spine', x: 90, y: 74, r: 5 },
  { id: 'hips', x: 90, y: 94, r: 6.5 },

  // Character Right Arm (Left side of front-facing diagram)
  { id: 'rightShoulder', x: 68, y: 46, r: 4.5 },
  { id: 'rightUpperArm', x: 48, y: 54, r: 5 },
  { id: 'rightLowerArm', x: 32, y: 77, r: 4.8 },
  { id: 'rightHand', x: 22, y: 99, r: 4.8 },

  // Character Left Arm (Right side of front-facing diagram)
  { id: 'leftShoulder', x: 112, y: 46, r: 4.5 },
  { id: 'leftUpperArm', x: 132, y: 54, r: 5 },
  { id: 'leftLowerArm', x: 148, y: 77, r: 4.8 },
  { id: 'leftHand', x: 158, y: 99, r: 4.8 },

  // Character Right Leg
  { id: 'rightUpperLeg', x: 74, y: 108, r: 5.2 },
  { id: 'rightLowerLeg', x: 70, y: 136, r: 4.8 },
  { id: 'rightFoot', x: 66, y: 162, r: 5.2 },

  // Character Left Leg
  { id: 'leftUpperLeg', x: 106, y: 108, r: 5.2 },
  { id: 'leftLowerLeg', x: 110, y: 136, r: 4.8 },
  { id: 'leftFoot', x: 114, y: 162, r: 5.2 },
];

const BONE_MAP_LINKS: Array<[CanonicalBoneId, CanonicalBoneId]> = [
  ['head', 'neck'],
  ['neck', 'chest'],
  ['chest', 'spine'],
  ['spine', 'hips'],
  ['chest', 'rightShoulder'],
  ['rightShoulder', 'rightUpperArm'],
  ['rightUpperArm', 'rightLowerArm'],
  ['rightLowerArm', 'rightHand'],
  ['chest', 'leftShoulder'],
  ['leftShoulder', 'leftUpperArm'],
  ['leftUpperArm', 'leftLowerArm'],
  ['leftLowerArm', 'leftHand'],
  ['hips', 'rightUpperLeg'],
  ['rightUpperLeg', 'rightLowerLeg'],
  ['rightLowerLeg', 'rightFoot'],
  ['hips', 'leftUpperLeg'],
  ['leftUpperLeg', 'leftLowerLeg'],
  ['leftLowerLeg', 'leftFoot'],
];

const NODE_LOOKUP = Object.fromEntries(BONE_MAP_NODES.map((n) => [n.id, n])) as Record<
  CanonicalBoneId,
  { id: CanonicalBoneId; x: number; y: number; r: number }
>;

function isBoneModified(cfg?: BoneOffsetConfig): boolean {
  if (!cfg) return false;
  return (
    cfg.locked ||
    Math.abs(cfg.pitchDeg) > 0.1 ||
    Math.abs(cfg.yawDeg) > 0.1 ||
    Math.abs(cfg.rollDeg) > 0.1 ||
    Math.abs(cfg.gain - 1.0) > 0.01
  );
}

interface PrecisionSliderProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  defaultValue: number;
  formatValue: (v: number) => string;
  disabled?: boolean;
  accent?: 'amber' | 'cyan';
  onChange: (v: number) => void;
}

function PrecisionSlider({
  label,
  value,
  min,
  max,
  step,
  defaultValue,
  formatValue,
  disabled = false,
  accent = 'amber',
  onChange,
}: PrecisionSliderProps) {
  const modified = Math.abs(value - defaultValue) > step * 0.5;
  return (
    <div className={`space-y-1 ${disabled ? 'opacity-45 pointer-events-none' : ''}`}>
      <div className="flex items-center justify-between text-[11px]">
        <button
          type="button"
          onClick={() => onChange(defaultValue)}
          title="Click label to reset to default"
          className={`text-left transition-colors ${
            modified ? 'text-slate-100 hover:text-amber-300' : 'text-slate-400 hover:text-slate-200'
          }`}
        >
          {label}
        </button>
        <span
          className={`font-mono-tabular ${
            modified ? (accent === 'cyan' ? 'text-cyan-300' : 'text-amber-300') : 'text-slate-300'
          }`}
        >
          {formatValue(value)}
        </span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        onChange={(e) => onChange(Number(e.target.value))}
        className={`w-full h-1.5 rounded-lg appearance-none bg-slate-800 cursor-pointer ${
          accent === 'cyan' ? 'accent-cyan-400' : 'accent-amber-500'
        }`}
      />
    </div>
  );
}

/**
 * Symmetrical Left & Right Bottom-Half Rig Control Wings:
 *  - Left Bottom Wing: Still-Pose Neutral Calibration + Global Rig Shape & Floor Structure
 *  - Right Bottom Wing: Interactive Humanoid Bone Picker + Per-Bone Pitch/Yaw/Roll, Gain & Lock
 */
export function RigControlWings({
  visible,
  rigInfo,
  solverSettings,
  boneMapping,
  canCaptureStillPose,
  onUpdateStructure,
  onResetStructure,
  onUpdateBoneOffset,
  onResetBoneOffset,
  onResetAllBones,
  onCaptureStillPose,
  onClearStillPose,
  onTogglePreviewRestPose,
}: RigControlWingsProps) {
  const [leftCollapsed, setLeftCollapsed] = useState(false);
  const [rightCollapsed, setRightCollapsed] = useState(false);
  const [diagExpanded, setDiagExpanded] = useState(false);
  const [selectedBone, setSelectedBone] = useState<CanonicalBoneId>('leftUpperArm');
  const [mirrorSymmetry, setMirrorSymmetry] = useState(true);

  if (!visible) return null;

  const diag = rigInfo?.diagnostics;
  const showRigDiagnostics = Boolean(
    rigInfo &&
      diag &&
      (rigInfo.format !== 'procedural' ||
        diag.notes.length > 0 ||
        diag.unmappedCoreBones.length > 0)
  );

  const structure = solverSettings.rigStructure || DEFAULT_RIG_STRUCTURE;
  const isStructureModified =
    Math.abs(structure.armSpreadDeg - DEFAULT_RIG_STRUCTURE.armSpreadDeg) > 0.1 ||
    Math.abs((structure.armForwardDeg ?? 0) - DEFAULT_RIG_STRUCTURE.armForwardDeg) > 0.1 ||
    Math.abs((structure.torsoClearanceCm ?? 10) - DEFAULT_RIG_STRUCTURE.torsoClearanceCm) > 0.1 ||
    Math.abs(structure.legSpreadDeg - DEFAULT_RIG_STRUCTURE.legSpreadDeg) > 0.1 ||
    Math.abs(structure.spinePitchDeg - DEFAULT_RIG_STRUCTURE.spinePitchDeg) > 0.1 ||
    Math.abs(structure.floorOffsetCm - DEFAULT_RIG_STRUCTURE.floorOffsetCm) > 0.1 ||
    Math.abs(structure.depthGain - DEFAULT_RIG_STRUCTURE.depthGain) > 0.01;

  const boneOffsets = solverSettings.boneOffsets || {};
  const activeBoneCfg: BoneOffsetConfig = {
    ...DEFAULT_BONE_OFFSET,
    ...(boneOffsets[selectedBone] || {}),
  };
  const selectedMeta = CANONICAL_BONE_LIST.find((b) => b.id === selectedBone);
  const hasMirrorPair = Boolean(MIRROR_BONE_PAIR[selectedBone]);
  const editedBoneCount = CANONICAL_BONE_LIST.filter((b) => isBoneModified(boneOffsets[b.id])).length;
  const cal = solverSettings.stillPoseCalibration;

  return (
    <>
      {/* ==================================================================== */}
      {/* LEFT BOTTOM-HALF WING: Still-Pose Calibration & Rig Shape Structure  */}
      {/* ==================================================================== */}
      <aside
        aria-label="Still-Pose Calibration and Rig Shape Controls"
        className="fixed left-3 sm:left-4 bottom-[184px] xl:bottom-4 z-20 w-[238px] max-h-[48vh] flex flex-col overflow-hidden rounded-xl border border-slate-800/90 bg-[#0d1016]/95 shadow-2xl"
      >
        <div className="flex items-center justify-between border-b border-slate-800/80 px-3 py-2 shrink-0">
          <div className="flex items-center gap-1.5 min-w-0">
            <SlidersHorizontal className="w-3.5 h-3.5 text-amber-400 shrink-0" />
            <span className="text-xs font-medium text-slate-100 truncate">Calibration & Shape</span>
          </div>
          <button
            type="button"
            onClick={() => setLeftCollapsed((c) => !c)}
            aria-label={leftCollapsed ? 'Expand calibration controls' : 'Collapse calibration controls'}
            className="flex h-6 w-6 items-center justify-center rounded text-slate-400 hover:bg-slate-800 hover:text-slate-100 transition-colors shrink-0"
          >
            {leftCollapsed ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
          </button>
        </div>

        {!leftCollapsed && (
          <div className="overflow-y-auto p-3 space-y-3.5">
            {/* Still-Pose Calibration */}
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-medium text-slate-300">Still-Pose Reference</span>
                {cal && (
                  <button
                    type="button"
                    onClick={onClearStillPose}
                    className="text-[11px] text-slate-400 hover:text-red-300 transition-colors whitespace-nowrap"
                  >
                    Clear
                  </button>
                )}
              </div>

              <button
                type="button"
                disabled={!canCaptureStillPose}
                onClick={onCaptureStillPose}
                title="Scrub to a calm standing frame or stand still on camera, then capture to zero out camera tilt, floor line, and neutral head posture"
                className="w-full flex items-center justify-center gap-1.5 rounded-lg bg-amber-500/90 hover:bg-amber-400 disabled:bg-slate-800 disabled:text-slate-500 px-3 py-2 text-xs font-semibold text-slate-950 transition-colors whitespace-nowrap"
              >
                <Crosshair className="w-3.5 h-3.5 shrink-0" />
                <span>{cal ? 'Recapture Still Pose' : 'Capture Still Pose'}</span>
              </button>

              {cal ? (
                <div className="text-[11px] text-slate-400 leading-snug">
                  <span className="text-emerald-400">Active</span>
                  <span aria-hidden="true"> · </span>
                  <span className="font-mono-tabular text-slate-300">{cal.label}</span>
                  <div className="mt-0.5 font-mono-tabular text-[10px] text-slate-500">
                    Torso {Math.round((-cal.torsoPitchOffset * 180) / Math.PI)}° /{' '}
                    {Math.round((-cal.torsoRollOffset * 180) / Math.PI)}° · Head{' '}
                    {Math.round((-cal.headPitchOffset * 180) / Math.PI)}°
                  </div>
                </div>
              ) : (
                <p className="text-[11px] text-slate-500 leading-snug">
                  Pause on a straight standing frame and capture to zero camera tilt, floor line, and head center.
                </p>
              )}

              <button
                type="button"
                onClick={onTogglePreviewRestPose}
                className={`w-full flex items-center justify-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-[11px] font-medium transition-colors whitespace-nowrap ${
                  solverSettings.previewRestPose
                    ? 'border-cyan-400/60 bg-cyan-500/15 text-cyan-200'
                    : 'border-slate-700/80 bg-[#121721] text-slate-300 hover:border-slate-600 hover:text-white'
                }`}
              >
                <PersonStanding className="w-3.5 h-3.5 shrink-0" />
                <span>{solverSettings.previewRestPose ? 'Exit Rest Pose Sculpt' : 'Preview Rest Pose'}</span>
              </button>
            </div>

            <div className="h-px bg-slate-800/80" />

            {/* Global Rig Shape & Proportions */}
            <div className="space-y-2.5">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-medium text-slate-300">Rig Shape Offsets</span>
                {isStructureModified && (
                  <button
                    type="button"
                    onClick={onResetStructure}
                    className="flex items-center gap-1 text-[11px] text-slate-400 hover:text-amber-300 transition-colors"
                  >
                    <RotateCcw className="w-3 h-3" />
                    <span>Reset</span>
                  </button>
                )}
              </div>

              <PrecisionSlider
                label="Torso Shield"
                value={structure.torsoClearanceCm ?? DEFAULT_RIG_STRUCTURE.torsoClearanceCm}
                min={0}
                max={30}
                step={1}
                defaultValue={DEFAULT_RIG_STRUCTURE.torsoClearanceCm}
                formatValue={(v) => (v <= 0 ? 'Off' : `${v} cm`)}
                accent="cyan"
                onChange={(v) => onUpdateStructure({ torsoClearanceCm: v })}
              />

              <PrecisionSlider
                label="Arm Forward"
                value={structure.armForwardDeg ?? DEFAULT_RIG_STRUCTURE.armForwardDeg}
                min={-45}
                max={90}
                step={1}
                defaultValue={DEFAULT_RIG_STRUCTURE.armForwardDeg}
                formatValue={(v) => `${v > 0 ? '+' : ''}${v}°`}
                onChange={(v) => onUpdateStructure({ armForwardDeg: v })}
              />

              <PrecisionSlider
                label="Arm Clearance"
                value={structure.armSpreadDeg}
                min={-60}
                max={60}
                step={1}
                defaultValue={DEFAULT_RIG_STRUCTURE.armSpreadDeg}
                formatValue={(v) => `${v > 0 ? '+' : ''}${v}°`}
                onChange={(v) => onUpdateStructure({ armSpreadDeg: v })}
              />

              <PrecisionSlider
                label="Stance Width"
                value={structure.legSpreadDeg}
                min={-40}
                max={40}
                step={1}
                defaultValue={DEFAULT_RIG_STRUCTURE.legSpreadDeg}
                formatValue={(v) => `${v > 0 ? '+' : ''}${v}°`}
                onChange={(v) => onUpdateStructure({ legSpreadDeg: v })}
              />

              <PrecisionSlider
                label="Torso Lean"
                value={structure.spinePitchDeg}
                min={-45}
                max={45}
                step={1}
                defaultValue={DEFAULT_RIG_STRUCTURE.spinePitchDeg}
                formatValue={(v) => `${v > 0 ? '+' : ''}${v}°`}
                onChange={(v) => onUpdateStructure({ spinePitchDeg: v })}
              />

              <PrecisionSlider
                label="Floor Height"
                value={structure.floorOffsetCm}
                min={-15}
                max={15}
                step={0.5}
                defaultValue={DEFAULT_RIG_STRUCTURE.floorOffsetCm}
                formatValue={(v) => `${v > 0 ? '+' : ''}${v.toFixed(1)} cm`}
                onChange={(v) => onUpdateStructure({ floorOffsetCm: v })}
              />

              <PrecisionSlider
                label="3D Depth Gain"
                value={structure.depthGain}
                min={0}
                max={1.5}
                step={0.05}
                defaultValue={DEFAULT_RIG_STRUCTURE.depthGain}
                formatValue={(v) => `${Math.round(v * 100)}%`}
                accent="cyan"
                onChange={(v) => onUpdateStructure({ depthGain: v })}
              />
            </div>

            {showRigDiagnostics && rigInfo && diag && (
              <>
                <div className="h-px bg-slate-800/80" />
                <div className="space-y-1.5">
                  <button
                    type="button"
                    onClick={() => setDiagExpanded((e) => !e)}
                    className="w-full flex items-center justify-between text-[11px] text-slate-400 hover:text-slate-200 transition-colors"
                  >
                    <span className="font-medium text-slate-300">Rig Diagnostics</span>
                    <span className="flex items-center gap-1 font-mono-tabular text-[10px]">
                      <span
                        className={
                          diag.unmappedCoreBones.length > 0
                            ? 'text-amber-300'
                            : diag.notes.length > 0
                              ? 'text-cyan-300'
                              : 'text-emerald-400'
                        }
                      >
                        {diag.unmappedCoreBones.length > 0
                          ? `${diag.unmappedCoreBones.length} unmapped`
                          : diag.notes.length > 0
                            ? `${diag.notes.length} auto-fit`
                            : 'Aligned'}
                      </span>
                      {diagExpanded ? (
                        <ChevronUp className="w-3 h-3 text-slate-500" />
                      ) : (
                        <ChevronDown className="w-3 h-3 text-slate-500" />
                      )}
                    </span>
                  </button>

                  {diagExpanded && (
                    <div className="space-y-1 text-[10px] text-slate-400 leading-relaxed pt-0.5">
                      <div className="flex items-center justify-between">
                        <span>Bind Pose</span>
                        <span className="font-mono-tabular text-slate-200">{rigInfo.detectedRestPose}</span>
                      </div>
                      <div className="flex items-center justify-between">
                        <span>Hips Scale</span>
                        <span className="font-mono-tabular text-slate-200">
                          {diag.hipsParentWorldScale.toFixed(2)}×
                        </span>
                      </div>
                      {diag.facingCorrected180 && (
                        <div className="text-cyan-300/90">Auto-rotated reversed −Z rig 180°</div>
                      )}
                      {diag.armatureScaleDetected && (
                        <div className="text-cyan-300/90">Compensated Armature unit scale</div>
                      )}
                      {diag.bindElbowPlaneDetected && (
                        <div className="text-cyan-300/90">Locked bind-pose elbow bend plane</div>
                      )}
                      {diag.unmappedCoreBones.length > 0 && (
                        <div className="text-amber-300/90">
                          Unmapped: {diag.unmappedCoreBones.join(', ')}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </>
            )}
          </div>
        )}
      </aside>

      {/* ==================================================================== */}
      {/* RIGHT BOTTOM-HALF WING: Interactive Per-Bone Offset Inspector        */}
      {/* ==================================================================== */}
      <aside
        aria-label="Direct Per-Bone Offset Controls"
        className="fixed right-3 sm:right-4 bottom-[184px] xl:bottom-4 z-20 w-[248px] max-h-[48vh] flex flex-col overflow-hidden rounded-xl border border-slate-800/90 bg-[#0d1016]/95 shadow-2xl"
      >
        <div className="flex items-center justify-between border-b border-slate-800/80 px-3 py-2 shrink-0">
          <div className="flex items-center gap-1.5 min-w-0">
            <span className="text-xs font-medium text-slate-100 truncate">Bone Offsets</span>
            {editedBoneCount > 0 && (
              <>
                <span aria-hidden="true" className="text-slate-600">
                  ·
                </span>
                <span className="font-mono-tabular text-[11px] text-cyan-300 whitespace-nowrap">
                  {editedBoneCount} tuned
                </span>
              </>
            )}
          </div>
          <button
            type="button"
            onClick={() => setRightCollapsed((c) => !c)}
            aria-label={rightCollapsed ? 'Expand bone controls' : 'Collapse bone controls'}
            className="flex h-6 w-6 items-center justify-center rounded text-slate-400 hover:bg-slate-800 hover:text-slate-100 transition-colors shrink-0"
          >
            {rightCollapsed ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
          </button>
        </div>

        {!rightCollapsed && (
          <div className="overflow-y-auto p-3 space-y-3">
            {/* Clickable Humanoid Bone Picker Diagram */}
            <div className="rounded-lg border border-slate-800/70 bg-[#121721] px-2 py-1.5">
              <svg
                viewBox="0 0 180 176"
                className="w-full h-[138px] select-none"
                role="group"
                aria-label="Humanoid bone selector"
              >
                {/* Connecting skeleton lines */}
                {BONE_MAP_LINKS.map(([aId, bId]) => {
                  const a = NODE_LOOKUP[aId];
                  const b = NODE_LOOKUP[bId];
                  const activeEdge = aId === selectedBone || bId === selectedBone;
                  return (
                    <line
                      key={`${aId}-${bId}`}
                      x1={a.x}
                      y1={a.y}
                      x2={b.x}
                      y2={b.y}
                      stroke={activeEdge ? '#f59e0b' : 'rgba(148, 163, 184, 0.32)'}
                      strokeWidth={activeEdge ? 2.2 : 1.6}
                      strokeLinecap="round"
                    />
                  );
                })}

                {/* Side orientation labels */}
                <text x="16" y="168" fill="rgba(148,163,184,0.45)" fontSize="9" fontFamily="monospace">
                  R
                </text>
                <text x="158" y="168" fill="rgba(148,163,184,0.45)" fontSize="9" fontFamily="monospace">
                  L
                </text>

                {/* Interactive joint nodes */}
                {BONE_MAP_NODES.map((node) => {
                  const isSelected = node.id === selectedBone;
                  const isPartner = mirrorSymmetry && MIRROR_BONE_PAIR[selectedBone] === node.id;
                  const cfg = boneOffsets[node.id];
                  const locked = Boolean(cfg?.locked);
                  const tuned = isBoneModified(cfg);
                  const isMapped = Boolean(boneMapping[node.id]);

                  const fill = isSelected
                    ? '#f59e0b'
                    : locked
                      ? '#ef4444'
                      : tuned
                        ? '#22d3ee'
                        : isMapped
                          ? '#cbd5e1'
                          : '#475569';

                  const stroke = isSelected
                    ? '#fef3c7'
                    : isPartner
                      ? '#f59e0b'
                      : tuned
                        ? '#083344'
                        : '#0d1016';

                  const label = CANONICAL_BONE_LIST.find((b) => b.id === node.id)?.label || node.id;

                  return (
                    <g
                      key={node.id}
                      onClick={() => setSelectedBone(node.id)}
                      className="cursor-pointer"
                      role="button"
                      tabIndex={0}
                      aria-label={`Select ${label}`}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' || e.key === ' ') {
                          e.preventDefault();
                          setSelectedBone(node.id);
                        }
                      }}
                    >
                      {/* Generous invisible hit area for effortless clicking */}
                      <circle cx={node.x} cy={node.y} r={10} fill="transparent" />
                      {isSelected && (
                        <circle
                          cx={node.x}
                          cy={node.y}
                          r={node.r + 3.2}
                          fill="none"
                          stroke="rgba(245, 158, 11, 0.55)"
                          strokeWidth={1.4}
                        />
                      )}
                      <circle cx={node.x} cy={node.y} r={node.r} fill={fill} stroke={stroke} strokeWidth={1.4} />
                      <title>{`${label}${locked ? ' (Locked)' : tuned ? ' (Tuned)' : ''}`}</title>
                    </g>
                  );
                })}
              </svg>
            </div>

            {/* Selected Bone Header + Quick Select + Mirror / Lock Actions */}
            <div className="space-y-2">
              <div className="flex items-center justify-between gap-1.5">
                <select
                  aria-label="Choose canonical bone"
                  value={selectedBone}
                  onChange={(e) => setSelectedBone(e.target.value as CanonicalBoneId)}
                  className="min-w-0 flex-1 rounded-md border border-slate-700/80 bg-[#121721] px-2 py-1 text-xs font-medium text-slate-100 focus:border-amber-400 focus:outline-none"
                >
                  {CANONICAL_BONE_LIST.map((b) => (
                    <option key={b.id} value={b.id}>
                      {b.label}
                      {isBoneModified(boneOffsets[b.id]) ? ' •' : ''}
                    </option>
                  ))}
                </select>

                <button
                  type="button"
                  onClick={() =>
                    onUpdateBoneOffset(selectedBone, { locked: !activeBoneCfg.locked }, mirrorSymmetry && hasMirrorPair)
                  }
                  title={activeBoneCfg.locked ? 'Unlock bone motion' : 'Lock bone at rest + offset pose'}
                  className={`flex h-7 items-center gap-1 rounded-md border px-2 text-[11px] font-medium transition-colors shrink-0 whitespace-nowrap ${
                    activeBoneCfg.locked
                      ? 'border-red-500/60 bg-red-500/15 text-red-200'
                      : 'border-slate-700/80 bg-[#121721] text-slate-300 hover:text-white'
                  }`}
                >
                  {activeBoneCfg.locked ? <Lock className="w-3 h-3" /> : <Unlock className="w-3 h-3" />}
                  <span>{activeBoneCfg.locked ? 'Locked' : 'Lock'}</span>
                </button>
              </div>

              <div className="flex items-center justify-between text-[11px] text-slate-400">
                <span className="truncate font-mono-tabular text-[10px]">
                  {boneMapping[selectedBone] || selectedMeta?.label || 'Unmapped'}
                </span>
                {hasMirrorPair && (
                  <button
                    type="button"
                    onClick={() => setMirrorSymmetry((m) => !m)}
                    title="Mirror edits symmetrically across Left and Right limbs"
                    className={`flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-medium transition-colors shrink-0 whitespace-nowrap ${
                      mirrorSymmetry ? 'bg-amber-500/20 text-amber-300' : 'text-slate-500 hover:text-slate-300'
                    }`}
                  >
                    <FlipHorizontal2 className="w-3 h-3" />
                    <span>Mirror L/R</span>
                  </button>
                )}
              </div>
            </div>

            {/* Per-Bone Rotation & Gain Sliders */}
            <div className="space-y-2.5">
              <PrecisionSlider
                label="Pitch (X)"
                value={activeBoneCfg.pitchDeg}
                min={-180}
                max={180}
                step={1}
                defaultValue={0}
                formatValue={(v) => `${v > 0 ? '+' : ''}${v}°`}
                onChange={(v) => onUpdateBoneOffset(selectedBone, { pitchDeg: v }, mirrorSymmetry && hasMirrorPair)}
              />

              <PrecisionSlider
                label="Yaw (Y)"
                value={activeBoneCfg.yawDeg}
                min={-180}
                max={180}
                step={1}
                defaultValue={0}
                formatValue={(v) => `${v > 0 ? '+' : ''}${v}°`}
                onChange={(v) => onUpdateBoneOffset(selectedBone, { yawDeg: v }, mirrorSymmetry && hasMirrorPair)}
              />

              <PrecisionSlider
                label="Roll (Z)"
                value={activeBoneCfg.rollDeg}
                min={-180}
                max={180}
                step={1}
                defaultValue={0}
                formatValue={(v) => `${v > 0 ? '+' : ''}${v}°`}
                onChange={(v) => onUpdateBoneOffset(selectedBone, { rollDeg: v }, mirrorSymmetry && hasMirrorPair)}
              />

              <PrecisionSlider
                label="Motion Gain"
                value={activeBoneCfg.gain}
                min={0}
                max={1.5}
                step={0.05}
                defaultValue={1.0}
                disabled={activeBoneCfg.locked}
                accent="cyan"
                formatValue={(v) => `${Math.round(v * 100)}%`}
                onChange={(v) => onUpdateBoneOffset(selectedBone, { gain: v }, mirrorSymmetry && hasMirrorPair)}
              />
            </div>

            {/* Reset Actions */}
            <div className="flex items-center justify-between pt-1 border-t border-slate-800/80 text-[11px]">
              <button
                type="button"
                disabled={!isBoneModified(boneOffsets[selectedBone])}
                onClick={() => onResetBoneOffset(selectedBone, mirrorSymmetry && hasMirrorPair)}
                className="flex items-center gap-1 text-slate-400 hover:text-amber-300 disabled:text-slate-600 transition-colors whitespace-nowrap"
              >
                <RotateCcw className="w-3 h-3" />
                <span>Reset Bone</span>
              </button>
              <button
                type="button"
                disabled={editedBoneCount === 0}
                onClick={onResetAllBones}
                className="text-slate-400 hover:text-red-300 disabled:text-slate-600 transition-colors whitespace-nowrap"
              >
                Reset All ({editedBoneCount})
              </button>
            </div>
          </div>
        )}
      </aside>
    </>
  );
}
