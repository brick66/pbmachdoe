import type { SpinshotShot } from '../ble/spinshotBle.ts';
import {
  generateCentralCompositeDesign,
  type DoeDesignType,
  type DoeQueuedTrial,
} from './doeModel.ts';
import {
  DEFAULT_SAFETY_ENVELOPE,
  clampShotToSafetyEnvelope,
  handleCensoredShot,
  type ControlBounds,
  type SafetyEnvelopeConfig,
  type SafetyShotClass,
  type ShotObservation,
} from './safetyEnvelope.ts';

export type ProbePassMode = 'boundary' | 'sequential' | 'randomized';

export type ExplorerPhase =
  | 'finding_anchor'
  | 'probing_rays'
  | 'sequential_reps'
  | 'randomized_reps'
  | 'complete';

export interface FeasibilityProbeRecord {
  index: number;
  rayId: string;
  rayLabel: string;
  probeMode: ProbePassMode;
  shot: SpinshotShot;
  actualX: number;
  actualY: number;
  netClearanceFt: number | null;
  classification: SafetyShotClass;
  note: string;
}

export interface ReplicateComparisonSummary {
  boundaryCount: number;
  sequentialCount: number;
  randomizedCount: number;
  sequentialSigmaFt: number | null;
  randomizedSigmaFt: number | null;
  reindexingDeltaFt: number | null;
  verdict: 'encouraging' | 'caution' | 'discouraging' | 'pending';
  summary: string;
}

export interface UniformGridNode {
  id: string;
  label: string;
  row: 'kitchen' | 'mid' | 'deep';
  col: 'left' | 'center' | 'right';
  targetX: number;
  targetY: number;
  shot: SpinshotShot;
  shotCount: number;
}

export interface FeasibleCorridor {
  /** 10-term basis: [1, zH, zSpd, zSpn, zHt, zH^2, zSpd^2, zHt^2, zSpd*zSpn, zSpd*zHt]. */
  weightsX: number[];
  weightsY: number[];
  /** Net clearance height margin model (ft above net tape at Y = 22 ft). */
  weightsNetClr: number[];
  /** Normalization bounds from the safety envelope. */
  bounds: ControlBounds;
  /** Probed factor envelope so constrained DoE stays within the validated trust region. */
  probedBounds: ControlBounds;
  /** Safety inset margin in feet inside net (22 ft), baseline (44 ft), and sidelines (+/-10 ft). */
  marginFt: number;
  /** Verified safe center anchor shot found during pre-run. */
  anchorShot: SpinshotShot;
  probeCount: number;
  inBoundsProbeCount: number;
  censoredProbeCount: number;
  /** Estimated yield comparison against a blind rectangular 27-pt CCD. */
  blindBoxEstimate: {
    totalPoints: number;
    feasiblePoints: number;
    wastedPoints: number;
    yieldPct: number;
  };
  /** Example safe height windows illustrating the Speed x Spin interaction corridor. */
  corridorExamples: Array<{
    label: string;
    speed: number;
    spin: number;
    heightMin: number | null;
    heightMax: number | null;
  }>;
  /** Summary of discovered net-hit boundary probes (center, corners, topspin). */
  netBoundary: {
    netHitCount: number;
    highestNetHitHeight: number | null;
    lowestClearingHeight: number | null;
    netHitProbes: Array<{
      rayLabel: string;
      shot: SpinshotShot;
      netClearanceFt: number | null;
    }>;
  };
  /** Sequential back-to-back vs randomized return-visit repeatability comparison. */
  replicateComparison: ReplicateComparisonSummary;
  /** Uniform 3x3 court grid nodes (Left/Center/Right x Kitchen/Mid/Deep) inside the safety margin. */
  gridNodes: UniformGridNode[];
  headline: string;
}

interface ProbeRaySpec {
  id: string;
  label: string;
  dHoriz: number;
  dSpeed: number;
  dSpin: number;
  dHeight: number;
  maxSteps: number;
  /** Which court boundary axis this ray is specifically targeting. */
  stopAxis:
    | 'far_left'
    | 'far_right'
    | 'near_left'
    | 'near_right'
    | 'net_hit'
    | 'depth'
    | 'any';
}

const EXPLORER_RAYS: readonly ProbeRaySpec[] = [
  // 1. Uniform Deep Row (Deep-Left, Deep-Center, Deep-Right)
  { id: 'grid-deep-left', label: 'Deep-Left (-Horiz, +Speed, +Height)', dHoriz: -5, dSpeed: 1, dSpin: 0, dHeight: 5, maxSteps: 1, stopAxis: 'far_left' },
  { id: 'grid-deep-center', label: 'Deep-Center (+Speed, +Height)', dHoriz: 0, dSpeed: 1, dSpin: 0, dHeight: 5, maxSteps: 1, stopAxis: 'depth' },
  { id: 'grid-deep-right', label: 'Deep-Right (+Horiz, +Speed, +Height)', dHoriz: 5, dSpeed: 1, dSpin: 0, dHeight: 5, maxSteps: 1, stopAxis: 'far_right' },
  // 2. Uniform Mid-Court Row (Mid-Left, Mid-Right; Anchor covers Mid-Center)
  { id: 'grid-mid-left', label: 'Mid-Left (-Horiz)', dHoriz: -6, dSpeed: 0, dSpin: 0, dHeight: -1, maxSteps: 1, stopAxis: 'far_left' },
  { id: 'grid-mid-right', label: 'Mid-Right (+Horiz)', dHoriz: 6, dSpeed: 0, dSpin: 0, dHeight: -1, maxSteps: 1, stopAxis: 'far_right' },
  // 3. Uniform Kitchen Row (Kitchen-Left, Kitchen-Center, Kitchen-Right soft drops)
  { id: 'grid-kitchen-left', label: 'Kitchen-Left Drop (-Horiz, -Speed, +Height)', dHoriz: -7, dSpeed: -6, dSpin: 0, dHeight: 17, maxSteps: 1, stopAxis: 'near_left' },
  { id: 'grid-kitchen-center', label: 'Kitchen-Center Drop (-Speed, +Height)', dHoriz: 0, dSpeed: -7, dSpin: 0, dHeight: 21, maxSteps: 1, stopAxis: 'depth' },
  { id: 'grid-kitchen-right', label: 'Kitchen-Right Drop (+Horiz, -Speed, +Height)', dHoriz: 7, dSpeed: -6, dSpin: 0, dHeight: 17, maxSteps: 1, stopAxis: 'near_right' },
  // 4. Uniform Edge-to-Edge Net-Hit Floor Probes (Left 36", Center 34", Right 36")
  { id: 'net-left', label: 'Net Floor: Left 36" Edge (-Horiz, -Height)', dHoriz: -8, dSpeed: 0, dSpin: 0, dHeight: -5, maxSteps: 1, stopAxis: 'net_hit' },
  { id: 'net-center', label: 'Net Floor: Center 34" (-Height)', dHoriz: 0, dSpeed: 0, dSpin: 0, dHeight: -6, maxSteps: 1, stopAxis: 'net_hit' },
  { id: 'net-right', label: 'Net Floor: Right 36" Edge (+Horiz, -Height)', dHoriz: 8, dSpeed: 0, dSpin: 0, dHeight: -5, maxSteps: 1, stopAxis: 'net_hit' },
  // 5. Compact Speed & Spin Interaction Probes (for coupled Height-Speed-Spin model)
  { id: 'interact-high-speed', label: 'Interaction: High Speed', dHoriz: 0, dSpeed: 4, dSpin: 0, dHeight: -2, maxSteps: 1, stopAxis: 'depth' },
  { id: 'interact-topspin', label: 'Interaction: Heavy Topspin', dHoriz: 0, dSpeed: 0, dSpin: 4, dHeight: 4, maxSteps: 1, stopAxis: 'depth' },
  { id: 'interact-backspin', label: 'Interaction: Backspin Lift', dHoriz: 0, dSpeed: 0, dSpin: -4, dHeight: -3, maxSteps: 1, stopAxis: 'depth' },
  { id: 'interact-fast-backspin', label: 'Interaction: Fast + Backspin', dHoriz: 0, dSpeed: 3, dSpin: -3, dHeight: -4, maxSteps: 1, stopAxis: 'any' },
  { id: 'interact-slow-topspin', label: 'Interaction: Slow + Topspin', dHoriz: 0, dSpeed: -2, dSpin: 4, dHeight: 8, maxSteps: 1, stopAxis: 'any' },
];

const COURT_HALF_WIDTH_FT = 10;
const COURT_NET_Y_FT = 22;
const COURT_LENGTH_FT = 44;

function normalize4(
  shot: Pick<SpinshotShot, 'horiz' | 'speed' | 'spin' | 'height'>,
  bounds: ControlBounds,
): [number, number, number, number] {
  const n = (v: number, min: number, max: number) => {
    const mid = 0.5 * (min + max);
    const half = Math.max(0.5, 0.5 * (max - min));
    return (v - mid) / half;
  };
  return [
    n(shot.horiz, bounds.horiz.min, bounds.horiz.max),
    n(shot.speed, bounds.speed.min, bounds.speed.max),
    n(shot.spin, bounds.spin.min, bounds.spin.max),
    n(shot.height, bounds.height.min, bounds.height.max),
  ];
}

function corridorBasis(
  shot: Pick<SpinshotShot, 'horiz' | 'speed' | 'spin' | 'height'>,
  bounds: ControlBounds,
): number[] {
  const [zH, zSpd, zSpn, zHt] = normalize4(shot, bounds);
  return [
    1,
    zH,
    zSpd,
    zSpn,
    zHt,
    zH * zH,
    zSpd * zSpd,
    zHt * zHt,
    zSpd * zSpn,
    zSpd * zHt,
  ];
}

function dot(a: number[], b: number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function solveSystem(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxAbs = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > maxAbs) {
        maxAbs = Math.abs(M[r][col]);
        pivotRow = r;
      }
    }
    if (maxAbs < 1e-12) {
      throw new Error('Feasibility corridor regression matrix is singular.');
    }
    if (pivotRow !== col) {
      const tmp = M[col];
      M[col] = M[pivotRow];
      M[pivotRow] = tmp;
    }
    const piv = M[col][col];
    for (let j = col; j <= n; j++) M[col][j] /= piv;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = M[r][col];
      if (f === 0) continue;
      for (let j = col; j <= n; j++) M[r][j] -= f * M[col][j];
    }
  }
  return M.map((row) => row[n]);
}

export function predictCorridorLanding(
  corridor: Pick<
    FeasibleCorridor,
    'weightsX' | 'weightsY' | 'weightsNetClr' | 'bounds'
  >,
  shot: Pick<SpinshotShot, 'horiz' | 'speed' | 'spin' | 'height'>,
): { x: number; y: number; netClearanceFt: number } {
  const phi = corridorBasis(shot, corridor.bounds);
  return {
    x: dot(corridor.weightsX, phi),
    y: dot(corridor.weightsY, phi),
    netClearanceFt: dot(corridor.weightsNetClr, phi),
  };
}

export function isShotInFeasibleCorridor(
  corridor: Pick<
    FeasibleCorridor,
    'weightsX' | 'weightsY' | 'weightsNetClr' | 'bounds' | 'marginFt'
  >,
  shot: Pick<SpinshotShot, 'horiz' | 'speed' | 'spin' | 'height'>,
): boolean {
  const { bounds, marginFt } = corridor;
  if (
    shot.horiz < bounds.horiz.min ||
    shot.horiz > bounds.horiz.max ||
    shot.speed < bounds.speed.min ||
    shot.speed > bounds.speed.max ||
    shot.spin < bounds.spin.min ||
    shot.spin > bounds.spin.max ||
    shot.height < bounds.height.min ||
    shot.height > bounds.height.max
  ) {
    return false;
  }

  const pred = predictCorridorLanding(corridor, shot);
  const minNetClr = Math.max(0.75, marginFt * 0.32);
  return (
    pred.netClearanceFt >= minNetClr &&
    Math.abs(pred.x) <= COURT_HALF_WIDTH_FT - marginFt &&
    pred.y >= COURT_NET_Y_FT + marginFt &&
    pred.y <= COURT_LENGTH_FT - marginFt
  );
}

/**
 * Returns the coupled safe [heightMin, heightMax] window for a given (speed, spin, horiz)
 * that stays safely above the net clearance floor and inside the 44 ft baseline ceiling.
 */
export function getSafeHeightRange(
  corridor: Pick<
    FeasibleCorridor,
    'weightsX' | 'weightsY' | 'weightsNetClr' | 'bounds' | 'marginFt'
  >,
  speed: number,
  spin: number,
  horiz?: number,
): { heightMin: number | null; heightMax: number | null } {
  const h =
    horiz ??
    Math.round(0.5 * (corridor.bounds.horiz.min + corridor.bounds.horiz.max));
  let heightMin: number | null = null;
  let heightMax: number | null = null;

  for (
    let ht = corridor.bounds.height.min;
    ht <= corridor.bounds.height.max;
    ht++
  ) {
    if (
      isShotInFeasibleCorridor(corridor, {
        horiz: h,
        speed,
        spin,
        height: ht,
      })
    ) {
      if (heightMin === null) heightMin = ht;
      heightMax = ht;
    }
  }
  return { heightMin, heightMax };
}

function shotKey(
  s: Pick<SpinshotShot, 'horiz' | 'speed' | 'spin' | 'height'>,
): string {
  return `${s.horiz}|${s.speed}|${s.spin}|${s.height}`;
}

function pooledWithinSettingSigma(
  records: readonly FeasibilityProbeRecord[],
): number | null {
  const groups = new Map<string, FeasibilityProbeRecord[]>();
  for (const r of records) {
    if (r.classification !== 'IN_BOUNDS') continue;
    const k = shotKey(r.shot);
    const arr = groups.get(k) ?? [];
    arr.push(r);
    groups.set(k, arr);
  }

  let sumSq = 0;
  let df = 0;
  for (const arr of groups.values()) {
    if (arr.length < 2) continue;
    const mx = arr.reduce((a, r) => a + r.actualX, 0) / arr.length;
    const my = arr.reduce((a, r) => a + r.actualY, 0) / arr.length;
    for (const r of arr) {
      sumSq += (r.actualX - mx) ** 2 + (r.actualY - my) ** 2;
    }
    df += arr.length - 1;
  }

  return df > 0 ? Math.sqrt(sumSq / df) : null;
}

function summarizeReplicateModes(
  probes: readonly FeasibilityProbeRecord[],
): ReplicateComparisonSummary {
  const boundaryCount = probes.filter((p) => p.probeMode === 'boundary').length;
  const seqProbes = probes.filter((p) => p.probeMode === 'sequential');
  const randProbes = probes.filter((p) => p.probeMode === 'randomized');

  const sequentialSigmaFt = pooledWithinSettingSigma(seqProbes);
  const randomizedSigmaFt =
    pooledWithinSettingSigma(randProbes) ??
    (randProbes.length >= 2
      ? pooledWithinSettingSigma([...seqProbes, ...randProbes])
      : null);

  const reindexingDeltaFt =
    sequentialSigmaFt !== null && randomizedSigmaFt !== null
      ? randomizedSigmaFt - sequentialSigmaFt
      : null;

  let verdict: ReplicateComparisonSummary['verdict'] = 'pending';
  let summary =
    'Run sequential and randomized-return passes (1 hopper ≈ 60 shots) to compare fixed-motor scatter vs re-indexing backlash.';

  if (
    sequentialSigmaFt !== null &&
    randomizedSigmaFt !== null &&
    reindexingDeltaFt !== null
  ) {
    if (reindexingDeltaFt <= 0.25 && randomizedSigmaFt <= 0.9) {
      verdict = 'encouraging';
      summary = `Motors re-index cleanly: sequential σ = ${sequentialSigmaFt.toFixed(2)} ft vs randomized return σ = ${randomizedSigmaFt.toFixed(2)} ft (Δ ${reindexingDeltaFt >= 0 ? '+' : ''}${reindexingDeltaFt.toFixed(2)} ft).`;
    } else if (reindexingDeltaFt <= 0.6) {
      verdict = 'caution';
      summary = `Mild re-indexing/backlash spread: sequential σ = ${sequentialSigmaFt.toFixed(2)} ft → randomized return σ = ${randomizedSigmaFt.toFixed(2)} ft (+${reindexingDeltaFt.toFixed(2)} ft when returning from an intermediate shot).`;
    } else {
      verdict = 'discouraging';
      summary = `Significant backlash/positioning drift: sequential σ = ${sequentialSigmaFt.toFixed(2)} ft jumps to ${randomizedSigmaFt.toFixed(2)} ft (+${reindexingDeltaFt.toFixed(2)} ft) when returning from another shot — always approach settings from a consistent direction.`;
    }
  } else if (sequentialSigmaFt !== null) {
    summary = `Sequential pass complete (σ = ${sequentialSigmaFt.toFixed(2)} ft) — continue to randomized return pass to test re-indexing backlash.`;
  }

  return {
    boundaryCount,
    sequentialCount: seqProbes.length,
    randomizedCount: randProbes.length,
    sequentialSigmaFt,
    randomizedSigmaFt,
    reindexingDeltaFt,
    verdict,
    summary,
  };
}

export function buildUniformGridTargets(
  marginFt: number,
): Array<{
  id: string;
  label: string;
  row: 'kitchen' | 'mid' | 'deep';
  col: 'left' | 'center' | 'right';
  targetX: number;
  targetY: number;
}> {
  const xSpan = Math.max(4, COURT_HALF_WIDTH_FT - marginFt);
  const yKitchen = Math.min(28.0, Math.max(24.0, COURT_NET_Y_FT + marginFt + 1.5));
  const yDeep = Math.max(38.0, COURT_LENGTH_FT - marginFt - 0.5);
  const yMid = 0.5 * (yKitchen + yDeep);

  const cols: Array<{ col: 'left' | 'center' | 'right'; label: string; x: number }> = [
    { col: 'left', label: 'Left', x: -xSpan },
    { col: 'center', label: 'Center', x: 0 },
    { col: 'right', label: 'Right', x: xSpan },
  ];
  const rows: Array<{ row: 'kitchen' | 'mid' | 'deep'; label: string; y: number }> = [
    { row: 'kitchen', label: 'Kitchen', y: yKitchen },
    { row: 'mid', label: 'Mid', y: yMid },
    { row: 'deep', label: 'Deep', y: yDeep },
  ];

  const out: Array<{
    id: string;
    label: string;
    row: 'kitchen' | 'mid' | 'deep';
    col: 'left' | 'center' | 'right';
    targetX: number;
    targetY: number;
  }> = [];

  for (const r of rows) {
    for (const c of cols) {
      out.push({
        id: `grid-${r.row}-${c.col}`,
        label: `${r.label}-${c.label}`,
        row: r.row,
        col: c.col,
        targetX: Number(c.x.toFixed(1)),
        targetY: Number(r.y.toFixed(1)),
      });
    }
  }
  return out;
}

/**
 * Solves safe integer machine settings for all 9 uniform 3x3 court grid nodes
 * using the fitted Stage 0 corridor model (preferring real observed grid probes when close).
 */
function solveUniformGridNodes(
  core: Pick<
    FeasibleCorridor,
    'weightsX' | 'weightsY' | 'weightsNetClr' | 'bounds' | 'marginFt'
  >,
  probes: readonly FeasibilityProbeRecord[],
  feed = 5,
): UniformGridNode[] {
  const targets = buildUniformGridTargets(core.marginFt);
  const { bounds } = core;
  const maxAbsX = COURT_HALF_WIDTH_FT - Math.min(core.marginFt, 1.5);

  return targets.map((t) => {
    // Search safe (horiz, speed, spin, height) appropriate for each depth row
    const speedRange =
      t.row === 'kitchen'
        ? [bounds.speed.min, Math.min(bounds.speed.max, 5)]
        : t.row === 'mid'
          ? [Math.max(bounds.speed.min, 7), Math.min(bounds.speed.max, 11)]
          : [Math.max(bounds.speed.min, 9), Math.min(bounds.speed.max, 13)];

    const heightRange =
      t.row === 'kitchen'
        ? [Math.max(bounds.height.min, 24), bounds.height.max]
        : t.row === 'mid'
          ? [Math.max(bounds.height.min, 12), Math.min(bounds.height.max, 24)]
          : [Math.max(bounds.height.min, 15), Math.min(bounds.height.max, 26)];

    const spinVals = [0, 1, 2];

    let bestShot: SpinshotShot = {
      horiz: 10,
      speed: speedRange[0],
      spin: 1,
      height: heightRange[0],
      feed,
    };
    let bestErr = Infinity;

    // First prefer a real verified IN_BOUNDS probe fired specifically for this grid cell
    // (guaranteed safe — never extrapolates into a surprise NET_HIT during Pass 2/3!)
    const ownProbes = probes.filter(
      (pr) =>
        pr.classification === 'IN_BOUNDS' &&
        (pr.rayId === t.id ||
          (t.id === 'grid-mid-center' && pr.rayId === 'anchor')),
    );
    for (const pr of ownProbes) {
      const err = Math.hypot(pr.actualX - t.targetX, pr.actualY - t.targetY);
      if (err < bestErr) {
        bestErr = err;
        bestShot = { ...pr.shot, feed };
      }
    }

    // Also check any other non-interaction IN_BOUNDS probe if no own probe was within 3.2 ft
    if (bestErr > 3.2) {
      for (const pr of probes) {
        if (
          pr.classification !== 'IN_BOUNDS' ||
          pr.rayId.startsWith('interact-')
        ) {
          continue;
        }
        const err = Math.hypot(pr.actualX - t.targetX, pr.actualY - t.targetY);
        if (err < bestErr) {
          bestErr = err;
          bestShot = { ...pr.shot, feed };
        }
      }
    }

    // Only solve via corridor model if no verified Pass-1 probe landed within 3.2 ft
    // (e.g., on a physical machine whose calibration differs significantly from defaults)
    if (bestErr > 3.2) {
      for (let h = bounds.horiz.min; h <= bounds.horiz.max; h++) {
        for (let spd = speedRange[0]; spd <= speedRange[1]; spd++) {
          for (const spn of spinVals) {
            if (spn < bounds.spin.min || spn > bounds.spin.max) continue;
            for (let ht = heightRange[0]; ht <= heightRange[1]; ht++) {
              const pred = predictCorridorLanding(core, {
                horiz: h,
                speed: spd,
                spin: spn,
                height: ht,
              });
              if (
                pred.netClearanceFt < 0.85 ||
                Math.abs(pred.x) > maxAbsX ||
                pred.y < COURT_NET_Y_FT + 1.8 ||
                pred.y > COURT_LENGTH_FT - 1.5
              ) {
                continue;
              }
              const err = Math.hypot(pred.x - t.targetX, pred.y - t.targetY);
              if (err < bestErr) {
                bestErr = err;
                bestShot = { horiz: h, speed: spd, spin: spn, height: ht, feed };
              }
            }
          }
        }
      }
    }

    const shotCount = probes.filter(
      (pr) =>
        pr.rayId === t.id ||
        (t.id === 'grid-mid-center' && pr.rayId === 'anchor'),
    ).length;

    return {
      ...t,
      shot: bestShot,
      shotCount,
    };
  });
}

/**
 * Fits the coupled feasible operating corridor from Stage 0 probe shots:
 * - X and Y models fit strictly on net-clearing shots (so NET_HIT never skews carry Y!).
 * - Net-clearance wall model fits across all probes (including NET_HITs!).
 */
export function fitFeasibleCorridor(
  probes: readonly FeasibilityProbeRecord[],
  bounds: ControlBounds = DEFAULT_SAFETY_ENVELOPE.bounds,
  marginFt = 2.0,
  anchorShot?: SpinshotShot,
): FeasibleCorridor | null {
  const inBounds = probes.filter((p) => p.classification === 'IN_BOUNDS');
  const clearedNet = probes.filter((p) => p.classification !== 'NET_HIT');

  if (inBounds.length < 4 || clearedNet.length < 4) {
    return null;
  }

  const p = 10;

  // 1. Fit X and Y surfaces ONLY on shots that cleared the net (accurate carry physics!)
  const XtX: number[][] = Array.from({ length: p }, () =>
    Array<number>(p).fill(0),
  );
  const XtyX = Array<number>(p).fill(0);
  const XtyY = Array<number>(p).fill(0);

  for (const pr of clearedNet) {
    const phi = corridorBasis(pr.shot, bounds);
    for (let i = 0; i < p; i++) {
      XtyX[i] += phi[i] * pr.actualX;
      XtyY[i] += phi[i] * pr.actualY;
      for (let j = 0; j < p; j++) {
        XtX[i][j] += phi[i] * phi[j];
      }
    }
  }

  const lambdasXY = [0, 0.03, 0.03, 0.03, 0.03, 0.12, 0.12, 0.12, 0.2, 0.2];
  for (let i = 0; i < p; i++) XtX[i][i] += lambdasXY[i];

  const weightsX = solveSystem(XtX, XtyX);
  const weightsY = solveSystem(XtX, XtyY);

  // 2. Fit separate Net Clearance wall across ALL probes (including NET_HIT!)
  const NtN: number[][] = Array.from({ length: p }, () =>
    Array<number>(p).fill(0),
  );
  const Nty = Array<number>(p).fill(0);

  for (const pr of probes) {
    const netClr =
      pr.netClearanceFt !== null
        ? pr.netClearanceFt
        : pr.classification === 'NET_HIT'
          ? -0.45
          : Math.max(0.5, (pr.actualY - 22) * 0.12);
    const phi = corridorBasis(pr.shot, bounds);
    for (let i = 0; i < p; i++) {
      Nty[i] += phi[i] * netClr;
      for (let j = 0; j < p; j++) {
        NtN[i][j] += phi[i] * phi[j];
      }
    }
  }
  for (let i = 0; i < p; i++) NtN[i][i] += lambdasXY[i];
  const weightsNetClr = solveSystem(NtN, Nty);

  // Track the actually probed envelope (stay strictly inside probed range without extrapolating past boundaries)
  const clampToProbed = (vals: number[], b: { min: number; max: number }) => ({
    min: Math.max(b.min, Math.min(...vals)),
    max: Math.min(b.max, Math.max(...vals)),
  });
  const probedBounds: ControlBounds = {
    horiz: clampToProbed(probes.map((pr) => pr.shot.horiz), bounds.horiz),
    speed: clampToProbed(probes.map((pr) => pr.shot.speed), bounds.speed),
    spin: clampToProbed(probes.map((pr) => pr.shot.spin), bounds.spin),
    height: clampToProbed(probes.map((pr) => pr.shot.height), bounds.height),
  };

  const core = { weightsX, weightsY, weightsNetClr, bounds, marginFt };

  // Estimate how many points of a blind 27-point rectangular CCD would be wasted
  const blindCcd = generateCentralCompositeDesign(bounds, { lite: false });
  let feasibleInBlind = 0;
  for (const pt of blindCcd) {
    if (isShotInFeasibleCorridor(core, pt.shot)) {
      feasibleInBlind++;
    }
  }
  const wastedInBlind = blindCcd.length - feasibleInBlind;
  const yieldPct = Math.round((feasibleInBlind / blindCcd.length) * 100);

  const midH = Math.round(0.5 * (bounds.horiz.min + bounds.horiz.max));
  const lowSpd = Math.max(probedBounds.speed.min, 8);
  const midSpd = Math.round(0.5 * (probedBounds.speed.min + probedBounds.speed.max));
  const highSpd = Math.min(probedBounds.speed.max, 13);
  const topSpn = Math.min(probedBounds.spin.max, 5);
  const backSpn = Math.max(probedBounds.spin.min, -2);

  const corridorExamples = [
    {
      label: 'Slow + Topspin (needs higher arc)',
      speed: lowSpd,
      spin: topSpn,
      ...getSafeHeightRange(core, lowSpd, topSpn, midH),
    },
    {
      label: 'Nominal Mid-Court',
      speed: midSpd,
      spin: 1,
      ...getSafeHeightRange(core, midSpd, 1, midH),
    },
    {
      label: 'Fast + Backspin (needs lower arc)',
      speed: highSpd,
      spin: backSpn,
      ...getSafeHeightRange(core, highSpd, backSpn, midH),
    },
  ];

  const netHitProbes = probes
    .filter((pr) => pr.classification === 'NET_HIT')
    .map((pr) => ({
      rayLabel: pr.rayLabel,
      shot: { ...pr.shot },
      netClearanceFt: pr.netClearanceFt,
    }));
  const highestNetHitHeight =
    netHitProbes.length > 0
      ? Math.max(...netHitProbes.map((pr) => pr.shot.height))
      : null;
  const lowestClearingHeight =
    inBounds.length > 0
      ? Math.min(...inBounds.map((pr) => pr.shot.height))
      : null;

  const replicateComparison = summarizeReplicateModes(probes);
  const gridNodes = solveUniformGridNodes(
    core,
    probes,
    anchorShot?.feed ?? probes[0]?.shot.feed ?? 5,
  );

  const resolvedAnchor = anchorShot ?? inBounds[0].shot;
  const headline = `Uniform 3×3 grid & corridor mapped from ${probes.length} shots (${inBounds.length} in bounds, ${netHitProbes.length} edge-to-edge net hits). Blind 27-pt CCD would waste ~${wastedInBlind} legs (${100 - yieldPct}%).`;

  return {
    weightsX,
    weightsY,
    weightsNetClr,
    bounds,
    probedBounds,
    marginFt,
    anchorShot: { ...resolvedAnchor },
    probeCount: probes.length,
    inBoundsProbeCount: inBounds.length,
    censoredProbeCount: probes.length - inBounds.length,
    blindBoxEstimate: {
      totalPoints: blindCcd.length,
      feasiblePoints: feasibleInBlind,
      wastedPoints: wastedInBlind,
      yieldPct,
    },
    corridorExamples,
    netBoundary: {
      netHitCount: netHitProbes.length,
      highestNetHitHeight,
      lowestClearingHeight,
      netHitProbes,
    },
    replicateComparison,
    gridNodes,
    headline,
  };
}

/**
 * Generates a "Goldfish-Safe" Constrained Space-Filling DoE queue strictly inside
 * the discovered feasible corridor and probed trust region (using greedy maximin selection
 * + 3 center anchor replicates + nearest-neighbor ordering to minimize wild machine jumps).
 */
export function generateFeasibleDoeQueue(
  corridor: FeasibleCorridor,
  numTrials = 22,
  feed = 4,
): DoeQueuedTrial[] {
  const searchBounds = corridor.probedBounds;
  const targetN = Math.max(8, Math.round(numTrials));

  const candidates: Array<{
    shot: SpinshotShot;
    z: [number, number, number, number];
  }> = [];

  const stepH = Math.max(
    1,
    Math.round((searchBounds.horiz.max - searchBounds.horiz.min) / 6),
  );
  const stepSpd = Math.max(
    1,
    Math.round((searchBounds.speed.max - searchBounds.speed.min) / 5),
  );
  const stepSpn = Math.max(
    1,
    Math.round((searchBounds.spin.max - searchBounds.spin.min) / 5),
  );
  const stepHt = Math.max(
    1,
    Math.round((searchBounds.height.max - searchBounds.height.min) / 8),
  );

  for (let h = searchBounds.horiz.min; h <= searchBounds.horiz.max; h += stepH) {
    for (
      let spd = searchBounds.speed.min;
      spd <= searchBounds.speed.max;
      spd += stepSpd
    ) {
      for (
        let spn = searchBounds.spin.min;
        spn <= searchBounds.spin.max;
        spn += stepSpn
      ) {
        const range = getSafeHeightRange(corridor, spd, spn, h);
        if (range.heightMin === null || range.heightMax === null) continue;

        const lo = Math.max(searchBounds.height.min, range.heightMin);
        const hi = Math.min(searchBounds.height.max, range.heightMax);
        if (lo > hi) continue;

        const hts = new Set<number>([lo, Math.round(0.5 * (lo + hi)), hi]);
        for (let ht = lo; ht <= hi; ht += stepHt) {
          hts.add(ht);
        }

        for (const ht of hts) {
          const shot: SpinshotShot = {
            horiz: h,
            speed: spd,
            spin: spn,
            height: ht,
            feed,
          };
          const z = normalize4(shot, searchBounds);
          // Ellipsoidal trust-region guard on Speed x Spin while allowing full safe court width (Horiz)
          const trustRadiusSq = z[1] * z[1] + z[2] * z[2];
          if (trustRadiusSq <= 1.2 && isShotInFeasibleCorridor(corridor, shot)) {
            candidates.push({ shot, z });
          }
        }
      }
    }
  }

  const anchor: SpinshotShot = { ...corridor.anchorShot, feed };
  const anchorZ = normalize4(anchor, searchBounds);

  if (candidates.length === 0) {
    return [{ index: 1, designTag: 'Feasible-Anchor', shot: anchor }];
  }

  // Greedy Maximin (Kennard-Stone) selection for optimal 4D space-filling coverage
  const selected: Array<{
    tag: string;
    shot: SpinshotShot;
    z: [number, number, number, number];
  }> = [{ tag: 'Feasible-Center', shot: anchor, z: anchorZ }];

  const remainingSlots = Math.max(1, targetN - 3);
  const usedIdx = new Set<number>();

  while (
    selected.length < remainingSlots + 1 &&
    usedIdx.size < candidates.length
  ) {
    let bestIdx = -1;
    let bestMinDistSq = -1;

    for (let i = 0; i < candidates.length; i++) {
      if (usedIdx.has(i)) continue;
      const cz = candidates[i].z;
      let minDistSq = Infinity;
      for (const s of selected) {
        const dSq =
          (cz[0] - s.z[0]) ** 2 +
          (cz[1] - s.z[1]) ** 2 +
          (cz[2] - s.z[2]) ** 2 +
          (cz[3] - s.z[3]) ** 2;
        if (dSq < minDistSq) minDistSq = dSq;
      }
      if (minDistSq > bestMinDistSq) {
        bestMinDistSq = minDistSq;
        bestIdx = i;
      }
    }

    if (bestIdx < 0) break;
    usedIdx.add(bestIdx);
    selected.push({
      tag: 'Feasible-Corridor',
      shot: candidates[bestIdx].shot,
      z: candidates[bestIdx].z,
    });
  }

  // Order smoothly by nearest-neighbor traversal starting from anchor
  const ordered: Array<{ tag: string; shot: SpinshotShot }> = [];
  const pool = [...selected];
  let current = pool.shift()!;
  ordered.push({ tag: current.tag, shot: current.shot });

  while (pool.length > 0) {
    let nearIdx = 0;
    let nearDist = Infinity;
    for (let i = 0; i < pool.length; i++) {
      const d =
        (pool[i].z[0] - current.z[0]) ** 2 +
        (pool[i].z[1] - current.z[1]) ** 2 +
        (pool[i].z[2] - current.z[2]) ** 2 +
        (pool[i].z[3] - current.z[3]) ** 2;
      if (d < nearDist) {
        nearDist = d;
        nearIdx = i;
      }
    }
    current = pool.splice(nearIdx, 1)[0];
    ordered.push({ tag: current.tag, shot: current.shot });
  }

  ordered.push({ tag: 'Feasible-Center', shot: anchor });
  ordered.push({ tag: 'Feasible-Center', shot: anchor });

  return ordered.map((item, idx) => ({
    index: idx + 1,
    designTag: item.tag,
    shot: item.shot,
  }));
}

/**
 * Projects a 4D coded design point [cH, cSpd, cSpn, cHt] in [-1, 1]^4 strictly into
 * the Stage 0 feasible corridor by:
 * 1) pulling (cH, cSpd, cSpn) radially toward the safe anchor if needed until a valid
 *    conditional safe height window [lo, hi] exists inside the Speed x Spin trust region, and
 * 2) mapping cHt in [-1, 1] across that exact conditional [lo, hi] window.
 */
function projectCodedPointToCorridor(
  corridor: FeasibleCorridor,
  coded: [number, number, number, number],
  feed: number,
): SpinshotShot {
  const pb = corridor.probedBounds;
  const anchor = corridor.anchorShot;
  const [cH, cSpd, cSpn, cHt] = coded;

  const mapAroundAnchor = (
    c: number,
    a: number,
    min: number,
    max: number,
  ): number =>
    Math.round(
      Math.min(
        max,
        Math.max(min, c >= 0 ? a + c * (max - a) : a + c * (a - min)),
      ),
    );

  for (let alpha = 1.0; alpha >= 0; alpha -= 0.08) {
    const a = Math.max(0, alpha);
    const h = mapAroundAnchor(cH * a, anchor.horiz, pb.horiz.min, pb.horiz.max);
    const spd = mapAroundAnchor(
      cSpd * a,
      anchor.speed,
      pb.speed.min,
      pb.speed.max,
    );
    const spn = mapAroundAnchor(
      cSpn * a,
      anchor.spin,
      pb.spin.min,
      pb.spin.max,
    );

    const z = normalize4(
      { horiz: h, speed: spd, spin: spn, height: anchor.height },
      pb,
    );
    if (z[1] * z[1] + z[2] * z[2] > 1.2) continue;

    const range = getSafeHeightRange(corridor, spd, spn, h);
    if (range.heightMin === null || range.heightMax === null) continue;

    const lo = Math.max(pb.height.min, range.heightMin);
    const hi = Math.min(pb.height.max, range.heightMax);
    if (lo > hi) continue;

    // Collect every integer height in [lo, hi] verified inside the corridor
    const validHts: number[] = [];
    for (let ht = lo; ht <= hi; ht++) {
      if (
        isShotInFeasibleCorridor(corridor, {
          horiz: h,
          speed: spd,
          spin: spn,
          height: ht,
        })
      ) {
        validHts.push(ht);
      }
    }
    if (validHts.length === 0) continue;

    const targetHt = 0.5 * (lo + hi) + cHt * 0.5 * (hi - lo);
    let bestHt = validHts[0];
    let bestDiff = Math.abs(bestHt - targetHt);
    for (const ht of validHts) {
      const diff = Math.abs(ht - targetHt);
      if (diff < bestDiff) {
        bestDiff = diff;
        bestHt = ht;
      }
    }

    return { horiz: h, speed: spd, spin: spn, height: bestHt, feed };
  }

  return { ...anchor, feed };
}

/**
 * Generates CCD Lite, CCD Full, LHS, or Feasible Safe DoE queues constrained strictly
 * inside the discovered Stage 0 feasibility corridor so no design wastes legs on OOB or net hits.
 */
export function generateConstrainedDoeQueue(
  designType: DoeDesignType | 'feasible',
  corridor: FeasibleCorridor,
  options: {
    feasibleTrials?: number;
    lhsSamples?: number;
    centerReplicates?: number;
    feed?: number;
    seed?: number;
  } = {},
): DoeQueuedTrial[] {
  const feed = options.feed ?? 4;

  if (designType === 'feasible') {
    return generateFeasibleDoeQueue(
      corridor,
      options.feasibleTrials ?? 22,
      feed,
    );
  }

  if (designType === 'lhs') {
    const n = Math.max(6, Math.round(options.lhsSamples ?? 20));
    const rng =
      options.seed !== undefined ? seededRng(options.seed) : Math.random;

    const shuffled = () => {
      const arr = Array.from({ length: n }, (_, i) => i);
      for (let i = arr.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        const tmp = arr[i];
        arr[i] = arr[j];
        arr[j] = tmp;
      }
      return arr;
    };

    const permH = shuffled();
    const permSpd = shuffled();
    const permSpn = shuffled();
    const permHt = shuffled();

    const trials: DoeQueuedTrial[] = [];
    for (let i = 0; i < n; i++) {
      const coded: [number, number, number, number] = [
        ((permH[i] + rng()) / n) * 2 - 1,
        ((permSpd[i] + rng()) / n) * 2 - 1,
        ((permSpn[i] + rng()) / n) * 2 - 1,
        ((permHt[i] + rng()) / n) * 2 - 1,
      ];
      trials.push({
        index: i + 1,
        designTag: 'LHS-Corridor',
        shot: projectCodedPointToCorridor(corridor, coded, feed),
      });
    }
    return trials;
  }

  // Constrained CCD (Lite = 19 runs, Full = 27 runs) with conditional height mapping
  const lite = designType === 'ccd_lite';
  const centerReplicates = options.centerReplicates ?? 3;
  const cornerSpan = 0.85;
  const axialSpan = 1.0;

  const codedRuns: Array<{ tag: string; c: [number, number, number, number] }> =
    [{ tag: 'CCD-Center', c: [0, 0, 0, 0] }];

  const axisNames = ['Horiz', 'Speed', 'Spin', 'Height'];
  for (let axis = 0; axis < 4; axis++) {
    for (const dir of [-axialSpan, axialSpan]) {
      const vec: [number, number, number, number] = [0, 0, 0, 0];
      vec[axis] = dir;
      codedRuns.push({
        tag: `CCD-Axial(${axisNames[axis]}${dir > 0 ? '+' : '-'})`,
        c: vec,
      });
    }
  }

  for (const c0 of [-cornerSpan, cornerSpan]) {
    for (const c1 of [-cornerSpan, cornerSpan]) {
      for (const c2 of [-cornerSpan, cornerSpan]) {
        for (const c3 of [-cornerSpan, cornerSpan]) {
          if (lite && c0 * c1 * c2 * c3 < 0) continue;
          codedRuns.push({ tag: 'CCD-Factorial', c: [c0, c1, c2, c3] });
        }
      }
    }
  }

  for (let r = 1; r < centerReplicates; r++) {
    codedRuns.push({ tag: 'CCD-Center', c: [0, 0, 0, 0] });
  }

  return codedRuns.map((run, idx) => ({
    index: idx + 1,
    designTag: `${run.tag} (Safe)`,
    shot: projectCodedPointToCorridor(corridor, run.c, feed),
  }));
}

interface ScheduledReplicate {
  rayId: string;
  rayLabel: string;
  probeMode: 'sequential' | 'randomized';
  shot: SpinshotShot;
}

function seededRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Interactive Stage 0 state machine ("Don't Kill the Goldfish" — 1-Hopper Pre-Run):
 * - Pass 1 (Boundary): Verifies mid-court anchor, probes 4 safe court corners, 34"/36" & topspin net floors,
 *   baseline ceiling, and Speed x Spin interactions (~20 shots).
 * - Pass 2 (Sequential Replicates): Fires multiple consecutive balls at the same key feasible settings
 *   without moving motors to measure pure ball/roller repeatability.
 * - Pass 3 (Randomized Return Visits): Shuffles those same settings so every ball returns from a
 *   different intermediate shot, filling out a full hopper load (~60 shots) and exposing backlash/re-indexing drift.
 */
export class FeasibilityExplorer {
  readonly safetyEnvelope: SafetyEnvelopeConfig;
  readonly marginFt: number;
  readonly feed: number;
  readonly hopperShotBudget: number;
  readonly includeReplicatePasses: boolean;
  private readonly rng: () => number;

  private phase: ExplorerPhase = 'finding_anchor';
  private anchorShot: SpinshotShot | null = null;
  private anchorAttempts = 0;
  private currentProposal: SpinshotShot;
  private rayIdx = 0;
  private rayStep = 1;
  private replicateQueue: ScheduledReplicate[] = [];
  private replicateCursor = 0;
  private probes: FeasibilityProbeRecord[] = [];
  private corridor: FeasibleCorridor | null = null;

  constructor(
    options: {
      initialAnchorGuess?: SpinshotShot;
      safetyEnvelope?: SafetyEnvelopeConfig;
      marginFt?: number;
      feed?: number;
      /** Total target shots for the pre-run (default 60 = 1 full hopper load). */
      hopperShotBudget?: number;
      /** Whether to run sequential + randomized return passes after boundary probing (default true). */
      includeReplicatePasses?: boolean;
      seed?: number;
    } = {},
  ) {
    this.safetyEnvelope = options.safetyEnvelope ?? DEFAULT_SAFETY_ENVELOPE;
    this.marginFt = options.marginFt ?? 2.0;
    this.feed = options.feed ?? 5;
    this.hopperShotBudget = Math.max(
      18,
      Math.round(options.hopperShotBudget ?? 60),
    );
    this.includeReplicatePasses = options.includeReplicatePasses ?? true;
    this.rng =
      options.seed !== undefined ? seededRng(options.seed) : Math.random;

    const rawStart: SpinshotShot = options.initialAnchorGuess ?? {
      horiz: 10,
      speed: 9,
      spin: 1,
      height: 15,
      feed: this.feed,
    };
    this.currentProposal = clampShotToSafetyEnvelope(
      { ...rawStart, feed: this.feed },
      null,
      this.safetyEnvelope,
    ).shot;
  }

  getPhase(): ExplorerPhase {
    return this.phase;
  }

  getProbes(): readonly FeasibilityProbeRecord[] {
    return this.probes;
  }

  getCorridor(): FeasibleCorridor | null {
    return this.corridor;
  }

  getCurrentRayLabel(): string {
    if (this.phase === 'finding_anchor') return 'Pass 1 · Mid-Court Anchor';
    if (this.phase === 'complete') return 'Pre-Run Complete';
    if (this.phase === 'probing_rays') {
      const ray = EXPLORER_RAYS[this.rayIdx];
      return ray
        ? `Pass 1 · ${ray.label} (${this.rayStep}/${ray.maxSteps})`
        : 'Pass 1 Complete';
    }
    const item = this.replicateQueue[this.replicateCursor];
    if (!item) return 'Pre-Run Complete';
    return item.probeMode === 'sequential'
      ? `Pass 2 (Sequential) · ${item.rayLabel}`
      : `Pass 3 (Random Return) · ${item.rayLabel}`;
  }

  getCurrentProposal(): SpinshotShot | null {
    return this.phase === 'complete' ? null : { ...this.currentProposal };
  }

  recordProbe(
    observation: ShotObservation,
    firedShot: SpinshotShot = this.currentProposal,
    netClearanceFt: number | null = null,
  ): {
    probe: FeasibilityProbeRecord;
    nextShot: SpinshotShot | null;
    corridor: FeasibleCorridor | null;
    complete: boolean;
  } {
    const decision = handleCensoredShot(
      firedShot,
      observation,
      this.anchorShot,
      this.safetyEnvelope,
    );

    const activeRep =
      this.phase === 'sequential_reps' || this.phase === 'randomized_reps'
        ? this.replicateQueue[this.replicateCursor]
        : null;

    const probeMode: ProbePassMode = activeRep ? activeRep.probeMode : 'boundary';
    const rayId = activeRep
      ? activeRep.rayId
      : this.phase === 'finding_anchor'
        ? 'anchor'
        : (EXPLORER_RAYS[this.rayIdx]?.id ?? 'done');
    const rayLabel = this.getCurrentRayLabel();

    let note = '';

    if (this.phase === 'finding_anchor') {
      this.anchorAttempts += 1;
      const wellCentered =
        decision.classification === 'IN_BOUNDS' &&
        observation.actualY >= 28 &&
        observation.actualY <= 38 &&
        Math.abs(observation.actualX) <= 5;

      if (
        wellCentered ||
        (decision.classification === 'IN_BOUNDS' && this.anchorAttempts >= 2)
      ) {
        this.anchorShot = { ...firedShot };
        this.phase = 'probing_rays';
        this.rayIdx = 0;
        this.rayStep = 1;
        note = `Mid-court anchor locked at (${observation.actualX.toFixed(1)}, ${observation.actualY.toFixed(1)}) ft.`;
        this.prepareNextRayProposal();
      } else if (decision.classification === 'IN_BOUNDS') {
        const dHt =
          observation.actualY > 38 ? -4 : observation.actualY < 28 ? 4 : 0;
        const dH = observation.actualX > 5 ? -2 : observation.actualX < -5 ? 2 : 0;
        const nudged = clampShotToSafetyEnvelope(
          {
            ...firedShot,
            horiz: firedShot.horiz + dH,
            height: firedShot.height + dHt,
            feed: this.feed,
          },
          firedShot,
          this.safetyEnvelope,
        ).shot;
        this.anchorShot = { ...firedShot };
        this.currentProposal = nudged;
        note = `In bounds at (${observation.actualX.toFixed(1)}, ${observation.actualY.toFixed(1)}) ft — centering anchor toward mid-court.`;
      } else {
        note = `Anchor ${decision.classification} — adjusting safely before probing.`;
        this.currentProposal = { ...decision.nextShot, feed: this.feed };
        if (this.anchorAttempts >= 4) {
          this.anchorShot = { ...this.currentProposal };
          this.phase = 'probing_rays';
          this.rayIdx = 0;
          this.rayStep = 1;
          this.prepareNextRayProposal();
        }
      }
    } else if (this.phase === 'probing_rays') {
      const ray = EXPLORER_RAYS[this.rayIdx];
      const hitLeftEdge =
        observation.actualX <= -(COURT_HALF_WIDTH_FT - this.marginFt);
      const hitRightEdge =
        observation.actualX >= COURT_HALF_WIDTH_FT - this.marginFt;
      const hitNetEdge = observation.actualY <= COURT_NET_Y_FT + this.marginFt;
      const hitFarEdge = observation.actualY >= COURT_LENGTH_FT - this.marginFt;

      const reachedTargetEdge =
        decision.classification !== 'IN_BOUNDS' ||
        (ray?.stopAxis === 'far_left' && (hitLeftEdge || hitFarEdge)) ||
        (ray?.stopAxis === 'far_right' && (hitRightEdge || hitFarEdge)) ||
        (ray?.stopAxis === 'near_left' && (hitLeftEdge || hitNetEdge)) ||
        (ray?.stopAxis === 'near_right' && (hitRightEdge || hitNetEdge)) ||
        ((ray?.stopAxis === 'depth' || ray?.stopAxis === 'any') &&
          (hitLeftEdge || hitRightEdge || hitNetEdge || hitFarEdge));

      if (decision.classification !== 'IN_BOUNDS') {
        note =
          decision.classification === 'NET_HIT'
            ? `Net floor found (NET_HIT at Ht:${firedShot.height}, Spn:${firedShot.spin}) — ray complete.`
            : `Boundary reached (${decision.classification}) — stopping this ray to protect goldfish.`;
        this.advanceToNextRay();
      } else if (reachedTargetEdge) {
        note = `Safe extent mapped at (${observation.actualX.toFixed(1)}, ${observation.actualY.toFixed(1)}) ft — within ${this.marginFt.toFixed(1)} ft margin.`;
        this.advanceToNextRay();
      } else if (ray && this.rayStep < ray.maxSteps) {
        this.rayStep += 1;
        note = `In bounds (${observation.actualX.toFixed(1)}, ${observation.actualY.toFixed(1)}) ft — stepping toward extent.`;
        this.prepareNextRayProposal();
      } else {
        note = `Ray reached safe extent (${observation.actualX.toFixed(1)}, ${observation.actualY.toFixed(1)}) ft.`;
        this.advanceToNextRay();
      }
    } else if (
      this.phase === 'sequential_reps' ||
      this.phase === 'randomized_reps'
    ) {
      note =
        this.phase === 'sequential_reps'
          ? `Sequential replicate (${observation.actualX.toFixed(1)}, ${observation.actualY.toFixed(1)}) ft · ${decision.classification}.`
          : `Randomized return visit (${observation.actualX.toFixed(1)}, ${observation.actualY.toFixed(1)}) ft · ${decision.classification}.`;
      this.replicateCursor += 1;
      if (this.replicateCursor >= this.replicateQueue.length) {
        this.phase = 'complete';
      } else {
        const nextItem = this.replicateQueue[this.replicateCursor];
        this.phase =
          nextItem.probeMode === 'sequential'
            ? 'sequential_reps'
            : 'randomized_reps';
        this.currentProposal = { ...nextItem.shot };
      }
    }

    const probe: FeasibilityProbeRecord = {
      index: this.probes.length + 1,
      rayId,
      rayLabel,
      probeMode,
      shot: { ...firedShot },
      actualX: observation.actualX,
      actualY: observation.actualY,
      netClearanceFt,
      classification: decision.classification,
      note,
    };
    this.probes.push(probe);

    const fitted = fitFeasibleCorridor(
      this.probes,
      this.safetyEnvelope.bounds,
      this.marginFt,
      this.anchorShot ?? undefined,
    );
    if (fitted) {
      this.corridor = fitted;
    }

    // If boundary pass just finished and replicate passes are enabled, build Pass 2 + Pass 3 now
    if (
      this.phase === 'probing_rays' &&
      this.rayIdx >= EXPLORER_RAYS.length
    ) {
      this.transitionToReplicatePasses();
    }

    return {
      probe,
      nextShot: this.getCurrentProposal(),
      corridor: this.corridor,
      complete: this.phase === 'complete',
    };
  }

  private advanceToNextRay(): void {
    this.rayIdx += 1;
    this.rayStep = 1;
    if (this.rayIdx >= EXPLORER_RAYS.length) {
      if (!this.includeReplicatePasses) {
        this.phase = 'complete';
      }
      // Leave phase = 'probing_rays' until after current probe is pushed so transitionToReplicatePasses sees it!
      return;
    }
    this.prepareNextRayProposal();
  }

  private transitionToReplicatePasses(): void {
    const remainingBudget = this.hopperShotBudget - this.probes.length;
    if (!this.includeReplicatePasses || remainingBudget < 4) {
      this.phase = 'complete';
      return;
    }

    // Use ALL 9 uniform 3x3 court grid nodes (Kitchen/Mid/Deep x Left/Center/Right)
    // so every single zone of the court is exercised equally in Pass 2 & Pass 3!
    const gridNodes = this.corridor?.gridNodes ?? [];
    const keyPoints: Array<{ rayId: string; label: string; shot: SpinshotShot }> =
      gridNodes.length >= 6
        ? gridNodes.map((n) => ({
            rayId: n.id,
            label: n.label,
            shot: { ...n.shot, feed: this.feed },
          }))
        : [];

    if (keyPoints.length < 2) {
      this.phase = 'complete';
      return;
    }

    // Split remaining hopper budget with EXACT equal counts per grid node
    // so every single one of the 9 uniform 3x3 cells is exercised equally!
    const nPts = keyPoints.length;
    const seqRepsPerPt =
      remainingBudget >= nPts * 4
        ? Math.max(2, Math.floor(remainingBudget / (2 * nPts)))
        : Math.max(1, Math.floor(remainingBudget / (2 * nPts)));

    const seqItems: ScheduledReplicate[] = [];
    for (const kp of keyPoints) {
      for (let r = 1; r <= seqRepsPerPt; r++) {
        seqItems.push({
          rayId: kp.rayId,
          rayLabel: `${kp.label} (seq ${r}/${seqRepsPerPt})`,
          probeMode: 'sequential',
          shot: { ...kp.shot },
        });
      }
    }

    const remainingForRand = remainingBudget - seqItems.length;
    const randRepsPerPt = Math.max(
      1,
      Math.floor((remainingForRand + 2) / nPts),
    );

    // Fill Pass 3 with EXACT equal counts per grid node, then shuffle with zero consecutive repeats
    const randPool: Array<{ rayId: string; label: string; shot: SpinshotShot }> =
      [];
    for (let r = 0; r < randRepsPerPt; r++) {
      for (const kp of keyPoints) {
        randPool.push(kp);
      }
    }
    // Fisher-Yates shuffle
    for (let i = randPool.length - 1; i > 0; i--) {
      const j = Math.floor(this.rng() * (i + 1));
      const tmp = randPool[i];
      randPool[i] = randPool[j];
      randPool[j] = tmp;
    }
    // De-duplicate adjacent identical settings so every randomized shot returns from an intermediate shot
    const lastSeqKey =
      seqItems.length > 0 ? shotKey(seqItems[seqItems.length - 1].shot) : '';
    for (let i = 0; i < randPool.length; i++) {
      const prevKey = i === 0 ? lastSeqKey : shotKey(randPool[i - 1].shot);
      if (shotKey(randPool[i].shot) === prevKey) {
        let swapIdx = randPool.findIndex(
          (cand, idx) => idx > i && shotKey(cand.shot) !== prevKey,
        );
        if (swapIdx < 0) {
          // If the duplicate is at the tail, swap with an earlier non-conflicting slot
          swapIdx = randPool.findIndex((cand, idx) => {
            if (idx >= i - 1) return false;
            const kCand = shotKey(cand.shot);
            const kCur = shotKey(randPool[i].shot);
            const leftK = idx === 0 ? lastSeqKey : shotKey(randPool[idx - 1].shot);
            const rightK = shotKey(randPool[idx + 1].shot);
            return kCand !== prevKey && kCur !== leftK && kCur !== rightK;
          });
        }
        if (swapIdx >= 0) {
          const tmp = randPool[i];
          randPool[i] = randPool[swapIdx];
          randPool[swapIdx] = tmp;
        }
      }
    }

    const randItems: ScheduledReplicate[] = randPool.map((kp, idx) => ({
      rayId: kp.rayId,
      rayLabel: `${kp.label} (ret #${idx + 1})`,
      probeMode: 'randomized',
      shot: { ...kp.shot },
    }));

    this.replicateQueue = [...seqItems, ...randItems];
    this.replicateCursor = 0;

    if (this.replicateQueue.length === 0) {
      this.phase = 'complete';
      return;
    }

    const first = this.replicateQueue[0];
    this.phase =
      first.probeMode === 'sequential' ? 'sequential_reps' : 'randomized_reps';
    this.currentProposal = { ...first.shot };
  }

  private prepareNextRayProposal(): void {
    const anchor = this.anchorShot;
    const ray = EXPLORER_RAYS[this.rayIdx];
    if (!anchor || !ray) {
      if (!this.includeReplicatePasses) {
        this.phase = 'complete';
      }
      return;
    }

    const raw: SpinshotShot = {
      horiz: anchor.horiz + ray.dHoriz * this.rayStep,
      speed: anchor.speed + ray.dSpeed * this.rayStep,
      spin: anchor.spin + ray.dSpin * this.rayStep,
      height: anchor.height + ray.dHeight * this.rayStep,
      feed: this.feed,
    };

    const bounded = clampShotToSafetyEnvelope(
      raw,
      null,
      this.safetyEnvelope,
    ).shot;

    const isDuplicate =
      bounded.horiz === anchor.horiz &&
      bounded.speed === anchor.speed &&
      bounded.spin === anchor.spin &&
      bounded.height === anchor.height;

    if (isDuplicate) {
      this.advanceToNextRay();
      return;
    }

    this.currentProposal = bounded;
  }
}
