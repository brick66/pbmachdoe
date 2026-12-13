import type { SpinshotShot } from '../ble/spinshotBle.ts';
import type {
  ApproachDirection,
  BallCondition,
  HopperLevel,
  RollerCondition,
} from '../sim/mockSpinshot.ts';
import type { ControlBounds, SafetyShotClass } from './safetyEnvelope.ts';

export type StudyStageId = 1 | 2 | 3;
export type StudyVerdict = 'encouraging' | 'caution' | 'discouraging';

export interface SessionConditionMeta {
  sessionLabel: string;
  ballCondition: BallCondition;
  rollerCondition: RollerCondition;
  hopperLevel: HopperLevel;
  approachDirection: ApproachDirection;
}

export interface StudyShotSample {
  id: string;
  stage: StudyStageId;
  blockId: string;
  blockLabel: string;
  factorKey?: string;
  factorLevel?: string;
  isWarmup: boolean;
  shotIndexInBlock: number;
  shot: SpinshotShot;
  condition: SessionConditionMeta;
  actualX: number;
  actualY: number;
  netClearanceFt: number | null;
  outcome: SafetyShotClass;
  timestamp: string;
}

// --- Stage 1: Preliminary Capability & Warm-Up ---

export interface Stage1CapabilityReport {
  warmupCount: number;
  baselineCount: number;
  inBoundsCount: number;
  inBoundsRate: number;
  meanX: number;
  meanY: number;
  sigmaX: number;
  sigmaY: number;
  /** Combined radial standard deviation sqrt(sigmaX^2 + sigmaY^2) in ft. */
  radialSigmaFt: number;
  /** Approximate 95% landing scatter circle radius in ft (~2.45 * sigma_1d). */
  r95Ft: number;
  /** Linear drift in carry distance Y across 10 consecutive shots (ft / 10 shots). */
  driftYFtPer10Shots: number;
  recommendedToleranceFt: number;
  recommendedReplicates: number;
  verdict: StudyVerdict;
  headline: string;
  diagnostics: string[];
}

// --- Stage 2: R&R & Factor Screening ---

export interface Stage2QueuedRun {
  index: number;
  blockId: string;
  blockLabel: string;
  factorKey: 'baseline' | 'feed' | 'backlash' | 'load' | 'ball' | 'roller';
  factorLevel: string;
  replicateIndex: number;
  replicatesTotal: number;
  shot: SpinshotShot;
  conditionOverride: Partial<SessionConditionMeta>;
}

export interface FactorImpactSummary {
  factorName: string;
  baselineLabel: string;
  testLabel: string;
  sampleCount: number;
  meanShiftFt: number;
  baselineSigmaFt: number;
  testSigmaFt: number;
  sigmaDeltaFt: number;
  impact: 'helping' | 'neutral' | 'hurting';
  takeaway: string;
}

export interface Stage2RnRReport {
  totalSamples: number;
  groupCount: number;
  /** Pooled within-group standard deviation (pure machine/ball repeatability). */
  repeatabilitySigmaFt: number;
  /** Between-condition standard deviation (drift/sensitivity across factors). */
  reproducibilitySigmaFt: number;
  /** Total combined GR&R standard deviation. */
  totalGrRSigmaFt: number;
  repeatabilityPct: number;
  reproducibilityPct: number;
  factors: FactorImpactSummary[];
  verdict: StudyVerdict;
  headline: string;
  guidance: string[];
}

// --- Stage 3: Robust Operating Map, Confirmation Gate & Learning Over Time ---

export interface RobustMapCell {
  speed: number;
  spin: number;
  predictedSigmaFt: number;
  rating: 'robust' | 'workable' | 'erratic';
  observedCount: number;
}

export interface RobustOperatingMap {
  cells: RobustMapCell[];
  speeds: number[];
  spins: number[];
  recommendedFeedSec: number;
  bestSweetSpot: RobustMapCell;
  worstZone: RobustMapCell;
  groupCountUsed: number;
  headline: string;
}

export interface ConfirmationReport {
  target: { x: number; y: number };
  toleranceFt: number;
  shotCount: number;
  inBoundsCount: number;
  meanX: number;
  meanY: number;
  meanErrorFt: number;
  confirmSigmaFt: number;
  hitRatePct: number;
  status: 'confirmed' | 'marginal' | 'rejected';
  verdict: StudyVerdict;
  headline: string;
  diagnosis: string;
}

export interface StudySessionSnapshot {
  id: string;
  timestamp: string;
  sessionLabel: string;
  ballCondition: BallCondition;
  rollerCondition: RollerCondition;
  hopperLevel: HopperLevel;
  baselineSigmaFt: number;
  r95Ft: number;
  repeatabilitySigmaFt: number | null;
  confirmMeanErrorFt: number | null;
  confirmStatus: ConfirmationReport['status'] | null;
  verdict: StudyVerdict;
}

export interface LongitudinalTrend {
  sessionCount: number;
  firstSigmaFt: number | null;
  latestSigmaFt: number | null;
  deltaPct: number | null;
  direction: 'improving' | 'stable' | 'degrading' | 'insufficient';
  summary: string;
}

export const STUDY_SESSIONS_STORAGE_KEY = 'pbmachdoe.studySessions.v1';

function mean(vals: number[]): number {
  if (vals.length === 0) return 0;
  return vals.reduce((a, b) => a + b, 0) / vals.length;
}

function sampleStd(vals: number[]): number {
  if (vals.length < 2) return 0;
  const m = mean(vals);
  let ss = 0;
  for (const v of vals) {
    ss += (v - m) * (v - m);
  }
  return Math.sqrt(ss / (vals.length - 1));
}

function linearSlope(ys: number[]): number {
  const n = ys.length;
  if (n < 3) return 0;
  const mx = (n - 1) / 2;
  const my = mean(ys);
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    num += (i - mx) * (ys[i] - my);
    den += (i - mx) * (i - mx);
  }
  return den > 1e-9 ? num / den : 0;
}

/**
 * Stage 1: Preliminary Capability & Warm-Up Study.
 * Excludes warmup shots, quantifies baseline repeatability floor (sigmaX, sigmaY, radialSigma, R95),
 * checks sequential drift, and gives an honest Encouraging / Caution / Discouraging verdict.
 */
export function analyzeStage1Capability(
  samples: readonly StudyShotSample[],
): Stage1CapabilityReport | null {
  const stage1 = samples.filter((s) => s.stage === 1);
  const warmupCount = stage1.filter((s) => s.isWarmup).length;
  const measured = stage1.filter((s) => !s.isWarmup);

  if (measured.length < 3) {
    return null;
  }

  const inBounds = measured.filter((s) => s.outcome === 'IN_BOUNDS');
  const inBoundsRate = inBounds.length / measured.length;
  const evalSet = inBounds.length >= 3 ? inBounds : measured;

  const xs = evalSet.map((s) => s.actualX);
  const ys = evalSet.map((s) => s.actualY);

  const meanX = mean(xs);
  const meanY = mean(ys);
  const sigmaX = sampleStd(xs);
  const sigmaY = sampleStd(ys);
  const radialSigmaFt = Math.hypot(sigmaX, sigmaY);
  // Rayleigh 95% radius for 2D isotropic scatter ≈ 1.73 * radialSigma (since sigma_1d = radialSigma / sqrt(2), 2.447 * sigma_1d = 1.73 * radialSigma)
  const r95Ft = 1.73 * radialSigmaFt;
  const driftYFtPer10Shots = linearSlope(ys) * 10;

  const recommendedToleranceFt = Math.max(
    0.8,
    Math.round(radialSigmaFt * 1.4 * 10) / 10,
  );
  const recommendedReplicates =
    radialSigmaFt <= 0.65 ? 2 : radialSigmaFt <= 1.1 ? 3 : 5;

  const diagnostics: string[] = [];
  if (warmupCount === 0) {
    diagnostics.push(
      'No warm-up shots discarded — run 3–5 startup balls first to settle cold rollers.',
    );
  }
  if (inBoundsRate < 0.8) {
    diagnostics.push(
      `Only ${Math.round(inBoundsRate * 100)}% of baseline shots landed in bounds — center your baseline shot before full DoE.`,
    );
  }
  if (Math.abs(driftYFtPer10Shots) > 1.2) {
    diagnostics.push(
      `Noticeable carry drift (${driftYFtPer10Shots >= 0 ? '+' : ''}${driftYFtPer10Shots.toFixed(1)} ft per 10 shots) — check battery voltage, hopper load, or feed recovery interval.`,
    );
  }
  if (sigmaY > sigmaX * 1.7 && sigmaY > 0.65) {
    diagnostics.push(
      `Depth scatter (σY=${sigmaY.toFixed(2)} ft) dominates lateral scatter (σX=${sigmaX.toFixed(2)} ft) — points to roller grip/RPM recovery or ball condition.`,
    );
  } else if (sigmaX > sigmaY * 1.6 && sigmaX > 0.65) {
    diagnostics.push(
      `Lateral scatter (σX=${sigmaX.toFixed(2)} ft) is elevated — check chassis creep on court surface or oscillator play.`,
    );
  }

  let verdict: StudyVerdict;
  let headline: string;

  if (
    radialSigmaFt <= 0.78 &&
    inBoundsRate >= 0.85 &&
    Math.abs(driftYFtPer10Shots) <= 1.4
  ) {
    verdict = 'encouraging';
    headline = `Encouraging — tight baseline repeatability (σ = ${radialSigmaFt.toFixed(2)} ft, 95% circle ${r95Ft.toFixed(2)} ft). Ready for Stage 2 R&R.`;
    if (diagnostics.length === 0) {
      diagnostics.push(
        `Machine is stable enough for a ${recommendedToleranceFt.toFixed(1)} ft target tolerance using ${recommendedReplicates} replicates/setting.`,
      );
    }
  } else if (radialSigmaFt <= 1.35 && inBoundsRate >= 0.65) {
    verdict = 'caution';
    headline = `Caution — moderate scatter (σ = ${radialSigmaFt.toFixed(2)} ft, 95% circle ${r95Ft.toFixed(2)} ft). Single-shot tuning will chase noise.`;
    diagnostics.push(
      `Use ≥${recommendedReplicates} replicates per setting and expect a realistic target tolerance around ${recommendedToleranceFt.toFixed(1)} ft until Stage 2 identifies what is inflating scatter.`,
    );
  } else {
    verdict = 'discouraging';
    headline = `Discouraging — unstable baseline (σ = ${radialSigmaFt.toFixed(2)} ft, ${Math.round(inBoundsRate * 100)}% in-bounds). Fix hardware/balls before tuning software.`;
    diagnostics.push(
      'Inspect hardware first: remove cracked/soft balls, clean glazed throwing rollers, check battery charge, and increase feed interval to ≥4–5s.',
    );
  }

  return {
    warmupCount,
    baselineCount: measured.length,
    inBoundsCount: inBounds.length,
    inBoundsRate,
    meanX,
    meanY,
    sigmaX,
    sigmaY,
    radialSigmaFt,
    r95Ft,
    driftYFtPer10Shots,
    recommendedToleranceFt,
    recommendedReplicates,
    verdict,
    headline,
    diagnostics,
  };
}

/**
 * Stage 2: Generates a replicated R&R + factor screening queue testing the top
 * mechanical consistency culprits (feed recovery time, elevation backlash, high-load slip,
 * plus optional simulated ball/roller degradation blocks).
 */
export function generateStage2RrQueue(
  anchorShot: SpinshotShot,
  bounds: ControlBounds,
  options: {
    replicatesPerBlock?: number;
    includeConditionStress?: boolean;
  } = {},
): Stage2QueuedRun[] {
  const reps = Math.max(2, Math.min(6, Math.round(options.replicatesPerBlock ?? 3)));
  const includeConditionStress = options.includeConditionStress ?? false;

  const clampH = (v: number) =>
    Math.min(bounds.horiz.max, Math.max(bounds.horiz.min, Math.round(v)));
  const clampSpd = (v: number) =>
    Math.min(bounds.speed.max, Math.max(bounds.speed.min, Math.round(v)));
  const clampSpn = (v: number) =>
    Math.min(bounds.spin.max, Math.max(bounds.spin.min, Math.round(v)));
  const clampHt = (v: number) =>
    Math.min(bounds.height.max, Math.max(bounds.height.min, Math.round(v)));

  const baseShot: SpinshotShot = {
    horiz: clampH(anchorShot.horiz),
    speed: clampSpd(anchorShot.speed),
    spin: clampSpn(anchorShot.spin),
    height: clampHt(anchorShot.height),
    feed: 5,
  };

  const blocks: Array<{
    blockId: string;
    blockLabel: string;
    factorKey: Stage2QueuedRun['factorKey'];
    factorLevel: string;
    shot: SpinshotShot;
    conditionOverride: Partial<SessionConditionMeta>;
  }> = [
    {
      blockId: 'rr-baseline',
      blockLabel: 'Control Baseline (Feed 5s · Approach Up)',
      factorKey: 'baseline',
      factorLevel: 'Control (5s / Up)',
      shot: baseShot,
      conditionOverride: { approachDirection: 'up' },
    },
    {
      blockId: 'rr-fast-feed',
      blockLabel: 'Recovery Time Stress (Fast Feed 2s)',
      factorKey: 'feed',
      factorLevel: 'Fast Feed (2s)',
      shot: { ...baseShot, feed: 2 },
      conditionOverride: { approachDirection: 'up' },
    },
    {
      blockId: 'rr-backlash-down',
      blockLabel: 'Elevation Backlash (Approach From Above)',
      factorKey: 'backlash',
      factorLevel: 'Approach Down',
      shot: baseShot,
      conditionOverride: { approachDirection: 'down' },
    },
    {
      blockId: 'rr-high-load',
      blockLabel: 'High Wheel Load (High Speed + Heavy Topspin)',
      factorKey: 'load',
      factorLevel: 'High Load',
      shot: {
        ...baseShot,
        speed: clampSpd(baseShot.speed + 4),
        spin: clampSpn(Math.max(4, baseShot.spin + 3)),
        height: clampHt(baseShot.height - 2),
        feed: 3,
      },
      conditionOverride: { approachDirection: 'up' },
    },
  ];

  if (includeConditionStress) {
    blocks.push(
      {
        blockId: 'rr-worn-balls',
        blockLabel: 'Ball Condition Stress (Worn Balls)',
        factorKey: 'ball',
        factorLevel: 'Worn Balls',
        shot: baseShot,
        conditionOverride: { ballCondition: 'worn', approachDirection: 'up' },
      },
      {
        blockId: 'rr-glazed-rollers',
        blockLabel: 'Roller Condition Stress (Glazed Rollers)',
        factorKey: 'roller',
        factorLevel: 'Glazed Rollers',
        shot: baseShot,
        conditionOverride: {
          rollerCondition: 'glazed',
          approachDirection: 'up',
        },
      },
    );
  }

  const runs: Stage2QueuedRun[] = [];
  let idx = 1;
  for (const b of blocks) {
    for (let r = 1; r <= reps; r++) {
      runs.push({
        index: idx++,
        blockId: b.blockId,
        blockLabel: b.blockLabel,
        factorKey: b.factorKey,
        factorLevel: b.factorLevel,
        replicateIndex: r,
        replicatesTotal: reps,
        shot: { ...b.shot },
        conditionOverride: { ...b.conditionOverride },
      });
    }
  }
  return runs;
}

/**
 * Stage 2: ANOVA-style Repeatability & Reproducibility (GR&R) + Factor Impact Analysis.
 */
export function analyzeStage2RnR(
  samples: readonly StudyShotSample[],
): Stage2RnRReport | null {
  const stage2 = samples.filter((s) => s.stage === 2 && !s.isWarmup);
  if (stage2.length < 4) {
    return null;
  }

  // Group samples by blockId
  const groups = new Map<string, StudyShotSample[]>();
  for (const s of stage2) {
    const arr = groups.get(s.blockId) ?? [];
    arr.push(s);
    groups.set(s.blockId, arr);
  }

  if (groups.size < 2) {
    return null;
  }

  // Pooled within-group variance (Repeatability) & between-group mean spread (Reproducibility)
  let pooledSumSq = 0;
  let pooledDf = 0;
  const groupStats = new Map<
    string,
    {
      label: string;
      factorKey: string;
      factorLevel: string;
      n: number;
      meanX: number;
      meanY: number;
      radialSigma: number;
    }
  >();

  for (const [blockId, arr] of groups) {
    const xs = arr.map((s) => s.actualX);
    const ys = arr.map((s) => s.actualY);
    const mx = mean(xs);
    const my = mean(ys);
    const sx = sampleStd(xs);
    const sy = sampleStd(ys);
    const radialSigma = Math.hypot(sx, sy);

    if (arr.length >= 2) {
      for (const s of arr) {
        pooledSumSq += (s.actualX - mx) ** 2 + (s.actualY - my) ** 2;
      }
      pooledDf += arr.length - 1;
    }

    groupStats.set(blockId, {
      label: arr[0].blockLabel,
      factorKey: arr[0].factorKey ?? 'custom',
      factorLevel: arr[0].factorLevel ?? blockId,
      n: arr.length,
      meanX: mx,
      meanY: my,
      radialSigma,
    });
  }

  const repeatabilityVar = pooledDf > 0 ? pooledSumSq / pooledDf : 0;
  const repeatabilitySigmaFt = Math.sqrt(repeatabilityVar);

  const allStats = Array.from(groupStats.values());
  const grandX = mean(allStats.map((g) => g.meanX));
  const grandY = mean(allStats.map((g) => g.meanY));
  let betweenSq = 0;
  for (const g of allStats) {
    betweenSq += (g.meanX - grandX) ** 2 + (g.meanY - grandY) ** 2;
  }
  const reproducibilityVar =
    allStats.length > 1 ? betweenSq / (allStats.length - 1) : 0;
  const reproducibilitySigmaFt = Math.sqrt(reproducibilityVar);

  const totalVar = repeatabilityVar + reproducibilityVar;
  const totalGrRSigmaFt = Math.sqrt(totalVar);
  const repeatabilityPct =
    totalVar > 1e-9 ? Math.round((repeatabilityVar / totalVar) * 100) : 50;
  const reproducibilityPct = 100 - repeatabilityPct;

  // Compare each test block against the control baseline block
  const baseline =
    groupStats.get('rr-baseline') ?? allStats[0];

  const factorLabels: Record<string, string> = {
    feed: 'Wheel Recovery Time (Feed)',
    backlash: 'Elevation Backlash',
    load: 'High Speed / Heavy Spin Load',
    ball: 'Ball Condition',
    roller: 'Dual-Roller Surface',
  };

  const factors: FactorImpactSummary[] = [];
  for (const [blockId, stat] of groupStats) {
    if (blockId === 'rr-baseline' || stat === baseline) continue;

    const meanShiftFt = Math.hypot(
      stat.meanX - baseline.meanX,
      stat.meanY - baseline.meanY,
    );
    const sigmaDeltaFt = stat.radialSigma - baseline.radialSigma;

    let impact: FactorImpactSummary['impact'] = 'neutral';
    let takeaway = 'Minimal difference vs control baseline.';

    if (sigmaDeltaFt > 0.25 || meanShiftFt > 1.1) {
      impact = 'hurting';
      if (stat.factorKey === 'feed') {
        takeaway = `Fast feed inflated scatter by +${sigmaDeltaFt.toFixed(2)} ft (shift ${meanShiftFt.toFixed(1)} ft) — keep feed ≥4–5s for full roller recovery.`;
      } else if (stat.factorKey === 'backlash') {
        takeaway = `Approaching height from above shifted landing by ${meanShiftFt.toFixed(1)} ft — always approach elevation from below.`;
      } else if (stat.factorKey === 'ball') {
        takeaway = `Worn balls inflated scatter by +${sigmaDeltaFt.toFixed(2)} ft — sort and retire soft/cracked balls.`;
      } else if (stat.factorKey === 'roller') {
        takeaway = `Glazed rollers shifted landing ${meanShiftFt.toFixed(1)} ft & added +${sigmaDeltaFt.toFixed(2)} ft scatter — clean rubber wheels.`;
      } else if (stat.factorKey === 'load') {
        takeaway = `High speed + heavy spin inflated scatter (+${sigmaDeltaFt.toFixed(2)} ft) — favor moderate sweet-spot settings in Stage 3.`;
      } else {
        takeaway = `Degraded consistency (shift ${meanShiftFt.toFixed(1)} ft, Δσ ${sigmaDeltaFt >= 0 ? '+' : ''}${sigmaDeltaFt.toFixed(2)} ft).`;
      }
    } else if (sigmaDeltaFt < -0.15 && meanShiftFt < 0.8) {
      impact = 'helping';
      takeaway = `Tighter grouping (${sigmaDeltaFt.toFixed(2)} ft lower scatter) than baseline.`;
    }

    factors.push({
      factorName: factorLabels[stat.factorKey] ?? stat.label,
      baselineLabel: baseline.factorLevel,
      testLabel: stat.factorLevel,
      sampleCount: stat.n,
      meanShiftFt,
      baselineSigmaFt: baseline.radialSigma,
      testSigmaFt: stat.radialSigma,
      sigmaDeltaFt,
      impact,
      takeaway,
    });
  }

  factors.sort(
    (a, b) =>
      b.sigmaDeltaFt + b.meanShiftFt * 0.4 - (a.sigmaDeltaFt + a.meanShiftFt * 0.4),
  );

  const hurtingCount = factors.filter((f) => f.impact === 'hurting').length;
  const guidance: string[] = [];
  for (const f of factors.filter((x) => x.impact === 'hurting').slice(0, 3)) {
    guidance.push(f.takeaway);
  }
  if (guidance.length === 0) {
    guidance.push(
      'No major nuisance factors detected — proceed to Stage 3 to map robust operating sweet spots and run confirmation shots.',
    );
  }

  let verdict: StudyVerdict;
  let headline: string;
  if (repeatabilitySigmaFt <= 0.85 && hurtingCount <= 1) {
    verdict = 'encouraging';
    headline = `Encouraging — core repeatability is σ = ${repeatabilitySigmaFt.toFixed(2)} ft (${repeatabilityPct}% of variance). Clear path to robust sweet spots in Stage 3.`;
  } else if (repeatabilitySigmaFt <= 1.35) {
    verdict = 'caution';
    headline = `Caution — ${hurtingCount} factor(s) are noticeably hurting consistency (Repeatability σ = ${repeatabilitySigmaFt.toFixed(2)} ft, Reproducibility σ = ${reproducibilitySigmaFt.toFixed(2)} ft).`;
  } else {
    verdict = 'discouraging';
    headline = `Discouraging — heavy within-setting scatter (σ = ${repeatabilitySigmaFt.toFixed(2)} ft) across conditions. Address roller grip and ball batch before relying on automated drills.`;
  }

  return {
    totalSamples: stage2.length,
    groupCount: groups.size,
    repeatabilitySigmaFt,
    reproducibilitySigmaFt,
    totalGrRSigmaFt,
    repeatabilityPct,
    reproducibilityPct,
    factors,
    verdict,
    headline,
    guidance,
  };
}

/**
 * Stage 3: Fits a Speed x Spin Robust Operating Dispersion Map from all replicated
 * study samples (Stage 1 + Stage 2 + Stage 3) to highlight low-scatter sweet spots vs erratic zones.
 */
export function fitRobustOperatingMap(
  samples: readonly StudyShotSample[],
  bounds: ControlBounds,
  stage2Report?: Stage2RnRReport | null,
): RobustOperatingMap {
  // Build 5 evenly spaced Speed levels and 5 Spin levels within safe bounds
  const linspaceInt = (min: number, max: number, count: number): number[] => {
    const out: number[] = [];
    for (let i = 0; i < count; i++) {
      const v = Math.round(min + (i / (count - 1)) * (max - min));
      if (!out.includes(v)) out.push(v);
    }
    return out;
  };

  const speeds = linspaceInt(bounds.speed.min, bounds.speed.max, 5);
  const spins = linspaceInt(bounds.spin.min, bounds.spin.max, 5);

  // Group non-warmup samples by (speed, spin, feed) to observe empirical scatter
  const groupBuckets = new Map<
    string,
    { speed: number; spin: number; feed: number; xs: number[]; ys: number[] }
  >();
  for (const s of samples) {
    if (s.isWarmup) continue;
    const key = `${s.shot.speed}|${s.shot.spin}|${s.shot.feed}|${s.condition.ballCondition}|${s.condition.rollerCondition}`;
    const b = groupBuckets.get(key) ?? {
      speed: s.shot.speed,
      spin: s.shot.spin,
      feed: s.shot.feed,
      xs: [],
      ys: [],
    };
    b.xs.push(s.actualX);
    b.ys.push(s.actualY);
    groupBuckets.set(key, b);
  }

  const empiricalPoints: Array<{
    speed: number;
    spin: number;
    sigma: number;
    n: number;
  }> = [];
  for (const b of groupBuckets.values()) {
    if (b.xs.length >= 2) {
      empiricalPoints.push({
        speed: b.speed,
        spin: b.spin,
        sigma: Math.hypot(sampleStd(b.xs), sampleStd(b.ys)),
        n: b.xs.length,
      });
    }
  }

  // Baseline floor from empirical observations (or sensible prior if few groups yet)
  const baseSigma =
    empiricalPoints.length > 0
      ? Math.min(...empiricalPoints.map((p) => p.sigma))
      : 0.56;

  const feedFactorHurting = Boolean(
    stage2Report?.factors.some(
      (f) => f.factorName.includes('Recovery') && f.impact === 'hurting',
    ),
  );
  const recommendedFeedSec = feedFactorHurting ? 5 : 4;

  // Kernel-blended dispersion estimator combining empirical replicated groups with physical load prior
  const cells: RobustMapCell[] = [];
  for (const spd of speeds) {
    for (const spn of spins) {
      const spdNorm =
        (spd - bounds.speed.min) / Math.max(1, bounds.speed.max - bounds.speed.min);
      const spnAbsNorm = Math.abs(spn) / Math.max(1, Math.max(Math.abs(bounds.spin.min), Math.abs(bounds.spin.max)));

      // Physical prior: higher speed * |spin| increases wheel differential slip scatter
      const priorSigma = baseSigma * (0.94 + 0.62 * spdNorm * spnAbsNorm + 0.14 * spdNorm * spdNorm);

      let wSum = 1.2; // Prior weight
      let valSum = priorSigma * wSum;
      let observedCount = 0;

      for (const ep of empiricalPoints) {
        const dSpd = (spd - ep.speed) / 3.0;
        const dSpn = (spn - ep.spin) / 3.0;
        const distSq = dSpd * dSpd + dSpn * dSpn;
        const w = Math.exp(-distSq * 0.6) * Math.min(4, ep.n / 2);
        valSum += ep.sigma * w;
        wSum += w;
        if (Math.abs(spd - ep.speed) <= 1 && Math.abs(spn - ep.spin) <= 1) {
          observedCount += ep.n;
        }
      }

      const predictedSigmaFt = valSum / wSum;
      const rating: RobustMapCell['rating'] =
        predictedSigmaFt <= 0.78
          ? 'robust'
          : predictedSigmaFt <= 1.15
            ? 'workable'
            : 'erratic';

      cells.push({
        speed: spd,
        spin: spn,
        predictedSigmaFt,
        rating,
        observedCount,
      });
    }
  }

  let bestSweetSpot = cells[0];
  let worstZone = cells[0];
  for (const c of cells) {
    if (c.predictedSigmaFt < bestSweetSpot.predictedSigmaFt) bestSweetSpot = c;
    if (c.predictedSigmaFt > worstZone.predictedSigmaFt) worstZone = c;
  }

  const headline = `Best robust zone: Speed ${bestSweetSpot.speed}, Spin ${bestSweetSpot.spin > 0 ? `+${bestSweetSpot.spin}` : bestSweetSpot.spin}, Feed ≥${recommendedFeedSec}s (predicted σ ≈ ${bestSweetSpot.predictedSigmaFt.toFixed(2)} ft vs ${worstZone.predictedSigmaFt.toFixed(2)} ft in erratic corners).`;

  return {
    cells,
    speeds,
    spins,
    recommendedFeedSec,
    bestSweetSpot,
    worstZone,
    groupCountUsed: empiricalPoints.length,
    headline,
  };
}

/**
 * Stage 3: Evaluates a Confirmation Run (3–5 verification balls at the chosen target setting)
 * to separate aim bias (fixable by tuning) from excess scatter (mechanical/ball issue).
 */
export function evaluateConfirmationRun(
  samples: readonly StudyShotSample[],
  target: { x: number; y: number },
  toleranceFt: number,
  baselineSigmaFt?: number,
): ConfirmationReport | null {
  const confirmShots = samples.filter((s) => s.stage === 3 && !s.isWarmup);
  if (confirmShots.length < 2) {
    return null;
  }

  const inBounds = confirmShots.filter((s) => s.outcome === 'IN_BOUNDS');
  const xs = confirmShots.map((s) => s.actualX);
  const ys = confirmShots.map((s) => s.actualY);
  const meanX = mean(xs);
  const meanY = mean(ys);
  const meanErrorFt = Math.hypot(meanX - target.x, meanY - target.y);
  const confirmSigmaFt = Math.hypot(sampleStd(xs), sampleStd(ys));

  const hits = confirmShots.filter(
    (s) =>
      s.outcome === 'IN_BOUNDS' &&
      Math.hypot(s.actualX - target.x, s.actualY - target.y) <= toleranceFt,
  ).length;
  const hitRatePct = Math.round((hits / confirmShots.length) * 100);

  const sigmaRef = baselineSigmaFt ?? 0.85;

  let status: ConfirmationReport['status'];
  let verdict: StudyVerdict;
  let headline: string;
  let diagnosis: string;

  if (
    meanErrorFt <= toleranceFt * 0.85 &&
    hitRatePct >= 66 &&
    inBounds.length === confirmShots.length
  ) {
    status = 'confirmed';
    verdict = 'encouraging';
    headline = `CONFIRMED — Mean error ${meanErrorFt.toFixed(2)} ft, ${hitRatePct}% inside ${toleranceFt.toFixed(1)} ft tolerance (σ = ${confirmSigmaFt.toFixed(2)} ft).`;
    diagnosis =
      'True average landing is locked onto target and dispersion matches machine capability. Safe to save this session snapshot and use on court.';
  } else if (meanErrorFt <= toleranceFt * 1.4 && confirmSigmaFt <= sigmaRef * 1.35) {
    status = 'marginal';
    verdict = 'caution';
    headline = `MARGINAL — Mean error ${meanErrorFt.toFixed(2)} ft (${hitRatePct}% hit rate, σ = ${confirmSigmaFt.toFixed(2)} ft).`;
    diagnosis =
      meanErrorFt > confirmSigmaFt
        ? 'Error is mainly aim bias (group is tight, just slightly off-center) — run 2–3 more Broyden steps to center the mean.'
        : 'Mean is close, but scatter is near the tolerance edge — try a calmer sweet-spot speed/spin or slower feed.';
  } else {
    status = 'rejected';
    verdict = 'discouraging';
    headline = `REJECTED — Mean error ${meanErrorFt.toFixed(2)} ft, σ = ${confirmSigmaFt.toFixed(2)} ft (${hitRatePct}% hit rate).`;
    diagnosis =
      confirmSigmaFt > sigmaRef * 1.35
        ? 'Discouraging scatter explosion compared to baseline — avoid this speed/spin region or inspect balls & rollers.'
        : 'Large systematic miss — re-verify camera homography pins or run Closed-Loop Target Solver again.';
  }

  return {
    target,
    toleranceFt,
    shotCount: confirmShots.length,
    inBoundsCount: inBounds.length,
    meanX,
    meanY,
    meanErrorFt,
    confirmSigmaFt,
    hitRatePct,
    status,
    verdict,
    headline,
    diagnosis,
  };
}

// --- Longitudinal Learning Over Time (localStorage) ---

export function loadStudySessions(): StudySessionSnapshot[] {
  if (typeof localStorage === 'undefined') return [];
  try {
    const raw = localStorage.getItem(STUDY_SESSIONS_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as StudySessionSnapshot[]) : [];
  } catch {
    return [];
  }
}

export function saveStudySessions(
  sessions: readonly StudySessionSnapshot[],
): void {
  if (typeof localStorage === 'undefined') return;
  try {
    localStorage.setItem(STUDY_SESSIONS_STORAGE_KEY, JSON.stringify(sessions));
  } catch {
    // Ignore storage quota errors
  }
}

export function computeLongitudinalTrend(
  sessions: readonly StudySessionSnapshot[],
): LongitudinalTrend {
  if (sessions.length < 2) {
    return {
      sessionCount: sessions.length,
      firstSigmaFt: sessions[0]?.baselineSigmaFt ?? null,
      latestSigmaFt: sessions[0]?.baselineSigmaFt ?? null,
      deltaPct: null,
      direction: 'insufficient',
      summary:
        sessions.length === 0
          ? 'Save your first Stage 1–3 snapshot to start tracking consistency improvements over time.'
          : '1 session saved — save a second session (e.g., after cleaning rollers or sorting balls) to see trend.',
    };
  }

  // Sessions are stored newest-first
  const latest = sessions[0];
  const oldest = sessions[sessions.length - 1];
  const deltaPct =
    oldest.baselineSigmaFt > 1e-6
      ? Math.round(
          ((latest.baselineSigmaFt - oldest.baselineSigmaFt) /
            oldest.baselineSigmaFt) *
            100,
        )
      : 0;

  let direction: LongitudinalTrend['direction'] = 'stable';
  if (deltaPct <= -10) direction = 'improving';
  else if (deltaPct >= 10) direction = 'degrading';

  const summary =
    direction === 'improving'
      ? `Improving: baseline scatter tightened by ${Math.abs(deltaPct)}% (${oldest.baselineSigmaFt.toFixed(2)} → ${latest.baselineSigmaFt.toFixed(2)} ft) across ${sessions.length} sessions.`
      : direction === 'degrading'
        ? `Degrading: scatter widened by +${deltaPct}% (${oldest.baselineSigmaFt.toFixed(2)} → ${latest.baselineSigmaFt.toFixed(2)} ft) — check ball wear or roller glazing.`
        : `Stable: scatter changed ${deltaPct >= 0 ? '+' : ''}${deltaPct}% (${oldest.baselineSigmaFt.toFixed(2)} → ${latest.baselineSigmaFt.toFixed(2)} ft) across ${sessions.length} sessions.`;

  return {
    sessionCount: sessions.length,
    firstSigmaFt: oldest.baselineSigmaFt,
    latestSigmaFt: latest.baselineSigmaFt,
    deltaPct,
    direction,
    summary,
  };
}
