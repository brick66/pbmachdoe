import type { SpinshotShot } from '../ble/spinshotBle.ts';
import type { Jacobian2x2 } from './adaptiveController.ts';
import {
  DEFAULT_SAFETY_ENVELOPE,
  type ControlBounds,
  type SafetyShotClass,
} from './safetyEnvelope.ts';

export type DoeDesignType = 'ccd_full' | 'ccd_lite' | 'lhs';

export interface DoeQueuedTrial {
  index: number;
  designTag: string;
  shot: SpinshotShot;
}

export interface DoeTrialRecord {
  id: string;
  timestamp: string;
  machinePositionLabel: string;
  horiz: number;
  speed: number;
  spin: number;
  height: number;
  feed: number;
  targetX: number | null;
  targetY: number | null;
  actualX: number;
  actualY: number;
  netClearanceFt: number | null;
  errorFt: number | null;
  outcome: SafetyShotClass;
  source: 'sim' | 'cv_auto' | 'manual' | 'fused';
}

export interface ResponseSurfaceModel {
  /** 15-term 2nd-order polynomial weights for X (ft). */
  weightsX: number[];
  /** 15-term 2nd-order polynomial weights for Y (ft). */
  weightsY: number[];
  /** Normalization bounds used during training. */
  bounds: ControlBounds;
  ridgeLambda: number;
  sampleCount: number;
  rmseXFt: number;
  rmseYFt: number;
  rmseEuclideanFt: number;
  r2X: number;
  r2Y: number;
}

export interface FirstShotRecommendation {
  shot: SpinshotShot;
  predictedX: number;
  predictedY: number;
  predictedErrorFt: number;
  localJacobian: Jacobian2x2;
}

export const TRIALS_STORAGE_KEY = 'pbmachdoe.doeTrials.v1';

/** Seedable Mulberry32 PRNG for reproducible Latin Hypercube Sampling. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffle<T>(arr: T[], rng: () => number): T[] {
  const out = [...arr];
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = out[i];
    out[i] = out[j];
    out[j] = tmp;
  }
  return out;
}

function mapNormalizedToInt(u01: number, min: number, max: number): number {
  const clamped = Math.min(1, Math.max(0, u01));
  return Math.round(min + clamped * (max - min));
}

function mapCodedToInt(coded: number, min: number, max: number): number {
  const mid = 0.5 * (min + max);
  const half = 0.5 * (max - min);
  return Math.round(
    Math.min(max, Math.max(min, mid + coded * half)),
  );
}

/**
 * Generates a stratified 4-factor Latin Hypercube Design (LHS) within safe bounds.
 * Starts with a center-point anchor shot so the Safety Envelope immediately gets an in-bounds reference.
 */
export function generateLatinHypercubeDesign(
  numSamples = 20,
  bounds: ControlBounds = DEFAULT_SAFETY_ENVELOPE.bounds,
  feed = 4,
  seed?: number,
): DoeQueuedTrial[] {
  const n = Math.max(6, Math.round(numSamples));
  const rng = seed !== undefined ? mulberry32(seed) : Math.random;

  const permH = shuffle(
    Array.from({ length: n }, (_, i) => i),
    rng,
  );
  const permSpd = shuffle(
    Array.from({ length: n }, (_, i) => i),
    rng,
  );
  const permSpn = shuffle(
    Array.from({ length: n }, (_, i) => i),
    rng,
  );
  const permHt = shuffle(
    Array.from({ length: n }, (_, i) => i),
    rng,
  );

  const trials: DoeQueuedTrial[] = [];
  for (let i = 0; i < n; i++) {
    const shot: SpinshotShot = {
      horiz: mapNormalizedToInt(
        (permH[i] + rng()) / n,
        bounds.horiz.min,
        bounds.horiz.max,
      ),
      speed: mapNormalizedToInt(
        (permSpd[i] + rng()) / n,
        bounds.speed.min,
        bounds.speed.max,
      ),
      spin: mapNormalizedToInt(
        (permSpn[i] + rng()) / n,
        bounds.spin.min,
        bounds.spin.max,
      ),
      height: mapNormalizedToInt(
        (permHt[i] + rng()) / n,
        bounds.height.min,
        bounds.height.max,
      ),
      feed,
    };
    trials.push({ index: i + 1, designTag: 'LHS', shot });
  }

  return trials;
}

/**
 * Generates a 4-factor Face-Centered Central Composite Design (CCD) within safe bounds:
 * - Center replicates (for pure error estimation & initial in-bounds anchor)
 * - 8 axial (star) points at +/- 1 along each factor
 * - 16 full factorial corners (or 8 half-fraction corners for `lite = true`)
 */
export function generateCentralCompositeDesign(
  bounds: ControlBounds = DEFAULT_SAFETY_ENVELOPE.bounds,
  options: { lite?: boolean; centerReplicates?: number; feed?: number } = {},
): DoeQueuedTrial[] {
  const lite = options.lite ?? false;
  const centerReplicates = options.centerReplicates ?? 3;
  const feed = options.feed ?? 4;

  // Use 0.85 coded span for factorial corners to reduce excessive OOB waste while spanning the space
  const cornerSpan = 0.85;
  const axialSpan = 1.0;

  const codedRuns: Array<{ tag: string; c: [number, number, number, number] }> =
    [];

  // 1. First center point first to anchor the safety envelope
  codedRuns.push({ tag: 'CCD-Center', c: [0, 0, 0, 0] });

  // 2. 8 axial (star) points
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

  // 3. Factorial corners (2^4 = 16 full, or Resolution IV 2^(4-1) = 8 half-fraction where c0*c1*c2*c3 > 0)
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

  // 4. Remaining center replicates
  for (let r = 1; r < centerReplicates; r++) {
    codedRuns.push({ tag: 'CCD-Center', c: [0, 0, 0, 0] });
  }

  return codedRuns.map((run, idx) => ({
    index: idx + 1,
    designTag: run.tag,
    shot: {
      horiz: mapCodedToInt(run.c[0], bounds.horiz.min, bounds.horiz.max),
      speed: mapCodedToInt(run.c[1], bounds.speed.min, bounds.speed.max),
      spin: mapCodedToInt(run.c[2], bounds.spin.min, bounds.spin.max),
      height: mapCodedToInt(run.c[3], bounds.height.min, bounds.height.max),
      feed,
    },
  }));
}

export function generateDoeQueue(
  designType: DoeDesignType,
  bounds: ControlBounds = DEFAULT_SAFETY_ENVELOPE.bounds,
  options: { lhsSamples?: number; feed?: number; seed?: number } = {},
): DoeQueuedTrial[] {
  if (designType === 'lhs') {
    return generateLatinHypercubeDesign(
      options.lhsSamples ?? 20,
      bounds,
      options.feed ?? 4,
      options.seed,
    );
  }
  return generateCentralCompositeDesign(bounds, {
    lite: designType === 'ccd_lite',
    feed: options.feed ?? 4,
  });
}

function normalizeControl(
  shot: Pick<SpinshotShot, 'horiz' | 'speed' | 'spin' | 'height'>,
  bounds: ControlBounds,
): [number, number, number, number] {
  const norm = (val: number, min: number, max: number) => {
    const half = Math.max(0.5, 0.5 * (max - min));
    const mid = 0.5 * (min + max);
    return (val - mid) / half;
  };
  return [
    norm(shot.horiz, bounds.horiz.min, bounds.horiz.max),
    norm(shot.speed, bounds.speed.min, bounds.speed.max),
    norm(shot.spin, bounds.spin.min, bounds.spin.max),
    norm(shot.height, bounds.height.min, bounds.height.max),
  ];
}

/**
 * 15-term 2nd-order quadratic polynomial basis for 4 factors z = [z1, z2, z3, z4]:
 * [1, z1, z2, z3, z4, z1^2, z2^2, z3^2, z4^2, z1z2, z1z3, z1z4, z2z3, z2z4, z3z4]
 */
export function quadraticBasis4D(
  z: [number, number, number, number],
): number[] {
  const [z1, z2, z3, z4] = z;
  return [
    1,
    z1,
    z2,
    z3,
    z4,
    z1 * z1,
    z2 * z2,
    z3 * z3,
    z4 * z4,
    z1 * z2,
    z1 * z3,
    z1 * z4,
    z2 * z3,
    z2 * z4,
    z3 * z4,
  ];
}

function solveLinearSystem(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxAbs = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      const cand = Math.abs(M[r][col]);
      if (cand > maxAbs) {
        maxAbs = cand;
        pivotRow = r;
      }
    }

    if (!Number.isFinite(maxAbs) || maxAbs < 1e-12) {
      throw new Error('Ridge regression normal matrix is singular.');
    }

    if (pivotRow !== col) {
      const tmp = M[col];
      M[col] = M[pivotRow];
      M[pivotRow] = tmp;
    }

    const pivot = M[col][col];
    for (let j = col; j <= n; j++) {
      M[col][j] /= pivot;
    }

    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      if (factor === 0) continue;
      for (let j = col; j <= n; j++) {
        M[r][j] -= factor * M[col][j];
      }
    }
  }

  return M.map((row) => row[n]);
}

function dot(a: number[], b: number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) {
    s += a[i] * b[i];
  }
  return s;
}

/**
 * Fits a 2nd-order 15-term polynomial Ridge regression predicting (X, Y) in feet
 * from (horiz, speed, spin, height) using all IN_BOUNDS trials.
 */
export function fitResponseSurface(
  trials: readonly DoeTrialRecord[],
  bounds: ControlBounds = DEFAULT_SAFETY_ENVELOPE.bounds,
  ridgeLambda = 0.05,
): ResponseSurfaceModel | null {
  const valid = trials.filter((t) => t.outcome === 'IN_BOUNDS');
  if (valid.length < 5) {
    return null;
  }

  const p = 15;
  const XtX: number[][] = Array.from({ length: p }, () =>
    Array<number>(p).fill(0),
  );
  const XtyX = Array<number>(p).fill(0);
  const XtyY = Array<number>(p).fill(0);

  const features: number[][] = [];
  for (const trial of valid) {
    const z = normalizeControl(trial, bounds);
    const phi = quadraticBasis4D(z);
    features.push(phi);

    for (let i = 0; i < p; i++) {
      XtyX[i] += phi[i] * trial.actualX;
      XtyY[i] += phi[i] * trial.actualY;
      for (let j = 0; j < p; j++) {
        XtX[i][j] += phi[i] * phi[j];
      }
    }
  }

  // Ridge regularization (do not penalize intercept at index 0)
  for (let i = 1; i < p; i++) {
    XtX[i][i] += ridgeLambda;
  }

  const weightsX = solveLinearSystem(XtX, XtyX);
  const weightsY = solveLinearSystem(XtX, XtyY);

  // Goodness-of-fit metrics
  let sumSqErrX = 0;
  let sumSqErrY = 0;
  let sumSqEuclid = 0;
  const meanX = valid.reduce((acc, t) => acc + t.actualX, 0) / valid.length;
  const meanY = valid.reduce((acc, t) => acc + t.actualY, 0) / valid.length;
  let ssTotX = 0;
  let ssTotY = 0;

  for (let k = 0; k < valid.length; k++) {
    const predX = dot(weightsX, features[k]);
    const predY = dot(weightsY, features[k]);
    const ex = valid[k].actualX - predX;
    const ey = valid[k].actualY - predY;
    sumSqErrX += ex * ex;
    sumSqErrY += ey * ey;
    sumSqEuclid += ex * ex + ey * ey;
    ssTotX += (valid[k].actualX - meanX) ** 2;
    ssTotY += (valid[k].actualY - meanY) ** 2;
  }

  const rmseXFt = Math.sqrt(sumSqErrX / valid.length);
  const rmseYFt = Math.sqrt(sumSqErrY / valid.length);
  const rmseEuclideanFt = Math.sqrt(sumSqEuclid / valid.length);
  const r2X = ssTotX > 1e-9 ? 1 - sumSqErrX / ssTotX : 1;
  const r2Y = ssTotY > 1e-9 ? 1 - sumSqErrY / ssTotY : 1;

  return {
    weightsX,
    weightsY,
    bounds,
    ridgeLambda,
    sampleCount: valid.length,
    rmseXFt,
    rmseYFt,
    rmseEuclideanFt,
    r2X,
    r2Y,
  };
}

export function predictLanding(
  model: ResponseSurfaceModel,
  shot: Pick<SpinshotShot, 'horiz' | 'speed' | 'spin' | 'height'>,
): { x: number; y: number } {
  const z = normalizeControl(shot, model.bounds);
  const phi = quadraticBasis4D(z);
  return {
    x: dot(model.weightsX, phi),
    y: dot(model.weightsY, phi),
  };
}

/**
 * Computes the analytical local 2x2 Jacobian d(X, Y)/d(horiz, height) from the
 * fitted 2nd-order polynomial response surface at a given operating point.
 */
export function responseSurfaceJacobian(
  model: ResponseSurfaceModel,
  shot: Pick<SpinshotShot, 'horiz' | 'speed' | 'spin' | 'height'>,
): Jacobian2x2 {
  const [z1, z2, z3, z4] = normalizeControl(shot, model.bounds);
  const invHalfHoriz =
    1 / Math.max(0.5, 0.5 * (model.bounds.horiz.max - model.bounds.horiz.min));
  const invHalfHeight =
    1 /
    Math.max(0.5, 0.5 * (model.bounds.height.max - model.bounds.height.min));

  // Basis indices:
  // 1:z1, 2:z2, 3:z3, 4:z4, 5:z1^2, 6:z2^2, 7:z3^2, 8:z4^2,
  // 9:z1z2, 10:z1z3, 11:z1z4, 12:z2z3, 13:z2z4, 14:z3z4
  const dPhiDz1 = (w: number[]) =>
    w[1] + 2 * w[5] * z1 + w[9] * z2 + w[10] * z3 + w[11] * z4;
  const dPhiDz4 = (w: number[]) =>
    w[4] + 2 * w[8] * z4 + w[11] * z1 + w[13] * z2 + w[14] * z3;

  return [
    [
      dPhiDz1(model.weightsX) * invHalfHoriz,
      dPhiDz4(model.weightsX) * invHalfHeight,
    ],
    [
      dPhiDz1(model.weightsY) * invHalfHoriz,
      dPhiDz4(model.weightsY) * invHalfHeight,
    ],
  ];
}

/**
 * Finds the globally optimal integer (horiz, height) within safe bounds for a given
 * target (Xt, Yt) and newly chosen (lockedSpeed, lockedSpin) using the fitted response surface,
 * returning both the first-shot recommendation and warm-started local 2x2 Jacobian.
 */
export function recommendFirstShot(
  model: ResponseSurfaceModel,
  target: { x: number; y: number },
  lockedSpeed: number,
  lockedSpin: number,
  bounds: ControlBounds = model.bounds,
  feed = 4,
): FirstShotRecommendation {
  let bestHoriz = Math.round(0.5 * (bounds.horiz.min + bounds.horiz.max));
  let bestHeight = Math.round(0.5 * (bounds.height.min + bounds.height.max));
  let bestPred = { x: 0, y: 0 };
  let bestErr = Infinity;

  for (let h = bounds.horiz.min; h <= bounds.horiz.max; h++) {
    for (let ht = bounds.height.min; ht <= bounds.height.max; ht++) {
      const pred = predictLanding(model, {
        horiz: h,
        speed: lockedSpeed,
        spin: lockedSpin,
        height: ht,
      });
      const err = Math.hypot(pred.x - target.x, pred.y - target.y);
      if (err < bestErr) {
        bestErr = err;
        bestHoriz = h;
        bestHeight = ht;
        bestPred = pred;
      }
    }
  }

  const shot: SpinshotShot = {
    horiz: bestHoriz,
    speed: Math.round(lockedSpeed),
    spin: Math.round(lockedSpin),
    height: bestHeight,
    feed,
  };

  return {
    shot,
    predictedX: bestPred.x,
    predictedY: bestPred.y,
    predictedErrorFt: bestErr,
    localJacobian: responseSurfaceJacobian(model, shot),
  };
}

// --- Persistence (localStorage) & CSV Export / Import ---

export function loadTrialsFromStorage(): DoeTrialRecord[] {
  if (typeof localStorage === 'undefined') {
    return [];
  }
  try {
    const raw = localStorage.getItem(TRIALS_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as DoeTrialRecord[]) : [];
  } catch {
    return [];
  }
}

export function saveTrialsToStorage(trials: readonly DoeTrialRecord[]): void {
  if (typeof localStorage === 'undefined') {
    return;
  }
  try {
    localStorage.setItem(TRIALS_STORAGE_KEY, JSON.stringify(trials));
  } catch {
    // Ignore storage quota errors gracefully
  }
}

const CSV_HEADERS = [
  'id',
  'timestamp',
  'machinePositionLabel',
  'horiz',
  'speed',
  'spin',
  'height',
  'feed',
  'targetX',
  'targetY',
  'actualX',
  'actualY',
  'netClearanceFt',
  'errorFt',
  'outcome',
  'source',
] as const;

function escapeCsvField(val: string | number | null | undefined): string {
  if (val === null || val === undefined) return '';
  const str = String(val);
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function exportTrialsToCsv(trials: readonly DoeTrialRecord[]): string {
  const lines: string[] = [CSV_HEADERS.join(',')];
  for (const t of trials) {
    lines.push(
      [
        t.id,
        t.timestamp,
        t.machinePositionLabel,
        t.horiz,
        t.speed,
        t.spin,
        t.height,
        t.feed,
        t.targetX !== null ? t.targetX.toFixed(3) : '',
        t.targetY !== null ? t.targetY.toFixed(3) : '',
        t.actualX.toFixed(3),
        t.actualY.toFixed(3),
        t.netClearanceFt !== null ? t.netClearanceFt.toFixed(3) : '',
        t.errorFt !== null ? t.errorFt.toFixed(3) : '',
        t.outcome,
        t.source,
      ]
        .map(escapeCsvField)
        .join(','),
    );
  }
  return lines.join('\n');
}

function parseCsvLine(line: string): string[] {
  const fields: string[] = [];
  let cur = '';
  let inQuotes = false;

  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (inQuotes) {
      if (ch === '"') {
        if (line[i + 1] === '"') {
          cur += '"';
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        cur += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ',') {
      fields.push(cur);
      cur = '';
    } else {
      cur += ch;
    }
  }
  fields.push(cur);
  return fields;
}

function parseNullableNumber(raw: string | undefined): number | null {
  if (!raw || raw.trim() === '') return null;
  const n = Number(raw);
  return Number.isFinite(n) ? n : null;
}

function parseOutcome(raw: string | undefined): SafetyShotClass {
  if (
    raw === 'IN_BOUNDS' ||
    raw === 'NET_HIT' ||
    raw === 'LONG_OOB' ||
    raw === 'WIDE_OOB'
  ) {
    return raw;
  }
  return 'IN_BOUNDS';
}

function parseSource(
  raw: string | undefined,
): DoeTrialRecord['source'] {
  if (
    raw === 'sim' ||
    raw === 'cv_auto' ||
    raw === 'manual' ||
    raw === 'fused'
  ) {
    return raw;
  }
  return 'sim';
}

export function importTrialsFromCsv(csvText: string): DoeTrialRecord[] {
  const rawLines = csvText
    .replace(/^\uFEFF/, '')
    .split(/\r?\n/)
    .filter((l) => l.trim().length > 0);
  if (rawLines.length < 2) {
    return [];
  }

  const header = parseCsvLine(rawLines[0]).map((h) => h.trim());
  const colIdx = new Map<string, number>();
  header.forEach((name, idx) => colIdx.set(name, idx));

  const get = (row: string[], name: string): string | undefined => {
    const idx = colIdx.get(name);
    return idx !== undefined ? row[idx] : undefined;
  };

  const imported: DoeTrialRecord[] = [];
  for (let r = 1; r < rawLines.length; r++) {
    const cols = parseCsvLine(rawLines[r]);
    const horiz = Number(get(cols, 'horiz'));
    const speed = Number(get(cols, 'speed'));
    const spin = Number(get(cols, 'spin'));
    const height = Number(get(cols, 'height'));
    const actualX = Number(get(cols, 'actualX'));
    const actualY = Number(get(cols, 'actualY'));

    if (
      !Number.isFinite(horiz) ||
      !Number.isFinite(speed) ||
      !Number.isFinite(spin) ||
      !Number.isFinite(height) ||
      !Number.isFinite(actualX) ||
      !Number.isFinite(actualY)
    ) {
      continue;
    }

    imported.push({
      id: get(cols, 'id') || `csv-${Date.now()}-${r}`,
      timestamp: get(cols, 'timestamp') || new Date().toISOString(),
      machinePositionLabel: get(cols, 'machinePositionLabel') || 'Baseline Center',
      horiz,
      speed,
      spin,
      height,
      feed: Number(get(cols, 'feed')) || 4,
      targetX: parseNullableNumber(get(cols, 'targetX')),
      targetY: parseNullableNumber(get(cols, 'targetY')),
      actualX,
      actualY,
      netClearanceFt: parseNullableNumber(get(cols, 'netClearanceFt')),
      errorFt: parseNullableNumber(get(cols, 'errorFt')),
      outcome: parseOutcome(get(cols, 'outcome')),
      source: parseSource(get(cols, 'source')),
    });
  }

  return imported;
}
