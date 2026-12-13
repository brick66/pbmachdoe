import type { SpinshotShot } from '../ble/spinshotBle.ts';

export type SafetyShotClass = 'IN_BOUNDS' | 'NET_HIT' | 'LONG_OOB' | 'WIDE_OOB';

export interface AxisBound {
  min: number;
  max: number;
}

export interface ControlBounds {
  horiz: AxisBound;
  speed: AxisBound;
  spin: AxisBound;
  height: AxisBound;
}

export interface MaxStepLimits {
  horiz: number;
  speed: number;
  spin: number;
  height: number;
}

export interface SafetyEnvelopeConfig {
  bounds: ControlBounds;
  maxStep: MaxStepLimits;
  /** Safe upward height bump applied when a shot hits the net. */
  netHitHeightBump: number;
  /** Conservative fallback shot used if OOB occurs before any in-bounds shot is recorded. */
  nominalSafeShot: Omit<SpinshotShot, 'feed'>;
}

export const DEFAULT_SAFETY_ENVELOPE: SafetyEnvelopeConfig = {
  bounds: {
    horiz: { min: 1, max: 19 },
    speed: { min: 2, max: 17 },
    spin: { min: -7, max: 7 },
    height: { min: 8, max: 46 },
  },
  maxStep: {
    horiz: 3,
    speed: 3,
    spin: 3,
    height: 6,
  },
  netHitHeightBump: 4,
  nominalSafeShot: {
    horiz: 10,
    speed: 10,
    spin: 1,
    height: 24,
  },
};

export interface ClampResult {
  shot: SpinshotShot;
  wasClamped: boolean;
  reasons: string[];
}

export interface ShotObservation {
  actualX: number;
  actualY: number;
  clearedNet?: boolean;
  /** Optional explicit class override (e.g. from Secondary Side View camera NET_HIT / LONG_OOB). */
  explicitClass?: SafetyShotClass;
}

export interface CensoredShotDecision {
  classification: SafetyShotClass;
  /** True only for IN_BOUNDS shots so NET_HIT / OOB never corrupt the adaptive Jacobian. */
  updateJacobian: boolean;
  /** Updated last-known in-bounds shot setting (tracks currentShot if IN_BOUNDS). */
  lastInBoundsShot: SpinshotShot | null;
  /** Recommended safe next command (clamped to bounds & maxStep). */
  nextShot: SpinshotShot;
  wasClamped: boolean;
  actionSummary: string;
}

const COURT_HALF_WIDTH_FT = 10;
const COURT_NET_Y_FT = 22;
const COURT_LENGTH_FT = 44;

type ControlledAxis = 'horiz' | 'speed' | 'spin' | 'height';
const CONTROLLED_AXES: readonly ControlledAxis[] = [
  'horiz',
  'speed',
  'spin',
  'height',
];

function clampVal(v: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, v));
}

/**
 * Enforces configurable min/max bounds for Horiz, Speed, Spin, and Height,
 * plus per-shot max step clamping relative to the previous shot.
 */
export function clampShotToSafetyEnvelope(
  proposed: SpinshotShot,
  previous: SpinshotShot | null,
  config: SafetyEnvelopeConfig = DEFAULT_SAFETY_ENVELOPE,
): ClampResult {
  const safe: SpinshotShot = {
    horiz: Math.round(proposed.horiz),
    speed: Math.round(proposed.speed),
    spin: Math.round(proposed.spin),
    height: Math.round(proposed.height),
    feed: clampVal(Math.round(proposed.feed), 1, 10),
  };

  const reasons: string[] = [];

  for (const axis of CONTROLLED_AXES) {
    const raw = safe[axis];
    const bound = config.bounds[axis];
    let val = clampVal(raw, bound.min, bound.max);
    if (val !== raw) {
      reasons.push(`${axis} bounded ${raw}→${val} [${bound.min}..${bound.max}]`);
    }

    if (previous) {
      const prevVal = Math.round(previous[axis]);
      const stepLim = Math.max(1, Math.round(config.maxStep[axis]));
      const delta = val - prevVal;
      if (Math.abs(delta) > stepLim) {
        const stepped = prevVal + Math.sign(delta) * stepLim;
        const rebounded = clampVal(stepped, bound.min, bound.max);
        reasons.push(
          `${axis} step-clamped ${val}→${rebounded} (max Δ±${stepLim})`,
        );
        val = rebounded;
      }
    }

    safe[axis] = val;
  }

  return {
    shot: safe,
    wasClamped: reasons.length > 0,
    reasons,
  };
}

/**
 * Classifies every shot strictly as IN_BOUNDS, NET_HIT, LONG_OOB, or WIDE_OOB.
 */
export function classifyShot(obs: ShotObservation): SafetyShotClass {
  if (obs.explicitClass) {
    return obs.explicitClass;
  }

  if (obs.clearedNet === false || obs.actualY < COURT_NET_Y_FT) {
    return 'NET_HIT';
  }

  const longOvershoot = Math.max(0, obs.actualY - COURT_LENGTH_FT);
  const wideOvershoot = Math.max(0, Math.abs(obs.actualX) - COURT_HALF_WIDTH_FT);

  if (longOvershoot > 0 && wideOvershoot > 0) {
    return longOvershoot >= wideOvershoot ? 'LONG_OOB' : 'WIDE_OOB';
  }
  if (longOvershoot > 0) {
    return 'LONG_OOB';
  }
  if (wideOvershoot > 0) {
    return 'WIDE_OOB';
  }
  return 'IN_BOUNDS';
}

/**
 * Evaluates a shot observation for censored-data safety handling:
 * - IN_BOUNDS: allows Jacobian update and records shot as lastInBoundsShot.
 * - NET_HIT: blocks Jacobian update and bumps Height upward safely.
 * - LONG_OOB / WIDE_OOB: blocks Jacobian update and bisects halfway back toward lastInBoundsShot.
 */
export function handleCensoredShot(
  currentShot: SpinshotShot,
  observation: ShotObservation,
  lastInBoundsShot: SpinshotShot | null,
  config: SafetyEnvelopeConfig = DEFAULT_SAFETY_ENVELOPE,
): CensoredShotDecision {
  const classification = classifyShot(observation);

  if (classification === 'IN_BOUNDS') {
    const safe = clampShotToSafetyEnvelope(currentShot, null, config);
    return {
      classification,
      updateJacobian: true,
      lastInBoundsShot: { ...currentShot },
      nextShot: safe.shot,
      wasClamped: safe.wasClamped,
      actionSummary: 'In bounds — Jacobian update permitted.',
    };
  }

  if (classification === 'NET_HIT') {
    const proposed: SpinshotShot = {
      ...currentShot,
      height: currentShot.height + config.netHitHeightBump,
    };
    const clamped = clampShotToSafetyEnvelope(proposed, currentShot, config);
    return {
      classification,
      updateJacobian: false,
      lastInBoundsShot,
      nextShot: clamped.shot,
      wasClamped: clamped.wasClamped,
      actionSummary: `NET_HIT (Jacobian skipped): bumped Height ${currentShot.height} → ${clamped.shot.height}.`,
    };
  }

  // LONG_OOB or WIDE_OOB: bisect halfway back toward the last in-bounds setting
  const anchor: SpinshotShot = lastInBoundsShot ?? {
    ...config.nominalSafeShot,
    feed: currentShot.feed,
  };

  const bisected: SpinshotShot = {
    horiz: Math.round((currentShot.horiz + anchor.horiz) / 2),
    speed: Math.round((currentShot.speed + anchor.speed) / 2),
    spin: Math.round((currentShot.spin + anchor.spin) / 2),
    height: Math.round((currentShot.height + anchor.height) / 2),
    feed: currentShot.feed,
  };

  const clamped = clampShotToSafetyEnvelope(bisected, currentShot, config);
  return {
    classification,
    updateJacobian: false,
    lastInBoundsShot,
    nextShot: clamped.shot,
    wasClamped: clamped.wasClamped,
    actionSummary: `${classification} (Jacobian skipped): bisected halfway back toward ${
      lastInBoundsShot ? 'last in-bounds shot' : 'safe nominal center'
    } → H:${clamped.shot.horiz} Spd:${clamped.shot.speed} Spn:${clamped.shot.spin} Ht:${clamped.shot.height}.`,
  };
}
