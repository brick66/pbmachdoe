import type { SpinshotShot } from '../ble/spinshotBle.ts';
import {
  DEFAULT_SAFETY_ENVELOPE,
  clampShotToSafetyEnvelope,
  handleCensoredShot,
  type SafetyEnvelopeConfig,
  type SafetyShotClass,
  type ShotObservation,
} from './safetyEnvelope.ts';

/**
 * 2x2 local Jacobian J = d(X, Y) / d(horiz, height):
 *   [[dX/dHoriz, dX/dHeight],
 *    [dY/dHoriz, dY/dHeight]]
 */
export type Jacobian2x2 = [[number, number], [number, number]];

export interface AdaptiveSolverConfig {
  target: { x: number; y: number };
  lockedSpeed: number;
  lockedSpin: number;
  feed: number;
  initialGuess?: { horiz: number; height: number };
  initialJacobian?: Jacobian2x2;
  /** Convergence threshold in feet (default 1.0 ft). */
  toleranceFt?: number;
  /** Maximum closed-loop trials before auto-stopping (default 12). */
  maxTrials?: number;
  /** Damping factor for Broyden rank-1 Jacobian update (0..1, default 0.55). */
  broydenDamping?: number;
  /** Damping factor for Newton control step (0..1, default 0.78). */
  stepDamping?: number;
  /** Tikhonov regularization for J^T J inversion (default 0.08). */
  tikhonovLambda?: number;
  safetyEnvelope?: SafetyEnvelopeConfig;
}

export type AdaptiveSolverStatus =
  | 'running'
  | 'converged'
  | 'max_trials';

export interface AdaptiveTrialLog {
  trialIndex: number;
  shot: SpinshotShot;
  actualX: number;
  actualY: number;
  classification: SafetyShotClass;
  errorFt: number;
  jacobianUpdated: boolean;
  note: string;
}

export interface AdaptiveStepResult {
  status: AdaptiveSolverStatus;
  trial: AdaptiveTrialLog;
  nextShot: SpinshotShot | null;
  jacobian: Jacobian2x2;
  bestErrorFt: number;
}

export const DEFAULT_INITIAL_JACOBIAN: Jacobian2x2 = [
  [1.45, 0.0],
  [0.0, 0.75],
];

function cloneJacobian(J: Jacobian2x2): Jacobian2x2 {
  return [
    [J[0][0], J[0][1]],
    [J[1][0], J[1][1]],
  ];
}

function clamp(v: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, v));
}

/**
 * Solves damped Gauss-Newton / Levenberg-Marquardt step:
 *   du = (J^T J + lambda I)^(-1) J^T e
 */
export function solveRegularizedStep2x2(
  J: Jacobian2x2,
  errX: number,
  errY: number,
  lambda = 0.08,
): { dHoriz: number; dHeight: number } {
  const j00 = J[0][0];
  const j01 = J[0][1];
  const j10 = J[1][0];
  const j11 = J[1][1];

  // A = J^T J + lambda * I
  const a00 = j00 * j00 + j10 * j10 + lambda;
  const a01 = j00 * j01 + j10 * j11;
  const a11 = j01 * j01 + j11 * j11 + lambda;

  // rhs = J^T e
  const r0 = j00 * errX + j10 * errY;
  const r1 = j01 * errX + j11 * errY;

  const det = a00 * a11 - a01 * a01;
  if (!Number.isFinite(det) || Math.abs(det) < 1e-9) {
    return { dHoriz: 0, dHeight: 0 };
  }

  return {
    dHoriz: (a11 * r0 - a01 * r1) / det,
    dHeight: (-a01 * r0 + a00 * r1) / det,
  };
}

/**
 * Damped Broyden rank-1 update for a 2x2 Jacobian J = d(X, Y)/d(horiz, height),
 * with gentle physical conditioning guards against shot-noise corruption.
 */
export function updateJacobianBroyden(
  J: Jacobian2x2,
  dHoriz: number,
  dHeight: number,
  dX: number,
  dY: number,
  damping = 0.55,
): Jacobian2x2 {
  const normSq = dHoriz * dHoriz + dHeight * dHeight;
  if (normSq < 0.25) {
    return cloneJacobian(J);
  }

  // Residual r = dy - J * du
  const predDx = J[0][0] * dHoriz + J[0][1] * dHeight;
  const predDy = J[1][0] * dHoriz + J[1][1] * dHeight;
  const rx = dX - predDx;
  const ry = dY - predDy;

  const denom = normSq + 0.15; // Regularized denominator damps single-unit noise spikes
  const scale = damping / denom;

  const next: Jacobian2x2 = [
    [J[0][0] + scale * rx * dHoriz, J[0][1] + scale * rx * dHeight],
    [J[1][0] + scale * ry * dHoriz, J[1][1] + scale * ry * dHeight],
  ];

  // Physical monotonicity guardrails: horiz moves ball right (+X), height lengthens carry (+Y)
  next[0][0] = clamp(next[0][0], 0.35, 3.5);
  next[0][1] = clamp(next[0][1], -1.2, 1.2);
  next[1][0] = clamp(next[1][0], -1.2, 1.2);
  next[1][1] = clamp(next[1][1], 0.15, 2.5);

  return next;
}

export class AdaptiveTargetController {
  readonly target: { x: number; y: number };
  readonly lockedSpeed: number;
  readonly lockedSpin: number;
  readonly feed: number;
  readonly toleranceFt: number;
  readonly maxTrials: number;
  readonly broydenDamping: number;
  readonly stepDamping: number;
  readonly tikhonovLambda: number;
  readonly safetyEnvelope: SafetyEnvelopeConfig;

  private jacobian: Jacobian2x2;
  private status: AdaptiveSolverStatus = 'running';
  private currentProposal: SpinshotShot;
  private lastInBoundsShot: SpinshotShot | null = null;
  private lastInBoundsPos: { x: number; y: number } | null = null;
  private history: AdaptiveTrialLog[] = [];
  private bestErrorFt = Infinity;

  constructor(config: AdaptiveSolverConfig) {
    this.target = { x: config.target.x, y: config.target.y };
    this.lockedSpeed = Math.round(config.lockedSpeed);
    this.lockedSpin = Math.round(config.lockedSpin);
    this.feed = clamp(Math.round(config.feed), 1, 10);
    this.toleranceFt = config.toleranceFt ?? 1.0;
    this.maxTrials = Math.max(1, Math.round(config.maxTrials ?? 12));
    this.broydenDamping = config.broydenDamping ?? 0.55;
    this.stepDamping = config.stepDamping ?? 0.78;
    this.tikhonovLambda = config.tikhonovLambda ?? 0.08;
    this.safetyEnvelope = config.safetyEnvelope ?? DEFAULT_SAFETY_ENVELOPE;

    this.jacobian = cloneJacobian(
      config.initialJacobian ?? DEFAULT_INITIAL_JACOBIAN,
    );

    const guessHoriz =
      config.initialGuess?.horiz ?? Math.round(10 + this.target.x / 1.45);
    const guessHeight =
      config.initialGuess?.height ??
      Math.round(22 + (this.target.y - 34) / 0.75);

    const rawInitial: SpinshotShot = {
      horiz: guessHoriz,
      speed: this.lockedSpeed,
      spin: this.lockedSpin,
      height: guessHeight,
      feed: this.feed,
    };

    const safeInitial = clampShotToSafetyEnvelope(
      rawInitial,
      null,
      this.safetyEnvelope,
    );
    // Keep locked speed/spin bounded inside the safety envelope
    this.currentProposal = safeInitial.shot;
  }

  getStatus(): AdaptiveSolverStatus {
    return this.status;
  }

  getJacobian(): Jacobian2x2 {
    return cloneJacobian(this.jacobian);
  }

  getCurrentProposal(): SpinshotShot | null {
    return this.status === 'running' ? { ...this.currentProposal } : null;
  }

  getHistory(): readonly AdaptiveTrialLog[] {
    return this.history;
  }

  getBestErrorFt(): number {
    return this.bestErrorFt;
  }

  /**
   * Ingests the observed landing/classification for a fired shot, updates the
   * local 2x2 Broyden Jacobian on IN_BOUNDS shots, respects the Safety Envelope
   * on censored shots, and proposes the next safe (horiz, height) command.
   */
  recordObservation(
    observation: ShotObservation,
    firedShot: SpinshotShot = this.currentProposal,
  ): AdaptiveStepResult {
    const decision = handleCensoredShot(
      firedShot,
      observation,
      this.lastInBoundsShot,
      this.safetyEnvelope,
    );

    const errorFt = Math.hypot(
      observation.actualX - this.target.x,
      observation.actualY - this.target.y,
    );

    let jacobianUpdated = false;

    if (decision.classification === 'IN_BOUNDS') {
      if (errorFt < this.bestErrorFt) {
        this.bestErrorFt = errorFt;
      }

      // Damped Broyden rank-1 update when we have a prior in-bounds shot with nonzero control delta
      if (this.lastInBoundsShot && this.lastInBoundsPos) {
        const dHoriz = firedShot.horiz - this.lastInBoundsShot.horiz;
        const dHeight = firedShot.height - this.lastInBoundsShot.height;
        if (dHoriz !== 0 || dHeight !== 0) {
          this.jacobian = updateJacobianBroyden(
            this.jacobian,
            dHoriz,
            dHeight,
            observation.actualX - this.lastInBoundsPos.x,
            observation.actualY - this.lastInBoundsPos.y,
            this.broydenDamping,
          );
          jacobianUpdated = true;
        }
      }

      this.lastInBoundsShot = { ...firedShot };
      this.lastInBoundsPos = {
        x: observation.actualX,
        y: observation.actualY,
      };
    }

    const trialIndex = this.history.length + 1;
    let note = decision.actionSummary;

    // Auto-stop checks
    if (
      decision.classification === 'IN_BOUNDS' &&
      errorFt < this.toleranceFt
    ) {
      this.status = 'converged';
      note = `Converged! Error ${errorFt.toFixed(2)} ft < ${this.toleranceFt.toFixed(2)} ft.`;
    } else if (trialIndex >= this.maxTrials) {
      this.status = 'max_trials';
      note = `Stopped at max trials (${this.maxTrials}). Best error: ${
        Number.isFinite(this.bestErrorFt)
          ? `${this.bestErrorFt.toFixed(2)} ft`
          : 'N/A'
      }.`;
    }

    let nextShot: SpinshotShot | null = null;

    if (this.status === 'running') {
      if (decision.classification !== 'IN_BOUNDS') {
        // Censored shot recovery (NET_HIT height bump or OOB bisection), keeping speed/spin locked
        const recovered: SpinshotShot = {
          ...decision.nextShot,
          speed: firedShot.speed,
          spin: firedShot.spin,
          feed: this.feed,
        };
        const safe = clampShotToSafetyEnvelope(
          recovered,
          firedShot,
          this.safetyEnvelope,
        );
        nextShot = safe.shot;
      } else {
        // Compute damped regularized Newton step using updated 2x2 Broyden Jacobian
        const errX = this.target.x - observation.actualX;
        const errY = this.target.y - observation.actualY;
        const rawStep = solveRegularizedStep2x2(
          this.jacobian,
          errX,
          errY,
          this.tikhonovLambda,
        );

        let dHoriz = Math.round(rawStep.dHoriz * this.stepDamping);
        let dHeight = Math.round(rawStep.dHeight * this.stepDamping);

        // Prevent integer-rounding stall when still outside tolerance
        if (dHoriz === 0 && dHeight === 0 && errorFt >= this.toleranceFt) {
          if (Math.abs(rawStep.dHoriz) >= Math.abs(rawStep.dHeight)) {
            dHoriz = Math.sign(rawStep.dHoriz || errX);
          } else {
            dHeight = Math.sign(rawStep.dHeight || errY);
          }
        }

        const proposed: SpinshotShot = {
          horiz: firedShot.horiz + dHoriz,
          speed: firedShot.speed,
          spin: firedShot.spin,
          height: firedShot.height + dHeight,
          feed: this.feed,
        };

        const safe = clampShotToSafetyEnvelope(
          proposed,
          firedShot,
          this.safetyEnvelope,
        );
        nextShot = safe.shot;
        note = `Error ${errorFt.toFixed(2)} ft → Δ(${nextShot.horiz - firedShot.horiz >= 0 ? '+' : ''}${nextShot.horiz - firedShot.horiz} horiz, ${nextShot.height - firedShot.height >= 0 ? '+' : ''}${nextShot.height - firedShot.height} height)${
          safe.wasClamped ? ' [clamped]' : ''
        }`;
      }

      this.currentProposal = nextShot;
    }

    const trial: AdaptiveTrialLog = {
      trialIndex,
      shot: { ...firedShot },
      actualX: observation.actualX,
      actualY: observation.actualY,
      classification: decision.classification,
      errorFt,
      jacobianUpdated,
      note,
    };
    this.history.push(trial);

    return {
      status: this.status,
      trial,
      nextShot,
      jacobian: this.getJacobian(),
      bestErrorFt: this.bestErrorFt,
    };
  }
}
