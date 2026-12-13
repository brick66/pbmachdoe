import {
  CMD_QUERY_STATUS,
  CMD_START_STOP,
  DRILL_PACKET_LENGTH,
  OPCODE_WRITE_DRILL,
  buildSingleShotDrillPacket,
  type BleConnectionState,
  type BleNotificationListener,
  type BleStateListener,
  type ConnectOptions,
  type SpinshotBleTransport,
  type SpinshotShot,
} from '../ble/spinshotBle.ts';

export const COURT_WIDTH_FT = 20;
export const COURT_HALF_WIDTH_FT = COURT_WIDTH_FT / 2; // 10 ft
export const COURT_LENGTH_FT = 44;
export const NET_Y_FT = 22;
export const NET_CENTER_HEIGHT_FT = 34 / 12; // 34" at court center (X = 0)
export const NET_POST_HEIGHT_FT = 36 / 12; // 36" at net posts (|X| = 11 ft)
export const NET_POST_X_FT = 11; // Standard 22 ft post spacing (1 ft outside 20 ft court)
export const NET_HEIGHT_FT = NET_CENTER_HEIGHT_FT;
export const NVZ_DEPTH_FT = 7; // Non-Volley Zone (kitchen): 22..29 ft on far side

/**
 * Net height profile across the court width: 34" at center (X = 0) rising smoothly
 * to 36" at the posts (|X| = 11 ft).
 */
export function getNetHeightAtX(xFt: number): number {
  const frac = Math.min(1, Math.abs(xFt) / NET_POST_X_FT);
  return (
    NET_CENTER_HEIGHT_FT +
    (NET_POST_HEIGHT_FT - NET_CENTER_HEIGHT_FT) * frac * frac
  );
}

export const SHOT_NOISE_SIGMA_FT = 0.4;

// Physical Spinshot machine dimensions & internal ball release point (front edge on baseline Y = 0)
export const MACHINE_WIDTH_FT = 12 / 12; // 12"
export const MACHINE_DEPTH_FT = 18 / 12; // 18"
export const MACHINE_TOTAL_HEIGHT_FT = 21.5 / 12; // 21.5" from ground to top
export const MACHINE_BODY_HEIGHT_FT = 19 / 12; // 19" cabinet height
export const MACHINE_FOOT_HEIGHT_FT =
  MACHINE_TOTAL_HEIGHT_FT - MACHINE_BODY_HEIGHT_FT; // 2.5" base clearance
export const MACHINE_BALL_LEFT_OFFSET_FT = 8 / 12; // 8" from machine -X edge to ball center (midline)
export const MACHINE_BALL_RIGHT_OFFSET_FT =
  MACHINE_WIDTH_FT - MACHINE_BALL_LEFT_OFFSET_FT; // 4" from machine +X edge to ball center

export const LAUNCH_X_FT = 0; // Ball center on court midline
export const LAUNCH_Y_FT = -5 / 12; // 5" back from front edge at baseline (Y = 0)
export const LAUNCH_HEIGHT_FT = 11 / 12; // 11" up from ground

const GRAVITY_FT_S2 = 32.174;
const BALL_MASS_SLUGS = 0.00178; // ~26 g pickleball
const BALL_RADIUS_FT = 0.1214; // ~74 mm diameter
const BALL_AREA_FT2 = Math.PI * BALL_RADIUS_FT * BALL_RADIUS_FT;
const AIR_DENSITY_SLUGS_FT3 = 0.002377;
const DRAG_COEFF = 0.58; // Perforated pickleball drag
const MAGNUS_COEFF_SCALE = 0.24;

export type ShotOutcome = 'in' | 'net' | 'out_long' | 'out_wide' | 'out_short';

export interface TrajectoryPoint {
  t: number;
  x: number;
  y: number;
  z: number;
}

export type BallCondition = 'fresh' | 'mixed' | 'worn';
export type RollerCondition = 'clean' | 'dusty' | 'glazed';
export type HopperLevel = 'full' | 'medium' | 'low';
export type ApproachDirection = 'up' | 'down' | 'neutral';

export interface MachineCondition {
  ballCondition: BallCondition;
  rollerCondition: RollerCondition;
  hopperLevel: HopperLevel;
  approachDirection: ApproachDirection;
  warmupShotsRemaining: number;
}

export const DEFAULT_MACHINE_CONDITION: MachineCondition = {
  ballCondition: 'fresh',
  rollerCondition: 'clean',
  hopperLevel: 'medium',
  approachDirection: 'neutral',
  warmupShotsRemaining: 0,
};

export interface SimulatorEnvironment {
  windXFtPerSec: number;
  windYFtPerSec: number;
  batteryPct: number;
  shotsFired: number;
  condition?: Partial<MachineCondition>;
}

export interface SimulatedShotResult {
  shotNumber: number;
  slot: number;
  command: SpinshotShot;
  launchSpeedFtPerSec: number;
  launchElevationDeg: number;
  launchAzimuthDeg: number;
  spinRpm: number;
  nominalLanding: { x: number; y: number };
  landing: { x: number; y: number };
  noiseFt: { dx: number; dy: number };
  netHeightFt: number | null;
  netTapeHeightFt: number;
  clearedNet: boolean;
  flightTimeSec: number;
  maxHeightFt: number;
  inBounds: boolean;
  inKitchen: boolean;
  outcome: ShotOutcome;
  environment: SimulatorEnvironment;
  trajectory: TrajectoryPoint[];
}

export type ShotListener = (result: SimulatedShotResult) => void;

interface BallState {
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
}

interface SpinVector {
  wx: number; // Topspin (>0) / backspin (<0) around +X axis
  wy: number;
  wz: number; // Sidespin coupled from yaw + spin
}

/**
 * Box-Muller standard normal sample N(0, 1).
 */
function sampleGaussian(rng: () => number = Math.random): number {
  let u1 = rng();
  while (u1 <= Number.EPSILON) {
    u1 = rng();
  }
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

function decodeSignedByte(byte: number): number {
  const b = byte & 0xff;
  return b >= 128 ? b - 256 : b;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function derivatives(
  s: BallState,
  spin: SpinVector,
  windX: number,
  windY: number,
): BallState {
  const vrx = s.vx - windX;
  const vry = s.vy - windY;
  const vrz = s.vz;
  const speed = Math.hypot(vrx, vry, vrz);

  if (speed < 1e-6) {
    return { x: s.vx, y: s.vy, z: s.vz, vx: 0, vy: 0, vz: -GRAVITY_FT_S2 };
  }

  const qFactor =
    (0.5 * AIR_DENSITY_SLUGS_FT3 * BALL_AREA_FT2) / BALL_MASS_SLUGS;

  // Quadratic aerodynamic drag
  const dragAccelMag = qFactor * DRAG_COEFF * speed;
  const axDrag = -dragAccelMag * vrx;
  const ayDrag = -dragAccelMag * vry;
  const azDrag = -dragAccelMag * vrz;

  // Magnus acceleration proportional to (omega x v_rel)
  // For topspin (wx > 0) moving along +Y (vry > 0):
  // (wx, 0, 0) x (0, vry, 0) = (0, 0, +wx*vry), so downward force uses -(omega x v_rel).
  const omegaMag = Math.hypot(spin.wx, spin.wy, spin.wz);
  const spinRatio = (BALL_RADIUS_FT * omegaMag) / speed;
  const cl =
    omegaMag > 1e-6
      ? (MAGNUS_COEFF_SCALE * spinRatio) / (0.35 + spinRatio)
      : 0;

  // Cross product -(omega x v_rel)
  const cx = -(spin.wy * vrz - spin.wz * vry);
  const cy = -(spin.wz * vrx - spin.wx * vrz);
  const cz = -(spin.wx * vry - spin.wy * vrx);
  const crossMag = Math.hypot(cx, cy, cz);

  let axMagnus = 0;
  let ayMagnus = 0;
  let azMagnus = 0;
  if (crossMag > 1e-6 && cl > 0) {
    const magnusMag = qFactor * cl * speed * speed;
    axMagnus = (magnusMag * cx) / crossMag;
    ayMagnus = (magnusMag * cy) / crossMag;
    azMagnus = (magnusMag * cz) / crossMag;
  }

  return {
    x: s.vx,
    y: s.vy,
    z: s.vz,
    vx: axDrag + axMagnus,
    vy: ayDrag + ayMagnus,
    vz: -GRAVITY_FT_S2 + azDrag + azMagnus,
  };
}

function rk4Step(
  s: BallState,
  dt: number,
  spin: SpinVector,
  windX: number,
  windY: number,
): BallState {
  const k1 = derivatives(s, spin, windX, windY);
  const s2: BallState = {
    x: s.x + 0.5 * dt * k1.x,
    y: s.y + 0.5 * dt * k1.y,
    z: s.z + 0.5 * dt * k1.z,
    vx: s.vx + 0.5 * dt * k1.vx,
    vy: s.vy + 0.5 * dt * k1.vy,
    vz: s.vz + 0.5 * dt * k1.vz,
  };
  const k2 = derivatives(s2, spin, windX, windY);
  const s3: BallState = {
    x: s.x + 0.5 * dt * k2.x,
    y: s.y + 0.5 * dt * k2.y,
    z: s.z + 0.5 * dt * k2.z,
    vx: s.vx + 0.5 * dt * k2.vx,
    vy: s.vy + 0.5 * dt * k2.vy,
    vz: s.vz + 0.5 * dt * k2.vz,
  };
  const k3 = derivatives(s3, spin, windX, windY);
  const s4: BallState = {
    x: s.x + dt * k3.x,
    y: s.y + dt * k3.y,
    z: s.z + dt * k3.z,
    vx: s.vx + dt * k3.vx,
    vy: s.vy + dt * k3.vy,
    vz: s.vz + dt * k3.vz,
  };
  const k4 = derivatives(s4, spin, windX, windY);

  return {
    x: s.x + (dt / 6) * (k1.x + 2 * k2.x + 2 * k3.x + k4.x),
    y: s.y + (dt / 6) * (k1.y + 2 * k2.y + 2 * k3.y + k4.y),
    z: s.z + (dt / 6) * (k1.z + 2 * k2.z + 2 * k3.z + k4.z),
    vx: s.vx + (dt / 6) * (k1.vx + 2 * k2.vx + 2 * k3.vx + k4.vx),
    vy: s.vy + (dt / 6) * (k1.vy + 2 * k2.vy + 2 * k3.vy + k4.vy),
    vz: s.vz + (dt / 6) * (k1.vz + 2 * k2.vz + 2 * k3.vz + k4.vz),
  };
}

/**
 * Simulates a single pickleball trajectory from Spinshot parameters on a 20x44 ft court.
 * Includes nonlinear coupling between speed, spin (Magnus), height, and horiz,
 * plus wind/battery drift and Gaussian landing noise (sigma = 0.4 ft).
 */
export function simulatePickleballShot(
  shot: SpinshotShot,
  env: SimulatorEnvironment,
  options: {
    slot?: number;
    shotNumber?: number;
    includeNoise?: boolean;
    noiseSigmaFt?: number;
    rng?: () => number;
  } = {},
): SimulatedShotResult {
  const slot = options.slot ?? 1;
  const shotNumber = options.shotNumber ?? env.shotsFired + 1;
  const includeNoise = options.includeNoise ?? true;
  const noiseSigmaFt = options.noiseSigmaFt ?? SHOT_NOISE_SIGMA_FT;
  const rng = options.rng ?? Math.random;

  // Normalize machine controls into physical operating ranges
  // horiz: 1..20 (10 = center), speed: 1..20, spin: -9..+9, height: 1..50
  const speedNorm = clamp((shot.speed - 1) / 19, 0, 1);
  const spinNorm = clamp(shot.spin / 9, -1, 1);
  const heightNorm = clamp((shot.height - 1) / 49, 0, 1);
  const horizNorm = clamp((shot.horiz - 10) / 10, -1, 1);

  // Resolve machine condition nuisance factors (defaults preserve clean baseline physics)
  const cond: MachineCondition = {
    ...DEFAULT_MACHINE_CONDITION,
    ...(env.condition ?? {}),
  };

  // Ball condition impact: worn/mixed balls slip more on wheels and scatter wider
  const ballNoiseMult =
    cond.ballCondition === 'worn'
      ? 2.2
      : cond.ballCondition === 'mixed'
        ? 1.55
        : 1.0;
  const ballSpeedFactor =
    cond.ballCondition === 'worn'
      ? 0.96
      : cond.ballCondition === 'mixed'
        ? 0.985
        : 1.0;

  // Dual-roller condition: dusty/glazed rubber reduces grip and spin transfer
  const rollerNoiseMult =
    cond.rollerCondition === 'glazed'
      ? 1.75
      : cond.rollerCondition === 'dusty'
        ? 1.3
        : 1.0;
  const rollerSpeedFactor =
    cond.rollerCondition === 'glazed'
      ? 0.95
      : cond.rollerCondition === 'dusty'
        ? 0.985
        : 1.0;
  const rollerSpinFactor =
    cond.rollerCondition === 'glazed'
      ? 0.82
      : cond.rollerCondition === 'dusty'
        ? 0.92
        : 1.0;

  // Hopper head pressure subtle effect
  const hopperSpeedFactor =
    cond.hopperLevel === 'full' ? 1.008 : cond.hopperLevel === 'low' ? 0.992 : 1.0;
  const hopperNoiseMult = cond.hopperLevel === 'low' ? 1.12 : 1.0;

  // Startup / warm-up instability (first cold shots before wheels & feeder settle)
  const isColdStart = cond.warmupShotsRemaining > 0;
  const warmupNoiseMult = isColdStart ? 1.75 : 1.0;
  const warmupSpeedFactor = isColdStart ? 0.97 : 1.0;

  // Wheel recovery time (feed interval): fast feed (< 4s) at high speed/spin causes RPM sag + scatter
  const recoveryDeficit = Math.max(0, (4 - clamp(shot.feed, 1, 10)) / 3);
  const motorLoad = 0.55 * speedNorm + 0.45 * Math.abs(spinNorm);
  const recoverySpeedFactor = 1 - 0.065 * recoveryDeficit * motorLoad;
  const recoveryNoiseMult = 1 + 0.85 * recoveryDeficit * (0.4 + 0.6 * motorLoad);

  // Elevation actuator backlash (approaching target height from above vs below)
  const backlashDeg =
    cond.approachDirection === 'down'
      ? 0.75
      : cond.approachDirection === 'up'
        ? -0.35
        : 0;

  // Heteroscedastic mechanical scatter: high speed + heavy spin amplifies wheel slip dispersion
  const loadNoiseMult = 1 + 0.45 * speedNorm * Math.abs(spinNorm);
  const effectiveNoiseSigmaFt =
    noiseSigmaFt *
    ballNoiseMult *
    rollerNoiseMult *
    hopperNoiseMult *
    warmupNoiseMult *
    recoveryNoiseMult *
    loadNoiseMult;

  // Battery voltage sag factor: 100% -> 1.00, 0% -> 0.90 (nonlinear knee below 40%)
  const batteryFrac = clamp(env.batteryPct / 100, 0, 1);
  const batteryFactor =
    0.92 + 0.08 * Math.pow(batteryFrac, 0.7);

  // Nonlinear wheel-speed coupling:
  // Base exit speed ~34..84 ft/s (~23..57 mph); high differential spin introduces wheel slip,
  // and high elevation slightly increases mechanical feed friction.
  const baseSpeedFtPerSec = 34 + 50 * Math.pow(speedNorm, 0.94);
  const spinSlipFactor = 1 - 0.075 * spinNorm * spinNorm;
  const heightLoadFactor = 1 - 0.03 * heightNorm * heightNorm;
  const launchSpeedFtPerSec =
    baseSpeedFtPerSec *
    spinSlipFactor *
    heightLoadFactor *
    batteryFactor *
    ballSpeedFactor *
    rollerSpeedFactor *
    hopperSpeedFactor *
    warmupSpeedFactor *
    recoverySpeedFactor;

  // Nonlinear elevation coupling:
  // Actuator linkage maps height (1..50) to 6..46 deg (allowing soft high-arc kitchen drops & lobs),
  // coupled with spin wheel-pinch deflection and slight yaw-induced elevation sag.
  const baseElevationDeg =
    6 + 40 * (0.85 * heightNorm + 0.15 * Math.sin(heightNorm * Math.PI * 0.5));
  const spinPinchDeg = -2.4 * spinNorm * (0.4 + 0.6 * speedNorm);
  const horizElevationCouplingDeg = -0.8 * horizNorm * horizNorm;
  const launchElevationDeg = clamp(
    baseElevationDeg + spinPinchDeg + horizElevationCouplingDeg + backlashDeg,
    3,
    52,
  );

  // Nonlinear azimuth coupling:
  // Base sweep +/-20.5 deg (enough to reach both far corners AND +/-8 ft kitchen/net edges),
  // slightly tightened at high exit speeds and shifted by spin-yaw torque.
  const launchAzimuthDeg =
    horizNorm * (20.5 - 1.6 * speedNorm * speedNorm) +
    0.9 * horizNorm * spinNorm * (0.35 + 0.65 * speedNorm);

  // Spin RPM coupled to both spin dial, wheel speed, and roller rubber grip
  const spinRpm =
    spinNorm *
    (1050 + 1850 * Math.pow(speedNorm, 0.85)) *
    batteryFactor *
    rollerSpinFactor *
    recoverySpeedFactor;
  const omegaRadPerSec = (spinRpm * 2 * Math.PI) / 60;

  // Off-center yaw tilts the spin axis slightly, inducing sidespin coupling
  const sideSpinFraction = 0.16 * horizNorm;
  const spinVec: SpinVector = {
    wx: omegaRadPerSec * Math.cos(sideSpinFraction),
    wy: 0,
    wz: omegaRadPerSec * Math.sin(sideSpinFraction),
  };

  const elevRad = (launchElevationDeg * Math.PI) / 180;
  const azimRad = (launchAzimuthDeg * Math.PI) / 180;

  let state: BallState = {
    x: LAUNCH_X_FT,
    y: LAUNCH_Y_FT,
    z: LAUNCH_HEIGHT_FT,
    vx: launchSpeedFtPerSec * Math.cos(elevRad) * Math.sin(azimRad),
    vy: launchSpeedFtPerSec * Math.cos(elevRad) * Math.cos(azimRad),
    vz: launchSpeedFtPerSec * Math.sin(elevRad),
  };

  const dt = 0.005;
  const maxTime = 4.0;
  let t = 0;
  let maxHeightFt = state.z;
  let netHeightFt: number | null = null;
  let netTapeHeightFt = NET_CENTER_HEIGHT_FT;
  let clearedNet = true;

  const trajectory: TrajectoryPoint[] = [{ t: 0, x: state.x, y: state.y, z: state.z }];
  let stepCount = 0;

  while (t < maxTime) {
    const prev = state;
    const next = rk4Step(prev, dt, spinVec, env.windXFtPerSec, env.windYFtPerSec);
    const nextT = t + dt;
    stepCount++;

    if (next.z > maxHeightFt) {
      maxHeightFt = next.z;
    }

    // Check net plane crossing at Y = 22 ft (34" center -> 36" at posts)
    if (netHeightFt === null && prev.y < NET_Y_FT && next.y >= NET_Y_FT) {
      const frac = (NET_Y_FT - prev.y) / (next.y - prev.y);
      const zAtNet = prev.z + frac * (next.z - prev.z);
      const xAtNet = prev.x + frac * (next.x - prev.x);
      const tAtNet = t + frac * dt;
      netHeightFt = zAtNet;
      netTapeHeightFt = getNetHeightAtX(xAtNet);

      if (zAtNet < netTapeHeightFt) {
        clearedNet = false;
        trajectory.push({ t: tAtNet, x: xAtNet, y: NET_Y_FT, z: zAtNet });
        state = { ...next, x: xAtNet, y: NET_Y_FT, z: zAtNet };
        t = tAtNet;
        break;
      }
    }

    // Check ground impact (Z <= 0)
    if (next.z <= 0) {
      const frac = prev.z / (prev.z - next.z);
      const xLand = prev.x + frac * (next.x - prev.x);
      const yLand = prev.y + frac * (next.y - prev.y);
      const tLand = t + frac * dt;
      trajectory.push({ t: tLand, x: xLand, y: yLand, z: 0 });
      state = { ...next, x: xLand, y: yLand, z: 0 };
      t = tLand;
      break;
    }

    if (stepCount % 4 === 0) {
      trajectory.push({ t: nextT, x: next.x, y: next.y, z: next.z });
    }

    state = next;
    t = nextT;
  }

  const nominalLanding = { x: state.x, y: state.y };

  // Apply Gaussian shot noise scaled by mechanical/condition dispersion
  const dx = includeNoise ? sampleGaussian(rng) * effectiveNoiseSigmaFt : 0;
  const dy = includeNoise ? sampleGaussian(rng) * effectiveNoiseSigmaFt : 0;

  const landing = clearedNet
    ? { x: nominalLanding.x + dx, y: Math.max(0, nominalLanding.y + dy) }
    : { x: nominalLanding.x + dx * 0.25, y: NET_Y_FT };

  // Classify outcome on 20 x 44 ft court (target side: Y in [22, 44], X in [-10, 10])
  let outcome: ShotOutcome;
  if (!clearedNet) {
    outcome = 'net';
  } else if (landing.y < NET_Y_FT) {
    outcome = 'out_short';
  } else if (landing.y > COURT_LENGTH_FT) {
    outcome = 'out_long';
  } else if (Math.abs(landing.x) > COURT_HALF_WIDTH_FT) {
    outcome = 'out_wide';
  } else {
    outcome = 'in';
  }

  const inBounds = outcome === 'in';
  const inKitchen =
    inBounds &&
    landing.y >= NET_Y_FT &&
    landing.y <= NET_Y_FT + NVZ_DEPTH_FT;

  return {
    shotNumber,
    slot,
    command: { ...shot },
    launchSpeedFtPerSec,
    launchElevationDeg,
    launchAzimuthDeg,
    spinRpm,
    nominalLanding,
    landing,
    noiseFt: { dx, dy },
    netHeightFt,
    netTapeHeightFt,
    clearedNet,
    flightTimeSec: t,
    maxHeightFt,
    inBounds,
    inKitchen,
    outcome,
    environment: { ...env },
    trajectory,
  };
}

const DEFAULT_SHOT: SpinshotShot = {
  horiz: 10,
  speed: 11,
  spin: 2,
  height: 24,
  feed: 4,
};

export class MockSpinshotDriver implements SpinshotBleTransport {
  private _state: BleConnectionState = 'disconnected';
  private _isRunning = false;
  private activeSlot = 1;
  private readonly drills = new Map<number, SpinshotShot>([[1, { ...DEFAULT_SHOT }]]);
  private feedTimer: ReturnType<typeof setInterval> | null = null;

  private env: SimulatorEnvironment = {
    windXFtPerSec: 0.35,
    windYFtPerSec: -0.2,
    batteryPct: 100,
    shotsFired: 0,
    condition: { ...DEFAULT_MACHINE_CONDITION },
  };
  private baseNoiseSigmaFt = SHOT_NOISE_SIGMA_FT;

  private readonly notificationListeners = new Set<BleNotificationListener>();
  private readonly stateListeners = new Set<BleStateListener>();
  private readonly shotListeners = new Set<ShotListener>();

  get state(): BleConnectionState {
    return this._state;
  }

  get deviceName(): string | null {
    return this._state === 'connected' ? 'Spinshot Sim (20×44 ft)' : null;
  }

  get isConnected(): boolean {
    return this._state === 'connected';
  }

  get isRunning(): boolean {
    return this._isRunning;
  }

  getEnvironment(): SimulatorEnvironment {
    return {
      ...this.env,
      condition: { ...DEFAULT_MACHINE_CONDITION, ...(this.env.condition ?? {}) },
    };
  }

  getNoiseSigmaFt(): number {
    return this.baseNoiseSigmaFt;
  }

  setNoiseSigmaFt(sigmaFt: number): void {
    this.baseNoiseSigmaFt = clamp(sigmaFt, 0, 3.0);
  }

  setMachineCondition(partial: Partial<MachineCondition>): void {
    this.env.condition = {
      ...DEFAULT_MACHINE_CONDITION,
      ...(this.env.condition ?? {}),
      ...partial,
    };
  }

  resetEnvironment(overrides: Partial<SimulatorEnvironment> = {}): void {
    this.env = {
      windXFtPerSec: overrides.windXFtPerSec ?? 0.35,
      windYFtPerSec: overrides.windYFtPerSec ?? -0.2,
      batteryPct: overrides.batteryPct ?? 100,
      shotsFired: overrides.shotsFired ?? 0,
      condition: {
        ...DEFAULT_MACHINE_CONDITION,
        ...(this.env.condition ?? {}),
        ...(overrides.condition ?? {}),
      },
    };
  }

  onNotification(listener: BleNotificationListener): () => void {
    this.notificationListeners.add(listener);
    return () => {
      this.notificationListeners.delete(listener);
    };
  }

  onStateChange(listener: BleStateListener): () => void {
    this.stateListeners.add(listener);
    return () => {
      this.stateListeners.delete(listener);
    };
  }

  onShot(listener: ShotListener): () => void {
    this.shotListeners.add(listener);
    return () => {
      this.shotListeners.delete(listener);
    };
  }

  async connect(_options?: ConnectOptions): Promise<void> {
    if (this._state === 'connected') {
      return;
    }
    this.setState('connecting');
    await new Promise((resolve) => setTimeout(resolve, 120));
    this.setState('connected');
    this.emitStatusPacket();
  }

  async disconnect(): Promise<void> {
    this.stopFeedLoop();
    this._isRunning = false;
    this.setState('disconnected');
  }

  async sendCommand(bytes: Uint8Array): Promise<void> {
    if (!this.isConnected) {
      throw new Error('Mock Spinshot simulator is not connected.');
    }

    // Mirror BLE chunk pacing slightly for realistic async behavior
    await new Promise((resolve) => setTimeout(resolve, 15));

    if (bytes.length >= 2 && bytes[0] === 0x50 && bytes[1] === 0x00) {
      this._isRunning = !this._isRunning;
      if (this._isRunning) {
        this.startFeedLoop();
      } else {
        this.stopFeedLoop();
      }
      this.emitStatusPacket();
      return;
    }

    if (bytes.length >= 2 && bytes[0] === 0x50 && bytes[1] === 0x4f) {
      this.emitStatusPacket();
      return;
    }

    if (bytes.length === DRILL_PACKET_LENGTH && bytes[0] === OPCODE_WRITE_DRILL) {
      const slot = bytes[1];
      const shot: SpinshotShot = {
        horiz: bytes[2],
        speed: bytes[3],
        spin: decodeSignedByte(bytes[4]),
        height: bytes[5],
        feed: bytes[6],
      };
      this.activeSlot = slot;
      this.drills.set(slot, shot);

      if (this._isRunning) {
        this.startFeedLoop();
      }

      // Acknowledge 0x51 write
      this.emitNotification(new Uint8Array([0x51, slot, 0x01]));
      return;
    }

    // Generic echo ack for unrecognized commands
    this.emitNotification(bytes.slice());
  }

  async sendStartStop(): Promise<void> {
    await this.sendCommand(CMD_START_STOP);
  }

  async queryStatus(): Promise<void> {
    await this.sendCommand(CMD_QUERY_STATUS);
  }

  async writeSingleShotDrill(
    slot: number,
    shot: SpinshotShot,
  ): Promise<Uint8Array> {
    const packet = buildSingleShotDrillPacket(slot, shot);
    await this.sendCommand(packet);
    return packet;
  }

  /**
   * Fires one simulated shot immediately using either the supplied shot or the active drill slot,
   * advancing wind and battery drift and notifying listeners.
   */
  fireShot(overrideShot?: SpinshotShot): SimulatedShotResult {
    const shot = overrideShot ?? this.drills.get(this.activeSlot) ?? DEFAULT_SHOT;
    this.advanceDrift();
    const result = simulatePickleballShot(shot, this.env, {
      slot: this.activeSlot,
      shotNumber: this.env.shotsFired,
      noiseSigmaFt: this.baseNoiseSigmaFt,
    });

    for (const listener of this.shotListeners) {
      listener(result);
    }

    // Emit compact telemetry notification:
    // [0x52, slot, outcomeCode, batteryPct, xDeciFtSigned, yDeciFtHi, yDeciFtLo]
    const outcomeCode =
      result.outcome === 'in'
        ? 0
        : result.outcome === 'net'
          ? 1
          : result.outcome === 'out_long'
            ? 2
            : result.outcome === 'out_wide'
              ? 3
              : 4;
    const xDeci = clamp(Math.round(result.landing.x * 10), -127, 127) & 0xff;
    const yDeci = clamp(Math.round(result.landing.y * 10), 0, 65535);
    this.emitNotification(
      new Uint8Array([
        0x52,
        this.activeSlot & 0xff,
        outcomeCode,
        Math.round(this.env.batteryPct) & 0xff,
        xDeci,
        (yDeci >> 8) & 0xff,
        yDeci & 0xff,
      ]),
    );

    return result;
  }

  private advanceDrift(): void {
    this.env.shotsFired += 1;

    if (
      this.env.condition &&
      typeof this.env.condition.warmupShotsRemaining === 'number' &&
      this.env.condition.warmupShotsRemaining > 0
    ) {
      this.env.condition.warmupShotsRemaining -= 1;
    }

    // Slight battery voltage/charge drain per shot (~0.18% per ball)
    this.env.batteryPct = clamp(this.env.batteryPct - 0.18, 15, 100);

    // Gentle mean-reverting wind drift (bounded to light breeze +/- 3.5 ft/s ~ 2.4 mph)
    const meanRevert = 0.92;
    this.env.windXFtPerSec = clamp(
      this.env.windXFtPerSec * meanRevert + sampleGaussian() * 0.25,
      -3.5,
      3.5,
    );
    this.env.windYFtPerSec = clamp(
      this.env.windYFtPerSec * meanRevert + sampleGaussian() * 0.25,
      -3.5,
      3.5,
    );
  }

  private startFeedLoop(): void {
    this.stopFeedLoop();
    const activeShot = this.drills.get(this.activeSlot) ?? DEFAULT_SHOT;
    const intervalMs = clamp(activeShot.feed, 1, 10) * 1000;
    // Fire first ball quickly, then repeat on feed cadence
    this.fireShot(activeShot);
    this.feedTimer = setInterval(() => {
      if (!this.isConnected || !this._isRunning) {
        this.stopFeedLoop();
        return;
      }
      this.fireShot();
    }, intervalMs);
  }

  private stopFeedLoop(): void {
    if (this.feedTimer !== null) {
      clearInterval(this.feedTimer);
      this.feedTimer = null;
    }
  }

  private emitStatusPacket(): void {
    this.emitNotification(
      new Uint8Array([
        0x50,
        0x4f,
        this._isRunning ? 0x01 : 0x00,
        this.activeSlot & 0xff,
        Math.round(this.env.batteryPct) & 0xff,
      ]),
    );
  }

  private emitNotification(payload: Uint8Array): void {
    for (const listener of this.notificationListeners) {
      listener(payload);
    }
  }

  private setState(next: BleConnectionState): void {
    if (this._state === next) {
      return;
    }
    this._state = next;
    const name = this.deviceName;
    for (const listener of this.stateListeners) {
      listener(next, name);
    }
  }
}

export const mockSpinshot = new MockSpinshotDriver();
