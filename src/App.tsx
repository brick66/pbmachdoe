import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  SpinshotBleDriver,
  parseSpinshotNotification,
  spinshotBle,
  type BleConnectionState,
  type SpinshotBleTransport,
  type SpinshotShot,
} from './ble/spinshotBle';
import { AdaptiveLabPanel } from './learning/AdaptiveLabPanel';
import type {
  FeasibilityProbeRecord,
  FeasibleCorridor,
} from './learning/feasibilityExplorer';
import { StudyWorkflowPanel } from './learning/StudyWorkflowPanel';
import {
  DEFAULT_SAFETY_ENVELOPE,
  clampShotToSafetyEnvelope,
  handleCensoredShot,
  type CensoredShotDecision,
  type SafetyEnvelopeConfig,
} from './learning/safetyEnvelope';
import { isSupabaseConfigured } from './lib/supabase';
import {
  COURT_HALF_WIDTH_FT,
  COURT_LENGTH_FT,
  COURT_WIDTH_FT,
  LAUNCH_X_FT,
  LAUNCH_Y_FT,
  MACHINE_BALL_LEFT_OFFSET_FT,
  MACHINE_DEPTH_FT,
  MACHINE_WIDTH_FT,
  NET_CENTER_HEIGHT_FT,
  NET_POST_HEIGHT_FT,
  NET_Y_FT,
  NVZ_DEPTH_FT,
  SHOT_NOISE_SIGMA_FT,
  mockSpinshot,
  simulatePickleballShot,
  type SimulatedShotResult,
} from './sim/mockSpinshot';
import {
  BallSpinDisplay,
  TrajectoryCurveDisplay,
} from './components/TrajectoryAndSpinDisplay';
import { CourtCameraView } from './vision/CourtCameraView';
import { DualCameraPanel } from './vision/DualCameraPanel';
import { SideCameraView } from './vision/SideCameraView';
import type { BounceEvent } from './vision/bounceDetector';
import {
  dualCameraSync,
  fuseDualCameraReading,
  type CameraRole,
  type FusedBounceReading,
  type SideCameraEvent,
} from './vision/cameraSync';
import type { Point2D } from './vision/homography';

type TransportMode = 'simulator' | 'ble';

const INITIAL_SHOT: SpinshotShot = {
  horiz: 10,
  speed: 10,
  spin: 1,
  height: 16,
  feed: 4,
};

function formatHex(bytes: Uint8Array): string {
  return Array.from(bytes)
    .map((b) => b.toString(16).padStart(2, '0').toUpperCase())
    .join(' ');
}

function outcomeBadgeClass(outcome: SimulatedShotResult['outcome']): string {
  if (outcome === 'in') return 'ok';
  if (outcome === 'net') return 'err';
  return 'warn';
}

export function App() {
  const [mode, setMode] = useState<TransportMode>('simulator');
  const [connState, setConnState] = useState<BleConnectionState>(
    mockSpinshot.state,
  );
  const [deviceName, setDeviceName] = useState<string | null>(
    mockSpinshot.deviceName,
  );
  const [firmwareVersion, setFirmwareVersion] = useState<string | null>(null);
  const [machineRunning, setMachineRunning] = useState<boolean | null>(null);
  const [slot, setSlot] = useState<number>(1);
  const [shot, setShot] = useState<SpinshotShot>(INITIAL_SHOT);
  const [simNoiseSigma, setSimNoiseSigma] = useState<number>(
    SHOT_NOISE_SIGMA_FT,
  );
  const [shots, setShots] = useState<SimulatedShotResult[]>([]);
  const [targetPoint, setTargetPoint] = useState<Point2D | null>({
    x: 0,
    y: 34,
  });
  const [lastBounce, setLastBounce] = useState<BounceEvent | null>(null);
  const [dualCamEnabled, setDualCamEnabled] = useState(false);
  const [cameraRole, setCameraRole] = useState<CameraRole>('primary');
  const [lastSideEvent, setLastSideEvent] = useState<SideCameraEvent | null>(
    null,
  );
  const [lastFusedReading, setLastFusedReading] =
    useState<FusedBounceReading | null>(null);

  const [safetyConfig, setSafetyConfig] = useState<SafetyEnvelopeConfig>(
    () => ({
      bounds: {
        horiz: { ...DEFAULT_SAFETY_ENVELOPE.bounds.horiz },
        speed: { ...DEFAULT_SAFETY_ENVELOPE.bounds.speed },
        spin: { ...DEFAULT_SAFETY_ENVELOPE.bounds.spin },
        height: { ...DEFAULT_SAFETY_ENVELOPE.bounds.height },
      },
      maxStep: { ...DEFAULT_SAFETY_ENVELOPE.maxStep },
      netHitHeightBump: DEFAULT_SAFETY_ENVELOPE.netHitHeightBump,
      nominalSafeShot: { ...DEFAULT_SAFETY_ENVELOPE.nominalSafeShot },
    }),
  );
  const [showSafetyConfig, setShowSafetyConfig] = useState(false);
  const [lastCommittedShot, setLastCommittedShot] =
    useState<SpinshotShot | null>(null);
  const [lastInBoundsShot, setLastInBoundsShot] = useState<SpinshotShot | null>(
    null,
  );
  const [lastSafetyDecision, setLastSafetyDecision] =
    useState<CensoredShotDecision | null>(null);
  const [feasibleCorridor, setFeasibleCorridor] =
    useState<FeasibleCorridor | null>(null);
  const [stage0Probes, setStage0Probes] = useState<FeasibilityProbeRecord[]>(
    [],
  );

  const [logs, setLogs] = useState<string[]>([]);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [busy, setBusy] = useState<boolean>(false);

  const hasWebBluetooth = SpinshotBleDriver.isSupported();

  const transport: SpinshotBleTransport = useMemo(
    () => (mode === 'simulator' ? mockSpinshot : spinshotBle),
    [mode],
  );

  const appendLog = useCallback((entry: string) => {
    const ts = new Date().toLocaleTimeString([], {
      hour12: false,
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    });
    setLogs((prev) => [`[${ts}] ${entry}`, ...prev].slice(0, 24));
  }, []);

  useEffect(() => {
    setConnState(transport.state);
    setDeviceName(transport.deviceName);
    setFirmwareVersion(null);
    setMachineRunning(null);

    const offState = transport.onStateChange((nextState, nextName) => {
      setConnState(nextState);
      setDeviceName(nextName);
      if (nextState === 'disconnected') {
        setFirmwareVersion(null);
        setMachineRunning(null);
      }
      appendLog(
        `State -> ${nextState}${nextName ? ` (${nextName})` : ''}`,
      );
    });

    const offNotify = transport.onNotification((payload) => {
      const parsed = parseSpinshotNotification(payload);
      if (parsed.kind === 'version' && parsed.firmwareVersion) {
        setFirmwareVersion(parsed.firmwareVersion);
      } else if (parsed.kind === 'status' && parsed.isRunning !== undefined) {
        setMachineRunning(parsed.isRunning);
      }
      if (parsed.ascii) {
        appendLog(
          `RX (${payload.length}B): "${parsed.ascii}" [${formatHex(payload)}]`,
        );
      } else {
        appendLog(`RX (${payload.length}B): ${formatHex(payload)}`);
      }
    });

    return () => {
      offState();
      offNotify();
    };
  }, [transport, appendLog]);

  useEffect(() => {
    mockSpinshot.setNoiseSigmaFt(simNoiseSigma);
  }, [simNoiseSigma]);

  useEffect(() => {
    return mockSpinshot.onShot((result) => {
      setShots((prev) => [result, ...prev].slice(0, 120));
      const decision = handleCensoredShot(
        result.command,
        {
          actualX: result.landing.x,
          actualY: result.landing.y,
          clearedNet: result.clearedNet,
        },
        lastInBoundsShot,
        safetyConfig,
      );
      setLastSafetyDecision(decision);
      if (decision.lastInBoundsShot) {
        setLastInBoundsShot(decision.lastInBoundsShot);
      }
    });
  }, [lastInBoundsShot, safetyConfig]);

  useEffect(() => {
    return dualCameraSync.onSideEvent((sideEvent) => {
      setLastSideEvent(sideEvent);
      const fused = fuseDualCameraReading(
        lastBounce
          ? {
              actualX: lastBounce.actualX,
              actualY: lastBounce.actualY,
              timestampMs: lastBounce.timestampMs,
            }
          : null,
        sideEvent,
      );
      if (fused) {
        setLastFusedReading(fused);
        const decision = handleCensoredShot(
          shot,
          {
            actualX: fused.actualX,
            actualY: fused.actualY,
            clearedNet: fused.type !== 'NET_HIT',
            explicitClass: fused.type,
          },
          lastInBoundsShot,
          safetyConfig,
        );
        setLastSafetyDecision(decision);
        if (decision.lastInBoundsShot) {
          setLastInBoundsShot(decision.lastInBoundsShot);
        }
        appendLog(
          `Fused ${fused.type}: (${fused.actualX.toFixed(1)}, ${fused.actualY.toFixed(1)}) ft`,
        );
      }
    });
  }, [lastBounce, shot, lastInBoundsShot, safetyConfig, appendLog]);

  const handleModeSwitch = async (nextMode: TransportMode) => {
    if (nextMode === mode) return;
    setErrorMsg(null);
    if (transport.isConnected) {
      await transport.disconnect();
    }
    setMode(nextMode);
    appendLog(
      `Switched to ${nextMode === 'simulator' ? 'Simulator Mode' : 'Live BLE'}`,
    );
  };

  const runAction = async (label: string, fn: () => Promise<void>) => {
    setErrorMsg(null);
    setBusy(true);
    try {
      await fn();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setErrorMsg(`${label}: ${msg}`);
      appendLog(`ERR (${label}): ${msg}`);
    } finally {
      setBusy(false);
    }
  };

  const handleConnectToggle = () => {
    if (connState === 'connected') {
      void runAction('Disconnect', () => transport.disconnect());
    } else {
      void runAction('Connect', () => transport.connect());
    }
  };

  const handleScanAllBle = () => {
    void runAction('Scan All BLE', () =>
      transport.connect({ acceptAllDevices: true }),
    );
  };

  const handleWriteDrill = () => {
    void runAction('Write Drill', async () => {
      const clamped = clampShotToSafetyEnvelope(
        shot,
        lastCommittedShot,
        safetyConfig,
      );
      if (clamped.wasClamped) {
        setShot(clamped.shot);
        appendLog(`Safety clamped: ${clamped.reasons.join(', ')}`);
      }
      const packet = await transport.writeSingleShotDrill(slot, clamped.shot);
      setLastCommittedShot(clamped.shot);
      appendLog(`TX 0x51 slot ${slot} (${packet.length}B)`);
    });
  };

  const handleStartStop = () => {
    void runAction('Start/Stop', async () => {
      await transport.sendStartStop();
      appendLog('TX Start/Stop [50 00]');
    });
  };

  const handleQueryStatus = () => {
    void runAction('Query Status', async () => {
      await transport.queryStatus();
      appendLog('TX Query Status [50 4F]');
    });
  };

  const handleFireSimShot = () => {
    setErrorMsg(null);
    const clamped = clampShotToSafetyEnvelope(
      shot,
      lastCommittedShot,
      safetyConfig,
    );
    if (clamped.wasClamped) {
      setShot(clamped.shot);
      appendLog(`Safety clamped: ${clamped.reasons.join(', ')}`);
    }
    setLastCommittedShot(clamped.shot);
    const result = mockSpinshot.fireShot(clamped.shot);
    appendLog(
      `Sim #${result.shotNumber}: (${result.landing.x.toFixed(1)}, ${result.landing.y.toFixed(1)}) ft · ${result.outcome}`,
    );
  };

  const handleTargetChange = (nextTarget: Point2D) => {
    setTargetPoint(nextTarget);
    appendLog(
      `Target set: (${nextTarget.x.toFixed(2)}, ${nextTarget.y.toFixed(2)}) ft`,
    );
  };

  const handleBounceDetected = (bounce: BounceEvent) => {
    setLastBounce(bounce);
    const fused = fuseDualCameraReading(
      {
        actualX: bounce.actualX,
        actualY: bounce.actualY,
        timestampMs: bounce.timestampMs,
      },
      dualCamEnabled ? lastSideEvent : null,
    );
    setLastFusedReading(fused);
    if (fused) {
      const decision = handleCensoredShot(
        shot,
        {
          actualX: fused.actualX,
          actualY: fused.actualY,
          clearedNet: fused.type !== 'NET_HIT',
          explicitClass: fused.type,
        },
        lastInBoundsShot,
        safetyConfig,
      );
      setLastSafetyDecision(decision);
      if (decision.lastInBoundsShot) {
        setLastInBoundsShot(decision.lastInBoundsShot);
      }
    }
    appendLog(
      `${bounce.source === 'manual' ? 'Manual' : 'CV'} bounce: (${bounce.actualX.toFixed(2)}, ${bounce.actualY.toFixed(2)}) ft`,
    );
  };

  const handleApplySafeRecovery = () => {
    if (!lastSafetyDecision) return;
    setShot(lastSafetyDecision.nextShot);
    setLastCommittedShot(lastSafetyDecision.nextShot);
    appendLog(`Applied safe recovery: ${lastSafetyDecision.actionSummary}`);
  };

  const latestShot = shots[0] ?? null;
  const env = latestShot?.environment ?? mockSpinshot.getEnvironment();

  const previewShot = useMemo(
    () =>
      simulatePickleballShot(shot, env, {
        slot,
        shotNumber: 0,
        includeNoise: false,
      }),
    [shot, slot, env.windXFtPerSec, env.windYFtPerSec, env.batteryPct],
  );

  // Map court coordinates (X in [-10, 10], Y in [0, 44]) into SVG viewBox (240 x 480)
  // Pad 20px horizontally (10px/ft) and 20px vertically (10px/ft), Y=44 at top, Y=0 at bottom.
  const toSvgX = (xFt: number) => 20 + (xFt + COURT_HALF_WIDTH_FT) * 10;
  const toSvgY = (yFt: number) => 20 + (COURT_LENGTH_FT - yFt) * 10;

  return (
    <div className="app-shell">
      <header className="top-bar">
        <div className="brand">
          <div className="brand-mark">
            <img src="/icon.svg" alt="Spinshot Adaptive Lab icon" />
          </div>
          <div>
            <h1>Spinshot Adaptive Lab</h1>
            <p>pbmachdoe · Adaptive DOE &amp; Ball-Machine Workbench</p>
          </div>
        </div>

        <div className="top-controls">
          <div
            className="mode-toggle"
            role="group"
            aria-label="Driver mode toggle"
          >
            <button
              type="button"
              className={`mode-btn ${mode === 'simulator' ? 'active' : ''}`}
              aria-pressed={mode === 'simulator'}
              onClick={() => void handleModeSwitch('simulator')}
            >
              Simulator Mode
            </button>
            <button
              type="button"
              className={`mode-btn ${mode === 'ble' ? 'active live' : ''}`}
              aria-pressed={mode === 'ble'}
              onClick={() => void handleModeSwitch('ble')}
            >
              Live BLE
            </button>
          </div>

          <span className="pill">
            <span
              className={`pill-dot ${connState === 'connected' ? 'ok' : ''}`}
            />
            {connState === 'connected'
              ? deviceName ?? 'Connected'
              : connState === 'connecting'
                ? 'Connecting...'
                : 'Disconnected'}
          </span>

          {firmwareVersion && (
            <span className="pill" title="Spinshot machine firmware version">
              <span className="pill-dot ok" />
              FW: {firmwareVersion}
            </span>
          )}

          {machineRunning !== null && (
            <span className="pill" title="Live machine running state from BLE telemetry">
              <span className={`pill-dot ${machineRunning ? 'ok' : ''}`} />
              {machineRunning ? 'Running' : 'Stopped'}
            </span>
          )}

          <span className="pill">
            <span className={`pill-dot ${isSupabaseConfigured ? 'ok' : ''}`} />
            Supabase: {isSupabaseConfigured ? 'Ready' : 'No env'}
          </span>
        </div>
      </header>

      {errorMsg && (
        <div className="error-banner" role="alert" style={{ marginTop: '1rem' }}>
          {errorMsg}
        </div>
      )}

      <main className="workbench">
        <div className="stack">
          <section className="card">
            <div className="card-header">
              <div>
                <span className="card-kicker">
                  {mode === 'simulator' ? 'Physics Simulator' : 'Web Bluetooth NUS'}
                </span>
                <h2>Machine Transport</h2>
              </div>
              {mode === 'ble' && !hasWebBluetooth && (
                <span className="pill">
                  <span className="pill-dot err" />
                  BLE Unavailable
                </span>
              )}
            </div>

            <div className="btn-row">
              <button
                type="button"
                className={`btn ${connState === 'connected' ? 'btn-danger' : 'btn-primary'}`}
                disabled={busy || (mode === 'ble' && !hasWebBluetooth)}
                onClick={handleConnectToggle}
              >
                {connState === 'connected'
                  ? 'Disconnect'
                  : mode === 'simulator'
                    ? 'Connect Simulator'
                    : 'Pair Spinshot BLE'}
              </button>
              {mode === 'ble' && connState !== 'connected' && (
                <button
                  type="button"
                  className="btn"
                  disabled={busy || !hasWebBluetooth}
                  title="Show every nearby BLE device (unfiltered) if Spinshot does not appear under the default NUS/name filter"
                  onClick={handleScanAllBle}
                >
                  Scan All BLE
                </button>
              )}
              <button
                type="button"
                className="btn"
                disabled={busy || connState !== 'connected'}
                onClick={handleStartStop}
              >
                Start / Stop
              </button>
              <button
                type="button"
                className="btn"
                disabled={busy || connState !== 'connected'}
                onClick={handleQueryStatus}
              >
                Query Status
              </button>
            </div>
          </section>

          <section className="card">
            <div className="card-header">
              <div>
                <span className="card-kicker">0x51 Single-Shot Drill</span>
                <h2>Shot Parameters</h2>
              </div>
              <span className="pill">Slot {slot}</span>
            </div>

            <div className="slider-grid">
              <div className="field">
                <label htmlFor="slot-range">
                  Drill Slot <strong>{slot}</strong>
                </label>
                <input
                  id="slot-range"
                  type="range"
                  min={1}
                  max={12}
                  value={slot}
                  onChange={(e) => setSlot(Number(e.target.value))}
                />
              </div>

              <div className="field">
                <label htmlFor="horiz-range">
                  Horiz (1–20) <strong>{shot.horiz}</strong>
                </label>
                <input
                  id="horiz-range"
                  type="range"
                  min={1}
                  max={20}
                  value={shot.horiz}
                  onChange={(e) =>
                    setShot((s) => ({ ...s, horiz: Number(e.target.value) }))
                  }
                />
              </div>

              <div className="field">
                <label htmlFor="speed-range">
                  Speed (1–20) <strong>{shot.speed}</strong>
                </label>
                <input
                  id="speed-range"
                  type="range"
                  min={1}
                  max={20}
                  value={shot.speed}
                  onChange={(e) =>
                    setShot((s) => ({ ...s, speed: Number(e.target.value) }))
                  }
                />
              </div>

              <div className="field">
                <label htmlFor="spin-range">
                  Spin (-9..+9) <strong>{shot.spin > 0 ? `+${shot.spin}` : shot.spin}</strong>
                </label>
                <input
                  id="spin-range"
                  type="range"
                  min={-9}
                  max={9}
                  value={shot.spin}
                  onChange={(e) =>
                    setShot((s) => ({ ...s, spin: Number(e.target.value) }))
                  }
                />
              </div>

              <div className="field">
                <label htmlFor="height-range">
                  Height (1–50) <strong>{shot.height}</strong>
                </label>
                <input
                  id="height-range"
                  type="range"
                  min={1}
                  max={50}
                  value={shot.height}
                  onChange={(e) =>
                    setShot((s) => ({ ...s, height: Number(e.target.value) }))
                  }
                />
              </div>

              <div className="field">
                <label htmlFor="feed-range">
                  Feed (1–10s) <strong>{shot.feed}</strong>
                </label>
                <input
                  id="feed-range"
                  type="range"
                  min={1}
                  max={10}
                  value={shot.feed}
                  onChange={(e) =>
                    setShot((s) => ({ ...s, feed: Number(e.target.value) }))
                  }
                />
              </div>

              {mode === 'simulator' && (
                <div className="field" style={{ gridColumn: '1 / -1' }}>
                  <label htmlFor="sigma-range">
                    Simulator Base Shot Noise (σ){' '}
                    <strong>{simNoiseSigma.toFixed(2)} ft</strong>
                  </label>
                  <input
                    id="sigma-range"
                    type="range"
                    min={0}
                    max={2.5}
                    step={0.05}
                    value={simNoiseSigma}
                    onChange={(e) => setSimNoiseSigma(Number(e.target.value))}
                  />
                </div>
              )}
            </div>

            <div className="btn-row">
              <button
                type="button"
                className="btn btn-primary"
                disabled={busy || connState !== 'connected'}
                onClick={handleWriteDrill}
              >
                Send 0x51 Drill Packet
              </button>
              {mode === 'simulator' && (
                <>
                  <button
                    type="button"
                    className="btn"
                    onClick={handleFireSimShot}
                  >
                    Fire Simulated Shot
                  </button>
                  <button
                    type="button"
                    className="btn"
                    onClick={() => {
                      mockSpinshot.resetEnvironment();
                      setShots([]);
                      appendLog('Reset simulator wind, battery, and scatter');
                    }}
                  >
                    Reset Sim
                  </button>
                </>
              )}
            </div>
          </section>

          <section className="card">
            <div className="card-header">
              <div>
                <span className="card-kicker">Safety Envelope &amp; Censored Shots</span>
                <h2>Bounds &amp; Recovery Guard</h2>
              </div>
              <button
                type="button"
                className="btn"
                style={{ padding: '0.32rem 0.65rem', fontSize: '0.76rem' }}
                onClick={() => setShowSafetyConfig((v) => !v)}
              >
                {showSafetyConfig ? 'Hide Bounds' : 'Edit Bounds'}
              </button>
            </div>

            <div className="metrics-grid">
              <div className="metric">
                <div className="metric-label">Classification</div>
                <div
                  className={`metric-val ${
                    lastSafetyDecision?.classification === 'IN_BOUNDS'
                      ? 'ok'
                      : lastSafetyDecision?.classification === 'NET_HIT'
                        ? 'err'
                        : lastSafetyDecision
                          ? 'warn'
                          : ''
                  }`}
                >
                  {lastSafetyDecision?.classification ?? '—'}
                </div>
              </div>
              <div className="metric">
                <div className="metric-label">Jacobian Guard</div>
                <div
                  className={`metric-val ${
                    lastSafetyDecision
                      ? lastSafetyDecision.updateJacobian
                        ? 'ok'
                        : 'warn'
                      : ''
                  }`}
                >
                  {lastSafetyDecision
                    ? lastSafetyDecision.updateJacobian
                      ? 'Update OK'
                      : 'Censored (Skip)'
                    : 'Ready'}
                </div>
              </div>
            </div>

            {lastSafetyDecision && (
              <div className="vision-hint">
                {lastSafetyDecision.actionSummary}
              </div>
            )}

            {lastSafetyDecision && !lastSafetyDecision.updateJacobian && (
              <div className="btn-row">
                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={handleApplySafeRecovery}
                >
                  Apply Safe Recovery (H:{lastSafetyDecision.nextShot.horiz} Spd:
                  {lastSafetyDecision.nextShot.speed} Ht:
                  {lastSafetyDecision.nextShot.height})
                </button>
              </div>
            )}

            {showSafetyConfig && (
              <div className="hsv-panel">
                <div className="slider-grid">
                  <div className="field">
                    <label>
                      Horiz Bounds{' '}
                      <strong>
                        {safetyConfig.bounds.horiz.min}–{safetyConfig.bounds.horiz.max} (Δ±{safetyConfig.maxStep.horiz})
                      </strong>
                    </label>
                    <input
                      type="range"
                      min={1}
                      max={6}
                      value={safetyConfig.maxStep.horiz}
                      onChange={(e) =>
                        setSafetyConfig((c) => ({
                          ...c,
                          maxStep: { ...c.maxStep, horiz: Number(e.target.value) },
                        }))
                      }
                    />
                  </div>
                  <div className="field">
                    <label>
                      Speed Max / Step{' '}
                      <strong>
                        ≤{safetyConfig.bounds.speed.max} (Δ±{safetyConfig.maxStep.speed})
                      </strong>
                    </label>
                    <input
                      type="range"
                      min={10}
                      max={20}
                      value={safetyConfig.bounds.speed.max}
                      onChange={(e) =>
                        setSafetyConfig((c) => ({
                          ...c,
                          bounds: {
                            ...c.bounds,
                            speed: { ...c.bounds.speed, max: Number(e.target.value) },
                          },
                        }))
                      }
                    />
                  </div>
                  <div className="field">
                    <label>
                      Height Bounds{' '}
                      <strong>
                        {safetyConfig.bounds.height.min}–{safetyConfig.bounds.height.max} (Δ±{safetyConfig.maxStep.height})
                      </strong>
                    </label>
                    <input
                      type="range"
                      min={2}
                      max={10}
                      value={safetyConfig.maxStep.height}
                      onChange={(e) =>
                        setSafetyConfig((c) => ({
                          ...c,
                          maxStep: { ...c.maxStep, height: Number(e.target.value) },
                        }))
                      }
                    />
                  </div>
                  <div className="field">
                    <label>
                      NET_HIT Height Bump{' '}
                      <strong>+{safetyConfig.netHitHeightBump}</strong>
                    </label>
                    <input
                      type="range"
                      min={1}
                      max={8}
                      value={safetyConfig.netHitHeightBump}
                      onChange={(e) =>
                        setSafetyConfig((c) => ({
                          ...c,
                          netHitHeightBump: Number(e.target.value),
                        }))
                      }
                    />
                  </div>
                </div>
              </div>
            )}
          </section>

          <section className="card">
            <div className="card-header">
              <div>
                <span className="card-kicker">Transport Log</span>
                <h2>Command &amp; Notify Stream</h2>
              </div>
            </div>
            <ul className="log-list">
              {logs.length === 0 ? (
                <li>No BLE or simulator events yet.</li>
              ) : (
                logs.map((line, i) => <li key={`${line}-${i}`}>{line}</li>)
              )}
            </ul>
          </section>
        </div>

        <section className="card">
          <div className="card-header">
            <div>
              <span className="card-kicker">
                {COURT_WIDTH_FT}×{COURT_LENGTH_FT} ft Court · Net Y={NET_Y_FT} ft ({Math.round(NET_CENTER_HEIGHT_FT * 12)}"–{Math.round(NET_POST_HEIGHT_FT * 12)}")
              </span>
              <h2>Trajectory &amp; Shot Telemetry</h2>
            </div>
            <span className="pill">
              σ = {simNoiseSigma.toFixed(2)} ft · {shots.length} shots
            </span>
          </div>

          <div className="court-wrap">
            <svg
              className="court-svg"
              viewBox="0 0 240 492"
              role="img"
              aria-label="20 by 44 foot pickleball court with Spinshot machine at baseline and simulated landing points"
            >
              {/* Outer apron */}
              <rect x="0" y="0" width="240" height="492" fill="#0d1b2e" />

              {/* Playing court: 20ft x 44ft */}
              <rect
                x="20"
                y="20"
                width="200"
                height="440"
                fill="#183861"
                stroke="#eef4ff"
                strokeWidth="2"
              />

              {/* Non-Volley Zones (Kitchen): 7 ft each side of Y=22 */}
              <rect
                x="20"
                y={toSvgY(NET_Y_FT + NVZ_DEPTH_FT)}
                width="200"
                height={NVZ_DEPTH_FT * 20}
                fill="rgba(56, 189, 248, 0.16)"
                stroke="#93c5fd"
                strokeWidth="1.2"
              />

              {/* Center service lines */}
              <line
                x1={toSvgX(0)}
                y1={toSvgY(COURT_LENGTH_FT)}
                x2={toSvgX(0)}
                y2={toSvgY(NET_Y_FT + NVZ_DEPTH_FT)}
                stroke="#eef4ff"
                strokeWidth="1.2"
                strokeOpacity="0.6"
              />
              <line
                x1={toSvgX(0)}
                y1={toSvgY(NET_Y_FT - NVZ_DEPTH_FT)}
                x2={toSvgX(0)}
                y2={toSvgY(0)}
                stroke="#eef4ff"
                strokeWidth="1.2"
                strokeOpacity="0.6"
              />

              {/* Net at Y = 22 ft */}
              <line
                x1="14"
                y1={toSvgY(NET_Y_FT)}
                x2="226"
                y2={toSvgY(NET_Y_FT)}
                stroke="#d9f94b"
                strokeWidth="2.5"
                strokeDasharray="5 3"
              />

              {/* Spinshot machine top view: 12" wide x 18" deep, front edge on baseline (Y=0),
                  ball center (8" from -X edge, 4" from +X edge) aligned to court midline (X=0) */}
              <g aria-label="Spinshot ball machine positioned on baseline">
                <rect
                  x={toSvgX(-MACHINE_BALL_LEFT_OFFSET_FT)}
                  y={toSvgY(0)}
                  width={MACHINE_WIDTH_FT * 10}
                  height={MACHINE_DEPTH_FT * 10}
                  rx="1.5"
                  fill="#1e293b"
                  stroke="#94a3b8"
                  strokeWidth="1.2"
                />
                {/* Front edge highlight flush with baseline Y = 0 */}
                <line
                  x1={toSvgX(-MACHINE_BALL_LEFT_OFFSET_FT)}
                  y1={toSvgY(0)}
                  x2={toSvgX(-MACHINE_BALL_LEFT_OFFSET_FT + MACHINE_WIDTH_FT)}
                  y2={toSvgY(0)}
                  stroke="#d9f94b"
                  strokeWidth="1.6"
                />
                {/* Court midline alignment tick through machine */}
                <line
                  x1={toSvgX(LAUNCH_X_FT)}
                  y1={toSvgY(0)}
                  x2={toSvgX(LAUNCH_X_FT)}
                  y2={toSvgY(-MACHINE_DEPTH_FT)}
                  stroke="#38bdf8"
                  strokeOpacity="0.45"
                  strokeWidth="0.9"
                  strokeDasharray="2 1.5"
                />
                {/* Internal ball release point: X = 0 (midline), Y = -5" back from front edge */}
                <circle
                  cx={toSvgX(LAUNCH_X_FT)}
                  cy={toSvgY(LAUNCH_Y_FT)}
                  r="2.8"
                  fill="#d9f94b"
                  stroke="#0b1320"
                  strokeWidth="0.9"
                />
              </g>

              {/* Live deterministic preview ground path & target crosshair */}
              {previewShot.trajectory.length > 1 && (
                <>
                  <polyline
                    fill="none"
                    stroke="#38bdf8"
                    strokeOpacity="0.6"
                    strokeWidth="1.5"
                    strokeDasharray="4 3"
                    points={previewShot.trajectory
                      .map(
                        (pt) =>
                          `${toSvgX(pt.x).toFixed(1)},${toSvgY(pt.y).toFixed(1)}`,
                      )
                      .join(' ')}
                  />
                  <circle
                    cx={toSvgX(previewShot.nominalLanding.x)}
                    cy={toSvgY(previewShot.nominalLanding.y)}
                    r="5.5"
                    fill="none"
                    stroke="#38bdf8"
                    strokeWidth="1.5"
                    strokeDasharray="2 2"
                  />
                </>
              )}

              {/* Latest trajectory ground projection */}
              {latestShot && latestShot.trajectory.length > 1 && (
                <polyline
                  fill="none"
                  stroke="#d9f94b"
                  strokeOpacity="0.55"
                  strokeWidth="1.8"
                  points={latestShot.trajectory
                    .map(
                      (pt) =>
                        `${toSvgX(pt.x).toFixed(1)},${toSvgY(pt.y).toFixed(1)}`,
                    )
                    .join(' ')}
                />
              )}

              {/* Stage 0 Safety Margin Box & Uniform 3x3 Grid Target Markers */}
              {feasibleCorridor && (
                <g aria-label="Stage 0 safety margin and uniform 3 by 3 court grid">
                  <rect
                    x={toSvgX(-(COURT_HALF_WIDTH_FT - feasibleCorridor.marginFt))}
                    y={toSvgY(COURT_LENGTH_FT - feasibleCorridor.marginFt)}
                    width={(COURT_WIDTH_FT - 2 * feasibleCorridor.marginFt) * 10}
                    height={
                      (COURT_LENGTH_FT -
                        NET_Y_FT -
                        2 * feasibleCorridor.marginFt) *
                      10
                    }
                    fill="none"
                    stroke="#34d399"
                    strokeOpacity="0.7"
                    strokeWidth="1.4"
                    strokeDasharray="4 3"
                  />
                  {feasibleCorridor.gridNodes.map((node) => {
                    const cx = toSvgX(node.targetX);
                    const cy = toSvgY(node.targetY);
                    return (
                      <g key={node.id}>
                        <circle
                          cx={cx}
                          cy={cy}
                          r="5"
                          fill="rgba(52, 211, 153, 0.1)"
                          stroke="#34d399"
                          strokeOpacity="0.65"
                          strokeWidth="1"
                          strokeDasharray="2 1.5"
                        />
                        <line
                          x1={cx - 3.5}
                          y1={cy}
                          x2={cx + 3.5}
                          y2={cy}
                          stroke="#34d399"
                          strokeOpacity="0.55"
                          strokeWidth="0.9"
                        />
                        <line
                          x1={cx}
                          y1={cy - 3.5}
                          x2={cx}
                          y2={cy + 3.5}
                          stroke="#34d399"
                          strokeOpacity="0.55"
                          strokeWidth="0.9"
                        />
                      </g>
                    );
                  })}
                </g>
              )}

              {/* Target reticle (Xt, Yt) synced from Vision Target Mode */}
              {targetPoint && (
                <g aria-label="Target landing point">
                  <circle
                    cx={toSvgX(targetPoint.x)}
                    cy={toSvgY(targetPoint.y)}
                    r="7"
                    fill="none"
                    stroke="#38bdf8"
                    strokeWidth="1.6"
                  />
                  <line
                    x1={toSvgX(targetPoint.x) - 9}
                    y1={toSvgY(targetPoint.y)}
                    x2={toSvgX(targetPoint.x) + 9}
                    y2={toSvgY(targetPoint.y)}
                    stroke="#38bdf8"
                    strokeWidth="1.2"
                  />
                  <line
                    x1={toSvgX(targetPoint.x)}
                    y1={toSvgY(targetPoint.y) - 9}
                    x2={toSvgX(targetPoint.x)}
                    y2={toSvgY(targetPoint.y) + 9}
                    stroke="#38bdf8"
                    strokeWidth="1.2"
                  />
                </g>
              )}

              {/* CV / Manual detected bounce marker */}
              {lastBounce && (
                <circle
                  cx={toSvgX(lastBounce.actualX)}
                  cy={toSvgY(lastBounce.actualY)}
                  r="6.5"
                  fill="none"
                  stroke={lastBounce.source === 'manual' ? '#c084fc' : '#34d399'}
                  strokeWidth="2"
                />
              )}

              {/* Recent landing scatter */}
              {shots
                .slice()
                .reverse()
                .map((s, idx, arr) => {
                  const isLatest = idx === arr.length - 1;
                  const fill =
                    s.outcome === 'in'
                      ? '#34d399'
                      : s.outcome === 'net'
                        ? '#f87171'
                        : '#fbbf24';
                  return (
                    <circle
                      key={s.shotNumber}
                      cx={toSvgX(s.landing.x)}
                      cy={toSvgY(s.landing.y)}
                      r={isLatest ? 5 : 3.2}
                      fill={fill}
                      fillOpacity={isLatest ? 1 : 0.65}
                      stroke={isLatest ? '#ffffff' : 'none'}
                      strokeWidth={isLatest ? 1.5 : 0}
                    />
                  );
                })}
            </svg>

            <div className="stack">
              <div className="metrics-grid">
                <div className="metric">
                  <div className="metric-label">Outcome</div>
                  <div
                    className={`metric-val ${latestShot ? outcomeBadgeClass(latestShot.outcome) : ''}`}
                  >
                    {latestShot ? latestShot.outcome.toUpperCase() : '—'}
                  </div>
                </div>
                <div className="metric">
                  <div className="metric-label">Landing (X, Y)</div>
                  <div className="metric-val">
                    {latestShot
                      ? `${latestShot.landing.x.toFixed(1)}, ${latestShot.landing.y.toFixed(1)} ft`
                      : '—'}
                  </div>
                </div>
                <div className="metric">
                  <div className="metric-label">Net Clearance</div>
                  <div className="metric-val">
                    {latestShot && latestShot.netHeightFt !== null
                      ? `${latestShot.netHeightFt - latestShot.netTapeHeightFt >= 0 ? '+' : ''}${(latestShot.netHeightFt - latestShot.netTapeHeightFt).toFixed(2)} ft`
                      : '—'}
                  </div>
                </div>
                <div className="metric">
                  <div className="metric-label">Exit Speed / Spin</div>
                  <div className="metric-val">
                    {latestShot
                      ? `${(latestShot.launchSpeedFtPerSec * 0.6818).toFixed(1)} mph / ${Math.round(latestShot.spinRpm)} rpm`
                      : '—'}
                  </div>
                </div>
                <div className="metric">
                  <div className="metric-label">Wind (X, Y)</div>
                  <div className="metric-val">
                    {env.windXFtPerSec.toFixed(2)}, {env.windYFtPerSec.toFixed(2)} ft/s
                  </div>
                </div>
                <div className="metric">
                  <div className="metric-label">Battery Drift</div>
                  <div className="metric-val">
                    {env.batteryPct.toFixed(1)}% ({env.shotsFired} balls)
                  </div>
                </div>
              </div>

              <BallSpinDisplay previewShot={previewShot} />
            </div>
          </div>
          <TrajectoryCurveDisplay
            previewShot={previewShot}
            latestShot={latestShot}
          />
        </section>
      </main>

      <StudyWorkflowPanel
        transportMode={mode}
        transport={transport}
        slot={slot}
        currentShot={shot}
        onApplyShot={(next) => {
          setShot(next);
          setLastCommittedShot(next);
        }}
        targetPoint={targetPoint}
        safetyConfig={safetyConfig}
        latestFusedReading={lastFusedReading}
        feasibleCorridor={feasibleCorridor}
        onCorridorChange={setFeasibleCorridor}
        onStage0ProbesChange={setStage0Probes}
        onLog={appendLog}
      />

      <AdaptiveLabPanel
        transportMode={mode}
        transport={transport}
        slot={slot}
        currentShot={shot}
        onApplyShot={(next) => {
          setShot(next);
          setLastCommittedShot(next);
        }}
        targetPoint={targetPoint}
        safetyConfig={safetyConfig}
        latestFusedReading={lastFusedReading}
        feasibleCorridor={feasibleCorridor}
        stage0Probes={stage0Probes}
        onLog={appendLog}
      />

      <DualCameraPanel
        enabled={dualCamEnabled}
        onToggleEnabled={setDualCamEnabled}
        role={cameraRole}
        onRoleChange={setCameraRole}
        transportMode={mode}
        lastSideEvent={lastSideEvent}
        lastFusedReading={lastFusedReading}
        onLog={appendLog}
      />

      {!dualCamEnabled || cameraRole === 'primary' ? (
        <CourtCameraView
          transportMode={mode}
          latestShot={latestShot}
          targetPoint={targetPoint}
          onTargetChange={handleTargetChange}
          lastBounce={lastBounce}
          onBounceDetected={handleBounceDetected}
          onFireSimShot={handleFireSimShot}
        />
      ) : (
        <SideCameraView transportMode={mode} onLog={appendLog} />
      )}
    </div>
  );
}

export default App;
