import { useEffect, useMemo, useRef, useState } from 'react';
import type { SpinshotBleTransport, SpinshotShot } from '../ble/spinshotBle';
import { mockSpinshot, type SimulatedShotResult } from '../sim/mockSpinshot';
import type { FusedBounceReading } from '../vision/cameraSync';
import type { Point2D } from '../vision/homography';
import {
  AdaptiveTargetController,
  type AdaptiveSolverStatus,
  type AdaptiveStepResult,
  type AdaptiveTrialLog,
  type Jacobian2x2,
} from './adaptiveController';
import {
  exportTrialsToCsv,
  fitResponseSurface,
  generateDoeQueue,
  importTrialsFromCsv,
  loadTrialsFromStorage,
  recommendFirstShot,
  saveTrialsToStorage,
  type DoeDesignType,
  type DoeQueuedTrial,
  type DoeTrialRecord,
} from './doeModel';
import {
  generateConstrainedDoeQueue,
  type FeasibilityProbeRecord,
  type FeasibleCorridor,
} from './feasibilityExplorer';
import {
  classifyShot,
  type SafetyEnvelopeConfig,
} from './safetyEnvelope';

export interface AdaptiveLabPanelProps {
  transportMode: 'simulator' | 'ble';
  transport: SpinshotBleTransport;
  slot: number;
  currentShot: SpinshotShot;
  onApplyShot: (next: SpinshotShot) => void;
  targetPoint: Point2D | null;
  safetyConfig: SafetyEnvelopeConfig;
  latestFusedReading: FusedBounceReading | null;
  feasibleCorridor: FeasibleCorridor | null;
  stage0Probes?: FeasibilityProbeRecord[];
  onLog: (msg: string) => void;
}

type LabTab = 'adaptive' | 'doe';

function makeTrialId(): string {
  return `tr-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
}

export function AdaptiveLabPanel({
  transportMode,
  transport,
  slot,
  currentShot,
  onApplyShot,
  targetPoint,
  safetyConfig,
  latestFusedReading,
  feasibleCorridor,
  stage0Probes = [],
  onLog,
}: AdaptiveLabPanelProps) {
  const [activeTab, setActiveTab] = useState<LabTab>('adaptive');
  const [machinePositionLabel, setMachinePositionLabel] =
    useState('Baseline Center');

  // Persisted DoE & Adaptive trial history
  const [trials, setTrials] = useState<DoeTrialRecord[]>(() =>
    loadTrialsFromStorage(),
  );
  const [designType, setDesignType] = useState<DoeDesignType | 'feasible'>(
    'ccd_lite',
  );
  const [queue, setQueue] = useState<DoeQueuedTrial[]>([]);
  const [queueCursor, setQueueCursor] = useState(0);

  // Adaptive Controller state
  const [toleranceFt, setToleranceFt] = useState(1.0);
  const [maxTrials, setMaxTrials] = useState(12);
  const controllerRef = useRef<AdaptiveTargetController | null>(null);
  const [solverStatus, setSolverStatus] = useState<
    'idle' | AdaptiveSolverStatus
  >('idle');
  const [solverProposal, setSolverProposal] = useState<SpinshotShot | null>(
    null,
  );
  const [solverJacobian, setSolverJacobian] = useState<Jacobian2x2 | null>(
    null,
  );
  const [solverHistory, setSolverHistory] = useState<AdaptiveTrialLog[]>([]);
  const [bestErrorFt, setBestErrorFt] = useState<number>(Infinity);
  const [awaitingLiveBounce, setAwaitingLiveBounce] = useState(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const lastConsumedReadingTsRef = useRef<number>(-1);

  useEffect(() => {
    saveTrialsToStorage(trials);
  }, [trials]);

  // Automatically convert Stage 0 pre-run probes into DoeTrialRecords so they feed the Response Surface immediately
  const stage0TrialRecords = useMemo<DoeTrialRecord[]>(() => {
    const pos = machinePositionLabel.trim() || 'Baseline Center';
    return stage0Probes
      .slice()
      .reverse()
      .map((pr) => ({
        id: `stage0-${pr.index}`,
        timestamp: new Date().toISOString(),
        machinePositionLabel: `${pos} (Stage 0)`,
        horiz: pr.shot.horiz,
        speed: pr.shot.speed,
        spin: pr.shot.spin,
        height: pr.shot.height,
        feed: pr.shot.feed,
        targetX: null,
        targetY: null,
        actualX: pr.actualX,
        actualY: pr.actualY,
        netClearanceFt: pr.netClearanceFt,
        errorFt: null,
        outcome: pr.classification,
        source: transportMode === 'simulator' ? 'sim' : 'fused',
      }));
  }, [stage0Probes, machinePositionLabel, transportMode]);

  const combinedTrials = useMemo(
    () => [...trials, ...stage0TrialRecords],
    [trials, stage0TrialRecords],
  );

  // Fit 2nd-order Polynomial Ridge Response Surface automatically from ALL IN_BOUNDS trials (DoE + Stage 0)
  const responseSurface = useMemo(
    () => fitResponseSurface(combinedTrials, safetyConfig.bounds, 0.04),
    [combinedTrials, safetyConfig.bounds],
  );

  const activeTarget = targetPoint ?? { x: 0, y: 34 };

  const firstShotRec = useMemo(() => {
    if (!responseSurface) return null;
    return recommendFirstShot(
      responseSurface,
      activeTarget,
      currentShot.speed,
      currentShot.spin,
      safetyConfig.bounds,
      currentShot.feed,
    );
  }, [
    responseSurface,
    activeTarget,
    currentShot.speed,
    currentShot.spin,
    currentShot.feed,
    safetyConfig.bounds,
  ]);

  const appendTrialRecord = (record: DoeTrialRecord) => {
    setTrials((prev) => [record, ...prev].slice(0, 500));
  };

  const simToTrialRecord = (
    shot: SpinshotShot,
    sim: SimulatedShotResult,
    target: Point2D | null,
  ): DoeTrialRecord => {
    const outcome = classifyShot({
      actualX: sim.landing.x,
      actualY: sim.landing.y,
      clearedNet: sim.clearedNet,
    });
    const errorFt = target
      ? Math.hypot(sim.landing.x - target.x, sim.landing.y - target.y)
      : null;

    return {
      id: makeTrialId(),
      timestamp: new Date().toISOString(),
      machinePositionLabel: machinePositionLabel.trim() || 'Baseline Center',
      horiz: shot.horiz,
      speed: shot.speed,
      spin: shot.spin,
      height: shot.height,
      feed: shot.feed,
      targetX: target ? target.x : null,
      targetY: target ? target.y : null,
      actualX: sim.landing.x,
      actualY: sim.landing.y,
      netClearanceFt:
        sim.netHeightFt !== null ? sim.netHeightFt - sim.netTapeHeightFt : null,
      errorFt,
      outcome,
      source: 'sim',
    };
  };

  // --- Adaptive Controller Actions ---

  const initSolver = (useDoeSeed = true) => {
    const rec = useDoeSeed ? firstShotRec : null;
    const ctrl = new AdaptiveTargetController({
      target: activeTarget,
      lockedSpeed: currentShot.speed,
      lockedSpin: currentShot.spin,
      feed: currentShot.feed,
      initialGuess: rec
        ? { horiz: rec.shot.horiz, height: rec.shot.height }
        : { horiz: currentShot.horiz, height: currentShot.height },
      initialJacobian: rec?.localJacobian,
      toleranceFt,
      maxTrials,
      safetyEnvelope: safetyConfig,
    });

    controllerRef.current = ctrl;
    const initial = ctrl.getCurrentProposal();
    setSolverStatus(ctrl.getStatus());
    setSolverProposal(initial);
    setSolverJacobian(ctrl.getJacobian());
    setSolverHistory([]);
    setBestErrorFt(Infinity);
    setAwaitingLiveBounce(false);

    if (initial) {
      onApplyShot(initial);
    }
    onLog(
      `Adaptive Solver initialized for (${activeTarget.x.toFixed(1)}, ${activeTarget.y.toFixed(1)}) ft${
        rec ? ' [warm-started from DoE]' : ''
      }`,
    );
  };

  const syncSolverState = (stepRes: AdaptiveStepResult, ctrl: AdaptiveTargetController) => {
    setSolverStatus(stepRes.status);
    setSolverProposal(stepRes.nextShot);
    setSolverJacobian(stepRes.jacobian);
    setSolverHistory([...ctrl.getHistory()]);
    setBestErrorFt(stepRes.bestErrorFt);
    if (stepRes.nextShot) {
      onApplyShot(stepRes.nextShot);
    }
  };

  const handleStepSolver = async () => {
    if (!controllerRef.current || solverStatus !== 'running') {
      initSolver(true);
      return;
    }

    const ctrl = controllerRef.current;
    const proposal = ctrl.getCurrentProposal();
    if (!proposal) return;

    if (transportMode === 'simulator') {
      const sim = mockSpinshot.fireShot(proposal);
      const stepRes = ctrl.recordObservation(
        {
          actualX: sim.landing.x,
          actualY: sim.landing.y,
          clearedNet: sim.clearedNet,
        },
        proposal,
      );
      syncSolverState(stepRes, ctrl);
      appendTrialRecord(simToTrialRecord(proposal, sim, activeTarget));
      onLog(`Solver #${stepRes.trial.trialIndex}: ${stepRes.trial.note}`);
      return;
    }

    // Live BLE mode: write the proposed shot to the machine and wait for next CV / Manual bounce
    if (!transport.isConnected) {
      onLog('Adaptive Solver: connect Spinshot BLE before sending step.');
      return;
    }
    await transport.writeSingleShotDrill(slot, proposal);
    setAwaitingLiveBounce(true);
    onLog(
      `Solver TX slot ${slot} (H:${proposal.horiz}, Ht:${proposal.height}) — waiting for bounce`,
    );
  };

  const handleAutoConvergeSim = () => {
    if (transportMode !== 'simulator') return;

    if (!controllerRef.current || solverStatus !== 'running') {
      initSolver(true);
    }
    const ctrl = controllerRef.current;
    if (!ctrl) return;

    const batchRecords: DoeTrialRecord[] = [];
    let lastRes: AdaptiveStepResult | null = null;

    while (ctrl.getStatus() === 'running') {
      const proposal = ctrl.getCurrentProposal();
      if (!proposal) break;
      const sim = mockSpinshot.fireShot(proposal);
      lastRes = ctrl.recordObservation(
        {
          actualX: sim.landing.x,
          actualY: sim.landing.y,
          clearedNet: sim.clearedNet,
        },
        proposal,
      );
      batchRecords.push(simToTrialRecord(proposal, sim, activeTarget));
    }

    if (lastRes) {
      syncSolverState(lastRes, ctrl);
      setTrials((prev) => [...batchRecords.reverse(), ...prev].slice(0, 500));
      onLog(
        `Adaptive Auto-Run finished: ${lastRes.status.toUpperCase()} in ${ctrl.getHistory().length} shots (best ${
          Number.isFinite(lastRes.bestErrorFt)
            ? `${lastRes.bestErrorFt.toFixed(2)} ft`
            : 'N/A'
        })`,
      );
    }
  };

  // In Live BLE mode, feed incoming CV/Manual/Fused bounces into the running Adaptive Solver
  useEffect(() => {
    if (
      !awaitingLiveBounce ||
      !latestFusedReading ||
      latestFusedReading.timestampMs === lastConsumedReadingTsRef.current ||
      !controllerRef.current ||
      controllerRef.current.getStatus() !== 'running'
    ) {
      return;
    }
    lastConsumedReadingTsRef.current = latestFusedReading.timestampMs;
    setAwaitingLiveBounce(false);

    const ctrl = controllerRef.current;
    const fired = ctrl.getCurrentProposal();
    if (!fired) return;

    const stepRes = ctrl.recordObservation(
      {
        actualX: latestFusedReading.actualX,
        actualY: latestFusedReading.actualY,
        clearedNet: latestFusedReading.type !== 'NET_HIT',
        explicitClass: latestFusedReading.type,
      },
      fired,
    );
    syncSolverState(stepRes, ctrl);

    appendTrialRecord({
      id: makeTrialId(),
      timestamp: new Date().toISOString(),
      machinePositionLabel: machinePositionLabel.trim() || 'Baseline Center',
      ...fired,
      targetX: activeTarget.x,
      targetY: activeTarget.y,
      actualX: latestFusedReading.actualX,
      actualY: latestFusedReading.actualY,
      netClearanceFt: latestFusedReading.netClearance_ft ?? null,
      errorFt: stepRes.trial.errorFt,
      outcome: stepRes.trial.classification,
      source: latestFusedReading.fused ? 'fused' : 'cv_auto',
    });

    onLog(`Live Solver #${stepRes.trial.trialIndex}: ${stepRes.trial.note}`);
  }, [
    awaitingLiveBounce,
    latestFusedReading,
    activeTarget,
    machinePositionLabel,
    onLog,
  ]);

  // Automatically prefer the Goldfish-Safe Feasible DoE once Stage 0 maps the corridor
  useEffect(() => {
    if (feasibleCorridor) {
      setDesignType('feasible');
    }
  }, [feasibleCorridor]);

  // --- DoE Queue & CSV Actions ---

  const handleGenerateQueue = () => {
    if (feasibleCorridor) {
      const nextQueue = generateConstrainedDoeQueue(
        designType,
        feasibleCorridor,
        {
          feasibleTrials: 22,
          lhsSamples: 20,
          feed: currentShot.feed,
        },
      );
      setQueue(nextQueue);
      setQueueCursor(0);
      const label =
        designType === 'feasible'
          ? 'Feasible Safe'
          : designType.toUpperCase();
      onLog(
        `Generated ${label} queue constrained to Stage 0 corridor (${nextQueue.length} safe trials)`,
      );
      return;
    }

    const resolved: DoeDesignType =
      designType === 'feasible' ? 'ccd_lite' : designType;
    const nextQueue = generateDoeQueue(resolved, safetyConfig.bounds, {
      lhsSamples: 20,
      feed: currentShot.feed,
    });
    setQueue(nextQueue);
    setQueueCursor(0);
    onLog(
      `Generated unconstrained ${resolved.toUpperCase()} queue (${nextQueue.length} trials — run Stage 0 first to constrain inside court corridor)`,
    );
  };

  const handleRunNextQueued = async () => {
    if (queueCursor >= queue.length) return;
    const item = queue[queueCursor];
    onApplyShot(item.shot);

    if (transportMode === 'simulator') {
      const sim = mockSpinshot.fireShot(item.shot);
      const rec = simToTrialRecord(item.shot, sim, null);
      appendTrialRecord(rec);
      setQueueCursor((c) => c + 1);
      onLog(
        `DoE ${item.index}/${queue.length} (${item.designTag}): (${rec.actualX.toFixed(1)}, ${rec.actualY.toFixed(1)}) ft · ${rec.outcome}`,
      );
      return;
    }

    if (!transport.isConnected) {
      onLog('DoE: connect Spinshot BLE to send queued trial.');
      return;
    }
    await transport.writeSingleShotDrill(slot, item.shot);
    setQueueCursor((c) => c + 1);
    onLog(`DoE TX ${item.index}/${queue.length} (${item.designTag})`);
  };

  const handleRunFullQueueSim = () => {
    if (transportMode !== 'simulator' || queue.length === 0) return;
    const remaining = queue.slice(queueCursor);
    const created: DoeTrialRecord[] = [];
    for (const item of remaining) {
      const sim = mockSpinshot.fireShot(item.shot);
      created.push(simToTrialRecord(item.shot, sim, null));
    }
    setTrials((prev) => [...created.reverse(), ...prev].slice(0, 500));
    setQueueCursor(queue.length);
    const inBoundsCount = created.filter((r) => r.outcome === 'IN_BOUNDS').length;
    onLog(
      `DoE batch complete: ${created.length} shots (${inBoundsCount} IN_BOUNDS) — Response Surface updated`,
    );
  };

  const handleExportCsv = () => {
    const csv = exportTrialsToCsv(combinedTrials);
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `spinshot-doe-trials-${new Date().toISOString().slice(0, 10)}.csv`;
    a.click();
    URL.revokeObjectURL(url);
    onLog(`Exported ${combinedTrials.length} trials to CSV`);
  };

  const handleImportCsv = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      const imported = importTrialsFromCsv(text);
      if (imported.length === 0) {
        onLog('CSV Import: no valid trial rows found.');
      } else {
        setTrials((prev) => [...imported, ...prev].slice(0, 500));
        onLog(`Imported ${imported.length} trials from ${file.name}`);
      }
    } finally {
      e.target.value = '';
    }
  };

  return (
    <section className="card lab-card">
      <div className="card-header">
        <div>
          <span className="card-kicker">
            Adaptive Control &amp; Experimental Design
          </span>
          <h2>Jacobian Target Solver &amp; Multi-Factor DoE</h2>
        </div>

        <div className="mode-toggle" role="group" aria-label="Learning tab">
          <button
            type="button"
            className={`mode-btn ${activeTab === 'adaptive' ? 'active' : ''}`}
            onClick={() => setActiveTab('adaptive')}
          >
            Closed-Loop Solver
          </button>
          <button
            type="button"
            className={`mode-btn ${activeTab === 'doe' ? 'active live' : ''}`}
            onClick={() => setActiveTab('doe')}
          >
            DoE &amp; Response Surface ({combinedTrials.length})
          </button>
        </div>
      </div>

      {activeTab === 'adaptive' ? (
        <div className="stack">
          <div className="vision-toolbar">
            <div className="btn-row">
              <button
                type="button"
                className="btn"
                onClick={() => initSolver(true)}
              >
                {solverStatus === 'idle'
                  ? 'Initialize Solver'
                  : 'Reset Solver'}
              </button>
              <button
                type="button"
                className="btn btn-primary"
                disabled={
                  solverStatus === 'converged' || solverStatus === 'max_trials'
                }
                onClick={() => void handleStepSolver()}
              >
                {awaitingLiveBounce
                  ? 'Waiting for Bounce...'
                  : solverStatus === 'idle'
                    ? 'Start & Step'
                    : 'Fire Next Step'}
              </button>
              {transportMode === 'simulator' && (
                <button
                  type="button"
                  className="btn"
                  onClick={handleAutoConvergeSim}
                >
                  Auto-Converge (Sim)
                </button>
              )}
            </div>

            <div className="vision-badges">
              <span className="pill">
                <span
                  className={`pill-dot ${
                    solverStatus === 'converged'
                      ? 'ok'
                      : solverStatus === 'max_trials'
                        ? 'err'
                        : ''
                  }`}
                />
                Status: {solverStatus.toUpperCase()}
              </span>
              <span className="pill">
                Locked: Spd {currentShot.speed} · Spn{' '}
                {currentShot.spin > 0
                  ? `+${currentShot.spin}`
                  : currentShot.spin}
              </span>
            </div>
          </div>

          <div className="slider-grid">
            <div className="field">
              <label htmlFor="tol-range">
                Stop Tolerance <strong>{toleranceFt.toFixed(1)} ft</strong>
              </label>
              <input
                id="tol-range"
                type="range"
                min={0.4}
                max={2.5}
                step={0.1}
                value={toleranceFt}
                onChange={(e) => setToleranceFt(Number(e.target.value))}
              />
            </div>

            <div className="field">
              <label htmlFor="max-trials-range">
                Max Trials <strong>{maxTrials}</strong>
              </label>
              <input
                id="max-trials-range"
                type="range"
                min={4}
                max={25}
                value={maxTrials}
                onChange={(e) => setMaxTrials(Number(e.target.value))}
              />
            </div>
          </div>

          <div className="vision-metrics">
            <div className="metric">
              <div className="metric-label">Target (Xt, Yt)</div>
              <div className="metric-val">
                {activeTarget.x.toFixed(1)}, {activeTarget.y.toFixed(1)} ft
              </div>
            </div>
            <div className="metric">
              <div className="metric-label">Next Proposal</div>
              <div className="metric-val">
                {solverProposal
                  ? `H:${solverProposal.horiz} · Ht:${solverProposal.height}`
                  : solverStatus === 'converged'
                    ? 'Converged'
                    : '—'}
              </div>
            </div>
            <div className="metric">
              <div className="metric-label">Best Error</div>
              <div
                className={`metric-val ${
                  bestErrorFt < toleranceFt ? 'ok' : ''
                }`}
              >
                {Number.isFinite(bestErrorFt)
                  ? `${bestErrorFt.toFixed(2)} ft`
                  : '—'}
              </div>
            </div>
            <div className="metric">
              <div className="metric-label">2×2 Broyden Jacobian</div>
              <div className="metric-val" style={{ fontSize: '0.72rem' }}>
                {solverJacobian
                  ? `[${solverJacobian[0][0].toFixed(2)}, ${solverJacobian[0][1].toFixed(2)}] / [${solverJacobian[1][0].toFixed(2)}, ${solverJacobian[1][1].toFixed(2)}]`
                  : 'Not initialized'}
              </div>
            </div>
          </div>

          {solverHistory.length > 0 && (
            <div className="table-wrap">
              <table className="trial-table">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Horiz / Ht</th>
                    <th>Landing (X, Y)</th>
                    <th>Error</th>
                    <th>Class</th>
                    <th>Broyden J</th>
                    <th>Note</th>
                  </tr>
                </thead>
                <tbody>
                  {solverHistory
                    .slice()
                    .reverse()
                    .map((row) => (
                      <tr key={row.trialIndex}>
                        <td>{row.trialIndex}</td>
                        <td>
                          {row.shot.horiz} / {row.shot.height}
                        </td>
                        <td>
                          {row.actualX.toFixed(1)}, {row.actualY.toFixed(1)} ft
                        </td>
                        <td>{row.errorFt.toFixed(2)} ft</td>
                        <td>{row.classification}</td>
                        <td>{row.jacobianUpdated ? 'Updated' : 'Held'}</td>
                        <td>{row.note}</td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      ) : (
        <div className="stack">
          <div className="doe-toolbar">
            <div className="field" style={{ minWidth: '180px' }}>
              <label htmlFor="pos-label">Machine Position Label</label>
              <input
                id="pos-label"
                type="text"
                className="text-input"
                value={machinePositionLabel}
                onChange={(e) => setMachinePositionLabel(e.target.value)}
                placeholder="Baseline Center"
              />
            </div>

            <div className="field">
              <label>Experimental Design</label>
              <div className="mode-toggle" role="group">
                <button
                  type="button"
                  className={`mode-btn ${designType === 'feasible' ? 'active' : ''}`}
                  disabled={!feasibleCorridor}
                  title={
                    feasibleCorridor
                      ? 'Constrained space-filling DoE inside Stage 0 feasible corridor'
                      : 'Run Stage 0 Feasibility Pre-Run first to unlock'
                  }
                  onClick={() => setDesignType('feasible')}
                >
                  Feasible Safe (22)
                </button>
                <button
                  type="button"
                  className={`mode-btn ${designType === 'ccd_lite' ? 'active' : ''}`}
                  onClick={() => setDesignType('ccd_lite')}
                >
                  CCD Lite (19)
                </button>
                <button
                  type="button"
                  className={`mode-btn ${designType === 'ccd_full' ? 'active' : ''}`}
                  onClick={() => setDesignType('ccd_full')}
                >
                  CCD Full (27)
                </button>
                <button
                  type="button"
                  className={`mode-btn ${designType === 'lhs' ? 'active' : ''}`}
                  onClick={() => setDesignType('lhs')}
                >
                  LHS (20)
                </button>
              </div>
            </div>
          </div>

          {feasibleCorridor ? (
            <div className="vision-hint">
              <strong>Stage 0 Corridor Active:</strong> All 4 designs (Feasible Safe, CCD Lite,
              CCD Full, LHS) are constrained inside your court corridor, and{' '}
              <strong>
                {stage0TrialRecords.filter((t) => t.outcome === 'IN_BOUNDS').length} Stage 0
                IN_BOUNDS shots
              </strong>{' '}
              are automatically feeding the Response Surface below.
            </div>
          ) : (
            <div className="vision-hint">
              Tip: Run <strong>Stage 0 Feasibility Pre-Run</strong> above first to constrain all
              DoE designs (Feasible Safe, CCD Lite, CCD Full, LHS) inside your court corridor and
              auto-feed the Response Surface.
            </div>
          )}

          <div className="btn-row">
            <button
              type="button"
              className="btn btn-primary"
              onClick={handleGenerateQueue}
            >
              Generate Queue
            </button>
            <button
              type="button"
              className="btn"
              disabled={queue.length === 0 || queueCursor >= queue.length}
              onClick={() => void handleRunNextQueued()}
            >
              Run Next ({queueCursor}/{queue.length})
            </button>
            {transportMode === 'simulator' && (
              <button
                type="button"
                className="btn"
                disabled={queue.length === 0 || queueCursor >= queue.length}
                onClick={handleRunFullQueueSim}
              >
                Run Full Queue (Sim)
              </button>
            )}
            <button
              type="button"
              className="btn"
              disabled={combinedTrials.length === 0}
              onClick={handleExportCsv}
            >
              Export CSV
            </button>
            <button
              type="button"
              className="btn"
              onClick={() => fileInputRef.current?.click()}
            >
              Import CSV
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept=".csv,text/csv"
              style={{ display: 'none' }}
              onChange={(e) => void handleImportCsv(e)}
            />
            <button
              type="button"
              className="btn btn-danger"
              disabled={trials.length === 0}
              onClick={() => {
                setTrials([]);
                onLog('Cleared stored DoE trials');
              }}
            >
              Clear Trials
            </button>
          </div>

          {/* 2nd-Order Polynomial Ridge Response Surface Summary */}
          <div className="vision-metrics">
            <div className="metric">
              <div className="metric-label">Response Surface (2nd-Order)</div>
              <div className={`metric-val ${responseSurface ? 'ok' : ''}`}>
                {responseSurface
                  ? `Fitted (${responseSurface.sampleCount} IN_BOUNDS)`
                  : `Need ≥5 IN_BOUNDS`}
              </div>
            </div>
            <div className="metric">
              <div className="metric-label">Fit RMSE (X / Y / Total)</div>
              <div className="metric-val">
                {responseSurface
                  ? `${responseSurface.rmseXFt.toFixed(2)} / ${responseSurface.rmseYFt.toFixed(2)} / ${responseSurface.rmseEuclideanFt.toFixed(2)} ft`
                  : '—'}
              </div>
            </div>
            <div className="metric">
              <div className="metric-label">R² (X / Y)</div>
              <div className="metric-val">
                {responseSurface
                  ? `${responseSurface.r2X.toFixed(3)} / ${responseSurface.r2Y.toFixed(3)}`
                  : '—'}
              </div>
            </div>
            <div className="metric">
              <div className="metric-label">First-Shot Prediction</div>
              <div className="metric-val" style={{ fontSize: '0.78rem' }}>
                {firstShotRec ? (
                  <>
                    H:{firstShotRec.shot.horiz} Ht:{firstShotRec.shot.height}{' '}
                    <button
                      type="button"
                      className="btn"
                      style={{
                        marginLeft: '0.35rem',
                        padding: '0.18rem 0.45rem',
                        fontSize: '0.7rem',
                      }}
                      onClick={() => {
                        onApplyShot(firstShotRec.shot);
                        onLog(
                          `Applied DoE first-shot guess: H:${firstShotRec.shot.horiz} Ht:${firstShotRec.shot.height} (pred ${firstShotRec.predictedX.toFixed(1)}, ${firstShotRec.predictedY.toFixed(1)} ft)`,
                        );
                      }}
                    >
                      Apply
                    </button>
                  </>
                ) : (
                  'Fit surface first'
                )}
              </div>
            </div>
          </div>

          {combinedTrials.length > 0 && (
            <div className="table-wrap">
              <table className="trial-table">
                <thead>
                  <tr>
                    <th>Pos</th>
                    <th>H / Spd / Spn / Ht</th>
                    <th>Actual (X, Y)</th>
                    <th>Net Clr</th>
                    <th>Error</th>
                    <th>Outcome</th>
                  </tr>
                </thead>
                <tbody>
                  {combinedTrials.slice(0, 25).map((t) => (
                    <tr key={t.id}>
                      <td>{t.machinePositionLabel}</td>
                      <td>
                        {t.horiz} / {t.speed} / {t.spin > 0 ? `+${t.spin}` : t.spin}{' '}
                        / {t.height}
                      </td>
                      <td>
                        {t.actualX.toFixed(1)}, {t.actualY.toFixed(1)} ft
                      </td>
                      <td>
                        {t.netClearanceFt !== null
                          ? `${t.netClearanceFt >= 0 ? '+' : ''}${t.netClearanceFt.toFixed(2)} ft`
                          : '—'}
                      </td>
                      <td>
                        {t.errorFt !== null ? `${t.errorFt.toFixed(2)} ft` : '—'}
                      </td>
                      <td>{t.outcome}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
