import { useEffect, useMemo, useRef, useState } from 'react';
import type { SpinshotBleTransport, SpinshotShot } from '../ble/spinshotBle';
import {
  mockSpinshot,
  type BallCondition,
  type HopperLevel,
  type RollerCondition,
  type SimulatedShotResult,
} from '../sim/mockSpinshot';
import type { FusedBounceReading } from '../vision/cameraSync';
import type { Point2D } from '../vision/homography';
import {
  analyzeStage1Capability,
  analyzeStage2RnR,
  computeLongitudinalTrend,
  evaluateConfirmationRun,
  fitRobustOperatingMap,
  generateStage2RrQueue,
  loadStudySessions,
  saveStudySessions,
  type SessionConditionMeta,
  type Stage2QueuedRun,
  type StudySessionSnapshot,
  type StudyShotSample,
  type StudyStageId,
  type StudyVerdict,
} from './capabilityStudy';
import {
  FeasibilityExplorer,
  type ExplorerPhase,
  type FeasibilityProbeRecord,
  type FeasibleCorridor,
} from './feasibilityExplorer';
import {
  classifyShot,
  type SafetyEnvelopeConfig,
} from './safetyEnvelope';

export type WorkflowStageId = 0 | StudyStageId;

export interface StudyWorkflowPanelProps {
  transportMode: 'simulator' | 'ble';
  transport: SpinshotBleTransport;
  slot: number;
  currentShot: SpinshotShot;
  onApplyShot: (next: SpinshotShot) => void;
  targetPoint: Point2D | null;
  safetyConfig: SafetyEnvelopeConfig;
  latestFusedReading: FusedBounceReading | null;
  feasibleCorridor: FeasibleCorridor | null;
  onCorridorChange: (corridor: FeasibleCorridor | null) => void;
  onStage0ProbesChange?: (probes: FeasibilityProbeRecord[]) => void;
  onLog: (msg: string) => void;
}

function makeId(prefix: string): string {
  return `${prefix}-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
}

function verdictLabel(verdict: StudyVerdict | null): string {
  if (verdict === 'encouraging') return 'Encouraging';
  if (verdict === 'caution') return 'Caution';
  if (verdict === 'discouraging') return 'Discouraging';
  return 'Not Run';
}

export function StudyWorkflowPanel({
  transportMode,
  transport,
  slot,
  currentShot,
  onApplyShot,
  targetPoint,
  safetyConfig,
  latestFusedReading,
  feasibleCorridor,
  onCorridorChange,
  onStage0ProbesChange,
  onLog,
}: StudyWorkflowPanelProps) {
  const [activeStage, setActiveStage] = useState<WorkflowStageId>(0);

  // Stage 0 ("Don't Kill the Goldfish" — 1 Hopper Load) Feasibility Explorer state
  const [marginFt, setMarginFt] = useState(2.0);
  const [hopperShotBudget, setHopperShotBudget] = useState(60);
  const explorerRef = useRef<FeasibilityExplorer | null>(null);
  const lastStage0HeightRef = useRef<number | null>(null);
  const [stage0Probes, setStage0Probes] = useState<FeasibilityProbeRecord[]>([]);
  const [stage0Phase, setStage0Phase] = useState<'idle' | ExplorerPhase>(
    'idle',
  );
  const [stage0RayLabel, setStage0RayLabel] = useState('Not started');
  const [stage0Proposal, setStage0Proposal] = useState<SpinshotShot | null>(
    null,
  );
  const [awaitingStage0Bounce, setAwaitingStage0Bounce] = useState(false);

  // Shared session condition metadata (synced to simulator physics in Simulator Mode)
  const [condition, setCondition] = useState<SessionConditionMeta>({
    sessionLabel: 'Fresh X-40s · Clean Rollers',
    ballCondition: 'fresh',
    rollerCondition: 'clean',
    hopperLevel: 'medium',
    approachDirection: 'up',
  });

  // All study shots for the active session across Stage 1, 2, 3
  const [samples, setSamples] = useState<StudyShotSample[]>([]);

  // Stage 1 controls
  const [warmupTarget, setWarmupTarget] = useState(5);
  const [baselineTarget, setBaselineTarget] = useState(12);
  const [baselineFeedSec, setBaselineFeedSec] = useState(5);

  // Stage 2 controls
  const [replicatesPerBlock, setReplicatesPerBlock] = useState(3);
  const [includeConditionStress, setIncludeConditionStress] = useState(true);
  const [stage2Queue, setStage2Queue] = useState<Stage2QueuedRun[]>([]);
  const [stage2Cursor, setStage2Cursor] = useState(0);

  // Stage 3 controls
  const [confirmTargetCount, setConfirmTargetCount] = useState(4);
  const [confirmToleranceFt, setConfirmToleranceFt] = useState(1.0);

  // Longitudinal session history (persisted in localStorage)
  const [sessions, setSessions] = useState<StudySessionSnapshot[]>(() =>
    loadStudySessions(),
  );

  // Live BLE awaiting state for recording incoming bounces into the active stage
  const [pendingLiveMeta, setPendingLiveMeta] = useState<{
    stage: StudyStageId;
    blockId: string;
    blockLabel: string;
    factorKey?: string;
    factorLevel?: string;
    isWarmup: boolean;
    shotIndexInBlock: number;
    shot: SpinshotShot;
    cond: SessionConditionMeta;
  } | null>(null);
  const lastConsumedTsRef = useRef<number>(-1);

  // Sync condition changes to mockSpinshot in Simulator Mode
  useEffect(() => {
    if (transportMode === 'simulator') {
      mockSpinshot.setMachineCondition({
        ballCondition: condition.ballCondition,
        rollerCondition: condition.rollerCondition,
        hopperLevel: condition.hopperLevel,
        approachDirection: condition.approachDirection,
      });
    }
  }, [transportMode, condition]);

  useEffect(() => {
    saveStudySessions(sessions);
  }, [sessions]);

  useEffect(() => {
    onStage0ProbesChange?.(stage0Probes);
  }, [stage0Probes, onStage0ProbesChange]);

  // Derived reports for all 3 stages
  const stage1Report = useMemo(
    () => analyzeStage1Capability(samples),
    [samples],
  );
  const stage2Report = useMemo(() => analyzeStage2RnR(samples), [samples]);
  const robustMap = useMemo(
    () => fitRobustOperatingMap(samples, safetyConfig.bounds, stage2Report),
    [samples, safetyConfig.bounds, stage2Report],
  );

  const activeTarget = targetPoint ?? { x: 0, y: 34 };
  const effectiveConfirmTol =
    stage1Report && confirmToleranceFt === 1.0
      ? stage1Report.recommendedToleranceFt
      : confirmToleranceFt;

  const confirmReport = useMemo(
    () =>
      evaluateConfirmationRun(
        samples,
        activeTarget,
        effectiveConfirmTol,
        stage1Report?.radialSigmaFt,
      ),
    [samples, activeTarget, effectiveConfirmTol, stage1Report?.radialSigmaFt],
  );

  const longitudinalTrend = useMemo(
    () => computeLongitudinalTrend(sessions),
    [sessions],
  );

  const stage1Samples = useMemo(
    () => samples.filter((s) => s.stage === 1),
    [samples],
  );
  const stage1WarmupDone = stage1Samples.filter((s) => s.isWarmup).length;
  const stage1BaselineDone = stage1Samples.filter((s) => !s.isWarmup).length;
  const stage3ConfirmDone = useMemo(
    () => samples.filter((s) => s.stage === 3 && !s.isWarmup).length,
    [samples],
  );

  const recordSimSample = (
    meta: {
      stage: StudyStageId;
      blockId: string;
      blockLabel: string;
      factorKey?: string;
      factorLevel?: string;
      isWarmup: boolean;
      shotIndexInBlock: number;
      shot: SpinshotShot;
      cond: SessionConditionMeta;
    },
    sim: SimulatedShotResult,
  ): StudyShotSample => ({
    id: makeId(`st${meta.stage}`),
    stage: meta.stage,
    blockId: meta.blockId,
    blockLabel: meta.blockLabel,
    factorKey: meta.factorKey,
    factorLevel: meta.factorLevel,
    isWarmup: meta.isWarmup,
    shotIndexInBlock: meta.shotIndexInBlock,
    shot: { ...meta.shot },
    condition: { ...meta.cond },
    actualX: sim.landing.x,
    actualY: sim.landing.y,
    netClearanceFt:
      sim.netHeightFt !== null ? sim.netHeightFt - sim.netTapeHeightFt : null,
    outcome: classifyShot({
      actualX: sim.landing.x,
      actualY: sim.landing.y,
      clearedNet: sim.clearedNet,
    }),
    timestamp: new Date().toISOString(),
  });

  // In Live BLE mode, capture incoming CV / Manual / Fused bounces into Stage 0 or Stage 1–3
  useEffect(() => {
    if (
      !latestFusedReading ||
      latestFusedReading.timestampMs === lastConsumedTsRef.current
    ) {
      return;
    }

    if (awaitingStage0Bounce && explorerRef.current) {
      lastConsumedTsRef.current = latestFusedReading.timestampMs;
      setAwaitingStage0Bounce(false);
      const exp = explorerRef.current;
      const fired = exp.getCurrentProposal();
      if (!fired) return;
      const res = exp.recordProbe(
        {
          actualX: latestFusedReading.actualX,
          actualY: latestFusedReading.actualY,
          clearedNet: latestFusedReading.type !== 'NET_HIT',
          explicitClass: latestFusedReading.type,
        },
        fired,
        latestFusedReading.netClearance_ft ?? null,
      );
      setStage0Probes([...exp.getProbes()]);
      setStage0Phase(exp.getPhase());
      setStage0RayLabel(exp.getCurrentRayLabel());
      setStage0Proposal(res.nextShot);
      if (res.corridor) onCorridorChange(res.corridor);
      if (res.nextShot) onApplyShot(res.nextShot);
      onLog(`Stage 0 Probe #${res.probe.index}: ${res.probe.note}`);
      return;
    }

    if (!pendingLiveMeta) {
      return;
    }
    lastConsumedTsRef.current = latestFusedReading.timestampMs;

    const sample: StudyShotSample = {
      id: makeId(`st${pendingLiveMeta.stage}`),
      stage: pendingLiveMeta.stage,
      blockId: pendingLiveMeta.blockId,
      blockLabel: pendingLiveMeta.blockLabel,
      factorKey: pendingLiveMeta.factorKey,
      factorLevel: pendingLiveMeta.factorLevel,
      isWarmup: pendingLiveMeta.isWarmup,
      shotIndexInBlock: pendingLiveMeta.shotIndexInBlock,
      shot: { ...pendingLiveMeta.shot },
      condition: { ...pendingLiveMeta.cond },
      actualX: latestFusedReading.actualX,
      actualY: latestFusedReading.actualY,
      netClearanceFt: latestFusedReading.netClearance_ft ?? null,
      outcome: latestFusedReading.type,
      timestamp: new Date().toISOString(),
    };

    setSamples((prev) => [...prev, sample]);
    onLog(
      `Stage ${sample.stage} recorded (${sample.isWarmup ? 'Warm-up' : sample.blockLabel}): (${sample.actualX.toFixed(1)}, ${sample.actualY.toFixed(1)}) ft · ${sample.outcome}`,
    );
    setPendingLiveMeta(null);
  }, [
    pendingLiveMeta,
    awaitingStage0Bounce,
    latestFusedReading,
    onCorridorChange,
    onApplyShot,
    onLog,
  ]);

  // --- Stage 0 ("Don't Kill the Goldfish" — 1 Hopper Pre-Run) Actions ---

  const initStage0Explorer = () => {
    const exp = new FeasibilityExplorer({
      safetyEnvelope: safetyConfig,
      marginFt,
      feed: baselineFeedSec,
      hopperShotBudget,
      includeReplicatePasses: true,
    });
    explorerRef.current = exp;
    lastStage0HeightRef.current = null;
    const first = exp.getCurrentProposal();
    setStage0Probes([]);
    setStage0Phase(exp.getPhase());
    setStage0RayLabel(exp.getCurrentRayLabel());
    setStage0Proposal(first);
    setAwaitingStage0Bounce(false);
    onCorridorChange(null);
    if (first) onApplyShot(first);
    onLog(
      `Stage 0 1-Hopper Pre-Run initialized (${hopperShotBudget} shots · margin ${marginFt.toFixed(1)} ft)`,
    );
    return exp;
  };

  const fireOneStage0Probe = async () => {
    const exp =
      explorerRef.current && stage0Phase !== 'complete' && stage0Phase !== 'idle'
        ? explorerRef.current
        : initStage0Explorer();
    const proposal = exp.getCurrentProposal();
    if (!proposal) return;

    if (transportMode === 'simulator') {
      const prevHt = lastStage0HeightRef.current;
      const approachDir =
        prevHt === null || proposal.height === prevHt
          ? 'neutral'
          : proposal.height > prevHt
            ? 'up'
            : 'down';
      lastStage0HeightRef.current = proposal.height;

      mockSpinshot.setMachineCondition({
        ballCondition: condition.ballCondition,
        rollerCondition: condition.rollerCondition,
        hopperLevel: condition.hopperLevel,
        approachDirection: approachDir,
        warmupShotsRemaining: 0,
      });
      const sim = mockSpinshot.fireShot(proposal);
      const res = exp.recordProbe(
        {
          actualX: sim.landing.x,
          actualY: sim.landing.y,
          clearedNet: sim.clearedNet,
        },
        proposal,
        sim.netHeightFt !== null ? sim.netHeightFt - sim.netTapeHeightFt : null,
      );
      setStage0Probes([...exp.getProbes()]);
      setStage0Phase(exp.getPhase());
      setStage0RayLabel(exp.getCurrentRayLabel());
      setStage0Proposal(res.nextShot);
      if (res.corridor) onCorridorChange(res.corridor);
      if (res.nextShot) onApplyShot(res.nextShot);
      onLog(`Stage 0 #${res.probe.index} (${res.probe.rayLabel}): ${res.probe.note}`);
      return;
    }

    if (!transport.isConnected) {
      onLog('Stage 0 Pre-Run: connect Spinshot BLE first.');
      return;
    }
    await transport.writeSingleShotDrill(slot, proposal);
    setAwaitingStage0Bounce(true);
    onLog(`Stage 0 TX (${exp.getCurrentRayLabel()}) — waiting for bounce`);
  };

  const runFullStage0Sim = () => {
    if (transportMode !== 'simulator') return;
    const exp = initStage0Explorer();

    let prevHt: number | null = null;
    while (exp.getPhase() !== 'complete') {
      const p = exp.getCurrentProposal();
      if (!p) break;
      const approachDir =
        prevHt === null || p.height === prevHt
          ? 'neutral'
          : p.height > prevHt
            ? 'up'
            : 'down';
      prevHt = p.height;

      mockSpinshot.setMachineCondition({
        ballCondition: condition.ballCondition,
        rollerCondition: condition.rollerCondition,
        hopperLevel: condition.hopperLevel,
        approachDirection: approachDir,
        warmupShotsRemaining: 0,
      });
      const sim = mockSpinshot.fireShot(p);
      exp.recordProbe(
        {
          actualX: sim.landing.x,
          actualY: sim.landing.y,
          clearedNet: sim.clearedNet,
        },
        p,
        sim.netHeightFt !== null ? sim.netHeightFt - sim.netTapeHeightFt : null,
      );
    }

    // Restore user's chosen condition
    mockSpinshot.setMachineCondition({
      ballCondition: condition.ballCondition,
      rollerCondition: condition.rollerCondition,
      hopperLevel: condition.hopperLevel,
      approachDirection: condition.approachDirection,
    });

    const finalCorridor = exp.getCorridor();
    setStage0Probes([...exp.getProbes()]);
    setStage0Phase(exp.getPhase());
    setStage0RayLabel(exp.getCurrentRayLabel());
    setStage0Proposal(null);
    onCorridorChange(finalCorridor);
    if (finalCorridor) {
      onApplyShot(finalCorridor.anchorShot);
      onLog(
        `Stage 0 1-Hopper Pre-Run complete: ${finalCorridor.probeCount} shots (${finalCorridor.replicateComparison.boundaryCount} boundary, ${finalCorridor.replicateComparison.sequentialCount} seq, ${finalCorridor.replicateComparison.randomizedCount} rand-return)`,
      );
    }
  };

  // --- Stage 1 Actions ---

  const fireOneStage1Shot = async () => {
    const isWarmup = stage1WarmupDone < warmupTarget;
    const shot: SpinshotShot = {
      ...currentShot,
      feed: baselineFeedSec,
    };
    const meta = {
      stage: 1 as const,
      blockId: isWarmup ? 'st1-warmup' : 'st1-baseline',
      blockLabel: isWarmup ? 'Startup Warm-Up (Discarded)' : 'Capability Baseline',
      isWarmup,
      shotIndexInBlock: isWarmup ? stage1WarmupDone + 1 : stage1BaselineDone + 1,
      shot,
      cond: condition,
    };

    if (transportMode === 'simulator') {
      mockSpinshot.setMachineCondition({
        ballCondition: condition.ballCondition,
        rollerCondition: condition.rollerCondition,
        hopperLevel: condition.hopperLevel,
        approachDirection: condition.approachDirection,
        warmupShotsRemaining: isWarmup ? warmupTarget - stage1WarmupDone : 0,
      });
      const sim = mockSpinshot.fireShot(shot);
      const sample = recordSimSample(meta, sim);
      setSamples((prev) => [...prev, sample]);
      onLog(
        `Stage 1 ${isWarmup ? `Warm-up ${meta.shotIndexInBlock}/${warmupTarget}` : `Baseline ${meta.shotIndexInBlock}/${baselineTarget}`}: (${sample.actualX.toFixed(1)}, ${sample.actualY.toFixed(1)}) ft`,
      );
      return;
    }

    if (!transport.isConnected) {
      onLog('Stage 1: connect Spinshot BLE first.');
      return;
    }
    await transport.writeSingleShotDrill(slot, shot);
    setPendingLiveMeta(meta);
    onLog(
      `Stage 1 TX (${isWarmup ? 'Warm-up' : 'Baseline'}) — waiting for bounce`,
    );
  };

  const runFullStage1Sim = () => {
    if (transportMode !== 'simulator') return;
    const shot: SpinshotShot = { ...currentShot, feed: baselineFeedSec };
    onApplyShot(shot);

    const created: StudyShotSample[] = [];
    mockSpinshot.setMachineCondition({
      ballCondition: condition.ballCondition,
      rollerCondition: condition.rollerCondition,
      hopperLevel: condition.hopperLevel,
      approachDirection: condition.approachDirection,
      warmupShotsRemaining: warmupTarget,
    });

    for (let w = 1; w <= warmupTarget; w++) {
      const sim = mockSpinshot.fireShot(shot);
      created.push(
        recordSimSample(
          {
            stage: 1,
            blockId: 'st1-warmup',
            blockLabel: 'Startup Warm-Up (Discarded)',
            isWarmup: true,
            shotIndexInBlock: w,
            shot,
            cond: condition,
          },
          sim,
        ),
      );
    }

    for (let b = 1; b <= baselineTarget; b++) {
      const sim = mockSpinshot.fireShot(shot);
      created.push(
        recordSimSample(
          {
            stage: 1,
            blockId: 'st1-baseline',
            blockLabel: 'Capability Baseline',
            isWarmup: false,
            shotIndexInBlock: b,
            shot,
            cond: condition,
          },
          sim,
        ),
      );
    }

    // Replace previous Stage 1 samples for a clean fresh capability baseline
    setSamples((prev) => [
      ...prev.filter((s) => s.stage !== 1),
      ...created,
    ]);
    onLog(
      `Stage 1 complete: ${warmupTarget} warm-up discarded + ${baselineTarget} baseline shots analyzed`,
    );
  };

  // --- Stage 2 Actions ---

  const handleGenerateStage2 = () => {
    const queue = generateStage2RrQueue(currentShot, safetyConfig.bounds, {
      replicatesPerBlock,
      includeConditionStress:
        transportMode === 'simulator' ? includeConditionStress : false,
    });
    setStage2Queue(queue);
    setStage2Cursor(0);
    setSamples((prev) => prev.filter((s) => s.stage !== 2));
    onLog(
      `Stage 2 R&R plan created: ${queue.length} replicated shots (${replicatesPerBlock} reps/condition)`,
    );
  };

  const fireNextStage2Shot = async () => {
    if (stage2Cursor >= stage2Queue.length) return;
    const item = stage2Queue[stage2Cursor];
    const runCond: SessionConditionMeta = {
      ...condition,
      ...item.conditionOverride,
    };
    onApplyShot(item.shot);

    const meta = {
      stage: 2 as const,
      blockId: item.blockId,
      blockLabel: item.blockLabel,
      factorKey: item.factorKey,
      factorLevel: item.factorLevel,
      isWarmup: false,
      shotIndexInBlock: item.replicateIndex,
      shot: item.shot,
      cond: runCond,
    };

    if (transportMode === 'simulator') {
      mockSpinshot.setMachineCondition({
        ballCondition: runCond.ballCondition,
        rollerCondition: runCond.rollerCondition,
        hopperLevel: runCond.hopperLevel,
        approachDirection: runCond.approachDirection,
        warmupShotsRemaining: 0,
      });
      const sim = mockSpinshot.fireShot(item.shot);
      setSamples((prev) => [...prev, recordSimSample(meta, sim)]);
      setStage2Cursor((c) => c + 1);
      // Restore active UI condition
      mockSpinshot.setMachineCondition({
        ballCondition: condition.ballCondition,
        rollerCondition: condition.rollerCondition,
        hopperLevel: condition.hopperLevel,
        approachDirection: condition.approachDirection,
      });
      return;
    }

    if (!transport.isConnected) {
      onLog('Stage 2 R&R: connect Spinshot BLE first.');
      return;
    }
    await transport.writeSingleShotDrill(slot, item.shot);
    setPendingLiveMeta(meta);
    setStage2Cursor((c) => c + 1);
    onLog(`Stage 2 TX ${item.index}/${stage2Queue.length}: ${item.blockLabel}`);
  };

  const runFullStage2Sim = () => {
    if (transportMode !== 'simulator') return;
    const queue =
      stage2Queue.length > 0
        ? stage2Queue
        : generateStage2RrQueue(currentShot, safetyConfig.bounds, {
            replicatesPerBlock,
            includeConditionStress,
          });
    setStage2Queue(queue);

    const created: StudyShotSample[] = [];
    for (const item of queue) {
      const runCond: SessionConditionMeta = {
        ...condition,
        ...item.conditionOverride,
      };
      mockSpinshot.setMachineCondition({
        ballCondition: runCond.ballCondition,
        rollerCondition: runCond.rollerCondition,
        hopperLevel: runCond.hopperLevel,
        approachDirection: runCond.approachDirection,
        warmupShotsRemaining: 0,
      });
      const sim = mockSpinshot.fireShot(item.shot);
      created.push(
        recordSimSample(
          {
            stage: 2,
            blockId: item.blockId,
            blockLabel: item.blockLabel,
            factorKey: item.factorKey,
            factorLevel: item.factorLevel,
            isWarmup: false,
            shotIndexInBlock: item.replicateIndex,
            shot: item.shot,
            cond: runCond,
          },
          sim,
        ),
      );
    }

    // Restore user's chosen session condition
    mockSpinshot.setMachineCondition({
      ballCondition: condition.ballCondition,
      rollerCondition: condition.rollerCondition,
      hopperLevel: condition.hopperLevel,
      approachDirection: condition.approachDirection,
    });

    setSamples((prev) => [...prev.filter((s) => s.stage !== 2), ...created]);
    setStage2Cursor(queue.length);
    onLog(
      `Stage 2 R&R complete: ${created.length} replicated shots across ${new Set(created.map((c) => c.blockId)).size} conditions`,
    );
  };

  // --- Stage 3 Confirmation & Snapshot Actions ---

  const fireOneConfirmShot = async () => {
    const meta = {
      stage: 3 as const,
      blockId: 'st3-confirm',
      blockLabel: 'Target Confirmation Run',
      isWarmup: false,
      shotIndexInBlock: stage3ConfirmDone + 1,
      shot: currentShot,
      cond: condition,
    };

    if (transportMode === 'simulator') {
      mockSpinshot.setMachineCondition({
        ballCondition: condition.ballCondition,
        rollerCondition: condition.rollerCondition,
        hopperLevel: condition.hopperLevel,
        approachDirection: condition.approachDirection,
        warmupShotsRemaining: 0,
      });
      const sim = mockSpinshot.fireShot(currentShot);
      setSamples((prev) => [...prev, recordSimSample(meta, sim)]);
      onLog(
        `Stage 3 Confirm ${meta.shotIndexInBlock}/${confirmTargetCount}: (${sim.landing.x.toFixed(1)}, ${sim.landing.y.toFixed(1)}) ft`,
      );
      return;
    }

    if (!transport.isConnected) {
      onLog('Stage 3 Confirmation: connect Spinshot BLE first.');
      return;
    }
    await transport.writeSingleShotDrill(slot, currentShot);
    setPendingLiveMeta(meta);
    onLog(
      `Stage 3 Confirm TX ${meta.shotIndexInBlock}/${confirmTargetCount} — waiting for bounce`,
    );
  };

  const runFullConfirmSim = () => {
    if (transportMode !== 'simulator') return;
    mockSpinshot.setMachineCondition({
      ballCondition: condition.ballCondition,
      rollerCondition: condition.rollerCondition,
      hopperLevel: condition.hopperLevel,
      approachDirection: condition.approachDirection,
      warmupShotsRemaining: 0,
    });
    const created: StudyShotSample[] = [];
    for (let i = 1; i <= confirmTargetCount; i++) {
      const sim = mockSpinshot.fireShot(currentShot);
      created.push(
        recordSimSample(
          {
            stage: 3,
            blockId: 'st3-confirm',
            blockLabel: 'Target Confirmation Run',
            isWarmup: false,
            shotIndexInBlock: i,
            shot: currentShot,
            cond: condition,
          },
          sim,
        ),
      );
    }
    setSamples((prev) => [...prev.filter((s) => s.stage !== 3), ...created]);
    onLog(`Stage 3 Confirmation complete (${confirmTargetCount} verification balls)`);
  };

  const handleSaveSessionSnapshot = () => {
    const baselineSigma =
      stage1Report?.radialSigmaFt ??
      stage2Report?.repeatabilitySigmaFt ??
      confirmReport?.confirmSigmaFt;
    if (baselineSigma === undefined) {
      onLog('Run Stage 1 (or Stage 2/3) before saving a session snapshot.');
      return;
    }

    const overallVerdict: StudyVerdict =
      confirmReport?.verdict ??
      stage2Report?.verdict ??
      stage1Report?.verdict ??
      'caution';

    const snap: StudySessionSnapshot = {
      id: makeId('sess'),
      timestamp: new Date().toISOString(),
      sessionLabel: condition.sessionLabel.trim() || 'Court Session',
      ballCondition: condition.ballCondition,
      rollerCondition: condition.rollerCondition,
      hopperLevel: condition.hopperLevel,
      baselineSigmaFt: baselineSigma,
      r95Ft: stage1Report?.r95Ft ?? 1.73 * baselineSigma,
      repeatabilitySigmaFt: stage2Report?.repeatabilitySigmaFt ?? null,
      confirmMeanErrorFt: confirmReport?.meanErrorFt ?? null,
      confirmStatus: confirmReport?.status ?? null,
      verdict: overallVerdict,
    };

    setSessions((prev) => [snap, ...prev].slice(0, 50));
    onLog(
      `Saved session snapshot "${snap.sessionLabel}" (σ = ${snap.baselineSigmaFt.toFixed(2)} ft)`,
    );
  };

  const stage3Verdict: StudyVerdict | null = confirmReport
    ? confirmReport.verdict
    : robustMap.groupCountUsed > 0
      ? robustMap.bestSweetSpot.rating === 'robust'
        ? 'encouraging'
        : robustMap.bestSweetSpot.rating === 'workable'
          ? 'caution'
          : 'discouraging'
      : null;

  return (
    <section className="card study-card">
      <div className="card-header">
        <div>
          <span className="card-kicker">
            Guided 3-Stage Process Capability &amp; R&amp;R Lab
          </span>
          <h2>Machine Capability, R&amp;R Screening &amp; Robust Sweet Spots</h2>
        </div>

        <span className={`verdict-pill ${longitudinalTrend.direction}`}>
          {longitudinalTrend.direction === 'improving'
            ? `Trend: Improving (${longitudinalTrend.deltaPct}%)`
            : longitudinalTrend.direction === 'degrading'
              ? `Trend: Degrading (+${longitudinalTrend.deltaPct}%)`
              : `Sessions Saved: ${sessions.length}`}
        </span>
      </div>

      {/* Clear 4-Stage Progress Stepper showing WHERE WE ARE & live verdicts */}
      <div className="stage-stepper four-stage" role="tablist" aria-label="Study stages">
        <button
          type="button"
          role="tab"
          aria-selected={activeStage === 0}
          className={`stage-step ${activeStage === 0 ? 'active' : ''} ${feasibleCorridor ? 'encouraging' : ''}`}
          onClick={() => setActiveStage(0)}
        >
          <div className="stage-step-top">
            <span className="stage-num">Stage 0</span>
            <span className={`stage-tag ${feasibleCorridor ? 'encouraging' : 'idle'}`}>
              {feasibleCorridor ? 'Corridor Mapped' : stage0Phase === 'idle' ? 'Pre-Run' : 'Probing'}
            </span>
          </div>
          <strong>Feasibility Pre-Run</strong>
          <span>Don&apos;t kill the goldfish</span>
        </button>

        <button
          type="button"
          role="tab"
          aria-selected={activeStage === 1}
          className={`stage-step ${activeStage === 1 ? 'active' : ''} ${stage1Report?.verdict ?? ''}`}
          onClick={() => setActiveStage(1)}
        >
          <div className="stage-step-top">
            <span className="stage-num">Stage 1</span>
            <span className={`stage-tag ${stage1Report?.verdict ?? 'idle'}`}>
              {verdictLabel(stage1Report?.verdict ?? null)}
            </span>
          </div>
          <strong>Capability &amp; Warm-Up</strong>
          <span>Find true scatter floor &amp; drift</span>
        </button>

        <button
          type="button"
          role="tab"
          aria-selected={activeStage === 2}
          className={`stage-step ${activeStage === 2 ? 'active' : ''} ${stage2Report?.verdict ?? ''}`}
          onClick={() => setActiveStage(2)}
        >
          <div className="stage-step-top">
            <span className="stage-num">Stage 2</span>
            <span className={`stage-tag ${stage2Report?.verdict ?? 'idle'}`}>
              {verdictLabel(stage2Report?.verdict ?? null)}
            </span>
          </div>
          <strong>R&amp;R &amp; Factor Screening</strong>
          <span>Isolate feed, backlash, balls &amp; rollers</span>
        </button>

        <button
          type="button"
          role="tab"
          aria-selected={activeStage === 3}
          className={`stage-step ${activeStage === 3 ? 'active' : ''} ${stage3Verdict ?? ''}`}
          onClick={() => setActiveStage(3)}
        >
          <div className="stage-step-top">
            <span className="stage-num">Stage 3</span>
            <span className={`stage-tag ${stage3Verdict ?? 'idle'}`}>
              {confirmReport
                ? confirmReport.status.toUpperCase()
                : verdictLabel(stage3Verdict)}
            </span>
          </div>
          <strong>Robust Map &amp; Confirm</strong>
          <span>Sweet spots, verification &amp; history</span>
        </button>
      </div>

      {/* Physical Machine Condition Bar (tagged on every trial + feeds simulator physics) */}
      <div className="condition-bar">
        <div className="field">
          <label htmlFor="sess-label">Session Label</label>
          <input
            id="sess-label"
            type="text"
            className="text-input"
            value={condition.sessionLabel}
            onChange={(e) =>
              setCondition((c) => ({ ...c, sessionLabel: e.target.value }))
            }
          />
        </div>

        <div className="field">
          <label>Ball Condition</label>
          <div className="mode-toggle" role="group">
            {(['fresh', 'mixed', 'worn'] as BallCondition[]).map((bc) => (
              <button
                key={bc}
                type="button"
                className={`mode-btn ${condition.ballCondition === bc ? 'active' : ''}`}
                onClick={() =>
                  setCondition((c) => ({ ...c, ballCondition: bc }))
                }
              >
                {bc[0].toUpperCase() + bc.slice(1)}
              </button>
            ))}
          </div>
        </div>

        <div className="field">
          <label>Dual Rollers</label>
          <div className="mode-toggle" role="group">
            {(['clean', 'dusty', 'glazed'] as RollerCondition[]).map((rc) => (
              <button
                key={rc}
                type="button"
                className={`mode-btn ${condition.rollerCondition === rc ? 'active live' : ''}`}
                onClick={() =>
                  setCondition((c) => ({ ...c, rollerCondition: rc }))
                }
              >
                {rc[0].toUpperCase() + rc.slice(1)}
              </button>
            ))}
          </div>
        </div>

        <div className="field">
          <label>Hopper</label>
          <div className="mode-toggle" role="group">
            {(['full', 'medium', 'low'] as HopperLevel[]).map((hl) => (
              <button
                key={hl}
                type="button"
                className={`mode-btn ${condition.hopperLevel === hl ? 'active' : ''}`}
                onClick={() =>
                  setCondition((c) => ({ ...c, hopperLevel: hl }))
                }
              >
                {hl[0].toUpperCase() + hl.slice(1)}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* ================= STAGE 0: FEASIBILITY PRE-RUN ("DON'T KILL THE GOLDFISH") ================= */}
      {activeStage === 0 && (
        <div className="stack">
          <div className="protocol-box">
            <strong>What we are doing in Stage 0 (1-Hopper Pre-Run · ~{hopperShotBudget} shots):</strong>{' '}
            <strong>Pass 1</strong> maps a uniform <strong>3×3 court grid</strong> (Kitchen, Mid,
            and Deep × Left, Center, Right), probes the <strong>net-hit floor edge-to-edge</strong>{' '}
            (36&quot; Left, 34&quot; Center, 36&quot; Right), and samples Speed × Spin interactions
            (17 shots). <strong>Pass 2</strong> fires equal <em>sequential</em> replicates across all
            9 grid cells (motors fixed). <strong>Pass 3</strong> shuffles all 9 cells equally into{' '}
            <em>randomized return visits</em> from intermediate shots to expose motor re-indexing
            &amp; backlash drift.
          </div>

          <div className="slider-grid">
            <div className="field">
              <label>
                Hopper Shot Budget <strong>{hopperShotBudget} shots</strong>
              </label>
              <input
                type="range"
                min={24}
                max={100}
                step={4}
                value={hopperShotBudget}
                onChange={(e) => setHopperShotBudget(Number(e.target.value))}
              />
            </div>
            <div className="field">
              <label>
                Court Safety Inset Margin <strong>{marginFt.toFixed(1)} ft</strong>
              </label>
              <input
                type="range"
                min={1.0}
                max={4.0}
                step={0.5}
                value={marginFt}
                onChange={(e) => setMarginFt(Number(e.target.value))}
              />
            </div>
            <div className="field" style={{ gridColumn: '1 / -1' }}>
              <label>
                Progress ({stage0Probes.length}/{hopperShotBudget} shots){' '}
                <strong>{stage0RayLabel}</strong>
              </label>
              <div className="progress-track">
                <div
                  className="progress-fill"
                  style={{
                    width: `${Math.min(
                      100,
                      (stage0Probes.length / Math.max(1, hopperShotBudget)) *
                        100,
                    )}%`,
                  }}
                />
              </div>
              <div className="vision-hint" style={{ padding: '0.36rem 0.65rem', marginTop: '0.35rem' }}>
                {stage0Proposal
                  ? `Next shot: H:${stage0Proposal.horiz} · Spd:${stage0Proposal.speed} · Spn:${stage0Proposal.spin > 0 ? `+${stage0Proposal.spin}` : stage0Proposal.spin} · Ht:${stage0Proposal.height}`
                  : stage0Phase === 'complete'
                    ? `Completed 1-hopper pre-run (${stage0Probes.length} total shots)`
                    : 'Click Run Full Stage 0 Pre-Run (Sim) or Fire Next Probe to begin'}
              </div>
            </div>
          </div>

          <div className="btn-row">
            <button
              type="button"
              className="btn btn-primary"
              disabled={stage0Phase === 'complete'}
              onClick={() => void fireOneStage0Probe()}
            >
              {awaitingStage0Bounce
                ? 'Waiting for Probe Bounce...'
                : stage0Phase === 'idle'
                  ? 'Start & Fire Anchor Probe'
                  : 'Fire Next Probe'}
            </button>
            {transportMode === 'simulator' && (
              <button
                type="button"
                className="btn"
                onClick={runFullStage0Sim}
              >
                Run Full Stage 0 Pre-Run (Sim)
              </button>
            )}
            <button
              type="button"
              className="btn btn-danger"
              disabled={stage0Probes.length === 0 && !feasibleCorridor}
              onClick={() => {
                explorerRef.current = null;
                setStage0Probes([]);
                setStage0Phase('idle');
                setStage0RayLabel('Not started');
                setStage0Proposal(null);
                onCorridorChange(null);
              }}
            >
              Reset Stage 0
            </button>
            {feasibleCorridor && (
              <button
                type="button"
                className="btn"
                onClick={() => setActiveStage(1)}
              >
                Proceed to Stage 1 Capability →
              </button>
            )}
          </div>

          {feasibleCorridor && (
            <>
              <div className="verdict-banner encouraging">
                <div className="verdict-title">{feasibleCorridor.headline}</div>
                <ul>
                  <li>
                    <strong>Goldfish Saved:</strong> A blind 27-point rectangular CCD would waste
                    an estimated <strong>{feasibleCorridor.blindBoxEstimate.wastedPoints} legs</strong>{' '}
                    ({100 - feasibleCorridor.blindBoxEstimate.yieldPct}% OOB / net hits). Your{' '}
                    <strong>Feasible DoE</strong> option below is now unlocked and constrained inside
                    this corridor.
                  </li>
                  <li>
                    <strong>Safe Anchor Locked:</strong> H:{feasibleCorridor.anchorShot.horiz} ·
                    Spd:{feasibleCorridor.anchorShot.speed} · Spn:
                    {feasibleCorridor.anchorShot.spin > 0
                      ? `+${feasibleCorridor.anchorShot.spin}`
                      : feasibleCorridor.anchorShot.spin}{' '}
                    · Ht:{feasibleCorridor.anchorShot.height}
                  </li>
                </ul>
              </div>

              {feasibleCorridor.replicateComparison.sequentialCount > 0 && (
                <div
                  className={`verdict-banner ${
                    feasibleCorridor.replicateComparison.verdict === 'pending'
                      ? 'caution'
                      : feasibleCorridor.replicateComparison.verdict
                  }`}
                >
                  <div className="verdict-title">
                    Sequential vs Randomized Return Replicates (
                    {feasibleCorridor.replicateComparison.boundaryCount} boundary
                    · {feasibleCorridor.replicateComparison.sequentialCount}{' '}
                    sequential ·{' '}
                    {feasibleCorridor.replicateComparison.randomizedCount}{' '}
                    random return)
                  </div>
                  <p style={{ margin: '0.35rem 0 0', fontSize: '0.84rem' }}>
                    {feasibleCorridor.replicateComparison.summary}
                  </p>
                </div>
              )}

              <div className="vision-metrics">
                <div className="metric">
                  <div className="metric-label">Hopper Shots</div>
                  <div className="metric-val ok">
                    {feasibleCorridor.inBoundsProbeCount}/{feasibleCorridor.probeCount} IN_BOUNDS
                  </div>
                </div>
                <div className="metric">
                  <div className="metric-label">Sequential σ (Fixed)</div>
                  <div className="metric-val">
                    {feasibleCorridor.replicateComparison.sequentialSigmaFt !== null
                      ? `${feasibleCorridor.replicateComparison.sequentialSigmaFt.toFixed(2)} ft`
                      : '—'}
                  </div>
                </div>
                <div className="metric">
                  <div className="metric-label">Random-Return σ</div>
                  <div className="metric-val">
                    {feasibleCorridor.replicateComparison.randomizedSigmaFt !== null
                      ? `${feasibleCorridor.replicateComparison.randomizedSigmaFt.toFixed(2)} ft`
                      : '—'}
                  </div>
                </div>
                <div className="metric">
                  <div className="metric-label">Net-Hit Floor Found</div>
                  <div className="metric-val err">
                    {feasibleCorridor.netBoundary.netHitCount > 0
                      ? `${feasibleCorridor.netBoundary.netHitCount} hit(s) · ≤ Ht ${feasibleCorridor.netBoundary.highestNetHitHeight}`
                      : 'None hit yet'}
                  </div>
                </div>
                <div className="metric">
                  <div className="metric-label">Blind Box CCD Yield</div>
                  <div className="metric-val warn">
                    {feasibleCorridor.blindBoxEstimate.yieldPct}% (
                    {feasibleCorridor.blindBoxEstimate.wastedPoints} wasted)
                  </div>
                </div>
              </div>

              {feasibleCorridor.gridNodes.length === 9 && (
                <div className="subpanel">
                  <div className="subpanel-head">
                    <div>
                      <span className="card-kicker">Uniform 3×3 Court Grid Coverage</span>
                      <h3>Equal Coverage Across Kitchen, Mid-Court &amp; Deep Baseline</h3>
                    </div>
                  </div>
                  <div className="uniform-grid-3x3" role="grid" aria-label="Uniform 3 by 3 court grid shot counts">
                    {(['deep', 'mid', 'kitchen'] as const).flatMap((row) =>
                      (['left', 'center', 'right'] as const).map((col) => {
                        const node = feasibleCorridor.gridNodes.find(
                          (n) => n.row === row && n.col === col,
                        );
                        if (!node) return null;
                        return (
                          <div
                            key={node.id}
                            className={`uniform-grid-cell ${node.shotCount > 0 ? 'covered' : ''}`}
                          >
                            <div className="uniform-grid-head">
                              <strong>{node.label}</strong>
                              <span className="uniform-grid-count">
                                {node.shotCount} shots
                              </span>
                            </div>
                            <div className="uniform-grid-coords">
                              Target ({node.targetX > 0 ? `+${node.targetX}` : node.targetX},{' '}
                              {node.targetY}) ft
                            </div>
                            <div className="uniform-grid-shot">
                              H:{node.shot.horiz} · Spd:{node.shot.speed} · Spn:
                              {node.shot.spin > 0 ? `+${node.shot.spin}` : node.shot.spin} · Ht:
                              {node.shot.height}
                            </div>
                          </div>
                        );
                      }),
                    )}
                  </div>
                </div>
              )}

              {feasibleCorridor.netBoundary.netHitProbes.length > 0 && (
                <div className="subpanel">
                  <div className="subpanel-head">
                    <div>
                      <span className="card-kicker">Discovered Net-Hit Floor</span>
                      <h3>Settings That Hit the Net (34&quot; Center / 36&quot; Corners)</h3>
                    </div>
                  </div>
                  <div className="table-wrap">
                    <table className="trial-table">
                      <thead>
                        <tr>
                          <th>Probe Ray</th>
                          <th>H / Spd / Spn / Ht</th>
                          <th>Net Clearance</th>
                        </tr>
                      </thead>
                      <tbody>
                        {feasibleCorridor.netBoundary.netHitProbes.map(
                          (np, idx) => (
                            <tr key={`${np.rayLabel}-${idx}`}>
                              <td>{np.rayLabel}</td>
                              <td>
                                {np.shot.horiz} / {np.shot.speed} /{' '}
                                {np.shot.spin > 0
                                  ? `+${np.shot.spin}`
                                  : np.shot.spin}{' '}
                                / {np.shot.height}
                              </td>
                              <td>
                                {np.netClearanceFt !== null
                                  ? `${np.netClearanceFt.toFixed(2)} ft`
                                  : 'NET_HIT'}
                              </td>
                            </tr>
                          ),
                        )}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              <div className="subpanel">
                <div className="subpanel-head">
                  <div>
                    <span className="card-kicker">Discovered Interaction Corridor</span>
                    <h3>Safe Height Window by Speed × Spin</h3>
                  </div>
                </div>
                <div className="table-wrap">
                  <table className="trial-table">
                    <thead>
                      <tr>
                        <th>Operating Regime</th>
                        <th>Speed</th>
                        <th>Spin</th>
                        <th>Safe Height Corridor</th>
                      </tr>
                    </thead>
                    <tbody>
                      {feasibleCorridor.corridorExamples.map((ex) => (
                        <tr key={ex.label}>
                          <td>{ex.label}</td>
                          <td>{ex.speed}</td>
                          <td>{ex.spin > 0 ? `+${ex.spin}` : ex.spin}</td>
                          <td>
                            {ex.heightMin !== null && ex.heightMax !== null
                              ? `${ex.heightMin} – ${ex.heightMax}`
                              : 'No safe height in bounds'}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </>
          )}
        </div>
      )}

      {/* ================= STAGE 1: PRELIMINARY CAPABILITY & WARM-UP ================= */}
      {activeStage === 1 && (
        <div className="stack">
          <div className="protocol-box">
            <strong>What we are doing in Stage 1:</strong> Fire{' '}
            <code>{warmupTarget}</code> cold-start warm-up balls (discarded from
            statistics) followed by <code>{baselineTarget}</code> identical
            baseline shots at <code>Feed {baselineFeedSec}s</code> to measure
            how tight your machine can actually shoot before we chase targets.
          </div>

          <div className="slider-grid">
            <div className="field">
              <label>
                Warm-Up Balls (Discarded) <strong>{warmupTarget}</strong>
              </label>
              <input
                type="range"
                min={0}
                max={8}
                value={warmupTarget}
                onChange={(e) => setWarmupTarget(Number(e.target.value))}
              />
            </div>
            <div className="field">
              <label>
                Baseline Replicates <strong>{baselineTarget}</strong>
              </label>
              <input
                type="range"
                min={6}
                max={20}
                value={baselineTarget}
                onChange={(e) => setBaselineTarget(Number(e.target.value))}
              />
            </div>
            <div className="field">
              <label>
                Baseline Feed Interval <strong>{baselineFeedSec}s</strong>
              </label>
              <input
                type="range"
                min={2}
                max={8}
                value={baselineFeedSec}
                onChange={(e) => setBaselineFeedSec(Number(e.target.value))}
              />
            </div>
            <div className="field">
              <label>
                Progress{' '}
                <strong>
                  Warm-up {Math.min(stage1WarmupDone, warmupTarget)}/{warmupTarget}{' '}
                  · Baseline {stage1BaselineDone}/{baselineTarget}
                </strong>
              </label>
              <div className="progress-track">
                <div
                  className="progress-fill"
                  style={{
                    width: `${Math.min(
                      100,
                      ((stage1WarmupDone + stage1BaselineDone) /
                        Math.max(1, warmupTarget + baselineTarget)) *
                        100,
                    )}%`,
                  }}
                />
              </div>
            </div>
          </div>

          <div className="btn-row">
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => void fireOneStage1Shot()}
            >
              {pendingLiveMeta?.stage === 1
                ? 'Waiting for Bounce...'
                : stage1WarmupDone < warmupTarget
                  ? `Fire Warm-Up Shot (${stage1WarmupDone + 1}/${warmupTarget})`
                  : `Fire Baseline Shot (${stage1BaselineDone + 1}/${baselineTarget})`}
            </button>
            {transportMode === 'simulator' && (
              <button
                type="button"
                className="btn"
                onClick={runFullStage1Sim}
              >
                Run Full Stage 1 (Sim)
              </button>
            )}
            <button
              type="button"
              className="btn btn-danger"
              disabled={stage1Samples.length === 0}
              onClick={() =>
                setSamples((prev) => prev.filter((s) => s.stage !== 1))
              }
            >
              Reset Stage 1
            </button>
            {stage1Report && (
              <button
                type="button"
                className="btn"
                onClick={() => setActiveStage(2)}
              >
                Proceed to Stage 2 R&amp;R →
              </button>
            )}
          </div>

          {stage1Report && (
            <>
              <div className={`verdict-banner ${stage1Report.verdict}`}>
                <div className="verdict-title">{stage1Report.headline}</div>
                <ul>
                  {stage1Report.diagnostics.map((d, i) => (
                    <li key={i}>{d}</li>
                  ))}
                </ul>
              </div>

              <div className="vision-metrics">
                <div className="metric">
                  <div className="metric-label">Radial Scatter (σ)</div>
                  <div
                    className={`metric-val ${
                      stage1Report.verdict === 'encouraging'
                        ? 'ok'
                        : stage1Report.verdict === 'discouraging'
                          ? 'err'
                          : 'warn'
                    }`}
                  >
                    {stage1Report.radialSigmaFt.toFixed(2)} ft
                  </div>
                </div>
                <div className="metric">
                  <div className="metric-label">95% Circle Radius</div>
                  <div className="metric-val">
                    ±{stage1Report.r95Ft.toFixed(2)} ft
                  </div>
                </div>
                <div className="metric">
                  <div className="metric-label">Carry Drift / 10 Balls</div>
                  <div className="metric-val">
                    {stage1Report.driftYFtPer10Shots >= 0 ? '+' : ''}
                    {stage1Report.driftYFtPer10Shots.toFixed(2)} ft
                  </div>
                </div>
                <div className="metric">
                  <div className="metric-label">Realistic Target Tol / Reps</div>
                  <div className="metric-val">
                    {stage1Report.recommendedToleranceFt.toFixed(1)} ft ·{' '}
                    {stage1Report.recommendedReplicates}× reps
                  </div>
                </div>
              </div>
            </>
          )}
        </div>
      )}

      {/* ================= STAGE 2: R&R & FACTOR SCREENING ================= */}
      {activeStage === 2 && (
        <div className="stack">
          <div className="protocol-box">
            <strong>What we are doing in Stage 2:</strong> Run replicated blocks
            (<code>{replicatesPerBlock}</code> shots per condition) to split
            variance into <strong>Repeatability</strong> (inherent machine
            scatter) vs <strong>Reproducibility</strong> (fast-feed recovery,
            height backlash, heavy load, worn balls, and glazed rollers).
          </div>

          <div className="slider-grid">
            <div className="field">
              <label>
                Replicates per Condition <strong>{replicatesPerBlock}×</strong>
              </label>
              <input
                type="range"
                min={2}
                max={5}
                value={replicatesPerBlock}
                onChange={(e) => setReplicatesPerBlock(Number(e.target.value))}
              />
            </div>

            {transportMode === 'simulator' && (
              <div className="field">
                <label>Simulate Degraded Ball &amp; Roller Blocks</label>
                <div className="mode-toggle" role="group">
                  <button
                    type="button"
                    className={`mode-btn ${includeConditionStress ? 'active' : ''}`}
                    onClick={() => setIncludeConditionStress(true)}
                  >
                    Include Worn/Glazed (6 Blocks)
                  </button>
                  <button
                    type="button"
                    className={`mode-btn ${!includeConditionStress ? 'active' : ''}`}
                    onClick={() => setIncludeConditionStress(false)}
                  >
                    Machine Controls Only (4 Blocks)
                  </button>
                </div>
              </div>
            )}
          </div>

          <div className="btn-row">
            <button
              type="button"
              className="btn"
              onClick={handleGenerateStage2}
            >
              Generate R&amp;R Queue
            </button>
            <button
              type="button"
              className="btn btn-primary"
              disabled={
                stage2Queue.length === 0 || stage2Cursor >= stage2Queue.length
              }
              onClick={() => void fireNextStage2Shot()}
            >
              {stage2Queue[stage2Cursor]
                ? `Run ${stage2Cursor + 1}/${stage2Queue.length}: ${stage2Queue[stage2Cursor].factorLevel} (${stage2Queue[stage2Cursor].replicateIndex}/${stage2Queue[stage2Cursor].replicatesTotal})`
                : 'Queue Complete'}
            </button>
            {transportMode === 'simulator' && (
              <button
                type="button"
                className="btn"
                onClick={runFullStage2Sim}
              >
                Run Full Stage 2 R&amp;R (Sim)
              </button>
            )}
            {stage2Report && (
              <button
                type="button"
                className="btn"
                onClick={() => setActiveStage(3)}
              >
                Proceed to Stage 3 Robust Map →
              </button>
            )}
          </div>

          {stage2Report && (
            <>
              <div className={`verdict-banner ${stage2Report.verdict}`}>
                <div className="verdict-title">{stage2Report.headline}</div>
                <ul>
                  {stage2Report.guidance.map((g, i) => (
                    <li key={i}>{g}</li>
                  ))}
                </ul>
              </div>

              {/* Repeatability vs Reproducibility Split Bar */}
              <div className="subpanel">
                <div className="subpanel-head">
                  <div>
                    <span className="card-kicker">Variance Decomposition</span>
                    <h3>
                      Repeatability {stage2Report.repeatabilityPct}% vs
                      Reproducibility {stage2Report.reproducibilityPct}%
                    </h3>
                  </div>
                  <span className="pill">
                    Total GR&amp;R σ = {stage2Report.totalGrRSigmaFt.toFixed(2)}{' '}
                    ft
                  </span>
                </div>
                <div className="split-bar">
                  <div
                    className="split-repeat"
                    style={{ width: `${stage2Report.repeatabilityPct}%` }}
                  >
                    Repeat σ={stage2Report.repeatabilitySigmaFt.toFixed(2)}ft
                  </div>
                  <div
                    className="split-repro"
                    style={{ width: `${stage2Report.reproducibilityPct}%` }}
                  >
                    Repro σ={stage2Report.reproducibilitySigmaFt.toFixed(2)}ft
                  </div>
                </div>
              </div>

              {/* Ranked Factor Impact Cards */}
              <div className="factor-grid">
                {stage2Report.factors.map((f) => (
                  <div key={f.factorName} className={`factor-card ${f.impact}`}>
                    <div className="factor-head">
                      <strong>{f.factorName}</strong>
                      <span className={`impact-chip ${f.impact}`}>
                        {f.impact.toUpperCase()}
                      </span>
                    </div>
                    <div className="factor-stats">
                      Shift: <strong>{f.meanShiftFt.toFixed(2)} ft</strong> ·
                      Scatter Δ:{' '}
                      <strong>
                        {f.sigmaDeltaFt >= 0 ? '+' : ''}
                        {f.sigmaDeltaFt.toFixed(2)} ft
                      </strong>
                    </div>
                    <p>{f.takeaway}</p>
                  </div>
                ))}
              </div>
            </>
          )}
        </div>
      )}

      {/* ================= STAGE 3: ROBUST MAP, CONFIRMATION & HISTORY ================= */}
      {activeStage === 3 && (
        <div className="stack">
          <div className="protocol-box">
            <strong>What we are doing in Stage 3:</strong> Identify low-scatter{' '}
            <strong>Speed × Spin sweet spots</strong>, fire{' '}
            <code>{confirmTargetCount}</code> confirmation balls at target{' '}
            <code>
              ({activeTarget.x.toFixed(1)}, {activeTarget.y.toFixed(1)}) ft
            </code>{' '}
            to prove accuracy isn't a lucky bounce, and save session snapshots
            to track whether hardware/tuning changes improve consistency over
            time.
          </div>

          {/* 5x5 Speed x Spin Robust Operating Heatmap */}
          <div className="subpanel">
            <div className="subpanel-head">
              <div>
                <span className="card-kicker">
                  Dispersion Surface ({robustMap.groupCountUsed} replicated
                  groups)
                </span>
                <h3>Speed × Spin Robust Sweet-Spot Map (click a cell to load)</h3>
              </div>
              <button
                type="button"
                className="btn btn-primary"
                style={{ padding: '0.35rem 0.7rem', fontSize: '0.78rem' }}
                onClick={() => {
                  const best = robustMap.bestSweetSpot;
                  onApplyShot({
                    ...currentShot,
                    speed: best.speed,
                    spin: best.spin,
                    feed: robustMap.recommendedFeedSec,
                  });
                  onLog(
                    `Loaded Sweet Spot: Spd ${best.speed}, Spn ${best.spin}, Feed ${robustMap.recommendedFeedSec}s`,
                  );
                }}
              >
                Load Best Sweet Spot (Spd {robustMap.bestSweetSpot.speed} · Spn{' '}
                {robustMap.bestSweetSpot.spin > 0
                  ? `+${robustMap.bestSweetSpot.spin}`
                  : robustMap.bestSweetSpot.spin}
                )
              </button>
            </div>

            <div className="vision-hint">{robustMap.headline}</div>

            <div className="heatmap-wrap">
              <table className="heatmap-table">
                <thead>
                  <tr>
                    <th>Spd \ Spin</th>
                    {robustMap.spins.map((spn) => (
                      <th key={spn}>{spn > 0 ? `+${spn}` : spn}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {robustMap.speeds.map((spd) => (
                    <tr key={spd}>
                      <th>Spd {spd}</th>
                      {robustMap.spins.map((spn) => {
                        const cell = robustMap.cells.find(
                          (c) => c.speed === spd && c.spin === spn,
                        );
                        if (!cell) return <td key={spn}>—</td>;
                        const isBest =
                          cell.speed === robustMap.bestSweetSpot.speed &&
                          cell.spin === robustMap.bestSweetSpot.spin;
                        return (
                          <td key={spn}>
                            <button
                              type="button"
                              className={`heat-cell ${cell.rating} ${isBest ? 'best' : ''}`}
                              onClick={() => {
                                onApplyShot({
                                  ...currentShot,
                                  speed: cell.speed,
                                  spin: cell.spin,
                                  feed: robustMap.recommendedFeedSec,
                                });
                                onLog(
                                  `Selected map cell Spd ${cell.speed}, Spn ${cell.spin} (pred σ=${cell.predictedSigmaFt.toFixed(2)}ft)`,
                                );
                              }}
                            >
                              <strong>{cell.predictedSigmaFt.toFixed(2)}</strong>
                              <span>ft</span>
                            </button>
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Confirmation Gate */}
          <div className="subpanel">
            <div className="subpanel-head">
              <div>
                <span className="card-kicker">Confirmation Gate</span>
                <h3>Verify True Accuracy &amp; Repeatability</h3>
              </div>
              <span className="pill">
                Shots: {stage3ConfirmDone}/{confirmTargetCount} · Tol:{' '}
                {effectiveConfirmTol.toFixed(1)} ft
              </span>
            </div>

            <div className="slider-grid">
              <div className="field">
                <label>
                  Confirmation Balls <strong>{confirmTargetCount}</strong>
                </label>
                <input
                  type="range"
                  min={3}
                  max={8}
                  value={confirmTargetCount}
                  onChange={(e) =>
                    setConfirmTargetCount(Number(e.target.value))
                  }
                />
              </div>
              <div className="field">
                <label>
                  Confirmation Tolerance{' '}
                  <strong>{effectiveConfirmTol.toFixed(1)} ft</strong>
                </label>
                <input
                  type="range"
                  min={0.6}
                  max={2.5}
                  step={0.1}
                  value={effectiveConfirmTol}
                  onChange={(e) =>
                    setConfirmToleranceFt(Number(e.target.value))
                  }
                />
              </div>
            </div>

            <div className="btn-row">
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => void fireOneConfirmShot()}
              >
                {pendingLiveMeta?.stage === 3
                  ? 'Waiting for Confirm Bounce...'
                  : `Fire Confirm Shot (${stage3ConfirmDone + 1}/${confirmTargetCount})`}
              </button>
              {transportMode === 'simulator' && (
                <button
                  type="button"
                  className="btn"
                  onClick={runFullConfirmSim}
                >
                  Run Confirmation (Sim)
                </button>
              )}
              <button
                type="button"
                className="btn"
                onClick={handleSaveSessionSnapshot}
              >
                Save Session Snapshot
              </button>
            </div>

            {confirmReport && (
              <div className={`verdict-banner ${confirmReport.verdict}`}>
                <div className="verdict-title">{confirmReport.headline}</div>
                <p style={{ margin: '0.35rem 0 0', fontSize: '0.84rem' }}>
                  {confirmReport.diagnosis}
                </p>
              </div>
            )}
          </div>

          {/* Longitudinal Progress Over Time */}
          <div className="subpanel">
            <div className="subpanel-head">
              <div>
                <span className="card-kicker">Learning Over Time</span>
                <h3>Session Consistency History</h3>
              </div>
              {sessions.length > 0 && (
                <button
                  type="button"
                  className="btn btn-danger"
                  style={{ padding: '0.28rem 0.6rem', fontSize: '0.74rem' }}
                  onClick={() => setSessions([])}
                >
                  Clear History
                </button>
              )}
            </div>

            <div className="vision-hint">{longitudinalTrend.summary}</div>

            {sessions.length > 0 && (
              <div className="table-wrap">
                <table className="trial-table">
                  <thead>
                    <tr>
                      <th>Session</th>
                      <th>Balls / Rollers</th>
                      <th>Baseline σ</th>
                      <th>95% Radius</th>
                      <th>Confirm Err</th>
                      <th>Verdict</th>
                    </tr>
                  </thead>
                  <tbody>
                    {sessions.map((s) => (
                      <tr key={s.id}>
                        <td>{s.sessionLabel}</td>
                        <td>
                          {s.ballCondition} / {s.rollerCondition}
                        </td>
                        <td>{s.baselineSigmaFt.toFixed(2)} ft</td>
                        <td>±{s.r95Ft.toFixed(2)} ft</td>
                        <td>
                          {s.confirmMeanErrorFt !== null
                            ? `${s.confirmMeanErrorFt.toFixed(2)} ft (${s.confirmStatus})`
                            : '—'}
                        </td>
                        <td>{verdictLabel(s.verdict)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      )}
    </section>
  );
}
