import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { simulatePickleballShot } from '../sim/mockSpinshot.ts';
import {
  fitResponseSurface,
  generateCentralCompositeDesign,
  type DoeTrialRecord,
} from './doeModel.ts';
import {
  FeasibilityExplorer,
  generateConstrainedDoeQueue,
  generateFeasibleDoeQueue,
  getSafeHeightRange,
} from './feasibilityExplorer.ts';
import { DEFAULT_SAFETY_ENVELOPE, classifyShot } from './safetyEnvelope.ts';

describe('Stage 0 Feasibility Pre-Run ("Don\'t Kill the Goldfish") & Constrained DoE', () => {
  it('explores safely from center and learns coupled Speed x Spin -> Height corridor', () => {
    const env = {
      windXFtPerSec: 0.2,
      windYFtPerSec: -0.1,
      batteryPct: 98,
      shotsFired: 0,
    };

    const explorer = new FeasibilityExplorer({
      safetyEnvelope: DEFAULT_SAFETY_ENVELOPE,
      marginFt: 2.0,
      feed: 5,
      includeReplicatePasses: false,
    });

    while (explorer.getPhase() !== 'complete') {
      const proposal = explorer.getCurrentProposal();
      assert.ok(proposal !== null);
      const sim = simulatePickleballShot(proposal, env, { includeNoise: false });
      explorer.recordProbe(
        {
          actualX: sim.landing.x,
          actualY: sim.landing.y,
          clearedNet: sim.clearedNet,
        },
        proposal,
        sim.netHeightFt !== null ? sim.netHeightFt - sim.netTapeHeightFt : null,
      );
    }

    const probes = explorer.getProbes();
    assert.ok(probes.length >= 14 && probes.length <= 32, `Expected ~14-32 probes, got ${probes.length}`);

    // Verify Stage 0 probes edge-to-edge into the net (Left, Center, Right) AND reaches all 4 corners including Kitchen!
    const netHits = probes.filter((p) => p.classification === 'NET_HIT');
    assert.ok(netHits.length >= 3, `Expected edge-to-edge NET_HIT probes (left/center/right), got ${netHits.length}`);
    assert.ok(
      netHits.some((p) => p.actualX <= -3.5) &&
        netHits.some((p) => Math.abs(p.actualX) <= 2.0) &&
        netHits.some((p) => p.actualX >= 3.5),
      `Expected NET_HIT probes across Left, Center, and Right of net; got X = [${netHits.map((p) => p.actualX.toFixed(1)).join(', ')}]`,
    );

    const inBoundsProbes = probes.filter((p) => p.classification === 'IN_BOUNDS');
    const minX = Math.min(...inBoundsProbes.map((p) => p.actualX));
    const maxX = Math.max(...inBoundsProbes.map((p) => p.actualX));
    const maxY = Math.max(...inBoundsProbes.map((p) => p.actualY));
    const kitchenHits = inBoundsProbes.filter((p) => p.actualY >= 22 && p.actualY <= 29);
    assert.ok(minX <= -5.5, `Expected left corner extent <= -5.5 ft, got ${minX.toFixed(1)} ft`);
    assert.ok(maxX >= 5.5, `Expected right corner extent >= +5.5 ft, got ${maxX.toFixed(1)} ft`);
    assert.ok(maxY >= 39.0, `Expected far corner extent >= 39 ft, got ${maxY.toFixed(1)} ft`);
    assert.ok(
      kitchenHits.some((p) => p.actualX <= -4.5) &&
        kitchenHits.some((p) => p.actualX >= 4.5),
      `Expected Kitchen-Left and Kitchen-Right drops inside Y=22..29 ft; kitchen hits = [${kitchenHits.map((p) => `(${p.actualX.toFixed(1)},${p.actualY.toFixed(1)})`).join(', ')}]`,
    );

    const corridor = explorer.getCorridor();
    assert.ok(corridor !== null, 'Expected FeasibleCorridor to be fitted');
    assert.ok(
      corridor.blindBoxEstimate.wastedPoints > 0,
      'Expected blind rectangular CCD to have wasted out-of-corridor points',
    );

    // Interaction proof: Slow + Topspin needs higher safe height than Fast + Backspin
    const slowTop = getSafeHeightRange(corridor, 8, 5, 10);
    const fastBack = getSafeHeightRange(corridor, 13, -2, 10);
    assert.ok(
      slowTop.heightMin !== null && fastBack.heightMax !== null,
      'Expected non-empty safe height ranges for both interaction regimes',
    );
    const midSlowTop = 0.5 * (slowTop.heightMin! + slowTop.heightMax!);
    const midFastBack = 0.5 * (fastBack.heightMin! + fastBack.heightMax!);
    assert.ok(
      midSlowTop > midFastBack + 5,
      `Expected Slow+Topspin safe height (${midSlowTop.toFixed(1)}) > Fast+Backspin (${midFastBack.toFixed(1)})`,
    );
  });

  it('produces >= 85% quantifiable IN_BOUNDS bounces vs a blind rectangular CCD and fits a strong Response Surface', () => {
    const env = {
      windXFtPerSec: 0.15,
      windYFtPerSec: -0.1,
      batteryPct: 98,
      shotsFired: 0,
    };

    const explorer = new FeasibilityExplorer({
      safetyEnvelope: DEFAULT_SAFETY_ENVELOPE,
      marginFt: 2.5,
      feed: 5,
      includeReplicatePasses: false,
    });
    while (explorer.getPhase() !== 'complete') {
      const p = explorer.getCurrentProposal()!;
      const sim = simulatePickleballShot(p, env, { includeNoise: false });
      explorer.recordProbe(
        { actualX: sim.landing.x, actualY: sim.landing.y, clearedNet: sim.clearedNet },
        p,
      );
    }
    const corridor = explorer.getCorridor()!;

    // Compare actual simulator outcomes: Blind Rectangular CCD vs Constrained Feasible DoE
    const blindCcd = generateCentralCompositeDesign(DEFAULT_SAFETY_ENVELOPE.bounds, {
      lite: false,
    });
    let blindInBounds = 0;
    for (const q of blindCcd) {
      const sim = simulatePickleballShot(q.shot, env, { includeNoise: false });
      if (
        classifyShot({
          actualX: sim.landing.x,
          actualY: sim.landing.y,
          clearedNet: sim.clearedNet,
        }) === 'IN_BOUNDS'
      ) {
        blindInBounds++;
      }
    }
    const blindYield = blindInBounds / blindCcd.length;

    const feasibleQueue = generateFeasibleDoeQueue(corridor, 24, 5);
    const feasibleRecords: DoeTrialRecord[] = feasibleQueue.map((q, idx) => {
      const sim = simulatePickleballShot(q.shot, env, { includeNoise: false });
      const outcome = classifyShot({
        actualX: sim.landing.x,
        actualY: sim.landing.y,
        clearedNet: sim.clearedNet,
      });
      return {
        id: `f-${idx}`,
        timestamp: new Date().toISOString(),
        machinePositionLabel: 'Baseline Center',
        ...q.shot,
        targetX: null,
        targetY: null,
        actualX: sim.landing.x,
        actualY: sim.landing.y,
        netClearanceFt:
          sim.netHeightFt !== null ? sim.netHeightFt - sim.netTapeHeightFt : null,
        errorFt: null,
        outcome,
        source: 'sim',
      };
    });

    const feasibleInBounds = feasibleRecords.filter(
      (r) => r.outcome === 'IN_BOUNDS',
    ).length;
    const feasibleYield = feasibleInBounds / feasibleRecords.length;

    assert.ok(
      feasibleYield >= 0.85,
      `Expected Feasible DoE in-bounds yield >= 85%, got ${(feasibleYield * 100).toFixed(1)}% (blind CCD was ${(blindYield * 100).toFixed(1)}%)`,
    );
    assert.ok(
      feasibleYield > blindYield + 0.15,
      `Expected Feasible DoE (${(feasibleYield * 100).toFixed(1)}%) to beat blind CCD (${(blindYield * 100).toFixed(1)}%) by >15%`,
    );

    const surface = fitResponseSurface(
      feasibleRecords,
      DEFAULT_SAFETY_ENVELOPE.bounds,
      0.04,
    );
    assert.ok(surface !== null);
    assert.ok(
      surface.rmseEuclideanFt < 1.0,
      `Expected Feasible DoE Response Surface RMSE < 1.0 ft, got ${surface.rmseEuclideanFt.toFixed(2)} ft`,
    );
  });

  it('runs a full 1-hopper (60-shot) pre-run with sequential replicates and randomized intermediate-return visits', () => {
    const explorer = new FeasibilityExplorer({
      safetyEnvelope: DEFAULT_SAFETY_ENVELOPE,
      marginFt: 2.0,
      feed: 5,
      hopperShotBudget: 60,
      includeReplicatePasses: true,
      seed: 77,
    });

    let prevHeight: number | null = null;
    while (explorer.getPhase() !== 'complete') {
      const p = explorer.getCurrentProposal()!;
      const approachDirection =
        prevHeight === null
          ? 'neutral'
          : p.height > prevHeight
            ? 'up'
            : p.height < prevHeight
              ? 'down'
              : 'neutral';
      prevHeight = p.height;

      const sim = simulatePickleballShot(
        p,
        {
          windXFtPerSec: 0.1,
          windYFtPerSec: -0.1,
          batteryPct: 97,
          shotsFired: explorer.getProbes().length,
          condition: { approachDirection },
        },
        { includeNoise: true, noiseSigmaFt: 0.4 },
      );

      explorer.recordProbe(
        {
          actualX: sim.landing.x,
          actualY: sim.landing.y,
          clearedNet: sim.clearedNet,
        },
        p,
        sim.netHeightFt !== null ? sim.netHeightFt - sim.netTapeHeightFt : null,
      );
    }

    const probes = explorer.getProbes();
    assert.ok(
      probes.length >= 55 && probes.length <= 62,
      `Expected ~60 hopper shots, got ${probes.length}`,
    );

    const corridor = explorer.getCorridor()!;
    assert.ok(corridor.replicateComparison.boundaryCount >= 12);
    assert.ok(corridor.replicateComparison.sequentialCount >= 14);
    assert.ok(corridor.replicateComparison.randomizedCount >= 14);
    assert.ok(corridor.replicateComparison.sequentialSigmaFt !== null);
    assert.ok(corridor.replicateComparison.randomizedSigmaFt !== null);

    // Verify all 9 uniform 3x3 grid cells (Kitchen/Mid/Deep x Left/Center/Right) are equally exercised
    assert.equal(corridor.gridNodes.length, 9);
    const counts = corridor.gridNodes.map((n) => n.shotCount);
    const minCell = Math.min(...counts);
    const maxCell = Math.max(...counts);
    assert.ok(
      minCell >= 5,
      `Expected every 3x3 grid node to be exercised >= 5 times, got [${counts.join(', ')}]`,
    );
    assert.ok(
      maxCell - minCell <= 1,
      `Expected uniform balance across all 9 grid nodes (max - min <= 1), got [${counts.join(', ')}]`,
    );

    // Verify consecutive randomized return visits do not repeat the exact same setting back-to-back
    const randOnly = probes.filter((p) => p.probeMode === 'randomized');
    for (let i = 1; i < randOnly.length; i++) {
      const a = randOnly[i - 1].shot;
      const b = randOnly[i].shot;
      const same =
        a.horiz === b.horiz &&
        a.speed === b.speed &&
        a.spin === b.spin &&
        a.height === b.height;
      assert.equal(
        same,
        false,
        `Randomized return visit ${i} repeated the exact previous setting`,
      );
    }

    // Verify constrained CCD Lite, CCD Full, and LHS all achieve >= 85% IN_BOUNDS inside the corridor
    for (const dt of ['ccd_lite', 'ccd_full', 'lhs'] as const) {
      const q = generateConstrainedDoeQueue(dt, corridor, { seed: 42 });
      const inBounds = q.filter((item) => {
        const sim = simulatePickleballShot(
          item.shot,
          { windXFtPerSec: 0.1, windYFtPerSec: -0.1, batteryPct: 97, shotsFired: 62 },
          { includeNoise: false },
        );
        return (
          classifyShot({
            actualX: sim.landing.x,
            actualY: sim.landing.y,
            clearedNet: sim.clearedNet,
          }) === 'IN_BOUNDS'
        );
      }).length;
      const yieldRate = inBounds / q.length;
      assert.ok(
        yieldRate >= 0.85,
        `Expected constrained ${dt} yield >= 85%, got ${(yieldRate * 100).toFixed(1)}% (${inBounds}/${q.length})`,
      );
    }
  });
});
