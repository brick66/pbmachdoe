import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { simulatePickleballShot } from '../sim/mockSpinshot.ts';
import {
  analyzeStage1Capability,
  analyzeStage2RnR,
  computeLongitudinalTrend,
  evaluateConfirmationRun,
  fitRobustOperatingMap,
  generateStage2RrQueue,
  type SessionConditionMeta,
  type StudyShotSample,
} from './capabilityStudy.ts';
import { DEFAULT_SAFETY_ENVELOPE, classifyShot } from './safetyEnvelope.ts';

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

describe('Stage 1, 2 & 3 Capability, R&R, Robust Map & Confirmation Engine', () => {
  it('Stage 1 excludes warm-up shots and distinguishes Encouraging (fresh/clean) vs Discouraging (worn/glazed)', () => {
    const rngGood = seededRng(101);
    const shot = { horiz: 10, speed: 10, spin: 1, height: 15, feed: 5 };
    const cleanCond: SessionConditionMeta = {
      sessionLabel: 'Clean Fresh',
      ballCondition: 'fresh',
      rollerCondition: 'clean',
      hopperLevel: 'medium',
      approachDirection: 'up',
    };

    const goodSamples: StudyShotSample[] = [];
    for (let i = 0; i < 15; i++) {
      const isWarmup = i < 3;
      const sim = simulatePickleballShot(
        shot,
        {
          windXFtPerSec: 0.1,
          windYFtPerSec: 0,
          batteryPct: 98,
          shotsFired: i,
          condition: {
            ballCondition: 'fresh',
            rollerCondition: 'clean',
            warmupShotsRemaining: isWarmup ? 3 - i : 0,
          },
        },
        { includeNoise: true, rng: rngGood },
      );
      goodSamples.push({
        id: `g-${i}`,
        stage: 1,
        blockId: 'stage1',
        blockLabel: 'Baseline',
        isWarmup,
        shotIndexInBlock: i + 1,
        shot,
        condition: cleanCond,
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
    }

    const goodReport = analyzeStage1Capability(goodSamples);
    assert.ok(goodReport !== null);
    assert.equal(goodReport.warmupCount, 3);
    assert.equal(goodReport.baselineCount, 12);
    assert.equal(goodReport.verdict, 'encouraging');
    assert.ok(goodReport.radialSigmaFt < 0.85);

    // Now test degraded hardware (worn balls + glazed rollers + fast 2s feed)
    const rngBad = seededRng(202);
    const badShot = { horiz: 10, speed: 11, spin: 3, height: 16, feed: 2 };
    const badSamples: StudyShotSample[] = [];
    for (let i = 0; i < 12; i++) {
      const sim = simulatePickleballShot(
        badShot,
        {
          windXFtPerSec: 0.1,
          windYFtPerSec: 0,
          batteryPct: 90,
          shotsFired: i,
          condition: {
            ballCondition: 'worn',
            rollerCondition: 'glazed',
            warmupShotsRemaining: 0,
          },
        },
        { includeNoise: true, rng: rngBad },
      );
      badSamples.push({
        id: `b-${i}`,
        stage: 1,
        blockId: 'stage1',
        blockLabel: 'Degraded',
        isWarmup: false,
        shotIndexInBlock: i + 1,
        shot: badShot,
        condition: {
          ...cleanCond,
          ballCondition: 'worn',
          rollerCondition: 'glazed',
        },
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
    }

    const badReport = analyzeStage1Capability(badSamples);
    assert.ok(badReport !== null);
    assert.equal(badReport.verdict, 'discouraging');
    assert.ok(badReport.radialSigmaFt > goodReport.radialSigmaFt * 2);
  });

  it('Stage 2 R&R identifies fast feed, backlash, and worn balls as hurting consistency', () => {
    const rng = seededRng(303);
    const anchor = { horiz: 10, speed: 11, spin: 2, height: 24, feed: 5 };
    const queue = generateStage2RrQueue(anchor, DEFAULT_SAFETY_ENVELOPE.bounds, {
      replicatesPerBlock: 4,
      includeConditionStress: true,
    });

    const baseCond: SessionConditionMeta = {
      sessionLabel: 'R&R Test',
      ballCondition: 'fresh',
      rollerCondition: 'clean',
      hopperLevel: 'medium',
      approachDirection: 'up',
    };

    const samples: StudyShotSample[] = queue.map((q) => {
      const cond: SessionConditionMeta = { ...baseCond, ...q.conditionOverride };
      const sim = simulatePickleballShot(
        q.shot,
        {
          windXFtPerSec: 0,
          windYFtPerSec: 0,
          batteryPct: 98,
          shotsFired: q.index,
          condition: {
            ballCondition: cond.ballCondition,
            rollerCondition: cond.rollerCondition,
            hopperLevel: cond.hopperLevel,
            approachDirection: cond.approachDirection,
            warmupShotsRemaining: 0,
          },
        },
        { includeNoise: true, rng },
      );

      return {
        id: `rr-${q.index}`,
        stage: 2,
        blockId: q.blockId,
        blockLabel: q.blockLabel,
        factorKey: q.factorKey,
        factorLevel: q.factorLevel,
        isWarmup: false,
        shotIndexInBlock: q.replicateIndex,
        shot: q.shot,
        condition: cond,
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
      };
    });

    const rnr = analyzeStage2RnR(samples);
    assert.ok(rnr !== null);
    assert.equal(rnr.groupCount, 6);
    assert.equal(rnr.repeatabilityPct + rnr.reproducibilityPct, 100);
    assert.ok(
      rnr.factors.some((f) => f.impact === 'hurting'),
      'Expected at least one stressed factor to be flagged as hurting consistency',
    );

    const map = fitRobustOperatingMap(samples, DEFAULT_SAFETY_ENVELOPE.bounds, rnr);
    assert.equal(map.cells.length, 25);
    assert.ok(
      map.bestSweetSpot.predictedSigmaFt < map.worstZone.predictedSigmaFt,
      'Sweet spot should have tighter predicted sigma than erratic high-load zone',
    );
  });

  it('Stage 3 Confirmation Gate passes tight on-target groups and longitudinal trend detects improvement', () => {
    const target = { x: 0, y: 34 };
    const shot = { horiz: 10, speed: 11, spin: 2, height: 24, feed: 5 };
    const cond: SessionConditionMeta = {
      sessionLabel: 'Confirm',
      ballCondition: 'fresh',
      rollerCondition: 'clean',
      hopperLevel: 'medium',
      approachDirection: 'up',
    };

    const tightShots: StudyShotSample[] = [
      { x: 0.2, y: 34.3 },
      { x: -0.3, y: 33.7 },
      { x: 0.1, y: 34.1 },
      { x: -0.1, y: 33.9 },
    ].map((pt, i) => ({
      id: `c-${i}`,
      stage: 3,
      blockId: 'confirm',
      blockLabel: 'Confirmation',
      isWarmup: false,
      shotIndexInBlock: i + 1,
      shot,
      condition: cond,
      actualX: pt.x,
      actualY: pt.y,
      netClearanceFt: 1.5,
      outcome: 'IN_BOUNDS',
      timestamp: new Date().toISOString(),
    }));

    const conf = evaluateConfirmationRun(tightShots, target, 1.0, 0.6);
    assert.ok(conf !== null);
    assert.equal(conf.status, 'confirmed');
    assert.equal(conf.hitRatePct, 100);
    assert.equal(conf.verdict, 'encouraging');

    const trend = computeLongitudinalTrend([
      {
        id: 's2',
        timestamp: '2026-12-12T22:00:00Z',
        sessionLabel: 'Fresh + Clean',
        ballCondition: 'fresh',
        rollerCondition: 'clean',
        hopperLevel: 'medium',
        baselineSigmaFt: 0.58,
        r95Ft: 1.0,
        repeatabilitySigmaFt: 0.6,
        confirmMeanErrorFt: 0.28,
        confirmStatus: 'confirmed',
        verdict: 'encouraging',
      },
      {
        id: 's1',
        timestamp: '2026-12-12T20:00:00Z',
        sessionLabel: 'Old Balls',
        ballCondition: 'worn',
        rollerCondition: 'glazed',
        hopperLevel: 'low',
        baselineSigmaFt: 1.45,
        r95Ft: 2.5,
        repeatabilitySigmaFt: 1.4,
        confirmMeanErrorFt: 1.9,
        confirmStatus: 'rejected',
        verdict: 'discouraging',
      },
    ]);

    assert.equal(trend.direction, 'improving');
    assert.ok((trend.deltaPct ?? 0) <= -50);
  });
});
