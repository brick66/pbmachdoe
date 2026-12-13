import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { simulatePickleballShot } from '../sim/mockSpinshot.ts';
import {
  exportTrialsToCsv,
  fitResponseSurface,
  generateCentralCompositeDesign,
  generateLatinHypercubeDesign,
  importTrialsFromCsv,
  predictLanding,
  recommendFirstShot,
  type DoeTrialRecord,
} from './doeModel.ts';
import { DEFAULT_SAFETY_ENVELOPE, classifyShot } from './safetyEnvelope.ts';

describe('Multi-Factor DoE & 2nd-Order Polynomial Ridge Response Surface', () => {
  it('generates Latin Hypercube and Central Composite designs strictly within safe bounds', () => {
    const bounds = DEFAULT_SAFETY_ENVELOPE.bounds;
    const lhs = generateLatinHypercubeDesign(20, bounds, 4, 42);
    assert.equal(lhs.length, 20);
    for (const t of lhs) {
      assert.ok(t.shot.horiz >= bounds.horiz.min && t.shot.horiz <= bounds.horiz.max);
      assert.ok(t.shot.speed >= bounds.speed.min && t.shot.speed <= bounds.speed.max);
      assert.ok(t.shot.spin >= bounds.spin.min && t.shot.spin <= bounds.spin.max);
      assert.ok(t.shot.height >= bounds.height.min && t.shot.height <= bounds.height.max);
    }

    const ccdFull = generateCentralCompositeDesign(bounds, { lite: false, centerReplicates: 3 });
    assert.equal(ccdFull.length, 27); // 16 factorial + 8 axial + 3 center
    const ccdLite = generateCentralCompositeDesign(bounds, { lite: true, centerReplicates: 3 });
    assert.equal(ccdLite.length, 19); // 8 half-fraction + 8 axial + 3 center
  });

  it('fits a 2nd-order Ridge regression and predicts accurate first-shot settings for unseen (speed, spin)', () => {
    const bounds = {
      horiz: { min: 4, max: 16 },
      speed: { min: 8, max: 14 },
      spin: { min: -4, max: 6 },
      height: { min: 10, max: 24 },
    };
    const env = { windXFtPerSec: 0.2, windYFtPerSec: -0.1, batteryPct: 98, shotsFired: 0 };

    const queue = [
      ...generateCentralCompositeDesign(bounds, { lite: false, centerReplicates: 3 }),
      ...generateLatinHypercubeDesign(16, bounds, 4, 123),
    ];

    const records: DoeTrialRecord[] = queue.map((q, idx) => {
      const sim = simulatePickleballShot(q.shot, env, { includeNoise: false });
      const outcome = classifyShot({
        actualX: sim.landing.x,
        actualY: sim.landing.y,
        clearedNet: sim.clearedNet,
      });
      return {
        id: `t-${idx}`,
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

    const model = fitResponseSurface(records, bounds, 0.03);
    assert.ok(model !== null, 'Expected response surface model to fit');
    assert.ok(
      model.rmseEuclideanFt < 0.8,
      `Expected fit RMSE < 0.8 ft, got ${model.rmseEuclideanFt.toFixed(2)} ft`,
    );
    assert.ok(model.r2X > 0.97, `Expected R2_X > 0.97, got ${model.r2X.toFixed(3)}`);
    assert.ok(model.r2Y > 0.95, `Expected R2_Y > 0.95, got ${model.r2Y.toFixed(3)}`);

    // Choose a brand-new (speed=13, spin=4) and target (-3.5, 34.5) and verify first-shot accuracy
    const target = { x: -3.5, y: 34.5 };
    const rec = recommendFirstShot(model, target, 13, 4, bounds);
    const pred = predictLanding(model, rec.shot);
    const actualSim = simulatePickleballShot(rec.shot, env, { includeNoise: false });
    const firstShotErr = Math.hypot(
      actualSim.landing.x - target.x,
      actualSim.landing.y - target.y,
    );

    assert.ok(
      Math.hypot(pred.x - actualSim.landing.x, pred.y - actualSim.landing.y) < 1.5,
      'Response surface prediction should closely match true nonlinear physics',
    );
    assert.ok(
      firstShotErr < 2.0,
      `Expected accurate first-shot landing < 2.0 ft from target, got ${firstShotErr.toFixed(2)} ft`,
    );
  });

  it('round-trips trials cleanly through Export CSV and Import CSV', () => {
    const sample: DoeTrialRecord[] = [
      {
        id: 'trial-1',
        timestamp: '2026-12-12T21:00:00.000Z',
        machinePositionLabel: 'Baseline Center, Court #2',
        horiz: 10,
        speed: 12,
        spin: 3,
        height: 24,
        feed: 4,
        targetX: 2.5,
        targetY: 35.0,
        actualX: 2.24,
        actualY: 34.81,
        netClearanceFt: 1.85,
        errorFt: 0.32,
        outcome: 'IN_BOUNDS',
        source: 'fused',
      },
      {
        id: 'trial-2',
        timestamp: '2026-12-12T21:00:10.000Z',
        machinePositionLabel: 'Baseline Center, Court #2',
        horiz: 10,
        speed: 12,
        spin: 3,
        height: 10,
        feed: 4,
        targetX: 2.5,
        targetY: 35.0,
        actualX: 0.1,
        actualY: 22.0,
        netClearanceFt: -0.45,
        errorFt: 13.22,
        outcome: 'NET_HIT',
        source: 'sim',
      },
    ];

    const csv = exportTrialsToCsv(sample);
    const parsed = importTrialsFromCsv(csv);

    assert.equal(parsed.length, 2);
    assert.equal(parsed[0].machinePositionLabel, 'Baseline Center, Court #2');
    assert.equal(parsed[0].outcome, 'IN_BOUNDS');
    assert.equal(parsed[0].source, 'fused');
    assert.ok(Math.abs((parsed[0].netClearanceFt ?? 0) - 1.85) < 0.005);
    assert.ok(Math.abs((parsed[0].errorFt ?? 0) - 0.32) < 0.005);
    assert.equal(parsed[1].outcome, 'NET_HIT');
  });
});
