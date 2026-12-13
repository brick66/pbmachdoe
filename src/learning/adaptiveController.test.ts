import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { simulatePickleballShot } from '../sim/mockSpinshot.ts';
import { AdaptiveTargetController } from './adaptiveController.ts';
import { DEFAULT_SAFETY_ENVELOPE } from './safetyEnvelope.ts';

describe('Adaptive 2x2 Jacobian Controller (Damped Broyden)', () => {
  it('converges within < 1.0 ft Euclidean error on the nonlinear physics simulator', () => {
    const env = {
      windXFtPerSec: 0.4,
      windYFtPerSec: -0.3,
      batteryPct: 97,
      shotsFired: 0,
    };
    const target = { x: 4.5, y: 36.0 };

    const controller = new AdaptiveTargetController({
      target,
      lockedSpeed: 12,
      lockedSpin: 3,
      feed: 4,
      initialGuess: { horiz: 10, height: 22 }, // Deliberately off-target initial guess
      toleranceFt: 1.0,
      maxTrials: 12,
    });

    let lastResult = null;
    while (controller.getStatus() === 'running') {
      const proposal = controller.getCurrentProposal();
      assert.ok(proposal !== null);

      const sim = simulatePickleballShot(proposal, env, {
        includeNoise: false,
      });

      lastResult = controller.recordObservation(
        {
          actualX: sim.landing.x,
          actualY: sim.landing.y,
          clearedNet: sim.clearedNet,
        },
        proposal,
      );
    }

    assert.ok(lastResult !== null);
    assert.equal(
      lastResult.status,
      'converged',
      `Expected convergence, got ${lastResult.status} (best=${lastResult.bestErrorFt.toFixed(2)} ft)`,
    );
    assert.ok(
      lastResult.trial.errorFt < 1.0,
      `Expected final error < 1.0 ft, got ${lastResult.trial.errorFt.toFixed(2)} ft`,
    );
    assert.ok(
      controller.getHistory().length <= 10,
      `Expected fast convergence, took ${controller.getHistory().length} trials`,
    );
  });

  it('recovers from NET_HIT without corrupting the 2x2 Jacobian and enforces safety step clamps', () => {
    const controller = new AdaptiveTargetController({
      target: { x: 0, y: 34 },
      lockedSpeed: 11,
      lockedSpin: 2,
      feed: 4,
      initialGuess: { horiz: 10, height: 10 },
      toleranceFt: 1.0,
      maxTrials: 8,
      safetyEnvelope: DEFAULT_SAFETY_ENVELOPE,
    });

    const jBefore = controller.getJacobian();
    const res = controller.recordObservation({
      actualX: 0,
      actualY: 22,
      clearedNet: false,
    });

    assert.equal(res.trial.classification, 'NET_HIT');
    assert.equal(res.trial.jacobianUpdated, false);
    assert.deepEqual(res.jacobian, jBefore);
    assert.ok(res.nextShot !== null);
    assert.equal(
      res.nextShot.height,
      10 + DEFAULT_SAFETY_ENVELOPE.netHitHeightBump,
    );
  });

  it('auto-stops cleanly at maxTrials when tolerance cannot be reached', () => {
    const controller = new AdaptiveTargetController({
      target: { x: 0, y: 35 },
      lockedSpeed: 11,
      lockedSpin: 2,
      feed: 4,
      initialGuess: { horiz: 10, height: 24 },
      toleranceFt: 0.01,
      maxTrials: 4,
    });

    for (let i = 0; i < 4; i++) {
      const proposal = controller.getCurrentProposal();
      assert.ok(proposal !== null);
      controller.recordObservation(
        { actualX: 2.0, actualY: 38.0, clearedNet: true },
        proposal,
      );
    }

    assert.equal(controller.getStatus(), 'max_trials');
    assert.equal(controller.getCurrentProposal(), null);
    assert.equal(controller.getHistory().length, 4);
  });
});
