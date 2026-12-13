import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import type { SpinshotShot } from '../ble/spinshotBle.ts';
import {
  DEFAULT_SAFETY_ENVELOPE,
  clampShotToSafetyEnvelope,
  classifyShot,
  handleCensoredShot,
} from './safetyEnvelope.ts';

describe('Safety Envelope & Censored Shot Handling', () => {
  it('enforces configurable min/max bounds on horiz, speed, spin, and height', () => {
    const wildShot: SpinshotShot = {
      horiz: 20,
      speed: 20,
      spin: -9,
      height: 50,
      feed: 4,
    };

    const res = clampShotToSafetyEnvelope(wildShot, null, DEFAULT_SAFETY_ENVELOPE);
    assert.equal(res.wasClamped, true);
    assert.equal(res.shot.horiz, DEFAULT_SAFETY_ENVELOPE.bounds.horiz.max);
    assert.equal(res.shot.speed, DEFAULT_SAFETY_ENVELOPE.bounds.speed.max);
    assert.equal(res.shot.spin, DEFAULT_SAFETY_ENVELOPE.bounds.spin.min);
    assert.equal(res.shot.height, DEFAULT_SAFETY_ENVELOPE.bounds.height.max);
  });

  it('enforces max per-shot step clamping relative to previous shot', () => {
    const prev: SpinshotShot = { horiz: 10, speed: 10, spin: 0, height: 22, feed: 4 };
    const jump: SpinshotShot = { horiz: 17, speed: 17, spin: 7, height: 40, feed: 4 };

    const res = clampShotToSafetyEnvelope(jump, prev, DEFAULT_SAFETY_ENVELOPE);
    assert.equal(res.wasClamped, true);
    assert.equal(res.shot.horiz, 10 + DEFAULT_SAFETY_ENVELOPE.maxStep.horiz);
    assert.equal(res.shot.speed, 10 + DEFAULT_SAFETY_ENVELOPE.maxStep.speed);
    assert.equal(res.shot.spin, 0 + DEFAULT_SAFETY_ENVELOPE.maxStep.spin);
    assert.equal(res.shot.height, 22 + DEFAULT_SAFETY_ENVELOPE.maxStep.height);
  });

  it('classifies shots accurately as IN_BOUNDS, NET_HIT, LONG_OOB, or WIDE_OOB', () => {
    assert.equal(
      classifyShot({ actualX: 2.5, actualY: 34, clearedNet: true }),
      'IN_BOUNDS',
    );
    assert.equal(
      classifyShot({ actualX: 0, actualY: 22, clearedNet: false }),
      'NET_HIT',
    );
    assert.equal(
      classifyShot({ actualX: 1, actualY: 46.2, clearedNet: true }),
      'LONG_OOB',
    );
    assert.equal(
      classifyShot({ actualX: -11.4, actualY: 32, clearedNet: true }),
      'WIDE_OOB',
    );
  });

  it('bumps Height upward on NET_HIT without corrupting the Jacobian', () => {
    const current: SpinshotShot = { horiz: 10, speed: 12, spin: 2, height: 14, feed: 4 };
    const lastGood: SpinshotShot = { horiz: 10, speed: 11, spin: 2, height: 24, feed: 4 };

    const decision = handleCensoredShot(
      current,
      { actualX: 0, actualY: 22, clearedNet: false },
      lastGood,
      DEFAULT_SAFETY_ENVELOPE,
    );

    assert.equal(decision.classification, 'NET_HIT');
    assert.equal(decision.updateJacobian, false);
    assert.equal(decision.nextShot.height, 14 + DEFAULT_SAFETY_ENVELOPE.netHitHeightBump);
    assert.equal(decision.nextShot.horiz, current.horiz);
    assert.equal(decision.nextShot.speed, current.speed);
    assert.deepEqual(decision.lastInBoundsShot, lastGood);
  });

  it('bisects halfway back toward lastInBoundsShot on LONG_OOB and WIDE_OOB', () => {
    const lastGood: SpinshotShot = { horiz: 10, speed: 10, spin: 0, height: 22, feed: 4 };
    const oobLong: SpinshotShot = { horiz: 10, speed: 16, spin: -4, height: 30, feed: 4 };

    const longDecision = handleCensoredShot(
      oobLong,
      { actualX: 0.5, actualY: 48.0, clearedNet: true },
      lastGood,
      DEFAULT_SAFETY_ENVELOPE,
    );

    assert.equal(longDecision.classification, 'LONG_OOB');
    assert.equal(longDecision.updateJacobian, false);
    // Halfway between (10,16,-4,30) and (10,10,0,22) -> (10,13,-2,26)
    assert.equal(longDecision.nextShot.speed, 13);
    assert.equal(longDecision.nextShot.spin, -2);
    assert.equal(longDecision.nextShot.height, 26);

    const oobWide: SpinshotShot = { horiz: 16, speed: 10, spin: 0, height: 22, feed: 4 };
    const wideDecision = handleCensoredShot(
      oobWide,
      { actualX: 12.1, actualY: 34.0, clearedNet: true },
      lastGood,
      DEFAULT_SAFETY_ENVELOPE,
    );
    assert.equal(wideDecision.classification, 'WIDE_OOB');
    assert.equal(wideDecision.updateJacobian, false);
    assert.equal(wideDecision.nextShot.horiz, 13);
  });
});
