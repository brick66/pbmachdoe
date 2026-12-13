import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  DATA_CHANNEL_CONFIG,
  fuseDualCameraReading,
  getRoomChannelName,
  isValidRoomCode,
  normalizeRoomCode,
} from './cameraSync.ts';

describe('Dual-Camera WebRTC Sync Helpers & Sensor Fusion', () => {
  it('formats spinshot-room-<4-digit-code> channel names and unreliable DataChannel config', () => {
    assert.equal(normalizeRoomCode('48a29x'), '4829');
    assert.equal(isValidRoomCode('4829'), true);
    assert.equal(isValidRoomCode('482'), false);
    assert.equal(getRoomChannelName('4829'), 'spinshot-room-4829');
    assert.equal(DATA_CHANNEL_CONFIG.ordered, false);
    assert.equal(DATA_CHANNEL_CONFIG.maxRetransmits, 0);
  });

  it('fuses End View lateral X with Side View depth Y and netClearance_ft', () => {
    const fused = fuseDualCameraReading(
      { actualX: -3.4, actualY: 31.2, timestampMs: 1000 },
      { type: 'IN_BOUNDS', bounceY_ft: 34.8, netClearance_ft: 1.45, timestamp: 1120 },
    );

    assert.ok(fused !== null);
    assert.equal(fused.fused, true);
    assert.equal(fused.type, 'IN_BOUNDS');
    assert.equal(fused.actualX, -3.4);
    assert.equal(fused.actualY, 34.8);
    assert.equal(fused.netClearance_ft, 1.45);
  });

  it('overrides to NET_HIT when Side View reports NET_HIT', () => {
    const fused = fuseDualCameraReading(
      { actualX: 1.2, actualY: 23.0, timestampMs: 2000 },
      { type: 'NET_HIT', netClearance_ft: -0.3, timestamp: 2050 },
    );

    assert.ok(fused !== null);
    assert.equal(fused.type, 'NET_HIT');
    assert.equal(fused.actualY, 22);
    assert.equal(fused.actualX, 1.2);
  });

  it('falls back cleanly to single-camera End View when no Side View event is paired', () => {
    const single = fuseDualCameraReading(
      { actualX: 4.1, actualY: 36.5, timestampMs: 3000 },
      null,
    );

    assert.ok(single !== null);
    assert.equal(single.fused, false);
    assert.equal(single.sources.sideView, false);
    assert.equal(single.type, 'IN_BOUNDS');
    assert.equal(single.actualX, 4.1);
    assert.equal(single.actualY, 36.5);
  });
});
