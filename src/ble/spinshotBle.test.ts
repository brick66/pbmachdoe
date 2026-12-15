import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  buildSingleShotDrillPacket,
  chunkBytes,
  decodeBleAscii,
  parseSpinshotNotification,
} from './spinshotBle.ts';

describe('Spinshot BLE Packet Builder & Telemetry Parser', () => {
  it('builds a 32-byte 0x51 drill packet and splits into 20B + 12B chunks', () => {
    const pkt = buildSingleShotDrillPacket(1, {
      horiz: 10,
      speed: 12,
      spin: 2,
      height: 18,
      feed: 4,
    });
    assert.equal(pkt.byteLength, 32);
    assert.equal(pkt[0], 0x51);
    assert.equal(pkt[1], 1);
    const chunks = chunkBytes(pkt);
    assert.equal(chunks.length, 2);
    assert.equal(chunks[0].byteLength, 20);
    assert.equal(chunks[1].byteLength, 12);
  });

  it('decodes captured VER firmware notification (VER: 6.2.6_P_3)', () => {
    const raw = new Uint8Array([
      0x56, 0x45, 0x52, 0x3a, 0x20, 0x36, 0x2e, 0x32, 0x2e, 0x36, 0x5f, 0x50,
      0x5f, 0x33, 0x0a,
    ]);
    assert.equal(decodeBleAscii(raw), 'VER: 6.2.6_P_3');
    const parsed = parseSpinshotNotification(raw);
    assert.equal(parsed.kind, 'version');
    assert.equal(parsed.firmwareVersion, '6.2.6_P_3');
  });

  it('decodes captured running and stopped P-status frames', () => {
    const runningRaw = new Uint8Array([
      0x50, 0x20, 0x31, 0x20, 0x31, 0x32, 0x30, 0x31, 0x35, 0x31, 0x30, 0x20,
      0x36, 0x31, 0x31, 0x20, 0x37, 0x0a,
    ]);
    const stoppedRaw = new Uint8Array([
      0x50, 0x20, 0x31, 0x20, 0x33, 0x32, 0x30, 0x31, 0x35, 0x31, 0x30, 0x20,
      0x36, 0x31, 0x31, 0x20, 0x35, 0x0a,
    ]);

    const runParsed = parseSpinshotNotification(runningRaw);
    assert.equal(runParsed.kind, 'status');
    assert.equal(runParsed.isRunning, true);
    assert.equal(runParsed.ascii, 'P 1 1201510 611 7');

    const stopParsed = parseSpinshotNotification(stoppedRaw);
    assert.equal(stopParsed.kind, 'status');
    assert.equal(stopParsed.isRunning, false);
    assert.equal(stopParsed.ascii, 'P 1 3201510 611 5');
  });

  it('classifies non-ASCII binary payloads safely as binary', () => {
    const bin = new Uint8Array([0x50, 0x00, 0xff, 0x80]);
    assert.equal(decodeBleAscii(bin), null);
    assert.equal(parseSpinshotNotification(bin).kind, 'binary');
  });
});
