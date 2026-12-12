import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  BounceDetector,
  detectBallCentroid,
  rgbToHsv,
  type ImageDataLike,
} from './bounceDetector.ts';
import {
  STANDARD_COURT_CORNERS,
  computeHomography,
  courtToPixel,
  type QuadPoints,
} from './homography.ts';

function createBlankFrame(width: number, height: number): ImageDataLike {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    // Dark blue pickleball court background
    data[i * 4] = 24;
    data[i * 4 + 1] = 56;
    data[i * 4 + 2] = 97;
    data[i * 4 + 3] = 255;
  }
  return { width, height, data };
}

function drawCircle(
  frame: ImageDataLike,
  cx: number,
  cy: number,
  radius: number,
  rgb: [number, number, number],
): void {
  const r2 = radius * radius;
  const minX = Math.max(0, Math.floor(cx - radius));
  const maxX = Math.min(frame.width - 1, Math.ceil(cx + radius));
  const minY = Math.max(0, Math.floor(cy - radius));
  const maxY = Math.min(frame.height - 1, Math.ceil(cy + radius));

  for (let y = minY; y <= maxY; y++) {
    for (let x = minX; x <= maxX; x++) {
      const dx = x - cx;
      const dy = y - cy;
      if (dx * dx + dy * dy <= r2) {
        const idx = (y * frame.width + x) * 4;
        frame.data[idx] = rgb[0];
        frame.data[idx + 1] = rgb[1];
        frame.data[idx + 2] = rgb[2];
      }
    }
  }
}

describe('HSV + Frame-Differencing Bounce Detector', () => {
  it('converts optic yellow-green RGB to expected HSV range', () => {
    const hsv = rgbToHsv(217, 249, 75); // Optic lime-yellow (#d9f94b)
    assert.ok(hsv.h >= 65 && hsv.h <= 75, `Unexpected hue ${hsv.h}`);
    assert.ok(hsv.s > 0.65);
    assert.ok(hsv.v > 0.9);
  });

  it('ignores static yellow background objects via frame differencing and tracks moving ball', () => {
    const prev = createBlankFrame(320, 180);
    const curr = createBlankFrame(320, 180);

    // Static yellow cone in both frames -> should be ignored by frame diff
    drawCircle(prev, 40, 40, 8, [225, 240, 60]);
    drawCircle(curr, 40, 40, 8, [225, 240, 60]);

    // Moving pickleball shifting from (150, 80) -> (162, 96)
    drawCircle(prev, 150, 80, 5, [217, 249, 75]);
    drawCircle(curr, 162, 96, 5, [217, 249, 75]);

    const det = detectBallCentroid(curr, prev);
    assert.ok(det !== null, 'Expected moving yellow-green ball to be detected');
    assert.ok(Math.abs(det.u - 162) < 1.5, `Expected u≈162, got ${det.u}`);
    assert.ok(Math.abs(det.v - 96) < 1.5, `Expected v≈96, got ${det.v}`);
  });

  it('detects dv/dt bounce sign flip at 60 fps and maps to accurate (actualX, actualY) feet', () => {
    const width = 320;
    const height = 180;
    const pixelCorners: QuadPoints = [
      { x: 96, y: 28 },
      { x: 224, y: 28 },
      { x: 296, y: 162 },
      { x: 24, y: 162 },
    ];
    const H = computeHomography(pixelCorners, STANDARD_COURT_CORNERS);

    const detector = new BounceDetector();
    detector.setHomography(H);

    // True bounce court location: X = 2.5 ft, Y = 33.0 ft
    const trueBounceCourt = { x: 2.5, y: 33.0 };
    const bouncePx = courtToPixel(trueBounceCourt, H);

    // Simulate 16 frames at 60 fps (dt = 16.67 ms):
    // Ball drops onto bouncePx at frame 8, then rebounds upward (v decreases)
    let detectedBounce = null;
    for (let f = 0; f < 16; f++) {
      const frame = createBlankFrame(width, height);
      const tMs = f * (1000 / 60);
      const df = f - 8;
      // Ball moves slightly right (+0.8 px/frame) and bounces sharply at df = 0
      const u = bouncePx.x + df * 0.8;
      const v = bouncePx.y - Math.abs(df) * 5.2;

      drawCircle(frame, u, v, 4.5, [217, 249, 75]);
      const { bounce } = detector.processImageData(frame, tMs);
      if (bounce) {
        detectedBounce = bounce;
      }
    }

    assert.ok(detectedBounce !== null, 'Expected bounce event to be detected');
    assert.equal(detectedBounce.source, 'auto');
    assert.ok(detectedBounce.dvBefore > 0, 'dvBefore should be downward (> 0)');
    assert.ok(detectedBounce.dvAfter < 0, 'dvAfter should be upward (< 0)');

    const errFt = Math.hypot(
      detectedBounce.actualX - trueBounceCourt.x,
      detectedBounce.actualY - trueBounceCourt.y,
    );
    assert.ok(
      errFt < 0.25,
      `Mapped bounce (${detectedBounce.actualX.toFixed(2)}, ${detectedBounce.actualY.toFixed(2)}) too far from true (${trueBounceCourt.x}, ${trueBounceCourt.y}): err=${errFt.toFixed(2)} ft`,
    );
  });

  it('supports Manual Tap Override mapped through homography', () => {
    const pixelCorners: QuadPoints = [
      { x: 96, y: 28 },
      { x: 224, y: 28 },
      { x: 296, y: 162 },
      { x: 24, y: 162 },
    ];
    const H = computeHomography(pixelCorners, STANDARD_COURT_CORNERS);
    const detector = new BounceDetector();
    detector.setHomography(H);

    const target = { x: -4.2, y: 27.5 };
    const tapPx = courtToPixel(target, H);
    const manual = detector.recordManualBounce(tapPx, 1000);

    assert.ok(manual !== null);
    assert.equal(manual.source, 'manual');
    assert.ok(Math.hypot(manual.actualX - target.x, manual.actualY - target.y) < 0.01);
  });
});
