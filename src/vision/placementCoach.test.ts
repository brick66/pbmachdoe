import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { STANDARD_COURT_CORNERS, type Point2D, type QuadPoints } from './homography.ts';
import { evaluateCameraPlacement } from './placementCoach.ts';

function projectGround(
  pt: Point2D,
  pos: [number, number, number],
  lookAt: [number, number, number],
  focalPx = 350,
  w = 640,
  h = 380,
): Point2D {
  const [cx3, cy3, cz3] = pos;
  const [lx, ly, lz] = lookAt;

  let fx = lx - cx3;
  let fy = ly - cy3;
  let fz = lz - cz3;
  const fLen = Math.hypot(fx, fy, fz);
  fx /= fLen;
  fy /= fLen;
  fz /= fLen;

  let rx = fy;
  let ry = -fx;
  const rLen = Math.hypot(rx, ry);
  rx /= rLen;
  ry /= rLen;

  const ux = ry * fz;
  const uy = -rx * fz;
  const uz = rx * fy - ry * fx;

  const dx = pt.x - cx3;
  const dy = pt.y - cy3;
  const dz = -cz3;

  const xCam = dx * rx + dy * ry;
  const yCam = dx * ux + dy * uy + dz * uz;
  const zCam = dx * fx + dy * fy + dz * fz;

  return {
    x: w / 2 + (focalPx * xCam) / zCam,
    y: h / 2 + 12 - (focalPx * yCam) / zCam,
  };
}

describe('Camera Placement Coach', () => {
  it('rates a well-elevated centered tripod setup as Green (Optimal)', () => {
    const pins = STANDARD_COURT_CORNERS.map((pt) =>
      projectGround(pt, [0, -11.5, 9.5], [0, 22, 0.2], 360),
    ) as QuadPoints;

    const result = evaluateCameraPlacement(pins, { width: 640, height: 380 });
    assert.equal(result.quality, 'green');
    assert.ok(result.conditioningScore >= 70, `Expected score >= 70, got ${result.conditioningScore}`);
    assert.ok(result.farBaselinePxPerFt > 5, `Unexpected px/ft ${result.farBaselinePxPerFt}`);
    assert.ok(result.hints.some((h) => /optimal/i.test(h)));
  });

  it('flags a very low tripod setup as Poor/Fair and hints to raise tripod', () => {
    const lowTripodPins = STANDARD_COURT_CORNERS.map((pt) =>
      projectGround(pt, [0, -12, 2.8], [0, 22, 0], 350),
    ) as QuadPoints;

    const result = evaluateCameraPlacement(lowTripodPins, { width: 640, height: 380 });
    assert.notEqual(result.quality, 'green');
    assert.ok(
      result.hints.some((h) => /raise tripod/i.test(h)),
      `Expected raise tripod hint, got: ${result.hints.join('; ')}`,
    );
  });

  it('flags a camera positioned too close to the baseline with a move-back hint', () => {
    const tooClosePins = STANDARD_COURT_CORNERS.map((pt) =>
      projectGround(pt, [0, -4.5, 7.0], [0, 20, 0], 360),
    ) as QuadPoints;

    const result = evaluateCameraPlacement(tooClosePins, { width: 640, height: 380 });
    assert.notEqual(result.quality, 'green');
    assert.ok(
      result.hints.some((h) => /further back/i.test(h)),
      `Expected move back hint, got: ${result.hints.join('; ')}`,
    );
  });

  it('flags crossed/non-convex corner pins as Red with zero conditioning score', () => {
    const crossed: QuadPoints = [
      { x: 200, y: 80 },
      { x: 440, y: 80 },
      { x: 120, y: 320 }, // Swapped NR and NL
      { x: 520, y: 320 },
    ];
    const result = evaluateCameraPlacement(crossed, { width: 640, height: 380 });
    assert.equal(result.quality, 'red');
    assert.equal(result.conditioningScore, 0);
  });
});
