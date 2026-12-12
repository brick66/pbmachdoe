import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  STANDARD_COURT_CORNERS,
  computeHomography,
  courtToPixel,
  pixelToCourt,
  type Point2D,
  type QuadPoints,
} from './homography.ts';

/**
 * Simple pinhole camera projecting 3D court ground points (X, Y, 0) into pixel (u, v)
 * to generate realistic perspective test quads with exact ground truth.
 */
function projectGroundPoint(
  courtPt: Point2D,
  cam: {
    pos: [number, number, number];
    lookAt: [number, number, number];
    focalPx: number;
    cx: number;
    cy: number;
  },
): Point2D {
  const [cx3, cy3, cz3] = cam.pos;
  const [lx, ly, lz] = cam.lookAt;

  // Forward unit vector
  let fx = lx - cx3;
  let fy = ly - cy3;
  let fz = lz - cz3;
  const fLen = Math.hypot(fx, fy, fz);
  fx /= fLen;
  fy /= fLen;
  fz /= fLen;

  // Right = forward x worldUp(0, 0, 1)
  let rx = fy;
  let ry = -fx;
  let rz = 0;
  const rLen = Math.hypot(rx, ry, rz);
  rx /= rLen;
  ry /= rLen;

  // Camera up = right x forward
  const ux = ry * fz - rz * fy;
  const uy = rz * fx - rx * fz;
  const uz = rx * fy - ry * fx;

  const dx = courtPt.x - cx3;
  const dy = courtPt.y - cy3;
  const dz = 0 - cz3;

  const xCam = dx * rx + dy * ry + dz * rz;
  const yCam = dx * ux + dy * uy + dz * uz;
  const zCam = dx * fx + dy * fy + dz * fz;

  return {
    x: cam.cx + (cam.focalPx * xCam) / zCam,
    y: cam.cy - (cam.focalPx * yCam) / zCam,
  };
}

describe('3x3 Homography Solver (20x44 ft pickleball court)', () => {
  it('maps standard 4 court corners and achieves < 0.01 ft round-trip error across the entire court', () => {
    const cam = {
      pos: [0, -10, 7.5] as [number, number, number],
      lookAt: [0, 22, 0] as [number, number, number],
      focalPx: 620,
      cx: 640,
      cy: 360,
    };

    const pixelCorners = STANDARD_COURT_CORNERS.map((pt) =>
      projectGroundPoint(pt, cam),
    ) as QuadPoints;

    const H = computeHomography(pixelCorners);

    // 1. Exact corner mapping
    for (let i = 0; i < 4; i++) {
      const recovered = pixelToCourt(pixelCorners[i], H);
      const errFt = Math.hypot(
        recovered.x - STANDARD_COURT_CORNERS[i].x,
        recovered.y - STANDARD_COURT_CORNERS[i].y,
      );
      assert.ok(
        errFt < 0.001,
        `Corner ${i} error ${errFt} ft exceeded threshold`,
      );
    }

    // 2. Dense grid check across 20x44 ft court (ground truth + round-trip)
    let maxCourtErrorFt = 0;
    let maxRoundTripErrorFt = 0;

    for (let x = -10; x <= 10; x += 2) {
      for (let y = 0; y <= 44; y += 2) {
        const trueCourt = { x, y };
        const truePixel = projectGroundPoint(trueCourt, cam);

        const mappedCourt = pixelToCourt(truePixel, H);
        const courtErr = Math.hypot(
          mappedCourt.x - trueCourt.x,
          mappedCourt.y - trueCourt.y,
        );
        maxCourtErrorFt = Math.max(maxCourtErrorFt, courtErr);

        const backToPixel = courtToPixel(mappedCourt, H);
        const backToCourt = pixelToCourt(backToPixel, H);
        const rtErr = Math.hypot(
          backToCourt.x - trueCourt.x,
          backToCourt.y - trueCourt.y,
        );
        maxRoundTripErrorFt = Math.max(maxRoundTripErrorFt, rtErr);
      }
    }

    assert.ok(
      maxCourtErrorFt < 0.01,
      `Max perspective projection error ${maxCourtErrorFt} ft >= 0.01 ft`,
    );
    assert.ok(
      maxRoundTripErrorFt < 0.01,
      `Max round-trip error ${maxRoundTripErrorFt} ft >= 0.01 ft`,
    );
  });

  it('handles off-center oblique sideline camera angle with < 0.01 ft error', () => {
    const cam = {
      pos: [14, -6, 9] as [number, number, number],
      lookAt: [-1, 24, 0] as [number, number, number],
      focalPx: 540,
      cx: 640,
      cy: 360,
    };

    const pixelCorners = STANDARD_COURT_CORNERS.map((pt) =>
      projectGroundPoint(pt, cam),
    ) as QuadPoints;
    const H = computeHomography(pixelCorners);

    const testPoints: Point2D[] = [
      { x: 0, y: 22 }, // Net center
      { x: -10, y: 29 }, // Far NVZ left
      { x: 10, y: 15 }, // Near NVZ right
      { x: 4.5, y: 37.2 }, // Arbitrary deep target
      { x: -6.2, y: 25.8 }, // Kitchen target
    ];

    for (const pt of testPoints) {
      const px = courtToPixel(pt, H);
      const truePx = projectGroundPoint(pt, cam);
      assert.ok(
        Math.hypot(px.x - truePx.x, px.y - truePx.y) < 1e-4,
        'Projected pixel should match ground truth',
      );

      const rt = pixelToCourt(px, H);
      const errFt = Math.hypot(rt.x - pt.x, rt.y - pt.y);
      assert.ok(errFt < 0.01, `Round-trip error ${errFt} ft >= 0.01 ft`);
    }
  });

  it('rejects degenerate collinear corner points', () => {
    const collinear: QuadPoints = [
      { x: 0, y: 0 },
      { x: 100, y: 100 },
      { x: 200, y: 200 },
      { x: 300, y: 300 },
    ];
    assert.throws(() => computeHomography(collinear), /collinear|degenerate|singular/i);
  });
});
