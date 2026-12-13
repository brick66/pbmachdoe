import {
  STANDARD_COURT_CORNERS,
  computeHomography,
  courtToPixel,
  pixelToCourt,
  type HomographyModel,
  type Point2D,
  type QuadPoints,
} from './homography.ts';

export type SetupQualityLevel = 'green' | 'yellow' | 'red';

export interface PlacementAssessment {
  quality: SetupQualityLevel;
  badgeLabel: 'Optimal' | 'Fair' | 'Poor';
  /** Raw pixels per foot along the far baseline (Y = 44 ft) on the current canvas. */
  farBaselinePxPerFt: number;
  /** Raw pixels per foot along the near baseline (Y = 0 ft) on the current canvas. */
  nearBaselinePxPerFt: number;
  /** Far-baseline pixels per foot scaled to a 1280px reference camera width. */
  farBaselineHdPxPerFt: number;
  /** Near/far baseline width ratio (higher = steeper foreshortening / lower tripod). */
  foreshorteningRatio: number;
  /** Feet of depth (Y) uncertainty per 1 px vertical error at the far baseline. */
  farDepthFtPerPx: number;
  /** Local Jacobian anisotropy (sigma_max / sigma_min) at the far baseline. */
  jacobianConditionNumber: number;
  /** 0..100 conditioning & setup quality score (higher is better). */
  conditioningScore: number;
  /** Concrete physical setup hints (e.g., "Raise tripod ~2 ft", "Move 4 ft further back"). */
  hints: string[];
}

export interface FrameDimensions {
  width: number;
  height: number;
}

const COURT_WIDTH_FT = 20;

function dist(a: Point2D, b: Point2D): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function isConvexClockwiseQuad(pins: QuadPoints): boolean {
  let sign = 0;
  for (let i = 0; i < 4; i++) {
    const a = pins[i];
    const b = pins[(i + 1) % 4];
    const c = pins[(i + 2) % 4];
    const cross = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
    if (Math.abs(cross) < 1e-6) return false;
    const s = Math.sign(cross);
    if (sign === 0) sign = s;
    else if (s !== sign) return false;
  }
  return true;
}

/**
 * Computes the 2x2 Jacobian d(X, Y)/d(u, v) at a given court point and returns
 * its singular values (sigmaMax, sigmaMin) and depth sensitivity (dY/dv).
 */
function evaluateLocalJacobian(
  courtPt: Point2D,
  H: HomographyModel,
): { sigmaMax: number; sigmaMin: number; depthFtPerPx: number } {
  const px = courtToPixel(courtPt, H);
  const eps = 0.5;

  const cxPlus = pixelToCourt({ x: px.x + eps, y: px.y }, H);
  const cxMinus = pixelToCourt({ x: px.x - eps, y: px.y }, H);
  const cyPlus = pixelToCourt({ x: px.x, y: px.y + eps }, H);
  const cyMinus = pixelToCourt({ x: px.x, y: px.y - eps }, H);

  const j00 = (cxPlus.x - cxMinus.x) / (2 * eps); // dX/du
  const j01 = (cyPlus.x - cyMinus.x) / (2 * eps); // dX/dv
  const j10 = (cxPlus.y - cxMinus.y) / (2 * eps); // dY/du
  const j11 = (cyPlus.y - cyMinus.y) / (2 * eps); // dY/dv

  // Singular values of 2x2 matrix J via eigenvalues of J^T J
  const a = j00 * j00 + j10 * j10;
  const b = j00 * j01 + j10 * j11;
  const d = j01 * j01 + j11 * j11;

  const trace = a + d;
  const diff = a - d;
  const disc = Math.sqrt(Math.max(0, diff * diff + 4 * b * b));
  const lam1 = Math.max(0, 0.5 * (trace + disc));
  const lam2 = Math.max(1e-12, 0.5 * (trace - disc));

  return {
    sigmaMax: Math.sqrt(lam1),
    sigmaMin: Math.sqrt(lam2),
    depthFtPerPx: Math.hypot(j10, j11),
  };
}

/**
 * Evaluates camera placement geometry from the 4 court calibration pins:
 * computes pixels-per-foot at the far baseline, homography Jacobian conditioning,
 * Setup Quality Badge (Green/Yellow/Red), and concrete physical setup hints.
 */
export function evaluateCameraPlacement(
  pixelCorners: QuadPoints,
  frameSize: FrameDimensions = { width: 640, height: 380 },
  existingHomography?: HomographyModel | null,
): PlacementAssessment {
  const [fl, fr, nr, nl] = pixelCorners;
  const farWidthPx = dist(fl, fr);
  const nearWidthPx = dist(nl, nr);
  const leftSidePx = dist(fl, nl);
  const rightSidePx = dist(fr, nr);

  const farBaselinePxPerFt = farWidthPx / COURT_WIDTH_FT;
  const nearBaselinePxPerFt = nearWidthPx / COURT_WIDTH_FT;
  const hdScale = 1280 / Math.max(frameSize.width, 1);
  const farBaselineHdPxPerFt = farBaselinePxPerFt * hdScale;
  const foreshorteningRatio =
    nearBaselinePxPerFt / Math.max(farBaselinePxPerFt, 0.01);

  if (!isConvexClockwiseQuad(pixelCorners)) {
    return {
      quality: 'red',
      badgeLabel: 'Poor',
      farBaselinePxPerFt,
      nearBaselinePxPerFt,
      farBaselineHdPxPerFt,
      foreshorteningRatio,
      farDepthFtPerPx: Infinity,
      jacobianConditionNumber: Infinity,
      conditioningScore: 0,
      hints: ['Corner pins are crossed or degenerate — re-align FL, FR, NR, NL'],
    };
  }

  let H: HomographyModel;
  try {
    H =
      existingHomography ??
      computeHomography(pixelCorners, STANDARD_COURT_CORNERS);
  } catch {
    return {
      quality: 'red',
      badgeLabel: 'Poor',
      farBaselinePxPerFt,
      nearBaselinePxPerFt,
      farBaselineHdPxPerFt,
      foreshorteningRatio,
      farDepthFtPerPx: Infinity,
      jacobianConditionNumber: Infinity,
      conditioningScore: 0,
      hints: ['Homography failed — adjust 4 corner pins onto court corners'],
    };
  }

  const farJac = evaluateLocalJacobian({ x: 0, y: 44 }, H);
  const centerJac = evaluateLocalJacobian({ x: 0, y: 22 }, H);

  const jacobianConditionNumber = farJac.sigmaMax / Math.max(farJac.sigmaMin, 1e-6);
  // Normalize depth sensitivity to 1280px reference width so canvas size does not distort score
  const farDepthFtPerHdPx = farJac.depthFtPerPx / hdScale;
  const farToCenterScale =
    farJac.sigmaMax / Math.max(centerJac.sigmaMax, 1e-6);

  // Conditioning score (0..100): rewards high far-baseline px/ft, low anisotropy, and balanced scale
  const resScore = Math.min(1, farBaselineHdPxPerFt / 12) * 35;
  const anisoPenalty = Math.max(0, (jacobianConditionNumber - 4.5) * 4.2);
  const anisoScore = Math.max(0, 40 - anisoPenalty);
  const depthPenalty = Math.max(0, (farDepthFtPerHdPx - 0.35) * 35);
  const depthScore = Math.max(0, 25 - depthPenalty);
  const scalePenalty = Math.max(0, (farToCenterScale - 2.6) * 8);

  const conditioningScore = Math.round(
    Math.max(0, Math.min(100, resScore + anisoScore + depthScore - scalePenalty)),
  );

  const hints: string[] = [];

  // Check if near corners are cramped against left/right/bottom edges (camera too close)
  const edgeMarginX = frameSize.width * 0.05;
  const nearCramped =
    nl.x < edgeMarginX ||
    nr.x > frameSize.width - edgeMarginX ||
    nearWidthPx > frameSize.width * 0.92;

  if (nearCramped || foreshorteningRatio > 5.8) {
    hints.push('Move 4 ft further back');
  }

  // Check tripod height via far-baseline Jacobian anisotropy & vertical compression
  if (jacobianConditionNumber > 11 || farDepthFtPerHdPx > 0.85) {
    hints.push('Raise tripod ~3 ft');
  } else if (jacobianConditionNumber > 7.5 || farDepthFtPerHdPx > 0.55) {
    hints.push('Raise tripod ~2 ft');
  }

  // Check far baseline resolution
  if (farBaselineHdPxPerFt < 6.5) {
    hints.push('Far baseline too small — zoom in slightly or move closer');
  }

  // Check lateral centering symmetry
  const sideRatio =
    Math.max(leftSidePx, rightSidePx) / Math.max(Math.min(leftSidePx, rightSidePx), 1);
  if (sideRatio > 1.32) {
    hints.push('Center camera closer to court midline');
  }

  let quality: SetupQualityLevel;
  let badgeLabel: PlacementAssessment['badgeLabel'];

  if (
    conditioningScore >= 70 &&
    farBaselineHdPxPerFt >= 9.5 &&
    hints.length === 0
  ) {
    quality = 'green';
    badgeLabel = 'Optimal';
    hints.push('Angle optimal');
  } else if (conditioningScore >= 42 && farBaselineHdPxPerFt >= 6.0) {
    quality = 'yellow';
    badgeLabel = 'Fair';
    if (hints.length === 0) {
      hints.push('Raise tripod ~1–2 ft for tighter far-baseline precision');
    }
  } else {
    quality = 'red';
    badgeLabel = 'Poor';
    if (hints.length === 0) {
      hints.push('Raise tripod ~2 ft and move 4 ft further back');
    }
  }

  return {
    quality,
    badgeLabel,
    farBaselinePxPerFt,
    nearBaselinePxPerFt,
    farBaselineHdPxPerFt,
    foreshorteningRatio,
    farDepthFtPerPx: farJac.depthFtPerPx,
    jacobianConditionNumber,
    conditioningScore,
    hints,
  };
}
