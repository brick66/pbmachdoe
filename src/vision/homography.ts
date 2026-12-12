export interface Point2D {
  x: number;
  y: number;
}

/** Row-major 3x3 projective homography matrix. */
export type Matrix3x3 = [
  number,
  number,
  number,
  number,
  number,
  number,
  number,
  number,
  number,
];

export type QuadPoints = [Point2D, Point2D, Point2D, Point2D];

export interface HomographyModel {
  /** Maps image pixel (u, v) -> court (X, Y) in feet. */
  pixelToCourtMatrix: Matrix3x3;
  /** Maps court (X, Y) in feet -> image pixel (u, v). */
  courtToPixelMatrix: Matrix3x3;
  pixelCorners: QuadPoints;
  courtCorners: QuadPoints;
}

/**
 * Standard 20x44 ft pickleball court corners in clockwise order from top-left
 * when viewing down-court from behind the near baseline (Y = 0) toward the far baseline (Y = 44):
 * [Far-Left (-10, 44), Far-Right (10, 44), Near-Right (10, 0), Near-Left (-10, 0)]
 */
export const STANDARD_COURT_CORNERS: QuadPoints = [
  { x: -10, y: 44 },
  { x: 10, y: 44 },
  { x: 10, y: 0 },
  { x: -10, y: 0 },
];

export const CORNER_LABELS = [
  'Far-Left (-10, 44)',
  'Far-Right (10, 44)',
  'Near-Right (10, 0)',
  'Near-Left (-10, 0)',
] as const;

function multiply3x3(a: Matrix3x3, b: Matrix3x3): Matrix3x3 {
  return [
    a[0] * b[0] + a[1] * b[3] + a[2] * b[6],
    a[0] * b[1] + a[1] * b[4] + a[2] * b[7],
    a[0] * b[2] + a[1] * b[5] + a[2] * b[8],

    a[3] * b[0] + a[4] * b[3] + a[5] * b[6],
    a[3] * b[1] + a[4] * b[4] + a[5] * b[7],
    a[3] * b[2] + a[4] * b[5] + a[5] * b[8],

    a[6] * b[0] + a[7] * b[3] + a[8] * b[6],
    a[6] * b[1] + a[7] * b[4] + a[8] * b[7],
    a[6] * b[2] + a[7] * b[5] + a[8] * b[8],
  ];
}

export function invertMatrix3x3(m: Matrix3x3): Matrix3x3 {
  const [a, b, c, d, e, f, g, h, i] = m;

  const c00 = e * i - f * h;
  const c01 = -(d * i - f * g);
  const c02 = d * h - e * g;

  const c10 = -(b * i - c * h);
  const c11 = a * i - c * g;
  const c12 = -(a * h - b * g);

  const c20 = b * f - c * e;
  const c21 = -(a * f - c * d);
  const c22 = a * e - b * d;

  const det = a * c00 + b * c01 + c * c02;
  if (!Number.isFinite(det) || Math.abs(det) < 1e-12) {
    throw new Error('Homography matrix is singular or degenerate.');
  }

  const invDet = 1 / det;
  // Transpose of cofactor matrix divided by determinant
  return [
    c00 * invDet,
    c10 * invDet,
    c20 * invDet,
    c01 * invDet,
    c11 * invDet,
    c21 * invDet,
    c02 * invDet,
    c12 * invDet,
    c22 * invDet,
  ];
}

function normalizePoints(points: QuadPoints): {
  normalized: QuadPoints;
  T: Matrix3x3;
} {
  let meanX = 0;
  let meanY = 0;
  for (const p of points) {
    meanX += p.x;
    meanY += p.y;
  }
  meanX /= 4;
  meanY /= 4;

  let meanDist = 0;
  for (const p of points) {
    meanDist += Math.hypot(p.x - meanX, p.y - meanY);
  }
  meanDist /= 4;

  if (!Number.isFinite(meanDist) || meanDist < 1e-9) {
    throw new Error('Corner points are collapsed or non-finite.');
  }

  const scale = Math.SQRT2 / meanDist;
  const T: Matrix3x3 = [
    scale,
    0,
    -scale * meanX,
    0,
    scale,
    -scale * meanY,
    0,
    0,
    1,
  ];

  const normalized = points.map((p) => ({
    x: (p.x - meanX) * scale,
    y: (p.y - meanY) * scale,
  })) as QuadPoints;

  return { normalized, T };
}

function solveLinearSystem8x8(A: number[][], b: number[]): number[] {
  const n = 8;
  const M = A.map((row, idx) => [...row, b[idx]]);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxAbs = Math.abs(M[col][col]);
    for (let row = col + 1; row < n; row++) {
      const candidate = Math.abs(M[row][col]);
      if (candidate > maxAbs) {
        maxAbs = candidate;
        pivotRow = row;
      }
    }

    if (!Number.isFinite(maxAbs) || maxAbs < 1e-12) {
      throw new Error(
        'Cannot compute homography: corner points are collinear or degenerate.',
      );
    }

    if (pivotRow !== col) {
      const tmp = M[col];
      M[col] = M[pivotRow];
      M[pivotRow] = tmp;
    }

    const pivot = M[col][col];
    for (let j = col; j <= n; j++) {
      M[col][j] /= pivot;
    }

    for (let row = 0; row < n; row++) {
      if (row === col) continue;
      const factor = M[row][col];
      if (factor === 0) continue;
      for (let j = col; j <= n; j++) {
        M[row][j] -= factor * M[col][j];
      }
    }
  }

  return M.map((row) => row[n]);
}

function solveNormalizedHomography(
  src: QuadPoints,
  dst: QuadPoints,
): Matrix3x3 {
  const { normalized: nSrc, T: tSrc } = normalizePoints(src);
  const { normalized: nDst, T: tDst } = normalizePoints(dst);

  const A: number[][] = [];
  const b: number[] = [];

  for (let i = 0; i < 4; i++) {
    const x = nSrc[i].x;
    const y = nSrc[i].y;
    const u = nDst[i].x;
    const v = nDst[i].y;

    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]);
    b.push(u);

    A.push([0, 0, 0, x, y, 1, -v * x, -v * y]);
    b.push(v);
  }

  const h = solveLinearSystem8x8(A, b);
  const Hnorm: Matrix3x3 = [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1];

  const tDstInv = invertMatrix3x3(tDst);
  const H = multiply3x3(tDstInv, multiply3x3(Hnorm, tSrc));

  // Normalize so H[8] === 1 when non-zero for clean conditioning
  if (Math.abs(H[8]) > 1e-12) {
    const inv = 1 / H[8];
    return H.map((v) => v * inv) as Matrix3x3;
  }
  return H;
}

export function applyHomography(pt: Point2D, matrix: Matrix3x3): Point2D {
  const w = matrix[6] * pt.x + matrix[7] * pt.y + matrix[8];
  if (!Number.isFinite(w) || Math.abs(w) < 1e-12) {
    throw new Error('Projective point lies on the vanishing line (w ≈ 0).');
  }
  return {
    x: (matrix[0] * pt.x + matrix[1] * pt.y + matrix[2]) / w,
    y: (matrix[3] * pt.x + matrix[4] * pt.y + matrix[5]) / w,
  };
}

/**
 * Computes the 3x3 projective homography between 4 image pixel corners and
 * 4 court-space corners (defaults to standard 20x44 ft pickleball court).
 */
export function computeHomography(
  pixelCorners: QuadPoints,
  courtCorners: QuadPoints = STANDARD_COURT_CORNERS,
): HomographyModel {
  const pixelToCourtMatrix = solveNormalizedHomography(
    pixelCorners,
    courtCorners,
  );
  const courtToPixelMatrix = invertMatrix3x3(pixelToCourtMatrix);

  return {
    pixelToCourtMatrix,
    courtToPixelMatrix,
    pixelCorners: pixelCorners.map((p) => ({ ...p })) as QuadPoints,
    courtCorners: courtCorners.map((p) => ({ ...p })) as QuadPoints,
  };
}

/**
 * Maps an image pixel coordinate (u, v) to pickleball court coordinates (X, Y) in feet.
 */
export function pixelToCourt(
  pixel: Point2D,
  homography: HomographyModel | Matrix3x3,
): Point2D {
  const m = Array.isArray(homography)
    ? homography
    : homography.pixelToCourtMatrix;
  return applyHomography(pixel, m);
}

/**
 * Maps a pickleball court coordinate (X, Y) in feet to image pixel coordinates (u, v).
 */
export function courtToPixel(
  court: Point2D,
  homography: HomographyModel | Matrix3x3,
): Point2D {
  const m = Array.isArray(homography)
    ? invertMatrix3x3(homography)
    : homography.courtToPixelMatrix;
  return applyHomography(court, m);
}
