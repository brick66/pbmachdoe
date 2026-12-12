import {
  pixelToCourt,
  type HomographyModel,
  type Point2D,
} from './homography.ts';

export interface HsvThresholdConfig {
  /** Minimum hue in degrees [0..360] (optic yellow/green default: 42). */
  hMin: number;
  /** Maximum hue in degrees [0..360] (optic yellow/green default: 108). */
  hMax: number;
  /** Minimum saturation [0..1]. */
  sMin: number;
  /** Minimum brightness value [0..1]. */
  vMin: number;
  /** Minimum mean RGB delta against previous frame [0..255]. */
  diffThreshold: number;
  /** Minimum cluster pixel count to count as a ball. */
  minBlobPixels: number;
  /** Maximum cluster pixel count (rejects global lighting flashes). */
  maxBlobPixels: number;
}

export const DEFAULT_HSV_CONFIG: HsvThresholdConfig = {
  hMin: 42,
  hMax: 108,
  sMin: 0.35,
  vMin: 0.35,
  diffThreshold: 18,
  minBlobPixels: 5,
  maxBlobPixels: 2500,
};

export interface ImageDataLike {
  width: number;
  height: number;
  data: Uint8ClampedArray;
}

export interface CentroidDetection {
  u: number;
  v: number;
  pixelCount: number;
  confidence: number;
}

export interface TrackSample {
  u: number;
  v: number;
  tMs: number;
  pixelCount: number;
}

export interface BounceEvent {
  actualX: number;
  actualY: number;
  pixel: Point2D;
  timestampMs: number;
  /** Vertical velocity just before bounce (px/s, positive = downward). */
  dvBefore: number;
  /** Vertical velocity just after bounce (px/s, negative = upward). */
  dvAfter: number;
  source: 'auto' | 'manual';
}

export interface BounceDetectorOptions {
  hsv?: Partial<HsvThresholdConfig>;
  /** Max width for offscreen canvas analysis (default 360px for fast 60fps). */
  analysisWidth?: number;
  /** Minimum downward velocity (px/s, +v down) before bounce. */
  minDownwardPxPerSec?: number;
  /** Minimum upward velocity magnitude (px/s, -v up) after bounce. */
  minUpwardPxPerSec?: number;
  /** Cooldown between consecutive bounce detections (ms). */
  cooldownMs?: number;
  /** Max gap between tracked centroids before resetting the track (ms). */
  maxTrackGapMs?: number;
}

export function rgbToHsv(
  r255: number,
  g255: number,
  b255: number,
): { h: number; s: number; v: number } {
  const r = r255 / 255;
  const g = g255 / 255;
  const b = b255 / 255;

  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  const delta = max - min;

  let h = 0;
  if (delta > 1e-6) {
    if (max === r) {
      h = 60 * (((g - b) / delta) % 6);
    } else if (max === g) {
      h = 60 * ((b - r) / delta + 2);
    } else {
      h = 60 * ((r - g) / delta + 4);
    }
    if (h < 0) h += 360;
  }

  const s = max > 1e-6 ? delta / max : 0;
  return { h, s, v: max };
}

function isHueInRange(h: number, hMin: number, hMax: number): boolean {
  if (hMin <= hMax) {
    return h >= hMin && h <= hMax;
  }
  // Support wrap-around hue ranges if ever configured
  return h >= hMin || h <= hMax;
}

/**
 * Performs frame differencing + configurable HSV yellow/green thresholding
 * and returns the dense-cluster ball centroid in the provided image's pixel space.
 */
export function detectBallCentroid(
  current: ImageDataLike,
  previous: ImageDataLike | null,
  overrides: Partial<HsvThresholdConfig> = {},
): CentroidDetection | null {
  const cfg: HsvThresholdConfig = { ...DEFAULT_HSV_CONFIG, ...overrides };
  const { width, height, data } = current;
  const prevData =
    previous && previous.width === width && previous.height === height
      ? previous.data
      : null;

  const cellSize = 16;
  const cols = Math.ceil(width / cellSize);
  const rows = Math.ceil(height / cellSize);
  const cellCounts = new Uint16Array(cols * rows);

  // Store matching pixel coords in compact flat arrays
  const matchX: number[] = [];
  const matchY: number[] = [];
  const matchW: number[] = [];

  const diffThresh3 = cfg.diffThreshold * 3;

  for (let y = 0; y < height; y++) {
    const rowOffset = y * width * 4;
    const cellRow = (y >> 4) * cols;
    for (let x = 0; x < width; x++) {
      const i = rowOffset + (x << 2);
      const r = data[i];
      const g = data[i + 1];
      const b = data[i + 2];

      if (prevData) {
        const diffSum =
          Math.abs(r - prevData[i]) +
          Math.abs(g - prevData[i + 1]) +
          Math.abs(b - prevData[i + 2]);
        if (diffSum < diffThresh3) {
          continue;
        }
      }

      // Fast pre-reject before HSV conversion: yellow/green always has strong G or R
      if (g < 65 && r < 65) {
        continue;
      }

      const hsv = rgbToHsv(r, g, b);
      if (
        hsv.s < cfg.sMin ||
        hsv.v < cfg.vMin ||
        !isHueInRange(hsv.h, cfg.hMin, cfg.hMax)
      ) {
        continue;
      }

      const cellIdx = cellRow + (x >> 4);
      cellCounts[cellIdx]++;
      matchX.push(x);
      matchY.push(y);
      matchW.push(hsv.s * hsv.v);
    }
  }

  if (matchX.length < cfg.minBlobPixels || matchX.length > cfg.maxBlobPixels) {
    return null;
  }

  // Locate densest 16x16 cell so scattered specular glare does not skew the ball centroid
  let peakCell = -1;
  let peakCount = 0;
  for (let c = 0; c < cellCounts.length; c++) {
    if (cellCounts[c] > peakCount) {
      peakCount = cellCounts[c];
      peakCell = c;
    }
  }
  if (peakCell < 0 || peakCount === 0) {
    return null;
  }

  const peakCx = peakCell % cols;
  const peakCy = Math.floor(peakCell / cols);

  let sumX = 0;
  let sumY = 0;
  let sumW = 0;
  let clusterCount = 0;

  for (let k = 0; k < matchX.length; k++) {
    const cx = matchX[k] >> 4;
    const cy = matchY[k] >> 4;
    if (Math.abs(cx - peakCx) <= 1 && Math.abs(cy - peakCy) <= 1) {
      const w = matchW[k];
      sumX += matchX[k] * w;
      sumY += matchY[k] * w;
      sumW += w;
      clusterCount++;
    }
  }

  if (clusterCount < cfg.minBlobPixels || sumW <= 0) {
    return null;
  }

  const seedU = sumX / sumW;
  const seedV = sumY / sumW;

  // Pass 2: Diff-seeded full-blob HSV centroid refinement.
  // At 60 fps a ball overlaps its own previous-frame position, so frame differencing
  // alone only sees the leading crescent. Once motion locates the ball, re-centering
  // over all HSV-matching pixels in a tight local window recovers the true ball center.
  if (prevData) {
    const searchRadius = 14;
    const r2 = searchRadius * searchRadius;
    const minX = Math.max(0, Math.floor(seedU - searchRadius));
    const maxX = Math.min(width - 1, Math.ceil(seedU + searchRadius));
    const minY = Math.max(0, Math.floor(seedV - searchRadius));
    const maxY = Math.min(height - 1, Math.ceil(seedV + searchRadius));

    let refX = 0;
    let refY = 0;
    let refW = 0;
    let refCount = 0;

    for (let y = minY; y <= maxY; y++) {
      const dy = y - seedV;
      const rowOffset = y * width * 4;
      for (let x = minX; x <= maxX; x++) {
        const dx = x - seedU;
        if (dx * dx + dy * dy > r2) continue;

        const i = rowOffset + (x << 2);
        const r = data[i];
        const g = data[i + 1];
        const b = data[i + 2];
        if (g < 65 && r < 65) continue;

        const hsv = rgbToHsv(r, g, b);
        if (
          hsv.s < cfg.sMin ||
          hsv.v < cfg.vMin ||
          !isHueInRange(hsv.h, cfg.hMin, cfg.hMax)
        ) {
          continue;
        }

        const w = hsv.s * hsv.v;
        refX += x * w;
        refY += y * w;
        refW += w;
        refCount++;
      }
    }

    if (refCount >= cfg.minBlobPixels && refW > 0) {
      return {
        u: refX / refW,
        v: refY / refW,
        pixelCount: refCount,
        confidence: Math.min(1, refCount / Math.max(cfg.minBlobPixels * 4, 24)),
      };
    }
  }

  return {
    u: seedU,
    v: seedV,
    pixelCount: clusterCount,
    confidence: Math.min(1, clusterCount / Math.max(cfg.minBlobPixels * 4, 24)),
  };
}

export class BounceDetector {
  private config: HsvThresholdConfig;
  private homography: HomographyModel | null = null;
  private readonly analysisWidth: number;
  private readonly minDownwardPxPerSec: number;
  private readonly minUpwardPxPerSec: number;
  private readonly cooldownMs: number;
  private readonly maxTrackGapMs: number;

  private offscreenCanvas: HTMLCanvasElement | null = null;
  private offscreenCtx: CanvasRenderingContext2D | null = null;
  private prevFrame: ImageDataLike | null = null;

  private track: TrackSample[] = [];
  private lastBounceMs = -Infinity;
  private lastCentroid: TrackSample | null = null;

  constructor(options: BounceDetectorOptions = {}) {
    this.config = { ...DEFAULT_HSV_CONFIG, ...(options.hsv ?? {}) };
    this.analysisWidth = options.analysisWidth ?? 360;
    this.minDownwardPxPerSec = options.minDownwardPxPerSec ?? 35;
    this.minUpwardPxPerSec = options.minUpwardPxPerSec ?? 25;
    this.cooldownMs = options.cooldownMs ?? 350;
    this.maxTrackGapMs = options.maxTrackGapMs ?? 200;
  }

  setHomography(homography: HomographyModel | null): void {
    this.homography = homography;
  }

  setConfig(partial: Partial<HsvThresholdConfig>): void {
    this.config = { ...this.config, ...partial };
  }

  getConfig(): HsvThresholdConfig {
    return { ...this.config };
  }

  getTrack(): readonly TrackSample[] {
    return this.track;
  }

  getLatestCentroid(): TrackSample | null {
    return this.lastCentroid;
  }

  reset(): void {
    this.prevFrame = null;
    this.track = [];
    this.lastCentroid = null;
  }

  resetTrack(): void {
    this.track = [];
    this.lastCentroid = null;
  }

  /**
   * Processes a live <video> or simulated <canvas> frame on an offscreen canvas
   * and maps detected centroids & bounces into the display/source pixel coordinates.
   */
  processSource(
    source: HTMLVideoElement | HTMLCanvasElement,
    displayWidth: number,
    displayHeight: number,
    timestampMs: number = performance.now(),
  ): { centroid: TrackSample | null; bounce: BounceEvent | null } {
    if (displayWidth <= 0 || displayHeight <= 0) {
      return { centroid: null, bounce: null };
    }

    const scale = Math.min(1, this.analysisWidth / displayWidth);
    const w = Math.max(32, Math.round(displayWidth * scale));
    const h = Math.max(32, Math.round(displayHeight * scale));

    if (!this.offscreenCanvas) {
      this.offscreenCanvas = document.createElement('canvas');
      this.offscreenCtx = this.offscreenCanvas.getContext('2d', {
        willReadFrequently: true,
      });
    }

    if (!this.offscreenCtx) {
      return { centroid: null, bounce: null };
    }

    if (this.offscreenCanvas.width !== w || this.offscreenCanvas.height !== h) {
      this.offscreenCanvas.width = w;
      this.offscreenCanvas.height = h;
      this.prevFrame = null;
    }

    this.offscreenCtx.drawImage(source, 0, 0, w, h);
    const img = this.offscreenCtx.getImageData(0, 0, w, h);

    return this.processImageData(
      { width: w, height: h, data: img.data },
      timestampMs,
      displayWidth / w,
      displayHeight / h,
    );
  }

  /**
   * Pure ImageData entry point (usable in both browser and headless Node unit tests).
   */
  processImageData(
    frame: ImageDataLike,
    timestampMs: number,
    scaleX = 1,
    scaleY = 1,
  ): { centroid: TrackSample | null; bounce: BounceEvent | null } {
    const det = detectBallCentroid(frame, this.prevFrame, this.config);

    // Copy frame buffer for next frame diff
    this.prevFrame = {
      width: frame.width,
      height: frame.height,
      data: new Uint8ClampedArray(frame.data),
    };

    if (!det) {
      this.lastCentroid = null;
      return { centroid: null, bounce: null };
    }

    const u = det.u * scaleX;
    const v = det.v * scaleY;
    const sample: TrackSample = {
      u,
      v,
      tMs: timestampMs,
      pixelCount: det.pixelCount,
    };
    this.lastCentroid = sample;

    const bounce = this.ingestCentroid(sample);
    return { centroid: sample, bounce };
  }

  /**
   * Tracks vertical pixel velocity dv/dt (positive = downward, negative = upward)
   * and triggers a BounceEvent when dv/dt flips from downward to upward.
   */
  ingestCentroid(sample: TrackSample): BounceEvent | null {
    const prev = this.track[this.track.length - 1];
    if (prev && sample.tMs - prev.tMs > this.maxTrackGapMs) {
      this.track = [];
    }
    if (prev && sample.tMs <= prev.tMs) {
      return null;
    }

    this.track.push(sample);
    if (this.track.length > 36) {
      this.track.shift();
    }

    if (this.track.length < 3) {
      return null;
    }

    if (sample.tMs - this.lastBounceMs < this.cooldownMs) {
      return null;
    }

    const n = this.track.length;
    const p0 = this.track[n - 3];
    const p1 = this.track[n - 2]; // Candidate local maximum of v (lowest point on screen)
    const p2 = this.track[n - 1];

    const dt1 = (p1.tMs - p0.tMs) / 1000;
    const dt2 = (p2.tMs - p1.tMs) / 1000;
    if (dt1 <= 0 || dt2 <= 0) {
      return null;
    }

    const dvBefore = (p1.v - p0.v) / dt1; // > 0 means moving downward (+v)
    const dvAfter = (p2.v - p1.v) / dt2; // < 0 means moving upward (-v)

    if (
      dvBefore >= this.minDownwardPxPerSec &&
      dvAfter <= -this.minUpwardPxPerSec
    ) {
      // Sub-frame quadratic vertex refinement around p1 for exact bounce pixel
      const denom = p0.v - 2 * p1.v + p2.v;
      let uBounce = p1.u;
      let vBounce = p1.v;
      let tBounce = p1.tMs;

      if (Math.abs(denom) > 1e-6) {
        const delta = Math.max(
          -0.5,
          Math.min(0.5, (0.5 * (p0.v - p2.v)) / denom),
        );
        if (delta >= 0) {
          uBounce = p1.u + delta * (p2.u - p1.u);
          tBounce = p1.tMs + delta * (p2.tMs - p1.tMs);
        } else {
          uBounce = p1.u + delta * (p1.u - p0.u);
          tBounce = p1.tMs + delta * (p1.tMs - p0.tMs);
        }
        vBounce =
          p1.v -
          0.125 * ((p2.v - p0.v) * (p2.v - p0.v)) / denom;
      }

      this.lastBounceMs = tBounce;
      return this.buildBounceEvent(
        { x: uBounce, y: vBounce },
        tBounce,
        dvBefore,
        dvAfter,
        'auto',
      );
    }

    return null;
  }

  /**
   * Manual Tap Override: maps a user-tapped pixel coordinate directly to (actualX, actualY).
   */
  recordManualBounce(
    pixel: Point2D,
    timestampMs: number = performance.now(),
  ): BounceEvent | null {
    return this.buildBounceEvent(pixel, timestampMs, 0, 0, 'manual');
  }

  private buildBounceEvent(
    pixel: Point2D,
    timestampMs: number,
    dvBefore: number,
    dvAfter: number,
    source: 'auto' | 'manual',
  ): BounceEvent | null {
    if (!this.homography) {
      return null;
    }

    const court = pixelToCourt(pixel, this.homography);
    return {
      actualX: court.x,
      actualY: court.y,
      pixel,
      timestampMs,
      dvBefore,
      dvAfter,
      source,
    };
  }
}
