import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  COURT_HALF_WIDTH_FT,
  COURT_LENGTH_FT,
  MACHINE_BALL_LEFT_OFFSET_FT,
  MACHINE_DEPTH_FT,
  MACHINE_FOOT_HEIGHT_FT,
  MACHINE_TOTAL_HEIGHT_FT,
  MACHINE_WIDTH_FT,
  NET_CENTER_HEIGHT_FT,
  NET_POST_HEIGHT_FT,
  NET_POST_X_FT,
  NET_Y_FT,
  NVZ_DEPTH_FT,
  getNetHeightAtX,
  type SimulatedShotResult,
} from '../sim/mockSpinshot';
import {
  BounceDetector,
  DEFAULT_HSV_CONFIG,
  type BounceEvent,
  type HsvThresholdConfig,
} from './bounceDetector';
import {
  CORNER_LABELS,
  STANDARD_COURT_CORNERS,
  computeHomography,
  courtToPixel,
  pixelToCourt,
  type HomographyModel,
  type Point2D,
  type QuadPoints,
} from './homography';
import { evaluateCameraPlacement } from './placementCoach';

export type CameraInteractionMode = 'calibrate' | 'target';

export interface CourtCameraViewProps {
  transportMode: 'simulator' | 'ble';
  latestShot: SimulatedShotResult | null;
  targetPoint: Point2D | null;
  onTargetChange: (target: Point2D) => void;
  lastBounce: BounceEvent | null;
  onBounceDetected: (bounce: BounceEvent) => void;
  onFireSimShot?: () => void;
}

const CANVAS_W = 640;
const CANVAS_H = 380;
const PIN_SHORT_LABELS = ['FL', 'FR', 'NR', 'NL'] as const;

interface PinholeCamera {
  pos: [number, number, number];
  lookAt: [number, number, number];
  focalPx: number;
  cx: number;
  cy: number;
}

const SIM_CAMERA: PinholeCamera = {
  pos: [0, -11.5, 8.6],
  lookAt: [0, 22, 0.2],
  focalPx: 350,
  cx: CANVAS_W / 2,
  cy: CANVAS_H / 2 + 12,
};

function project3D(
  x: number,
  y: number,
  z: number,
  cam: PinholeCamera = SIM_CAMERA,
): { x: number; y: number; depth: number } | null {
  const [cx3, cy3, cz3] = cam.pos;
  const [lx, ly, lz] = cam.lookAt;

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

  const dx = x - cx3;
  const dy = y - cy3;
  const dz = z - cz3;

  const xCam = dx * rx + dy * ry;
  const yCam = dx * ux + dy * uy + dz * uz;
  const zCam = dx * fx + dy * fy + dz * fz;

  if (zCam <= 0.25) return null;

  return {
    x: cam.cx + (cam.focalPx * xCam) / zCam,
    y: cam.cy - (cam.focalPx * yCam) / zCam,
    depth: zCam,
  };
}

function getSimCourtPixelCorners(): QuadPoints {
  return STANDARD_COURT_CORNERS.map((pt) => {
    const p = project3D(pt.x, pt.y, 0);
    return p ? { x: p.x, y: p.y } : { x: CANVAS_W / 2, y: CANVAS_H / 2 };
  }) as QuadPoints;
}

function getDefaultLivePins(): QuadPoints {
  return [
    { x: CANVAS_W * 0.31, y: CANVAS_H * 0.2 },
    { x: CANVAS_W * 0.69, y: CANVAS_H * 0.2 },
    { x: CANVAS_W * 0.87, y: CANVAS_H * 0.86 },
    { x: CANVAS_W * 0.13, y: CANVAS_H * 0.86 },
  ];
}

interface ActiveBallAnimation {
  shot: SimulatedShotResult;
  startTimeMs: number;
  dxNoise: number;
  dyNoise: number;
  endVx: number;
  endVy: number;
  endVz: number;
}

function sampleAnimatedBall(
  anim: ActiveBallAnimation,
  nowMs: number,
): { x: number; y: number; z: number } | null {
  const elapsedSec = (nowMs - anim.startTimeMs) / 1000;
  if (elapsedSec < 0) return null;

  const traj = anim.shot.trajectory;
  if (traj.length < 2) return null;

  const flightDuration = anim.shot.flightTimeSec;

  if (elapsedSec <= flightDuration) {
    // Interpolate along RK4 trajectory while smoothly blending in shot landing noise
    const fracTotal = flightDuration > 0 ? elapsedSec / flightDuration : 1;
    let idx = 0;
    while (idx < traj.length - 2 && traj[idx + 1].t < elapsedSec) {
      idx++;
    }
    const a = traj[idx];
    const b = traj[idx + 1];
    const span = Math.max(1e-5, b.t - a.t);
    const u = Math.min(1, Math.max(0, (elapsedSec - a.t) / span));

    return {
      x: a.x + (b.x - a.x) * u + anim.dxNoise * fracTotal,
      y: a.y + (b.y - a.y) * u + anim.dyNoise * fracTotal,
      z: Math.max(0, a.z + (b.z - a.z) * u),
    };
  }

  // Post-bounce hop so the CV bounce detector sees dv/dt flip cleanly from downward to upward!
  const postSec = elapsedSec - flightDuration;
  const maxPostSec = 0.65;
  if (postSec > maxPostSec) return null;

  if (!anim.shot.clearedNet) {
    // Ball hit net and drops down onto machine side
    const netZ = anim.shot.netHeightFt ?? 2.2;
    const z = Math.max(0, netZ - 0.5 * 32.174 * postSec * postSec);
    return {
      x: anim.shot.landing.x,
      y: NET_Y_FT - 2.2 * postSec,
      z,
    };
  }

  const bounceVz = Math.max(11.5, Math.abs(anim.endVz) * 0.64);
  const z = bounceVz * postSec - 0.5 * 32.174 * postSec * postSec;
  if (z < 0) return null;

  return {
    x: anim.shot.landing.x + anim.endVx * 0.68 * postSec,
    y: anim.shot.landing.y + anim.endVy * 0.68 * postSec,
    z,
  };
}

function drawSimulatedCourt(
  ctx: CanvasRenderingContext2D,
  ballPos: { x: number; y: number; z: number } | null,
): void {
  // Stadium backdrop gradient
  const grad = ctx.createLinearGradient(0, 0, 0, CANVAS_H);
  grad.addColorStop(0, '#09111f');
  grad.addColorStop(0.32, '#101d32');
  grad.addColorStop(1, '#13243b');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);

  const fillQuad = (pts: Array<[number, number, number]>, color: string) => {
    const projected = pts.map(([x, y, z]) => project3D(x, y, z));
    if (projected.some((p) => !p)) return;
    ctx.beginPath();
    ctx.moveTo(projected[0]!.x, projected[0]!.y);
    for (let i = 1; i < projected.length; i++) {
      ctx.lineTo(projected[i]!.x, projected[i]!.y);
    }
    ctx.closePath();
    ctx.fillStyle = color;
    ctx.fill();
  };

  const strokeLine = (
    a: [number, number, number],
    b: [number, number, number],
    color: string,
    width = 1.6,
  ) => {
    const pa = project3D(a[0], a[1], a[2]);
    const pb = project3D(b[0], b[1], b[2]);
    if (!pa || !pb) return;
    ctx.beginPath();
    ctx.moveTo(pa.x, pa.y);
    ctx.lineTo(pb.x, pb.y);
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.stroke();
  };

  // Outer court apron
  fillQuad(
    [
      [-15, 50, 0],
      [15, 50, 0],
      [15, -5, 0],
      [-15, -5, 0],
    ],
    '#162944',
  );

  // Inner 20x44 playing surface
  fillQuad(
    [
      [-10, 44, 0],
      [10, 44, 0],
      [10, 0, 0],
      [-10, 0, 0],
    ],
    '#1b406e',
  );

  // Kitchen / NVZ (Y = 15..29 ft)
  fillQuad(
    [
      [-10, NET_Y_FT + NVZ_DEPTH_FT, 0],
      [10, NET_Y_FT + NVZ_DEPTH_FT, 0],
      [10, NET_Y_FT - NVZ_DEPTH_FT, 0],
      [-10, NET_Y_FT - NVZ_DEPTH_FT, 0],
    ],
    '#1e4f82',
  );

  // White court markings
  const lineCol = 'rgba(238, 244, 255, 0.88)';
  strokeLine([-10, 0, 0], [10, 0, 0], lineCol, 2.2);
  strokeLine([-10, 44, 0], [10, 44, 0], lineCol, 1.5);
  strokeLine([-10, 0, 0], [-10, 44, 0], lineCol, 1.8);
  strokeLine([10, 0, 0], [10, 44, 0], lineCol, 1.8);
  strokeLine([-10, 15, 0], [10, 15, 0], lineCol, 1.6);
  strokeLine([-10, 29, 0], [10, 29, 0], lineCol, 1.6);
  strokeLine([0, 0, 0], [0, 15, 0], lineCol, 1.5);
  strokeLine([0, 29, 0], [0, 44, 0], lineCol, 1.4);

  // 3D Net at Y = 22 ft (36" posts dipping to 34" center)
  const netSteps = 16;
  ctx.beginPath();
  for (let i = 0; i <= netSteps; i++) {
    const x = -NET_POST_X_FT + (2 * NET_POST_X_FT * i) / netSteps;
    const p = project3D(x, NET_Y_FT, getNetHeightAtX(x));
    if (!p) continue;
    if (i === 0) ctx.moveTo(p.x, p.y);
    else ctx.lineTo(p.x, p.y);
  }
  for (let i = netSteps; i >= 0; i--) {
    const x = -NET_POST_X_FT + (2 * NET_POST_X_FT * i) / netSteps;
    const p = project3D(x, NET_Y_FT, 0.25);
    if (!p) continue;
    ctx.lineTo(p.x, p.y);
  }
  ctx.closePath();
  ctx.fillStyle = 'rgba(15, 23, 42, 0.45)';
  ctx.fill();

  // Top net tape (white) & posts
  ctx.beginPath();
  for (let i = 0; i <= netSteps; i++) {
    const x = -NET_POST_X_FT + (2 * NET_POST_X_FT * i) / netSteps;
    const p = project3D(x, NET_Y_FT, getNetHeightAtX(x));
    if (!p) continue;
    if (i === 0) ctx.moveTo(p.x, p.y);
    else ctx.lineTo(p.x, p.y);
  }
  ctx.strokeStyle = 'rgba(241, 245, 249, 0.92)';
  ctx.lineWidth = 2.4;
  ctx.stroke();

  strokeLine([-NET_POST_X_FT, NET_Y_FT, 0], [-NET_POST_X_FT, NET_Y_FT, NET_POST_HEIGHT_FT], '#94a3b8', 3);
  strokeLine([NET_POST_X_FT, NET_Y_FT, 0], [NET_POST_X_FT, NET_Y_FT, NET_POST_HEIGHT_FT], '#94a3b8', 3);
  strokeLine([0, NET_Y_FT, 0], [0, NET_Y_FT, NET_CENTER_HEIGHT_FT], 'rgba(226, 232, 240, 0.65)', 1.5);

  // Dimensioned Spinshot machine silhouette behind baseline Y = 0 (non-yellow so CV tracks only the ball)
  const mxL = -MACHINE_BALL_LEFT_OFFSET_FT;
  const mxR = mxL + MACHINE_WIDTH_FT;
  const myF = 0;
  const myB = -MACHINE_DEPTH_FT;
  fillQuad(
    [
      [mxL, myF, MACHINE_TOTAL_HEIGHT_FT],
      [mxR, myF, MACHINE_TOTAL_HEIGHT_FT],
      [mxR, myB, MACHINE_TOTAL_HEIGHT_FT],
      [mxL, myB, MACHINE_TOTAL_HEIGHT_FT],
    ],
    '#334155',
  );
  fillQuad(
    [
      [mxL, myB, MACHINE_FOOT_HEIGHT_FT],
      [mxR, myB, MACHINE_FOOT_HEIGHT_FT],
      [mxR, myB, MACHINE_TOTAL_HEIGHT_FT],
      [mxL, myB, MACHINE_TOTAL_HEIGHT_FT],
    ],
    '#1e293b',
  );

  // Animated 3D pickleball + ground shadow
  if (ballPos) {
    const shadow = project3D(ballPos.x, ballPos.y, 0);
    const ball = project3D(ballPos.x, ballPos.y, ballPos.z);

    if (shadow) {
      const shadowR = Math.max(2.2, (5.5 * 22) / shadow.depth);
      ctx.beginPath();
      ctx.ellipse(shadow.x, shadow.y, shadowR, shadowR * 0.42, 0, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(2, 6, 23, 0.45)';
      ctx.fill();
    }

    if (ball) {
      // Optic lime-yellow pickleball (#d9f94b) sized by perspective depth
      const radiusPx = Math.max(4.5, Math.min(13, (170 * 0.14) / ball.depth * 6.5));
      ctx.beginPath();
      ctx.arc(ball.x, ball.y, radiusPx, 0, Math.PI * 2);
      ctx.fillStyle = '#d9f94b';
      ctx.fill();
      ctx.strokeStyle = '#9ac617';
      ctx.lineWidth = 1;
      ctx.stroke();
    }
  }
}

export function CourtCameraView({
  transportMode,
  latestShot,
  targetPoint,
  onTargetChange,
  lastBounce,
  onBounceDetected,
  onFireSimShot,
}: CourtCameraViewProps) {
  const [interactionMode, setInteractionMode] =
    useState<CameraInteractionMode>('calibrate');
  const [manualOverrideActive, setManualOverrideActive] = useState(false);
  const [cvEnabled, setCvEnabled] = useState(true);
  const [showHsvControls, setShowHsvControls] = useState(false);
  const [hsvConfig, setHsvConfig] = useState<HsvThresholdConfig>({
    ...DEFAULT_HSV_CONFIG,
  });
  const [cameraStatus, setCameraStatus] = useState<
    'idle' | 'starting' | 'ready' | 'error'
  >('idle');
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [fps, setFps] = useState(0);

  const [pins, setPins] = useState<QuadPoints>(() =>
    transportMode === 'simulator'
      ? getSimCourtPixelCorners()
      : getDefaultLivePins(),
  );
  const [draggingPinIdx, setDraggingPinIdx] = useState<number | null>(null);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const simCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const detectorRef = useRef<BounceDetector>(new BounceDetector());
  const animRef = useRef<ActiveBallAnimation | null>(null);
  const lastShotNumRef = useRef<number>(-1);
  const onBounceRef = useRef(onBounceDetected);
  onBounceRef.current = onBounceDetected;

  // Snap pins cleanly when switching between Simulator and Live BLE camera modes
  useEffect(() => {
    setPins(
      transportMode === 'simulator'
        ? getSimCourtPixelCorners()
        : getDefaultLivePins(),
    );
    detectorRef.current.reset();
  }, [transportMode]);

  // Compute 3x3 homography whenever the 4 corner pins move
  const homographyResult = useMemo<{
    model: HomographyModel | null;
    error: string | null;
  }>(() => {
    try {
      return {
        model: computeHomography(pins, STANDARD_COURT_CORNERS),
        error: null,
      };
    } catch (err) {
      return {
        model: null,
        error: err instanceof Error ? err.message : 'Invalid corner pins',
      };
    }
  }, [pins]);

  const placementAssessment = useMemo(
    () =>
      evaluateCameraPlacement(
        pins,
        { width: CANVAS_W, height: CANVAS_H },
        homographyResult.model,
      ),
    [pins, homographyResult.model],
  );

  useEffect(() => {
    detectorRef.current.setHomography(homographyResult.model);
  }, [homographyResult.model]);

  useEffect(() => {
    detectorRef.current.setConfig(hsvConfig);
  }, [hsvConfig]);

  // Trigger 3D animated flight & bounce in Simulator Mode whenever a new shot fires
  useEffect(() => {
    if (
      transportMode !== 'simulator' ||
      !latestShot ||
      latestShot.shotNumber === lastShotNumRef.current
    ) {
      return;
    }
    lastShotNumRef.current = latestShot.shotNumber;
    detectorRef.current.resetTrack();

    const traj = latestShot.trajectory;
    const pLast = traj[traj.length - 1];
    const pPrev = traj[Math.max(0, traj.length - 2)];
    const dt = Math.max(1e-4, (pLast?.t ?? 0) - (pPrev?.t ?? 0));

    animRef.current = {
      shot: latestShot,
      startTimeMs: performance.now(),
      dxNoise: latestShot.landing.x - latestShot.nominalLanding.x,
      dyNoise: latestShot.landing.y - latestShot.nominalLanding.y,
      endVx: pLast && pPrev ? (pLast.x - pPrev.x) / dt : 0,
      endVy: pLast && pPrev ? (pLast.y - pPrev.y) / dt : 25,
      endVz: pLast && pPrev ? (pLast.z - pPrev.z) / dt : -18,
    };
  }, [latestShot, transportMode]);

  // Manage live rear camera stream via getUserMedia in Live BLE mode
  const startLiveCamera = useCallback(async () => {
    if (
      typeof navigator === 'undefined' ||
      !navigator.mediaDevices?.getUserMedia
    ) {
      setCameraStatus('error');
      setCameraError(
        'Camera API (getUserMedia) unavailable in this browser/context.',
      );
      return;
    }

    setCameraStatus('starting');
    setCameraError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: 'environment' },
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
        audio: false,
      });

      const video = videoRef.current;
      if (video) {
        video.srcObject = stream;
        await video.play();
      }
      setCameraStatus('ready');
    } catch (err) {
      setCameraStatus('error');
      setCameraError(
        err instanceof Error
          ? err.message
          : 'Unable to access rear camera.',
      );
    }
  }, []);

  useEffect(() => {
    if (transportMode !== 'ble') {
      setCameraStatus('idle');
      setCameraError(null);
      return;
    }

    void startLiveCamera();

    return () => {
      const video = videoRef.current;
      const stream = video?.srcObject as MediaStream | null;
      if (stream) {
        for (const track of stream.getTracks()) {
          track.stop();
        }
      }
      if (video) {
        video.srcObject = null;
      }
    };
  }, [transportMode, startLiveCamera]);

  // 60 fps render + CV bounce detection + overlay loop
  useEffect(() => {
    let rafId = 0;
    let frameCounter = 0;
    let fpsWindowStart = performance.now();

    const drawOverlay = (
      ctx: CanvasRenderingContext2D,
      H: HomographyModel | null,
    ) => {
      ctx.clearRect(0, 0, CANVAS_W, CANVAS_H);

      // 1. Projected court lines from the 4-point homography
      if (H) {
        const drawCourtSegment = (
          a: Point2D,
          b: Point2D,
          color: string,
          width: number,
          dashed = false,
        ) => {
          try {
            const pa = courtToPixel(a, H);
            const pb = courtToPixel(b, H);
            ctx.save();
            ctx.beginPath();
            if (dashed) ctx.setLineDash([6, 4]);
            ctx.moveTo(pa.x, pa.y);
            ctx.lineTo(pb.x, pb.y);
            ctx.strokeStyle = color;
            ctx.lineWidth = width;
            ctx.stroke();
            ctx.restore();
          } catch {
            // Skip segment if corner drag briefly places point on vanishing line
          }
        };

        const isCal = interactionMode === 'calibrate';
        const boundaryColor = isCal
          ? 'rgba(217, 249, 75, 0.92)'
          : 'rgba(217, 249, 75, 0.38)';
        const innerColor = isCal
          ? 'rgba(56, 189, 248, 0.9)'
          : 'rgba(56, 189, 248, 0.35)';

        // Outer boundary (baselines & sidelines)
        drawCourtSegment({ x: -10, y: 0 }, { x: 10, y: 0 }, boundaryColor, isCal ? 2.2 : 1.4);
        drawCourtSegment({ x: -10, y: 44 }, { x: 10, y: 44 }, boundaryColor, isCal ? 2.2 : 1.4);
        drawCourtSegment({ x: -10, y: 0 }, { x: -10, y: 44 }, boundaryColor, isCal ? 2.2 : 1.4);
        drawCourtSegment({ x: 10, y: 0 }, { x: 10, y: 44 }, boundaryColor, isCal ? 2.2 : 1.4);

        // NVZ / Kitchen lines
        drawCourtSegment({ x: -10, y: 15 }, { x: 10, y: 15 }, innerColor, isCal ? 2 : 1.2);
        drawCourtSegment({ x: -10, y: 29 }, { x: 10, y: 29 }, innerColor, isCal ? 2 : 1.2);

        // Net ground projection (Y = 22)
        drawCourtSegment(
          { x: -10, y: NET_Y_FT },
          { x: 10, y: NET_Y_FT },
          isCal ? 'rgba(251, 191, 36, 0.9)' : 'rgba(251, 191, 36, 0.35)',
          isCal ? 2 : 1.2,
          true,
        );

        // Service centerlines
        drawCourtSegment({ x: 0, y: 0 }, { x: 0, y: 15 }, innerColor, isCal ? 1.8 : 1.1);
        drawCourtSegment({ x: 0, y: 29 }, { x: 0, y: 44 }, innerColor, isCal ? 1.8 : 1.1);
      }

      // 2. Tracked ball centroid trail from BounceDetector
      const track = detectorRef.current.getTrack();
      if (track.length > 1) {
        ctx.beginPath();
        ctx.moveTo(track[0].u, track[0].v);
        for (let i = 1; i < track.length; i++) {
          ctx.lineTo(track[i].u, track[i].v);
        }
        ctx.strokeStyle = 'rgba(251, 191, 36, 0.85)';
        ctx.lineWidth = 2;
        ctx.stroke();

        const tip = track[track.length - 1];
        ctx.beginPath();
        ctx.arc(tip.u, tip.v, 5, 0, Math.PI * 2);
        ctx.strokeStyle = '#fbbf24';
        ctx.lineWidth = 2;
        ctx.stroke();
      }

      // 3. Target reticle (Target Mode / persistent target)
      if (H && targetPoint) {
        try {
          const tp = courtToPixel(targetPoint, H);
          ctx.save();
          ctx.beginPath();
          ctx.arc(tp.x, tp.y, 12, 0, Math.PI * 2);
          ctx.strokeStyle = '#38bdf8';
          ctx.lineWidth = 2.2;
          ctx.stroke();

          ctx.beginPath();
          ctx.moveTo(tp.x - 16, tp.y);
          ctx.lineTo(tp.x + 16, tp.y);
          ctx.moveTo(tp.x, tp.y - 16);
          ctx.lineTo(tp.x, tp.y + 16);
          ctx.strokeStyle = '#38bdf8';
          ctx.lineWidth = 1.6;
          ctx.stroke();

          ctx.font = '600 11px ui-monospace, monospace';
          ctx.fillStyle = '#e0f2fe';
          ctx.fillText(
            `Target (${targetPoint.x.toFixed(1)}, ${targetPoint.y.toFixed(1)}) ft`,
            tp.x + 15,
            tp.y - 8,
          );
          ctx.restore();
        } catch {
          // Ignore projection error during extreme pin drag
        }
      }

      // 4. Last detected/manual bounce marker
      if (H && lastBounce) {
        try {
          const bp = courtToPixel(
            { x: lastBounce.actualX, y: lastBounce.actualY },
            H,
          );
          const color = lastBounce.source === 'manual' ? '#c084fc' : '#34d399';
          ctx.save();
          ctx.beginPath();
          ctx.arc(bp.x, bp.y, 9, 0, Math.PI * 2);
          ctx.fillStyle =
            lastBounce.source === 'manual'
              ? 'rgba(192, 132, 252, 0.25)'
              : 'rgba(52, 211, 153, 0.25)';
          ctx.fill();
          ctx.strokeStyle = color;
          ctx.lineWidth = 2.4;
          ctx.stroke();

          ctx.beginPath();
          ctx.arc(bp.x, bp.y, 3, 0, Math.PI * 2);
          ctx.fillStyle = '#ffffff';
          ctx.fill();

          ctx.font = '600 11px ui-monospace, monospace';
          ctx.fillStyle = color;
          ctx.fillText(
            `${lastBounce.source === 'manual' ? 'MANUAL' : 'BOUNCE'} (${lastBounce.actualX.toFixed(1)}, ${lastBounce.actualY.toFixed(1)}) ft`,
            bp.x + 12,
            bp.y + 14,
          );
          ctx.restore();
        } catch {
          // Ignore projection error
        }
      }

      // 5. Draggable 4 court corner pins in Calibration Mode
      if (interactionMode === 'calibrate') {
        pins.forEach((pin, idx) => {
          const isActive = draggingPinIdx === idx;
          ctx.save();
          ctx.beginPath();
          ctx.arc(pin.x, pin.y, isActive ? 11 : 9, 0, Math.PI * 2);
          ctx.fillStyle = isActive ? '#d9f94b' : 'rgba(11, 19, 32, 0.88)';
          ctx.fill();
          ctx.strokeStyle = '#d9f94b';
          ctx.lineWidth = 2.4;
          ctx.stroke();

          ctx.font = '700 9px ui-monospace, monospace';
          ctx.fillStyle = isActive ? '#0b1320' : '#d9f94b';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText(PIN_SHORT_LABELS[idx], pin.x, pin.y + 0.5);
          ctx.restore();
        });
      }

      // 6. Manual override prompt border
      if (manualOverrideActive) {
        ctx.save();
        ctx.strokeStyle = '#c084fc';
        ctx.lineWidth = 3;
        ctx.setLineDash([8, 6]);
        ctx.strokeRect(2, 2, CANVAS_W - 4, CANVAS_H - 4);
        ctx.restore();
      }
    };

    const tick = (nowMs: number) => {
      frameCounter++;
      if (nowMs - fpsWindowStart >= 500) {
        setFps(Math.round((frameCounter * 1000) / (nowMs - fpsWindowStart)));
        frameCounter = 0;
        fpsWindowStart = nowMs;
      }

      // Render simulated perspective court in Simulator Mode
      if (transportMode === 'simulator') {
        const simCanvas = simCanvasRef.current;
        const simCtx = simCanvas?.getContext('2d');
        if (simCanvas && simCtx) {
          const ballPos = animRef.current
            ? sampleAnimatedBall(animRef.current, nowMs)
            : null;
          drawSimulatedCourt(simCtx, ballPos);

          if (cvEnabled && homographyResult.model) {
            const { bounce } = detectorRef.current.processSource(
              simCanvas,
              CANVAS_W,
              CANVAS_H,
              nowMs,
            );
            if (bounce) {
              onBounceRef.current(bounce);
            }
          }
        }
      } else if (cvEnabled && homographyResult.model) {
        const video = videoRef.current;
        if (video && video.readyState >= 2) {
          const { bounce } = detectorRef.current.processSource(
            video,
            CANVAS_W,
            CANVAS_H,
            nowMs,
          );
          if (bounce) {
            onBounceRef.current(bounce);
          }
        }
      }

      const overlayCtx = overlayCanvasRef.current?.getContext('2d');
      if (overlayCtx) {
        drawOverlay(overlayCtx, homographyResult.model);
      }

      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [
    transportMode,
    cvEnabled,
    homographyResult.model,
    interactionMode,
    pins,
    draggingPinIdx,
    targetPoint,
    lastBounce,
    manualOverrideActive,
  ]);

  const eventToCanvasPoint = (
    e: React.PointerEvent<HTMLCanvasElement>,
  ): Point2D => {
    const rect = e.currentTarget.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) / rect.width) * CANVAS_W,
      y: ((e.clientY - rect.top) / rect.height) * CANVAS_H,
    };
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const pt = eventToCanvasPoint(e);

    // 1. Manual Tap Override takes top priority
    if (manualOverrideActive) {
      if (homographyResult.model) {
        const manualBounce = detectorRef.current.recordManualBounce(
          pt,
          performance.now(),
        );
        if (manualBounce) {
          onBounceDetected(manualBounce);
        }
      }
      setManualOverrideActive(false);
      return;
    }

    // 2. Calibration Mode: drag nearest corner pin (or tap to nudge nearest pin)
    if (interactionMode === 'calibrate') {
      let nearestIdx = 0;
      let nearestDist = Infinity;
      pins.forEach((pin, idx) => {
        const d = Math.hypot(pin.x - pt.x, pin.y - pt.y);
        if (d < nearestDist) {
          nearestDist = d;
          nearestIdx = idx;
        }
      });

      e.currentTarget.setPointerCapture(e.pointerId);
      setDraggingPinIdx(nearestIdx);
      setPins((prev) => {
        const next = prev.map((p) => ({ ...p })) as QuadPoints;
        next[nearestIdx] = pt;
        return next;
      });
      return;
    }

    // 3. Target Mode: tap anywhere on court to set (Xt, Yt) in feet
    if (interactionMode === 'target' && homographyResult.model) {
      const courtPt = pixelToCourt(pt, homographyResult.model);
      const clampedTarget: Point2D = {
        x: Math.max(-COURT_HALF_WIDTH_FT - 2, Math.min(COURT_HALF_WIDTH_FT + 2, courtPt.x)),
        y: Math.max(0, Math.min(COURT_LENGTH_FT + 2, courtPt.y)),
      };
      onTargetChange(clampedTarget);
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (draggingPinIdx === null || interactionMode !== 'calibrate') return;
    const pt = eventToCanvasPoint(e);
    const clamped: Point2D = {
      x: Math.max(4, Math.min(CANVAS_W - 4, pt.x)),
      y: Math.max(4, Math.min(CANVAS_H - 4, pt.y)),
    };
    setPins((prev) => {
      const next = prev.map((p) => ({ ...p })) as QuadPoints;
      next[draggingPinIdx] = clamped;
      return next;
    });
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (draggingPinIdx !== null) {
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
      setDraggingPinIdx(null);
    }
  };

  const targetErrorFt =
    targetPoint && lastBounce
      ? Math.hypot(
          lastBounce.actualX - targetPoint.x,
          lastBounce.actualY - targetPoint.y,
        )
      : null;

  return (
    <section className="card vision-card">
      <div className="card-header">
        <div>
          <span className="card-kicker">
            Computer Vision · 4-Point Homography &amp; Bounce Detector
          </span>
          <h2>
            {transportMode === 'simulator'
              ? 'Simulated Court Camera & CV Pipeline'
              : 'Live Rear Camera & Court Mapping'}
          </h2>
        </div>

        <div className="vision-badges">
          <span className={`quality-badge ${placementAssessment.quality}`}>
            <span className={`pill-dot ${placementAssessment.quality === 'green' ? 'ok' : placementAssessment.quality === 'red' ? 'err' : ''}`} />
            Setup: {placementAssessment.badgeLabel} ({placementAssessment.conditioningScore}/100)
          </span>
          <span className="pill">
            <span className={`pill-dot ${homographyResult.model ? 'ok' : 'err'}`} />
            Homography: {homographyResult.model ? 'Calibrated' : 'Invalid'}
          </span>
          <span className="pill">
            <span className={`pill-dot ${cvEnabled ? 'ok' : ''}`} />
            CV: {cvEnabled ? `${fps} fps` : 'Paused'}
          </span>
        </div>
      </div>

      {/* Mode & Action Toolbar */}
      <div className="vision-toolbar">
        <div
          className="mode-toggle"
          role="group"
          aria-label="Camera interaction mode"
        >
          <button
            type="button"
            className={`mode-btn ${interactionMode === 'calibrate' ? 'active' : ''}`}
            aria-pressed={interactionMode === 'calibrate'}
            onClick={() => {
              setManualOverrideActive(false);
              setInteractionMode('calibrate');
            }}
          >
            Calibration Mode
          </button>
          <button
            type="button"
            className={`mode-btn ${interactionMode === 'target' ? 'active live' : ''}`}
            aria-pressed={interactionMode === 'target'}
            onClick={() => {
              setManualOverrideActive(false);
              setInteractionMode('target');
            }}
          >
            Target Mode
          </button>
        </div>

        <div className="btn-row">
          <button
            type="button"
            className={`btn ${manualOverrideActive ? 'btn-override-active' : ''}`}
            onClick={() => setManualOverrideActive((v) => !v)}
          >
            {manualOverrideActive ? 'Cancel Manual Tap' : 'Manual Tap Override'}
          </button>

          {transportMode === 'simulator' && onFireSimShot && (
            <button
              type="button"
              className="btn btn-primary"
              onClick={onFireSimShot}
            >
              Fire &amp; Track Shot
            </button>
          )}

          <button
            type="button"
            className="btn"
            onClick={() => setCvEnabled((v) => !v)}
          >
            {cvEnabled ? 'Pause CV' : 'Resume CV'}
          </button>

          <button
            type="button"
            className="btn"
            onClick={() =>
              setPins(
                transportMode === 'simulator'
                  ? getSimCourtPixelCorners()
                  : getDefaultLivePins(),
              )
            }
          >
            {transportMode === 'simulator' ? 'Snap Pins to Sim' : 'Reset Pins'}
          </button>

          <button
            type="button"
            className="btn"
            onClick={() => setShowHsvControls((v) => !v)}
          >
            {showHsvControls ? 'Hide HSV' : 'HSV Tuning'}
          </button>
        </div>
      </div>

      {/* Contextual instruction banner */}
      <div
        className={`vision-hint ${manualOverrideActive ? 'override' : ''}`}
      >
        {manualOverrideActive
          ? 'Manual Tap Override active: tap directly on the court where the ball bounced to record (actualX, actualY).'
          : interactionMode === 'calibrate'
            ? 'Drag or tap the 4 corner pins (FL, FR, NR, NL) onto the court corners so the projected baselines, sidelines, NVZ, and centerlines align.'
            : 'Tap anywhere on the calibrated court to place your target (Xt, Yt) in feet.'}
      </div>

      {homographyResult.error && (
        <div className="error-banner" role="alert">
          {homographyResult.error}
        </div>
      )}

      {transportMode === 'ble' && cameraStatus === 'error' && cameraError && (
        <div className="error-banner" role="alert">
          Rear camera unavailable: {cameraError}{' '}
          <button
            type="button"
            className="btn"
            style={{ marginLeft: '0.6rem', padding: '0.25rem 0.6rem' }}
            onClick={() => void startLiveCamera()}
          >
            Retry Camera
          </button>
        </div>
      )}

      {/* Camera / Simulated Court Viewport + Interactive Canvas Overlay */}
      <div className="camera-stage">
        {transportMode === 'ble' ? (
          <video
            ref={videoRef}
            className="camera-media"
            playsInline
            muted
            autoPlay
          />
        ) : (
          <canvas
            ref={simCanvasRef}
            width={CANVAS_W}
            height={CANVAS_H}
            className="camera-media"
          />
        )}

        <canvas
          ref={overlayCanvasRef}
          width={CANVAS_W}
          height={CANVAS_H}
          className={`camera-overlay ${
            manualOverrideActive || interactionMode === 'target'
              ? 'crosshair'
              : 'grab'
          }`}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
        />
      </div>

      {/* Camera Placement Coach Readout & Physical Hints */}
      <div className={`coach-bar ${placementAssessment.quality}`}>
        <div className="coach-stats">
          <span>
            Far Baseline:{' '}
            <strong>
              {placementAssessment.farBaselinePxPerFt.toFixed(1)} px/ft
            </strong>{' '}
            ({placementAssessment.farBaselineHdPxPerFt.toFixed(1)} HD)
          </span>
          <span>
            Conditioning:{' '}
            <strong>{placementAssessment.conditioningScore}/100</strong>
          </span>
          <span>
            Far Depth Precision:{' '}
            <strong>
              {Number.isFinite(placementAssessment.farDepthFtPerPx)
                ? `${placementAssessment.farDepthFtPerPx.toFixed(2)} ft/px`
                : '—'}
            </strong>
          </span>
        </div>
        <div className="coach-hints">
          {placementAssessment.hints.map((hint, idx) => (
            <span key={`${hint}-${idx}`} className="coach-hint-chip">
              {hint}
            </span>
          ))}
        </div>
      </div>

      {/* Telemetry Readouts */}
      <div className="vision-metrics">
        <div className="metric">
          <div className="metric-label">Target (Xt, Yt)</div>
          <div className="metric-val">
            {targetPoint
              ? `${targetPoint.x.toFixed(2)}, ${targetPoint.y.toFixed(2)} ft`
              : 'Tap in Target Mode'}
          </div>
        </div>

        <div className="metric">
          <div className="metric-label">
            Last Bounce ({lastBounce ? lastBounce.source.toUpperCase() : '—'})
          </div>
          <div
            className={`metric-val ${lastBounce ? (lastBounce.source === 'manual' ? 'warn' : 'ok') : ''}`}
          >
            {lastBounce
              ? `${lastBounce.actualX.toFixed(2)}, ${lastBounce.actualY.toFixed(2)} ft`
              : 'Waiting for bounce'}
          </div>
        </div>

        <div className="metric">
          <div className="metric-label">Miss Distance</div>
          <div className="metric-val">
            {targetErrorFt !== null ? `${targetErrorFt.toFixed(2)} ft` : '—'}
          </div>
        </div>

        <div className="metric">
          <div className="metric-label">Corner Pins</div>
          <div className="metric-val" style={{ fontSize: '0.74rem' }}>
            {CORNER_LABELS.map((_, i) => PIN_SHORT_LABELS[i]).join(' · ')} Ready
          </div>
        </div>
      </div>

      {/* Collapsible HSV Yellow/Green Threshold & Frame-Diff Controls */}
      {showHsvControls && (
        <div className="hsv-panel">
          <div className="slider-grid">
            <div className="field">
              <label htmlFor="hsv-hmin">
                Hue Min (deg) <strong>{hsvConfig.hMin}°</strong>
              </label>
              <input
                id="hsv-hmin"
                type="range"
                min={15}
                max={90}
                value={hsvConfig.hMin}
                onChange={(e) =>
                  setHsvConfig((c) => ({ ...c, hMin: Number(e.target.value) }))
                }
              />
            </div>

            <div className="field">
              <label htmlFor="hsv-hmax">
                Hue Max (deg) <strong>{hsvConfig.hMax}°</strong>
              </label>
              <input
                id="hsv-hmax"
                type="range"
                min={60}
                max={160}
                value={hsvConfig.hMax}
                onChange={(e) =>
                  setHsvConfig((c) => ({ ...c, hMax: Number(e.target.value) }))
                }
              />
            </div>

            <div className="field">
              <label htmlFor="hsv-smin">
                Sat Min <strong>{hsvConfig.sMin.toFixed(2)}</strong>
              </label>
              <input
                id="hsv-smin"
                type="range"
                min={0.1}
                max={0.9}
                step={0.05}
                value={hsvConfig.sMin}
                onChange={(e) =>
                  setHsvConfig((c) => ({ ...c, sMin: Number(e.target.value) }))
                }
              />
            </div>

            <div className="field">
              <label htmlFor="hsv-vmin">
                Val Min <strong>{hsvConfig.vMin.toFixed(2)}</strong>
              </label>
              <input
                id="hsv-vmin"
                type="range"
                min={0.1}
                max={0.9}
                step={0.05}
                value={hsvConfig.vMin}
                onChange={(e) =>
                  setHsvConfig((c) => ({ ...c, vMin: Number(e.target.value) }))
                }
              />
            </div>

            <div className="field">
              <label htmlFor="hsv-diff">
                Frame Diff Thresh <strong>{hsvConfig.diffThreshold}</strong>
              </label>
              <input
                id="hsv-diff"
                type="range"
                min={5}
                max={60}
                value={hsvConfig.diffThreshold}
                onChange={(e) =>
                  setHsvConfig((c) => ({
                    ...c,
                    diffThreshold: Number(e.target.value),
                  }))
                }
              />
            </div>

            <div className="field">
              <label htmlFor="hsv-minpx">
                Min Blob Pixels <strong>{hsvConfig.minBlobPixels}</strong>
              </label>
              <input
                id="hsv-minpx"
                type="range"
                min={2}
                max={40}
                value={hsvConfig.minBlobPixels}
                onChange={(e) =>
                  setHsvConfig((c) => ({
                    ...c,
                    minBlobPixels: Number(e.target.value),
                  }))
                }
              />
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
