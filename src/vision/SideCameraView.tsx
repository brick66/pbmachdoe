import { useCallback, useEffect, useRef, useState } from 'react';
import {
  COURT_LENGTH_FT,
  NET_CENTER_HEIGHT_FT,
  NET_Y_FT,
  NVZ_DEPTH_FT,
} from '../sim/mockSpinshot';
import {
  BounceDetector,
  DEFAULT_HSV_CONFIG,
  type TrackSample,
} from './bounceDetector';
import {
  dualCameraSync,
  type SideCameraEvent,
  type SideCameraEventType,
} from './cameraSync';
import type { Point2D } from './homography';

export interface SideCameraViewProps {
  transportMode: 'simulator' | 'ble';
  onLog: (msg: string) => void;
}

const CANVAS_W = 640;
const CANVAS_H = 360;

interface SideCalibrationPins {
  netBase: Point2D; // (Y = 22 ft, Z = 0)
  netTop: Point2D; // (Y = 22 ft, Z = 34")
  farBase: Point2D; // (Y = 44 ft, Z = 0)
}

type SidePinKey = keyof SideCalibrationPins;

const DEFAULT_SIDE_PINS: SideCalibrationPins = {
  netBase: { x: 250, y: 292 },
  netTop: { x: 250, y: 220 },
  farBase: { x: 545, y: 292 },
};

function drawSimulatedSideCourt(
  ctx: CanvasRenderingContext2D,
  pins: SideCalibrationPins,
): void {
  const grad = ctx.createLinearGradient(0, 0, 0, CANVAS_H);
  grad.addColorStop(0, '#09111f');
  grad.addColorStop(0.75, '#122238');
  grad.addColorStop(1, '#152b47');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);

  // Court surface slab below ground line
  const groundY = (pins.netBase.y + pins.farBase.y) / 2;
  ctx.fillStyle = '#183861';
  ctx.fillRect(0, groundY, CANVAS_W, CANVAS_H - groundY);

  // Side-view ground line
  ctx.beginPath();
  ctx.moveTo(0, groundY);
  ctx.lineTo(CANVAS_W, groundY);
  ctx.strokeStyle = 'rgba(238, 244, 255, 0.75)';
  ctx.lineWidth = 2;
  ctx.stroke();

  // Machine silhouette on near baseline (Y = 0 ft)
  const dx22 = pins.farBase.x - pins.netBase.x;
  const nearX = pins.netBase.x - dx22;
  const pxPerFtZ = Math.max(
    6,
    Math.abs(pins.netBase.y - pins.netTop.y) / NET_CENTER_HEIGHT_FT,
  );
  const machW = Math.abs(dx22 / 22) * 1.5;
  const machH = pxPerFtZ * 1.79;
  if (nearX > -40 && nearX < CANVAS_W + 40) {
    ctx.fillStyle = '#334155';
    ctx.strokeStyle = '#94a3b8';
    ctx.lineWidth = 1.4;
    ctx.fillRect(nearX - machW, groundY - machH, machW, machH);
    ctx.strokeRect(nearX - machW, groundY - machH, machW, machH);
  }
}

export function SideCameraView({
  transportMode,
  onLog,
}: SideCameraViewProps) {
  const [pins, setPins] = useState<SideCalibrationPins>(DEFAULT_SIDE_PINS);
  const [interaction, setInteraction] = useState<'calibrate' | 'tap_bounce'>(
    'calibrate',
  );
  const [draggingKey, setDraggingKey] = useState<SidePinKey | null>(null);
  const [cvEnabled, setCvEnabled] = useState(true);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [lastSent, setLastSent] = useState<SideCameraEvent | null>(null);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const simCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const overlayRef = useRef<HTMLCanvasElement | null>(null);
  const detectorRef = useRef<BounceDetector>(
    new BounceDetector({ hsv: DEFAULT_HSV_CONFIG }),
  );
  const lastBounceSentRef = useRef<number>(-Infinity);

  const startSideCamera = useCallback(async () => {
    if (
      typeof navigator === 'undefined' ||
      !navigator.mediaDevices?.getUserMedia
    ) {
      setCameraError('Camera API unavailable in this browser/context.');
      return;
    }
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
    } catch (err) {
      setCameraError(
        err instanceof Error ? err.message : 'Unable to open rear camera.',
      );
    }
  }, []);

  useEffect(() => {
    if (transportMode !== 'ble') {
      setCameraError(null);
      return;
    }
    void startSideCamera();
    return () => {
      const video = videoRef.current;
      const stream = video?.srcObject as MediaStream | null;
      if (stream) {
        for (const track of stream.getTracks()) track.stop();
      }
      if (video) video.srcObject = null;
    };
  }, [transportMode, startSideCamera]);

  /**
   * Maps a side-view image pixel (u, v) to court depth Y (ft) and height Z (ft)
   * using the 3 side-view alignment pins (netBase, netTop, farBase).
   */
  const pixelToSideCourt = useCallback(
    (pt: Point2D): { yFt: number; zFt: number } => {
      const dx = pins.farBase.x - pins.netBase.x;
      const dy = pins.farBase.y - pins.netBase.y;
      const lenSq = Math.max(1, dx * dx + dy * dy);
      const frac =
        ((pt.x - pins.netBase.x) * dx + (pt.y - pins.netBase.y) * dy) / lenSq;
      const yFt = NET_Y_FT + frac * (COURT_LENGTH_FT - NET_Y_FT);

      const groundYAtU = pins.netBase.y + frac * dy;
      const netHeightPx = Math.max(8, pins.netBase.y - pins.netTop.y);
      const zFt = ((groundYAtU - pt.y) / netHeightPx) * NET_CENTER_HEIGHT_FT;
      return { yFt, zFt };
    },
    [pins],
  );

  const emitFromSidePixel = useCallback(
    (pt: Point2D, label: string) => {
      const { yFt, zFt } = pixelToSideCourt(pt);
      const type: SideCameraEventType =
        yFt < NET_Y_FT
          ? 'NET_HIT'
          : yFt > COURT_LENGTH_FT
            ? 'LONG_OOB'
            : 'IN_BOUNDS';

      const event: SideCameraEvent = {
        type,
        bounceY_ft: type === 'NET_HIT' ? undefined : Number(yFt.toFixed(2)),
        netClearance_ft:
          type === 'NET_HIT'
            ? Number((zFt - NET_CENTER_HEIGHT_FT).toFixed(2))
            : undefined,
        timestamp: performance.now(),
      };

      const sent = dualCameraSync.sendSideEvent(event);
      setLastSent(event);
      onLog(
        sent
          ? `SideCam (${label}) TX -> ${type} (Y=${yFt.toFixed(1)}ft)`
          : `SideCam (${label}) not paired yet (Y=${yFt.toFixed(1)}ft)`,
      );
    },
    [pixelToSideCourt, onLog],
  );

  // Render side-view overlay + optional live CV bounce check
  useEffect(() => {
    let rafId = 0;

    const tick = (nowMs: number) => {
      if (transportMode === 'simulator') {
        const simCanvas = simCanvasRef.current;
        const simCtx = simCanvas?.getContext('2d');
        if (simCanvas && simCtx) {
          drawSimulatedSideCourt(simCtx, pins);
        }
      } else if (cvEnabled) {
        const video = videoRef.current;
        if (video && video.readyState >= 2) {
          const { centroid } = detectorRef.current.processSource(
            video,
            CANVAS_W,
            CANVAS_H,
            nowMs,
          );
          const track = detectorRef.current.getTrack();
          if (
            centroid &&
            track.length >= 3 &&
            nowMs - lastBounceSentRef.current > 450
          ) {
            const p0: TrackSample = track[track.length - 3];
            const p1: TrackSample = track[track.length - 2];
            const p2: TrackSample = track[track.length - 1];
            const dt1 = (p1.tMs - p0.tMs) / 1000;
            const dt2 = (p2.tMs - p1.tMs) / 1000;
            if (dt1 > 0 && dt2 > 0) {
              const dvBefore = (p1.v - p0.v) / dt1;
              const dvAfter = (p2.v - p1.v) / dt2;
              if (dvBefore > 40 && dvAfter < -30) {
                lastBounceSentRef.current = nowMs;
                emitFromSidePixel({ x: p1.u, y: p1.v }, 'Auto CV');
              }
            }
          }
        }
      }

      const ctx = overlayRef.current?.getContext('2d');
      if (ctx) {
        ctx.clearRect(0, 0, CANVAS_W, CANVAS_H);

        const dx = pins.farBase.x - pins.netBase.x;
        const dy = pins.farBase.y - pins.netBase.y;
        const nearX = pins.netBase.x - dx;
        const nearY = pins.netBase.y - dy;
        const kitchenFrac = NVZ_DEPTH_FT / (COURT_LENGTH_FT - NET_Y_FT);
        const kitchenX = pins.netBase.x + dx * kitchenFrac;
        const kitchenY = pins.netBase.y + dy * kitchenFrac;

        // Ground court line (Near Y=0 -> Net Y=22 -> Far Y=44)
        ctx.save();
        ctx.beginPath();
        ctx.moveTo(nearX, nearY);
        ctx.lineTo(pins.farBase.x, pins.farBase.y);
        ctx.strokeStyle = 'rgba(217, 249, 75, 0.85)';
        ctx.lineWidth = 2.2;
        ctx.stroke();

        // Kitchen segment highlight (Y=22..29 ft)
        ctx.beginPath();
        ctx.moveTo(pins.netBase.x, pins.netBase.y);
        ctx.lineTo(kitchenX, kitchenY);
        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = 4;
        ctx.stroke();

        // Vertical net post & 34" tape height
        ctx.beginPath();
        ctx.moveTo(pins.netBase.x, pins.netBase.y);
        ctx.lineTo(pins.netTop.x, pins.netTop.y);
        ctx.strokeStyle = '#d9f94b';
        ctx.lineWidth = 3;
        ctx.stroke();

        // Far baseline vertical tick (Y = 44 ft)
        ctx.beginPath();
        ctx.moveTo(pins.farBase.x, pins.farBase.y - 26);
        ctx.lineTo(pins.farBase.x, pins.farBase.y + 10);
        ctx.strokeStyle = '#fbbf24';
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 3]);
        ctx.stroke();
        ctx.setLineDash([]);

        // Labels
        ctx.font = '600 11px ui-monospace, monospace';
        ctx.fillStyle = '#d9f94b';
        ctx.fillText('NET (22ft · 34")', pins.netTop.x - 42, pins.netTop.y - 10);
        ctx.fillStyle = '#38bdf8';
        ctx.fillText('NVZ 29ft', kitchenX - 24, kitchenY + 16);
        ctx.fillStyle = '#fbbf24';
        ctx.fillText('FAR 44ft', pins.farBase.x - 28, pins.farBase.y + 16);

        // Draggable alignment pins in Calibrate mode
        if (interaction === 'calibrate') {
          const pinEntries: Array<[SidePinKey, Point2D, string]> = [
            ['netBase', pins.netBase, 'NB'],
            ['netTop', pins.netTop, 'NT'],
            ['farBase', pins.farBase, 'FB'],
          ];
          for (const [key, pt, tag] of pinEntries) {
            const active = draggingKey === key;
            ctx.beginPath();
            ctx.arc(pt.x, pt.y, active ? 11 : 9, 0, Math.PI * 2);
            ctx.fillStyle = active ? '#d9f94b' : 'rgba(11, 19, 32, 0.9)';
            ctx.fill();
            ctx.strokeStyle = '#d9f94b';
            ctx.lineWidth = 2.2;
            ctx.stroke();

            ctx.font = '700 9px ui-monospace, monospace';
            ctx.fillStyle = active ? '#0b1320' : '#d9f94b';
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText(tag, pt.x, pt.y + 0.5);
          }
        }
        ctx.restore();
      }

      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [transportMode, pins, interaction, draggingKey, cvEnabled, emitFromSidePixel]);

  const eventToPt = (e: React.PointerEvent<HTMLCanvasElement>): Point2D => {
    const rect = e.currentTarget.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) / rect.width) * CANVAS_W,
      y: ((e.clientY - rect.top) / rect.height) * CANVAS_H,
    };
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const pt = eventToPt(e);

    if (interaction === 'tap_bounce') {
      emitFromSidePixel(pt, 'Manual Tap');
      return;
    }

    const keys: SidePinKey[] = ['netBase', 'netTop', 'farBase'];
    let nearest: SidePinKey = 'netBase';
    let bestD = Infinity;
    for (const k of keys) {
      const d = Math.hypot(pins[k].x - pt.x, pins[k].y - pt.y);
      if (d < bestD) {
        bestD = d;
        nearest = k;
      }
    }

    e.currentTarget.setPointerCapture(e.pointerId);
    setDraggingKey(nearest);
    setPins((prev) => ({
      ...prev,
      [nearest]: pt,
      ...(nearest === 'netBase'
        ? { netTop: { x: pt.x, y: prev.netTop.y } }
        : nearest === 'netTop'
          ? { netTop: { x: prev.netBase.x, y: Math.min(prev.netBase.y - 16, pt.y) } }
          : {}),
    }));
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!draggingKey || interaction !== 'calibrate') return;
    const pt = eventToPt(e);
    const clamped: Point2D = {
      x: Math.max(8, Math.min(CANVAS_W - 8, pt.x)),
      y: Math.max(8, Math.min(CANVAS_H - 8, pt.y)),
    };
    setPins((prev) => ({
      ...prev,
      [draggingKey]:
        draggingKey === 'netTop'
          ? { x: prev.netBase.x, y: Math.min(prev.netBase.y - 16, clamped.y) }
          : clamped,
      ...(draggingKey === 'netBase'
        ? { netTop: { x: clamped.x, y: prev.netTop.y } }
        : {}),
    }));
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (draggingKey) {
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
      setDraggingKey(null);
    }
  };

  const flipLeftRight = () => {
    setPins((prev) => ({
      netBase: { x: CANVAS_W - prev.netBase.x, y: prev.netBase.y },
      netTop: { x: CANVAS_W - prev.netTop.x, y: prev.netTop.y },
      farBase: { x: CANVAS_W - prev.farBase.x, y: prev.farBase.y },
    }));
  };

  return (
    <section className="card vision-card">
      <div className="card-header">
        <div>
          <span className="card-kicker">Secondary Device · Side View Camera</span>
          <h2>
            {transportMode === 'ble'
              ? 'Live Rear Camera (Side View · Depth Y & Net)'
              : 'Simulated Side View (Switch to Live BLE for Phone Camera)'}
          </h2>
        </div>

        <span className="pill">
          {lastSent
            ? `Last TX: ${lastSent.type}${lastSent.bounceY_ft !== undefined ? ` (${lastSent.bounceY_ft}ft)` : ''}`
            : 'Ready to Stream'}
        </span>
      </div>

      <div className="vision-toolbar">
        <div className="mode-toggle" role="group" aria-label="Side camera mode">
          <button
            type="button"
            className={`mode-btn ${interaction === 'calibrate' ? 'active' : ''}`}
            onClick={() => setInteraction('calibrate')}
          >
            Align Net &amp; Baseline
          </button>
          <button
            type="button"
            className={`mode-btn ${interaction === 'tap_bounce' ? 'active live' : ''}`}
            onClick={() => setInteraction('tap_bounce')}
          >
            Tap Bounce to Stream
          </button>
        </div>

        <div className="btn-row">
          <button type="button" className="btn" onClick={flipLeftRight}>
            Flip Left / Right
          </button>
          <button
            type="button"
            className="btn"
            onClick={() => setPins(DEFAULT_SIDE_PINS)}
          >
            Reset Pins
          </button>
          <button
            type="button"
            className="btn"
            onClick={() => setCvEnabled((v) => !v)}
          >
            {cvEnabled ? 'Pause Auto CV' : 'Resume Auto CV'}
          </button>
        </div>
      </div>

      <div className="vision-hint">
        {interaction === 'calibrate'
          ? 'Position this phone along the sideline looking across the net. Drag NB (Net Base 22ft), NT (Net Top 34"), and FB (Far Baseline 44ft) onto the sideways court.'
          : 'Tap anywhere along the court ground line to stream bounceY_ft / NET_HIT / LONG_OOB straight to the Primary phone.'}
      </div>

      {transportMode === 'ble' && cameraError && (
        <div className="error-banner" role="alert">
          Side camera unavailable: {cameraError}{' '}
          <button
            type="button"
            className="btn"
            style={{ marginLeft: '0.6rem', padding: '0.25rem 0.6rem' }}
            onClick={() => void startSideCamera()}
          >
            Retry Camera
          </button>
        </div>
      )}

      <div className="camera-stage" style={{ aspectRatio: '640 / 360' }}>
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
          ref={overlayRef}
          width={CANVAS_W}
          height={CANVAS_H}
          className={`camera-overlay ${interaction === 'tap_bounce' ? 'crosshair' : 'grab'}`}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
        />
      </div>
    </section>
  );
}
