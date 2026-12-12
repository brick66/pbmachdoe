import type { CSSProperties } from 'react';
import {
  COURT_LENGTH_FT,
  LAUNCH_HEIGHT_FT,
  LAUNCH_Y_FT,
  MACHINE_DEPTH_FT,
  MACHINE_FOOT_HEIGHT_FT,
  MACHINE_TOTAL_HEIGHT_FT,
  NET_CENTER_HEIGHT_FT,
  NET_POST_HEIGHT_FT,
  NET_Y_FT,
  NVZ_DEPTH_FT,
  type SimulatedShotResult,
} from '../sim/mockSpinshot';

interface TrajectoryCurveDisplayProps {
  previewShot: SimulatedShotResult;
  latestShot: SimulatedShotResult | null;
}

interface BallSpinDisplayProps {
  previewShot: SimulatedShotResult;
}

const MIN_Y_FT = -3;
const MAX_Y_FT = 48;

const TOTAL_BALL_HOLES = 40;
const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5));
const BALL_RADIUS_FT = 0.1214;
const BALL_AREA_FT2 = Math.PI * BALL_RADIUS_FT * BALL_RADIUS_FT;
const BALL_MASS_SLUGS = 0.00178;
const AIR_DENSITY_SLUGS_FT3 = 0.002377;
const GRAVITY_FT_S2 = 32.174;
const MAGNUS_COEFF_SCALE = 0.24;
const MAX_SPIN_RPM = 2900;
const MAX_MAGNUS_ACCEL_FT_S2 = 14;

interface ProjectedHole {
  cx: number;
  cy: number;
  rx: number;
  ry: number;
  angleDeg: number;
  depth: number;
}

// 40 evenly distributed holes on a 3D sphere; front hemisphere (z > 0) exposes exactly 20 visible holes
const VISIBLE_BALL_HOLES: ProjectedHole[] = (() => {
  const holes: ProjectedHole[] = [];
  const ballR = 27.2;
  const holeR = 2.05;

  for (let i = 0; i < TOTAL_BALL_HOLES; i++) {
    const z = 1 - (2 * (i + 0.5)) / TOTAL_BALL_HOLES;
    if (z <= 0) continue;

    const ringR = Math.sqrt(Math.max(0, 1 - z * z));
    const theta = i * GOLDEN_ANGLE;
    const x = Math.cos(theta) * ringR;
    const y = Math.sin(theta) * ringR;

    const cx = 32 + x * (ballR - 1.2);
    const cy = 32 + y * (ballR - 1.2);
    const rx = holeR;
    const ry = Math.max(0.7, holeR * z);
    const angleDeg = (Math.atan2(y, x) * 180) / Math.PI + 90;

    holes.push({ cx, cy, rx, ry, angleDeg, depth: z });
  }

  return holes;
})();

export function TrajectoryCurveDisplay({
  previewShot,
  latestShot,
}: TrajectoryCurveDisplayProps) {
  const active = latestShot ?? previewShot;

  // Dynamic Y-axis ceiling so high lobs stay cleanly inside the chart
  const peakZ = Math.max(
    previewShot.maxHeightFt,
    latestShot?.maxHeightFt ?? 0,
    10,
  );
  const maxZFt = Math.ceil((peakZ + 1.5) / 2) * 2;

  // SVG plot geometry (viewBox 460 x 195)
  const plotLeft = 36;
  const plotRight = 444;
  const plotTop = 18;
  const plotBottom = 160;
  const plotW = plotRight - plotLeft;
  const plotH = plotBottom - plotTop;

  const toX = (yFt: number) =>
    plotLeft +
    ((Math.min(Math.max(yFt, MIN_Y_FT), MAX_Y_FT) - MIN_Y_FT) /
      (MAX_Y_FT - MIN_Y_FT)) *
      plotW;
  const toY = (zFt: number) =>
    plotBottom - (Math.min(Math.max(zFt, 0), maxZFt) / maxZFt) * plotH;

  const buildPolyline = (shot: SimulatedShotResult) =>
    shot.trajectory
      .map((pt) => `${toX(pt.y).toFixed(1)},${toY(pt.z).toFixed(1)}`)
      .join(' ');

  const previewPoints = buildPolyline(previewShot);
  const latestPoints = latestShot ? buildPolyline(latestShot) : null;

  const apex = active.trajectory.reduce(
    (best, pt) => (pt.z > best.z ? pt : best),
    active.trajectory[0] ?? { t: 0, x: 0, y: 0, z: 0 },
  );

  const zTicks: number[] = [];
  const zStep = maxZFt <= 12 ? 3 : maxZFt <= 20 ? 4 : 6;
  for (let z = 0; z <= maxZFt; z += zStep) {
    zTicks.push(z);
  }

  const yTicks = [0, 11, NET_Y_FT, NET_Y_FT + NVZ_DEPTH_FT, COURT_LENGTH_FT];

  return (
    <div className="telemetry-visuals">
      <div className="subpanel">
        <div className="subpanel-head">
          <div>
            <span className="card-kicker">Side Profile (Y vs Z)</span>
            <h3>Trajectory Curve</h3>
          </div>
          <div className="legend-row">
            <span className="legend-item">
              <span className="legend-swatch preview" />
              Preview
            </span>
            {latestShot && (
              <span className="legend-item">
                <span
                  className={`legend-swatch actual ${latestShot.outcome === 'net' ? 'net' : ''}`}
                />
                Shot #{latestShot.shotNumber}
              </span>
            )}
          </div>
        </div>

        <svg
          className="traj-svg"
          viewBox="0 0 460 195"
          role="img"
          aria-label="Side-view pickleball trajectory elevation curve over the 3 foot net at 22 feet"
        >
          {zTicks.map((z) => (
            <g key={`z-${z}`}>
              <line
                x1={plotLeft}
                y1={toY(z)}
                x2={plotRight}
                y2={toY(z)}
                stroke="#253654"
                strokeWidth="1"
                strokeDasharray={z === 0 ? undefined : '3 3'}
              />
              <text
                x={plotLeft - 6}
                y={toY(z) + 3.5}
                textAnchor="end"
                className="axis-label"
              >
                {z}ft
              </text>
            </g>
          ))}

          {/* Court ground segments: Kitchen (22..29) and Deep (29..44) */}
          <rect
            x={toX(NET_Y_FT)}
            y={plotBottom - 4}
            width={toX(NET_Y_FT + NVZ_DEPTH_FT) - toX(NET_Y_FT)}
            height={4}
            fill="rgba(56, 189, 248, 0.55)"
          />
          <rect
            x={toX(NET_Y_FT + NVZ_DEPTH_FT)}
            y={plotBottom - 4}
            width={toX(COURT_LENGTH_FT) - toX(NET_Y_FT + NVZ_DEPTH_FT)}
            height={4}
            fill="rgba(52, 211, 153, 0.5)"
          />

          {/* Baseline marker at Y = 44 ft */}
          <line
            x1={toX(COURT_LENGTH_FT)}
            y1={plotTop}
            x2={toX(COURT_LENGTH_FT)}
            y2={plotBottom}
            stroke="#93a7c8"
            strokeOpacity="0.45"
            strokeWidth="1.2"
            strokeDasharray="4 4"
          />
          <text
            x={toX(COURT_LENGTH_FT)}
            y={plotTop + 10}
            textAnchor="middle"
            className="axis-label"
          >
            Baseline 44ft
          </text>

          {/* Net at Y = 22 ft: 36" at posts (subtle post line) dipping to 34" at center */}
          <line
            x1={toX(NET_Y_FT)}
            y1={toY(0)}
            x2={toX(NET_Y_FT)}
            y2={toY(NET_POST_HEIGHT_FT)}
            stroke="#94a3b8"
            strokeOpacity="0.65"
            strokeWidth="2"
            strokeDasharray="2 2"
          />
          <line
            x1={toX(NET_Y_FT)}
            y1={toY(0)}
            x2={toX(NET_Y_FT)}
            y2={toY(active.netTapeHeightFt)}
            stroke="#d9f94b"
            strokeWidth="3"
            strokeLinecap="round"
          />
          <circle
            cx={toX(NET_Y_FT)}
            cy={toY(active.netTapeHeightFt)}
            r="3"
            fill="#d9f94b"
          />
          <text
            x={toX(NET_Y_FT) + 6}
            y={toY(NET_POST_HEIGHT_FT) - 2}
            className="axis-label accent"
          >
            Net {(active.netTapeHeightFt * 12).toFixed(1)}" ({Math.round(NET_CENTER_HEIGHT_FT * 12)}"–{Math.round(NET_POST_HEIGHT_FT * 12)}")
          </text>

          {/* X-axis distance ticks */}
          {yTicks.map((y) => (
            <text
              key={`y-${y}`}
              x={toX(y)}
              y={plotBottom + 15}
              textAnchor="middle"
              className="axis-label"
            >
              {y}ft
            </text>
          ))}

          {/* Baseline marker at Y = 0 ft (flush with machine front edge) */}
          <line
            x1={toX(0)}
            y1={plotTop}
            x2={toX(0)}
            y2={plotBottom}
            stroke="#93a7c8"
            strokeOpacity="0.3"
            strokeWidth="1"
            strokeDasharray="3 3"
          />

          {/* Spinshot machine side profile behind baseline: 18" deep (-1.5..0 ft),
              19" cabinet from 2.5" to 21.5" above ground, ball release at (-5", 11") */}
          <g aria-label="Spinshot machine side profile at baseline">
            {/* Base / foot between ground and cabinet (2.5" high) */}
            <rect
              x={toX(-MACHINE_DEPTH_FT * 0.65)}
              y={toY(MACHINE_FOOT_HEIGHT_FT)}
              width={toX(-MACHINE_DEPTH_FT * 0.35) - toX(-MACHINE_DEPTH_FT * 0.65)}
              height={toY(0) - toY(MACHINE_FOOT_HEIGHT_FT)}
              fill="#64748b"
            />
            {/* Main cabinet (18" deep x 19" tall, top at 21.5") */}
            <rect
              x={toX(-MACHINE_DEPTH_FT)}
              y={toY(MACHINE_TOTAL_HEIGHT_FT)}
              width={toX(0) - toX(-MACHINE_DEPTH_FT)}
              height={toY(MACHINE_FOOT_HEIGHT_FT) - toY(MACHINE_TOTAL_HEIGHT_FT)}
              rx="1.5"
              fill="#1e293b"
              stroke="#94a3b8"
              strokeWidth="1.2"
            />
            {/* Front face edge flush with baseline Y = 0 */}
            <line
              x1={toX(0)}
              y1={toY(MACHINE_TOTAL_HEIGHT_FT)}
              x2={toX(0)}
              y2={toY(MACHINE_FOOT_HEIGHT_FT)}
              stroke="#d9f94b"
              strokeWidth="1.5"
            />
          </g>

          {/* Live deterministic preview curve */}
          <polyline
            fill="none"
            stroke="#38bdf8"
            strokeOpacity="0.7"
            strokeWidth="2"
            strokeDasharray="5 4"
            points={previewPoints}
          />

          {/* Latest fired shot trajectory curve */}
          {latestPoints && latestShot && (
            <>
              <polyline
                fill="none"
                stroke={latestShot.outcome === 'net' ? '#f87171' : '#d9f94b'}
                strokeWidth="2.6"
                strokeLinecap="round"
                strokeLinejoin="round"
                points={latestPoints}
              />
              <circle
                cx={toX(
                  latestShot.clearedNet
                    ? latestShot.nominalLanding.y
                    : NET_Y_FT,
                )}
                cy={toY(
                  latestShot.clearedNet
                    ? 0
                    : (latestShot.netHeightFt ?? 0),
                )}
                r="4.5"
                fill={latestShot.outcome === 'net' ? '#f87171' : '#34d399'}
                stroke="#ffffff"
                strokeWidth="1.4"
              />
            </>
          )}

          {/* Internal ball release point: 5" back from front edge, 11" up from ground */}
          <circle
            cx={toX(LAUNCH_Y_FT)}
            cy={toY(LAUNCH_HEIGHT_FT)}
            r="3"
            fill="#d9f94b"
            stroke="#0b1320"
            strokeWidth="0.9"
          />

          {/* Apex callout */}
          <circle
            cx={toX(apex.y)}
            cy={toY(apex.z)}
            r="3"
            fill="#eef4ff"
            fillOpacity="0.9"
          />
          <text
            x={Math.min(Math.max(toX(apex.y), plotLeft + 38), plotRight - 42)}
            y={Math.max(toY(apex.z) - 7, plotTop + 10)}
            textAnchor="middle"
            className="axis-label bright"
          >
            Apex {active.maxHeightFt.toFixed(1)}ft
          </text>
        </svg>

        <div className="traj-footer">
          <span>
            Launch: <strong>{active.launchElevationDeg.toFixed(1)}°</strong> ·{' '}
            <strong>{(active.launchSpeedFtPerSec * 0.6818).toFixed(1)} mph</strong>
          </span>
          <span>
            Flight: <strong>{active.flightTimeSec.toFixed(2)}s</strong> · Net:{' '}
            <strong>
              {active.netHeightFt !== null
                ? `${active.netHeightFt.toFixed(2)} ft`
                : 'Short'}
            </strong>
          </span>
        </div>
      </div>
    </div>
  );
}

export function BallSpinDisplay({ previewShot }: BallSpinDisplayProps) {
  const spinRpm = previewShot.spinRpm;
  const absRpm = Math.abs(spinRpm);
  const spinType =
    spinRpm > 40 ? 'Topspin' : spinRpm < -40 ? 'Backspin' : 'Flat';
  const spinDirection = spinRpm > 40 ? 'cw' : spinRpm < -40 ? 'ccw' : 'none';
  const spinDurationSec =
    absRpm > 40 ? Math.max(0.4, Math.min(3.2, 1300 / absRpm)) : 0;
  const spinDialPct = ((previewShot.command.spin + 9) / 18) * 100;
  const horizNorm = (previewShot.command.horiz - 10) / 10;
  const axisTiltDeg = Math.round(horizNorm * 9.2);

  // Normalized spin strength [0..1] and physical Magnus acceleration strength [0..1]
  const spinStrength = Math.min(1, absRpm / MAX_SPIN_RPM);
  const omegaRadS = (absRpm * 2 * Math.PI) / 60;
  const speedFtS = Math.max(previewShot.launchSpeedFtPerSec, 1);
  const spinRatio = (BALL_RADIUS_FT * omegaRadS) / speedFtS;
  const cl =
    omegaRadS > 1e-6
      ? (MAGNUS_COEFF_SCALE * spinRatio) / (0.35 + spinRatio)
      : 0;
  const qFactor =
    (0.5 * AIR_DENSITY_SLUGS_FT3 * BALL_AREA_FT2) / BALL_MASS_SLUGS;
  const magnusAccelFtS2 = qFactor * cl * speedFtS * speedFtS;
  const magnusG = magnusAccelFtS2 / GRAVITY_FT_S2;
  const magnusStrength = Math.min(1, magnusAccelFtS2 / MAX_MAGNUS_ACCEL_FT_S2);

  // Stage geometry (viewBox 180 x 158): ball centered at (90, 79), visual radius 27
  const cx = 90;
  const cy = 79;
  const rArc = 34;

  // Spin arc vector: angular sweep grows from 24° to 144° with spinStrength
  // Topspin (cw): hugs top of ball (opposite downward Magnus vector)
  // Backspin (ccw): hugs bottom of ball (opposite upward Magnus vector)
  const sweepDeg = spinDirection === 'none' ? 0 : 24 + spinStrength * 120;
  const headTrimDeg = 8; // Stop stroke slightly before tip so arrowhead stays crisp
  const degToRad = (d: number) => (d * Math.PI) / 180;

  let spinArcPath = '';
  let spinArrowPoints = '';
  if (spinDirection === 'cw') {
    const startRad = degToRad(-90 - sweepDeg / 2);
    const strokeEndRad = degToRad(-90 + sweepDeg / 2 - headTrimDeg);
    const tipRad = degToRad(-90 + sweepDeg / 2);

    const sx = cx + rArc * Math.cos(startRad);
    const sy = cy + rArc * Math.sin(startRad);
    const ex = cx + rArc * Math.cos(strokeEndRad);
    const ey = cy + rArc * Math.sin(strokeEndRad);
    spinArcPath = `M ${sx.toFixed(2)} ${sy.toFixed(2)} A ${rArc} ${rArc} 0 0 1 ${ex.toFixed(2)} ${ey.toFixed(2)}`;

    const tipX = cx + rArc * Math.cos(tipRad);
    const tipY = cy + rArc * Math.sin(tipRad);
    const tx = -Math.sin(tipRad);
    const ty = Math.cos(tipRad);
    const nx = Math.cos(tipRad);
    const ny = Math.sin(tipRad);
    const b1x = tipX - 8 * tx + 4.2 * nx;
    const b1y = tipY - 8 * ty + 4.2 * ny;
    const b2x = tipX - 8 * tx - 4.2 * nx;
    const b2y = tipY - 8 * ty - 4.2 * ny;
    spinArrowPoints = `${tipX.toFixed(2)},${tipY.toFixed(2)} ${b1x.toFixed(2)},${b1y.toFixed(2)} ${b2x.toFixed(2)},${b2y.toFixed(2)}`;
  } else if (spinDirection === 'ccw') {
    const startRad = degToRad(90 + sweepDeg / 2);
    const strokeEndRad = degToRad(90 - sweepDeg / 2 + headTrimDeg);
    const tipRad = degToRad(90 - sweepDeg / 2);

    const sx = cx + rArc * Math.cos(startRad);
    const sy = cy + rArc * Math.sin(startRad);
    const ex = cx + rArc * Math.cos(strokeEndRad);
    const ey = cy + rArc * Math.sin(strokeEndRad);
    spinArcPath = `M ${sx.toFixed(2)} ${sy.toFixed(2)} A ${rArc} ${rArc} 0 0 0 ${ex.toFixed(2)} ${ey.toFixed(2)}`;

    const tipX = cx + rArc * Math.cos(tipRad);
    const tipY = cy + rArc * Math.sin(tipRad);
    const tx = Math.sin(tipRad);
    const ty = -Math.cos(tipRad);
    const nx = Math.cos(tipRad);
    const ny = Math.sin(tipRad);
    const b1x = tipX - 8 * tx + 4.2 * nx;
    const b1y = tipY - 8 * ty + 4.2 * ny;
    const b2x = tipX - 8 * tx - 4.2 * nx;
    const b2y = tipY - 8 * ty - 4.2 * ny;
    spinArrowPoints = `${tipX.toFixed(2)},${tipY.toFixed(2)} ${b1x.toFixed(2)},${b1y.toFixed(2)} ${b2x.toFixed(2)},${b2y.toFixed(2)}`;
  }

  const magnusLen = spinDirection === 'none' ? 0 : 8 + magnusStrength * 30; // 8..38 px
  const magnusStartY = spinDirection === 'cw' ? 112 : 46;
  const magnusEndY =
    spinDirection === 'cw'
      ? magnusStartY + magnusLen
      : spinDirection === 'ccw'
        ? magnusStartY - magnusLen
        : magnusStartY;

  const vectorColor = spinDirection === 'cw' ? '#f97316' : '#38bdf8';

  return (
    <div className="subpanel spin-subpanel">
      <div className="subpanel-head">
        <div>
          <span className="card-kicker">40-Hole Ball · Vectors</span>
          <h3>Ball Spin</h3>
        </div>
        <span className={`spin-badge ${spinType.toLowerCase()}`}>
          {spinType}
        </span>
      </div>

      <div className="spin-display compact">
        <div
          className="spin-stage"
          aria-label={`40-hole pickleball (20 visible) spinning at ${Math.round(spinRpm)} RPM ${spinType}`}
        >
          <svg className="spin-overlay" viewBox="0 0 180 158">
            {/* Subtle flight direction reference in top-left */}
            <text x="10" y="16" className="axis-label">
              Flight →
            </text>
            <line
              x1="10"
              y1="22"
              x2="44"
              y2="22"
              stroke="#93a7c8"
              strokeWidth="1.4"
              strokeOpacity="0.65"
            />
            <polygon
              points="49,22 42,19 42,25"
              fill="#93a7c8"
              fillOpacity="0.7"
            />

            {/* Spin arc vector: length (angular sweep) scales with |RPM| */}
            {spinDirection !== 'none' && (
              <g>
                <path
                  d={spinArcPath}
                  fill="none"
                  stroke="#d9f94b"
                  strokeWidth="2.6"
                  strokeLinecap="round"
                />
                <polygon points={spinArrowPoints} fill="#d9f94b" />
                <text
                  x={cx}
                  y={spinDirection === 'cw' ? cy - rArc - 7 : cy + rArc + 14}
                  textAnchor="middle"
                  className="axis-label accent"
                >
                  Spin
                </text>
              </g>
            )}

            {/* Magnus force vector: vertical from ball rim, length scales with physical Magnus acceleration */}
            {spinDirection !== 'none' && (
              <g>
                <line
                  x1={cx}
                  y1={magnusStartY}
                  x2={cx}
                  y2={
                    spinDirection === 'cw'
                      ? magnusEndY - 6
                      : magnusEndY + 6
                  }
                  stroke={vectorColor}
                  strokeWidth="2.6"
                  strokeLinecap="round"
                />
                <polygon
                  points={
                    spinDirection === 'cw'
                      ? `${cx},${magnusEndY} ${cx - 4.4},${magnusEndY - 8} ${cx + 4.4},${magnusEndY - 8}`
                      : `${cx},${magnusEndY} ${cx - 4.4},${magnusEndY + 8} ${cx + 4.4},${magnusEndY + 8}`
                  }
                  fill={vectorColor}
                />
                <text
                  x={cx + 9}
                  y={
                    spinDirection === 'cw'
                      ? Math.min(magnusStartY + magnusLen * 0.6 + 3, 152)
                      : Math.max(magnusStartY - magnusLen * 0.55 + 3, 14)
                  }
                  className="axis-label bright"
                >
                  Magnus
                </text>
              </g>
            )}
          </svg>

          {/* 40-hole outdoor pickleball (20 front-hemisphere holes rendered) */}
          <div
            className={`spin-ball ${spinDirection}`}
            style={
              spinDurationSec > 0
                ? ({
                    '--spin-duration': `${spinDurationSec.toFixed(2)}s`,
                  } as CSSProperties)
                : undefined
            }
          >
            <svg viewBox="0 0 64 64" width="54" height="54">
              <defs>
                <radialGradient id="pbGrad" cx="34%" cy="30%" r="70%">
                  <stop offset="0%" stopColor="#f2ff9a" />
                  <stop offset="62%" stopColor="#d9f94b" />
                  <stop offset="100%" stopColor="#7f9f16" />
                </radialGradient>
                <clipPath id="pbClip">
                  <circle cx="32" cy="32" r="28.2" />
                </clipPath>
              </defs>
              <circle
                cx="32"
                cy="32"
                r="29"
                fill="url(#pbGrad)"
                stroke="#0b1320"
                strokeWidth="1.8"
              />
              <g clipPath="url(#pbClip)">
                {VISIBLE_BALL_HOLES.map((hole, idx) => (
                  <ellipse
                    key={idx}
                    cx={hole.cx.toFixed(2)}
                    cy={hole.cy.toFixed(2)}
                    rx={hole.rx.toFixed(2)}
                    ry={hole.ry.toFixed(2)}
                    transform={`rotate(${hole.angleDeg.toFixed(1)} ${hole.cx.toFixed(2)} ${hole.cy.toFixed(2)})`}
                    fill="#0b1320"
                    fillOpacity={(0.78 + 0.22 * hole.depth).toFixed(2)}
                  />
                ))}
              </g>
            </svg>
          </div>
        </div>

        <div className="spin-stats">
          <div className="spin-rpm-readout">
            <span className="spin-rpm-num">
              {spinRpm > 0 ? `+${Math.round(spinRpm)}` : Math.round(spinRpm)}
            </span>
            <span className="spin-rpm-unit">RPM</span>
          </div>

          <div className="spin-meter">
            <div className="spin-meter-track">
              <div className="spin-meter-center" />
              <div
                className={`spin-meter-thumb ${spinType.toLowerCase()}`}
                style={{ left: `${spinDialPct}%` }}
              />
            </div>
            <div className="spin-meter-labels">
              <span>-9</span>
              <span>0</span>
              <span>+9</span>
            </div>
          </div>

          <div className="spin-kv-grid">
            <div>
              <span>Magnus</span>
              <strong>
                {spinDirection === 'cw'
                  ? `↓ ${magnusG.toFixed(2)}g`
                  : spinDirection === 'ccw'
                    ? `↑ ${magnusG.toFixed(2)}g`
                    : '0.00g'}
              </strong>
            </div>
            <div>
              <span>Axis Tilt</span>
              <strong>
                {axisTiltDeg > 0 ? `+${axisTiltDeg}°` : `${axisTiltDeg}°`}
              </strong>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
