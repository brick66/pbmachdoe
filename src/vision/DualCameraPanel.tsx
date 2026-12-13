import { useEffect, useState } from 'react';
import {
  dualCameraSync,
  generateRoomCode,
  getRoomChannelName,
  isValidRoomCode,
  normalizeRoomCode,
  type CameraRole,
  type FusedBounceReading,
  type SideCameraEvent,
  type SideCameraEventType,
  type SyncConnectionStatus,
} from './cameraSync';

export interface DualCameraPanelProps {
  enabled: boolean;
  onToggleEnabled: (next: boolean) => void;
  role: CameraRole;
  onRoleChange: (next: CameraRole) => void;
  transportMode: 'simulator' | 'ble';
  lastSideEvent: SideCameraEvent | null;
  lastFusedReading: FusedBounceReading | null;
  onLog: (msg: string) => void;
}

function statusPillClass(status: SyncConnectionStatus): string {
  if (status === 'paired' || status === 'paired_relay') return 'ok';
  if (status === 'error') return 'err';
  return '';
}

function statusLabel(status: SyncConnectionStatus): string {
  switch (status) {
    case 'disabled':
      return 'Disabled (Single-Cam)';
    case 'waiting_peer':
      return 'Waiting for Peer';
    case 'single_fallback':
      return 'Single-Cam Fallback';
    case 'signaling':
      return 'Signaling (Supabase)';
    case 'connecting_rtc':
      return 'WebRTC Handshake';
    case 'paired':
      return 'Paired (WebRTC P2P)';
    case 'paired_relay':
      return 'Paired (Realtime Relay)';
    case 'error':
      return 'Sync Error';
  }
}

export function DualCameraPanel({
  enabled,
  onToggleEnabled,
  role,
  onRoleChange,
  transportMode,
  lastSideEvent,
  lastFusedReading,
  onLog,
}: DualCameraPanelProps) {
  const [roomCode, setRoomCode] = useState<string>(() => generateRoomCode());
  const [status, setStatus] = useState<SyncConnectionStatus>(
    dualCameraSync.status,
  );
  const [statusDetail, setStatusDetail] = useState<string>('');
  const [busy, setBusy] = useState(false);

  // Secondary Side View manual/test telemetry state
  const [sideY, setSideY] = useState(33.5);
  const [sideClearance, setSideClearance] = useState(1.2);

  useEffect(() => {
    return dualCameraSync.onStatusChange((nextStatus, detail) => {
      setStatus(nextStatus);
      setStatusDetail(detail ?? '');
      if (detail) {
        onLog(`DualCam: ${detail}`);
      }
    });
  }, [onLog]);

  const handleToggle = async (next: boolean) => {
    if (!next) {
      await dualCameraSync.disconnect(true);
    }
    onToggleEnabled(next);
  };

  const handleConnectRoom = async () => {
    if (!isValidRoomCode(roomCode)) {
      setStatusDetail('Enter a 4-digit room code (0000–9999).');
      return;
    }
    setBusy(true);
    try {
      await dualCameraSync.connect(role, roomCode);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setStatusDetail(msg);
      onLog(`DualCam ERR: ${msg}`);
    } finally {
      setBusy(false);
    }
  };

  const handleDisconnectRoom = async () => {
    setBusy(true);
    try {
      await dualCameraSync.disconnect(false);
      setStatus('single_fallback');
      setStatusDetail('Disconnected — single-camera fallback active.');
    } finally {
      setBusy(false);
    }
  };

  const sendTelemetry = (type: SideCameraEventType, localSim = false) => {
    const event: SideCameraEvent = {
      type,
      bounceY_ft:
        type === 'NET_HIT'
          ? undefined
          : type === 'LONG_OOB'
            ? Math.max(45.2, sideY)
            : sideY,
      netClearance_ft: type === 'NET_HIT' ? -0.25 : sideClearance,
      timestamp: performance.now(),
    };

    if (localSim) {
      dualCameraSync.emitSimulatedSideEvent(event);
      onLog(`Sim SideCam -> ${type} (Y=${event.bounceY_ft?.toFixed(1) ?? 'NET'} ft)`);
      return;
    }

    const ok = dualCameraSync.sendSideEvent(event);
    onLog(
      ok
        ? `WebRTC TX -> ${type} (Y=${event.bounceY_ft?.toFixed(1) ?? 'NET'} ft)`
        : 'WebRTC DataChannel not open yet',
    );
  };

  const isRoomActive =
    status === 'waiting_peer' ||
    status === 'signaling' ||
    status === 'connecting_rtc' ||
    status === 'paired' ||
    status === 'paired_relay' ||
    (enabled && status === 'single_fallback' && Boolean(dualCameraSync.roomCode));

  return (
    <section className="card dualcam-card">
      <div className="card-header">
        <div>
          <span className="card-kicker">
            WebRTC RTCDataChannel · Supabase Realtime Signaling
          </span>
          <h2>Dual-Camera Sync &amp; Role Selector</h2>
        </div>

        <div className="vision-badges">
          <div
            className="mode-toggle"
            role="group"
            aria-label="Dual camera enable toggle"
          >
            <button
              type="button"
              className={`mode-btn ${!enabled ? 'active' : ''}`}
              aria-pressed={!enabled}
              onClick={() => void handleToggle(false)}
            >
              Single Camera
            </button>
            <button
              type="button"
              className={`mode-btn ${enabled ? 'active live' : ''}`}
              aria-pressed={enabled}
              onClick={() => void handleToggle(true)}
            >
              Dual Camera
            </button>
          </div>

          <span className="pill">
            <span className={`pill-dot ${statusPillClass(status)}`} />
            {statusLabel(enabled ? status : 'disabled')}
          </span>
        </div>
      </div>

      {!enabled ? (
        <div className="vision-hint">
          Dual-camera sync is disabled — running in single-camera Primary (End
          View + BLE) mode. Enable <strong>Dual Camera</strong> anytime to
          pair a Secondary Side View phone over WebRTC.
        </div>
      ) : (
        <>
          <div className="dualcam-controls">
            <div className="field">
              <label>Device Role</label>
              <div
                className="mode-toggle"
                role="group"
                aria-label="Camera role selector"
              >
                <button
                  type="button"
                  className={`mode-btn ${role === 'primary' ? 'active' : ''}`}
                  aria-pressed={role === 'primary'}
                  onClick={() => onRoleChange('primary')}
                >
                  Primary (End View + BLE)
                </button>
                <button
                  type="button"
                  className={`mode-btn ${role === 'secondary' ? 'active live' : ''}`}
                  aria-pressed={role === 'secondary'}
                  onClick={() => onRoleChange('secondary')}
                >
                  Secondary (Side View)
                </button>
              </div>
            </div>

            <div className="room-code-group">
              <div className="field">
                <label htmlFor="room-code-input">
                  4-Digit Room Code{' '}
                  <strong>{getRoomChannelName(roomCode || '0000')}</strong>
                </label>
                <div className="btn-row">
                  <input
                    id="room-code-input"
                    type="text"
                    inputMode="numeric"
                    maxLength={4}
                    className="code-input"
                    value={roomCode}
                    onChange={(e) =>
                      setRoomCode(normalizeRoomCode(e.target.value))
                    }
                    placeholder="4829"
                  />
                  <button
                    type="button"
                    className="btn"
                    disabled={busy}
                    onClick={() => setRoomCode(generateRoomCode())}
                  >
                    New Code
                  </button>
                  {isRoomActive ? (
                    <button
                      type="button"
                      className="btn btn-danger"
                      disabled={busy}
                      onClick={() => void handleDisconnectRoom()}
                    >
                      Leave Room
                    </button>
                  ) : (
                    <button
                      type="button"
                      className="btn btn-primary"
                      disabled={busy || !isValidRoomCode(roomCode)}
                      onClick={() => void handleConnectRoom()}
                    >
                      Pair Room
                    </button>
                  )}
                </div>
              </div>
            </div>
          </div>

          {statusDetail && <div className="vision-hint">{statusDetail}</div>}

          {role === 'secondary' ? (
            <div className="subpanel">
              <div className="subpanel-head">
                <div>
                  <span className="card-kicker">Secondary Device Stream</span>
                  <h3>Side View Telemetry Emitter</h3>
                </div>
                <span className="pill">ordered: false · maxRetransmits: 0</span>
              </div>

              <div className="slider-grid">
                <div className="field">
                  <label htmlFor="side-y-range">
                    Side Bounce Y <strong>{sideY.toFixed(1)} ft</strong>
                  </label>
                  <input
                    id="side-y-range"
                    type="range"
                    min={22}
                    max={48}
                    step={0.5}
                    value={sideY}
                    onChange={(e) => setSideY(Number(e.target.value))}
                  />
                </div>
                <div className="field">
                  <label htmlFor="side-clr-range">
                    Net Clearance{' '}
                    <strong>{sideClearance.toFixed(2)} ft</strong>
                  </label>
                  <input
                    id="side-clr-range"
                    type="range"
                    min={0}
                    max={6}
                    step={0.1}
                    value={sideClearance}
                    onChange={(e) => setSideClearance(Number(e.target.value))}
                  />
                </div>
              </div>

              <div className="btn-row">
                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={() => sendTelemetry('IN_BOUNDS')}
                >
                  Stream IN_BOUNDS
                </button>
                <button
                  type="button"
                  className="btn btn-danger"
                  onClick={() => sendTelemetry('NET_HIT')}
                >
                  Stream NET_HIT
                </button>
                <button
                  type="button"
                  className="btn"
                  onClick={() => sendTelemetry('LONG_OOB')}
                >
                  Stream LONG_OOB
                </button>
              </div>
            </div>
          ) : (
            <div className="vision-metrics">
              <div className="metric">
                <div className="metric-label">Fusion Mode</div>
                <div
                  className={`metric-val ${lastFusedReading?.fused ? 'ok' : ''}`}
                >
                  {lastFusedReading?.fused
                    ? 'Fused (End X + Side Y)'
                    : 'Single-Cam Fallback'}
                </div>
              </div>
              <div className="metric">
                <div className="metric-label">Last Side Packet</div>
                <div className="metric-val">
                  {lastSideEvent
                    ? `${lastSideEvent.type}${
                        lastSideEvent.bounceY_ft !== undefined
                          ? ` · Y=${lastSideEvent.bounceY_ft.toFixed(1)}ft`
                          : ''
                      }`
                    : 'None yet'}
                </div>
              </div>
              {transportMode === 'simulator' && (
                <div className="metric">
                  <div className="metric-label">Local Fusion Test</div>
                  <div className="btn-row" style={{ marginTop: '0.25rem' }}>
                    <button
                      type="button"
                      className="btn"
                      style={{ padding: '0.28rem 0.55rem', fontSize: '0.74rem' }}
                      onClick={() => sendTelemetry('IN_BOUNDS', true)}
                    >
                      Sim IN
                    </button>
                    <button
                      type="button"
                      className="btn btn-danger"
                      style={{ padding: '0.28rem 0.55rem', fontSize: '0.74rem' }}
                      onClick={() => sendTelemetry('NET_HIT', true)}
                    >
                      Sim NET
                    </button>
                    <button
                      type="button"
                      className="btn"
                      style={{ padding: '0.28rem 0.55rem', fontSize: '0.74rem' }}
                      onClick={() => sendTelemetry('LONG_OOB', true)}
                    >
                      Sim LONG
                    </button>
                  </div>
                </div>
              )}
            </div>
          )}
        </>
      )}
    </section>
  );
}
