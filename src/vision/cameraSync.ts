import type { RealtimeChannel } from '@supabase/supabase-js';
import { isSupabaseConfigured, supabase } from '../lib/supabase.ts';

export type CameraRole = 'primary' | 'secondary';

export type SideCameraEventType = 'IN_BOUNDS' | 'NET_HIT' | 'LONG_OOB';

export interface SideCameraEvent {
  type: SideCameraEventType;
  bounceY_ft?: number;
  netClearance_ft?: number;
  timestamp: number;
}

export type SyncConnectionStatus =
  | 'disabled'
  | 'waiting_peer'
  | 'single_fallback'
  | 'signaling'
  | 'connecting_rtc'
  | 'paired'
  | 'paired_relay'
  | 'error';

export interface EndCameraReading {
  actualX: number;
  actualY: number;
  timestampMs: number;
}

export interface FusedBounceReading {
  type: 'IN_BOUNDS' | 'NET_HIT' | 'LONG_OOB' | 'WIDE_OOB';
  actualX: number;
  actualY: number;
  netClearance_ft?: number;
  timestampMs: number;
  fused: boolean;
  sources: {
    endView: boolean;
    sideView: boolean;
  };
}

type SignalMessage =
  | { kind: 'peer-ready'; senderId: string; role: CameraRole }
  | { kind: 'offer'; senderId: string; sdp: RTCSessionDescriptionInit }
  | { kind: 'answer'; senderId: string; sdp: RTCSessionDescriptionInit }
  | { kind: 'ice-candidate'; senderId: string; candidate: RTCIceCandidateInit }
  | { kind: 'relay-event'; senderId: string; event: SideCameraEvent }
  | { kind: 'relay-ack'; senderId: string }
  | { kind: 'bye'; senderId: string };

const ICE_SERVERS: RTCIceServer[] = [
  { urls: 'stun:stun.l.google.com:19302' },
  { urls: 'stun:stun1.l.google.com:19302' },
  { urls: 'stun:stun2.l.google.com:19302' },
];

export const DATA_CHANNEL_LABEL = 'spinshot-side-telemetry';
export const DATA_CHANNEL_CONFIG: RTCDataChannelInit = {
  ordered: false,
  maxRetransmits: 0,
};

export function generateRoomCode(): string {
  return String(Math.floor(1000 + Math.random() * 9000));
}

export function normalizeRoomCode(raw: string): string {
  return raw.replace(/\D/g, '').slice(0, 4);
}

export function isValidRoomCode(code: string): boolean {
  return /^\d{4}$/.test(code);
}

export function getRoomChannelName(code: string): string {
  return `spinshot-room-${normalizeRoomCode(code)}`;
}

/**
 * Fuses End View lateral X reading with Side View depth Y / net clearance telemetry.
 * Falls back cleanly to single-camera End View when no Secondary phone is paired or
 * no fresh Side View packet has arrived within maxSkewMs.
 */
export function fuseDualCameraReading(
  endView: EndCameraReading | null,
  sideEvent: SideCameraEvent | null,
  maxSkewMs = 750,
): FusedBounceReading | null {
  const hasFreshSide =
    sideEvent !== null &&
    (!endView || Math.abs(endView.timestampMs - sideEvent.timestamp) <= maxSkewMs);

  if (hasFreshSide && sideEvent) {
    const x = endView ? endView.actualX : 0;
    const y =
      sideEvent.type === 'NET_HIT'
        ? 22
        : (sideEvent.bounceY_ft ?? endView?.actualY ?? 22);

    const type: FusedBounceReading['type'] =
      sideEvent.type === 'NET_HIT'
        ? 'NET_HIT'
        : sideEvent.type === 'LONG_OOB'
          ? 'LONG_OOB'
          : Math.abs(x) > 10
            ? 'WIDE_OOB'
            : 'IN_BOUNDS';

    return {
      type,
      actualX: x,
      actualY: y,
      netClearance_ft: sideEvent.netClearance_ft,
      timestampMs: sideEvent.timestamp,
      fused: Boolean(endView),
      sources: {
        endView: Boolean(endView),
        sideView: true,
      },
    };
  }

  // Single-camera fallback (End View only)
  if (!endView) {
    return null;
  }

  let type: FusedBounceReading['type'];
  if (endView.actualY < 22) {
    type = 'NET_HIT';
  } else if (endView.actualY > 44) {
    type = 'LONG_OOB';
  } else if (Math.abs(endView.actualX) > 10) {
    type = 'WIDE_OOB';
  } else {
    type = 'IN_BOUNDS';
  }

  return {
    type,
    actualX: endView.actualX,
    actualY: endView.actualY,
    timestampMs: endView.timestampMs,
    fused: false,
    sources: {
      endView: true,
      sideView: false,
    },
  };
}

export type SyncStatusListener = (
  status: SyncConnectionStatus,
  detail?: string,
) => void;
export type SideEventListener = (event: SideCameraEvent) => void;

export class DualCameraSync {
  private readonly senderId = `peer-${Math.random().toString(36).slice(2, 10)}`;
  private channel: RealtimeChannel | null = null;
  private pc: RTCPeerConnection | null = null;
  private dc: RTCDataChannel | null = null;
  private pendingRemoteCandidates: RTCIceCandidateInit[] = [];
  private peerBeaconTimer: ReturnType<typeof setInterval> | null = null;
  private rtcFallbackTimer: ReturnType<typeof setTimeout> | null = null;
  private peerDiscovered = false;

  private _enabled = false;
  private _role: CameraRole = 'primary';
  private _roomCode = '';
  private _status: SyncConnectionStatus = 'disabled';

  private readonly statusListeners = new Set<SyncStatusListener>();
  private readonly eventListeners = new Set<SideEventListener>();

  get enabled(): boolean {
    return this._enabled;
  }

  get role(): CameraRole {
    return this._role;
  }

  get roomCode(): string {
    return this._roomCode;
  }

  get status(): SyncConnectionStatus {
    return this._status;
  }

  get isPaired(): boolean {
    return (
      (this._status === 'paired' && this.dc?.readyState === 'open') ||
      this._status === 'paired_relay'
    );
  }

  onStatusChange(listener: SyncStatusListener): () => void {
    this.statusListeners.add(listener);
    return () => {
      this.statusListeners.delete(listener);
    };
  }

  onSideEvent(listener: SideEventListener): () => void {
    this.eventListeners.add(listener);
    return () => {
      this.eventListeners.delete(listener);
    };
  }

  /**
   * Connects to Supabase Realtime Broadcast channel `spinshot-room-<4-digit-code>`
   * and negotiates a low-latency unordered/unreliable WebRTC RTCDataChannel.
   * Buffers ICE candidates until remoteDescription is set and automatically falls
   * back to Supabase Realtime relay if strict cellular NAT blocks P2P ICE.
   */
  async connect(role: CameraRole, roomCode: string): Promise<void> {
    const cleanCode = normalizeRoomCode(roomCode);
    if (!isValidRoomCode(cleanCode)) {
      throw new Error('Room code must be a 4-digit number (e.g., 4829).');
    }

    await this.disconnect(false);

    this._enabled = true;
    this._role = role;
    this._roomCode = cleanCode;
    this.peerDiscovered = false;

    if (!isSupabaseConfigured || !supabase) {
      this.setStatus(
        'single_fallback',
        'Supabase env missing — running in single-camera fallback.',
      );
      return;
    }

    if (typeof RTCPeerConnection === 'undefined') {
      this.setStatus(
        'single_fallback',
        'WebRTC unavailable — running in single-camera fallback.',
      );
      return;
    }

    this.setStatus(
      'signaling',
      `Joining ${getRoomChannelName(cleanCode)} as ${role}...`,
    );

    const channelName = getRoomChannelName(cleanCode);
    const channel = supabase.channel(channelName, {
      config: {
        broadcast: { self: false },
      },
    });

    channel.on('broadcast', { event: 'signal' }, ({ payload }) => {
      void this.handleSignal(payload as SignalMessage);
    });

    this.channel = channel;

    await new Promise<void>((resolve, reject) => {
      channel.subscribe((status) => {
        if (status === 'SUBSCRIBED') {
          resolve();
        } else if (status === 'CHANNEL_ERROR' || status === 'TIMED_OUT') {
          reject(new Error(`Supabase Realtime channel ${status}`));
        }
      });
    });

    this.setStatus(
      'waiting_peer',
      role === 'primary'
        ? `Room ${cleanCode} ready — waiting for Secondary phone (single-cam active meanwhile)`
        : `Room ${cleanCode} ready — waiting for Primary device to connect`,
    );

    // Send immediate discovery beacon and repeat every 2.5s until paired
    const broadcastReady = () => {
      if (this.isPaired || !this.channel) {
        this.stopPeerBeacon();
        return;
      }
      if (!this.peerDiscovered) {
        void this.sendSignal({
          kind: 'peer-ready',
          senderId: this.senderId,
          role: this._role,
        });
      }
    };

    broadcastReady();
    this.peerBeaconTimer = setInterval(broadcastReady, 2500);
  }

  /**
   * Sends a Side View telemetry event over the low-latency WebRTC RTCDataChannel
   * (or Supabase Realtime relay if P2P ICE was blocked by symmetric cellular NAT).
   */
  sendSideEvent(event: SideCameraEvent): boolean {
    if (this.dc && this.dc.readyState === 'open') {
      this.dc.send(JSON.stringify(event));
      return true;
    }
    if (this._status === 'paired_relay' && this.channel) {
      void this.sendSignal({
        kind: 'relay-event',
        senderId: this.senderId,
        event,
      });
      return true;
    }
    return false;
  }

  /**
   * Local simulator helper to inject a Side View event directly into listeners
   * without requiring a second physical phone.
   */
  emitSimulatedSideEvent(event: SideCameraEvent): void {
    for (const listener of this.eventListeners) {
      listener(event);
    }
  }

  async disconnect(disable = true): Promise<void> {
    this.stopPeerBeacon();
    this.clearRtcFallbackTimer();
    this.peerDiscovered = false;

    if (this.channel) {
      try {
        await this.sendSignal({ kind: 'bye', senderId: this.senderId });
      } catch {
        // Ignore disconnect broadcast failures
      }
      if (supabase) {
        await supabase.removeChannel(this.channel);
      }
      this.channel = null;
    }

    this.closePeerConnection();

    if (disable) {
      this._enabled = false;
      this.setStatus('disabled', 'Dual camera disabled (single-camera mode)');
    }
  }

  private ensurePeerConnection(): RTCPeerConnection {
    if (this.pc) {
      return this.pc;
    }

    const pc = new RTCPeerConnection({ iceServers: ICE_SERVERS });

    pc.onicecandidate = (ev) => {
      if (ev.candidate) {
        void this.sendSignal({
          kind: 'ice-candidate',
          senderId: this.senderId,
          candidate: ev.candidate.toJSON(),
        });
      }
    };

    pc.oniceconnectionstatechange = () => {
      const iceState = pc.iceConnectionState;
      if (iceState === 'failed') {
        this.activateRelayFallback(
          'WebRTC P2P ICE blocked (likely cellular NAT) — switched to Supabase Realtime relay',
        );
      }
    };

    pc.onconnectionstatechange = () => {
      if (pc.connectionState === 'failed') {
        this.activateRelayFallback(
          'WebRTC P2P connection failed — switched to Supabase Realtime relay',
        );
      }
    };

    pc.ondatachannel = (ev) => {
      this.attachDataChannel(ev.channel);
    };

    this.pc = pc;
    return pc;
  }

  private attachDataChannel(channel: RTCDataChannel): void {
    this.dc = channel;

    channel.onopen = () => {
      this.stopPeerBeacon();
      this.clearRtcFallbackTimer();
      this.setStatus(
        'paired',
        `WebRTC P2P DataChannel live (${getRoomChannelName(this._roomCode)})`,
      );
    };

    channel.onclose = () => {
      if (this._enabled && this._status === 'paired') {
        this.peerDiscovered = false;
        this.setStatus(
          'waiting_peer',
          'DataChannel closed — waiting for peer to reconnect (single-cam active)',
        );
      }
    };

    channel.onmessage = (ev) => {
      try {
        const parsed = JSON.parse(String(ev.data)) as SideCameraEvent;
        this.dispatchSideEvent(parsed);
      } catch {
        // Ignore malformed datachannel payloads
      }
    };
  }

  private dispatchSideEvent(event: SideCameraEvent): void {
    if (
      event &&
      (event.type === 'IN_BOUNDS' ||
        event.type === 'NET_HIT' ||
        event.type === 'LONG_OOB') &&
      typeof event.timestamp === 'number'
    ) {
      for (const listener of this.eventListeners) {
        listener(event);
      }
    }
  }

  private async flushPendingCandidates(pc: RTCPeerConnection): Promise<void> {
    if (!pc.remoteDescription || this.pendingRemoteCandidates.length === 0) {
      return;
    }
    const queued = this.pendingRemoteCandidates.splice(0);
    for (const candidate of queued) {
      try {
        await pc.addIceCandidate(new RTCIceCandidate(candidate));
      } catch {
        // Ignore stale ICE candidates from superseded offers
      }
    }
  }

  private startRtcFallbackTimer(): void {
    this.clearRtcFallbackTimer();
    this.rtcFallbackTimer = setTimeout(() => {
      if (
        this._enabled &&
        this.peerDiscovered &&
        this._status === 'connecting_rtc' &&
        this.dc?.readyState !== 'open'
      ) {
        this.activateRelayFallback(
          'WebRTC P2P timed out (strict NAT/firewall) — paired via Supabase Realtime relay',
        );
      }
    }, 8000);
  }

  private activateRelayFallback(reason: string): void {
    if (!this._enabled || !this.channel) return;
    if (this._status === 'paired' || this._status === 'paired_relay') return;
    this.stopPeerBeacon();
    this.clearRtcFallbackTimer();
    this.closePeerConnection();
    this.setStatus('paired_relay', reason);
    void this.sendSignal({ kind: 'relay-ack', senderId: this.senderId });
  }

  private async initiateOffer(): Promise<void> {
    this.closePeerConnection();
    this.peerDiscovered = true;
    this.setStatus('connecting_rtc', 'Peer found — negotiating WebRTC DataChannel...');
    this.startRtcFallbackTimer();

    const pc = this.ensurePeerConnection();
    const dc = pc.createDataChannel(DATA_CHANNEL_LABEL, DATA_CHANNEL_CONFIG);
    this.attachDataChannel(dc);

    const offer = await pc.createOffer();
    await pc.setLocalDescription(offer);

    await this.sendSignal({
      kind: 'offer',
      senderId: this.senderId,
      sdp: offer,
    });
  }

  private async handleSignal(msg: SignalMessage): Promise<void> {
    if (!msg || msg.senderId === this.senderId) {
      return;
    }

    try {
      if (msg.kind === 'peer-ready') {
        if (this._role === 'primary' && msg.role === 'secondary') {
          if (!this.isPaired && this._status !== 'connecting_rtc') {
            await this.initiateOffer();
          }
        } else if (this._role === 'secondary' && msg.role === 'primary') {
          if (!this.isPaired && this._status !== 'connecting_rtc') {
            await this.sendSignal({
              kind: 'peer-ready',
              senderId: this.senderId,
              role: 'secondary',
            });
          }
        }
        return;
      }

      if (msg.kind === 'offer' && this._role === 'secondary') {
        this.closePeerConnection();
        this.peerDiscovered = true;
        this.setStatus('connecting_rtc', 'Received Primary offer — answering...');
        this.startRtcFallbackTimer();

        const pc = this.ensurePeerConnection();
        await pc.setRemoteDescription(new RTCSessionDescription(msg.sdp));
        await this.flushPendingCandidates(pc);

        const answer = await pc.createAnswer();
        await pc.setLocalDescription(answer);
        await this.sendSignal({
          kind: 'answer',
          senderId: this.senderId,
          sdp: answer,
        });
        return;
      }

      if (msg.kind === 'answer' && this._role === 'primary' && this.pc) {
        if (this.pc.signalingState === 'have-local-offer') {
          await this.pc.setRemoteDescription(new RTCSessionDescription(msg.sdp));
          await this.flushPendingCandidates(this.pc);
        }
        return;
      }

      if (msg.kind === 'ice-candidate') {
        if (this.pc && this.pc.remoteDescription) {
          await this.pc.addIceCandidate(new RTCIceCandidate(msg.candidate));
        } else {
          this.pendingRemoteCandidates.push(msg.candidate);
        }
        return;
      }

      if (msg.kind === 'relay-ack') {
        if (!this.isPaired && this._enabled) {
          this.stopPeerBeacon();
          this.clearRtcFallbackTimer();
          this.closePeerConnection();
          this.setStatus(
            'paired_relay',
            `Paired via Supabase Realtime relay (${getRoomChannelName(this._roomCode)})`,
          );
        }
        return;
      }

      if (msg.kind === 'relay-event') {
        this.dispatchSideEvent(msg.event);
        return;
      }

      if (msg.kind === 'bye') {
        this.peerDiscovered = false;
        this.clearRtcFallbackTimer();
        this.closePeerConnection();
        this.setStatus(
          'single_fallback',
          'Peer left room — single-camera fallback active',
        );
      }
    } catch (err) {
      const detail = err instanceof Error ? err.message : String(err);
      this.setStatus('error', `WebRTC signaling error: ${detail}`);
    }
  }

  private async sendSignal(payload: SignalMessage): Promise<void> {
    if (!this.channel) return;
    await this.channel.send({
      type: 'broadcast',
      event: 'signal',
      payload,
    });
  }

  private stopPeerBeacon(): void {
    if (this.peerBeaconTimer !== null) {
      clearInterval(this.peerBeaconTimer);
      this.peerBeaconTimer = null;
    }
  }

  private clearRtcFallbackTimer(): void {
    if (this.rtcFallbackTimer !== null) {
      clearTimeout(this.rtcFallbackTimer);
      this.rtcFallbackTimer = null;
    }
  }

  private closePeerConnection(): void {
    this.pendingRemoteCandidates = [];
    if (this.dc) {
      try {
        this.dc.close();
      } catch {
        // ignore
      }
      this.dc = null;
    }
    if (this.pc) {
      try {
        this.pc.close();
      } catch {
        // ignore
      }
      this.pc = null;
    }
  }

  private setStatus(next: SyncConnectionStatus, detail?: string): void {
    this._status = next;
    for (const listener of this.statusListeners) {
      listener(next, detail);
    }
  }
}

export const dualCameraSync = new DualCameraSync();
