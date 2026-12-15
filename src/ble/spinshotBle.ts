export const NUS_SERVICE_UUID = '6e400001-b5a3-f393-e0a9-e50e24dcca9e';
export const NUS_WRITE_CHAR_UUID = '6e400002-b5a3-f393-e0a9-e50e24dcca9e';
export const NUS_NOTIFY_CHAR_UUID = '6e400003-b5a3-f393-e0a9-e50e24dcca9e';

const EXTRA_OPTIONAL_SERVICES: BluetoothServiceUUID[] = [
  NUS_SERVICE_UUID,
  0xffe0,
  0xffe5,
  0xfff0,
  0x1800,
  0x1801,
  0x180a,
  0x180f,
];

/** Fire-and-forget diagnostic logger (never awaited before requestDevice so user gesture stays intact). */
export function postBleDebugLog(
  event: string,
  details: Record<string, unknown> = {},
): void {
  if (typeof window === 'undefined' || typeof fetch !== 'function') return;
  try {
    void fetch('/__ble-log', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ event, ...details }),
      keepalive: true,
    }).catch(() => undefined);
  } catch {
    // Ignore dev logger failures
  }
}

export const BLE_MAX_CHUNK_BYTES = 20;
export const BLE_CHUNK_DELAY_MS = 100;

export const CMD_START_STOP = new Uint8Array([0x50, 0x00]);
export const CMD_QUERY_STATUS = new Uint8Array([0x50, 0x4f]);
export const OPCODE_WRITE_DRILL = 0x51;
export const SHOTS_PER_DRILL_PACKET = 6;
export const BYTES_PER_SHOT = 5;
export const DRILL_PACKET_LENGTH =
  2 + SHOTS_PER_DRILL_PACKET * BYTES_PER_SHOT; // 32 bytes

export interface SpinshotShot {
  horiz: number;
  speed: number;
  spin: number;
  height: number;
  feed: number;
}

export type BleConnectionState = 'disconnected' | 'connecting' | 'connected';

export type BleNotificationListener = (payload: Uint8Array) => void;
export type BleStateListener = (
  state: BleConnectionState,
  deviceName: string | null,
) => void;

export interface ConnectOptions {
  acceptAllDevices?: boolean;
  namePrefix?: string;
}

export interface SpinshotBleTransport {
  readonly state: BleConnectionState;
  readonly deviceName: string | null;
  readonly isConnected: boolean;
  connect(options?: ConnectOptions): Promise<void>;
  disconnect(): Promise<void>;
  sendCommand(bytes: Uint8Array): Promise<void>;
  sendStartStop(): Promise<void>;
  queryStatus(): Promise<void>;
  writeSingleShotDrill(slot: number, shot: SpinshotShot): Promise<Uint8Array>;
  onNotification(listener: BleNotificationListener): () => void;
  onStateChange(listener: BleStateListener): () => void;
}

export interface SpinshotTelemetryUpdate {
  kind: 'version' | 'status' | 'text' | 'binary';
  ascii: string | null;
  firmwareVersion?: string;
  isRunning?: boolean | null;
  rawStatus?: string;
}

/**
 * Decodes a BLE notification payload as printable ASCII text (trimmed of trailing CR/LF),
 * or returns null if the payload contains non-printable binary bytes.
 */
export function decodeBleAscii(bytes: Uint8Array): string | null {
  if (bytes.byteLength === 0) return null;
  let text = '';
  for (let i = 0; i < bytes.byteLength; i++) {
    const b = bytes[i];
    if (b === 0x0a || b === 0x0d || b === 0x09) {
      text += String.fromCharCode(b);
    } else if (b >= 0x20 && b <= 0x7e) {
      text += String.fromCharCode(b);
    } else {
      return null;
    }
  }
  const trimmed = text.trim();
  return trimmed.length > 0 ? trimmed : null;
}

/**
 * Parses real Spinshot BLE ASCII status & firmware replies:
 * - "VER: 6.2.6_P_3" -> firmware version
 * - "P 1 1201510 611 7" -> running (leading state digit '1')
 * - "P 1 3201510 611 5" -> stopped (leading state digit '3')
 */
export function parseSpinshotNotification(
  bytes: Uint8Array,
): SpinshotTelemetryUpdate {
  const ascii = decodeBleAscii(bytes);
  if (ascii === null) {
    return { kind: 'binary', ascii: null };
  }

  const verMatch = /^VER:\s*(.+)$/i.exec(ascii);
  if (verMatch) {
    return {
      kind: 'version',
      ascii,
      firmwareVersion: verMatch[1].trim(),
    };
  }

  const statusMatch = /^P\s+\d+\s+(\d+)/.exec(ascii);
  if (statusMatch) {
    const leadDigit = statusMatch[1][0];
    const isRunning =
      leadDigit === '1' ? true : leadDigit === '3' ? false : null;
    return {
      kind: 'status',
      ascii,
      isRunning,
      rawStatus: ascii,
    };
  }

  return { kind: 'text', ascii };
}

function toByte(value: number, label: string): number {
  if (!Number.isFinite(value)) {
    throw new RangeError(`Invalid finite value for ${label}: ${value}`);
  }
  return Math.round(value) & 0xff;
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/**
 * Splits a payload into BLE-safe chunks (default 20 bytes per ATT MTU chunk).
 */
export function chunkBytes(
  bytes: Uint8Array,
  chunkSize: number = BLE_MAX_CHUNK_BYTES,
): Uint8Array[] {
  if (chunkSize <= 0) {
    throw new RangeError(`chunkSize must be > 0, got ${chunkSize}`);
  }
  if (bytes.byteLength <= chunkSize) {
    return [bytes.slice()];
  }

  const chunks: Uint8Array[] = [];
  for (let offset = 0; offset < bytes.byteLength; offset += chunkSize) {
    chunks.push(bytes.slice(offset, offset + chunkSize));
  }
  return chunks;
}

/**
 * Builds the 32-byte 0x51 single-shot drill packet:
 * [0x51, slot, ...6 identical 5-byte shots (horiz, speed, spin, height, feed)]
 */
export function buildSingleShotDrillPacket(
  slot: number,
  shot: SpinshotShot,
): Uint8Array {
  const packet = new Uint8Array(DRILL_PACKET_LENGTH);
  packet[0] = OPCODE_WRITE_DRILL;
  packet[1] = toByte(slot, 'slot');

  const shotBytes: [number, number, number, number, number] = [
    toByte(shot.horiz, 'shot.horiz'),
    toByte(shot.speed, 'shot.speed'),
    toByte(shot.spin, 'shot.spin'),
    toByte(shot.height, 'shot.height'),
    toByte(shot.feed, 'shot.feed'),
  ];

  for (let i = 0; i < SHOTS_PER_DRILL_PACKET; i++) {
    const base = 2 + i * BYTES_PER_SHOT;
    packet[base] = shotBytes[0];
    packet[base + 1] = shotBytes[1];
    packet[base + 2] = shotBytes[2];
    packet[base + 3] = shotBytes[3];
    packet[base + 4] = shotBytes[4];
  }

  return packet;
}

async function writeCharacteristicChunk(
  characteristic: BluetoothRemoteGATTCharacteristic,
  chunk: Uint8Array,
): Promise<void> {
  // Ensure an isolated ArrayBuffer slice for Web Bluetooth BufferSource writes.
  const buffer = chunk.buffer.slice(
    chunk.byteOffset,
    chunk.byteOffset + chunk.byteLength,
  );

  if (
    characteristic.properties.writeWithoutResponse &&
    typeof characteristic.writeValueWithoutResponse === 'function'
  ) {
    await characteristic.writeValueWithoutResponse(buffer);
    return;
  }

  if (
    characteristic.properties.write &&
    typeof characteristic.writeValueWithResponse === 'function'
  ) {
    await characteristic.writeValueWithResponse(buffer);
    return;
  }

  if (typeof characteristic.writeValue === 'function') {
    await characteristic.writeValue(buffer);
    return;
  }

  throw new Error('BLE write characteristic does not support any write method');
}

export class SpinshotBleDriver implements SpinshotBleTransport {
  private device: BluetoothDevice | null = null;
  private writeChar: BluetoothRemoteGATTCharacteristic | null = null;
  private notifyChar: BluetoothRemoteGATTCharacteristic | null = null;
  private _state: BleConnectionState = 'disconnected';
  private writeQueue: Promise<void> = Promise.resolve();

  private readonly notificationListeners = new Set<BleNotificationListener>();
  private readonly stateListeners = new Set<BleStateListener>();

  static isSupported(): boolean {
    return typeof navigator !== 'undefined' && Boolean(navigator.bluetooth);
  }

  get state(): BleConnectionState {
    return this._state;
  }

  get deviceName(): string | null {
    return this.device?.name ?? null;
  }

  get isConnected(): boolean {
    return (
      this._state === 'connected' &&
      Boolean(this.device?.gatt?.connected) &&
      Boolean(this.writeChar)
    );
  }

  onNotification(listener: BleNotificationListener): () => void {
    this.notificationListeners.add(listener);
    return () => {
      this.notificationListeners.delete(listener);
    };
  }

  onStateChange(listener: BleStateListener): () => void {
    this.stateListeners.add(listener);
    return () => {
      this.stateListeners.delete(listener);
    };
  }

  async connect(options: ConnectOptions = {}): Promise<void> {
    if (!SpinshotBleDriver.isSupported() || !navigator.bluetooth) {
      throw new Error(
        'Web Bluetooth is not supported in this browser or context (requires HTTPS/localhost).',
      );
    }

    if (this._state === 'connecting') {
      throw new Error('BLE connection attempt already in progress.');
    }

    if (this.isConnected) {
      return;
    }

    this.setState('connecting');

    try {
      const requestOptions: RequestDeviceOptions = options.acceptAllDevices
        ? {
            acceptAllDevices: true,
            optionalServices: EXTRA_OPTIONAL_SERVICES,
          }
        : options.namePrefix
          ? {
              filters: [{ namePrefix: options.namePrefix }],
              optionalServices: EXTRA_OPTIONAL_SERVICES,
            }
          : {
              filters: [
                { services: [NUS_SERVICE_UUID] },
                { namePrefix: 'Spinshot' },
                { namePrefix: 'SPINSHOT' },
                { namePrefix: 'spinshot' },
              ],
              optionalServices: EXTRA_OPTIONAL_SERVICES,
            };

      postBleDebugLog('connect_start', {
        ua: typeof navigator !== 'undefined' ? navigator.userAgent : 'unknown',
        isSecureContext:
          typeof window !== 'undefined' ? window.isSecureContext : false,
        origin:
          typeof window !== 'undefined' ? window.location.origin : 'unknown',
        acceptAllDevices: Boolean(options.acceptAllDevices),
        requestOptions,
      });

      if (typeof navigator.bluetooth.getAvailability === 'function') {
        void navigator.bluetooth
          .getAvailability()
          .then((avail) => postBleDebugLog('bt_availability', { avail }))
          .catch((e) =>
            postBleDebugLog('bt_availability_err', {
              error: e instanceof Error ? `${e.name}: ${e.message}` : String(e),
            }),
          );
      }

      const t0 = Date.now();
      const device = await navigator.bluetooth.requestDevice(requestOptions);
      postBleDebugLog('device_selected', {
        elapsedMs: Date.now() - t0,
        id: device.id,
        name: device.name ?? null,
        hasGatt: Boolean(device.gatt),
        gattConnectedBefore: Boolean(device.gatt?.connected),
      });

      if (!device.gatt) {
        throw new Error('Selected BLE device does not expose a GATT server.');
      }

      this.device = device;
      device.addEventListener('gattserverdisconnected', this.handleDisconnected);

      let server: BluetoothRemoteGATTServer;
      try {
        postBleDebugLog('gatt_connect_attempt', { attempt: 1, name: device.name ?? null });
        server = await device.gatt.connect();
      } catch (firstErr) {
        postBleDebugLog('gatt_connect_retry', {
          attempt: 1,
          error:
            firstErr instanceof Error
              ? `${firstErr.name}: ${firstErr.message}`
              : String(firstErr),
        });
        await sleep(350);
        server = await device.gatt.connect();
      }

      postBleDebugLog('gatt_connected', {
        connected: server.connected,
        name: device.name ?? null,
      });

      // Log all visible primary services & characteristics for diagnostics
      const discoveredServices: Array<{ uuid: string; chars: string[] }> = [];
      try {
        const svcs = (await server.getPrimaryServices?.()) ?? [];
        for (const s of svcs) {
          const charLabels: string[] = [];
          try {
            const chars = (await s.getCharacteristics?.()) ?? [];
            for (const c of chars) {
              const p = c.properties;
              const props = [
                p.read ? 'R' : '',
                p.write ? 'W' : '',
                p.writeWithoutResponse ? 'WNR' : '',
                p.notify ? 'N' : '',
                p.indicate ? 'I' : '',
              ]
                .filter(Boolean)
                .join('/');
              charLabels.push(`${c.uuid}[${props}]`);
            }
          } catch {
            // Ignore per-service characteristic errors
          }
          discoveredServices.push({ uuid: s.uuid, chars: charLabels });
        }
        postBleDebugLog('gatt_services_discovered', {
          name: device.name ?? null,
          count: discoveredServices.length,
          services: discoveredServices,
        });
      } catch (discErr) {
        postBleDebugLog('gatt_services_discovery_err', {
          error:
            discErr instanceof Error
              ? `${discErr.name}: ${discErr.message}`
              : String(discErr),
        });
      }

      let service: BluetoothRemoteGATTService;
      try {
        service = await server.getPrimaryService(NUS_SERVICE_UUID);
      } catch {
        const foundServices =
          discoveredServices.length > 0
            ? discoveredServices.map((s) => s.uuid).join(', ')
            : 'none visible';
        throw new Error(
          `Connected to "${device.name ?? 'BLE Device'}", but Nordic UART Service (${NUS_SERVICE_UUID}) was not found. Exposed GATT services: ${foundServices}`,
        );
      }
      const writeChar = await service.getCharacteristic(NUS_WRITE_CHAR_UUID);
      const notifyChar = await service.getCharacteristic(NUS_NOTIFY_CHAR_UUID);

      this.writeChar = writeChar;
      this.notifyChar = notifyChar;

      notifyChar.addEventListener(
        'characteristicvaluechanged',
        this.handleCharacteristicValueChanged,
      );
      await notifyChar.startNotifications();
      postBleDebugLog('nus_ready', {
        name: device.name ?? null,
        writeProps: writeChar.properties,
        notifyProps: notifyChar.properties,
      });

      this.setState('connected');
    } catch (error) {
      postBleDebugLog('connect_error', {
        name: error instanceof Error ? error.name : 'UnknownError',
        message: error instanceof Error ? error.message : String(error),
        stack: error instanceof Error ? error.stack : undefined,
      });
      await this.cleanup();
      this.setState('disconnected');
      throw error;
    }
  }

  async disconnect(): Promise<void> {
    const gatt = this.device?.gatt;
    await this.cleanup();
    if (gatt?.connected) {
      gatt.disconnect();
    }
    this.setState('disconnected');
  }

  /**
   * Sends raw command bytes over the NUS Write characteristic.
   * Payloads > 20 bytes are split into 20-byte chunks with a 100ms delay between writes.
   */
  sendCommand(bytes: Uint8Array): Promise<void> {
    const payload = bytes.slice();
    const run = this.writeQueue.then(async () => {
      if (!this.isConnected || !this.writeChar) {
        throw new Error('Spinshot BLE device is not connected.');
      }

      const chunks = chunkBytes(payload, BLE_MAX_CHUNK_BYTES);
      for (let i = 0; i < chunks.length; i++) {
        await writeCharacteristicChunk(this.writeChar, chunks[i]);
        if (i < chunks.length - 1) {
          await sleep(BLE_CHUNK_DELAY_MS);
        }
      }
    });

    // Keep the queue alive even if a single write fails.
    this.writeQueue = run.catch(() => undefined);
    return run;
  }

  async sendStartStop(): Promise<void> {
    await this.sendCommand(CMD_START_STOP);
  }

  async queryStatus(): Promise<void> {
    await this.sendCommand(CMD_QUERY_STATUS);
  }

  async writeSingleShotDrill(
    slot: number,
    shot: SpinshotShot,
  ): Promise<Uint8Array> {
    const packet = buildSingleShotDrillPacket(slot, shot);
    await this.sendCommand(packet);
    return packet;
  }

  private setState(next: BleConnectionState): void {
    if (this._state === next) {
      return;
    }
    this._state = next;
    const name = this.deviceName;
    for (const listener of this.stateListeners) {
      listener(next, name);
    }
  }

  private readonly handleDisconnected = (): void => {
    postBleDebugLog('gatt_disconnected', {
      name: this.device?.name ?? null,
    });
    void this.cleanup().finally(() => {
      this.setState('disconnected');
    });
  };

  private readonly handleCharacteristicValueChanged = (event: Event): void => {
    const target = event.target as BluetoothRemoteGATTCharacteristic | null;
    const value = target?.value;
    if (!value) {
      return;
    }
    const data = new Uint8Array(
      value.buffer.slice(value.byteOffset, value.byteOffset + value.byteLength),
    );
    const parsed = parseSpinshotNotification(data);
    postBleDebugLog('rx_notify', {
      len: data.byteLength,
      ascii: parsed.ascii,
      kind: parsed.kind,
      hex: Array.from(data)
        .map((b) => b.toString(16).padStart(2, '0').toUpperCase())
        .join(' '),
    });
    for (const listener of this.notificationListeners) {
      listener(data);
    }
  };

  private async cleanup(): Promise<void> {
    if (this.notifyChar) {
      this.notifyChar.removeEventListener(
        'characteristicvaluechanged',
        this.handleCharacteristicValueChanged,
      );
      try {
        if (this.device?.gatt?.connected) {
          await this.notifyChar.stopNotifications();
        }
      } catch {
        // Ignore stopNotifications errors during disconnect teardown.
      }
    }

    if (this.device) {
      this.device.removeEventListener(
        'gattserverdisconnected',
        this.handleDisconnected,
      );
    }

    this.writeChar = null;
    this.notifyChar = null;
    this.device = null;
  }
}

export const spinshotBle = new SpinshotBleDriver();
