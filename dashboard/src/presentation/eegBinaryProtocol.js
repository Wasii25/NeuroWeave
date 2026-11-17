/**
 * Binary ESP32 EEG packet protocol — mirrors eeg_waves.py
 * Packet: SYNC(0xC7 0x7C) + counter(u8) + sample(u16 BE) + END(0x01)
 */

export const EEG_BAUD = 230400;
export const EEG_SFREQ = 250;
export const EEG_WINDOW_S = 4;
export const EEG_SYNC0 = 0xc7;
export const EEG_SYNC1 = 0x7c;
export const EEG_END = 0x01;
export const EEG_PACKET_LEN = 6;

/** First-order 0.5–40 Hz band-pass (same alphas as eeg_waves.EEGFilter). */
export class EEGBandPassFilter {
  constructor(sampleRateHz = EEG_SFREQ) {
    const dt = 1.0 / sampleRateHz;
    const hpRc = 1.0 / (2.0 * Math.PI * 0.5);
    const lpRc = 1.0 / (2.0 * Math.PI * 40.0);
    this.hpAlpha = hpRc / (hpRc + dt);
    this.lpAlpha = dt / (lpRc + dt);
    this.previousInput = 0;
    this.previousHighpass = 0;
    this.previousOutput = 0;
  }

  process(value) {
    const highpass =
      this.hpAlpha * (this.previousHighpass + value - this.previousInput);
    const output =
      this.previousOutput + this.lpAlpha * (highpass - this.previousOutput);
    this.previousInput = value;
    this.previousHighpass = highpass;
    this.previousOutput = output;
    return output;
  }
}

/**
 * Parse complete packets from a growing Uint8Array buffer.
 * Mutates `buffer` (drops consumed bytes). Yields { counter, sample }.
 */
export function drainPackets(buffer) {
  const out = [];
  let i = 0;
  const bytes = buffer;

  while (true) {
    let sync = -1;
    for (let k = i; k < bytes.length - 1; k++) {
      if (bytes[k] === EEG_SYNC0 && bytes[k + 1] === EEG_SYNC1) {
        sync = k;
        break;
      }
    }
    if (sync < 0) {
      // keep last byte in case sync spans chunks
      if (bytes.length - i > 1) {
        const keep = bytes.slice(bytes.length - 1);
        buffer.set(keep, 0);
        buffer._length = keep.length;
      } else {
        buffer._length = bytes.length - i;
        if (buffer._length > 0) buffer.copyWithin(0, i);
      }
      return out;
    }

    if (sync > i) {
      i = sync;
    }

    if (bytes.length - i < EEG_PACKET_LEN) {
      const keep = bytes.slice(i);
      buffer.set(keep, 0);
      buffer._length = keep.length;
      return out;
    }

    const end = bytes[i + 5];
    if (end !== EEG_END) {
      i += 1;
      continue;
    }

    const counter = bytes[i + 2];
    const sample = (bytes[i + 3] << 8) | bytes[i + 4];
    out.push({ counter, sample });
    i += EEG_PACKET_LEN;
  }
}

/** Growable byte buffer helper for Web Serial reads. */
export function createPacketBuffer(capacity = 8192) {
  const buf = new Uint8Array(capacity);
  buf._length = 0;
  return buf;
}

export function appendBytes(buf, chunk) {
  const u8 = chunk instanceof Uint8Array ? chunk : new Uint8Array(chunk);
  if (buf._length + u8.length > buf.length) {
    // drop oldest half if overflowing
    const keep = buf.subarray(Math.floor(buf._length / 2), buf._length);
    buf.set(keep, 0);
    buf._length = keep.length;
  }
  buf.set(u8, buf._length);
  buf._length += u8.length;
}

export function parseBuffer(buf) {
  const view = buf.subarray(0, buf._length);
  // work on a copy-like mutable view via drain on a temp with _length
  const temp = new Uint8Array(view);
  temp._length = view.length;
  const packets = [];
  let i = 0;
  while (i < temp._length) {
    let sync = -1;
    for (let k = i; k < temp._length - 1; k++) {
      if (temp[k] === EEG_SYNC0 && temp[k + 1] === EEG_SYNC1) {
        sync = k;
        break;
      }
    }
    if (sync < 0) {
      if (temp._length - i > 1) {
        const keep = temp.subarray(temp._length - 1);
        buf.set(keep, 0);
        buf._length = keep.length;
      } else {
        const keep = temp.subarray(i);
        buf.set(keep, 0);
        buf._length = keep.length;
      }
      return packets;
    }
    i = sync;
    if (temp._length - i < EEG_PACKET_LEN) {
      const keep = temp.subarray(i);
      buf.set(keep, 0);
      buf._length = keep.length;
      return packets;
    }
    if (temp[i + 5] !== EEG_END) {
      i += 1;
      continue;
    }
    packets.push({
      counter: temp[i + 2],
      sample: (temp[i + 3] << 8) | temp[i + 4],
    });
    i += EEG_PACKET_LEN;
  }
  buf._length = 0;
  return packets;
}
