/**
 * The sonic fingerprint: a shape's first 64 area-normalised Laplace-Beltrami eigenvalues as a chord.
 *
 * Partial i sounds at 110 Hz × sqrt(λ_i / λ_sphere), where λ_sphere = 8π is the first area-normalised
 * eigenvalue of a round sphere (a drum's frequencies go as the square root of its eigenvalues). The
 * amplitude falls by a fixed factor per octave band of the partial index, and every partial shares a
 * soft attack and an exponential decay. Rendering is pure arithmetic, so a spectrum always yields the
 * same samples; the page then passes them through an OfflineAudioContext to play and export them.
 */

export const SAMPLE_RATE = 22050;
export const DURATION = 3;
const BASE_HZ = 110;
const SPHERE = 8 * Math.PI;
const BAND_DECAY = 0.7;

export interface Partial {
  freq: number;
  amp: number;
}

export function partials(spectrum: readonly number[]): Partial[] {
  const out: Partial[] = [];
  spectrum.forEach((lambda, i) => {
    const freq = BASE_HZ * Math.sqrt(Math.max(lambda, 0) / SPHERE);
    if (freq < 20 || freq > SAMPLE_RATE * 0.45) return;
    const band = Math.floor(Math.log2(i + 1));
    out.push({ freq, amp: BAND_DECAY ** band });
  });
  return out;
}

export function synthesize(spectrum: readonly number[]): Float32Array<ArrayBuffer> {
  const n = SAMPLE_RATE * DURATION;
  const out = new Float32Array(n);
  const ps = partials(spectrum);
  for (const p of ps) {
    const w = (2 * Math.PI * p.freq) / SAMPLE_RATE;
    for (let t = 0; t < n; t++) out[t] = (out[t] ?? 0) + p.amp * Math.sin(w * t);
  }
  let peak = 0;
  for (let t = 0; t < n; t++) {
    const s = t / SAMPLE_RATE;
    const env = Math.min(1, s / 0.01) * Math.exp(-1.4 * s);
    const v = (out[t] ?? 0) * env;
    out[t] = v;
    peak = Math.max(peak, Math.abs(v));
  }
  const g = peak > 0 ? 0.8 / peak : 0;
  for (let t = 0; t < n; t++) out[t] = (out[t] ?? 0) * g;
  return out;
}

export function toPcm16(samples: Float32Array): Int16Array {
  const out = new Int16Array(samples.length);
  for (let i = 0; i < samples.length; i++) {
    out[i] = Math.round(Math.max(-1, Math.min(1, samples[i] ?? 0)) * 32767);
  }
  return out;
}

/** FNV-1a over the PCM bytes, as hex: the fingerprint of the fingerprint. */
export function pcmHash(pcm: Int16Array): string {
  const bytes = new Uint8Array(pcm.buffer, pcm.byteOffset, pcm.byteLength);
  let h = 0x811c9dc5;
  for (const b of bytes) {
    h ^= b;
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h.toString(16).padStart(8, "0");
}

/** A mono 16-bit PCM WAV file. */
export function wav(pcm: Int16Array, rate = SAMPLE_RATE): Uint8Array {
  const buf = new ArrayBuffer(44 + pcm.byteLength);
  const v = new DataView(buf);
  const str = (o: number, s: string) => {
    for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i));
  };
  str(0, "RIFF");
  v.setUint32(4, 36 + pcm.byteLength, true);
  str(8, "WAVE");
  str(12, "fmt ");
  v.setUint32(16, 16, true);
  v.setUint16(20, 1, true);
  v.setUint16(22, 1, true);
  v.setUint32(24, rate, true);
  v.setUint32(28, rate * 2, true);
  v.setUint16(32, 2, true);
  v.setUint16(34, 16, true);
  str(36, "data");
  v.setUint32(40, pcm.byteLength, true);
  new Int16Array(buf, 44).set(pcm);
  return new Uint8Array(buf);
}
