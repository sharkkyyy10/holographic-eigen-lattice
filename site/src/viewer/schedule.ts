/** Simulated streaming: when does each layer arrive at a given bandwidth? */

/** Seconds after the start at which layer i (0-based) has fully arrived. */
export function arrivalTimes(connectivityBits: number, layerBits: number[], bitsPerSecond: number): number[] {
  return layerBits.map((bits) => (connectivityBits + bits) / bitsPerSecond);
}

/** Number of layers available at time t (0 means none yet). */
export function layersAt(t: number, arrivals: number[]): number {
  let k = 0;
  for (const a of arrivals) if (t >= a) k++;
  return k;
}

/** Slider position 0..1 to bandwidth on a log scale from 1 kbit/s to 1 Mbit/s. */
export function sliderToBandwidth(x: number): number {
  return 1000 * 10 ** (3 * Math.min(1, Math.max(0, x)));
}

export function formatBandwidth(bps: number): string {
  if (bps >= 1e6) return `${(bps / 1e6).toFixed(1)} Mbit/s`;
  if (bps >= 1e3) return `${Math.round(bps / 1e3)} kbit/s`;
  return `${Math.round(bps)} bit/s`;
}

/** Smoothstep easing used for the morph between layers. */
export function ease(t: number): number {
  const x = Math.min(1, Math.max(0, t));
  return x * x * (3 - 2 * x);
}
