/** Parser and colour map for the band-merge demo stream written by `hel export-merge-demo`. */

export const SOURCE = ["base", "ours", "theirs", "both", "conflict"] as const;
export type Source = (typeof SOURCE)[number];

export interface Scenario {
  rmsPct: number;
  naivePct: number;
  conflicts: number;
  low: Source[];
  high: Source[];
  ours: Float32Array;
  theirs: Float32Array;
  merged: Float32Array;
}

export interface MergeDemo {
  vertices: number;
  faces: Uint32Array;
  labels: Uint32Array;
  patches: number;
  scenarios: Scenario[];
  base: Float32Array;
}

const MAGIC = 0x4d4c4548; // "HELM"

function half(h: number): number {
  const sign = h & 0x8000 ? -1 : 1;
  const exp = (h >> 10) & 0x1f;
  const frac = h & 0x3ff;
  if (exp === 0) return sign * 2 ** -14 * (frac / 1024);
  if (exp === 31) return frac ? Number.NaN : sign * Number.POSITIVE_INFINITY;
  return sign * 2 ** (exp - 15) * (1 + frac / 1024);
}

export function parseMergeDemo(buf: ArrayBuffer): MergeDemo {
  const v = new DataView(buf);
  let o = 0;
  const u32 = () => {
    const x = v.getUint32(o, true);
    o += 4;
    return x;
  };
  const f32 = () => {
    const x = v.getFloat32(o, true);
    o += 4;
    return x;
  };
  if (buf.byteLength < 40 || u32() !== MAGIC) throw new Error("not a HELM stream");
  if (u32() !== 1) throw new Error("unsupported HELM version");
  const n = u32();
  const nf = u32();
  const np = u32();
  const ns = u32();
  o += 16; // centre and scale (positions stay normalised)
  const need = o + nf * 16 + ns * (12 + np * 8 + n * 18) + n * 6;
  if (buf.byteLength < need) throw new Error("truncated HELM stream");
  const faces = new Uint32Array(buf.slice(o, o + nf * 12));
  o += nf * 12;
  const labels = new Uint32Array(buf.slice(o, o + nf * 4));
  o += nf * 4;
  const halves = () => {
    const out = new Float32Array(n * 3);
    for (let i = 0; i < n * 3; i++) {
      out[i] = half(v.getUint16(o, true));
      o += 2;
    }
    return out;
  };
  const sources = () => Array.from({ length: np }, () => SOURCE[u32()] ?? "base");
  const scenarios: Scenario[] = [];
  for (let s = 0; s < ns; s++) {
    const rmsPct = f32();
    const naivePct = f32();
    const conflicts = u32();
    const low = sources();
    const high = sources();
    scenarios.push({
      rmsPct,
      naivePct,
      conflicts,
      low,
      high,
      ours: halves(),
      theirs: halves(),
      merged: halves(),
    });
  }
  return { vertices: n, faces, labels, patches: np, scenarios, base: halves() };
}

const RGB: Record<string, [number, number, number]> = {
  base: [0.45, 0.47, 0.5],
  ours: [0.36, 0.36, 0.84],
  theirs: [0.95, 0.66, 0.2],
  both: [0.55, 0.75, 0.55],
  conflict: [0.9, 0.2, 0.2],
};

/** Patch colour: conflicts are red; otherwise the mean of the low-band and high-band source colours. */
export function patchColor(low: Source, high: Source): [number, number, number] {
  if (low === "conflict" || high === "conflict") return RGB.conflict as [number, number, number];
  const a = RGB[low] ?? [0, 0, 0];
  const b = RGB[high] ?? [0, 0, 0];
  return [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
}

export function vertexColors(demo: MergeDemo, scenario: Scenario): Float32Array {
  const out = new Float32Array(demo.vertices * 3);
  for (let f = 0; f < demo.labels.length; f++) {
    const p = demo.labels[f] ?? 0;
    const c = patchColor(scenario.low[p] ?? "base", scenario.high[p] ?? "base");
    for (let k = 0; k < 3; k++) {
      const vtx = demo.faces[f * 3 + k] ?? 0;
      out.set(c, vtx * 3);
    }
  }
  return out;
}
