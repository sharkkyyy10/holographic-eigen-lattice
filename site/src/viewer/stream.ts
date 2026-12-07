/** Parser for the HELW progressive-geometry stream written by `hel export-web`. */

export interface LayerInfo {
  /** Bits beyond connectivity (header + geometry) for this prefix of layers (real codec output). */
  bits: number;
  /** Symmetric RMS surface distance, % of the bounding-box diagonal. */
  rmsPct: number;
}

export interface Stream {
  vertices: number;
  faces: Uint32Array;
  creases: Uint32Array;
  connectivityBits: number;
  /** modes[0] = sharp features pinned, modes[1] = plain spectral. */
  info: LayerInfo[][];
  positions: Float32Array[][];
  reference: Float32Array;
  /** Positions are stored normalised: world = p * scale + centre. */
  centre: [number, number, number];
  scale: number;
}

const MAGIC = 0x574c4548; // "HELW" little-endian

/** IEEE 754 half precision to number. */
export function halfToFloat(h: number): number {
  const sign = h & 0x8000 ? -1 : 1;
  const exp = (h >> 10) & 0x1f;
  const frac = h & 0x3ff;
  if (exp === 0) return sign * 2 ** -14 * (frac / 1024);
  if (exp === 31) return frac ? Number.NaN : sign * Number.POSITIVE_INFINITY;
  return sign * 2 ** (exp - 15) * (1 + frac / 1024);
}

export function parseStream(buf: ArrayBuffer): Stream {
  const view = new DataView(buf);
  let off = 0;
  const u32 = () => {
    const v = view.getUint32(off, true);
    off += 4;
    return v;
  };
  const f32 = () => {
    const v = view.getFloat32(off, true);
    off += 4;
    return v;
  };
  if (buf.byteLength < 40 || u32() !== MAGIC) throw new Error("not a HELW stream");
  const version = u32();
  if (version !== 1) throw new Error(`unsupported HELW version ${version}`);
  const n = u32();
  const nf = u32();
  const modes = u32();
  const layers = u32();
  const nc = u32();
  const centre: [number, number, number] = [f32(), f32(), f32()];
  const scale = f32();
  const connectivityBits = u32();
  const info: LayerInfo[][] = [];
  for (let m = 0; m < modes; m++) {
    const row: LayerInfo[] = [];
    for (let l = 0; l < layers; l++) row.push({ bits: f32(), rmsPct: f32() });
    info.push(row);
  }
  const need = off + nf * 12 + nc * 8 + (modes * layers + 1) * n * 6;
  if (buf.byteLength < need) throw new Error("truncated HELW stream");
  const faces = new Uint32Array(buf.slice(off, off + nf * 12));
  off += nf * 12;
  const creases = new Uint32Array(buf.slice(off, off + nc * 8));
  off += nc * 8;
  const halves = () => {
    const out = new Float32Array(n * 3);
    for (let i = 0; i < n * 3; i++) {
      out[i] = halfToFloat(view.getUint16(off, true));
      off += 2;
    }
    return out;
  };
  const positions: Float32Array[][] = [];
  for (let m = 0; m < modes; m++) {
    const row: Float32Array[] = [];
    for (let l = 0; l < layers; l++) row.push(halves());
    positions.push(row);
  }
  return {
    vertices: n,
    faces,
    creases,
    connectivityBits,
    info,
    positions,
    reference: halves(),
    centre,
    scale,
  };
}
