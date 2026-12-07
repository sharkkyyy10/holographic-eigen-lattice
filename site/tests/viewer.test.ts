import { describe, expect, it } from "vitest";
import { errorPct, fmt, logTicks } from "../src/chart";
import { patchColor } from "../src/merge/demo";
import { arrivalTimes, ease, formatBandwidth, layersAt, sliderToBandwidth } from "../src/viewer/schedule";
import { halfToFloat, parseStream } from "../src/viewer/stream";

function floatToHalf(v: number): number {
  const f = new Float32Array([v]);
  const u = new Uint32Array(f.buffer)[0] ?? 0;
  const sign = (u >>> 16) & 0x8000;
  const exp = ((u >>> 23) & 0xff) - 127 + 15;
  const frac = (u >>> 13) & 0x3ff;
  if (exp <= 0) return sign;
  return sign | (exp << 10) | frac;
}

function synthetic(): ArrayBuffer {
  const n = 3;
  const nf = 1;
  const modes = 2;
  const layers = 2;
  const nc = 1;
  const header = 4 + 6 * 4 + 4 * 4 + 4 + modes * layers * 8;
  const size = header + nf * 12 + nc * 8 + (modes * layers + 1) * n * 6;
  const buf = new ArrayBuffer(size);
  const v = new DataView(buf);
  let o = 0;
  const u32 = (x: number) => {
    v.setUint32(o, x, true);
    o += 4;
  };
  const f32 = (x: number) => {
    v.setFloat32(o, x, true);
    o += 4;
  };
  for (const c of "HELW") v.setUint8(o++, c.charCodeAt(0));
  for (const x of [1, n, nf, modes, layers, nc]) u32(x);
  for (const x of [0, 0, 0, 2]) f32(x);
  u32(100);
  for (let i = 0; i < modes * layers; i++) {
    f32(10 * (i + 1));
    f32(1 / (i + 1));
  }
  for (const x of [0, 1, 2, 0, 1]) u32(x);
  for (let k = 0; k < (modes * layers + 1) * n * 3; k++) {
    v.setUint16(o, floatToHalf((k % 7) / 8), true);
    o += 2;
  }
  return buf;
}

describe("stream", () => {
  it("decodes half floats", () => {
    expect(halfToFloat(0x3c00)).toBe(1);
    expect(halfToFloat(0xc000)).toBe(-2);
    expect(halfToFloat(0x3555)).toBeCloseTo(0.333, 3);
    expect(halfToFloat(0)).toBe(0);
  });

  it("parses a HELW buffer", () => {
    const s = parseStream(synthetic());
    expect(s.vertices).toBe(3);
    expect(Array.from(s.faces)).toEqual([0, 1, 2]);
    expect(Array.from(s.creases)).toEqual([0, 1]);
    expect(s.connectivityBits).toBe(100);
    expect(s.info[1]?.[1]?.bits).toBe(40);
    expect(s.positions[0]?.[0]?.[1]).toBeCloseTo(1 / 8, 5);
    expect(s.scale).toBe(2);
  });

  it("rejects bad or truncated input", () => {
    expect(() => parseStream(new ArrayBuffer(8))).toThrow();
    expect(() => parseStream(synthetic().slice(0, 80))).toThrow();
  });
});

describe("schedule", () => {
  it("orders arrivals and counts layers", () => {
    const a = arrivalTimes(1000, [1000, 3000, 9000], 1000);
    expect(a).toEqual([2, 4, 10]);
    expect(layersAt(0, a)).toBe(0);
    expect(layersAt(4, a)).toBe(2);
    expect(layersAt(99, a)).toBe(3);
  });

  it("maps the slider logarithmically", () => {
    expect(sliderToBandwidth(0)).toBe(1000);
    expect(sliderToBandwidth(1)).toBe(1e6);
    expect(formatBandwidth(sliderToBandwidth(1 / 3))).toBe("10 kbit/s");
    expect(ease(0)).toBe(0);
    expect(ease(1)).toBe(1);
  });
});

describe("chart helpers", () => {
  it("turns quality into error percent and ticks", () => {
    expect(errorPct(0.999)).toBeCloseTo(0.1, 10);
    expect(logTicks(0.9, 11)).toEqual([1, 2, 5, 10]);
    expect(fmt(0.012345)).toBe("0.012");
    expect(fmt(12.345)).toBe("12.3");
  });
});

describe("merge demo colours", () => {
  it("marks conflicts red and mixes band sources", () => {
    expect(patchColor("conflict", "theirs")).toEqual([0.9, 0.2, 0.2]);
    const c = patchColor("ours", "theirs");
    expect(c[0]).toBeCloseTo((0.36 + 0.95) / 2, 6);
  });
});

describe("per-mesh detail", () => {
  it("keeps ours, the baseline and the stress rows", async () => {
    const { detailRows } = await import("../src/detail");
    const rows = detailRows({
      rows: [
        {
          asset: "a",
          method: "ours",
          setting: "s",
          bits_per_vertex: 1,
          rms_pct: 1,
          hausdorff_pct: 1,
          vertex_rms_pct: 1,
        },
        {
          asset: "a",
          method: "experiment:cacoder",
          setting: "s",
          bits_per_vertex: 1,
          rms_pct: 1,
          hausdorff_pct: 1,
          vertex_rms_pct: 1,
        },
        {
          asset: "r",
          method: "stress:ours_relax",
          setting: "s",
          bits_per_vertex: 1,
          rms_pct: 1,
          hausdorff_pct: 1,
          vertex_rms_pct: null,
        },
      ],
    });
    expect(rows.map((r) => r.method)).toEqual(["ours", "stress:ours_relax"]);
  });
});
