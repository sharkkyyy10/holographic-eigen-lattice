import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { distance, type Library, rank } from "../src/sound/search";
import { partials, pcmHash, SAMPLE_RATE, synthesize, toPcm16, wav } from "../src/sound/synth";

const lib = JSON.parse(
  readFileSync(new URL("../public/data/fingerprints.json", import.meta.url), "utf8"),
) as Library;

describe("synthesiser", () => {
  const spectrum = Array.from({ length: 64 }, (_, i) => 8 * Math.PI * (1 + i * 0.37));

  it("is deterministic: the PCM hash is stable for a given spectrum", () => {
    const a = pcmHash(toPcm16(synthesize(spectrum)));
    const b = pcmHash(toPcm16(synthesize([...spectrum])));
    expect(a).toBe(b);
    expect(a).toBe("30018c75");
  });

  it("maps the sphere's first eigenvalue to 110 Hz and decays by band", () => {
    const ps = partials([8 * Math.PI, 32 * Math.PI, 72 * Math.PI]);
    expect(ps[0]?.freq).toBeCloseTo(110, 6);
    expect(ps[1]?.freq).toBeCloseTo(220, 6);
    expect(ps[2]?.amp).toBeLessThan(ps[0]?.amp ?? 0);
  });

  it("writes a valid WAV header", () => {
    const pcm = toPcm16(synthesize(spectrum));
    const bytes = wav(pcm);
    expect(String.fromCharCode(...bytes.slice(0, 4))).toBe("RIFF");
    expect(new DataView(bytes.buffer).getUint32(24, true)).toBe(SAMPLE_RATE);
    expect(bytes.length).toBe(44 + pcm.length * 2);
  });
});

describe("search by ear", () => {
  it("matches the Python distances", () => {
    lib.shapes.forEach((a, i) => {
      lib.shapes.forEach((b, j) => {
        expect(distance(a.spectrum, b.spectrum)).toBeCloseTo(lib.distances[i]?.[j] ?? Number.NaN, 4);
      });
    });
  });

  it("ranks each shape's remeshed twin right after itself", () => {
    for (const name of ["creature", "bracket", "knot"]) {
      const q = lib.shapes.find((s) => s.name === name);
      if (!q) throw new Error(name);
      const r = rank(q, lib.shapes);
      expect(r[0]?.shape.name).toBe(name);
      expect(r[1]?.shape.name).toBe(`${name}_remeshed`);
    }
  });
});
