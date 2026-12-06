import { describe, expect, it } from "vitest";
import { LAYERS, layerLabel } from "../src/bands";

describe("layers", () => {
  it("doubles from 8 to 128 and ends with all bands", () => {
    expect(LAYERS).toEqual([8, 16, 32, 64, 128]);
    expect(layerLabel(0)).toBe("first 8 bands");
    expect(layerLabel(5)).toBe("all bands");
  });
});
