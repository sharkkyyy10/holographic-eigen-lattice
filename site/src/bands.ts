/** Progressive layers: coefficient counts per patch, lowest frequency first. */
export const LAYERS = [8, 16, 32, 64, 128] as const;

export function layerLabel(index: number): string {
  const k = LAYERS[index];
  return k === undefined ? "all bands" : `first ${k} bands`;
}
