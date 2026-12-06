/** Search by ear: rank shapes by spectral distance (same definition as `hel similar`). */

export interface Shape {
  name: string;
  label: string;
  vertices: number;
  spectrum: number[];
}

export interface Library {
  size: number;
  shapes: Shape[];
  distances: number[][];
}

export function distance(a: readonly number[], b: readonly number[]): number {
  const n = Math.min(a.length, b.length);
  let s = 0;
  for (let i = 0; i < n; i++) s += Math.abs(Math.log(a[i] ?? 1) - Math.log(b[i] ?? 1));
  return n ? s / n : 0;
}

export function rank(query: Shape, library: readonly Shape[]): { shape: Shape; distance: number }[] {
  return library
    .map((shape) => ({ shape, distance: distance(query.spectrum, shape.spectrum) }))
    .sort((x, y) => x.distance - y.distance || x.shape.name.localeCompare(y.shape.name));
}
