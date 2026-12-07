/** Per-mesh results from bench_detail.json: surface and per-vertex error side by side. */

export interface DetailRow {
  asset: string;
  method: string;
  setting: string;
  bits_per_vertex: number;
  geometry_bpv?: number;
  rms_pct: number;
  hausdorff_pct: number;
  vertex_rms_pct: number | null;
}

export interface Detail {
  rows: DetailRow[];
}

const LABELS: Record<string, string> = {
  ours: "ours",
  "baseline:quantize_entropy": "quantise baseline",
  "stress:ours": "ours, raw mesh",
  "stress:ours_relax": "ours, raw mesh, --relax 4",
};

export function detailRows(detail: Detail): DetailRow[] {
  return detail.rows.filter((r) => r.method in LABELS);
}

export function renderDetail(root: HTMLElement, detail: Detail): void {
  const rows = detailRows(detail).map((r) => {
    const tr = document.createElement("tr");
    const cells = [
      r.asset,
      LABELS[r.method] ?? r.method,
      r.setting,
      r.bits_per_vertex.toFixed(2),
      r.rms_pct.toFixed(4),
      r.vertex_rms_pct === null ? "n/a" : r.vertex_rms_pct.toFixed(4),
      r.hausdorff_pct.toFixed(3),
    ];
    for (const [i, c] of cells.entries()) {
      const td = document.createElement(i === 0 ? "th" : "td");
      if (i === 0) td.setAttribute("scope", "row");
      td.textContent = c;
      tr.append(td);
    }
    return tr;
  });
  root.replaceChildren(...rows);
}
