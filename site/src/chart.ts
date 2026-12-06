/** Pareto chart and table of the MBB result file: surface error against geometry bits per vertex. */

export interface MbbPoint {
  budget: number;
  quality: number;
  ci_low: number;
  ci_high: number;
  n: number;
}

export interface MbbRun {
  method: string;
  points: MbbPoint[];
}

export interface Mbb {
  protocol: string;
  task: string;
  runs: MbbRun[];
  generated_by: string;
}

export const STYLE: Record<string, { label: string; color: string; dash?: string }> = {
  ours: { label: "Ours: spectral + pinned creases", color: "#4343B0" },
  "baseline:spectral_no_features": { label: "Spectral, no crease pinning", color: "#1F2328", dash: "6 4" },
  "baseline:quantize_entropy": { label: "Quantise + parallelogram + arithmetic", color: "#A3480D" },
  "experiment:cacoder": { label: "Ours with automaton residual coder", color: "#5E6670", dash: "2 4" },
};

const NS = "http://www.w3.org/2000/svg";

function el<K extends keyof SVGElementTagNameMap>(
  tag: K,
  attrs: Record<string, string | number>,
  text?: string,
): SVGElementTagNameMap[K] {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  if (text !== undefined) node.textContent = text;
  return node;
}

/** Error in % of the diagonal from an MBB quality value (1 - RMS fraction). */
export function errorPct(quality: number): number {
  return (1 - quality) * 100;
}

export function logTicks(lo: number, hi: number): number[] {
  const out: number[] = [];
  for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) {
    for (const m of [1, 2, 5]) {
      const v = m * 10 ** e;
      if (v >= lo * 0.999 && v <= hi * 1.001) out.push(v);
    }
  }
  return out;
}

export function fmt(v: number): string {
  if (v >= 1) return String(Number(v.toPrecision(3)));
  return String(Number(v.toPrecision(2)));
}

export function renderChart(root: HTMLElement, mbb: Mbb): void {
  const W = 720;
  const H = 420;
  const m = { l: 72, r: 16, t: 16, b: 56 };
  const all = mbb.runs.flatMap((r) => r.points);
  const xs = all.map((p) => p.budget);
  const ys = all
    .flatMap((p) => [errorPct(p.ci_high), errorPct(p.ci_low), errorPct(p.quality)])
    .filter((v) => v > 0);
  const x0 = Math.min(...xs) / 1.3;
  const x1 = Math.max(...xs) * 1.3;
  const y0 = Math.min(...ys) / 1.5;
  const y1 = Math.max(...ys) * 1.5;
  const sx = (v: number) =>
    m.l + ((Math.log(v) - Math.log(x0)) / (Math.log(x1) - Math.log(x0))) * (W - m.l - m.r);
  const sy = (v: number) =>
    H - m.b - ((Math.log(Math.max(v, y0)) - Math.log(y0)) / (Math.log(y1) - Math.log(y0))) * (H - m.t - m.b);
  const svg = el("svg", {
    viewBox: `0 0 ${W} ${H}`,
    role: "img",
    "aria-labelledby": "chart-title chart-desc",
  });
  svg.append(el("title", { id: "chart-title" }, "Surface error against geometry bits per vertex"));
  svg.append(
    el(
      "desc",
      { id: "chart-desc" },
      "Log-log chart; lower and further left is better. One line per method, with 95% bootstrap intervals.",
    ),
  );
  const grid = el("g", { class: "grid" });
  for (const t of logTicks(x0, x1)) {
    grid.append(el("line", { x1: sx(t), x2: sx(t), y1: m.t, y2: H - m.b }));
    grid.append(el("text", { x: sx(t), y: H - m.b + 20, "text-anchor": "middle" }, fmt(t)));
  }
  for (const t of logTicks(y0, y1)) {
    grid.append(el("line", { x1: m.l, x2: W - m.r, y1: sy(t), y2: sy(t) }));
    grid.append(el("text", { x: m.l - 8, y: sy(t) + 4, "text-anchor": "end" }, fmt(t)));
  }
  svg.append(grid);
  svg.append(
    el(
      "text",
      { x: (m.l + W - m.r) / 2, y: H - 12, "text-anchor": "middle", class: "axis" },
      "Geometry bits per vertex (log)",
    ),
  );
  svg.append(
    el(
      "text",
      {
        x: 18,
        y: (m.t + H - m.b) / 2,
        "text-anchor": "middle",
        class: "axis",
        transform: `rotate(-90 18 ${(m.t + H - m.b) / 2})`,
      },
      "RMS surface error, % of diagonal (log)",
    ),
  );
  for (const run of mbb.runs) {
    const style = STYLE[run.method] ?? { label: run.method, color: "#1F2328" };
    const g = el("g", { "data-method": run.method });
    const d = run.points.map(
      (p, i) => `${i ? "L" : "M"}${sx(p.budget).toFixed(1)},${sy(errorPct(p.quality)).toFixed(1)}`,
    );
    g.append(
      el("path", {
        d: d.join(""),
        fill: "none",
        stroke: style.color,
        "stroke-width": 2,
        ...(style.dash ? { "stroke-dasharray": style.dash } : {}),
      }),
    );
    for (const p of run.points) {
      const x = sx(p.budget);
      g.append(
        el("line", {
          x1: x,
          x2: x,
          y1: sy(errorPct(p.ci_low)),
          y2: sy(errorPct(p.ci_high)),
          stroke: style.color,
        }),
      );
      const dot = el("circle", { cx: x, cy: sy(errorPct(p.quality)), r: 3.5, fill: style.color });
      dot.append(
        el("title", {}, `${style.label}: ${fmt(p.budget)} bits/vertex, ${fmt(errorPct(p.quality))}% error`),
      );
      g.append(dot);
    }
    svg.append(g);
  }
  root.replaceChildren(svg);
}

export function renderLegend(root: HTMLElement, mbb: Mbb): void {
  const items = mbb.runs.map((run) => {
    const style = STYLE[run.method] ?? { label: run.method, color: "#1F2328" };
    const li = document.createElement("li");
    const sw = document.createElement("span");
    sw.className = "swatch";
    sw.style.backgroundColor = style.color;
    if (style.dash) sw.classList.add("dashed");
    li.append(sw, document.createTextNode(style.label));
    return li;
  });
  root.replaceChildren(...items);
}

export function renderTable(root: HTMLElement, mbb: Mbb): void {
  const rows = mbb.runs.flatMap((run) =>
    run.points.map((p) => {
      const tr = document.createElement("tr");
      const cells = [
        STYLE[run.method]?.label ?? run.method,
        p.budget.toFixed(2),
        errorPct(p.quality).toFixed(4),
        `${errorPct(p.ci_high).toFixed(4)} – ${errorPct(p.ci_low).toFixed(4)}`,
      ];
      for (const [i, c] of cells.entries()) {
        const td = document.createElement(i === 0 ? "th" : "td");
        if (i === 0) td.setAttribute("scope", "row");
        td.textContent = c;
        tr.append(td);
      }
      return tr;
    }),
  );
  root.replaceChildren(...rows);
}
