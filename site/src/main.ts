import "@fontsource/newsreader/400.css";
import "@fontsource/newsreader/600.css";
import "@fontsource/newsreader/400-italic.css";
import "@fontsource/ibm-plex-mono/400.css";
import "@fontsource/ibm-plex-mono/500.css";
import "./styles.css";
import { layerLabel } from "./bands";
import { type Mbb, renderChart, renderLegend, renderTable } from "./chart";
import { type Detail, renderDetail } from "./detail";
import { setupMerge } from "./merge/view";
import { initMotion, motionAllowed } from "./motion";
import { arrivalTimes, formatBandwidth, layersAt, sliderToBandwidth } from "./viewer/schedule";
import { parseStream, type Stream } from "./viewer/stream";

initMotion();

const $ = <T extends Element>(sel: string) => document.querySelector<T>(sel);

async function loadResults(): Promise<void> {
  const chart = $<HTMLElement>("#chart");
  const legend = $<HTMLElement>("#legend");
  const table = $<HTMLElement>("#results-body");
  if (!chart || !legend || !table) return;
  const res = await fetch("/data/mbb.json");
  const mbb = (await res.json()) as Mbb;
  renderChart(chart, mbb);
  renderLegend(legend, mbb);
  renderTable(table, mbb);
  const detailBody = $<HTMLElement>("#detail-body");
  if (detailBody) {
    const detail = (await (await fetch("/data/bench_detail.json")).json()) as Detail;
    renderDetail(detailBody, detail);
  }
}

interface Figure {
  model: string;
  stream: Stream | null;
  mode: 0 | 1;
  layer: number;
  timer: number | null;
}

async function setupFigure(): Promise<void> {
  const root = $<HTMLElement>("#figure-root");
  const canvas = $<HTMLCanvasElement>("#hologram");
  const layerInput = $<HTMLInputElement>("#layer");
  const bwInput = $<HTMLInputElement>("#bandwidth");
  const bwOut = $<HTMLOutputElement>("#bandwidth-out");
  const replay = $<HTMLButtonElement>("#replay");
  const creases = $<HTMLInputElement>("#creases");
  const readout = $<HTMLElement>("#readout");
  if (!root || !canvas || !layerInput || !bwInput || !bwOut || !replay || !creases || !readout) return;

  let holo: import("./viewer/hologram").Hologram | null = null;
  try {
    const { Hologram } = await import("./viewer/hologram");
    holo = new Hologram({ canvas, animate: motionAllowed() });
  } catch {
    root.dataset.webgl = "off";
  }
  const state: Figure = { model: "creature", stream: null, mode: 0, layer: 5, timer: null };

  const show = (layer: number, morph = true) => {
    const s = state.stream;
    if (!s) return;
    state.layer = layer;
    layerInput.value = String(layer);
    const info = s.info[state.mode]?.[layer];
    const pos = s.positions[state.mode]?.[layer];
    if (!info || !pos) return;
    const n = s.vertices;
    readout.dataset.layer = String(layer + 1);
    readout.dataset.mode = state.mode === 0 ? "features" : "plain";
    readout.textContent =
      `Layer ${layer + 1} of ${s.info[0]?.length ?? 0} (${layerLabel(layer)} per patch) · ` +
      `${((info.bits + s.connectivityBits) / n).toFixed(2)} bits per vertex received (whole stream) · ` +
      `RMS error ${info.rmsPct.toFixed(3)} % of the diagonal`;
    layerInput.setAttribute("aria-valuetext", readout.textContent);
    if (holo) {
      if (morph) holo.morphTo(pos);
      else holo.setMesh(s.faces, pos, s.creases);
      holo.showCreases(state.mode === 0);
    }
  };

  const stop = () => {
    if (state.timer !== null) cancelAnimationFrame(state.timer);
    state.timer = null;
  };

  const play = () => {
    stop();
    const s = state.stream;
    if (!s) return;
    if (!motionAllowed()) {
      show((s.info[0]?.length ?? 1) - 1, false);
      return;
    }
    const bps = sliderToBandwidth(Number(bwInput.value) / 100);
    const bits = (s.info[state.mode] ?? []).map((i) => i.bits);
    const arrivals = arrivalTimes(s.connectivityBits, bits, bps);
    const start = performance.now();
    show(0, false);
    let shown = 0;
    const tick = (now: number) => {
      const k = layersAt((now - start) / 1000, arrivals);
      if (k - 1 > shown) {
        shown = k - 1;
        show(shown);
      }
      state.timer = shown < bits.length - 1 ? requestAnimationFrame(tick) : null;
    };
    state.timer = requestAnimationFrame(tick);
  };

  const load = async (model: string) => {
    stop();
    state.model = model;
    root.setAttribute("aria-busy", "true");
    const res = await fetch(`/data/${model}-progressive.bin`);
    state.stream = parseStream(await res.arrayBuffer());
    root.setAttribute("aria-busy", "false");
    root.dataset.model = model;
    play();
  };

  const updateBandwidth = () => {
    bwOut.value = formatBandwidth(sliderToBandwidth(Number(bwInput.value) / 100));
  };
  bwInput.addEventListener("input", updateBandwidth);
  bwInput.addEventListener("change", play);
  updateBandwidth();
  replay.addEventListener("click", play);
  layerInput.addEventListener("input", () => {
    stop();
    show(Number(layerInput.value));
  });
  creases.addEventListener("change", () => {
    state.mode = creases.checked ? 0 : 1;
    show(state.layer);
  });
  for (const radio of document.querySelectorAll<HTMLInputElement>('input[name="model"]')) {
    radio.addEventListener("change", () => {
      if (radio.checked) void load(radio.value);
    });
  }
  window.addEventListener("resize", () => {
    holo?.resize();
    holo?.render(performance.now());
  });
  await load("creature");
}

void loadResults();
void setupFigure();
void setupMerge(motionAllowed());
if (__MOONSHOT__) {
  void import("./sound/view").then((m) => m.setupSound());
} else {
  document.querySelector("#hear")?.remove();
}
