import type { Hologram } from "../viewer/hologram";
import { type MergeDemo, parseMergeDemo, vertexColors } from "./demo";

export async function setupMerge(animate: boolean): Promise<void> {
  const root = document.querySelector<HTMLElement>("#merge-root");
  const readout = document.querySelector<HTMLElement>("#merge-readout");
  const toggle = document.querySelector<HTMLInputElement>("#bandmap");
  const caption = document.querySelector<HTMLElement>("#theirs-caption");
  if (!root || !readout || !toggle || !caption) return;
  const res = await fetch("/data/merge-demo.bin");
  const demo: MergeDemo = parseMergeDemo(await res.arrayBuffer());
  let panes: Hologram[] = [];
  try {
    const { Hologram } = await import("../viewer/hologram");
    panes = ["#pane-ours", "#pane-theirs", "#pane-merged"].map((sel) => {
      const canvas = document.querySelector<HTMLCanvasElement>(sel);
      if (!canvas) throw new Error(`missing ${sel}`);
      return new Hologram({ canvas, animate });
    });
  } catch {
    root.dataset.webgl = "off";
  }
  let current = 0;
  const show = () => {
    const sc = demo.scenarios[current];
    if (!sc) return;
    root.dataset.scenario = String(current);
    root.dataset.map = toggle.checked ? "on" : "off";
    caption.textContent = current === 0 ? "theirs: sculpt" : "theirs: counter-pose";
    const sets = [sc.ours, sc.theirs, sc.merged];
    const colors = toggle.checked ? vertexColors(demo, sc) : null;
    panes.forEach((pane, i) => {
      const pos = sets[i];
      if (!pos) return;
      pane.setMesh(demo.faces, pos, new Uint32Array(0));
      pane.setColors(colors);
    });
    readout.dataset.conflicts = String(sc.conflicts);
    readout.textContent =
      sc.conflicts === 0
        ? `0 band conflicts across ${demo.patches} patches · merged RMS to the ground truth ` +
          `${sc.rmsPct.toFixed(3)} % of the diagonal (adding the two vertex deltas: ${sc.naivePct.toFixed(3)} %)`
        : `${sc.conflicts} band conflicts across ${demo.patches} patches: both sides changed the low band`;
  };
  for (const radio of document.querySelectorAll<HTMLInputElement>('input[name="scenario"]')) {
    radio.addEventListener("change", () => {
      if (radio.checked) {
        current = Number(radio.value);
        show();
      }
    });
  }
  toggle.addEventListener("change", show);
  window.addEventListener("resize", () => {
    for (const p of panes) {
      p.resize();
      p.render(performance.now());
    }
  });
  show();
}
