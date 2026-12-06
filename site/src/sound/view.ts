import { type Library, rank, type Shape } from "./search";
import { DURATION, pcmHash, SAMPLE_RATE, synthesize, toPcm16, wav } from "./synth";

async function render(shape: Shape): Promise<AudioBuffer | null> {
  const samples = synthesize(shape.spectrum);
  if (typeof OfflineAudioContext === "undefined") return null;
  const ctx = new OfflineAudioContext(1, SAMPLE_RATE * DURATION, SAMPLE_RATE);
  const buf = ctx.createBuffer(1, samples.length, SAMPLE_RATE);
  buf.copyToChannel(samples, 0);
  const src = ctx.createBufferSource();
  src.buffer = buf;
  src.connect(ctx.destination);
  src.start();
  return ctx.startRendering();
}

let live: AudioContext | null = null;

async function play(shape: Shape): Promise<void> {
  try {
    const rendered = await render(shape);
    if (!rendered || typeof AudioContext === "undefined") return;
    live ??= new AudioContext();
    const src = live.createBufferSource();
    src.buffer = rendered;
    src.connect(live.destination);
    src.start();
  } catch {
    // Audio is optional: the ranking still updates when the browser refuses to play.
  }
}

export async function setupSound(): Promise<void> {
  const tiles = document.querySelector<HTMLElement>("#sound-tiles");
  const results = document.querySelector<HTMLOListElement>("#sound-results");
  const status = document.querySelector<HTMLElement>("#sound-status");
  const download = document.querySelector<HTMLAnchorElement>("#sound-download");
  if (!tiles || !results || !status || !download) return;
  const lib = (await (await fetch("/data/fingerprints.json")).json()) as Library;
  const choose = (shape: Shape, sound: boolean) => {
    for (const b of tiles.querySelectorAll("button"))
      b.setAttribute("aria-pressed", String(b.dataset.name === shape.name));
    const ranked = rank(shape, lib.shapes);
    results.dataset.query = shape.name;
    results.replaceChildren(
      ...ranked.map(({ shape: s, distance }) => {
        const li = document.createElement("li");
        li.dataset.name = s.name;
        li.textContent = `${s.label} · distance ${distance.toFixed(4)}`;
        return li;
      }),
    );
    const pcm = toPcm16(synthesize(shape.spectrum));
    status.textContent = `Playing the chord of the ${shape.label} (PCM hash ${pcmHash(pcm)}). Closest shapes:`;
    const blob = new Blob([wav(pcm).slice().buffer], { type: "audio/wav" });
    download.href = URL.createObjectURL(blob);
    download.download = `${shape.name}.wav`;
    download.hidden = false;
    if (sound) void play(shape);
  };
  tiles.replaceChildren(
    ...lib.shapes.map((shape) => {
      const b = document.createElement("button");
      b.type = "button";
      b.dataset.name = shape.name;
      b.setAttribute("aria-pressed", "false");
      b.textContent = `♪ ${shape.label}`;
      b.addEventListener("click", () => choose(shape, true));
      return b;
    }),
  );
}
