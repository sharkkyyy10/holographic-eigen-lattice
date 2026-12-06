import "@fontsource/newsreader/400.css";
import "@fontsource/newsreader/600.css";
import "@fontsource/newsreader/400-italic.css";
import "@fontsource/ibm-plex-mono/400.css";
import "@fontsource/ibm-plex-mono/500.css";
import "./styles.css";
import { layerLabel } from "./bands";
import { initMotion } from "./motion";

initMotion();
const slider = document.querySelector<HTMLInputElement>("#bands");
const out = document.querySelector<HTMLOutputElement>("#bands-out");
if (slider && out) {
  const update = () => {
    out.value = layerLabel(Number(slider.value));
  };
  slider.addEventListener("input", update);
  update();
}
