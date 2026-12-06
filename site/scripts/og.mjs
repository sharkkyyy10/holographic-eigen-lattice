// Render the 1200x630 Open Graph card to public/og.png with the Playwright browser.
// Run with `npm run og`; the PNG is committed as a designed asset.
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "@playwright/test";

const here = dirname(fileURLToPath(import.meta.url));
const font = (p) => readFileSync(join(here, "..", "node_modules", p)).toString("base64");
const serif = font("@fontsource/newsreader/files/newsreader-latin-600-normal.woff2");
const mono = font("@fontsource/ibm-plex-mono/files/ibm-plex-mono-latin-400-normal.woff2");

const html = `<!doctype html><html><head><style>
@font-face{font-family:S;src:url(data:font/woff2;base64,${serif})}
@font-face{font-family:M;src:url(data:font/woff2;base64,${mono})}
body{margin:0;width:1200px;height:630px;background:#FBFAF6;color:#1F2328;font-family:M;overflow:hidden;position:relative;
background-image:linear-gradient(#E6E2D8 1px,transparent 1px),linear-gradient(90deg,#E6E2D8 1px,transparent 1px);background-size:40px 40px}
.c{position:absolute;left:88px;top:96px;width:640px}
.k{color:#4343B0;letter-spacing:.12em;text-transform:uppercase;font-size:22px}
h1{font-family:S;font-weight:600;font-size:76px;line-height:1.05;margin:24px 0}
p{font-size:26px;color:#545B64;margin:0;line-height:1.4}
svg{position:absolute;right:80px;top:120px}
</style></head><body>
<svg width="360" height="400" viewBox="0 0 360 400" fill="none" stroke-width="6" stroke-linecap="round"><polyline points="0,90.0 6,91.6 12,93.1 18,94.7 24,96.2 30,97.8 36,99.3 42,100.8 48,102.2 54,103.6 60,105.0 66,106.3 72,107.6 78,108.9 84,110.1 90,111.2 96,112.3 102,113.3 108,114.3 114,115.2 120,116.0 126,116.7 132,117.4 138,118.0 144,118.5 150,119.0 156,119.3 162,119.6 168,119.8 174,120.0 180,120.0 186,120.0 192,119.8 198,119.6 204,119.3 210,119.0 216,118.5 222,118.0 228,117.4 234,116.7 240,116.0 246,115.2 252,114.3 258,113.3 264,112.3 270,111.2 276,110.1 282,108.9 288,107.6 294,106.3 300,105.0 306,103.6 312,102.2 318,100.8 324,99.3 330,97.8 336,96.2 342,94.7 348,93.1 354,91.6 360,90.0" stroke="#5B5BD6" stroke-opacity="0.35"/><polyline points="0,170.0 6,172.7 12,175.4 18,178.0 24,180.5 30,182.9 36,185.2 42,187.3 48,189.2 54,190.9 60,192.4 66,193.6 72,194.6 78,195.3 84,195.7 90,195.8 96,195.7 102,195.3 108,194.6 114,193.6 120,192.4 126,190.9 132,189.2 138,187.3 144,185.2 150,182.9 156,180.5 162,178.0 168,175.4 174,172.7 180,170.0 186,167.3 192,164.6 198,162.0 204,159.5 210,157.1 216,154.8 222,152.7 228,150.8 234,149.1 240,147.6 246,146.4 252,145.4 258,144.7 264,144.3 270,144.2 276,144.3 282,144.7 288,145.4 294,146.4 300,147.6 306,149.1 312,150.8 318,152.7 324,154.8 330,157.1 336,159.5 342,162.0 348,164.6 354,167.3 360,170.0" stroke="#5B5BD6" stroke-opacity="0.55"/><polyline points="0,250.0 6,254.6 12,259.0 18,263.1 24,266.5 30,269.2 36,271.1 42,272.1 48,272.1 54,271.1 60,269.2 66,266.5 72,263.1 78,259.0 84,254.6 90,250.0 96,245.4 102,241.0 108,236.9 114,233.5 120,230.8 126,228.9 132,227.9 138,227.9 144,228.9 150,230.8 156,233.5 162,236.9 168,241.0 174,245.4 180,250.0 186,254.6 192,259.0 198,263.1 204,266.5 210,269.2 216,271.1 222,272.1 228,272.1 234,271.1 240,269.2 246,266.5 252,263.1 258,259.0 264,254.6 270,250.0 276,245.4 282,241.0 288,236.9 294,233.5 300,230.8 306,228.9 312,227.9 318,227.9 324,228.9 330,230.8 336,233.5 342,236.9 348,241.0 354,245.4 360,250.0" stroke="#5B5BD6" stroke-opacity="0.75"/><polyline points="0,330.0 6,337.8 12,344.2 18,348.2 24,349.0 30,346.6 36,341.2 42,334.0 48,326.0 54,318.8 60,313.4 66,311.0 72,311.8 78,315.8 84,322.2 90,330.0 96,337.8 102,344.2 108,348.2 114,349.0 120,346.6 126,341.2 132,334.0 138,326.0 144,318.8 150,313.4 156,311.0 162,311.8 168,315.8 174,322.2 180,330.0 186,337.8 192,344.2 198,348.2 204,349.0 210,346.6 216,341.2 222,334.0 228,326.0 234,318.8 240,313.4 246,311.0 252,311.8 258,315.8 264,322.2 270,330.0 276,337.8 282,344.2 288,348.2 294,349.0 300,346.6 306,341.2 312,334.0 318,326.0 324,318.8 330,313.4 336,311.0 342,311.8 348,315.8 354,322.2 360,330.0" stroke="#5B5BD6" stroke-opacity="1"/></svg>
<div class="c"><div class="k">Meaning Budget Lab</div><h1>Holographic Eigen-Lattice</h1>
<p>Send a shape's vibrations, lowest first: progressive spectral 3D compression.</p></div>
</body></html>`;

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1200, height: 630 } });
await page.setContent(html);
await page.waitForTimeout(200);
writeFileSync(join(here, "..", "public", "og.png"), await page.screenshot({ type: "png" }));
await browser.close();
console.log("wrote public/og.png");
