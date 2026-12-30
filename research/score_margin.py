"""Is the perfect order choice real? Strict comparison with the right order listed LAST, score ratio
(wrong / right), and robustness to vertex noise of the kind lossy file formats add. The score is
computed from the three (noisy) meshes only. Writes results/score_margin.json."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from family2 import _init, relief, skin, stroke

HERE = Path(__file__).resolve().parent
NOISE = (0.0, 1e-4, 3e-4, 1e-3)  # standard deviation, fraction of the diagonal


def run(path: str) -> list[dict[str, object]]:
    import methods

    from hel.mesh import load

    base = load(path)
    ctx = methods.Context.of(base)
    gen = np.random.default_rng(0)
    out: list[dict[str, object]] = []
    for angle in (2, 10, 40):
        for name, edit in (
            ("stroke 0.01", stroke(0.01, (-0.6, 0.5), (0.6, 0.5))),
            ("relief 0.06", relief(5, 0.06)),
        ):
            pose = skin(8, angle)(base, base.vertices)
            other = edit(base, base.vertices)
            for noise in NOISE:
                a, b = (base.with_vertices(v + noise * gen.normal(size=v.shape)) for v in (pose, other))
                right = methods.detail_score(ctx, methods.lft(ctx, a, b).vertices, a, b)
                wrong = methods.detail_score(ctx, methods.lft(ctx, b, a).vertices, a, b)
                out.append({"mesh": Path(path).stem, "angle": angle, "detail": name, "noise": noise,
                            "ratio": wrong / max(right, 1e-300), "strictly_right": right < wrong})  # fmt: skip
    return out


def main() -> None:
    meshes = sorted(str(p) for p in (HERE / "data" / "meshes").glob("*.ply") if p.stem != "character_37384")
    with ProcessPoolExecutor(max_workers=8, initializer=_init) as pool:
        rows = [r for part in pool.map(run, meshes) for r in part]
    (HERE / "results" / "score_margin.json").write_text(json.dumps(rows, indent=1) + "\n")
    for noise in NOISE:
        for angle in (2, 10, 40):
            for detail in ("stroke 0.01", "relief 0.06"):
                sub = [r for r in rows if (r["noise"], r["angle"], r["detail"]) == (noise, angle, detail)]
                q = np.array([r["ratio"] for r in sub], dtype=float)
                print(f"noise {noise:.0e} pose {angle:2d} {detail}: right {sum(bool(r['strictly_right']) for r in sub)}/{len(sub)}"
                      f"  score ratio min {q.min():.2f} median {np.median(q):.1f}")  # fmt: skip


if __name__ == "__main__":
    main()
