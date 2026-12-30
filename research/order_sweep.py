"""Which cue recovers the order from three files? Pose angle x sculpt height, all evaluation meshes.

Cues: the side that moves vertices further (mean displacement), the side whose smooth frames rotate
more, and the reference-free detail score of the two candidate merges. Writes results/order_sweep.json.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from family2 import _init, skin, stroke
from family2 import relief as medium_relief

HERE = Path(__file__).resolve().parent
ANGLES = (2, 5, 10, 20, 40)
HEIGHTS = (0.01, 0.03, 0.06)


def run(path: str) -> list[dict[str, object]]:
    import methods
    import quality

    from hel.mesh import load

    base = load(path)
    ctx = methods.Context.of(base)
    details = {f"stroke {h}": stroke(h, (-0.6, 0.5), (0.6, 0.5)) for h in HEIGHTS}
    details |= {f"relief {h}": medium_relief(5, h) for h in HEIGHTS}
    out: list[dict[str, object]] = []
    for angle in ANGLES:
        pose_edit = skin(8, angle)
        pose = base.with_vertices(pose_edit(base, base.vertices))
        for name, edit in details.items():
            other = base.with_vertices(edit(base, base.vertices))
            truth = pose_edit(base, other.vertices)
            right, wrong = methods.lft(ctx, pose, other), methods.lft(ctx, other, pose)
            move = [float(np.linalg.norm(m.vertices - base.vertices, axis=1).mean()) for m in (pose, other)]
            turn = [float(methods.rotation_deg(ctx, m.vertices).mean()) for m in (pose, other)]
            score = [methods.detail_score(ctx, m.vertices, pose, other) for m in (right, wrong)]
            out.append(
                {
                    "mesh": Path(path).stem, "angle": angle, "detail": name,
                    "right_pct": quality.position_error(right, truth), "wrong_pct": quality.position_error(wrong, truth),
                    "offsets_pct": quality.position_error(methods.offsets(ctx, pose, other), truth),
                    "displacement": move[0] > move[1], "rotation": turn[0] > turn[1], "score": score[0] <= score[1],
                }
            )  # fmt: skip
    return out


def main() -> None:
    t0 = time.perf_counter()
    meshes = sorted(str(p) for p in (HERE / "data" / "meshes").glob("*.ply") if p.stem != "character_37384")
    with ProcessPoolExecutor(max_workers=8, initializer=_init) as pool:
        rows = [r for part in pool.map(run, meshes) for r in part]
    (HERE / "results" / "order_sweep.json").write_text(json.dumps(rows, indent=1) + "\n")
    cues = ("displacement", "rotation", "score")

    def line(label: str, sub: list[dict[str, object]]) -> None:
        right = np.array([r["right_pct"] for r in sub], dtype=float)
        wrong = np.array([r["wrong_pct"] for r in sub], dtype=float)
        text = f"{label:16s} n={len(sub):4d} told {right.mean():.3f} wrong {wrong.mean():.3f} offsets {np.mean([r['offsets_pct'] for r in sub]):.3f} |"
        for c in cues:
            ok = np.array([bool(r[c]) for r in sub])
            text += f" {c} {ok.mean() * 100:5.1f}% -> {np.where(ok, right, wrong).mean():.3f};"
        print(text)

    line("all", rows)
    for a in ANGLES:
        line(f"pose {a} deg", [r for r in rows if r["angle"] == a])
    for d in dict.fromkeys(str(r["detail"]) for r in rows):
        line(d, [r for r in rows if r["detail"] == d])
    print(f"{time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
