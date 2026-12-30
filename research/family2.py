"""An untouched second edit family: every threshold frozen, run once, reported as is.

Poses are linear blend skinning over a four-bone chain (production-style posing, unlike the analytic
bends of edits.py). Details are brush strokes (chains of dabs), regional smoothing and medium relief.
The conflict thresholds are the ones chosen on the first family's tuning meshes. Label validity is
checked on the geometry: "partly" pairs must share 10-90% of the smaller edit's vertices and disjoint
pairs none; cases that fail are dropped and counted. Writes results/family2.json.
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
JOINTS = (-0.45, 0.0, 0.45)
EPS = 1e-3


def _rotation(rotvec: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return np.asarray(Rotation.from_rotvec(rotvec).as_matrix())


def skin(seed: int, degrees: float, joints: tuple[int, ...] = (0, 1, 2)):  # type: ignore[no-untyped-def]
    gen = np.random.default_rng(seed)
    axes = gen.normal(size=(3, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)

    def edit(base, x):  # type: ignore[no-untyped-def]
        import edits

        fr = edits.Frame.of(base)
        q0, q = fr.to_local(base.vertices), fr.to_local(x)
        t = q0[:, 0] / fr.extent[0]  # weights come from the rest pose, as in a rig
        steps = [np.clip((t - j) / 0.3 + 0.5, 0, 1) for j in JOINTS]
        s = np.stack([np.ones(len(t)), *(u * u * (3 - 2 * u) for u in steps), np.zeros(len(t))])
        weights = s[:-1] - s[1:]
        rot, off = np.eye(3), np.zeros(3)
        out = weights[0][:, None] * q
        for k in range(3):
            pivot = np.array([JOINTS[k] * fr.extent[0], 0.0, 0.0])
            r = _rotation(np.radians(degrees if k in joints else 0.0) * axes[k])
            rot, off = rot @ r, off + rot @ (pivot - r @ pivot)
            out += weights[k + 1][:, None] * (q @ rot.T + off)
        return fr.to_world(out)

    return edit


def stroke(height: float, start: tuple[float, float], end: tuple[float, float], radius: float = 0.09):  # type: ignore[no-untyped-def]
    """Dabs from ``start`` to ``end``, each (position along the long axis, angle around it)."""

    def edit(base, x):  # type: ignore[no-untyped-def]
        import edits

        from hel.mesh import vertex_normals

        fr = edits.Frame.of(base)
        q = fr.to_local(base.vertices)
        w = np.zeros(len(q))
        for u in np.linspace(0, 1, 9):
            t, ang = (1 - u) * np.array(start) + u * np.array(end)
            aim = np.array([t * fr.extent[0], np.cos(ang) * fr.extent[1], np.sin(ang) * fr.extent[2]])
            c = base.vertices[np.argmin(np.linalg.norm(q - aim, axis=1))]
            d = np.linalg.norm(base.vertices - c, axis=1) / radius
            w = np.maximum(w, np.where(d < 1, (1 - d * d) ** 2, 0.0))
        return x + (height * w)[:, None] * vertex_normals(base)

    return edit


def smooth(lo: float, hi: float, rounds: int = 25):  # type: ignore[no-untyped-def]
    def edit(base, x):  # type: ignore[no-untyped-def]
        import edits

        from hel.mesh import adjacency

        fr = edits.Frame.of(base)
        w = edits._window(fr.to_local(base.vertices)[:, 0] / fr.extent[0], lo, hi)[:, None]
        adj = adjacency(base.faces, base.n_vertices)
        deg = np.asarray(adj.sum(axis=1)).ravel()[:, None]
        y = base.vertices.copy()
        for _ in range(rounds):
            y = y + 0.5 * w * ((adj @ y) / deg - y)
        return x + (y - base.vertices)

    return edit


def relief(seed: int, height: float = 0.008):  # type: ignore[no-untyped-def]
    gen = np.random.default_rng(seed)
    d = gen.normal(size=(5, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    freq, phase = gen.uniform(35, 55, 5), gen.uniform(0, 6.28, 5)

    def edit(base, x):  # type: ignore[no-untyped-def]
        from hel.mesh import vertex_normals

        p = sum(np.sin(f * (base.vertices @ v) + h) for f, v, h in zip(freq, d, phase, strict=True)) / 2.5
        return x + height * p[:, None] * vertex_normals(base)

    return edit


def cases():  # type: ignore[no-untyped-def]
    up, down = 0.03, -0.03
    along = ((-0.6, 0.5), (0.6, 0.5))
    # name, label, first edit (the pose where there is one), second edit, disjoint by design
    return [
        ("skin35+stroke", "compatible", skin(1, 35), stroke(up, *along), False),
        ("skin50+carved stroke", "compatible", skin(2, 50), stroke(down, *along), False),
        ("skin35+smoothing", "compatible", skin(3, 35), smooth(-0.5, 0.5), False),
        ("skin25+medium relief", "compatible", skin(4, 25), relief(5), False),
        ("one joint 60+stroke", "compatible", skin(5, 60, (1,)), stroke(up, *along), False),
        (
            "strokes apart",
            "compatible",
            stroke(up, (-0.8, 0.5), (-0.4, 0.5)),
            stroke(down, (0.4, 0.5), (0.8, 0.5)),
            True,
        ),
        ("strokes crossing", "partly", stroke(up, *along), stroke(down, (0.0, -0.9), (0.0, 1.9)), False),
        (
            "strokes half shared",
            "partly",
            stroke(up, (-0.6, 0.5), (0.2, 0.5)),
            stroke(down, (-0.2, 0.5), (0.6, 0.5)),
            False,
        ),
        ("two skin poses", "conflicting", skin(1, 40), skin(6, 40), False),
        ("stroke vs opposite", "conflicting", stroke(up, *along), stroke(down, *along), False),
        ("relief vs smoothing", "conflicting", relief(7), smooth(-1.2, 1.2), False),
    ]


def run(path: str) -> list[dict[str, object]]:
    import methods
    import quality
    from analyze import flag_case

    from hel import merge as hel_merge
    from hel.mesh import load

    chosen = json.loads((HERE / "results" / "merge_summary.json").read_text())["conflict_tuned_on_split"][
        "chosen"
    ]
    limits = tuple(chosen[k] for k in ("coarse_threshold", "fine_threshold", "comparable", "min_patches"))
    base = load(path)
    ctx = methods.Context.of(base)
    rows: list[dict[str, object]] = []
    for name, label, first, second, disjoint in cases():
        a, b = (base.with_vertices(e(base, base.vertices)) for e in (first, second))
        moved = [np.linalg.norm(m.vertices - base.vertices, axis=1) > EPS for m in (a, b)]
        shared = float((moved[0] & moved[1]).sum() / max(1, min(moved[0].sum(), moved[1].sum())))
        row: dict[str, object] = {
            "mesh": Path(path).stem,
            "pair": name,
            "label": label,
            "overlap": round(shared, 3),
        }
        row["valid"] = bool((label != "partly" or 0.1 <= shared <= 0.9) and (not disjoint or shared == 0))
        row["flagged"] = flag_case(methods.patch_features(ctx, a, b), *limits)
        released = hel_merge.merge(base, a, b, band=ctx.band)
        row["released_flagged"] = bool(released.conflicts)
        if label == "compatible":
            truth = first(base, b.vertices)  # pose the sculpted mesh, as a rig would
            merged = {
                "told_order": methods.lft(ctx, a, b), "wrong_order": methods.lft(ctx, b, a),
                "both_ways_pick": methods.lft_pick(ctx, a, b), "per_patch_score": methods.auto_score(ctx, a, b).mesh,
                "offsets": methods.offsets(ctx, a, b), "released": released.mesh, "csculpt": methods.csculpt_merge(ctx, a, b),
            }  # fmt: skip
            row["position_pct"] = {k: round(quality.position_error(m, truth), 5) for k, m in merged.items()}
            row["normal_deg"] = {k: round(quality.normal_error(m, truth), 3) for k, m in merged.items()}
        rows.append(row)
    return rows


def _init() -> None:
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)
    sys.path.insert(0, str(HERE))


def main() -> None:
    t0 = time.perf_counter()
    meshes = sorted(str(p) for p in (HERE / "data" / "meshes").glob("*.ply") if p.stem != "character_37384")
    with ProcessPoolExecutor(max_workers=8, initializer=_init) as pool:
        rows = [r for part in pool.map(run, meshes) for r in part]
    ok = [r for r in rows if r["valid"]]
    comp = [r for r in ok if r["label"] == "compatible"]
    ids = sorted({r["mesh"] for r in comp})
    draws = np.random.default_rng(0).integers(0, len(ids), (2000, len(ids)))
    errors = {}
    for m in comp[0]["position_pct"]:  # type: ignore[attr-defined]
        per = np.array([np.mean([r["position_pct"][m] for r in comp if r["mesh"] == i]) for i in ids])  # type: ignore[index]
        ci = np.percentile(per[draws].mean(axis=1), [2.5, 97.5])
        errors[m] = {"mean": round(float(per.mean()), 4), "ci95": [round(float(c), 4) for c in ci]}

    def rate(key: str, label: str) -> str:
        sub = [r for r in ok if r["label"] == label]
        wrong = [r for r in sub if bool(r[key]) == (label == "compatible")]
        return f"{len(wrong)}/{len(sub)}"

    summary = {
        "cases": len(rows), "dropped_invalid_labels": len(rows) - len(ok), "position_pct": errors,
        "detector_wrong": {k: {lab: rate(k, lab) for lab in ("compatible", "partly", "conflicting")} for k in ("flagged", "released_flagged")},
        "per_pair_wrong": {n: rate_pair(ok, n) for n, *_ in cases()},
    }  # fmt: skip
    doc = {"generated_by": "research/family2.py", "summary": summary, "rows": rows}
    (HERE / "results" / "family2.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(summary, indent=1), f"\n{time.perf_counter() - t0:.0f}s")


def rate_pair(rows: list[dict[str, object]], name: str) -> str:
    sub = [r for r in rows if r["pair"] == name]
    return f"{sum(bool(r['flagged']) == (r['label'] == 'compatible') for r in sub)}/{len(sub)}"


if __name__ == "__main__":
    main()
