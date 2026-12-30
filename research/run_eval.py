"""Run the merge evaluation over the dataset and write research/results/merge_eval.json.

    research/.venv/bin/python research/run_eval.py [--workers N] [--limit N]

The development mesh (character_37384), on which the conflict-detection thresholds and the relief
frequency were set, is excluded.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEV_MESH = "character_37384"


def _init() -> None:
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)
    sys.path.insert(0, str(HERE))


def evaluate_mesh(path: str) -> list[dict[str, object]]:
    import edits
    import methods
    import quality

    from hel import merge as hel_merge
    from hel.mesh import load

    base = load(path)
    name = Path(path).stem
    ctx = methods.Context.of(base)
    rows = []
    frame = edits.Frame.of(base)
    for pr in edits.pairs():
        a = base.with_vertices(pr.a(base, frame))
        b = base.with_vertices(pr.b(base, frame))
        pose, other = (a, b) if pr.kinds[0] == "pose" else (b, a)
        t0 = time.perf_counter()
        auto = methods.auto(ctx, a, b)
        scored = methods.auto_score(ctx, a, b)
        released = hel_merge.merge(base, a, b, band=ctx.band)
        results = {
            "offsets": methods.offsets(ctx, a, b),
            "lft_oracle": methods.lft(ctx, pose, other),
            "lft_wrong": methods.lft(ctx, other, pose),
            "lft_pick": methods.lft_pick(ctx, a, b),
            "laplacian_oracle": methods.laplacian(ctx, pose, other),
            "csculpt": methods.csculpt_merge(ctx, a, b),
            "band_add": released.mesh,
            "auto": auto.mesh,
            "auto_score": scored.mesh,
        }
        if pr.kinds == ("mixed", "mixed"):
            # No single global order is right here; the oracle gets the better of the two orders below.
            results["lft_oracle"] = None  # type: ignore[assignment]
        flags = {
            "auto": bool(auto.conflicts),
            "band_add": bool(released.conflicts),
            "csculpt": False,  # cSculpt never reports conflicts by design
        }
        row: dict[str, object] = {
            "mesh": name,
            "group": name.split("_")[0],
            "pair": pr.name,
            "label": pr.label,
            "kinds": list(pr.kinds),
            "flags": flags,
            "auto_patches_flagged": len(auto.conflicts),
            "patch_features": [[round(x, 6) for x in f] for f in methods.patch_features(ctx, a, b)],
            "seconds": round(time.perf_counter() - t0, 2),
        }
        if pr.truth is not None:
            truth = pr.truth(base, frame)
            mask = pr.region(base) if pr.region is not None else None
            truth_mesh = base.with_vertices(truth)
            row["truth_self_intersections"] = quality.self_intersections(truth_mesh)
            metrics = {}
            if results["lft_oracle"] is None:
                cands = [methods.lft(ctx, a, b), methods.lft(ctx, b, a)]
                errs = [quality.position_error(c, truth, mask) for c in cands]
                results["lft_oracle"] = cands[int(np.argmin(errs))]
                results["lft_wrong"] = cands[int(np.argmax(errs))]
                laps = [methods.laplacian(ctx, a, b), methods.laplacian(ctx, b, a)]
                results["laplacian_oracle"] = min(laps, key=lambda c: quality.position_error(c, truth, mask))
            for key, res in results.items():
                metrics[key] = {
                    "position_pct": round(quality.position_error(res, truth, mask), 6),
                    "normal_deg": round(quality.normal_error(res, truth, mask), 4),
                    "self_intersections": quality.self_intersections(res),
                    "visual_deg": round(quality.visual_difference(res, truth_mesh), 4),
                }
            row["metrics"] = metrics
            if pr.kinds == ("pose", "detail"):
                row["auto_pose_side_correct_share"] = round(float(np.mean(auto.pose_side_a)), 4)
        rows.append(row)
    return rows


def rescore_csculpt(path: str) -> dict[tuple[str, str], dict[str, float]]:
    """Recompute only the cSculpt column (used after a change to the rebuild)."""
    import csculpt
    import edits
    import quality

    from hel.mesh import load

    base = load(path)
    hierarchy, frame, out = csculpt.Hierarchy(base), edits.Frame.of(base), {}
    for pr in edits.pairs():
        if pr.truth is None:
            continue
        a, b = (base.with_vertices(e(base, frame)) for e in (pr.a, pr.b))
        truth = pr.truth(base, frame)
        mask = pr.region(base) if pr.region is not None else None
        res = csculpt.merge(base, a, b, hierarchy)
        out[(Path(path).stem, pr.name)] = {
            "position_pct": round(quality.position_error(res, truth, mask), 6),
            "normal_deg": round(quality.normal_error(res, truth, mask), 4),
            "self_intersections": quality.self_intersections(res),
            "visual_deg": round(quality.visual_difference(res, base.with_vertices(truth)), 4),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only-csculpt", action="store_true", help="refresh only the cSculpt column")
    args = ap.parse_args()
    meshes = sorted(str(p) for p in (HERE / "data" / "meshes").glob("*.ply") if p.stem != DEV_MESH)
    if args.limit:
        meshes = meshes[: args.limit]
    t0 = time.perf_counter()
    if args.only_csculpt:
        path = HERE / "results" / "merge_eval.json"
        doc = json.loads(path.read_text())
        new: dict[tuple[str, str], dict[str, float]] = {}
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init) as pool:
            for part in pool.map(rescore_csculpt, meshes):
                new |= part
        scored = [r for r in doc["rows"] if "metrics" in r]
        if {(r["mesh"], r["pair"]) for r in scored} != set(new):
            raise SystemExit("case list differs from the stored evaluation; run the full evaluation")
        for r in scored:
            r["metrics"]["csculpt"] = new[(r["mesh"], r["pair"])]
        path.write_text(json.dumps(doc, indent=1) + "\n")
        print(f"refreshed cSculpt on {len(new)} cases")
        return 0
    rows: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init) as pool:
        for i, part in enumerate(pool.map(evaluate_mesh, meshes), 1):
            rows += part
            print(f"[{i}/{len(meshes)}] {Path(meshes[i - 1]).stem}", flush=True)
    out = HERE / "results" / "merge_eval.json"
    out.parent.mkdir(exist_ok=True)
    doc = {
        "generated_by": "research/.venv/bin/python research/run_eval.py",
        "meshes": len(meshes),
        "excluded_dev_mesh": DEV_MESH,
        "seconds": round(time.perf_counter() - t0, 1),
        "rows": rows,
    }
    out.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {out} ({len(rows)} cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
