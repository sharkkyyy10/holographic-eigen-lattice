"""Summarise research/results/merge_eval.json into research/results/merge_summary.json (and print it).

Go/stop rule (from the research plan): with automatic ordering, the method must come within 10% of
the local-frame baseline that is told the order, on mean position error over compatible cases.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
METHODS = (
    "offsets",
    "lft_oracle",
    "lft_wrong",
    "lft_pick",
    "laplacian_oracle",
    "csculpt",
    "band_add",
    "auto",
    "auto_score",
)
METRICS = ("position_pct", "normal_deg", "visual_deg")


def stats(values: list[float]) -> dict[str, float]:
    a = np.asarray(values, dtype=float)
    return {"mean": round(float(a.mean()), 5), "median": round(float(np.median(a)), 5), "n": len(a)}


def flag_case(features: list[list[float]], tc: float, tf: float, rho: float, m: int) -> bool:
    n = 0
    for ca, cb, cab, fa, fb, fab in features:
        coarse = ca > tc and cb > tc and cab > tc and min(ca, cb) >= rho * max(ca, cb)
        fine = fa > tf and fb > tf and fab > tf
        n += int(coarse or fine)
    return n >= m


def rates(rows: list[dict[str, object]], flags: list[bool]) -> dict[str, object]:
    should = [f for r, f in zip(rows, flags, strict=True) if r["label"] != "compatible"]
    compat = [f for r, f in zip(rows, flags, strict=True) if r["label"] == "compatible"]
    by = {
        lab: [f for r, f in zip(rows, flags, strict=True) if r["label"] == lab]
        for lab in ("partly", "conflicting")
    }
    return {
        "missed_conflicts": f"{sum(not f for f in should)}/{len(should)}",
        "missed_partly": f"{sum(not f for f in by['partly'])}/{len(by['partly'])}",
        "missed_conflicting": f"{sum(not f for f in by['conflicting'])}/{len(by['conflicting'])}",
        "false_alarms": f"{sum(compat)}/{len(compat)}",
        "balanced_error": round(
            0.5 * (sum(not f for f in should) / max(len(should), 1) + sum(compat) / max(len(compat), 1)), 4
        ),
    }


def tune_conflicts(rows: list[dict[str, object]]) -> dict[str, object]:
    """Grid-search the detector on a third of the meshes, report it on the other two thirds."""
    meshes = sorted({r["mesh"] for r in rows})
    tune_set = set(meshes[::3])
    tune = [r for r in rows if r["mesh"] in tune_set]
    test = [r for r in rows if r["mesh"] not in tune_set]
    grid_t = [0.002, 0.003, 0.004, 0.006, 0.008, 0.012, 0.016, 0.024, 0.032]
    best = None
    for tc in grid_t:
        for tf in grid_t:
            for rho in (0.0, 0.25, 0.5, 0.75):
                for m in (1, 2, 3, 5, 8):
                    flags = [flag_case(r["patch_features"], tc, tf, rho, m) for r in tune]  # type: ignore[arg-type]
                    err = rates(tune, flags)["balanced_error"]
                    if best is None or err < best[0]:  # type: ignore[operator]
                        best = (err, tc, tf, rho, m)
    assert best is not None
    _, tc, tf, rho, m = best
    test_flags = [flag_case(r["patch_features"], tc, tf, rho, m) for r in test]  # type: ignore[arg-type]
    frozen = [bool(r["flags"]["auto"]) for r in test]  # type: ignore[index]
    released = [bool(r["flags"]["band_add"]) for r in test]  # type: ignore[index]
    return {
        "tuning_meshes": len(tune_set), "test_meshes": len(meshes) - len(tune_set),
        "chosen": {"coarse_threshold": tc, "fine_threshold": tf, "comparable": rho, "min_patches": m},
        "tuning_set": rates(tune, [flag_case(r["patch_features"], tc, tf, rho, m) for r in tune]),  # type: ignore[arg-type]
        "test_set_tuned": rates(test, test_flags),
        "test_set_frozen_dev_rule": rates(test, frozen),
        "test_set_band_add": rates(test, released),
        "test_set_csculpt": rates(test, [False] * len(test)),
    }  # fmt: skip


def main() -> int:
    doc = json.loads((HERE / "results" / "merge_eval.json").read_text())
    rows = doc["rows"]
    scored = [r for r in rows if "metrics" in r and r["label"] == "compatible"]
    pose_detail = [r for r in scored if r["kinds"] == ["pose", "detail"]]
    summary: dict[str, object] = {
        "cases": len(rows),
        "meshes": doc["meshes"],
        "compatible_scored": len(scored),
    }

    def table(subset: list[dict[str, object]]) -> dict[str, object]:
        out = {}
        for m in METHODS:
            entry = {k: stats([r["metrics"][m][k] for r in subset]) for k in METRICS}  # type: ignore[index]
            excess = [r["metrics"][m]["self_intersections"] - r["truth_self_intersections"] for r in subset]  # type: ignore[index]
            entry["self_intersections_over_truth"] = stats(excess)
            out[m] = entry
        return out

    summary["compatible"] = table(scored)
    summary["pose_plus_detail"] = table(pose_detail)

    def head_to_head(a: str, b: str, subset: list[dict[str, object]]) -> dict[str, int]:
        wins = sum(r["metrics"][a]["position_pct"] < r["metrics"][b]["position_pct"] for r in subset)  # type: ignore[index]
        return {"wins": int(wins), "losses": len(subset) - int(wins), "of": len(subset)}

    summary["head_to_head_pose_plus_detail"] = {
        "band_add_vs_lft_oracle": head_to_head("band_add", "lft_oracle", pose_detail),
        "band_add_vs_lft_wrong": head_to_head("band_add", "lft_wrong", pose_detail),
        "auto_vs_lft_oracle": head_to_head("auto", "lft_oracle", pose_detail),
        "auto_vs_lft_wrong": head_to_head("auto", "lft_wrong", pose_detail),
        "auto_vs_csculpt": head_to_head("auto", "csculpt", pose_detail),
        "auto_vs_offsets": head_to_head("auto", "offsets", pose_detail),
    }

    def ratio(subset: list[dict[str, object]]) -> dict[str, float]:
        auto = np.array([r["metrics"]["auto"]["position_pct"] for r in subset])  # type: ignore[index]
        oracle = np.array([r["metrics"]["lft_oracle"]["position_pct"] for r in subset])  # type: ignore[index]
        per_case = auto / np.maximum(oracle, 1e-12)
        return {
            "mean_error_ratio": round(float(auto.mean() / oracle.mean()), 4),
            "median_case_ratio": round(float(np.median(per_case)), 4),
            "share_cases_within_10pct": round(float(np.mean(per_case <= 1.10)), 4),
        }

    def ratio_of(method: str, subset: list[dict[str, object]]) -> dict[str, float]:
        x = np.array([r["metrics"][method]["position_pct"] for r in subset])  # type: ignore[index]
        o = np.array([r["metrics"]["lft_oracle"]["position_pct"] for r in subset])  # type: ignore[index]
        per = x / np.maximum(o, 1e-12)
        return {"mean_error_ratio": round(float(x.mean() / o.mean()), 4), "median_case_ratio": round(float(np.median(per)), 4),
                "share_cases_within_10pct": round(float(np.mean(per <= 1.10)), 4)}  # fmt: skip

    mixed = [r for r in scored if r["kinds"] == ["mixed", "mixed"]]
    single = [r for r in scored if r["kinds"] != ["mixed", "mixed"]]
    summary["mixed_roles"] = table(mixed) if mixed else {}
    summary["vs_oracle"] = {
        m: {
            "compatible": ratio_of(m, scored),
            "single_role": ratio_of(m, single),
            "mixed": ratio_of(m, mixed) if mixed else {},
            "pose_plus_detail": ratio_of(m, pose_detail),
        }
        for m in ("lft_pick", "auto", "auto_score", "band_add", "offsets", "csculpt")
    }
    go = ratio(scored)

    def decide(method: str, subset: list[dict[str, object]]) -> dict[str, object]:
        r = ratio_of(method, subset)
        return {**r, "decision": "GO" if r["mean_error_ratio"] <= 1.10 else "STOP"}

    summary["go_stop"] = {
        "rule": "automatic ordering within 10% of lft_oracle (told the order) on mean position error",
        "as_written_auto_rotation_all_compatible": {
            **go,
            "decision": "GO" if go["mean_error_ratio"] <= 1.10 else "STOP",
        },
        "per_variant": {
            m: {"single_role": decide(m, single), "all_compatible": decide(m, scored)}
            for m in ("auto", "auto_score", "lft_pick")
        },
        "note": "single_role = each edit is a pose or a detail everywhere (the case where 'told the order' is "
        "defined); mixed-role pairs are compared with the better of the two global orders.",
    }

    conflicts: dict[str, dict[str, object]] = {}
    for det in ("auto", "band_add", "csculpt"):
        by_label: dict[str, list[bool]] = defaultdict(list)
        for r in rows:
            by_label[r["label"]].append(bool(r["flags"][det]))  # type: ignore[index]
        should = by_label["partly"] + by_label["conflicting"]
        conflicts[det] = {
            "missed_conflicts": f"{sum(not f for f in should)}/{len(should)}",
            "missed_conflicting": f"{sum(not f for f in by_label['conflicting'])}/{len(by_label['conflicting'])}",
            "missed_partly": f"{sum(not f for f in by_label['partly'])}/{len(by_label['partly'])}",
            "false_alarms": f"{sum(by_label['compatible'])}/{len(by_label['compatible'])}",
        }
    summary["conflict_detection"] = conflicts

    summary["conflict_tuned_on_split"] = tune_conflicts(rows)

    per_pair: dict[str, dict[str, object]] = {}
    for r in rows:
        p = per_pair.setdefault(r["pair"], {"label": r["label"], "auto_flagged": 0, "n": 0})  # type: ignore[index]
        p["n"] += 1  # type: ignore[operator]
        p["auto_flagged"] += int(r["flags"]["auto"])  # type: ignore[index,operator]
    for name in per_pair:
        sub = [r for r in scored if r["pair"] == name]
        if sub:
            per_pair[name]["auto_over_oracle"] = round(
                float(np.mean([r["metrics"]["auto"]["position_pct"] for r in sub]))  # type: ignore[index]
                / float(np.mean([r["metrics"]["lft_oracle"]["position_pct"] for r in sub])),  # type: ignore[index]
                4,
            )
    summary["per_pair"] = per_pair
    summary["by_group_auto_over_oracle"] = {
        g: ratio([r for r in scored if r["group"] == g]) for g in sorted({r["group"] for r in scored})
    }
    (HERE / "results" / "merge_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(
        json.dumps(
            {
                k: summary[k]
                for k in ("go_stop", "vs_oracle", "head_to_head_pose_plus_detail", "conflict_tuned_on_split")
            },
            indent=1,
        )
    )
    for m in METHODS:
        e = summary["compatible"][m]  # type: ignore[index]
        print(f"{m:17s} pos {e['position_pct']['mean']:.4f}  normal {e['normal_deg']['mean']:.2f}  "
              f"visual {e['visual_deg']['mean']:.2f}  selfint+ {e['self_intersections_over_truth']['mean']:.1f}")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
