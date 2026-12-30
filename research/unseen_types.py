"""Does the conflict detector generalise to edit types it was not tuned on?

Leave-one-pair-type-out: thresholds are chosen on the 13 tuning meshes without that type, then the
held-out type is judged on the 24 test meshes. Writes results/unseen_types.json.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GRID = [0.002, 0.003, 0.004, 0.006, 0.008, 0.012, 0.016, 0.024, 0.032]


def main() -> None:
    rows = json.loads((HERE / "results" / "merge_eval.json").read_text())["rows"]
    width = max(len(r["patch_features"]) for r in rows)
    feat = np.zeros((len(rows), width, 6))
    for i, r in enumerate(rows):
        feat[i, : len(r["patch_features"])] = r["patch_features"]
    mesh = np.array([r["mesh"] for r in rows])
    pair = np.array([r["pair"] for r in rows])
    want = np.array([r["label"] != "compatible" for r in rows])
    tune = np.isin(mesh, sorted(set(mesh))[::3])
    ca, cb, cab, fa, fb, fab = np.moveaxis(feat, 2, 0)
    coarse_min, fine_min = np.minimum(np.minimum(ca, cb), cab), np.minimum(np.minimum(fa, fb), fab)
    balance = np.minimum(ca, cb) / np.maximum(np.maximum(ca, cb), 1e-12)
    flags = []
    for tc, tf, rho in itertools.product(GRID, GRID, (0.0, 0.25, 0.5, 0.75)):
        n = (((coarse_min > tc) & (balance >= rho)) | (fine_min > tf)).sum(axis=1)
        flags += [n >= m for m in (1, 2, 3, 5, 8)]
    grid = np.array(flags)

    def best(train: np.ndarray) -> np.ndarray:
        miss = (~grid[:, train & want]).mean(axis=1)
        alarm = grid[:, train & ~want].mean(axis=1)
        return grid[int(np.argmin(miss + alarm))]

    out = {}
    for name in sorted(set(pair)):
        test = ~tune & (pair == name)
        wrong = best(tune & (pair != name))[test] != want[test]
        out[name] = {"should_flag": bool(want[test][0]), "wrong": int(wrong.sum()), "of": int(test.sum())}
    should = [v for v in out.values() if v["should_flag"]]
    compat = [v for v in out.values() if not v["should_flag"]]
    total = {
        "missed": f"{sum(v['wrong'] for v in should)}/{sum(v['of'] for v in should)}",
        "false_alarms": f"{sum(v['wrong'] for v in compat)}/{sum(v['of'] for v in compat)}",
    }
    (HERE / "results" / "unseen_types.json").write_text(
        json.dumps({"total": total, "types": out}, indent=1) + "\n"
    )
    print(total)
    for k, v in out.items():
        print(
            f"{k:34s} {'should flag' if v['should_flag'] else 'compatible ':11s} wrong {v['wrong']}/{v['of']}"
        )


if __name__ == "__main__":
    main()
