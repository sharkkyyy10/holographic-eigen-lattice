"""Meaning Budget Benchmark (MBB) runner."""

from __future__ import annotations

import json
import platform
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from hel import __version__
from hel.rng import rng

PROTOCOL = "holographic-eigen-lattice"


@dataclass(frozen=True)
class Point:
    budget: float
    quality: float
    ci_low: float
    ci_high: float
    n: int


def bootstrap_ci(values: np.ndarray, seed: int, resamples: int = 1000) -> tuple[float, float]:
    """95% percentile bootstrap interval of the mean, seeded."""
    if values.size == 1:
        v = float(values[0])
        return v, v
    gen = rng(seed)
    idx = gen.integers(0, values.size, size=(resamples, values.size))
    means = values[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def _sphere_points(n: int, seed: int) -> np.ndarray:
    pts = rng(seed).normal(size=(n, 3))
    return np.asarray(pts / np.linalg.norm(pts, axis=1, keepdims=True), dtype=np.float64)


def run(quick: bool, seed: int = 1234) -> dict[str, Any]:
    """Bootstrap-stage benchmark on a point sphere: raw uniform quantisation against a fitted sphere."""
    pts = _sphere_points(500 if quick else 5000, seed)
    diag = float(np.linalg.norm(pts.max(0) - pts.min(0)))
    quant: list[Point] = []
    for bits in (4, 6, 8):
        q = np.round((pts + 1.0) / 2.0 * (2**bits - 1)) / (2**bits - 1) * 2.0 - 1.0
        err = np.linalg.norm(q - pts, axis=1) / diag
        rms = float(np.sqrt(np.mean(err**2)))
        lo, hi = bootstrap_ci(err**2, seed + bits)
        quant.append(
            Point(3.0 * bits, 1.0 - rms, 1.0 - float(np.sqrt(hi)), 1.0 - float(np.sqrt(lo)), len(pts))
        )
    centre = pts.mean(0)
    radius = float(np.linalg.norm(pts - centre, axis=1).mean())
    proj = centre + (pts - centre) / np.linalg.norm(pts - centre, axis=1, keepdims=True) * radius
    err = np.linalg.norm(proj - pts, axis=1) / diag
    rms = float(np.sqrt(np.mean(err**2)))
    lo, hi = bootstrap_ci(err**2, seed)
    sphere = Point(4 * 32 / len(pts), 1.0 - rms, 1.0 - float(np.sqrt(hi)), 1.0 - float(np.sqrt(lo)), len(pts))
    return document(
        task="bootstrap_unit_sphere",
        runs=[("bootstrap:quantize_raw", quant), ("baseline:fitted_sphere", [sphere])],
        seed=seed,
        command="hel bench --quick" if quick else "hel bench --full --out results/mbb.json",
    )


def document(task: str, runs: list[tuple[str, list[Point]]], seed: int, command: str) -> dict[str, Any]:
    """Assemble an MBB v1 document; points are sorted by budget."""
    return {
        "mbb_version": 1,
        "protocol": PROTOCOL,
        "protocol_version": __version__,
        "task": task,
        "quality_metric": "one_minus_rms_over_bbox_diagonal",
        "budget_unit": "bits",
        "runs": [
            {"method": name, "points": [asdict(p) for p in sorted(points, key=lambda p: p.budget)]}
            for name, points in runs
        ],
        "environment": {
            "python": platform.python_version(),
            "platform": f"{sys.platform}-{platform.machine()}",
            "seed": seed,
        },
        "generated_by": command,
    }


def write(doc: dict[str, Any], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n")
