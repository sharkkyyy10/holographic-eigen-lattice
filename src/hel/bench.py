"""Meaning Budget Benchmark (MBB): surface error against whole-file bits per vertex.

Methods
    ``ours``                           spectral layers + pinned seams and sharp features
    ``baseline:spectral_no_features``  the same codec with sharp-feature pinning off
    ``baseline:quantize_entropy``      uniform position quantisation + parallelogram prediction +
                                       arithmetic coding (Draco-like, implemented locally)
    ``experiment:cacoder``             ``ours`` with the reversible-automaton residual coder

Budget: whole-file bits per vertex, everything a decoder needs: header, connectivity (the same
lossless coder for every method), and geometry. Geometry-only bits are also recorded in
``results/bench_detail.json``.

Stress test (``--full`` only, kept out of the MBB average): the creature as raw marching-cubes output
(irregular triangles), coded as is (``stress:ours``) and with the optional tangential pre-pass
(``stress:ours_relax``), both measured against the original raw surface.

Quality: ``1 - RMS``, where RMS is the symmetric surface distance as a fraction of the bounding-box
diagonal, averaged over the assets. Confidence intervals: 95% percentile bootstrap (1,000 seeded
resamples of the surface samples of every asset).
"""

from __future__ import annotations

import dataclasses
import functools
import json
import platform
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from hel import __version__, assets, baselines, container, metrics
from hel.mesh import Mesh
from hel.rng import rng

PROTOCOL = "holographic-eigen-lattice"
RELAX_ROUNDS = 4
RESAMPLES = 1000


@dataclass(frozen=True)
class Point:
    budget: float
    quality: float
    ci_low: float
    ci_high: float
    n: int


def bootstrap_ci(values: np.ndarray, seed: int, resamples: int = RESAMPLES) -> tuple[float, float]:
    """95% percentile bootstrap interval of the mean, seeded."""
    if values.size == 1:
        v = float(values[0])
        return v, v
    gen = rng(seed)
    idx = gen.integers(0, values.size, size=(resamples, values.size))
    means = values[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def _resampled_rms(rep: metrics.Report, gen: np.random.Generator, resamples: int) -> np.ndarray:
    """Bootstrap replicates of the symmetric RMS (as a fraction of the diagonal)."""
    out = np.empty(resamples)
    a, b = rep.sq_dist_ab, rep.sq_dist_ba
    chunk = 50
    for s in range(0, resamples, chunk):
        m = min(chunk, resamples - s)
        ma = a[gen.integers(0, len(a), size=(m, len(a)))].mean(axis=1)
        mb = b[gen.integers(0, len(b), size=(m, len(b)))].mean(axis=1)
        out[s : s + m] = np.sqrt(0.5 * (ma + mb))
    return out


@dataclass
class Measurement:
    asset: str
    method: str
    setting: str
    bits_per_vertex: float
    connectivity_bpv: float
    rms_pct: float
    hausdorff_pct: float
    vertex_rms_pct: float | None
    report: metrics.Report
    extra: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclass(frozen=True)
class Config:
    quick: bool
    assets: tuple[tuple[str, Callable[[], Mesh]], ...]
    steps: tuple[float, ...]
    bits: tuple[int, ...]
    samples: int


def config(quick: bool) -> Config:
    if quick:
        return Config(
            True,
            (("knot_small", lambda: assets.knot(n_along=180, n_around=12)),),
            (1 / 128, 1 / 512, 1 / 2048),
            (8, 10, 12),
            4000,
        )
    return Config(
        False,
        tuple((name, functools.partial(assets.build, name)) for name in assets.NAMES),
        (1 / 64, 1 / 128, 1 / 256, 1 / 512, 1 / 1024, 1 / 2048, 1 / 4096, 1 / 8192, 1 / 16384, 1 / 32768),
        (7, 8, 9, 10, 11, 12, 13, 14),
        20000,
    )


def _spectral_rows(
    name: str, method: str, prep: container.Prepared, cfg: Config, seed: int, progressive: bool
) -> list[Measurement]:
    ref = prep.original  # error is always measured against the input, before any pre-pass
    n = ref.n_vertices
    out = []
    for step in cfg.steps:
        enc = container.encode_prepared(prep, step=step)
        dec = container.decode(enc.data, reuse=prep)
        rep = metrics.compare(ref, dec.mesh, cfg.samples, seed)
        extra: dict[str, Any] = {
            "geometry_bpv": round(enc.geometry_bits() / n, 4),
            "pinned": int(dec.pinned_mask.sum()),
            "bytes": len(enc.data),
        }
        if progressive:
            layers = []
            for k in range(1, dec.layers_total + 1):
                part = container.decode(enc.data, k, reuse=prep)
                layers.append(
                    {
                        "layers": k,
                        "bits_per_vertex": enc.file_bits(k) / n,
                        "rms_pct": metrics.compare(ref, part.mesh, cfg.samples // 4, seed).rms_pct,
                    }
                )
            extra["progressive"] = layers
        conn = enc.block_bits["connectivity"] / n
        out.append(
            Measurement(
                name,
                method,
                f"step=1/{round(1 / step)}",
                enc.file_bits() / n,
                conn,
                rep.rms_pct,
                rep.hausdorff_pct,
                rep.vertex_rms_pct,
                rep,
                extra,
            )
        )
    return out


def measure(
    cfg: Config,
    seed: int,
    log: Callable[[str], None] = lambda _m: None,
    decode_seconds: dict[str, float] | None = None,
) -> list[Measurement]:
    rows: list[Measurement] = []
    decode_seconds = {} if decode_seconds is None else decode_seconds
    if not cfg.quick:
        t0 = time.perf_counter()
        raw = assets.creature_raw()
        for method, relax in (("stress:ours", 0), ("stress:ours_relax", RELAX_ROUNDS)):
            prep = container.prepare(raw, container.Settings(relax=relax))
            rows += _spectral_rows("creature_raw", method, prep, cfg, seed, progressive=False)
        log(f"creature_raw: stress test measured in {time.perf_counter() - t0:.1f}s")
    for name, make in cfg.assets:
        t0 = time.perf_counter()
        mesh = make()
        prep_on = container.prepare(mesh, container.Settings(features=True))
        prep_off = container.prepare(mesh, container.Settings(features=False))
        prep_ca = dataclasses.replace(
            prep_on, settings=dataclasses.replace(prep_on.settings, residual_coder=container.CODER_CA)
        )
        ref = prep_on.mesh
        n = ref.n_vertices
        conn = len(prep_on.conn) * 8 / n
        log(f"{name}: {n} vertices, bases ready in {time.perf_counter() - t0:.1f}s")
        for method, prep in (
            ("ours", prep_on),
            ("baseline:spectral_no_features", prep_off),
            ("experiment:cacoder", prep_ca),
        ):
            rows += _spectral_rows(name, method, prep, cfg, seed, progressive=method == "ours")
        # A decoder starting cold: rebuild every basis from the stream alone (best of three).
        sample = container.encode_prepared(prep_on, step=1 / 1024).data
        timings = []
        for _ in range(3):
            t1 = time.perf_counter()
            container.decode(sample)
            timings.append(time.perf_counter() - t1)
        decode_seconds[name] = round(min(timings), 3)
        # The baseline pays for the same connectivity and a header (8-byte magic/version plus
        # its grid origin and step), so its budget is a whole file too.
        header_bits = 8 * 8 + 32 * 4
        for bits in cfg.bits:
            res = baselines.encode(ref.vertices, ref.faces, bits)
            rep = metrics.compare(ref, ref.with_vertices(res.positions), cfg.samples, seed)
            rows.append(
                Measurement(
                    name,
                    "baseline:quantize_entropy",
                    f"bits={bits}",
                    (len(res.data) * 8 + len(prep_on.conn) * 8 + header_bits) / n,
                    conn,
                    rep.rms_pct,
                    rep.hausdorff_pct,
                    rep.vertex_rms_pct,
                    rep,
                    {"geometry_bpv": round(len(res.data) * 8 / n, 4)},
                )
            )
        log(f"{name}: measured in {time.perf_counter() - t0:.1f}s")
    return rows


METHODS = ("ours", "baseline:spectral_no_features", "baseline:quantize_entropy", "experiment:cacoder")


def aggregate(rows: list[Measurement], seed: int) -> list[tuple[str, list[Point]]]:
    runs = []
    for mi, method in enumerate(METHODS):
        settings = list(dict.fromkeys(r.setting for r in rows if r.method == method))
        points = []
        for si, setting in enumerate(settings):
            group = [r for r in rows if r.method == method and r.setting == setting]
            gen = rng(seed + 1000 * mi + si)
            reps = np.mean([_resampled_rms(r.report, gen, RESAMPLES) for r in group], axis=0)
            rms = float(np.mean([r.rms_pct / 100 for r in group]))
            lo, hi = np.percentile(reps, [2.5, 97.5])
            n = sum(len(r.report.sq_dist_ab) + len(r.report.sq_dist_ba) for r in group)
            budget = float(np.mean([r.bits_per_vertex for r in group]))
            points.append(
                Point(budget, 1.0 - rms, min(1.0 - float(hi), 1.0 - rms), max(1.0 - float(lo), 1.0 - rms), n)
            )
        points.sort(key=lambda p: p.budget)
        dedup: list[Point] = []
        for p in points:  # budgets must be strictly increasing
            if dedup and p.budget <= dedup[-1].budget:
                if p.quality > dedup[-1].quality:
                    dedup[-1] = p
                continue
            dedup.append(p)
        runs.append((method, dedup))
    return runs


def run(
    quick: bool, seed: int = 1234, log: Callable[[str], None] = lambda _m: None
) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg = config(quick)
    t0 = time.perf_counter()
    decode_seconds: dict[str, float] = {}
    rows = measure(cfg, seed, log, decode_seconds)
    runs = aggregate(rows, seed)
    command = "hel bench --quick" if quick else "hel bench --full --out results/mbb.json"
    names = "+".join(name for name, _ in cfg.assets)
    doc = document(f"mesh_geometry:{names}", runs, seed, command)
    detail = {
        "protocol": PROTOCOL,
        "generated_by": command,
        "seconds": round(time.perf_counter() - t0, 1),
        "decode_seconds": decode_seconds,
        "decode_note": "cold full decode of the step=1/1024 stream, bases rebuilt, best of three",
        "budget": "bits_per_vertex: whole file (header, connectivity, geometry); geometry_bpv: geometry only",
        "quality": "symmetric RMS and Hausdorff surface distance, percent of bounding-box diagonal",
        "rows": [
            {
                "asset": r.asset,
                "method": r.method,
                "setting": r.setting,
                "bits_per_vertex": round(r.bits_per_vertex, 4),
                "connectivity_bpv": round(r.connectivity_bpv, 4),
                "rms_pct": round(r.rms_pct, 6),
                "hausdorff_pct": round(r.hausdorff_pct, 6),
                "vertex_rms_pct": None if r.vertex_rms_pct is None else round(r.vertex_rms_pct, 6),
                **r.extra,
            }
            for r in rows
        ],
    }
    return doc, detail


def document(task: str, runs: list[tuple[str, list[Point]]], seed: int, command: str) -> dict[str, Any]:
    """Assemble an MBB v1 document; points are sorted by budget."""
    return {
        "mbb_version": 1,
        "protocol": PROTOCOL,
        "protocol_version": __version__,
        "task": task,
        "quality_metric": "one_minus_rms_surface_distance_over_bbox_diagonal",
        "budget_unit": "bits",
        "budget_note": "whole-file bits per vertex: header, connectivity and geometry",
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
