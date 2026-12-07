"""Precomputed band-merge scenarios for the site's three-pane demo.

Layout (little-endian)::

    magic "HELM", u32 version = 1, u32 n_vertices, u32 n_faces, u32 n_patches, u32 n_scenarios
    f32 centre xyz, f32 scale                       positions are stored as (p - centre) / scale
    u32 faces[n_faces * 3], u32 patch label per face
    per scenario: f32 merged RMS vs ground truth (% diag, NaN if none), f32 naive delta-sum RMS,
                  u32 conflicts, u32 low source per patch, u32 high source per patch,
                  f16 ours, theirs, merged positions (n_vertices * 3 each)
    f16 base positions

Sources: 0 base, 1 ours, 2 theirs, 3 both (identical change), 4 conflict.
"""

from __future__ import annotations

import struct
from collections.abc import Callable
from pathlib import Path

import numpy as np

from hel import assets, merge
from hel.bands import low_band
from hel.mesh import Mesh

MAGIC = b"HELM"
SOURCES = {"base": 0, "ours": 1, "theirs": 2, "both": 3, "conflict": 4}


def scenarios(base: Mesh) -> list[tuple[str, Mesh, Mesh, np.ndarray | None]]:
    d = base.diagonal()
    pose = base.with_vertices(assets.bend(base.vertices, 1.2))
    sculpt = base.with_vertices(assets.emboss(base.vertices, 0.02 * d))
    truth = assets.bend(assets.emboss(base.vertices, 0.02 * d), 1.2)
    counter = base.with_vertices(assets.bend(base.vertices, -1.5))
    return [("pose + sculpt", pose, sculpt, truth), ("pose + counter-pose", pose, counter, None)]


def export(out: Path) -> dict[str, object]:
    base = assets.tube()
    band = low_band(base)
    lo, hi = base.vertices.min(axis=0), base.vertices.max(axis=0)
    centre = (lo + hi) / 2
    scale = float(np.linalg.norm(hi - lo) / 2)
    diag = base.diagonal()

    def f16(p: np.ndarray) -> bytes:
        return bytes(((p - centre) / scale).astype("<f2").tobytes())

    results = []
    labels = None
    for name, ours, theirs, truth in scenarios(base):
        res = merge.merge(base, ours, theirs, band=band)
        labels = res.labels
        n_p = int(res.labels.max()) + 1
        src = {b: np.zeros(n_p, dtype="<u4") for b in merge.BANDS}
        for dcs in res.decisions:
            src[dcs.band][dcs.patch] = SOURCES[dcs.source]
        if truth is not None:
            rms = float(np.sqrt(np.mean(np.sum((res.mesh.vertices - truth) ** 2, axis=1)))) / diag * 100
            naive_pos = ours.vertices + theirs.vertices - base.vertices
            naive = float(np.sqrt(np.mean(np.sum((naive_pos - truth) ** 2, axis=1)))) / diag * 100
        else:
            rms = naive = float("nan")
        results.append((name, res, ours, theirs, src, rms, naive))
    assert labels is not None
    n_p = int(labels.max()) + 1
    parts = [
        MAGIC,
        struct.pack("<5I", 1, base.n_vertices, base.n_faces, n_p, len(results)),
        struct.pack("<4f", *centre.tolist(), scale),
        base.faces.astype("<u4").tobytes(),
        labels.astype("<u4").tobytes(),
    ]
    for _, res, ours, theirs, src, rms, naive in results:
        parts.append(struct.pack("<ffI", rms, naive, len(res.conflicts)))
        parts += [src["low"].tobytes(), src["high"].tobytes()]
        parts += [f16(ours.vertices), f16(theirs.vertices), f16(res.mesh.vertices)]
    parts.append(f16(base.vertices))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(b"".join(parts))
    return {
        name: {"rms_pct": rms, "naive_pct": naive, "conflicts": len(res.conflicts)}
        for name, res, *_, rms, naive in results
    }


def _tube_sculpt(mesh: Mesh) -> np.ndarray:
    return assets.emboss(mesh.vertices, 0.02 * mesh.diagonal())


def _creature_sculpt(mesh: Mesh) -> np.ndarray:
    from hel.mesh import vertex_normals

    v = mesh.vertices
    pattern = np.sin(9 * v[:, 0]) * np.sin(11 * v[:, 1] + 0.5) * np.sin(13 * v[:, 2] + 0.3)
    return np.asarray(v + 0.01 * mesh.diagonal() * pattern[:, None] * vertex_normals(mesh))


def validation() -> dict[str, object]:
    """Merge accuracy on the tube and on the creature against ground truth, and conflict counts."""
    out: dict[str, object] = {}
    cases: list[tuple[str, Mesh, float, Callable[[Mesh], np.ndarray], float]] = [
        ("tube", assets.tube(), 1.2, _tube_sculpt, -1.5),
        ("creature", assets.creature(), 1.6, _creature_sculpt, -2.0),
    ]
    for name, base, radius, sculpt, counter in cases:
        d = base.diagonal()
        band = low_band(base)
        pose = base.with_vertices(assets.bend(base.vertices, radius))
        carved = base.with_vertices(sculpt(base))
        truth = assets.bend(sculpt(base), radius)
        res = merge.merge(base, pose, carved, band=band)
        naive = pose.vertices + carved.vertices - base.vertices

        def rms(x: np.ndarray, truth: np.ndarray = truth, d: float = d) -> float:
            return round(float(np.sqrt(np.mean(np.sum((x - truth) ** 2, axis=1)))) / d * 100, 6)

        clash = merge.merge(base, pose, base.with_vertices(assets.bend(base.vertices, counter)), band=band)
        out[name] = {
            "vertices": base.n_vertices,
            "patches": int(res.labels.max()) + 1,
            "pose_plus_sculpt": {
                "merged_rms_pct": rms(res.mesh.vertices),
                "delta_sum_rms_pct": rms(naive),
                "conflicts": len(res.conflicts),
            },
            "pose_plus_counter_pose": {"conflicts": len(clash.conflicts)},
        }
    return out
