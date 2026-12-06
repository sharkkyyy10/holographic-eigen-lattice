"""Frequency-separated three-way merge of mesh edits.

Each side's edit is split, per patch, into a low band (pose and overall form) and a high band
(detail in local frames; see :mod:`hel.bands`). For every patch and band the merge takes the change
from whichever side made one; it reports a *conflict* only when both sides changed the same band of
the same patch by more than ``threshold`` (RMS, as a fraction of the bounding-box diagonal) and the
two changes differ. Conflicting bands take ``ours``. Seams between patches that chose differently
are blended over a few rings so the result has no steps.

All three meshes must share connectivity (the usual case for an asset edited by sculpting and
posing, and what MeshGit-style tools call the matched case).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from hel.bands import DEFAULT_K, LowBand, low_band
from hel.mesh import Mesh, adjacency
from hel.patches import partition

BANDS = ("low", "high")
DEFAULT_THRESHOLD = 0.002
DEFAULT_PATCH = 600


@dataclass
class PatchDecision:
    patch: int
    band: str
    source: str  # "base", "ours", "theirs", "both" (identical change) or "conflict"
    ours_change: float  # RMS change, fraction of the diagonal
    theirs_change: float


@dataclass
class MergeResult:
    mesh: Mesh
    labels: np.ndarray  # patch label per face
    decisions: list[PatchDecision] = field(default_factory=list)

    @property
    def conflicts(self) -> list[PatchDecision]:
        return [d for d in self.decisions if d.source == "conflict"]

    def report(self) -> dict[str, object]:
        return {
            "patches": int(self.labels.max()) + 1 if len(self.labels) else 0,
            "conflicts": len(self.conflicts),
            "decisions": [d.__dict__ for d in self.decisions],
        }


def _patch_rms(delta: np.ndarray, verts: np.ndarray, diag: float) -> float:
    if len(verts) == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.sum(delta[verts] ** 2, axis=1)))) / diag


def _vertex_weights(
    faces: np.ndarray, labels: np.ndarray, per_patch: np.ndarray, n: int, blend: int
) -> np.ndarray:
    """Per-vertex weight = mean over incident faces of their patch's choice, then a little diffusion."""
    acc = np.zeros(n)
    cnt = np.zeros(n)
    vals = per_patch[labels]
    for k in range(3):
        np.add.at(acc, faces[:, k], vals)
        np.add.at(cnt, faces[:, k], 1.0)
    w = acc / np.maximum(cnt, 1.0)
    if blend and per_patch.min() != per_patch.max():
        adj = adjacency(faces, n)
        deg = np.maximum(np.asarray(adj.sum(axis=1)).ravel(), 1.0)
        for _ in range(blend):
            w = 0.5 * w + 0.5 * (adj @ w) / deg
    return w


def merge(
    base: Mesh,
    ours: Mesh,
    theirs: Mesh,
    k: int = DEFAULT_K,
    threshold: float = DEFAULT_THRESHOLD,
    patch_target: int = DEFAULT_PATCH,
    blend: int = 4,
    band: LowBand | None = None,
) -> MergeResult:
    for name, m in (("ours", ours), ("theirs", theirs)):
        if m.n_vertices != base.n_vertices or not np.array_equal(m.faces, base.faces):
            raise ValueError(f"{name} does not share the base mesh's connectivity")
    n = base.n_vertices
    diag = base.diagonal()
    band = band or low_band(base, k)
    labels = partition(base.faces, n, patch_target)
    n_patches = int(labels.max()) + 1
    s_b, d_b = band.decompose(base.vertices)
    s_o, d_o = band.decompose(ours.vertices)
    s_t, d_t = band.decompose(theirs.vertices)
    deltas = {"low": (s_o - s_b, s_t - s_b), "high": (d_o - d_b, d_t - d_b)}
    patch_verts = [np.unique(base.faces[labels == p].reshape(-1)) for p in range(n_patches)]
    decisions: list[PatchDecision] = []
    weights: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in BANDS:
        dlo, dlt = deltas[name]
        w_o = np.zeros(n_patches)
        w_t = np.zeros(n_patches)
        for p, verts in enumerate(patch_verts):
            co = _patch_rms(dlo, verts, diag)
            ct = _patch_rms(dlt, verts, diag)
            changed_o, changed_t = co > threshold, ct > threshold
            if changed_o and changed_t:
                same = _patch_rms(dlo - dlt, verts, diag) <= threshold
                source = "both" if same else "conflict"
                w_o[p] = 1.0
            elif changed_o:
                source, w_o[p] = "ours", 1.0
            elif changed_t:
                source, w_t[p] = "theirs", 1.0
            else:
                # Neither side changed this band here: keep both (tiny) changes so that the
                # result is symmetric and continuous with neighbouring patches.
                source = "base"
                w_o[p] = w_t[p] = 1.0
            decisions.append(PatchDecision(p, name, source, co, ct))
        weights[name] = (
            _vertex_weights(base.faces, labels, w_o, n, blend),
            _vertex_weights(base.faces, labels, w_t, n, blend),
        )
    (lo_o, lo_t), (hi_o, hi_t) = weights["low"], weights["high"]
    s_m = s_b + lo_o[:, None] * deltas["low"][0] + lo_t[:, None] * deltas["low"][1]
    d_m = d_b + hi_o[:, None] * deltas["high"][0] + hi_t[:, None] * deltas["high"][1]
    return MergeResult(Mesh(band.compose(s_m, d_m), base.faces), labels, decisions)
