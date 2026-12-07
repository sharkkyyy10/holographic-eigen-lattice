"""Frequency-separated three-way merge of mesh edits.

Each side's edit is split into a low band (pose and overall form) and a high band (detail, stored in
local frames of the smooth surface; see :mod:`hel.bands`). The merged mesh adds both sides' changes
band by band, with the detail transported by the merged pose, so a pose and a sculpt combine
instead of colliding.

A *conflict* is reported per patch and band only when both sides make a substantial change there,
the changes differ, and they interfere: their correlation is above ``coupling`` in absolute value
(two bends of the same region, in the same or opposite direction). A change is substantial when it
exceeds ``threshold`` (RMS, fraction of the bounding-box diagonal) *and* ``share`` of that side's whole
edit in the patch. Uncorrelated changes (the stretch a pose puts into the high band next to a
sculpt's relief) simply add. In a
conflicting band the ``prefer`` side wins; seams between patches are blended over a few rings.

If a side does not share the base mesh's connectivity (remeshed, subdivided), it is first resampled
onto the base connectivity by closest-point projection. That suits detail edits that stay near the
surface; when the resampling cannot represent the edited surface (a pose with new topology, or
detail finer than the base mesh), the merge is refused.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from hel.bands import DEFAULT_K, LowBand, low_band
from hel.mesh import Mesh, adjacency
from hel.metrics import closest_on_triangles, compare
from hel.patches import partition

BANDS = ("low", "high")
DEFAULT_THRESHOLD = 0.002
DEFAULT_SHARE = 0.25
DEFAULT_COUPLING = 0.5
DEFAULT_PATCH = 600
MAX_RESAMPLE_ERROR = 0.25  # % of the diagonal (symmetric RMS surface distance)


@dataclass
class PatchDecision:
    patch: int
    band: str
    source: str  # "base", "ours", "theirs", "both" (identical or minor changes) or "conflict"
    ours_change: float  # RMS change, fraction of the diagonal
    theirs_change: float


@dataclass
class MergeResult:
    mesh: Mesh
    labels: np.ndarray  # patch label per face
    decisions: list[PatchDecision] = field(default_factory=list)
    resampled: dict[str, float] = field(default_factory=dict)  # side -> resampling error, % diagonal

    @property
    def conflicts(self) -> list[PatchDecision]:
        return [d for d in self.decisions if d.source == "conflict"]

    def report(self) -> dict[str, object]:
        return {
            "patches": int(self.labels.max()) + 1 if len(self.labels) else 0,
            "conflicts": len(self.conflicts),
            "resampled": self.resampled,
            "decisions": [d.__dict__ for d in self.decisions],
        }


def resample(base: Mesh, edited: Mesh) -> Mesh:
    """Put ``edited``'s surface on ``base``'s connectivity: each base vertex goes to its closest point."""
    f = edited.faces
    v = edited.vertices
    k = min(16, len(f))
    _, cand = cKDTree(v[f].mean(axis=1)).query(base.vertices, k=k)
    cand = cand.reshape(base.n_vertices, k)
    best = np.full(base.n_vertices, np.inf)
    out = base.vertices.copy()
    for j in range(k):
        tri = f[cand[:, j]]
        q = closest_on_triangles(base.vertices, v[tri[:, 0]], v[tri[:, 1]], v[tri[:, 2]])
        d = np.linalg.norm(base.vertices - q, axis=1)
        better = d < best
        best[better] = d[better]
        out[better] = q[better]
    return Mesh(out, base.faces)


def _match(base: Mesh, side: Mesh, name: str, resampled: dict[str, float]) -> Mesh:
    if side.n_vertices == base.n_vertices and np.array_equal(side.faces, base.faces):
        return side
    on_base = resample(base, side)
    err = compare(side, on_base, samples=20000).rms_pct
    resampled[name] = err
    if err > MAX_RESAMPLE_ERROR:
        raise ValueError(
            f"{name} has different connectivity and cannot be resampled onto the base mesh "
            f"(surface error {err:.3f}% of the diagonal); merge meshes that share connectivity"
        )
    return on_base


def _patch_rms(delta: np.ndarray, verts: np.ndarray, diag: float) -> float:
    if len(verts) == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.sum(delta[verts] ** 2, axis=1)))) / diag


def _vertex_weights(
    faces: np.ndarray, labels: np.ndarray, per_patch: np.ndarray, n: int, blend: int
) -> np.ndarray:
    """Per-vertex weight = mean over incident faces of their patch's weight, then a little diffusion."""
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
    share: float = DEFAULT_SHARE,
    coupling: float = DEFAULT_COUPLING,
    patch_target: int = DEFAULT_PATCH,
    blend: int = 4,
    prefer: str = "ours",
    band: LowBand | None = None,
) -> MergeResult:
    if prefer not in ("ours", "theirs"):
        raise ValueError("prefer must be 'ours' or 'theirs'")
    resampled: dict[str, float] = {}
    ours = _match(base, ours, "ours", resampled)
    theirs = _match(base, theirs, "theirs", resampled)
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
    change = {
        side: [[_patch_rms(deltas[b][i], verts, diag) for b in BANDS] for verts in patch_verts]
        for i, side in enumerate(("ours", "theirs"))
    }
    decisions: list[PatchDecision] = []
    weights: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for bi, name in enumerate(BANDS):
        w_o = np.ones(n_patches)
        w_t = np.ones(n_patches)
        for p, verts in enumerate(patch_verts):
            co, ct = change["ours"][p][bi], change["theirs"][p][bi]
            big_o = co > threshold and co > share * sum(change["ours"][p])
            big_t = ct > threshold and ct > share * sum(change["theirs"][p])
            if big_o and big_t:
                a = deltas[name][0][verts].ravel()
                b = deltas[name][1][verts].ravel()
                corr = float(a @ b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-300)
                differ = _patch_rms(deltas[name][0] - deltas[name][1], verts, diag) > threshold
                if differ and abs(corr) > coupling:
                    source = "conflict"
                    (w_t if prefer == "ours" else w_o)[p] = 0.0
                elif not differ:
                    source = "both"
                    w_t[p] = 0.0  # the same change, counted once
                else:
                    source = "both"  # independent changes: they add
            elif big_o:
                source = "ours"
            elif big_t:
                source = "theirs"
            else:
                source = "base" if max(co, ct) <= threshold else "both"
            decisions.append(PatchDecision(p, name, source, co, ct))
        weights[name] = (
            _vertex_weights(base.faces, labels, w_o, n, blend),
            _vertex_weights(base.faces, labels, w_t, n, blend),
        )
    (lo_o, lo_t), (hi_o, hi_t) = weights["low"], weights["high"]
    s_m = s_b + lo_o[:, None] * deltas["low"][0] + lo_t[:, None] * deltas["low"][1]
    d_m = d_b + hi_o[:, None] * deltas["high"][0] + hi_t[:, None] * deltas["high"][1]
    return MergeResult(Mesh(band.compose(s_m, d_m), base.faces), labels, decisions, resampled)
