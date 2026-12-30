"""Three-way merge methods compared in the evaluation.

All take ``(base, a, b)`` meshes with shared connectivity and return a merged mesh. ``ctx`` holds
per-base-mesh precomputations (the low-band projector, the cSculpt hierarchy, the cotangent
Laplacian) so a mesh's cases share them.

* ``offsets``: base + (a - base) + (b - base).
* ``lft``: local-frame transfer told which side is the pose: the other side's change, expressed in
  the base's local frames, is re-applied in the pose side's frames. ``lft_oracle`` is told the right
  order, ``lft_wrong`` the wrong one.
* ``lft_pick``: run local-frame transfer both ways and keep the result with the lower
  reference-free score (how far the result's own detail, in its own frames, is from the sum of both
  sides' detail changes).
* ``laplacian``: Laplacian detail transfer told the order (Sorkine et al. 2004 style): the other
  side's change of cotangent Laplacian coordinates is rotated by the pose side's local rotation and
  added to the pose side's; positions are solved with a soft pull to the combined low band.
* ``csculpt``: the rebuilt cSculpt merge (research/csculpt.py), order-free.
* ``band_add``: hel.merge as released (bands added, detail in frames), order-free.
* ``auto``: local-frame transfer with the order chosen automatically per patch (the side whose
  smooth surface rotates more holds the pose), blended across patch seams; order-free.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import csculpt
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from hel import merge as hel_merge
from hel.bands import LowBand, low_band
from hel.laplacian import cotangent
from hel.mesh import Mesh
from hel.patches import partition


@dataclass
class Context:
    base: Mesh
    band: LowBand
    labels: np.ndarray
    hierarchy: csculpt.Hierarchy
    lap: sp.csr_matrix
    frames_base: np.ndarray
    smooth_base: np.ndarray
    coarse: LowBand
    coarse_frames_base: np.ndarray
    cache: dict[str, object] = field(default_factory=dict)

    @staticmethod
    def of(base: Mesh, patch_target: int = 600) -> Context:
        band = low_band(base)
        sb = band.smooth(base.vertices)
        lap, _ = cotangent(base)
        coarse = low_band(base, COARSE_K)
        return Context(base, band, partition(base.faces, base.n_vertices, patch_target), csculpt.Hierarchy(base),
                       lap, band.frames(sb), sb, coarse, coarse.frames(coarse.smooth(base.vertices)))  # fmt: skip

    def frames(self, x: np.ndarray) -> np.ndarray:
        return self.band.frames(self.band.smooth(x))


def offsets(ctx: Context, a: Mesh, b: Mesh) -> Mesh:
    return ctx.base.with_vertices(a.vertices + b.vertices - ctx.base.vertices)


def _transfer(ctx: Context, pose: Mesh, other: Mesh) -> np.ndarray:
    """Pose side plus the other side's change, carried from the base's frames to the pose's frames."""
    local = np.einsum("nij,ni->nj", ctx.frames_base, other.vertices - ctx.base.vertices)
    return np.asarray(pose.vertices + np.einsum("nij,nj->ni", ctx.frames(pose.vertices), local))


def lft(ctx: Context, pose: Mesh, other: Mesh) -> Mesh:
    return ctx.base.with_vertices(_transfer(ctx, pose, other))


def detail_score(ctx: Context, x: np.ndarray, a: Mesh, b: Mesh) -> float:
    """Reference-free: both sides' detail changes should both appear in the result's own frames."""
    _, d0 = ctx.band.decompose(ctx.base.vertices)
    _, da = ctx.band.decompose(a.vertices)
    _, db = ctx.band.decompose(b.vertices)
    _, dx = ctx.band.decompose(x)
    return float(np.mean(np.sum((dx - (da + db - d0)) ** 2, axis=1)))


def lft_pick(ctx: Context, a: Mesh, b: Mesh) -> Mesh:
    xa, xb = _transfer(ctx, a, b), _transfer(ctx, b, a)
    return ctx.base.with_vertices(xa if detail_score(ctx, xa, a, b) <= detail_score(ctx, xb, a, b) else xb)


def laplacian(ctx: Context, pose: Mesh, other: Mesh, weight: float = 1e-2) -> Mesh:
    lap = ctx.lap
    rot = np.einsum("nij,nkj->nik", ctx.frames(pose.vertices), ctx.frames_base)  # F_pose F_base^T
    d_other = lap @ (other.vertices - ctx.base.vertices)
    target = lap @ pose.vertices + np.einsum("nij,nj->ni", rot, d_other)
    anchor = ctx.band.smooth(pose.vertices) + ctx.band.smooth(other.vertices) - ctx.smooth_base
    scale = weight * float(np.mean(np.abs(lap.diagonal()))) ** 2
    lhs = (lap.T @ lap + scale * sp.identity(lap.shape[0])).tocsc()
    rhs = lap.T @ target + scale * anchor
    return ctx.base.with_vertices(splu(lhs).solve(rhs))


def csculpt_merge(ctx: Context, a: Mesh, b: Mesh) -> Mesh:
    return csculpt.merge(ctx.base, a, b, ctx.hierarchy)


def band_add(ctx: Context, a: Mesh, b: Mesh) -> Mesh:
    return hel_merge.merge(ctx.base, a, b, band=ctx.band).mesh


# ---------------- automatic ordering ----------------
COARSE_K = 12  # rotation is measured on a coarse smooth surface so detail cannot tilt it
POSE_DEG = 8.0  # a side poses a patch when its coarse frames rotate more than this on average
CHANGE_THRESHOLD = 0.004  # 95th percentile of a non-rigid change, fraction of the diagonal
COMPARABLE = 0.5  # two coarse changes conflict only when the smaller is at least half the larger


def rotation_deg(ctx: Context, x: np.ndarray) -> np.ndarray:
    """Per-vertex rotation angle of the coarse smooth surface's local frame relative to the base."""
    r = np.einsum("nij,nkj->nik", ctx.coarse.frames(ctx.coarse.smooth(x)), ctx.coarse_frames_base)
    tr = np.clip((np.trace(r, axis1=1, axis2=2) - 1) / 2, -1, 1)
    return np.degrees(np.arccos(tr))


def _patch_mean(ctx: Context, values: np.ndarray) -> np.ndarray:
    n_p = int(ctx.labels.max()) + 1
    out = np.zeros(n_p)
    for p in range(n_p):
        verts = np.unique(ctx.base.faces[ctx.labels == p].reshape(-1))
        out[p] = values[verts].mean()
    return out


@dataclass
class AutoResult:
    mesh: Mesh
    pose_side_a: np.ndarray  # per patch: True when side a holds the pose there
    conflicts: list[tuple[int, str]]


def patch_scores(ctx: Context, x: np.ndarray, a: Mesh, b: Mesh) -> np.ndarray:
    """Per-patch reference-free score of a candidate merge (lower is better): how far the candidate's
    own detail, in its own frames, is from the sum of both sides' detail changes."""
    _, d0 = ctx.band.decompose(ctx.base.vertices)
    _, da = ctx.band.decompose(a.vertices)
    _, db = ctx.band.decompose(b.vertices)
    _, dx = ctx.band.decompose(x)
    return _patch_mean(ctx, np.sum((dx - (da + db - d0)) ** 2, axis=1))


def auto_score(ctx: Context, a: Mesh, b: Mesh, blend: int = 6) -> AutoResult:
    """Local-frame transfer both ways; per patch keep the candidate with the better reference-free
    score; blend the per-patch choice over a few rings so seams do not step."""
    xa, xb = _transfer(ctx, a, b), _transfer(ctx, b, a)
    choose_a = patch_scores(ctx, xa, a, b) <= patch_scores(ctx, xb, a, b)
    w = hel_merge._vertex_weights(
        ctx.base.faces, ctx.labels, choose_a.astype(float), ctx.base.n_vertices, blend
    )
    x = w[:, None] * xa + (1 - w[:, None]) * xb
    return AutoResult(ctx.base.with_vertices(x), choose_a, detect_conflicts(ctx, a, b))


def patch_features(ctx: Context, a: Mesh, b: Mesh) -> list[list[float]]:
    """Per patch: [coarse_a, coarse_b, coarse_ab, fine_a, fine_b, fine_ab] (95th percentiles, fraction
    of the diagonal), stored so conflict thresholds can be tuned and tested offline."""
    diag = ctx.base.diagonal()
    co = ctx.band

    def split(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cs = co.smooth(x)
        return cs, np.einsum("nij,ni->nj", co.frames(cs), x - cs)

    c0, f0 = split(ctx.base.vertices)
    ca, fa = split(a.vertices)
    cb, fb = split(b.vertices)
    out = []
    for p in range(int(ctx.labels.max()) + 1):
        v = np.unique(ctx.base.faces[ctx.labels == p].reshape(-1))
        na, nb = _unexplained(fa[v], f0[v]), _unexplained(fb[v], f0[v])
        out.append([
            _p95(_nonrigid(ca[v], c0[v])) / diag, _p95(_nonrigid(cb[v], c0[v])) / diag,
            _p95(_nonrigid(ca[v], cb[v])) / diag, _p95(na) / diag, _p95(nb) / diag, _p95(na - nb) / diag,
        ])  # fmt: skip
    return out


def auto(ctx: Context, a: Mesh, b: Mesh) -> AutoResult:
    ra = _patch_mean(ctx, rotation_deg(ctx, a.vertices))
    rb = _patch_mean(ctx, rotation_deg(ctx, b.vertices))
    choose_a = ra >= rb
    w = hel_merge._vertex_weights(ctx.base.faces, ctx.labels, choose_a.astype(float), ctx.base.n_vertices, 6)
    xa, xb = _transfer(ctx, a, b), _transfer(ctx, b, a)
    x = w[:, None] * xa + (1 - w[:, None]) * xb
    return AutoResult(ctx.base.with_vertices(x), choose_a, detect_conflicts(ctx, a, b, ra, rb))


def _nonrigid(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Per-vertex residual of ``x`` after the best rigid motion (Procrustes) onto ``ref``."""
    cx, cr = x.mean(axis=0), ref.mean(axis=0)
    u, _, vt = np.linalg.svd((ref - cr).T @ (x - cx))
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1.0, 1.0, d]) @ vt
    return np.asarray((x - cx) @ r.T + cr - ref)


def _unexplained(f: np.ndarray, f0: np.ndarray) -> np.ndarray:
    """Fine change ``f - f0`` minus its best explanation as a linear map of the existing detail ``f0``."""
    m, *_ = np.linalg.lstsq(f0, f, rcond=None)
    return np.asarray(f - f0 @ m)


def _p95(x: np.ndarray) -> float:
    return float(np.percentile(np.linalg.norm(x, axis=1), 95)) if len(x) else 0.0


def detect_conflicts(
    ctx: Context, a: Mesh, b: Mesh, ra: np.ndarray | None = None, rb: np.ndarray | None = None
) -> list[tuple[int, str]]:
    """Per patch, two sides conflict when both deform it substantially and differently at the same
    scale: the coarse scale (non-rigid change of the coarse smooth surface, rigid motion of the patch
    removed) or the fine scale (detail relative to the coarse surface, in its local frames, so a part
    carried and rotated by an edit elsewhere does not count). A coarse change with a fine one composes."""
    del ra, rb
    diag = ctx.base.diagonal()
    co = ctx.band  # the 48-mode low band separates coarse shape from fine detail

    def split(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cs = co.smooth(x)
        fine = np.einsum("nij,ni->nj", co.frames(cs), x - cs)
        return cs, fine

    c0, f0 = split(ctx.base.vertices)
    ca_all, fa_all = split(a.vertices)
    cb_all, fb_all = split(b.vertices)
    out: list[tuple[int, str]] = []
    for p in range(int(ctx.labels.max()) + 1):
        v = np.unique(ctx.base.faces[ctx.labels == p].reshape(-1))
        coarse_a = _p95(_nonrigid(ca_all[v], c0[v])) / diag
        coarse_b = _p95(_nonrigid(cb_all[v], c0[v])) / diag
        coarse_ab = _p95(_nonrigid(ca_all[v], cb_all[v])) / diag
        # A coarse edit also rescales or stretches the detail already there; only the part of a fine
        # change that no linear map of the existing detail explains is a new detail edit.
        new_a = _unexplained(fa_all[v], f0[v])
        new_b = _unexplained(fb_all[v], f0[v])
        fine_a, fine_b = _p95(new_a) / diag, _p95(new_b) / diag
        fine_ab = _p95(new_a - new_b) / diag
        if (coarse_a > CHANGE_THRESHOLD and coarse_b > CHANGE_THRESHOLD and coarse_ab > CHANGE_THRESHOLD
                and min(coarse_a, coarse_b) >= COMPARABLE * max(coarse_a, coarse_b)):  # fmt: skip
            out.append((p, "coarse"))
        elif fine_a > CHANGE_THRESHOLD and fine_b > CHANGE_THRESHOLD and fine_ab > CHANGE_THRESHOLD:
            out.append((p, "fine"))
    return out
