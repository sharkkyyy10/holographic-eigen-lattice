"""Merge quality measures: position and normal error, self-intersections, rendered visual difference."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from hel.mesh import Mesh, face_normals, vertex_normals
from hel.metrics import sample_surface


def position_error(result: Mesh, truth: np.ndarray, mask: np.ndarray | None = None) -> float:
    """RMS vertex distance to the intended result, % of the truth's bounding-box diagonal."""
    diag = float(np.linalg.norm(truth.max(0) - truth.min(0)))
    d = np.sum((result.vertices - truth) ** 2, axis=1)
    if mask is not None:
        d = d[mask]
    return float(np.sqrt(np.mean(d))) / diag * 100


def normal_error(result: Mesh, truth: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Mean angle (degrees) between vertex normals of the result and of the intended result."""
    a = vertex_normals(result)
    b = vertex_normals(Mesh(truth, result.faces))
    ang = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", a, b), -1, 1)))
    return float(np.mean(ang if mask is None else ang[mask]))


def _segments_hit_triangles(
    p0: np.ndarray, p1: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> np.ndarray:
    """Moller-Trumbore, vectorised: does segment p0-p1 cross triangle abc (strictly inside)?"""
    d = p1 - p0
    e1, e2 = b - a, c - a
    h = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(det) > 1e-14
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = p0 - a
    u = inv * np.einsum("ij,ij->i", s, h)
    q = np.cross(s, e1)
    v = inv * np.einsum("ij,ij->i", d, q)
    t = inv * np.einsum("ij,ij->i", e2, q)
    eps = 1e-9
    return np.asarray(ok & (u > eps) & (v > eps) & (u + v < 1 - eps) & (t > eps) & (t < 1 - eps))


def self_intersections(mesh: Mesh) -> int:
    """Number of pairs of faces that share no vertex and intersect."""
    v, f = mesh.vertices, mesh.faces
    tri = v[f]
    cen = tri.mean(axis=1)
    rad = np.linalg.norm(tri - cen[:, None], axis=2).max(axis=1)
    tree = cKDTree(cen)
    pairs = tree.query_pairs(2 * float(rad.max()), output_type="ndarray")
    if len(pairs) == 0:
        return 0
    i, j = pairs[:, 0], pairs[:, 1]
    near = np.linalg.norm(cen[i] - cen[j], axis=1) <= rad[i] + rad[j]
    i, j = i[near], j[near]
    share = (f[i][:, :, None] == f[j][:, None, :]).any(axis=(1, 2))
    i, j = i[~share], j[~share]
    hit = np.zeros(len(i), dtype=bool)
    for x, y in ((i, j), (j, i)):
        for k in range(3):
            p0 = v[f[x, k]]
            p1 = v[f[x, (k + 1) % 3]]
            hit |= _segments_hit_triangles(p0, p1, v[f[y, 0]], v[f[y, 1]], v[f[y, 2]])
    return int(hit.sum())


VIEWS = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=float)


def normal_images(
    mesh: Mesh, frame_lo: np.ndarray, frame_hi: np.ndarray, res: int = 128, samples: int = 120000
) -> np.ndarray:
    """Normal maps from six axis views (orthographic, z-buffered point splats), shape (6, res, res, 3)."""
    pts = sample_surface(mesh, samples, seed=0)
    fn = face_normals(mesh)
    # normals of samples: nearest face centroid (vertices first, then samples share a face lookup)
    cen = mesh.vertices[mesh.faces].mean(axis=1)
    _, fi = cKDTree(cen).query(pts)
    nrm = fn[fi]
    out = np.zeros((len(VIEWS), res, res, 3))
    span = float(np.max(frame_hi - frame_lo)) * 1.1
    mid = (frame_lo + frame_hi) / 2
    for vi, view in enumerate(VIEWS):
        axis = int(np.argmax(np.abs(view)))
        others = [k for k in range(3) if k != axis]
        uv = ((pts[:, others] - mid[others]) / span + 0.5) * (res - 1)
        ij = np.clip(np.rint(uv).astype(int), 0, res - 1)
        depth = -(pts[:, axis] - mid[axis]) * np.sign(view[axis])
        order = np.argsort(depth)[::-1]  # far first, near last wins
        img = out[vi]
        img[ij[order, 0], ij[order, 1]] = nrm[order]
    return out


def visual_difference(result: Mesh, truth: Mesh) -> float:
    """Mean angle (degrees) between rendered normal maps of result and truth over covered pixels."""
    lo = np.minimum(result.vertices.min(0), truth.vertices.min(0))
    hi = np.maximum(result.vertices.max(0), truth.vertices.max(0))
    a = normal_images(result, lo, hi)
    b = normal_images(truth, lo, hi)
    cov_a = np.linalg.norm(a, axis=-1) > 0
    cov_b = np.linalg.norm(b, axis=-1) > 0
    both = cov_a & cov_b
    ang = np.degrees(np.arccos(np.clip(np.sum(a * b, axis=-1), -1, 1)))
    mismatch = cov_a ^ cov_b  # silhouette differences count as 90 degrees
    total = np.where(both, ang, 0).sum() + 90.0 * mismatch.sum()
    return float(total / max(int((cov_a | cov_b).sum()), 1))
