"""Geometric error: symmetric surface distances (Metro-style) and per-vertex error.

Both surfaces are sampled (their vertices plus seeded area-weighted points); each sample's distance
to the other surface is the exact point-to-triangle distance over its nearest candidate triangles.
RMS and Hausdorff are reported as a percentage of the reference bounding-box diagonal.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from hel.mesh import Mesh, face_areas
from hel.rng import rng

CANDIDATES = 16


def closest_on_triangles(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Closest points on triangles ``(a, b, c)`` to points ``p`` (all ``(n, 3)``), vectorised."""
    ab, ac, ap = b - a, c - a, p - a
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    denom = va + vb + vc
    safe = np.where(np.abs(denom) > 1e-300, denom, 1.0)
    v = vb / safe
    w = vc / safe
    out = a + ab * v[:, None] + ac * w[:, None]  # interior
    with np.errstate(divide="ignore", invalid="ignore"):
        # edge BC
        m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
        t = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        out = np.where(m[:, None], b + (c - b) * np.nan_to_num(t)[:, None], out)
        # edge AC
        m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
        t = d2 / (d2 - d6)
        out = np.where(m[:, None], a + ac * np.nan_to_num(t)[:, None], out)
        # edge AB
        m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
        t = d1 / (d1 - d3)
        out = np.where(m[:, None], a + ab * np.nan_to_num(t)[:, None], out)
    # vertex regions
    out = np.where(((d6 >= 0) & (d5 <= d6))[:, None], c, out)
    out = np.where(((d3 >= 0) & (d4 <= d3))[:, None], b, out)
    out = np.where(((d1 <= 0) & (d2 <= 0))[:, None], a, out)
    return np.asarray(out)


def point_to_surface(points: np.ndarray, mesh: Mesh) -> np.ndarray:
    """Distance from each point to the nearest of its candidate triangles of ``mesh``."""
    v, f = mesh.vertices, mesh.faces
    centroids = v[f].mean(axis=1)
    k = min(CANDIDATES, len(f))
    _, cand = cKDTree(centroids).query(points, k=k)
    cand = cand.reshape(len(points), k)
    best = np.full(len(points), np.inf)
    for j in range(k):
        tri = f[cand[:, j]]
        q = closest_on_triangles(points, v[tri[:, 0]], v[tri[:, 1]], v[tri[:, 2]])
        best = np.minimum(best, np.linalg.norm(points - q, axis=1))
    return best


def sample_surface(mesh: Mesh, count: int, seed: int) -> np.ndarray:
    """The vertices plus ``count`` area-weighted random surface points (seeded)."""
    area = face_areas(mesh)
    gen = rng(seed)
    face = gen.choice(len(area), size=count, p=area / area.sum())
    r1 = np.sqrt(gen.random(count))
    r2 = gen.random(count)
    tri = mesh.vertices[mesh.faces[face]]
    pts = (
        (1 - r1)[:, None] * tri[:, 0] + (r1 * (1 - r2))[:, None] * tri[:, 1] + (r1 * r2)[:, None] * tri[:, 2]
    )
    return np.vstack([mesh.vertices, pts])


@dataclass(frozen=True)
class Report:
    rms_pct: float  # symmetric RMS surface distance, % of reference diagonal
    hausdorff_pct: float  # symmetric Hausdorff distance, % of reference diagonal
    vertex_rms_pct: float | None  # per-vertex RMS when the meshes share connectivity
    sq_dist_ab: np.ndarray  # squared distances (as fractions of the diagonal) from samples of A
    sq_dist_ba: np.ndarray


def compare(reference: Mesh, other: Mesh, samples: int = 20000, seed: int = 0) -> Report:
    diag = reference.diagonal()
    pa = sample_surface(reference, samples, seed)
    pb = sample_surface(other, samples, seed + 1)
    dab = point_to_surface(pa, other) / diag
    dba = point_to_surface(pb, reference) / diag
    rms = float(np.sqrt(0.5 * (np.mean(dab**2) + np.mean(dba**2))))
    haus = float(max(np.max(dab), np.max(dba)))
    vrms = None
    if reference.n_vertices == other.n_vertices and np.array_equal(reference.faces, other.faces):
        vrms = (
            float(np.sqrt(np.mean(np.sum((reference.vertices - other.vertices) ** 2, axis=1)))) / diag * 100
        )
    return Report(rms * 100, haus * 100, vrms, dab**2, dba**2)
