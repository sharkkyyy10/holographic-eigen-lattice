"""Optional encoder pre-pass: slide vertices along the surface to regularise the triangulation.

The codec's basis is the graph Laplacian (the decoder only has connectivity), so on irregular
meshes it spends bits on tangential jitter: vertex spacing, not shape. This pass moves every
non-crease vertex part of the way towards the mean of its neighbours, removes the normal component of
that move, and projects the result back onto the *original* triangles. The surface stays (almost)
where it was, but vertices move along it, so it is opt-in: do not use it when vertex positions
themselves matter (UV seams, skinning weights tied to positions).
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from hel.features import feature_mask
from hel.mesh import Mesh, adjacency, vertex_normals
from hel.metrics import closest_on_triangles

CANDIDATES = 12


def relax_tangential(mesh: Mesh, rounds: int, alpha: float = 0.5) -> Mesh:
    if rounds <= 0:
        return mesh
    f = mesh.faces
    ref = mesh.vertices
    fixed = feature_mask(mesh)
    adj = adjacency(f, mesh.n_vertices)
    deg = np.maximum(np.asarray(adj.sum(axis=1)).ravel(), 1.0)
    tree = cKDTree(ref[f].mean(axis=1))
    k = min(CANDIDATES, len(f))
    v = ref.copy()
    for _ in range(rounds):
        n = vertex_normals(Mesh(v, f))
        move = (adj @ v) / deg[:, None] - v
        move -= np.einsum("ij,ij->i", move, n)[:, None] * n
        w = v + alpha * move
        _, cand = tree.query(w, k=k)
        cand = cand.reshape(len(w), k)
        best = np.full(len(w), np.inf)
        out = w.copy()
        for j in range(k):
            tri = f[cand[:, j]]
            q = closest_on_triangles(w, ref[tri[:, 0]], ref[tri[:, 1]], ref[tri[:, 2]])
            d = np.linalg.norm(w - q, axis=1)
            better = d < best
            best[better] = d[better]
            out[better] = q[better]
        out[fixed] = v[fixed]
        v = out
    return Mesh(v, f)
