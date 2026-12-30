"""A rebuild of the cSculpt merge (Calabrese, Salvati, Tarini & Pellacini, SIGGRAPH 2016), §3.1.

Rebuilt from the paper's text; no code was released with it. What follows the paper:

* per-vertex isometries: a rotation per face from the 3x3 map of two edges and the normal (closest
  rotation by SVD), accumulated at vertices as quaternions and renormalised; the translation is set
  so each vertex lands exactly on its edited position;
* a multiresolution hierarchy built from connectivity: each coarser level is a greedy independent
  set of the finer one; every node gets up to K = 7 parents with weights smoothed over neighbours
  and renormalised;
* each edit's isometries are decomposed level by level (a parent's isometry is the normalised
  weighted average of its children's; each node keeps its residual relative to its parents);
* merge: at every node, ``normalize(m(q0) q0 + m(q1) q1)`` with ``m(q) = |q - 1|`` and the sign of
  each operand chosen so its real primal part is positive; reconstruction from coarsest to finest;
  the merged per-vertex isometry is applied to the snapshot vertices.

Composition order: the paper writes the residual as ``q_f * q_p^-1`` without fixing the product
convention. Read as "parent first, then residual in world space", detail does not turn with a
concurrent bend, which contradicts the rotational invariance the paper claims. This rebuild applies
the residual in the parent's frame (``q_f = q_p * q_r``): same identity, idempotence and
commutativity, detail rides the coarse edit, and errors are lower.

Simplifications (documented in research/README.md): the greedy selection visits nodes in index
order; the per-node average and residual use the same blended parents for both decomposition and
reconstruction; no edit saturation or symmetry tools (they belong to the sculpting UI).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from hel.mesh import Mesh, adjacency

K_PARENTS = 7


# ---------- quaternions (w, x, y, z) and dual quaternions (real, dual) ----------
def qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def qconj(a: np.ndarray) -> np.ndarray:
    return a * np.array([1.0, -1.0, -1.0, -1.0])


def rot_to_quat(r: np.ndarray) -> np.ndarray:
    """Rotation matrices (n, 3, 3) to unit quaternions with w >= 0."""
    m = r
    t = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    q = np.zeros((len(m), 4))
    w = np.sqrt(np.maximum(0.0, 1 + t)) / 2
    x = np.sqrt(np.maximum(0.0, 1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2])) / 2
    y = np.sqrt(np.maximum(0.0, 1 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2])) / 2
    z = np.sqrt(np.maximum(0.0, 1 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2])) / 2
    q[:, 0] = w
    q[:, 1] = np.copysign(x, m[:, 2, 1] - m[:, 1, 2])
    q[:, 2] = np.copysign(y, m[:, 0, 2] - m[:, 2, 0])
    q[:, 3] = np.copysign(z, m[:, 1, 0] - m[:, 0, 1])
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return q


def dq_from(rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    """Dual quaternions (n, 8) from unit rotation quaternions and translations: dual = 0.5 t * r."""
    tq = np.concatenate([np.zeros((len(trans), 1)), trans], axis=1)
    return np.concatenate([rot, 0.5 * qmul(tq, rot)], axis=1)


def dq_normalize(q: np.ndarray) -> np.ndarray:
    r, d = q[:, :4], q[:, 4:]
    n = np.linalg.norm(r, axis=1, keepdims=True)
    n = np.where(n > 1e-300, n, 1.0)
    r = r / n
    d = d / n
    d = d - np.sum(r * d, axis=1, keepdims=True) * r  # keep it a unit dual quaternion
    return np.concatenate([r, d], axis=1)


def dq_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ar, ad, br, bd = a[:, :4], a[:, 4:], b[:, :4], b[:, 4:]
    return np.concatenate([qmul(ar, br), qmul(ar, bd) + qmul(ad, br)], axis=1)


def dq_inv(a: np.ndarray) -> np.ndarray:
    return np.concatenate([qconj(a[:, :4]), qconj(a[:, 4:])], axis=1)


def dq_apply(q: np.ndarray, p: np.ndarray) -> np.ndarray:
    r, d = q[:, :4], q[:, 4:]
    pq = np.concatenate([np.zeros((len(p), 1)), p], axis=1)
    rotated = qmul(qmul(r, pq), qconj(r))[:, 1:]
    t = 2 * qmul(d, qconj(r))[:, 1:]
    return np.asarray(rotated + t)


def positive(q: np.ndarray) -> np.ndarray:
    return np.where(q[:, :1] < 0, -q, q)


IDENTITY = np.array([1.0, 0, 0, 0, 0, 0, 0, 0])


# ---------- per-vertex isometries ----------
def vertex_isometries(base: Mesh, edited: Mesh) -> np.ndarray:
    v0, v1, f = base.vertices, edited.vertices, base.faces
    e0a, e1a = v0[f[:, 1]] - v0[f[:, 0]], v0[f[:, 2]] - v0[f[:, 0]]
    e0b, e1b = v1[f[:, 1]] - v1[f[:, 0]], v1[f[:, 2]] - v1[f[:, 0]]
    na, nb = np.cross(e0a, e1a), np.cross(e0b, e1b)
    na /= np.maximum(np.linalg.norm(na, axis=1, keepdims=True), 1e-300)
    nb /= np.maximum(np.linalg.norm(nb, axis=1, keepdims=True), 1e-300)
    a_mat = np.stack([e0a, e1a, na], axis=2)
    b_mat = np.stack([e0b, e1b, nb], axis=2)
    m = b_mat @ np.linalg.inv(a_mat)
    u, _, vt = np.linalg.svd(m)
    d = np.sign(np.linalg.det(u @ vt))
    u[:, :, 2] *= d[:, None]
    rface = positive_rot(rot_to_quat(u @ vt))
    acc = np.zeros((base.n_vertices, 4))
    for k in range(3):
        np.add.at(acc, f[:, k], rface)
    rot = acc / np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-300)
    rot = positive_rot(rot)
    # translation so that R p_a + t = p_b
    pq = np.concatenate([np.zeros((len(v0), 1)), v0], axis=1)
    rotated = qmul(qmul(rot, pq), qconj(rot))[:, 1:]
    return dq_from(rot, v1 - rotated)


def positive_rot(q: np.ndarray) -> np.ndarray:
    return np.where(q[:, :1] < 0, -q, q)


# ---------- hierarchy ----------
class Hierarchy:
    """Levels finest (vertices) to coarsest; parents[i] maps level i nodes to level i+1 (sparse weights)."""

    def __init__(self, mesh: Mesh, k_parents: int = K_PARENTS) -> None:
        adj = adjacency(mesh.faces, mesh.n_vertices).tocsr()
        self.parents: list[sp.csr_matrix] = []
        while adj.shape[0] > 1:
            n = adj.shape[0]
            has_parent = np.zeros(n, dtype=bool)
            selected: list[int] = []
            parent_sets: list[list[int]] = [[] for _ in range(n)]
            for v in range(n):
                if has_parent[v]:
                    continue
                pid = len(selected)
                selected.append(v)
                nbrs = adj.indices[adj.indptr[v] : adj.indptr[v + 1]]
                for u in [v, *nbrs.tolist()]:
                    parent_sets[u].append(pid)
                    has_parent[u] = True
            m = len(selected)
            if m == n:
                break
            rows = np.repeat(np.arange(n), [len(s) for s in parent_sets])
            cols = np.concatenate([np.array(s) for s in parent_sets])
            w = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, m))
            w = sp.diags(1.0 / np.asarray(w.sum(axis=1)).ravel()) @ w
            # smooth: add neighbours' parent sets, renormalise, keep the K largest
            w = (w + adj @ w).tocsr()
            w = _top_k(w, k_parents)
            self.parents.append(w)
            # coarser adjacency: parents of adjacent fine nodes (first parent) become adjacent
            first = np.asarray(w.argmax(axis=1)).ravel()
            coo = adj.tocoo()
            a, b = first[coo.row], first[coo.col]
            keep = a != b
            c = sp.coo_matrix((np.ones(keep.sum()), (a[keep], b[keep])), shape=(m, m)).tocsr()
            adj = ((c + c.T) > 0).astype(float).tocsr()

    def decompose(self, q: np.ndarray) -> list[np.ndarray]:
        """Residual dual quaternions per level (finest first) plus the coarsest absolute one last."""
        levels = [q]
        for w in self.parents:
            child = positive(levels[-1])
            parent = dq_normalize(w.T @ child)  # weighted average of children
            levels.append(parent)
        residuals = []
        for i, w in enumerate(self.parents):
            blended = dq_normalize(w @ positive(levels[i + 1]))  # parent transform seen by each node
            residuals.append(dq_mul(dq_inv(blended), levels[i]))
        residuals.append(levels[-1])
        return residuals

    def reconstruct(self, residuals: list[np.ndarray]) -> np.ndarray:
        cur = residuals[-1]
        for i in range(len(self.parents) - 1, -1, -1):
            blended = dq_normalize(self.parents[i] @ positive(cur))
            cur = dq_normalize(dq_mul(blended, residuals[i]))
        return cur


def _top_k(w: sp.csr_matrix, k: int) -> sp.csr_matrix:
    rows, cols, vals = [], [], []
    for i in range(w.shape[0]):
        s, e = w.indptr[i], w.indptr[i + 1]
        c, v = w.indices[s:e], w.data[s:e]
        if len(c) > k:
            top = np.argsort(-v, kind="stable")[:k]
            c, v = c[top], v[top]
        rows.append(np.full(len(c), i))
        cols.append(c)
        vals.append(v / v.sum())
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=w.shape)


def _blend(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = positive(a), positive(b)
    ma = np.linalg.norm(a - IDENTITY, axis=1, keepdims=True)
    mb = np.linalg.norm(b - IDENTITY, axis=1, keepdims=True)
    out = dq_normalize(ma * a + mb * b)
    both_zero = (ma + mb)[:, 0] < 1e-15
    out[both_zero] = IDENTITY
    return out


def merge(base: Mesh, a: Mesh, b: Mesh, hierarchy: Hierarchy | None = None) -> Mesh:
    h = hierarchy or Hierarchy(base)
    ra = h.decompose(vertex_isometries(base, a))
    rb = h.decompose(vertex_isometries(base, b))
    merged = [_blend(x, y) for x, y in zip(ra, rb, strict=True)]
    q = h.reconstruct(merged)
    return Mesh(dq_apply(q, base.vertices), base.faces)
