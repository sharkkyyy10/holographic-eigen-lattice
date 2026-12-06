"""Sharp features: dihedral-angle crease detection, crease curves and the feature-vertex flag coder.

Edges whose two faces meet at a dihedral angle above ``threshold`` degrees are creases. Their
vertices are *pinned*: coded directly as quantised positions and held fixed while the spectral
expansion fills in the rest of the patch (the harmonic extension in :mod:`hel.spectral` is the
constrained least-squares solve). This removes the Gibbs ringing that truncating the spectrum
causes at creases.
"""

from __future__ import annotations

import numpy as np

from hel.coder import Decoder, Encoder, Model
from hel.mesh import Mesh, adjacency, face_normals

DEFAULT_THRESHOLD = 35.0


def crease_edges(mesh: Mesh, threshold: float = DEFAULT_THRESHOLD) -> np.ndarray:
    """Edges ``(e, 2)`` whose adjacent face normals differ by more than ``threshold`` degrees.

    Boundary edges and non-manifold edges (one face or more than two) are also creases: their
    geometry is not a smooth interior either.
    """
    f = mesh.faces
    he = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    owner = np.tile(np.arange(len(f)), 3)
    key = np.sort(he, axis=1)
    order = np.lexsort((owner, key[:, 1], key[:, 0]))
    key, owner = key[order], owner[order]
    starts = np.flatnonzero(np.r_[True, np.any(key[1:] != key[:-1], axis=1)])
    counts = np.diff(np.r_[starts, len(key)])
    normals = face_normals(mesh)
    out = []
    two = starts[counts == 2]
    if len(two):
        cosang = np.einsum("ij,ij->i", normals[owner[two]], normals[owner[two + 1]])
        sharp = cosang < np.cos(np.radians(threshold))
        out.append(key[two[sharp]])
    odd = starts[counts != 2]
    if len(odd):
        out.append(key[odd])
    return np.unique(np.concatenate(out), axis=0) if out else np.zeros((0, 2), dtype=np.int64)


def feature_mask(mesh: Mesh, threshold: float = DEFAULT_THRESHOLD) -> np.ndarray:
    mask = np.zeros(mesh.n_vertices, dtype=bool)
    mask[crease_edges(mesh, threshold).reshape(-1)] = True
    return mask


def curves(edges: np.ndarray) -> list[np.ndarray]:
    """Chain crease edges into polylines (split at junctions and endpoints), deterministically."""
    if len(edges) == 0:
        return []
    nbrs: dict[int, list[int]] = {}
    for a, b in edges.tolist():
        nbrs.setdefault(a, []).append(b)
        nbrs.setdefault(b, []).append(a)
    for v in nbrs:
        nbrs[v].sort()
    used: set[tuple[int, int]] = set()

    def walk(a: int, b: int) -> list[int]:
        line = [a, b]
        used.add((min(a, b), max(a, b)))
        while len(nbrs[b]) == 2:
            nxt = nbrs[b][0] if nbrs[b][1] == a else nbrs[b][1]
            e = (min(b, nxt), max(b, nxt))
            if e in used:
                break
            used.add(e)
            line.append(nxt)
            a, b = b, nxt
        return line

    out = []
    for v in sorted(nbrs):  # open chains first, from junctions and endpoints
        if len(nbrs[v]) != 2:
            for w in nbrs[v]:
                if (min(v, w), max(v, w)) not in used:
                    out.append(np.array(walk(v, w)))
    for v in sorted(nbrs):  # closed loops
        for w in nbrs[v]:
            if (min(v, w), max(v, w)) not in used:
                out.append(np.array(walk(v, w)))
    return out


def _ctx(mask: np.ndarray, nbr_ptr: np.ndarray, nbr_idx: np.ndarray, v: int) -> int:
    nb = nbr_idx[nbr_ptr[v] : nbr_ptr[v + 1]]
    earlier = nb[nb < v]
    return min(int(mask[earlier].sum()), 2) + 3 * min(len(earlier), 1)


def encode_mask(enc: Encoder, mask: np.ndarray, faces: np.ndarray) -> None:
    """Code one flag per vertex; the context counts already-coded neighbours that are flagged."""
    adj = adjacency(faces, len(mask))
    model = Model(6)
    for v in range(len(mask)):
        enc.bit(model, _ctx(mask, adj.indptr, adj.indices, v), int(mask[v]))


def decode_mask(dec: Decoder, faces: np.ndarray, n: int) -> np.ndarray:
    adj = adjacency(faces, n)
    model = Model(6)
    mask = np.zeros(n, dtype=bool)
    for v in range(n):
        mask[v] = bool(dec.bit(model, _ctx(mask, adj.indptr, adj.indices, v)))
    return mask
