"""Split a mesh into patches of about ``target`` vertices by balanced region growing on faces.

The partition depends on connectivity and the seed only, so the decoder recomputes it from the
decoded connectivity. Vertices shared by more than one patch form the *seams*; they are coded once
and held fixed in every patch that touches them.
"""

from __future__ import annotations

import heapq
from collections import deque

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path

from hel.mesh import face_adjacency
from hel.rng import rng

TARGET_VERTICES = 1500


def _face_graph(faces: np.ndarray) -> sp.csr_matrix:
    m = len(faces)
    pairs = face_adjacency(faces)
    g = sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(m, m))
    return (g + g.T).tocsr()


def partition(faces: np.ndarray, n_vertices: int, target: int = TARGET_VERTICES, seed: int = 0) -> np.ndarray:
    """Return one patch label per face. Labels are ``0..P-1``; every patch is face-connected."""
    m = len(faces)
    n_patches = max(1, round(n_vertices / target))
    if n_patches == 1 or m == 0:
        return np.zeros(m, dtype=np.int64)
    graph = _face_graph(faces)
    seeds = [int(rng(seed).integers(m))]
    mind = shortest_path(graph, indices=seeds[0], unweighted=True, directed=False)
    for _ in range(n_patches - 1):
        far = np.where(np.isinf(mind), np.inf, mind)
        nxt = int(np.argmax(far))
        if far[nxt] <= 0:
            break
        seeds.append(nxt)
        mind = np.minimum(mind, shortest_path(graph, indices=nxt, unweighted=True, directed=False))

    indptr, indices = graph.indptr, graph.indices
    labels = np.full(m, -1, dtype=np.int64)
    frontiers: list[deque[int]] = []
    sizes: list[int] = []
    heap: list[tuple[int, int]] = []

    def start(face: int) -> None:
        p = len(frontiers)
        frontiers.append(deque([face]))
        sizes.append(0)
        heapq.heappush(heap, (0, p))

    for s in seeds:
        start(s)
    claimed = 0
    while claimed < m:
        if not heap:
            start(int(np.flatnonzero(labels < 0)[0]))
        _, p = heapq.heappop(heap)
        front = frontiers[p]
        while front:
            face = front.popleft()
            if labels[face] >= 0:
                continue
            labels[face] = p
            claimed += 1
            sizes[p] += 1
            for nb in indices[indptr[face] : indptr[face + 1]]:
                if labels[nb] < 0:
                    front.append(int(nb))
            break
        if front:
            heapq.heappush(heap, (sizes[p], p))
    return labels


def seam_mask(faces: np.ndarray, labels: np.ndarray, n_vertices: int) -> np.ndarray:
    """Vertices whose incident faces belong to more than one patch."""
    lo = np.full(n_vertices, np.iinfo(np.int64).max, dtype=np.int64)
    hi = np.full(n_vertices, -1, dtype=np.int64)
    for k in range(3):
        np.minimum.at(lo, faces[:, k], labels)
        np.maximum.at(hi, faces[:, k], labels)
    return np.asarray((hi >= 0) & (lo != hi))


def patch_vertices(faces: np.ndarray, labels: np.ndarray, patch: int) -> np.ndarray:
    """Sorted vertex ids used by the faces of ``patch``."""
    return np.unique(faces[labels == patch].reshape(-1))
