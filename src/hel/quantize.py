"""Quantisation: pinned positions on a uniform grid, spectral coefficients with per-band steps.

All steps are expressed as a fraction of the bounding-box diagonal, so one ``step`` setting means
the same thing on every mesh.

* Pinned (seam and crease) vertices are snapped to a grid of spacing ``step`` and coded
  breadth-first over the pinned subgraph, so only the first vertex of each curve lacks a coded
  neighbour. Each is predicted by the parallelogram rule from a fully pinned triangle where one
  exists, otherwise by linear extrapolation along its breadth-first chain (or the mean of several
  coded neighbours). Residual contexts depend on the prediction kind and the previous residual's
  size. Residuals are integers, so the decoder rebuilds the grid positions exactly.
* Coefficient ``j`` of a patch with ``k`` coefficients uses ``step * (1 + slope * j / k)``: coarser
  for higher frequencies.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from hel.coder import Decoder, Encoder, SIntModel
from hel.mesh import adjacency


@dataclass(frozen=True)
class Grid:
    origin: np.ndarray
    unit: float

    @staticmethod
    def of(vertices: np.ndarray) -> Grid:
        lo = vertices.min(axis=0)
        diag = float(np.linalg.norm(vertices.max(axis=0) - lo))
        return Grid(lo.astype(np.float64), diag if diag > 0 else 1.0)


def snap(positions: np.ndarray, grid: Grid, step: float) -> np.ndarray:
    """Integer grid coordinates for ``positions`` at spacing ``step * unit``."""
    return np.asarray(np.rint((positions - grid.origin) / (step * grid.unit)), dtype=np.int64)


def unsnap(q: np.ndarray, grid: Grid, step: float) -> np.ndarray:
    return np.asarray(grid.origin + q.astype(np.float64) * (step * grid.unit))


def _pin_plan(
    pinned_ids: np.ndarray, faces: np.ndarray, n: int
) -> tuple[list[int], dict[int, int], dict[tuple[int, int], int], np.ndarray, np.ndarray]:
    """Coding order (breadth-first over the pinned subgraph), BFS parents and oriented face lookup."""
    adj = adjacency(faces, n)
    ptr, idx = adj.indptr, adj.indices
    is_pinned = np.zeros(n, dtype=bool)
    is_pinned[pinned_ids] = True
    order: list[int] = []
    parent: dict[int, int] = {}
    for start in pinned_ids.tolist():
        if start in parent:
            continue
        parent[start] = -1
        queue = deque([start])
        while queue:
            v = queue.popleft()
            order.append(v)
            for u in sorted(idx[ptr[v] : ptr[v + 1]].tolist()):
                if is_pinned[u] and u not in parent:
                    parent[u] = v
                    queue.append(u)
    third: dict[tuple[int, int], int] = {}
    for a, b, c in faces.tolist():
        for x, y, z in ((a, b, c), (b, c, a), (c, a, b)):
            third.setdefault((x, y), z)
    return order, parent, third, ptr, idx


def _pin_predict(
    v: int,
    q: np.ndarray,
    rank: dict[int, int],
    parent: dict[int, int],
    third: dict[tuple[int, int], int],
    ptr: np.ndarray,
    idx: np.ndarray,
    prev: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Prediction and its kind: 0 parallelogram, 1 extrapolation along the BFS chain, 2 none, 3 mean."""
    r = rank[v]
    earlier = [u for u in idx[ptr[v] : ptr[v + 1]].tolist() if u in rank and rank[u] < r]
    known = set(earlier)
    for u1 in sorted(earlier):
        u2 = third.get((v, u1))  # face (v, u1, u2)
        if u2 is not None and u2 in known:
            w = third.get((u2, u1))  # the face on the other side of edge u1-u2
            if w is not None and w != v and w in rank and rank[w] < r:
                return q[rank[u1]] + q[rank[u2]] - q[rank[w]], 0
    if len(earlier) >= 2:
        return np.asarray(np.rint(np.mean([q[rank[u]] for u in earlier], axis=0)), dtype=np.int64), 3
    if len(earlier) == 1:
        u = earlier[0]
        p = parent.get(u, -1)
        if p >= 0 and p in rank and rank[p] < r:
            return 2 * q[rank[u]] - q[rank[p]], 1
        return q[rank[u]].copy(), 1
    return prev.copy(), 2


def _bucket(x: int) -> int:
    return 0 if x == 0 else 1 if x <= 2 else 2 if x <= 8 else 3


def _pin_models() -> list[list[list[SIntModel]]]:
    return [[[SIntModel() for _ in range(3)] for _ in range(4)] for _ in range(4)]


def encode_pinned(enc: Encoder, q: np.ndarray, pinned_ids: np.ndarray, faces: np.ndarray, n: int) -> None:
    """Code grid coordinates ``q`` (rows match ``pinned_ids``, ascending vertex ids)."""
    order, parent, third, ptr, idx = _pin_plan(pinned_ids, faces, n)
    row = {int(v): i for i, v in enumerate(pinned_ids.tolist())}
    rank = {v: i for i, v in enumerate(order)}
    qo = np.array([q[row[v]] for v in order], dtype=np.int64).reshape(-1, 3)
    models = _pin_models()
    prev = np.zeros(3, dtype=np.int64)
    last = 0
    for v in order:
        pred, kind = _pin_predict(v, qo, rank, parent, third, ptr, idx, prev)
        res = qo[rank[v]] - pred
        for c in range(3):
            models[kind][last][c].encode(enc, int(res[c]))
        last = _bucket(int(np.abs(res).max()))
        prev = qo[rank[v]]


def decode_pinned(dec: Decoder, pinned_ids: np.ndarray, faces: np.ndarray, n: int) -> np.ndarray:
    order, parent, third, ptr, idx = _pin_plan(pinned_ids, faces, n)
    rank = {v: i for i, v in enumerate(order)}
    qo = np.zeros((len(order), 3), dtype=np.int64)
    models = _pin_models()
    prev = np.zeros(3, dtype=np.int64)
    last = 0
    for v in order:
        pred, kind = _pin_predict(v, qo, rank, parent, third, ptr, idx, prev)
        res = np.array([models[kind][last][c].decode(dec) for c in range(3)], dtype=np.int64)
        qo[rank[v]] = pred + res
        last = _bucket(int(np.abs(res).max()))
        prev = qo[rank[v]]
    row = {int(v): i for i, v in enumerate(pinned_ids.tolist())}
    out = np.zeros((len(pinned_ids), 3), dtype=np.int64)
    for v in order:
        out[row[v]] = qo[rank[v]]
    return out


def band_steps(k: int, step: float, unit: float, slope: float) -> np.ndarray:
    """Absolute quantiser step for each of ``k`` coefficients (lowest frequency first)."""
    j = np.arange(k, dtype=np.float64)
    return np.asarray(step * unit * (1.0 + slope * j / max(k, 1)))


def quantize_coeffs(c: np.ndarray, steps: np.ndarray) -> np.ndarray:
    return np.asarray(np.rint(c / steps[: c.shape[0], None]), dtype=np.int64)


def dequantize_coeffs(q: np.ndarray, steps: np.ndarray) -> np.ndarray:
    return np.asarray(q.astype(np.float64) * steps[: q.shape[0], None])
