"""Quantisation: pinned positions on a uniform grid, spectral coefficients with per-band steps.

All steps are expressed as a fraction of the bounding-box diagonal, so one ``step`` setting means
the same thing on every mesh.

* Pinned (seam and crease) vertices are snapped to a grid of spacing ``step`` and coded in vertex
  order, each predicted from its already-coded pinned neighbours (the mean of them, or a linear
  extrapolation along a curve when there is only one). Residuals are integers, so the decoder
  rebuilds the grid positions exactly.
* Coefficient ``j`` of a patch with ``k`` coefficients uses ``step * (1 + slope * j / k)``: coarser
  for higher frequencies.
"""

from __future__ import annotations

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


def _predictions(
    q: np.ndarray, v: int, rank: dict[int, int], pinned_ids: np.ndarray, ptr: np.ndarray, idx: np.ndarray
) -> tuple[np.ndarray, int]:
    nb = idx[ptr[v] : ptr[v + 1]]
    earlier = [rank[u] for u in nb.tolist() if u in rank and rank[u] < rank[v]]
    if len(earlier) >= 2:
        return np.rint(q[earlier].mean(axis=0)).astype(np.int64), 0
    if len(earlier) == 1:
        u = earlier[0]
        uid = int(pinned_ids[u])
        back = [rank[w] for w in idx[ptr[uid] : ptr[uid + 1]].tolist() if w in rank and rank[w] < u]
        if back:
            return 2 * q[u] - q[min(back)], 1
        return q[u].copy(), 1
    r = rank[v]
    return (q[r - 1].copy() if r > 0 else np.zeros(3, dtype=np.int64)), 2


def encode_pinned(enc: Encoder, q: np.ndarray, pinned_ids: np.ndarray, faces: np.ndarray, n: int) -> None:
    """Code grid coordinates ``q`` (rows match ``pinned_ids``, ascending vertex ids)."""
    adj = adjacency(faces, n)
    rank = {int(v): i for i, v in enumerate(pinned_ids.tolist())}
    models = [[SIntModel() for _ in range(3)] for _ in range(3)]
    for i, v in enumerate(pinned_ids.tolist()):
        pred, kind = _predictions(q, v, rank, pinned_ids, adj.indptr, adj.indices)
        for c in range(3):
            models[kind][c].encode(enc, int(q[i, c] - pred[c]))


def decode_pinned(dec: Decoder, pinned_ids: np.ndarray, faces: np.ndarray, n: int) -> np.ndarray:
    adj = adjacency(faces, n)
    rank = {int(v): i for i, v in enumerate(pinned_ids.tolist())}
    models = [[SIntModel() for _ in range(3)] for _ in range(3)]
    q = np.zeros((len(pinned_ids), 3), dtype=np.int64)
    for i, v in enumerate(pinned_ids.tolist()):
        pred, kind = _predictions(q, v, rank, pinned_ids, adj.indptr, adj.indices)
        for c in range(3):
            q[i, c] = pred[c] + models[kind][c].decode(dec)
    return q


def band_steps(k: int, step: float, unit: float, slope: float) -> np.ndarray:
    """Absolute quantiser step for each of ``k`` coefficients (lowest frequency first)."""
    j = np.arange(k, dtype=np.float64)
    return np.asarray(step * unit * (1.0 + slope * j / max(k, 1)))


def quantize_coeffs(c: np.ndarray, steps: np.ndarray) -> np.ndarray:
    return np.asarray(np.rint(c / steps[: c.shape[0], None]), dtype=np.int64)


def dequantize_coeffs(q: np.ndarray, steps: np.ndarray) -> np.ndarray:
    return np.asarray(q.astype(np.float64) * steps[: q.shape[0], None])
