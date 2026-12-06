"""Baseline: uniform position quantisation with parallelogram prediction and arithmetic coding.

This is a local, Draco-like reference: positions snap to a ``bits``-bit grid over the largest side
of the bounding box; vertices are visited in the connectivity coder's order, and each vertex
introduced across a gate is predicted by the parallelogram rule ``a + b - d`` from the face on the
other side of that gate (the first vertex of a component is predicted by the previous vertex).
Integer residuals go through the same adaptive arithmetic coder as the spectral codec.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hel.coder import Decoder, Encoder, SIntModel


@dataclass(frozen=True)
class QuantizedResult:
    data: bytes
    positions: np.ndarray
    bits: int


def _plan(faces: np.ndarray, n: int) -> list[tuple[int, int, int, int]]:
    """For each vertex in first-appearance order: ``(v, a, b, d)`` with ``d = -1`` if no parallelogram."""
    third: dict[tuple[int, int], int] = {}
    seen = np.zeros(n, dtype=bool)
    plan: list[tuple[int, int, int, int]] = []
    for a, b, c in faces.tolist():
        tri = (a, b, c)
        for i in range(3):
            v = tri[i]
            if seen[v]:
                continue
            p, q = tri[(i + 1) % 3], tri[(i + 2) % 3]
            d = third.get((q, p), -1)  # the face across edge p->q holds q->p, then d
            if d >= 0 and seen[p] and seen[q] and seen[d]:
                plan.append((v, p, q, d))
            else:
                plan.append((v, -1, -1, -1))
            seen[v] = True
        for i in range(3):
            third[(tri[i], tri[(i + 1) % 3])] = tri[(i + 2) % 3]
    return plan


def _grid(vertices: np.ndarray, bits: int) -> tuple[np.ndarray, float]:
    lo = vertices.min(axis=0)
    side = float((vertices.max(axis=0) - lo).max()) or 1.0
    return lo, side / (2**bits - 1)


def encode(vertices: np.ndarray, faces: np.ndarray, bits: int) -> QuantizedResult:
    """``faces`` must be in the connectivity coder's output order and numbering."""
    lo, step = _grid(vertices, bits)
    q = np.rint((vertices - lo) / step).astype(np.int64)
    enc = Encoder()
    models = [[SIntModel() for _ in range(3)] for _ in range(2)]
    prev = np.zeros(3, dtype=np.int64)
    for v, a, b, d in _plan(faces, len(vertices)):
        kind = 0 if d >= 0 else 1
        pred = q[a] + q[b] - q[d] if d >= 0 else prev
        for c in range(3):
            models[kind][c].encode(enc, int(q[v, c] - pred[c]))
        prev = q[v]
    data = enc.finish()
    return QuantizedResult(data, lo + q * step, len(data) * 8 + 32 * 3 + 32)


def decode(data: bytes, faces: np.ndarray, n: int, lo: np.ndarray, step: float) -> np.ndarray:
    dec = Decoder(data)
    models = [[SIntModel() for _ in range(3)] for _ in range(2)]
    q = np.zeros((n, 3), dtype=np.int64)
    prev = np.zeros(3, dtype=np.int64)
    for v, a, b, d in _plan(faces, n):
        kind = 0 if d >= 0 else 1
        pred = q[a] + q[b] - q[d] if d >= 0 else prev
        for c in range(3):
            q[v, c] = pred[c] + models[kind][c].decode(dec)
        prev = q[v]
    return np.asarray(lo + q * step)
