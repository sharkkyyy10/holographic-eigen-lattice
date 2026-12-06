"""Experimental residual coder: a second-order reversible cellular automaton, then arithmetic coding.

Each band segment ``s`` of quantised coefficients is split into two interleaved rows ``x`` (even
positions) and ``y`` (odd positions) and evolved by the second-order rule

    (x, y)  ->  (y, F(y) - x),        F(s)[i] = floor((s[i-1] + s[i]) / 2)  (clamped indices)

which is reversible for any integer rule ``F`` (Fredkin's construction): ``x = F(y) - next``.
After ``ROUNDS`` double steps the rows are interleaved back and coded exactly like
:mod:`hel.progressive` codes the raw coefficients. The hypothesis under test is that the automaton
concentrates energy the way a lifting wavelet does; the benchmark reports whether it helps.
"""

from __future__ import annotations

import numpy as np

from hel import progressive

ROUNDS = 1


def _rule(s: np.ndarray, length: int) -> np.ndarray:
    if length == 0:
        return np.zeros(0, dtype=np.int64)
    if len(s) == 0:
        return np.zeros(length, dtype=np.int64)
    i = np.arange(length)
    left = s[np.clip(i - 1, 0, len(s) - 1)]
    right = s[np.clip(i, 0, len(s) - 1)]
    return np.asarray((left + right) // 2, dtype=np.int64)


def forward(seq: np.ndarray, rounds: int = ROUNDS) -> np.ndarray:
    x, y = seq[0::2].astype(np.int64), seq[1::2].astype(np.int64)
    for _ in range(rounds):
        u = _rule(y, len(x)) - x  # (x, y) -> (y, u), lengths (B, A)
        v = _rule(u, len(y)) - y  # (y, u) -> (u, v), lengths (A, B)
        x, y = u, v
    out = np.empty(len(seq), dtype=np.int64)
    out[0::2], out[1::2] = x, y
    return out


def inverse(seq: np.ndarray, rounds: int = ROUNDS) -> np.ndarray:
    u, v = seq[0::2].astype(np.int64), seq[1::2].astype(np.int64)
    for _ in range(rounds):
        y = _rule(u, len(v)) - v
        x = _rule(y, len(u)) - u
        u, v = x, y
    out = np.empty(len(seq), dtype=np.int64)
    out[0::2], out[1::2] = u, v
    return out


def _apply(q: list[np.ndarray], lo: int, hi: int, fn: object) -> list[np.ndarray]:
    out = []
    for qp in q:
        qp = qp.copy()
        seg = qp[lo:hi]
        for c in range(3):
            seg[:, c] = fn(seg[:, c])  # type: ignore[operator]
        qp[lo:hi] = seg
        out.append(qp)
    return out


def encode_layer(q: list[np.ndarray], lo: int, hi: int) -> bytes:
    return progressive.encode_layer(_apply(q, lo, hi, forward), lo, hi)


def decode_layer(data: bytes, sizes: list[int], lo: int, hi: int) -> list[np.ndarray]:
    segs = progressive.decode_layer(data, sizes, lo, hi)
    return [np.stack([inverse(s[:, c]) for c in range(3)], axis=1) if len(s) else s for s in segs]
