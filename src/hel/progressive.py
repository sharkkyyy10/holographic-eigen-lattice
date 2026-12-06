"""Progressive layers: spectral coefficients grouped into bands, lowest frequency first.

Layer ``i`` holds coefficients ``[bounds[i], bounds[i+1])`` of every patch (all three coordinates).
Each layer is its own arithmetic-coded stream with fresh contexts, so it can be decoded as soon as it
and the layers before it have arrived; later layers only refine.

Inside a layer, for each patch and coordinate, the coder first sends how many coefficients up to the
last non-zero one follow (an end-of-band marker, as in JPEG), then those coefficients: a zero flag
whose context is whether the previous coefficient was zero, a sign, and an Exp-Golomb magnitude.
"""

from __future__ import annotations

import numpy as np

from hel.coder import Decoder, Encoder, Model, UIntModel

LAYERS: tuple[int, ...] = (8, 16, 32, 64, 128)


def bounds(max_k: int) -> list[int]:
    """Band edges ``[0, 8, 16, 32, 64, 128, max_k]`` (the last layer is everything above 128)."""
    edges = [0, *LAYERS]
    return [*edges, max(max_k, edges[-1])]


class _CoeffModels:
    def __init__(self) -> None:
        self.length = UIntModel()
        self.zero = Model(3 * 2)
        self.sign = Model(3)
        self.mag = [UIntModel() for _ in range(3)]


def encode_layer(q: list[np.ndarray], lo: int, hi: int) -> bytes:
    """Code coefficients ``[lo, hi)`` of every patch. ``q[p]`` is ``(k_p, 3)`` integers."""
    enc = Encoder()
    m = _CoeffModels()
    for qp in q:
        seg = qp[lo:hi]
        for c in range(3):
            col = seg[:, c] if len(seg) else np.zeros(0, dtype=np.int64)
            nz = np.flatnonzero(col)
            length = int(nz[-1]) + 1 if len(nz) else 0
            m.length.encode(enc, length)
            prev_zero = 1
            for v in col[:length].tolist():
                ctx = 3 * prev_zero + c
                if v == 0:
                    enc.bit(m.zero, ctx, 0)
                    prev_zero = 1
                    continue
                enc.bit(m.zero, ctx, 1)
                enc.bit(m.sign, c, 1 if v < 0 else 0)
                m.mag[c].encode(enc, abs(v) - 1)
                prev_zero = 0
    return enc.finish()


def decode_layer(data: bytes, sizes: list[int], lo: int, hi: int) -> list[np.ndarray]:
    """Inverse of :func:`encode_layer`; returns ``(min(k_p, hi) - lo, 3)`` arrays (empty if none)."""
    dec = Decoder(data)
    m = _CoeffModels()
    out = []
    for k in sizes:
        n = max(0, min(k, hi) - lo)
        seg = np.zeros((n, 3), dtype=np.int64)
        for c in range(3):
            length = m.length.decode(dec)
            if length > n:
                raise ValueError("corrupt layer: band length exceeds patch size")
            prev_zero = 1
            for i in range(length):
                ctx = 3 * prev_zero + c
                if not dec.bit(m.zero, ctx):
                    prev_zero = 1
                    continue
                neg = dec.bit(m.sign, c)
                v = m.mag[c].decode(dec) + 1
                seg[i, c] = -v if neg else v
                prev_zero = 0
        out.append(seg)
    return out
