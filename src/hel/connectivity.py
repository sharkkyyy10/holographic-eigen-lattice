"""Lossless connectivity coder: a depth-first gate traversal with fan prediction.

Faces are visited depth-first across shared edges: the most recent gate first, which keeps the
boundary of the decoded region short, as Edgebreaker's spiral does. For every *gate* (a directed
edge of a decoded face whose twin has not been decoded yet) the coder says whether a face lies
across it and, if so, names its third vertex as one of:

* ``new``: the next unused vertex index (vertices are numbered in order of first appearance),
* a position in the candidate list (already-decoded neighbours of the gate's endpoints, ranked
  first by how many open boundary edges with the right orientation would close, then by whether
  they neighbour both endpoints), or
* an escape followed by the absolute index.

When the queue empties and faces remain (another component, or faces that are only reachable across
non-manifold or inconsistently oriented edges) a *restart* codes one face with absolute references.
The coder is therefore lossless for any triangle list without unreferenced vertices: the decoded
mesh equals the input up to a vertex permutation (returned by the encoder), the face order and a
cyclic rotation of each face, which preserves orientation.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from hel.coder import Decoder, Encoder, Model, UIntModel

MAX_CAND = 12
CTX_NEW = 64


class _State:
    """Decoded-side bookkeeping shared by the encoder and the decoder."""

    def __init__(self) -> None:
        self.faces: list[tuple[int, int, int]] = []
        self.half: set[tuple[int, int]] = set()
        self.nbrs: list[list[int]] = []
        self.count = 0
        self.gates: deque[tuple[int, int]] = deque()
        self.m_face = Model(2)
        self.m_new = Model(CTX_NEW)
        self.m_cand = Model(MAX_CAND + 2)
        self.m_restart = Model(2)

    def new_vertex(self) -> int:
        self.nbrs.append([])
        self.count += 1
        return self.count - 1

    def add_face(self, a: int, b: int, c: int) -> None:
        self.faces.append((a, b, c))
        for u, v in ((a, b), (b, c), (c, a)):
            self.half.add((u, v))
            if v not in self.nbrs[u]:
                self.nbrs[u].append(v)
            if u not in self.nbrs[v]:
                self.nbrs[v].append(u)
            self.gates.append((u, v))

    def new_ctx(self, a: int, b: int) -> int:
        """Context for the 'new vertex' decision: the decoded degrees of both gate endpoints."""
        return min(len(self.nbrs[a]), 7) * 8 + min(len(self.nbrs[b]), 7)

    def candidates(self, a: int, b: int) -> list[int]:
        """Possible third vertices for the face across gate ``(a, b)``, most likely first.

        That face is ``(b, a, c)``; it closes an open boundary edge when ``c -> a`` or ``b -> c`` is
        already decoded but its twin is not.
        """
        h = self.half
        na = self.nbrs[a]
        nb = self.nbrs[b]

        def score(c: int) -> tuple[int, int]:
            open_edges = int((c, a) in h and (a, c) not in h) + int((b, c) in h and (c, b) not in h)
            return (-(open_edges + int(c in na and c in nb)), -c)

        return sorted((set(na) | set(nb)) - {a, b}, key=score)[:MAX_CAND]


def _abs_bits(count: int) -> int:
    return max(1, (count - 1).bit_length())


def encode(faces: np.ndarray, n_vertices: int) -> tuple[bytes, np.ndarray, np.ndarray]:
    """Return ``(payload, order, new_faces)``.

    ``order[i]`` is the original index of decoded vertex ``i``; ``new_faces`` are the faces exactly as
    the decoder will produce them.
    """
    faces = np.asarray(faces, dtype=np.int64)
    m = len(faces)
    used = np.zeros(n_vertices, dtype=bool)
    used[faces.reshape(-1)] = True
    if not used.all():
        raise ValueError("mesh has unreferenced vertices; clean it first")
    across: dict[tuple[int, int], list[int]] = {}
    for fi, (a, b, c) in enumerate(faces.tolist()):
        for u, v in ((a, b), (b, c), (c, a)):
            across.setdefault((u, v), []).append(fi)
    emitted = np.zeros(m, dtype=bool)
    new_of = np.full(n_vertices, -1, dtype=np.int64)
    order: list[int] = []
    st = _State()
    enc = Encoder()
    abs_model = UIntModel()
    next_unemitted = 0

    def ref(orig: int) -> int:
        if new_of[orig] < 0:
            new_of[orig] = st.new_vertex()
            order.append(orig)
        return int(new_of[orig])

    while len(st.faces) < m:
        while emitted[next_unemitted]:
            next_unemitted += 1
        fi = next_unemitted
        emitted[fi] = True
        tri = []
        for orig in faces[fi].tolist():
            if new_of[orig] < 0:
                enc.bit(st.m_restart, 0, 1)
                tri.append(ref(orig))
            else:
                enc.bit(st.m_restart, 0, 0)
                enc.direct(int(new_of[orig]), _abs_bits(st.count))
                tri.append(int(new_of[orig]))
        st.add_face(tri[0], tri[1], tri[2])
        while st.gates and len(st.faces) < m:
            a, b = st.gates.pop()
            if (b, a) in st.half:
                continue
            oa, ob = order[a], order[b]
            cand_faces = [f for f in across.get((ob, oa), []) if not emitted[f]]
            if not cand_faces:
                enc.bit(st.m_face, 0, 0)
                continue
            enc.bit(st.m_face, 0, 1)
            f = cand_faces[0]
            emitted[f] = True
            oc = next(int(x) for x in faces[f].tolist() if x != oa and x != ob)
            ctx = st.new_ctx(a, b)
            if new_of[oc] < 0:
                enc.bit(st.m_new, ctx, 1)
                c = ref(oc)
            else:
                enc.bit(st.m_new, ctx, 0)
                c = int(new_of[oc])
                cands = st.candidates(a, b)
                pos = cands.index(c) if c in cands else len(cands)
                for i in range(len(cands)):
                    if i == pos:
                        enc.bit(st.m_cand, i, 1)
                        break
                    enc.bit(st.m_cand, i, 0)
                if pos == len(cands):
                    abs_model.encode(enc, c)
            st.add_face(b, a, c)
    payload = enc.finish()
    return payload, np.asarray(order, dtype=np.int64), np.asarray(st.faces, dtype=np.int64).reshape(-1, 3)


def decode(payload: bytes, n_vertices: int, n_faces: int) -> np.ndarray:
    """Rebuild the faces produced by :func:`encode` (in decoded vertex numbering)."""
    st = _State()
    dec = Decoder(payload)
    abs_model = UIntModel()

    def checked(idx: int) -> int:
        if not 0 <= idx < st.count:
            raise ValueError("corrupt connectivity stream: bad vertex reference")
        return idx

    while len(st.faces) < n_faces:
        tri = []
        for _ in range(3):
            if dec.bit(st.m_restart, 0):
                if st.count >= n_vertices:
                    raise ValueError("corrupt connectivity stream: too many vertices")
                tri.append(st.new_vertex())
            else:
                tri.append(checked(dec.direct(_abs_bits(st.count))))
        st.add_face(tri[0], tri[1], tri[2])
        while st.gates and len(st.faces) < n_faces:
            a, b = st.gates.pop()
            if (b, a) in st.half:
                continue
            if not dec.bit(st.m_face, 0):
                continue
            ctx = st.new_ctx(a, b)
            if dec.bit(st.m_new, ctx):
                if st.count >= n_vertices:
                    raise ValueError("corrupt connectivity stream: too many vertices")
                c = st.new_vertex()
            else:
                cands = st.candidates(a, b)
                pos = len(cands)
                for i in range(len(cands)):
                    if dec.bit(st.m_cand, i):
                        pos = i
                        break
                c = cands[pos] if pos < len(cands) else checked(abs_model.decode(dec))
            st.add_face(b, a, c)
    if st.count != n_vertices:
        raise ValueError("corrupt connectivity stream: vertex count mismatch")
    return np.asarray(st.faces, dtype=np.int64).reshape(-1, 3)
