"""Frequency bands of a mesh edit, with detail stored in local frames.

The *low band* of positions ``x`` is their projection onto the first ``k`` eigenvectors of the base
mesh's cotangent Laplace-Beltrami operator, with sharp-feature vertices held fixed (harmonic
extension plus a Dirichlet eigenbasis, as in the codec):

    S = H x_F + Φ Φᵀ M (x_free - H x_F)

The *high band* is the remainder ``x - S``, expressed in an orthonormal frame per vertex built from
the smooth surface ``S``. A pose change rotates those frames, and the detail rides along with them
(multiresolution editing in the style of Kobbelt and Botsch), so a bend does not show up as a change
of detail and a sculpt does not show up as a change of pose.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits

from hel.features import feature_mask
from hel.laplacian import cotangent, lowest_eigenpairs
from hel.mesh import Mesh, adjacency, vertex_normals

DEFAULT_K = 48


@dataclass(frozen=True)
class LowBand:
    """The low-band projector of one base mesh (geometry and connectivity fixed)."""

    faces: np.ndarray
    free: np.ndarray
    pinned: np.ndarray
    phi: np.ndarray  # (n_free, k), M_ff-orthonormal
    mass_free: np.ndarray  # diagonal of M_ff
    harmonic: np.ndarray  # (n_free, n_pinned)
    first_neighbour: np.ndarray  # per vertex: lowest-index neighbour (frame reference)

    @property
    def k(self) -> int:
        return int(self.phi.shape[1])

    def smooth(self, x: np.ndarray) -> np.ndarray:
        s = x.copy()
        if len(self.free):
            ext = self.harmonic @ x[self.pinned] if len(self.pinned) else np.zeros((len(self.free), 3))
            r = x[self.free] - ext
            s[self.free] = ext + self.phi @ (self.phi.T @ (self.mass_free[:, None] * r))
        return s

    def frames(self, s: np.ndarray) -> np.ndarray:
        """Per-vertex orthonormal frames ``(n, 3, 3)``; columns are tangent, bitangent, normal."""
        n = vertex_normals(Mesh(s, self.faces))
        e = s[self.first_neighbour] - s
        t = e - np.einsum("ij,ij->i", e, n)[:, None] * n
        norm = np.linalg.norm(t, axis=1, keepdims=True)
        t = np.divide(t, norm, out=np.zeros_like(t), where=norm > 1e-300)
        b = np.cross(n, t)
        return np.stack([t, b, n], axis=2)

    def decompose(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(S, D_local)``: low band and the high band in the low band's local frames."""
        s = self.smooth(x)
        r = self.frames(s)
        return s, np.einsum("nij,ni->nj", r, x - s)

    def compose(self, s: np.ndarray, d_local: np.ndarray) -> np.ndarray:
        r = self.frames(s)
        return np.asarray(s + np.einsum("nij,nj->ni", r, d_local))


def low_band(base: Mesh, k: int = DEFAULT_K, features: bool = True) -> LowBand:
    """Build the projector. ``k`` grows to the end of a degenerate eigenvalue cluster."""
    n = base.n_vertices
    lap, mass = cotangent(base)
    pinned_mask = feature_mask(base) if features else np.zeros(n, dtype=bool)
    free = np.flatnonzero(~pinned_mask)
    pinned = np.flatnonzero(pinned_mask)
    l_ff = lap[free][:, free].tocsc()
    m_ff = mass[free][:, free]
    harmonic = np.zeros((len(free), len(pinned)))
    if len(pinned):
        shifted = (l_ff + sp.identity(len(free)) * 1e-10 * float(l_ff.diagonal().mean())).tocsc()
        with threadpool_limits(1):
            harmonic = -splu(shifted).solve(lap[free][:, pinned].toarray())
    want = min(len(free), k + 8)
    w, phi = lowest_eigenpairs(l_ff.tocsr(), m_ff.tocsr(), want)
    kk = min(k, len(w))
    while kk < len(w) and w[kk] - w[kk - 1] <= 1e-6 * max(abs(float(w[kk])), 1.0):
        kk += 1
    adj = adjacency(base.faces, n)
    first = np.array([adj.indices[adj.indptr[v] : adj.indptr[v + 1]].min() for v in range(n)])
    return LowBand(base.faces, free, pinned, phi[:, :kk], m_ff.diagonal(), harmonic, first)
