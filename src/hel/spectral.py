"""Per-patch spectral bases, canonicalisation, projection and reconstruction.

Each patch splits its vertices into *pinned* ones (patch seams and sharp-feature vertices, coded
directly) and *free* ones. The free part of the geometry is written as

    x_free = H x_pinned + Φ c

where ``H = -L_ff⁻¹ L_fp`` is the harmonic extension of the pinned positions and ``Φ`` holds the
eigenvectors of the Dirichlet Laplacian ``L_ff`` ordered by eigenvalue (lowest frequency first).
With no pinned vertices ``H`` vanishes and ``Φ`` is the ordinary (Neumann) eigenbasis, which is the
Karni & Gotsman construction. ``Φ`` is orthonormal and nested, so keeping a prefix of ``c`` is the
least-squares best approximation with that many bands, and the error falls monotonically with
every band received.

``L`` is the combinatorial Laplacian of the patch, so everything here is a function of the
connectivity and the pinned set: the decoder rebuilds identical bases.
"""

from __future__ import annotations

import os
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

from hel.laplacian import combinatorial, lowest_eigenpairs
from hel.patches import patch_vertices

GOLDEN = 0.6180339887498949
MAX_WORKERS = 8


def _reference(n: int, j: int) -> np.ndarray:
    """Fixed generic vectors used to pick a canonical basis inside a degenerate eigenspace."""
    idx = np.arange(n, dtype=np.float64)
    return np.cos(GOLDEN * (j + 1) * idx + 0.5 * j + 0.25) + 0.1 * np.sin(0.37 * (j + 2) * idx)


def _canonical_subspace(q: np.ndarray, mass: sp.spmatrix | None) -> np.ndarray:
    n, d = q.shape

    def mdot(a: np.ndarray, b: np.ndarray) -> float:
        return float(a @ (b if mass is None else mass @ b))

    qm = q if mass is None else mass @ q
    out: list[np.ndarray] = []
    j = 0
    while len(out) < d and j < 8 * d + 8:
        r = _reference(n, j)
        v = q @ (qm.T @ r)
        for u in out:
            v = v - mdot(u, v) * u
        for u in out:  # second pass for numerical orthogonality
            v = v - mdot(u, v) * u
        norm = mdot(v, v) ** 0.5
        ref_norm = float(np.linalg.norm(qm.T @ r))
        if norm > 1e-3 * max(ref_norm, 1e-30):
            out.append(v / norm)
        j += 1
    if len(out) < d:  # pathological: fall back to the solver's own vectors
        return q
    return np.stack(out, axis=1)


def canonicalize(
    w: np.ndarray, phi: np.ndarray, mass: sp.spmatrix | None = None, rel_tol: float = 1e-8
) -> np.ndarray:
    """Make an eigenbasis unique: fixed basis inside degenerate clusters, then a fixed sign.

    Inside each cluster of (numerically) equal eigenvalues the basis is rebuilt by projecting fixed
    reference vectors onto the eigenspace and Gram-Schmidt orthonormalising them in a fixed order.
    Each vector's sign is then chosen so that its largest-magnitude component is positive (ties
    within a relative 1e-6 go to the lowest index).
    """
    k = phi.shape[1]
    # Fix signs first as well, so the cluster step sees the same input whatever signs the solver
    # returned: the result is then exactly (bitwise) invariant to the solver's sign choices.
    out = _fix_signs(phi)
    phi = out.copy()
    scale = max(float(np.max(np.abs(w))) if k else 1.0, 1.0)
    i = 0
    while i < k:
        j = i + 1
        while j < k and w[j] - w[j - 1] <= rel_tol * scale:
            j += 1
        if j - i > 1:
            out[:, i:j] = _canonical_subspace(phi[:, i:j], mass)
        i = j
    return _fix_signs(out)


def _fix_signs(phi: np.ndarray) -> np.ndarray:
    k = phi.shape[1]
    if k == 0:
        return phi.copy()
    mag = np.abs(phi)
    peak = mag.max(axis=0)
    first = np.argmax(mag >= peak[None, :] * (1.0 - 1e-6), axis=0)
    signs = np.where(phi[first, np.arange(k)] < 0, -1.0, 1.0)
    return np.asarray(phi * signs[None, :])


@dataclass(frozen=True)
class PatchBasis:
    """Spectral basis of one patch. Index arrays are global vertex ids."""

    free: np.ndarray
    pinned: np.ndarray
    eigenvalues: np.ndarray
    phi: np.ndarray
    harmonic: np.ndarray

    @property
    def size(self) -> int:
        return int(self.phi.shape[1])


def patch_basis(faces: np.ndarray, labels: np.ndarray, patch: int, pinned_mask: np.ndarray) -> PatchBasis:
    pv = patch_vertices(faces, labels, patch)
    local = np.searchsorted(pv, faces[labels == patch])
    lap = combinatorial(local, len(pv)).tocsr()
    is_pinned = pinned_mask[pv]
    fi = np.flatnonzero(~is_pinned)
    pi = np.flatnonzero(is_pinned)
    l_ff = lap[fi][:, fi]
    if len(pi):
        # Tiny diagonal shift keeps L_ff definite for free islands that touch no pinned vertex.
        l_ff = (l_ff + sp.identity(len(fi)) * 1e-10).tocsr()
        with threadpool_limits(1):
            harmonic = -solve(l_ff.toarray(), lap[fi][:, pi].toarray(), assume_a="pos")
    else:
        harmonic = np.zeros((len(fi), 0))
    if len(fi):
        w, phi = lowest_eigenpairs(l_ff, None, len(fi))
        phi = canonicalize(w, phi)
    else:
        w, phi = np.zeros(0), np.zeros((0, 0))
    return PatchBasis(pv[fi], pv[pi], np.asarray(w), np.asarray(phi), np.asarray(harmonic))


def build_bases(faces: np.ndarray, labels: np.ndarray, pinned_mask: np.ndarray) -> list[PatchBasis]:
    """One basis per patch, solved concurrently (patches are independent).

    The BLAS thread limit is process-wide, so it is set to one once, around the whole pool; the
    full-spectrum eigensolver releases the GIL, so patches overlap. Each patch runs exactly the same
    arithmetic as a serial run, and results come back in patch order.
    """
    n_patches = int(labels.max()) + 1 if len(labels) else 0
    workers = max(1, min(n_patches, os.cpu_count() or 1, MAX_WORKERS))
    with threadpool_limits(1):
        if workers == 1:
            return [patch_basis(faces, labels, p, pinned_mask) for p in range(n_patches)]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(lambda p: patch_basis(faces, labels, p, pinned_mask), range(n_patches)))


def project(bases: list[PatchBasis], positions: np.ndarray, pinned_positions: np.ndarray) -> list[np.ndarray]:
    """Spectral coefficients ``(k, 3)`` per patch.

    ``pinned_positions`` holds the positions the decoder will have for pinned vertices (after their
    own quantisation), so the coefficients absorb that error instead of leaving it uncorrected.
    """
    coeffs = []
    for b in bases:
        target = positions[b.free] - b.harmonic @ pinned_positions[b.pinned]
        coeffs.append(b.phi.T @ target)
    return coeffs


def reconstruct(
    bases: list[PatchBasis],
    coeffs: list[np.ndarray],
    pinned_positions: np.ndarray,
    pinned_mask: np.ndarray,
    bands: int | None = None,
) -> np.ndarray:
    """Positions from (a prefix of) the coefficients. ``bands=None`` uses every coefficient given."""
    out = np.where(pinned_mask[:, None], pinned_positions, 0.0)
    for b, c in zip(bases, coeffs, strict=True):
        k = c.shape[0] if bands is None else min(bands, c.shape[0])
        out[b.free] = b.harmonic @ pinned_positions[b.pinned] + b.phi[:, :k] @ c[:k]
    return np.asarray(out)


SIGNATURE_PROBE = 7919


def signature(basis: PatchBasis) -> int:
    """32-bit check of a basis: CRC of the signs of every eigenvector's projection on a fixed vector.

    The encoder stores it and the decoder recomputes it, so a sign flip or a rotation inside a
    degenerate cluster on the decoding machine is reported instead of silently decoding wrong bands.
    """
    if basis.size == 0:
        return 0
    probe = _reference(basis.phi.shape[0], SIGNATURE_PROBE)
    bits = np.packbits(basis.phi.T @ probe > 0)
    return zlib.crc32(bits.tobytes()) & 0xFFFFFFFF
