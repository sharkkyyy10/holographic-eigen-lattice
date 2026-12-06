"""Discrete Laplacians.

* :func:`cotangent` is the Laplace-Beltrami operator of the surface (cotangent stiffness ``L`` and
  lumped barycentric mass ``M``), used where geometry is known: band merge and fingerprints.
* :func:`combinatorial` is the graph Laplacian ``D - A``. It depends on connectivity only, so a
  decoder that has received the connectivity can rebuild exactly the same matrix. The codec uses it,
  as Karni & Gotsman (2000) did.

Both are symmetric positive semi-definite with constant vectors in the kernel.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from threadpoolctl import threadpool_limits

from hel.mesh import Mesh, adjacency


def cotangent(mesh: Mesh) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """Return ``(L, M)``: cotangent stiffness (PSD) and lumped mass (diagonal, area / 3 per vertex)."""
    v = mesh.vertices
    f = mesh.faces
    n = mesh.n_vertices
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    for k in range(3):
        i, j, o = f[:, (k + 1) % 3], f[:, (k + 2) % 3], f[:, k]
        a = v[i] - v[o]
        b = v[j] - v[o]
        cross = np.linalg.norm(np.cross(a, b), axis=1)
        dot = np.einsum("ij,ij->i", a, b)
        cot = np.divide(dot, cross, out=np.zeros_like(dot), where=cross > 1e-30)
        w = 0.5 * cot
        rows += [i, j]
        cols += [j, i]
        vals += [-w, -w]
    off = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    off = off.tocsr()
    diag = -np.asarray(off.sum(axis=1)).ravel()
    lap = (off + sp.diags(diag)).tocsr()
    lap = ((lap + lap.T) * 0.5).tocsr()
    area = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    mass = np.zeros(n)
    for k in range(3):
        np.add.at(mass, f[:, k], area / 3.0)
    mass = np.maximum(mass, 1e-12 * max(float(np.max(mass)) if n else 0.0, 1e-30))
    return lap, sp.diags(mass).tocsr()


def combinatorial(faces: np.ndarray, n: int) -> sp.csr_matrix:
    """Graph Laplacian ``D - A`` from connectivity alone."""
    a = adjacency(faces, n)
    deg = np.asarray(a.sum(axis=1)).ravel()
    return (sp.diags(deg) - a).tocsr()


def lowest_eigenpairs(
    lap: sp.csr_matrix, mass: sp.csr_matrix | None, k: int, shift: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Lowest ``k`` eigenpairs of ``L φ = λ M φ`` by shift-invert Lanczos (deterministic start vector).

    Eigenvectors are ``M``-orthonormal. Small problems fall back to a dense solve.
    """
    n = lap.shape[0]
    k = min(k, n)
    if n <= 600 or k >= n // 2:
        from scipy.linalg import eigh

        # The mass matrix is diagonal, so reduce to the standard problem M^-1/2 L M^-1/2. LAPACK's
        # generalised subset driver (gvx) can drop members of a degenerate cluster; evr does not.
        scale = np.ones(n) if mass is None else 1.0 / np.sqrt(mass.diagonal())
        a = lap.toarray() * scale[:, None] * scale[None, :]
        with threadpool_limits(1):
            if k == n:  # full spectrum: divide and conquer is faster and releases the GIL
                w, psi = np.linalg.eigh(a)
            else:
                w, psi = eigh(a, subset_by_index=[0, k - 1], driver="evr")
        return np.asarray(w), np.asarray(psi * scale[:, None])
    if shift is None:
        ratio = float(lap.diagonal().mean()) / (float(mass.diagonal().mean()) if mass is not None else 1.0)
        shift = -1e-4 * ratio
    # Lanczos can skip members of a degenerate cluster at the edge of the requested window, so ask
    # for a padded window with a wide Krylov space and keep the lowest k.
    want = min(n - 2, k + max(8, k // 2))
    v0 = np.cos(np.arange(n) * 0.7071067811865476 + 0.3)
    with threadpool_limits(1):
        w, phi = sla.eigsh(
            lap, k=want, M=mass, sigma=shift, which="LM", v0=v0, tol=1e-12, ncv=min(n - 1, 2 * want + 20)
        )
    order = np.argsort(w, kind="stable")[:k]
    return np.asarray(w[order]), np.asarray(phi[:, order])
