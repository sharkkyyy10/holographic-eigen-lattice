"""Spectral fingerprints: the first Laplace-Beltrami eigenvalues as an isometry-invariant signature.

This is the ShapeDNA idea (Reuter, Wolter and Peinecke, 2006): eigenvalues of the cotangent
Laplace-Beltrami operator ``L φ = λ M φ`` do not change under rigid motion and change little under
remeshing. Multiplying by the surface area makes them scale-invariant too. The distance between two
fingerprints is the mean absolute difference of their logarithms.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hel.laplacian import cotangent, lowest_eigenpairs
from hel.mesh import Mesh, face_areas

SIZE = 64


@dataclass(frozen=True)
class Fingerprint:
    name: str
    values: np.ndarray  # area-normalised eigenvalues λ1..λk (λ0 = 0 dropped)


def spectrum(mesh: Mesh, k: int = SIZE) -> np.ndarray:
    lap, mass = cotangent(mesh)
    w, _ = lowest_eigenpairs(lap, mass, k + 1)
    area = float(face_areas(mesh).sum())
    return np.asarray(np.maximum(w[1 : k + 1], 1e-12) * area)


def fingerprint(mesh: Mesh, name: str = "", k: int = SIZE) -> Fingerprint:
    return Fingerprint(name, spectrum(mesh, k))


def distance(a: np.ndarray, b: np.ndarray) -> float:
    n = min(len(a), len(b))
    return float(np.mean(np.abs(np.log(a[:n]) - np.log(b[:n]))))


def rank(query: Fingerprint, library: list[Fingerprint]) -> list[tuple[str, float]]:
    """Library entries ordered from most to least similar to ``query`` (ties by name)."""
    scored = [(f.name, distance(query.values, f.values)) for f in library]
    return sorted(scored, key=lambda t: (t[1], t[0]))


def library() -> list[tuple[str, str, Mesh]]:
    """Built-in library: the three assets, each also remeshed at another resolution, and a sphere."""
    from hel import assets
    from hel.mesh import icosphere

    return [
        ("creature", "creature", assets.creature()),
        ("creature_remeshed", "creature, remeshed", assets.creature(res=60)),
        ("bracket", "bracket", assets.bracket()),
        ("bracket_remeshed", "bracket, remeshed", assets.bracket(res=60)),
        ("knot", "torus knot", assets.knot()),
        ("knot_remeshed", "torus knot, remeshed", assets.knot(n_along=300, n_around=14)),
        ("sphere", "sphere", icosphere(4)),
    ]


def export(out: Path) -> dict[str, object]:
    """Write the library's fingerprints and pairwise distances as JSON for the site."""
    import json

    entries = [(name, label, fingerprint(mesh, name), mesh.n_vertices) for name, label, mesh in library()]
    doc = {
        "size": SIZE,
        "distance": "mean |log a_i - log b_i| over area-normalised eigenvalues 1..64",
        "generated_by": "hel export-fingerprints --out site/public/data/fingerprints.json",
        "shapes": [
            {"name": n, "label": lab, "vertices": nv, "spectrum": [float(f"{v:.6g}") for v in fp.values]}
            for n, lab, fp, nv in entries
        ],
        "distances": [
            [round(distance(a.values, b.values), 6) for _, _, b, _ in entries] for _, _, a, _ in entries
        ],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1) + "\n")
    return {"shapes": len(entries)}
