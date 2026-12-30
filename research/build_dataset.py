"""Build the merge-evaluation mesh set from openly licensed Thingi10K models.

Run with the research environment (see research/README.md):

    research/.venv/bin/python research/build_dataset.py

Selection: hand-picked objects (one file per Thingiverse thing) under CC0, public domain, CC-BY or
CC-BY-SA, i.e. licences that allow edited derivatives to be redistributed with attribution. Each is
cleaned, kept to its largest component, isotropically remeshed to about 8,000 vertices so every
method sees a comparable triangulation, centred and scaled to unit bounding-box diagonal, and
checked to be a closed, oriented two-manifold. The manifest records author, licence and source URL.
The meshes themselves are not committed (research/data is ignored); this script rebuilds them.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import thingi10k

from hel.mesh import Mesh, clean, save, signed_volume

HERE = Path(__file__).resolve().parent
CACHE = HERE / "data" / "thingi10k"
OUT = HERE / "data" / "meshes"
OPEN = (
    "Creative Commons - Attribution - Share Alike",
    "Creative Commons - Attribution",
    "Creative Commons - Public Domain Dedication",
    "Public Domain",
)
TARGET_VERTICES = 8000

# file_id -> group. Scans are photogrammetry or structured-light captures of real objects.
PICKS: dict[int, str] = {
    441708: "scan", 68380: "scan", 72881: "scan", 74690: "scan", 75359: "scan", 75652: "scan",
    76947: "scan", 87355: "scan", 98480: "scan", 119247: "scan",
    230909: "character", 101619: "character", 111240: "character", 37384: "character",
    64957: "character", 69930: "character", 1356634: "character", 41360: "character",
    56524: "character", 81148: "character", 95037: "character", 796150: "character",
    131453: "product", 105761: "product", 161461: "product", 136634: "product", 55039: "product",
    490704: "product", 88991: "product", 59125: "product", 390936: "product", 1454014: "product",
    789072: "product", 80353: "product", 69689: "product", 799437: "product",
    # Replacements for picks whose licence turned out to be NC or ND (the loop re-checks every one).
    32770: "character", 255172: "character", 635752: "character", 58938: "character", 79741: "character",
    548871: "character", 75984: "character",
    77941: "product", 55177: "product", 72581: "product", 66773: "product", 428603: "product",
}  # fmt: skip


def remesh(v: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Imported late on purpose: pymeshlab bundles an older libcrypto that breaks Python's ssl module
    # (used by the dataset download) if it is loaded first.
    import pymeshlab

    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=v, face_matrix=f))
    ms.meshing_remove_duplicate_vertices()
    ms.meshing_remove_unreferenced_vertices()
    ms.meshing_remove_connected_component_by_diameter(mincomponentdiag=pymeshlab.PercentageValue(50))
    diag = float(np.linalg.norm(v.max(0) - v.min(0)))
    area = ms.get_geometric_measures()["surface_area"]
    edge = float(np.sqrt(4 * area / (np.sqrt(3) * 2 * TARGET_VERTICES)))
    ms.meshing_isotropic_explicit_remeshing(
        iterations=8, targetlen=pymeshlab.PureValue(edge), featuredeg=40.0, checksurfdist=True,
        maxsurfdist=pymeshlab.PureValue(diag * 0.002),
    )  # fmt: skip
    m = ms.current_mesh()
    return np.asarray(m.vertex_matrix()), np.asarray(m.face_matrix())


def closed_manifold(mesh: Mesh) -> bool:
    he = np.sort(
        np.concatenate([mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]], mesh.faces[:, [2, 0]]]), axis=1
    )
    _, counts = np.unique(he, axis=0, return_counts=True)
    return bool((counts == 2).all())


def main() -> int:
    thingi10k.init(variant="npz", cache_dir=str(CACHE))
    rows = {r["file_id"]: r for r in thingi10k.dataset(file_id=list(PICKS))}
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    for fid, group in PICKS.items():
        r = rows[fid]
        if r["license"] not in OPEN:
            print(f"skip {fid}: licence {r['license']}", file=sys.stderr)
            continue
        v, f = thingi10k.load_file(r["file_path"])
        v, f = remesh(np.asarray(v, float), np.asarray(f, np.int64))
        mesh = clean(Mesh(v, f))
        lo, hi = mesh.vertices.min(0), mesh.vertices.max(0)
        mesh = Mesh((mesh.vertices - (lo + hi) / 2) / np.linalg.norm(hi - lo), mesh.faces)
        if signed_volume(mesh) < 0:
            mesh = Mesh(mesh.vertices, mesh.faces[:, ::-1])
        ok = closed_manifold(mesh)
        name = f"{group}_{fid}"
        if ok:
            save(mesh, OUT / f"{name}.ply")
        manifest.append(
            {
                "name": name,
                "group": group,
                "file_id": fid,
                "thing": f"https://www.thingiverse.com/thing:{r['thing_id']}",
                "title": (r["name"] or "").strip(),
                "author": r["author"],
                "license": r["license"],
                "vertices": mesh.n_vertices,
                "closed_manifold": ok,
            }
        )
        print(f"{name:22s} {mesh.n_vertices:6d} v  {'ok' if ok else 'REJECTED (not closed manifold)'}")
    (HERE / "dataset_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    kept = sum(m["closed_manifold"] for m in manifest)
    print(f"{kept} meshes kept of {len(manifest)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
