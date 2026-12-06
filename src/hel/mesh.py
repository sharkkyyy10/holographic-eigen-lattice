"""Triangle meshes: a small immutable container, PLY I/O and connectivity helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

FloatArray = np.ndarray
IntArray = np.ndarray


@dataclass(frozen=True)
class Mesh:
    """Vertices ``(n, 3)`` float64 and triangles ``(m, 3)`` int64, counter-clockwise outward."""

    vertices: FloatArray
    faces: IntArray

    def __post_init__(self) -> None:
        v = np.ascontiguousarray(self.vertices, dtype=np.float64)
        f = np.ascontiguousarray(self.faces, dtype=np.int64)
        if v.ndim != 2 or v.shape[1] != 3:
            raise ValueError("vertices must have shape (n, 3)")
        if f.ndim != 2 or f.shape[1] != 3:
            raise ValueError("faces must have shape (m, 3)")
        if f.size and (int(np.min(f)) < 0 or int(np.max(f)) >= len(v)):
            raise ValueError("face index out of range")
        object.__setattr__(self, "vertices", v)
        object.__setattr__(self, "faces", f)

    @property
    def n_vertices(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def n_faces(self) -> int:
        return int(self.faces.shape[0])

    def diagonal(self) -> float:
        """Length of the bounding-box diagonal."""
        if self.n_vertices == 0:
            return 0.0
        return float(np.linalg.norm(self.vertices.max(0) - self.vertices.min(0)))

    def with_vertices(self, vertices: FloatArray) -> Mesh:
        return Mesh(vertices, self.faces)


def load(path: Path | str) -> Mesh:
    """Read a mesh with trimesh (any format it supports), keeping vertex order."""
    import trimesh

    obj: Any = trimesh.load(str(path), process=False, force="mesh")
    return Mesh(np.asarray(obj.vertices), np.asarray(obj.faces))


def save(mesh: Mesh, path: Path | str) -> None:
    """Write a binary PLY (or any format trimesh infers from the suffix)."""
    import trimesh

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    trimesh.Trimesh(mesh.vertices, mesh.faces, process=False).export(str(path))


def clean(mesh: Mesh, decimals: int = 9) -> Mesh:
    """Merge coincident vertices, drop degenerate and duplicate faces and unreferenced vertices."""
    key = np.round(mesh.vertices, decimals)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    # Keep the first occurrence of each position, in original order.
    order = np.argsort(first, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    remap = rank[inverse.reshape(-1)]
    verts = mesh.vertices[first[order]]
    faces = remap[mesh.faces]
    ok = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    faces = faces[ok]
    if len(faces):
        canon = np.sort(faces, axis=1)
        _, keep = np.unique(canon, axis=0, return_index=True)
        faces = faces[np.sort(keep)]
    used = np.zeros(len(verts), dtype=bool)
    used[faces.reshape(-1)] = True
    newidx = np.cumsum(used) - 1
    return Mesh(verts[used], newidx[faces])


def edges(faces: IntArray) -> IntArray:
    """Unique undirected edges ``(e, 2)`` with ``e[:, 0] < e[:, 1]``, sorted."""
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.sort(e, axis=1)
    return np.unique(e, axis=0)


def adjacency(faces: IntArray, n: int) -> sp.csr_matrix:
    """Symmetric 0/1 vertex adjacency matrix."""
    e = edges(faces)
    a = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    return (a + a.T).tocsr()


def face_adjacency(faces: IntArray) -> IntArray:
    """Pairs ``(p, 2)`` of faces that share an edge (each pair once, sorted)."""
    m = len(faces)
    he = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    owner = np.tile(np.arange(m), 3)
    key = np.sort(he, axis=1)
    order = np.lexsort((owner, key[:, 1], key[:, 0]))
    key, owner = key[order], owner[order]
    same = np.all(key[1:] == key[:-1], axis=1)
    pairs = np.stack([owner[:-1][same], owner[1:][same]], axis=1)
    pairs = np.sort(pairs, axis=1)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    return np.unique(pairs, axis=0) if len(pairs) else pairs.reshape(0, 2)


def face_normals(mesh: Mesh) -> FloatArray:
    """Unit face normals (zero for degenerate faces)."""
    v = mesh.vertices
    f = mesh.faces
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    return np.asarray(np.divide(n, norm, out=np.zeros_like(n), where=norm > 0))


def face_areas(mesh: Mesh) -> FloatArray:
    v = mesh.vertices
    f = mesh.faces
    return np.asarray(
        0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    )


def vertex_normals(mesh: Mesh) -> FloatArray:
    """Area-weighted unit vertex normals."""
    v = mesh.vertices
    f = mesh.faces
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, f[:, k], fn)
    norm = np.linalg.norm(vn, axis=1, keepdims=True)
    return np.asarray(np.divide(vn, norm, out=np.zeros_like(vn), where=norm > 0))


def signed_volume(mesh: Mesh) -> float:
    v = mesh.vertices
    f = mesh.faces
    return float(np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum() / 6.0)


def icosphere(subdivisions: int) -> Mesh:
    """Unit icosphere built by repeated 4-to-1 subdivision and projection."""
    t = (1.0 + 5.0**0.5) / 2.0
    verts = [
        [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
        [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
        [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
    ]  # fmt: skip
    faces = [
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ]  # fmt: skip
    v = np.array(verts, dtype=np.float64)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    f = np.array(faces, dtype=np.int64)
    for _ in range(subdivisions):
        e = edges(f)
        mid = v[e[:, 0]] + v[e[:, 1]]
        mid /= np.linalg.norm(mid, axis=1, keepdims=True)
        lookup = {(int(a), int(b)): len(v) + i for i, (a, b) in enumerate(e)}

        def m(a: int, b: int, lk: dict[tuple[int, int], int] = lookup) -> int:
            return lk[(a, b) if a < b else (b, a)]

        nf = []
        for a, b, c in f.tolist():
            ab, bc, ca = m(a, b), m(b, c), m(c, a)
            nf += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        v = np.vstack([v, mid])
        f = np.array(nf, dtype=np.int64)
    return Mesh(v, f)
