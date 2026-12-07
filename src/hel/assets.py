"""Procedural test meshes: no downloads, no licences.

* ``creature``: a smooth body made of blended ellipsoids (smooth minimum of their distance fields).
* ``bracket``: a mechanical L-bracket with a bolt hole and sharp edges (CSG on distance fields,
  then marching cubes, then a few projection steps onto the exact zero level).
* ``knot``: a (2, 3) torus knot tube with rotation-minimising frames.

All three are closed, consistently oriented (outward normals) and deterministic.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from hel.mesh import Mesh, adjacency, clean, save, signed_volume, vertex_normals

Field = Callable[[np.ndarray], np.ndarray]
NAMES = ("creature", "bracket", "knot")


def _smin(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return np.asarray(b * (1 - h) + a * h - k * h * (1 - h))


def _ellipsoid(
    p: np.ndarray, centre: tuple[float, float, float], radii: tuple[float, float, float]
) -> np.ndarray:
    q = (p - np.array(centre)) / np.array(radii)
    k0 = np.linalg.norm(q, axis=-1)
    k1 = np.linalg.norm(q / np.array(radii), axis=-1)
    return np.asarray(k0 * (k0 - 1.0) / np.maximum(k1, 1e-9))


def _box(p: np.ndarray, centre: tuple[float, float, float], half: tuple[float, float, float]) -> np.ndarray:
    q = np.abs(p - np.array(centre)) - np.array(half)
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
    inside = np.minimum(q.max(axis=-1), 0.0)
    return np.asarray(outside + inside)


def creature_field(p: np.ndarray) -> np.ndarray:
    parts = [
        ((0.0, 0.0, 0.0), (0.55, 0.32, 0.30)),  # body
        ((0.62, 0.18, 0.0), (0.24, 0.21, 0.20)),  # head
        ((0.80, 0.14, 0.0), (0.14, 0.08, 0.09)),  # snout
        ((0.30, -0.36, 0.17), (0.08, 0.22, 0.08)),  # legs
        ((0.30, -0.36, -0.17), (0.08, 0.22, 0.08)),
        ((-0.32, -0.36, 0.17), (0.09, 0.22, 0.09)),
        ((-0.32, -0.36, -0.17), (0.09, 0.22, 0.09)),
        ((-0.66, 0.12, 0.0), (0.26, 0.06, 0.06)),  # tail
        ((0.58, 0.40, 0.10), (0.07, 0.12, 0.06)),  # ears
        ((0.58, 0.40, -0.10), (0.07, 0.12, 0.06)),
    ]
    d = _ellipsoid(p, *parts[0])
    for centre, radii in parts[1:]:
        d = _smin(d, _ellipsoid(p, centre, radii), 0.07)
    return d


def bracket_field(p: np.ndarray) -> np.ndarray:
    base = _box(p, (0.0, -0.30, 0.0), (0.60, 0.10, 0.40))
    wall = _box(p, (-0.50, 0.10, 0.0), (0.10, 0.50, 0.40))
    rib = _box(p, (-0.25, -0.05, 0.0), (0.15, 0.15, 0.06))
    d = np.minimum(np.minimum(base, wall), rib)
    hole = np.linalg.norm(p[..., [0, 2]] - np.array([0.25, 0.0]), axis=-1) - 0.14
    slot = _box(p, (-0.50, 0.25, 0.0), (0.2, 0.18, 0.12))
    return np.asarray(np.maximum(np.maximum(d, -hole), -slot))


def _project(field: Field, v: np.ndarray, step: float, iters: int) -> np.ndarray:
    eps = step * 1e-3
    for _ in range(iters):
        d = field(v)
        grad = np.stack([(field(v + e) - field(v - e)) / (2 * eps) for e in np.eye(3) * eps], axis=-1)
        g2 = np.maximum(np.einsum("ij,ij->i", grad, grad), 1e-12)
        delta = (d / g2)[:, None] * grad
        norm = np.linalg.norm(delta, axis=1, keepdims=True)
        v = v - delta * np.minimum(1.0, 0.5 * step / np.maximum(norm, 1e-30))
    return v


def _relax(mesh: Mesh, field: Field, step: float, rounds: int) -> Mesh:
    """Tangential Laplacian relaxation, re-projected onto the zero level after every round."""
    adj = adjacency(mesh.faces, mesh.n_vertices)
    deg = np.asarray(adj.sum(axis=1)).ravel()
    v = mesh.vertices.copy()
    for _ in range(rounds):
        n = vertex_normals(Mesh(v, mesh.faces))
        move = (adj @ v) / deg[:, None] - v
        move -= np.einsum("ij,ij->i", move, n)[:, None] * n
        v = _project(field, v + 0.5 * move, step, 3)
    return Mesh(v, mesh.faces)


def _contour(field: Field, lo: float, hi: float, res: int, project: int, relax: int = 0) -> Mesh:
    from skimage.measure import marching_cubes

    axis = np.linspace(lo, hi, res)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
    vol = field(grid)
    step = (hi - lo) / (res - 1)
    verts, faces, _, _ = marching_cubes(vol, level=0.0, spacing=(step, step, step))  # type: ignore[no-untyped-call]
    mesh = clean(Mesh(verts + lo, faces))
    mesh = Mesh(_project(field, mesh.vertices, step, project), mesh.faces)
    if relax:
        mesh = _relax(mesh, field, step, relax)
    if signed_volume(mesh) < 0:
        mesh = Mesh(mesh.vertices, mesh.faces[:, ::-1])
    return mesh


def creature(res: int = 72) -> Mesh:
    return _contour(creature_field, -1.0, 1.0, res, project=2, relax=12)


def _rotation(ax: float, ay: float, az: float) -> np.ndarray:
    cx, sx, cy, sy, cz, sz = np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay), np.cos(az), np.sin(az)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return np.asarray(rz @ ry @ rx)


def creature_raw(res: int = 72) -> Mesh:
    """The creature straight out of marching cubes, without relaxation: an irregular triangulation."""
    return _contour(creature_field, -1.0, 1.0, res, project=2, relax=0)


def bracket(res: int = 72) -> Mesh:
    """The bracket, turned by a fixed generic rotation.

    Marching cubes leaves vertices on the axis-aligned voxel lattice; without the rotation a uniform
    position quantiser whose grid happens to line up with that lattice gets an advantage no real
    mesh would give it.
    """
    mesh = _contour(bracket_field, -0.75, 0.75, res, project=0)
    return Mesh(mesh.vertices @ _rotation(0.41, -0.73, 0.29).T, mesh.faces)


def knot(n_along: int = 360, n_around: int = 16, p: int = 2, q: int = 3, tube: float = 0.13) -> Mesh:
    t = np.linspace(0.0, 2 * np.pi, n_along, endpoint=False)
    r = np.cos(q * t) + 2.0
    curve = np.stack([r * np.cos(p * t), r * np.sin(p * t), -np.sin(q * t)], axis=1) / 3.0
    tangent = np.roll(curve, -1, axis=0) - np.roll(curve, 1, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    # Rotation-minimising frames by double reflection, then spread the closure twist evenly.
    normal = np.zeros_like(curve)
    n0 = np.cross(tangent[0], [0.0, 0.0, 1.0])
    normal[0] = n0 / np.linalg.norm(n0)
    for i in range(n_along - 1):
        v1 = curve[i + 1] - curve[i]
        c1 = v1 @ v1
        rl = normal[i] - (2 / c1) * (v1 @ normal[i]) * v1
        tl = tangent[i] - (2 / c1) * (v1 @ tangent[i]) * v1
        v2 = tangent[i + 1] - tl
        c2 = v2 @ v2
        normal[i + 1] = rl - (2 / c2) * (v2 @ rl) * v2 if c2 > 1e-20 else rl
    binormal = np.cross(tangent, normal)
    last = normal[-1] - (normal[-1] @ tangent[0]) * tangent[0]
    b0 = np.cross(tangent[0], normal[0])
    twist = np.arctan2(last @ b0, last @ normal[0])
    phase = -twist * np.arange(n_along) / n_along
    a = np.linspace(0.0, 2 * np.pi, n_around, endpoint=False)
    ang = a[None, :] + phase[:, None]
    ring = np.cos(ang)[..., None] * normal[:, None, :] + np.sin(ang)[..., None] * binormal[:, None, :]
    verts = (curve[:, None, :] + tube * ring).reshape(-1, 3)
    ii = np.arange(n_along)[:, None]
    jj = np.arange(n_around)[None, :]
    a00 = ii * n_around + jj
    a10 = ((ii + 1) % n_along) * n_around + jj
    a01 = ii * n_around + (jj + 1) % n_around
    a11 = ((ii + 1) % n_along) * n_around + (jj + 1) % n_around
    faces = np.concatenate(
        [np.stack([a00, a10, a11], -1).reshape(-1, 3), np.stack([a00, a11, a01], -1).reshape(-1, 3)]
    )
    mesh = Mesh(verts, faces)
    if signed_volume(mesh) < 0:
        mesh = Mesh(mesh.vertices, mesh.faces[:, ::-1])
    return mesh


def build(name: str) -> Mesh:
    if name == "creature":
        return creature()
    if name == "bracket":
        return bracket()
    if name == "knot":
        return knot()
    raise ValueError(f"unknown asset {name!r}; choose from {', '.join(NAMES)}")


def write_all(out: Path) -> list[Path]:
    paths = []
    for name in NAMES:
        path = out / f"{name}.ply"
        save(build(name), path)
        paths.append(path)
    return paths


def tube(n_along: int = 96, n_around: int = 24, length: float = 2.0, radius: float = 0.18) -> Mesh:
    """An open straight tube along x (the merge fixture): its rims are boundary creases."""
    x = np.linspace(-length / 2, length / 2, n_along)
    a = np.linspace(0.0, 2 * np.pi, n_around, endpoint=False)
    xx, aa = np.meshgrid(x, a, indexing="ij")
    verts = np.stack([xx, radius * np.cos(aa), radius * np.sin(aa)], axis=-1).reshape(-1, 3)
    ii = np.arange(n_along - 1)[:, None]
    jj = np.arange(n_around)[None, :]
    a00 = ii * n_around + jj
    a10 = (ii + 1) * n_around + jj
    a01 = ii * n_around + (jj + 1) % n_around
    a11 = (ii + 1) * n_around + (jj + 1) % n_around
    faces = np.concatenate(
        [np.stack([a00, a01, a11], -1).reshape(-1, 3), np.stack([a00, a11, a10], -1).reshape(-1, 3)]
    )
    return Mesh(verts, faces)


def bend(vertices: np.ndarray, radius: float) -> np.ndarray:
    """Bend around the z axis so the x axis follows a circle of ``radius`` (a pose edit)."""
    x, y, z = vertices[:, 0], vertices[:, 1], vertices[:, 2]
    phi = x / radius
    r = radius - y
    return np.stack([r * np.sin(phi), radius - r * np.cos(phi), z], axis=1)


def emboss(vertices: np.ndarray, height: float, along: int = 5, around: int = 4) -> np.ndarray:
    """Signed relief on a straight tube along x: a zero-mean bump pattern (a detail edit)."""
    x = vertices[:, 0]
    yz = vertices[:, 1:]
    r = np.linalg.norm(yz, axis=1)
    theta = np.arctan2(yz[:, 1], yz[:, 0])
    span = x.max() - x.min()
    u = (x - x.min()) / span
    window = np.sin(np.pi * u) ** 2
    disp = height * window * np.sin(2 * np.pi * along * u) * np.sin(around * theta)
    out = vertices.copy()
    out[:, 1:] = yz * ((r + disp) / np.maximum(r, 1e-12))[:, None]
    return out
