"""Procedural edit pairs with exact intended results, for evaluating three-way mesh merges.

Every edit is a smooth function of position defined in the BASE mesh's principal frame (passed in
explicitly), so it applies to any mesh and composed edits stay consistent: in ``twist(bend(M))`` the
twist is placed with the base frame, not with the frame of the already bent mesh. Pose edits (low frequency, large): bend, twist and a local non-uniform scale.
Detail edits (high frequency, small): a global relief along normals and a local sculpt brush.

Labels are assigned by construction (a generator label, not human judgement):

* ``compatible``: a pose with a detail edit, or two edits on disjoint regions. The intended result
  is the pose applied to the detailed mesh (detail rides the pose), or the union of disjoint edits.
* ``partly``: two edits of the same kind that overlap on part of their regions. The intended result
  is defined only outside the overlap; a merge should flag the overlap.
* ``conflicting``: two different edits of the same kind on the same region (two different bends,
  a bend and a twist, two different reliefs). There is no single intended result; a merge should
  flag it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from hel.mesh import Mesh, vertex_normals

Edit = Callable[[Mesh, "Frame"], np.ndarray]  # (mesh to edit, the BASE mesh's frame)


@dataclass(frozen=True)
class Frame:
    centre: np.ndarray
    axes: np.ndarray  # rows: principal directions, longest first
    extent: np.ndarray  # half-lengths along the axes

    @staticmethod
    def of(mesh: Mesh) -> Frame:
        c = mesh.vertices.mean(axis=0)
        x = mesh.vertices - c
        _, _, vt = np.linalg.svd(x, full_matrices=False)
        local = x @ vt.T
        return Frame(c, vt, np.maximum(np.abs(local).max(axis=0), 1e-9))

    def to_local(self, p: np.ndarray) -> np.ndarray:
        return np.asarray((p - self.centre) @ self.axes.T)

    def to_world(self, q: np.ndarray) -> np.ndarray:
        return np.asarray(q @ self.axes + self.centre)


def _window(t: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Smooth 0..1 weight that is 1 on [lo, hi] (in units of the axis half-length) and fades out."""
    width = 0.25
    a = np.clip((t - (lo - width)) / width, 0, 1)
    b = np.clip(((hi + width) - t) / width, 0, 1)
    w = np.minimum(a, b)
    return np.asarray(w * w * (3 - 2 * w))


def bend(angle_deg: float, lo: float = -1.0, hi: float = 1.0) -> Edit:
    """Bend about the second axis so the longest axis follows an arc of total ``angle_deg`` over [lo, hi]."""

    def edit(mesh: Mesh, fr: Frame) -> np.ndarray:
        q = fr.to_local(mesh.vertices)
        t = q[:, 0] / fr.extent[0]
        span = (hi - lo) * fr.extent[0]
        k = np.radians(angle_deg) / span  # curvature
        if abs(k) < 1e-12:
            return mesh.vertices.copy()
        x0 = 0.5 * (lo + hi) * fr.extent[0]
        s = np.clip(q[:, 0], lo * fr.extent[0], hi * fr.extent[0]) - x0
        phi = k * s
        r = 1.0 / k - q[:, 1]
        bent = q.copy()
        bent[:, 0] = x0 + r * np.sin(phi)
        bent[:, 1] = 1.0 / k - r * np.cos(phi)
        # beyond the bent span, continue straight along the end tangent (rigid ends)
        over = q[:, 0] - np.clip(q[:, 0], lo * fr.extent[0], hi * fr.extent[0])
        bent[:, 0] += over * np.cos(phi)
        bent[:, 1] += over * np.sin(phi)
        del t
        return fr.to_world(bent)

    return edit


def twist(angle_deg: float, lo: float = -1.0, hi: float = 1.0) -> Edit:
    """Rotate cross-sections about the longest axis, linearly from 0 to ``angle_deg`` over [lo, hi]."""

    def edit(mesh: Mesh, fr: Frame) -> np.ndarray:
        q = fr.to_local(mesh.vertices)
        t = np.clip((q[:, 0] / fr.extent[0] - lo) / (hi - lo), 0, 1)
        a = np.radians(angle_deg) * t
        out = q.copy()
        out[:, 1] = np.cos(a) * q[:, 1] - np.sin(a) * q[:, 2]
        out[:, 2] = np.sin(a) * q[:, 1] + np.cos(a) * q[:, 2]
        return fr.to_world(out)

    return edit


def scale(factor: float, lo: float = -0.3, hi: float = 0.3) -> Edit:
    """Swell (factor > 1) or pinch the cross-section over a band of the longest axis."""

    def edit(mesh: Mesh, fr: Frame) -> np.ndarray:
        q = fr.to_local(mesh.vertices)
        w = _window(q[:, 0] / fr.extent[0], lo, hi)
        s = 1.0 + (factor - 1.0) * w
        out = q.copy()
        out[:, 1:] *= s[:, None]
        return fr.to_world(out)

    return edit


def relief(height: float, seed: int, lo: float = -1.2, hi: float = 1.2) -> Edit:
    """Zero-mean relief along normals (sum of a few random plane waves), on a band of the longest axis."""
    gen = np.random.default_rng(seed)
    dirs = gen.normal(size=(4, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    freqs = gen.uniform(60, 90, size=4)  # wavelength 0.07-0.1 of the diagonal: fine detail on ~8k vertices
    phases = gen.uniform(0, 2 * np.pi, size=4)

    def edit(mesh: Mesh, fr: Frame) -> np.ndarray:
        q = fr.to_local(mesh.vertices)
        w = _window(q[:, 0] / fr.extent[0], lo, hi)
        p = mesh.vertices - fr.centre
        pattern = sum(np.sin(f * (p @ d) + ph) for f, d, ph in zip(freqs, dirs, phases, strict=True)) / 2
        return np.asarray(mesh.vertices + (height * w * pattern)[:, None] * vertex_normals(mesh))

    return edit


def brush(height: float, where: float, radius: float = 0.18) -> Edit:
    """A local sculpt: a smooth bump (height > 0) or dent along normals, centred on the surface point
    nearest to ``where`` (a position along the longest axis, in half-lengths)."""

    def edit(mesh: Mesh, fr: Frame) -> np.ndarray:
        q = fr.to_local(mesh.vertices)
        target = np.array([where * fr.extent[0], fr.extent[1] * 0.6, 0.0])
        c = mesh.vertices[np.argmin(np.linalg.norm(q - target, axis=1))]
        r = radius * float(np.linalg.norm(fr.extent))
        d = np.linalg.norm(mesh.vertices - c, axis=1) / r
        w = np.where(d < 1, (1 - d * d) ** 3, 0.0)
        return np.asarray(mesh.vertices + (height * w)[:, None] * vertex_normals(mesh))

    return edit


@dataclass(frozen=True)
class Pair:
    name: str
    label: str  # compatible | partly | conflicting
    kinds: tuple[str, str]  # "pose", "detail" or "mixed" (poses one region, sculpts another)
    a: Edit
    b: Edit
    # intended result from the base mesh and its frame (None for conflicting pairs)
    truth: Edit | None
    # vertices where the truth is defined (None = all); used for partly conflicting pairs
    region: Callable[[Mesh], np.ndarray] | None = None


def _compose(outer: Edit, inner: Edit) -> Edit:
    """Apply ``inner`` then ``outer``, both placed with the same (base) frame."""
    return lambda m, fr: outer(m.with_vertices(inner(m, fr)), fr)


def _outside(lo: float, hi: float) -> Callable[[Mesh], np.ndarray]:
    def region(mesh: Mesh) -> np.ndarray:
        fr = Frame.of(mesh)  # called on the base mesh
        t = fr.to_local(mesh.vertices)[:, 0] / fr.extent[0]
        return np.asarray((t < lo - 0.3) | (t > hi + 0.3))

    return region


def pairs(diag: float = 1.0) -> list[Pair]:
    """The pair catalogue: 13 compatible (2 with mixed roles), 3 partly conflicting, 4 conflicting."""
    h = 0.008 * diag
    out = [
        Pair("bend60+relief", "compatible", ("pose", "detail"), bend(60), relief(h, 1), _compose(bend(60), relief(h, 1))),
        Pair("bend100+relief", "compatible", ("pose", "detail"), bend(100), relief(h, 2), _compose(bend(100), relief(h, 2))),
        Pair("twist90+relief", "compatible", ("pose", "detail"), twist(90), relief(h, 3), _compose(twist(90), relief(h, 3))),
        Pair("scale1.3+relief", "compatible", ("pose", "detail"), scale(1.3), relief(h, 4), _compose(scale(1.3), relief(h, 4))),
        Pair("scale0.75+relief", "compatible", ("pose", "detail"), scale(0.75), relief(h, 5), _compose(scale(0.75), relief(h, 5))),
        Pair("bend60+brush", "compatible", ("pose", "detail"), bend(60), brush(4 * h, 0.5), _compose(bend(60), brush(4 * h, 0.5))),
        Pair("twist60+brush", "compatible", ("pose", "detail"), twist(60), brush(-4 * h, -0.5), _compose(twist(60), brush(-4 * h, -0.5))),
        Pair("bend80+twist45", "compatible", ("pose", "pose"), bend(80, -1, -0.2), twist(45, 0.2, 1),
             _compose(bend(80, -1, -0.2), twist(45, 0.2, 1))),
        Pair("brush+brush far", "compatible", ("detail", "detail"), brush(4 * h, -0.7), brush(-4 * h, 0.7),
             _compose(brush(4 * h, -0.7), brush(-4 * h, 0.7))),
        Pair("relief left+right", "compatible", ("detail", "detail"), relief(h, 6, -1.2, -0.4), relief(h, 7, 0.4, 1.2),
             _compose(relief(h, 6, -1.2, -0.4), relief(h, 7, 0.4, 1.2))),
        Pair("bend+scale apart", "compatible", ("pose", "pose"), bend(70, -1, -0.3), scale(1.25, 0.5, 0.9),
             _compose(bend(70, -1, -0.3), scale(1.25, 0.5, 0.9))),
        # Mixed roles: each side poses one region and sculpts another, so no single global order is right.
        Pair("mixed bend+relief | relief+twist", "compatible", ("mixed", "mixed"),
             _compose(bend(60, -1, -0.2), relief(h, 12, 0.3, 1.2)), _compose(twist(60, 0.2, 1), relief(h, 13, -1.2, -0.3)),
             _compose(bend(60, -1, -0.2), _compose(twist(60, 0.2, 1), _compose(relief(h, 12, 0.3, 1.2), relief(h, 13, -1.2, -0.3))))),
        Pair("mixed twist+brush | brush+bend", "compatible", ("mixed", "mixed"),
             _compose(twist(70, -1, -0.2), brush(4 * h, 0.6)), _compose(bend(70, 0.2, 1), brush(-4 * h, -0.6)),
             _compose(twist(70, -1, -0.2), _compose(bend(70, 0.2, 1), _compose(brush(4 * h, 0.6), brush(-4 * h, -0.6))))),
        Pair("brush+brush overlap", "partly", ("detail", "detail"), brush(4 * h, 0.0), brush(-4 * h, 0.15),
             _compose(brush(4 * h, 0.0), brush(-4 * h, 0.15)), _outside(-0.4, 0.55)),
        Pair("relief overlap", "partly", ("detail", "detail"), relief(h, 8, -1.2, 0.2), relief(h, 9, -0.2, 1.2),
             _compose(relief(h, 8, -1.2, 0.2), relief(h, 9, -0.2, 1.2)), _outside(-0.2, 0.2)),
        Pair("bend+bend overlap", "partly", ("pose", "pose"), bend(60, -1, 0.2), bend(-60, -0.2, 1),
             None, None),
        Pair("bend vs opposite bend", "conflicting", ("pose", "pose"), bend(60), bend(-60), None),
        Pair("bend vs twist", "conflicting", ("pose", "pose"), bend(70), twist(80), None),
        Pair("scale up vs down", "conflicting", ("pose", "pose"), scale(1.3), scale(0.75), None),
        Pair("relief vs relief", "conflicting", ("detail", "detail"), relief(h, 10), relief(h, 11), None),
    ]  # fmt: skip
    return out
