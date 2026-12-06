import numpy as np
import pytest

from hel import assets, connectivity
from hel.coder import Decoder, Encoder
from hel.features import crease_edges, curves, decode_mask, encode_mask, feature_mask
from hel.mesh import Mesh, adjacency, icosphere
from hel.patches import partition, seam_mask
from hel.quantize import Grid, decode_pinned, encode_pinned, snap, unsnap
from hel.spectral import build_bases, project, reconstruct


def _cube(n: int = 6) -> Mesh:
    """Subdivided cube: 6 grids of n x n quads, welded."""
    t = np.linspace(-1, 1, n + 1)
    verts, faces = [], []
    for axis in range(3):
        for sign in (-1.0, 1.0):
            u, v = np.meshgrid(t, t, indexing="ij")
            p = np.zeros((n + 1, n + 1, 3))
            p[..., axis] = sign
            p[..., (axis + 1) % 3] = u
            p[..., (axis + 2) % 3] = v
            base = len(verts) * 0 + sum(len(x) for x in verts)
            verts.append(p.reshape(-1, 3))
            idx = base + np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
            q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
            tri = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
            faces.append(tri if sign > 0 else tri[:, ::-1])
    from hel.mesh import clean

    return clean(Mesh(np.concatenate(verts), np.concatenate(faces)))


def test_cube_creases_are_its_twelve_edges() -> None:
    cube = _cube(6)
    edges = crease_edges(cube)
    assert len(edges) == 12 * 6
    mask = feature_mask(cube)
    on_edge = np.isclose(np.abs(cube.vertices), 1.0).sum(axis=1) >= 2
    np.testing.assert_array_equal(mask, on_edge)
    lines = curves(edges)
    assert sum(len(c) - 1 for c in lines) == len(edges)


def test_smooth_sphere_has_no_creases() -> None:
    assert not feature_mask(icosphere(3)).any()


@pytest.fixture(scope="module")
def bracket() -> tuple[Mesh, np.ndarray, np.ndarray]:
    m0 = assets.bracket()
    _, order, faces = connectivity.encode(m0.faces, m0.n_vertices)
    m = Mesh(m0.vertices[order], faces)
    labels = partition(m.faces, m.n_vertices)
    return m, labels, feature_mask(m)


def test_mask_and_pinned_positions_round_trip(bracket) -> None:  # type: ignore[no-untyped-def]
    m, labels, feat = bracket
    pinned = feat | seam_mask(m.faces, labels, m.n_vertices)
    ids = np.flatnonzero(pinned)
    grid = Grid.of(m.vertices)
    step = 1 / 2048
    q = snap(m.vertices[ids], grid, step)
    enc = Encoder()
    encode_mask(enc, feat, m.faces)
    encode_pinned(enc, q, ids, m.faces, m.n_vertices)
    dec = Decoder(enc.finish())
    np.testing.assert_array_equal(decode_mask(dec, m.faces, m.n_vertices), feat)
    back = decode_pinned(dec, ids, m.faces, m.n_vertices)
    np.testing.assert_array_equal(back, q)
    # Sharp-edge vertices come back within half a quantisation step per coordinate.
    err = np.abs(unsnap(back, grid, step) - m.vertices[ids])
    assert err.max() <= 0.5 * step * grid.unit + 1e-12


def _max_near_crease(m: Mesh, labels: np.ndarray, feat: np.ndarray, use: bool, bands: int) -> float:
    pinned = seam_mask(m.faces, labels, m.n_vertices) | (feat if use else False)
    bases = build_bases(m.faces, labels, pinned)
    coeffs = project(bases, m.vertices, m.vertices)
    rec = reconstruct(bases, coeffs, m.vertices, pinned, bands)
    adj = adjacency(m.faces, m.n_vertices)
    ring = feat | (adj @ feat.astype(float) > 0)
    ring = ring | (adj @ ring.astype(float) > 0)
    return float(np.linalg.norm(rec - m.vertices, axis=1)[ring].max())


@pytest.mark.parametrize("bands", [16, 64])
def test_features_reduce_ringing_near_creases(bracket, bands: int) -> None:  # type: ignore[no-untyped-def]
    m, labels, feat = bracket
    assert feat.sum() > 0.05 * m.n_vertices
    plain = _max_near_crease(m, labels, feat, use=False, bands=bands)
    sharp = _max_near_crease(m, labels, feat, use=True, bands=bands)
    assert sharp < 0.8 * plain
