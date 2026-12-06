import itertools

import numpy as np
import pytest

from hel import assets, connectivity
from hel.laplacian import combinatorial, lowest_eigenpairs
from hel.mesh import Mesh, icosphere
from hel.patches import partition, seam_mask
from hel.spectral import build_bases, canonicalize, project, reconstruct


def _canon_faces(f: np.ndarray) -> set[tuple[int, ...]]:
    r = np.argmin(f, axis=1)
    rot = np.stack([np.take_along_axis(f, ((r + k) % 3)[:, None], 1)[:, 0] for k in range(3)], 1)
    return set(map(tuple, rot.tolist()))


def _round_trip(faces: np.ndarray, n: int) -> None:
    payload, order, new_faces = connectivity.encode(faces, n)
    decoded = connectivity.decode(payload, n, len(faces))
    np.testing.assert_array_equal(decoded, new_faces)
    assert sorted(order.tolist()) == list(range(n))
    assert _canon_faces(order[decoded]) == _canon_faces(faces)


@pytest.mark.parametrize("name", assets.NAMES)
def test_connectivity_lossless_on_assets(name: str) -> None:
    m = assets.build(name)
    _round_trip(m.faces, m.n_vertices)
    payload, _, _ = connectivity.encode(m.faces, m.n_vertices)
    assert len(payload) * 8 / m.n_vertices < 3.2


def test_connectivity_lossless_on_awkward_inputs() -> None:
    tet = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])
    two = np.vstack([tet, tet + 4])  # two components
    _round_trip(two, 8)
    flipped = tet.copy()
    flipped[1] = flipped[1, ::-1]  # inconsistent orientation
    _round_trip(flipped, 4)
    fin = np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4]])  # non-manifold edge shared by three faces
    _round_trip(fin, 5)
    g = 6
    idx = np.arange(g * g).reshape(g, g)
    quads = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
    grid = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])  # open mesh with boundary
    _round_trip(grid, g * g)


def test_connectivity_rejects_unreferenced_vertices() -> None:
    with pytest.raises(ValueError):
        connectivity.encode(np.array([[0, 1, 2]]), 4)


def test_corrupt_connectivity_is_an_error_not_a_hang() -> None:
    m = icosphere(2)
    payload, _, _ = connectivity.encode(m.faces, m.n_vertices)
    bad = bytes(b ^ 0x5A for b in payload)
    with pytest.raises(ValueError):
        connectivity.decode(bad, m.n_vertices, m.n_faces)


def test_two_eigensolves_give_identical_canonical_bases() -> None:
    m = icosphere(3)  # icosahedral symmetry: many degenerate clusters
    lap = combinatorial(m.faces, m.n_vertices)
    w_all, _ = lowest_eigenpairs(lap, None, 60)
    gaps = np.flatnonzero(np.diff(w_all) > 1e-6)
    k = int(gaps[gaps >= 20][0]) + 1  # stop at a cluster boundary
    w1, p1 = lowest_eigenpairs(lap, None, k)  # Lanczos (shift-invert)
    from scipy.linalg import eigh

    w2, p2 = eigh(lap.toarray(), subset_by_index=[0, k - 1])  # dense, different algorithm
    c1, c2 = canonicalize(w1, p1), canonicalize(w2, p2)
    np.testing.assert_allclose(c1, c2, atol=1e-6)
    a, b = canonicalize(w1, p1), canonicalize(w1, p1 @ np.diag(np.where(np.arange(k) % 2, -1.0, 1.0)))
    np.testing.assert_array_equal(a, b)


@pytest.fixture(scope="module")
def creature_setup() -> tuple[Mesh, np.ndarray, np.ndarray, list]:  # type: ignore[type-arg]
    m0 = assets.creature()
    _, order, faces = connectivity.encode(m0.faces, m0.n_vertices)
    m = Mesh(m0.vertices[order], faces)
    labels = partition(m.faces, m.n_vertices)
    pinned = seam_mask(m.faces, labels, m.n_vertices)
    return m, labels, pinned, build_bases(m.faces, labels, pinned)


def test_full_basis_reconstructs_exactly(creature_setup) -> None:  # type: ignore[no-untyped-def]
    m, _, pinned, bases = creature_setup
    assert sum(b.size for b in bases) + pinned.sum() == m.n_vertices
    coeffs = project(bases, m.vertices, m.vertices)
    np.testing.assert_allclose(reconstruct(bases, coeffs, m.vertices, pinned), m.vertices, atol=1e-9)


def test_error_falls_monotonically_with_bands(creature_setup) -> None:  # type: ignore[no-untyped-def]
    m, _, pinned, bases = creature_setup
    coeffs = project(bases, m.vertices, m.vertices)
    errs = [
        float(np.sqrt(np.mean((reconstruct(bases, coeffs, m.vertices, pinned, k) - m.vertices) ** 2)))
        for k in (1, 8, 16, 32, 64, 128, 512, None)
    ]
    assert all(b <= a + 1e-12 for a, b in itertools.pairwise(errs))
    assert errs[-1] < 1e-9 < errs[0]


def test_bases_are_orthonormal_and_ordered(creature_setup) -> None:  # type: ignore[no-untyped-def]
    _, _, _, bases = creature_setup
    b = bases[0]
    np.testing.assert_allclose(b.phi.T @ b.phi, np.eye(b.size), atol=1e-8)
    assert np.all(np.diff(b.eigenvalues) >= -1e-12)


def test_decoder_side_rebuild_is_bit_identical(creature_setup) -> None:  # type: ignore[no-untyped-def]
    m, _, pinned, bases = creature_setup
    again = build_bases(m.faces, partition(m.faces, m.n_vertices), pinned)
    for a, b in zip(bases, again, strict=True):
        np.testing.assert_array_equal(a.phi, b.phi)
        np.testing.assert_array_equal(a.harmonic, b.harmonic)


def test_regular_meshes_cost_under_one_bit_per_vertex() -> None:
    for m in (assets.knot(), assets.bracket()):
        payload, _, _ = connectivity.encode(m.faces, m.n_vertices)
        assert len(payload) * 8 / m.n_vertices < 1.0
