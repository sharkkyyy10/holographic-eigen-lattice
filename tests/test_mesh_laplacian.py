from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from hel import assets
from hel.laplacian import combinatorial, cotangent, lowest_eigenpairs
from hel.mesh import Mesh, clean, edges, icosphere, load, save, signed_volume
from hel.patches import partition, patch_vertices, seam_mask


@pytest.fixture(scope="module")
def sphere() -> Mesh:
    return icosphere(3)


def test_icosphere_is_closed_and_outward(sphere: Mesh) -> None:
    chi = sphere.n_vertices - len(edges(sphere.faces)) + sphere.n_faces
    assert chi == 2
    assert signed_volume(sphere) > 0


def test_ply_round_trip_keeps_order(tmp_path: Path, sphere: Mesh) -> None:
    save(sphere, tmp_path / "s.ply")
    back = load(tmp_path / "s.ply")
    np.testing.assert_array_equal(back.faces, sphere.faces)
    np.testing.assert_allclose(back.vertices, sphere.vertices, atol=1e-6)


def test_clean_merges_duplicates_and_drops_degenerates() -> None:
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [5, 5, 5]], dtype=float)
    f = np.array([[0, 1, 2], [0, 3, 2], [0, 1, 3]])
    m = clean(Mesh(v, f))
    assert m.n_vertices == 3
    assert m.n_faces == 1


@pytest.mark.parametrize("which", ["cotangent", "combinatorial"])
def test_laplacian_symmetric_with_constant_kernel(sphere: Mesh, which: str) -> None:
    lap = cotangent(sphere)[0] if which == "cotangent" else combinatorial(sphere.faces, sphere.n_vertices)
    assert abs(lap - lap.T).max() < 1e-12
    np.testing.assert_allclose(lap @ np.ones(sphere.n_vertices), 0.0, atol=1e-10)
    x = np.random.default_rng(0).normal(size=sphere.n_vertices)
    assert x @ (lap @ x) >= -1e-9


def test_sphere_spectrum_follows_l_l_plus_1(sphere: Mesh) -> None:
    lap, mass = cotangent(sphere)
    w, phi = lowest_eigenpairs(lap, mass, 16)
    expected = np.array([0] + [2] * 3 + [6] * 5 + [12] * 7, dtype=float)
    assert abs(w[0]) < 1e-8
    np.testing.assert_allclose(w[1:], expected[1:], rtol=0.03)
    gram = phi.T @ (mass @ phi)
    np.testing.assert_allclose(gram, np.eye(16), atol=1e-8)


def test_mass_sums_to_area(sphere: Mesh) -> None:
    _, mass = cotangent(sphere)
    assert abs(mass.diagonal().sum() - 4 * np.pi) < 0.05 * 4 * np.pi


def test_sparse_and_dense_paths_agree() -> None:
    s = icosphere(4)
    lap, mass = cotangent(s)
    w_sparse, _ = lowest_eigenpairs(lap, mass, 10)
    from scipy.linalg import eigh

    w_dense = eigh(lap.toarray(), mass.toarray(), eigvals_only=True, subset_by_index=[0, 9])
    np.testing.assert_allclose(w_sparse, w_dense, atol=1e-7)
    assert sp.issparse(lap)


@pytest.mark.parametrize("name", assets.NAMES)
def test_assets_are_closed_oriented_meshes(name: str) -> None:
    m = assets.build(name)
    assert 4000 < m.n_vertices < 12000
    assert signed_volume(m) > 0
    # Closed two-manifold: every edge has exactly two faces.
    he = np.sort(np.concatenate([m.faces[:, [0, 1]], m.faces[:, [1, 2]], m.faces[:, [2, 0]]]), axis=1)
    _, counts = np.unique(he, axis=0, return_counts=True)
    assert (counts == 2).all()


def test_assets_are_deterministic() -> None:
    a, b = assets.creature(), assets.creature()
    np.testing.assert_array_equal(a.vertices, b.vertices)


def test_partition_is_balanced_connected_and_deterministic() -> None:
    m = assets.bracket()
    labels = partition(m.faces, m.n_vertices)
    np.testing.assert_array_equal(labels, partition(m.faces, m.n_vertices))
    n_patches = labels.max() + 1
    assert n_patches == round(m.n_vertices / 1500)
    sizes = [len(patch_vertices(m.faces, labels, p)) for p in range(n_patches)]
    assert max(sizes) < 2 * 1500
    seams = seam_mask(m.faces, labels, m.n_vertices)
    assert 0 < seams.sum() < 0.15 * m.n_vertices
    from scipy.sparse.csgraph import connected_components

    from hel.mesh import face_adjacency

    pairs = face_adjacency(m.faces)
    for p in range(n_patches):
        idx = np.flatnonzero(labels == p)
        pos = {int(f): i for i, f in enumerate(idx)}
        sub = [(pos[a], pos[b]) for a, b in pairs if a in pos and b in pos]
        g = sp.coo_matrix((np.ones(len(sub)), tuple(np.array(sub).T)), shape=(len(idx), len(idx)))
        assert connected_components(g, directed=False)[0] == 1


def test_single_patch_for_small_mesh(sphere: Mesh) -> None:
    labels = partition(sphere.faces, sphere.n_vertices)
    assert (labels == 0).all()
    assert not seam_mask(sphere.faces, labels, sphere.n_vertices).any()
