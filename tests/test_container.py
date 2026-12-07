import itertools
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from hel import container, metrics
from hel.cli import app
from hel.mesh import Mesh, icosphere, save
from hel.quantize import band_steps


@pytest.fixture(scope="module")
def knot_prep() -> container.Prepared:
    from hel import assets

    return container.prepare(assets.knot(n_along=180, n_around=12), container.Settings(patch_target=700))


def _vertex_err(a: Mesh, b: Mesh) -> np.ndarray:
    return np.asarray(np.linalg.norm(a.vertices - b.vertices, axis=1))


def test_full_layers_reconstruct_within_quantisation_bound(knot_prep: container.Prepared) -> None:
    step = 1 / 512
    enc = container.encode_prepared(knot_prep, step=step)
    dec = container.decode(enc.data)  # rebuilds every basis from the stream alone
    unit = knot_prep.grid.unit
    pin = dec.pinned_mask
    assert pin.any()
    pinned_err = np.abs(dec.mesh.vertices[pin] - enc.mesh.vertices[pin])
    assert pinned_err.max() <= 0.5 * step * unit + 1e-12
    for b in knot_prep.bases:
        steps = band_steps(b.size, step, unit, knot_prep.settings.slope)
        bound = np.sqrt(np.sum(3 * (steps / 2) ** 2))
        err = np.linalg.norm(dec.mesh.vertices[b.free] - enc.mesh.vertices[b.free])
        assert err <= bound + 1e-9


def test_decoder_without_encoder_state_matches(knot_prep: container.Prepared) -> None:
    enc = container.encode_prepared(knot_prep, step=1 / 1024)
    fresh = container.decode(enc.data)
    reused = container.decode(enc.data, reuse=knot_prep)
    np.testing.assert_allclose(fresh.mesh.vertices, reused.mesh.vertices, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(fresh.mesh.faces, knot_prep.mesh.faces)


def test_prefix_decoding_error_falls_monotonically(knot_prep: container.Prepared) -> None:
    enc = container.encode_prepared(knot_prep, step=1 / 2048)
    total = container.decode(enc.data, reuse=knot_prep).layers_total
    assert total == 6
    errs = []
    for layers in range(1, total + 1):
        dec = container.decode(enc.data, layers, reuse=knot_prep)
        assert dec.layers_used == layers
        errs.append(float(np.sqrt(np.mean(_vertex_err(dec.mesh, enc.mesh) ** 2))))
    assert all(b < a for a, b in itertools.pairwise(errs))
    sizes = [enc.geometry_bits(i) for i in range(1, total + 1)]
    assert all(b > a for a, b in itertools.pairwise(sizes))


def test_rate_control_hits_budget(knot_prep: container.Prepared) -> None:
    n = knot_prep.mesh.n_vertices
    for target in (2.0, 6.0):
        enc = container.encode_at_rate(knot_prep, target, iterations=10)
        assert 0.85 * target <= enc.geometry_bits() / n <= target


def test_single_patch_mesh_without_pins_round_trips() -> None:
    sphere = icosphere(3)
    enc = container.encode(sphere, container.Settings(step=1 / 4096))
    dec = container.decode(enc.data)
    assert not dec.pinned_mask.any()
    assert np.sqrt(np.mean(_vertex_err(dec.mesh, enc.mesh) ** 2)) < 1e-3 * sphere.diagonal()


@pytest.mark.parametrize("cut", [3, 20, 60])
def test_corrupt_or_truncated_containers_raise(knot_prep: container.Prepared, cut: int) -> None:
    data = container.encode_prepared(knot_prep).data
    with pytest.raises(ValueError):
        container.decode(data[:cut])
    with pytest.raises(ValueError):
        container.decode(b"NOPE" + data[4:])


def test_metrics_zero_for_identical_and_scale_with_offset() -> None:
    s = icosphere(3)
    rep = metrics.compare(s, s, samples=2000)
    assert rep.rms_pct < 1e-9 and rep.hausdorff_pct < 1e-9
    moved = Mesh(s.vertices * 1.01, s.faces)
    rep = metrics.compare(s, moved, samples=2000)
    expected = 0.01 / s.diagonal() * 100
    assert abs(rep.hausdorff_pct - expected) < 0.1 * expected
    assert rep.vertex_rms_pct is not None and abs(rep.vertex_rms_pct - expected) < 1e-6


def test_point_to_triangle_matches_brute_force() -> None:
    gen = np.random.default_rng(3)
    a, b, c = (gen.normal(size=(500, 3)) for _ in range(3))
    p = gen.normal(size=(500, 3)) * 2
    q = metrics.closest_on_triangles(p, a, b, c)
    # Brute force over a dense barycentric grid can only be farther than the exact answer.
    u, v = np.meshgrid(np.linspace(0, 1, 60), np.linspace(0, 1, 60))
    keep = (u + v) <= 1
    u, v = u[keep], v[keep]
    grid = a[:, None] + (b - a)[:, None] * u[None, :, None] + (c - a)[:, None] * v[None, :, None]
    brute = np.linalg.norm(grid - p[:, None], axis=2).min(axis=1)
    exact = np.linalg.norm(p - q, axis=1)
    assert np.all(exact <= brute + 1e-9)
    assert np.all(brute - exact < 0.05 * np.linalg.norm(b - a, axis=1) + 0.05 * np.linalg.norm(c - a, axis=1))


def test_cli_encode_decode_metrics(tmp_path: Path) -> None:
    src = tmp_path / "s.ply"
    save(icosphere(3), src)
    run = CliRunner().invoke
    r = run(
        app,
        ["encode", str(src), "--bits-per-vertex", "6", "--features", "on", "--out", str(tmp_path / "s.hel")],
    )
    assert r.exit_code == 0, r.stdout
    r = run(app, ["decode", str(tmp_path / "s.hel"), "--layers", "all", "--out", str(tmp_path / "r.ply")])
    assert r.exit_code == 0, r.stdout
    r = run(app, ["metrics", str(src), str(tmp_path / "r.ply")])
    assert r.exit_code == 0 and "hausdorff" in r.stdout


def test_file_bits_account_for_every_byte(knot_prep: container.Prepared) -> None:
    enc = container.encode_prepared(knot_prep)
    assert enc.file_bits() == len(enc.data) * 8
    assert enc.file_bits(1) < enc.file_bits(3) < enc.file_bits()


def test_damaged_block_is_reported(knot_prep: container.Prepared) -> None:
    data = bytearray(container.encode_prepared(knot_prep).data)
    data[-5] ^= 0x01  # inside the last layer's payload
    with pytest.raises(ValueError, match="checksum"):
        container.decode(bytes(data))


def test_decoder_basis_mismatch_is_reported(
    knot_prep: container.Prepared, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hel import spectral

    data = container.encode_prepared(knot_prep).data
    real = spectral.patch_basis

    def flipped(*args, **kwargs):  # type: ignore[no-untyped-def]
        b = real(*args, **kwargs)
        phi = b.phi.copy()
        phi[:, 3] *= -1.0  # what a sign tie resolved differently on another machine would do
        return spectral.PatchBasis(b.free, b.pinned, b.eigenvalues, phi, b.harmonic)

    monkeypatch.setattr(spectral, "patch_basis", flipped)
    with pytest.raises(ValueError, match="differs from the encoder"):
        container.decode(data)


def test_relax_prepass_keeps_the_surface_and_saves_bits() -> None:
    from hel import assets, metrics

    raw = assets._contour(assets.creature_field, -1.0, 1.0, 56, project=2, relax=0)
    plain = container.prepare(raw, container.Settings())
    relaxed = container.prepare(raw, container.Settings(relax=4))
    np.testing.assert_array_equal(relaxed.original.vertices, plain.original.vertices)
    moved = metrics.compare(relaxed.original, relaxed.mesh, samples=4000)
    assert moved.rms_pct < 0.05  # vertices slide along the surface; the surface barely moves
    assert moved.vertex_rms_pct is not None and moved.vertex_rms_pct > moved.rms_pct
    a = container.encode_prepared(plain, step=1 / 512)
    b = container.encode_prepared(relaxed, step=1 / 512)
    assert b.file_bits() < 0.85 * a.file_bits()
