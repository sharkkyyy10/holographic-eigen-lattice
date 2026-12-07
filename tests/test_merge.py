from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from hel import assets, merge
from hel.bands import low_band
from hel.cli import app
from hel.mesh import Mesh, save


@pytest.fixture(scope="module")
def setup() -> tuple[Mesh, Mesh, Mesh, np.ndarray, object]:
    base = assets.tube()
    d = base.diagonal()
    pose = base.with_vertices(assets.bend(base.vertices, 1.2))
    sculpt = base.with_vertices(assets.emboss(base.vertices, 0.02 * d))
    truth = assets.bend(assets.emboss(base.vertices, 0.02 * d), 1.2)
    return base, pose, sculpt, truth, low_band(base)


def _rms(a: np.ndarray, b: np.ndarray, diag: float) -> float:
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1)))) / diag


def test_pose_and_sculpt_merge_without_conflict(setup) -> None:  # type: ignore[no-untyped-def]
    base, pose, sculpt, truth, band = setup
    res = merge.merge(base, pose, sculpt, band=band)
    assert res.conflicts == []
    assert _rms(res.mesh.vertices, truth, base.diagonal()) < 0.005
    sources = {(d.band, d.source) for d in res.decisions}
    assert ("low", "ours") in sources and ("high", "theirs") in sources
    # Detail rides the pose: better than adding the two vertex deltas.
    naive = pose.vertices + sculpt.vertices - base.vertices
    assert _rms(res.mesh.vertices, truth, base.diagonal()) < _rms(naive, truth, base.diagonal())


def test_same_band_on_both_sides_conflicts(setup) -> None:  # type: ignore[no-untyped-def]
    base, pose, _, _, band = setup
    other = base.with_vertices(assets.bend(base.vertices, -1.5))
    res = merge.merge(base, pose, other, band=band)
    assert res.conflicts
    assert {c.band for c in res.conflicts} == {"low"}


def test_identical_changes_do_not_conflict(setup) -> None:  # type: ignore[no-untyped-def]
    base, pose, _, _, band = setup
    res = merge.merge(base, pose, pose, band=band)
    assert res.conflicts == []
    assert _rms(res.mesh.vertices, pose.vertices, base.diagonal()) < 1e-3


def test_merge_is_symmetric(setup) -> None:  # type: ignore[no-untyped-def]
    base, pose, sculpt, _, band = setup
    a = merge.merge(base, pose, sculpt, band=band)
    b = merge.merge(base, sculpt, pose, band=band)
    np.testing.assert_allclose(a.mesh.vertices, b.mesh.vertices, rtol=0, atol=1e-12)


def test_band_round_trip_is_exact(setup) -> None:  # type: ignore[no-untyped-def]
    _, pose, _, _, band = setup
    s, d = band.decompose(pose.vertices)
    np.testing.assert_allclose(band.compose(s, d), pose.vertices, rtol=0, atol=1e-10)


def test_remeshed_sculpt_is_resampled_and_merged(setup) -> None:  # type: ignore[no-untyped-def]
    base, pose, _, truth, band = setup
    fine = assets.tube(n_along=150, n_around=36)
    sculpt_fine = fine.with_vertices(assets.emboss(fine.vertices, 0.02 * base.diagonal()))
    res = merge.merge(base, pose, sculpt_fine, band=band)
    assert "theirs" in res.resampled and res.resampled["theirs"] < merge.MAX_RESAMPLE_ERROR
    assert res.conflicts == []
    assert _rms(res.mesh.vertices, truth, base.diagonal()) < 0.005


def test_unrelated_connectivity_is_refused(setup) -> None:  # type: ignore[no-untyped-def]
    base, pose, _, _, band = setup
    with pytest.raises(ValueError, match="cannot be resampled"):
        merge.merge(base, pose, assets.knot(n_along=120, n_around=16), band=band)


def test_creature_pose_and_sculpt_merge(setup) -> None:  # type: ignore[no-untyped-def]
    from hel.mesh import vertex_normals

    base = assets.creature()
    d = base.diagonal()

    def sculpt(m: Mesh) -> np.ndarray:
        v = m.vertices
        pattern = np.sin(9 * v[:, 0]) * np.sin(11 * v[:, 1] + 0.5) * np.sin(13 * v[:, 2] + 0.3)
        return np.asarray(v + 0.01 * d * pattern[:, None] * vertex_normals(m))

    pose = base.with_vertices(assets.bend(base.vertices, 1.6))
    carved = base.with_vertices(sculpt(base))
    truth = assets.bend(sculpt(base), 1.6)
    res = merge.merge(base, pose, carved)
    naive = pose.vertices + carved.vertices - base.vertices
    assert _rms(res.mesh.vertices, truth, d) < 0.005
    assert _rms(res.mesh.vertices, truth, d) < _rms(naive, truth, d)
    # Leaks between bands are merged, not flagged: at most a few patches disagree substantially.
    assert len(res.conflicts) <= 0.1 * len(res.decisions)


def test_prefer_picks_the_conflict_winner(setup) -> None:  # type: ignore[no-untyped-def]
    base, pose, _, _, band = setup
    other = base.with_vertices(assets.bend(base.vertices, -1.5))
    a = merge.merge(base, pose, other, band=band, prefer="ours")
    b = merge.merge(base, pose, other, band=band, prefer="theirs")
    d = base.diagonal()
    assert _rms(a.mesh.vertices, pose.vertices, d) < _rms(a.mesh.vertices, other.vertices, d)
    assert _rms(b.mesh.vertices, other.vertices, d) < _rms(b.mesh.vertices, pose.vertices, d)
    with pytest.raises(ValueError):
        merge.merge(base, pose, other, band=band, prefer="neither")


def test_cli_merge_exit_codes(tmp_path: Path, setup) -> None:  # type: ignore[no-untyped-def]
    base, pose, sculpt, _, _ = setup
    for name, m in (
        ("b", base),
        ("o", pose),
        ("t", sculpt),
        ("c", base.with_vertices(assets.bend(base.vertices, -1.5))),
    ):
        save(m, tmp_path / f"{name}.ply")
    run = CliRunner().invoke
    p = str(tmp_path)
    r = run(
        app,
        ["merge", f"{p}/b.ply", f"{p}/o.ply", f"{p}/t.ply", "--out", f"{p}/m.ply", "--report", f"{p}/r.json"],
    )
    assert r.exit_code == 0, r.stdout
    assert (tmp_path / "r.json").exists()
    r = run(app, ["merge", f"{p}/b.ply", f"{p}/o.ply", f"{p}/c.ply", "--out", f"{p}/m2.ply"])
    assert r.exit_code == 1
    assert "conflict" in r.stdout
