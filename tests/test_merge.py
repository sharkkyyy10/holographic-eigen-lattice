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


def test_connectivity_mismatch_is_rejected(setup) -> None:  # type: ignore[no-untyped-def]
    base, pose, _, _, _ = setup
    with pytest.raises(ValueError):
        merge.merge(base, pose, Mesh(base.vertices, base.faces[::-1]))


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
