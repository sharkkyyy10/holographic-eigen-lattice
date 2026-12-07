import json
from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from hel import __version__
from hel.bench import bootstrap_ci
from hel.cli import app
from hel.rng import rng


def test_rng_is_deterministic() -> None:
    assert rng(7).random() == rng(7).random()
    assert rng(7).random() != rng(8).random()


def test_bootstrap_ci_brackets_mean() -> None:
    values = rng(0).normal(0.5, 0.1, size=50)
    lo, hi = bootstrap_ci(values, seed=1)
    assert lo <= values.mean() <= hi
    assert bootstrap_ci(values, seed=1) == (lo, hi)


def test_cli_version() -> None:
    result = CliRunner().invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == __version__


def test_bench_requires_one_mode(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["bench", "--out", str(tmp_path / "m.json")])
    assert result.exit_code != 0


def test_committed_results_match_site_copy() -> None:
    root = Path(__file__).resolve().parents[1]
    a = json.loads((root / "results" / "mbb.json").read_text())
    b = json.loads((root / "site" / "public" / "data" / "mbb.json").read_text())
    assert a == b
    assert np.isfinite([p["quality"] for r in a["runs"] for p in r["points"]]).all()


def test_cli_assets_writes_three_meshes(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["assets", "--out", str(tmp_path)])
    assert result.exit_code == 0, result.stdout
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bracket.ply", "creature.ply", "knot.ply"]


def test_committed_detail_matches_site_copy() -> None:
    root = Path(__file__).resolve().parents[1]
    a = json.loads((root / "results" / "bench_detail.json").read_text())
    b = json.loads((root / "site" / "public" / "data" / "bench_detail.json").read_text())
    assert a == b
