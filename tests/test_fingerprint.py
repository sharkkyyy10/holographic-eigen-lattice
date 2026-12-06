import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from hel import assets
from hel import fingerprint as fp
from hel.cli import app
from hel.mesh import Mesh


@pytest.fixture(scope="module")
def prints() -> dict[str, np.ndarray]:
    return {name: fp.spectrum(mesh) for name, _, mesh in fp.library()}


def test_invariant_under_rigid_motion_and_scale(prints: dict[str, np.ndarray]) -> None:
    c = assets.creature()
    rot = assets._rotation(0.3, 1.1, -0.4)
    moved = Mesh(c.vertices @ rot.T * 2.5 + np.array([1.0, -2.0, 0.5]), c.faces)
    assert fp.distance(prints["creature"], fp.spectrum(moved)) < 1e-9


@pytest.mark.parametrize("name", ["creature", "bracket", "knot"])
def test_invariant_under_remeshing(prints: dict[str, np.ndarray], name: str) -> None:
    d_remesh = fp.distance(prints[name], prints[f"{name}_remeshed"])
    others = [fp.distance(prints[name], prints[o]) for o in ("creature", "bracket", "knot") if o != name]
    assert d_remesh < 0.01
    assert d_remesh < 0.1 * min(others)


def test_bracket_and_knot_are_each_others_least_similar(prints: dict[str, np.ndarray]) -> None:
    fixtures = ["creature", "bracket", "knot"]

    def farthest(name: str) -> str:
        return max((o for o in fixtures if o != name), key=lambda o: fp.distance(prints[name], prints[o]))

    assert farthest("bracket") == "knot"
    assert farthest("knot") == "bracket"


def test_fingerprint_shape_and_rank(prints: dict[str, np.ndarray]) -> None:
    assert all(len(v) == fp.SIZE and np.all(np.diff(v) >= -1e-9) for v in prints.values())
    lib = [fp.Fingerprint(n, v) for n, v in prints.items()]
    ranked = fp.rank(lib[0], lib)
    assert ranked[0] == (lib[0].name, 0.0)
    assert ranked[1][0] == f"{lib[0].name}_remeshed"


def test_committed_site_fingerprints_match(prints: dict[str, np.ndarray]) -> None:
    root = Path(__file__).resolve().parents[1]
    doc = json.loads((root / "site" / "public" / "data" / "fingerprints.json").read_text())
    for shape in doc["shapes"]:
        np.testing.assert_allclose(shape["spectrum"], prints[shape["name"]], rtol=1e-5)


def test_cli_similar() -> None:
    r = CliRunner().invoke(app, ["similar", "knot"])
    assert r.exit_code == 0, r.stdout
    lines = r.stdout.strip().splitlines()
    assert "knot" in lines[0] and "knot_remeshed" in lines[1]
