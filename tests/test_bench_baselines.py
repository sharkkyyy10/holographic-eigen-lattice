import dataclasses
import time

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from hel import assets, baselines, bench, cacoder, connectivity, container
from hel.mesh import Mesh


@given(st.lists(st.integers(-(10**6), 10**6), max_size=300), st.integers(1, 4))
@settings(max_examples=80, deadline=None)
def test_cellular_automaton_is_reversible(values: list[int], rounds: int) -> None:
    x = np.array(values, dtype=np.int64)
    np.testing.assert_array_equal(cacoder.inverse(cacoder.forward(x, rounds), rounds), x)


def test_cacoder_container_decodes_to_the_same_mesh() -> None:
    prep = container.prepare(assets.knot(n_along=120, n_around=16), container.Settings(patch_target=600))
    ca = dataclasses.replace(
        prep, settings=dataclasses.replace(prep.settings, residual_coder=container.CODER_CA)
    )
    a = container.decode(container.encode_prepared(prep).data)
    b = container.decode(container.encode_prepared(ca).data)
    np.testing.assert_allclose(a.mesh.vertices, b.mesh.vertices, rtol=0, atol=1e-12)


def test_quantize_entropy_baseline_round_trip_and_bound() -> None:
    m0 = assets.knot(n_along=120, n_around=16)
    _, order, faces = connectivity.encode(m0.faces, m0.n_vertices)
    m = Mesh(m0.vertices[order], faces)
    for bits in (8, 12):
        res = baselines.encode(m.vertices, m.faces, bits)
        lo, step = baselines._grid(m.vertices, bits)
        back = baselines.decode(res.data, m.faces, m.n_vertices, lo, step)
        np.testing.assert_allclose(back, res.positions, rtol=0, atol=1e-12)
        assert np.abs(back - m.vertices).max() <= 0.5 * step + 1e-12
    assert baselines.encode(m.vertices, m.faces, 12).bits > baselines.encode(m.vertices, m.faces, 8).bits


def test_quick_bench_is_fast_and_well_formed() -> None:
    t0 = time.perf_counter()
    doc, detail = bench.run(quick=True)
    assert time.perf_counter() - t0 < 120
    methods = [r["method"] for r in doc["runs"]]
    assert methods == list(bench.METHODS)
    for run in doc["runs"]:
        budgets = [p["budget"] for p in run["points"]]
        assert budgets == sorted(budgets) and len(set(budgets)) == len(budgets)
        for p in run["points"]:
            assert p["ci_low"] <= p["quality"] <= p["ci_high"]
    ours = [r for r in detail["rows"] if r["method"] == "ours"]
    for row in ours:
        errs = [layer["rms_pct"] for layer in row["progressive"]]
        assert errs[0] > errs[-1]


def test_fixture_tube_is_smooth_so_coefficients_exist() -> None:
    prep = container.prepare(assets.knot(n_along=120, n_around=16), container.Settings(patch_target=600))
    assert prep.feat.sum() == 0
    assert sum(b.size for b in prep.bases) > 0.5 * prep.mesh.n_vertices
