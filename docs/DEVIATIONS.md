# Deviations from the build plan

Everything below differs from `docs/BUILD_PLAN.md`, with the reason.

## Toolkit and site

- **CSP:** the meta tag omits `frame-ancestors`. Browsers ignore that directive in a `<meta>` tag
  and log a console error, which would fail the required zero-console-errors e2e test.
- **MBB validator:** section 13 names `scripts/validate_mbb.py`; the appendix and `check.sh` use
  `scripts/validate_mbb.mjs`. The appendix version is the one shipped.

## Python package

- **Extra module `hel/rng.py`:** the single seeded-randomness helper (`rng(seed)`) the principles
  require.
- **Extra dependency `scikit-image`:** used only for marching cubes when building the procedural
  test meshes (the plan asks for CSG → marching cubes; `trimesh` delegates that to scikit-image).
