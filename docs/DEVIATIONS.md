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

## Codec

- **Codec basis is the combinatorial (graph) Laplacian, not the cotangent one.** The plan asks for a
  cotangent Laplacian *and* for a decoder that rebuilds the basis from connectivity alone; cotangent
  weights need geometry the decoder does not have. The codec uses `D - A`, as Karni & Gotsman did.
  The cotangent Laplacian with lumped mass is implemented (`laplacian.py`) and used where geometry is
  known: band merge and fingerprints.
- **Patch seams and creases are one mechanism.** Seam vertices are coded once and pinned, like crease
  vertices; free vertices are the harmonic extension of the pinned ones plus a Dirichlet eigenbasis
  expansion. This is the constrained least-squares solve of the plan, and it makes every layer
  prefix least-squares optimal.
- **Arithmetic coder lands in P2,** because the connectivity coder needs it.
- **Connectivity module.** `connectivity.py` (not in the plan's file list) holds the breadth-first
  gate-traversal coder with fan prediction.
- **Eigensolves run on one BLAS thread.** With OpenBLAS's default thread count a 1,500-vertex dense
  solve was 12x slower on the development machine (oversubscription).

## Benchmark

- **Budget excludes connectivity.** Connectivity is lossless and identical for every method, so the
  MBB budget is geometry bits per vertex; connectivity bits per vertex are in
  `results/bench_detail.json`.
- **Quality uses surface distance.** `1 - RMS` where RMS is the symmetric (Metro-style) surface
  distance over the bounding-box diagonal, so tangential vertex drift that does not move the surface
  is not counted as error. Per-vertex RMS is also recorded.
- **Method names.** The validator requires a `baseline:` prefix, so the methods are `ours`,
  `baseline:spectral_no_features`, `baseline:quantize_entropy` and `experiment:cacoder`.
- **The quantise baseline predicts.** "Uniform 12-bit quantisation plus arithmetic coding" is run at
  7 to 14 bits with parallelogram prediction (as Draco does), which makes it a stronger baseline.
- **The bracket asset is rotated** by a fixed generic rotation: marching-cubes vertices lie on an
  axis-aligned lattice, and a quantiser grid that lines up with it gets an unrealistic advantage.
