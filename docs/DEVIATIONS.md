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

## Band merge and moonshot

- **Merge needs shared connectivity.** `hel merge` requires base, ours and theirs to have the same
  faces (the matched case); unmatched meshes are refused with an error.
- **Merge thresholds and patch size.** Patches of about 600 vertices (smaller than the codec's 1,500,
  so the band map is finer); change threshold 0.2% of the diagonal (RMS per patch); low band = the
  first 48 cotangent eigenvectors.
- **Moonshot flag defaults to on.** Its acceptance checks pass on this machine, so `MOONSHOT` defaults
  to `1` for the site build and the CLI; `MOONSHOT=0` hides it. Its tests always run.
- **Synthesis.** The chord is computed with plain arithmetic (so the PCM hash is reproducible and
  testable in Node) and then played through an `OfflineAudioContext`; the WAV download is a `blob:`
  link, which the page's CSP does not need to allow because it is a navigation, not a fetch.
- **Frequency mapping.** Partials sit at frequencies proportional to the square root of each
  eigenvalue (a drum's law), anchored so a round sphere's first mode is 110 Hz, rather than a purely
  logarithmic spacing; the spacing then follows the spectrum itself.

## Toolkit fixes (proven by failing deploys)

- **`scripts/deploy.sh` accepts HTTP 202 for asset buckets.** Cloudflare answers intermediate bucket
  uploads with `202 Accepted`; the verbatim script only allowed `200|201` and aborted the first
  deploy.
- **`scripts/deploy.sh` SPA smoke check writes to a file before grepping.** With `set -o pipefail`,
  `curl … | grep -q` fails when `grep -q` exits early and curl gets a write error (curl exit 23),
  which aborted the second deploy although the route worked.
