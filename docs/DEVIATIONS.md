# Deviations from the build plan

Everything below differs from `docs/BUILD_PLAN.md`, with the reason.

## Toolkit and site

- **CSP:** the meta tag omits `frame-ancestors`, because browsers ignore it in a `<meta>` tag and
  log a console error (which fails the zero-console-errors test). Framing is blocked instead by
  response headers from the edge worker (`Content-Security-Policy: frame-ancestors 'none'` and
  `X-Frame-Options: DENY`); `worker/index.js` adds them, and `scripts/cf-assets.mjs` sets
  `run_worker_first` so static files pass through the worker too (otherwise Cloudflare serves them
  directly, without the headers). Both appendix files were changed for this.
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
- **Connectivity module.** `connectivity.py` (not in the plan's file list) holds the depth-first
  gate-traversal coder with orientation-aware fan prediction.
- **Eigensolves run on one BLAS thread.** With OpenBLAS's default thread count a 1,500-vertex dense
  solve was 12x slower on the development machine (oversubscription).

## Benchmark

- **Budget is the whole file.** The MBB budget is whole-file bits per vertex (header, connectivity,
  geometry) for every method; the baseline uses the same connectivity coder. Geometry-only bits are
  in `results/bench_detail.json`. (An earlier version reported geometry only, which made the codec
  look about twice as good as its files.)
- **Stress test outside the average.** The raw marching-cubes creature is benchmarked with and
  without the opt-in `--relax` pre-pass (`stress:` rows in the detail file), outside the averaged
  MBB chart, so the cost of irregular meshes is published.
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

- **Merge adds bands rather than choosing them.** The plan says "take the low band from whichever side
  changed it"; selecting dropped the small leak of a pose into the high band and raised false
  conflicts on the creature. Bands now add, and a conflict needs both sides to change a band
  substantially, differently and in a correlated way. `--prefer` picks the winner of a conflict.
- **Different connectivity is resampled.** A side that does not share the base mesh's faces is
  resampled onto them by closest-point projection when that represents its surface (within 0.25 % of
  the diagonal); otherwise the merge is refused.
- **Merge settings.** Patches of about 600 vertices (finer than the codec's 1,500); change threshold
  0.2 % of the diagonal and 25 % of a side's edit in the patch; coupling 0.5; low band = the first 48
  cotangent eigenvectors. Validated on two synthetic shapes (`results/merge.json`).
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

## Codec additions after the first release

- **Container version 2:** every block carries a CRC32, and a per-patch basis signature lets the
  decoder detect a basis that differs from the encoder's.
- **Full-spectrum eigensolves use NumPy's divide-and-conquer driver** and run patches concurrently
  (bit-identical to a serial run).
- **Opt-in `hel encode --relax N`** (`hel/remesh.py`): a tangential pre-pass for irregular meshes; it
  moves vertices along the surface, so it is off by default.
