# Holographic Eigen-Lattice

**Send a shape's vibrations, lowest first.** Progressive spectral 3D mesh compression: the shape comes
into focus like a hologram as it streams. It also adds a frequency-separated three-way merge for 3D
assets, and a way to hear a shape.

**Live:** https://holographic-eigen-lattice.shantpaulchanditala.workers.dev ·
**Plan:** [`docs/BUILD_PLAN.md`](docs/BUILD_PLAN.md) ·
**Deviations:** [`docs/DEVIATIONS.md`](docs/DEVIATIONS.md)

![The bracket at layer 2 of 6, sharp creases pinned](docs/hologram.png)

## Quickstart

```bash
bash scripts/setup.sh                       # Python venv + site dependencies
.venv/bin/hel assets --out data/            # creature.ply, bracket.ply, knot.ply
.venv/bin/hel encode data/creature.ply --bits-per-vertex 4 --features on --out creature.hel
.venv/bin/hel decode creature.hel --layers all --out creature_rec.ply   # or --layers 2
.venv/bin/hel metrics data/creature.ply creature_rec.ply
.venv/bin/hel merge base.ply ours.ply theirs.ply --out merged.ply       # exit 1 on a band conflict
.venv/bin/hel similar bracket                # rank shapes by spectral distance
```

## How it works

A mesh's geometry can be written in the eigenbasis of its Laplacian, the shape's natural vibration
modes. Low frequencies carry the form and high frequencies carry the detail. This builds on spectral
mesh compression (Karni & Gotsman, 2000):

1. **Connectivity** is coded losslessly (a breadth-first gate traversal with fan prediction, 2.5–3.5
   bits per vertex on the test meshes). The decoder rebuilds everything else that depends on
   connectivity alone.
2. **Patches** of about 1,500 vertices keep the eigenproblems small. Vertices shared by patches are
   coded once.
3. **Sharp creases** (dihedral angle above 35°) and patch seams are *pinned*: coded directly on a grid.
   In each patch, the free vertices are the harmonic extension of the pinned ones plus a Dirichlet
   eigenbasis expansion. This constrained least-squares solve keeps creases exact and removes the
   Gibbs ringing of truncated spectra.
4. **Layers.** Coefficients are quantised (coarser at higher frequencies) and sent as six
   independently decodable arithmetic-coded layers: bands 0–8, 8–16, 16–32, 32–64, 64–128 and the
   rest. The error falls with every layer.

The decoder only has connectivity, so the codec basis is the combinatorial graph Laplacian. The
cotangent Laplace–Beltrami operator is used where geometry is known: merge and fingerprints. See
[`docs/DEVIATIONS.md`](docs/DEVIATIONS.md).

## Results (measured)

All numbers come from [`results/mbb.json`](results/mbb.json) and
[`results/bench_detail.json`](results/bench_detail.json), produced by
`hel bench --full --out results/mbb.json` (207 s on the development machine).

- **Error measure:** symmetric RMS surface distance, as a percentage of the bounding-box diagonal.
- **Budget:** geometry bits per vertex. Connectivity is identical for every method and is listed
  separately: creature 3.47, bracket 2.69, knot 2.52 bits per vertex.

| Mesh | Ours | Quantise + parallelogram + arithmetic (baseline) |
| --- | --- | --- |
| creature (5,656 v) | 3.58 bpv → 0.0220 % · 7.45 bpv → 0.0078 % | 13.83 bpv → 0.0091 % · 19.81 bpv → 0.0023 % |
| bracket (10,388 v) | 3.24 bpv → 0.0358 % · 10.50 bpv → 0.0036 % | 5.08 bpv → 0.0305 % · 6.46 bpv → 0.0039 % |
| knot (5,760 v) | 2.35 bpv → 0.0132 % · 4.24 bpv → 0.0043 % | 7.52 bpv → 0.0076 % · 9.90 bpv → 0.0038 % |

Equal-error comparisons below are interpolated on log-log axes between measured points.

- **Smooth meshes:** for errors between 0.05 % and 0.002 % of the diagonal, the spectral codec needs
  27–66 % of the baseline's bits on the creature and 27–50 % on the knot. The advantage shrinks as
  the rate rises.
- **Sharp, flat meshes:** on the bracket the baseline wins below about 0.02 % error (above about
  5 bits per vertex). At 0.005 % it needs 6.2 bpv where ours needs 9.2. Averaged over the three
  meshes (the MBB chart), ours stays ahead at every budget measured, but that average hides the
  bracket result.
- **Crease pinning** pays off where there are creases: on the bracket it reaches 0.02 % with 4.7 bpv
  against 6.6 without, and 0.002 % with 12.8 against 16.8. On the creature and knot it changes the
  budget by about 1–2 %. At the coarsest step on the creature it costs about 6 %, because the pinned
  positions cost more than they save.
- **Progressive stream** (creature, one encode at step 1/1024): layer 1 → 0.87 %, layer 2 → 0.41 %,
  layer 3 → 0.21 %, layer 4 → 0.098 %, layer 5 → 0.049 %, all layers → 0.024 % of the diagonal
  (surface RMS, from `bench_detail.json`).
- **Negative result:** the reversible cellular-automaton residual coder needs 4–18 % more bits than
  plain arithmetic coding at identical quality on every mesh and every rate. It stays an experiment
  (`experiment:cacoder`).

## Band merge

Two artists edit the same mesh: one poses it (a low-frequency edit), the other sculpts detail (a
high-frequency edit). Vertex-matching merges (MeshGit style) see both edits on the same vertices
and report a conflict.

`hel merge` works differently:

1. It splits each edit, per patch, into a low band and a high band. The low band is the projection
   onto the base mesh's first 48 cotangent eigenvectors, with creases held. The high band is stored
   in local frames, so detail rides a pose change.
2. It takes each band from the side that changed it.
3. It reports a conflict only when both sides changed the same band differently.

On a synthetic tube, a bend merged with a zero-mean embossed relief lands **0.019 %** of the diagonal
from the ground truth, with no conflicts. Adding the two vertex deltas lands at 0.101 %. A bend
merged with a counter-bend gives low-band conflicts in all 4 patches. (Source:
`hel export-merge-demo` and `tests/test_merge.py`.)

As a git merge driver:

```bash
git config merge.hel.driver "hel merge %O %A %B --out %A"
echo "*.ply merge=hel" >> .gitattributes
```

## Hear the shape (moonshot)

A shape's first 64 area-normalised Laplace–Beltrami eigenvalues are a ShapeDNA-style fingerprint
(Reuter, Wolter & Peinecke, 2006). The site plays them as a chord (data sonification) and lets you
search by ear. Measured on the built-in library:

- **Rigid motion plus 2.5× scale:** fingerprint distance 1.6e-15.
- **Remeshing:** distance at most 0.003.
- **Different shapes:** distance at least 0.097.
- **Least similar:** the bracket and the knot are each other's least similar shapes (distance 0.305).

The `MOONSHOT` flag defaults to on because these acceptance checks pass.

## Prior art

Novelty status: close prior art exists; what is new is the specific combination and the product.
This work builds on:

- spectral mesh compression (Karni & Gotsman, 2000)
- Laplacian and multiresolution editing (Sorkine, Lipman and others)
- deformation transfer (Sumner & Popović; Botsch and colleagues)
- MeshGit and 3D Diff (Doboš & Steed), and LevelMerge
- frequency separation in image and terrain editing
- ShapeDNA (Reuter and colleagues)

## Honest limits

- **Lossy.** Dropping bands loses detail. On sharp, flat meshes a quantise-and-predict coder is better
  at high rates (see above).
- **Connectivity coding is simple:** 2.5–3.5 bits per vertex, more than Edgebreaker-class coders.
- **Precomputed browser demo.** The browser does not solve eigenproblems; the site plays positions
  precomputed by the Python codec (`hel export-web`), and shows the codec's own bit counts.
- **Small test set.** Three procedural test meshes are not a corpus. Compressing a 50 GB point cloud
  into equations is a research goal, not a result.

## Privacy

The site loads only its own files: no analytics, no cookies, no third-party requests. The codec runs
locally.

## Development

```bash
bash scripts/setup.sh   # once
bash scripts/check.sh   # lint, types, tests, quick benchmark, site checks, deploy dry run
```

See [`CONTRIBUTING.md`](CONTRIBUTING.md), [`SECURITY.md`](SECURITY.md) and
[`CITATION.cff`](CITATION.cff). MIT licence.
