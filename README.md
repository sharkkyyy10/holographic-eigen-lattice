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

1. **Connectivity** is coded losslessly (a depth-first gate traversal with orientation-aware fan
   prediction: 0.29 bits per vertex on the knot, 0.72 on the bracket, 3.11 on the irregular creature). The decoder rebuilds everything else that depends on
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

All numbers come from [`results/mbb.json`](results/mbb.json),
[`results/bench_detail.json`](results/bench_detail.json) and [`results/merge.json`](results/merge.json),
produced by `hel bench --full --out results/mbb.json` (180 s on the development machine) and
`hel export-merge-demo`.

- **Error measure:** symmetric RMS surface distance, as a percentage of the bounding-box diagonal.
  Per-vertex RMS (which also counts vertices sliding along the surface) is in the detail file and in
  the site's per-mesh table.
- **Budget:** whole-file bits per vertex, everything a decoder needs (header, connectivity,
  geometry), for every method. The baseline uses the same connectivity coder.

| Mesh | Ours | Quantise + parallelogram + arithmetic (baseline) |
| --- | --- | --- |
| creature (5,656 v) | 6.98 bpv → 0.0220 % · 10.89 bpv → 0.0077 % | 14.10 bpv → 0.0180 % · 19.99 bpv → 0.0045 % |
| bracket (10,388 v) | 3.85 bpv → 0.0361 % · 10.68 bpv → 0.0036 % | 6.19 bpv → 0.0305 % · 8.13 bpv → 0.0039 % |
| knot (5,760 v) | 2.69 bpv → 0.0102 % · 3.94 bpv → 0.0028 % | 7.13 bpv → 0.0076 % · 11.91 bpv → 0.0019 % |

Equal-error comparisons below are interpolated on log-log axes between measured points.

- **Smooth meshes:** for errors between 0.05 % and 0.002 % of the diagonal, the spectral codec's
  files are 52–71 % of the baseline's on the creature and 37–42 % on the knot.
- **Sharp, flat meshes:** on the bracket the baseline wins below about 0.01 % error (above about
  7 bits per vertex). At 0.005 % it needs 7.7 bpv where ours needs 9.4. The averaged MBB chart hides
  this; the README and the site's per-mesh table show it.
- **Crease pinning** pays off where there are creases: on the bracket it reaches 0.02 % with 5.2 bpv
  against 7.5 without, and 0.002 % with 12.7 against 17.6. On the creature and knot it costs up to
  about 2 % (the flag bits).
- **Irregular meshes** cost this codec, because its basis only sees connectivity. The raw
  marching-cubes creature needs 11.6 bpv for 0.05 % error, against 5.4 for the tidied one. The
  opt-in `hel encode --relax 4` pre-pass brings that to 6.1 bpv by sliding vertices along the
  surface, but its error cannot go below about 0.024 %, and its per-vertex error is about 0.39 % by
  design.
- **Progressive stream** (creature, one encode at step 1/1024, whole stream received so far):
  4.60 bpv → 0.73 %, 4.80 → 0.40 %, 5.09 → 0.20 %, 5.50 → 0.096 %, 6.04 → 0.049 %, all 6.98 →
  0.024 %.
- **Negative result:** the reversible cellular-automaton residual coder needs 2–41 % more bits than
  plain arithmetic coding at identical quality on every mesh and rate (worst on the knot at high
  rates). It stays an experiment (`experiment:cacoder`).

## Robustness

- Every block of a `.hel` file carries a CRC32, and the file stores a 32-bit signature of each
  patch's basis. If a decoding machine rebuilds a basis that differs (a sign resolved differently by
  another LAPACK build), decoding stops with an error instead of producing wrong geometry.
- Patch bases are solved concurrently. A cold decode (every basis rebuilt from the stream) takes
  0.85 s for the creature, 1.20 s for the bracket and 1.31 s for the knot in Python
  (`decode_seconds` in the detail file), most of it before the first layer can be shown.

## Band merge

Two artists edit the same mesh: one poses it (a low-frequency edit), the other sculpts detail (a
high-frequency edit). Vertex-matching merges (MeshGit style) see both edits on the same vertices
and report a conflict.

`hel merge` works differently:

1. It splits each edit into a low band and a high band. The low band is the projection onto the
   base mesh's first 48 cotangent eigenvectors, with creases held. The high band is stored in local
   frames, so detail rides a pose change.
2. It adds both sides' changes band by band, with the detail carried by the merged pose.
3. It reports a conflict for a patch and band only when both sides change it substantially,
   differently and in a correlated way (two bends of the same region). `--prefer ours|theirs` picks
   the winner there, and the exit status is 1, as a git merge driver expects.
4. A side with different connectivity (remeshed, subdivided) is resampled onto the base mesh if
   that represents its surface; otherwise the merge is refused.

From `results/merge.json`:

| Case | Merged, distance to ground truth | Adding vertex deltas | Conflicts |
| --- | --- | --- | --- |
| tube: bend + embossed relief | 0.0021 % | 0.101 % | 0 |
| creature: bend + carved relief | 0.055 % | 0.076 % | 0 |
| tube: bend + opposite bend | — | — | 4 of 4 patches |
| creature: bend + opposite bend | — | — | 9 of 9 patches |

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
- **Connectivity coding is simple:** 3.11 bits per vertex on the irregular creature, where a
  valence-based coder would do better.
- **Precomputed browser demo.** The browser does not solve eigenproblems; the site plays positions
  precomputed by the Python codec (`hel export-web`), and shows the codec's own bit counts.
- **Merge validation is synthetic.** Its settings were checked on two shapes (a tube and the
  creature) with procedural edits, not on real production assets.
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
