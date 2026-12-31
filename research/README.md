# Research: merging 3D edits without knowing their order

Status (30 Dec 2026): computational study done on synthetic edits of real, openly licensed meshes.
**The artist-made dataset, the two-person labels and the artist study have not been done**; they
need people. The go/stop result below is therefore provisional.

## 1. The claim had to change: cSculpt already merges three files, without history or order

The plan asked to read cSculpt (Calabrese, Salvati, Tarini & Pellacini, SIGGRAPH 2016) in full and
to change the claim if it also works without edit history. It does:

- Its merge "operates on triplets of shapes: a snapshot of the last shared mesh and the two (or more)
  edited ones" (§2). It contrasts itself with MeshHisto, which needs the editing history (§1, §3.3).
- It requires **commutativity** ("neither can be prioritized", §3.1): it never asks which edit came
  first.
- It is multiscale (a connectivity hierarchy) and rotation-aware (per-vertex isometries as dual
  quaternions).

So "three files, no history, no order" is **not new**. What cSculpt does *not* do, by its own text:

- **It reports no conflicts.** It "overcomes the notion of conflict" and always merges (§3.3).
- **Scaling edits** are its stated weak case (isometries, not similarities; §3.3).
- **Connectivity changes** are left to future work (§3.3).

## 2. What was built

| Plan item | Status | Where |
| --- | --- | --- |
| Carry fine detail in local surface frames | done (`auto`, `auto_score`; the released `hel merge` still adds the low band as positions) | `methods.py` |
| Choose the pose side automatically, patch by patch | done, two ways: by larger frame rotation (`auto`) and by a reference-free detail score (`auto_score`) | `methods.py` |
| Compare with running the baseline both ways and keeping the better result | done (`lft_pick`: same score, one global choice) | `methods.py` |
| Edits that change mesh connections | **excluded** from this study (all methods need shared connectivity); the released `hel merge` resamples a remeshed side onto the base when it fits, and refuses otherwise | — |
| 30+ openly licensed meshes: characters, products, scans | done: 38 meshes (15 characters, 13 products, 10 scans) from Thingi10K under CC0, public domain, CC-BY or CC-BY-SA, remeshed to about 8,000 vertices; NC and ND models rejected | `build_dataset.py`, `dataset_manifest.json` |
| Artist-made edit pairs in Blender with intended results | **not done** (needs artists); replaced by procedural pairs with exact intended results | `edits.py` |
| Label every pair with two people | **not done**; labels come from how each pair is built | `edits.py` |
| Twists, scaling, local sculpts, not only bends | done: bends, twists, local swell and pinch, fine relief, local brushes, and mixed-role pairs | `edits.py` |
| Compare with offsets, local-frame transfer, a Laplacian method, cSculpt (rebuilt) | done; cSculpt rebuilt from the paper | `methods.py`, `csculpt.py` |
| Position error, normal error, self-intersections, visual difference | done | `quality.py` |
| Missed conflicts and false alarms, beyond opposite bends | done: opposite bends, bend vs twist, swell vs pinch, two reliefs, partial overlaps | `analyze.py` |
| 8–12 artists choose between merges blind | **not done** (needs people and, depending on the institution, ethics approval) | — |

### Edits and labels

Every edit is placed in the base mesh's principal frame. Pose edits: bend (60°, 80°, 100°), twist
(45°–90°), local swell ×1.3 and pinch ×0.75. Detail edits: fine relief along normals (wavelength
0.07–0.1 of the diagonal, height 0.8 %) and local brushes. 20 pair types per mesh:

- **compatible** (13 types): pose + detail, edits on disjoint regions, and two **mixed-role** pairs
  where each side poses one region and sculpts another. Intended result: the poses applied to the
  detailed mesh.
- **partly conflicting** (3): overlapping brushes, overlapping reliefs, overlapping bends.
- **conflicting** (4): bend vs opposite bend, bend vs twist, swell vs pinch, two different reliefs.

### Methods

- `offsets`: add both changes.
- `lft_oracle`, `lft_wrong`: local-frame transfer told the right or the wrong pose side. For
  mixed-role pairs, the better or worse of the two global orders.
- `lft_pick`: transfer both ways, keep the result with the lower reference-free detail score.
- `laplacian_oracle`: Laplacian detail transfer, told the order.
- `csculpt`: the rebuild.
- `band_add`: the released `hel merge`.
- `auto`: per-patch order chosen by frame rotation.
- `auto_score`: per-patch order chosen by the reference-free score.

**cSculpt rebuild.** It satisfies the paper's properties (identity error 4·10⁻⁷, idempotence 9·10⁻¹⁵,
exact commutativity), and its hierarchy shrinks by 0.25 per level, within the range the paper states.
The paper does not fix the product convention of its residuals. The rebuild applies each residual in
its parent's frame, which gives the rotational invariance the paper claims.

> **Correction (30 Dec 2026).** The first version of this file reported 1.34 % for cSculpt and said the
> paper's formulas implied that weakness. That was a misreading: residuals were applied in world space,
> so detail did not turn with a concurrent bend. The corrected rebuild scores 0.61 %. These are still a
> rebuild's numbers, not the authors' code, and cSculpt was designed for frequent small strokes, not
> for one large bend per merge.

## 3. Results

From `results/merge_summary.json` (`run_eval.py`, then `analyze.py`): 37 meshes × 20 pair types =
740 cases. The development mesh (`character_37384`), on which the relief frequency and the first
conflict rule were set, is excluded. Errors are % of the bounding-box diagonal.

**Pose + detail (259 cases)**

| Method | Position | Normal (°) | Visual (°) | Self-intersections over truth (median) |
| --- | --- | --- | --- | --- |
| local-frame transfer, told the order | 0.096 | 1.25 | 8.01 | 1 |
| both ways, keep better score (`lft_pick`) | 0.096 | 1.25 | 8.01 | 1 |
| per patch, by score (`auto_score`) | 0.096 | 1.25 | 8.01 | 1 |
| released band merge | 0.126 | 1.65 | 8.75 | 0 |
| offsets | 0.151 | 2.02 | 9.07 | −1 |
| Laplacian transfer, told the order | 0.402 | 6.02 | 15.81 | 0 |
| cSculpt (rebuild) | 0.609 | 3.34 | 16.23 | −14 |

**Go / stop**: mean position error divided by that of the transfer told the order (pass at ≤ 1.10):

| Variant | Single-role pairs | All compatible pairs |
| --- | --- | --- |
| per patch, larger frame rotation (`auto`, the plan's wording) | 3.13 → **stop** | 2.09 → stop |
| per patch, reference-free score (`auto_score`) | 1.0006 → go | 1.96 → stop |
| both ways, keep better score (`lft_pick`) | 1.0005 → go | 1.47 → stop |

- **"The side with the larger bend" fails.** A swell barely rotates the surface, a relief's
  low-frequency content tilts it, and parts carried along by an edit elsewhere rotate without being
  deformed.
- **The version that passes adds nothing.** Running the baseline both ways and keeping the better
  result matches the order-told baseline just as well on single-role pairs, and is better on mixed
  roles.
- **Mixed roles break every order-free method** (at least 1.47× the best global order). On one mixed
  pair (twist one end, bend the other) every method is far off (best 5.7 %): both sides move the
  same part a lot, and small frame errors multiply a large displacement.
- On swell + relief, plain offsets beat even the told-order transfer (0.112 against 0.147):
  rotation-only frames do not scale detail.

**Conflicts**: thresholds tuned on 13 meshes, reported on the other 24 (168 cases that should be
flagged, 312 that should not):

| Detector | Missed | False alarms |
| --- | --- | --- |
| tuned (coarse 0.002, fine 0.012, comparable 0.75, at least 2 patches) | 32, all partial overlaps (0 of 96 full conflicts) | 25 (8 %) |
| first rule, frozen from the development mesh | 1 | 200 (64 %) |
| released band merge | 61 | 84 |
| cSculpt (never flags) | 168 | 0 |

The rates hold for edit types the thresholds never saw (`unseen_types.py`, leave one pair type out):
again 32 of 168 missed and 25 of 312 false alarms. The weak spot is overlapping brushes (16 of 24
missed).

## 4. Second study: is the order in the three files?

The first study's surprise was that running the transfer both ways and keeping the better-scoring
result (`lft_pick`) needs no order. Follow-up tests, all on the same 37 meshes:

- **Untouched edit family** (`family2.py`: skinned bone-chain poses, dab strokes, smoothing, medium
  relief; every threshold frozen, run once). Error 0.124 % against 0.124 % when told the order,
  1.587 % in the wrong order, 0.219 % for offsets, 0.706 % for the cSculpt rebuild. The right order
  was chosen in all 185 pose + detail cases, as in all 259 of the first family.
- **Against the obvious cues** (`order_sweep.py`, 1,110 cases, pose 2° to 40° × six sculpts): the
  score is right in 1,110, "the edit that moves further is the pose" in 89.8 %, "the edit that
  rotates more" in 70.5 %. The displacement cue is always right from 10° up, and always wrong for a
  2° pose against a relief of 3 % or 6 % of the diagonal. The gain is specific to small poses with
  strong all-over sculpts.
- **No ties, some noise** (`score_margin.py`): right in 888 of 888 under strict comparison, with
  vertex noise up to 0.1 % of the diagonal.

**The conflict detector did not replicate.** On the second family it missed 24 of 111 full conflicts
(all relief vs smoothing) and 29 of 72 partial ones, with 27 false alarms in 221. The rule already in
`hel merge` did better there overall (27, 6 and 10). The "no full conflict missed" result above is
specific to the first family; reliable conflict detection remains open.

### Third set: edits made by others

`artist_edits.py` uses the CC0 data of MakeHuman: its body mesh as six characters, random mixes of
its published shape edits, its rig, and its published poses. The intended result is the rig refitted
to the sculpted character and then posed. The design was fixed before any merge was scored, and it
was run once with the method unchanged.

| 144 body-pose cases, position error (% of diagonal) | mean | median |
| --- | --- | --- |
| told the order | 0.195 | 0.033 |
| our choice | 0.178 | 0.031 |
| wrong order | 0.576 | 0.336 |
| offsets | 0.274 | 0.111 |
| cSculpt rebuild | 0.665 | 0.439 |

- **The simple cues are enough here.** The score finds the pose in 140 of 144 cases, "moves further"
  in 143 and "rotates more" in 144. These poses are large, so this set does not show an advantage for
  the score. In its 4 misses the merge it picked was 10 to 17 times closer to the intended result.
- **Proportion changes break the transfer.** All five errors above 1 % come from sculpts that move the
  character's joints (longer legs, wider torso); adding offsets was closer in each of them.
- **Facial expressions** (72 cases): direction hardly matters. Offsets give 0.005 % and our choice
  0.007 %, and the score finds the pose in only 38.
- Six characters share one mesh, the mixes are random, and no artist judged a result.

## 5. Recommendation

**Stop the "patch-by-patch automatic ordering" paper as planned**: the plan's rule misses the go bar
by 3×, and cSculpt already merges three files without history or order.

**Go for a narrower result**: for one pose and one sculpt, the order can be recovered from the three
meshes with a reference-free score, so directed detail transfer becomes a symmetric three-way merge.
It does not cover edits with mixed roles, two poses of one part, or changed connectivity, and it
has not been judged by artists. Its
advantage over "the edit that moves further" is shown only for small poses with strong sculpts.

## 6. Reproduce

```bash
python3 -m venv research/.venv
research/.venv/bin/pip install thingi10k pymeshlab -e .
research/.venv/bin/python research/build_dataset.py   # downloads Thingi10K (~10 GB) into research/data/
research/.venv/bin/python research/run_eval.py --workers 12
research/.venv/bin/python research/analyze.py
research/.venv/bin/python research/unseen_types.py
research/.venv/bin/python research/family2.py
research/.venv/bin/python research/order_sweep.py
research/.venv/bin/python research/score_margin.py
# MakeHuman data (CC0, 72 MB), pinned, for the third set
mkdir -p research/data/makehuman/x
curl -sSL https://codeload.github.com/makehumancommunity/makehuman/tar.gz/a8bc2d54ff0ac92e78ff71431b1023eda42bf482 \
  | tar xz -C research/data/makehuman/x --strip-components=1
research/.venv/bin/python research/artist_edits.py --check
research/.venv/bin/python research/artist_edits.py
```

Mesh credits (author, licence, source URL) are in `dataset_manifest.json`. The remeshed meshes are
derivatives under the same licences and are not committed.
