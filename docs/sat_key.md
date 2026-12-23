# Directions and other attributes in the lookup key (agent "key", night 2026-11-24 to 2026-11-25)

code removed on 2026-12-23, see tag before-cleanup-2026-12-23

Brief: `data/work/demos/_status/brief_key.md`; rules: `data/work/demos/_status/agent_rules_v5.md`. Progress:
`data/work/demos/_status/key.md`. Run ids `ky-*` (per-query files in `data/work/demos/aerial/results/`, piece runs in
`data/work/demos/aerial/pieces_runs/ky_*`). Tune part only (204 queries); no report run. All times were measured
while other agents used the GPU ("under load").

**Summary (tune part only).**
- The directions are in the lookup key (option `extra['dir_key']`, off by default). Mode `bound` (10 deg plus
  asin(r / sqrt(S_q)) per probe; proven lossless) gives the same voting candidates and the same results as the
  direction test after the lookup: every per-query array equal in 204 of 204 queries at 100, 625 and 2,460 km2 (single
  images; and strips at 625 km2). It enumerates 5-6 times fewer pairs (100 km2: 68.2 M -> 10.6 M; 625 km2: 409 M ->
  65 M; 2,460 km2: 1,856 M -> 334 M per query).
- The key alone did NOT make the lookup cheaper (209 against 210 ms at 100 km2): the lookup time is the scan of the grid
  cells with the descriptors recomputed from the map objects. Two existing options of the in-place grid remove it:
  stored float32 descriptors and sub-cells (same pairs; lookup 333 -> 40 ms at 100 km2, 91 -> 8 ms per 625 km2 piece,
  105 -> 7 ms per 2,460 km2 piece). With the keyed sub-cells and the bound key the vote stage of a piece falls 6-9
  times (106-125 -> 14-18 ms), a whole query on a piece 30% (385 -> 268 ms; the verification of 512 bins and the
  counts are now 85%). Cost: map 2.5-2.9 MB per km2 on the GPU instead of 0.9-1.05 MB.
- A general attribute key (`gpu/attr_key.py`, section 2) for other tuple forms.
- The budget spent on recall (section 6): 12 query neighbours (host pool; the map keeps take 8) with 4,096 query
  triples put the true place into the best 100 / 300 (tail order) of 186 / 187 single images at 625 km2 (base 174 /
  176) and 172 / 179 at 2,460 km2 (base 158 / 166), with today's geometry rule 81 / 54 found (base 73 / 54), 0 wrong
  place and 0 control answers; it costs 2.1 times the voting candidates. Lists:
  `results/pc-hyp1000-ky-tune-B24.8km-P5o200-dircd12k-h25-kbL-t12q4k-g512-s0[-nim][-ordnfa].npz`.
- Closed: take 12 on both sides without a query cap (+1 to +2 in the lists at 512 bins, 2.4 times the map), 2,048
  verified bins per piece (the list of 100 gets worse), the fixed keys (lossy, no gain).
- LiDAR identity with the options off: 523 of 523 for both reference methods (final sources, commit 6ef2e4f).

## 1. The key

Today the lookup returns every map triple whose 5-number descriptor lies within the lookup tolerance, and the
direction test (`kernels_scale.dir_filter`, kernel `s2_dir`) then keeps 3-4% of them: a candidate passes if the three
direction pairs agree within 10 deg after the query directions are turned by the heading of the candidate's own triple
fit. The key moves a test of the directions into the lookup, so that the lookup does not return the candidates that
the test would remove.

**Tuple numbers.** For a triple (A, B, C) in its canonical order (the probe of an ordering: its own A, B, C), the
direction of member k relative to the side AB: n_k = (dir_k - angle(AB)) modulo 90 deg. They do not change with the
heading, so query and map numbers compare directly. Three key modes (option `extra['dir_key']`, off by default):

| Mode | Numbers | Tolerance per probe | Relation to the test after the lookup |
|---|---|---|---|
| `bound` | n_A, n_B, n_C | 10 deg + asin((r + 1 mm) / sqrt(S_q)) | lossless: the same voting candidates (proof below) |
| `diff` | dir_B - dir_A, dir_C - dir_A | 2 x 10 deg | lossless (triangle inequality) |
| `fixed` | n_A, n_B, n_C | `extra['dir_key_deg']` (12 or 15 deg) | lossy: candidates with a large AB angle error are lost |

r is the lookup tolerance (2.5 m), S_q the sum of the squared horizontal distances of the query triple's points to
their centroid. The exact direction test still runs after the lookup in every mode.

**Why `bound` is lossless.** Write the horizontal points of a triple as complex numbers in the frame of its side AB
(A at 0, B on the positive real axis) and centre them: z_q for the query, z_m for the map. The lookup passed, so the
uncentred differences (0, dL, d_along + i d_across) have a norm of at most r, and centring does not lengthen them:
z_m = z_q + w with |w| <= r. The heading of the triple fit (`tri_fit_pts`: atan2 of the sums of the cross and dot
products of the centred points) is theta = angle(AB_m) - angle(AB_q) + delta with delta = arg(<z_q, z_m>) =
arg(|z_q|^2 + <z_q, w>), and |<z_q, w>| <= |z_q| |w|, so |delta| <= asin(|w| / |z_q|) <= asin(r / sqrt(S_q)) when
r < sqrt(S_q). The test compares (qdir + theta - mdir) modulo 90 deg with 10 deg; the key compares
n_q - n_m = qdir - mdir + angle(AB_m) - angle(AB_q) = (qdir + theta - mdir) - delta. So every candidate that passes
the test passes the key with 10 deg + asin(r / sqrt(S_q)). For small triples (sqrt(S_q) <= r) the key does not test
the directions. The 1 mm covers the float32 radius test.

**Codes and test.** Each tuple number is stored as an 8-bit code (255 levels per period: 0.35 deg for 90 deg; code
255 = no direction: never rejects). Per probe and number the kernel gets the range of codes whose interval overlaps
[v - tol, v + tol] (circular). A map triple is a candidate iff it passes the radius test AND every code lies in its
probe's range. The test is conservative: it accepts every pair within the tolerance and some within tolerance + one
step. The codes of up to 4 numbers are packed in one 32-bit word per map triple (one coalesced load); the code ranges
of the probes come from one small kernel (`cuda/attr_ranges.cu`).

**Kernels and order.** `gpu/cuda/lookup_key.cu` (new): the buckets of `lookup_inplace.cu` (cells of 2 x radius, one
warp per (probe, cell offset), entries in layout order) with the key test next to the radius test; with sub-cells the
keyed sub-cells of section 4. Without sub-cells the pairs come in the reference order restricted to the pairs that
pass the key, so a cap keeps the first such pairs (with keyed sub-cells: the same pairs in another order);
the twin mask of a pair counts an earlier ordering only if that ordering passes the key too (an ordering that fails
the key is not a candidate). So in the lossless modes the candidate list after the direction test is the same list
in the same order with the same twin masks as without the key, and every later stage gives the same result.

## 2. The general attribute key (interface; `gpu/attr_key.py`)

For other attributes and other tuple forms (the "levels" agent: triangle objects with an orientation over the full
circle and three shape numbers):

```python
from ellipse_recog.gpu.attr_key import AttrKey, AttrSpec
key = AttrKey([AttrSpec(kind='ab', period=2 * math.pi, tol=math.radians(10), col=0),           # orientation
               AttrSpec(kind='raw', period=None, tol=1.5, lo=0.0, hi=150.0, col=1),             # shape number 1 (m)
               AttrSpec(kind='raw', period=None, tol=1.5, lo=-150.0, hi=150.0, col=2, members=(0, 2))],
              radius=cfg.hash_radius)
backend.set_attr_key(key, map_attrs)     # map_attrs (M objects, J) float32, NaN = no value
...
backend.qattr = torch.as_tensor(query_attrs, dtype=torch.float32, device='cuda')   # (N objects, J), per query
res = backend.run_compact(x)             # or: cand, n = backend.lookup(h, good, pool, x, cap)
```

- One attribute array per map and per query: (objects, J) float32, column `col` per attribute, NaN = no value.
- `AttrSpec.kind`: `'ab'` an angle in the map frame (tuple number = attribute - angle(AB), modulo `period`; does not
  change with the heading); `'diff'` an angle (numbers B - A and C - A, `members=(1, 2)`); `'raw'` a number that
  does not change with the pose (shape, size, polarity): periodic (`period`) or linear (`period=None`, codes over
  [lo, hi], values outside go to the end codes).
- `members`: which members' numbers join the key (default A, B, C). At most 12 numbers per tuple (K bytes per map
  triple on the GPU).
- `tol`: tolerance of one tuple number (unit of the attribute); `bound=True` (kind `'ab'` only) adds the bound
  term of section 1 per probe, so that the key keeps every candidate whose attributes agree under the heading of the
  candidate's own fit.
- Needs the in-place lookup with plain map triples (`fmt=none` or `f32`, tested; with or without sub-cells;
  not `rel8`, not `proj`), triples (width 3). With sub-cells the key sorts the map triples inside each sub-cell (the grid
  then serves one key at a time). `TripleBackend.run_compact` and `aerial/pieces.run_piece` use it when it is set;
  `TripleBackend.run` does not. The fastest form: `extra['lookup'] = 'inplace:sub=1,fmt=f32'` (section 4).
- With the key off (`backend.akey = None`, the default) every path is unchanged.

**For LiDAR.** A LiDAR landmark with a horizontal direction (a wall edge, the normal of a vertical plane, the main
axis of a footprint; modulo 180 deg, or 90 deg for building corners) is an `'ab'` attribute; round objects (trunks,
poles) get NaN and never reject. Shape numbers of a landmark (the radius of a trunk, the height of a pole) are `'raw'`
linear attributes. The bound term uses only horizontal geometry, so it holds for the 3D triples with a known vertical
(the heading of the 4-DoF fit uses the horizontal parts only). With the upright-free voting (3D rotation) a direction
is not invariant to the unknown rotation; the key then needs numbers relative to the triple's own 3D frame (not
built).

## 3. Sameness at 100 km2 (tune, single images, M1)

Single 100 km2 map, lookup tolerance 2.5 m, direction test and count 10 deg, dense count set, 512 bins, stable order
(config `configs/aerial/ft/c64_h25_f10n10.toml` plus the key; `scripts/aerial/ky_runs.sh same100`). Reference
`h5000_single_dircd12k_h25_b512` = `pc-tune-B5km-single-dircd12k-h25`. "Arrays" = every per-query array of the piece
file except the times and the enumerated count (`scripts/aerial/ky_compare.py`): groups (count, votes, pairs, poses,
bin keys), candidates after the direction test, fits, bins, the oracle numbers, the decision inputs.

| Run | Key | Queries with any array different | Enumerated per query (median) | Voting candidates lost (share of all) |
|---|---|---|---|---|
| `ky_h5000_single_dircd12k_h25_b512_ref` | none (today's code, rerun) | 0 of 204 | 68.2 M | 0 |
| `ky_h5000_single_dircd12k_h25_kb_b512` | bound | 0 of 204 | 10.6 M | 0 |
| `ky_h5000_single_dircd12k_h25_kd_b512` | diff | 0 of 204 | 24.5 M | 0 |
| `ky_h5000_single_dircd12k_h25_kf15_b512` | fixed 15 deg | 194 of 204 | 5.1 M | 0.03% (max 0.12% of a query) |
| `ky_h5000_single_dircd12k_h25_kf12_b512` | fixed 12 deg | 204 of 204 | 3.1 M | 1.7% (max 2.9% of a query) |

Reason of the losses of the fixed keys: a candidate that passes the direction test under the heading of its own fit
can have an AB angle that differs from that heading by more than 2 deg (12 deg key) or 5 deg (15 deg key); this
happens for small triples (the bound term asin(r / sqrt(S_q)) is 10 deg at sqrt(S_q) = 14 m).

Evaluation (`ky_runs.sh ctl100`, `eval100`; found by today's rule at 8 bins; ORACLE: true group among the first 100 /
300 merged hypotheses; control = the map without the flight area, `--exclude-flight`):

| Key | Found | Wrong place | Control answers | True in 100 / 300, count order | True in 100 / 300, tail order |
|---|---|---|---|---|---|
| none (reference) and bound (identical arrays) | 106 | 0 | 0 | 173 / 174 | 174 / 175 |
| fixed 15 deg | 106 | 0 | 0 | 173 / 174 | 174 / 175 |
| fixed 12 deg | 107 | 0 | 0 | 173 / 174 | 174 / 175 |

The keys that are lossless give the same results; the fixed keys give the same counts within one query.

## 4. Where the lookup time goes, and the layout

The key alone hardly changed the lookup time (100 km2, single images, 2.5 m: 210 ms without, 209 ms with the bound
key; `diag/ky_prof_h5000_single_h25.json`). Measured reason: the lookup time is the scan of the grid cells, not the
candidates it writes. The reference cells are 2 x radius wide in the 3 non-zero descriptor numbers (the two height
numbers are 0 in 2D), so a probe reads 8 cells, 64 r^3 of descriptor space for a ball of 4.2 r^3: about 1.3 G map
triples are read per query for 85 M within the radius, and for every one the descriptor is recomputed from its three
map objects (`fmt = 'none'`, 3 random object loads). The key test before the radius test saves the object loads of
the triples it rejects, but in a warp of 32 entries some entry nearly always passes, so the warp waits for the loads
anyway; and the code bytes are one more dependent load per step.

Two existing options of the in-place grid (item S1 of the scale work) remove most of the scan cost: stored float32
descriptors (`fmt = 'f32'`, 20 bytes per map triple; the descriptor is read coalesced instead of recomputed) and
sub-cells of 1 x radius (`sub = 1`; a probe reads only the sub-cells within the radius). Both give the same pairs
(fingerprint of (slot, map objects, twin mask) equal in every query checked). The key then adds the keyed sub-cells
(`cuda/lookup_key.cu`, SUB = 1): inside each sub-cell the map triples are sorted by a coarse cell of key number 0 (16
cells of 5.6 deg, one more for no direction), and a probe reads only the coarse cells of its range (at most two runs).
The piece engine takes the layout from `extra['lookup']` (default `'inplace:fmt=none'`, today's).

**Stage times of the vote stage per query and piece** (`scripts/aerial/ky_prof.py`, 30 tune single images, 2.5 m,
medians, each layout in one process with the modes interleaved per query; under load; `diag/ky_prof_*.json`):

| Map, piece | Layout, key | Lookup | Direction test | Fits and votes | Vote stage | Enumerated | Kept (voting) |
|---|---|---|---|---|---|---|---|
| 625 km2, piece 12 (1.57 M triples) | today (`fmt=none`) | 90.7 ms | 10.8 ms | 4.4 ms | 106.3 ms | 21.6 M | 0.79 M |
| | stored descriptors + sub-cells | 8.4 ms | 9.3 ms | 5.1 ms | 25.7 ms | 21.6 M | 0.79 M |
| | + bound key | 8.6 ms | 3.6 ms | 5.0 ms | 18.3 ms | 4.3 M | 0.79 M (same, 30 of 30) |
| | + fixed 15 deg | 7.8 ms | 4.0 ms | 5.9 ms | 21.6 ms | 2.0 M | 0.79 M (28 of 30 differ) |
| | + fixed 12 deg | 7.2 ms | 3.5 ms | 4.9 ms | 20.5 ms | 1.2 M | 0.77 M |
| 2,460 km2, piece 44 (1.85 M triples, 200 m overlap) | today | 104.7 ms | 12.1 ms | 5.3 ms | 124.8 ms | 24.3 M | 0.82 M |
| | stored descriptors + sub-cells | 8.2 ms | 9.5 ms | 3.6 ms | 22.3 ms | 24.3 M | 0.82 M |
| | + bound key | 6.6 ms | 2.7 ms | 3.8 ms | 14.4 ms | 4.6 M | 0.82 M (same, 30 of 30) |
| | + fixed 15 deg | 7.5 ms | 2.4 ms | 3.7 ms | 14.4 ms | 2.1 M | 0.82 M (29 of 30 differ) |

("Vote stage" includes the query triples and descriptors, about 1 ms.) The lookup is 11-16 times faster with the
layout; the key then cuts the enumerated candidates 5 times and the direction test 3-4 times. The vote stage of a
piece falls from 106-125 ms to 14-18 ms.

**GPU memory of the map structures** (same pieces; bytes from `InplaceGrid.nbytes`, the key words and tables, the map
objects):

| Layout | Per map triple | Piece 12 (625 km2) | Piece 44 (2,460 km2) | Per km2 of piece core |
|---|---|---|---|---|
| today (`fmt=none`) | 12 B (+ objects) | 22.8 MB | 26.2 MB | 0.91-1.05 MB |
| stored descriptors + sub-cells | 32 B | 54.4 MB | 63.3 MB | 2.18-2.53 MB |
| + key (codes 4 B, coarse-cell table) | 36-38 B | 63.4 MB | 73.6 MB | 2.54-2.94 MB |

**Load of a piece** (`scripts/aerial/ky_load.py`, piece 12, two repeats; `diag/ky_load_h12500_p12.json`): stop list
1.1-1.7 s, grid build 0.04-0.26 s (both layouts), directions and key 0.06 s, chance table 7.4-7.8 s (host), warm-up
0.03-0.2 s: 9 s for both layouts. The chance table is most of the load; it depends only on the piece and could be
stored with it.

## 5. Cost at scale (M2; tune, single images 2.5 m and strips of 7 with 4,096 query triples, 512 bins per piece)

Runs with the layout (stored descriptors, sub-cells) and the bound key (`kbL`) against the reference runs of the
pieces agent (today's layout, no key), compared array by array (`scripts/aerial/ky_compare.py`, JSON in
`diag/ky_compare_*.json`). Times are medians per query, summed over the pieces; GPU peak is the largest of a piece job.
The reference runs ran on 2026-11-24 under a lighter load; the `kbL` runs ran while 10-13 processes of the other
agents time-shared the GPU at 100% use, which slows the stages with many small kernels and host waits (choose,
verification) 6-25 times; the vote stage is compared by the interleaved profiles of section 4 and the run columns
below show the same direction.

| Map | Query | Run | Same arrays | Enumerated | Voting candidates | Vote stage | Choose | Verification | Whole query | GPU peak | Piece loads (sum) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 100 km2 (1 piece) | images | reference `h5000_single_dircd12k_h25_b512` | | 68.2 M | 1.90 M | 261 ms | 4 ms | 21 ms | 325 ms | 1.01 GB | 20 s |
| 100 km2 | images | layout only `ky_h5000_single_dircd12k_h25_L_b512` | 204 of 204 | 68.2 M | 1.90 M | 56 ms | 18 ms | 86 ms | 233 ms | 1.13 GB | 35 s |
| 100 km2 | images | layout + bound key `ky_h5000_single_dircd12k_h25_kbL_b512` | 204 of 204 | 10.6 M | 1.90 M | 32 ms | 19 ms | 81 ms | 209 ms | 0.65 GB | 32 s |
| 625 km2 (25 pieces) | images | reference `h12500_p5_dircd12k_h25_b512` | | 409 M | 12.6 M | 1,451 ms | 113 ms | 286 ms | 2,303 ms | 0.35 GB | 137 s |
| 625 km2 | images | layout + bound key `ky_h12500_p5_dircd12k_h25_kbL_b512` | 204 of 204 | 64.9 M | 12.6 M | 518 ms | 682 ms | 2,869 ms | 7,335 ms (load) | 0.23 GB | 266 s |
| 625 km2 | strips | reference `h12500_p5_dircd12kq4k_b512` (2 m, 4,096 query triples) | | 576 M | 19.4 M | 2,029 ms | 178 ms | 781 ms | 3,782 ms | 0.38 GB | 287 s |
| 625 km2 | strips | layout + bound key `ky_h12500_p5_dircd12kq4k_kbL_b512` | 204 of 204 | 92.0 M | 19.4 M | 625 ms | 860 ms | 3,404 ms | 8,802 ms (load) | 0.26 GB | 332 s |
| 2,460 km2 (100 pieces, 200 m overlap) | images | reference `h24800_p5o200_dircd12k_h25_b512` | | 1,856 M | 70.7 M | 5,255 ms | 130 ms | 768 ms | 7,072 ms | 0.34 GB | 561 s |
| 2,460 km2 | images | layout + bound key `ky_h24800_p5o200_dircd12k_h25_kbL_b512` | 204 of 204 | 334 M | 70.7 M | 2,819 ms | 3,775 ms | 15,560 ms | 40,180 ms (load) | 0.28 GB | 1,182 s |
| 2,460 km2 | strips | not run (dropped for the lead's lists of section 6) | | | | | | | | | |

**One map without pieces at 2,460 km2 (design note F).** From the measured sizes (sections 4 and 5; the 2,460 km2
map has 176 M map triples after the stop lists with the 200 m overlap, about 153 M without it):
- Candidates: with the bound key the lookup enumerates about 5 times fewer pairs (625 km2: 64.9 M per query for
  409 M); at 2,460 km2 about 0.3 G per query, in the run_compact pieces of 128 query triples about 40 M at a time
  (0.3 GB of 8-byte keys). The voting candidates (71 M per query at 2.5 m, unchanged by the key) need about 2 GB in the
  vote stage (keys, sorted keys, run flags, prefix sums). So the candidates of one map fit.
- Map: with the fast layout (stored descriptors, sub-cells, key) 2.5-2.9 MB per km2, 6.2-7.2 GB for 2,460 km2: above
  the 6-7 GB of a job on the shared GPU. With today's layout plus the key 1.3-1.4 MB per km2 (3.3 GB) it fits, but the
  lookup is then 11-16 times slower (the scan), which is what the layout removes.
- Build: one map needs the stop list over 191 M triples on the host (above 36 GB measured, `docs/aerial_satellite.md`
  17.1) and the grid build in one piece; neither is in pieces today.
- So the pieces stay. What the faster lookup changes: the vote stage is no longer the main cost of a piece (section
  4: 14-18 ms of a piece-query at 625 and 2,460 km2); the verification of 512 bins in every piece and the piece loads
  (9 s each, 7.5 s of it the chance table on the host) are. Keeping all 100 pieces of 2,460 km2 resident would need
  the 7.2 GB of the map above; the loads could instead be cut by storing the chance table with each piece.

**Whole query on one piece, fair** (`scripts/aerial/ky_query.py`: the central 625 km2 piece loaded with both
configs, the piece method of `pc_run.py` with 512 bins, the 30 queries alternating between the two; under load;
`diag/ky_query_h12500_p12.{txt,json}`): today 384.7 ms per query (vote stage 115.3, choose 29.7, verification 108.5,
counts and the rest 131) against 267.6 ms with the layout and the bound key (vote stage 20.0, choose 24.2,
verification 106.3, the rest 117); the same groups (counts, votes, bin keys, poses) in 30 of 30 queries. A whole query
is 30% faster; the verification of the 512 bins and the counts are now 85% of it.

## 6. The budget spent on recall (M3; tune only)

Single images, the variant of the reference (2.5 m, direction test and count 10 deg, dense count set, 512 bins per
piece) with the layout and the bound key, and one change each. Found / wrong place = today's rule at 8 bins per piece;
control = the same run with the flight pieces left out (`pc_eval.py --drop-flight`); ORACLE: the true group among the
first 1 / 5 / 20 / 100 / 300 / 1,000 merged hypotheses, by count (`pc_lists.py`, `pc_order.py`) and by the binomial
tail at the group's place (`pc_order.py`); vote loss = the true bin not among the 512 verified bins of any piece.
Candidates and time per query: medians, sums over the pieces, under load (`scripts/aerial/ky_table.py`).

**625 km2 (25 pieces)**

| Run (`ky_h12500_p5_dircd12k_*`) | Change | Found / wrong / control | Count order 1/5/20/100/300/1000 | Tail order 1/5/20/100/300/1000 | Vote loss (list of 100) | Enumerated / voting candidates |
|---|---|---|---|---|---|---|
| `h25_kbL_b512` (= reference, same arrays) | none | 73 / 0 / 0 | 106/125/143/162/167/175 | 108/141/162/174/176/177 | 22 | 65 M / 12.6 M |
| `h25_kbL_t10q2k_b512` | 10 query neighbours (host pool), 2,048 query triples | 67 / 0 / 0 | 112/128/149/167/178/185 | 119/149/169/183/185/185 | 16 | 111 M / 22 M |
| `h25_kbL_t12q4k_b512` | 12 query neighbours (host pool), 4,096 query triples | 81 / 0 / 0 | 117/135/153/170/183/187 | 125/152/173/186/187/187 | 13 | 129 M / 26 M |
| `h25_kbL_t12q4k_b2048` at 2,048 bins | the same, 2,048 verified bins per piece | 81 / 0 / 0 (8 bins) | 103/126/138/161/175/188 | 109/134/157/182/189/190 | 8 (verification 5, ordering 30) | 129 M / 26 M |

With 2,048 bins per piece (lead's point 2; the first 512 bins of the same run equal the 512-bin run) the vote loses 8 instead of 13 queries, but the list of 100 gets worse (tail 182 against 186, count 161 against 170): the extra verified chance groups push true groups back; the list of 300 gains 2 in tail order and loses 8 in count order, the list of 1,000 gains 1-3. Time per query of that run 6.9 s (under load): verification 3.6 s (53%), choose 0.8 s, vote stage 0.4 s, counts and the rest 2.0 s.
The same at 2,460 km2 (`ky_h24800_p5o200_dircd12k_h25_kbL_t12q4k_b2048`) was stopped on the lead's decision after 9 of 100 pieces (33-36, 44-46, 54, 55; not evaluated): the idea is closed with the 625 km2 numbers.

**2,460 km2 (100 pieces, 200 m overlap; all 204 queries)**

| Run | Change | Found / wrong / control | Count order 1/5/20/100/300/1000 | Tail order 1/5/20/100/300/1000 | Vote / verification / ordering loss (list of 100, count order) | Enumerated / voting candidates | Time per query (load) |
|---|---|---|---|---|---|---|---|
| reference `pc-tune-B24.8km-P5o200-dircd12k-h25` (`h24800_p5o200_dircd12k_h25_b512`) | none | 54 / 0 / 0 | 97/117/128/143/154/162 | 78/106/132/158/166/174 | 23 / 3 / 35 | 1,856 M / 70.7 M | 7.1 s |
| `ky_h24800_p5o200_dircd12k_h25_kbL_t12q4k_b512` | 12 query neighbours, 4,096 query triples | 54 / 0 / 0 | 104/124/138/155/165/178 | 97/123/145/172/179/187 | 13 / 4 / 32 | 660 M / 145.5 M | 28.5 s (heavy load) |

Lists: `results/pc-hyp1000-ky-tune-B24.8km-P5o200-dircd12k-h25-kbL-t12q4k-g512-s0[-nim][-ordnfa].npz` (count order,
and tail order by `pc_order.py --write`; `-nim` = the control, flight pieces 44, 45, 54, 55 left out). The variant
puts 13-14 more true places into the best 100 and 300 (tail order 172 / 179 against 158 / 166) with 0 wrong place and
0 control answers of today's rule; it costs 2.1 times the voting candidates (the map is unchanged).

**100 km2 (one piece), the lead's request: take 12 on BOTH sides (map and query), no query cap** (16,384 holds all
triples of an image), with the layout and the bound key (statistics of the agent "dims": more true triples at a
tighter tolerance). Map with take 12: 15.18 M triples after the stop list (take 8: 6.36 M, 2.39 times); about 37.7 bytes
per triple with the layout and the key, 5.8 MB per km2 (take 8: 2.5 MB); with today's layout about 1.9 MB per km2
(0.85). ORACLE bin votes (`scripts/aerial/ky_binvotes.py`): votes of the true bin and of the 512th chosen bin of its
piece (medians), and the queries whose true bin has more votes than the 512th.

| Run | Setting | Found / wrong / control | Bins | Count order 1/5/20/100/300/1000 | Tail order 1/5/20/100/300/1000 | Vote / verification loss (list of 100) | True bin / 512th bin votes; true above | Voting candidates |
|---|---|---|---|---|---|---|---|---|
| reference (`h5000_single_dircd12k_h25_b512` = `kbL`) | take 8, cap 1,024, 2.5 m, 10 deg | 106 / 0 / 0 | 512 | 149/160/169/173/174/175 | 153/170/172/174/175/175 | 26 / 3 | 17 / 7; 175 | 1.90 M |
| `ky_h5000_p10_dircd12k_t12nc_h17_f10n10_kbL_b512` | (a) take 12/12, no cap, 1.7 m, 10 deg | 102 / 0 / 0 | 512 | 149/162/165/167/170/170 | 146/164/167/170/170/170 | 30 / 5 | 24 / 9; 172 | 2.13 M |
| `ky_h5000_p10_dircd12k_t12nc_h20_f10n10_kbL_b2048` | take 12/12, no cap, 2.0 m, 10 deg | 105 / 0 / 0 | 512 | 149/164/172/175/176/176 | 151/170/175/176/176/176 | 16 / 12 | 33 / 12; 175 | 3.46 M |
| the same run | | | 2,048 | 139/161/176/184/185/187 | 143/170/184/186/187/187 | 16 / 1 | | |
| reference at 2,048 bins (`ky_h5000_single_dircd12k_h25_kbL_b2048`) | take 8, cap 1,024, 2.5 m, 10 deg | 106 / 0 / 0 | 2,048 | 145/163/170/177/180/181 | 146/169/179/181/182/183 | 19 / 2 | | 1.90 M |

Reading: take 12 on both sides without a cap gains a little in the engine (best 100 / 300 in tail order +2 / +1 at 512 bins, +5 / +5 at 2,048 bins), at 2.4 times the map triples and 1.8 times the voting candidates; the true bin gets twice the votes, but so do the chance bins (the 512th chosen bin 12 against 7), so as many true bins are chosen (175 of 204); at 1.7 m it is worse. Not run at 2,460 km2.

## 7. Commands

From the worktree root (`export BOREAS_ROOT=/home/leonard/git/ellipse-recog/data/boreas
WORK_ROOT=/home/leonard/git/ellipse-recog/data/work`; GPU jobs through the main checkout's
`scripts/tools/gpu_lock.sh shared`, every Python process through `scripts/tools/mem_run.sh`; `GPUGB` = the allocator
cap of one job, `KY_OMP` = its numpy threads):

    env -u PYTHONPATH uv run pytest -p no:warnings -q tests/test_attr_key.py          # key, layouts, ranges, host pool
    env -u PYTHONPATH uv run python scripts/aerial/ky_configs.py                      # configs/aerial/ky/*.toml
    bash scripts/aerial/ky_runs.sh same100 | ctl100 | eval100 | same100L              # section 3 (100 km2)
    python scripts/aerial/ky_compare.py --ref <reference tag> --tag <tag>             # array sameness and costs
    KY_GPU_GB=1 ... scripts/aerial/ky_prof.py --half 12500 --piece 12 --config <cfg> --modes none,bound,fixed15
    KY_GPU_GB=1 ... scripts/aerial/ky_prof.py --half 24800 --overlap 200 --piece 44 --config <cfg> --modes ...
    KY_GPU_GB=1 ... scripts/aerial/ky_load.py --half 12500 --piece 12                 # parts of a piece load
    KY_GPU_GB=1 ... scripts/aerial/ky_query.py --half 12500 --piece 12 --limit 30     # whole query, both configs
    KY_GPU_GB=3.5 ... scripts/aerial/ky_scan.py --specs inplace:fmt=none inplace:fmt=f32 inplace:sub=1,fmt=f32 \
        --keys bound diff fixed12 fixed15                                             # lookup alone, 100 km2
    GPUGB=2.5 bash scripts/aerial/ky_runs.sh m2_625 | m2_2460 | m2s_2460              # section 5
    GPUGB=2.5 bash scripts/aerial/ky_runs.sh m3_625 | m3d_625; V=kbL_t12q4k bash scripts/aerial/ky_resplit.sh
    GPUGB=3.5 bash scripts/aerial/ky_runs.sh t12_100c | ref100b2048 | t12q4k_b2048_625 # section 6
    ORDNFA=1 bash scripts/aerial/ky_eval.sh <tag> <run id>                            # CSVs, control, lists
    python scripts/aerial/ky_table.py <tag>:<run id> ...; python scripts/aerial/ky_binvotes.py <tag> ...
    SRC=<snapshot of src with links> bash scripts/limits/runs.sh \
        gs-validation:ky-id-gs-val:limits/limits_gs.toml:ours_gpu_tri_comb,v3_quat_nb_q8
    python scripts/limits/compare.py ky-id-gs-val:ours_gpu_tri_comb ref2-gpu-gs-val:ours_gpu_tri_comb

## 8. What does not work, what was not done, open decisions

What does not work (measured):
- The key alone does not make the lookup cheaper (section 4): the scan of the reference cells with recomputed
  descriptors is the cost, and a per-entry key test cannot skip whole entries; on the reference layout with stored
  descriptors the key kernel is even slower than the plain one (100 km2: about 100-110 against 72 ms; one more load per
  entry). Only the keyed sub-cells pay.
- The fixed keys (12 / 15 deg, relative to AB) are lossy (1.7% / 0.03% of the voting candidates) and give no gain.
- The `diff` key (direction differences) is lossless but weak: 2.3 times the enumerated pairs of `bound` (100 km2:
  24.5 M against 10.6 M), because the corner directions of a street grid agree with each other.
- Take 12 on both sides without a query cap (lead's request): small gain (section 6), 2.4 times the map; setting
  1.7 m / 10 deg is worse than the reference.
- 2,048 verified bins per piece: the list of 100 gets worse (625 km2, section 6).
- Whole-query times of runs at different hours are not comparable tonight: GPU time-sharing slowed choose and
  verification 6-30 times; only the interleaved measurements (sections 4, 5) compare layouts.

Not done:
- Strips at 2,460 km2 with the key (M2): the slot went to the lists of section 6.
- M3 variants at 625 km2: 2,048 query triples alone (with 8 neighbours an image forms about 1,200 triples, so 4,096
  equals 2,048), direction tolerance 15 deg, lookup tolerance 3 m, no stop list: stopped or not started when the
  lead's take-12 request and the t12q4k lists took the GPU (`ky_h12500_p5_dircd12k_h25_kbL_nostop_b512`: 1 of 25 pieces
  saved). The 10-neighbour variant at 2,460 km2 (`ky_h24800_p5o200_dircd12k_h25_kbL_t10q2k_b512`) was stopped after 30
  of 100 pieces (replaced by t12q4k; not evaluated).
- One map without pieces at 2,460 km2: not built (section 5).
- The keyed sub-cells with two key numbers in the coarse cells, a per-pair bound (tighter, lossless), one pass instead
  of count + write: not built (the lookup is no longer the main cost).
- The chance table stored with each piece (7.5 s of the 9 s piece load): not built.

Open decisions:
- Whether the aerial pieces switch to `extra['lookup'] = 'inplace:sub=1,fmt=f32'` with `dir_key = 'bound'` (same
  results, vote stage 6-9 times faster, 2.5-2.9 MB per km2 instead of 0.9-1.05 MB on the GPU).
- Whether t12q4k (12 query neighbours, 4,096 query triples) becomes the single-image setting for the lists of the image
  check (tune: +12 / +13 true places in the best 100 / 300 at 2,460 km2, 2.1 times the voting candidates); a report
  run is the user's decision.

## 9. One query through all 100 pieces at 2,460 km2 (lead's request, end of the night)

`scripts/aerial/ky_onequery.py` (`diag/ky_onequery_h24800.{txt,json}`): per piece one stop list and one chance table,
four engines on the same piece (reference setting and t12q4k, each with today's layout and with the layout + bound
key), every query run on every engine, twice, the faster run kept; the time of a query is the sum over the 100 pieces
(piece loads apart). Three tune queries (frames 616, 5216, 9841). Mine was the only job of this agent; on the GPU at
the same time (`diag/ky_onequery_gpu_{start,end}.txt`): the "tuples" agent (2 piece runs, image-check and RoMa
scoring, 97-100% GPU use), a rerun viewer and blender.

| Setting, layout | Whole query (s), frames 616 / 5216 / 9841 | Vote stage (s) | Choose (s) | Verification (s) |
|---|---|---|---|---|
| reference (take 8, cap 1,024, 2.5 m), today's layout | 21.6 / 19.5 / 20.5 | 9.9 / 7.5 / 8.1 | 1.2-1.4 | 3.7-4.0 |
| reference, layout + bound key | 12.0 / 11.8 / 12.6 | 1.1 / 0.84 / 0.89 | 0.93 | 4.0-4.3 |
| t12q4k (12 query neighbours, 4,096 triples), today's layout | 29.6 / 28.4 / 24.7 | 17.7 / 16.8 / 13.1 | 0.9-1.2 | 3.8-4.2 |
| t12q4k, layout + bound key | 13.7 / 14.3 / 13.2 | 1.8 / 1.7 / 1.5 | 0.95-1.0 | 4.0-4.6 |

The new layout makes a whole query 1.7 times faster for the reference setting (20.5 -> 12.1 s, mean of the three) and
2.0 times for t12q4k (27.5 -> 13.7 s); the vote stage 9-10 times. With the new layout t12q4k costs 13% more time than
the reference setting (with today's layout 34%). The rest of a query (6-7 s: the direction counts of 512 groups per
piece, the local terms, the running tops) and the verification (4 s) are now the cost. Piece loads (sum over 100):
stop list and chance table 685 s (shared), engine builds 23-29 s per config.
