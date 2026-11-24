# Directions and other attributes in the lookup key (agent "key", night 2026-11-24 to 2026-11-25)

Brief: `data/work/demos/_status/brief_key.md`; rules: `data/work/demos/_status/agent_rules_v5.md`. Progress:
`data/work/demos/_status/key.md`. Run ids `ky-*` (per-query files in `data/work/demos/aerial/results/`, piece runs in
`data/work/demos/aerial/pieces_runs/ky_*`). Tune part only (204 queries); no report run. All times were measured
while other agents used the GPU ("under load").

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
step. The codes are read before the map objects, so a triple that fails the key costs 3 coalesced byte loads instead
of the 3 object loads of the radius test.

**Kernels and order.** `gpu/cuda/lookup_key.cu` (new): the buckets of `lookup_inplace.cu` (cells of 2 x radius, one
warp per (probe, cell offset), entries in layout order, no sub-cells) with the key test before the radius test. The
pairs come in the reference order restricted to the pairs that pass the key, so a cap keeps the first such pairs;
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
- Needs the in-place lookup with plain map triples (`lookup=parse_spec('inplace:fmt=none')` or `fmt=f32`), no
  sub-cells, triples (width 3). `TripleBackend.run_compact` and `aerial/pieces.run_piece` use it when it is set;
  `TripleBackend.run` does not.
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
