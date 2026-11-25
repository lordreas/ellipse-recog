# Second geometric check of the best hypotheses, without images (agent "geo2", 2026-11-25)

Brief: `data/work/demos/_status/brief_geo2.md`; rules `agent_rules_v5.md`. Progress file:
`data/work/demos/_status/geo2.md`. Run ids and files: `g2`. Tune part only (204 queries); no report run.

The question of the user: can the method decide without any image, from a map that stores only corners? The check
re-scores the best N hypotheses of the hash vote with the corners alone. It reads the query corners, the map corners
near the hypothesis and the hypothesis pose. It reads no image, no tile and no ground truth.

## 0. Summary (tune part, 2,460 km2, triple lists with 12 query neighbours, tail order)

Found / near / wrong place / control queries accepted (threshold from the other half of the queries; own control in
brackets where it differs). N = 300 hypotheses per query.

| | Single images | Strips of 7 |
|---|---|---|
| true place among the best 300 (ORACLE) | 179 | 184 |
| true place first, list order | 97 | 75 |
| true place first after the check (score2) | **178** | **184** |
| found by the engine's rule, 8 bins per piece | 54 | 60 |
| score2, tail rule 1e-3 per query (the form of the image check) | **139 / 0 / 0 / 0** | **155 / 0 / 0 / 0** |
| score2, tail rule 1e-2 per query | 159 / 0 / 0 / 0 | 167 / 1 / 0 / 1 |
| score2, largest wrong score of the other half ("abs") | 161 / 1 / 0 / 2 | 169 / 1 / 0 / 1 |
| score2, largest wrong margin of the other half ("gap") | 154 / 0 / 0 / 2 | 178 / 1 / 0 / 1 (0) |
| image check of the best 300 (frozen gradient rule) | 178 | 184 |

- **Order: geometry is enough.** After the check, the true place is the first hypothesis in 178 of the 179 single
  images and in 184 of the 184 strips whose list holds it (list order: 97 and 75).
- **Decision: geometry is not enough for a safe rule at the same rate as the image check.** The rule of the image
  check (tail model, 1e-3 false acceptances per query) accepts 139 single images and 155 strips, with 0 wrong places
  and 0 of 204 control queries. Rules with lower thresholds find 159-178 but accept 1-2 control queries.
- **ORACLE:** the check started from the TRUE pose passes the 1e-3 threshold in only 137 of 204 single images and 163
  of 204 strips. The limit is the evidence in the corners (30-40 % found again, 160-230 corners per query), not the
  list and not the refit.
- **score2** = the soft count in both directions (query corners on map corners and map corners on query corners) as a
  log likelihood ratio against clutter of the local corner density and the local direction density. The local
  direction density (the chance of a direction agreement in a street grid is higher than 2 x 10 / 90 deg) gives most
  of the gain: 168 -> 175 first and 96 -> 117 found (single images, one direction only).
- **Cost:** 1.2-1.4 ms per hypothesis on one processor thread for the refit and score2 (0.4 s per query at N = 300);
  the map side needs the dense corners only: 11,600 corners per km2, 70 KB per km2 in a compact form of 6 bytes per
  corner (estimate; 279 KB per km2 as stored now), against 3.9 MB per km2 for the tiles of the image check.
- **625 km2** (single images): first 186 of 187; tail rule 1e-3 146 / 0 / 0 / 0, tail 1e-2 165 / 0 / 0 / 0.

## 1. Method

### 1.1 Data

- Hypothesis lists (no new vote): `results/pc-hyp1000-pc-tk2460-t12-g512-s0-ordnfa.npz` (single images) and
  `pc-hyp1000-pc-tk2460s-t12-g512-s3-ordnfa.npz` (strips of 7), the first 300 of 1,000 per query; controls
  `...-nim-ordnfa.npz` (flight pieces left out; every answer is false). Truth for the evaluation only: the
  `queries.npz` of the runs `ky_h24800_p5o200_dircd12k_h25_kbL_t12q4k_b512/s0` and
  `tk_h24800_p5o200_s3q8k_t12_kbL_b512/s3`.
- Query: the count set `d_harris05_d12k_ow4_z19` (Harris corners, 12,000 per km2, edge direction modulo 90 deg,
  strength = Harris response) of the drone image, or of the 7 images joined by the image motion
  (`queries.strip_points`), scaled by the rangefinder height. The number of corners equals `n_count` of the runs in
  every checked query (single 148-206, strips 141-288).
- Map: the same corner set over the whole map box, cached once as one file
  (`data/work/demos/aerial/cache/g2/countset_harris05_d12k_ow4_h24800.npz`, 28,594,731 corners: position, direction,
  strength; `scripts/aerial/g2_mapcache.py`, from the stored chunk files, no tile). A crop of a box equals
  `pieces.piece_count_set` for that box (1,483 of 1,483 corners checked). The check reads the corners within 24 m
  of the placed query.

### 1.2 The check (`src/ellipse_recog/aerial/check2.py`, `check2`)

1. **Refit.** From the hypothesis pose (heading, translation, scale 1 = rangefinder): unique matches with the
   direction test (each query corner takes its nearest map corner within the radius whose direction agrees within
   10 deg; each map corner keeps its closest query corner; the rule of `tri_gpu.DirCount`, checked equal), then a 2D
   similarity fit (least squares; scale limited to 0.93-1.03), 2 iterations at each radius 3, 2, 1 m.
2. **Counts** at the refined pose with the direction test at 2, 1.5, 1 and 0.7 m; residuals; the binomial tail of
   each count with the chance rate of `pc_order.py`, (1 - exp(-rho pi r^2)) f, where rho is the map density within
   20 m of each placed query corner (mean over the corners) and f = 20 / 90 (`t2` ... `t0p7`). Variant `d2`: f = the
   local share of map directions within 10 deg of the query direction.
3. **Soft count** (`llr`): per query corner, log((1 - pi_i) + pi_i sum_j N(d_ij; 0.75 m) G(dtheta_ij; 3.5 deg) /
   (rho_i c_j)), summed over the query corners. pi_i = 0.45 for the strongest third of the corners, 0.25 for the
   others (the chance of a partner at the true place); rho_i = local map density; c_j = 1 / 90 deg (uniform) or, in
   `llr_dd`, the local density of the map directions at the direction of map corner j (histogram of the crop, 36
   bins, smoothed, mixed with 10 % uniform). A query corner without a partner costs log(1 - pi_i). The reverse
   (`llr_rev`, `llr_rev_dd`): the same for the map corners inside the query box against the query corners.
   **score2 = `lsd` = `llr_dd + llr_rev_dd`.** The values sigma 0.75 m, 3.5 deg, 0.45 / 0.25 were read from the
   statistics of the true hypotheses of the tune part (median residual and direction error of the matches at the true
   place, share of strong and weak corners matched); they were not searched.
4. **Further statistics** (tested, section 4): continuous direction agreement of the matches (`dir_cos`, sum of
   cos 4 dtheta); share of strong query and map corners matched (`hit_strong`, `mhit_strong`); spatial spread of the
   matches (`spread`: occupied cells of a 4 x 4 grid of the query box); local coherence of the residuals ("objects":
   `coh_pairs` = pairs of matches 4-40 m apart whose residual vectors differ by less than 0.5 m, `coh_tri` = such
   triples); uniqueness under shift (`shz`, `shr`: the direction-tested pair count at the pose against shifts of
   6-16 m, as the image check compares its peak with a ring of shifts); ring uniqueness of score2 for the 10 best
   hypotheses (`g2_ring.py`: score2 at the pose against 36 shifted and 2 turned poses).

### 1.3 Order, decision and evaluation (`scripts/aerial/g2_eval.py`)

The first N hypotheses of the list are ordered by a statistic; the first is the answer, at its refined pose. Rules,
each with its threshold from one half of the queries (even / odd index) applied to the other half:
- `tail`: the exponential tail of the scores of all wrong hypotheses (beyond 50 m) of the calibration half, fitted
  above their 99th percentile, threshold for 1e-3 (or 1e-2) false acceptances per query with N wrong hypotheses
  (the frozen form of the image check, `docs/sat_imgcheck.md` section 2); the larger of the in-map and control
  thresholds.
- `abs`: the largest score of a chosen wrong place (in-map) or of a control answer of the calibration half.
- `gap`: the same for the margin to the best hypothesis farther than 10 m from the answer.
Labels (evaluation only): found = 10 m and 5 deg (refined pose), wrong place = beyond 50 m. "True place first" = the
answer is found. "True in N" = a hypothesis of the first N is within 10 m and 5 deg by its list pose. Own control (in
brackets): the in-map list with every hypothesis within 50 m of the truth removed.

## 2. Checks

- Crop of the cached corner set = `piece_count_set` (1,483 of 1,483 corners); query count sets = `n_count` of the runs
  (24 of 24 sampled queries); the unique match = `DirCount` (72 of 72 hypotheses; and `tests/test_check2.py` on
  generated data); the count at the list pose is within 0-3 of the list count (the list counts at the pooled pose).
- Tests (`tests/test_check2.py`, 5): match = DirCount, the similarity fit and its scale limit, the crop, the refit of
  a perturbed pose with a 3 % scale error on a generated scene (0.5 deg, 0.4 m, 0.01), score2 at the pose = the ring
  centre value.
- The per-query files were recounted from the CSV (found, near, wrong place, control) for every row of section 5.
- The re-scored lists: the first hypothesis is true in 178 / 184 queries (the same as the evaluation); score2 is
  sorted.

## 3. M1: refit and counts only (score `t2`, the tail of the count at 2 m)

| Single images / strips | N | True place first | abs | gap | tail 1e-3 |
|---|---|---|---|---|---|
| list order | 100 / 300 | 97 / 75 | - | - | - |
| recount at the list pose, local density (`nore`) | 300 | 137 / 159 | 84/0/0/1 / 58/0/0/1 | 106/0/0/2 / 86/0/0/2 | 67/0/0/0 / 62/0/0/1 |
| refit, no scale (`rt`) | 300 | 147 / 164 | 67/0/0/1 / 69/0/0/2 | 94/0/0/1 / 107/0/0/3 | 63/0/0/0 / 64/0/0/1 |
| refit with scale 0.93-1.03 (`rts`) | 100 | 153 / 165 | 84/0/0/1 / 80/0/0/1 | 99/0/0/1 / 111/0/0/1 | 68/0/0/0 / 71/0/0/1 |
| refit with scale 0.93-1.03 (`rts`) | 300 | 155 / 169 | 86/0/0/1 / 81/0/0/1 | 109/0/0/1 / 108/0/0/2 | 73/0/0/0 / 73/0/0/1 |

- The recount at the list pose with the density at each query corner already moves the true place first in 137 / 159
  queries (list 97 / 75). The refit adds 10 / 5, the scale another 8 / 5.
- From the true pose (ORACLE) the refit gives a scale of 0.991 (quartiles 0.982-1.002; strips 0.996, 0.986-1.002);
  no query reaches the limits 0.93 / 1.03; the count at 2 m rises from 51 to 57.5 (median; strips 68 to 72) and at
  1 m from 23 to 31 (24 to 34).
- With counts alone every max rule accepts 1-3 control queries on the counted half. The tail rule finds 62-73; it
  accepts 0 control queries for single images and 1 for strips (frame 5791).

## 4. More evidence from the same corners (N = 300; found / near / wrong / control)

| Statistic | Single: first | tail 1e-3 | abs | gap | Strips: first | tail 1e-3 | abs | gap |
|---|---|---|---|---|---|---|---|---|
| count at 2 m (`c2`) | 108 | 4/0/0/0 | 20/0/1/1 | 62/0/0/2 | 117 | 4/0/0/0 | 31/0/0/2 | 60/0/0/3 |
| tail at 2 m (`t2`) | 155 | 73/0/0/0 | 86/0/0/1 | 109/0/0/1 | 169 | 73/0/0/1 | 81/0/0/1 | 108/0/0/2 |
| tail with the local direction share (`d2`) | 154 | 76/0/0/0 | 102/0/1/2 | 112/0/1/3 | 176 | 106/0/0/0 | 135/0/0/3 | 146/0/0/1 |
| soft count, uniform direction (`llr`) | 168 | 96/0/0/0 | 115/0/0/1 | 150/0/0/3 | 178 | 105/0/0/0 | 121/0/0/1 | 156/0/0/1 |
| soft count, local direction (`llr_dd`) | 175 | 117/0/0/0 | 143/1/0/1 | 139/0/0/1 | 183 | 143/0/0/0 | 164/0/0/1 | 162/0/0/1 |
| reverse soft count (`llr_rev`) | 163 | 75/0/0/0 | 97/0/1/2 | 121/0/0/2 | 172 | 88/0/0/0 | 115/0/0/1 | 141/0/0/2 |
| reverse, local direction (`llr_rev_dd`) | 169 | 104/0/0/0 | 144/0/1/1 | 158/0/0/1 | 179 | 109/0/0/0 | 152/0/0/3 | 155/0/0/2 |
| both, uniform direction (`llr_sym`) | 172 | 96/0/0/0 | 113/0/1/1 | 142/0/0/1 | 177 | 108/0/0/0 | 131/0/0/2 | 164/0/0/1 |
| **both, local direction (`lsd` = score2)** | **178** | **139/0/0/0** | 161/1/0/2 | 154/0/0/2 | **184** | **155/0/0/0** | 169/1/0/1 | 178/1/0/1 |
| score2 without the strength prior (0.35 for all) | 178 | 133/0/0/0 | 162/1/1/1 | 149/0/0/2 | 183 | 152/0/0/0 | 169/0/0/1 | 175/1/0/2 |
| continuous direction agreement (`dir_cos`) | 107 | 7/0/0/0 | 20/0/1/1 | 68/0/0/1 | 116 | 10/0/0/0 | 36/0/0/2 | 62/0/0/3 |
| strong query corners matched (`hit_strong`) | 117 | 9/0/0/0 | 44/0/1/2 | 77/0/2/5 | 134 | 6/0/0/0 | 53/0/2/3 | 96/0/0/1 |
| spatial spread (`spread`) | 83 | 0 | 0 | 5/0/0/0 | 79 | 0 | 0 | 6/0/1/2 |
| local coherent pairs (`coh_pairs`) | 121 | 19/0/0/0 | 46/0/1/1 | 75/0/0/0 | 82 | 9/0/0/0 | 28/0/0/1 | 41/0/0/0 |
| local coherent triples (`coh_tri`) | 65 | 4/0/0/0 | 7/0/1/1 | 9/0/0/3 | 29 | 0/0/1/1 | 0/0/2/2 | 0/0/1/1 |
| uniqueness under shift (`shz`) | 159 | 52/0/0/0 | 93/0/1/1 | 123/0/1/4 | 175 | 103/0/0/0 | 114/0/0/1 | 98/0/0/1 |
| shift ratio (`shr`) | 153 | 18/0/0/0 | 46/0/2/3 | 83/0/2/3 | 169 | 65/0/1/1 | 69/0/1/1 | 87/1/1/2 |

What separates:
- **Continuous position and direction terms with the local density** (soft count against the count): first 155 ->
  168 (single), 169 -> 178 (strips).
- **The local direction density** as the chance of a direction agreement: +7 / +5 first and +21 / +38 found by the
  tail rule for the one-way soft count. Most look-alikes are places where query and map share a dominant direction.
- **The reverse direction** (map corners in the footprint without a query corner): alone weaker, but the sum of both
  directions gives the best order (178 / 184) and the best tail-rule count.
- **The strength prior** (strong corners are found again more often: 0.49 against 0.29 at the true place): +6 / +3 by
  the tail rule.
- Not separating alone: the continuous direction agreement of the matches (the direction is used better inside the
  soft count), the spread, the local coherence ("objects": the residuals of neighbouring true matches are not more
  coherent than 0.5 m; coherent triples at a chance place are as frequent), the share of strong corners matched.
- **Uniqueness under shift** is weaker for the order but is a different signal: the control look-alikes of the max
  rules have low uniqueness (shz 2.4-4.9 against 8.5 median at the true answers). Two-statistic gates (score2 with
  uniqueness, margin or ring uniqueness) separate at most 2-5 more true answers than score2 alone when the
  thresholds are fitted on all queries (single 161 -> 163-166; strips 168, or 178 with the margin alone -> 177-182);
  not used.

## 5. Order and decision with score2 (found / near / wrong place / control accepted (own control))

| Map, query | N | True in N | True first | tail 1e-3 | tail 1e-2 | abs | gap | Geometry rule | Image check |
|---|---|---|---|---|---|---|---|---|---|
| 2,460 km2, single | 100 | 172 | 171 | 137/0/0/0 (0) | 153/0/0/0 (0) | 154/1/0/1 (1) | 148/0/0/1 (1) | 54 | 171 |
| 2,460 km2, single | 300 | 179 | 178 | 139/0/0/0 (0) | 159/0/0/0 (0) | 161/1/0/2 (2) | 154/0/0/2 (2) | 54 | 178 |
| 2,460 km2, strips | 100 | 178 | 178 | 149/0/0/0 (0) | 162/1/0/0 (0) | 169/1/0/2 (2) | 169/1/0/1 (1) | 60 | 178 |
| 2,460 km2, strips | 300 | 184 | 184 | 155/0/0/0 (0) | 167/1/0/1 (1) | 169/1/0/1 (1) | 178/1/0/1 (0) | 60 | 184 |
| 625 km2, single | 100 | 186 | 186 | 147/0/0/0 (0) | 165/1/0/0 (0) | 175/1/0/2 (2) | 167/0/0/1 (2) | - | 185 |
| 625 km2, single | 300 | 187 | 186 | 146/0/0/0 (0) | 165/0/0/0 (0) | 170/1/0/1 (1) | 166/0/0/2 (2) | - | 185 |

(Image check: `docs/scale_plan.md` 10.20, same lists, frozen gradient rule.)

- 0 wrong place in every row. The near answers are frame 10416 (single, 1.4 m and 5.07 deg) and frame 12891 (strips,
  0.7 m and 7.5 deg; the same frame is the near answer of the image check).
- **Thresholds** of the tail rule (score2, 2,460 km2, N = 300): single 86.7 / 92.3, strips 67.7 / 76.2 (the two
  halves). Largest score2 of the 61,000 wrong hypotheses of each list: 60.1 single, 47.2 strips; median score2 of the
  true answers 136 / 130. The exponential tail fitted at the 99th percentile over-estimates the far tail (1e-2 would
  be 67-72 for single images, above every observed wrong score); the rule keeps the frozen form.
- **Control acceptances of the max rules:** single images: frames 1816 and 1866 (both even, the same area, two places
  17 and 24 km away; score2 58.5 and 60.1 against the threshold 58.3 of the odd half); strips: frame 10516 (abs) and 5541
  (gap, score2 -10 with a margin of 30). Their uniqueness under shift is low (shz 2.4-4.9, shift ratio 1.0-1.2):
  places with repeated structure. The own control gives the same thresholds (it adds no larger value).

## 6. ORACLE diagnosis (truth for the diagnosis only; `scripts/aerial/g2_diag.py`, `results/g2-diag-*.csv`)

**True place in the list but not first after the check** (score2, N = 300): 2 single images, 0 strips.
- Frame 9616: the true hypothesis (rank 39 of the list, list pose 4.0 m and 2.5 deg off) ends at 3.7 m and 3.7 deg
  after the refit, score2 -22; the check started from the true pose gives 39.8, above the answer (18.0, a place 19 km
  away). Reason: pose error of the list; the refit from 4 m does not converge.
- Frame 10441: the true hypothesis is first in the list and refined to 0.1 m, score2 51.9 against 56.2 for a place
  16.5 km away; from the true pose 64.9 (scale 1.02 against 0.98 from the list pose). Reason: few corners (114) and a
  local optimum of the refit in scale.

**True answer refused by the tail rule** (score2, N = 300; medians, refused against accepted):

| | Single refused (39) | Single accepted (139) | Strips refused (29) | Strips accepted (155) |
|---|---|---|---|---|
| score2 | 69 | 152 | 47 | 142 |
| query corners | 166 | 183 | 207 | 228 |
| matched at 2 m / share | 46 / 0.29 | 68 / 0.39 | 58 / 0.30 | 82 / 0.37 |
| strong corners matched | 0.38 | 0.54 | 0.42 | 0.55 |
| map density per km2 | 17,400 | 17,700 | 17,600 | 17,300 |
| local direction share (10 deg) | 0.61 | 0.58 | 0.61 | 0.55 |

The refused true answers have fewer corners and fewer of them found again, and a slightly more dominant direction.
The scale and the heading are not the reason: from the true pose the refit scale is inside 0.968-1.017 (5-95 %) and
no query reaches the limits.

**What the corner-only map can reach** (the check started from the TRUE pose of every query, against the same
thresholds): tail 1e-3: 137 single images and 163 strips of 204; tail 1e-2: 162 / 195; abs: 177 / 196. The tail rule
finds 139 / 155 now, so a better list would add little under the safe threshold. Of the 25 single images (20 strips)
without the true place among the 300, only 3 (6) would pass the 1e-3 threshold from the true pose.

## 7. Re-scored lists (for the agent "seq")

`results/pc-hyp1000-g2-tk2460-t12-s0-rts.npz`, `...-s0-nim-rts.npz` (single images), `pc-hyp1000-g2-tk2460s-t12-s3-rts.npz`,
`...-s3-nim-rts.npz` (strips): the first 300 hypotheses of the input list sorted by score2. Keys of the input lists
(`frame, count, votes, t, head, piece, score`) with `t`, `head` = the refined pose, `count` = the refit count at 2 m,
`score` = the old list score; plus `score2`, `scale` (refined, relative to the rangefinder scale), `old_index`,
`count_list`, `score2_expr`. The first hypothesis is true in 178 / 184 queries.

## 8. Cost

- **Time per hypothesis** (one processor thread, `nice 10`, under load: two other agents, load average 8-10):
  crop and tree 0.12-0.15 ms, refit 0.55-0.60 ms, score2 0.55-0.65 ms; together 1.2-1.4 ms (single / strips). The full
  statistics of section 4: 2.8-3.2 ms (timing sample) and 3.6-4.3 ms median in the runs with 5 processes. Per query at
  N = 300: 0.37-0.42 s for refit and score2 on one thread (N = 100: 0.12-0.14 s). The ring of section 4: 18-28 ms per
  hypothesis (not used).
- **A kernel** (not built): per hypothesis about 200 query corners x 16 map neighbours x 8 passes = 26,000 pair
  terms; 300 hypotheses per query = 8 million pair terms. On the GPU this is well below 10 ms per query (estimate,
  not measured); the map corners are already sorted in 120 m cells for a gather.
- **Host memory:** the corner set of 2,460 km2 takes 0.92 GB in memory (float64 positions, as now); one run with
  5 processes stayed below the 10 GB limit.
- **Map per km2:** 11,623 corners per km2 (28.6 million in 2,460 km2). As stored now 24 bytes per corner = 279 KB per
  km2 (686 MB). The check needs position, direction and a strength rank: 2 x 16 bits of position in a 120 m cell,
  8 bits of direction, 8 bits of strength = 6 bytes per corner = 70 KB per km2 = 0.17 GB for 2,460 km2 (estimate of a
  format, not built). The image check needs the tiles: 3.9 MB per km2 (9.7 GB).

## 9. What does not work, what was not done, open decisions

- **The safe decision stays below the image check:** 139 / 155 against 178 / 184 found (tail rule 1e-3). Lower
  thresholds (1e-2, max rules) find 159-178 but accept 1-2 of 204 control queries on the counted half (look-alikes in
  areas of repeated structure, frames 1816, 1866, 10516, 5541).
- Spread, local coherence (the satellite form of the object check), the continuous direction agreement alone and the
  share of strong corners do not separate better than the count.
- Two-statistic gates (uniqueness under shift, ring uniqueness, margin) gain 2-5 in-sample; not used.
- score2 divided by sqrt(n), sqrt(n + map corners in the footprint) or n: tail rule 90-115 single images and
  138-149 strips against 139 / 155; no gain.
- Not done: other corner attributes stored in the chunk files (polarity, second direction, coherence; a corner-only
  map could store them, but they are not "points, directions, strength"); line segments (`lsd025` covers only a small
  area); a GPU kernel; strips at 625 km2 (no list); the merged pair lists (defect being fixed).
- Open decisions for the user: (1) whether the check replaces the image check with the tail rule 1e-3 (139 / 155,
  0 wrong, 0 control) or a lower rate (1e-2: 159 / 167, one control acceptance for strips); (2) whether score2 and the
  tail rule are frozen as they are for a report-part run (all values were chosen on the tune part after these counts
  were seen; only the thresholds come from the other half); (3) whether the agreement of consecutive queries (agent
  "seq", on the re-scored lists) is combined with the check.

## 10. Commands (from the worktree root)

    export WORK_ROOT=/home/leonard/git/ellipse-recog/data/work
    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/aerial/g2_mapcache.py      # corner cache, once
    bash scripts/aerial/g2_runs.sh tk2460 300            # check2 of the 4 lists, variants rts nore rt (VARS=...)
    VARS="nostr=prior_strong=0.35,prior_weak=0.35" bash scripts/aerial/g2_runs.sh tk2460 300
    bash scripts/aerial/g2_oracle.sh tk2460              # ORACLE: check2 from the true pose
    bash scripts/aerial/g2_ring.sh tk2460 rts            # ring uniqueness of the 10 best hypotheses
    bash scripts/aerial/g2_625.sh                        # 625 km2, single images
    M="scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python"
    $M scripts/aerial/g2_eval.py --name tk2460-t12-s0-rts --N 100 300 --scores lsd --rules tail tail1e-2 abs gap --csv lsd
    $M scripts/aerial/g2_eval.py --name tk2460s-t12-s3-rts --N 100 300 --scores lsd --rules tail tail1e-2 abs gap --csv lsd
    $M scripts/aerial/g2_eval.py --name tk2460-t12-s0-rts --N 100 300 --scores list t2 tsum --csv t2   # M1
    $M scripts/aerial/g2_eval.py --name tk2460-t12-s0-rts --N 300 --scores lsd --write-list lsd       # re-scored lists
    $M scripts/aerial/g2_diag.py --name tk2460-t12-s0-rts --score lsd                                # ORACLE diagnosis
    $M scripts/aerial/g2_eval.py --name tk625-t12-s0-rts --N 100 300 --scores lsd --rules tail tail1e-2 abs gap --csv lsd

Per-query files: `results/g2-<list>-rts-<score>-n<N>-<rule>.csv` and the control's `g2-<list>-nim-rts-...csv`
(`frame, half, N, rule, thr, chosen, score2, margin, accepted, te, re, found, near, wrong_place, true_in_N,
true_first, list_first_true, scale, count2, own_accepted`); statistics `results/g2-stats-*.npz`; ORACLE
`results/g2-oracle-*.npz`; ring `results/g2-ring-*.npz`; summaries `results/g2-*.json`.
