# M11: sensitivity of the fixed engine values (2026-12-26)

Question (simulated review 2026-12-26, finding F13, experiment E4; open item M11): the engine has fixed values (vote
bins, neighbours per landmark, gates, count radius, number of hypotheses and others). No result shows what happens
when one of them moves. Here each value is moved alone, on development data only. This is a measurement, not a
tuning: no default changed, and no value here may be used to choose a new default. No change under `src/`.

Commands:

```
scripts/proof/sensitivity_chain.sh                                    # mirror maps, all runs, tables
env -u PYTHONPATH uv run python scripts/proof/sensitivity.py table    # tables again from the stored runs
```

Runs, map-only files, `summary.json` (every cell and every false answer), `table.md`:
`/media/leonard/T9/ellipse-recog/sensitivity/` (3.0 GB, of which 1.2 GB copies of the default engine caches).

## 1. Terms

- **Final design**: single scan `ours_uf` ([final_design_f.md](../final_design_f.md)). Answer if S >= 3, G >= 3 and
  F >= 3.7 with the statistics of the map's own views.
- **Value, step**: one fixed value of the engine or of the decision; each value is set to about 0.5, 0.75, 1.5 and 2
  times its default (integers: nearest sensible step). **Inner steps**: the second and third step of each list
  (about 0.75 and 1.5 times). All other values stay at their defaults.
- **Map-only step, views**: every map keyframe runs as a query against its own map; hypotheses within 30 m are
  dropped; best count b, lead l and object count o of the first 5 remaining hypotheses
  ([map_null.md](../map_null.md) sections 5, 17).
- **theta, delta**: the count and the lead at which the tail model of the own map reaches 1e-3
  (`map_statistics.level`), raw units (counts).
- **Found / near / wrong / refused**: answer within 2 m and 5 deg of the truth / other answer within 15 m / answer
  more than 15 m from the truth / no answer. **Control answer**: any answer to a query against the map of another
  place. Wrong and control answers are **false answers**.
- **Sensitive** (rule of the brief): the found count changes by more than 5 % at an inner step on one of the two
  sets, or a false answer appears. 5 % is 39 queries on NCLT (789 found) and 13 on MulRan (264 found).

## 2. Data and sample

- **NCLT 2012-05-26** against the map 2012-01-15 (3,549 views); control: the same drive against the KITTI 00 map
  (1,542 views). **MulRan Riverside03** against Riverside01 (2,338 views); control: against DCC01 (2,044 views).
  Development data ([final_design_f.md](../final_design_f.md) section 1).
- The sample of the tilt test ([tilt_test.md](tilt_test.md) section 3): 1,000 own queries per set, seed 20261226;
  all control queries (564 NCLT, 531 MulRan). Single scan only; the accumulated query was not run (time).
- Query landmarks from the stored landmark cache (the same landmarks as the stored rows).

## 3. Method

Three kinds of values:

| Kind | Values | What runs again |
|---|---|---|
| map side | neighbours `take`, triple span limits `neighborhood_radius`, `min_span`, `max_span`, stop list `map_select.drop` | map triples (engine cache) built again from the stored landmark map; map-only step on both maps of the set; queries |
| query side | all other engine values, the count check radius and gate, the moved copies | map-only step on both maps (the value changes the counts of the views); queries |
| decision | candidates of the count check `top`, other place `other_m`, exclusion radius, tail start | `top`, `other_m`: queries again, view statistics from the stored default views (the view files hold the counts of all 50 hypotheses); exclusion radius and tail start: stored default views and rows only |

- The thresholds of a changed run always come from the changed map's own views: that is the method. The control map
  of each set is treated the same way, so every control query is decided with its control map's own new statistics.
- Values are set in a copy of the configuration row (`ours_uf_nclt` for NCLT, `ours_uf_car` for MulRan) in memory.
  Two values have no method parameter that reaches the code and are set as module constants in the script's
  process (no source change): the moved copies of the count check (`lmrules.PERTURB`; the option `lmrule.perturb`
  exists but `ours_gpu._decide_lm` does not pass it on) and the other place of the view statistics
  (`map_statistics.OTHER_PLACE`, set together with `lmrule.other_m`).
- `lm_top` steps: 3, 4, 8, 10 (default 5). `groups` steps: 25, 38, 64 (default 50; the kernels hold at most 64
  groups). `tail_q` steps: tail start 0.95, 0.925, 0.85, 0.8 (tail share 0.1 times 0.5, 0.75, 1.5, 2). `pool_radii`:
  factor on (4.0, 0.8, 0.8) m. `perturb_shift`: the 6 m shift of the moved copies (the diagonal 4.2 m scaled with it;
  the turns stay).
- `hash_radius`: lookup radius only. The stop list keeps its stored map triples (cells of 1.6 m); the sub-cell layout
  is built again for each radius.
- `take` 12 and 16: the query triples are formed by the host path of `backend_tri` (the kernel holds at most 8
  neighbours); the map triples by the engine's map rule as for every map.
- Maps: copies of the four landmark maps and their default engine caches on the T9; new caches and layouts of a
  variant are written there and deleted after its job.
- 174 jobs (one per value, step and set) in three streams under the shared GPU lock; 2.5 h wall (14:39 to 17:10).
  A job ran the map-only step on two maps (30-134 s per map) and 1,000 + 531-564 queries.

## 4. Check: the default run equals the stored rows

| Set | Queries | pick, s, g, pose equal | views equal (index, 50 counts, positions, object counts) | S, G equal (dev.pkl) | decision equal (tilt test, 0 deg) |
|---|---|---|---|---|---|
| NCLT own | 1,000 | 1,000 (largest difference 0) | 3,549 of 3,549 (0) | 1,000 (0) | 1,000 |
| NCLT control | 564 | 564 (0) | 1,542 of 1,542 (0) | 564 (0) | 564 |
| MulRan own | 1,000 | 1,000 (0) | 2,338 of 2,338 (0) | 1,000 (0) | 1,000 |
| MulRan control | 531 | 531 (0) | 2,044 of 2,044 (0) | 531 (0) | 531 |

The stored KITTI 00 map-only file (control map of NCLT) has no object count; the new default views of that map do,
so the NCLT control queries are decided here with three tests. Their counts equal the stored file, and no control
query is answered with two or with three tests.

## 5. Results

Entries: found / near / wrong / refused among the 1,000 own queries; control answers among 564 (NCLT) and 531
(MulRan) control queries; theta and delta of the own map. Default: NCLT 789 / 0 / 0 / 211, 0 control answers,
theta 27.03, delta 16.11; MulRan 264 / 162 / 0 / 574, 0, 48.67, 30.56. MulRan has many near answers at every step:
the Riverside03 truth is offset against the map drive ([truth_corrected.md](truth_corrected.md)); this is the same
in the stored rows.

### 5.1 The values named in M11

| Value (default) | Step | NCLT | ctl | theta, delta | MulRan | ctl | theta, delta |
|---|---|---|---|---|---|---|---|
| vote bin, m (3.0) | 1.5 | 772 / 0 / 0 / 228 | 0 | 27.52, 16.68 | 260 / 157 / 0 / 583 | 0 | 45.13, 34.29 |
| | 2.25 | 765 / 1 / 0 / 234 | 0 | 28.02, 17.02 | 257 / 152 / 0 / 591 | 0 | 49.30, 31.16 |
| | 4.5 | 771 / 0 / 0 / 229 | 0 | 27.50, 17.58 | 259 / 158 / 0 / 583 | 0 | 50.11, 30.64 |
| | 6.0 | 787 / 0 / 0 / 213 | 0 | 26.60, 15.78 | 256 / 174 / 1 / 569 | 0 | 48.34, 27.47 |
| vote bin, deg (10) | 5 | 784 / 0 / 0 / 216 | 0 | 27.09, 15.84 | 268 / 170 / 0 / 562 | 0 | 47.52, 30.04 |
| | 7.5 | 776 / 0 / 0 / 224 | 0 | 27.98, 16.69 | 262 / 162 / 1 / 575 | 0 | 48.74, 27.63 |
| | 15 | 781 / 0 / 0 / 219 | 0 | 27.43, 16.60 | 267 / 173 / 0 / 560 | 0 | 48.24, 29.45 |
| | 20 | 794 / 0 / 0 / 206 | 0 | 27.18, 15.77 | 254 / 164 / 0 / 582 | 0 | 49.99, 29.90 |
| neighbours `take` (8), map side | 4 | 700 / 1 / 0 / 299 | 0 | 23.50, 13.27 | 180 / 160 / 0 / 660 | 0 | 42.83, 29.07 |
| | 6 | 760 / 0 / 0 / 240 | 0 | 29.14, 16.60 | 277 / 206 / 0 / 517 | 0 | 50.87, 29.98 |
| | 12 | 766 / 1 / 0 / 233 | 0 | 25.12, 14.94 | 162 / 67 / 0 / 771 | 0 | 44.39, 29.35 |
| | 16 | 745 / 2 / 0 / 253 | 0 | 22.44, 14.00 | 101 / 78 / 2 / 819 | 0 | 42.81, 23.70 |
| candidate gate, m (0.5) | 0.25 | 752 / 0 / 0 / 248 | 0 | 28.05, 15.43 | 236 / 160 / 1 / 603 | 0 | 45.30, 28.39 |
| | 0.375 | 789 / 0 / 0 / 211 | 0 | 26.67, 16.44 | 259 / 169 / 0 / 572 | 0 | 49.01, 30.20 |
| | 0.75 | = default | 0 | = | = default | 0 | = |
| | 1.0 | = default | 0 | = | = default | 0 | = |
| regroup radius, m (1.5) | 0.75 | 779 / 0 / 0 / 221 | 0 | 27.49, 16.60 | 251 / 152 / 0 / 597 | 0 | 49.23, 32.34 |
| | 1.125 | 785 / 0 / 0 / 215 | 0 | 26.80, 15.57 | 264 / 153 / 0 / 583 | 0 | 49.57, 31.60 |
| | 2.25 | 798 / 0 / 0 / 202 | 0 | 26.65, 14.95 | 262 / 164 / 1 / 573 | 0 | 49.09, 27.99 |
| | 3.0 | 787 / 0 / 0 / 213 | 0 | 27.16, 15.83 | 265 / 165 / 1 / 569 | 0 | 49.08, 28.79 |
| group count radius, m (0.8) | 0.4 | 783 / 0 / 0 / 217 | 0 | 26.67, 14.65 | 239 / 152 / 1 / 608 | 0 | 48.21, 27.07 |
| | 0.6 | 793 / 0 / 0 / 207 | 0 | 27.18, 15.29 | 254 / 161 / 0 / 585 | 0 | 49.09, 29.11 |
| | 1.2 | 797 / 0 / 0 / 203 | 0 | 26.24, 16.24 | 257 / 163 / 0 / 580 | 0 | 49.52, 31.69 |
| | 1.6 | 802 / 0 / 0 / 198 | 0 | 25.78, 16.03 | 269 / 166 / 0 / 565 | 0 | 48.86, 32.03 |
| hypotheses `groups` (50) | 25 | 788 / 0 / 0 / 212 | 0 | 26.19, 16.21 | 257 / 160 / 0 / 583 | 0 | 48.49, 30.11 |
| | 38 | 785 / 0 / 0 / 215 | 0 | 27.02, 16.23 | 253 / 162 / 0 / 585 | 0 | 49.23, 30.29 |
| | 64 | 787 / 0 / 0 / 213 | 0 | 27.41, 16.17 | 255 / 161 / 0 / 584 | 0 | 50.22, 30.78 |
| count check gate, m (1.5) | 0.75, 1.125, 2.25, 3.0 | = default at every step | 0 | = | = default | 0 | = |
| count check radius, m (0.3) | 0.15 | 356 / 0 / 0 / 644 | 0 | 9.71, 6.88 | 1 / 2 / 0 / 997 | 0 | 24.83, 10.07 |
| | 0.225 | 699 / 0 / 0 / 301 | 0 | 17.23, 10.72 | 142 / 93 / 3 / 762 | 0 | 31.77, 16.73 |
| | 0.45 | 830 / 0 / 0 / 170 | 0 | 44.96, 24.53 | 296 / 197 / 0 / 507 | 0 | 92.28, 55.32 |
| | 0.6 | 824 / 1 / 0 / 175 | 0 | 55.24, 29.45 | 294 / 215 / 0 / 491 | 0 | 122.63, 77.48 |
| count check candidates `top` (5), decision | 3 | 788 / 0 / 0 / 212 | 0 | 27.31, 19.15 | 242 / 149 / 0 / 609 | 0 | 49.35, 39.26 |
| | 4 | 783 / 0 / 0 / 217 | 0 | 27.34, 17.31 | 261 / 157 / 0 / 582 | 0 | 48.45, 35.63 |
| | 8 | 795 / 0 / 0 / 205 | 0 | 26.71, 14.74 | 255 / 157 / 0 / 588 | 0 | 50.05, 28.49 |
| | 10 | 798 / 0 / 0 / 202 | 0 | 26.76, 13.92 | 255 / 157 / 0 / 588 | 0 | 49.98, 27.91 |
| other place of the lead, m (5), decision | 2.5 | 789 / 0 / 0 / 211 | 0 | 27.03, 15.39 | 264 / 162 / 1 / 573 | 0 | 48.67, 26.76 |
| | 3.75 | 788 / 0 / 0 / 212 | 0 | 27.03, 15.62 | 264 / 162 / 1 / 573 | 0 | 48.67, 27.55 |
| | 7.5 | 791 / 0 / 0 / 209 | 0 | 27.03, 16.45 | 262 / 163 / 0 / 575 | 0 | 48.67, 31.69 |
| | 10 | 792 / 0 / 0 / 208 | 0 | 27.03, 16.97 | 258 / 155 / 0 / 587 | 0 | 48.67, 36.37 |

### 5.2 Other hand-set values with a parameter

| Value (default) | Step | NCLT | ctl | theta, delta | MulRan | ctl | theta, delta |
|---|---|---|---|---|---|---|---|
| lookup radius r, m (0.8) | 0.4 | 713 / 0 / 0 / 287 | 0 | 28.27, 16.03 | 170 / 94 / 1 / 735 | 0 | 45.17, 26.38 |
| | 0.6 | 746 / 0 / 0 / 254 | 0 | 28.40, 16.00 | 242 / 140 / 1 / 617 | 0 | 47.83, 30.11 |
| | 1.2 | 803 / 0 / 0 / 197 | 0 | 25.27, 15.06 | 250 / 162 / 0 / 588 | 0 | 48.34, 33.83 |
| | 1.6 | 801 / 0 / 0 / 199 | 0 | 23.22, 14.22 | 240 / 147 / 0 / 613 | 0 | 45.47, 33.70 |
| pooled-fit radii (4.0, 0.8, 0.8 m), factor | 0.5 | 777 / 0 / 0 / 223 | 0 | 27.48, 16.03 | 242 / 149 / 0 / 609 | 0 | 50.73, 32.71 |
| | 0.75 | 788 / 0 / 0 / 212 | 0 | 27.26, 15.97 | 250 / 163 / 0 / 587 | 0 | 49.52, 31.34 |
| | 1.5 | 789 / 0 / 0 / 211 | 0 | 26.63, 15.06 | 246 / 156 / 0 / 598 | 0 | 49.39, 31.26 |
| | 2.0 | 778 / 0 / 0 / 222 | 0 | 26.92, 15.68 | 253 / 157 / 0 / 590 | 0 | 49.09, 30.40 |
| final refit radius, m (0.4) | 0.2 | 793 / 1 / 0 / 206 | 0 | 24.55, 14.85 | 251 / 154 / 0 / 595 | 0 | 47.81, 31.02 |
| | 0.3 | 791 / 0 / 0 / 209 | 0 | 26.62, 15.53 | 257 / 162 / 0 / 581 | 0 | 48.19, 31.46 |
| | 0.6 | 786 / 0 / 0 / 214 | 0 | 26.07, 15.60 | 258 / 165 / 0 / 577 | 0 | 48.12, 30.63 |
| | 0.8 | 785 / 0 / 0 / 215 | 0 | 25.88, 15.03 | 266 / 169 / 0 / 565 | 0 | 45.55, 29.32 |
| query triple cap (1,024) | 512 | 723 / 1 / 0 / 276 | 0 | 23.60, 14.09 | 137 / 65 / 1 / 797 | 0 | 42.99, 30.24 |
| | 768 | 776 / 0 / 0 / 224 | 0 | 25.86, 15.33 | 220 / 126 / 0 / 654 | 0 | 47.07, 30.55 |
| | 1,536 | 769 / 1 / 0 / 230 | 0 | 29.95, 17.35 | 302 / 196 / 1 / 501 | 0 | 50.74, 29.35 |
| | 2,048 | 766 / 1 / 0 / 233 | 0 | 30.95, 18.00 | 302 / 215 / 1 / 482 | 0 | 51.14, 27.29 |
| read cap per sub-cell (256) | 128 | 783 / 1 / 0 / 216 | 0 | 27.25, 15.23 | 261 / 166 / 1 / 572 | 0 | 47.21, 31.09 |
| | 192 | 783 / 0 / 0 / 217 | 0 | 27.17, 15.70 | 248 / 158 / 0 / 594 | 0 | 49.93, 30.98 |
| | 384 | 770 / 0 / 0 / 230 | 0 | 28.01, 17.15 | 257 / 173 / 0 / 570 | 0 | 49.23, 31.02 |
| | 512 | 779 / 0 / 0 / 221 | 0 | 27.90, 16.21 | 244 / 152 / 0 / 604 | 0 | 51.92, 31.84 |
| ordering slack, m (0.6) | 0.3 | 786 / 0 / 0 / 214 | 0 | 27.14, 16.67 | 253 / 161 / 0 / 586 | 0 | 49.12, 30.98 |
| | 0.45 | 790 / 0 / 0 / 210 | 0 | 27.01, 15.83 | 257 / 161 / 0 / 582 | 0 | 49.19, 30.71 |
| | 0.9 | 790 / 0 / 0 / 210 | 0 | 26.91, 16.12 | 264 / 162 / 0 / 574 | 0 | 48.75, 30.43 |
| | 1.2 | = step 0.9 | 0 | = | = step 0.9 | 0 | = |
| shift of the moved copies, m (6) | 3 | 789 / 0 / 0 / 211 | 0 | 25.22, 15.35 | 280 / 172 / 1 / 547 | 0 | 44.39, 29.58 |
| | 4.5 | 797 / 0 / 0 / 203 | 0 | 25.87, 15.66 | 268 / 169 / 0 / 563 | 0 | 47.02, 29.52 |
| | 9 | 782 / 0 / 0 / 218 | 0 | 28.20, 16.96 | 253 / 151 / 0 / 596 | 0 | 52.30, 31.62 |
| | 12 | 771 / 0 / 0 / 229 | 0 | 29.48, 16.82 | 246 / 145 / 0 / 609 | 0 | 54.37, 32.78 |
| neighbour radius, m (25), map side | 12.5 | 777 / 1 / 0 / 222 | 0 | 27.93, 15.60 | 277 / 185 / 0 / 538 | 0 | 48.30, 31.09 |
| | 18.75 | 781 / 0 / 0 / 219 | 0 | 27.41, 17.14 | 239 / 149 / 0 / 612 | 0 | 52.04, 32.09 |
| | 37.5 | 781 / 0 / 0 / 219 | 0 | 27.25, 15.37 | 253 / 158 / 0 / 589 | 0 | 49.53, 32.60 |
| | 50 | 782 / 1 / 0 / 217 | 0 | 27.61, 16.33 | 250 / 160 / 0 / 590 | 0 | 49.40, 30.41 |
| smallest span, m (4), map side | 2 | 784 / 0 / 0 / 216 | 0 | 26.88, 15.71 | 261 / 159 / 0 / 580 | 0 | 49.75, 33.38 |
| | 3 | 785 / 0 / 0 / 215 | 0 | 27.67, 16.37 | 267 / 174 / 1 / 558 | 0 | 48.24, 30.07 |
| | 6 | 796 / 0 / 0 / 204 | 0 | 24.44, 13.91 | 220 / 165 / 0 / 615 | 0 | 45.35, 31.53 |
| | 8 | 717 / 0 / 0 / 283 | 0 | 21.16, 11.98 | 134 / 96 / 1 / 769 | 0 | 40.94, 26.93 |
| largest span, m (40), map side | 20 | 770 / 0 / 0 / 230 | 0 | 28.53, 15.66 | 262 / 170 / 0 / 568 | 0 | 50.44, 30.36 |
| | 30 | 788 / 0 / 0 / 212 | 0 | 27.09, 15.20 | 250 / 160 / 0 / 590 | 0 | 50.30, 30.86 |
| | 60 | 789 / 0 / 0 / 211 | 0 | 27.09, 15.82 | 269 / 166 / 1 / 564 | 0 | 48.44, 29.96 |
| | 80 | = step 60 | 0 | = | = step 60 | 0 | = |
| stop list share (0.2), map side | 0.1 | 781 / 0 / 0 / 219 | 0 | 27.48, 16.20 | 249 / 150 / 1 / 600 | 0 | 50.68, 31.95 |
| | 0.15 | 779 / 1 / 0 / 220 | 0 | 27.30, 15.69 | 251 / 152 / 1 / 596 | 0 | 50.68, 30.48 |
| | 0.3 | 784 / 0 / 0 / 216 | 0 | 27.39, 16.22 | 259 / 168 / 0 / 573 | 0 | 48.93, 30.93 |
| | 0.4 | 779 / 0 / 0 / 221 | 0 | 27.05, 16.27 | 237 / 159 / 1 / 603 | 0 | 49.20, 31.51 |
| exclusion radius, m (30), decision | 15 | 694 / 0 / 0 / 306 | 0 | 33.88, 18.93 | 252 / 157 / 0 / 591 | 0 | 49.64, 33.30 |
| | 22.5 | 752 / 0 / 0 / 248 | 0 | 30.05, 17.35 | 255 / 159 / 0 / 586 | 0 | 49.50, 31.61 |
| | 45 | 814 / 1 / 0 / 185 | 0 | 24.49, 14.13 | 269 / 167 / 1 / 563 | 0 | 48.04, 27.42 |
| | 60 | 829 / 1 / 0 / 170 | 0 | 22.93, 13.48 | 272 / 173 / 1 / 554 | 0 | 47.74, 24.50 |
| tail start (0.9), decision | 0.95 | 767 / 0 / 0 / 233 | 0 | 28.69, 17.20 | 272 / 169 / 0 / 559 | 0 | 47.64, 30.96 |
| | 0.925 | 786 / 0 / 0 / 214 | 0 | 27.49, 16.36 | 272 / 168 / 0 / 560 | 0 | 47.88, 30.30 |
| | 0.85 | 797 / 0 / 0 / 203 | 0 | 26.49, 15.76 | 253 / 156 / 0 / 591 | 0 | 50.29, 30.14 |
| | 0.8 | 801 / 0 / 0 / 199 | 0 | 26.43, 15.41 | 237 / 138 / 0 / 625 | 0 | 52.82, 29.66 |

"= default" and "= step": every query gives the same pick, counts, pose and decision, and the views give the same
counts. Causes: the candidate gate above 0.5 m never removes a candidate that changes an output (candidates already
lie within 0.8 m in key space); a count check gate above the count radius (0.3 m) cannot change a count (a query
landmark's nearest map landmark within 0.3 m is also its nearest within any larger gate); the largest span above
50 m cannot bind, because every neighbour lies within 25 m of the anchor; the ordering slack above 0.9 m keeps the
same orderings.

### 5.3 False answers

- **Control answers: 0** in every cell (1,095 control queries per step, 95 steps of 24 values, each decided with
  the control map's own new statistics), also with the two tests alone. The largest S of a control query in any
  cell is 3.47; that query fails G.
- **Wrong answers among the own queries: 29 in 95 x 2,000 decided runs, all on MulRan, from three queries**:
  Riverside03 5760 (26 cells; 37.6 m from the truth), 5757 (2 cells; 43.7 m) and 5747 (1 cell; 64.6 m). All have a
  heading error of 180 deg: the same road driven the other way. They are the three reversed-road queries of the tilt
  test ([tilt_test.md](tilt_test.md) section 5.7). At the default all three are refused by G alone (5760: S 4.95,
  G 2.76). In the cells where they are answered, G is 3.00-4.10 (median 3.2) and F 3.8-6.4; one step of almost any
  value moves the lead of query 5760 just above 3.
- No wrong answer on NCLT in any cell.

### 5.4 Which values are sensitive

Largest change of the found count against the default (signed, relative; NCLT / MulRan) and false answers.

| Value | Inner steps | Found change, inner steps | Found change, outer steps | False answers inner / all steps | Sensitive (rule of the brief) |
|---|---|---|---|---|---|
| vote bin, m | 2.25, 4.5 | -3.0 % / -2.7 % | -2.2 % / -3.0 % | 0 / 1 | no (false answer at 2 times only) |
| vote bin, deg | 7.5, 15 | -1.6 % / +1.1 % | -0.6 % / -3.8 % | 1 / 1 | yes, by 5760 only |
| neighbours `take` | 6, 12 | -3.7 % / -38.6 % | -11.3 % / -61.7 % | 0 / 2 | **yes** (found) |
| candidate gate | 0.375, 0.75 | +0.0 % / -1.9 % | -4.7 % / -10.6 % | 0 / 1 | no (false answer at 0.5 times only) |
| regroup radius | 1.125, 2.25 | +1.1 % / -0.8 % | -1.3 % / -4.9 % | 1 / 2 | yes, by 5760 only |
| group count radius | 0.6, 1.2 | +1.0 % / -3.8 % | +1.6 % / -9.5 % | 0 / 1 | no (false answer at 0.5 times only) |
| hypotheses `groups` | 38, 64 | -0.5 % / -4.2 % | -0.1 % / -2.7 % | 0 / 0 | no |
| count check gate | 1.125, 2.25 | 0 / 0 | 0 / 0 | 0 / 0 | no (no effect) |
| count check radius | 0.225, 0.45 | -11.4 % / -46.2 % | -54.9 % / -99.6 % | 3 / 3 | **yes** (found and false) |
| count check candidates `top` | 4, 8 | -0.8 % / -3.4 % | +1.1 % / -8.3 % | 0 / 0 | no |
| other place of the lead | 3.75, 7.5 | +0.3 % / -0.8 % | +0.4 % / -2.3 % | 1 / 2 | yes, by 5760 only |
| lookup radius r | 0.6, 1.2 | -5.4 % / -8.3 % | -9.6 % / -35.6 % | 1 / 2 | **yes** (found) |
| pooled-fit radii | 0.75, 1.5 | -0.1 % / -6.8 % | -1.5 % / -8.3 % | 0 / 0 | yes (MulRan, 18 queries) |
| final refit radius | 0.3, 0.6 | -0.4 % / -2.7 % | +0.5 % / -4.9 % | 0 / 0 | no |
| query triple cap | 768, 1,536 | -2.5 % / -16.7 % | -8.4 % / -48.1 % | 1 / 3 | **yes** (found) |
| read cap per sub-cell | 192, 384 | -2.4 % / -6.1 % | -1.3 % / -7.6 % | 0 / 1 | yes (MulRan, 16 queries) |
| ordering slack | 0.45, 0.9 | +0.1 % / -2.7 % | -0.4 % / -4.2 % | 0 / 0 | no |
| shift of the moved copies | 4.5, 9 | +1.0 % / -4.2 % | -2.3 % / -6.8 % | 0 / 1 | no (false answer at 0.5 times only) |
| neighbour radius | 18.75, 37.5 | -1.0 % / -9.5 % | -1.5 % / -5.3 % | 0 / 0 | yes (MulRan, 25 queries) |
| smallest span | 3, 6 | +0.9 % / -16.7 % | -9.1 % / -49.2 % | 1 / 2 | **yes** (found) |
| largest span | 30, 60 | -0.1 % / -5.3 % | -2.4 % / +1.9 % | 1 / 2 | yes (MulRan, 14 queries; 5760) |
| stop list share | 0.15, 0.3 | -1.3 % / -4.9 % | -1.3 % / -10.2 % | 1 / 3 | yes, by 5760 only |
| exclusion radius | 22.5, 45 | -4.7 % / -3.4 % | -12.0 % / -4.5 % | 1 / 2 | yes, by 5760 only |
| tail start | 0.925, 0.85 | +1.0 % / -4.2 % | -2.8 % / -10.2 % | 0 / 0 | no |

Plainly:

- **Sensitive in the found answers** (more than 5 % at an inner step): the count check radius (0.3 m; strongest:
  0.225 m loses 11 % on NCLT and 46 % on MulRan, 0.45 m gains 5 % and 12 %), the neighbours per landmark (MulRan
  -39 % at 12, +4.9 % at 6), the query triple cap (MulRan -17 % at 768, +14 % at 1,536), the smallest span (MulRan
  -17 % at 6 m), the lookup radius (NCLT -5 %, MulRan -8 % at 0.6 m). Near the 5 % line, on MulRan only (13 queries
  = 5 %): pooled-fit radii (-6.8 % at 0.75 times), neighbour radius (-9.5 % at 18.75 m; +4.9 %, -4.2 %, -5.3 % at
  the other steps), read cap (-6.1 % at 192), largest span (-5.3 % at 30 m).
- **Not sensitive in the found answers** (within 5 % at both inner steps on both sets): vote bins in position and
  heading, candidate gate, regroup radius, group count radius, number of hypotheses, count check gate (no effect),
  candidates of the count check, other place of the lead, final refit radius, ordering slack, shift of the moved
  copies, stop list share, exclusion radius, tail start.
- **False answers**: no control answer at any step of any value. The wrong answers that make vote bin (heading),
  regroup radius, other place, stop list share, exclusion radius and largest span "sensitive" by the rule of the
  brief all come from one query (Riverside03 5760, reversed road, G 2.76 at the default). The count check radius at
  0.225 m adds two more reversed-road queries (5757, 5747). So the false-answer side is sensitive to one borderline
  place of the development data, not to a particular value.
- Several values trade found answers between the two sets: a larger count check radius, a larger query triple cap
  and 6 neighbours raise the MulRan found count, while the NCLT count changes by less (count check radius) or falls
  (query cap 1,536: -2.5 %; 6 neighbours: -3.7 %). This is a measurement, not a choice: no value here is proposed as
  a new default.
- The thresholds follow the changed engine: the count check radius moves theta from 9.7 to 55.2 (NCLT) and from
  24.8 to 122.6 (MulRan) and delta with it, and the control answers stay at 0. Over all other values and steps
  theta lies in 21.2-33.9 (NCLT, default 27.0) and 40.9-54.4 (MulRan, default 48.7).

### 5.5 Query time

Median wall time per own query at the default: 20.7 ms (NCLT), 14.8 ms (MulRan). The runs shared the GPU (three
streams of this experiment and two other agents), so the times of the other cells (11-34 ms) are not comparable
within about 30 %. Clear effects only: `take` 16 (NCLT 25.9, MulRan 33.3 ms; host path for the query triples), query
triple cap 2,048 (31.9, 29.2 ms). The full table with times: `table.md` in the output folder.

## 6. Not run

- **Front-end values** (voxel size, cluster link, height bands, ground cell, corner detector values): they change the
  landmarks of every map keyframe and every query. This needs the raw scans of all map keyframes (NAS) and a new
  landmark map per step; outside the engine values of M11 and outside the time budget.
- **Map build values** (merge radius 0.6 m, at least 2 keyframes per landmark, keyframe spacing 2 m): a new landmark
  map per step and map; not run for time.
- **Candidate cap** (4,000,000) and member room (65,536): the member room has no effect on answers by construction
  (a query with more members runs again with room for all); the candidate cap was not run.
- **Decision levels** (eps 1e-3, F >= 3.7), minimum views (20) and the tail scale floor (0.25): levels of the rule,
  not engine values (rule values: [rule_gain_final.md](rule_gain_final.md), `kb/results/12`); the floor and the
  minimum views do not bind on these maps (2,044-3,549 views).
- **Accumulated query**: not run (time).
- `groups` above 64: the kernels hold at most 64 groups (`tri_config.check_config`), so no step of 2 times.

## 7. Limits

- Two development sets, one drive each; 1,000 own queries per set. On MulRan 5 % is 13 queries, so changes near the
  line are within a few queries.
- MulRan found counts depend on the truth offset of Riverside03 (many near answers at every step); a change of the
  pose by a few decimetres can move a query between found and near.
- One value at a time; interactions (for example the count check radius with the assignment gate below it) are not
  measured.
- `hash_radius` changes the lookup only; the stop list keeps the stored map triples (cells of 1.6 m).
- Two values were set as module constants in the script's process (`lmrules.PERTURB`, `map_statistics.OTHER_PLACE`)
  because no method parameter reaches them; `lmrule.perturb` is not passed on by `ours_gpu._decide_lm`.
- Code: `scripts/proof/sensitivity.py` (mirror, run, jobs, table), `scripts/proof/sensitivity_chain.sh` (default
  jobs, then three streams under the shared GPU lock and a 12 GB memory limit, then the tables).
