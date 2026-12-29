# Level of the third test F from the map: study on stored development rows (2026-12-29)

Question (user, 2026-12-29): the decision has three tests. S >= 3 and G >= 3 take their levels from the map's own
statistics with one value eps = 1e-3. The third test F >= 3.7 has a level set by hand (largest F of a development
false answer, 3.41, plus 0.3). Can the third test take its level from the map like the other two, or is it better
dropped?

Status: done on DEVELOPMENT data only. No engine change, no engine run, no map-only step run: every number comes
from stored rows and stored map-only statistics. No test-set or locked row was opened, loaded or counted. The test
sets are for the main session, once, for the variant the user picks (section 7).

Command (about 5 s, processor only):

```
env -u PYTHONPATH uv run python scripts/proof/f_from_map.py run
```

Output: `/media/leonard/T9/ellipse-recog/f_from_map/f_from_map.json`, `maps_summary.json`, `run.md` (all tables of
this document).

## 1. Terms

- **View**: a map keyframe run as a query against its own map (map-only step). Hypotheses within 30 m of the view
  (of any keyframe of its window, for accumulated views) are dropped; the best of the first 5 others is the view's
  **wrong pick**. Per view: count b, lead l and object count o at the wrong pick.
- **Tail model**: `map_statistics.tail_model` / `tail_p`: empirical share below the 90 % value u of the views; Lomax
  tail above u (scale sigma, m exceedances). The same model for every statistic.
- **s, g, o** of a query: excess count of the pick, lead over the best other place more than 5 m away, excess count
  over the query objects only. **S, G, O** = -log10 of the tail probability of s, g, o under the map's views.
- **F** = -log10[q (1 - ln q)], q = 10^-(S+O): the Fisher combination of S and O. F is a monotone function of S + O.
- **eps** = 1e-3, the level of every map-based test: a test passes if -log10 p >= 3.
- **Found / near / wrong / refused**: answer within 2 m and 5 deg of the truth / other answer within 15 m / answer
  more than 15 m from the truth / no answer. **False answer**: a wrong answer or an answer to a control query.
  **Control query**: query against the map of another place. **Out-of-map answer**: an answer to a city-route query
  more than 200 m from the map drive (10,066 queries; every such answer is wrong).
- **Found lost**: found answers of V0 minus found answers of the variant.
- **Development data** (fp_audit.md section 1, final_design_f.md section 1): KITTI loop closure 03, 04, 07, 09, 10,
  13, 15, 16, 18; MulRan Riverside03 loop closure and Riverside03 against Riverside01; NCLT 2012-05-26 and 2012-08-20
  against 2012-01-15; Road Trip city route and short road. Control queries of these sets are included.

## 2. Variants (fixed before any number of this study was computed)

All in addition to S >= 3 and G >= 3. No level was searched.

| Variant | Third test | Constant |
|---|---|---|
| V0 | none | - |
| V1 | F >= 3 | none (same nominal level as S and G) |
| V2 | F >= 3.7 | 3.7 by hand (current design; reference) |
| V3 | Fc >= 3, Fc = -log10 P_F(F); P_F = the same tail model fitted per map to F of every view at its wrong pick | none (one eps for all three tests) |
| V4 | O >= 3 | none |

V3 uses the views that S, G and O already come from. For each view: S_v, G_v, O_v from the map's three tail models,
F_v = fisher(S_v, O_v); then P_F = tail_model(F_v). The dependence of the count and the object count at wrong places
is inside P_F, so Fc is a rate of the map's views, not a nominal Fisher value. The level of F that V3 implies on a map
is `level(P_F, 1e-3)`.

V4, justification (written before its numbers): (1) it is the simplest map-based form: the object evidence as a
test of its own, with the same eps and the same tail model; (2) no combination rule, so no independence assumption;
(3) it tests directly the failure F was made for (corners fit, objects do not).

## 3. What is stored and what is needed

V3 needs, per map: for every view the count of each hypothesis, its pose and the view pose (for b, l, the 30 m
exclusion and the pick), the keyframe poses (window exclusion of accumulated views) and the object count of each
hypothesis. Per query: s, g, o and the map.

| Row group | Views with object count | Query o | Source |
|---|---|---|---|
| Road Trip city route, short road, single scan | stored | stored | `fp_audit/obj/rt_{glen,short}_map_views.npz` (`split[..., 1]`); `final_f/rows/rt_ours_uf3.parquet` |
| Road Trip city route, short road, accumulated (A) | stored | stored | `final_f/rt_stats/rt_{glen,short}_map_f3_accrw.npz` (`obj`); `final_f/rows/rt_ours_ufa3.parquet` |
| MulRan Riverside03 against Riverside01 (+ control on DCC01), single | stored | stored | `fp_audit/obj/ours_u_{Riverside01,DCC01}_views.npz`, `dev__mulran_xs__*Riverside03*` |
| NCLT 2012-05-26, 2012-08-20 (+ control on KITTI 00), single | stored | stored | `fp_audit/obj/{lm_test2,control_kitti00_lm_test2}_views.npz`, `dev__nclt_xs__*` |
| KITTI and MulRan loop closure, single (block maps) | stored, per block | stored, own queries | `fp_audit/obj/lc/{kitti,mulran}/<seq>/*_views.npz`, `q_b*.npy` |
| Car development drives, accumulated | not stored | not stored | only S, G in `fp_audit/dev.pkl`: V0 only (section 4.3) |

Nothing was recomputed. The map-only step was not needed. The car accumulated development rows would need a re-run
of every query with the object count (not a map-only step), so they are left out of V1-V4.

Filters: `rt_ours_uf3` and `rt_ours_ufa3` hold every Road Trip route; they were filtered to the sets `rt_short` and
`rt_glen` right after loading, before any count. `dev.pkl` holds development drives only. The loop-closure folders
also hold locked sequences; only the development sequences above were read (asserted in the script).

Checks (all passed): on the 1,405 / 23,147 answered single-scan and 1,470 / 25,104 accumulated queries of short road
/ city route, S and O recomputed from the views equal the stored S and O (largest difference 0.0), stored F equals
fisher(S, O) (0.0), and V2 gives the stored three-test decision on every row. On the development car drives S
recomputed from the views equals the stored S (0.0 on 1,660 + 2,014 + 2,499 + 8,134 answered queries).

## 4. Results (development)

### 4.1 Development totals

Entries: found / near / wrong / out-of-map answers / control answers; found lost against V0. Single scan: all 8 row
groups of 4.2 (39,033 Road Trip queries, 35,293 own and 3,541 control car queries). Accumulated: Road Trip with
repair A only (39,033 queries).

| Row | V0 | V1 | V2 | V3 | V4 |
|---|---|---|---|---|---|
| single scan | 37,866 / 983 / 10 / 9 / 0; lost 0 | 37,777 / 962 / 2 / 2 / 0; lost 89 | 37,479 / 898 / 0 / 0 / 0; lost 387 | 37,730 / 958 / 2 / 2 / 0; lost 136 | 30,065 / 312 / 0 / 0 / 0; lost 7,801 |
| accumulated (Road Trip, A) | 26,557 / 12 / 5 / 5 / 0; lost 0 | 26,557 / 12 / 1 / 1 / 0; lost 0 | 26,556 / 12 / 0 / 0 / 0; lost 1 | 26,556 / 12 / 0 / 0 / 0; lost 1 | 26,492 / 12 / 0 / 0 / 0; lost 65 |

### 4.2 Per development set

Entries: found / near / wrong / refused (own queries); found lost against V0 in brackets. Out-of-map answers: equal
to the wrong answers on the city route (every city-route wrong answer of every variant is more than 200 m from the
map), 0 elsewhere. Control answers: 0 in every cell.

| Set | own (control) queries | V0 | V1 | V2 | V3 | V4 |
|---|---|---|---|---|---|---|
| RT short road, same, single | 1,343 | 775 / 0 / 0 / 568 | 775 / 0 / 0 / 568 (0) | 775 / 0 / 0 / 568 (0) | 775 / 0 / 0 / 568 (0) | 774 / 0 / 0 / 569 (1) |
| RT short road, opposite, single | 1,545 | 628 / 1 / 1 / 915 | 628 / 0 / 0 / 917 (0) | 626 / 0 / 0 / 919 (2) | 628 / 0 / 0 / 917 (0) | 607 / 0 / 0 / 938 (21) |
| RT city route, same, single | 28,348 | 20,520 / 6 / 8 / 7,814 | 20,517 / 6 / 2 / 7,823 (3) | 20,510 / 3 / 0 / 7,835 (10) | 20,515 / 5 / 2 / 7,826 (5) | 20,246 / 2 / 0 / 8,100 (274) |
| RT city route, opposite, single | 7,797 | 2,612 / 0 / 1 / 5,184 | 2,612 / 0 / 0 / 5,185 (0) | 2,611 / 0 / 0 / 5,186 (1) | 2,612 / 0 / 0 / 5,185 (0) | 2,490 / 0 / 0 / 5,307 (122) |
| RT short road, same, accumulated (A) | 1,343 | 800 / 5 / 0 / 538 | 800 / 5 / 0 / 538 (0) | 800 / 5 / 0 / 538 (0) | 800 / 5 / 0 / 538 (0) | 800 / 5 / 0 / 538 (0) |
| RT short road, opposite, accumulated (A) | 1,545 | 665 / 0 / 0 / 880 | 665 / 0 / 0 / 880 (0) | 665 / 0 / 0 / 880 (0) | 665 / 0 / 0 / 880 (0) | 665 / 0 / 0 / 880 (0) |
| RT city route, same, accumulated (A) | 28,348 | 21,983 / 5 / 5 / 6,355 | 21,983 / 5 / 1 / 6,359 (0) | 21,982 / 5 / 0 / 6,361 (1) | 21,982 / 5 / 0 / 6,361 (1) | 21,922 / 5 / 0 / 6,421 (61) |
| RT city route, opposite, accumulated (A) | 7,797 | 3,109 / 2 / 0 / 4,686 | 3,109 / 2 / 0 / 4,686 (0) | 3,109 / 2 / 0 / 4,686 (0) | 3,109 / 2 / 0 / 4,686 (0) | 3,105 / 2 / 0 / 4,690 (4) |
| KITTI loop closure dev, single | 13,679 (1,376) | 1,660 / 0 / 0 / 12,019 | 1,660 / 0 / 0 / 12,019 (0) | 1,660 / 0 / 0 / 12,019 (0) | 1,660 / 0 / 0 / 12,019 (0) | 1,648 / 0 / 0 / 12,031 (12) |
| MulRan Riverside03 loop closure, single | 5,301 (531) | 2,014 / 0 / 0 / 3,287 | 2,014 / 0 / 0 / 3,287 (0) | 2,014 / 0 / 0 / 3,287 (0) | 2,013 / 0 / 0 / 3,288 (1) | 1,953 / 0 / 0 / 3,348 (61) |
| MulRan Riverside03 against Riverside01, single | 5,301 (531) | 1,530 / 969 / 0 / 2,802 | 1,504 / 949 / 0 / 2,848 (26) | 1,391 / 890 / 0 / 3,020 (139) | 1,499 / 947 / 0 / 2,855 (31) | 215 / 310 / 0 / 4,776 (1,315) |
| NCLT 2012-05-26, 2012-08-20, single | 11,012 (1,103) | 8,127 / 7 / 0 / 2,878 | 8,067 / 7 / 0 / 2,938 (60) | 7,892 / 5 / 0 / 3,115 (235) | 8,028 / 6 / 0 / 2,978 (99) | 2,132 / 0 / 0 / 8,880 (5,995) |

V2 reproduces the stored rows: every cell equals critique_checks.md table 1.1 at level 3.7 and final_design_f.md
section 5 (development routes).

### 4.3 Car development drives, accumulated (two tests only)

No object count is stored for these rows, so only V0 is given: KITTI 1,852 / 0 / 0 / 11,827, MulRan loop closure
1,982 / 7 / 0 / 3,312, MulRan across sessions 1,387 / 884 / 0 / 3,030, NCLT 8,947 / 362 / 0 / 1,703; 0 control
answers. V0 has no false answer there, so no variant can remove one; only the price is unknown.

### 4.4 The 15 development false answers of V0 and their margin under V3

F - level: F of the query minus the level of F that V3 implies on its map (positive: V3 answers). Fc: the V3 value
(passes at 3).

| Row | Query | S | G | O | F | level of F (V3) | F - level | Fc | answered by V1 / V2 / V3 / V4 |
|---|---|---|---|---|---|---|---|---|---|
| city route, same, single | 2024-12-03-13-13 / 861 | 4.39 | 6.70 | 0.06 | 3.40 | 3.28 | +0.12 | 3.10 | yes / no / **yes** / no |
| city route, same, single | 2024-12-03-13-13 / 863 | 4.22 | 3.46 | 0.17 | 3.35 | 3.28 | +0.06 | 3.05 | yes / no / **yes** / no |
| short road, opposite, single | 2024-12-04-15-10 / 85 | 3.58 | 3.53 | 0.01 | 2.62 | 2.96 | -0.34 | 2.68 | no / no / no / no |
| city route, opposite, single | 2024-12-10-12-56 / 704 | 3.91 | 3.19 | 0.03 | 2.93 | 3.28 | -0.35 | 2.71 | no / no / no / no |
| city route, same, accumulated (A) | 2024-12-03-13-34 / 4132 | 3.92 | 4.11 | 0.75 | 3.60 | 4.06 | -0.46 | 2.70 | yes / no / no / no |
| city route, same, single | 2024-12-10-12-56 / 1 | 3.05 | 3.26 | 0.71 | 2.78 | 3.28 | -0.51 | 2.57 | no / no / no / no |
| city route, same, single | 2024-12-10-12-38 / 814 | 3.45 | 3.99 | 0.09 | 2.58 | 3.28 | -0.71 | 2.40 | no / no / no / no |
| city route, same, single | 2024-12-10-12-07 / 831 | 3.45 | 3.10 | 0.04 | 2.54 | 3.28 | -0.75 | 2.37 | no / no / no / no |
| city route, same, single | 2024-12-10-12-07 / 851 | 3.34 | 3.19 | 0.04 | 2.43 | 3.28 | -0.85 | 2.28 | no / no / no / no |
| city route, same, single | 2024-12-10-12-07 / 1113 | 3.30 | 4.09 | 0.04 | 2.40 | 3.28 | -0.88 | 2.25 | no / no / no / no |
| city route, same, single | 2024-12-10-12-56 / 897 | 3.14 | 3.63 | 0.13 | 2.34 | 3.28 | -0.94 | 2.20 | no / no / no / no |
| city route, same, accumulated (A) | 2024-12-10-12-38 / 5180 | 3.34 | 4.58 | 0.16 | 2.54 | 4.06 | -1.52 | 2.02 | no / no / no / no |
| city route, same, accumulated (A) | 2024-12-10-12-38 / 5156 | 3.37 | 4.63 | 0.04 | 2.46 | 4.06 | -1.59 | 1.97 | no / no / no / no |
| city route, same, accumulated (A) | 2024-12-10-12-07 / 6029 | 3.19 | 3.19 | 0.13 | 2.38 | 4.06 | -1.68 | 1.92 | no / no / no / no |
| city route, same, accumulated (A) | 2024-12-10-12-07 / 6941 | 3.09 | 3.52 | 0.02 | 2.20 | 4.06 | -1.86 | 1.80 | no / no / no / no |

14 are out-of-map city-route answers; one (short road / 85) is a slide 16 m along the right road, 12 m from the map
drive (fp_audit.md sections 2, 3.2). V3 keeps the two largest single-scan
ones (both from one drive, two frames apart, at the attractor place of fp_audit.md section 3.1).

## 5. Level of F that V3 implies, and map views that pass

Loop-closure maps grow block by block; the line gives the last block (all views) and the range (min / median / max)
of the level over the block maps that answered a query. Pass counts: map views at their wrong pick that pass the
tests (V0: S_v >= 3 and G_v >= 3; V1-V4: also the third test); the last columns give the third test alone. eps x
views: the count that the nominal level eps = 1e-3 gives for one test.

| Map | views | Spearman (b, o) | level of F (V3) | level over answering block maps | V0 | V1 | V2 | V3 | V4 | F >= 3 | F >= 3.7 | Fc >= 3 | O >= 3 | eps x views |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RT short road, single | 800 | -0.09 | 2.96 | 2.96 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 1 | 1 | 0.8 |
| RT short road, accumulated | 800 | 0.23 | 3.56 | 3.56 | 0 | 0 | 0 | 0 | 0 | 2 | 1 | 1 | 1 | 0.8 |
| RT city route, single | 3,196 | -0.04 | 3.28 | 3.28 | 2 | 0 | 0 | 0 | 0 | 10 | 6 | 8 | 7 | 3.2 |
| RT city route, accumulated | 3,196 | 0.16 | 4.06 | 4.06 | 2 | 1 | 1 | 1 | 1 | 30 | 19 | 13 | 7 | 3.2 |
| MulRan Riverside01 | 2,338 | 0.22 | 3.03 | 3.03 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 1 | 0 | 2.3 |
| MulRan DCC01 (control map) | 2,044 | 0.34 | 3.69 | no answer | 0 | 0 | 0 | 0 | 0 | 4 | 1 | 1 | 0 | 2.0 |
| NCLT 2012-01-15 | 3,549 | 0.00 | 3.25 | 3.25 | 8 | 8 | 7 | 8 | 0 | 18 | 11 | 14 | 2 | 3.5 |
| KITTI 00 (NCLT control map) | 1,542 | 0.34 | 4.04 | no answer | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 1.5 |
| KITTI 03 (7 block maps) | 215 | -0.09 | 2.54 | no answer | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.2 |
| KITTI 04 (1) | 50 | -0.27 | 4.07 | no answer | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.1 |
| KITTI 07 (10) | 280 | 0.29 | 3.57 | 3.57 / 3.58 / 3.59 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.3 |
| KITTI 09 (14) | 602 | -0.02 | 2.90 | 2.90 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.6 |
| KITTI 10 (11) | 361 | 0.00 | 2.82 | no answer | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.4 |
| KITTI 13 (31) | 1,119 | 0.22 | 3.43 | 3.37 / 3.49 / 3.71 | 0 | 0 | 0 | 0 | 0 | 3 | 1 | 1 | 0 | 1.1 |
| KITTI 15 (18) | 517 | 0.25 | 3.36 | 3.36 / 3.42 / 3.57 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.5 |
| KITTI 16 (16) | 612 | 0.10 | 3.14 | 2.99 / 3.24 / 3.41 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0.6 |
| KITTI 18 (17) | 529 | 0.02 | 3.22 | 3.22 / 3.26 / 3.30 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.5 |
| MulRan Riverside03 loop closure (71) | 2,470 | 0.23 | 4.02 | 3.86 / 4.02 / 4.24 | 0 | 0 | 0 | 0 | 0 | 8 | 1 | 0 | 0 | 2.5 |
| **all 18 maps** | **24,220** | | | | **12** | **9** | **8** | **9** | **1** | **80** | **40** | **40** | **18** | **24.2** |

Shares over all 24,220 views: all tests V0 5.0e-4, V1 3.7e-4, V2 3.3e-4, V3 3.7e-4, V4 4.1e-5. Third test alone:
F >= 3 3.3e-3, F >= 3.7 1.7e-3, Fc >= 3 1.7e-3, O >= 3 7.4e-4.

## 6. What the numbers show

- **V3 is map-based and has no hand-set constant.** Its level of F lies between 2.54 and 4.07 on the 18 development
  maps (answering maps: 2.90 to 4.24). It is above 3.7 on the accumulated city-route map (4.06), on MulRan Riverside03
  (3.86-4.24), on KITTI 04 (4.07) and on the KITTI 00 control map (4.04); it is below 3 on short road single scan (2.96) and on KITTI 03, 09, 10 and some
  blocks of 16. So V3 is stricter than V2 on some maps and looser than V1 on others.
- **The views do not give eps for Fc.** Fc >= 3 is passed by 40 of 24,220 views (1.7e-3), against 24.2 at eps. On the
  three large maps it is 2.5-4 times eps (city route single 8 of 3,196, accumulated 13 of 3,196; NCLT 14 of 3,549).
  The Lomax tail fitted above the 90 % value is lighter than the far tail of F_v on these maps. This is the same kind
  of gap as for S (fp_audit.md section 4: tail up to 2 times heavier than fitted). F >= 3 is passed by 80 views (3.3
  times eps), so V3 halves the excess of V1 but does not remove it. F >= 3.7 and Fc >= 3 are passed by the same number
  of views (40) in total, on different maps.
- **All three tests together** are passed by 9 views under V3 (3.7e-4), 8 under V2, 9 under V1 and 12 with two tests:
  every variant is within eps on the views. 8 of the 9 V3 views are on the NCLT map; there the third test removes 0
  views under V3 and V1 (S, G and F of these views are all high).
- **False answers on development data**: V0 15, V1 3, V2 0 (by construction: its level was chosen on these
  answers), V3 2, V4 0. The two that V3 keeps are city route 2024-12-03-13-13 / 861 and / 863 (F 3.40 and 3.35 against
  the implied level 3.28; margins +0.12 and +0.06). Every other false answer is 0.34 or more below its map's level.
  The accumulated false answer with the largest F (4132, F 3.60, 0.11 below 3.7 under V2) is 0.46 below its V3
  level 4.06.
- **Price on development data** (found lost against V0, single scan): V1 89, V3 136, V2 387, V4 7,801. Per set, V3
  costs MulRan across sessions 31 (2.0 %) against 139 (9.1 %) for V2, NCLT 99 (1.2 %) against 235 (2.9 %), city route
  5 against 11. Accumulated: V2 and V3 1 each.
- **V4 (O >= 3)** gives 0 false answers but costs 20.6 % of the single-scan found answers (NCLT 74 %, MulRan across
  sessions 86 %): objects alone are too weak in scans with few objects. It is not a candidate.
- **No third test (V0)** keeps 15 false answers on development data (10 single scan, 9 of them out-of-map, and 5
  accumulated, all out-of-map). Two tests at eps = 1e-3 give about one false answer per 1,000 out-of-map queries
  (fp_audit.md section 4); dropping the third test brings these back.
- **Reading.** On development data V3 sits between V1 and V2: fewer false answers than V1 (2 against 3), fewer than
  V0 (15), more than V2 (0), at about one third of the price of V2. V2's 0 is fitted on these same answers, so it is
  not evidence that V2 is better on new data; V3's 2 are not fitted. Whether V3 or V2 gives fewer false answers on
  data not used for the choice can only be read from the test sets.

## 7. What the main session must run for the test sets (once, for the chosen variant)

- Rows: `data/work/demos/final_f/rows/<set>_ours_uf3`, `_ours_ufa3` (and `_ufa3_odoA`), `rt_ours_uf3`, `rt_ours_ufa3`
  (locked routes). Each answered query needs its map key and its o (stored in the rows of final_f).
- Map statistics for V3: the map-only files with the object count that gave the stored S, G and O:
  `data/work/demos/map_null/src_f3/<data>/<key>.npz` (single scan) and `src_f3_accr` (accumulated, window exclusion)
  for the car sets; `final_f/rt_stats/<key>_f3_accrw.npz` (Road Trip accumulated); single-scan Road Trip maps: the
  audit's `fp_audit/obj/<key>_views.npz` where it exists (check first that S and O recomputed from it equal the
  stored ones, as in section 3). A locked map without a stored view file with the object count needs the map-only
  step of mode `f3` (map only, no query; GPU, lock of the main checkout).
- Code: `scripts/proof/f_from_map.py`, class `MapStat` (views, three tail models, F_v, P_F, level) and `decide`; only
  the loaders of the row groups change. Check on the test sets as here: V2 must give the stored three-test rows.
- Report as here: per set and direction found / near / wrong / refused, control answers, out-of-map answers, found
  lost, and the level of F per map.
