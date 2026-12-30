# Side tables recounted with the final decision (2026-12-30)

Question (review of the paper draft): several side tables still use an earlier decision (two tests, or the hand-set
third test F >= 3.7). What do they give with the final decision, answer iff S >= 3, G >= 3 and Fc >= 3
([final_design_f.md](../final_design_f.md) section 10, commit 693fba10)?

Status: done from stored rows. No query, no engine, no GPU. Every table below that could be recounted first gave
its published numbers with the earlier decision, from the same stored rows. Test data were recounted once with the
frozen decision; nothing was chosen from the results.

Command (processor only, `nice -n 10`, one process per sub-command):

```
env -u PYTHONPATH uv run python scripts/proof/fc_recount.py check|scale|odomap|accum|neg|item5|tables
```

Outputs: `data/work/fc_recount/` (`check.json`, `scale.json`, `odomap.json`, `accum.json`, `neg.json`,
`item5/*.json`, `tables.md`, logs; caches of the view statistics in `map_null_cache/` and `item5/map_null_cache/`,
a copy of the cache of final_calibrated.md).

### 1. Terms

- **S, G, F, Fc**: as in [final_calibrated.md](final_calibrated.md) section 1. Fc = -log10 P_F(F), P_F = tail model
  of F over the map's own views (`map_statistics.f_tail`, from 'best' and 'obj' of the view file).
- **Final**: S >= 3, G >= 3, Fc >= 3. **Hand-set**: S >= 3, G >= 3, F >= 3.7 (2026-12-24 to 2026-12-29). **Two
  tests**: S >= 3, G >= 3.
- **TP**: answer within 2 m and 5 deg of the truth. **FP**: every other answer. **W**: FP more than 15 m from the
  truth (map-size study: also answers outside the area of the own map). Control answers apart. Road Trip per
  direction.
- Entries are TP / FP / W unless the table says otherwise.

### 2. Check of the method (all equal)

The script reproduces published rows of final_calibrated.md section 4 with the same code path (`check`): six car sets,
single scan, final decision, stored truth 48,433 / 5,634 / 0 (no answer 45,969); corrected truth 53,473 / 594 / 0;
hand-set, corrected truth 53,161 / 581 / 1; KITTI global localisation single scan 2,466 / 0 / 0; Road Trip single
scan, final and hand-set: freeway opposite 1,564 / 0 / 0 (both), city route same 20,515 / 7 / 2 and 20,510 / 3 / 0,
loop 2025-07-18 same 9,105 / 1,403 / 0 and 9,107 / 1,404 / 0. 10 of 10 equal.

### 3. Per item: source, how Fc was obtained, check

1. **Map-size study** (tab:scale, tab:fc-scalestats). Rows: `f_forests_scale/scale/runs/<set>/<step>/*_f3.jsonl`
   with `obj_f3.json` (object count of every query). Rule 3: Fc from the own map's views
   (`f_forests_scale/scale/null/<set>_q256.npz`). Rule 2: Fc from the 300 sampled views of the part that holds the
   keyframe nearest to the answer (`T9/scale_stats/null`, `samples`). The joint maps of KITTI 00, DCC02 (all sizes)
   and NCLT up to 316 km are no longer on T9; their keyframe positions were rebuilt from the parts' keyframes and the
   placement of the plan (`scale_stats.block_list`). Check: keyframe count equal to the plan on every step; where the
   joint map is still on disk (NCLT 1,000 km, development maps) the rebuilt positions equal it (largest difference
   6e-11 m). Earlier numbers: 119 of 119 cells (rules 3 and 2, two tests and hand-set, found / near / wrong / other
   part) equal `scale_stats.json`. Out-of-map steps: the stored runs hold no object count; two tests give 0 answers on
   every step (reproduced), so every third test gives 0.
2. **Maps from odometry poses** (tab:odomap). Rows `lc_odo/rows_{kitti,mulran,mulranA}_{ours_uf,ours_ufa}.parquet`
   (stored F); Fc from the pooled view files of each block map (`lc_odo/<odo|odoA>/map_null/bg_{f3,f3_accrw}`, 20 and
   100 views at least). Check: S from the view files equals the stored S (0.0); the hand-set decision equals the stored
   `acc3` row by row on all six row files; counts equal lc_odometry_maps.md section 4. The true-pose column is
   final_calibrated.md section 4 (KITTI loop closure and MulRan loop closure, single scan and repair A).
3. **Earlier scans with the stored odometry** (`ours_ufa3`). Rows `final_f/rows/<set>_ours_ufa3.parquet` (s, g, o);
   Fc with `decide_f` and the accumulated view statistics (mode f3_accrw, window exclusion, at least 100 views), as
   the repair-A rows of final_calibrated.md. Answer poses for the corrected truth (MulRan across sessions, Sejong):
   `paper_tables/rows/<set>_ours_ufa.parquet` (position error equal to the stored rows on every answer). Check: S and
   F recomputed equal the stored ones (0.0); the hand-set decision equals the stored `acc3` on all six sets; stored
   truth counts equal final_design_f.md section 3 (2,708 / 13 / 0, 3,282 / 15 / 0, 10,035 / 121 / 0, 2,848 / 3,480 /
   0, 21,814 / 1,526 / 0, 10,402 / 2,103 / 0). No answered query lacks a statistic or an object count. Union: single
   scan (final_calibrated rows) first, else this row.
4. **Negative queries.** Lines of intervals_and_negatives.md section 5 with the code of that document
   (`line_rec`, places, intervals). Fc: car lines from the rows of item 3 and of final_calibrated (single scan);
   city route single scan from `ff_table.rt_single` (audit views); city route accumulated from
   `final_calibrated.rt_acc_rows`; hard car queries: F of `final_f/tables/hard.json` with the F tail of the f3 views of
   the same map; hard Road Trip and hard city route: the audit views of the map (single scan), the accumulated night
   views `ff_rt.tails` (accumulated); cut maps: `cut_map.evaluate` (its stored view files). Check: the two-test and
   hand-set counts equal intervals_and_negatives.md section 5, hard_city_route.md (single 10 / 3, accumulated 11 / 6)
   and cut_map.md (every cell and the four false answers). Farm on the freeway map and joint maps: no object count
   stored; two tests give 0, so every third test gives 0.
5. **Robustness rows** (item5 functions; the old scripts' pure functions with the hand-set decision rebuilt as two
   tests and F >= 3.7). Check per table: the earlier decision reproduces every stored cell (key ablation 49 of 49 cells
   against eval_final.json; value sensitivity 0 mismatches; type label 4 of 4; tilt 152 of 152; poses with errors 144
   of 144; Venman row B two tests equal the stored answer).

### 4. Results

### Item 1: map-size study

| Set | rule | own map | 10 km | 30 km | 100 km | 316 km | 1,000 km |
|---|---|---|---|---|---|---|---|
| KITTI 00 | own map (rule 3), hand-set | 560 / 0 / 0 | 556 / 0 / 0 | 553 / 0 / 0 | 548 / 0 / 0 | 542 / 0 / 0 | 529 / 0 / 0 |
| | own map, final | 560 / 0 / 0 | 556 / 0 / 0 | 553 / 0 / 0 | 548 / 0 / 0 | 542 / 0 / 0 | 529 / 0 / 0 |
| | answered part (rule 2), hand-set | | 550 / 0 / 0 | 543 / 0 / 0 | 546 / 0 / 0 | 545 / 0 / 0 | 536 / 0 / 0 |
| | answered part, final | | 550 / 0 / 0 | 543 / 0 / 0 | 546 / 0 / 0 | 545 / 0 / 0 | 536 / 0 / 0 |
| MulRan DCC02 | own map, hand-set | 208 / 662 / 0 | 211 / 659 / 0 | 208 / 649 / 0 | 208 / 640 / 0 | 206 / 618 / 0 | 188 / 556 / 0 |
| | own map, final | 208 / 662 / 0 | 211 / 659 / 0 | 208 / 649 / 0 | 208 / 640 / 0 | 206 / 618 / 0 | 188 / 556 / 0 |
| | answered part, hand-set | | 205 / 640 / 0 | 208 / 654 / 0 | 210 / 645 / 0 | 209 / 624 / 0 | 188 / 557 / 0 |
| | answered part, final | | 203 / 638 / 0 | 208 / 654 / 0 | 210 / 644 / 0 | 209 / 623 / 0 | 180 / 541 / 0 |
| NCLT 2012-02-04 | own map, hand-set | 863 / 1 / 0 | 861 / 1 / 0 | 851 / 1 / 0 | 839 / 0 / 0 | 804 / 0 / 0 | 713 / 2 / 0 |
| | own map, final | 872 / 1 / 0 | 872 / 1 / 0 | 859 / 1 / 0 | 846 / 0 / 0 | 813 / 1 / 0 | 718 / 2 / 0 |
| | answered part, hand-set | | 876 / 1 / 0 | 878 / 1 / 0 | 870 / 1 / 0 | 851 / 1 / 0 | 766 / 4 / 0 |
| | answered part, final | | 885 / 1 / 0 | 880 / 1 / 0 | 874 / 1 / 0 | 853 / 2 / 0 | **770 / 5 / 1** |

- No answer in another part of the joint map, with any rule and decision, at any size. Out-of-map steps: 0.
- **Worse with the final decision**: rule 2 at 1,000 km on NCLT keeps the false answer that the hand-set level
  refused (frame 17714, 40.2 m, in the home part; S 3.49, G 3.77, F 2.53, **Fc 3.23** with the home part's 300 views;
  with the own map's statistics S 2.15, refused). Rule 2 with the final decision: 1 false answer in 15,000 test
  queries, as with two tests. Rule 3 (own map): 0.
- DCC02 rule 2 at 1,000 km: 188 -> 180 TPs. NCLT rule 3: +5 to +11 TPs at every size.
- Development sets (k13, n0526) in `tables.md`: no FP at any size with either decision.

### Item 2: maps from odometry poses (loop closure)

| Set, input mode | true-pose map, hand-set | true-pose map, final | odometry map, hand-set | odometry map, final |
|---|---|---|---|---|
| KITTI, single scan | 2,956 / 0 / 0 | 2,954 / 0 / 0 | 2,808 / 0 / 0 | 2,809 / 0 / 0 |
| KITTI, earlier scans (A) | 3,269 / 15 / 0 | 3,265 / 15 / 0 | 3,136 / 50 / 1 | **3,137 / 52 / 3** |
| MulRan, single scan (A odometry map) | 9,882 / 28 / 1 | 9,874 / 27 / 0 | 5,530 / 97 / 2 | 5,522 / 96 / 2 |
| MulRan, earlier scans (A) | 10,081 / 120 / 0 | 10,053 / 117 / 0 | 5,999 / 117 / 9 | 5,993 / 117 / 9 |

Controls: 0 answers of 1,718 (KITTI) and 2,145 (MulRan) with every decision. MulRan with the stored (older)
odometry: single 5,228 / 38 / 0 -> 5,221 / 38 / 0, earlier scans 6,241 / 84 / 10 -> unchanged.
**Worse**: KITTI earlier scans on the odometry map, 1 -> 3 FP at a wrong place: 08 / 933 (90 m, kept by both),
02 / 4336 (156 m, F 2.99, Fc 3.27) and 08 / 948 (108 m, F 3.55, Fc 3.01).

### Item 3: earlier scans with the stored odometry, six car sets

Corrected truth (MulRan across sessions and Sejong); stored truth in `tables.md`. Control answers 0 in every cell.

| Set | earlier scans, hand-set | earlier scans, final | union, hand-set | union, final |
|---|---|---|---|---|
| KITTI global loc. | 2,708 / 13 / 0 | 2,709 / 14 / 0 | 2,796 / 1 / 0 | 2,796 / 1 / 0 |
| KITTI loop closure | 3,282 / 15 / 0 | 3,278 / 15 / 0 | 3,475 / 4 / 0 | 3,473 / 4 / 0 |
| MulRan loop closure | 10,035 / 121 / 0 | 10,007 / 120 / 0 | 10,321 / 42 / 1 | 10,312 / 40 / 0 |
| MulRan across sessions | 6,143 / 185 / 0 | 6,056 / 185 / 0 | 6,500 / 172 / 0 | 6,478 / 172 / 0 |
| NCLT | 21,814 / 1,526 / 0 | 21,981 / 1,551 / 0 | 23,555 / 711 / 0 | 23,707 / 714 / 0 |
| MulRan Sejong | 12,330 / 175 / 0 | 12,236 / 174 / 0 | 13,468 / 166 / 0 | 13,406 / 166 / 0 |
| Six sets (100,036) | 56,312 / 2,035 / 0 | 56,267 / 2,059 / 0 | 60,115 / 1,096 / 1 | 60,172 / 1,097 / 0 |

Stored truth, six sets: earlier scans 51,089 / 7,258 / 0 -> 51,093 / 7,233 / 0; union 54,630 / 6,581 / 1 ->
54,698 / 6,571 / 0. Against repair A (final_calibrated.md): 58,323 / 1,649 / 0 with the final decision.

### Item 4: negative queries (false answers; places in brackets)

| Line | rows | two tests | hand-set | final |
|---|---|---|---|---|
| Car control (six sets), single | 16,758 | 0 | 0 | 0 |
| Car outside the map (six sets), > 50 m, single | 26,916 | 1 (1) | 1 (1) | **0** |
| Road Trip city route, > 200 m, single (development area) | 10,066 | 9 (5) | 0 | **2 (1)** |
| Road Trip farm on the freeway map, > 200 m | 5,448 | 0 | 0 (no F stored) | 0 (no F stored) |
| Joint maps without the own map, development / test | 6,000 / 15,000 | 0 / 0 | 0 / 0 (no F) | 0 / 0 (no F) |
| Hard queries, six car sets | 12,000 | 6 (3) | 5 (2) | **3 (1)** |
| Hard queries, Road Trip five routes | 5,000 | 1 (1) | 1 (1) | 1 (1) |
| Hard queries, city route, single (development area) | 24,311 | 10 (5) | 3 (1) | **5 (3)** |
| Hard queries, city route, accumulated (development area) | 24,311 | 11 | 6 | 6 (3) |
| Car control (six sets), accumulated | 16,758 | 0 | 0 | 0 |
| Car outside the map, > 120 m, accumulated | 13,645 | 0 | 0 | 0 |
| Road Trip city route, > 200 m, accumulated, repair A | 10,066 | 5 (5) | 0 | 0 |
| Cut maps, out-of-map cut queries, single (NCLT 200 / 500 m, RT 200 / 500 m same) | 4,753 / 6,923 / 3,001 / 5,030 | 0 | 0 | 0 |
| Cut maps, out-of-map cut queries, accumulated, same configs | same | 0 / 0 / 0 / 1 | 0 / 0 / 0 / 0 | **0 / 0 / 0 / 1** |
| Cut maps, all cut queries (band classes too), accumulated, RT | 6,253 + out-of-map | 4 | 2 | 3 |

Places of the final column and per-direction lines of the hard city route: `tables.md` and `neg.json`.

- **Worse with the final decision**: (a) city route > 200 m single scan: 0 -> 2 (2024-12-03-13-13 / 861 and 863,
  the two answers named in f_from_map.md section 4.4; development area); (b) hard city-route queries single 3 -> 5;
  (c) cut map RT 500 m, accumulated, out-of-map query 2025-01-08-10-59 / 1736352517079407 (548 m, F 3.32) is answered
  again.
- **Better**: car outside the map 1 -> 0 (MulRan DCC03 / 2795, F 3.73, refused by Fc); hard car queries 5 -> 3
  (KAIST03 b085 with Fc 2.90 and 2.61 refused; the NCLT ones with Fc 3.66 and 3.90 and 5.37 kept); cut RT 500 m band
  query 2025-01-08-11-22 stays refused.

### Item 5: robustness rows

| Table | recount | result (hand-set -> final) |
|---|---|---|
| tab:keys (key_ablation_final.md) | already final | decided with Fc (variant V3 = final design); 49 of 49 cells reproduced with decide_f; nothing to change |
| tab:fc-keys (first key ablation) | **not possible** | 0 of 95 run files hold lm_obj, 0 of 43 map-only files hold obj; needs a new run of the ablation code path with the object count of queries and views (GPU) |
| tab:values (sensitivity) | done | each variant has its own view file with obj. Defaults NCLT 789 / 0 / 0 -> 797 / 1 / 0, MulRan 264 / 162 / 0 -> 279 / 174 / 0; W over 190 other cells 29 -> 28; values above 5 % at an inner step 9 -> 6 (read cap, neighbour radius, largest side drop below) |
| Venman, own detector (row B) | done, derived | rows and views hold no object count; with objects as the only landmark type o = s (shown for row A only): 487 / 2 / 1 -> 485 / 1 / 0 (the 399 m answer refused) |
| Type label removed (no_type.md) | done | default as tab:values; one type unchanged (NCLT 814 / 2 / 0, MulRan 288 / 201 / 0): TP gain of the label NCLT +25 -> +17, MulRan +24 -> +9 |
| tab:fc-tilt (tilt_test.md) | done | single scan: NCLT +8 to +19 TP, FP +0 to +3, W 0; MulRan +5 to +23 TP, W unchanged. NCLT controls (KITTI 00 map, no f3 file) stay on two tests; 0 answers. **Worse**: Riverside03 earlier scans lose TPs (true map 249 / 163 -> 198 / 128, pitch 4 deg 37 -> 10, roll 1 deg 252 -> 188) |
| tab:fc-poseerr (pose_error_map.md) | done | single scan mostly gains TPs; **W rises** in four cells: drift 1.0 % MulRan 8 -> 9 (FP 53 -> 74), drift 0.5 % ramp NCLT 82 -> 85, drift 1.0 % ramp MulRan 30 -> 36, z drift 1.0 % NCLT 120 -> 125 |

Full cells of every item 5 table: `tables.md` sections 5a-5f.

### 5. Not possible from stored rows

- First key ablation (tab:fc-keys): no object count stored (above).
- Out-of-map map-size steps, farm on the freeway map, joint maps: no object count; the counts with any third test are
  bounded by the two-test counts, which are 0.
- Map-size rule 1 (whole joint map): not recounted (not in the draft table; its view sample is stored, so the same
  code would allow it).

### 6. Full tables

The full output of `fc_recount.py tables` follows.

### Check of the method

| Row | published | recomputed | equal |
|---|---|---|---|
| six_single_new_stored | [48433, 5634, 0, 45969] | [48433, 5634, 0, 45969] | True |
| six_single_new_corrected | [53473, 594, 0, 45969] | [53473, 594, 0, 45969] | True |
| six_single_old_corrected | [53161, 581, 1, 46294] | [53161, 581, 1, 46294] | True |
| kgl_single_new | [2466, 0, 0, 4669] | [2466, 0, 0, 4669] | True |
| rt_rt_freeway_opposite_single_new | [1564, 0, 0] | [1564, 0, 0] | True |
| rt_rt_freeway_opposite_single_old | [1564, 0, 0] | [1564, 0, 0] | True |
| rt_rt_glen_same_single_new | [20515, 7, 2] | [20515, 7, 2] | True |
| rt_rt_glen_same_single_old | [20510, 3, 0] | [20510, 3, 0] | True |
| rt_rt_l0718_same_single_new | [9105, 1403, 0] | [9105, 1403, 0] | True |
| rt_rt_l0718_same_single_old | [9107, 1404, 0] | [9107, 1404, 0] | True |

### Item 1: map-size study

Check of the earlier numbers against scale_stats.json: 119 of 119 cells equal.

Entries: TP / FP / W / answers in another part of the joint map.

| Set | Step | rule 3, hand-set (F >= 3.7) | rule 3, final (Fc >= 3) | rule 2, hand-set | rule 2, final | rule 3, two tests | rule 2, two tests |
|---|---|---|---|---|---|---|---|
| KITTI 00 | own | 560 / 0 / 0 / 0 | 560 / 0 / 0 / 0 | - | - | 560 / 0 / 0 / 0 | - |
| KITTI 00 | j10 | 556 / 0 / 0 / 0 | 556 / 0 / 0 / 0 | 550 / 0 / 0 / 0 | 550 / 0 / 0 / 0 | 556 / 0 / 0 / 0 | 550 / 0 / 0 / 0 |
| KITTI 00 | j30 | 553 / 0 / 0 / 0 | 553 / 0 / 0 / 0 | 543 / 0 / 0 / 0 | 543 / 0 / 0 / 0 | 553 / 0 / 0 / 0 | 543 / 0 / 0 / 0 |
| KITTI 00 | j100 | 548 / 0 / 0 / 0 | 548 / 0 / 0 / 0 | 546 / 0 / 0 / 0 | 546 / 0 / 0 / 0 | 548 / 0 / 0 / 0 | 546 / 0 / 0 / 0 |
| KITTI 00 | j316 | 542 / 0 / 0 / 0 | 542 / 0 / 0 / 0 | 545 / 0 / 0 / 0 | 545 / 0 / 0 / 0 | 542 / 0 / 0 / 0 | 545 / 0 / 0 / 0 |
| KITTI 00 | j1000 | 529 / 0 / 0 / 0 | 529 / 0 / 0 / 0 | 536 / 0 / 0 / 0 | 536 / 0 / 0 / 0 | 529 / 0 / 0 / 0 | 536 / 0 / 0 / 0 |
| MulRan DCC02 | own | 208 / 662 / 0 / 0 | 208 / 662 / 0 / 0 | - | - | 208 / 668 / 0 / 0 | - |
| MulRan DCC02 | j10 | 211 / 659 / 0 / 0 | 211 / 659 / 0 / 0 | 205 / 640 / 0 / 0 | 203 / 638 / 0 / 0 | 211 / 663 / 0 / 0 | 205 / 645 / 0 / 0 |
| MulRan DCC02 | j30 | 208 / 649 / 0 / 0 | 208 / 649 / 0 / 0 | 208 / 654 / 0 / 0 | 208 / 654 / 0 / 0 | 209 / 654 / 0 / 0 | 209 / 660 / 0 / 0 |
| MulRan DCC02 | j100 | 208 / 640 / 0 / 0 | 208 / 640 / 0 / 0 | 210 / 645 / 0 / 0 | 210 / 644 / 0 / 0 | 208 / 643 / 0 / 0 | 210 / 646 / 0 / 0 |
| MulRan DCC02 | j316 | 206 / 618 / 0 / 0 | 206 / 618 / 0 / 0 | 209 / 624 / 0 / 0 | 209 / 623 / 0 / 0 | 206 / 618 / 0 / 0 | 209 / 627 / 0 / 0 |
| MulRan DCC02 | j1000 | 188 / 556 / 0 / 0 | 188 / 556 / 0 / 0 | 188 / 557 / 0 / 0 | 180 / 541 / 0 / 0 | 188 / 556 / 0 / 0 | 188 / 557 / 0 / 0 |
| NCLT 2012-02-04 | own | 863 / 1 / 0 / 0 | 872 / 1 / 0 / 0 | - | - | 874 / 1 / 0 / 0 | - |
| NCLT 2012-02-04 | j10 | 861 / 1 / 0 / 0 | 872 / 1 / 0 / 0 | 876 / 1 / 0 / 0 | 885 / 1 / 0 / 0 | 873 / 1 / 0 / 0 | 889 / 1 / 0 / 0 |
| NCLT 2012-02-04 | j30 | 851 / 1 / 0 / 0 | 859 / 1 / 0 / 0 | 878 / 1 / 0 / 0 | 880 / 1 / 0 / 0 | 863 / 1 / 0 / 0 | 880 / 1 / 0 / 0 |
| NCLT 2012-02-04 | j100 | 839 / 0 / 0 / 0 | 846 / 0 / 0 / 0 | 870 / 1 / 0 / 0 | 874 / 1 / 0 / 0 | 851 / 1 / 0 / 0 | 874 / 1 / 0 / 0 |
| NCLT 2012-02-04 | j316 | 804 / 0 / 0 / 0 | 813 / 1 / 0 / 0 | 851 / 1 / 0 / 0 | 853 / 2 / 0 / 0 | 816 / 1 / 0 / 0 | 853 / 2 / 0 / 0 |
| NCLT 2012-02-04 | j1000 | 713 / 2 / 0 / 0 | 718 / 2 / 0 / 0 | 766 / 4 / 0 / 0 | 770 / 5 / 1 / 0 | 721 / 2 / 0 / 0 | 770 / 5 / 1 / 0 |
| k13 (dev) | own | 444 / 0 / 0 / 0 | 444 / 0 / 0 / 0 | - | - | 444 / 0 / 0 / 0 | - |
| k13 (dev) | 10 | 429 / 0 / 0 / 0 | 429 / 0 / 0 / 0 | 429 / 0 / 0 / 0 | 429 / 0 / 0 / 0 | 429 / 0 / 0 / 0 | 429 / 0 / 0 / 0 |
| k13 (dev) | 30 | 425 / 0 / 0 / 0 | 425 / 0 / 0 / 0 | 424 / 0 / 0 / 0 | 424 / 0 / 0 / 0 | 425 / 0 / 0 / 0 | 424 / 0 / 0 / 0 |
| k13 (dev) | 100 | 418 / 0 / 0 / 0 | 418 / 0 / 0 / 0 | 418 / 0 / 0 / 0 | 418 / 0 / 0 / 0 | 418 / 0 / 0 / 0 | 418 / 0 / 0 / 0 |
| n0526 (dev) | own | 759 / 0 / 0 / 0 | 769 / 0 / 0 / 0 | - | - | 778 / 0 / 0 / 0 | - |
| n0526 (dev) | 10 | 738 / 0 / 0 / 0 | 752 / 0 / 0 / 0 | 752 / 0 / 0 / 0 | 768 / 0 / 0 / 0 | 758 / 0 / 0 / 0 | 770 / 0 / 0 / 0 |
| n0526 (dev) | 30 | 716 / 0 / 0 / 0 | 731 / 0 / 0 / 0 | 741 / 0 / 0 / 0 | 745 / 0 / 0 / 0 | 736 / 0 / 0 / 0 | 745 / 0 / 0 / 0 |
| n0526 (dev) | 100 | 671 / 0 / 0 / 0 | 680 / 0 / 0 / 0 | 694 / 0 / 0 / 0 | 711 / 0 / 0 / 0 | 691 / 0 / 0 / 0 | 713 / 0 / 0 / 0 |
| n0526 (dev) | tj1000 | 510 / 0 / 0 / 0 | 518 / 0 / 0 / 0 | 578 / 0 / 0 / 0 | 587 / 0 / 0 / 0 | 525 / 0 / 0 / 0 | 587 / 0 / 0 / 0 |

| Set | Out-of-map step | queries | answers, two tests (home-map statistics) |
|---|---|---|---|
| KITTI 00 | xj10 | 1,000 | 0 |
| KITTI 00 | xj30 | 1,000 | 0 |
| KITTI 00 | xj100 | 1,000 | 0 |
| KITTI 00 | xj316 | 1,000 | 0 |
| KITTI 00 | xj1000 | 1,000 | 0 |
| MulRan DCC02 | xj10 | 1,000 | 0 |
| MulRan DCC02 | xj30 | 1,000 | 0 |
| MulRan DCC02 | xj100 | 1,000 | 0 |
| MulRan DCC02 | xj316 | 1,000 | 0 |
| MulRan DCC02 | xj1000 | 1,000 | 0 |
| NCLT 2012-02-04 | xj10 | 1,000 | 0 |
| NCLT 2012-02-04 | xj30 | 1,000 | 0 |
| NCLT 2012-02-04 | xj100 | 1,000 | 0 |
| NCLT 2012-02-04 | xj316 | 1,000 | 0 |
| NCLT 2012-02-04 | xj1000 | 1,000 | 0 |
| k13 (dev) | x10 | 1,000 | 0 |
| k13 (dev) | x30 | 1,000 | 0 |
| k13 (dev) | x100 | 1,000 | 0 |
| n0526 (dev) | x10 | 1,000 | 0 |
| n0526 (dev) | x30 | 1,000 | 0 |
| n0526 (dev) | x100 | 1,000 | 0 |

### Item 2: maps from odometry poses

| Map, input mode | two tests | hand-set (F >= 3.7) | final (Fc >= 3) | controls: answers (two / hand-set / final) |
|---|---|---|---|---|
| kitti/ours_uf | 2,809 / 1 / 1 | 2,808 / 0 / 0 | 2,809 / 0 / 0 | 0 / 0 / 0 of 1,718 |
| kitti/ours_ufa | 3,137 / 58 / 9 | 3,136 / 50 / 1 | 3,137 / 52 / 3 | 0 / 0 / 0 of 1,718 |
| mulran/ours_uf | 5,230 / 39 / 0 | 5,228 / 38 / 0 | 5,221 / 38 / 0 | 0 / 0 / 0 of 0 |
| mulran/ours_ufa | 6,241 / 84 / 10 | 6,241 / 84 / 10 | 6,241 / 84 / 10 | 0 / 0 / 0 of 0 |
| mulranA/ours_uf | 5,531 / 97 / 2 | 5,530 / 97 / 2 | 5,522 / 96 / 2 | 0 / 0 / 0 of 2,145 |
| mulranA/ours_ufa | 5,999 / 117 / 9 | 5,999 / 117 / 9 | 5,993 / 117 / 9 | 0 / 0 / 0 of 2,145 |

### Item 3: earlier scans, stored odometry (ours_ufa3), corrected truth

| Set | queries | earlier scans, hand-set | earlier scans, final | union, hand-set | union, final | two tests |
|---|---|---|---|---|---|---|
| kgl | 7,135 | 2,708 / 13 / 0; ctl 0 | 2,709 / 14 / 0; ctl 0 | 2,796 / 1 / 0; ctl 0 | 2,796 / 1 / 0; ctl 0 | 2,709 / 14 / 0; ctl 0 |
| klc | 17,135 | 3,282 / 15 / 0; ctl 0 | 3,278 / 15 / 0; ctl 0 | 3,475 / 4 / 0; ctl 0 | 3,473 / 4 / 0; ctl 0 | 3,282 / 16 / 1; ctl 0 |
| mlc | 21,421 | 10,035 / 121 / 0; ctl 0 | 10,007 / 120 / 0; ctl 0 | 10,321 / 42 / 1; ctl 0 | 10,312 / 40 / 0; ctl 0 | 10,057 / 121 / 0; ctl 0 |
| mxs | 8,140 | 6,143 / 185 / 0; ctl 0 | 6,056 / 185 / 0; ctl 0 | 6,500 / 172 / 0; ctl 0 | 6,478 / 172 / 0; ctl 0 | 6,164 / 185 / 0; ctl 0 |
| nclt | 27,970 | 21,814 / 1,526 / 0; ctl 0 | 21,981 / 1,551 / 0; ctl 0 | 23,555 / 711 / 0; ctl 0 | 23,707 / 714 / 0; ctl 0 | 22,105 / 1,567 / 0; ctl 0 |
| sejong | 18,235 | 12,330 / 175 / 0; ctl 0 | 12,236 / 174 / 0; ctl 0 | 13,468 / 166 / 0; ctl 0 | 13,406 / 166 / 0; ctl 0 | 12,345 / 175 / 0; ctl 0 |
| total | 100,036 | 56,312 / 2,035 / 0; ctl 0 | 56,267 / 2,059 / 0; ctl 0 | 60,115 / 1,096 / 1; ctl 0 | 60,172 / 1,097 / 0; ctl 0 | 56,662 / 2,078 / 1; ctl 0 |

### Item 3: earlier scans, stored odometry (ours_ufa3), stored truth

| Set | queries | earlier scans, hand-set | earlier scans, final | union, hand-set | union, final | two tests |
|---|---|---|---|---|---|---|
| kgl | 7,135 | 2,708 / 13 / 0; ctl 0 | 2,709 / 14 / 0; ctl 0 | 2,796 / 1 / 0; ctl 0 | 2,796 / 1 / 0; ctl 0 | 2,709 / 14 / 0; ctl 0 |
| klc | 17,135 | 3,282 / 15 / 0; ctl 0 | 3,278 / 15 / 0; ctl 0 | 3,475 / 4 / 0; ctl 0 | 3,473 / 4 / 0; ctl 0 | 3,282 / 16 / 1; ctl 0 |
| mlc | 21,421 | 10,035 / 121 / 0; ctl 0 | 10,007 / 120 / 0; ctl 0 | 10,321 / 42 / 1; ctl 0 | 10,312 / 40 / 0; ctl 0 | 10,057 / 121 / 0; ctl 0 |
| mxs | 8,140 | 2,848 / 3,480 / 0; ctl 0 | 2,798 / 3,443 / 0; ctl 0 | 3,077 / 3,595 / 0; ctl 0 | 3,058 / 3,592 / 0; ctl 0 | 2,861 / 3,488 / 0; ctl 0 |
| nclt | 27,970 | 21,814 / 1,526 / 0; ctl 0 | 21,981 / 1,551 / 0; ctl 0 | 23,555 / 711 / 0; ctl 0 | 23,707 / 714 / 0; ctl 0 | 22,105 / 1,567 / 0; ctl 0 |
| sejong | 18,235 | 10,402 / 2,103 / 0; ctl 0 | 10,320 / 2,090 / 0; ctl 0 | 11,406 / 2,228 / 0; ctl 0 | 11,352 / 2,220 / 0; ctl 0 | 10,413 / 2,107 / 0; ctl 0 |
| total | 100,036 | 51,089 / 7,258 / 0; ctl 0 | 51,093 / 7,233 / 0; ctl 0 | 54,630 / 6,581 / 1; ctl 0 | 54,698 / 6,571 / 0; ctl 0 | 51,427 / 7,313 / 1; ctl 0 |

### Item 4: negative queries

| Line | rows | false, two tests (places) | false, hand-set | false, final (Fc) |
|---|---|---|---|---|
| Car control (six sets) | 16,758 | 0 (0) | 0 (0) | 0 (0) |
| Car outside the map (six sets), > 50 m | 26,916 | 1 (1) | 1 (1) | 0 (0) |
| Car control (six sets), accumulated | 16,758 | 0 (0) | 0 (0) | 0 (0) |
| Car outside the map (six sets), > 120 m, accumulated | 13,645 | 0 (0) | 0 (0) | 0 (0) |
| Road Trip city route, > 200 m | 10,066 | 9 (5) | 0 (0) | 2 (1) |
| Road Trip farm on the freeway map, > 200 m | 5,448 | 0 | - | - |
| Joint maps without the own map, development | 6,000 | 0 | - | - |
| Joint maps without the own map, test | 15,000 | 0 | - | - |
| Hard queries, six car sets (place taken out) | 12,000 | 6 (3) | 5 (2) | 3 (1) |
| Hard queries, Road Trip five routes (place taken out) | 5,000 | 1 (1) | 1 (1) | 1 (1) |
| Hard queries, Road Trip city route, single, all (place taken out) | 24,311 | 10 (5) | 3 (1) | 5 (3) |
| Hard queries, Road Trip city route, single, same (place taken out) | 21,659 | 8 (5) | 3 (1) | 4 (2) |
| Hard queries, Road Trip city route, single, opposite (place taken out) | 2,652 | 2 (1) | 0 (0) | 1 (1) |
| Hard queries, Road Trip city route, acc, all (place taken out) | 24,311 | 11 (6) | 6 (3) | 6 (3) |
| Hard queries, Road Trip city route, acc, same (place taken out) | 21,659 | 11 (6) | 6 (3) | 6 (3) |
| Hard queries, Road Trip city route, acc, opposite (place taken out) | 2,652 | 0 (0) | 0 (0) | 0 (0) |
| Road Trip city route, > 200 m, accumulated, repair A | 10,066 | 5 | 0 | 0 |

### Cut maps (cut queries; TP / FP / W)

| Config | mode | dir. | class | rows | two tests | hand-set | final |
|---|---|---|---|---|---|---|---|
| nclt_c200 | single | all | out | 4,753 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| nclt_c200 | single | all | lm_lt50_kf_ge50 | 1,519 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| nclt_c200 | single | all | b30_50 | 1,412 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| nclt_c200 | single | all | b15_30 | 977 | 3 / 0 / 0 | 3 / 0 / 0 | 3 / 0 / 0 |
| nclt_c200 | single | all | lt15 | 624 | 86 / 2 / 0 | 79 / 2 / 0 | 82 / 2 / 0 |
| nclt_c200 | acc | all | out | 4,753 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| nclt_c200 | acc | all | out_strict | 2,652 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| nclt_c200 | acc | all | lm_lt50_kf_ge50 | 1,519 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| nclt_c200 | acc | all | b30_50 | 1,412 | 28 / 7 / 0 | 27 / 7 / 0 | 28 / 7 / 0 |
| nclt_c200 | acc | all | b15_30 | 977 | 198 / 38 / 0 | 193 / 38 / 0 | 197 / 38 / 0 |
| nclt_c200 | acc | all | lt15 | 624 | 272 / 23 / 0 | 262 / 22 / 0 | 268 / 23 / 0 |
| nclt_c500 | single | all | out | 6,923 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| nclt_c500 | single | all | lm_lt50_kf_ge50 | 817 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| nclt_c500 | single | all | b30_50 | 612 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| nclt_c500 | single | all | b15_30 | 653 | 99 / 0 / 0 | 90 / 0 / 0 | 98 / 0 / 0 |
| nclt_c500 | single | all | lt15 | 793 | 507 / 5 / 0 | 487 / 4 / 0 | 503 / 5 / 0 |
| nclt_c500 | acc | all | out | 6,923 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| nclt_c500 | acc | all | out_strict | 3,970 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| nclt_c500 | acc | all | lm_lt50_kf_ge50 | 817 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| nclt_c500 | acc | all | b30_50 | 612 | 60 / 4 / 0 | 57 / 3 / 0 | 60 / 4 / 0 |
| nclt_c500 | acc | all | b15_30 | 653 | 290 / 3 / 0 | 286 / 3 / 0 | 290 / 3 / 0 |
| nclt_c500 | acc | all | lt15 | 793 | 568 / 43 / 0 | 559 / 38 / 0 | 565 / 40 / 0 |
| glen_c200 | single | same | out | 3,001 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| glen_c200 | single | same | lm_lt50_kf_ge50 | 2,717 | 5 / 0 / 0 | 5 / 0 / 0 | 5 / 0 / 0 |
| glen_c200 | single | same | b30_50 | 581 | 118 / 0 / 0 | 118 / 0 / 0 | 118 / 0 / 0 |
| glen_c200 | single | same | b15_30 | 432 | 206 / 0 / 0 | 206 / 0 / 0 | 206 / 0 / 0 |
| glen_c200 | single | same | lt15 | 393 | 318 / 0 / 0 | 318 / 0 / 0 | 318 / 0 / 0 |
| glen_c200 | single | opposite | out | 15 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| glen_c200 | single | opposite | lm_lt50_kf_ge50 | 7 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| glen_c200 | single | opposite | b30_50 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| glen_c200 | single | opposite | b15_30 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| glen_c200 | single | opposite | lt15 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| glen_c200 | acc | same | out | 3,001 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| glen_c200 | acc | same | out_strict | 1,098 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| glen_c200 | acc | same | lm_lt50_kf_ge50 | 2,717 | 317 / 3 / 1 | 317 / 3 / 1 | 317 / 3 / 1 |
| glen_c200 | acc | same | b30_50 | 581 | 401 / 0 / 0 | 401 / 0 / 0 | 401 / 0 / 0 |
| glen_c200 | acc | same | b15_30 | 432 | 368 / 0 / 0 | 368 / 0 / 0 | 368 / 0 / 0 |
| glen_c200 | acc | same | lt15 | 393 | 385 / 1 / 0 | 385 / 1 / 0 | 385 / 1 / 0 |
| glen_c200 | acc | opposite | out | 15 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| glen_c200 | acc | opposite | out_strict | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| glen_c200 | acc | opposite | lm_lt50_kf_ge50 | 7 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| glen_c200 | acc | opposite | b30_50 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| glen_c200 | acc | opposite | b15_30 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| glen_c200 | acc | opposite | lt15 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| glen_c500 | single | same | out | 5,030 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| glen_c500 | single | same | lm_lt50_kf_ge50 | 1,840 | 16 / 0 / 0 | 16 / 0 / 0 | 16 / 0 / 0 |
| glen_c500 | single | same | b30_50 | 392 | 71 / 0 / 0 | 71 / 0 / 0 | 71 / 0 / 0 |
| glen_c500 | single | same | b15_30 | 291 | 108 / 0 / 0 | 108 / 0 / 0 | 108 / 0 / 0 |
| glen_c500 | single | same | lt15 | 271 | 204 / 0 / 0 | 204 / 0 / 0 | 204 / 0 / 0 |
| glen_c500 | single | opposite | out | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| glen_c500 | single | opposite | lm_lt50_kf_ge50 | 11 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| glen_c500 | single | opposite | b30_50 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| glen_c500 | single | opposite | b15_30 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| glen_c500 | single | opposite | lt15 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| glen_c500 | acc | same | out | 5,030 | 0 / 1 / 1 | 0 / 0 / 0 | 0 / 1 / 1 |
| glen_c500 | acc | same | out_strict | 3,740 | 0 / 1 / 1 | 0 / 0 / 0 | 0 / 1 / 1 |
| glen_c500 | acc | same | lm_lt50_kf_ge50 | 1,840 | 209 / 1 / 1 | 209 / 0 / 0 | 209 / 0 / 0 |
| glen_c500 | acc | same | b30_50 | 392 | 231 / 0 / 0 | 231 / 0 / 0 | 231 / 0 / 0 |
| glen_c500 | acc | same | b15_30 | 291 | 231 / 1 / 1 | 231 / 1 / 1 | 231 / 1 / 1 |
| glen_c500 | acc | same | lt15 | 271 | 267 / 0 / 0 | 267 / 0 / 0 | 267 / 0 / 0 |
| glen_c500 | acc | opposite | out | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| glen_c500 | acc | opposite | out_strict | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| glen_c500 | acc | opposite | lm_lt50_kf_ge50 | 11 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| glen_c500 | acc | opposite | b30_50 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| glen_c500 | acc | opposite | b15_30 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| glen_c500 | acc | opposite | lt15 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

### False answers of cut queries

| Config | mode | class | query | te (m) | S | G | F | two | hand-set | final |
|---|---|---|---|---|---|---|---|---|---|---|
| glen_c200 | acc | lm_lt50_kf_ge50 | 2025-01-08-10-59 / rt_2025-01-08-10-59_1736352543813782 | 179 | 3.84 | 3.79 | 6.38 | True | True | True |
| glen_c500 | acc | out | 2025-01-08-10-59 / rt_2025-01-08-10-59_1736352517079407 | 548 | 3.80 | 3.51 | 3.32 | True | False | True |
| glen_c500 | acc | lm_lt50_kf_ge50 | 2025-01-08-11-22 / rt_2025-01-08-11-22_1736353903523743 | 95 | 3.97 | 3.73 | 2.98 | True | False | False |
| glen_c500 | acc | b15_30 | 2025-09-22-13-16 / rt_2025-09-22-13-16_1758561990891296 | 516 | 3.13 | 3.99 | 3.97 | True | True | True |

### Hard queries with an F (S, G >= 3)

| Set | map | S | G | F | Fc |
|---|---|---|---|---|---|
| mlc | ours_u_KAIST03_b085 | 3.28 | 4.17 | 4.24 | 2.90 |
| mlc | ours_u_KAIST03_b085 | 3.08 | 4.22 | 3.76 | 2.61 |
| nclt | lm_test2 | 3.13 | 3.70 | 2.30 | 2.21 |
| nclt | lm_test2 | 5.65 | 6.29 | 6.12 | 5.37 |
| nclt | lm_test2 | 4.20 | 3.54 | 4.04 | 3.66 |
| nclt | lm_test2 | 4.22 | 5.18 | 4.33 | 3.90 |
| rt_l0806 | rt_l0806_map | 3.59 | 6.22 | 6.53 | 4.55 |

### Item 5a: key ablation (tab:keys)

Decided again with Fc from the stored rows and per-key map files: 49 of 49 cells equal the stored eval_final.json (already the final decision).

First key ablation (tab:fc-keys): run files with lm_obj 0 of 95, map-only files with obj 0 of 43: no recount possible.

### Item 5b: value sensitivity (tab:values)

Old cells reproduced: mismatches 0.

| Value | inner step, largest TP change NCLT % (hand-set -> final) | MulRan % | W + control answers over all steps (hand-set -> final) |
|---|---|---|---|
| vote_cell | -3.0 -> -2.8 | -2.7 -> -2.2 | 1 -> 1 |
| vote_angle_deg | -1.6 -> -0.9 | +1.1 -> +1.4 | 1 -> 1 |
| take | -3.7 -> -3.1 | -38.6 -> -40.5 | 2 -> 2 |
| fit_radius | +0.0 -> +0.4 | -1.9 -> +0.7 | 1 -> 1 |
| regroup | +1.1 -> +1.9 | -0.8 -> +0.7 | 2 -> 2 |
| count_radius | +1.0 -> +1.4 | -3.8 -> +1.4 | 1 -> 1 |
| groups | -0.5 -> -0.4 | -4.2 -> -2.5 | 0 -> 0 |
| lm_gate | +0.0 -> +0.0 | +0.0 -> +0.0 | 0 -> 0 |
| lm_radius | -11.4 -> -10.8 | -46.2 -> -59.9 | 3 -> 2 |
| lm_top | -0.8 -> +0.6 | -3.4 -> -2.2 | 0 -> 0 |
| other_m | +0.3 -> +0.3 | -0.8 -> +1.1 | 2 -> 2 |
| hash_radius | -5.4 -> -5.1 | -8.3 -> -6.1 | 2 -> 2 |
| pool_radii | -0.1 -> +0.8 | -6.8 -> -5.0 | 0 -> 0 |
| final_radius | -0.4 -> +1.5 | -2.7 -> -2.2 | 0 -> 0 |
| query_cap | -2.5 -> -2.3 | -16.7 -> +15.4 | 3 -> 3 |
| cell_cap | -2.4 -> -2.0 | -6.1 -> -1.1 | 1 -> 1 |
| order_slack | +0.1 -> +0.1 | -2.7 -> -1.4 | 0 -> 0 |
| perturb_shift | +1.0 -> +1.1 | -4.2 -> -2.2 | 1 -> 1 |
| neighborhood_radius | -1.0 -> -0.8 | -9.5 -> -2.5 | 0 -> 0 |
| min_span | +0.9 -> +1.1 | -16.7 -> -14.7 | 2 -> 2 |
| max_span | -0.1 -> -0.1 | -5.3 -> +2.9 | 2 -> 2 |
| stop_drop | -1.3 -> -0.8 | -4.9 -> -1.1 | 3 -> 3 |
| exclusion | -4.7 -> -4.5 | -3.4 -> +3.6 | 2 -> 2 |
| tail_q | +1.0 -> +0.8 | -4.2 -> -2.5 | 0 -> 0 |

| Value | step | set | hand-set: TP / FP (W) | final | control answers (hand-set / final) |
|---|---|---|---|---|---|
| default | default | nclt | 789 / 0 (0) | 797 / 1 (0) | 0 / 0 |
| default | default | mulran | 264 / 162 (0) | 279 / 174 (0) | 0 / 0 |
| vote_cell | 1.5 | nclt | 772 / 0 (0) | 783 / 0 (0) | 0 / 0 |
| vote_cell | 1.5 | mulran | 260 / 157 (0) | 264 / 162 (0) | 0 / 0 |
| vote_cell | 2.25 | nclt | 765 / 1 (0) | 775 / 1 (0) | 0 / 0 |
| vote_cell | 2.25 | mulran | 257 / 152 (0) | 277 / 166 (0) | 0 / 0 |
| vote_cell | 4.5 | nclt | 771 / 0 (0) | 786 / 0 (0) | 0 / 0 |
| vote_cell | 4.5 | mulran | 259 / 158 (0) | 273 / 175 (0) | 0 / 0 |
| vote_cell | 6.0 | nclt | 787 / 0 (0) | 789 / 0 (0) | 0 / 0 |
| vote_cell | 6.0 | mulran | 256 / 175 (1) | 274 / 189 (1) | 0 / 0 |
| vote_angle_deg | 5.0 | nclt | 784 / 0 (0) | 797 / 0 (0) | 0 / 0 |
| vote_angle_deg | 5.0 | mulran | 268 / 170 (0) | 283 / 177 (0) | 0 / 0 |
| vote_angle_deg | 7.5 | nclt | 776 / 0 (0) | 790 / 0 (0) | 0 / 0 |
| vote_angle_deg | 7.5 | mulran | 262 / 163 (1) | 283 / 176 (1) | 0 / 0 |
| vote_angle_deg | 15.0 | nclt | 781 / 0 (0) | 790 / 1 (0) | 0 / 0 |
| vote_angle_deg | 15.0 | mulran | 267 / 173 (0) | 283 / 191 (0) | 0 / 0 |
| vote_angle_deg | 20.0 | nclt | 794 / 0 (0) | 802 / 1 (0) | 0 / 0 |
| vote_angle_deg | 20.0 | mulran | 254 / 164 (0) | 276 / 177 (0) | 0 / 0 |
| take | 4 | nclt | 700 / 1 (0) | 706 / 1 (0) | 0 / 0 |
| take | 4 | mulran | 180 / 160 (0) | 180 / 162 (0) | 0 / 0 |
| take | 6 | nclt | 760 / 0 (0) | 772 / 0 (0) | 0 / 0 |
| take | 6 | mulran | 277 / 206 (0) | 309 / 220 (0) | 0 / 0 |
| take | 12 | nclt | 766 / 1 (0) | 784 / 1 (0) | 0 / 0 |
| take | 12 | mulran | 162 / 67 (0) | 166 / 68 (0) | 0 / 0 |
| take | 16 | nclt | 745 / 2 (0) | 748 / 2 (0) | 0 / 0 |
| take | 16 | mulran | 101 / 80 (2) | 98 / 78 (2) | 0 / 0 |
| fit_radius | 0.25 | nclt | 752 / 0 (0) | 763 / 1 (0) | 0 / 0 |
| fit_radius | 0.25 | mulran | 236 / 161 (1) | 247 / 166 (1) | 0 / 0 |
| fit_radius | 0.375 | nclt | 789 / 0 (0) | 800 / 0 (0) | 0 / 0 |
| fit_radius | 0.375 | mulran | 259 / 169 (0) | 281 / 179 (0) | 0 / 0 |
| fit_radius | 0.75 | nclt | 789 / 0 (0) | 797 / 1 (0) | 0 / 0 |
| fit_radius | 0.75 | mulran | 264 / 162 (0) | 279 / 174 (0) | 0 / 0 |
| fit_radius | 1.0 | nclt | 789 / 0 (0) | 797 / 1 (0) | 0 / 0 |
| fit_radius | 1.0 | mulran | 264 / 162 (0) | 279 / 174 (0) | 0 / 0 |
| regroup | 0.75 | nclt | 779 / 0 (0) | 788 / 0 (0) | 0 / 0 |
| regroup | 0.75 | mulran | 251 / 152 (0) | 271 / 166 (0) | 0 / 0 |
| regroup | 1.125 | nclt | 785 / 0 (0) | 799 / 1 (0) | 0 / 0 |
| regroup | 1.125 | mulran | 264 / 153 (0) | 278 / 169 (0) | 0 / 0 |
| regroup | 2.25 | nclt | 798 / 0 (0) | 812 / 0 (0) | 0 / 0 |
| regroup | 2.25 | mulran | 262 / 165 (1) | 281 / 180 (1) | 0 / 0 |
| regroup | 3.0 | nclt | 787 / 0 (0) | 802 / 0 (0) | 0 / 0 |
| regroup | 3.0 | mulran | 265 / 166 (1) | 289 / 181 (1) | 0 / 0 |
| count_radius | 0.4 | nclt | 783 / 0 (0) | 792 / 0 (0) | 0 / 0 |
| count_radius | 0.4 | mulran | 239 / 153 (1) | 264 / 166 (1) | 0 / 0 |
| count_radius | 0.6 | nclt | 793 / 0 (0) | 797 / 1 (0) | 0 / 0 |
| count_radius | 0.6 | mulran | 254 / 161 (0) | 277 / 174 (0) | 0 / 0 |
| count_radius | 1.2 | nclt | 797 / 0 (0) | 808 / 1 (0) | 0 / 0 |
| count_radius | 1.2 | mulran | 257 / 163 (0) | 283 / 178 (0) | 0 / 0 |
| count_radius | 1.6 | nclt | 802 / 0 (0) | 809 / 1 (0) | 0 / 0 |
| count_radius | 1.6 | mulran | 269 / 166 (0) | 288 / 178 (0) | 0 / 0 |
| groups | 25 | nclt | 788 / 0 (0) | 793 / 1 (0) | 0 / 0 |
| groups | 25 | mulran | 257 / 160 (0) | 275 / 174 (0) | 0 / 0 |
| groups | 38 | nclt | 785 / 0 (0) | 794 / 1 (0) | 0 / 0 |
| groups | 38 | mulran | 253 / 162 (0) | 274 / 176 (0) | 0 / 0 |
| groups | 64 | nclt | 787 / 0 (0) | 795 / 0 (0) | 0 / 0 |
| groups | 64 | mulran | 255 / 161 (0) | 272 / 173 (0) | 0 / 0 |
| lm_gate | 0.75 | nclt | 789 / 0 (0) | 797 / 1 (0) | 0 / 0 |
| lm_gate | 0.75 | mulran | 264 / 162 (0) | 279 / 174 (0) | 0 / 0 |
| lm_gate | 1.125 | nclt | 789 / 0 (0) | 797 / 1 (0) | 0 / 0 |
| lm_gate | 1.125 | mulran | 264 / 162 (0) | 279 / 174 (0) | 0 / 0 |
| lm_gate | 2.25 | nclt | 789 / 0 (0) | 797 / 1 (0) | 0 / 0 |
| lm_gate | 2.25 | mulran | 264 / 162 (0) | 279 / 174 (0) | 0 / 0 |
| lm_gate | 3.0 | nclt | 789 / 0 (0) | 797 / 1 (0) | 0 / 0 |
| lm_gate | 3.0 | mulran | 264 / 162 (0) | 279 / 174 (0) | 0 / 0 |
| lm_radius | 0.15 | nclt | 356 / 0 (0) | 410 / 0 (0) | 0 / 0 |
| lm_radius | 0.15 | mulran | 1 / 2 (0) | 0 / 0 (0) | 0 / 0 |
| lm_radius | 0.225 | nclt | 699 / 0 (0) | 711 / 1 (0) | 0 / 0 |
| lm_radius | 0.225 | mulran | 142 / 96 (3) | 112 / 72 (2) | 0 / 0 |
| lm_radius | 0.45 | nclt | 830 / 0 (0) | 831 / 0 (0) | 0 / 0 |
| lm_radius | 0.45 | mulran | 296 / 197 (0) | 298 / 199 (0) | 0 / 0 |
| lm_radius | 0.6 | nclt | 824 / 1 (0) | 830 / 1 (0) | 0 / 0 |
| lm_radius | 0.6 | mulran | 294 / 215 (0) | 297 / 215 (0) | 0 / 0 |
| lm_top | 3 | nclt | 788 / 0 (0) | 788 / 0 (0) | 0 / 0 |
| lm_top | 3 | mulran | 242 / 149 (0) | 257 / 161 (0) | 0 / 0 |
| lm_top | 4 | nclt | 783 / 0 (0) | 794 / 0 (0) | 0 / 0 |
| lm_top | 4 | mulran | 261 / 157 (0) | 273 / 167 (0) | 0 / 0 |
| lm_top | 8 | nclt | 795 / 0 (0) | 802 / 1 (0) | 0 / 0 |
| lm_top | 8 | mulran | 255 / 157 (0) | 277 / 172 (0) | 0 / 0 |
| lm_top | 10 | nclt | 798 / 0 (0) | 805 / 1 (0) | 0 / 0 |
| lm_top | 10 | mulran | 255 / 157 (0) | 277 / 172 (0) | 0 / 0 |
| other_m | 2.5 | nclt | 789 / 0 (0) | 796 / 1 (0) | 0 / 0 |
| other_m | 2.5 | mulran | 264 / 163 (1) | 282 / 177 (1) | 0 / 0 |
| other_m | 3.75 | nclt | 788 / 0 (0) | 796 / 1 (0) | 0 / 0 |
| other_m | 3.75 | mulran | 264 / 163 (1) | 282 / 177 (1) | 0 / 0 |
| other_m | 7.5 | nclt | 791 / 0 (0) | 799 / 1 (0) | 0 / 0 |
| other_m | 7.5 | mulran | 262 / 163 (0) | 277 / 175 (0) | 0 / 0 |
| other_m | 10.0 | nclt | 792 / 0 (0) | 800 / 0 (0) | 0 / 0 |
| other_m | 10.0 | mulran | 258 / 155 (0) | 272 / 166 (0) | 0 / 0 |
| hash_radius | 0.4 | nclt | 713 / 0 (0) | 725 / 0 (0) | 0 / 0 |
| hash_radius | 0.4 | mulran | 170 / 95 (1) | 174 / 98 (1) | 0 / 0 |
| hash_radius | 0.6 | nclt | 746 / 0 (0) | 756 / 0 (0) | 0 / 0 |
| hash_radius | 0.6 | mulran | 242 / 141 (1) | 262 / 150 (1) | 0 / 0 |
| hash_radius | 1.2 | nclt | 803 / 0 (0) | 815 / 0 (0) | 0 / 0 |
| hash_radius | 1.2 | mulran | 250 / 162 (0) | 266 / 171 (0) | 0 / 0 |
| hash_radius | 1.6 | nclt | 801 / 0 (0) | 817 / 0 (0) | 0 / 0 |
| hash_radius | 1.6 | mulran | 240 / 147 (0) | 251 / 153 (0) | 0 / 0 |
| pool_radii | 0.5 | nclt | 777 / 0 (0) | 785 / 0 (0) | 0 / 0 |
| pool_radii | 0.5 | mulran | 242 / 149 (0) | 271 / 160 (0) | 0 / 0 |
| pool_radii | 0.75 | nclt | 788 / 0 (0) | 803 / 1 (0) | 0 / 0 |
| pool_radii | 0.75 | mulran | 250 / 163 (0) | 265 / 174 (0) | 0 / 0 |
| pool_radii | 1.5 | nclt | 789 / 0 (0) | 801 / 0 (0) | 0 / 0 |
| pool_radii | 1.5 | mulran | 246 / 156 (0) | 273 / 171 (0) | 0 / 0 |
| pool_radii | 2.0 | nclt | 778 / 0 (0) | 794 / 0 (0) | 0 / 0 |
| pool_radii | 2.0 | mulran | 253 / 157 (0) | 275 / 170 (0) | 0 / 0 |
| final_radius | 0.2 | nclt | 793 / 1 (0) | 807 / 1 (0) | 0 / 0 |
| final_radius | 0.2 | mulran | 251 / 154 (0) | 271 / 169 (0) | 0 / 0 |
| final_radius | 0.3 | nclt | 791 / 0 (0) | 801 / 1 (0) | 0 / 0 |
| final_radius | 0.3 | mulran | 257 / 162 (0) | 273 / 177 (0) | 0 / 0 |
| final_radius | 0.6 | nclt | 786 / 0 (0) | 809 / 1 (0) | 0 / 0 |
| final_radius | 0.6 | mulran | 258 / 165 (0) | 273 / 184 (0) | 0 / 0 |
| final_radius | 0.8 | nclt | 785 / 0 (0) | 801 / 1 (0) | 0 / 0 |
| final_radius | 0.8 | mulran | 266 / 169 (0) | 283 / 177 (0) | 0 / 0 |
| query_cap | 512 | nclt | 723 / 1 (0) | 732 / 1 (0) | 0 / 0 |
| query_cap | 512 | mulran | 137 / 66 (1) | 137 / 66 (1) | 0 / 0 |
| query_cap | 768 | nclt | 776 / 0 (0) | 786 / 1 (0) | 0 / 0 |
| query_cap | 768 | mulran | 220 / 126 (0) | 238 / 134 (0) | 0 / 0 |
| query_cap | 1536 | nclt | 769 / 1 (0) | 779 / 1 (0) | 0 / 0 |
| query_cap | 1536 | mulran | 302 / 197 (1) | 322 / 215 (1) | 0 / 0 |
| query_cap | 2048 | nclt | 766 / 1 (0) | 773 / 1 (0) | 0 / 0 |
| query_cap | 2048 | mulran | 302 / 216 (1) | 326 / 227 (1) | 0 / 0 |
| cell_cap | 128 | nclt | 783 / 1 (0) | 798 / 1 (0) | 0 / 0 |
| cell_cap | 128 | mulran | 261 / 167 (1) | 275 / 181 (1) | 0 / 0 |
| cell_cap | 192 | nclt | 783 / 0 (0) | 791 / 0 (0) | 0 / 0 |
| cell_cap | 192 | mulran | 248 / 158 (0) | 276 / 169 (0) | 0 / 0 |
| cell_cap | 384 | nclt | 770 / 0 (0) | 781 / 0 (0) | 0 / 0 |
| cell_cap | 384 | mulran | 257 / 173 (0) | 276 / 183 (0) | 0 / 0 |
| cell_cap | 512 | nclt | 779 / 0 (0) | 794 / 0 (0) | 0 / 0 |
| cell_cap | 512 | mulran | 244 / 152 (0) | 265 / 170 (0) | 0 / 0 |
| order_slack | 0.3 | nclt | 786 / 0 (0) | 798 / 0 (0) | 0 / 0 |
| order_slack | 0.3 | mulran | 253 / 161 (0) | 273 / 175 (0) | 0 / 0 |
| order_slack | 0.45 | nclt | 790 / 0 (0) | 797 / 1 (0) | 0 / 0 |
| order_slack | 0.45 | mulran | 257 / 161 (0) | 275 / 175 (0) | 0 / 0 |
| order_slack | 0.9 | nclt | 790 / 0 (0) | 798 / 1 (0) | 0 / 0 |
| order_slack | 0.9 | mulran | 264 / 162 (0) | 279 / 174 (0) | 0 / 0 |
| order_slack | 1.2 | nclt | 790 / 0 (0) | 798 / 1 (0) | 0 / 0 |
| order_slack | 1.2 | mulran | 264 / 162 (0) | 279 / 174 (0) | 0 / 0 |
| perturb_shift | 3.0 | nclt | 789 / 0 (0) | 801 / 0 (0) | 0 / 0 |
| perturb_shift | 3.0 | mulran | 280 / 173 (1) | 283 / 177 (1) | 0 / 0 |
| perturb_shift | 4.5 | nclt | 797 / 0 (0) | 806 / 1 (0) | 0 / 0 |
| perturb_shift | 4.5 | mulran | 268 / 169 (0) | 281 / 182 (0) | 0 / 0 |
| perturb_shift | 9.0 | nclt | 782 / 0 (0) | 795 / 0 (0) | 0 / 0 |
| perturb_shift | 9.0 | mulran | 253 / 151 (0) | 273 / 167 (0) | 0 / 0 |
| perturb_shift | 12.0 | nclt | 771 / 0 (0) | 785 / 0 (0) | 0 / 0 |
| perturb_shift | 12.0 | mulran | 246 / 145 (0) | 264 / 162 (0) | 0 / 0 |
| neighborhood_radius | 12.5 | nclt | 777 / 1 (0) | 792 / 1 (0) | 0 / 0 |
| neighborhood_radius | 12.5 | mulran | 277 / 185 (0) | 291 / 201 (0) | 0 / 0 |
| neighborhood_radius | 18.75 | nclt | 781 / 0 (0) | 791 / 0 (0) | 0 / 0 |
| neighborhood_radius | 18.75 | mulran | 239 / 149 (0) | 272 / 172 (0) | 0 / 0 |
| neighborhood_radius | 37.5 | nclt | 781 / 0 (0) | 799 / 0 (0) | 0 / 0 |
| neighborhood_radius | 37.5 | mulran | 253 / 158 (0) | 274 / 170 (0) | 0 / 0 |
| neighborhood_radius | 50.0 | nclt | 782 / 1 (0) | 790 / 1 (0) | 0 / 0 |
| neighborhood_radius | 50.0 | mulran | 250 / 160 (0) | 268 / 176 (0) | 0 / 0 |
| min_span | 2.0 | nclt | 784 / 0 (0) | 792 / 0 (0) | 0 / 0 |
| min_span | 2.0 | mulran | 261 / 159 (0) | 283 / 169 (0) | 0 / 0 |
| min_span | 3.0 | nclt | 785 / 0 (0) | 797 / 0 (0) | 0 / 0 |
| min_span | 3.0 | mulran | 267 / 175 (1) | 280 / 180 (1) | 0 / 0 |
| min_span | 6.0 | nclt | 796 / 0 (0) | 806 / 0 (0) | 0 / 0 |
| min_span | 6.0 | mulran | 220 / 165 (0) | 238 / 171 (0) | 0 / 0 |
| min_span | 8.0 | nclt | 717 / 0 (0) | 726 / 1 (0) | 0 / 0 |
| min_span | 8.0 | mulran | 134 / 97 (1) | 135 / 98 (1) | 0 / 0 |
| max_span | 20.0 | nclt | 770 / 0 (0) | 781 / 0 (0) | 0 / 0 |
| max_span | 20.0 | mulran | 262 / 170 (0) | 280 / 181 (0) | 0 / 0 |
| max_span | 30.0 | nclt | 788 / 0 (0) | 796 / 1 (0) | 0 / 0 |
| max_span | 30.0 | mulran | 250 / 160 (0) | 275 / 171 (0) | 0 / 0 |
| max_span | 60.0 | nclt | 789 / 0 (0) | 797 / 1 (0) | 0 / 0 |
| max_span | 60.0 | mulran | 269 / 167 (1) | 287 / 181 (1) | 0 / 0 |
| max_span | 80.0 | nclt | 789 / 0 (0) | 797 / 1 (0) | 0 / 0 |
| max_span | 80.0 | mulran | 269 / 167 (1) | 287 / 181 (1) | 0 / 0 |
| stop_drop | 0.1 | nclt | 781 / 0 (0) | 794 / 0 (0) | 0 / 0 |
| stop_drop | 0.1 | mulran | 249 / 151 (1) | 273 / 166 (1) | 0 / 0 |
| stop_drop | 0.15 | nclt | 779 / 1 (0) | 791 / 2 (0) | 0 / 0 |
| stop_drop | 0.15 | mulran | 251 / 153 (1) | 279 / 169 (1) | 0 / 0 |
| stop_drop | 0.3 | nclt | 784 / 0 (0) | 794 / 0 (0) | 0 / 0 |
| stop_drop | 0.3 | mulran | 259 / 168 (0) | 276 / 174 (0) | 0 / 0 |
| stop_drop | 0.4 | nclt | 779 / 0 (0) | 792 / 0 (0) | 0 / 0 |
| stop_drop | 0.4 | mulran | 237 / 160 (1) | 262 / 173 (1) | 0 / 0 |
| exclusion | 15.0 | nclt | 694 / 0 (0) | 707 / 0 (0) | 0 / 0 |
| exclusion | 15.0 | mulran | 252 / 157 (0) | 266 / 169 (0) | 0 / 0 |
| exclusion | 22.5 | nclt | 752 / 0 (0) | 761 / 0 (0) | 0 / 0 |
| exclusion | 22.5 | mulran | 255 / 159 (0) | 272 / 173 (0) | 0 / 0 |
| exclusion | 45.0 | nclt | 814 / 1 (0) | 826 / 1 (0) | 0 / 0 |
| exclusion | 45.0 | mulran | 269 / 168 (1) | 289 / 184 (1) | 0 / 0 |
| exclusion | 60.0 | nclt | 829 / 1 (0) | 838 / 1 (0) | 0 / 0 |
| exclusion | 60.0 | mulran | 272 / 174 (1) | 296 / 187 (1) | 0 / 0 |
| tail_q | 0.95 | nclt | 767 / 0 (0) | 770 / 0 (0) | 0 / 0 |
| tail_q | 0.95 | mulran | 272 / 169 (0) | 280 / 179 (0) | 0 / 0 |
| tail_q | 0.925 | nclt | 786 / 0 (0) | 792 / 0 (0) | 0 / 0 |
| tail_q | 0.925 | mulran | 272 / 168 (0) | 283 / 178 (0) | 0 / 0 |
| tail_q | 0.85 | nclt | 797 / 0 (0) | 803 / 1 (0) | 0 / 0 |
| tail_q | 0.85 | mulran | 253 / 156 (0) | 272 / 169 (0) | 0 / 0 |
| tail_q | 0.8 | nclt | 801 / 0 (0) | 804 / 1 (0) | 0 / 0 |
| tail_q | 0.8 | mulran | 237 / 138 (0) | 267 / 163 (0) | 0 / 0 |

### Item 5c: Venman, own detector (row B; derived o = s)

Two tests (stored answer reproduced: True): 487 / 2 (1); hand-set F >= 3.7: 487 / 2 (1); final: 485 / 1 (0).

### Item 5d: type label removed (no_type.md)

| Set | variant | hand-set | final | old reproduced |
|---|---|---|---|---|
| mulran | default | 264 / 162 (0) | 279 / 174 (0) | True |
| mulran | one | 288 / 201 (0) | 288 / 201 (0) | True |
| nclt | default | 789 / 0 (0) | 797 / 1 (0) | True |
| nclt | one | 814 / 2 (0) | 814 / 2 (0) | True |

### Item 5e: tilt (tilt_test.md)

Old cells reproduced: mismatches 0.

| Set | row | form | axis | tilt (deg) | hand-set | final | control answers (hand-set / final) |
|---|---|---|---|---|---|---|---|
| mulran | acc | lm | none | 0 | 249 / 163 (0) | 198 / 128 (0) | 0 / 0 |
| mulran | acc | lm | roll | 1 | 250 / 157 (0) | 200 / 126 (0) | 0 / 0 |
| mulran | acc | lm | roll | 2 | 251 / 158 (0) | 204 / 127 (0) | 0 / 0 |
| mulran | acc | lm | roll | 3 | 251 / 156 (0) | 207 / 120 (0) | 0 / 0 |
| mulran | acc | lm | roll | 5 | 245 / 136 (0) | 196 / 113 (0) | 0 / 0 |
| mulran | acc | lm | roll | 7.5 | 218 / 100 (0) | 170 / 76 (0) | 0 / 0 |
| mulran | acc | lm | roll | 10 | 175 / 71 (0) | 139 / 57 (0) | 0 / 0 |
| mulran | acc | lm | pitch | 1 | 242 / 146 (0) | 192 / 122 (0) | 0 / 0 |
| mulran | acc | lm | pitch | 2 | 248 / 149 (0) | 192 / 123 (0) | 0 / 0 |
| mulran | acc | lm | pitch | 3 | 228 / 132 (0) | 176 / 106 (0) | 0 / 0 |
| mulran | acc | lm | pitch | 5 | 162 / 80 (0) | 118 / 69 (0) | 0 / 0 |
| mulran | acc | lm | pitch | 7.5 | 66 / 37 (0) | 50 / 33 (0) | 0 / 0 |
| mulran | acc | lm | pitch | 10 | 22 / 10 (0) | 19 / 9 (0) | 0 / 0 |
| mulran | acc | lm | rand | 1 | 246 / 150 (0) | 197 / 119 (0) | 0 / 0 |
| mulran | acc | lm | rand | 2 | 240 / 146 (0) | 188 / 120 (0) | 0 / 0 |
| mulran | acc | lm | rand | 3 | 244 / 154 (0) | 188 / 116 (0) | 0 / 0 |
| mulran | acc | lm | rand | 5 | 209 / 127 (0) | 153 / 102 (0) | 0 / 0 |
| mulran | acc | lm | rand | 7.5 | 138 / 62 (0) | 109 / 50 (0) | 0 / 0 |
| mulran | acc | lm | rand | 10 | 85 / 43 (0) | 65 / 34 (0) | 0 / 0 |
| mulran | acc | scan | none | 0 | 68 / 49 (0) | 52 / 41 (0) | 0 / 0 |
| mulran | acc | scan | roll | 1 | 68 / 46 (0) | 48 / 38 (0) | 0 / 0 |
| mulran | acc | scan | roll | 2 | 66 / 39 (0) | 52 / 32 (0) | 0 / 0 |
| mulran | acc | scan | roll | 3 | 60 / 33 (0) | 40 / 26 (0) | 0 / 0 |
| mulran | acc | scan | roll | 5 | 44 / 24 (0) | 22 / 21 (0) | 0 / 0 |
| mulran | acc | scan | roll | 7.5 | 19 / 9 (0) | 11 / 9 (0) | 0 / 0 |
| mulran | acc | scan | roll | 10 | 7 / 2 (0) | 3 / 2 (0) | 0 / 0 |
| mulran | acc | scan | pitch | 1 | 72 / 43 (0) | 50 / 34 (0) | 0 / 0 |
| mulran | acc | scan | pitch | 2 | 62 / 44 (0) | 44 / 36 (0) | 0 / 0 |
| mulran | acc | scan | pitch | 3 | 57 / 34 (0) | 43 / 30 (0) | 0 / 0 |
| mulran | acc | scan | pitch | 5 | 35 / 12 (0) | 24 / 12 (0) | 0 / 0 |
| mulran | acc | scan | pitch | 7.5 | 11 / 5 (0) | 6 / 4 (0) | 0 / 0 |
| mulran | acc | scan | pitch | 10 | 1 / 1 (0) | 1 / 1 (0) | 0 / 0 |
| mulran | acc | scan | rand | 1 | 70 / 46 (0) | 52 / 38 (0) | 0 / 0 |
| mulran | acc | scan | rand | 2 | 66 / 47 (0) | 48 / 41 (0) | 0 / 0 |
| mulran | acc | scan | rand | 3 | 66 / 41 (0) | 42 / 34 (0) | 0 / 0 |
| mulran | acc | scan | rand | 5 | 43 / 24 (0) | 34 / 20 (0) | 0 / 0 |
| mulran | acc | scan | rand | 7.5 | 14 / 11 (0) | 10 / 10 (0) | 0 / 0 |
| mulran | acc | scan | rand | 10 | 1 / 4 (0) | 1 / 3 (0) | 0 / 0 |
| mulran | single | lm | none | 0 | 264 / 162 (0) | 279 / 174 (0) | 0 / 0 |
| mulran | single | lm | roll | 1 | 262 / 160 (0) | 278 / 170 (0) | 0 / 0 |
| mulran | single | lm | roll | 2 | 258 / 153 (1) | 273 / 160 (1) | 0 / 0 |
| mulran | single | lm | roll | 3 | 243 / 149 (2) | 259 / 155 (2) | 0 / 0 |
| mulran | single | lm | roll | 5 | 203 / 119 (0) | 221 / 124 (0) | 0 / 0 |
| mulran | single | lm | roll | 7.5 | 156 / 74 (0) | 167 / 81 (0) | 0 / 0 |
| mulran | single | lm | roll | 10 | 106 / 48 (1) | 113 / 51 (1) | 0 / 0 |
| mulran | single | lm | pitch | 1 | 252 / 158 (0) | 273 / 169 (0) | 0 / 0 |
| mulran | single | lm | pitch | 2 | 236 / 142 (0) | 252 / 149 (0) | 0 / 0 |
| mulran | single | lm | pitch | 3 | 210 / 110 (0) | 231 / 121 (0) | 0 / 0 |
| mulran | single | lm | pitch | 5 | 150 / 48 (1) | 155 / 55 (1) | 0 / 0 |
| mulran | single | lm | pitch | 7.5 | 62 / 23 (1) | 70 / 24 (1) | 0 / 0 |
| mulran | single | lm | pitch | 10 | 28 / 7 (1) | 34 / 9 (1) | 0 / 0 |
| mulran | single | lm | rand | 1 | 262 / 160 (0) | 278 / 173 (0) | 0 / 0 |
| mulran | single | lm | rand | 2 | 252 / 157 (0) | 270 / 164 (0) | 0 / 0 |
| mulran | single | lm | rand | 3 | 239 / 151 (0) | 262 / 158 (0) | 0 / 0 |
| mulran | single | lm | rand | 5 | 196 / 107 (1) | 212 / 118 (1) | 0 / 0 |
| mulran | single | lm | rand | 7.5 | 143 / 72 (0) | 154 / 76 (0) | 0 / 0 |
| mulran | single | lm | rand | 10 | 70 / 45 (2) | 79 / 49 (2) | 0 / 0 |
| mulran | single | scan | none | 0 | 264 / 162 (0) | 279 / 174 (0) | 0 / 0 |
| mulran | single | scan | roll | 1 | 260 / 167 (0) | 280 / 175 (0) | 0 / 0 |
| mulran | single | scan | roll | 2 | 243 / 145 (0) | 267 / 153 (0) | 0 / 0 |
| mulran | single | scan | roll | 3 | 217 / 119 (0) | 247 / 127 (0) | 0 / 0 |
| mulran | single | scan | roll | 5 | 135 / 60 (0) | 146 / 66 (0) | 0 / 0 |
| mulran | single | scan | roll | 7.5 | 57 / 28 (0) | 68 / 30 (0) | 0 / 0 |
| mulran | single | scan | roll | 10 | 7 / 4 (0) | 10 / 6 (0) | 0 / 0 |
| mulran | single | scan | pitch | 1 | 259 / 140 (0) | 279 / 151 (0) | 0 / 0 |
| mulran | single | scan | pitch | 2 | 231 / 126 (0) | 243 / 133 (0) | 0 / 0 |
| mulran | single | scan | pitch | 3 | 192 / 86 (1) | 210 / 95 (1) | 0 / 0 |
| mulran | single | scan | pitch | 5 | 98 / 24 (0) | 113 / 29 (0) | 0 / 0 |
| mulran | single | scan | pitch | 7.5 | 19 / 8 (0) | 26 / 9 (0) | 0 / 0 |
| mulran | single | scan | pitch | 10 | 3 / 0 (0) | 6 / 0 (0) | 0 / 0 |
| mulran | single | scan | rand | 1 | 259 / 161 (0) | 284 / 165 (0) | 0 / 0 |
| mulran | single | scan | rand | 2 | 244 / 147 (1) | 263 / 159 (1) | 0 / 0 |
| mulran | single | scan | rand | 3 | 232 / 129 (0) | 258 / 141 (0) | 0 / 0 |
| mulran | single | scan | rand | 5 | 164 / 96 (1) | 180 / 102 (1) | 0 / 0 |
| mulran | single | scan | rand | 7.5 | 70 / 34 (0) | 79 / 37 (0) | 0 / 0 |
| mulran | single | scan | rand | 10 | 22 / 8 (0) | 24 / 8 (0) | 0 / 0 |
| nclt | acc | lm | none | 0 | 832 / 40 (0) | 836 / 40 (0) | 0 / 0 |
| nclt | acc | lm | roll | 1 | 833 / 41 (0) | 837 / 42 (0) | 0 / 0 |
| nclt | acc | lm | roll | 2 | 838 / 44 (0) | 842 / 44 (0) | 0 / 0 |
| nclt | acc | lm | roll | 3 | 822 / 44 (0) | 827 / 44 (0) | 0 / 0 |
| nclt | acc | lm | roll | 5 | 798 / 45 (0) | 801 / 45 (0) | 0 / 0 |
| nclt | acc | lm | roll | 7.5 | 731 / 64 (0) | 738 / 65 (0) | 0 / 0 |
| nclt | acc | lm | roll | 10 | 599 / 110 (0) | 606 / 111 (0) | 0 / 0 |
| nclt | acc | lm | pitch | 1 | 838 / 40 (0) | 843 / 40 (0) | 0 / 0 |
| nclt | acc | lm | pitch | 2 | 834 / 36 (0) | 839 / 36 (0) | 0 / 0 |
| nclt | acc | lm | pitch | 3 | 822 / 36 (0) | 828 / 36 (0) | 0 / 0 |
| nclt | acc | lm | pitch | 5 | 771 / 55 (0) | 777 / 55 (0) | 0 / 0 |
| nclt | acc | lm | pitch | 7.5 | 677 / 74 (0) | 679 / 74 (0) | 0 / 0 |
| nclt | acc | lm | pitch | 10 | 514 / 108 (0) | 517 / 110 (0) | 0 / 0 |
| nclt | acc | lm | rand | 1 | 837 / 39 (0) | 843 / 39 (0) | 0 / 0 |
| nclt | acc | lm | rand | 2 | 829 / 38 (0) | 831 / 38 (0) | 0 / 0 |
| nclt | acc | lm | rand | 3 | 837 / 33 (0) | 840 / 33 (0) | 0 / 0 |
| nclt | acc | lm | rand | 5 | 788 / 47 (0) | 792 / 49 (0) | 0 / 0 |
| nclt | acc | lm | rand | 7.5 | 726 / 56 (0) | 729 / 56 (0) | 0 / 0 |
| nclt | acc | lm | rand | 10 | 578 / 86 (0) | 584 / 88 (0) | 0 / 0 |
| nclt | acc | scan | none | 0 | 256 / 10 (0) | 257 / 10 (0) | 0 / 0 |
| nclt | acc | scan | roll | 1 | 259 / 11 (0) | 259 / 11 (0) | 0 / 0 |
| nclt | acc | scan | roll | 2 | 255 / 10 (0) | 256 / 10 (0) | 0 / 0 |
| nclt | acc | scan | roll | 3 | 254 / 11 (0) | 254 / 11 (0) | 0 / 0 |
| nclt | acc | scan | roll | 5 | 246 / 12 (0) | 246 / 12 (0) | 0 / 0 |
| nclt | acc | scan | roll | 7.5 | 203 / 25 (0) | 204 / 26 (0) | 0 / 0 |
| nclt | acc | scan | roll | 10 | 132 / 37 (0) | 135 / 37 (0) | 0 / 0 |
| nclt | acc | scan | pitch | 1 | 251 / 9 (0) | 252 / 9 (0) | 0 / 0 |
| nclt | acc | scan | pitch | 2 | 253 / 12 (0) | 253 / 12 (0) | 0 / 0 |
| nclt | acc | scan | pitch | 3 | 253 / 12 (0) | 255 / 12 (0) | 0 / 0 |
| nclt | acc | scan | pitch | 5 | 232 / 19 (0) | 235 / 19 (0) | 0 / 0 |
| nclt | acc | scan | pitch | 7.5 | 173 / 27 (0) | 173 / 27 (0) | 0 / 0 |
| nclt | acc | scan | pitch | 10 | 95 / 41 (0) | 95 / 41 (0) | 0 / 0 |
| nclt | acc | scan | rand | 1 | 255 / 6 (0) | 257 / 6 (0) | 0 / 0 |
| nclt | acc | scan | rand | 2 | 260 / 7 (0) | 260 / 7 (0) | 0 / 0 |
| nclt | acc | scan | rand | 3 | 247 / 13 (0) | 250 / 13 (0) | 0 / 0 |
| nclt | acc | scan | rand | 5 | 239 / 14 (0) | 241 / 14 (0) | 0 / 0 |
| nclt | acc | scan | rand | 7.5 | 191 / 15 (0) | 193 / 16 (0) | 0 / 0 |
| nclt | acc | scan | rand | 10 | 119 / 37 (0) | 121 / 37 (0) | 0 / 0 |
| nclt | single | lm | none | 0 | 789 / 0 (0) | 797 / 1 (0) | 0 / 0 |
| nclt | single | lm | roll | 1 | 786 / 0 (0) | 796 / 1 (0) | 0 / 0 |
| nclt | single | lm | roll | 2 | 766 / 0 (0) | 776 / 1 (0) | 0 / 0 |
| nclt | single | lm | roll | 3 | 764 / 1 (0) | 783 / 1 (0) | 0 / 0 |
| nclt | single | lm | roll | 5 | 726 / 1 (0) | 740 / 1 (0) | 0 / 0 |
| nclt | single | lm | roll | 7.5 | 606 / 8 (0) | 623 / 10 (0) | 0 / 0 |
| nclt | single | lm | roll | 10 | 480 / 14 (0) | 495 / 17 (0) | 0 / 0 |
| nclt | single | lm | pitch | 1 | 782 / 0 (0) | 793 / 0 (0) | 0 / 0 |
| nclt | single | lm | pitch | 2 | 775 / 1 (0) | 787 / 2 (0) | 0 / 0 |
| nclt | single | lm | pitch | 3 | 751 / 0 (0) | 765 / 0 (0) | 0 / 0 |
| nclt | single | lm | pitch | 5 | 693 / 5 (0) | 707 / 5 (0) | 0 / 0 |
| nclt | single | lm | pitch | 7.5 | 573 / 4 (0) | 591 / 4 (0) | 0 / 0 |
| nclt | single | lm | pitch | 10 | 426 / 12 (0) | 438 / 13 (0) | 0 / 0 |
| nclt | single | lm | rand | 1 | 786 / 0 (0) | 797 / 1 (0) | 0 / 0 |
| nclt | single | lm | rand | 2 | 783 / 0 (0) | 793 / 0 (0) | 0 / 0 |
| nclt | single | lm | rand | 3 | 766 / 1 (0) | 779 / 3 (0) | 0 / 0 |
| nclt | single | lm | rand | 5 | 732 / 0 (0) | 741 / 0 (0) | 0 / 0 |
| nclt | single | lm | rand | 7.5 | 609 / 7 (0) | 623 / 8 (0) | 0 / 0 |
| nclt | single | lm | rand | 10 | 435 / 14 (0) | 446 / 14 (0) | 0 / 0 |
| nclt | single | scan | none | 0 | 789 / 0 (0) | 797 / 1 (0) | 0 / 0 |
| nclt | single | scan | roll | 1 | 788 / 0 (0) | 796 / 0 (0) | 0 / 0 |
| nclt | single | scan | roll | 2 | 775 / 1 (0) | 792 / 1 (0) | 0 / 0 |
| nclt | single | scan | roll | 3 | 764 / 1 (0) | 781 / 1 (0) | 0 / 0 |
| nclt | single | scan | roll | 5 | 679 / 2 (0) | 696 / 3 (0) | 0 / 0 |
| nclt | single | scan | roll | 7.5 | 426 / 11 (0) | 444 / 13 (0) | 0 / 0 |
| nclt | single | scan | roll | 10 | 197 / 16 (0) | 201 / 18 (0) | 0 / 0 |
| nclt | single | scan | pitch | 1 | 787 / 0 (0) | 800 / 0 (0) | 0 / 0 |
| nclt | single | scan | pitch | 2 | 773 / 0 (0) | 788 / 0 (0) | 0 / 0 |
| nclt | single | scan | pitch | 3 | 737 / 1 (0) | 750 / 1 (0) | 0 / 0 |
| nclt | single | scan | pitch | 5 | 644 / 3 (0) | 656 / 3 (0) | 0 / 0 |
| nclt | single | scan | pitch | 7.5 | 370 / 6 (0) | 380 / 7 (0) | 0 / 0 |
| nclt | single | scan | pitch | 10 | 112 / 15 (0) | 114 / 16 (0) | 0 / 0 |
| nclt | single | scan | rand | 1 | 799 / 0 (0) | 809 / 1 (0) | 0 / 0 |
| nclt | single | scan | rand | 2 | 770 / 0 (0) | 780 / 0 (0) | 0 / 0 |
| nclt | single | scan | rand | 3 | 749 / 0 (0) | 764 / 0 (0) | 0 / 0 |
| nclt | single | scan | rand | 5 | 654 / 1 (0) | 673 / 1 (0) | 0 / 0 |
| nclt | single | scan | rand | 7.5 | 385 / 4 (0) | 398 / 5 (0) | 0 / 0 |
| nclt | single | scan | rand | 10 | 150 / 11 (0) | 159 / 15 (0) | 0 / 0 |

### Item 5f: maps from poses with errors (pose_error_map.md)

Old cells reproduced: mismatches 0.

| Model | map | row | hand-set | final | control answers (hand-set / final) |
|---|---|---|---|---|---|
| none | lm_test2 | single | 789 / 0 (0) | 797 / 1 (0) | |
| none | lm_test2 | acc | 832 / 40 (0) | 836 / 40 (0) | |
| none | control_kitti00_lm_test2 (control) | single | | | 0 / 0 of 564 |
| none | control_kitti00_lm_test2 (control) | acc | | | 0 / 0 of 564 |
| none | ours_u_Riverside01 | single | 264 / 162 (0) | 279 / 174 (0) | |
| none | ours_u_Riverside01 | acc | 249 / 163 (0) | 198 / 128 (0) | |
| none | ours_u_DCC01 (control) | single | | | 0 / 0 of 531 |
| none | ours_u_DCC01 (control) | acc | | | 0 / 0 of 531 |
| pitch1 | lm_test2 | single | 759 / 0 (0) | 773 / 0 (0) | |
| pitch1 | lm_test2 | acc | 833 / 26 (0) | 838 / 26 (0) | |
| pitch1 | control_kitti00_lm_test2 (control) | single | | | 0 / 0 of 564 |
| pitch1 | control_kitti00_lm_test2 (control) | acc | | | 0 / 0 of 564 |
| pitch1 | ours_u_Riverside01 | single | 233 / 133 (0) | 240 / 135 (0) | |
| pitch1 | ours_u_Riverside01 | acc | 124 / 58 (0) | 68 / 41 (0) | |
| pitch1 | ours_u_DCC01 (control) | single | | | 0 / 0 of 531 |
| pitch1 | ours_u_DCC01 (control) | acc | | | 0 / 0 of 531 |
| pitch2 | lm_test2 | single | 777 / 0 (0) | 790 / 0 (0) | |
| pitch2 | lm_test2 | acc | 871 / 34 (0) | 875 / 34 (0) | |
| pitch2 | control_kitti00_lm_test2 (control) | single | | | 0 / 0 of 564 |
| pitch2 | control_kitti00_lm_test2 (control) | acc | | | 0 / 0 of 564 |
| pitch2 | ours_u_Riverside01 | single | 181 / 120 (1) | 175 / 117 (1) | |
| pitch2 | ours_u_Riverside01 | acc | 54 / 32 (0) | 25 / 20 (0) | |
| pitch2 | ours_u_DCC01 (control) | single | | | 0 / 0 of 531 |
| pitch2 | ours_u_DCC01 (control) | acc | | | 0 / 0 of 531 |
| pitch4 | lm_test2 | single | 718 / 8 (0) | 730 / 8 (0) | |
| pitch4 | lm_test2 | acc | 848 / 46 (0) | 849 / 46 (0) | |
| pitch4 | control_kitti00_lm_test2 (control) | single | | | 0 / 0 of 564 |
| pitch4 | control_kitti00_lm_test2 (control) | acc | | | 0 / 0 of 564 |
| pitch4 | ours_u_Riverside01 | single | 113 / 99 (0) | 107 / 93 (0) | |
| pitch4 | ours_u_Riverside01 | acc | 37 / 30 (0) | 10 / 19 (0) | |
| pitch4 | ours_u_DCC01 (control) | single | | | 0 / 0 of 531 |
| pitch4 | ours_u_DCC01 (control) | acc | | | 0 / 0 of 531 |
| roll1 | lm_test2 | single | 778 / 2 (0) | 795 / 3 (0) | |
| roll1 | lm_test2 | acc | 824 / 32 (0) | 827 / 33 (0) | |
| roll1 | control_kitti00_lm_test2 (control) | single | | | 0 / 0 of 564 |
| roll1 | control_kitti00_lm_test2 (control) | acc | | | 0 / 0 of 564 |
| roll1 | ours_u_Riverside01 | single | 263 / 164 (1) | 287 / 174 (1) | |
| roll1 | ours_u_Riverside01 | acc | 252 / 154 (0) | 188 / 114 (0) | |
| roll1 | ours_u_DCC01 (control) | single | | | 0 / 0 of 531 |
| roll1 | ours_u_DCC01 (control) | acc | | | 0 / 0 of 531 |
| roll2 | lm_test2 | single | 756 / 5 (0) | 772 / 6 (0) | |
| roll2 | lm_test2 | acc | 827 / 38 (0) | 830 / 38 (0) | |
| roll2 | control_kitti00_lm_test2 (control) | single | | | 0 / 0 of 564 |
| roll2 | control_kitti00_lm_test2 (control) | acc | | | 0 / 0 of 564 |
| roll2 | ours_u_Riverside01 | single | 235 / 143 (1) | 263 / 158 (1) | |
| roll2 | ours_u_Riverside01 | acc | 264 / 161 (0) | 203 / 126 (0) | |
| roll2 | ours_u_DCC01 (control) | single | | | 0 / 0 of 531 |
| roll2 | ours_u_DCC01 (control) | acc | | | 0 / 0 of 531 |
| mirror | lm_test2 | single | 789 / 1 (0) | 799 / 1 (0) | |
| mirror | lm_test2 | acc | 844 / 33 (0) | 847 / 33 (0) | |
| mirror | control_kitti00_lm_test2 (control) | single | | | 0 / 0 of 564 |
| mirror | control_kitti00_lm_test2 (control) | acc | | | 0 / 0 of 564 |
| mirror | ours_u_Riverside01 | single | 253 / 167 (0) | 280 / 172 (0) | |
| mirror | ours_u_Riverside01 | acc | 272 / 183 (0) | 245 / 166 (0) | |
| mirror | ours_u_DCC01 (control) | single | | | 0 / 0 of 531 |
| mirror | ours_u_DCC01 (control) | acc | | | 0 / 0 of 531 |
| mirror_c3 | lm_test2 | single | 718 / 18 (0) | 734 / 19 (0) | |
| mirror_c3 | lm_test2 | acc | 842 / 42 (0) | 845 / 42 (0) | |
| mirror_c3 | control_kitti00_lm_test2 (control) | single | | | 0 / 0 of 564 |
| mirror_c3 | control_kitti00_lm_test2 (control) | acc | | | 0 / 0 of 564 |
| mirror_c3 | ours_u_Riverside01 | single | 137 / 98 (3) | 126 / 91 (3) | |
| mirror_c3 | ours_u_Riverside01 | acc | 50 / 29 (0) | 27 / 22 (0) | |
| mirror_c3 | ours_u_DCC01 (control) | single | | | 0 / 0 of 531 |
| mirror_c3 | ours_u_DCC01 (control) | acc | | | 0 / 0 of 531 |
| drift05 | lm_test2 | single | 0 / 0 (0) | 0 / 0 (0) | |
| drift05 | lm_test2 | acc | 0 / 0 (0) | 0 / 0 (0) | |
| drift05 | control_kitti00_lm_test2 (control) | single | | | 0 / 0 of 564 |
| drift05 | control_kitti00_lm_test2 (control) | acc | | | 0 / 0 of 564 |
| drift05 | ours_u_Riverside01 | single | 0 / 0 (0) | 0 / 0 (0) | |
| drift05 | ours_u_Riverside01 | acc | 0 / 0 (0) | 0 / 0 (0) | |
| drift05 | ours_u_DCC01 (control) | single | | | 0 / 0 of 531 |
| drift05 | ours_u_DCC01 (control) | acc | | | 0 / 0 of 531 |
| drift10 | lm_test2 | single | 0 / 0 (0) | 0 / 0 (0) | |
| drift10 | lm_test2 | acc | 0 / 0 (0) | 0 / 0 (0) | |
| drift10 | control_kitti00_lm_test2 (control) | single | | | 0 / 0 of 564 |
| drift10 | control_kitti00_lm_test2 (control) | acc | | | 0 / 0 of 564 |
| drift10 | ours_u_Riverside01 | single | 17 / 53 (8) | 19 / 74 (9) | |
| drift10 | ours_u_Riverside01 | acc | 16 / 21 (1) | 16 / 21 (1) | |
| drift10 | ours_u_DCC01 (control) | single | | | 0 / 0 of 531 |
| drift10 | ours_u_DCC01 (control) | acc | | | 0 / 0 of 531 |
| drift05_lc | lm_test2 | single | 54 / 528 (82) | 58 / 545 (85) | |
| drift05_lc | lm_test2 | acc | 65 / 635 (107) | 66 / 642 (108) | |
| drift05_lc | control_kitti00_lm_test2 (control) | single | | | 0 / 0 of 564 |
| drift05_lc | control_kitti00_lm_test2 (control) | acc | | | 0 / 0 of 564 |
| drift05_lc | ours_u_Riverside01 | single | 41 / 122 (9) | 45 / 159 (9) | |
| drift05_lc | ours_u_Riverside01 | acc | 42 / 87 (0) | 38 / 45 (0) | |
| drift05_lc | ours_u_DCC01 (control) | single | | | 0 / 0 of 531 |
| drift05_lc | ours_u_DCC01 (control) | acc | | | 0 / 0 of 531 |
| drift10_lc | lm_test2 | single | 9 / 469 (197) | 9 / 469 (197) | |
| drift10_lc | lm_test2 | acc | 19 / 596 (240) | 19 / 601 (241) | |
| drift10_lc | control_kitti00_lm_test2 (control) | single | | | 0 / 0 of 564 |
| drift10_lc | control_kitti00_lm_test2 (control) | acc | | | 0 / 0 of 564 |
| drift10_lc | ours_u_Riverside01 | single | 11 / 87 (30) | 11 / 100 (36) | |
| drift10_lc | ours_u_Riverside01 | acc | 19 / 41 (17) | 19 / 29 (13) | |
| drift10_lc | ours_u_DCC01 (control) | single | | | 0 / 0 of 531 |
| drift10_lc | ours_u_DCC01 (control) | acc | | | 0 / 0 of 531 |
| zdrift05 | lm_test2 | single | 220 / 533 (0) | 226 / 552 (0) | |
| zdrift05 | lm_test2 | acc | 245 / 664 (0) | 246 / 666 (0) | |
| zdrift05 | control_kitti00_lm_test2 (control) | single | | | 0 / 0 of 564 |
| zdrift05 | control_kitti00_lm_test2 (control) | acc | | | 0 / 0 of 564 |
| zdrift05 | ours_u_Riverside01 | single | 111 / 267 (22) | 116 / 289 (22) | |
| zdrift05 | ours_u_Riverside01 | acc | 165 / 295 (32) | 142 / 249 (31) | |
| zdrift05 | ours_u_DCC01 (control) | single | | | 0 / 0 of 531 |
| zdrift05 | ours_u_DCC01 (control) | acc | | | 0 / 0 of 531 |
| zdrift10 | lm_test2 | single | 9 / 746 (120) | 9 / 763 (125) | |
| zdrift10 | lm_test2 | acc | 10 / 885 (160) | 10 / 890 (161) | |
| zdrift10 | control_kitti00_lm_test2 (control) | single | | | 0 / 0 of 564 |
| zdrift10 | control_kitti00_lm_test2 (control) | acc | | | 0 / 0 of 564 |
| zdrift10 | ours_u_Riverside01 | single | 84 / 233 (1) | 85 / 239 (1) | |
| zdrift10 | ours_u_Riverside01 | acc | 127 / 313 (0) | 100 / 261 (0) | |
| zdrift10 | ours_u_DCC01 (control) | single | | | 0 / 0 of 531 |
| zdrift10 | ours_u_DCC01 (control) | acc | | | 0 / 0 of 531 |
| noise_t01 | lm_test2 | single | 780 / 0 (0) | 791 / 0 (0) | |
| noise_t01 | lm_test2 | acc | 852 / 38 (0) | 856 / 38 (0) | |
| noise_t01 | control_kitti00_lm_test2 (control) | single | | | 0 / 0 of 564 |
| noise_t01 | control_kitti00_lm_test2 (control) | acc | | | 0 / 0 of 564 |
| noise_t01 | ours_u_Riverside01 | single | 252 / 154 (0) | 269 / 172 (0) | |
| noise_t01 | ours_u_Riverside01 | acc | 312 / 202 (0) | 283 / 186 (0) | |
| noise_t01 | ours_u_DCC01 (control) | single | | | 0 / 0 of 531 |
| noise_t01 | ours_u_DCC01 (control) | acc | | | 0 / 0 of 531 |
| noise_t03 | lm_test2 | single | 717 / 1 (0) | 746 / 2 (0) | |
| noise_t03 | lm_test2 | acc | 841 / 34 (0) | 848 / 34 (0) | |
| noise_t03 | control_kitti00_lm_test2 (control) | single | | | 0 / 0 of 564 |
| noise_t03 | control_kitti00_lm_test2 (control) | acc | | | 0 / 0 of 564 |
| noise_t03 | ours_u_Riverside01 | single | 193 / 122 (0) | 202 / 127 (0) | |
| noise_t03 | ours_u_Riverside01 | acc | 338 / 220 (0) | 342 / 220 (0) | |
| noise_t03 | ours_u_DCC01 (control) | single | | | 0 / 0 of 531 |
| noise_t03 | ours_u_DCC01 (control) | acc | | | 0 / 0 of 531 |
| noise_r05 | lm_test2 | single | 764 / 0 (0) | 776 / 1 (0) | |
| noise_r05 | lm_test2 | acc | 841 / 40 (0) | 846 / 40 (0) | |
| noise_r05 | control_kitti00_lm_test2 (control) | single | | | 0 / 0 of 564 |
| noise_r05 | control_kitti00_lm_test2 (control) | acc | | | 0 / 0 of 564 |
| noise_r05 | ours_u_Riverside01 | single | 259 / 153 (0) | 278 / 166 (0) | |
| noise_r05 | ours_u_Riverside01 | acc | 347 / 224 (0) | 334 / 216 (0) | |
| noise_r05 | ours_u_DCC01 (control) | single | | | 0 / 0 of 531 |
| noise_r05 | ours_u_DCC01 (control) | acc | | | 0 / 0 of 531 |
| noise_r10 | lm_test2 | single | 756 / 1 (0) | 777 / 1 (0) | |
| noise_r10 | lm_test2 | acc | 866 / 36 (0) | 868 / 36 (0) | |
| noise_r10 | control_kitti00_lm_test2 (control) | single | | | 0 / 0 of 564 |
| noise_r10 | control_kitti00_lm_test2 (control) | acc | | | 0 / 0 of 564 |
| noise_r10 | ours_u_Riverside01 | single | 223 / 127 (0) | 239 / 140 (0) | |
| noise_r10 | ours_u_Riverside01 | acc | 360 / 218 (0) | 363 / 218 (0) | |
| noise_r10 | ours_u_DCC01 (control) | single | | | 0 / 0 of 531 |
| noise_r10 | ours_u_DCC01 (control) | acc | | | 0 / 0 of 531 |

