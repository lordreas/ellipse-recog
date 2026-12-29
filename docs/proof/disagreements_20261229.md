# Disagreements between result documents: verdicts (2026-12-29)

Analysis of stored documents and stored rows only. No method ran. No engine value, threshold or rule changed. The
list of disagreements comes from the paper repository, `kb/sections/changes_2026-12-27.md`, section "Disagreements
found", and from older open points (`kb/sections/changes_2026-12-26_afternoon.md`).

## Terms

- **Single scan** (row `ours_uf`) / **accumulated query** (row `ours_ufa`): one scan per query / the scan joined with
  one earlier scan every 10 m of path back to 60 m, moved by the scan-to-scan odometry.
- **Stored odometry / repair A**: the odometry of the stored rows / the corrected odometry of `docs/odo_fix.md`.
- **s, g**: count of the picked hypothesis and its lead over the best other place more than 5 m away (raw engine
  outputs). **S, G, F**: the count test, the lead test and the object test of the final design (-log10 tail
  probabilities from the map's own views). **Two tests**: S >= 3 and G >= 3. **Three tests**: also F >= 3.7.
- **Map rule**: the decision with S and G (and F) from the map's own views. **Fixed pair**: one pair of raw
  thresholds for all maps (answer if s > a and g > b). **Lead-only pair**: a fixed pair with no count threshold.
- **Found / near / wrong / refused**: answer within 2 m and 5 deg of the truth / other answer within 15 m / answer
  more than 15 m from the truth / no answer. **False answers**: wrong answers plus answers to control queries (a
  query against the map of another place) plus out-of-map answers.
- **Cell**: one engine value moved to one step, all other values at their defaults (`sensitivity.md`).
- Source names: AR = `exp/acc-rule:docs/proof/acc_rule.md`; RR = `exp/reversed-road:docs/proof/reversed_road.md`;
  CR = `exp/count-radius:docs/proof/count_radius.md`; RS = `exp/recall:docs/recall_study.md`; RV =
  `docs/proof/recall_review.md`; RG = `docs/proof/rule_gain_final.md`; RC = `docs/proof/recheck_20261227.md`.

Interpreter for every recount: `env -u PYTHONPATH uv run python` from the repository root.

## 1. "Best fixed pair" of the accumulated query

**Verdict.** There are two lead-only pairs. Neither is "the best fixed pair" in general. AR is wrong where it says
g > 45.375 was chosen on the car development rows: g > 45.375 was chosen on car plus Road Trip development rows.

| Name for the paper | Threshold | Chosen on (0 false answers there) | Found on those rows | Car test sets, six sets: found / false |
|---|---|---|---|---|
| **common lead-only pair** | g > 45.375, no count threshold | car + Road Trip development | 41,222 | 54,241 (+5.5 % over the map rule 51,427) / 2 |
| **car lead-only pair** | g > 44.25, no count threshold | car development only | 14,762 | 54,503 (+6.0 %) / 3 |

On the car development rows alone, g > 45.375 finds 14,680 with 0 false answers and g > 44.25 finds 14,762 with 0
false answers. So the car optimum is 44.25, not 45.375.

Evidence: RG section 4 (pairs) and section 5 (test table); `data/work/demos/rule_gain_final/result.json`, keys
`pairs.acc` (b = 45.375, found 41,222) and `pairs.acc/car` (b = 44.25, found 14,762). Recount on the car development
rows (`data/work/demos/fp_audit/dev.pkl`, row `ours_ufa`, found = own query labelled true, false = control query or
wrong):

```
d = pd.read_pickle('data/work/demos/fp_audit/dev.pkl'); x = d[d.row == 'ours_ufa']
found = x.own & (x.lab_dev == 'true'); false = ~x.own | (x.lab_dev == 'wrong')
# g > 44.25: found 14,762, false 0;  g > 45.375: found 14,680, false 0
```

Text corrections (branch `exp/acc-rule`, not applied; listed for later):

- AR line 27: "+4 % over the fixed pair, which was chosen on these same rows" -> "+4 % over the common lead-only pair
  g > 45.375 (14,680; chosen on car + Road Trip development rows) and +3.6 % over the car lead-only pair g > 44.25
  (14,762)".
- AR lines 50-52: "It is the best fixed pair of the accumulated query, chosen on these development rows with 0 false
  answers" -> "It is the common lead-only pair of the accumulated query, chosen on the car + Road Trip development
  rows with 0 false answers (rule_gain_final.md section 4). On the car development rows alone the best lead-only
  threshold is g > 44.25 (14,762 found, 0 false)."
- AR line 152: "(b) fixed pair g > 45.375 (chosen here)" -> "(b) common lead-only pair g > 45.375".
- AR line 305: "The fixed pair is optimal in-sample on these rows" -> "The common pair is optimal in-sample on the car
  + Road Trip development rows; on the car rows alone g > 44.25 finds 82 more".

On `devel`: RG line 13 and RC section 3 are already right. No change.

## 2. RR: "15 query-side cells" against "16 sensitivity cells"

**Verdict.** 16 is right. RR re-ran 16 sensitivity cells and 11 tilt cells (27). Section 4 of RR says 15; that is a
typing error.

Evidence: `/media/leonard/T9/ellipse-recog/reversed_road/table.json` holds 27 perturbed MulRan records besides the
two default records: 16 sensitivity cells (other_m 2.5, 3.75; exclusion 45, 60; vote_cell 6.0; vote_angle_deg 7.5;
fit_radius 0.25; regroup 2.25, 3.0; count_radius 0.4; lm_radius 0.225; query_cap 512, 1536, 2048; cell_cap 128;
perturb_shift 3.0) and 11 tilt cells. Recount: `json.load(open(.../table.json))`, one record per cell.

Text correction (branch `exp/reversed-road`, not applied): RR line 124 "the 15 query-side and decision cells" -> "the
16 query-side and decision cells".

## 3. Wrong answers when engine values move: 29 (sensitivity) against 18 + 13 (RR)

**Verdict.** The two documents agree on every common cell. They count different cell sets.

- `sensitivity.md` 5.3: 29 wrong answers in 26 MulRan cells (all 95 steps run, 2,000 decided queries per step), from
  three queries (5747, 5757, 5760).
- RR: the same 26 cells minus the 10 map-side cells it did not run (take 16; min_span 3, 8; max_span 60, 80;
  stop_drop 0.1, 0.15, 0.4; hash_radius 0.4, 0.6), which hold 11 of the 29. Remaining: 16 cells, 18 wrong answers,
  the same count in every cell as `sensitivity.md` (for example lm_radius 0.225: 3 in both; every other cell 1).
  Plus 11 tilt cells with 13 wrong answers (as `tilt_test.md` 5.7). Total 31.
- RR's 31 answers come from **five** queries (978, 5747, 5750, 5757, 5760 of Riverside03), not six. RR line 191 says
  "6 queries".

Evidence: `/media/leonard/T9/ellipse-recog/sensitivity/summary.json` (`cells`, set `mulran`, `wrong` > 0: 26 cells,
sum 29) and `reversed_road/table.json` (`acc.wrong` and `acc.wrong_frames` per cell: sum 31, frames 978, 5747,
5750, 5757, 5760). `summary.json` has no per-cell frame list, so the comparison per cell is by count.

Text correction (branch `exp/reversed-road`, not applied): RR lines 190-191 "all 31 come from 6 queries of one road"
-> "all 31 come from 5 queries of one road (978, 5747, 5750, 5757, 5760)". Paper: "29 wrong answers in 95 steps from
three queries (all cells); 18 of them in the 16 query-side and decision cells re-run by RR".

## 4. City route (Boreas Road Trip), same direction

**Verdict.** The stored final rows of `docs/` are those of `docs/final_design_f.md` section 5: single scan, three
tests, 20,510 / 3 / 0 / 7,835 of 28,348 queries; accumulated query, repair A, three tests, 21,982 / 5 / 0 / 6,361 of
28,348. CR and AR quote these rows. RR uses the subset within 5 m of the map route (21,659 queries) and its own
pose-error labels.

| Number | Query set | Tests | Odometry | Source |
|---|---|---|---|---|
| 20,510 / 3 / 0 of 28,348 | all same-direction queries of the 33 drives (5 m spacing) | three | none (single scan) | final_design_f 5; `final_f/rows/rt_ours_uf3.parquet` `lab3` |
| 20,199 / 3 / 0 of 21,659 | the subset within 5 m of the map route | three | none | the same rows; falloff_f 0-5 m band |
| 20,201 / 1 / 0 of 21,659 | the same 21,659 queries | three | none | RR 4.1 (deployed rows of the hard test, re-decided) |
| 21,982 / 5 / 0 of 28,348 | all same-direction queries | three | repair A | final_design_f 5; `final_f/rt_acc/rt_glen_map__*.jsonl` `label3` |
| 21,567 / 5 / 0 of 21,659 | within 5 m | three | repair A | the same rows; falloff_f 0-5 m band |
| 21,568 / 4 / 0 of 21,659 | within 5 m | three | repair A | RR 4.1 |

The 28,348 queries split by distance to the map route: 21,659 within 5 m, 194 at 5-15 m, 62 at 15-30 m, 169 at
30-50 m, 326 at 50-200 m, 5,938 beyond 200 m (all 5,938 refused).

RR's decisions equal the stored decisions on all 24,311 queries within 5 m (both directions; 0 differ). Only labels
differ: 2 single-scan queries (2025-02-15-16-58 frame 1187, 2025-02-15-17-19 frame 85) are near with the stored pose
errors (te 2.91 / 2.19 m, re 3.3 / 3.4 deg) and found with RR's own errors (1.10 / 0.31 m, yaw 0.97 / 0.45 deg);
in the accumulated rows (decisions also equal on all 24,311) 1 same-direction query (2025-02-21-14-51, stored te
2.03 m) and 1 opposite-direction query (2025-02-15-16-25, stored te 2.26 m) the same way (stored opposite 2,643 / 2 /
0, RR 2,644 / 1 / 0). The stored pose errors are the reference.

Recount: join `rt_ours_uf3.parquet` (set `rt_glen`, `d_map` <= 5) with
`/media/leonard/T9/ellipse-recog/reversed_road/rt_city_single.pkl` (`cons == 'deployed'`) on drive and frame;
compare `acc3` with `three` (0 differ) and `lab3` with `label` (2 differ). Accumulated: `label3` of the 33 jsonl
files, split by `direction` and `d_map` <= 5.

Number for the paper: 20,510 / 3 / 0 of 28,348 (single) and 21,982 / 5 / 0 of 28,348 (accumulated, repair A), or the
recall within 5 m with the stored labels: 20,199 of 21,659 (93.3 %) and 21,567 of 21,659 (99.6 %).

Text correction (branch `exp/reversed-road`, not applied): under the RR 4.1 Road Trip table add "Labels from this
script's pose errors. With the stored pose errors: single same 20,199 / 3 / 0, accumulated same 21,567 / 5 / 0,
accumulated opposite 2,643 / 2 / 0; the decisions are equal on all 24,311 queries."

## 5. Gain of the union form

**Verdict.** Both numbers are right. They have different bases and must be quoted with their basis.

- **+5.1 %** (RV section 3; from RS): second look 17,267 against the accumulated query alone 16,423, +844. Four
  re-run development sets (MulRan Riverside03 -> 01, NCLT 05-26 and 08-20, city route 4 development drives, short
  road), three tests, the study's yaw label. Against the single scan alone the gain is +2,204 (+14.6 %, RS).
- **+8 %** (AR section 4): union 15,289 against the accumulated map rule 14,168 (+1,121, +7.9 %). Four car
  development sets (KITTI, MulRan loop closure, MulRan Riverside01 -> Riverside03, NCLT), two tests, stored odometry,
  stored labels.

Evidence: RV section 3 table; AR section 4 table (lines 150-153). 844 / 16,423 = 5.1 %; 1,121 / 14,168 = 7.9 %.
No text correction.

## 6. Control queries of the held-out test: about 820 against about 1,140

**Verdict.** About 1,140 follows from the protocol. Protocol section 3 fixes two control parts: every 10th Town02
query against the MulRan DCC01 map (about 820, from about 8,200 queries) and every 10th MulRan DCC02 query against
the Town01 map. The second part has 322 queries: DCC02 has 3,214 queries, every 10th gives 322 (the same rule is
stored for Sejong). Protocol section 9 counts only the first part.

Evidence: `data/work/demos/lidar_benchmarks/mulran_xs/runs/ours_uf/DCC02_own.jsonl` 3,214 lines;
`DCC02_own_ctlSejong01.jsonl` 322 lines, `.meta.json` `"queries": 322` (also for `bevplace`);
`scripts/proof/heldout_eval.py` `SETS['helipr']` (`other='DCC02'`). The 820 is an estimate from route lengths; no
Town file was read here.

Text correction: protocol section 9, line 213 "About 8,200 queries and 820 control queries" -> "About 8,200 queries
and about 1,140 control queries (about 820 Town02 queries on the DCC01 map, 322 DCC02 queries on the Town01 map)".
**Not applied**: `docs/proof/heldout_protocol.md` is a frozen path of the held-out chain
(`scripts/proof/heldout_frozen_paths.txt`); a change goes through the protocol's section 10 log by the author.

## 7. Flag `HELDOUT_ORIENT_TOWN_OK`

**Verdict.** The flag no longer exists in the code. Every command of `heldout_orient.py` except `figure` calls
`town_guard` of `heldout_loader.py`: a sequence other than `sample_*` is refused unless `HELDOUT_RECORD` names a run
record that holds the SHA-256 of that sequence's truth file. `heldout_loader.md` section 9 is right;
`heldout_orient.md` section 7 was stale.

Evidence: `grep -rn TOWN_OK scripts/ src/` finds nothing; `scripts/proof/heldout_orient.py` lines 844 and 866-868;
`scripts/proof/heldout_loader.py` lines 262-274. `figure` reads only the pair files that `estimate` wrote.

Applied on `devel`: `heldout_orient.md` section 7 rewritten (the guard; also the loader option, which now accepts only
`off` and `rule`, and the test list). `heldout_redteam.md` finding 3 is left as written: it records the state at
review time.

## 8. ImLPR neighbours for the normal ratio: k = 8 against k = 15

No decision here; the author decides. Facts:

- Paper (appendix, p. 12; paper repository `literature/txt/jung2025imlpr.txt` line 1346): "k = 8 nearest neighbors
  for the HeLiPR-O dataset and k = 25 for the MulRan, NCLT and HeLiPR-V datasets". This is the source of the protocol
  value (protocol 6.2, "its native setting"). `kb/papers/jung2025imlpr.md` line 25 says the same.
- Authors' script (`preprocess/generate_riv_images.py` at 97368e0, local copy
  `data/work/envs/imlpr/src`, lines 424-432): one global `k_neighbors = 15` and `max_neighbor_m = 15.0`, with
  `lidar_type = "helipr"` as default; the script has no per-data-set k.
- Stored rows of the other data sets: `scripts/imlpr/riv.py` `SENSORS` (since f06b3f8a, 2026-12-10): MulRan, KITTI
  and NCLT all k = 25, the paper value, not the script value 15 (`docs/baseline_imlpr.md` section 2). HeLiPR: k = 8
  (protocol). So the rule used so far is "paper value over script value".

Applied on `devel`: `heldout_loader.md` section 5 item 8, the sentence "the source of k = 8 was not found here"
replaced by the paper source and the k of the stored rows.

## 9. Older open points

**(a) `tilt_test.md`, two ranges of the rotation error.** Both are right; they have different scopes. Section 2:
single scan only, median rotation error of the found answers against the tilted truth, 1.0-1.7 deg for tilts of 1-5
deg, 0.7-2.6 deg at 10 deg, 1.3-1.4 deg at 0 deg. Section 6: single scan and accumulated query together, 0.7-3.5 deg
at every tilt up to 10 deg, 1.3-2.0 deg at 0 deg. Recount from `/media/leonard/T9/ellipse-recog/tilt_test/rows.pkl`
(own queries, `lab == 'found'`, median of `re` per row, form, set, axis and tilt): single 1-5 deg 1.00-1.70, 10 deg
0.73-2.63, 0 deg 1.28-1.41; accumulated 0 deg 1.26-1.99, 1-10 deg 0.79-3.50. No correction. The paper quotes
section 6 for both rows, section 2 for the single scan.

**(b) "Lookup radius 0.6-1.0 m alike" against `sensitivity.md`.** Both are right for their engine. The old statement
is the key ablation of the older engine U (`kb/results/13` 13.8.3: 0.6, 0.8, 1.0 m give 414-421 found at 100 km on
KITTI 13 and 673-688 on NCLT 05-26; even there MulRan Riverside03 lost 11 % at 0.6 m, 259 against 290). For the
final design `sensitivity.md` 5.2 / 5.4 measures: 0.6 m loses 5.4 % (NCLT, 746 against 789) and 8.3 % (MulRan, 242
against 264); 1.2 m +1.8 % (NCLT) and -5.3 % (MulRan); 0.4 m -9.6 % and -35.6 %. 1.0 m was not measured on the final
design. The paper must not say "0.6-1.0 m alike" for the final design; it can say "0.6 m loses 5-8 %; sensitive by
the rule of the brief".

**(c) `map_null.md`: text "4-44 %" against the table.** The table is right. Median landmarks per query against per
view: KITTI 334 / 304 (+9.9 %), MulRan 346 / 289 (+19.7 %), NCLT 220 / 202 (+8.9 %), Spires 175 / 121 (+44.6 %):
9-45 %. Applied on `devel`: `docs/map_null.md` section 2 finding 4 now says 9-45 %.

**(d) `kb/results/14`: "504-542 km" against 507-547 km.** Both are right; scope differs. `docs/scale_lookup.md` 13.3:
the 1,000 km maps with the own map hold 506.7 (KITTI 00), 547.2 (DCC02), 546.7 (NCLT 02-04) km of real road
(507-547 km); the 1,000 km without the own map (rows `x1,000`) hold 504.4, 542.3, 539.1 km (504-542 km,
`baseline_scale.md` 4.5 table). For the maps that the queries ran on (own map included) the paper quotes 507-547 km.

## 10. Corrections applied on `devel` in this commit

- `docs/proof/heldout_orient.md` section 7: flag text, loader modes and test list (item 7).
- `docs/proof/heldout_loader.md` section 5 item 8: source of k = 8 (item 8).
- `docs/map_null.md` section 2 finding 4: 9-45 % (item 9c).

Not applied: experiment branches (items 1, 2, 3, 4; listed above) and the frozen protocol (item 6).

## 11. Paper repository: knowledge-base lines to correct (not edited here)

| File | Line | Old text | New text |
|---|---|---|---|
| `kb/results/17_odometry_accumulation.md` | 806-807 | "**(b) fixed pair** g > 45.375, lead only (in the source "the best fixed pair of the accumulated query"; see `12` 17.6 for the wording)" | "**(b) common lead-only pair** g > 45.375 (chosen on car + Road Trip development rows; the car lead-only pair is g > 44.25; `disagreements_20261229.md` 1)" |
| `kb/results/17_odometry_accumulation.md` | 845 | "+4 % over (b) (chosen on the same rows)" | "+4 % over (b) (14,680; (b) chosen on car + Road Trip development rows), +3.6 % over the car pair g > 44.25 (14,762)" |
| `kb/results/20_claims.md` | 181-182 | "the best fixed pair [(2026-12-27) wording corrected by the recount: the common pair; the car pair g > 44.25 finds 54,503 with 3 false; `12` 17.6]" | "the common lead-only pair (chosen on car + Road Trip development; the car lead-only pair g > 44.25 finds 54,503 with 3 false)" |
| `kb/results/12_false_answers_and_calibration.md` | 1466-1467 | "Listed in the change log as a disagreement; not resolved here." | "Resolved (`disagreements_20261229.md` 1): g > 45.375 = common lead-only pair (car + Road Trip development, 54,241 / 2 false on the car tests); g > 44.25 = car lead-only pair (car development, 54,503 / 3 false); AR's 'chosen on the car development rows' is wrong." |
| `kb/results/12_false_answers_and_calibration.md` | 1420 | "all 31 come from 6 queries of one road" | "all 31 come from 5 queries of one road (978, 5747, 5750, 5757, 5760)" |
| `kb/results/12_false_answers_and_calibration.md` | 1424-1425 | "reproduces 18 of them from the query-side and decision cells plus 13 tilt answers (31), from six queries" | "reproduces 18 of them in the 16 query-side and decision cells (equal per cell) plus 13 tilt answers (31), from five queries" |
| `kb/results/20_claims.md` | 439 | "(one road, six queries)" | "(one road, five queries)" |
| `kb/results/12_false_answers_and_calibration.md` | 1173 | "4-44 %" | "9-45 %" |
| `kb/results/01_protocol.md` | 353 | "about 8,200 queries and 820 control queries" | "about 8,200 queries and about 1,140 control queries (about 820 Town02 on DCC01, 322 DCC02 on Town01)" |
| `kb/results/01_protocol.md` | 367 | "ImLPR neighbours: protocol k = 8 "native", authors' script k = 15." | "ImLPR neighbours: protocol k = 8 = paper appendix value for HeLiPR-O (p. 12); authors' script one global k = 15; stored MulRan / KITTI / NCLT rows use the paper value k = 25." |
| `kb/results/14_scale_runtime_memory.md` | 173 | "Real roads are 504-542 km of each 1,000 km step" | "Real roads are 507-547 km of each 1,000 km map with the own map (504-542 km of the 1,000 km without it)" |
| `kb/results/14_scale_runtime_memory.md` | 1302 | "(real roads 504-542 km, BS 4.5)" | "(real roads 507-547 km with the own map, 504-542 km without it; SL 13.3)" |
| `kb/sections/05b_experiments.md` | 138 | "Real road in each: 504--547 km" | "Real road in each: 507--547 km (504--542 km without the own map)" |
| `kb/sections/05b_experiments.md` | 195 | "KA radius sweep 0.6-1.0 m: not critical (R13 13.8.3)" | "engine U only: 0.6-1.0 m not critical (R13 13.8.3); final design (sensitivity 5.2, 5.4): 0.6 m -5.4 % NCLT, -8.3 % MulRan; sensitive" |
| `kb/sections/04_method.md` | 83 | "key ablation: radius 0.6-1.0 m "not critical" (R13 13.8.3)" | "key ablation (engine U): radius 0.6-1.0 m "not critical" (R13 13.8.3); final design: 0.6 m loses 5.4 % / 8.3 % (sensitivity 5.4)" |
| `kb/sections/04_method.md`, `kb/sections/README.md` | 309; 258 | "Radius 0.6--1.0 m not critical; 0.4 m loses" | "Radius 0.6 m loses 5--8 %, 0.4 m loses 10--36 % (final design)", or keep with "engine U" stated |
| `kb/sections/changes_2026-12-27.md` | 162 | "from six queries (973-978, 5747-5769)" | "from five queries (978, 5747, 5750, 5757, 5760)" |
| `kb/sections/changes_2026-12-27.md` | 153-176, 181 | items 1-5, 7, 8, 11 "not resolved" / "open" | add "settled in `ellipse-recog` `docs/proof/disagreements_20261229.md`" (item 11 remains for the author) |

Lines checked and right as written: `kb/results/11_road_trip.md` 395 (20,199 / 3 / 0 / 1,457 and 21,567 / 5 / 0 /
87 within 5 m), `kb/sections/05b_experiments.md` 73 (20,510 / 3 / 0), `kb/results/17` 882-886 (union bases),
`kb/results/18` 83 (tilt section 2 range), `kb/results/20` 260 (both km ranges).

## 12. Not settled

- Item 8 (ImLPR k): for the author.
- Item 6: the 820 is an estimate from route lengths (about 8,200 Town02 queries); the exact count needs the Town02
  truth, which was not read.
