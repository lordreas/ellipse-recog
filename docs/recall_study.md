# Recall study: more found answers at the same low number of false answers (2026-12-25)

Question: where does the final LiDAR design lose the answers it could find, and which change finds more of them
without more false answers? Development data only for the choice; branch `exp/recall`. Nothing in the default design
in `src/` changed.

Status: done on development data. Choice frozen at 2026-12-25 07:42
(`data/work/demos/recall/choice.json`). No locked set was run (coordinator instruction of 07:40).

**Result.** The single-scan design loses most in-map queries in two classes: the pick is right but refused by the
count test S (sparse scans: NCLT 1,087, MulRan loop closure 437), and no right hypothesis in the list of 50 (NCLT 571,
short road 401, city route 178). Decision-side changes without extra run time gain little (best: +54 found of 18,737,
0 false). A second look by the accumulated query, run only when the single scan is refused, gains +2,204 found
(+14.6 %) on the four re-run sets with 0 wrong and 0 control answers (KITTI and MulRan loop closure, stored rows:
+275 and +74). Its price: 64-256 % more time per query on average, and the hard-query false answers on NCLT rise
from 11 to 34 of 9,796 (section 5.3).

## 1. Terms

- **Final design.** Single scan `ours_uf` ([map_null.md](map_null.md) section 13) and accumulated query `ours_ufa`
  (section 15), with the third test of [fp_audit.md](fp_audit.md) section 6: answer iff S >= 3, G >= 3 and F >= 3.7.
- **Hypothesis.** A map pose of the vote. The vote keeps a list of 50; the count check reads the first 5 (vote
  order) and picks the one with the largest count s. Lead g: s of the pick minus the best s of the first 5 more than
  5 m from the pick. o: the same count on objects only.
- **S, G, O, F.** -log10 of the chance that a wrong place of the map reaches s, g, o (tail model of the map views,
  [calibration.md](calibration.md) "Terms"); F = Fisher combination of S and O.
- **Found / near / wrong.** Found: answer within 2 m and 5 deg of the truth. Near: within 15 m, not found. Wrong: more
  than 15 m from the truth. **Control answer**: any answer to a query run against the map of another place.
- **In-map query.** An own query whose true position is within 5 m of a map keyframe (2-D distance).
- **Hard query** ([calibration.md](calibration.md) section 2): an in-map query whose hypotheses within 30 m of the
  truth are removed before the decision; every answer is false. It tests the rule on the hardest out-of-map case.
- **Out-of-map query.** An own query more than 15 m from every map keyframe; every answer is false.
- **Development sets.** KITTI loop closure 03, 04, 07, 09, 10, 13, 15, 16, 18 (with their control runs); MulRan
  loop closure Riverside03; MulRan Riverside03 against Riverside01 (control: Riverside03 against DCC01); NCLT
  2012-05-26 and 2012-08-20 against 2012-01-15 (control: against KITTI 00); Road Trip short road (all 9 drives) and
  the 4 development drives of the city route (2024-12-03-10-24, 2025-02-15-16-58, 2025-09-22-13-16,
  2024-12-10-12-07).

## 2. How measured

- Every development query of the single-scan row ran again with the final design (`scripts/recall/rec.py disk`,
  `rec.py lc`), the list of the count check widened from 5 to 50 hypotheses, and for each hypothesis: count s, object
  count o, position, yaw, votes. The first 5 of the 50 give the deployed decision. Check: the rerun gives the stored
  count s of every query (MulRan Riverside03: 5,301 of 5,301 equal; the found counts of section 3 equal those of
  [fp_audit.md](fp_audit.md) section 5.2 within 3 queries).
- The statistics S, G, O come from the map views of the same map (map-only step with the same recording,
  `rec.py views`, or the stored files of the false-answer audit, `data/work/demos/fp_audit/obj/`). A variant that
  changes the decision procedure is applied to the map views and to the queries alike, so its statistics are those
  of the variant (`scripts/recall/ana.py`).
- The accumulated query ran again in the same way (`rec.py acc`, odometry of the stored GICP runs, no truth), with
  the accumulated map views (`rec.py accviews`; Road Trip: the audit's files) and the window exclusion of
  [map_null.md](map_null.md) section 15.
- Loss class of an own query within 5 m of a map keyframe that is not found (evaluator side; the truth is used only
  here): (a) no hypothesis at all (too few landmarks or no vote); (b) no hypothesis of the 50 within 2 m and 5 deg of
  the truth (lookup, read cap, stop list or key noise lose the right place); (c) a right hypothesis is in the list
  but not picked (rank 6-50: not read by the count check; rank 1-5: another one has the larger count); (d) the pick
  is right but refused, by S (first failing test), by G, or by F; (e) answered, 2-15 m from the truth.
- Run times: wall time per query of the shared-lock runs (other agents on the same GPU); relative numbers only.

## 3. Where the answers are lost (single scan; `ana.py loss`)

Own queries within 5 m of a map keyframe, final design (S >= 3, G >= 3, F >= 3.7):

| Set | queries | found | a: no hypothesis | b: no right hypothesis | c: right at rank 6-50 | c: right in first 5, other picked | d: refused by S | d: by G | d: by F | e: near | wrong |
|---|---|---|---|---|---|---|---|---|---|---|---|
| KITTI loop closure (dev) | 1,340 | 1,325 | 0 | 11 | 1 | 1 | 2 | 0 | 0 | 0 | 0 |
| MulRan loop closure Riverside03 | 2,535 | 1,947 | 0 | 30 | 29 | 79 | 437 | 13 | 0 | 0 | 0 |
| MulRan Riverside03 -> 01 | 111 | 5 | 0 | 27 | 0 | 0 | 22 | 0 | 0 | 57 | 0 |
| NCLT 05-26, 08-20 | 9,796 | 7,626 | 0 | 571 | 13 | 51 | 1,087 | 216 | 230 | 2 | 0 |
| Road Trip city route (4 dev drives) | 4,609 | 4,356 | 0 | 178 | 1 | 6 | 64 | 1 | 2 | 1 | 0 |
| Road Trip short road | 1,596 | 1,028 | 0 | 401 | 50 | 49 | 68 | 0 | 0 | 0 | 0 |

Own queries 5-15 m from the nearest map keyframe (MulRan Riverside03 lies mostly 5-15 m from the Riverside01 drive:
median 11 m, so only 111 of its queries are within 5 m):

| Set | queries | found | a | b | c: 6-50 | c: first 5 | d: S | d: G | d: F | e: near | wrong |
|---|---|---|---|---|---|---|---|---|---|---|---|
| KITTI loop closure (dev) | 275 | 223 | 0 | 34 | 2 | 2 | 13 | 1 | 0 | 0 | 0 |
| MulRan loop closure Riverside03 | 88 | 67 | 0 | 2 | 0 | 0 | 19 | 0 | 0 | 0 | 0 |
| MulRan Riverside03 -> 01 | 3,430 | 1,378 | 0 | 654 | 31 | 199 | 426 | 46 | 139 | 557 | 0 |
| NCLT 05-26, 08-20 | 484 | 261 | 0 | 125 | 0 | 0 | 92 | 1 | 5 | 0 | 0 |
| Road Trip city route | 28 | 17 | 0 | 9 | 0 | 0 | 1 | 0 | 1 | 0 | 0 |
| Road Trip short road | 424 | 279 | 0 | 128 | 0 | 3 | 12 | 2 | 0 | 0 | 0 |

Median landmarks per query (objects in brackets), within 5 m: found NCLT 230 (50), refused by S 112 (29), no right
hypothesis 144 (25); short road found 620 (161), no right hypothesis 99 (14); MulRan loop closure found 383 (124),
refused by S 82 (36).

- **d by S is the largest class** on NCLT and MulRan loop closure. The refused picks are right and accurate (NCLT
  median error 0.20 m against 0.13 m for found ones), so a better pose would not raise the count: the scans have
  half the landmarks of found scans, and the count does not reach the map level.
- **b** dominates on the short road: four drives (14-38, 14-50, 15-04, 15-19) cross a block with about 95 landmarks,
  mostly corners in a regular pattern; each query triple meets about 1,200 map triples (1.2 million candidates,
  found queries 14,000), and the right place drowns. Without the read cap it gets worse (section 4).
- **c** is small (at most 129 per set), **e** matters only on MulRan Riverside03 -> 01 (557 near; the pose of the
  other agent's branch `exp/pose-refine`, not studied here). **a** never occurs.
- Accumulated row, same classes (re-run, `ana.py second`; b and c together): NCLT found 8,654, refused by S 601,
  b/c 180, by G 148, by F 103, near 110; short road found 1,038, b/c 523, refused by S 30, near 5; city route found
  4,594, b/c 11, refused by S 4. KITTI and MulRan loop closure from the stored rows (`ana.py acc`, no F): KITTI 1,318
  found, 13 b/c, 9 by S; MulRan 1,916 found, 153 b/c, 459 by S.
- Check of the re-run: KITTI 1,660 and MulRan loop closure 2,014 found, as in [fp_audit.md](fp_audit.md) section 5.2;
  the accumulated re-run gives the stored count and S of every query (NCLT 12,115 of 12,115). Labels here use the
  yaw error for the 5 deg test; on the accumulated NCLT row this gives 9,087 found where the stored evaluation has
  8,947 (same accepted queries, other found/near split). All comparisons below use one labelling.

## 4. Variants tried (development data; `ana.py variants`, `second`, `second_opt`, `sweep.py`)

Entries: found / near / wrong, control answers (of control queries), hard-query false answers (of in-map queries).
"Price": extra run time per query against the final design (shared GPU; relative). Statistics of every variant come
from the map views run with the same procedure; the set rate stays 1e-3 per test unless stated.

### 4.1 Decision-side variants (no extra run time)

Sum over the six sets (KITTI lc, MulRan lc, MulRan Riverside03 -> 01, NCLT, city route, short road; 18,737 found
under the final design):

| Variant | found gained | wrong + control + hard gained | note |
|---|---|---|---|
| pick among the first 10 hypotheses (map views alike) | +39 | +2 (MulRan 1 wrong, NCLT 1 hard) | failed: false answers |
| pick among the first 20 | +15 | +3 | failed |
| pick among the first 50 | +18 | +4 | failed |
| lead against places more than 15 m away (not 5 m) | -148 | +5 | failed |
| G waived when F >= 5 | +108 | +13 (MulRan 12 wrong: slides along the road) | failed |
| G waived when F >= 6 | +62 | 0 | level picked by eye |
| **G waived when F >= 6.25** (6.25 = largest development negative under the waiver, 5.95, + 0.3) | **+54** | **0** | chosen "free" variant; MulRan near +10 |
| pick by the combined evidence F among the first 5 | -127 | -2 | failed |
| pick by F among the first 10 | -85 | -1 | failed |
| pick by F, G waived when F >= 6 | -51 | -2 | failed |
| tails per landmark-count stratum (3, 5, 8 strata, at least 200 views each) | +7 / -145 / -107 | -6 / -6 / +1 | failed: sparse scans are not rarer at wrong places |

### 4.2 Query-side options (screened on the short road with the base statistics, then with their own)

| Option | short road found (in-map found, b) | wrong / hard | time per query | note |
|---|---|---|---|---|
| final design | 1,401 (1,028, b 401) | 0 / 0 | 0.024 s | |
| no read cap | 1,369 (1,007, b 463) | 1 near / 0 | 0.039 s | failed |
| lookup radius 1.2 m | - | - | - | not possible: the map index holds at most 0.8 m |
| 12 neighbours for the query triples, cap 4,096 | 1,287 (991, b 455) | 0 / 0 | 0.068 s | failed |
| query cap 4,096 triples (default 1,024), own statistics | 1,536 (1,101, b 285) | 0 / 0 | 0.069 s | helps sparse scans |

Query cap 4,096 for every query on the four disk sets: MulRan Riverside03 -> 01 1,562 / 1,197 / **3 wrong**; NCLT
7,618 (-277); city route 4,576 (+200); short road 1,536 (+135). Not kept as the default.

### 4.3 Second looks (extra time only for refused queries)

| Set | final design | then query cap 4,096 if refused | then accumulated query if refused |
|---|---|---|---|
| MulRan Riverside03 -> 01 | 1,391 / 890 / 0, c 0/531, h 0/111 | 1,616 / 1,269 / **3**, c 0, h 0 | 1,592 / 1,174 / 0, c 0, h 0 |
| NCLT 05-26, 08-20 | 7,895 / 2 / 0, c 0/1,103, h 11/9,796 | 8,207 / 2 / 0, c 0, h 12 | **9,556** / 35 / 0, c 0, h **34** |
| Road Trip city route (4 dev drives; 1,277 out-of-map queries) | 4,376 / 1 / 0, h 2/4,609 | 4,624 / 1 / 0, h 2 | 4,626 / 1 / 0, h 3 |
| Road Trip short road (868 out-of-map queries) | 1,401 / 0 / 0, h 0/1,596 | 1,583 / 0 / 0, h 0 | 1,493 / 0 / 0, h 0 |
| KITTI loop closure (dev; stored rows, accumulated rule S, G only) | 1,660 / 0 / 0, c 0/1,376 | - | 1,935 / 0 / 0, c 0 |
| MulRan loop closure Riverside03 (stored rows, S, G only) | 2,014 / 0 / 0 | - | 2,088 / 0 / 0 |
| **Sum of the four re-run sets** | 15,063 | 16,030 (+967), 3 wrong | **17,267 (+2,204, +14.6 %)**, 0 wrong |
| Share of queries refused (second look runs) | | 35-61 % | 35-61 % |
| Extra time per query (mean) | | +62 % (NCLT) to +146 % (short road) | +64 % (city) to +256 % (short road) |

Accumulated second look at a stricter level L of its own tests (S, G >= L, F >= 0.7 + L), so that the union of the
two tests stays near 1e-3 (`sweep.py`): L 3.5: NCLT 9,363, MulRan 1,518, hard NCLT 29; L 4: NCLT 9,134, MulRan 1,458,
hard 25; L 4.5: NCLT 8,918, hard 23. City and short road change by at most 3.

## 5. Chosen variants and how their false-answer rate is controlled

1. **Free: G waived when F >= 6.25.** Answer iff S >= 3, F >= 3.7 and (G >= 3 or F >= 6.25). F >= 6.25 is a set
   rate of 10^-6.25 for count and objects together at a wrong place (map tails, Fisher rule); the level follows the
   frozen margin policy. Gain +54 found (0.3 %), 0 wrong, 0 control, 0 hard gained; near +10 (MulRan). Option
   `waive` in `ana.py accept`; not in `src/`.
2. **Second look: the accumulated query when the single scan is refused**, each with its own map statistics and
   rule (S >= 3, G >= 3, F >= 3.7; accumulated: window exclusion, at least 100 views). The pair has a set rate of at
   most 2e-3 per query (union of two tests at 1e-3). Measured: 0 wrong and 0 control answers on every development
   set (control queries: KITTI 1,376, MulRan 531, NCLT 1,103; out-of-map: city 1,277, short road 868, NCLT 732,
   MulRan 1,760). Gain +2,204 found on the re-run sets, +349 on the loop-closure sets (stored rows).

### 5.3 Open risk of the second look

- Hard queries on NCLT: 11 false answers of 9,796 for the single scan, 25 for the accumulated query alone, 34 for the
  pair. 24 of the 26 accumulated hard false answers lie 30-60 m from the truth: inside the 60 m window of the
  accumulated query, whose earlier scans still see the removed place. The hard construction drops hypotheses within
  30 m of the query only, while the map views drop 30 m around every window keyframe; so these are not wrong places
  by the rule's own construction. A fair hard test needs the window exclusion around the true positions of the
  earlier scans; not done.
- Near answers rise on NCLT (2 to 35) and MulRan (890 to 1,174): the accumulated pose follows the odometry
  ([fp_audit.md](fp_audit.md) section 10.1).
- The loop-closure sets use the stored accumulated rows without F (block-map views with object counts not re-run).

## 6. Locked sets

Not run (instruction of 2026-12-25 07:40). Prepared: `scripts/recall/locked.py` (NCLT six sessions, KITTI loop
closure, Road Trip freeway per direction, offline from the stored test rows; accumulated rows without F).

## 7. What to try next

- Fair hard queries for the accumulated row (window exclusion around the true positions of the window scans).
- Short road (b): query cap 4,096 only for sparse scans (fewer than about 200 landmarks), with its own statistics;
  as a second look it gave +182 found and 0 false there, but 3 wrong on MulRan.
- Refused by S on sparse scans: the accumulated query is the only change that helped; a shorter window for the
  second look (less odometry drift, fewer near answers) was not tried.
- Agreement of two successive queries through the odometry (free): not tried; needs the odometry of every set and a
  map-view statistic of agreeing pairs.

## 8. Commands

```bash
scripts/recall/base_chain.sh     # single-scan rows (50 hypotheses) and map views, all development sets
scripts/recall/acc_chain.sh      # accumulated rows and accumulated map views
scripts/recall/screen_chain.sh; scripts/recall/qcap_chain.sh     # query-side options
P="env -u PYTHONPATH PYTHONPATH=$PWD/src .venv/bin/python scripts/recall/ana.py"
$P loss; $P acc; $P variants; $P second --tag acc; $P second_opt --second qcap4096; $P second_acc
python scripts/recall/sweep.py
```

Rows and views: `/media/leonard/T9/ellipse-recog/recall/` (rows/<tag>, views/<tag>, out_*.txt). Freeze:
`data/work/demos/recall/choice.json`.
