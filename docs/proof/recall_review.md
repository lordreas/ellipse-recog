# Review of docs/recall_study.md (branch exp/recall, commit 49aad917) (2026-12-25)

Task: prove or refute the claims of the recall study (`docs/recall_study.md` and `scripts/recall/` on the branch
`exp/recall`; written by one agent, not reviewed before). Stored rows only: no query, no map-only step, no GPU job.
The branch was not changed.

How checked:
- Code read line by line: `scripts/recall/ana.py`, `rec.py`, `sweep.py`, `locked.py`, the chain scripts, the logs
  under `/media/leonard/T9/ellipse-recog/recall/logs/`.
- Numbers counted again by `scripts/proof/recall_recount.py`. It imports nothing from `scripts/recall` or `src/`:
  the rule (first 5 hypotheses, pick, lead, object count, tail model, Fisher combination, window exclusion) is
  written again. Inputs: `recall/rows/{base,acc}`, `recall/views/{base,accv}`, `data/work/demos/fp_audit/obj`
  (views of the block maps, accumulated views of the Road Trip maps), and for the cross-check the stored rows
  `fp_audit/dev.pkl` and `boreas_rt_full/runs_acc`. Work files: `data/work/demos/proof/recall/` (not in git).

## Terms

- **Single scan**: row `ours_uf`. **Accumulated alone**: row `ours_ufa` (newest scan plus one earlier scan per 10 m
  back to 60 m, joined by the scan-to-scan odometry) for every query. **Second look**: the single scan; the
  accumulated query only when the single scan gives no answer. All three with the rule S >= 3, G >= 3, F >= 3.7
  and the map statistics of their own map views.
- **Found**: answer within 2 m and 5 deg of the truth. **Near**: within 15 m, not found. **Wrong**: beyond 15 m.
  **Control answer**: any answer to a query run against the map of another place. **False answer**: wrong or control.
- **In-map query**: own query with a map keyframe within 5 m. **Out-of-map query** (the study's term): own query more
  than 15 m from every map keyframe.
- **Hard query**: an in-map query whose hypotheses within 30 m of the truth are removed before the decision; every
  answer counts as false. **Hole at the truth**: the study's form. **Hole along the window**: hypotheses within 30 m
  of every true position of the last 60 m of path are removed (the exclusion that the accumulated map views use).
- **Four re-run sets**: MulRan Riverside03 against Riverside01, NCLT 2012-05-26 and 2012-08-20, Road Trip city
  route (4 development drives), Road Trip short road. All four are development sets.
- **eps**: set rate of one test, 1e-3.

## 1. Verdict per claim

| # | Claim | Verdict | Corrected value |
|---|---|---|---|
| 1a | Loss classes of the single scan (tables of section 3) | confirmed | Every cell of both tables reproduced; the classes add up to the query count in every row (NCLT 9,796 = 7,626 + 571 + 13 + 51 + 1,087 + 216 + 230 + 2). Stored count of the pick reproduced on 26,749 of 26,749 rows; S and G equal the stored values on 36,023 of 36,023 single-scan rows and on 26,749 of 26,749 accumulated rows |
| 1b | Answers refused by S are right and accurate, with half the landmarks | confirmed, one part by definition | "Right" is the definition of the class (pick within 2 m and 5 deg). NCLT: median error 0.20 m against 0.13 m, landmarks 112 against 230 |
| 2a | Second look: 15,063 -> 17,267 found (+2,204, +14.6 %), 0 wrong, 0 control | imprecise; in-sample only | Numbers reproduced with the study's label. The base is the single scan. Against the accumulated query alone (existing best row, same queries, same rule): 16,423 -> 17,267, **+844 (+5.1 %)**; city route +0. With the label of the stored evaluation (full rotation angle): single 15,063, accumulated alone 16,179, second look 17,189: +2,126 (+14.1 %) and +1,010 (+6.2 %) |
| 2b | 0 answers to 4,637 out-of-map queries | wrong as worded | 0 **wrong** answers. The second look answers 549 of the 4,637 (203 found, 346 near); the single scan 389. They lie 15-60 m from the map and the map sees them. Queries that cannot be answered: 1,634 control queries and 1,445 own queries beyond 60 m from the map: 0 answers of 3,079 (single, accumulated, second look alike) |
| 2c | 0 answers to 3,010 control queries | imprecise | With F on both looks: 0 of 1,634 (MulRan 531, NCLT 1,103). The 1,376 KITTI control queries use the stored accumulated rows without F |
| 2d | NCLT hard queries 11 -> 34; 24 of 26 at 30-60 m | confirmed, wording imprecise | 11 (single), 25 (accumulated alone), 34 (pair) of 9,796. The 26 are 25 NCLT and 1 city route; 24 of the 25 NCLT answers lie 30-60 m from the truth. With the hole along the window: accumulated alone **3**, pair **12** of 9,796 (section 4) |
| 2e | Rate of the pair at most 2e-3 per query | imprecise | 2e-3 is the sum of two set levels, not a bound and not a measured rate (section 5) |
| 3 | Free variant: G waived when F >= 6.25: +54 found, 0 false | in-sample only | +54 found, +12 near (not +10), 0 wrong, 0 control, 0 hard reproduced. 52 of the 54 are NCLT. The level comes from the same rows. With MulRan Riverside03 left out of the level choice the policy gives 5.58 and 3 wrong answers on it (section 6) |
| 4 | Variants that failed | cannot decide | Waiver levels 5, 6, 6.25 and the stricter levels of the second look reproduced. Not counted again: pick among 10 / 20 / 50, lead against 15 m, pick by F, strata, query cap 4,096, no read cap, 12 neighbours |
| - | Extra time of the second look +64 % to +256 % | wrong | +64 % (city route), +76 % (NCLT), +204 % (MulRan), **+327 %** (short road). Engine time only (section 3) |
| - | Share of queries refused 35-61 % | wrong | 26 % (city route), 35 % (NCLT), 52 % (short road), 61 % (MulRan) |
| - | `src/` unchanged | confirmed | `git diff devel...exp/recall --stat`: 12 files, all under `docs/` and `scripts/recall/`. The branch starts at 8d87568e, 10 commits behind devel (18340ff6) |

## 2. Findings, ranked by severity

1. **The headline gain is measured against the wrong base.** `docs/recall_study.md` lines 13-16 and 154 give
   +2,204 against the single scan. The existing best row is the accumulated query alone. `ana.py cmd_second`
   prints that row ("acc alone") but the document does not use it. Against it the gain is +844 (+5.1 %): MulRan
   +314, NCLT +469, city route 0, short road +61.
2. **The second look is the union of two rows.** `ana.py` line 462: `comb = np.where(l1 != 'none', l1, la)`. Its
   answers are the answers of the single scan plus the answers of the accumulated query on the rest. Nothing new
   runs. The order matters only where both answer: single first 17,267 found, accumulated first 17,217.
3. **Every number is in-sample.** All four re-run sets are development sets and all four were used to choose
   (tables 4.1-4.3). There is no held-out set. About 22 alternatives were screened on the same rows (13
   decision-side variants, 4 query-side options, 2 kinds of second look, 4 levels) with "0 false answers" as the
   criterion. Control queries, wrong answers to out-of-map queries and hard queries were part of the criterion
   (`ana.py table`, lines 355-357). So "0 wrong, 0 control" is the selection rule, not a result. The levels 3 and 3.7
   were set on the same sets before.
4. **"Out-of-map: every answer is false" (document line 32) contradicts the project rule and the counts.** The
   project rule labels by the pose at every distance to the map. 389 single-scan answers and 549 second-look
   answers go to these queries; all lie within 15 m of the truth. The 4,637 queries are no negatives. The negatives
   of the re-run sets are 3,079 queries (finding 2b). 0 of 3,079 has an upper 95 % bound of 1.0e-3 per query: the
   data cannot tell a rate of 1e-3 from 2e-3.
5. **Rate statement "at most 2e-3" (document lines 168-170, `choice.json`).** See section 5.
6. **Label by yaw only.** `ana.py` lines 170 and 421 take the heading difference as the rotation error. The
   evaluator takes the full rotation angle (`geometry.pose_errors`). Single scan: 4 NCLT answers change from near
   to found. Accumulated NCLT answers accepted by S and G: 246 change from near to found. With F: accumulated alone
   9,087 against 8,843, second look 9,556 against 9,478. The document names the difference (line 103) and then
   uses the lenient label for every headline number.
7. **Free variant, level 6.25.** See section 6.
8. **Run time is engine time, and not the deployed engine.** `rec.py` lines 149 and 285-297: the landmarks come
   from the cache, so extraction is not timed. `rec.py hook` (lines 58-85) adds a second assignment of 50
   hypotheses inside the timed call, for both rows. The scan-to-scan odometry is not timed. It must run on every
   scan, because the refusal is not known in advance; "extra time only for refused queries" (table 4.3) does not
   hold for it. The +256 % of the short road is the refused share times the mean accumulated time of all queries;
   the refused queries take 0.154 s against 0.120 s.
9. **Hard queries, wording.** Document lines 176-181: "24 of the 26" mixes NCLT and the city route. The single
   scan's 11 hard false answers also lie 30-60 m from the truth (10 of 11 with the heading reversed), so "inside
   the 60 m window" does not separate the two rows by itself. The fair test was "not done"; it is in section 4.
10. **Road Trip numbers are not split by direction** (rule of CLAUDE.md). Second look, found: city route same
    4,164 -> 4,394, opposite 212 -> 232; short road same 775 -> 810, opposite 626 -> 683.
11. **Odometry.** The accumulated rows use the stored odometry (`rec.py` line 341, old `rt_night.odo_file`). devel
    now has repair A as the default (commits 14447c72, 18340ff6). The numbers are those of the odometry before.
12. **F is computed offline.** The branch has no `decide_f`. `ana.fisher` is the formula of
    `map_statistics.fisher`. The object count comes from the study's own hook, not from the engine's `lm_obj`. Not
    compared value by value; the found counts under F agree with fp_audit.md section 5.2 within 3 queries.
13. `rec.py --only` reads a list of query ids from a file. No chain script uses it. `locked.py` was not run (no
    `locked.json`); no row of `nclt_test` exists.

No error found in: the decision on the first 5 of the 50 hypotheses (`ana.simulate` equals `lmrules.decide` and
`map_statistics.view_statistics`), the tail statistics of single and accumulated views, the window exclusion, the
loss classes, the counts of sections 3 and 4.3 with the study's label.

## 3. Question b: second look against each row alone

Four re-run sets, rule with F on every row, label of the study (yaw). Hard: false answers to hard queries, of the
in-map queries; first number hole at the truth, second number hole along the window. Time: engine wall time per
query on the shared GPU with cached landmarks (relative only).

| Set | Row | found | near | wrong | control answers | answers beyond 15 m from the map | hard | time (s) |
|---|---|---|---|---|---|---|---|---|
| MulRan Riverside03 -> 01 | single scan | 1,391 | 890 | 0 | 0 of 531 | 284 of 1,760 | 0 / 0 of 111 | 0.018 |
| | accumulated alone | 1,278 | 863 | 0 | 0 | 208 | 0 / 0 | 0.062 |
| | second look | 1,592 | 1,174 | 0 | 0 | 350 | 0 / 0 | 0.054 |
| NCLT 05-26, 08-20 | single scan | 7,895 | 2 | 0 | 0 of 1,103 | 8 of 732 | 11 / 11 of 9,796 | 0.025 |
| | accumulated alone | 9,087 (8,843) | 114 (358) | 0 | 0 | 80 | 25 / 3 | 0.061 |
| | second look | 9,556 (9,478) | 35 (113) | 0 | 0 | 88 | 34 / 12 | 0.044 |
| City route, 4 dev drives | single scan | 4,376 | 1 | 0 | no control | 3 of 1,277 | 2 / 2 of 4,609 | 0.031 |
| | accumulated alone | 4,626 | 0 | 0 | | 7 | 1 / 1 | 0.077 |
| | second look | 4,626 | 1 | 0 | | 7 | 3 / 3 | 0.051 |
| Short road | single scan | 1,401 | 0 | 0 | no control | 94 of 868 | 0 / 0 of 1,596 | 0.024 |
| | accumulated alone | 1,432 | 5 | 0 | | 85 | 0 / 0 | 0.120 |
| | second look | 1,493 | 0 | 0 | | 104 | 0 / 0 | 0.103 |
| **Sum** | single scan | 15,063 | 893 | 0 | 0 of 1,634 | 389 of 4,637 | 13 / 13 of 16,112 | |
| | accumulated alone | 16,423 (16,179) | 982 (1,226) | 0 | 0 | 380 | 26 / 4 | |
| | second look | 17,267 (17,189) | 1,210 (1,288) | 0 | 0 | 549 | 37 / 15 | |

In brackets: accumulated answers with the label of the stored evaluation.

- Gain of the second look: +2,204 found over the single scan, +844 over the accumulated query alone.
- Where the +844 comes from: queries that the single scan finds and the accumulated query does not (MulRan 349,
  NCLT 470, city route 1, short road 61), less the answers that the single scan gives as near and the accumulated
  query would find.
- Price in near answers: +317 over the single scan, +228 over the accumulated query alone. Of the 2,521 answers
  that the second look adds to the single scan, 317 (12.6 %) are near.
- Price in false answers: 0 wrong and 0 control in all three rows; these rows do not resolve a difference. On hard
  queries the pair has the sum of the two rows less the common ones: 37 = 13 + 26 - 2 (hole at the truth),
  15 = 13 + 4 - 2 (hole along the window). So the second look costs the false answers of both rows.
- Engine time: the second look is below the accumulated query alone on all four sets (0.044-0.103 s against
  0.061-0.120 s), and 1.6 to 4.3 times the single scan.
- Loop-closure sets (stored accumulated rows, S and G only, stored labels): KITTI single 1,660, accumulated alone
  1,852, second look 1,935 (+83 over accumulated alone); MulRan loop closure 2,014, 1,982, 2,088 (+106).

Cannot be answered without a run: the accumulated row with F on the loop-closure sets; full-chain time (extraction,
odometry, engine without the recording hook, exclusive GPU); the same table with the repaired odometry; any
held-out set.

## 4. Question f: the hard-query test

- What it is: `ana.py` lines 199 and 430. The hypotheses within 30 m of the true position of the query are removed
  from the list of 50; the rule runs on the first 5 that remain; every answer counts as false. The map is not
  changed.
- Why answers at 30-60 m count as false there: only the 30 m around the newest scan are removed. The map views of
  the accumulated rule remove 30 m around every keyframe of the window. So the accumulated rule was never set
  against poses 30-90 m back along the own track; the single-scan form of the test asks it for exactly these.
- Fair form: remove the hypotheses within 30 m of every true position of the window. Done here offline; the true
  positions of all queries of the same drive on the last 60 m of path stand in for the window scans.

| NCLT, of 9,796 in-map queries | hole at the truth | hole along the window |
|---|---|---|
| single scan | 11 (all 30-60 m from the truth, 10 heading reversed) | 11 (not changed: its own form) |
| accumulated alone | 25 (24 at 30-60 m, 24 heading reversed) | 3 |
| pair | 34 (3.5 eps) | 12 (1.2 eps) |

- Verdict: the rise 11 -> 34 is mostly an effect of the test form: 22 of the 25 accumulated answers vanish with
  the window hole. Under the fair form the pair has 12 against 11.
- What stays real: an accumulated answer 30-90 m back on the own track is a wrong answer for the evaluator, and the
  rule has no protection against it by construction. It needs a query whose right pose is lost while the poses
  behind it survive. Measured on NCLT: 135 in-map accumulated queries have no right hypothesis in the first 5; 6 of
  them are answered, all near, 0 wrong.
- Not done: the map built again without the place (calibration.md section 2 did this for the single scan; 6 of 7
  hard false answers vanished there).

## 5. Question e: "at most 2e-3"

- The union bound is right as arithmetic: P(single false or accumulated false) <= P1 + P2. Running the accumulated
  query only on refused queries does not break it.
- It gives no saving on negatives. Every control query (1,634 of 1,634) and nearly every query beyond 15 m is
  refused by the single scan, so the accumulated test runs on all of them. On negatives the rate of the pair is
  P1 + P2, not something below it. The hard queries show it: 13 + 26 - 2 = 37.
- The premise "each look holds 1e-3" is not established. docs/proof/tail_diagnostics_proof.md: each test alone is
  above eps (lead 1.2-1.8 eps); the pair of tests holds pooled over maps only; NCLT runs at 2.0-2.3 eps; the level
  of F is not a rate. So 2e-3 is the sum of two set levels.
- Measured for the pair: 0 answers of 3,079 negatives (upper 95 % bound 1.0e-3; with the design effect 2.4-2.6 of
  the proof about 2.5e-3). Hard queries, hole along the window: 15 of 16,112 (0.93 eps); NCLT 12 of 9,796 (1.2 eps).
  Hole at the truth: NCLT 34 of 9,796 (3.5 eps), above the stated 2e-3.
- A stricter level L for the second look does not buy the rate back on NCLT: L 4 gives 25 hard false answers (hole
  at the truth) and costs 422 found (reproduced).

## 6. Question d: the level 6.25

- The policy: level = largest value of a development false answer + 0.3 (docs/map_null.md, leave-one-set-out of
  section 4; used for F >= 3.7 in fp_audit.md). It was written before this study.
- The waiver was not. Its form (G waived at high F) and three levels were tried on these rows: 5 (12 wrong), 6
  ("by eye", +62), 6.25 (policy). The largest false answer under the waiver is 5.95 (MulRan Riverside03 -> 01,
  wrong); the next are 5.88 and 5.60 on the same set; NCLT hard 5.28; KITTI 4.12.
- "0 false" is true by construction: the level lies above every false answer of the same rows.
- Leave one set out (level from the other five sets + 0.3): MulRan Riverside03 -> 01 gets 5.58 and **3 wrong**,
  18 near, 0 found. The other five sets keep 6.25 and 0 false. The policy fails on the set that sets the level.
- The gain is one set: NCLT 52, KITTI 1, short road 1, others 0. 12 near answers come with it (MulRan 10, short
  road 2). 10 of the 54 lie within 0.3 above the level.
- 0 false of 66 added answers: upper 95 % bound of their false share 4.4 %.

## 7. Questions c, g, h in short

- c: all four re-run sets and both loop-closure sets are development data; all were used to choose. +2,204 is
  in-sample. Control and out-of-map queries were part of the selection. No locked sequence was read: rows exist for
  development jobs only, `locked.py` did not run, the freeze file is of 07:42, the outputs of 07:40-07:41. One
  inherited point: the level 3.7 of F came from city-route drive 2024-12-03-13-13, which the rules of this night
  list as locked; the audit of 2026-12-23 counted the whole city route as development.
- g: no truth reaches the method. `rec.py run_queries` and `cmd_acc` pass the scan id and the points; the window
  scans are chosen by the path of the scan-to-scan odometry (`lc.Accum.views`); the stored accumulated S is
  reproduced on 8,802 of 8,802 Road Trip rows and 17,947 car rows. The truth is read in `ana.py` for labels, the
  distance to the map, the loss classes and the hard queries. The class "right hypothesis among the 50" enters no
  variant.
- h: confirmed (table of section 1).

## 8. What may be said in the paper and what needs a held-out run

1. Loss classes of the single scan on development data (section 3 of the study): may be stated as they are.
2. On development data the single scan refuses right picks by the count test (NCLT 1,087 of 9,796) and the
   accumulated query recovers most of them.
3. Second look on four development sets: 17,267 found against 16,423 (accumulated alone) and 15,063 (single scan);
   with the evaluator's rotation error 17,189 / 16,179 / 15,063. State both bases.
4. Its answers are the union of the two rows; near answers rise from 893 to 1,210.
5. False answers on development data: 0 wrong, 0 of 1,634 control, 0 of 1,445 own queries beyond 60 m. No rate
   below 1e-3 follows from this.
6. The rate of the pair is the sum of the two rows on negatives. No "at most 2e-3" as a bound.
7. Hard queries: state the form. NCLT 11 (single), 12 (pair, hole along the window), 34 (pair, hole at the truth).
8. Engine time of the second look is 1.6-4.3 times the single scan and below the accumulated query alone; the
   odometry runs on every scan. Full-chain time needs a run under the exclusive lock.
9. Needs a held-out run before any claim: the gain and the zero false answers of the second look (locked car sets
   and locked Road Trip routes per direction, repaired odometry, F on both looks, evaluator labels).
10. Free variant (G waived when F >= 6.25): not for the paper. It fails leave-one-set-out and gains on NCLT only.

## 9. Not checked

- The failed variants listed in section 1, row 4, and the tables 4.1 (other rows) and 4.2 of the study.
- The object count of the study's hook against the engine's `lm_obj`, value by value.
- The hole along the window uses the true positions of the queries on the last 60 m of path, not the true positions
  of the window scans themselves (a slightly larger hole).
- Design effect of the hard false answers of this study (places were not counted).
