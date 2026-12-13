# Paper status against the pass criteria (state of 2026-12-13)

The criteria are those of [paper_criteria.md](paper_criteria.md) (user, 2026-12-04). This table replaces the section
"State on 2026-12-04" of that file. Every number below stands in the named document; no number is new.

Terms:

- **Final design**: the frozen method of [map_null.md](map_null.md) section 13 (method U with the finer index of the
  lookup and the thresholds read from the map, one setting for all data sets).
- **Six test sets**: KITTI global localisation, KITTI loop closure, MulRan loop closure, MulRan across sessions, NCLT,
  MulRan Sejong. Each test sequence ran once.
- **Form (a)**: the papers' count (positives only). **Form (b)**: all queries; found = within 2 m and 5 deg; wrong
  place = beyond 15 m; control answer = an answer to a query whose place is not in the map.
- **Row**: single scan (main row) or accumulation (earlier views along the path, extra row).

| Criterion | Current evidence (number; document, section) | State |
|---|---|---|
| 1. No false positives | Single scan: 1 wrong place over the five car test sets (MulRan DCC03 frame 2,795, 197 m from the truth), 0 control answers, 0 in both forests ([map_null.md](map_null.md) 13.1); MulRan Sejong 0 wrong, 0 control answers of 2,146 ([baseline_scale.md](baseline_scale.md) 5). Accumulation: 1 wrong place (KITTI 08 loop closure frame 913, 68 m), 0 control answers ([map_null.md](map_null.md) 15.1); Sejong 0 ([baseline_scale.md](baseline_scale.md) 5). Both false answers are first visits: no map keyframe within 80.2 m and 66.1 m ([map_null.md](map_null.md) 16). For comparison, false answers over the six sets: BEVPlace++ 522, ImLPR 365, UniLGL 127 ([baseline_imlpr.md](baseline_imlpr.md) Summary, [baseline_unilgl.md](baseline_unilgl.md) Summary). | **not met** (1 false answer per row) |
| 2. Better than most baselines | Form (b), single scan, found on the five car sets: ours 2,466 / 2,958 / 9,890 / 2,886 / 20,858, BEVPlace++ 2,102 / 2,242 / 6,963 / 2,823 / 19,872; EgoNN, Scan Context, STD, BTC fewer on every set ([map_null.md](map_null.md) 13.1). Sejong: ours 9,579, BEVPlace++ 9,561 ([baseline_scale.md](baseline_scale.md) 5). ImLPR and UniLGL find fewer than ours on all six sets ([baseline_imlpr.md](baseline_imlpr.md) Summary, [baseline_unilgl.md](baseline_unilgl.md) Summary). Form (a): BEVPlace++ finds more on KITTI global localisation (1,996 against 1,963) and KITTI loop closure (2,135 against 2,056) ([map_null.md](map_null.md) 13.1). Forests: Venman 5,567 found, BEVPlace++ 41, TreeLoc++ 5,290 with 258 wrong ([map_null.md](map_null.md) 13.1); BEVPlace++ retrained on forest data accepts 311 of 5,583 Venman queries, ours 5,565 ([baseline_forest_retrain.md](baseline_forest_retrain.md) Summary). Oxford Spires: not in the test list of the final design ([map_null.md](map_null.md) 13); last validation run (earlier design, single view): ours 298, fine-tuned BEVPlace++ 601 of 928 ([spires_baselines.md](spires_baselines.md) Summary). | **met** on the six test sets and both forests in form (b); **open** for Oxford Spires |
| 3. Run time better than all baselines | Workstation, single scan, full chain: 6.6-7.5 ms against BEVPlace++ 12.9-16.5 ms on three development sets ([runtime_cuda.md](runtime_cuda.md) 10.5, table 10.5a); test sets 5.1-9.5 ms (KITTI, MulRan) against BEVPlace++ 12.9-17.6 ms ([map_null.md](map_null.md) 13.1). Scan Context is faster than ours on every development set (3.8-5.8 ms; [runtime_cuda.md](runtime_cuda.md) 10.5) and on Sejong (4.8 against 6.4 ms; [baseline_scale.md](baseline_scale.md) 5). Accumulation with 8-bit descriptors: slower than BEVPlace++ on NCLT (15.9 against 13.6 ms) and MulRan (14.6 against 13.2 ms), faster on KITTI (11.3 against 16.7 ms) ([runtime_cuda.md](runtime_cuda.md) 12, table 12.1). Jetson Orin NX: ours 115-188 ms (single scan) and 223-569 ms (accumulation), BEVPlace++ 98-108 ms, Scan Context 17-24 ms: ours is slower than BEVPlace++ in every row ([jetson_chain.md](jetson_chain.md) Status). Map size: 10.0-10.5 ms at 1,000 km with float32 descriptors ([runtime_cuda.md](runtime_cuda.md) 11.2). | **not met** (met only against BEVPlace++ with a single scan on the workstation) |
| 4. One unified architecture | One setting for all data sets: same engine, triples, vote, count check and decision rule; landmarks = objects + top-view corners on car data, objects only in the forests ([map_null.md](map_null.md) 13, "Design"). Only sensor values differ (car scanners, NCLT scanner, forest). In Wild-Places the landmarks are the tree detections of TreeLoc++, not our extractor ([forest_map_rule.md](forest_map_rule.md) 2). | **met**; open point: the Wild-Places landmarks come from another method |
| 5. Accumulation is an option only | Single scan is the main row; the accumulation row exists on the five car test sets ([map_null.md](map_null.md) 15.1) and on Sejong ([baseline_scale.md](baseline_scale.md) 5). | **met** |
| 6. Equal tuning | Baselines: one threshold per data set from development data (stored rows, [map_null.md](map_null.md) 13.1). Ours: the final design is one setting for all data sets ([map_null.md](map_null.md) 13); the row with one pair per data set had 8 false answers ([map_null.md](map_null.md) 13.1). Baselines with one threshold for all data sets: [unified_method.md](unified_method.md) section C and "One setting for all data sets (test)"; these rows have no cell for KITTI global localisation and Sejong. | **met**, with the gap of the two missing cells |

## Open items for the paper

- A test run of the final design on Oxford Spires, or a statement why Spires is not a test set.
- A rule that removes the two first-visit false answers ([map_null.md](map_null.md) 16 lists the evidence that would
  have refused them; none is part of the rule).
- Run time on the embedded board: the lookup and the groups are the largest stages there
  ([jetson_chain.md](jetson_chain.md) Status).
