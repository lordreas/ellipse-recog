# Index of the documents (state of 2026-12-13)

One line per file under `docs/`. "Last" = date of the last commit that changed the file (`git log`). The state of
each file was read from its head and its last sections.

States:

- **current result**: holds numbers that the paper uses now.
- **result**: a closed study; its numbers stay valid for what it measured.
- **negative**: a closed study whose answer is "no" or "drop".
- **method**: describes a method, a protocol or a data set; no result of its own.
- **plan**, **log**, **criteria**: as named.
- **superseded by X**: a later document holds the valid numbers.

Start here: [paper_status.md](paper_status.md) (state against the paper criteria), [map_null.md](map_null.md)
section 13 (final design and its test results).

## 1. LiDAR benchmark and final design

| File | Covers | State | Last | Headline |
|---|---|---|---|---|
| [map_null.md](map_null.md) | thresholds read from the map ("map null"); final design (section 13); its test results (13.1); accumulation row (15.1); failure modes of the two false answers (16) | current result | 2026-12-09 | single scan, five car test sets: 1 false answer; found (form b) 2,466 / 2,958 / 9,890 / 2,886 / 20,858 |
| [fp_audit.md](fp_audit.md) | audit of all 20 false answers of the final design; causes; candidate rules with prices; added object test F >= 3.7 | current result | 2026-12-23 | development 16 of 16 false answers removed; locked 1 of 4 removed, price 0-0.3 % (NCLT 2.3 %) |
| [recall_study.md](recall_study.md) | where the final design loses answers (loss classes per development set) and variants for more found answers at the same false-answer rate | result for the design before the calibrated third test Fc (development only, branch exp/recall) | 2026-12-25 | free variant (G waived at F >= 6.25) +54 found, 0 false; second look by the accumulated query when refused +2,204 found (+14.6 %), 0 wrong / control, hard false answers on NCLT 11 to 34 |
| [final_design_f.md](final_design_f.md) | numbers of the final design with the third test F on every set: car test sets, calibration lines, Road Trip per route and direction (single scan; accumulated with repair A) | current result | 2026-12-25 | false answers in test rows 2 to 1 (MulRan DCC03/2795 remains), Road Trip 0 in both rows; price 0-0.45 % of found answers, NCLT 1.3-2.3 %; F passes about 3.5 times its nominal rate on map views |
| [odo_fix.md](odo_fix.md) | odometry of the accumulated query on the Road Trip: reference time of the scans (camera stamps, 200 ms steps), the failure, variants, first guess scaled by the time step; adoption: A odometry of 65 of 67 drives, repair A default in the code (section 9) | current result | 2026-12-25 | bad windows 29.5 % to 0.8 % (loop 2024-12-04), 22.5 % to 11.8 % (farm), 20.5 % to 2.4 % (freeway); loop 2024-12-04 found 4,733 to 5,142, both false answers gone |
| [paper_status.md](paper_status.md) | paper criteria against the current evidence | current result | 2026-12-13 | criteria 1 and 3 not met; 2 met with Oxford Spires open; 4, 5, 6 met |
| [eval_overlap.md](eval_overlap.md) | third count form: answerable queries selected by scan overlap | current result | 2026-12-09 | single scan, recall at 20% overlap 82.5 / 67.8 / 89.6 / 54.0 / 77.9% |
| [paper_tables.md](paper_tables.md) | one comparison of ours (single scan, accumulation) against every baseline on the six car test sets: three counts, near as false, false-answer bounds, recall at fixed precision, pose error, count and lead alone, verdict per cell; forests, 1,000 km, run time, memory | current result | 2026-12-23 | found: behind only BEVPlace++ on KITTI loop closure (revisit count); false: 1 against 0 on MulRan loop closure; behind BEVPlace++ at 1,000 km on NCLT, Scan Context in run time |
| [mulran_truth_check.md](mulran_truth_check.md) | GICP check of the ground truth behind the near answers on MulRan DCC02, Riverside02, Sejong02 | current result | 2026-12-23 | the near answers are an error of the truth: at the truth the scans do not fit (fitness 0.16-0.18), at our answer they do (0.80-0.87); all 5,150 counted near answers of ours are found against the registered pose; BEVPlace++ 4,314 of 4,494 |
| [calibration.md](calibration.md) | calibration of the decision rule: set false-answer rate eps against the measured rate on every out-of-map query set, hard queries with their place taken out of the map, rank form, joint rate of the two tests, tail fit per map, views against queries, analytic model, raw vote peak | current result | 2026-12-23 | from eps 0.1 to 1e-3 the measured rate is at most 0.9 eps on 97,188 out-of-map queries; at 1e-3: 17 false (0.17e-3), 8 outside the development area; below 1e-3 not resolved |
| [tail_diagnostics.md](tail_diagnostics.md) | checks of the decision rule asked by the extreme-value and conformal literature: tail shape (Var/mean^2, successive ratios, mean residual life, GPD shape with interval), tail start 80/90/95 %, rank bounds and spread of the realised rate, tail size, views against out-of-map queries, multiplicity, FDR, density, object-count tail | current result | 2026-12-25 | count tail conservative on most maps, lead tail mildly heavy (lead alone 1.2-1.8 eps in-sample); joint rule 0.0-0.31 eps pooled; anti-conservative on the NCLT map (joint 2.3 eps in-sample, 2.0 eps hard); tail start moves false answers by 1-3; no distribution-free bound at 1e-3 |
| [proof/tail_diagnostics_proof.md](proof/tail_diagnostics_proof.md) | proof of tail_diagnostics.md and of the headline table of calibration.md: independent recomputation (`scripts/proof/tail_proof.py`), formulas against the papers, errors in the code, intervals by places, what the paper can state | current result | 2026-12-25 | all counts reproduced; NCLT excess is one 20 m stretch (not shown above eps); no map certified by Proposition 3 (views not independent; 4,604 not 4,605); xi intervals too narrow (runs of views); calibration intervals at 1e-3 widen 1.6 times (city route [0.22, 2.42] per 1,000) |
| [proof/numbers.md](proof/numbers.md) | proof of the headline numbers: recount of every result table of the paper (car sets, Road Trip per direction, baselines, MapClosures, Outram protocol, key ablation, calibration, false-answer list, odometry A) from the stored per-query rows (`scripts/proof/recount.py`), settled disagreements, list of differences | current result | 2026-12-25 | more than 3,000 cells reproduced exactly; 10 differences (SegMap native KITTI global 903 / 1 / 16 not 1,174 / 8 / 38, its six-set total 33 not 55; STD Sejong rows exist; NCLT near 243 of 268 within 2 m; boreas_rt.md 62.7 % should be 65.8 %; scope of a MapClosures out-of-map statement); F column not recomputable |
| [boreas_rt.md](boreas_rt.md) | final design, single scan, on all 70 non-freeway drives of the Boreas Road Trip (6 routes, one map drive per route), per route and direction | current result | 2026-12-17 | 90,447 queries, 10 false answers; same direction 57.7-93.3% recall by route; farm loop 79.3% (same day 97-98%) |
| [boreas_rt_baselines.md](boreas_rt_baselines.md) | BEVPlace++, EgoNN, Scan Context and BTC on the 109,343 Road Trip queries of our run (same maps, queries, labels), thresholds A (Glen Shields development), B (oracle per route), C (MulRan) | current result | 2026-12-24 | ours 84.5% / 8 wrong (same direction), EgoNN A 89.3% / 1,493, BEVPlace++ A 75.5% / 1,974; EgoNN leads on Glen Shields and the freeway same direction, ours on the freeway opposite direction, at 15-50 m and without false answers |
| [boreas_rt_baselines_same.md](boreas_rt_baselines_same.md) | BEVPlace++, EgoNN, Scan Context with the same joined scans as our accumulated query on the Road Trip (odometry A), beside ours with the same odometry; farm loop and freeway same direction not run (NAS) | current result | 2026-12-25 | same direction ours 88.2% / 5 wrong, EgoNN A 90.5% / 981, BEVPlace++ A 79.8% / 157 (B 79.3% / 0); opposite ours 99.5% / 0, best baseline 74.7% / 635; joining helps BEVPlace++, hardly EgoNN |
| [farm_check.md](farm_check.md) | one straight rural road of the Road Trip farm loop: single scan and accumulation, map of its own session and of another drive | current result | 2026-12-16 | against the 10-12 map the key scan is found at 0.03 m; own session: single scan 8 right + 5 wrong, accumulation 25 right + 0 wrong |
| [benchmark_plots.md](benchmark_plots.md) | precision-recall curves, query-against-map matrix, figures of U and of the map rule | result (figures made before the final design) | 2026-12-07 | - |
| [unified_method.md](unified_method.md) | method U: one method on all data sets; test runs; rows with one setting for all data sets | superseded by map_null.md (section 13) for ours; baseline rows with one threshold still used | 2026-12-06 | U with per-data-set pairs: 8 false answers over five test sets (quoted in map_null.md 13.1) |
| [kitti_baselines.md](kitti_baselines.md) | stage 1: ours and baselines on KITTI, map and queries in one sequence | superseded by map_null.md | 2026-12-03 | found over five test sequences: ours 2,121, BEVPlace++ 2,102 |
| [lidar_benchmarks.md](lidar_benchmarks.md) | stage 2 protocol: MulRan, NCLT, map-size study | method (protocol) | 2026-12-04 | - |
| [benchmark_datasets.md](benchmark_datasets.md) | benchmarks used by the baseline papers; downloads; Sejong update | method (data sets) | 2026-12-09 | - |
| [nclt_diagnosis.md](nclt_diagnosis.md) | why ours found few NCLT queries | superseded by map_null.md | 2026-12-04 | ours 6,676 of 27,970 (BEVPlace++ 19,872); final design now 20,858 |
| [forest_map_rule.md](forest_map_rule.md) | forest rows (Wild-Places Venman, DigiForests) under the map-null rule | result (row A is the forest row of the final design) | 2026-12-07 | Venman 5,566 found, 0 wrong (row A) |
| [tuple_selectivity.md](tuple_selectivity.md) | bits of the triple descriptor, landmark attributes, key points | result | 2026-12-09 | about 12 bits per probe on maps of 0.6-100 km |
| [wall_landmarks.md](wall_landmarks.md) | 3-D wall landmarks in place of top-view corners | negative (drop, code kept as options) | 2026-12-07 | W keeps 49% of U's answers on NCLT n0526 |
| [selector.md](selector.md) | learned selector of the query triples | negative | 2026-12-08 | - |
| [figures/sejong_route.png](figures/sejong_route.png) | route of MulRan Sejong02 by result (used in baseline_scale.md section 5) | figure | 2026-12-10 | - |

## 2. Run time and map size

| File | Covers | State | Last | Headline |
|---|---|---|---|---|
| [runtime_engine.md](runtime_engine.md) | run time after the front-end: engine, decision and odometry of the accumulated query; changes with the same answers; odometry variants | current result | 2026-12-25 | engine and decision 1.7-2.0 times faster, regression 1,382 rows with 0 differences; odometry ds0.5_it30_sk3c 3.4-11 times cheaper with fewer bad windows |
| [runtime_cuda.md](runtime_cuda.md) | front-end in CUDA kernels; full chain per query; final design at map size (11); accumulation with 8-bit descriptors (12) | current result | 2026-12-11 | single scan 6.6-7.5 ms per query, 1.9-2.5 times faster than BEVPlace++; 10.0-10.5 ms at 1,000 km (f32) |
| [runtime_frontend.md](runtime_frontend.md) | run time of the query front-end (scan to landmarks): profile per stage, NCLT objects on the GPU, corner step on the GPU bit for bit as OpenCV, same landmarks and answers; branch `exp/runtime-frontend` | current result | 2026-12-25 | front-end 1.5-1.7 ms (was 4.3-4.7 ms; NCLT 35 ms); full query KITTI 9.2 to 6.6 ms, NCLT 44.1 to 8.6 ms, MulRan 9.4 to 7.1 ms; landmarks bit-identical |
| [scale_lookup.md](scale_lookup.md) | time per query against map size; cap per lookup cell; quota table; 8-bit and 16-bit descriptors | current result | 2026-12-11 | 8-bit descriptors give the f32 answers and hold 1,000 km in 6.1 GB at 10.8 ms |
| [scale_robust.md](scale_robust.md) | found answers against map size (own map, 100 km, 1,000 km) | current result | 2026-12-09 | NCLT n0526, single scan: 778 / 691 / 525 found, 0 wrong |
| [baseline_scale.md](baseline_scale.md) | baselines on the largest joint map, in forests, descriptor bits, 1,000 km, MulRan Sejong (5) | current result | 2026-12-10 | BEVPlace++ does not deteriorate up to 441 km; Sejong: ours 9,579 found, 0 false; BEVPlace++ 9,561, 464 false |
| [baselines_extra.md](baselines_extra.md) | EgoNN + SpectralGV on the six car test sets, STD on MulRan Sejong, Outram (not run: needs semantic labels) | current result | 2026-12-23 | ours finds the most in form (b) on all six sets; EgoNN + SGV leads form (a) on KITTI (1,985 / 2,096 against 1,963 / 2,056) with 18-26 wrong places |
| [outram_protocol.md](outram_protocol.md) | Final design on the protocol of Outram (MulRan DCC03 / KAIST02 maps, every scan a query, success 5 m / 10 deg, forced answer and our decision; GICP-corrected truth on 500-query samples) | current result | 2026-12-23 | single scan 61.3 / 97.3 / 97.4 / 99.96 % (DCC01 / DCC02 / KAIST01 / KAIST03) against Outram 82.5 / 90.5 / 84.4 / 85.6 %; DCC01 failures are a 4.5 m truth offset (99.8 % against the corrected truth); with our decision 0 answers beyond 15 m; 10-21 ms per query |

## 3. Baselines

| File | Covers | State | Last | Headline |
|---|---|---|---|---|
| [baseline_unilgl.md](baseline_unilgl.md) | UniLGL on the six test sets, single scan and 10 joined scans | current result | 2026-12-12 | single scan 127 false answers over six sets; 16-48% of our found answers |
| [baseline_segmap.md](baseline_segmap.md) | SegMap (released weights) on the six test sets: 10 joined scans, its native setting, and the same point clouds as our accumulation (section 12) | current result | 2026-12-15 | fewest found of every row with 10 joined scans (382 / 98 / 410 / 49 / 0 / 14), 12 false answers; native and same-data rows: no set where SegMap beats our accumulation |
| [baselines_same_and_mapthreshold.md](baselines_same_and_mapthreshold.md) | BEVPlace++, EgoNN, Scan Context with the same joined clouds as our accumulation; our map-null rule on each baseline's own score | current result | 2026-12-24 | same clouds: no set where a baseline beats our accumulation (BEVPlace++ 43,504 found / 101 false against 51,427 / 1); map rule on baseline scores: 42-502 false answers (single scan), 0 only for BEVPlace++ inliers on joined clouds at 13,637 found: the low false count is due to the statistic |
| [baseline_mapclosures.md](baseline_mapclosures.md) | MapClosures (Gupta et al., IJRR 2026, release v2.2.0) on the six test sets (native 100 m local maps and the same scans as our accumulation) and on the Boreas Road Trip | current result | 2026-12-23 | behind our accumulation on every set (found at rule B: 1,769 / 2,439 / 9,171 / 2,747 / 6,588 / 3,438 native); ahead only in place answers on MulRan across sessions; Road Trip with the scans of our accumulation: recall 58.9 / 38.2% same / opposite at the published rule (ours 85.4 / 99.6), native 58.3 / 73.1% on the routes run, fewer wrong answers with the same data (3 against 7) |
| [baseline_imlpr.md](baseline_imlpr.md) | ImLPR on the six test sets | current result | 2026-12-11 | fewest found of the three rows; 365 false answers (BEVPlace++ 522, ours 1) |
| [baseline_forest_retrain.md](baseline_forest_retrain.md) | BEVPlace++ retrained on forest data | current result | 2026-12-11 | Venman: accepts 311 of 5,583 (ours 5,565) |
| [baseline_scale.md](baseline_scale.md) | see section 2 | current result | 2026-12-10 | - |
| [spires_baselines.md](spires_baselines.md) | baselines on the Oxford Spires TLS task | result (earlier design of ours) | 2026-12-03 | validation, single view: ours 298, fine-tuned BEVPlace++ 601 of 928 |
| [kitti_baselines.md](kitti_baselines.md) | see section 1 | superseded by map_null.md | 2026-12-03 | - |
| [lidar_baseline_seg.md](lidar_baseline_seg.md) | SegMatch on the Boreas RT freeway | result | 2026-11-26 | SegMatch 5 of 5,679 same-direction scans; ours 5,520 |
| [lidar_commerge.md](lidar_commerge.md) | matching stage of another method on our data, ours on its data (Boreas freeway, MCD NTU) | result | 2026-11-26 | - |
| [boreas_published_numbers.md](boreas_published_numbers.md) | published numbers for Boreas | method (reference list) | 2026-11-12 | - |
| [sat_baseline_lr.md](sat_baseline_lr.md) | learned retrieval and matcher on the satellite map | result | 2026-12-01 | MegaLoc R@20 171 (25 km2) to 114 (2,460 km2) of 204 |
| [sat_baseline_tf.md](sat_baseline_tf.md) | geometric matcher of Terlizzi and Fathian on our corners | result | 2026-11-26 | 21 / 8 / 6 / 3 of 204 at 25 / 100 / 625 / 2,460 km2 |

## 4. Decision rule

| File | Covers | State | Last | Headline |
|---|---|---|---|---|
| [map_null.md](map_null.md) | see section 1; sections 1-5 and "Freeze" define the rule | current result | 2026-12-09 | 0 wrong places and 0 control answers on four development sets with eps = 1e-3 |
| [place_background.md](place_background.md) | threshold relative to the wrong-place counts of the map | negative; superseded by map_null.md | 2026-12-06 | no variant passes leave-one-data-set-out |
| [unified_method.md](unified_method.md) | count rule `lmrule` test2 | superseded by map_null.md | 2026-12-06 | - |

## 5. Synthetic studies

| File | Covers | State | Last | Headline |
|---|---|---|---|---|
| [synth_saturation.md](synth_saturation.md) | recall at 100% precision against map size, landmark noise and heights; quota of the lookup table | current result | 2026-12-12 | plane world, zero noise: 470 of 500 at 47.0 M landmarks, 23 at 1.0 G |
| [qpi_benchmark.md](qpi_benchmark.md) | colored-point QPI benchmark (2D) | result (early synthetic phase) | 2026-11-10 | - |
| [qpi_related_work.md](qpi_related_work.md) | related work of the QPI study | method (literature, 2026-10-18) | 2026-11-10 | - |
| [recognition.md](recognition.md) | synthetic recognition pipeline (KD tree, Procrustes) | method (early synthetic phase) | 2026-11-10 | - |
| [spatial_compute.md](spatial_compute.md) | compute-constrained 2D / 3D tuple retrieval | result (early synthetic phase) | 2026-11-10 | - |
| [forest_benchmark.md](forest_benchmark.md) | synthetic cylinder-and-sphere forest benchmark | result (early synthetic phase) | 2026-11-10 | - |
| [hashing/quad_astrometry.md](hashing/quad_astrometry.md) | astrometry quad hash | method | 2026-11-10 | - |
| [hashing/quintuple_ellipse.md](hashing/quintuple_ellipse.md) | five-point ellipse hash | method | 2026-11-10 | - |

## 6. LaMAria loop closure and map vote

| File | Covers | State | Last | Headline |
|---|---|---|---|---|
| [lamaria_loop_closure.md](lamaria_loop_closure.md) | geometry-based loop closure against the loop closure of OKVIS2-X (Aria glasses) | current result | 2026-12-12 | ours: 0 false answers; within a run 18 of 82 development and 1 of 86 report positives (OKVIS2-X 22 and 12) |
| [lamaria_map_vote.md](lamaria_map_vote.md) | the working LaMAria chain end to end: OKVIS2-X C1, vote over time against cadastral walls and LiDAR, vote positions as the OKVIS2-X GPS input (G4) | current result | 2026-12-17 | vote version 2 median 2.36 / 1.93 / 2.08 m (dev / held / test) against GNSS 5.39 / 3.16 / 3.63 m; OKVIS G4 after final BA 3.61 / 1.87 m (G1 4.60 / 2.30 m) |
| [lamaria_colcfg.md](lamaria_colcfg.md) | the colleague's OKVIS2-X configuration against ours (scale, 60 s drift, ATE); choice of C1 | result | 2026-12-16 | online extrinsic calibration removes the scale error (path ratio 1.09 -> 1.00-1.02); 60 s drift 4.6 / 3.2 -> 3.2 / 1.5 m |
| [lamaria_votetime.md](lamaria_votetime.md) | vote over time of GNSS, facade lines, free space and wall cells against the map | result | 2026-12-16 | beats GNSS alone in every group; version 2 42 / 42 / 49% within 2 m |
| [lamaria_gnssokvis.md](lamaria_gnssokvis.md) | OKVIS2-X with the GNSS fixes (G1-G3) and with the vote positions (G4, G5) | result | 2026-12-17 | G4 best after the final BA (3.6 / 1.9 m); online not better than G1 on set B |

## 7. Embedded board (Jetson Orin NX)

| File | Covers | State | Last | Headline |
|---|---|---|---|---|
| [jetson_chain.md](jetson_chain.md) | full chain of the final design on the board, map size, table forms, power | current result | 2026-12-12 | single scan 115-188 ms, BEVPlace++ 98-108 ms: ours slower in every row |
| [jetson_bevplace.md](jetson_bevplace.md) | BEVPlace++ and our earlier chain on the board (Spires tuning set) | superseded by jetson_chain.md | 2026-12-04 | - |
| [jetson_runtime.md](jetson_runtime.md) | engine and front-end on the board (Boreas, Boreas RT, Spires) | superseded by jetson_chain.md | 2026-12-02 | Glen Shields triples engine 39.5 ms |

## 8. Earlier demos

The multi-modal phase of 2026-11-12 to 2026-12-01. Status table of all items: [demo_status.md](demo_status.md).

### 8.1 Visual-inertial (EuRoC with OKVIS2-X) and floor plans (Hilti-Trimble)

No document of their own; items V1-V7 and F1-F5 of [demo_status.md](demo_status.md).

### 8.2 Satellite and aerial images

| File | Covers | State | Last | Headline |
|---|---|---|---|---|
| [aerial_satellite.md](aerial_satellite.md) | nadir drone images (MARS-LVIG AMtown) against building footprints and satellite maps | result | 2026-11-23 | flight-area map, strips of 7: 60 found, 0 wrong (demo_status A3) |
| [sat_pieces.md](sat_pieces.md) | vote over all candidates of a large map, in pieces | result | 2026-11-24 | 976 million candidates per query at 2,460 km2 (demo_status A4) |
| [sat_features.md](sat_features.md) | landmarks and attributes that survive drone to satellite | result | 2026-11-24 | - |
| [sat_imgcheck.md](sat_imgcheck.md) | image check of the best hypotheses | result | 2026-11-24 | report, single images: 94 / 92 / 97 found at 100 / 625 / 2,460 km2 (demo_status A4) |
| [sat_dims.md](sat_dims.md) | hash dimensionality and levels | result | 2026-11-25 | sweet spot 3 points + 3 directions (demo_status A5) |
| [sat_key.md](sat_key.md) | directions in the lookup key | result | 2026-11-25 | 12 s against 20.5 s per query at 2,460 km2 (demo_status A5) |
| [sat_tuples.md](sat_tuples.md) | pairs, 4- and 5-point tuples; unknown flight height | result | 2026-11-25 | unknown height: 146 against 176 in the best 300 at 625 km2 (demo_status A5) |
| [sat_levels.md](sat_levels.md) | hash of hashes on the satellite map and on LiDAR | result | 2026-11-25 | LiDAR object check: freeway 8,354 to 8,500 found (demo_status A6) |
| [sat_objects.md](sat_objects.md) | object landmarks drone to satellite | negative | 2026-11-24 | no object type beats the corners |
| [sat_report3.md](sat_report3.md) | held-out run of the best list at 2,460 km2 | result | 2026-11-25 | report, single images: 108 found, 0 wrong (demo_status A6) |
| [sat_geo2.md](sat_geo2.md) | second geometric check without images | result | 2026-11-25 | true place first for 178 single images (tune) |
| [sat_seq.md](sat_seq.md) | agreement of consecutive queries | result | 2026-11-25 | union 177 single images, 0 wrong (tune; demo_status A6) |
| [sat_noimg_report.md](sat_noimg_report.md) | held-out run of the decision without images | result | 2026-11-25 | - |
| [sat_desc.md](sat_desc.md) | compact learned descriptor per landmark after the lookup | result | 2026-11-30 | true place first for 203 of 204 at 100, 625 and 2,460 km2 (tune) |
| [sat_corner_cost.md](sat_corner_cost.md) | cost of the single-corner vote | result | 2026-11-30 | 29 s to 0.59 s per query (scale_plan.md 10.60) |
| [sat_scaling.md](sat_scaling.md) | scaling of the piece pipeline with the map area | result | 2026-11-27 | every stage is linear in the map area |
| [sat_litideas.md](sat_litideas.md) | three ideas from the registration literature | result | 2026-11-26 | - |
| [aerial_datasets.md](aerial_datasets.md) | more nadir drone data sets | method (data sets) | 2026-11-26 | 20 new sequences, 5,302 queries prepared |
| [aerial_maps.md](aerial_maps.md) | map building for any area (VPAIR, Hong Kong) | method | 2026-11-27 | - |
| [aerial_dev.md](aerial_dev.md) | frozen method and learned baseline on new flights | result | 2026-11-27 | AMtown02: ours 152 found, baseline 192 |

### 8.3 Boreas (LiDAR, November)

| File | Covers | State | Last | Headline |
|---|---|---|---|---|
| [boreas_plan.md](boreas_plan.md) | scope, interface, methods, milestones of the Boreas evaluation | plan | 2026-11-16 | - |
| [boreas_log.md](boreas_log.md) | implementation log, every `tuplehash` change until 2026-11-26 | log | 2026-11-26 | - |
| [boreas_results.md](boreas_results.md) | first Boreas results, all query sets and hold-out (with the common ICP, since dropped) | result | 2026-11-12 | camera retrieval finds 87% of same-direction queries |
| [night_2026-11-13.md](night_2026-11-13.md) | night of 2026-11-12/13: hold-out, STD in our engine, forests | result | 2026-11-23 | hold-out H 1,340 of 1,352 found, 0 wrong |
| [scale_plan.md](scale_plan.md) | plan for memory and map size; record of the user's decisions (sections 10.1-10.60, also satellite) | plan and log | 2026-11-30 | - |
| [scale_kernels.md](scale_kernels.md) | scale work on the CUDA kernels; combined triples variant | result | 2026-11-23 | freeway map 6.2 MB per km (demo_status L11) |
| [scale_map.md](scale_map.md) | which part of the map carries the matches; stop list; thinning | result | 2026-11-18 | - |
| [scale_features.md](scale_features.md) | object features as a lookup key | negative | 2026-11-17 | - |
| [scale_submap.md](scale_submap.md) | submaps on the query and map side | result | 2026-11-23 | query submap: freeway FA 99.5%, FC 67.9% (demo_status L11) |
| [scale_quads.md](scale_quads.md) | memory work for the quads; 8-byte quads | result | 2026-11-18 | 2.79 MB per km with 8-byte quads (demo_status L12) |
| [scale_vote3d.md](scale_vote3d.md) | upright-free voting for the quads | result | 2026-11-19 | Glen Shields test 3,739 found (demo_status L13) |
| [scale_cpu.md](scale_cpu.md) | query path on the processor (C++, OpenMP, ISPC) | result | 2026-11-23 | same status as the GPU in every query (demo_status L14) |
| [scale_cpu3d.md](scale_cpu3d.md) | upright-free quads on the processor; 8-byte against 16-byte quads | result | 2026-11-23 | same status in all 21,612 queries (demo_status L19) |
| [scale_limits.md](scale_limits.md) | number formats and host memory for maps above 500 km | result | 2026-11-23 | 500.7 km map loads in 2.56 GB of RAM (demo_status L21) |
| [cross_dataset.md](cross_dataset.md) | one joint map of several LiDAR data sets | result | 2026-11-20 | 2 wrong answers in 2 x 23,670 queries (demo_status L18) |
| [cross_demo_facts.md](cross_demo_facts.md) | facts of the cross-dataset demo for a documentation page | result (summary of other documents) | 2026-11-25 | - |
| [corners_check.md](corners_check.md) | three-plane corners added to the objects | result | 2026-11-20 | Glen Shields test, triples 3,817 to 3,818 (demo_status L20) |
| [extractor_csf.md](extractor_csf.md) | cloth simulation filter as the ground step | negative | 2026-11-19 | no gain, 19 times the time per scan (demo_status L15) |
| [extractor_planes.md](extractor_planes.md) | landmarks without a vertical: plane clusters, three-plane corners | result | 2026-11-19 | IMU-levelled objects repeat 83.8% against 84.4% (demo_status L16) |
| [lidar_seq.md](lidar_seq.md) | agreement of two scans as a decision on Boreas | result | 2026-11-25 | freeway, object check: 8,500 to 8,687 found, 0 wrong place; Glen Shields test: no gain possible |
| [lidar_fw_opposite.md](lidar_fw_opposite.md) | scans on the other carriageway of the freeway | result | 2026-11-26 | opposite direction 2,584 to 3,690 of 4,790 found, 0 wrong place |
| [lidar_baseline_seg.md](lidar_baseline_seg.md) | see section 3 | result | 2026-11-26 | - |
| [lidar_commerge.md](lidar_commerge.md) | see section 3 | result | 2026-11-26 | - |

### 8.4 Oxford Spires

| File | Covers | State | Last | Headline |
|---|---|---|---|---|
| [spires_e2e.md](spires_e2e.md) | Christ Church end to end; objects plus three-plane corners | result | 2026-11-23 | plane clusters on 1 s submaps: 133 of 252 found, 1 wrong (demo_status L17) |
| [spires_tls_bench.md](spires_tls_bench.md) | landmarks found again between hand-held LiDAR and TLS map; five detectors; fair test | result | 2026-12-04 | Bodleian: growing horizon 319 of 333, 0 wrong |
| [spires_candidates.md](spires_candidates.md) | coverage of the hypothesis list against the TLS map | result | 2026-12-03 | - |
| [spires_baselines.md](spires_baselines.md) | see section 3 | result | 2026-12-03 | - |

## 9. Process

| File | Covers | State | Last | Headline |
|---|---|---|---|---|
| [paper_criteria.md](paper_criteria.md) | pass criteria for the paper (user, 2026-12-04) | criteria; its state table is superseded by paper_status.md | 2026-12-04 | - |
| [demo_status.md](demo_status.md) | status and verdicts of the demo items L, A, V, G, F, D, X | log (last updated 2026-11-25) | 2026-11-25 | - |
| [boreas_log.md](boreas_log.md) | see section 8.3 | log | 2026-11-26 | - |
| [scale_plan.md](scale_plan.md) | see section 8.3 | plan and log | 2026-11-30 | - |
| [history_map_2026-12-08.tsv](history_map_2026-12-08.tsv) | old and new commit ids after the history was made linear | log | 2026-12-08 | - |
| [README.md](README.md) | this index | method | 2026-12-13 | - |

After 2026-11-26 there is no common log: each study document records its own code changes (section "Changes" in
[tuple_selectivity.md](tuple_selectivity.md), [selector.md](selector.md), [nclt_diagnosis.md](nclt_diagnosis.md),
[runtime_cuda.md](runtime_cuda.md) 10.2).

## Proposed update of CLAUDE.md

CLAUDE.md is not changed here. Stale statements found:

- "The synthetic studies are done; current work is the real-data evaluation on Boreas." The Boreas work closed in
  November; the current work is the LiDAR paper on six test sets.
- "Current work since 2026-11-12: four demos on one shared engine ... State and verdicts: docs/demo_status.md."
  demo_status.md was last changed on 2026-11-25; the satellite demo halted on 2026-12-01.
- "Implementation log (deviations, `tuplehash` changes, results): docs/boreas_log.md." Its last entry is of 2026-11-26.

Proposed text for the introduction (replaces the two paragraphs under the title):

```markdown
Geometry-first place recognition: landmarks are grouped into triples, each triple is hashed by its geometry for a
table lookup, the matches vote for a pose, and a count check with thresholds read from the map accepts or refuses
the answer. Appearance features may only select, prioritise and verify.

**Current work: the LiDAR paper (target IROS).** The final design is frozen and ran once on six test sets (KITTI
global localisation and loop closure, MulRan loop closure, across sessions and Sejong, NCLT) and two forest sets:
[docs/map_null.md](docs/map_null.md) section 13. Pass criteria: [docs/paper_criteria.md](docs/paper_criteria.md);
state against them: [docs/paper_status.md](docs/paper_status.md). Run time:
[docs/runtime_cuda.md](docs/runtime_cuda.md) (workstation), [docs/jetson_chain.md](docs/jetson_chain.md) (Jetson
Orin NX). Map size: [docs/scale_lookup.md](docs/scale_lookup.md),
[docs/synth_saturation.md](docs/synth_saturation.md). Side study since 2026-12-11: loop closure on LaMAria against
OKVIS2-X ([docs/lamaria_loop_closure.md](docs/lamaria_loop_closure.md)). Index of all documents and their state:
[docs/README.md](docs/README.md).

Closed work: the synthetic studies, the Boreas evaluation ([docs/boreas_plan.md](docs/boreas_plan.md); read it
before changing the Boreas set-up) and the demos of 2026-11-12 to 2026-12-01 (EuRoC, satellite and aerial images,
floor plans, Oxford Spires; [docs/demo_status.md](docs/demo_status.md)).
```

Proposed text for the log line under "Commands":

```markdown
- Implementation log until 2026-11-26 (deviations, `tuplehash` changes): [docs/boreas_log.md](docs/boreas_log.md).
  Later code changes are recorded in the study document that made them (index: [docs/README.md](docs/README.md)).
```

Stale statements in the top-level README.md (not changed here):

- Lines 5-8: "the current work is the real-data evaluation on Boreas" and the heading "Boreas evaluation (current
  work)".
- Line 33: "The runner applies one common ICP to a copy of every estimate and reports both." The common ICP is not
  run since 2026-11-18 (CLAUDE.md, rules).
- Line 114: heading "Forest surface benchmark (current evaluation)": the synthetic forest benchmark of 2026-11-10.
- The README does not name the final design, the six test sets or the run-time documents.

## References to files that do not exist

Method: every path that a document under `docs/`, `README.md` or `CLAUDE.md` names in a Markdown link, in backticks or
as plain text below `scripts/`, `configs/`, `src/`, `docs/`, `tests/`, `external/` or `data/` was checked against
`git ls-files` (paths with `*`, `{}`, `<>` or `$` skipped). Paths under `data/` are outside git; they count as missing
only if they are also not on disk in the main checkout. Paths inside third-party code (ImLPR, UniLGL, OKVIS2-X,
SegMap, Commerge `docs/GUIDE.md`) and package-relative names (`viz/plots.py`, `viz/play.py` =
`src/ellipse_recog/viz/`) are not counted.

| Document | Line | Path | Note |
|---|---|---|---|
| docs/forest_benchmark.md | 73 | `external/standalone/provenance.json` | no such folder under `external/` |
| docs/forest_benchmark.md | 136 | `external/standalone/provenance.json` | as above |
| docs/scale_cpu.md | 59 | `src/ellipse_recog/cpu/_build` | build output, not tracked (expected) |
| README.md | 89 | `data/benchmarks/qpi_final/figures/README.md` | not on disk |
| README.md | 122 | `data/benchmarks/forest/README.md` | not on disk |
| README.md | 140 | `data/benchmarks/spatial_compute/README.md` | not on disk |
| README.md | 142 | `data/benchmarks/spatial_scheduling/report.md` | not on disk |
| docs/qpi_benchmark.md | 3 | `data/benchmarks/qpi_final/figures/README.md` | not on disk |
| docs/qpi_benchmark.md | 4 | `data/benchmarks/qpi_final` | not on disk |
| docs/spatial_compute.md | 109 | `data/benchmarks/spatial_compute/report.md` | not on disk |
| docs/spatial_compute.md | 150 | `data/benchmarks/spatial_scheduling/report.md` | not on disk |

All other named scripts, configs and documents exist. The missing `data/benchmarks/` outputs belong to the early
synthetic phase (2026-11-10).
