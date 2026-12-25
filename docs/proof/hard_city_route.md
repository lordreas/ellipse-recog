# Hard out-of-map queries on the Road Trip city route (experiment M30)

Date: 2026-12-25. Evaluation only. The final design is frozen: no change under `src/`, no change of thresholds.

## Why

The city route (Glen Shields, map drive 2020-11-26-13-58, development area) holds 9 of the 10 single-scan false
answers of the two-test rule (9 of 10,066 queries more than 200 m from the map route; docs/final_design_f.md). The hard
out-of-map queries of docs/calibration.md section 2 covered the six car sets and five other Road Trip routes, but not
the city route.

## Terms

- **Query**: one LiDAR scan of a drive (5 m spacing), with the map route within 5 m of its true position.
- **Hard out-of-map query**: the query runs once on the full map; the method returns its 50 best hypotheses (the
  deployed run keeps 5). The evaluator then drops every hypothesis within 30 m of the true position and applies the
  deployed rule to the first 5 of the rest. So the query's own place is removed, and only other places of the same
  area remain. Any answer is then at least 30 m from the truth: a false answer.
- **Single scan** (`ours_uf`): one scan per query.
- **Accumulated query** (`ours_ufa`): the query scan joined with earlier scans of the same drive (one view every 10 m,
  back to 60 m), moved into the query frame by the stored odometry guess A (`odo_fix/A/rel_<drive>.npy`; no ground
  truth).
- **S, G**: -log10 of the tail probability of the count and of the lead, from the map statistics (the views of the
  map). **Two-test rule**: answer if S >= 3 and G >= 3 (eps = 1e-3).
- **O**: -log10 of the tail probability of the object count of the pick. **F**: Fisher combination of S and O.
  **Third test**: answer only if the two tests pass and F >= 3.7 (final design).
- **Direction**: same / opposite to the map drive (query heading against the nearest map keyframe, 90 deg limit).
- **Place**: single-linkage group of true positions with links shorter than 50 m.
- **Interval**: 95 % interval of the rate per 1,000 queries, counted by places (design effect = sum of squared place
  sizes over the number of false answers; exact binomial interval on the reduced counts). The method of
  `scripts/proof/crit_rate.py` (`tail_proof.cluster_ci`).

## Protocol

The same as docs/calibration.md section 2 (`scripts/calibration/hard.py`):

- Map: the deployed city-route map (`boreas_rt/maps/rt_glen_map`).
- Statistics A (the statistics of the full map as deployed). Single scan: the stored map views
  (`calibration/views/rt_final_20/boreas/rt_glen_map.npz`), object tail from the audit views
  (`fp_audit/obj/rt_glen_map_views.npz`), as `scripts/final_f/ff_hard.py`. Accumulated: the accumulated map views
  with object counts (`final_f/rt_stats/rt_glen_map_f3_accrw.npz`, window form), as `scripts/final_f/ff_rt.py`.
- Removal radius 30 m; first 5 remaining hypotheses; lead against hypotheses more than 5 m from the pick.
- Two query sets:
  1. **Sample of 1,000** (the stored plan `calibration/hard/plan.json`, key `rt_glen`, fixed seed 0; the protocol
     of the other Road Trip routes, 1,000 per route).
  2. **All queries** with the map route within 5 m: 24,311 (21,659 same direction, 2,652 opposite), 33 drives.
     The same construction without the sample; added because a run costs about 20 ms per query.
- Check: the deployed answer of the 50-list (first 5, nothing dropped) equals the stored deployed rows exactly for
  every query: single scan 24,311 of 24,311 against `calibration/rows/rt.parquet`, accumulated 24,311 of 24,311
  against `final_f/rt_acc/rt_glen_map__*.jsonl`. So the runs are the frozen design.

## Results

False answers k of n queries; rate per 1,000 with the interval by places.

### Sample of 1,000

| Row | Direction | n | two tests: k (places) | rate [interval] | + F: k (places) | rate [interval] |
|---|---|---|---|---|---|---|
| single | same | 882 | 0 | 0 [0, 4.2] | 0 | 0 [0, 4.2] |
| single | opposite | 118 | 0 | 0 [0, 30.8] | 0 | 0 [0, 30.8] |
| accumulated | same | 882 | 0 | 0 [0, 4.2] | 0 | 0 [0, 4.2] |
| accumulated | opposite | 118 | 0 | 0 [0, 30.8] | 0 | 0 [0, 30.8] |

Largest min(S, G): 2.0 (single), 2.4 (accumulated).

### All 24,311 queries

| Row | Direction | n | two tests: k (places) | rate [interval] | + F: k (places) | rate [interval] |
|---|---|---|---|---|---|---|
| single | same | 21,659 | 8 (5) | 0.37 [0.08, 1.05] | 3 (1) | 0.14 [0.004, 0.77] |
| single | opposite | 2,652 | 2 (1) | 0.75 [0.02, 4.19] | 0 | 0 [0, 1.39] |
| accumulated | same | 21,659 | 11 (6) | 0.51 [0.14, 1.28] | 6 (3) | 0.28 [0.03, 1.00] |
| accumulated | opposite | 2,652 | 0 | 0 [0, 1.39] | 0 | 0 [0, 1.39] |

F of every false answer of the two-test rule (answer to truth in m; "kept" = F >= 3.7, still a false answer):

| Row | Drive / scan stamp | Direction | Answer to truth (m) | Answer heading against query | S | G | O | F | + F |
|---|---|---|---|---|---|---|---|---|---|
| single | 2025-09-22-13-16 / 1758561891374512 | same | 36 | 0 deg | 6.64 | 6.94 | 0.41 | 5.81 | kept |
| single | 2025-01-08-11-22 / 1736353903523743 | same | 36 | 0 deg | 5.02 | 5.92 | 0.33 | 4.22 | kept |
| single | 2024-12-03-10-24 / 1733239995022522 | same | 36 | 0 deg | 4.70 | 6.34 | 0.22 | 3.82 | kept |
| single | 2025-01-08-10-59 / 1736352884175842 | opposite | 1,124 | 93 deg | 3.60 | 4.65 | 0.84 | 3.39 | refused |
| single | 2024-12-03-12-54 / 1733249233848144 | same | 46 | 179 deg | 4.01 | 3.58 | 0.36 | 3.33 | refused |
| single | 2025-02-15-16-33 / 1739655335416748 | opposite | 273 | 65 deg | 3.18 | 3.00 | 1.04 | 3.19 | refused |
| single | 2024-12-03-10-24 / 1733239995548950 | same | 36 | 1 deg | 3.50 | 3.75 | 0.36 | 2.87 | refused |
| single | 2025-02-22-12-01 / 1740244069488800 | same | 39 | 27 deg | 3.50 | 3.69 | 0.10 | 2.64 | refused |
| single | 2025-02-22-11-32 / 1740242620604248 | same | 1,905 | 45 deg | 3.35 | 4.52 | 0.17 | 2.56 | refused |
| single | 2024-12-10-12-56 / 1733854122376709 | same | 58 | 18 deg | 3.13 | 3.87 | 0.06 | 2.27 | refused |
| accumulated | 2024-12-03-12-54 / 1733249063672852 | same | 76 | 179 deg | 3.95 | 4.15 | 2.59 | 5.33 | kept |
| accumulated | 2025-01-08-11-22 / 1736353903523743 | same | 36 | 0 deg | 5.46 | 5.42 | 0.70 | 4.98 | kept |
| accumulated | 2024-12-03-12-54 / 1733248944957382 | same | 154 | 180 deg | 3.06 | 3.22 | 3.03 | 4.92 | kept |
| accumulated | 2025-01-08-10-59 / 1736352525910614 | same | 108 | 180 deg | 3.01 | 3.46 | 2.76 | 4.61 | kept |
| accumulated | 2025-09-22-13-16 / 1758561789684814 | same | 108 | 180 deg | 3.40 | 3.26 | 2.33 | 4.58 | kept |
| accumulated | 2025-02-15-17-19 / 1739658708756653 | same | 135 | 180 deg | 3.03 | 3.23 | 2.33 | 4.24 | kept |
| accumulated | 2025-09-22-13-16 / 1758561891374512 | same | 36 | 0 deg | 4.34 | 5.31 | 0.26 | 3.54 | refused |
| accumulated | 2025-01-08-10-59 / 1736352284214920 | same | 214 | 113 deg | 3.95 | 3.48 | 0.45 | 3.35 | refused |
| accumulated | 2024-12-05-14-25 / 1733427284002808 | same | 515 | 151 deg | 3.35 | 4.05 | 0.96 | 3.27 | refused |
| accumulated | 2024-12-03-10-24 / 1733239995022522 | same | 36 | 0 deg | 3.75 | 5.00 | 0.17 | 2.92 | refused |
| accumulated | 2024-12-03-12-54 / 1733249233848144 | same | 46 | 179 deg | 3.09 | 3.00 | 0.08 | 2.25 | refused |

Where the kept false answers are:

- Single scan, 3 kept, 1 place (true position near x -785, y 2010 of the map frame, three drives): the answer is
  36 m along the same road with the same heading, just past the 30 m hole. The same kind as the 7 stored hard false
  answers (31-45 m, docs/final_design_f.md): the map landmarks around the removed place stay in the map and support
  a pose just outside the hole. F does not see these (O 0.2-0.4; F carried by S).
- Accumulated, 6 kept, 3 places: 1 is the 36 m place above. The other 5 lie on one road segment of about 150 m
  (true positions x -985 to -1045, y 1750 to 1865; four drives): the answer is 76-154 m away on the same road with
  the reversed heading (179-180 deg). Here the object count agrees as well (O 2.3-3.0), so F passes. The accumulated
  window (60 m) is longer than the hole (30 m): part of the joined query lies on in-map places outside the hole, so
  the hard construction is less of a true out-of-map query for the accumulated row than for the single scan. Not
  checked on a map rebuilt without the place.

## Comparison with the stored hard lines (two tests / + F at 1e-3, single scan)

| Line | Direction | n | two tests: k (places), rate [interval] | + F: k (places), rate [interval] | F of the false answers |
|---|---|---|---|---|---|
| City route, sample of 1,000 (this document) | same / opposite | 882 / 118 | 0, 0 [0, 4.2] / 0, 0 [0, 30.8] | 0 / 0 | - |
| City route, all (this document) | same | 21,659 | 8 (5), 0.37 [0.08, 1.05] | 3 (1), 0.14 [0.004, 0.77] | table above |
| City route, all (this document) | opposite | 2,652 | 2 (1), 0.75 [0.02, 4.19] | 0, 0 [0, 1.39] | table above |
| Hard Road Trip, five other routes (stored) | same | 4,824 | 1 (1), 0.21 [0.005, 1.15] | 1 (1), 0.21 [0.005, 1.15] | 6.53 |
| Hard Road Trip, five other routes (stored) | opposite | 176 | 0, 0 [0, 20.7] | 0, 0 [0, 20.7] | - |
| Hard car, six sets (stored; no direction split) | - | 12,000 | 6 (3), 0.50 [0.09, 1.58] | 5 (2), 0.42 [0.05, 1.54] | 2.30, 3.76, 4.04, 4.24, 4.33, 6.12 |

No stored hard line exists for the accumulated query; the city route accumulated line (all queries: 0.28 [0.03, 1.00]
per 1,000 same direction with F, 0 of 2,652 opposite) is the first one.

## What it shows

- The sample of 1,000 (the protocol of the other routes) gives 0 false answers in both rows and both directions; its
  intervals are wide (upper bound 4.2 per 1,000 same direction, 30.8 opposite).
- On all 24,311 queries, the city route is at the level of the stored hard lines: single scan with F 0.14 per 1,000
  (same direction) against 0.21 (hard Road Trip) and 0.42 (hard car), all intervals overlap and lie at or below
  1 to 1.6 per 1,000. The city route is not worse than the other areas under the hard construction, although it
  holds 9 of the 10 single-scan false answers of the beyond-200 m line.
- F removes 7 of 10 single-scan and 5 of 11 accumulated false answers. The kept ones are poses just past the hole
  (single scan and accumulated) and, for the accumulated row only, reversed poses 76-154 m along one road segment
  with object agreement.

## Not done

- No check on maps rebuilt without the place (docs/calibration.md does it for 115 hard queries of the other sets);
  the reversed accumulated answers may come from the 60 m window reaching outside the 30 m hole.
- Statistics B (map statistics measured again without the hole) and the rank form are not computed.
- No dense check of the false answers.

## Files

- `scripts/proof/hard_city.py` (runs and table), `scripts/proof/hard_city.sh` (chain: shared GPU jobs of 6 drives).
- Rows: `/media/leonard/T9/ellipse-recog/hard_city/{single,acc,single_all,acc_all}/<drive>.jsonl` (50 hypotheses
  with count, position, yaw, votes and object count per query).
- Table: `data/work/demos/proof/hard_city/table.json`.
