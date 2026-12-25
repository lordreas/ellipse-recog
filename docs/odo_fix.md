# Odometry of the accumulated query on the Road Trip (2026-12-24)

Question: why are 12 % of the accumulated-query windows on the Road Trip wrong ([fp_audit.md](fp_audit.md) section
10.1), and which change of the scan-to-scan odometry repairs them? The engine, the map, the map statistics and the
decision rule stay frozen; only the odometry that places the window scans changes. Nothing in `src/` changed; the
repair is in `scripts/odo_fix/` until the user decides.

Status: cause found (item 1); repair chosen on development data and frozen
(`data/work/demos/odo_fix/choice.json`, 2026-12-24); one run on the locked routes (section 5).

## 1. Terms

- **Accumulated query** (`ours_ufa`): the query scan plus one earlier scan every 10 m of odometry path back to 60 m,
  placed into the query frame by scan-to-scan GICP odometry (no ground truth).
- **Window**: these scans. **View offset**: for an earlier scan of the window, the distance between its position
  relative to the query scan by the odometry and by the ground truth. **Bad window**: a view offset above 2 m.
- **Reference time** of a scan: the time to which the loader moves (de-skews) the scan points. For the Road Trip it
  is the time stamp of the paired camera image (`Sequence.deskewed_scan`), because the ground truth is the camera
  pose at that time.
- **Found / near / wrong**: answer within 2 m and 5 deg of the truth / within 15 m / more than 15 m. **No answer**:
  the decision rule refused.
- **Development data**: Road Trip short road (all 9 query drives) and city route (the 4 query drives with the most
  bad windows: 2024-12-03-13-13, 2024-12-10-12-07, 2024-12-10-12-38, 2024-12-10-12-56), KITTI 09, NCLT 2012-05-26.
  **Locked routes**: loop 2024-12-04, farm, freeway.

## 2. Where the scans "go missing": nowhere; the reference time jumps

Measured on all routes (`scripts/odo_fix/timing.py`; table in `data/work/demos/odo_fix/timing.txt`):

- The LiDAR runs at a period of 103.7 ms, the camera at 100.0 ms (the map drive of the city route, from 2020: 50 ms).
  The loader pairs each scan with the nearest camera image and moves the scan to that image time.
- Because the two periods differ, the offset camera minus LiDAR drifts by 3.7 ms per scan and wraps every 27 scans.
  At the wrap, the reference time steps by 200 ms instead of 100 ms. Loop 2024-12-04, drive 11-56, scan 3746: LiDAR
  step 103.6 ms, camera minus LiDAR -49.7 ms before and +46.7 ms after, reference step 200 ms. Per drive: 128-2,680
  steps of 200 ms (4-7 % of the steps; the 2025-08-06 loop has more because of camera gaps).
- No scan is missing at scan 3747: the scan file, its LiDAR stamp and its pose row are there; the LiDAR stamps are
  regular. The per-point times inside the scan file span -51.8 to +51.8 ms around the file stamp (the stamp is the
  middle of the sweep). The truth poses of `lidar_poses.csv` at the LiDAR stamps step regularly (3.18 m).
- What the loader leaves out: scans without a camera image within 60 ms (needed for the truth): 2-19 per drive on
  most drives, 348 and 559 on two 2025-08-06 drives. These are real time gaps in the frame list (LiDAR steps above
  150 ms). No scan file is absent in our download (checked against the pose rows on three drives).
- So our code does not drop scans or read wrong stamps. The odometry uses no time at all: its initial guess is the
  previous step. The true time of each scan, the reference time, exists (the paired camera stamp) and shows the
  200 ms steps.
- Wider reach: the convention is consistent for the evaluation (scan and truth share the camera time). Any step
  that assumes a constant time between scans (the odometry guess here) breaks at every wrap. The single-scan query
  is not affected.

## 3. The failure

- The GICP of the stored odometry starts from the previous step. Along a road with little structure across it, the
  GICP stays near its start. At a 200 ms step after a 100 ms step it keeps the short step: the odometry is short by
  one step (11,145 of the 12,178 bad windows of all routes). After a 200 ms step it keeps the long step for the
  next scans: the odometry is too long (1,033 windows, among them the two false answers on loop 2024-12-04).
- In a tunnel of the short road (drive 2024-12-04-14-34, scans 870-1100) a second failure: the GICP pulls to zero
  motion even when started at the true step, because the scan pattern on the walls and the ground moves with the
  sensor (fit 0.97 at zero motion against 0.96 at the true motion).

## 4. Candidates (development data)

Variants (`scripts/odo_fix/odo.py`; all variants of a drive in one pass, each scan read once):

- **A**: the initial guess is the last step with a time step above zero, scaled (rotation vector and translation)
  by the ratio of the reference-time steps (now / before). No ground truth: the reference times are sensor data.
- **B**: when the GICP result differs from the guess by more than 0.5 m, run GICP again from zero motion and from
  the last step that agreed with its guess; keep the result with the most inliers.
- **C**: along the weakest translation direction of the GICP information matrix, if it is weak (smallest / largest
  eigenvalue of the translation block below a limit), take the motion of the last well-held step.
- **G**: register only the points higher than 1 m below the sensor (no ground).

Probe of the two failures (per-scan step error against the truth, evaluator side):

| Stretch | stored guess | A | B | C (limit 0.01) | ABC |
|---|---|---|---|---|---|
| loop 2024-12-04, drive 11-56, scans 3700-3780: sum of step errors (m) | 16.5 | 0.4 | 16.5 | 16.5 | 0.4 |
| short road, drive 14-34, all scans: sum of step errors (m) | - | 104.5 | - | 100.7 (limit 0.005) to 169.2 (limit 0.05) | - |

In the tunnel no variant holds: G gives the same stall; C with the speed of the last well-held step goes stale,
because the tunnel is long (230 scans) and the vehicle slows from 1.8 to 1.1 m per scan.

Bad windows, city route (4 drives, 6,279 windows) and short road drive 14-34 (305 windows):

| Variant | city route | short road 14-34 |
|---|---|---|
| stored | 347 | 114 |
| stored guess, run again | 250 | 112 |
| A | 100 | 31 |
| B | 220 | 114 |
| C (0.01) | 250 | 114 |
| ABC | 100 | 51 |

KITTI 09 (regular scan times; 157 windows): 0 bad windows with the stored guess and with A. NCLT 2012-05-26 (first
4,000 scans, 384 windows): 134 bad windows with both (A equals the stored guess where the scan times are regular;
the NCLT failure has another cause, not studied here).

Erratum (2026-12-25, design_changes_review.md finding 10): the reason given here and in
`data/work/demos/odo_fix/choice.json` ("regular scan times: A equals the stored guess") is false for NCLT. Its scan
times are not regular: 2012-05-26 has 34 steps of 400 ms among steps of 200 ms (ratio of consecutive steps 0.50-2.00);
2012-08-20 has 3 gaps above 1 s. The count 134 to 134 of 384 is right (`odo_fix/car_check.jsonl`), so A does not change
the bad windows of this sample, but not because the guesses are equal. 35 % bad windows on NCLT with either guess is a
result of its own. choice.json is frozen and not edited. The comparisons "stored against A" also change the
neighbours (10 to 20; section 9.5).

Choice: **A alone**. B and C add nothing on top of A or make it worse; G gives nothing.

### 4.1 Variant A on the development routes

Bad windows (all accumulated queries of the drives; `report.py windows`):

| Set | Direction | windows | bad, stored | bad, A | median path error, stored / A (m) |
|---|---|---|---|---|---|
| rt_short | same | 1343 | 461 (34.3 %) | 147 (10.9 %) | 0.28 / 0.10 |
| rt_short | opposite | 1545 | 495 (32.0 %) | 73 (4.7 %) | 0.36 / 0.13 |
| rt_short | all | 2888 | 956 (33.1 %) | 220 (7.6 %) | 0.33 / 0.11 |
| rt_glen | same | 4195 | 221 (5.3 %) | 43 (1.0 %) | 0.07 / 0.06 |
| rt_glen | opposite | 2084 | 126 (6.0 %) | 57 (2.7 %) | 0.06 / 0.06 |
| rt_glen | all | 6279 | 347 (5.5 %) | 100 (1.6 %) | 0.07 / 0.06 |

Accumulated query run again with the A windows (frozen engine, map and rule), against the stored row on the same
queries (`report.py acc`):

Short road, all queries: 2888 queries
| Direction | stored: found / near / wrong / no answer | A: found / near / wrong / no answer |
|---|---|---|
| same | 785 / 5 / 0 / 553 | 800 / 5 / 0 / 538 |
| opposite | 647 / 0 / 0 / 898 | 665 / 0 / 0 / 880 |
| all | 1432 / 5 / 0 / 1451 | 1465 / 5 / 0 / 1418 |


City route, fixed-seed sample of 500 per drive: 2000 queries
| Direction | stored: found / near / wrong / no answer | A: found / near / wrong / no answer |
|---|---|---|
| same | 341 / 0 / 3 / 962 | 340 / 0 / 4 / 962 |
| opposite | 36 / 0 / 0 / 658 | 36 / 0 / 0 / 658 |
| all | 377 / 0 / 3 / 1620 | 376 / 0 / 4 / 1620 |

City route, the queries with a bad stored window: 347 queries
| Direction | stored: found / near / wrong / no answer | A: found / near / wrong / no answer |
|---|---|---|
| same | 18 / 1 / 0 / 202 | 18 / 1 / 0 / 202 |
| opposite | 5 / 0 / 0 / 121 | 5 / 0 / 0 / 121 |
| all | 23 / 1 / 0 / 323 | 23 / 1 / 0 / 323 |

- Short road: found 1,432 to 1,465 (+2.3 %), near and wrong unchanged. The remaining bad windows are the tunnel.
- City route: the outcome of the queries with a bad stored window does not change (most are far from the map and get
  no answer either way). In the sample one more wrong answer (drive 2024-12-10-12-07, 2,854 m from the true place, a
  query far from the map, like the 3 wrong answers it shares with the stored row).

## 5. Locked routes (one run, after the choice)

Choice frozen 2026-12-24 before any locked count was read (`choice.json`). Variant A on all drives of the three
routes (`scripts/odo_fix/locked_chain.sh`). Loop 2024-12-04: every accumulated query run again. Farm and freeway:
every query with a bad stored window, plus a fixed-seed sample of 400 queries per drive; the whole-route counts are
an estimate (stored counts, plus the measured change on the bad-window queries, plus the change on the sample of
the other queries scaled to their number). Direction: same or opposite to the map drive (loop 2024-12-04 and farm
have 1 and 24 opposite-direction queries; their rows are left out of the window table).

Bad windows (all accumulated queries):

| Set | Direction | windows | bad, stored | bad, A | median path error, stored / A (m) |
|---|---|---|---|---|---|
| rt_l1204 | same | 7626 | 2248 (29.5 %) | 58 (0.8 %) | 0.11 / 0.04 |
| rt_l1204 | all | 7627 | 2248 (29.5 %) | 58 (0.8 %) | 0.11 / 0.04 |
| rt_farm | same | 17261 | 3884 (22.5 %) | 2038 (11.8 %) | 0.31 / 0.19 |
| rt_farm | all | 17285 | 3884 (22.5 %) | 2038 (11.8 %) | 0.31 / 0.19 |
| rt_freeway | same | 9466 | 2157 (22.8 %) | 340 (3.6 %) | 0.11 / 0.08 |
| rt_freeway | opposite | 9430 | 1711 (18.1 %) | 112 (1.2 %) | 0.11 / 0.10 |
| rt_freeway | all | 18896 | 3868 (20.5 %) | 452 (2.4 %) | 0.11 / 0.09 |

Loop 2024-12-04, all queries:

7,627 queries
| Direction | stored: found / near / wrong / no answer | A: found / near / wrong / no answer |
|---|---|---|
| same | 4732 / 328 / 2 / 2564 | 5141 / 26 / 0 / 2459 |
| opposite | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 |
| all | 4733 / 328 / 2 / 2564 | 5142 / 26 / 0 / 2459 |

- The two false answers of the stored row (rows 19-20 of fp_audit.md) are found answers with A. Near answers 328
  to 26, found 4,733 to 5,142 (+8.6 %), no false answer.

Farm and freeway, measured parts:

Farm, queries with a bad stored window: 3884 queries
| Direction | stored: found / near / wrong / no answer | A: found / near / wrong / no answer |
|---|---|---|
| same | 1684 / 70 / 0 / 2130 | 2265 / 28 / 0 / 1591 |
| all | 1684 / 70 / 0 / 2130 | 2265 / 28 / 0 / 1591 |

Farm, sample: 3600 queries
| Direction | stored: found / near / wrong / no answer | A: found / near / wrong / no answer |
|---|---|---|
| same | 2713 / 15 / 0 / 868 | 2916 / 7 / 0 / 673 |
| opposite | 4 / 0 / 0 / 0 | 4 / 0 / 0 / 0 |
| all | 2717 / 15 / 0 / 868 | 2920 / 7 / 0 / 673 |

Freeway, queries with a bad stored window: 3868 queries
| Direction | stored: found / near / wrong / no answer | A: found / near / wrong / no answer |
|---|---|---|
| same | 1567 / 514 / 0 / 76 | 2074 / 34 / 0 / 49 |
| opposite | 131 / 22 / 0 / 1558 | 354 / 4 / 0 / 1353 |
| all | 1698 / 536 / 0 / 1634 | 2428 / 38 / 0 / 1402 |

Freeway, sample: 800 queries
| Direction | stored: found / near / wrong / no answer | A: found / near / wrong / no answer |
|---|---|---|
| same | 386 / 13 / 0 / 3 | 396 / 3 / 0 / 3 |
| opposite | 150 / 1 / 0 / 247 | 162 / 0 / 0 / 236 |
| all | 536 / 14 / 0 / 250 | 558 / 3 / 0 / 239 |

Farm and freeway, whole route (estimate):

farm: whole route, stored against A (estimate)
| Direction | queries | stored: found / near / wrong / no answer | A: found / near / wrong / no answer (estimate) |
|---|---|---|---|
| same | 17261 | 12996 / 70 / 0 / 4195 | 13935 / 28 / 0 / 3298 |
| opposite | 24 | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 |
| all | 17285 | 13020 / 70 / 0 / 4195 | 13959 / 28 / 0 / 3298 |

freeway: whole route, stored against A (estimate)
| Direction | queries | stored: found / near / wrong / no answer | A: found / near / wrong / no answer (estimate) |
|---|---|---|---|
| same | 9466 | 8843 / 518 / 0 / 105 | 9350 / 38 / 0 / 78 |
| opposite | 9430 | 3631 / 23 / 0 / 5776 | 3994 / 5 / 0 / 5431 |
| all | 18896 | 12474 / 541 / 0 / 5881 | 13341 / 43 / 0 / 5512 |

- Farm: found about +7 % (13,020 to about 13,960), near 70 to 28, no false answer.
- Freeway: same direction found 8,843 to about 9,350 (near 518 to 38); opposite direction 3,631 to about 3,994; no
  false answer.
- Not run: the loops of 2025-07-18 and 2025-08-06 (their near answers have good windows, fp_audit.md section 10.1),
  the city route beyond the 4 development drives, the whole farm and freeway (estimate above), the single-scan
  query (not affected).

## 6. Run time

- Odometry: one GICP per scan as before; 105 ms per scan with 3 threads (reading, de-skewing and preprocessing
  included); A adds a scaling of the guess (no measurable time).
- Accumulated query: 0.12 s per query on the shared GPU, as before (the engine did not change).

## 7. What stays

- Bad windows left: farm 11.8 % (1,876 stay bad, 162 new), short road 7.6 % (the tunnel), freeway 2.4 %, city route
  1.6 %, loop 2024-12-04 0.8 %. The farm stretches were not studied; the tunnel needs a motion source other than
  the scans (wheel or inertial data), or a registration that ignores the scan pattern that moves with the sensor.
- One more false answer on the city route sample (a query 2,854 m from the true place); the accumulated row still
  has the false answers of fp_audit.md that come from the decision rule.
- The repair lives in `scripts/odo_fix/odo.py`; the stored rows and `boreas_rt.md` are not updated. To adopt it, the
  odometry of all Road Trip drives must be run again (about 105 ms per scan with 3 threads) and the accumulated rows
  with it.

## 8. Commands

```bash
env -u PYTHONPATH uv run python scripts/odo_fix/timing.py                 # section 2
scripts/odo_fix/dev_odo.sh; scripts/odo_fix/dev_chain.sh                   # section 4 (development)
scripts/odo_fix/locked_chain.sh                                            # section 5 (locked, after the choice)
env -u PYTHONPATH uv run python scripts/odo_fix/report.py windows rt_short rt_glen
env -u PYTHONPATH uv run python scripts/odo_fix/report.py acc short
```
Odometry files and evaluation tables: `/media/leonard/T9/ellipse-recog/odo_fix/`.

## 9. Adoption (2026-12-25)

### 9.1 Odometry with repair A on the Road Trip

Variant A (`scripts/odo_fix/odo.py`, unchanged; frozen choice of section 4) for every query drive of the
accumulated run (`rt_night.routes()`) that did not have it: `scripts/odo_fix/adopt_chain.sh`, 8 processes with one
GICP thread each, 326 ms per scan on the shared machine (37 drives, 353,253 scans). Map drives get no odometry (the
accumulated run uses the query drives only; the stored odometry has none either).

| Route | query drives | with A (.DONE) | scans | missing |
|---|---|---|---|---|
| Short road | 9 | 9 | 17,410 | - |
| Loop 2024-12-04 | 4 | 4 | 23,162 | - |
| Farm (control drives included) | 9 | 9 | 88,928 | - |
| Loop 2025-07-18 | 4 | 4 | 43,555 | - |
| Loop 2025-08-06 | 6 | 4 | 91,340 | 2025-08-06-11-32, 2025-08-06-12-20 |
| Glen Shields | 33 | 33 | 253,307 | - |
| Freeway | 2 | 2 | 62,966 | - |
| all | 67 | 65 | 580,668 | |

- Missing: the two drives of loop 2025-08-06 that are on the NAS only. The NAS read did not fail, but was slow
  (about 1.5 s per scan against 0.3 s from the T9); both runs were stopped at 07:40 at scans 9,000 of 30,069 and
  8,000 of 26,175 (they would have needed about 9 more hours). Listed in `adopt_failed.txt`. To finish: copy the
  two drives to the T9 or run `adopt_chain.sh` again (it skips drives with a marker).
- Files: `/media/leonard/T9/ellipse-recog/odo_fix/A/rel_<drive>.npy`, complete when `rel_<drive>.npy.DONE`
  exists; how to load them: `/media/leonard/T9/ellipse-recog/odo_fix/README_A.txt` (same format and indexing as the
  stored `rt_night.odo_file_stored(<drive>)`). Logs: `adopt_chain.log`, `adopt_logs/`.
- Not run: the accumulated rows with these windows (the stored rows of `boreas_rt.md` keep the old odometry).

### 9.2 Branch `next/boreas-night` on `devel`

`rt_night.py` and `rt_night.sh` are on `devel` (rebased, no conflict; docs/cleanup_plan.md section 6). The scripts
that import `rt_night.py` take it from `scripts/boreas/`, else from the old worktree.

### 9.3 Repair A in the code of the accumulated query

- `scripts/lidar_benchmarks/lc.py`: `scale_motion(T, k)` and `StepGuess(times)`: the initial guess of each GICP step
  is the last step with a time step above 1 ms, scaled (rotation vector and translation) by the ratio of the
  reference-time steps; identity at the start and after a gap; `times=None` gives the old guess (previous step).
  `ref_times(D, seq)` (loader's `ref_times`, else `times`), `boreas_ref_times(S, stamps)` (paired camera stamps).
- Default (`repair=True`) in `lc.odometry` (file `rel_a.npy`), `xs.odometry_at` (`rel_a.npz`), `farm_run.odometry`
  (`rel_a_<key>.npy`) and `rt_night.py odo` (environment `RT_NIGHT_ODO=A`, default; `stored` for the old guess).
  New file names, so that no cache mixes the two guesses; `repair=False` reads and writes the old files.
  `rt_night.odo_file(q)` gives the A file, `odo_file_stored(q)` the stored one. `rt_night.py odo` with A
  preprocesses each scan once (20 neighbours) as `odo.py`: on 300 scans of drive 2024-12-04-11-56 it gives the A
  file of section 5 to 9e-15 m.
- Not changed: `scripts/outram_protocol/run.py` (own copy that reuses stored steps), `scripts/runtime/chain.py` and
  `scripts/jetson/` (read the stored `rel.npz`).
- Unit test: `tests/test_odo_guess.py` (scaling, 200 ms and zero time steps, reset, old guess).

### 9.5 One implementation of repair A (2026-12-25, review finding 4)

- The review (docs/proof/design_changes_review.md finding 4) found two numerical forms under the name "repair A":
  the 65 stored Road Trip A files (`odo.py`, `rt_night.py odo`: each scan preprocessed once, covariances from 20
  neighbours) and `lc.odometry`, `xs.odometry_at`, `farm_run.odometry` (array call of small_gicp: 10 neighbours);
  up to 3.9 mm per step apart on 300 scans.
- Now one implementation, `lc.odo_prep`, `lc.odo_align`, `lc.odo_chain` (constants `ODO_DS 0.25`,
  `ODO_NEIGHBORS 20`, `ODO_MAXC 1.0`, `ODO_ITERS 30`), used by all five callers (`odo.py` through `gicp`,
  `odo_prep`, `scale`, `ref_times`). Repair A = the settings of the stored A files. `repair=False` keeps the array
  call (10 neighbours, previous step) so that the stored files `rel.*` can be reproduced.
- Test: `tests/test_odo_guess.py::test_odo_chain_reproduces_a_stored_a_file`: `lc.odo_chain` on the first 300 scans
  of drive 2024-12-04-11-56 gives the stored A file (difference below 1e-9; skipped without the T9).
- `lc.ref_times` has no fall-back any more (finding 6): a loader states its reference time (`ref_times`; KITTI,
  MulRan, NCLT in `data.py`: the scan time). `boreas_ref_times` raises for a stamp outside the LiDAR table or
  without a paired image. Its camera stamps come from `applanix/camera_poses.csv` (stamp column only, no pose).
- Large time ratios: no limit on the ratio was added (it would be a new rule after the freeze). `lc.time_ratio_count`
  counts the steps with a time ratio above 3 or below 1/3; every new odometry file of `lc.odometry` and
  `xs.odometry_at` writes the count into its json (`time_ratio`).
- `odo.py run --n N` / `--start S` writes `rel_<drive>_n<N>[_s<S>].npy`, never the name of the full file (finding 5).
- The odometry is an explicit choice of each run (finding 3): `--odo stored|A` (`lc.select_odo`, `lc.odo_path`) in
  `lc.py`, `xs.py`, `same_data_cloud.py` (through its callers), `run_unilgl.py`, `run_mc.py`, `run_segmap.py`,
  `baselines_same/same.py`, `runtime/chain.py`; `scripts/final_f/ff.py` (`--odo` required). `lc.odometry` and
  `xs.odometry_at` without `repair` take the chosen odometry and raise when none was chosen. Rows of ours (lc.py,
  xs.py, ff.py) and of the baselines (`make_row`) carry the field `odo`; the meta files of the baselines also hold the
  odometry path.
- Stored baseline rows and their odometry: every stored "same data in" row of the car sets (UniLGL j10, SegMap j10,
  MapClosures same, `baselines_same`, the run-time chain) read `rel.npy` / `rel.npz`, the stored odometry: no `rel_a`
  file existed under `data/work/demos/lidar_benchmarks` before 2026-12-25 14:00. Road Trip: `mapclosures/rt_acc.py`
  reads `rt_night.odo_file`, the A file since 2026-12-25 13:16 (rows written before used the stored odometry);
  `scripts/boreas/rt_baselines_same/` (another session, not in git) chooses its file itself. No baseline was run again.

What "stored against A" compares. The stored odometry used the array call (10 neighbours) and the previous step as
guess; the A files use 20 neighbours and the scaled guess. So every comparison "stored against A" in sections 4-5
changes two things. The review measured the split on the 5 drives that also have the variant `rerun` (20
neighbours, old guess): steps that differ by more than 0.5 m

| Drives | stored against A | stored against rerun (neighbours only) | rerun against A (guess only) |
|---|---|---|---|
| 5 drives with `rerun` | 381 | 57 | 339 |
| short road drive | 276 | 6 | 273 |
| city route drive 2024-12-10-12-38 | 24 | 17 | 7 |

On the short road almost all of the change comes from the guess; on that city drive most of it from the neighbours.

### 9.4 Identity check on regular scan times

Not finished. `scripts/odo_fix/identity_check.py` computes the odometry of a sequence with the new guess and with
the old guess (same code, same machine) and gives the largest difference. Planned on KITTI 13 and NCLT 2012-05-26;
it was chained after the adoption run and did not start before the deadline; a short run (first 400 scans) was
started at 07:41, but the scans are read from the NAS at a few per second. Expected: not bit for bit, because the
scan times are not exactly regular (ratio of consecutive time steps 0.87-1.09 on KITTI 13, 0.50-2.00 on NCLT
2012-05-26 with 1.5 % exactly 1; MulRan Riverside01 0.86-1.12), so the guess differs slightly from the previous
step at almost every scan. Section 4 measured the effect on the windows: KITTI 09 0 to 0 bad windows of 157, NCLT
2012-05-26 134 to 134 of 384.
