# Review of two changes to the final design: third test F and odometry repair A (2026-12-25)

Reviewed: (A) commit 02f6ed6d (third decision test F); (B) commits 14447c72 and 18340ff6 on `devel` (repair A of the
odometry guess; read first as bbb54bfd and b7943461 on `integrate/boreas-night`: the code is the same, checked with
`git diff b7943461 18340ff6 -- scripts tests src`). Nothing in `src/` or `scripts/` was changed by this review. No
GPU job was run. Checks ran with at most 2 threads and low priority; their scripts are in the session scratchpad and
are not kept; the commands are given so that each check can be repeated.

Terms. **S, G**: -log10 of the tail probability of the count and of the lead under the map-only statistics.
**o**: the count restricted to the query objects (landmark type 0). **O**: -log10 of its tail probability.
**F** = -log10[q (1 - ln q)], q = 10^-(S+O). **Rule with F**: answer if S >= 3, G >= 3 and F >= 3.7. **Repair A**:
the first guess of each scan-to-scan GICP step is the last step scaled by the ratio of the reference-time steps.
**Stored odometry**: the odometry files made before repair A. **Found**: answer within 2 m and 5 deg of the truth.

## Summary

| # | Severity | Change | Finding |
|---|---|---|---|
| 1 | defect that changes results | A | The stored row "KITTI global localisation, single scan, with F" is wrong: it uses the object counts of the accumulated query. Stored: 2,409 found (2.31 % lost). Correct: 2,465 found (0.04 % lost) |
| 2 | defect that can change results | A | A query without an object count gets O = 0 and is refused; a map without a statistics file gets F = 0 and all its answers are refused. Both are silent and are counted as "removed by F" |
| 3 | defect that can change results | B | After the default change, ours accumulates with repair A, the "same data in" baselines and the run-time chain read the stored odometry. No stored car-set row uses A yet; the next run mixes them |
| 4 | defect that can change results | B | Two numerically different forms carry the name "repair A": 20 neighbours (Road Trip files) and 10 neighbours (`lc.odometry`, `xs.odometry_at`, `farm_run.odometry`). They differ by up to 3.9 mm per step |
| 5 | defect that can change results | B | `odo.py run DRIVE --n N` overwrites the full A file with N scans; `adopt_chain.sh` then marks any existing file complete; the accumulated run drops the queries beyond N without a message |
| 6 | defect that can change results | B | `lc.ref_times` falls back to `D.times`. For a Boreas loader with `times` (LiDAR stamps) this is not the reference time: the repair is silently off and the file is still named `rel_a` |
| 7 | validity | A | The level 3.7 is "largest development false answer + 0.3": 16 of 16 removed on development data holds by construction. On data not used for the choice F removes 1 of 4 false answers and one stays by 0.03. F is a fixed third threshold, not a rate |
| 8 | validity | A | Section 17 of map_null.md states that S and O are nearly independent and that F = 3 is a chance of 1e-3. Both are refuted by tail_diagnostics.md 7.5 |
| 9 | validity | B | "29.5 % to 0.8 %" is measured on the route on which the cause was diagnosed; and the comparison "stored against A" changes two things (guess and 10 to 20 neighbours) |
| 10 | validity | B | choice.json: "NCLT: regular scan times, A equals the stored guess" is false (34 steps of 400 ms in 2012-05-26); the identity check of section 9.4 did not finish |
| 11 | test gap | A | 6 of 13 mutants of the F code pass the tests; `object_excess` and the GPU output `c3_obj` have no test |
| 12 | test gap | B | The tests cover `StepGuess` only; no test of the four callers, of `ref_times`, of `boreas_ref_times`, of negative or large time steps |
| 13 | documentation | A | `docs/final_design_f.md` is linked from three documents and does not exist; `decide_f` is called by no runner or evaluator (only `scripts/final_f/`) |
| 14 | documentation | A | `ff.py` replaces the pose check of `map_null.raw_fn` for the KITTI global maps; the reason is only in a docstring |
| 15 | nit | A, B | Dead code, a second GPU download, `fisher(inf, 0)` = NaN, three copies of the scaling rule |

Confirmed as correct: section "Confirmed as correct" at the end.

## Findings

### 1. The stored single-scan row of KITTI global localisation with F uses accumulated object counts (changes results)

- Where: `data/work/demos/final_f/rows/kgl_ours_uf3.parquet` (07:46), `tables/car.json` entry `kgl/ours_uf`;
  made by `scripts/final_f/ff_table.py:60-71`.
- What: `ff.py queries --bench kgl --method ours_uf` failed in the chain (`logs/chain_fixed.log` line 78:
  `ValueError: No objects to concatenate`), so `q/kgl_ours_uf.jsonl` did not exist when the table was made. The row
  was made anyway. Its object count o equals the o of the accumulated row at the same frame for all 2,392 queries
  that both rows answered; the 74 single-scan answers that the accumulated row did not answer have no o, get O = 0
  and 57 of them are refused. `car.json` shows it: `rerun 2392, s_equal 0, no_object_count 74`.
- Effect: stored "2,466 to 2,409 found, 2.31 % lost". The correct re-run exists since 09:24
  (`q/kgl_ours_uf.jsonl`, 2,466 rows, every s equal to the stored s). With it: **2,466 to 2,465 found, 0.04 %
  lost, 0 queries without o**. `ff_table.py car --sets kgl` was not run again; `car.md` holds only the MulRan rows.
- No committed document cites 2,409 yet. `docs/final_design_f.md` must take the corrected row.
- Verified: compared o of `kgl_ours_uf3.parquet` and `kgl_ours_ufa3.parquet` (2,392 of 2,392 equal, s different);
  then `ff_table.car_set('kgl', 'ours_uf')` in memory with the new file.

### 2. Missing object count or missing statistics give a silent refusal (can change results)

- `src/ellipse_recog/core/map_statistics.py:136`: a NaN o becomes O = 0. Then F = S - log10(1 + S ln 10): the
  query is refused unless S >= 4.78. This is the mechanism of finding 1.
- `scripts/final_f/ff_table.py:80-86`: a map key without a file of mode f3 (`keys_missing`), or with fewer views
  than the minimum, keeps S3 = G3 = F = 0; line 98 then refuses every answer on that map. False answers refused
  this way are listed under `removed_wrong`, the same list as the answers removed by F.
- `ff_table.py:60`: no check that the re-run file belongs to the row (finding 1), and `s_equal < answered` is
  written to the json only; nothing stops the table.
- Scenario: a block map whose map-only step failed. Its found answers count as "lost by F", its false answers as
  "removed by F". Current files: `keys_missing` is empty and `no_object_count` is 0 for all rows except finding 1.
- Old map-only files (without `obj`): `view_statistics` (line 57) fills NaN without a message; `tail_model` of
  the empty sample then raises `IndexError`. So an old file gives an error, not a wrong number. A group of block
  maps in which only some files have `obj` gives P_o from that part of the views, without a message
  (`ff_table.py:88`).
- A map without objects: all o_view are 0, P_o(0) = 1, O = 0: the map answers only above S = 4.78. Not documented.
- Verified: small test of `view_statistics`, `tail_model`, `decide_f` on synthetic input
  (`env -u PYTHONPATH .venv/bin/python` with the calls named above).

### 3. Ours with repair A, baselines and run-time chain with the stored odometry (can change results)

- Default changed: `scripts/lidar_benchmarks/lc.py:278` (`rel_a.npy`), `xs.py:44` (`rel_a.npz`),
  `scripts/farm_check/farm_run.py:80`, `scripts/boreas/rt_night.py:375-388`.
- Readers that still take the stored files by name: `scripts/lidar_benchmarks/same_data_cloud.py:46-50`,
  `scripts/unilgl/run_unilgl.py:141-144`, `scripts/mapclosures/run_mc.py:114-115`,
  `scripts/segmap/run_segmap.py:120-121`, `scripts/runtime/chain.py:182`, `scripts/outram_protocol/run.py:116`.
  These are the "same scans as ours_ua" baseline rows (user rule of 2026-12-15).
- `scripts/runtime/chain.py:180` calls `L.odometry` (now A, new file) for the loop-closure sets and line 182 reads
  the stored `rel.npz` for the other sets: one chain, two odometries. odo_fix.md 9.3 says this script is unchanged.
- `lc.py:312` (`keyframe_clouds`, key frames of STD / BTC) also takes the new default: new baseline key frames use A.
- Road Trip: `scripts/fp_audit/odo_check.py:34`, `rt_diag.py:98`, `objcount.py:280` and
  `scripts/mapclosures/rt_acc.py:102` call `N.odo_file(q)`, which now gives the A file. The audit scripts were
  written to explain the stored rows; run again they no longer reproduce fp_audit.md 10.1.
- `scripts/final_f/ff.py:148, 152, 191`: the re-run of the answered accumulated queries now takes A. The stored s
  and g were made with the stored odometry, so o would come from other windows (`s_equal` would show it).
- State today: 0 files `rel_a.*` under `data/work/demos/lidar_benchmarks`, 40 stored files. No car-set number is
  mixed yet. The first accumulated run on a car set computes A for whole sequences from the NAS.
- No run can read an old file as a repaired one: the names differ. The mix is between programs, not inside a file.
- Verified: read; `grep -rn "rel\.npy\|rel\.npz\|odometry(\|odo_file(" scripts`; `find ... -name 'rel_a.np*'`.

### 4. "Repair A" has two numerical forms (can change results)

- `rt_night.py:425-432` and `scripts/odo_fix/odo.py:140` preprocess each scan with 20 neighbours and call
  `small_gicp.align(PointCloud, PointCloud, tree, guess)`. `lc.py:294`, `xs.py:66`, `farm_run.py:93` call
  `small_gicp.align(points, points, guess, downsampling_resolution=0.25)`, which uses 10 neighbours.
- Measured on the first 300 scans of drive 2024-12-04-11-56 (2 threads), largest step difference:

| Compared | largest translation difference |
|---|---|
| `lc.StepGuess` + 20 neighbours (as `rt_night.py odo`) against the stored A file | 9.7e-15 m |
| `lc.StepGuess` + array call (as `lc.odometry`, `farm_run.odometry`) against the stored A file | 3.9 mm |
| `lc.StepGuess` + 10 neighbours against the array call | 4.3e-15 m |
| array call with the old guess against the stored odometry | 0.14 mm |

- So: the statement of odo_fix.md 9.3 (9e-15) is confirmed, and it covers `rt_night.py odo` only.
  `farm_run.odometry(repair=True)` of a Road Trip stretch does not give the A file of that drive.
- choice.json says "everything else as the stored odometry (0.25 m voxels, 20 neighbours ...)". The stored
  odometry used 10 neighbours (rows 3 and 4 of the table). See finding 9.
- Verified: script with `rt_night.FullDrive`, `lc.StepGuess`, `lc.boreas_ref_times`, four GICP chains, compared
  with `odo_fix/A/rel_2024-12-04-11-56.npy` and `rt_night.odo_file_stored`.

### 5. A truncated A file can be marked complete (can change results)

- `scripts/odo_fix/odo.py:128, 160`: `--n N` (and `--start`) write `OUT/A/rel_<drive>.npy` with N scans, the same
  path as the full file. `scripts/odo_fix/adopt_chain.sh:13`: a file that exists gets its `.DONE` marker.
  `rt_night.py:529` and `scripts/final_f/ff_rt.py:118`: queries with a scan index beyond `len(rel)` are dropped,
  no message.
- Scenario: a 300-scan check of a drive without `ODO_FIX_OUT` set, then `adopt_chain.sh` again (odo_fix.md 9.1
  proposes this for the two missing drives). The drive then has 300 scans of odometry, marked complete, and its
  row has a few queries.
- State today: all 65 A files have the length of the stored odometry and a marker. Two `--n 300` runs seen at
  07:55 wrote to a scratch folder (`ODO_FIX_OUT` set). No damage found.
- Verified: read; `np.load(..., mmap_mode='r').shape` of every A file against the stored file.

### 6. `lc.ref_times` can take a time that is not the reference time (can change results)

- `scripts/lidar_benchmarks/lc.py:264`: `getattr(D, 'ref_times', None) or getattr(D, 'times', None)`. No loader
  has `ref_times`. KITTI (`times.txt`, s), MulRan (file stamp / 1e9), NCLT (utime / 1e6): `times` is the scan
  time, sensor data, in seconds; correct.
- `farm_run.Stretch.times` (`farm_run.py:73`) gives the LiDAR stamps. The Boreas loader moves the points to the
  paired camera stamp, so the reference time is another one. `farm_run.odometry` passes `boreas_ref_times`
  itself (correct). But `lc.odometry` or `xs.odometry_at` called with a Boreas loader takes the LiDAR stamps: they
  are regular, so the guess is the old one, and the file is named `rel_a`. No caller does this today.
- `lc.py:270-274` `boreas_ref_times`: `np.searchsorted` without a check that each stamp is in `S.lidar.stamps`,
  and no check of `pairing >= 0`. A stamp that is not in the table takes the time of its neighbour. Today's
  callers pass stamps of the table with a paired image only.
- Time values: `S.camera.stamps` is read from `applanix/camera_poses.csv`, the ground-truth file. Only the stamp
  column is used; it equals the image file names. Not a leak of poses, but the document should say that the
  stamps come from that file.
- `StepGuess.guess` (`lc.py:246-251`): no limit on the ratio and no check of its sign. A negative time step
  gives a reversed guess; a gap of 1.4 s after 0.2 s steps (NCLT 2012-08-20, 3 gaps above 1 s) gives 7 times the
  last step, rotation included. `lc.odometry` has no reset at a gap; only `xs.odometry_at` resets, and only where
  the needed frames have a gap, not where the time has one.
- Measured (command: loaders' `times` of every sequence, `np.diff`):

| Data | median step | largest step | steps above 1.5 x median | zero or negative steps |
|---|---|---|---|---|
| KITTI 00, 02, 05, 06, 08, 09, 13 | 0.104 s | 0.110 s | 0 | 0 |
| MulRan, 10 sequences | 0.100 s | 0.108 s | 0 | 0 |
| NCLT, 9 sessions | 0.200 s | 0.4 s (2012-01-15: 0.6 s; 2012-08-20: 1.4 s) | 5 to 63 per session | 0 |
| Road Trip 2024-12-04-11-56 | 0.100 s | 0.201 s | 261 of 6,274 | 0 |

- Duplicate stamps and dt <= 1e-3: the guess is the identity and the step does not replace the last step
  (`lc.py:258`); correct for scans moved to the same reference time. First scan and after `reset`: identity.

### 7. What F can claim (validity)

- Data of the choice (`data/work/demos/fp_audit/choice.json`, 2026-12-23 12:51): KITTI, MulRan across sessions
  and NCLT development sequences, city route, short road. Level = largest F of a development false answer that
  passes S and G (3.41, city route) + 0.3.
- So "16 of 16 development false answers removed" is true by construction. The form of the test (objects, Fisher)
  was also chosen on these 16 answers; 15 are on the city route, 6 at one road place.
- Data not used for the choice (fp_audit.md 7, `final_f/tables/car.json`, `rt1.md`):

| False answer of the two-test rule | F | With F |
|---|---|---|
| KITTI 08 frame 913, accumulated | 3.18 | removed |
| MulRan DCC03 frame 2795, single scan | 3.73 | stays (0.03 above the level) |
| Road Trip loop 2024-12-04, 2 accumulated answers | 20, 24 | stay (removed by repair A, not by F) |
| locked Road Trip routes, single scan (farm, freeway, three loops) | - | no false answer before or after |

- Cost in found answers (stored rows of `final_f`; KITTI global single scan corrected, finding 1):

| Set | single scan | accumulated |
|---|---|---|
| KITTI global localisation | 2,466 to 2,465 (0.04 %) | 2,709 to 2,708 (0.04 %) |
| KITTI loop closure | 2,958 to 2,956 (0.07 %) | 3,282 to 3,282 (0 %) |
| MulRan loop closure | 9,890 to 9,882 (0.08 %) | 10,057 to 10,035 (0.22 %) |
| MulRan across sessions | 2,886 to 2,881 (0.17 %) | 2,861 to 2,848 (0.45 %) |
| NCLT | 20,858 to 20,383 (2.28 %) | 22,105 to 21,814 (1.32 %) |
| MulRan Sejong | 9,579 to 9,555 (0.25 %) | 10,413 to 10,402 (0.11 %) |
| Development: MulRan across sessions / NCLT, single scan | 1,530 to 1,391 (9.1 %) / 8,127 to 7,892 (2.9 %) | not measured |

- The locked false answers (S, G, error) were in `fp_audit/fp_list.json` at 11:51, one hour before the choice;
  their object counts were written later (`dcc03_check.json`, 16:19). "Locked results not read" holds for the
  object counts only. The order is known from file times alone.
- What the document may claim: **a fixed third threshold**. Not a nominal level: 59 map views have F >= 3
  against 23.5 expected, Spearman(b, o) up to 0.68 (tail_diagnostics.md 7.5,
  proof/tail_diagnostics_proof.md statement 9). Not a measured rate: 0 of 10,066 out-of-map city-route queries pass
  all three tests, and these queries are development data; on NCLT 7 of 3,549 map views pass all three tests.
- In the forests every landmark is an object, so o = s and F >= 3.7 holds whenever S >= 2.4: F has no effect there.
  The document should say so.

### 8. Section 17 of map_null.md contradicts the measurement (validity)

- `docs/map_null.md:885`: "F = 3 is a chance of 1e-3 that both tests are this strong at a wrong place".
  `docs/map_null.md:897-898`: "nearly independent ... (Spearman -0.04 over the city-route map views)".
- tail_diagnostics.md 7.5: Spearman above 0.2 on 6 of 11 car maps. Section 17 gives the one map with -0.04.
- Proposed text: F is a threshold fixed on development data; its Fisher form assumes independence, which does not
  hold on most car maps; no rate is claimed.

### 9. The headline of repair A (validity)

- Choice (`data/work/demos/odo_fix/choice.json`, 2026-12-24 15:02): among A, B, C, G on the short road (9 drives),
  4 city-route drives, KITTI 09, 4,000 scans of NCLT 2012-05-26. Development result: bad windows 33.1 to 7.6 %
  (short road), 5.5 to 1.6 % (city); one more false answer in the city sample (3 to 4).
- "29.5 to 0.8 %" is loop 2024-12-04. This is the route on which fp_audit.md 10.1 found the cause (rows 19, 20)
  with the ground truth. It is not held out. The held-out routes are the farm (22.5 to 11.8 %) and the freeway
  (20.5 to 2.4 %); their whole-route found counts are estimates from samples. The headline should give these.
- The bad-window share is computed against ground truth in `scripts/odo_fix/evaluate.py:109` and
  `car_check.py:62` only (evaluation). `odo.py` and `lc.StepGuess` read no pose. Confirmed.
- "Stored against A" changes the guess and the neighbours (10 to 20, finding 4). On the 5 drives that have the
  variant `rerun` (20 neighbours, old guess), steps that differ by more than 0.5 m: stored against A 381, stored
  against rerun 57, rerun against A 339. Short road drive: 276 / 6 / 273 (the guess). City drive 2024-12-10-12-38:
  24 / 17 / 7 (mostly the neighbours). odo_fix.md shows no `rerun` column; it should, for the routes of section 5.
- Known gap of the Boreas loader, not part of this change: `Sequence.deskewed_scan` de-skews with the body rate
  of `applanix/lidar_poses.csv` (`src/ellipse_recog/boreas/sequence.py:246`). The reference time of repair A is
  defined by this step.

### 10. Statements about the car sets (validity)

- choice.json: "NCLT 2012-05-26 first 4000 scans: 134 to 134 of 384 (regular scan times: A equals the stored
  guess)". The times are not regular (finding 6); odo_fix.md 9.4 gives ratios 0.50-2.00. The count 134 to 134 is
  right (`odo_fix/car_check.jsonl`); the reason given is not. 35 % bad windows on NCLT with either guess is a
  result of its own and is in no summary.
- odo_fix.md 9.4: the identity check on KITTI 13 and NCLT is "not finished"; `identity_check.jsonl` does not
  exist. The note in map_null.md section 15 ("changes little") rests on 157 KITTI 09 windows and 384 NCLT windows.
- No accumulated row of a car set was run with A. The default is changed for six test sets without a result.

### 11. Tests of F (test gap)

- Mutation check of `tests/test_map_statistics.py` (13 mutants of `map_statistics.py`, each loaded from a copy):

| Mutant | Result |
|---|---|
| Fisher factor (1 + x) dropped; (1 + x / 2) | killed |
| O from the count tail; F = fisher(S, G, O) | killed |
| object count = largest of the 5; taken before the 30 m exclusion | killed |
| **F = fisher(G, O)** | survives |
| **answer ignores S and G** | survives |
| **NaN o not mapped to O = 0** | survives |
| **object count of candidate 0 instead of the pick** | survives |
| **LEVEL_F = 3.0; LEVEL_F = 4.5** | survive |

- A wrong Fisher formula fails the tests. A wrong use of it in `decide_f` can pass.
- No test of `lmrules.object_excess` (`src/ellipse_recog/core/lmrules.py:179`). `tests/test_lmrules.py:56` reads
  `c3` only; `c3_obj` (`src/ellipse_recog/gpu/lmrule_kernels.py:217`) is not compared with the count from the
  distances. The option `lm_counts` (run-time and Jetson chains) is the only user of `c3_obj`; the check of
  section 17 (5,631 NCLT queries) ran without this option. So `lm_obj` of the timed configuration is verified by
  reading only.

### 12. Tests of repair A (test gap)

- `tests/test_odo_guess.py` covers `scale_motion` and `StepGuess` (scaling, 200 ms step, zero step, reset, old
  guess). Not covered: `ref_times` fall-back, `boreas_ref_times`, the resume loop of `rt_night.py:420-421`, the
  four callers, a negative or very large time step, equality of `odo.py` and `StepGuess`.

### 13. Documents of F (documentation)

- `docs/final_design_f.md` does not exist; linked from `docs/map_null.md:861`, `docs/paper_tables.md:1`,
  `docs/boreas_log.md:2670`.
- `decide_f` is called only by `scripts/final_f/ff_table.py`, `ff_rt.py` and a test. `map_null.rule_frame`,
  `scripts/paper_tables/`, `rt_night.py` and every runner apply the two-test rule. "F in the final design" is an
  offline second decision on the answered queries. Section 17 should say which program gives the rows with F.
- Check against the audit (`scripts/final_f/check_audit.py`): independent for the view statistic (object count of
  the pick). Not independent for the tail model (`map_null.tail_model` is the function of `src`) and for
  `fisher` (same text in both files). "Largest difference 0.0 on 84,760 rows" is weaker than it reads.
- Log: the engine change is recorded (`docs/boreas_log.md`, entry of 2026-12-25). The default change of repair A is
  recorded. No default was changed without an entry.

### 14. Pose check replaced in `ff.py` (documentation)

- `scripts/final_f/ff.py:70-93, 115-121`: for the KITTI global maps in mode f3_accr, `map_null.raw_fn` (which
  raised "keyframes are not the 2 m keyframes", `logs/chain_fixed.log` lines 9-73) is replaced by a version that
  finds each map keyframe by its exact position among the SemanticKITTI poses and raises if one is not found.
- The replacement is a check of its own, and the result supports it: new and stored statistics agree exactly
  (`max_abs_S = max_abs_G = 0` for `kgl/ours_ufa`). But the cause (`kitti_baselines/kitti.py` changed on
  2026-12-19, poses differ by up to 5 m from the stored maps) is a finding for the other KITTI rows and is in no
  document.

### 15. Nits

- `scripts/final_f/ff.py:65` `method()` is not used. `ff.Cached` repeats `rt_night.CachedViews`.
- `lmrule_kernels.py:216-217`: two downloads where there was one (run-time documents count downloads and waits).
- `map_statistics.fisher`: S = inf with O = 0 gives NaN, then a refusal. Not reachable with real counts.
- The scaling rule exists three times: `lc.scale_motion` / `StepGuess`, `odo.py:54, 92-93, 120-121`,
  `odo.py:47` against `lc.boreas_ref_times`. `odo.scale` has no exact path for ratio 1. They agree today
  (finding 4, 9.7e-15 m).
- `StepGuess.update` keeps a view of the caller's array (no copy). Safe while a row is written once.
- `tables/car.md` is overwritten by each call of `ff_table.py car --sets ...`, `car.json` is merged: they disagree.

## Confirmed as correct

- Formula: `fisher` = -log10[q (1 - ln q)] (read; unit test against the closed form; mutants killed).
- Object count of the map views: same views, same 30 m exclusion (window exclusion for accumulated views), same
  first 5 hypotheses, taken at the pick with the largest count, same tail start 90 % and same tail model
  (`map_statistics.py:57-80`; read and mutation check).
- Ties: o is a multiple of 1/8. On 9 map files the model against the empirical share at the first values above
  the 90 % value differs by at most 10 % (anti-conservative), NCLT single scan 30 % conservative. No gross effect.
- Two-test rule unchanged: `decide` is the same code; the engine adds an output only. All 11 re-run rows with
  their own re-run file give the stored s and g for every answered query (`s_equal = answered`); no answer was
  removed through S or G (all removals have S3, G3 >= 3 and F < 3.7).
- `lm_obj`: same candidates, same order and same index as `lm_score`, `lm_pick`, `lm_t`; same one-to-one
  assignment and same moved copies as the count (`ours_gpu.py:651-652`, `lmrules.py:179-189`); read.
- Ground truth: `localize` and `Accum.query` get the scan and the odometry only; the map-only step uses the map
  keyframe poses (map builder); `ff_rt.py:125`, `ff_table.py` read the truth for labels only.
- MulRan loop closure: the statistics of KAIST01 differed from the stored ones at 07:42 (up to 0.20 in S); they
  agree exactly since the fix run of 08:01.
- Repair A files: 65 of 65 have the length of the stored odometry and a marker; `rt_night.py odo` with
  `lc.StepGuess` reproduces the stored A file to 9.7e-15 m on 300 scans.
- Units and source of the times of KITTI, MulRan, NCLT (seconds, sensor data); zero steps, first scan, reset.
- File names: a repaired file is never read as a stored one or the reverse (`rel_a.*` against `rel.*`; A folder
  with marker against `boreas_rt_full/odo`).

## Not checked

- `c3_obj` on the GPU and any re-run of a query (no GPU job allowed).
- The Road Trip accumulated table with F (`tables/rtacc.md`, written after the first pass) and `ff_hard.py`.
- The counts of odo_fix.md sections 4 and 5 (not recomputed), and the two A drives that are missing.
- Whether the object counts of the locked false answers were seen before 12:51 on 2026-12-23 (file times only).
