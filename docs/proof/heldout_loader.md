# Held-out test on HeLiPR: loader and checks on the sample (2026-12-26)

Protocol: [heldout_protocol.md](heldout_protocol.md), version 1, commit 35916a04. This file reports the loader, the
loader checks and the smoke run on the sample `sample_Roundabout01` only. No Town file was read. No answer of any
method on the sample was scored. The protocol is not changed here; where the sample differs from it, section 5 says so.

Measured numbers: from `scripts/proof/heldout_loader.py check --seq sample_Roundabout01` (JSON:
`data/work/demos/lidar_benchmarks/helipr_sample_smoke/data/work/demos/lidar_benchmarks/helipr_xs/loader_check/`)
and from short inspection scripts on the same scans (marked "inspection"). Values from documents are marked "doc".

## 1. Format found (measured on real bytes)

- Archive: `LiDAR/Ouster.tar.xz` (941,983,284 bytes), 601 members, all `Ouster/<stamp>.bin`, relative paths, sizes
  multiples of 26. Unpacked to `sample_Roundabout01/LiDAR/unpacked/Ouster/` (1.8 GB).
- Record: 26 bytes per point: x, y, z, intensity (float32), t (uint32, ns from scan start), reflectivity, ring,
  ambient (uint16). This matches the protocol and the authors' reader (`read_bin_file(.., 'helipr')` of ImLPR at 97368e0).
- File name = stamp in ns. 601 scans, 60.0 s, step 99.7-100.3 ms (10 Hz).
- Points per scan: 108,949-120,183 (median 114,537) of 128 x 1,024 = 131,072. No point at (0, 0, 0): points
  without return are left out of the file (MulRan keeps them as zeros). 12 points within 1 m in 25 scans.
- 128 rings, ring 0 the highest beam (+11.4 deg), ring 127 the lowest (-10.1 deg): 21.5 deg field. At most 1,024
  points per ring: 1,024 columns.
- Per-point time 0 to 99.8-99.9 ms in every scan; the file is in ring order, so t is not monotone in the file. The
  scans carry the per-point time of a raw sweep. Whether the positions are already de-skewed cannot be told from the
  bytes; the protocol choice (no de-skew) does not depend on it.
- Range (median over 25 scans): 1 % 7.75 m, median 25.3 m, 99 % 171.8 m, max 376.8 m. Height z in the Ouster frame:
  1 % -2.75 m, median -0.16 m, 99 % 19.3 m.
- Truth file `LiDAR_GT/Ouster_gt.txt`: 601 rows (no newline after the last row), columns stamp (ns, int64; it does
  not fit a float64 exactly, the loader reads it as an integer), x, y, z, qx, qy, qz, qw (scalar last). Local frame:
  first row (0.20, -0.02, 0.29) m. The z of 0.29 m is close to the z of the IMU-Ouster extrinsic (0.2996 m): the origin
  looks like the IMU at the start (inspection; not decisive).
- `global_Ouster_gt.txt` is not part of the sample.
- Calibration: `IMU_Ouster_extrinsic.txt` rotation 1.56 deg from identity, translation (-0.417, -0.003, 0.300) m.

## 2. Loader

`scripts/lidar_benchmarks/data.py`, class `Helipr` (name `helipr`, root `/mnt/ugnas/Datasets/helipr`, `HELIPR_ROOT`
overrides): `n`, `scan`, `scan4` (with intensity, for UniLGL), `raw`, `uid` (`helipr_<seq>_<stamp>`), `poses`, `times`,
`ref_times` (= file stamp), `sampled`, `MAP = 'Town01'`, `TEST = ('Town02',)`, `XS_TEST = (('Town01', 'Town02'),)`,
`control_map` -> MulRan DCC01. Scan as recorded in the Ouster frame, no de-skew, no levelling; points at (0, 0, 0) and
within 1 m removed. Truth: the row with the same stamp, else linear position and slerp rotation, scans more than
50 ms outside the truth dropped. `FOREIGN = {'DCC02': 'mulran'}`: the other-place control queries (MulRan DCC02 against
the Town01 map) pass every call to the MulRan loader, so `xs.py` runs them with `--data helipr` unchanged.

Names added in lookup tables (no existing entry changed): `data.DATA`; `ff.DATA` (bench `helipr`);
`map_null.TEST_DATA`, `FIXED_MAPS`, `FIXED_SRC`, `groups` (one map, `ours_u_Town01`); `ff_table.NAMES`;
`eval_mc.BENCH_DATA`; `riv.SENSORS`, `VARIANTS`, the HeLiPR record in `load_raw` / `parse`; `rows.py` commands
`helipr_plan` and `helipr`; UniLGL `readers.scan4`; a phase `heldout` in the run plans of UniLGL, SegMap, MapClosures
and the same-data runner; EgoNN, SegMap ground and step values (section 5). `xs.py`, `xs_eval.py` and `lc.py` need no
change: they read `MAP`, `XS_TEST`, `control_map`, `sampled`; `lc.unified` gives row `ours_uf_car` to every name but `nclt`.

Frozen-path diff against 35916a04: 12 files, 90 lines added, 12 lines changed; every changed line is a lookup table or
choice list with one more entry (`git diff -U0 35916a04 -- <frozen paths> | grep '^-'`).

## 3. Checks on the sample and their results

| Check (protocol) | Result | Number |
|---|---|---|
| Stamps: scans against truth | pass | 601 scans, 601 truth rows, 601 equal stamps, 0 interpolated, 0 dropped |
| Truth gaps | pass | 99.7-100.3 ms between rows |
| Frame check 5.1 (scan at truth pose against scans i-10..i+10, share within 0.3 m) | pass | truth 0.986 (min 0.862), turned 90 deg 0.274, mirrored 0.302 (15 scans) |
| Frame check, truth composed with the IMU-Ouster extrinsic | no decision | 0.988 (and inverse 0.984): the 0.3 m test does not separate 1.5 deg |
| Units (metres) | pass | GICP step / truth step 0.999 (29 pairs), difference median 7 mm, max 36 mm |
| Axes (x forward, z up) | pass | travel direction in the scan frame by GICP (0.999, 0.022, -0.018) |
| Orientation of the truth against the scan frame | **differs by about 4 deg in pitch** | section 5, item 1 |
| Tilt of the Ouster frame | report | to the ground plane of the scan: 1.05 deg pitch, 0.1 deg roll (inspection, 25 scans); to world z of the truth: 3.2 deg median (max 4.8) |
| Mounting height | report | 1.86 m above the fitted ground plane (median of 25 scans, inspection) |
| Keyframes 2 m / queries 1 m | pass | 196 keyframes (spacing 2.01-2.97 m), 310 queries (1.00-2.01 m); `sampled` = `keyframes(1 m)` |
| Path and speed | report | 490 m, median 8.6 m/s |
| Local against global file (5.2) | not run | no global file in the sample; `heldout_loader.py globalcheck` is written |
| Session check (5.3) | code path only | `scripts/proof/heldout_truth.py` imports `truth_fix.register_one` unchanged; on 3 sample frames against the sample's own keyframes: runs, 9.7 s per query |
| ImLPR input port against the authors' code (HeLiPR settings) | pass | largest difference 1.5e-5 of 255, 0 pixels differ (20,000 points) |

`truth_fix.py` itself does not take the new name: it opens `Dm.dataset('mulran')` and reads its query frames from the
stored rows of ours. The wrapper `heldout_truth.py` therefore sets `MAPS['Town02'] = 'Town01'`, uses
`D.sampled('Town02')` (the same 1 m frames) and its own output folder. The procedure and its constants are unchanged.

## 4. Smoke run (ran / crashed; no scores)

Outputs: `data/work/demos/lidar_benchmarks/helipr_sample_smoke/` (MAIN_CHECKOUT and WORK_ROOT pointed there; the
environments linked read-only). Map: the sample's 196 keyframes; queries: 2 of the sample's own frames.

| Method | Result |
|---|---|
| ours_uf (single scan) | ran; map built (830,129 triples), 2 rows with est, lm_score, lm_pick, lm_margin, lm_obj (F needs lm_obj) |
| ours_ufa (accumulated, repair A) | ran; odometry 600 pairs in 305 s (4 threads), time ratio 0 above / 0 below |
| Scan Context, BEVPlace++, EgoNN, STD, BTC (`xs.py`) | ran, 2 rows each. STD and BTC need `--odo A` (first try without it stopped, as `lc.selected_odo` requires); the chain passes it. STD built its 310 key-frame clouds in 17 min |
| UniLGL (`--iscale helipr=0.125`) | ran: map table of 310 entries and 2 rows (GPU peak 1.3 GB); the frozen JSON is not changed, the factor comes from the command line |
| ImLPR | descriptors of 2 scans: ran, (2, 8448) unit vectors; the rows step needs every planned descriptor and was not run |
| SegMap, MapClosures, same-data runner | not run end to end (multi-stage chains); in their own environments the task spec loads the set (310 queries of the sample) and the phase `heldout` gives the three run lines |

## 5. Where the sample differs from the protocol

1. **Truth orientation.** Protocol 5: the truth is the per-LiDAR pose. On the sample, the travel direction from the
   truth lies 4.1 deg (median, 25 scans) out of the ground plane fitted in the scan, while the GICP travel direction
   lies in it (-0.1 deg); the truth "up" differs from the ground normal by 4.0 deg. Yaw agrees within 0.4 deg. So the
   rotation of `Ouster_gt.txt` differs from the Ouster scan frame by about 4 deg, mostly pitch. The frame check of 5.1
   passes anyway (0.986): it is not sensitive to this. Effect if Town has the same offset: map keyframes are placed
   with a 4 deg pitch error (a point at 50 m moves about 3.5 m in height, 0.1 m horizontally); an answer at distance d
   from its map keyframe gets a position error of about 0.07 d (1 m at 15 m) against the truth. Not repaired: the
   protocol fixes the stored truth as headline; the session check (5.3) corrects only position and heading. Decision
   needed before the first Town read (section 6).
2. Archive name: `Ouster.tar.xz`, not `Ouster.tar.gz` (protocol 3). The loader reads the unpacked folder; the chain
   accepts either name.
3. Unpacked layout: `LiDAR/unpacked/Ouster/<stamp>.bin` (the archive holds a top folder `Ouster/`).
4. `global_Ouster_gt.txt` is listed in protocol 3 but not in the sample; check 5.2 cannot run on it.
5. No point at (0, 0, 0): the protocol's "no return removed" rule removes nothing on HeLiPR (the MulRan files hold
   about 40 % such points).
6. Tilt: protocol 4 expected about 1.3 deg heading and 0.5-0.8 deg roll / pitch from the calibration. Measured: the
   Ouster is 1.05 deg from the ground plane of its own scan (inside the 2 deg of the tilt test); the truth frame is 3.2
   deg from its world z (road grade plus the offset of item 1).
7. Mounting height 1.86 m: `truth_fix.GRID_ZMIN = -1.2 m` cuts at 0.66 m above the ground on HeLiPR (MulRan
   comparable). Fixed unchanged by the protocol; noted only.
8. ImLPR normal-ratio neighbours: protocol 6.2 says k = 8, "its native setting". The authors' script
   (`preprocess/generate_riv_images.py` at 97368e0, `lidar_type = "helipr"`) sets `k_neighbors = 15`, 128 rows, range
   200 m, neighbour limit 15 m. `riv.SENSORS['helipr']` follows the protocol (k = 8). Source of k = 8 (found
   2026-12-29, [disagreements_20261229.md](disagreements_20261229.md) item 8): the paper's appendix, "k = 8 nearest
   neighbors for the HeLiPR-O dataset and k = 25 for the MulRan, NCLT and HeLiPR-V datasets" (paper repository
   `literature/txt/jung2025imlpr.txt` line 1346, paper p. 12). The script has one global `k_neighbors = 15` for every
   `lidar_type`. The stored ImLPR rows of MulRan, KITTI and NCLT use the paper value k = 25, not the script value.

## 6. Open points

- Item 5.1 (truth orientation): the author decides before the first Town read whether the protocol stays (stored
  truth, the 4 deg remains in maps and labels) or a CHOICE is logged (for example the rotation measured on Town01 by a
  truth-free ground fit, applied to all truth rows). Nothing is changed here.
- Item 5.8 (ImLPR k): confirm 8 or 15 against the paper before the first Town read.
- SegMap ground cut and step on HeLiPR: not in the protocol; set to the MulRan values (-1.63 m, 3). The measured height
  (1.86 m) is near MulRan's. EgoNN ground cut -0.9 m (protocol: the MulRan value).
- STD on Town01 at 1 m: the Sejong map (17,536 key frames) needed 2 m entries to stay below 10 GB; that rule names
  Sejong in `xs.py` and does not cover HeLiPR. If STD stops at the memory limit, protocol 8 allows the repair.
- Disk: the repository disk had 4.4 GB free and the T9 101 GB on 2026-12-26. Large outputs now go to the T9
  (section 8); the chain refuses below 3 GB on the repository disk and 40 GB on the T9 (`DISK_MIN_GB`, `T9_MIN_GB`).
- Run time: session check about 10 s per query (8 parallel processes). Scoring: `scripts/proof/heldout_eval.py` is
  written and checked on the stored Sejong rows (section 8). The chain stops before the tables unless every planned
  row file is complete (section 9).
- The control-map files of MulRan DCC01 are read from the car tables; the chain computes only missing ones.

## 7. The chain (written, not run)

`scripts/proof/heldout_chain.sh` (state of 2026-12-26; changes of 2026-12-27 in section 9). Refuses to start without both Town archives and truth files, while `gdown` runs,
with uncommitted frozen paths, below the disk limits, and unless `HELDOUT_DIFF_OK` equals the SHA-256 of
`git diff 35916a04 HEAD -- <frozen paths>` (a human reads the diff; the chain prints the stat and every changed line).
Order: record (commits, SHA-256 of archives and truth files) -> unpack (member names checked) -> loader checks on
Town01 / Town02 (+ 5.2 if the global files exist) -> session check (`heldout_truth.py`, parallel parts) -> out-of-map
counts from the truth -> Town01 map and map-only steps (final, final_accr, f3, f3_accr; DCC01 where missing) -> ours
(single scan, accumulated with repair A: own in 8 chunks, control, other-place control) -> baselines (`xs.py` Scan
Context, STD, BTC, BEVPlace++, EgoNN; same-data rows; ImLPR; UniLGL single and 10 scans; SegMap native, same,
10 scans; MapClosures native, same) -> tables (if the evaluator exists).

## 8. Evaluator and disk layout (2026-12-26; nothing run on Town)

- `scripts/proof/heldout_eval.py all` (chain step 9) reads the rows of `helipr_xs/runs` and the truth and writes
  `docs/proof/heldout_result.md` and `helipr_xs/eval/*.json`: the tables of protocol 7, each with the stored and the
  corrected truth. Scoring rules imported, not copied (`xs_eval.score_rows`, `map_null.decide_rows` with
  `ff.MODE_OF`, `imlpr/eval.forms`, `paper_tables/tables`, `truth_score`, `intervals_and_negatives`, `falloff_f`);
  baseline thresholds of `mulran_xs/thresholds.json` (the Sejong rule). Points the protocol leaves open: listed in the
  result file ("Open points").
- Check: `heldout_eval.py all --set sejong [--odo A|stored]` runs the same code on the stored Sejong rows
  (`data/work/demos/proof/heldout_eval_sejong/`). It reproduces the stored counts of every row of
  [paper_tables.md](../paper_tables.md) 1-2 (Sejong), [final_design_f.md](../final_design_f.md) 3 and 8 (with F, repair
  A), [truth_corrected.md](truth_corrected.md) (every method, both truths; `truth_score.score` run on the same rows:
  0 of 20 differ), the recall at precision and Clopper-Pearson cells of paper_tables 3-4, the form (a) and R100 cells of
  [baseline_imlpr.md](../baseline_imlpr.md), the fall-off of [falloff_f.md](falloff_f.md) 6, and the intervals and
  paired differences of [intervals_and_negatives.md](intervals_and_negatives.md) 3.1-3.2.
- Disk layout: links made by the chain before the first step (it refuses if a target path is a real folder):
  `helipr_xs` -> `/media/leonard/T9/ellipse-recog/helipr_xs/work`; `imlpr/desc/helipr` -> `.../imlpr_desc`; the
  landmark caches' `he` folders -> `.../landmarks/`; SegMap merged segment files and target maps of HeLiPR ->
  `.../segmap/`; truth scan cache `HELIPR_TRUTH_CACHE` = `.../truth_cache`. Same-data descriptors and MapClosures
  features stay in their default T9 caches.
- Size estimate (Town01 taken as 10 km, 5,000 keyframes, 10,000 entries; Town02 8,200 queries): per unit from the
  sample smoke run (ours map and engine cache 0.53 MB per keyframe, BEVPlace++ 0.39 MB and EgoNN 0.07 MB per entry,
  landmark file 17 kB per scan, truth cache 0.17 MB per scan) and from Sejong (same-data descriptors 3.8 GB, SegMap
  1.9 GB, ImLPR 1.2 GB for about twice the length): helipr_xs about 12 GB, same-data 4.5 GB, truth cache 2.3 GB,
  landmark files 2.5 GB (128 kB clusters of the exFAT), SegMap 2 GB, ImLPR 0.6 GB, MapClosures 0.2 GB; about 25 GB on
  the T9. Repository disk: map-only statistics, frame tables, plans, UniLGL descriptors and the SegMap piece files of
  one stage, below 1.5 GB.

## 9. Engineering fixes of the red-team review (2026-12-27; no Town file read, nothing scored)

Review: [heldout_redteam.md](heldout_redteam.md) (commit c99efa03). Fixed here: the faults that are engineering, not
decisions. Protocol 35916a04 unchanged; nothing written into its section 10. Commits 5d801520, 548b8a13 and the
commit of this section.

| # | Fix | Where |
|---|---|---|
| 1 | Row gate. `heldout_eval.py plan` writes every expected row file (18 rows x parts own / control / other, with the frames of each) before any method runs; `heldout_eval.py gate` refuses (exit 2) a missing, empty, short file, frames outside the plan, repeated frames, incomplete chunks or error rows (`status` error or an `error` field). The chain stops before the tables if a step failed, a baseline chain logged a failed job (their own exit code is 0: the chain reads their new log lines) or the gate refuses. `all` runs the gate first and refuses `missing`; it writes new files only (`result_<commit>_<time>`, `docs/proof/heldout_result_<commit>_<time>.md`), never overwrites, appends their SHA-256 to `eval/results.sha256`. | `heldout_eval.py`, `heldout_chain.sh` |
| 2, 3, 9 | Truth-rotation rule in code: `heldout_orient.py decide --seq` (section 9.1). Loader option `HELIPR_ORIENT`: `off` (default, bit-equal) or `rule` (applies only what `decide` wrote: flip / correct with C = Rz(yaw) Ry(pitch), roll 0; checks C against its named fields; `stop` raises); `const` / `flip` with the Kabsch C and its roll removed. Chain: `HELDOUT_ROTATION_RULE=on|off` required; `decide` runs inside the chain after the record step and the loader gate; any stop -> stored rotation (T6); the mode goes to `run_record.txt`, `helipr_xs/truth_mode.json` (the evaluator refuses another `HELIPR_ORIENT`) and the result header. Each truth mode has its own output tree (section 9.2). `HELDOUT_ORIENT_TOWN_OK` removed: every script that reads a sequence other than `sample_*` (orientation script, loader check, global check) refuses unless `HELDOUT_RECORD` names a record holding the SHA-256 of that sequence's truth file as it is now. | `heldout_orient.py`, `data.py`, `heldout_loader.py`, chain |
| 5 | Frozen list in one file, `scripts/proof/heldout_frozen_paths.txt` (all of `configs/lidar_benchmarks`, `scripts/lidar_benchmarks`, `spires_baselines`, `kitti_baselines`, `baseline_scale`, `paper_tables`, the runners, the scoring modules of `scripts/proof`, the evaluator, the chain, the protocol); read by the chain (diff gate, dirty tree) and the evaluator (dirty tree). Files outside git: `docs/proof/heldout_frozen.sha256` (thresholds, a5 / tables / car / odoa bounds, DCC01 map and map-only files, all baseline weights), checked by the chain before the record and by the evaluator before scoring. | |
| 6 | MapClosures: phase `heldout` appends `--odo <A>` to every job (feature, merge and run jobs); without `--odo` the plan refuses. Added lines only. | `run_mc.py` `plan_jobs` |
| 21 | `helipr_kf` (STD / BTC key-frame clouds and their odometry) on the T9 (`$T9W/shared/helipr_kf`); limits 10 GB repository disk, 80 GB T9. | chain |
| 22 | `heldout_truth.py merge` refuses (exit 2, writes nothing) unless every planned frame has one record and no status starts with `error`; the evaluator refuses without the merged file. | |
| 23 | `heldout_loader.py gate --seq`: frame-check share at the truth >= 0.75 and >= the larger alternative + 0.34 (half the sample separation), 128 rings, per-point time < 110 ms, no file of a wrong size, no repeated truth stamp, truth gap <= 200 ms, at most 5 % of scans outside the truth span. Sample: passes. The chain stops if it fails. | |
| 26 | The chain refuses if a Town `frames.npz` exists before the record step. | chain |
| 27 | Chain header, this file (section 6 broken line, section 7), the orientation script text. Protocol texts: not changed (author). | |
| - | Found by the dry run: the archive check `ls a.tar.gz a.tar.xz \| grep -q .` refused a present `.tar.xz` under `pipefail` (also in the chain of 2026-12-26). Fixed. | chain |

Frozen-path diff against 35916a04 (20 files, 3,090 lines added, 13 removed): every removed line is a lookup table or
choice list that gains one entry (`GROUND`, `DATA`, `VARIANTS`, the `rows.py` choices, `TEST_DATA`, `BENCH_DATA`,
`FIXED_SRC`, `ADD_M`, SegMap `GROUND`, `STEP_AUTHORS`); no existing value changed. SHA-256 of the diff at 548b8a13:
`c6696d41...`.

### 9.1 `decide` (red-team section 5, T2-T5, its "most defensible form")

- Numbers from the pairs (i, i + 5) of the `estimate` odometry, kept by its rule: rate slopes s_x, s_y, s_z (truth
  rotation vector on GICP) and the truth-only elevation slope e (travel elevation in the truth body frame on the grade
  of the truth path, pairs with step > 2 m). Each with a 95 % interval: block bootstrap of 10 s blocks, 2,000 draws,
  seed 20261226.
- Data rule: >= 300 kept pairs and >= half of all pairs kept, else stop. e is used only if the grade spread (p90 - p10)
  is >= 0.5 deg.
- Mirrored: interval of s_y below -0.5 and (if used) of e above 1; then the pitch is negated and all three intervals
  must lie above +0.5 -> `flip`, else stop. Correct: all three intervals above +0.5 and (if used) e below 1 ->
  `correct`. Otherwise stop. Limits: the midpoints of the model values.
- C = Rz(yaw) Ry(pitch): pitch and yaw = second and third value of `C_flip_roll_pitch_yaw_deg` (flip) or
  `C_roll_pitch_yaw_deg` (correct) of the estimate file; roll 0.
- Pass rule (T5): the fixed `check` with the stored and the decided truth; the decided truth passes if its median
  share within 0.3 m is not lower and its median |dz| at 45-60 m not higher. Else stop.
- Output `<seq>_mode.json` (written once; outcome, reasons, every number, C fields, the check, SHA-256 of the estimate
  file, commit) in `HELDOUT_ORIENT_DIR` (chain: `$T9W/shared/orient`; the author commits a copy to
  `docs/proof/heldout_orient/` if wanted).
- On the sample: 298 pairs -> stop by the data rule (the sample is one minute). Numbers: s = +0.94 [0.90, 1.00],
  -0.98 [-1.02, -0.97], +1.00 [1.00, 1.01]; after the pitch flip +1.04 [0.99, 1.07], +0.98 [0.96, 1.04], +1.00
  [1.00, 1.01]; e = 1.79 [1.47, 2.03], grade spread 1.64 deg. With the pair minimum lowered to 250 (test only) the
  numbers give `flip`; see section 10 for the check.
- Tests (`tests/test_helipr_orient.py`, 8 pass): `off` bit-equal (also with a decision file on disk); `rule` correct
  and flip against scipy; refusals (no file, stop, a C with roll); numpy ZYX against scipy; `decide_outcome` cases
  (mirrored roll fails correct, elevation conflict, pair minimum, kept share); `check_pass`; the record guard.

### 9.2 Output trees

Every method reads its paths from `MAIN_CHECKOUT`. The chain therefore makes one MAIN_CHECKOUT folder per tree under
`data/work/heldout/<tree>` (dry run: `data/work/heldout_sample_smoke/<tree>`): links to the repository, the
environments, models and every stored MulRan cache (the DCC01 control map, DCC02 landmark files, SegMap, UniLGL,
ImLPR files of MulRan, map-only files of DCC01), and its own folders for everything of HeLiPR. Trees: `pre` (record,
loader checks, rule), `rot_stored`, `rot_rule`. Large outputs go to `$T9W/<tree>/` (helipr_xs, SegMap merged files,
SAME_ROOT and MC_CACHE with the DCC01 entries copied in once); pose-free caches are shared in `$T9W/shared/` (key-frame
clouds and their odometry, landmark files, ImLPR descriptors, truth scan cache, frames.npz, orientation odometry, run
record, the rule's files). A second run in the other mode therefore builds its own maps, map-only files, SegMap target
maps, UniLGL map table and session check, and never reads an output of the first.

### 9.3 STD memory (finding 20; nothing changed)

STD runs under `mem_run.sh` with 10 GB. Town01 at 1 m entries (about 10,000, denser scans) is above NCLT (6,749 key
frames at 2 m needed; 1 m passed 10 GB) and below Sejong01 (17,536, killed at 10 GB). Most likely the job is killed:
then `base_std_*` fail, the chain stops before the tables with `base_std_own` listed, and the author decides the
repair (red-team R3 proposes 2 m entries above 6,000 entries at 1 m) and logs it in protocol section 10.

## 10. Dry run on the sample (2026-12-27; crash / no crash only, no answer scored or looked at)

Set-up: `HELDOUT_SMOKE=1`, `HELDOUT_ROTATION_RULE=on`, data root `data/work/heldout_sample_root` (Town01 = the 601
scans of `sample_Roundabout01`; Town02 = 40 of its scans, 301-340, with their truth rows; scans read from a copy on the
T9, because the NAS gave 0.2-2 MB/s that day), trees under `data/work/heldout_sample_smoke/`, outputs under
`/media/leonard/T9/ellipse-recog/helipr_sample_smoke/`. The chain refuses `HELDOUT_SMOKE=1` with a root that reaches
`helipr/Town0*`. MulRan DCC01 / DCC02 were read from the NAS. Nothing under `helipr/Town01` or `Town02` was read.

Found and fixed during the dry run (commits c38f9f55, c48f12a5 and the commit of this section):
- `heldout_orient.py estimate` / `ratetest` crashed on a sequence without straight or turn pairs (40 query scans): they
  now write an `insufficient` record, and `decide` gives stop.
- `cpu` / `gpu` wrappers called `scripts/tools/...` by a relative path: after `cd scripts/lidar_benchmarks` every
  `xs.py` step exited 127 (also in the chain of 2026-12-26).
- SegMap native: the query segment jobs need `--odo A` on HeLiPR (`lc.select_odo`; on MulRan the stored odometry was
  implied before 2026-12-25); the chain now passes it, as it does for MapClosures native.
- The SegMap and MapClosures chains log `exit 0` for every job (`echo "$(date) exit $?"`: the command substitution
  resets `$?`); the scripts are frozen and stay as they are. The held-out chain now also counts new tracebacks in their
  job output; the row gate caught the SegMap native gap independently. The same pattern in the chain's own truth-run
  line is fixed.

Result: every step ran to the end after these fixes; the rotation rule gave stop for both sequences on the sample
(too few pairs), so the stored-rotation tree ran; the row gate first refused the three SegMap native files (0 rows),
then passed after the rerun of that row (below). The tables step is not run in the dry run.

| Step | Exit | Wall time on the sample |
|---|---|---|
| loader check Town01 / Town02 (+ gate) | 0 | 132 s / 134 s |
| rotation rule: estimate Town01 / Town02, ratetest, decide | 0 | 114 s / 0 s (insufficient), 1 s, 1 s |
| truth session check (plan, 8 parts, merge) | 0 | 27 s (20 queries) |
| map build, accumulation steps (2), fixed-F files (2) | 0 | 21 s, 15 + 15 s, 11 + 14 s |
| row plan | 0 | 1 s |
| ours_uf: own (8 chunks) / control / other | 0 | 3-4 s each / 3 s / 1,102 s |
| ours_ufa: own (8 chunks) / control / other | 0 | 3-8 s each / 3 s / 1,602 s |
| Scan Context own / control / other | 0 | 9 / 0 / 38 s |
| STD | 0 | 185 / 119 / 957 s |
| BTC | 0 | 48 / 104 / 63 s |
| BEVPlace++ | 0 | 12 / 9 / 48 s |
| EgoNN | 0 | 62 / 4 / 66 s |
| same-data runner, main lane (8 jobs) / EgoNN lane (8 jobs) | 0 | 168 s / 189 s |
| ImLPR plan, descriptors, rows | 0 | 1 s, 45 s, 2 s |
| UniLGL single / 10 scans | 0 | 91 s / 585 s |
| SegMap native / same / 10 scans | 0 | 478 s (rerun with `--odo A`; first run 191 s without query rows) / 300 s / 404 s |
| MapClosures native / same (`--odo A`) | 0 | 905 s / 572 s |
| row gate | 2 (SegMap native missing), after the rerun 0: 54 row files | 1 s |

The "other" parts (322 DCC02 queries against the Town01 map) were slow because DCC02 came from the NAS at 0.5-2 MB/s;
once the scans were in the page cache the same part took 38-66 s for most baselines.

### 10.1 Estimate for the Town run (per truth mode)

Scale from the sample: map about 32 times larger (10,000 entries against 310), own queries about 400 times more
(8,200 against 20), the DCC02 part unchanged. Rough wall times, NAS on the fast path (about 100 MB/s):
loader checks 10 min; rotation rule 1.5 h (GICP over both sequences); truth session check 3 h (10 s per query, 8
processes); maps, accumulation and fixed-F files 1 h; ours 2-3 h; Scan Context, BTC, BEVPlace++, EgoNN 2-3 h together;
STD 2 h if it stays below 10 GB (section 9.3); same-data runner 1 h; ImLPR 1 h; UniLGL 3-5 h (10 scans dominate);
SegMap three forms 6-9 h; MapClosures two forms 4-8 h. Total about 25-35 h of wall time for one truth mode, and the
same again for a second mode if the author wants baselines on both (the pose-free shared caches are not rebuilt). The
largest unknowns: SegMap, MapClosures and UniLGL 10 scans scale with the map length in ways the sample does not show,
and the NAS speed (on 2026-12-27 it alone made the DCC02 parts 20-30 times slower).

Disk: the sample used 1.9 GB of shared caches and 1.5 GB per tree on the T9, 47 MB on the repository disk. The Town
estimate of section 8 stands: about 25 GB on the T9 per truth mode plus 5 GB shared (key-frame clouds, truth cache,
landmark files); the chain stops below 80 GB free on the T9 and 10 GB on the repository disk.

### 10.2 Open for the author (not decided here)

- Primary result row; the repair rule text for a failed row (protocol section 10).
- Whether the baselines run in both truth modes (the chain supports one tree per mode).
- The rule's thresholds (section 9.1) as a log entry in protocol section 10 before the run; the sample cannot pass the
  pair minimum, and only a relaxed test (minimum 250) showed the flip path: outcome flip, C pitch 1.64 deg, yaw 0.01 deg,
  check passed.
- SegMap values by rule or by the MulRan copy; the ImLPR k = 15 row; statistical tests of the bound.
- STD memory on Town01 (section 9.3).
- Passing `--odo A` to SegMap native (done in the chain, as for MapClosures; confirm).
- The frozen SegMap and MapClosures chains that log every job as `exit 0` (left unchanged; the held-out chain works
  around it).
