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
   200 m, neighbour limit 15 m. `riv.SENSORS['helipr']` follows the protocol (k = 8); the source of k = 8 was not
   found here (the paper text is not in this checkout).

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
- Run time: session check about 10 s per query (8 processes: so- Scoring: `scripts/proof/heldout_eval.py` is written and checked on the stored Sejong rows (section 8).itten. The chain writes every row and then stops at the
  tables step until it exists.
- The control-map files of MulRan DCC01 are read from the car tables; the chain computes only missing ones.

## 7. The chain (written, not run)

`scripts/proof/heldout_chain.sh`. Refuses to start without both Town archives and truth files, while `gdown` runs,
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
