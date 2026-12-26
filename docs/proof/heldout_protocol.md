# Held-out test on HeLiPR Town01 -> Town02: protocol (version 1, 2026-12-26)

Status: version 1, committed before any HeLiPR scan or truth file was read by any project file. Nothing of this
protocol has run. Open paper item M27, review experiment E1 (`kb/critique/review_sim_2026-12-26.md` F1, C3).
Entries marked **CHOICE** had no mechanical rule in the repository. Each is fixed here by a rule that needs no result.
The author may change a CHOICE until the first Town file is read; every change is logged in section 10 with its date.
After the first Town file is read, no entry changes.

## 1. Purpose and what "held-out" means here

- Purpose: one result of the final design on data that no choice of the method has seen. The protocol, the method
  commit and every input value are committed first; the test runs once; every outcome is reported.
- Held-out set (user decision 2026-12-26): HeLiPR (Jung et al., IJRR 2024), Ouster OS2-128 only. Map: Town01
  (2023-07-18, evening). Queries: Town02 (2023-07-31, day).
- What the project has seen of HeLiPR before this commit:
  - The data set paper (`kb/papers/jung2024helipr.md`): sensors, routes, truth method, Table 5 (Scan Context, RING++,
    BTC, LoGG3D-Net on Town01-03).
  - Papers that report other methods on Town: ImLPR, HeLiOS, InLiER, MapClosures (Livox), SOLiD (section 6.3).
  - The public pages: format, truth file names, sequence list. No numbers of ours.
  - A one-minute sample of Roundabout01 (another sequence, not part of the test): on disk now only its calibration
    files and `inspva.csv` (3,005 rows). It may be used to write and check the loader (section 8). No answer of
    any method on the sample is scored.
  - Every other HeLiPR sequence stays unopened.
- Not seen: any Town scan, any Town truth row, any answer of any method on HeLiPR.

## 2. Frozen state

- Method commit: the commit that holds this file (to be recorded). The last commit that changed method code is
  3cef3928 (repair A, 2026-12-25); F: 02f6ed6d and 5e099a7c. Run commit = protocol commit + the loader commits only.
- Frozen paths (no change in the run, checked by `git diff <protocol commit> <run commit>`): `src/ellipse_recog/`,
  `configs/lidar_benchmarks/unified.toml`, `scripts/lidar_benchmarks/{lc,map_null,xs,xs_eval}.py`,
  `scripts/final_f/`, the baseline runners and their frozen JSON files. The only allowed change in these paths is an
  added data-set entry (a class and a name in a lookup table) that leaves every existing entry unchanged.
- Fixed values of the final design (source: `kb/results/00_method.md` 3-8, `docs/map_null.md` 13, 15, 17,
  `src/ellipse_recog/core/map_statistics.py` lines 19-32, `configs/lidar_benchmarks/unified.toml` row `ours_uf_car`):

| Group | Values |
|---|---|
| Objects | horizontal range 2.5-100 m; ground grid 2.0 m; height band 0.3-6.0 m; voxel 0.15 m; link clip(0.3 + 0.012 r, 0.3, 0.9) m; at least 6 voxels, footprint <= 4.0 m, height >= 0.25 m |
| Top-view corners | range 1-40 m; 0.15 m pixels; bands 0.5-2.0 and 2.0-5.0 m; Harris block 5 px, k 0.04; peaks > 0.1; suppression 1.0 m |
| Map | keyframe every 2 m (truth poses, map builder only); merge 0.6 m per type; kept if seen in >= 2 keyframes |
| Triples, key | k = 8 neighbours; within 25 m; span 4-40 m; 5-number key; stop list 20 % in 1.6 m cells; query cap 1,024; slack 0.6 m |
| Lookup, vote | radius 0.8; read cap 256 per sub-cell; 4,000,000 candidates; fit gate 0.5 m; bins 3 m / 10 deg; 50 hypotheses |
| Refinement | pooled fit radii 4.0 / 0.8 / 0.8 m; regroup 1.5 m; group count 0.8 m; final refit 0.4 m |
| Count check | first 5 hypotheses; gate 1.5 m; count radius 0.3 m; 8 moved copies (6 m shifts, 90/180/270 deg); other place 5 m |
| Map-only step | views with >= 10 landmarks; exclusion 30 m; tail start 90 %; sigma >= 0.25; at least 20 views (accumulated 100) |
| Decision | S >= 3 and G >= 3 (eps 1e-3); F >= 3.7 |
| Accumulated query | one earlier scan per 10 m back to 60 m; 64 corners per earlier scan; at most 2,000 landmarks; window exclusion 30 m |
| Odometry | scan-to-scan GICP, 0.25 m voxels, 20 neighbours, correspondences 1.0 m, 30 iterations, guess repair A (`lc.odo_chain`) |

## 3. Data

- Files per sequence under `/mnt/ugnas/Datasets/helipr/<seq>/`: `LiDAR/Ouster.tar.gz`, `LiDAR_GT/Ouster_gt.txt`,
  `LiDAR_GT/global_Ouster_gt.txt`, `Calibration/*.txt`, `Inertial_data/inspva.csv`, `stamp.csv`. The scans are
  unpacked beside the archive on the NAS (user decision 2026-12-26: download to the NAS and run from it).
- Scan format (public toolbox code, not a page text; to be read from the sample): per point x, y, z, intensity
  (float32), t (uint32, ns from the scan start), reflectivity, ring, ambient (uint16); 26 bytes; file name = stamp in ns.
- Map: every Town01 scan with truth; keyframes every 2 m of truth path (`data.keyframes`, the rule of every set).
- Queries: one per 1 m of truth path of Town02 (`sampled(step=1.0)`). Rule of the nearest set: MulRan across
  sessions and Sejong (same scanner maker, map session against a later session), `lidar_benchmarks.md` B.1.
- Every query is scored. No in-map label by distance. Positive (form a): a map keyframe within 5 m.
- Out-of-map queries: Town02 queries more than 50 m from every Town01 keyframe (car rule, `calibration.md` 1);
  accumulated line also > 120 m (`numbers.md` 1.8). Counted from the truth before any method runs.
- Control queries: **CHOICE**. Fixed (the Sejong rule, `baseline_scale.md` 5, `01_protocol.md` 4): every 10th
  Town02 query against the MulRan DCC01 map, and every 10th MulRan DCC02 query against the Town01 map. Reason: the
  Town data hold one place; DCC01 is another place recorded with an Ouster, built with the same row `ours_uf_car`,
  with map-only files of both rows on disk. Alternative: a map of another HeLiPR place (needs one more download).
- Direction (same / opposite heading at the nearest map keyframe, the Road Trip rule): the data paper reports
  reversed paths. Fixed: a second split of every Town table by direction; the total stays the main row.

## 4. Scanner-dependent settings for the OS2-128

How the existing sets got their values:

- Car values (row `ours_uf_car`): frozen on Boreas Glen Shields (Velodyne Alpha Prime, 128 rings, -25 to +15 deg)
  in November 2026 (`00_method.md` 1). Applied without change to KITTI (HDL-64E, `kitti_baselines.md` 1.3: "no value
  is changed for the HDL-64E"), MulRan and Sejong (OS1-64, `lidar_benchmarks.md` B.1: "the values of
  `kernels_gs.toml` unless development shows a failure"), Road Trip (Boreas) and as the base of the forest row.
- NCLT values (row `ours_uf_nclt`: `min_points` 4, `link_slope` 0.04, `ground_cell` 1.0): tuned on the NCLT
  development sessions after a first test run with the car values (`nclt_diagnosis.md` steps 2-4). Not a rule.
- Code default: `lc.unified` (`scripts/lidar_benchmarks/lc.py` 588-595) gives `ours_uf_car` to every data name
  except `nclt`. The GPU objects front-end has the car link fixed (`objects_gpu.py` 40). No written rule maps ring
  spacing or field of view to a value. No table of per-set settings exists besides the two rows.

| Setting | Value for HeLiPR | Rule | Source |
|---|---|---|---|
| Front-end and engine values | row `ours_uf_car` unchanged | **CHOICE**, fixed: car values on every scanner without own development data; same row as the other Ouster sets | `lc.unified`; `lidar_benchmarks.md` B.1 |
| Points removed | no return (0, 0, 0); within 1 m of the sensor | MulRan / NCLT loader rule | `data.py` `Mulran.scan` |
| Range limits | objects 2.5-100 m, corners 1-40 m (OS2-128 reaches 200 m) | unchanged values | `00_method.md` 3 |
| Scan frame (known vertical) | **CHOICE**, fixed: scan as recorded in the Ouster frame | car rule: KITTI, MulRan, Road Trip read an upright car LiDAR as recorded; levelling (NCLT) only for a non-car platform | `data.py`; `00_method.md` 2 |
| De-skew | **CHOICE**, fixed: none (points as recorded) | MulRan rule (raw Ouster scans, reference time = scan time) | `data.py` `Mulran`; `deskew_check.md` |
| Reference time (repair A) | file stamp of the scan | MulRan / NCLT rule (`ref_times = times`) | `lc.ref_times` |
| Intensity, reflectivity | not read by ours | ours reads positions and the type label only | `00_method.md` 14 |
| Scan rate | 10 Hz (data paper) | no value depends on it except repair A (time ratio) | `jung2024helipr.md` |
| Map keyframes, query spacing | 2 m / 1 m of truth path | rule of every car set | section 3 |
| Accumulated window, odometry | as section 2 | frozen values | `map_statistics.py` 32 |
| Columns per ring, mounting height, tilt of the Ouster frame | to be read from the sample | report only; no value depends on them | - |

- Scan frame, detail: the IMU-to-Ouster rotation of the sample calibration differs from identity by about 1.3 deg
  in heading and 0.5-0.8 deg in roll and pitch (`IMU_Ouster_extrinsic.txt`). The tilt of the Ouster frame against
  gravity is to be read from the truth of the sample and reported. Tilt test (`tilt_test.md` 6): within 2 deg the
  single scan loses 2-13 % of its found answers, no control answer. Not used: rotating every scan by the
  calibration chain (INS-IMU, IMU-Ouster) into the INS frame.
- De-skew, detail: the public toolbox offers a de-skew by B-spline of the truth trajectory; that uses truth and is
  not allowed. The alternative causal form is the odometry-rate de-skew of `deskew_check.md` (iii) (within 0.4 % of
  the stored Road Trip result); it is not part of the design on the car sets, so no de-skew is applied.
- Not decidable before the sample: whether the scans are raw (per-point time present) or already de-skewed.

## 5. Truth

- File: `LiDAR_GT/Ouster_gt.txt` of each sequence (time, x, y, z, qx, qy, qz, qw; per-LiDAR pose at the scan time; all
  sequences of a place in the frame of sequence 01, origin at its start; public "sequence" page). **CHOICE**, fixed: the local file
  `Ouster_gt.txt`, not `global_Ouster_gt.txt` (UTM; the page names it `global_sensor_gt.txt`).
- Per scan: the truth row with the same stamp; else linear position and slerp rotation; scans more than 50 ms outside
  the truth stamps dropped (MulRan rule). Which frame the pose refers to: to be read from the sample.
- Accuracy: not stated by the authors (RTK INS, B-spline per LiDAR). The 2 m limit must stand above it.
- Checks before any method runs (truth and sensor data only; reported in full):
  1. Frame check on the sample (the reader check of `nclt_diagnosis.md` 1a): a scan at its truth pose against the
     joined neighbouring scans; share of points within 0.3 m at the truth, turned by 90 deg, mirrored.
  2. Local against global file: one rigid transform per sequence; the same transform for Town01 and Town02.
  3. Session check: the procedure of `scripts/proof/truth_fix.py` unchanged (grid search +-12 m, three GICP stages,
     two starts, both within 0.5 m and 1 deg, fitness >= 0.5, keyframe within 15 m), run on every Town02 query
     against the Town01 keyframes within 30 m. Start: the stored truth only. The constant `GRID_ZMIN = -1.2 m`
     (points below the sensor left out) depends on the mounting height; fixed: unchanged.
- Rule fixed in advance: every table gives the counts against the stored truth and, beside them, against the
  corrected truth (queries with status `ok`; the others keep the stored truth). **CHOICE**, fixed: the stored truth is the
  headline (published, no processing of ours); the corrected column is the second column in every table, whatever
  the offset.

## 6. Methods

### 6.1 Ours
- `ours_uf` (single scan) and `ours_ufa` (accumulated query, repair A odometry), each with two tests and with F.
  Map-only step on Town01 (both rows, modes `f3`, `f3_accr`) and on the control maps that lack a file.

### 6.2 Baselines
Every baseline of the car tables (`paper_tables.md` "Terms"), native row and, where the car tables have one, the
row with the same joined scans as `ours_ufa` (`baselines_same_and_mapthreshold.md` 1; same repair-A odometry):

| Baseline | Rows | Weights (trained on) | Threshold rule |
|---|---|---|---|
| BEVPlace++ | native, same data | released, KITTI 00 | Sejong rule: MulRan across-session value (58) |
| EgoNN | native, same data | released, MulRan Sejong + Apollo-SouthBay | Sejong rule (99) |
| ImLPR | native | released `ImLPR_default.pth`, **HeLiPR Ouster DCC04-06, KAIST04-06, Riverside04-06** | Sejong rule (mxs value) |
| UniLGL | single scan, 10 scans | released, MCD, Snail, Garden | Sejong rule (`unilgl_frozen.json` mxs 508) |
| Scan Context | native, same data | none | Sejong rule (0.8398) |
| STD, BTC | key frames of 10 scans | none | Sejong rule (0.8289, 0.7778) |
| SegMap | native, same data, 10 scans | released `segmap64`, KITTI 05, 06 | Sejong rule |
| MapClosures | native, same data | none | Sejong rule (> 5, > 4 inliers) |

- Threshold rule, **CHOICE**, fixed: the Sejong precedent (`01_protocol.md` 8.1: a set without development data
  takes the MulRan across-session values). R100 (oracle) beside it, as in the car tables.
- Scanner inputs of the baselines, **CHOICE**, fixed: UniLGL intensity factor 1/8 (the other Ouster set);
  ImLPR input: the authors' HeLiPR-Ouster reader and k = 8, its native setting; EgoNN ground cut: its MulRan
  loader value; BEVPlace++, Scan Context, STD, BTC: values of their car rows.
- No training, fine-tuning or threshold choice of any method on HeLiPR.

### 6.3 Disclosure: methods that saw HeLiPR
- ImLPR: weights trained on HeLiPR Ouster (DCC, KAIST, Riverside 04-06; not Town); its authors report results on
  Town01-03 Ouster (`jung2025imlpr.md`). Same authors as the data set. Its HeLiPR rows are not unseen for ImLPR.
- MapClosures: its authors report Town01 with the Livox Avia (`gupta2024effectively.md`), not the Ouster.
- Not our baselines, for the related work: HeLiOS (trained on HeLiPR 04-06, tested on Town01-03), InLiER (Town01-02),
  SOLiD (Town01-02), LoGG3D-Net (HeLiPR training on its project page; data paper Table 5).
- No other baseline's training data or paper uses HeLiPR (`benchmark_datasets.md` table: SOLiD only of 18 methods).

## 7. What is reported, whatever the outcome

- Per row: found / near / wrong / refused over all own queries; answers to control queries; answers to out-of-map
  queries; false = wrong + control; false with near; recall forms (a), (b), (c); R100; recall at 99.9 / 99 %.
- Classes (`paper_tables.md` "Terms"): found within 2 m and 5 deg (full 3-D angle); wrong beyond 15 m; near all other
  answers. Row "near counted as false" for every method.
- Fall-off: found / near / wrong / refused per band of the distance to the map drive (0-5, 5-15, 15-30, 30-50,
  50-200, > 200 m; `falloff_f.md`).
- Intervals: block bootstrap by places of 50 m x 50 m (4,000 resamples, seed 20261226), exact Clopper-Pearson bounds
  for the false-answer rates (`intervals_and_negatives.md`).
- Comparison rule: ours ahead / on par / behind a baseline by the 95 % interval of the paired difference by places;
  the 2 % rule beside it.
- Run time per query: median and 90 % value, full chain, exclusive GPU lock (`runtime_f.md`). Map size per km.
- Both truths (section 5), the truth-check statistics, the count of dropped scans, every repeat (section 8).
- What the result is compared with, **CHOICE**, fixed now: the held-out false-answer counts (control and out-of-map
  queries, and wrong answers) are read against the upper 95 % bounds of the same lines of the car sets. If a count
  lies above its bound, the paper states that the rate of the car sets does not carry over to this set (review C3).
  The found counts are read against the range of the six car sets; a value below the lowest car set is stated as such.

## 8. Rules of the run

- One run per method and row. Order: loader checks, truth checks, maps and map-only steps, then all queries; rows are
  scored only after every row is written.
- Faults that may be repaired: faults of the data interface found by checks that read no answer on a Town query:
  the loader on the sample (format, frame check, stamps), the Town01 map (landmarks per view, map view against the
  joined scans), the map-only statistics, crashes and limits of memory. A repair changes only the loader. Each repair
  and each repeat is logged in this file with date, commit, cause and the check that found it.
- A fault found after a row is scored: repaired, run again, and both results reported.
- Never changed: any value of section 2, any threshold of section 6, the classes, the truth rule of section 5.
- Who looks: until the scoring, no one reads labels, errors or counts of Town queries; logs show run progress only.
- Commit ids to record: protocol commit, loader commits, run commit, commit of the result tables; the SHA-256 of the
  two `Ouster_gt.txt` files and of the two archives.
- Loader to add (not written): class `Helipr` in `scripts/lidar_benchmarks/data.py` (`n`, `scan`, `uid`, `poses`,
  `times`, `ref_times`, `sampled`, `MAP = 'Town01'`, `TEST = ('Town02',)`, `control_map`), its name in `DATA`, a bench
  name in `scripts/final_f/ff.py` `DATA` and in the readers of `map_null.py` / `xs_eval.py` / `ff_table.py`, the raw
  reader for ImLPR (`riv`), and the baseline loaders. Work outputs under `data/work/demos/lidar_benchmarks/helipr_xs/`.

## 9. Not covered

- One city, one place (Town: alleys 3-15 m wide, many moving objects), one map and one query session, 13 days apart,
  summer; no season change (NCLT and MulRan have 1-13 months).
- One scanner type, of the maker of MulRan's scanner; spinning, 128 rings, narrow vertical field (22.5 deg).
- One rule for new scanners (car values) is tested, not a range of values; a failure of the front-end on the OS2-128
  and a failure of the method cannot be told apart from this run.
- RTK INS truth without stated accuracy; MulRan-type session offsets possible (section 5).
- No loop-closure task, no joint map beyond Town01, no other HeLiPR LiDAR (Aeva, Livox, Velodyne).
- ImLPR is not held out on HeLiPR (section 6.3).
- About 8,200 queries and 820 control queries (route lengths of the data paper); intervals stay wide for rare events.

## 10. Log of changes and repeats

- 2026-12-26: version 1 committed. No HeLiPR scan or truth file read. On disk: the sample's three calibration files
  and `inspva.csv`.
