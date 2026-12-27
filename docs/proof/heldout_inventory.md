# Held-out inventory: what no run of this project has opened (2026-12-27)

Question of the author: one held-out test per data set (map and queries never opened by any run), so that after a
new freeze of the method each test runs once. Read only: file listings, sizes, docs, scripts, output folder names.
No scan or truth file of a sequence that looks unopened was read. Nothing under `helipr/Town01` or `Town02` was read
(names and sizes only). Public counts come from `kb/papers/*.md`, `kb/topics/rw_datasets.md` and
`docs/benchmark_datasets.md`; where a count or name is not there, the table says "not in our notes".

## 0. Terms

- **Opened**: a script, document or output folder names the sequence, or its scans or truth were read (also only
  to cut "unique road" for the map-size study).
- **Distractor part**: a piece of a sequence put into the joint maps of the 1,000 km map-size study
  (`data/work/demos/baseline_scale/plan_1000.json`, parts per test set). Landmarks of its scans were extracted and its
  truth poses were read. The folder `data/work/demos/baseline_scale/unique/` holds one truth-derived file
  `<data>_<seq>.npy` per sequence whose truth was read for this study.
- **Development**: used to choose a value or a rule. **Test**: own queries or map of a reported row. **Control**:
  queries run against the map of another place.

## 1. Main finding

- On our disks, three things are unopened: **MulRan Sejong03 scans** (archive `Ouster-003 (2).tar.gz`, 11.8 GB, in
  `/home/leonard/Downloads` only; never extracted), **HeLiPR** except the Roundabout01 sample (Town01 / Town02 are the
  frozen held-out test of `heldout_protocol.md`, not yet read), and nothing else. Every KITTI, MulRan (except Sejong03),
  NCLT, Boreas, Wild-Places and DigiForests sequence on disk is opened. The 1,000 km map-size study alone touched
  almost all of them.
- **Action before any clean-up of Downloads:** copy `Ouster-003 (2).tar.gz` to the NAS (`/mnt/ugnas/Datasets/mulran/`)
  before the file is deleted. It is the only unopened MulRan sequence on any disk.
- Unopened but downloadable: NCLT (17 sessions), Boreas Glen Shields 2020-2021 (22 sequences with public poses),
  three other `boreas-2022-08-05-*` sequences, HeLiPR (14 sequences besides Town01 / Town02), KITTI-360 (a separate
  release in the same city, same scanner type).
- Not possible: Boreas Road Trip (all 60 public sequences and 13 more drives are on disk and opened), Wild-Places
  (8 of 8 opened), DigiForests (all public plot-sessions opened), KITTI odometry (22 of 22 opened).

## 2. KITTI odometry

Public: 22 sequences, 00-10 with truth, 11-21 without public truth; SemanticKITTI poses for all 22
(`kb/papers/geiger2012ready.md`, `behley2019semantickitti.md`). On disk: all 22 (`/mnt/ugnas/Datasets/kitti_odometry`).

| Sequence | Use | Evidence |
|---|---|---|
| 00, 02, 05, 06, 08 | test (global localisation and loop closure); 00 map of the 1,000 km study; control maps | `kb/results/01_protocol.md` 4; `docs/kitti_baselines.md` 1.1 |
| 07, 09, 13, 15, 16, 18 | development (thresholds, controls 07 <-> 09, 13 -> 15 -> 16 -> 18); 09 also repair A | `docs/kitti_baselines.md` 11, 66; `01_protocol.md` 7 |
| 03, 04, 10 | development negatives (every 5th scan) | `docs/kitti_baselines.md` 11 |
| 01, 11, 12, 14, 17, 19, 20, 21 | distractor parts of the 1,000 km map (scans and poses read) | `plan_1000.json` (km per part: 01 9.9, 11 3.4, 12 8.3, 14 1.1, 17 3.5, 19 15.3, 20 2.8, 21 23.5); `unique/kitti_XX.npy` |

Baseline training: BEVPlace++ public weights on KITTI 00 (`kb/papers/luo2025bevplace.md` 34); SegMap weights on KITTI
05, 06 (`docs/baseline_segmap.md` 70).

**Unopened on disk:** none. **Unopened, downloadable:** KITTI-360 (a separate release, Karlsruhe, Velodyne
HDL-64E; sequences 00, 02, 04, 05, 06, 09 named in our notes, total count not in our notes; 119 GB for all raw scans,
poses 8.9 MB; account needed; `docs/benchmark_datasets.md` 302, 362).

**Proposal:** KITTI-360 loop closure (the KITTI loop-closure protocol: block map of earlier frames of the same drive,
100-frame exclusion) on 02 and 09, the two loop-closure test drives of LCDNet (`docs/benchmark_datasets.md` 210).
Map and queries come from the same unopened drive, so the pair is clean. Size: not in our notes (scan counts per
drive unknown); download only 02 and 09 plus poses and calibration. A KITTI-360 global-localisation split (first
frames map, later frames queries, BEVPlace++ form) can use the same two drives.
Limits: a new release, not KITTI odometry; same city and scanner type as the development drives; loop-closure only
(one drive), no across-session test; truth is the KITTI-360 vehicle poses (accuracy not in our notes); LCDNet trained
on KITTI-360 00, 04, 05, 06 (not one of our baselines).

## 3. MulRan

Public: 12 sequences (DCC, KAIST, Riverside, Sejong; 01-03 each; `kb/papers/kim2020mulran.md`). On disk: all 12; the
Sejong03 scans are only in `~/Downloads` (`docs/benchmark_datasets.md` 20-30).

| Sequence | Use | Evidence |
|---|---|---|
| KAIST01-03, DCC03, Riverside02 | test (loop closure); KAIST01-03, DCC01-03 Outram protocol | `01_protocol.md` 4, 6 |
| DCC01, DCC02, Riverside01, Riverside02 | test (across sessions); DCC01, Riverside01 control maps; DCC02 query set of the 1,000 km study | `01_protocol.md` 4, 6 |
| Riverside03 | development (loop closure, across sessions, F, tilt, sensitivity, type label) | `01_protocol.md` 4, 7; `docs/proof/sensitivity.md` |
| all nine above | distractor parts of the 1,000 km map | `plan_1000.json`; `unique/mulran_*.npy` |
| Sejong01, Sejong02 | test (Sejong01 map, Sejong02 queries; controls against DCC01) | `docs/baseline_scale.md` 5 |
| Sejong03 | only the stamp file counted (27,215) and the first scan stamp of the archive read to name it; scans never extracted; no script reads `global_pose.csv`; no output names it | `docs/benchmark_datasets.md` 27; `scripts/baseline_scale/sejong_extract.sh`; `data/work/demos/baseline_scale/logs/sejong_extract.log` |

Baseline training: EgoNN public weights on MulRan Sejong (all except the Sejong01 / 02 test region) and Apollo-SouthBay
(`docs/baselines_extra.md` 32; `kb/papers/komorowski2022egonn.md` 37).

**Unopened on disk:** Sejong03 (scans; 11.8 GB archive in Downloads, about 27-30 GB unpacked; stamps, poses, GPS, IMU
on the NAS). **Unopened, downloadable:** none in MulRan. The HeLiPR sequences DCC04-06, KAIST04-06, Riverside04-06
drive the MulRan paths four years later with an OS2-128 (section 7).

**Proposal:** map Sejong01 (the stored map, unchanged), queries Sejong03, one per 1 m (Sejong rule); controls: every
10th Sejong03 query against the DCC01 map. Overlap: MulRan repeats each route three times (data set paper); Sejong
route 23.2 km (`docs/benchmark_datasets.md` 25). Expected about 18,000 queries (Sejong02 gave 18,235). Download: none;
copy the archive to the NAS first.
Limits: the map Sejong01 is opened (test map of the Sejong rows); only the queries are new. EgoNN was trained on
Sejong, so its row is not held out. Same scanner and city as the development sequence Riverside03. A fully clean MulRan
pair does not exist. Alternative with a clean map: HeLiPR DCC04 map, DCC05 / DCC06 queries (section 7), at the cost of
another scanner and ImLPR training data.

## 4. NCLT

Public: 27 sessions, 2012-01-08 to 2013-04-05, 147.4 km (`kb/papers/carlevaris2016university.md` 27). On disk: 10
(`/mnt/ugnas/Datasets/nclt`), 11-22 GB of Velodyne archive per session.

| Session | Use | Evidence |
|---|---|---|
| 2012-01-15 | test map; control map side; distractor part | `01_protocol.md` 4; `plan_1000.json` |
| 2012-02-04, 03-17, 06-15, 09-28, 11-16, 2013-02-23 | test queries; 02-04 query set of the 1,000 km study | `01_protocol.md` 4, 6 |
| 2012-05-26, 2012-08-20 | development (F, repair A, NCLT scanner values, tilt, sensitivity, cut map) | `01_protocol.md` 4, 7; `docs/nclt_diagnosis.md` |
| 2013-04-05 | spare session, run once against 2012-01-15 (result seen: 1,612 / 2 / 0, BEVPlace++ 2,490 / 34 / 0) | `docs/nclt_diagnosis.md` 192-200; `unique/nclt_2013-04-05.npy` |

Baseline training on NCLT: none of our baselines (BEVPlace++ KITTI 00, EgoNN Sejong / SouthBay, ImLPR HeLiPR, UniLGL
MCD / Snail / Garden).

**Unopened on disk:** none. **Unopened, downloadable:** 17 sessions. Named in our notes: 2012-01-08, 01-22, 02-02,
02-12, 02-18, 02-19, 03-31, 05-11, 2013-01-10 (`docs/benchmark_datasets.md` 397; carlevaris notes 27, 94); the other
8 names are not in our notes. Size per session not in our notes; our 10 archives are 11.0-22.1 GB (about 2.6-2.9 GB per
km).

**Proposal:** map 2012-01-22 (winter, snow on the ground like the stored map 2012-01-15; carlevaris notes 94); queries:
2012-02-18, 2012-03-31, 2012-05-11 and the later unopened sessions taken by one rule fixed before download (for
example every unopened session after 2012-06-01 whose length in Table 1 is at least 4 km). Overlap: each session
covers roughly the whole campus, and all sessions share one truth frame (data set paper p. 1, p. 13). Size: lengths
of these sessions are not in our notes (range 1.1-7.5 km); about 4-6 sessions at 11-22 GB each, 70-110 GB.
Limits: same campus and scanner as the development sessions; the NCLT scanner values (`ours_uf_nclt`) were tuned on
NCLT; truth is one SLAM over all sessions, accuracy not stated; the session paths vary, so the share of positives is
unknown before the truth is read.

## 5. Boreas Glen Shields (original Boreas, 2020-2021)

Public: 44 sequences; 31 Glen Shields sequences from 2020-2021 with public poses (map sequence included), 13 with
withheld poses (benchmark test, unusable); four `boreas-2022-08-05-*` sequences on other roads
(`docs/boreas_plan.md` 109-113; `kb/papers/burnett2023boreas.md`). On disk: 10 sequences.

| Sequence | Use | Evidence |
|---|---|---|
| 2020-11-26-13-58 | map of the city route (development area since November; Road Trip Glen Shields map); distractor part | `docs/boreas_plan.md` 174; `docs/boreas_rt.md` 12 |
| 2020-12-01-13-26, 2021-01-26-11-22, 2021-04-29-15-55 | query sets A / B2 / C (validation); TRAIN list of `scripts/boreas/sg_train.py` | `configs/splits/*/queries.csv`; `scripts/boreas/sg_train.py` 41 |
| 2021-07-20-17-33, 2021-09-14-20-00 | query sets (validation / freeway negatives); HOLD list of the same script | `scripts/boreas/sg_train.py` 42; `configs/splits/freeway/queries.csv` |
| 2021-02-02-14-07, 2021-08-05-13-34, 2021-11-23-14-27 | set H hold-out (validation), freeway negatives | `docs/boreas_log.md` 391; `configs/splits/both/queries.csv` |
| 2022-08-05-15-01 | set E (not in map), guard of other runs; distractor part | `docs/boreas_plan.md` 179; `docs/lidar_fw_opposite.md` 90 |

**Unopened on disk:** none. **Unopened, downloadable:** 22 Glen Shields sequences with public poses (names not in our
notes; the bucket listing `s3://boreas` gives them), three other `boreas-2022-08-05-*` sequences (other roads; whether
they overlap one another is not in our notes).

**Proposal:** map = one unopened 2021 Glen Shields sequence, queries = four to six other unopened Glen Shields
sequences of other seasons, chosen from the listing by a rule written before download (for example: the earliest
unopened sequence is the map, then one per season). Overlap: the route is driven the same way in every sequence, 88 %
of it in both directions (`docs/boreas_plan.md` 99-104). Size: route 7.94 km per sequence; about 1,600 queries per drive
at 5 m (Road Trip rule) or about 8,000 at 1 m. Download with per-file access (scans only): about 3.7 MB per scan
(Road Trip freeway measure, `docs/cross_dataset.md` 432); about 15 GB for the 2 m map keyframes and 6 GB per query
drive at 5 m, about 40-50 GB in total.
Limits: this is the development place. The engine values were set on this route (`01_protocol.md` 7), and the Road Trip
suburbs drives (2024-2025) drive it again. The test is held out in time and conditions only, not in place.

## 6. Boreas Road Trip (2024-2025)

Public: 60 sequences on 9 routes, 642.9 km (`kb/papers/lisus2026boreas.md` 13, 50). On disk: 73 drives of 2024-12 to
2025-09 (the 60 plus 13 more, for example 2025-07-18-10-00 and the extra drives of 2025-02-15 and 2025-02-22).

| Route (data set name) | Use | Evidence |
|---|---|---|
| suburbs, regional, industrial (our "Glen Shields" query drives, 33) | test queries against the 2020 map; 4 drives development of baseline threshold A; development of F and repair A | `docs/boreas_rt.md` appendix; `01_protocol.md` 5, 7 |
| tunnel (our "short road", 10) | test; development of the audit, F and repair A | `01_protocol.md` 7 |
| skyway (our "loop 2024-12-04", 5) | test; cause of repair A found here with the truth | `01_protocol.md` 7 |
| urban (our "loop 2025-08-06", 7), forest (our "loop 2025-07-18", 5 with 10-00) | test, locked for F, ran once | `01_protocol.md` 7 |
| farm (10) | test; three drives also controls on the freeway map | `docs/boreas_rt.md` |
| freeway (3) | test since November; map of the map-size study | `01_protocol.md` 7; `plan_1000.json` |

**Unopened on disk:** none (a grep of `docs`, `scripts`, `configs` for each of the 73 folder names finds every one: 71 in
`docs/boreas_rt.md`, the freeway drives 2025-08-13-07-54 and -11-52 in 15 files each). **Unopened, downloadable:** none in our notes.

**Proposal:** none clean. A Road Trip result after a new freeze is a re-run on seen data and must be reported as such.
The least exposed parts are the farm, urban and forest routes (ran once with the final design, locked for F) and the
farm and freeway for repair A, but their rows were read. The Aeva FMCW lidar of 31 sequences was never opened; it gives
a new sensor on seen places, not a held-out place.

## 7. HeLiPR (held-out set of `heldout_protocol.md`)

Public: Roundabout 3, Town 3, Bridge 4, KAIST / DCC / Riverside 3 each (04-06), four LiDARs each
(`kb/papers/jung2024helipr.md`). On disk: Town01, Town02 (calibration, `inspva.csv`, truth files; `LiDAR/` empty on
2026-12-27, download pending), `sample_Roundabout01` (one minute, 601 scans unpacked).

| Sequence | Use | Evidence |
|---|---|---|
| Town01 (map), Town02 (queries) | frozen held-out test, protocol 35916a04; no file read yet | `docs/proof/heldout_protocol.md` 1-3 |
| Roundabout01 (one-minute sample) | loader checks, truth-orientation study, smoke runs; no answer scored | `docs/proof/heldout_loader.md`; `heldout_orient.md` |
| Town03, Roundabout02-03, Bridge01-04 | never opened, not downloaded | no file names them |
| DCC04-06, KAIST04-06, Riverside04-06 | never opened, not downloaded; ImLPR training data | `kb/papers/jung2025imlpr.md` 31; `heldout_protocol.md` 144 |

Sizes: not in our notes (the Roundabout01 one-minute archive is 0.94 GB).

**Proposal:** keep Town01 -> Town02 as frozen. A second HeLiPR test on a new place: Bridge (Bridge01 and 04 run
reverse to 02 and 03; "many false positives" expected, data set paper p. vi), for example map Bridge02, queries
Bridge01, 03, 04. Limits: scanner OS2-128 is new for us (no development data; car values unchanged); ImLPR trained on
HeLiPR (other sequences); truth orientation needs the rule of `heldout_orient.md`, which was built on the sample.

## 8. Forests

| Set | Public | On disk | Use | Evidence |
|---|---|---|---|---|
| Wild-Places | 8 sequences (V-01..04, K-01..04) | all 8 | Venman: 11 test pairs and development pair q04_m03; Karawatha: BEVPlace++ retraining; V-01, V-03, V-04, K-01..03 distractor parts; truth of all 8 read | `docs/forest_map_rule.md` 47, 84; `docs/baseline_forest_retrain.md`; `unique/wildplaces_*.npy` |
| DigiForests | 7 plots in 2023-03; C1, D2, M2 also 2023-10, 2024-07 | all of these | C1 2023-10 development; C1 2024-07, D2, M2 test; m1, m3, m4 BEVPlace++ retraining; all 2023-03 plots distractor parts | `01_protocol.md` 6; `docs/baseline_forest_retrain.md`; `unique/digiforests_*.npy` |

**Unopened:** none, on disk or downloadable. **Proposal:** none within these sets. WildScenes (V-01..03, K-01, K-03)
covers the same forests and is not new data.

## 9. Other data on disk (not test sets of the paper)

- MCD `ntu_day_01, 02, 10` (UniLGL trained on ntu_day_01 and ntu_night_08; `docs/baseline_unilgl.md` 40), Oxford
  Spires (opened; distractor parts), PointNetVLAD Oxford (dropped). Not proposed.

## 10. Baseline training data (a held-out set for us can be training data for them)

| Baseline | Training data of the weights we use | Our sets inside it |
|---|---|---|
| BEVPlace++ (public) | KITTI 00 (3,000 frames) | KITTI global localisation maps include 00 |
| BEVPlace++ (our forest retrain) | Wild-Places Karawatha; DigiForests m1, m3, m4 | none of the forest test pairs |
| EgoNN | MulRan Sejong (except test region), Apollo-SouthBay | Sejong rows; proposal of section 3 |
| ImLPR | HeLiPR Ouster DCC04-06, KAIST04-06, Riverside04-06 | not Town; the HeLiPR MulRan-path option |
| UniLGL | MCD, Snail, Garden | none |
| SegMap | KITTI 05, 06 | KITTI global localisation 05, 06 |
| MapClosures, Scan Context, STD, BTC | none (no learning) | none |

## 11. What cannot be made clean

Choices already made after test rows were seen (`kb/results/01_protocol.md` 7; `docs/proof/design_changes_review.md`
7, 9, 10). A new held-out test checks them; it cannot undo them for the sets already run.

1. Engine values set on the Boreas city route (Glen Shields); count-check constants on Oxford Spires tuning.
2. NCLT scanner values tuned on the NCLT development sessions after a first NCLT test run with the car values.
3. Map-null rule made after 8 false answers of U on the car test sets (2026-12-05).
4. Rule A (own-map statistics on joint maps) chosen after the test table of `docs/map_null.md` 8.
5. Third test F: level 3.7 = largest development false answer + 0.3, chosen after the city-route false answers were
   known; the locked false answers (S, G) were on file one hour before the choice ("16 of 16 removed" holds by
   construction; review finding 7).
6. Repair A: its headline route (loop 2024-12-04) is the route where the cause was found with the truth (finding 9).
7. KITTI, MulRan and NCLT test sets were seen by three earlier variants; the freeway by the November designs; the
   forests by earlier engines.
8. Scoring choices fixed with the data in view: 15 m wrong line (no measured reason, M20), out-of-map radius 50 m / 200
   m, MulRan corrected truth (made after the near answers were seen).
9. Every sequence on disk, test or not, is in the 1,000 km study as map, query or distractor part.
