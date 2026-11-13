# Demo status

State of the multi-modal phase that started on 2026-11-12. Only the lead session writes this file.
A verdict is entered after the lead session has checked the number itself (column "checked").

States: `todo`, `running`, `done`, `failed`, `dropped`, `later`.

## Summary, state of 2026-11-12 18:00

All agents have delivered. Every number in this section was recomputed by the lead session from the
per-query files, unless it is marked "agent".

| Demo | Result on the reporting data | Wrong answers | Reading |
|---|---|---|---|
| LiDAR, Boreas, test split | triples with the known vertical (frozen): 3,818 of 3,827 in-map queries found (A 100, B 100, B2 100, C 99.9, D 99.5%); frozen quads `ours_vote`: 3,712 | 0; 0 of 615 not-in-map answered | the claim holds and improves; one geometric stage reaches the level of the two-stage method with BEVPlace++ |
| Visual-inertial, EuRoC, 3 s windows | triples with the IMU vertical: 100 of 182 in room V2, 118 of 616 in the Machine Hall; OKVIS own place recognition 56 and 331; image retrieval with feature matching 100 and 344; BRISK matching 146 and 312 | tuple hash 0 in map, 0 of 1,819 not-in-map answered, 5 of 537 cross-session; image retrieval 8; BRISK 18 | works in the room at the level of the feature baselines with zero wrong; far behind where landmarks are far (found again 27%) |
| Satellite images, VIGOR, flat 1 km area | inside the matching tile 14 of 463 found (0.40 m median error); whole area 2 of 463 | 0; 1 of 150 from outside answered | proof of concept only; the front-end gives 11 landmarks per panorama, 29% found again against 13% chance |
| Floor plans, Hilti-Trimble, one fisheye instant | 23 of 1,067 accepted (0.13 m, 0.5 deg median); best group correct without rejection for 336 | 0 | proof of concept only; the facade grid matches itself turned by 90 deg, so right and wrong poses score alike |
| Forest, Wild-Places, trees of TreeLoc++ | between sessions 543 of 543 found (541 with the 4-DoF fit); TreeLoc++ first answer 537 of 558 | 0; TreeLoc++ 21 | better than the specialised method on its own tree observations; only 2 of its 12 session pairs could be run |
| Forest, DigiForests, generic objects | across sessions 282 of 591 found with a line frozen on another plot | 8 outside the 3D limit (agent: all correct in 2D) | no tree feature is needed; height and levelling are the weak points |

What the day showed about the method:

- **Triples with the known vertical** (item L7, L8) are the main gain. Boreas validation with 100 / 50 / 30% of
  the query objects: 385 / 312 / 180 found against 368 / 193 / 37 for the frozen quads, 0 wrong in every row.
- **6-DoF votes** cost a little on Boreas (365 against 368 with soft votes and regrouping) and are the general path.
- **Covariances** do not help as a lookup gate: on Boreas 369-371 against 368; on EuRoC the gate equals a fixed
  radius of 0.10 m, and the OKVIS covariance shape needs more candidates than a ball (agent). A round sigma
  that grows with range is the best model. Likelihood vote weights help only with few landmarks and quads
  (Boreas, 30% of the objects: 67 against 37).
- **Scale** can be unknown: normalised descriptor or scale as a vote dimension keep 341-352 of 368 on Boreas
  and 90 / 65 / 94 against 109 / 84 / 99 on EuRoC, with 0 wrong in map.
- **Repetition is not resolved by the geometry** where the landmarks are of one kind on a regular grid (floor
  plan) or few (VIGOR). Typed landmarks and the ratio rule help a little on VIGOR and not on the floor plan.
- **The track filter** does not predict which visual landmarks are found again; range, OKVIS quality and
  covariance size do (agent).
- **A decision line does not transfer** between data sets, and on EuRoC not from the tune to the report part
  without wrong answers, except for the triples with the plain line.

Time per query on the idle machine (PyTorch engine, median; `data/work/demos/_status/idle_timings.log`):
Boreas quads 16.2 ms and frozen triples 16.0 ms (the kernel version of the quads takes 2.4 ms from scan to
pose); EuRoC triples 10.5 ms, quads 15.2 ms, quads with the 8 nearest 42.3 ms; forest 9.3 ms; floor plan
engine 21.2 ms; VIGOR 126 ms per panorama, of which the engine takes 7.3 ms.

Open decisions for the user: one frozen run of the triples on the hold-out sets; triples as the main Boreas
row; a kernel version of the triples.

Figures: `data/work/demos/_viz/` (overview, votes, comparison with baselines, floor-plan coverage) and the
rerun recordings under `data/work/demos/<demo>/rerun/`.

## The four demos and what each must show

| Demo | Data | Must show |
|---|---|---|
| LiDAR, cars | Boreas | the current pipeline: objects from the LiDAR point cloud, same modality for map and query; state-of-the-art performance, short run time, view independence |
| Visual-inertial | EuRoC with OKVIS2-X | the same mechanism works on image features aggregated over a short horizon; does the covariance handling make a difference |
| Satellite images | VIGOR | the same mechanism reduced to 2D (astrometry quad) works for place recognition without satellite positioning; object extraction that matches across modalities |
| Floor plans | Hilti-Trimble 2026 | proof of concept with fisheye images only; localisation in the plan by hashing alone, without OKVIS or odometry |

Forest (DigiForests, TreeLoc++) is a side branch, not a demo.

## Principles

- One engine (`src/ellipse_recog/core/`) does all matching and all place-recognition logic. A demo only
  has a front-end that produces landmarks (`core/types.py`). The tuple code is shared in two variants:
  3D (the current descriptor) and 2D (astrometry quad).
- Each demo first measures two things with ground truth, before any hashing:
  - found-again share: at the true pose, the share of query landmarks with a map landmark inside the
    gate, next to the chance level (the same share at wrong poses);
  - pose-search bound: the share of queries for which the true pose scores highest over a grid of poses.
    No retrieval on these landmarks can find more.
- Values are tuned on one part of the data and reported on another part.
- A wrong answer is worse than no answer. Every found rate comes with the number of wrong answers.
- Repetition (crosswalks, column grids) is treated as the test where the geometric hash must beat
  feature-only methods. The margin of the best group over the second-best group is reported, not gated.
- Every demo has a rerun recording and static figures in one common style.

## Engine, tested on Boreas (L)

| ID | Step | Agent | State | Verdict | Evidence | Checked |
|---|---|---|---|---|---|---|
| L0 | Engine interface; engine reproduces `ours_vote` on Boreas validation | engine | done | same result as `ours_vote` on all 523 validation queries: same status, 368 answers, largest pose difference 1.4e-13; map tuples identical (1,896,835) | run `engine-val` against `vote-val` | yes |
| L1 | 6-DoF votes (position cells, then orientation agreement); row with gravity | engine | done | Boreas validation, 414 in map, 109 not in map; found: (x, y, heading) votes 368; 6-DoF votes 351, with soft votes and regrouping 365 (no assumption about the vertical); votes with gravity 354, with a 10 deg tilt gate and regrouping 365; all rows 0 wrong, 0 not-in-map answered. Plain 6-DoF cells lose queries because the height of a vote from four nearly coplanar objects spreads over cells | `data/work/demos/boreas/results/{planar,full,full_soft2_rg3,gravity,gravity_tilt10_rg15}.csv` | yes |
| L2 | Covariance: sigma(range) per object, covariance per tuple (3D, 2D), covariance gate in the lookup | prob | done | Boreas validation, 414 in map, 109 not in map; covariance gate (sigma by range, x1.25) with the count line: 369-371 found against 368, 0 wrong, at 2.3 times the candidates | `data/work/demos/prob/results/` | yes |
| L3 | Weighted votes: count / agreement / likelihood | prob | done | Boreas validation, 414 in map, 109 not in map; weighted votes do not help with all objects: agreement weights 359-364, likelihood weights 358-365 (radius lookup), against 368-369 with counts; 0 wrong in all rows | `data/work/demos/prob/results/`, `m3_analysis.md` | yes |
| L4 | Likelihood decision; sample-efficiency curve; margin best to second group | prob | done | Boreas validation, 414 in map, 109 not in map; likelihood decision 361-371 against 368-371 for the count line: no gain. With few objects the likelihood vote weights help: 50% of the objects kept 227 found against 193, 30% kept 67 against 37 (each with the line of its full-query calibration); 0 wrong, 0 not-in-map answered in all rows. Same validation queries for calibration and report | `data/work/demos/prob/results/*k30*`, `*k50*`, `m4_*.md` | yes |
| L5 | Scale: normalised descriptor / scale term / scale as a vote dimension | engine, prob | done | Boreas validation, 414 in map, 109 not in map; 3D: a scale error of 5% or more breaks the metric descriptor (0-44 found); normalised descriptor 341-352 found, scale as a vote dimension 342-352, 0 wrong, for factors 0.8-1.25. 2D: 318-336 found with 3-15 wrong on the 3D line (agent: 217-231 with 0 wrong on a 2D line). Scale term (agent, offline, random factor per query): 354 at sigma 0.1 against 348 normalised, with a smaller margin; 1 wrong at sigma 0.2. The scale term gives no gain over the normalised descriptor | `data/work/demos/boreas/results/m4_*.csv`, `data/work/demos/prob/m5_analysis.md` | normalised and scale vote yes; scale term no |
| L6 | 2D variant: astrometry quad, votes in (x, y, heading) | engine | done | Boreas validation, 414 in map, 109 not in map; 2D quad on the objects without height: the right group is found as often as in 3D, but the count separates worse: 378 found with 16 wrong and 7 not-in-map answered on the 3D line; 368 with 2 wrong and 1 at a 0.5 m count radius. Agent: zero wrong needs its own line, then 333 found. One radius for all 5 quad numbers is unusable; the quad coordinates are scaled by 20 m | `data/work/demos/boreas/results/2d_q20*.csv` | counts yes; recalibrated line no |
| L7 | Triples with gravity: 3 landmarks, 5 invariants with the known vertical; engine option, off by default | engine | done | Boreas validation (414 in map, 109 not in map), votes with gravity, regrouping, scans as recorded (not levelled), frozen line 20 + 0.16 N; every row 0 wrong and 0 not-in-map answered. Found with 100% / 50% / 30% of the query objects: frozen quads 368 / 193 / 37; quads with likelihood vote weights 365 / 227 / 67; quads with gravity 365 / 199 / 43; triples with the 5 nearest 380 / 291 / 126; triples with the 8 nearest 385 / 312 / 180. Agent, with lines recalibrated to a margin of 1.5 over every false group: quads 369 / 217 / 57, triples 5 nearest 368 / 317 / 149, triples 8 nearest 387 / 333 / 217. With all objects the triples with the 5 nearest have a smaller margin (1.30 against 1.65) and give no gain at equal margin; the 8 nearest keep the margin (1.51). Cost: 43-91 candidates per lookup against 21.5. EuRoC tune part (176 pairs, line for zero wrong on tune): triples with the 5 nearest 121 found against 109 for quads; with the 8 nearest 100. Triples give 9-28 times the correct candidates, but their poses are coarse (short spans), so a group at the truth rises only from 120 to 135-141. No covariance and no scale option for triples yet | `data/work/demos/boreas/results/l7_*.csv`, `data/work/demos/euroc/results/l7_tri_*.csv` | yes |
| L8 | Freeze the triples variant (8 nearest, gravity votes, line with margin 1.5) on validation; one run on the test split; hold-out not run | engine | done | Frozen as `ours_engine_tri`: triples with the 8 nearest, votes with gravity, regrouping, line 24 + 0.13 N (margin 1.51 on validation, 387 of 414 found, 0 wrong). Test split, one run: found A 100, B 100, B2 100, C 99.9, D 99.5% (3,818 of 3,827 in-map queries; `ours_vote` 3,712), 0 wrong answers, 0 of 615 not-in-map answered; (0.25 m, 2 deg) before / after ICP: A 100/100, B 100/100, B2 99.4/100, C 97.9/98.2, D 98.1/99.5. Assumption: the LiDAR z axis is the vertical (tilt 1.6 deg median). Hold-out not run; PyTorch engine only, 32-45 ms per query under load | runs `engine-tri-val`, `engine-tri-test-{ab,c,de}`; `configs/boreas/engine.toml`; `docs/boreas_log.md` | yes |
| L9 | Kernel version of the frozen triples variant (`ours_gpu_tri_live`): same answers as the PyTorch engine on validation and test, time from scan points to pose | kernels | done | `ours_gpu_tri_live`: the frozen triples in custom CUDA kernels with live object extraction. Same answers as the PyTorch engine: validation 523 of 523 queries with the same status, largest pose difference 3.3e-13; test split 4,442 of 4,442 with the same status, 1.4e-12; 3,818 of 3,827 found, 0 wrong, 0 of 615 not-in-map answered. Agent timing on the idle machine, 523 validation queries, scan points to pose, median / 99th percentile / maximum: triples 1.78 / 2.16 / 2.81 ms (extraction 0.71, lookup 0.12, votes 0.32, groups 0.14); quads under the same conditions 2.24 / 3.27 / 3.60 ms; PyTorch engine 16.8 ms. The quads kernel method is unchanged (same 523 statuses, differences at 6e-14 m). Repetition of the timing by the lead is running | runs `gpu-tri-val`, `gpu-tri-test-{ab,c,de}`; `src/ellipse_recog/gpu/cuda/triples.cu`, `backend_tri.py`; `data/work/bench/query_tri_validation.jsonl` | equality yes; timing being repeated |

## Visual-inertial, EuRoC (V)

| ID | Step | Agent | State | Verdict | Evidence | Checked |
|---|---|---|---|---|---|---|
| V1a | Submodule `external/okvis2-x`, branch `wip/lf/localization` (local, not pushed) | lead | done | added at `devel-submaps-ros` 3acf2a41, independent copy | commit of 2026-11-12 | yes |
| V1b | Build, EuRoC runs, trajectory error | okvis | done | OKVIS2-X built (preset `minimal`, no LibTorch, no RealSense); 11 sequences run; position error after final optimisation 1.3-9.7 cm, causal 2.7-9.9 cm | `data/work/demos/euroc/okvis/ate_table.csv`; 4 sequences recomputed by the lead | yes |
| V1c | Export: landmarks, observations per keyframe, covariance per landmark, causal snapshots | okvis | done | final map, observations, causal snapshots per keyframe, covariance per landmark (with poses fixed, and marginal from the full-graph Jacobian); largest sd per landmark 6-13 cm (median); OKVIS changes: one new app, one export function | `data/work/demos/euroc/okvis/README.md`; diff in the submodule reviewed, not yet committed | files and diff yes; marginal covariance no |
| V2 | Submaps, truth between sequences, found-again share, pose-search bound | vio | done | Agent numbers. Found again within 0.1 m at the true pose (3 s windows): V1 78%, V2 69%, Machine Hall 27%; chance at most 3%. Pose-search bound with gravity: 97% (V1, V2), 68% (Machine Hall); without gravity 93%, 94%, 61%. The track filter does not move the found-again share (V1 0.77 to 0.83 while the landmarks drop from 237 to 55; causal 0.72 to 0.73); range, OKVIS quality and the covariance size predict it (AUC 0.6-0.7), track length does not (0.5). Machine Hall landmarks are far (median range 6.1 m against 3.2 m). V1 and V2 are one room in two sessions; the truth between them was refined on landmarks (5-6 cm). The EuRoC truth body frame is rotated against the OKVIS body frame by up to 5.5 deg per sequence; corrected | `data/work/demos/euroc/diag/`, `bound/`, `frames/` | no |
| V3 | Engine: fixed radius / covariance gate / weighted votes; 6 DoF | vio | done | One query list for all methods (176 tune and 798 report in-map pairs, 537 cross-session pairs, 1,819 not in map), 3 s windows. Found tune V1 / report V2 / report Machine Hall; wrong in map on report; not-in-map answered; wrong among cross-session pairs. Lines: (a) zero wrong among the tune answers; (b) above every false group of the tune part; (c) 1.5 times above (fixed beforehand by the lead; too strict here). (b) and (c) were added after (a) was seen. Final query side, line (a): quads 6-DoF votes 82 / 49 / 72, 0, 0, 0; quads with IMU vertical 109 / 84 / 99, 1, 0, 3; same with the 8 nearest 134 / 122 / 183, 8, 5, 15; triples 121 / 100 / 118, 0, 0, 5; covariance gate 115 / 97 / 110, 1, 0, 2. Line (b): quads 8 nearest 101 / 56 / 76, triples 100 / 59 / 77, covariance gate 101 / 64 / 78; 0 wrong in map, 0 not-in-map, 0-1 wrong cross-session. Line (c): 32-39 / 7-11 / 4-6. Causal query side (a robot has no final optimisation of the window): triples line (a) 130 / 102 / 144 with 4 wrong in the Machine Hall and 7 cross-session; line (b) 120 / 85 / 76 with 1 and 1; quads 8 nearest line (a) 144 / 122 / 156 with 20 wrong. Pose error of found answers 2.6-4.2 cm, 0.5-0.6 deg. The covariance gate equals a radius of 0.10 m (112 / 95 / 113) | `data/work/demos/euroc/results/*.csv`, `scripts/vio/final_table.py` | yes |
| V4 | Unknown scale per window | vio | done | Query windows scaled by a random factor between 0.7 and 1.4; normalised descriptor, scale as a vote dimension, scale gate; quads with IMU vertical, line (a): 90 / 65 / 94 found (metric reference 109 / 84 / 99), 0 wrong in map, 0 not-in-map answered, 2 wrong cross-session. Agent: scale error of found answers 0.4% median | `data/work/demos/euroc/results/scale_grav_tilt_t5.csv` | yes |
| V5 | Feature-only baseline | okvis, vio | done | Same query list and limits. OKVIS own place recognition: tune 92/176, report 387/798 (V2 56/182, Machine Hall 331/616), 0 wrong. BRISK matching with 3D-3D RANSAC: 153/176, 458/798 with 18 wrong and 3 not-in-map answered. Image retrieval with feature matching: 140/176, 444/798 with 8 wrong. The cross-session counts of the two OKVIS baselines still use the uncorrected truth | `data/work/demos/euroc/results/baseline_*.csv`, `visual.csv` | yes |
| V6 | Covariance question: does the estimator covariance help (tune part, room V1) | prob | done | Agent numbers, tune part only. The OKVIS covariance as a lookup gate needs 1.5-25 times the candidates of a ball at equal recall; a round sigma that grows with range is the best model (1.6-2.7 times fewer candidates than the ball). End to end the covariance gate finds the same as a radius of equal recall and takes 5 times longer. Vote weights change the found count by about 2 with the standard tuples. The lever is denser tuples (every 3 of the 8 nearest) with the tilt gate: found with 0 wrong, 3 s windows 133 of 170 against 109, 2 s 123 against 91, 1 s 88 against 50 | `data/work/demos/prob/euroc/calib.md`, `m3_windows.md` | no |
| V7 | Object front-end: SAM 2.1 segments, stereo depth, CLIP vector; same engine, same query list | lead | done | 2 Hz frames, about 30 objects per 3 s window (OKVIS landmarks: 127-155). Plain line from tune (zero wrong on tune), found / wrong: V1 tune 124/176, 0; V2 41/182, 3; Machine Hall 129/616, 7; cross 11/264, 6 and 3/273, 0; not in map 7 of 1,819 answered. Margin line 1.0: 103, 31 (1 wrong), 111 (0 wrong), not in map 3. Landmark triples on the same lists: 121, 100, 118 (margin 1.0: 100, 59, 77), 0 wrong. Of the 10 wrong in-map answers, 9 are at the right place (0.16-0.38 m or 6-10 deg). Found again within 0.2 m (median per query): V1 0.73, V2 0.48, MH 0.20 (landmarks 0.94, 0.91, 0.51); chance level 0.02-0.05 (landmarks 0.03-0.12). CLIP as a pair check (cosine 0.85) does not help: MH 137 with 12 wrong. Landmark ICP after the answer does not repair the near misses (2-5 landmark pairs in the Machine Hall). Engine 9 ms per query; SAM 2.9 s per frame, 6 frames per window | `scripts/vio/objects_extract.py`, `objects.py`, `objects_found.py`, `refine_icp.py`, `configs/euroc/objects.toml`, `results/obj_t8*.csv` | yes |

## Satellite images, VIGOR (G)

| ID | Step | Agent | State | Verdict | Evidence | Checked |
|---|---|---|---|---|---|---|
| G1 | Mosaic, metric frame, label accuracy; panoramas turned by a random angle per query | sat | done | Agent: tile scale 0.118 m per pixel, full grid of 165 x 147 tiles; labels agree with the mosaic to about 0.5 m where markings exist. Primary area: Mission, 1 km, flat; tune 392 and report 463 panoramas (VIGOR same-area lists). Above 8% slope the ground-plane range gives chance level | `data/work/demos/vigor/fig/`, `g3/` | no |
| G2 | Landmarks in both views (ground-plane range from the camera height) | sat | done | Agent: 11 landmarks per panorama. Found again within 1 m at the labelled pose, raw / after local alignment / chance: line ends of road markings 0.29 / 0.51 / 0.13; crosswalk stripe ends 0.52 / 0.73 / 0.004 (only 8 of 60 panoramas have them). Dropped below the 0.4 rule: painted symbols, kerb corners, manhole covers, facade feet against building footprints, trunk foot against crown centre, SuperPoint corners. Roofs are shifted by 0.2 m per metre of height | `data/work/demos/vigor/g3/`, `scripts/vigor/g3_kinds.py` | no |
| G3 | Found-again share and pose-search bound | sat | done | Criterion not met (11 landmarks, 29% found again against 13% chance). Agent: pose-search bound 8% inside the tile, 3% over the area; the true pose is among the groups of the engine for 89 of 463 (tile) and 21 of 463 (area). Above 8% terrain slope the ground-plane range is at chance level | `data/work/demos/vigor/g3/` | no |
| G4 | Engine in 2D with scale: inside the tile, then over the mosaic | sat | done | Typed landmarks (line ends, stripe ends), kind-consistent matching, count line and ratio rule, calibrated for zero wrong on tune. Inside the matching tile: tune 10/392, report 14/463 found, 0 wrong, median error 0.40 m, all at intersections with crosswalks. Whole 1 km area: tune 4/392, report 2/463, 0 wrong, 1 of 150 panoramas from outside answered. Without kinds and ratio: tile 10/463. Agent: more kinds per panorama do not resolve repetition at equal landmark count | `data/work/demos/vigor/results/k2__e2d_kind_{tile,area}*` | counts yes |
| G5 | Feature-only baseline | sat | done | Published numbers only (no per-panorama results): fine localisation inside the tile, unknown heading: CCVPE median 1.4 m; whole VIGOR map, known heading: 30-40% within 1 m. Not on the same panorama set or criterion | agent list of sources in `_status/sat.md` | no |

## Floor plans, Hilti-Trimble (F)

| ID | Step | Agent | State | Verdict | Evidence | Checked |
|---|---|---|---|---|---|---|
| F1 | Data for two floors, bag reader, lens model, plan landmarks from the DXF | floor | done | Data without login: plans, calibration, truth, floor 1 (3 runs), floor 2 (5 runs), 34 GB. Plan landmarks from the mask: floor 1 has 570 (131 wall corners, 28 wall ends, 353 column corners, 58 column centres), median spacing 0.40 m. Floors 1 and 2 share 91% of the column centres | `data/work/demos/floorplan/map_floor_*.npz` | no |
| F2 | Landmarks per image without odometry: vertical edges, wall outline from floor and ceiling contact | floor | done | Agent: one time instant, no odometry. Levelled panorama from both lenses (gravity from the IMU, 1.1 deg median), wall-floor boundary from a segmentation, range from the camera height. The camera height comes from the image alone (floor and ceiling contact, one building constant of 3.31 m, within 1.4-2.0%). Landmarks: facade columns, facade jambs, vertical edges; outline corners dropped (19% within 0.5 m, clutter). 15-70 landmarks per image. Two steps use all images of a run without poses: the mask of the rig and a per-run elevation correction | `scripts/floorplan/frontend.py`, `height_ratio.py` | no |
| F3 | Found-again share and pose-search bound | floor | done | Agent, per run at 0.5 m: found again 42-69% against 8-11% chance; pose-search bound 73% on the tuning run, 2-61% on the report runs (2% where the interior is finished, 16% in a cluttered dark run). Tuning run at 0.3 m: 49% found again, 5% chance, bound 67%: criterion met | `data/work/demos/floorplan/f3/` | no |
| F4 | Engine in 2D with scale; other floors as "not in map" | floor | done | Frozen: likelihood score and ratio rule, calibrated on the tuning run. Tune 9/129, report 23/1067 found, 0 wrong, median error 0.13 m and 0.5 deg; 15 of the 23 are in one run. Best group correct without rejection: 71/129 and 336/1067. Every looser rule gives 1-19 wrong answers on the report runs. Other-floor queries answered: 7/129 and 8/1067, at the true position: floors 1 and 2 cannot be told apart from one image. Agent: 438 of 740 wrong best groups are the facade grid matched to itself turned by 90 deg, 116 are shifts by the column period; typed landmarks do not help (54 of 58 columns are of one type); the scale gate raised best-group-correct from 235 to 327 | `data/work/demos/floorplan/results/C5L_final.csv`, `C5L_open.csv` | counts yes |
| F5 | LiDAR corner detector | – | dropped | no raw LiDAR in the data (user, 2026-11-12) | | |

## Forest (D)

| ID | Step | Agent | State | Verdict | Evidence | Checked |
|---|---|---|---|---|---|---|
| D1 | TreeLoc++ code and data, its numbers reproduced | forest | done | TreeLoc++ built and its numbers reproduced on the Wild-Places Venman data bundled with it (intra V03 R@1 0.951 against 0.940 in the paper). The truths of sessions V03 and V04 differ by a constant 0.48 m offset. T-RO not confirmed | `data/work/demos/forest/runs/treelocpp/` | no |
| D2 | Generic object extractor on DigiForests scans (no tree-specific feature) | forest | done | DigiForests, generic object extractor with other values only, no tree feature; scans levelled from their own ground and thin vertical clusters; 4-DoF fit; line frozen on plot M1. M1 (tune): 176/190 in-map found, 0 wrong. Plot D2 across sessions: 282/591 found, 8 outside the limit; inside sessions 236/521, 2 outside. The earlier 3D-fit setting found 89/591 and 121/521. Agent: all answers are correct in 2D; the misses are height errors of 1-2 m; in 10-17% of the scans of two sessions the levelling is off by more than 5 deg; a likelihood threshold does not transfer between plots | `data/work/demos/forest/results/d2g_*_frozen.csv` | counts yes |
| D3 | Engine on the tree observations of TreeLoc++, same metrics | forest | done | Wild-Places Venman, the tree observations of TreeLoc++, limits 1 m and 5 deg in 3D. Between sessions: engine 537/537 (tune) and 543/543 (report) in-map found, 0 wrong (3D fit); with the 4-DoF fit 537/537 and 541/543, 0 wrong. TreeLoc++ first answer 506 and 537 with 30 and 21 wrong. Within a session: 3D fit 321/355 and 322/377 with 27 and 34 outside the limit (all at the right place and heading, tilted 5-8 deg); 4-DoF fit 252/355 and 237/377 with 0 wrong. Agent: the tree heights of two passes disagree, so the 4-DoF fit loses a quarter of the answers. Only 2 of the 12 Venman pairs of the paper: the full data cannot be downloaded (quota of the host). **All 12 Venman session pairs** (data arrived 2026-11-12 20:20; automatic run, frozen settings of the tune pair, truth offset measured per pair), totals over the 11 report pairs, 5,583 queries: engine with the 3D fit 5,534 correct and 34 wrong; with the 4-DoF fit 5,453 correct and 25 wrong; TreeLoc++ first answer 5,278 correct and 305 wrong; TreeLoc++ with the score threshold of the tune pair 5,236 correct and 75 wrong. The wrong answers of the engine (mostly queries of V-01) are not analysed yet | `data/work/demos/forest/results/tuned_*.csv`, `grav_*.csv`, `summary_d3_grav.csv`, `venman_pairs.csv`, `venman_pairs_totals.csv` | counts yes (sums of the pair table) |

## Visualisation (X)

| ID | Step | Agent | State | Verdict | Evidence | Checked |
|---|---|---|---|---|---|---|
| X0 | Boreas viewer: camera view no longer moves (fixed bounds, landmarks clipped to the image) | lead | done | runs on 4 queries of `vote-val`; not yet looked at by the user | `viz/play.py` | yes |
| X1 | Common rerun player and static figures for all demos | viz | done | Common rerun player and static figures for 2D and 3D demos: overview of the four demos with checked headlines, three-panel votes figure per demo, comparison with baselines (Boreas validation and test split, EuRoC by place and cross-session, forest), few-landmarks curve, floor-plan coverage, hard cases. Each demo runs in its own process under the memory limit | `data/work/demos/_viz/*.png`; `src/ellipse_recog/viz/demo.py`, `figures.py`; `scripts/viz/make_all.py` | figures yes; recordings not viewed |
| X2 | Boreas: vote cloud and groups in the viewer | viz | done | Boreas recordings with the vote cloud (20 queries, sets B and D); test-split comparison figure with the frozen triples | `data/work/demos/boreas/rerun/`, `_viz/compare_boreas_test.png` | figure yes; recordings not viewed |
| X3 | EuRoC recording and figures | viz | done | EuRoC: recordings of the triples variant (3D map with covariance ellipsoids, camera image with the window landmarks, vote cloud), comparison figures | `data/work/demos/euroc/rerun/tri_t5_g32.rrd`, `_viz/compare_euroc*.png` | figure yes; recordings not viewed |
| X4 | VIGOR recording and figures | viz | done | VIGOR: recordings of the typed variant (tile and area), votes figure, hard case | `data/work/demos/vigor/rerun/` | figures yes; recordings not viewed |
| X5 | Floor-plan recording and figures | viz | done | Floor plan: one recording per floor of the frozen variant, coverage figure, hard case with the facade matched turned by 90 deg. DigiForests has no figures (its debug files do not name their map) | `data/work/demos/floorplan/rerun/`, `_viz/coverage_floorplan.png` | figures yes; recordings not viewed |

## Decisions and events

- 2026-11-13: V7 started on the user's request (SAM segments and CLIP features on EuRoC, all rooms). Main session only,
  no agents. Depth from the stereo pair (dense block matching), not from the OKVIS landmarks: a SAM segment holds
  1-2 OKVIS landmarks at the median segment size. Engine option `feat_min_cos` added (off by default) for the CLIP check.

- 2026-11-12: plan approved by the user. OKVIS2-X as a submodule on `wip/lf/localization`, EuRoC as the
  dataset, no OKVIS on the fisheye cameras, datasets may be downloaded, forest branch runs at low priority.
- 2026-11-12: engine options requested by the lead after the first results: tilt gate and 4-DoF fit with known gravity (EuRoC, forest), scale gate (VIGOR), kind-consistent candidates and counts (floor plan, VIGOR), ratio of the best to the second-best group as an ablation row.
- 2026-11-13 00:55: hold-out run of the frozen triples (user's go): H 1,340 of 1,352, HD 1,008 of 1,018 found, 0 wrong (`ours_vote` 96.3% and 96.5%; two-stage 99.85% and 99.80%). Run `tri-holdout`, checked.
- 2026-11-12 21:35: the user set the focus for 2026-11-13 on the LiDAR use case (more Boreas sequences, voting, all DigiForests sequences, all sequences of TreeLoc++), asked for no new agents for now and for care with limits. Running without an agent: a repetition of the kernel timing, then the download of the labelled WildScenes clouds (V-01, V-02, V-03, K-01, K-03) from the user's link list (`scripts/forest/fetch_wildscenes.sh`).
- 2026-11-12 20:28: the TreeLoc++ tree observations of Venman arrived; the 12 session pairs ran automatically.
- 2026-11-12 19:20: the agent `kernels` delivered the kernel version of the frozen triples (L9).
- 2026-11-12 18:15: started without waiting for the user, under the overnight working mode: (1) a kernel version of the frozen triples variant (new agent `kernels`, item L9); (2) the agent `forest` retries the TreeLoc++ data download every 30 minutes until 06:00 and runs the remaining Venman pairs if it succeeds. Not started: the hold-out run of the triples (needs the user's decision).
- 2026-11-12 18:10: the agent `viz` finished; its watcher keeps running and redraws figures when result files change (stop: `pkill -f scripts/viz/watch.py`).
- 2026-11-12 17:54: idle timings done (`data/work/demos/_status/idle_timings.log`).
- 2026-11-12 17:50: the agent `vio` delivered its final report. All agents except the figure watcher have finished. Idle timings of all demos started (`scripts/tools/idle_timings.sh`).
- 2026-11-12 17:45: L8 done: the frozen triples variant ran the Boreas test split once; evaluated by the lead session.
- 2026-11-12 17:27: the agent `engine` delivered L7 (triples with gravity) and was resumed for L8: freeze the triples variant on validation, one run on the Boreas test split. The hold-out sets stay untouched.
- 2026-11-12 17:06: the agent `forest` delivered its second report (4-DoF fit on Wild-Places and DigiForests).
- 2026-11-12 16:57: the agent `floor` delivered its final report (floor plans).
- 2026-11-12 16:56: the cause of both crashes is found: the calibration script of the agent `prob` kept all (probe, map tuple) pairs of every window in memory. It is rewritten (peak 1.9 GB). The agent `prob` finished its EuRoC task; its values go to the agent `vio` for the report rows.
- 2026-11-12 16:50: the user approved L7 (triples with gravity); the agent `engine` was resumed for it. The agent `sat` delivered its final report (VIGOR).
- 2026-11-12 16:32: second crash. Cause of both (kernel log): one Python job of an agent grew to 52 GB of memory, at 16:22 and again at 16:32 after the first resume. Since 16:35 every agent job runs through `scripts/tools/mem_run.sh` (hard limit, at most 10 GB) and a watchdog kills repository processes above 16 GB (`data/work/demos/_status/mem.log`). The session runs from a shell in tmux since 16:37; the six agents were resumed again with the instruction to measure their jobs before restarting them.
- 2026-11-12 16:23: the host session crashed; all agents and their background processes were killed, files intact. The six running agents (vio, sat, floor, forest, prob, viz) were resumed at 16:30 from their saved transcripts. Agent ids and the rules file: `data/work/demos/_status/README.md`.
- 2026-11-12 16:30: the agent `prob` finished its Boreas work and got a second task: the covariance question on EuRoC (calibration of the OKVIS covariances, vote weights with few landmarks, a defect in the group choice with weights). The agent `viz` got corrections for the overview figure.
- 2026-11-12 16:15: the agent `engine` finished. The four requested options are in the engine (`max_tilt_deg`, `fit = 'gravity'`, `scale_gate`, `kind_match`, `min_ratio`), tested on synthetic data; the demos must measure them. The agent `okvis` finished both tasks.
- 2026-11-12: VIGOR area changed to a flat 1 km area (Mission); the student's validation split lies in hilly areas where the ground-plane range fails.
- 2026-11-12: VIGOR panoramas are north-aligned (centre column = north); every query panorama is turned
  by a random angle that the method does not get.
