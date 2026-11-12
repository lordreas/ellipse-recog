# Demo status

State of the multi-modal phase that started on 2026-11-12. Only the lead session writes this file.
A verdict is entered after the lead session has checked the number itself (column "checked").

States: `todo`, `running`, `done`, `failed`, `dropped`, `later`.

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
| L1 | 6-DoF votes (position cells, then orientation agreement); row with gravity | engine | running | | | |
| L2 | Covariance: sigma(range) per object, covariance per tuple (3D, 2D), covariance gate in the lookup | prob | running | | | |
| L3 | Weighted votes: count / agreement / likelihood | prob | running | | | |
| L4 | Likelihood decision; sample-efficiency curve; margin best to second group | prob | running | | | |
| L5 | Scale: normalised descriptor / scale term / scale as a vote dimension | engine, prob | running | | | |
| L6 | 2D variant: astrometry quad, votes in (x, y, heading) | engine | running | | | |
| L7 | Triples with gravity | – | later | | | |
| L8 | Freeze the best combination, one run on the test split | – | later | | | |

## Visual-inertial, EuRoC (V)

| ID | Step | Agent | State | Verdict | Evidence | Checked |
|---|---|---|---|---|---|---|
| V1a | Submodule `external/okvis2-x`, branch `wip/lf/localization` (local, not pushed) | lead | done | added at `devel-submaps-ros` 3acf2a41, independent copy | commit of 2026-11-12 | yes |
| V1b | Build, EuRoC runs, trajectory error | okvis | done | OKVIS2-X built (preset `minimal`, no LibTorch, no RealSense); 11 sequences run; position error after final optimisation 1.3-9.7 cm, causal 2.7-9.9 cm | `data/work/demos/euroc/okvis/ate_table.csv`; 4 sequences recomputed by the lead | yes |
| V1c | Export: landmarks, observations per keyframe, covariance per landmark, causal snapshots | okvis | done | final map, observations, causal snapshots per keyframe, covariance per landmark (with poses fixed, and marginal from the full-graph Jacobian); largest sd per landmark 6-13 cm (median); OKVIS changes: one new app, one export function | `data/work/demos/euroc/okvis/README.md`; diff in the submodule reviewed, not yet committed | files and diff yes; marginal covariance no |
| V2 | Submaps, truth between sequences, found-again share, pose-search bound | vio | running | | | |
| V3 | Engine: fixed radius / covariance gate / weighted votes; 6 DoF | vio | running | | | |
| V4 | Unknown scale per window | vio | running | | | |
| V5 | Feature-only baseline | vio | running | | | |

## Satellite images, VIGOR (G)

| ID | Step | Agent | State | Verdict | Evidence | Checked |
|---|---|---|---|---|---|---|
| G1 | Mosaic, metric frame, label accuracy; panoramas turned by a random angle per query | sat | running | | | |
| G2 | Landmarks in both views (ground-plane range from the camera height) | sat | running | | | |
| G3 | Found-again share and pose-search bound | sat | running | | | |
| G4 | Engine in 2D with scale: inside the tile, then over the mosaic | sat | running | | | |
| G5 | Feature-only baseline | sat | running | | | |

## Floor plans, Hilti-Trimble (F)

| ID | Step | Agent | State | Verdict | Evidence | Checked |
|---|---|---|---|---|---|---|
| F1 | Data for two floors, bag reader, lens model, plan landmarks from the DXF | floor | running | | | |
| F2 | Landmarks per image without odometry: vertical edges, wall outline from floor and ceiling contact | floor | running | | | |
| F3 | Found-again share and pose-search bound | floor | running | | | |
| F4 | Engine in 2D with scale; other floors as "not in map" | floor | running | | | |
| F5 | LiDAR corner detector | – | dropped | no raw LiDAR in the data (user, 2026-11-12) | | |

## Forest (D)

| ID | Step | Agent | State | Verdict | Evidence | Checked |
|---|---|---|---|---|---|---|
| D1 | TreeLoc++ code and data, its numbers reproduced | forest | running | | | |
| D2 | Generic object extractor on DigiForests scans (no tree-specific feature) | forest | running | | | |
| D3 | Engine on the tree observations of TreeLoc++, same metrics | forest | running | | | |

## Visualisation (X)

| ID | Step | Agent | State | Verdict | Evidence | Checked |
|---|---|---|---|---|---|---|
| X0 | Boreas viewer: camera view no longer moves (fixed bounds, landmarks clipped to the image) | lead | done | runs on 4 queries of `vote-val`; not yet looked at by the user | `viz/play.py` | yes |
| X1 | Common rerun player and static figures for all demos | viz | running | | | |
| X2 | Boreas: vote cloud and groups in the viewer | viz | running | | | |
| X3 | EuRoC recording and figures | viz | running | | | |
| X4 | VIGOR recording and figures | viz | running | | | |
| X5 | Floor-plan recording and figures | viz | running | | | |

## Decisions and events

- 2026-11-12: plan approved by the user. OKVIS2-X as a submodule on `wip/lf/localization`, EuRoC as the
  dataset, no OKVIS on the fisheye cameras, datasets may be downloaded, forest branch runs at low priority.
- 2026-11-12: VIGOR panoramas are north-aligned (centre column = north); every query panorama is turned
  by a random angle that the method does not get.
