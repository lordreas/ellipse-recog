# Submaps on the query side and the map side

Agent "submap", night of 2026-11-17. Item S6 C of [scale_plan.md](scale_plan.md) and the user's decision D4:
the query may be a short submap of several scans with odometry; ablation scan to scan, scan to submap map,
submap to scan map, submap to submap. Frozen method: the triples `ours_engine_tri` with the decision without a
line (`decision = "nfa"`); the frozen line `count >= 24 + 0.13 N` is evaluated on the same groups. Choices are
made on Glen Shields validation only; Glen Shields test and the freeway are reported once.

Status: step 1 (construction) done; steps 2-5 below as they finish.

## 1. Submap construction

Code: [src/ellipse_recog/submap/](../src/ellipse_recog/submap/__init__.py) (construction),
[methods/ours_submap.py](../src/ellipse_recog/methods/ours_submap.py) (map variants and the engine call),
[scripts/study/lidar_submap_run.py](../scripts/study/lidar_submap_run.py) (driver: the standard runner passes
one scan, so submap queries need their own loop; rows in the runner's format, report by `eval.runner.finalize`),
[configs/boreas/scale_submap.toml](../configs/boreas/scale_submap.toml), tests in
[tests/test_submap.py](../tests/test_submap.py). The engine is unchanged.

**Query submap.** The scans within `length` metres of travel before the query scan, at least `spacing` metres
apart, the query scan last. Frame: the query frame of the runner (the query scan at its reference time, the
paired camera time), so the answer is the pose of the last scan and the evaluation is unchanged.

**Undistortion.** Every scan is de-skewed to the middle of its sweep (point time 0; the point times of a Boreas
scan run from -52 to +52 ms around the scan stamp) with the body rate of the motion source, then moved with the
relative pose of that source into the frame of the query scan's sweep middle, then by the rigid motion of the
query scan's body rate from its sweep middle to the query reference time. For the query scan this composition
equals `Sequence.deskewed_scan` exactly (test `test_last_scan_of_oracle_submap_is_the_query_frame`, 1e-4 m; an
earlier scan of the submap lands on the same structure, median nearest-point distance below 0.15 m). The
de-skew runs on the GPU (`submap.build.deskew_torch`, the formula of `boreas.sequence.deskew`, checked against
it to 1e-9 m).

**Motion sources** ([motion.py](../src/ellipse_recog/submap/motion.py),
[odometry.py](../src/ellipse_recog/submap/odometry.py)):

- *oracle odometry*: relative poses and body rates of `applanix/lidar_poses.csv`. Ground truth is used only for
  the motion inside the submap, never for the place. An upper bound for any odometry.
- *ICP odometry* (no ground truth): KISS-ICP was not installed. Four agents share one environment tonight, and a
  change of `pyproject.toml` and `uv.lock` re-syncs it under them. The odometry uses `small_gicp` (already
  installed) with the KISS-ICP recipe: scan to local map (VGICP against a Gaussian voxel map of 1 m; scan points
  every 3rd, downsampled to 0.5 m), constant-velocity prediction, every scan de-skewed with the odometry's own
  velocity (relative pose to the neighbouring scan divided by the stamp difference). It runs backwards in time
  from the query scan (pose of the query scan = identity), so it needs no start position and stops at its own
  travelled distance (submap length + 10 m). The first pair is registered three times to give the query scan a
  velocity for its own de-skew.

**Two forms** ([build.py](../src/ellipse_recog/submap/build.py)):

- form (i) `points`: accumulate the de-skewed points, extract objects once;
- form (ii) `objects`: extract objects per scan (de-skewed to its sweep middle), move the centroids, merge them
  with `landmarks.map.merge` (merge radius 0.6 m; an object must be seen in `min_obs` = 2 scans of the submap,
  which also removes most moving vehicles).

Object extraction: `landmarks.objects_gpu.ObjectsGPU` with the frozen values (same voxels, clusters and float32
positions as the processor version). 10 accumulated scans (2.1 million points) take 13 ms, 29 scans 71 ms; the
processor version needs 16 s for 10 scans.

**Map side.** Map keyframes only (Glen Shields 2 m apart; freeway about 2.6 m, the only scans on disk there),
ground-truth map poses (the map builder may read them).

- form (i) `points` (`submap.build.MapWindows`): windows of `length` metres of keyframes, one window every
  `length / 2` metres (half overlap), points accumulated in the frame of the keyframe nearest the window centre,
  objects extracted once per window, moved into the map frame, merged over windows (0.6 m; an object must be
  seen in `map_min_obs` windows, 2 unless stated). One engine view per window.
- form (ii) `objects` (`submap.build.window_views`): the objects of the frozen scan map; one view per window:
  the objects seen by at least `min_obs` keyframes of the window.

Maps and engine caches: `data/work/demos/scale/submap/maps/<map split>/<name>-<key>/`; query objects:
`data/work/demos/scale/submap/query_objects/`; runs: `data/work/runs/scale-s-*`.

**Check of the driver.** Scan to scan through the driver (run `scale-s-val-scan-scan`) reproduces `noline-val`
exactly: 384 of 414 in-map queries found with the decision without a line (A 68, B 21, B2 21, C 200, D 74), 387
with the line, 0 wrong, 0 of 109 not-in-map queries answered. Its oracle numbers equal those of the map agent
(set A: 68% of the query objects within 0.8 m, 14.1% of the query triples with a true hit).
