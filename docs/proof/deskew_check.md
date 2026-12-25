# M31: do the Road Trip results need the Applanix de-skew? (2026-12-25)

Question: the Road Trip scans are de-skewed with the body rate of the Applanix reference system, which a robot
without that system does not have. How much do the single-scan results of the frozen final design change without
it? Evaluation only: no change under `src/`, no threshold changed, no stored row or landmark file changed.

Commands:

```
scripts/proof/deskew_chain.sh                                            # all parts, then the tables
env -u PYTHONPATH uv run python scripts/proof/deskew_check.py table      # tables again from the stored parts
```

Rows, landmark files of the new variants and the table: `/media/leonard/T9/ellipse-recog/deskew_check/`.

## 1. Terms

- **Sweep**: one turn of the LiDAR (103.7 ms). Every point has its own time; in the scan file the times span about
  -52 to +52 ms around the file stamp (the stamp is the middle of the sweep).
- **De-skew**: move every point of a sweep into the sensor frame of one reference time, with a constant body rate
  (linear and angular velocity in the sensor frame) over the sweep. Without it, a point measured at time t sits
  where the sensor saw it at t; at 25 m/s the two ends of a sweep are 2.6 m apart.
- **Reference time** of a Road Trip scan: the stamp of the paired camera image (the nearest image, at most 60 ms
  away). The truth of a query is the Applanix camera pose at this time.
- **Applanix body rate**: the velocity and angular rate of the row of `applanix/lidar_poses.csv` at the LiDAR stamp
  of the scan (`PoseTable.body_rate`). It is reference-system data.
- **Odometry step**: `rel[k] = T_{k <- k-1}`, the scan-to-scan GICP odometry with guess A
  ([odo_fix.md](../odo_fix.md)), stored in `/media/leonard/T9/ellipse-recog/odo_fix/A/rel_<drive>.npy`.
- **Final design, single scan** (`ours_uf`): the frozen design of [map_null.md](../map_null.md) sections 13, 15
  and 17. **Two tests**: answer if S >= 3 and G >= 3. **Three tests**: in addition F >= 3.7. The map-only
  statistics of the freeway map are the stored ones (`data/work/demos/fp_audit/obj/rt_freeway_map_views.npz`).
- **Found / near / wrong / refused**: answer within 2 m and 5 deg of the truth / other answer within 15 m / answer
  more than 15 m from the truth / no answer.
- **Direction**: same or opposite heading to the map drive at the nearest map keyframe (per query).
- **Landmarks per scan**: the number of landmarks (objects and top-view corners) the front-end gives for the query
  scan (engine output `n`).

## 2. Where the de-skew is done

One function does it for every Road Trip scan: `Sequence.deskewed_scan` (`src/ellipse_recog/boreas/sequence.py`).
It reads the raw scan (x, y, z, intensity, ring, point time), takes the Applanix body rate of the scan's row
(`lidar.body_rate(i)`) and moves every point to the reference time (paired camera stamp) with the exact
constant-velocity formula `deskew` (`p_ref = exp((t_i - t_ref) xi) p_i`). Callers:

- **Queries**: `RT.Drive.scan` (`scripts/farm_check/rt.py`), used by `rt.run_queries` and `rt_night.py`; points
  closer than 1 m are then removed. The truth is `gt_T_map_lidar` = Applanix camera pose at the reference time.
- **Map**: `RT.build_map` -> `OursLC.build` (`scripts/lidar_benchmarks/lc.py`) reads the keyframe scans through the
  same `Drive.scan`, with the truth pose at the reference time as the keyframe pose. The map-only statistics use
  these map landmarks. So map and queries are de-skewed in the same way.
- **Odometry of the accumulated query** (also the source of variant iii below): `rt_night.FullDrive.scan` and
  `scripts/odo_fix/odo.py` register the scans of the same `Drive.scan`, so the stored GICP odometry ran on scans
  de-skewed with the Applanix rate.
- Other loaders (`submap/`, `scripts/boreas/sg_lib.py`, `scripts/commerge/`) use the same `deskew` with a motion
  source (Applanix or odometry); they are not part of the Road Trip rows.

The single-scan engine itself (`src/ellipse_recog/core/`) does no de-skew; it takes the points as given.

## 3. Sample and variants

- Route: **freeway** (map drive 2025-07-18-16-24, the stored map with one keyframe every 2 m, 20,011 keyframes;
  its scans are on the T9). It is the only Road Trip route with whole query drives in each direction. It is a
  locked route; this check chooses nothing, so it is used as it is.
- Query drives: **2025-08-13-11-52** (same direction as the map drive) and **2025-08-13-07-54** (opposite). Both
  have the stored A odometry.
- Queries: the stored 5 m selection, only scans whose file is on the T9. 2025-08-13-07-54: every 4th of 9,477
  (2,370 queries). 2025-08-13-11-52: only 3,536 of its 9,419 selected scans are on the T9 (the rest is NAS only), so
  all 3,536 are taken. By the per-query direction: 3,547 same (11 of them from drive 07-54) and 2,358 opposite.
- Speed at the sampled queries (Applanix): median 29.2 m/s (same) and 27.5 m/s (opposite). At this speed one sweep
  covers about 3 m.
- Query variants (the map, its statistics and every threshold stay as stored):
  - **(i) as stored**: `Sequence.deskewed_scan` (Applanix rate, to the camera time). Reads the stored landmark files.
  - **(ii) no de-skew**: the raw points. Their frame is the sweep middle (the LiDAR stamp), so the truth is moved
    from the camera time to the sweep middle on the evaluation side (Applanix rate, at most 52 ms). The labels
    against the unmoved camera-time truth are given as well.
  - **(iii) odometry rate**: the same de-skew to the camera time, with the rate of the last odometry step,
    `xi = log(T_{k-1 <- k}) / dt`, `dt` = step of the reference times. The step ends at the query scan, so it is
    causal. Where two scans pair with the same camera image (`dt` = 0), the last step with `dt` above 1 ms is used
    (as guess A of the odometry does). No Applanix data enter the query.
- Script code only: `scripts/proof/deskew_check.py` (variants, evaluation, tables) and `scripts/proof/deskew_chain.sh`
  (36 parts, each under the shared GPU lock and a 12 GB memory limit, then the tables). New landmark files go to
  the T9 folder above; stored files are only read.
- Check: variant (i) gives the stored S and the stored two-test label on 5,905 of 5,905 queries.

## 4. Results

Two tests (S >= 3, G >= 3):

| Direction | Variant | Queries | Found | Near | Wrong | Refused | Landmarks per scan (median) |
|---|---|---|---|---|---|---|---|
| same | (i) as stored (Applanix rate) | 3,547 | 3,351 | 0 | 0 | 196 | 598 |
| same | (ii) no de-skew | 3,547 | 2,083 | 0 | 0 | 1,464 | 601 |
| same | (iii) odometry rate (causal) | 3,547 | 3,336 | 0 | 0 | 211 | 598 |
| opposite | (i) as stored (Applanix rate) | 2,358 | 395 | 0 | 0 | 1,963 | 597 |
| opposite | (ii) no de-skew | 2,358 | 174 | 0 | 0 | 2,184 | 601 |
| opposite | (iii) odometry rate (causal) | 2,358 | 395 | 0 | 0 | 1,963 | 598 |

Three tests (+ F >= 3.7):

| Direction | Variant | Queries | Found | Near | Wrong | Refused | Landmarks per scan (median) |
|---|---|---|---|---|---|---|---|
| same | (i) as stored (Applanix rate) | 3,547 | 3,351 | 0 | 0 | 196 | 598 |
| same | (ii) no de-skew | 3,547 | 2,069 | 0 | 0 | 1,478 | 601 |
| same | (iii) odometry rate (causal) | 3,547 | 3,336 | 0 | 0 | 211 | 598 |
| opposite | (i) as stored (Applanix rate) | 2,358 | 395 | 0 | 0 | 1,963 | 597 |
| opposite | (ii) no de-skew | 2,358 | 172 | 0 | 0 | 2,186 | 601 |
| opposite | (iii) odometry rate (causal) | 2,358 | 395 | 0 | 0 | 1,963 | 598 |

- **(iii) odometry rate**: found 3,351 -> 3,336 (-0.4 %) same direction, 395 -> 395 opposite; 0 near, 0 wrong.
  69 of 5,905 queries change their three-test label (answer to refused and back). The odometry rate differs from
  the Applanix rate by a median of 0.08 m/s (95th percentile 0.20-0.28 m/s) and 0.53 deg/s (95th 1.6 deg/s). In 2
  queries no odometry step was usable (zero rate).
- **(ii) no de-skew**: found 3,351 -> 2,069 (-38 %) same, 395 -> 172 (-56 %) opposite (three tests). Every lost
  answer becomes a refusal: 0 near and 0 wrong in every row. 1,537 of 5,905 queries change their label. The number
  of landmarks does not change (median 601 against 598); the skewed geometry lowers the count of the pick.
  Against the unmoved camera-time truth, 73 found answers of the same direction become near (1,996 / 73 / 0 /
  1,478): the 52 ms between sweep middle and camera time is up to 1.5 m at this speed.
- Answer to the reviewer: the results need a de-skew, but not the Applanix rate. The constant-velocity rate from
  the robot's own last odometry step gives the stored numbers within 0.4 % of the found answers and no false answer.
  Without any de-skew the freeway loses 38-56 % of its found answers, but still gives no false answer.
- Scope: one route at high speed (about 28 m/s), where the skew is largest. At the lower speeds of the other routes
  the effect of the de-skew is smaller.

## 5. Not done

- **Map under variant (iii)**: not run. The map drive 2025-07-18-16-24 has no stored A odometry; the row would need
  the odometry over its 34,315 scans (about 1.5 h at one thread), new landmarks for 20,011 keyframes, a new map
  and its map-only statistics with the object count. Not cheap; the map stays as stored (Applanix de-skew).
- **Odometry free of the Applanix rate**: the stored A odometry ran on scans de-skewed with the Applanix rate
  (section 2). A fully independent chain would run the odometry on raw or self-de-skewed scans. The scans between
  the selected queries of drive 2025-08-13-11-52 are on the NAS only, so it was not run here. The effect on the step
  is of second order (the rate itself is an average over 104 ms), but it is not measured.
- Other routes and the accumulated query (`ours_ufa`) were not run.
- Nothing under `src/` changed; no variant needed a change there.
