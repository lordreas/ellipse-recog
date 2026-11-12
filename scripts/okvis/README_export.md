# OKVIS2-X export of one EuRoC sequence

Written by `scripts/okvis/run_export.sh <SEQ>` (agent `okvis`): `external/okvis2-x/build/minimal/okvis_app_export`
on `data/datasets/euroc/<SEQ>/mav0` with `external/okvis2-x/config/euroc/okvis2-export.yaml`, then
`scripts/okvis/convert.py`.

## Frames and units

- `W`: world frame of this OKVIS run (z up, gravity aligned, origin and yaw fixed by the first state).
  Every run has its own `W`; it is NOT the ground-truth frame. Align with the ground truth by
  `ate.json` (`R_GW`, `t_GW`: p_G = R_GW p_W + t_GW, fitted on the final trajectory) or by your own fit.
- `S`: IMU frame (= EuRoC body frame of `state_groundtruth_estimate0`). `C0`, `C1`: left and right camera.
- `T_WS`: pose of S in W, `p_W = R_WS p_S + t_WS`. Position `px py pz` [m], quaternion `qx qy qz qw`.
- Time: `t_ns` = EuRoC timestamp in nanoseconds (same clock as the image file names).
- Pixels: `u` right, `v` down, origin at the centre of the top-left pixel, distorted (raw) image coordinates.

## Files

| File | Content |
| --- | --- |
| `trajectory.csv` | causal trajectory: one row per processed frame, the state as published by the estimator right after that frame (no later information). Columns `t_ns, px, py, pz, qx, qy, qz, qw, state_id, is_keyframe, tracking_quality (0 good, 1 marginal, 2 lost), recognised_place (1 = loop closure at this frame)` |
| `trajectory_final.csv` | after loop closure and the final full bundle adjustment, every frame. Columns `t_ns, px..qw, state_id, ref_keyframe_id` (`ref_keyframe_id` is the keyframe the frame's relative pose is stored to; 0 if the frame itself is a state of the graph) |
| `trajectory_loopclosed.csv` | same format, after loop closure, before the final bundle adjustment |
| `keyframes.csv` | the states of the final graph (all frames that still carry observations: keyframes plus the last frames). `state_id, t_ns, px..qw` (final, after BA), `is_keyframe_causal` (keyframe flag at the time of the frame), `is_keyframe_final`, `n_obs` |
| `landmarks.csv` | final map: `lm_id, x, y, z` (in W, after final BA), `quality` (OKVIS landmark quality, 0..1), `n_obs` (observations = keypoints), `n_states` (distinct states that observe it), `cxx, cxy, cxz, cyy, cyz, czz` (the covariance of `covariance.npz` in m^2, NaN where not valid) |
| `observations.csv` | one row per observation in the final graph: `lm_id, state_id, t_ns, cam, u, v, kpt` (keypoint index in that image), `info_uu, info_uv, info_vv` (OKVIS information matrix of the reprojection error, 1/px^2) |
| `covariance.npz` | `ids` (L,), `cov` (L, 3, 3) in W [m^2], `info` (L, 3, 3) the summed J^T W J, `valid` (L,), `kind`, `note`. See below |
| `covariance_marginal.npz` | version 2: marginal covariance from the estimator's full graph. See below |
| `snapshots.npz` | causal landmark snapshots, one per keyframe. See below |
| `camera.json` | intrinsics, distortion (radialtangential k1 k2 p1 p2), image size, `T_SC` per camera (p_S = T_SC p_C), `T_BS` |
| `ate.json` | absolute trajectory error against the ground truth (rigid alignment, RMSE) for `causal`, `loopclosed`, `final_ba`, `keyframes_final_ba`; each entry has its own alignment `R_GW`, `t_GW` (p_G = R_GW p_W + t_GW, G = ground-truth frame); `timing` (seconds, under load) |
| `export_info.json` | counts and checks of the conversion (median reprojection residual, number of valid covariances) |
| `raw/` | the files written by the app (`final_map.g2o` holds keypoints with BRISK descriptors), the log, `timing.csv`, `observation_residuals.csv` |

## Covariance (`covariance.npz`, `kind = conditional_on_poses_v1`)

`cov = inv(sum over the landmark's observations of J^T W J)`, with `J = d(u, v) / d(p_W)` of the
pinhole + radial-tangential projection at the final (after final BA) landmark position, poses and
camera extrinsics, and `W` = the observation's information matrix from OKVIS. Poses are held fixed:
this is the triangulation uncertainty, not the marginal covariance of the estimator, and it ignores the
robust-loss weights. `valid = False` (and `cov = NaN`) where the summed information is singular.

## Marginal covariance (`covariance_marginal.npz`, `kind = marginal_full_graph_v2`)

From the Jacobian J of the OKVIS full graph after the final BA (all reprojection errors, all IMU
errors, the prior of the first state), written by the app (`raw/full_graph_jacobian*.bin`), and
`scripts/okvis/marginal_cov.py`: the 3 x 3 landmark blocks of (J^T J)^-1, by the Schur complement on
the states. Keys (all in W, m^2, rows in the order of `ids`):

- `cov`: the estimator's marginal, Jacobian with the Ceres robust-loss (Cauchy) weights. The gauge is
  OKVIS's first-state prior: position information 1e8 (sd 0.1 mm), yaw information 1e2 (sd 0.1 rad).
  The weak yaw prior adds a global rotation uncertainty about the first state: far landmarks get a
  large marginal from it.
- `cov_gauge`: as `cov`, but the yaw information of the first state raised to 1e8 (gauge fixed).
- `cov_noloss_gauge`: as `cov_gauge`, without robust-loss weights.
- `cond`: conditional on all states (H_ll^-1), with robust-loss weights.
- `valid` (L,): False (and NaN) where the landmark block H_ll is singular; these landmarks are
  left out of the Schur complement.
- `pose_ids`, `pose_pos_sd` (states, 3) and `pose_pos_sd_gauge`: marginal position sd of the states.
- `covariance_marginal_info.json`: medians and a check: `cond` without loss weights against
  `covariance.npz` (version 1, computed independently from the g2o information and the projection
  model in Python).

The marginal grows with the distance (in the graph) from the first state. For matching inside a
short window the conditional covariance (version 1) is the relevant local uncertainty.

## Causal snapshots (`snapshots.npz`)

At every keyframe `k` (time `t_k`) of the run, all landmarks whose latest observation (any frame,
keyframe or not) lies in `[t_k - 10 s, t_k]`, with the position as last published by the estimator
up to and including the frame at `t_k`. Landmarks that already left the estimator's optimisation
window keep their last published position. Nothing uses information after `t_k`.

- `kf_state_id` (K,), `t_ns` (K,), `T_WS` (K, 7) = `px py pz qx qy qz qw`: causal pose at `t_k`;
- `ptr` (K+1,): landmarks of snapshot `k` are rows `ptr[k]:ptr[k+1]` of
- `lm_id` (P,), `x` (P, 3) position in W as estimated at `t_k`, `quality` (P,),
  `last_obs_state_id` (P,), `last_obs_t_ns` (P,), `in_estimator` (P,) True if the landmark was
  still in the estimator's window at `t_k` (False: frozen estimate, or removed as an outlier);
- `n_frames` (P,), `n_keyframes` (P,): number of frames / keyframes that observed the landmark up to
  `t_k` (counted causally from the published latest observation; an observation later removed as an
  outlier is still counted). Only landmarks with `n_keyframes >= 1` can enter the final map: OKVIS
  drops the observations of non-keyframes, and a landmark seen only by non-keyframes disappears;
- `cov` (P, 3, 3) float32 [m^2] in W, `cov_n_obs` (P,): conditional covariance with the poses held fixed,
  inv(sum J^T W J) over the observations of the landmark by states with time <= `t_k` that are in the
  final graph (keyframes), J at the snapshot position and at the causal poses of those states
  (`trajectory.csv`). NaN where no such observation exists or the sum is singular (about half of the
  rows with `n_keyframes >= 1`: those landmarks do not reach the final graph). Not strictly causal:
  the set of observations is the one that survived to the final graph;
- `window_s` = 10. For a shorter window select rows with `last_obs_t_ns >= t_k - window`.

The ids are the ids of `landmarks.csv`; a snapshot landmark can be missing from the final map
(removed later as an outlier or never well triangulated).
