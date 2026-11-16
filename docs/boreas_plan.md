# Boreas evaluation setup — implementation plan

Status: plan agreed 2026-11-10 and revised the same day (every result is
reported before and after a common ICP, section 8.7; BTC and STD are git
submodules, section 8.6).
Implementation status (2026-11-11): M0-M6 done for sets A, B, B2; M7 partly
(sets C, D, E wait for their sequences). Results: [boreas_results.md](boreas_results.md);
deviations and every change inside `tuplehash`: [boreas_log.md](boreas_log.md).
This file is the single source of truth for the implementation. It is written for an implementer who has not seen the
discussion that produced it.

## 1. Goal and scope

Build a **strong, reusable evaluation setup** for single-frame place recognition
on the Boreas dataset, so that the algorithm can be changed later without
touching the evaluation. The algorithm itself is **not** to be redesigned in this
work: the existing 3D tuple-hash method is ported as-is and registered as
"Ours"; all baselines are implemented behind the same interface.

Deliverables:

1. A Boreas data layer (full sequences on local disk, no streaming).
2. One interface for every method: **one LiDAR scan + one aligned camera image
   in, pose in the map (or "not in map") out.** No pose prior of any kind.
3. A query runner with metrics, reports and resumable runs.
4. All methods in section 8 implemented behind that interface, including "Ours".
5. A playback visualisation: runs store only compact results; the player loads
   the image and point cloud from the dataset at playback time and overlays the
   results.

Task definition: this is **place recognition / global localization without a
prior**, deliberately not "localization" (which would start from a guess). The
query is a single frame; multi-frame windows are out of scope.

The research claim the setup must be able to test: retrieval on camera
appearance is view-dependent; retrieval on geometry with appearance as optional
evidence is not. Boreas has one forward camera, and almost every road of the
route is driven in both directions, so "same view" and "opposite view" queries
exist at the same places.

## 2. Working rules

- **Always run Python through `env -u PYTHONPATH uv run ...`.** This machine
  exports a ROS Jazzy `PYTHONPATH`; with it, `pytest` crashes while loading ROS
  plugins and ROS site-packages can shadow project dependencies.
- Baseline before any change: `env -u PYTHONPATH uv run pytest -q` passes
  107 tests at commit `7fb817b`. Keep them passing.
- Never pass ground truth to a method (section 6). Ground truth is only read by
  the map builder, the evaluator and the audit.
- Disk: check free space before any download or large cache write. Never delete
  files outside this repo and the configured data/work directories to make room.
  If space is missing, skip the step, continue with what does not need it, and
  report.
- Git: work on the branch `boreas-eval`. It exists and already holds this plan,
  `CLAUDE.md` and the two submodules. Commit at each milestone; the user
  authorised committing on this branch on 2026-11-10. **Never push** unless the
  user asks for it; they push on demand.
- Long jobs (downloads, landmark extraction, full runs) must be resumable and
  write a log file; run them in the background.
- Model weights and caches go under the work directory (`TORCH_HOME`,
  `HF_HOME` set to `<WORK_ROOT>/models`), not `~`.
- When a library API is uncertain, check the installed version's documentation
  or source instead of guessing. Versions seen on PyPI on 2026-11-10 are listed
  in section 13; several APIs (rerun in particular) changed recently.

## 3. Facts verified on 2026-11-10

Measured from the public bucket and pose files, not taken from papers.

**Access.** `https://boreas.s3.amazonaws.com/` is public: plain HTTPS GET per
file and the S3 list API (`?list-type=2&prefix=<seq>/camera/`) work without an
account. `aws`, `s5cmd` and `rclone` are not installed here.

**Layout per sequence.**

```
<seq>/applanix/{lidar_poses.csv, camera_poses.csv, ...}
<seq>/calib/{P_camera.txt, T_camera_lidar.txt, T_applanix_lidar.txt, camera0_intrinsics.yaml}
<seq>/camera/<t_us>.png      2448x2048, ~2.8 MB
<seq>/lidar/<t_us>.bin       float32 N x 6: x, y, z, intensity, ring, time; ~5.2 MB
<seq>/radar/...              not used
```

- Pose CSV columns: `GPSTime,easting,northing,altitude,vel_east,vel_north,vel_up,roll,pitch,heading,angvel_z,angvel_y,angvel_x`.
  All sequences share one ENU frame whose origin is the start of the map sequence.
- `P_camera.txt` is a 4x4 with the pinhole intrinsics (fx 1440.2, fy 1446.9,
  cx 1218.2, cy 1045.3 for the map sequence); FOV about 81 x 71 degrees.
  `T_camera_lidar` maps LiDAR points into the camera frame.
- LiDAR scans are **not motion-compensated**. Speeds reach 16 m/s, i.e. up to
  about 1.6 m of skew within one sweep.
- One scan: about 219k points, 128 rings, elevation -25..+15 degrees. About 20%
  of the points fall inside the image; roughly the top quarter of the image rows
  (mostly sky) gets no LiDAR return.
- The 2022 sequences have extra folders (`aeva_without_intensity`) and more
  calibration files; do not assume a fixed file set.

**Route.**

- Map sequence `boreas-2020-11-26-13-58`: 7.94 km, 17.3 min, 9,984 scans,
  20,624 images (camera at about 20 Hz here, about 10 Hz in later sequences).
- **88% of the route (6.96 km) is driven in both directions within every
  sequence, about 5 m apart**; about 1 km is driven once. The outbound leg
  including that single-pass part is about 4.5 km.
- Same-direction passes of different sequences are 0.6-0.9 m apart laterally
  (median; 95th percentile 1.4-3.3 m). Altitude agrees to 2-6 cm (median).
- For opposite-view queries, the nearest keyframe of the outbound map (2 m
  spacing) is 4.7-5.0 m away at the median, 8.5-11.4 m at the 95th percentile
  and at most 13.1 m (the six on-route sequences of section 4). Only 49-63% of
  these queries have a map keyframe within 5 m.
- 31 Glen Shields sequences from 2020-2021 have public poses (including the map
  sequence). 13 have poses withheld (benchmark test set) and cannot be used.
  The four `boreas-2022-08-05-*` sequences are on other roads: 100% of their
  frames are more than 50 m from the map route.
- Conditions confirmed by looking at one frame each: `2021-01-26-11-22` heavy
  snow; `2021-04-29-15-55` rain, droplets on the lens; `2021-07-20-17-33` summer
  foliage, droplets; `2021-09-14-20-00` night, image nearly black.

**Devkit.** `asrl-pyboreas` 2.0.0 (import name `pyboreas`) provides
`get_transform(row)` (pose CSV row to `T_enu_sensor`), `Sensor.body_rate`
(velocity in the sensor frame) and `Lidar.remove_motion(body_rate, tref)`. Use
it for pose conversion and de-skewing so the angle conventions are not
re-derived by hand. The per-point time column is in seconds relative to the
scan's time stamp (-0.052 to +0.052 s in the scan that was checked), and the
time stamp is the middle of the sweep.

**ICP test on one scan pair.** Outbound scan `1606417450199768` and return scan
`1606417803418030` of the map sequence were taken 4.94 m apart, facing opposite
directions, at about 12 m/s. Coarse-to-fine point-to-plane ICP (`small-gicp`
1.0.1; voxel size / correspondence distance 1.0/10 m, then 0.5/3 m, then
0.25/1 m) was started at the other scan's position with the true orientation,
which is what a perfect keyframe retrieval provides.

- With both scans motion-compensated to their time stamps it ends 0.06 m and
  0.06 degrees from the ground-truth relative pose; without compensation,
  0.13 m.
- It takes about 55 ms with 8 threads (about 26 ms for down-sampling and
  normals of the query scan, 25-33 ms for ICP) and about 350 ms with one
  thread. From a start that is already within 0.3 m, the fine stage alone takes
  about 35 ms.
- The fine stage alone, from the start in the other lane, ends 2 m off.

This is one pair, registered scan to scan. It is not a statistic.

**Boreas Road Trip (added 2026-11-16).** The 2025 sequences (freeway route) are in the same ENU frame and use
the same LiDAR format (per-point time ±0.052 s, stamp mid-sweep). Their `calib/T_camera_lidar.txt` disagrees
with the two Applanix pose files by 0.937 deg and 0.086 m (original Boreas: at most 0.001 deg). Scan pairs about
25 m apart in one drive, registered by ICP from the truth: the camera-based truth needs a 0.92 deg correction
about the vehicle's lateral axis (p10-p90 0.90-0.95 deg, 60 pairs); `lidar_poses.csv` needs -0.005 deg (Glen
Shields: -0.011 deg). So the file is off in pitch, the pose files agree with the scans. `Sequence.T_cam_lidar`
uses the extrinsic implied by the pose files when the file disagrees by more than 0.2 deg (only the 2025
sequences). Effects of the file value, seen before the correction: opposite-direction poses 1.7 deg tilted
against the truth (twice the error), and a vertically smeared dense map.

**This machine.** RTX 5090 (32 GB), 16 cores, 60 GB RAM, Docker 28.5, Python
3.12.3. **333 GB of disk are free** on `/` (the user freed space; it was 62 GB).
That holds the map and `2020-12-01` sequences with the working data and the
Docker build (about 290 GB). The other five sequences need about 370 GB more;
the user will free that from 2026-11-11 on and said to go ahead with what fits
until then. `external/btc` and `external/std` are git submodules
at the pinned commits; the native build outputs (`external/standalone`,
`external/native_runtime`) do not exist on this machine and must be rebuilt
(section 8.6).

## 4. Data on disk

Complete sequences are stored locally under `BOREAS_ROOT` (environment
variable; default `data/boreas`, which is git-ignored and may be a symlink).
The user confirmed `data/boreas` in this repository as the location. The folder
layout mirrors the bucket exactly.

| Role | Sequence | Complete size |
|---|---|---:|
| Map; opposite-view queries, same session | `boreas-2020-11-26-13-58` | 118.2 GB |
| Same season, 5 days later | `boreas-2020-12-01-13-26` | 98.3 GB |
| Snow | `boreas-2021-01-26-11-22` | 121.7 GB |
| Rain | `boreas-2021-04-29-15-55` | 89.9 GB |
| Summer | `boreas-2021-07-20-17-33` | 92.7 GB |
| Night | `boreas-2021-09-14-20-00` | 70.8 GB |
| Not in map | `boreas-2022-08-05-15-01` | 41.7 GB |
| **Total** | | **633 GB** |

Plan for about 700 GB free in total: the working directory (`WORK_ROOT`,
default `data/work`) needs roughly 60 GB for caches, maps, models and runs.

Download order: map and `2020-12-01` first (217 GB; enough for everything up
to milestone M6 on query sets A, B and B2), then the four condition sequences,
then the off-route one.

`scripts/boreas/download.py --sequences ... [--root ...]`: parallel HTTPS
download from the bucket listing, resumable, verifies every file size against
the listing, refuses to start when free space is less than the remaining bytes
plus a 20 GB margin, and writes `<seq>/.complete` with the file count and byte
total when done. The data layer refuses to use a sequence without `.complete`.

Tests that need data use a tiny generated fixture in the Boreas folder layout.
Tests that need the real sequences are marked and skipped when `BOREAS_ROOT` is
missing.

## 5. Conventions

- **Map frame** = the Boreas ENU frame.
- **Query frame** = the LiDAR frame at the reference time of the frame.
- **Reference time** = the exposure time of the camera image paired with the
  scan. Each scan is paired with the nearest image (reject pairs more than 60 ms
  apart) and de-skewed to that time with `remove_motion(body_rate, tref)`, so
  the static `T_camera_lidar` projects correctly. The per-point time is in
  seconds relative to the scan's time stamp (section 3), so `tref` is the image
  time minus the scan time, in seconds. Confirm this on a 2021 sequence too.
- De-skewing uses the body-frame velocity only. That is odometry-level
  information, not a pose prior, and it is applied in the data layer identically
  for every method.
- **Ground-truth pose** of a frame = `T_map_camera(t_ref) @ T_camera_lidar`,
  with `T_map_camera` from `camera_poses.csv` (no interpolation needed).
- **Estimate** = `T_map_lidar` (4x4): maps points from the query frame to the
  map frame.
- Errors: translation = norm of the position difference; rotation = angle of
  `R_est^T R_gt`.
- Images in the bucket are rectified; use `P_camera.txt`.

## 6. Interface

`src/ellipse_recog/api.py`:

```python
@dataclass(frozen=True)
class Frame:
    uid: str                  # opaque hash of (sequence, stamp); cache key only
    points: np.ndarray        # (N, 3) float32, query frame, motion-compensated
    intensity: np.ndarray     # (N,) float32
    ring: np.ndarray          # (N,) uint8
    image: np.ndarray         # (H, W, 3) uint8 RGB, rectified
    K: np.ndarray             # (3, 3)
    T_cam_lidar: np.ndarray   # (4, 4): p_cam = T_cam_lidar @ p_lidar

@dataclass(frozen=True)
class MapFrame:               # map building only
    frame: Frame
    T_map_lidar: np.ndarray   # (4, 4) ground truth

@dataclass
class Estimate:
    T_map_lidar: np.ndarray | None   # None = "not in map"
    score: float                     # higher = more confident; -inf when None
    timing: dict[str, float]         # frontend_s, retrieve_s, verify_s, ...
    debug: dict[str, Any]            # small overlay payload, section 10

class PlaceRecognizer(ABC):
    name: str
    def config(self) -> dict: ...                 # complete parameters, for the manifest
    def build_map(self, frames: Iterable[MapFrame], workdir: Path) -> None: ...
    def load_map(self, workdir: Path) -> None: ...
    def localize(self, frame: Frame, budget_s: float | None = None) -> Estimate: ...
```

Rules that keep the comparison honest:

- `Frame` carries no pose, no sequence name and no timestamp. Methods must not
  be able to tell which query set a frame belongs to.
- `build_map` is the only place a method sees poses, and only for the map split.
- Every method returns its single best pose and a score; accepting or rejecting
  is done by the evaluator on that score. The runner then refines a copy of the
  pose with the common ICP and stores both (section 8.7); the pose the method
  returned is never overwritten.
- `budget_s` limits the back-end. Front-end time (landmark extraction, feature
  networks) is measured once, stored with the cache entry, and reported in
  `timing["frontend_s"]` on every later cache hit.
- A registry builds methods from config: `make_method(name, params)`.
- Tests: a structural test that the runner never hands ground truth to
  `localize`, and a test that results are unchanged when the query ground truth
  is permuted.

## 7. Landmarks

Three landmark types, shared by the methods in group 1 so that only the
retrieval strategy differs. `src/ellipse_recog/landmarks/`.

```python
@dataclass
class Landmarks:
    xyz: np.ndarray                  # (M, 3) float32, query frame
    saliency: np.ndarray             # (M,) higher = more reliable
    size: np.ndarray                 # (M,) extent in metres, 0 for point features
    features: dict[str, np.ndarray]  # name -> (M, D) float32, L2-normalised; NaN row = missing
    kind: str
    extract_s: float
```

Feature rows may be missing (object outside the image, night frame). Every
consumer must handle missing features; cosine distance is the default metric.

`CachedExtractor` stores landmarks per `(extractor config hash, frame uid)`
under `WORK_ROOT/landmarks/`. Extraction is run per single scan for map and
query alike, so detection conditions match.

**L1 `lidar_corners`** — LiDAR only, 360 degrees. Local structure tensor (the
"local Hessian") over a fixed metric radius on a voxel-downsampled scan; corner
response = smallest eigenvalue; non-maximum suppression at a metric radius; keep
the strongest N. Feature `eig`: normalised eigenvalues at two radii.

**L2 `image_corners`** — image keypoints lifted with LiDAR depth. Detector
selectable (learned: SuperPoint or ALIKED; classical: Shi-Tomasi). Depth from
LiDAR points within a few pixels, with an occlusion check and rejection of
corners on depth discontinuities. Features stored side by side: `rgb` (mean
patch colour), `desc` (the detector's descriptor), `dino` (dense patch feature
sampled at the corner), `clip` (dense CLIP patch feature sampled at the
corner).

**L3 `objects`** — objects come from the LiDAR, appearance from the camera.
Ground removal, Euclidean clustering with a range-adaptive radius, keep compact
clusters (footprint up to about 2 m). Position = cluster centroid. Features:
`geom` (footprint, height, eigenvalue signature; always present) and `clip`
(embedding of the masked image crop, present only where the cluster projects
into the image and a SAM-family mask agrees with it). A zero-shot `transient`
flag (car, person, bicycle) is stored but not applied by default.

**Landmark map.** `landmarks/map.py` transforms per-keyframe landmarks to the
map frame, merges them by 3D non-maximum suppression, counts in how many
keyframes each was observed, averages position and features, and keeps
landmarks with at least `min_obs` observations. Map keyframes: one per 2 m of
travel.

These are first versions. Their interfaces must be stable; their quality is
measured by the audit in section 9, not assumed.

## 8. Methods

Every method is a `PlaceRecognizer`. Group 1 shares the landmark map; group 2
are complete external pipelines.

| # | Name | Group | Retrieval | Notes |
|---|---|---|---|---|
| 1 | `ours` | 1 | Geometric tuple hash, feature-prioritised hypothesis queue | existing code, section 8.1 |
| 2 | `feature_first` | 1 | Nearest neighbours in feature space, geometric consistency sampling | section 8.2 |
| 3 | `association` | 1 | No index: consistency-graph association per map tile | section 8.3 |
| 4 | `visual` | 2 | Image retrieval, local feature matching, PnP | section 8.4 |
| 5 | `scan_context` | 2 | Scan Context over map keyframes | retrieval only; section 8.5 |
| 6 | `btc`, `std` | 2 | Released native cores | section 8.6 |
| 7 | `oracle`, `abstain` | test | — | harness tests only, never in reports |
| 8 | `keyframe_oracle` | reference | — | ceiling of retrieval-only methods; section 8.5 |

The three dummy methods (`oracle`, `abstain`, `keyframe_oracle`) are the only
ones given ground truth: a table from frame uid to pose passed at construction,
never through `localize`.

### 8.1 `ours`

Port, do not redesign. The method is `SpatialIndex` + `query_best_first` from
the existing 3D code, fed with a landmark map instead of synthetic points.

Required porting changes, each behind configuration so the synthetic tests are
unaffected:

- Feature distance is pluggable; cosine for real features. The current code
  assumes RGB in [0, 1] (mean squared component difference with fixed
  thresholds) in the kernel, the joint neighbour selection, the verifier's
  feature gate and the feature-ball radius.
- Missing features: priority uses the vertices that have features on both
  sides and falls back to geometric priority when there are none.
- Spans, neighbourhood radius, noise and hash radius come from config; the hash
  radius is calibrated on the validation region (section 9), never on test
  queries.
- Variants to register: landmark type (L1, L2, L3), feature name, descriptor
  (`frame` with 4 or 5 points, `edges`), priority (`feature` or `geometry`).

Known weaknesses of the current algorithm are listed in section 12. Do not fix
them in this work unless a fix is needed to make the port run; record anything
changed.

### 8.2 `feature_first`

For each query landmark with a feature, take its k nearest map landmarks in
feature space. Sample correspondence sets with pairwise-distance consistency
(generalise the existing lazy feature-first matcher), fit a rigid transform,
verify with the same verifier as `ours`. Landmarks without features cannot be
matched; that is this method's inherent limitation and must not be patched
around.

### 8.3 `association`

The no-index baseline in the style of Outram and ROMAN. Cut the landmark map
into overlapping tiles along the map trajectory. For each tile, build putative
associations (feature-gated when features exist, otherwise all pairs up to a
cap), build the pairwise-distance consistency matrix, and extract a consistent
set with a projected power iteration followed by greedy clique selection
(implemented in NumPy; no external CLIPPER package exists on PyPI). Fit, verify,
return the best tile. Tiles are processed until the budget runs out.

### 8.4 `visual`

The standard feature-first image pipeline. Map: one image per 2 m, a global
descriptor per image, local features per image with 3D positions from that
frame's own LiDAR depth. Query: global descriptor, top-K map images, local
feature matching, PnP with RANSAC on 2D-3D matches, convert the camera pose to
`T_map_lidar` with the calibration. Score = inlier count.

Models: a DINOv2-based place-recognition descriptor if one loads cleanly,
otherwise pooled DINOv2 features; SuperPoint or ALIKED with LightGlue for local
matching (`LightGlue` and `hloc` are not on PyPI; install from their
repositories). Verify model entry points and licences before pinning and
record the choice in the manifest.

### 8.5 `scan_context`

Implemented in NumPy: ring-sector maximum-height descriptor of a single scan,
ring-key retrieval over all map keyframes (no temporal exclusion), column-shift
alignment for yaw. Estimate = keyframe pose rotated by the yaw offset.

This is a retrieval-only method. It finds the most similar map scan and the yaw
between the two scans; it does not estimate how far the query was taken from
that map scan. Its pose before ICP is therefore wrong by that distance: about
1 m for same-view queries (lateral offset plus half the keyframe spacing) and
about 5 m for opposite-view queries, where the nearest map keyframe is in the
other lane (section 3). In its published use it is always followed by ICP. So
before ICP it can only be judged at the place level (section 9), and its pose
accuracy is judged after ICP.

`keyframe_oracle` (a reference row in every report) returns the position of the
nearest map keyframe with the true orientation. It shows the best that any
keyframe-retrieval method can reach at each level, before and after ICP.

### 8.6 `btc`, `std`

The upstream sources are git submodules: `external/btc`
(`hku-mars/btc_descriptor` at `742af157`) and `external/std` (`hku-mars/STD` at
`6e5903cf`). Build the native cores with `scripts/native/build.sh`: it checks
out the submodules at the pinned commits, prepares ROS-free copies of the
sources and builds in Docker (about 12 GB of Docker storage).
`scripts/native/prepare_sources.py` was run against the submodules on
2026-11-10 and its patches apply; the Docker build has not been run on this
machine.

Extend `scripts/native/runner.cpp` with a serve mode: load the keyframe database
once, then read one query-cloud path per line on stdin and write one result
line on stdout. The Python wrapper starts the process in `load_map`. Map
keyframes may accumulate neighbouring scans (the map has poses); the query is
always one scan. Start from the upstream outdoor configurations, not from the
values in the current runner, which were tuned for the synthetic forest.

The current runner calls the upstream plane-to-plane refinement
(`PlaneGeomrtricIcp`) after `SearchLoop`, as the upstream demos do. Make it a
parameter `plane_icp`. It is **off** for `btc` and `std`, so that "before ICP"
means the pose from triangle matching and plane verification, on the same
footing as every other method; the common ICP of section 8.7 then takes the
place of the upstream refinement. Run `btc+icp` and `std+icp` (parameter on)
once in M7 as an ablation, so the upstream pipeline is on record too.

### 8.7 Common ICP: every result before and after

Agreed with the user on 2026-11-10. The runner applies the same ICP to every
method's output and stores **both** poses. Every table, every figure and the
playback show the result **before ICP** (the pose the method returned) and
**after ICP**, side by side. They are never merged, and "after" is never shown
alone.

- *Before ICP* tests the claim of this work: how accurate is the pose that
  recognition itself delivers. It is the headline for pose accuracy, and it is
  where misalignment stays visible.
- *After ICP* is the end-to-end result. It is the fair column for baselines
  whose published use ends in ICP (Scan Context always; BTC and STD with their
  plane ICP), and it shows whether a method's pose is good enough for
  registration to converge.

Implementation (`eval/refine.py`, called by the runner; methods never call it):

- Point-to-plane ICP of the down-sampled, motion-compensated query scan against
  the dense map around the estimate, coarse to fine. Start from the schedule of
  the ICP test in section 3 (voxel size / correspondence distance 1.0/10 m,
  0.5/3 m, 0.25/1 m). A single fine stage is not enough: in that test it did
  not converge from a correct retrieval in the other lane.
- One configuration for all methods, chosen on the validation region with
  `keyframe_oracle` (ICP must converge from a perfect retrieval), then frozen.
  `keyframe_oracle` after ICP is the ceiling of the after-ICP column for
  retrieval-only methods; report it.
- It returns the refined pose and a fitness value (inlier ratio at a fixed
  distance). Fitness is a method-independent acceptance score.
- ICP time is recorded as `refine_s`, reported separately and not counted in
  the method's budget. Expect roughly 50 ms per query with 8 threads.
- Methods themselves do no dense registration. A refit on a method's own inlier
  correspondences (the group-1 verifier, PnP in `visual`) is part of the
  method.

The dense map is built once per map split from motion-compensated scans (one
per metre), voxel-downsampled, with normals, stored under
`WORK_ROOT/dense_map/`.

## 9. Evaluation

### Splits (`src/ellipse_recog/boreas/splits.py`)

Generated from pose files only, written to `configs/splits/` and committed.

- Trajectories are resampled by distance travelled. A frame belongs to the
  **return leg** if an earlier pass (at least 60 s older) lies within 15 m with
  heading difference above 150 degrees; otherwise to the **outbound leg**.
- Map `outbound` (main setting) = outbound leg of the map sequence.
  Map `both` (control) = the whole map sequence.
- Query candidates: one frame per 10 m of travel. Label against the map split
  in use:
  - `same`: a map keyframe within 5 m with heading difference below 30 degrees;
  - `opposite`: a map keyframe within 15 m with heading difference above 150
    degrees and no same-direction keyframe within 15 m;
  - `absent`: no map keyframe within 50 m;
  - `other`: everything else, excluded from the headline metrics.

| Set | View | Conditions | Frames |
|---|---|---|---|
| A | same | similar season | `2020-12-01-13-26`, label `same` |
| B | opposite | identical (same session) | return leg of the map sequence, label `opposite` |
| B2 | opposite | similar season | `2020-12-01-13-26`, label `opposite` |
| C | same | snow, rain, summer, night | four condition sequences, label `same` |
| D | opposite | as C | four condition sequences, label `opposite` |
| E | not in map | — | `2022-08-05-15-01`, label `absent` |

- **Validation region**: queries whose nearest map keyframe lies in the first
  15% of the outbound arc length (for E: the first 15% of frames). All
  thresholds and parameters are chosen there and frozen; everything else is
  test.
- `smoke`: 30 fixed queries (10 same, 10 opposite, 10 absent) for quick runs.
- **Sequence mode**: every frame of one sequence at a given stride, in time
  order, each with its label. This is what the playback is for.

### Runner (`src/ellipse_recog/eval/runner.py`)

`env -u PYTHONPATH uv run python -m ellipse_recog.eval.run --config <toml> [--methods ...] [--sets ...] [--sequence <seq> --stride-m 5] [--limit N] [--resume]`

Per method: build or load the map (cached by method config hash and map
split), then for each query: build the `Frame`, call `localize` under a wall
clock, apply the common ICP, compute the errors of both poses against ground
truth, append
the result. Exceptions are caught per query and recorded as failures. Results
later than the budget (with a small tolerance) are marked late and do not count
in budgeted metrics.

Outputs in `WORK_ROOT/runs/<run_id>/`:

- `manifest.json`: git commit, full config, dataset fingerprint, package
  versions, hardware.
- `results.parquet`: one row per (method, query): uid, sequence, stamp, set,
  label, split (validation/test), ground-truth pose, estimate before and after
  ICP, score, fitness, translation and rotation error before and after ICP,
  timing fields (including `refine_s`), budget, status.
- `debug/<method>/<uid>.npz`: the overlay payload (section 10).
- `summary.json`, `report.md`, figures.

### Metrics (`src/ellipse_recog/eval/metrics.py`)

Every metric is computed twice, before and after ICP (section 8.7).

- Recall at four levels, per set and per sequence:
  - **place**: position within 15 m of ground truth, no rotation requirement.
    15 m is the radius that labels a query as inside the map, so
    `keyframe_oracle` reaches 100% here. A tighter coarse level would be
    unreachable before ICP for retrieval-only methods on opposite-view queries,
    where the nearest map keyframe is about 5 m away (section 3).
  - **(2 m, 5 deg)**: the usual criterion for a pose that registration can
    start from.
  - **(0.5 m, 5 deg)** and **(0.25 m, 2 deg)**: pose accuracy.
- Cumulative error distributions (translation and rotation) per method and
  set, so no conclusion depends on the choice of thresholds.
- Precision-recall over the method's score, at the place level and at
  (0.5 m, 5 deg), with wrong poses and accepted `absent` queries as false
  positives. After ICP, the same over the common fitness. Operating threshold
  chosen on the validation region, test precision reported.
- Error distributions of correct results; time to result (median, 95th
  percentile) by stage; recall against back-end budget (0.1, 0.5, 2 s);
  map size in bytes per kilometre; map build time.
- Confidence intervals by block bootstrap over 100 m route blocks (queries along
  a road are not independent).

### Audit (`src/ellipse_recog/eval/audit.py`)

Uses ground truth, involves no retrieval, and is reported per landmark type and
query set. It answers whether a landmark type can support tuple retrieval at
all.

- Landmarks per frame.
- Repeatability at 0.1, 0.2 and 0.5 m: fraction of query landmarks with a map
  landmark within that distance after the ground-truth transform, and the
  reverse for map landmarks inside the query's sensing range.
- Tuple survival: fraction of query tuples produced by the selection rule whose
  vertices all have map counterparts **and** whose counterpart tuple is in the
  index.
- Feature rank: for ground-truth-matched landmarks, the rank of the true match
  by feature distance (median, share at rank 1, share within rank 10).

Report these numbers; do not tune the algorithm to them in this work.

## 10. Result log and playback

The runner's output **is** the log. Nothing heavy is stored: no images, no
scans.

Overlay payload per query, all optional, using standard field names so the
player needs no knowledge of the method:

- `q_landmarks` (M, 3) query landmarks in the query frame; `q_inlier` (M,) bool
- `matches` (K, 2): query landmark index, map landmark id
- `tuple_q` (k,), `tuple_m` (k,): the winning tuple on both sides
- `hyp_poses` (H, 4, 4), `hyp_scores` (H,): top hypotheses
- `text`: free-form status

Target size: at most about 20 KB per query (float16 where possible, compressed).

Player (`src/ellipse_recog/viz/play.py`), built on Rerun:

`env -u PYTHONPATH uv run python -m ellipse_recog.viz.play <run_dir> --method ours [--set B] [--only failures] [--from <uid>] [--pose before|after] [--save clip.rrd]`

For each query in order it loads the image and scan from `BOREAS_ROOT`, and
logs: the image with projected landmarks and the winning tuple; the scan placed
by the pose before ICP (the default; after ICP with `--pose after`) and, in
another colour, by ground truth; pose axes before ICP, after ICP and for ground
truth; correspondence lines to map landmarks; the map landmarks and map
trajectory once as static context; errors before and after ICP, score, fitness
and timing as scalars; status as text. One timeline step per query.

Rerun cannot ask the script for data when the user scrubs, so the player
streams sequentially with a viewer memory limit and offers `--from` to restart
at a given query. rerun-sdk 0.42.0 uses `rr.set_time("query", sequence=i)`,
`rr.Scalars` and `rr.EncodedImage`; older names such as `set_time_sequence` no
longer exist.

Static figures (`viz/plots.py`): route map coloured by outcome per method and
set, recall bars, precision-recall curves, error distributions, recall against
budget.

## 11. Repository layout

The existing code moves mechanically; behaviour must not change. The package
name stays `ellipse_recog` (historical).

```
src/ellipse_recog/
  api.py                 new: Frame, MapFrame, Estimate, PlaceRecognizer, registry
  geometry.py            new: rigid fit, rotation error, SE(3) helpers
  tuplehash/             the method core, moved unchanged
    descriptors.py       <- spatial_descriptors.py
    index.py             <- spatial_qpi.py
    scheduling.py        <- spatial_scheduling.py
    budget.py            <- compute_budget.py
    quad2d.py            small pure helpers the core needs from qpi.py
  synthetic/             everything used only by the synthetic studies
    forest*.py, donut_selection.py, benchmark.py, verification.py, qpi.py
    legacy2d/            ellipse matcher, indexing, recognition, evaluation,
                         generation, queries, storage, config, timing,
                         visualization, app, cli, assets
  boreas/                paths, download, sequence (pairing, de-skew, frames), splits
  landmarks/             base + cache, lidar_corners, image_corners, objects, map
  methods/               ours, feature_first, association, visual, scan_context,
                         native_triangle, dummy
  eval/                  runner, refine, metrics, audit, report
  viz/                   play, plots
scripts/synthetic/       existing study scripts, imports updated
scripts/native/          BTC/STD build and runner
scripts/boreas/          download, make_splits, extract_landmarks (thin wrappers),
                         check_ground_truth
external/                btc, std (git submodules); standalone/ and
                         native_runtime/ (build outputs, git-ignored)
configs/                 experiment configs, splits
tests/synthetic/         existing tests, moved
tests/                   new tests
```

The tuple-hash core currently imports a few small functions from `qpi.py`,
which in turn imports the legacy 2D modules. Move those functions
(`GaussianFeatureKernel`, `hash_ball_feasible`, `canonical_quad_batch`,
`quad_query_variants` and the unit-square helper) into `tuplehash/quad2d.py` and
let `synthetic/qpi.py` import them from there, so `tuplehash` depends on nothing
synthetic. The synthetic study scripts hash source paths into their manifests;
after the move they will not resume old output directories. That is accepted.

Dependencies go into optional groups in `pyproject.toml`: `boreas` (devkit,
OpenCV), `vision` (torch, CLIP, SAM-family, DINO, local features), `lidar`
(ICP; `small-gicp` worked in the test of section 3), `viz` (rerun). The
synthetic code must keep working without them.

## 12. Known weaknesses of the current algorithm (backlog, not this work)

From a read-through of the code; listed so they are not rediscovered and so the
evaluation can measure them later.

1. Tuple selection tolerates missing points but not extra ones: the query
   builds one tuple per anchor from its nearest k-1 neighbours, the map stores
   combinations of the nearest k+1 (`tuple_pool`). No saliency ordering.
2. The index byte budget drops tuples uniformly at random
   (`SpatialIndex.build`), including the one tuple a clean query will generate.
3. One global hash radius from the 99th percentile over all tuples; the
   collinearity guard only rejects exact degeneracy.
4. Query tuples are taken largest-span-first, capped at 128, with no handling of
   the edge of the observed region.
5. `SurfaceVerifier` skips hypotheses whose pre-refinement score is below the
   best refined score so far.
6. The feature-first matchers never terminate when called without a deadline.
7. Verification queries the nearest neighbour for every query point in Python.

## 13. Milestones

Each milestone ends with its checks passing and a commit. The map and
`2020-12-01` sequences fit on the disk now (section 3), which covers everything
up to M6. M0 and M2 need no data and can run while the download is going.

| | Content | Done when |
|---|---|---|
| M0 | Branch; mechanical repository move (section 11); dependency groups | the 107 existing tests pass unchanged; synthetic scripts import |
| M1 | Download script; data layer; pairing and de-skew; splits and query sets; dense map; ground-truth check | LiDAR-on-image overlays look right for frames at low and high speed; ground-truth check (below) run and its numbers reported; split sizes and labels reported |
| M2 | Interface, registry, runner, metrics, report, `oracle` and `abstain`, minimal player | on the fixture and on `smoke`: `oracle` 100% recall, `abstain` 0%; permuting ground truth leaves results unchanged; a run resumes; the player shows image, scan and both poses |
| M3 | Common ICP (`eval/refine.py`), `scan_context`, `keyframe_oracle` | full run on A and B; `keyframe_oracle` reaches 100% at the place level before ICP; ICP configuration frozen on the validation region and `keyframe_oracle` recall after ICP reported; `scan_context` numbers plausible (investigate before continuing if its place-level recall on A is low) |
| M4 | Landmark extractors L1-L3, cache, landmark map, audit | audit report for A and B per landmark type |
| M5 | `ours`, `feature_first`, `association` on all landmark types | runs on A, B, B2 with overlays in the player |
| M6 | `visual`, `btc`, `std` | runs on A, B, B2 |
| M7 | Full matrix: all sets, both map settings, budgets, feature ablations; report and playback polish; update README and docs | report and figures generated from one command |

**Ground-truth check (M1, `scripts/boreas/check_ground_truth.py`).** For 50
frames each from sets A and B, start ICP (fine stage only) at the ground-truth
pose against the dense map. Report the median and 95th-percentile correction in
translation and rotation. This is the accuracy of the yardstick: it covers the
poses, the calibration and the de-skewing across sessions, it tells how much of
the 0.25 m level is measurement noise, and it bounds what the after-ICP column
can show. The one pair tested so far gave 6 cm (section 3). A median well above
10 cm points to a convention or de-skewing error; find it before continuing.

Package versions seen on PyPI on 2026-11-10 (for orientation, not pins):
`asrl-pyboreas` 2.0.0, `rerun-sdk` 0.42.0, `torch` 2.15.0, `open-clip-torch`
4.2.2, `transformers` 5.22.2, `sam2` 1.1.0, `ultralytics` 8.4, `faiss-cpu`
1.16.0, `open3d` 0.20.0, `small-gicp` 1.0.1, `kornia` 0.9.0. Not on PyPI:
`lightglue`, `hloc`, `clipperpy`.

## 14. What to report at the end

- What is implemented and verified, what is implemented but unverified, and
  what was skipped and why (for example, sequences not yet on disk).
- The ground-truth check numbers, the audit numbers and the first comparison
  tables, stated without tuning claims.
- Every deviation from this plan and every change made inside `tuplehash`.
