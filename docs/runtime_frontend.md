# Run time of the query front-end (2026-12-25)

Branch `exp/runtime-frontend` (from `devel` 8d87568e). Task: lower the run time of the query front-end of the final
LiDAR design (docs/map_null.md 13) on the workstation (Ryzen 7 9800X3D, RTX 5090) without changing its answers.
Front-end = the step from one LiDAR scan in memory to the landmarks of the query: objects (clusters above the ground)
and top-view corners (Harris corners of two height-band occupancy images). The engine, the decision, the accumulated
query and the odometry are not touched (branch `exp/runtime-engine`). Development data only.

## Summary

- **Result**: the whole front-end call (one scan to the landmarks, landmark file included) is 1.5-1.7 ms on the three
  development sets, against 4.3-4.7 ms (KITTI, MulRan) and 35 ms (NCLT) before (exclusive GPU lock, moderate load).
  Full query: KITTI 9.2 to 6.6 ms, NCLT 44.1 to 8.6 ms, MulRan 9.4 to 7.1 ms (median).
  Re-measured on 2026-12-29 with the engine changes as well (`devel` cb42d3f9 against `merge/runtime`, quiet
  machine, section 5.1): full query KITTI 7.9 to 4.3 ms, 100 km map 10.5 to 6.6 ms, NCLT 39.7 to 5.1 ms (median).
- **Same answers**: the landmarks are bit-identical to those of `devel` on 600 scans (186,224 landmarks, 0 differ);
  the regression of the clean-up (1,382 rows) has 0 differences; found and wrong answers are unchanged.
- **Changes**: (1) NCLT objects on the GPU with the existing `FrontendCuda` code; (2) 3 x 3 peaks only at pixels
  above the threshold; (3) radius suppression always with the pair query; (4) blur, Harris and peaks on the GPU with
  kernels that repeat OpenCV's float operations bit for bit, with a self-check and the OpenCV step as fallback.
- **Hardware**: Ryzen 7 9800X3D, RTX 5090, opencv-python 5.0.0.93, CuPy. The Jetson was not reachable.
- **Not done**: the remaining 1.5 ms (section 7); a Jetson port of change 4 needs the rules derived again against
  OpenCV on ARM (section 8).

## 1. Set-up

- **Front-end of the final design.** KITTI and MulRan: extractor `frontend_cuda` (objects on the GPU, the corner step
  with OpenCV on the processor). NCLT: extractor `objects_topview` (objects on the processor with `objects.Objects`,
  the top-view corners as above). Values: `configs/lidar_benchmarks/unified.toml` rows `ours_uf_car`, `ours_uf_nclt`.
  The extractors are called through the landmark cache (`CachedExtractor`): the call that the runners time includes
  the write of the landmark file.
- **Profile sets.** 200 scans each, evenly spread over the query frames: KITTI 13 (the k13 query frames), NCLT
  2012-05-26 (frames every 1 m), MulRan Riverside03 (frames every 1 m). The scans were read once from the NAS and
  kept on the T9 (`/media/leonard/T9/ellipse-recog/runtime_frontend/scans_<set>.npz`); reading and de-skewing are
  done by the data loader before the timed call and are not part of the front-end (median read time from the NAS:
  KITTI 209 ms, NCLT 93 ms, MulRan 274 ms per scan; our loaders do no de-skewing, and reading is not in the timed
  call).
- **Machine load.** About ten agents shared the machine: load average 20-39 of 16 threads during the shared-lock runs
  (the processor was fully used by other jobs), and the GPU lock was taken by other jobs most of the time. Shared-lock
  times are therefore higher than idle times; the comparisons of variants run interleaved in one process, scan by
  scan, so that they see the same load. Final numbers: section 5 (exclusive GPU lock; the processor stays shared).
- **Thread budget.** 3 threads (OMP, BLAS); OpenCV was set to 3 threads in the study scripts (its default is 16; the
  corner images give the same values with 1, 2, 3 and 16 threads, bit for bit, 40 images).
- **Code.** `scripts/runtime_frontend/`: `common.py` (sets, scan copies), `profile.py` (stages), `variants.py` (gain
  of each change, interleaved), `landmarks_check.py` (landmarks against `devel`), `chain_time.py` (full chain before /
  after), `timing.sh` (exclusive lock per set). Outputs on the T9 folder `runtime_frontend/`.
- **Reference of every check.** The package of `devel` 8d87568e (an export of its `src`, `git archive devel src`),
  run on the same scans.

## 2. Profile before (shared GPU lock, load 20-27 of 16; median / 90 % value, ms per scan)

| stage | KITTI 13 | NCLT 2012-05-26 | MulRan Riverside03 |
|---|---|---|---|
| whole front-end call (extraction + landmark file write) | 9.38 / 12.72 | 60.29 / 130.06 | 13.05 / 19.03 |
| extraction alone | 9.13 / 11.81 | 60.98 / 129.56 | 12.47 / 18.25 |
| landmark file write | 0.52 / 0.62 | 0.59 / 0.72 | 0.58 / 0.71 |
| host: scan into the pinned buffer | 0.12 / 0.17 | 0.05 / 0.08 | 0.04 / 0.06 |
| upload of the scan | 0.23 / 0.30 | 0.17 / 0.22 | 0.12 / 0.16 |
| float64 / float32 copies of the cloud | 0.08 / 0.25 | 0.16 / 1.01 | 0.50 / 1.59 |
| objects: range, ground grid, height, voxel keys | 0.04 / 0.08 | - | 0.01 / 0.08 |
| objects: voxel sort (+ wait) | 0.29 / 0.54 | - | 0.84 / 2.60 |
| objects: voxel means | 0.05 / 0.08 | - | 0.12 / 1.13 |
| objects: link grid | 0.14 / 0.19 | - | 0.17 / 0.29 |
| objects: links (union-find) | 0.06 / 0.07 | - | 0.04 / 0.06 |
| objects: components (+ wait) | 0.13 / 0.31 | - | 0.31 / 1.30 |
| objects: cluster statistics (+ download) | 0.07 / 0.09 | - | 0.07 / 0.09 |
| host: object filters and features | 0.10 / 0.12 | - | 0.12 / 0.14 |
| processor objects: range crop | - | 1.73 / 2.24 | - |
| processor objects: ground and height | - | 7.09 / 8.64 | - |
| processor objects: voxels | - | 2.74 / 4.51 | - |
| processor objects: clusters (k-d tree pairs, components) | - | 32.92 / 98.49 | - |
| processor objects: cluster statistics | - | 7.37 / 10.77 | - |
| corners: range crop, ground grid, band images (GPU) | 0.27 / 0.33 | 0.11 / 0.17 | 0.33 / 1.10 |
| corners: counts to the host (wait) | 0.14 / 0.19 | 0.27 / 1.72 | 0.20 / 0.92 |
| corners: band images to the host | 0.17 / 0.26 | 0.25 / 1.70 | 0.27 / 1.02 |
| corners: OpenCV step on the host (sum of the next five) | 6.78 / 8.88 | 4.87 / 6.12 | 6.81 / 9.34 |
| blur | 0.74 / 1.13 | 0.60 / 0.73 | 0.69 / 0.97 |
| Harris response | 2.81 / 3.87 | 1.77 / 2.36 | 3.00 / 4.18 |
| peaks (3 x 3 maximum) | 1.00 / 1.33 | 1.11 / 1.30 | 1.01 / 1.21 |
| ground under the peaks, range crop | 0.17 / 0.21 | 0.18 / 0.22 | 0.19 / 0.24 |
| radius suppression | 1.53 / 1.89 | 0.96 / 1.49 | 1.37 / 1.74 |

Taken at 01:12-01:16 with the shared GPU lock (load 20-27 of 16), 200 scans, 3 calls per scan. Median landmarks per
scan: KITTI 404, NCLT 212, MulRan 358. The same profile under the exclusive lock at a lower load is in section 5;
the order of the costs is the same. Largest costs: NCLT processor objects (k-d tree pairs alone 20-33 ms); in all
sets the OpenCV corner step (2.8-6.8 ms: Harris response, radius suppression, 3 x 3 peaks, blur).

## 3. Changes, each with its gain and its proof

Gains: `variants.py`, all variants in one process, interleaved scan by scan, 200 scans, median / 90 % value in ms
of the whole front-end call. Run v1 at 01:23-01:26 (load 34-39 of 16), run v2 at 02:40-02:43 (load 23-29 of 16).
Both runs were taken with a saturated processor; the absolute values scatter by a factor of 2 between the runs,
the order of the variants inside a run is what counts. Section 5 gives the before / after times of the final code.

| set | variant | v1 | v2 |
|---|---|---|---|
| NCLT | `devel`: processor objects | 65.10 / 111.87 | 77.62 / 152.82 |
| NCLT | change 1: GPU objects | 14.98 / 22.17 | 14.70 / 25.00 |
| NCLT | changes 1-3 (serial bands) | 13.90 / 19.61 | 11.98 / 20.88 |
| NCLT | changes 1-4 (GPU corner step) | - | 7.58 / 18.38 |
| KITTI | `devel` | 11.72 / 19.98 | 26.79 / 40.97 |
| KITTI | changes 2-3 (serial bands) | 8.44 / 17.09 | 22.95 / 35.20 |
| KITTI | changes 2-3, two band threads | 9.79 / 18.90 | 21.17 / 33.18 |
| KITTI | changes 2-4 | - | 21.88 / 32.07 |
| MulRan | `devel` | 22.46 / 30.42 | 9.56 / 14.50 |
| MulRan | changes 2-3 (serial bands) | 19.39 / 28.08 | 5.67 / 12.06 |
| MulRan | changes 2-4 | - | 3.01 / 7.67 |

Micro-timings of one band image (same runs, v1 / v2, median ms per scan, both bands): 3 x 3 peaks by `cv2.dilate`
1.10 / 1.21 against the new test 0.31 / 0.33 (KITTI); radius suppression with the ball query 1.60 / 1.74 against the
pair query 0.44 / 0.47 (KITTI). NCLT and MulRan show the same ratios.

**Change 1: NCLT objects on the GPU** (commit 66d02f6e). `objects_topview` ran its objects with the processor
class `objects.Objects`: 33 ms of k-d tree pairs, 7 ms ground, 7 ms cluster statistics (section 2). The GPU class
`FrontendCuda` computes the same objects (it was written as an exact copy of `Objects`, docs/jetson_chain.md). Now
`ObjectsTopview` builds one `FrontendCuda` for objects and corners when the object values are all values that
`FrontendCuda` knows (true for `ours_uf_nclt`), and makes one upload per scan. The extractor kind and its values are
unchanged, so the landmark cache key and the engine keys stay the same. Else it keeps the processor path. Gain:
NCLT 65-78 ms to 15 ms (median). Proof: 200 NCLT scans, landmarks bit-identical (section 4).

**Change 2: 3 x 3 peaks only at pixels above the threshold** (commit 005b9e6c). `devel` computed `cv2.dilate` over the
full response image, then compared. Now the code takes the pixels at or above the threshold (`np.flatnonzero`) and
tests only those against their 8 neighbours. Same set as `R >= dilate(R)` and `R >= thr` (the border pixels are
excluded as before). Gain about 0.8 ms per scan. Proof: test `test_peaks_as_dilate` and section 4.

**Change 3: radius suppression with the pair query always** (commit 005b9e6c). `devel` chose between the ball query
and the pair query by the peak count. The pair query (`cKDTree.query_pairs`) gives the same kept set for every count
(the suppression is greedy by response in both). Gain about 1.1 ms per scan. Proof: test
`test_corner_step_as_reference` against the kept copy of the `devel` code (`_corners_ref`) and section 4.

**Change 4: corner step on the GPU, bit for bit as OpenCV** (commit d5ecbecb, `landmarks/topview_exact.py`). The
corner step was Gaussian blur, Harris response (k 0.04, block 5, aperture 3), division by the response of an ideal
corner, 3 x 3 peaks, on the processor with OpenCV: 4.9-6.8 ms (section 2). A plain GPU port gives response values
that differ in the last bits; then some peaks at the threshold change and the landmarks are not those of the stored
maps. The new kernels do every float operation in the order and the precision of the installed OpenCV build
(opencv-python 5.0.0.93, AVX2 code paths), found by emulation in NumPy and checked against OpenCV on 1,200 band
images of the profile sets:

- blur, row pass: the sum of the taps in order; column pass: the symmetric form with fused multiply-add in the 8-lane
  part of each row and plain multiply and add in the last `W mod 8` columns;
- Sobel: the separable form of OpenCV with its fused multiply-add pattern (other pattern in the last column when the
  width is odd);
- box filter (block 5): row sums in double precision, column sums as OpenCV's running sum from the top, in double;
- Harris: on the image as one row of N pixels, float `a*c - b*b - k*(a+c)^2` for the first `N - N mod 8` pixels,
  `(k*t)*t` for the next 4-lane block, double precision for the rest; then the float division by the ideal response;
- borders: reflect-101; subnormal values are kept (CuPy compiles with flush-to-zero; the kernels use inline PTX
  operations without `.ftz` and are compiled with `--fmad=false`).

The peaks (same test as change 2) run on the GPU too; one download returns the peak positions and values of both
bands. The radius suppression, the ground height under the peaks and the range crop stay on the host. A self-check
(`matches_opencv`) compares the GPU response with `cv2` on 12 synthetic images once per process; on a mismatch (other
OpenCV build, other processor) the front-end warns and runs the OpenCV step on the host. Option `host_corners=True`
forces the host step; it is not a stored value. Gain: NCLT 12.0 to 7.6 ms, MulRan 5.7 to 3.0 ms (v2, median); KITTI
v2 shows no clear gain because of the load (section 5 has the exclusive-lock values). Proof: test
`test_exact_corner_kernels_as_opencv` (full response bit for bit, 6 random images of odd and even sizes) and
section 4.

**Not a change in the default: the two bands in two host threads.** With the OpenCV step on the host, the two band
images can run in two threads (OpenCV and SciPy release the GIL). Under the saturated processor this gave no stable
gain (v1 slower, v2 faster for KITTI). With change 4 only the short host finish remains; the threads are kept for the
host fallback path; option `serial_corners=True` turns them off.

## 4. Same landmarks, same answers

**Landmarks** (`landmarks_check.py`, the 200 scans of each profile set, the package of `devel` 8d87568e against the
package after each change; compared: count, positions, saliency, size, tag of every landmark, and the stored
config):

| state | KITTI landmarks | NCLT landmarks | MulRan landmarks | landmarks that differ | scans bit-equal |
|---|---|---|---|---|---|
| change 1 | 80,130 | 43,384 | 62,710 | 0 | 600 of 600 |
| changes 1-3 | 80,130 | 43,384 | 62,710 | 0 | 600 of 600 |
| changes 1-4 (final code, d5ecbecb) | 80,130 | 43,384 | 62,710 | 0 | 600 of 600 |

Result: **bit-identical**. Largest position difference 0, largest saliency difference 0. The final row was taken with
the GPU corner step active on all three sets (self-check passed).

**Answers** (regression `data/work/cleanup/regress.py --repo <worktree>`, the development set of the code clean-up:
KITTI 422 rows, NCLT 422 rows, forest 538 rows; full chain with the stored maps, compared with the reference run t5):
0 differences in any value. Answers: KITTI 195, NCLT 328, forest 537, the same as t5; so found and wrong answers are
unchanged (no right answer lost, no wrong answer added).

**Tests**: `tests/test_frontend_cuda.py` 26 passed (with the four new tests of section 3); the full suite `pytest -q` passes (exit code 0).

## 5. Timing before against after (exclusive GPU lock)

Before = the package of `devel` 8d87568e, after = this branch (d5ecbecb), same scans, same process set-up, warm
caches, empty landmark cache. Median / 90 % value, ms per scan. Processor: shared with other agents; the load
average is stated per run (16 threads).

**Full chain** (`chain_time.py`: `lc.unified('ours_uf')` with the stored map of the set, `query()` per scan, 200
queries, median of 3 timed calls per query; front-end = `frontend_wall_s` of the runner, engine = the rest).
Exclusive GPU lock, 13:24-13:35, load 8.5-10.5 of 16 (about half of the threads busy with other jobs). OpenCV with
its default thread count, as in the runners.

| set | whole query before | whole query after | front-end before | front-end after | engine and decision before | engine and decision after | same answers |
|---|---|---|---|---|---|---|---|
| KITTI 13 | 9.19 / 10.24 | 6.59 / 7.67 | 4.49 / 5.43 | 1.93 / 2.22 | 4.65 / 5.34 | 4.60 / 5.40 | 200 / 200 |
| NCLT 2012-05-26 | 44.10 / 70.21 | 8.63 / 10.40 | 37.29 / 62.02 | 1.84 / 2.09 | 7.14 / 8.85 | 6.74 / 8.40 | 200 / 200 |
| MulRan Riverside03 | 9.37 / 10.65 | 7.08 / 8.64 | 3.82 / 4.28 | 1.70 / 1.82 | 5.41 / 6.94 | 5.32 / 6.87 | 200 / 200 |

Same answers = same pose, score and pick of the engine for each query (the answer fields compared value by value).
The engine part is not changed by this branch; its small differences are noise. The start values of the task (NCLT
37.2 ms, MulRan 10.6-20.5 ms full chain) came from other query sets and runs; the table above compares before and
after on the same queries.

**Front-end per stage** (`profile.py`, 2 calls per scan, OpenCV 3 threads). Exclusive GPU lock, 08:23-08:45, load
3.2-6.9 of 16.

| stage | KITTI before | KITTI after | NCLT before | NCLT after | MulRan before | MulRan after |
|---|---|---|---|---|---|---|
| whole front-end call (extraction + landmark file write) | 4.68 / 5.63 | 1.69 / 1.77 | 35.45 / 57.62 | 1.55 / 1.66 | 4.30 / 4.81 | 1.59 / 1.66 |
| extraction alone | 4.42 / 5.39 | 1.48 / 1.56 | 34.91 / 56.75 | 1.34 / 1.44 | 4.07 / 4.58 | 1.38 / 1.45 |
| landmark file write | 0.22 / 0.24 | 0.21 / 0.23 | 0.31 / 0.38 | 0.21 / 0.22 | 0.22 / 0.25 | 0.21 / 0.21 |
| host: scan into the pinned buffer | 0.03 / 0.03 | 0.02 / 0.03 | 0.02 / 0.04 | 0.01 / 0.02 | 0.01 / 0.01 | 0.01 / 0.01 |
| upload of the scan | 0.11 / 0.12 | 0.10 / 0.11 | 0.09 / 0.14 | 0.06 / 0.07 | 0.06 / 0.06 | 0.05 / 0.05 |
| float64 / float32 copies of the cloud | 0.01 / 0.02 | 0.01 / 0.01 | 0.03 / 0.07 | 0.01 / 0.02 | 0.02 / 0.03 | 0.02 / 0.02 |
| objects: range, ground grid, height, voxel keys | 0.03 / 0.04 | 0.03 / 0.04 | - | 0.04 / 0.04 | 0.04 / 0.04 | 0.04 / 0.04 |
| objects: voxel sort (+ wait) | 0.11 / 0.12 | 0.10 / 0.11 | - | 0.12 / 0.12 | 0.13 / 0.14 | 0.12 / 0.12 |
| objects: voxel means | 0.04 / 0.04 | 0.04 / 0.04 | - | 0.03 / 0.03 | 0.02 / 0.03 | 0.02 / 0.03 |
| objects: link grid | 0.06 / 0.07 | 0.06 / 0.07 | - | 0.06 / 0.07 | 0.07 / 0.08 | 0.07 / 0.07 |
| objects: links (union-find) | 0.06 / 0.07 | 0.06 / 0.07 | - | 0.05 / 0.07 | 0.04 / 0.05 | 0.04 / 0.05 |
| objects: components (+ wait) | 0.06 / 0.07 | 0.06 / 0.07 | - | 0.06 / 0.07 | 0.06 / 0.08 | 0.06 / 0.07 |
| objects: cluster statistics (+ download) | 0.07 / 0.07 | 0.07 / 0.07 | - | 0.06 / 0.07 | 0.07 / 0.07 | 0.06 / 0.06 |
| host: object filters and features | 0.06 / 0.06 | 0.06 / 0.06 | - | 0.05 / 0.06 | 0.06 / 0.06 | 0.06 / 0.06 |
| processor objects: range crop | - | - | 1.10 / 1.46 | - | - | - |
| processor objects: ground and height | - | - | 3.95 / 4.81 | - | - | - |
| processor objects: voxels | - | - | 1.60 / 2.69 | - | - | - |
| processor objects: clusters (k-d tree pairs, components) | - | - | 19.98 / 38.63 | - | - | - |
| processor objects: cluster statistics | - | - | 4.64 / 6.39 | - | - | - |
| corners: range crop, ground grid, band images (GPU) | 0.15 / 0.16 | 0.15 / 0.15 | 0.09 / 0.11 | 0.13 / 0.13 | 0.13 / 0.14 | 0.13 / 0.13 |
| corners: counts to the host (wait) | 0.05 / 0.06 | 0.05 / 0.05 | 0.12 / 0.16 | 0.06 / 0.07 | 0.07 / 0.07 | 0.06 / 0.07 |
| corners: band images to the host | 0.09 / 0.10 | - | 0.11 / 0.13 | - | 0.09 / 0.10 | - |
| corners: OpenCV step on the host (sum of the next five) | 3.61 / 4.56 | - | 2.84 / 3.33 | - | 3.29 / 3.72 | - |
|   blur | 0.40 / 0.57 | - | 0.34 / 0.39 | - | 0.33 / 0.42 | - |
|   Harris response | 1.48 / 1.86 | - | 1.08 / 1.28 | - | 1.42 / 1.70 | - |
|   peaks (3 x 3 maximum) | 0.62 / 0.79 | - | 0.67 / 0.78 | - | 0.58 / 0.68 | - |
|   ground under the peaks, range crop | 0.10 / 0.11 | - | 0.10 / 0.12 | - | 0.09 / 0.10 | - |
|   radius suppression | 0.90 / 1.11 | - | 0.57 / 0.90 | - | 0.77 / 0.95 | - |
| corners: blur, Harris, peaks on the GPU (+ download of the peaks) | - | 0.45 / 0.47 | - | 0.43 / 0.45 | - | 0.41 / 0.43 |
| corners: steps after the peaks on the host | - | 0.33 / 0.39 | - | 0.24 / 0.32 | - | 0.30 / 0.37 |

### 5.1 Re-measured on 2026-12-29: devel cb42d3f9 against merge/runtime

Before = the package of `devel` cb42d3f9 (third test F, repair A), after = `merge/runtime` (code of fd02eedd: this
branch and exp/runtime-engine replayed on cb42d3f9), so the engine part now also differs. `timing.sh` with the same
200 scans per set, one exclusive GPU lock hold per set (kitti 18:08:35-18:09:00, nclt 18:09:00-18:10:38), and one
more hold for the KITTI 13 queries against the 100 km joint map (`chain_time.py --map kitti_j100`, 18:10:38-18:11:03;
43,982 keyframes, 2,433,593 landmarks). Load average 2.3-2.8 of 16 (quiet processor), GPU idle before, NVIDIA RTX
5090, 3 threads. Answers (pose, scores, pick, lead) equal for 200 / 200 queries in each set. ms, median / 95 % value
from the stored per-query rows.

| set | whole query before | whole query after | front-end before | front-end after | engine and decision before | engine and decision after |
|---|---:|---:|---:|---:|---:|---:|
| KITTI 13, own map | 7.89 / 8.78 | 4.30 / 4.71 | 3.92 / 4.69 | 1.71 / 1.81 | 3.99 / 4.42 | 2.60 / 3.03 |
| KITTI 13, 100 km map | 10.47 / 11.71 | 6.64 / 7.85 | 3.90 / 4.84 | 1.73 / 1.86 | 6.56 / 7.88 | 4.89 / 6.19 |
| NCLT 2012-05-26 | 39.70 / 69.10 | 5.10 / 6.05 | 34.60 / 62.99 | 1.58 / 1.73 | 5.13 / 6.17 | 3.47 / 4.49 |

Front-end alone (`profile.py`, same holds): whole front-end call KITTI 4.67 / 5.69 -> 1.68 / 1.79 ms, NCLT
34.64 / 63.77 -> 1.53 / 1.68 ms. Accumulated query: the front-end runs on the new scan only (the earlier scans'
landmarks are kept), so its time is the front-end above plus the engine wall of docs/runtime_engine.md section 5.3
(medians, not one measured chain): KITTI 13 own map about 1.7 + 5.1 = 6.8 ms, 100 km map 1.7 + 11.6 = 13.3 ms, NCLT
1.5 + 9.0 = 10.5 ms (devel: 3.9 + 9.2, 3.9 + 23.1, 34.6 + 18.3 ms); the odometry (8.4 ms per scan with the chosen
variant, 44.1 ms with repair A, 3 threads) runs beside it on the processor.

## 6. Tried, gave nothing or not kept

- **Crop of the band images to the occupied part** before the OpenCV step: not exact. OpenCV's box filter keeps a
  running sum from the top of the image, so the response of a pixel depends on its row in the image; a crop moves the
  rows and changes the last bits. Dropped.
- **More OpenCV threads** (1, 2, 3, 16): same values, no gain at these image sizes (about 550 x 550 pixels).
- **Overlap of the corner step of one band with the GPU work of the next** (variant `overlap`): faster than serial
  in one run, slower in the other; not kept.
- **GPU corner step of `scripts/runtime_cuda` (variant B of the earlier run-time study)**: plain float kernels; the
  response differs in the last bits from OpenCV, peaks at the threshold change. Replaced by change 4.
- **Write of the landmark file in a second thread** (0.5-0.6 ms): not done. The runners time the call through the
  cache, and the file must exist when the call returns (other processes read it). Left as an option for a
  deployment without the landmark cache.

## 7. Largest remaining costs and what is still possible

After the changes the whole front-end call is 1.5-1.7 ms on all three sets (section 5). It is now a chain of about 15
short GPU steps and three short host steps, each 0.02-0.45 ms. Largest remaining parts (exclusive lock, median):

| part | ms | what could still be done | estimate |
|---|---|---|---|
| corner kernels (blur, Harris, peaks, both bands) + one download | 0.41-0.45 | one fused kernel per pass instead of 7 launches per band; both bands in one launch | -0.2 ms |
| host steps after the peaks (ground under the peaks, range crop, radius suppression) | 0.24-0.33 | radius suppression on the GPU (greedy, needs a sequential order: one block per band) | -0.2 ms |
| landmark file write (`np.savez` through the cache) | 0.21 | write in a second thread, or no file in a deployment | -0.2 ms (outside the cache) |
| object kernels (sort, means, grid, links, components, statistics) | about 0.45 | fewer host syncs (3 waits now); CUDA graph of the fixed launch sequence | -0.2 ms |
| upload of the scan | 0.05-0.10 | none needed (pinned buffer already) | - |

Together perhaps 0.6-0.8 ms of the 1.5-1.7 ms; the rest is launch latency and Python overhead. After this work the
front-end is a small part of the full chain (section 5): the engine (lookup, vote, decision) dominates, and that part
belongs to `exp/runtime-engine`.

## 8. Jetson Orin NX

The board was not reachable during this work (2026-12-24/25): nothing in this document was measured on it. What a port needs:

- **NCLT objects on the GPU (change 1)**: no new requirement; the object kernels already ran on the Orin NX
  (docs/jetson_chain.md). The processor objects of `devel` cost 33 ms of k-d tree pairs alone on the workstation
  (section 2); on the six Cortex-A78AE cores of the Orin NX they would cost several times more, so the gain there is
  larger in absolute terms.
- **Corner step on the GPU (change 4)**: the kernels repeat the code paths of the installed OpenCV build on this
  processor (opencv-python 5.0.0.93, x86-64 with AVX2 dispatch: 8-lane vector parts with fused multiply-add, the rest
  of the row or image without it). On the Jetson, OpenCV runs on ARM (NEON, 4-lane vectors, other fused
  multiply-add use, maybe another OpenCV version), so the bit-exact rules of section 3 change. The self-check
  `matches_opencv` runs once per process: if the kernels do not give the installed OpenCV's response bit for bit, the
  front-end keeps the OpenCV corner step on the host (with a warning), so the landmarks stay those of OpenCV on every
  machine. To get the gain on the Jetson, the rules must be derived again against its OpenCV (the method of section
  3: emulate in NumPy with explicit rounding, compare with OpenCV on the band images of the profile sets, then the
  kernels; about 2 hours of work here). Alternative: make the GPU kernels the reference on both machines (maps and
  queries); this changes the landmarks against the stored maps and needs the maps rebuilt and the answers checked.
- **Host steps after the peaks and the radius suppression** (about 0.3-0.5 ms here) stay on the processor; on the
  Orin NX expect a few times more.
- **Memory**: the corner kernels use 9 float32 / float64 planes of one band image (about 7 MB for 550 x 550 pixels),
  allocated per call from CuPy's pool; on the Orin NX (shared 16 GB) no problem.
- **Unchanged limits**: CuPy compiles the kernels with NVRTC at first use (one-time cost, cached on disk); the
  PTX helpers of `topview_exact.py` need no newer architecture than sm_87 (Orin) supports.

## Commands

Python: `env -u PYTHONPATH PYTHONPATH=<src> RTF_SRC=<src> .venv/bin/python`, `<src>` = this branch's `src` or an
export of `devel` (`git archive devel src`); GPU jobs through `scripts/tools/gpu_lock.sh`.

- profile: `scripts/runtime_frontend/profile.py --set kitti|nclt|mulran --tag T [--reps 2]`
- gain of each change: `scripts/runtime_frontend/variants.py --set S --tag T`
- landmarks: `landmarks_check.py dump --set S --tag T` (once per package), then `landmarks_check.py compare --set S ref T`
- full chain: `chain_time.py --set S --tag T` (maps mirrored with symlinks under `RTF_LOCAL`, empty landmark cache); `--map kitti_j100`: the KITTI 13 queries against the
  100 km joint map
- exclusive timing of both packages: `scripts/runtime_frontend/timing.sh <devel src> TAG kitti nclt mulran`
- tables for this document: `tables.py profile TAG_BEFORE TAG_AFTER`, `tables.py chain TAG`, `tables.py variants TAG`
- answers: `data/work/cleanup/regress.py --repo <worktree>`, compared with run t5
