# Loop closure with maps from odometry poses (experiment M32, 2026-12-25)

Question: what happens to the loop-closure rows when the map of a query is placed with the poses a robot has
(odometry) instead of the true poses?

Answer in short: on KITTI the rows hold. Found answers fall by 5 % (single scan) and 4 % (accumulated query). With the
third test F, one false answer remains (accumulated, 08 / 933, the same road driven in the opposite direction). The
true-pose map has 0 false answers there. On MulRan the stored odometry is older and drifts much more (median 29 m
inside a block map, up to 204 m). There the method refuses most queries (found 9,882 to 5,228 single scan). The
accumulated row has 10 false answers on DCC03 (24-27 m) that pass all three tests.

## 1. Terms

- **Block map**: the map of a loop-closure query (lc.block_map). Queries come in blocks of 100 frames. The map holds the
  2 m keyframes of the frames before the block, less an exclusion window: KITTI 100 frames, MulRan 90 s.
- **True-pose map**: the block map placed with the true poses (the stored rows).
- **Odometry map**: the same block rule. The keyframes (one per 2 m of travel) and their poses come from the chained
  scan-to-scan GICP odometry: P_0 = I, P_j = P_{j-1} rel_j^-1.
  - KITTI: repair A (lc.odo_chain, files `kitti_lc/kf/<seq>/rel_a.npy`, [../odo_fix.md](../odo_fix.md)).
  - MulRan: the stored odometry (`mulran_lc/kf/<seq>/rel.npy`, before repair A). It is the only MulRan odometry on
    disk, and it is the odometry of the stored MulRan accumulated row.
- **Single scan / accumulated query**: `ours_uf` / `ours_ufa` of the final design. The accumulated query joins earlier
  scans of the query's own drive with the same odometry as above.
- **Two tests / three tests**: answer if S >= 3 and G >= 3 / also F >= 3.7
  ([../final_design_f.md](../final_design_f.md) section 1). The map statistics come from the map-only step on the
  views of the odometry map itself (modes f3 and f3_accr). Their groups are the same as for the stored rows: the
  statistics of block b hold the views of all earlier block maps of the drive.
- **Found / near / wrong / refused**: answer within 2 m and 5 deg of the truth / other answer within 15 m / answer more
  than 15 m from the truth (a false answer) / no answer. The pose error is measured as in section 2.
- **Control query** (KITTI only): every 10th frame of drive Y against the last block map of drive CONTROL[Y] (another
  place), here the odometry map. Every answer is false.

## 2. Pose error relative to the map

The odometry map drifts against the truth, so the answer is compared in the frame of the map:

1. T = the answered pose of query q, in the frame of the odometry map.
2. k* = the keyframe of the block map whose odometry position is nearest to the position of T.
3. T' = P_true[k*] · P_odo[k*]^-1 · T: the answer moved through the true pose of k*. This gives the answer's pose
   relative to that map keyframe, placed at the keyframe's true pose.
4. te = |t(T') - t(P_true[q])| (3D, m); re = rotation angle of R(T')^T R(P_true[q]) (deg).
5. Same limits as before: found te <= 2 m and re <= 5 deg; wrong te > 15 m.

With the true-pose map (P_odo = P_true) this is the stored definition. Bound for a bad k*: column "best k" in
section 4. It uses the smallest te over all keyframes within 10 m of the answer and changes few labels.

## 3. Checks

- The wrapper (`scripts/proof/lc_odo.py`, map poses given by a loader whose `poses()` returns the odometry) was run
  with the true poses on KITTI 06, blocks 3-6, 25 frames each:
  - single scan: count s, lead g and answer pose equal to the stored run on 100 of 100 queries;
  - accumulated: equal to the stored A re-run (`final_f/q/klc_ours_ufa_all_odoA_*`) on 100 of 100;
  - map-only file of block 3 (mode f3): every array bit-identical to the stored file.
- The ground truth is read only by the scoring (`table`) and by this check. The map builder and `localize` of the
  odometry run get the scans and the odometry poses only. No change under `src/`, no change of a threshold.

## 4. Results

Entries: found / near / wrong / refused. "True-pose map": stored rows. KITTI accumulated uses
`klc_ours_ufa3_odoA` (A odometry): its 1,000 queries of blocks 0-1 (no map) are added as refused. MulRan accumulated
uses `mlc_ours_ufa3` (stored odometry).

**KITTI loop closure, single scan** (17,135 queries; controls 1,718)

| Seq | queries | true-pose map, two tests | true-pose map, + F | odometry map, two tests | odometry map, + F | best k, + F |
|---|---|---|---|---|---|---|
| 00 | 4,541 | 1,001 / 0 / 0 / 3,540 | 1,000 / 0 / 0 / 3,541 | 969 / 0 / 0 / 3,572 | 969 / 0 / 0 / 3,572 | 969 / 0 / 0 / 3,572 |
| 02 | 4,661 | 237 / 0 / 0 / 4,424 | 236 / 0 / 0 / 4,425 | 129 / 0 / 1 / 4,531 | 129 / 0 / 0 / 4,532 | 129 / 0 / 0 / 4,532 |
| 05 | 2,761 | 693 / 0 / 0 / 2,068 | 693 / 0 / 0 / 2,068 | 680 / 0 / 0 / 2,081 | 680 / 0 / 0 / 2,081 | 680 / 0 / 0 / 2,081 |
| 06 | 1,101 | 524 / 0 / 0 / 577 | 524 / 0 / 0 / 577 | 530 / 0 / 0 / 571 | 530 / 0 / 0 / 571 | 530 / 0 / 0 / 571 |
| 08 | 4,071 | 503 / 0 / 0 / 3,568 | 503 / 0 / 0 / 3,568 | 501 / 0 / 0 / 3,570 | 500 / 0 / 0 / 3,571 | 500 / 0 / 0 / 3,571 |
| all | 17,135 | 2,958 / 0 / 0 / 14,177 | 2,956 / 0 / 0 / 14,179 | 2,809 / 0 / 1 / 14,325 | 2,808 / 0 / 0 / 14,327 | 2,808 / 0 / 0 / 14,327 |
| controls | 1,718 | 0 answers | 0 | 0 answers | 0 | - |

**KITTI loop closure, accumulated query** (A odometry in both maps)

| Seq | queries | true-pose map, two tests | true-pose map, + F | odometry map, two tests | odometry map, + F | best k, + F |
|---|---|---|---|---|---|---|
| 00 | 4,541 | 1,068 / 0 / 0 / 3,473 | 1,068 / 0 / 0 / 3,473 | 1,007 / 18 / 0 / 3,516 | 1,007 / 18 / 0 / 3,516 | 1,024 / 1 / 0 / 3,516 |
| 02 | 4,661 | 221 / 13 / 0 / 4,427 | 221 / 13 / 0 / 4,427 | 195 / 4 / 1 / 4,461 | 195 / 4 / 0 / 4,462 | 196 / 3 / 0 / 4,462 |
| 05 | 2,761 | 756 / 0 / 0 / 2,005 | 756 / 0 / 0 / 2,005 | 727 / 27 / 0 / 2,007 | 727 / 27 / 0 / 2,007 | 727 / 27 / 0 / 2,007 |
| 06 | 1,101 | 507 / 0 / 0 / 594 | 507 / 0 / 0 / 594 | 510 / 0 / 0 / 591 | 510 / 0 / 0 / 591 | 510 / 0 / 0 / 591 |
| 08 | 4,071 | 717 / 2 / 1 / 3,351 | 717 / 2 / 0 / 3,352 | 698 / 0 / 8 / 3,365 | 697 / 0 / **1** / 3,373 | 697 / 0 / 1 / 3,373 |
| all | 17,135 | 3,269 / 15 / 1 / 13,850 | 3,269 / 15 / 0 / 13,851 | 3,137 / 49 / 9 / 13,940 | 3,136 / 49 / **1** / 13,949 | 3,154 / 31 / 1 / 13,949 |
| controls | 1,718 | not re-run | - | 0 answers | 0 | - |

**MulRan loop closure** (stored odometry; queries every 1 m; controls not run, section 6)

| Seq | queries | single: true-pose map, + F | single: odometry map, + F | accumulated: true-pose map, + F | accumulated: odometry map, + F |
|---|---|---|---|---|---|
| KAIST01 | 4,226 | 2,015 / 0 / 0 / 2,211 | 536 / 0 / 0 / 3,690 | 2,062 / 41 / 0 / 2,123 | 536 / 0 / 0 / 3,690 |
| KAIST02 | 4,216 | 1,919 / 27 / 0 / 2,270 | 1,749 / 27 / 0 / 2,440 | 1,929 / 70 / 0 / 2,217 | 1,912 / 50 / 0 / 2,254 |
| KAIST03 | 4,222 | 2,086 / 0 / 0 / 2,136 | 1,383 / 1 / 0 / 2,838 | 2,117 / 0 / 0 / 2,105 | 1,466 / 0 / 0 / 2,756 |
| DCC03 | 3,831 | 2,203 / 0 / 1 / 1,627 | 962 / 10 / 0 / 2,859 | 2,332 / 1 / 0 / 1,498 | 1,697 / 24 / **10** / 2,100 |
| Riverside02 | 4,926 | 1,659 / 0 / 0 / 3,267 | 598 / 0 / 0 / 4,328 | 1,595 / 9 / 0 / 3,322 | 630 / 0 / 0 / 4,296 |
| all | 21,421 | 9,882 / 27 / 1 / 11,511 | 5,228 / 38 / 0 / 16,155 | 10,035 / 121 / 0 / 11,265 | 6,241 / 74 / 10 / 15,096 |

MulRan with two tests on the odometry map: single 5,230 / 39 / 0 / 16,152; accumulated 6,241 / 74 / 10 / 15,096.

## 5. Drift of the odometry map inside a block map

Per distinct block map: the keyframe positions of the odometry map are aligned to the true positions by the best
rigid motion (no scale). "Residual" = largest distance after alignment. "End" = error of the newest keyframe with the
first keyframe fixed. Median and maximum over the block maps of a drive.

| Drive | block maps | residual, median (m) | residual, max (m) | end, median (m) | end, max (m) | path of last map (km) |
|---|---|---|---|---|---|---|
| KITTI 00 | 44 | 5.2 | 12.3 | 9.9 | 29.9 | 3.6 |
| KITTI 02 | 45 | 11.0 | 26.6 | 38.9 | 89.7 | 4.9 |
| KITTI 05 | 26 | 1.2 | 4.7 | 3.8 | 9.1 | 2.0 |
| KITTI 06 | 10 | 1.7 | 2.8 | 2.3 | 7.3 | 1.1 |
| KITTI 08 | 39 | 4.8 | 14.9 | 9.7 | 42.2 | 3.1 |
| KITTI all | 164 | 4.6 | 26.6 | - | - | - |
| MulRan KAIST01 | 72 | 37.5 | 91.8 | 44.1 | 142.4 | 5.5 |
| MulRan KAIST02 | 79 | 14.6 | 42.5 | 19.9 | 48.3 | 5.4 |
| MulRan KAIST03 | 76 | 28.6 | 45.8 | 57.2 | 101.6 | 5.7 |
| MulRan DCC03 | 62 | 23.6 | 36.8 | 26.4 | 101.1 | 4.7 |
| MulRan Riverside02 | 63 | 134.9 | 203.8 | 122.8 | 303.1 | 6.0 |
| MulRan all | 352 | 28.9 | 203.8 | - | - | - |

## 6. Reading

- **KITTI, single scan**: 2,956 to 2,808 found answers (-5.0 %). Most of the loss is on 02, the drive with the
  largest drift (11 m median residual): 236 to 129. The one two-test false answer (02 / 296, 226 m) has F 2.58, so
  F removes it.
- **KITTI, accumulated**: 3,269 to 3,136 found (-4.1 %). Near answers rise from 15 to 49 (median error 7 m); with
  "best k" 31 remain, so about half come from the choice of k* in a drifted map. Two tests give 9 false answers. F
  removes 8 of them. **One remains: 08 / 933**: te 89.7 m, re 179.6 deg, S 4.81, G 3.94, F 4.21. It is the same
  road driven in the opposite direction. The nearest map frame is 66 m away in truth, with the opposite heading.
  This is the place of the known false answer 08 / 913 of the true-pose map ([../final_design_f.md](../final_design_f.md)
  section 3). On the true-pose map 08 / 933 is refused (S 2.20, G 0.13). On the odometry map the place statistics
  are weaker, so the same kind of wrong pick passes all three tests.
- **How the drift acts**: a revisited road appears twice in the odometry map, a few metres to tens of metres apart.
  The lead g over the best other place more than 5 m away then drops. Among right poses that the odometry map
  refuses, G < 3 holds for 3,738 of 3,799 (MulRan, single scan) and 134 of 246 (KITTI, single scan).
- **MulRan**: its stored odometry drifts about 6 times more than the KITTI A odometry (median residual 29 m against
  4.6 m). The method mostly refuses: found answers fall by 47 % (single) and 38 % (accumulated). Single scan: 0
  false answers (the stored DCC03 / 2795 is refused here). **Accumulated: 10 false answers**, DCC03 frames
  5624-5662: te 24-27 m, F 11-20. These answers lie 22-24 m from every keyframe of the odometry map. Two passes of
  the same streets (keyframes near frames 1530 and 3530) overlap there with different drift. The answer agrees with
  neither pass, and the tests do not see it. So the zero-false-answer result needs a map without large internal
  drift. This MulRan odometry is the version before repair A. Repair A was not run on MulRan.

## 7. Not done

- MulRan with the repair-A odometry. It is not stored. Computing it means reading about 41,000 scans from the NAS at
  2-3 MB/s.
- MulRan controls. They use maps of other drives (DCC01 and others) whose odometry is not stored.
- KITTI accumulated controls on the true-pose map: not re-run with the A odometry (as in final_design_f.md section 8).
  On the odometry map they ran (0 answers).
- Run times are not reported (shared GPU and processor).

## 8. Files

- Code: `scripts/proof/lc_odo.py` (`run`, `check`, `table`), chain `scripts/proof/lc_odo_chain.sh`.
- Outputs: `data/work/demos/lc_odo/` (`table.json`, `rows_<data>_<method>.parquet`, `check_truth.json`, logs). The
  query rows and map-only files are in `odo/` and `truth/`, which link to `/media/leonard/T9/ellipse-recog/lc_odo_maps/work/`.
  The block maps were deleted after use.
