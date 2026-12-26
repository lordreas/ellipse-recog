# M12: how wrong may the vertical of the query be? (2026-12-26)

Question (review simulation 2026-12-26, finding F10, experiment E3; open item M12): the method assumes that the
vertical of the query is known. The triple key holds height differences, and the vote is over x, y, z and heading.
What happens to the final design when the query is tilted? Development data only. Evaluation only: no change under
`src/`, no threshold changed, no stored row, map or landmark file changed. The tilt is applied to the input by the
script.

Commands:

```
scripts/proof/tilt_chain.sh                                         # sample, scan cache, all runs, tables
env -u PYTHONPATH uv run python scripts/proof/tilt_test.py table    # tables and figure again from the stored runs
```

Runs, scan cache (3.4 GB), `summary.json`, `rows.pkl`, `table.txt`: `/media/leonard/T9/ellipse-recog/tilt_test/`.
Figure: [figures/proof/tilt_test.png](../figures/proof/tilt_test.png).

## 1. Terms

- **Final design**: single scan `ours_uf`, accumulated query `ours_ufa` ([final_design_f.md](../final_design_f.md)).
  Answer if S >= 3, G >= 3 and F >= 3.7, with the map's stored statistics (map-only files of modes `f3` and
  `f3_accrw`).
- **Tilt**: rotation R by the angle t about a horizontal axis a of the query frame. **roll**: a = x (forward).
  **pitch**: a = y (left). **rand**: a = (cos phi, sin phi, 0), phi drawn once per query (seed 20261226), the same
  phi for every t. Tilts t = 0, 1, 2, 3, 5, 7.5, 10 deg.
- **Scan tilt**: every point p of the query cloud, as the front-end receives it, becomes q = R p. The front-end
  then extracts the landmarks again from q (extractor called directly; the landmark cache is neither read nor
  written).
- **Landmark tilt**: the landmarks of the untilted scan (landmark cache) are rotated, x' = R x. Their height is the
  z value of x', so the height enters the key rotated as well. Size and saliency stay as they are. Key, vote, pose
  and decision run on x'. This separates the effect on the matching from the effect on the extraction.
- **Accumulated query**: the sensor is tilted rigidly on the vehicle. Landmark tilt: the joined window (query
  frame) is rotated as one. Scan tilt: every scan of the window is rotated and extracted again; its landmarks are
  moved into the query frame by R T R^T, with T the stored odometry step of the untilted run (a tilted mount sees
  the same motion in its own frame). The window, its caps and its order are those of `lc.Accum.query`.
- **Truth of a tilted query**: T_gt R^T (the same place, the sensor frame turned). Translation error te = distance of
  the answered position to the truth position (unchanged by the tilt). Rotation error re = angle of the full 3-D
  rotation difference between the answer and T_gt R^T.
- **Found / near / wrong / refused**: answer with te <= 2 m and re <= 5 deg / other answer with te <= 15 m / answer
  with te > 15 m (a false answer) / no answer. **Control query**: the query against the map of another place; every
  answer is false.
- **Natural tilt**: the angle between the z axis of the untilted query frame (truth pose) and the world z axis. The
  map landmarks are stored in the world frame, so this is the tilt the stored rows already carry.

## 2. Can the answer hold the tilt?

Yes. The candidate fit and the vote are 4-DoF (heading and 3-D translation), but the pooled fit of each hypothesis
and the output pose are full 6-DoF least-squares fits (Horn) on the matched landmarks
(`kb/results/00_method.md` section 6.4). So a tilted query can get an answer that holds the tilt, and the score
against T_gt R^T is the right one. Measured: for the found answers the median re against T_gt R^T stays at 1.0-1.7
deg up to 5 deg tilt and 0.7-2.6 deg at 10 deg (single scan; 0 deg: 1.3-1.4), while the median angle against the
untilted truth grows with the tilt (7.9-10.9 deg at 10 deg). The pose takes up most of the tilt, not all: on NCLT some answers keep te <= 2
m but miss the 5 deg band (single scan up to 16 near answers per 1,000 queries at 10 deg; at 0 deg 0).

## 3. Data and sample

- **NCLT 2012-05-26** (Velodyne HDL-32E) against the map 2012-01-15 (`lm_test2`); control queries of the same drive
  against the KITTI 00 map (`control_kitti00_lm_test2`). NCLT scans are levelled with the roll and pitch of the
  MicroStrain IMU before the front-end; the tilt here acts on the levelled scan, so it stands for an error of the
  levelling.
- **MulRan Riverside03** (Ouster OS1-64) against the map Riverside01 (`ours_u_Riverside01`); control queries of the
  same drive against the map DCC01. The MulRan scan is in the base frame by the official calibration; the tilt stands
  for an error of the mount or of the calibration.
- Both are development data ([final_design_f.md](../final_design_f.md) section 1; [fp_audit.md](../fp_audit.md)
  section 1). KITTI is not used: its development drives are loop-closure drives with block maps that would have to
  be built again; the two fixed maps above are on disk.
- Sample: 1,000 own queries per set, drawn without repetition from the stored rows (5,631 NCLT, 5,301 MulRan) with
  seed 20261226; every control query (564 NCLT, 531 MulRan). Accumulated scan tilt (every window scan read and
  extracted again): the first 300 own and the first 100 control queries of the sample (scan reads from the NAS).
- Natural tilt of the sampled own queries: NCLT median 1.24 deg, 95th percentile 2.88 deg, largest 6.14 deg; MulRan
  0.79, 1.85, 5.03 deg.
- Scans: copied once from the NAS to the T9 cache (float32 points as the front-end receives them), 6,189 scans.

## 4. Check: the 0 deg rows equal the stored rows

On every sampled query, the 0 deg row gives the stored pick, count s, lead g and answer pose (largest difference 0),
the stored S and G of the development decision (`data/work/demos/fp_audit/dev.pkl`, largest difference 0) and the
stored two-test decision. Single scan: the object count at the pick equals the audit's
(`fp_audit/obj/dev__*`) on every query. This holds for both forms: in the scan form the landmarks are extracted
again from the raw scan, so the extraction gives the cached landmarks exactly.

| Set | Row | Form | own queries equal | control queries equal |
|---|---|---|---|---|
| NCLT | single | scan, landmarks | 1,000 / 1,000 | 564 / 564 |
| NCLT | accumulated | landmarks | 1,000 / 1,000 | 564 / 564 |
| NCLT | accumulated | scan | 300 / 300 | 100 / 100 |
| MulRan | single | scan, landmarks | 1,000 / 1,000 | 531 / 531 |
| MulRan | accumulated | landmarks | 1,000 / 1,000 | 531 / 531 |
| MulRan | accumulated | scan | 300 / 300 | 100 / 100 |

The NCLT control map (KITTI 00) has no map-only file of the third test. Its control queries are decided with the two
tests; F only removes answers, so this counts at least as many answers as the method gives. No control query was
answered there.

## 5. Results

Entries: found / near / wrong / refused among the own queries, three tests. Control answers: 0 in every row of
every table (all sets, rows, forms, axes and tilts; 1,095 control queries per tilt in the single-scan and
accumulated landmark rows, 200 in the accumulated scan rows).

### 5.1 Single scan, scan tilt (1,000 own queries per set)

| Tilt (deg) | NCLT roll | NCLT pitch | NCLT rand | MulRan roll | MulRan pitch | MulRan rand |
|---|---|---|---|---|---|---|
| 0 | 789 / 0 / 0 / 211 | = | = | 264 / 162 / 0 / 574 | = | = |
| 1 | 788 / 0 / 0 / 212 | 787 / 0 / 0 / 213 | 799 / 0 / 0 / 201 | 260 / 167 / 0 / 573 | 259 / 140 / 0 / 601 | 259 / 161 / 0 / 580 |
| 2 | 775 / 1 / 0 / 224 | 773 / 0 / 0 / 227 | 770 / 0 / 0 / 230 | 243 / 145 / 0 / 612 | 231 / 126 / 0 / 643 | 244 / 146 / 1 / 609 |
| 3 | 764 / 1 / 0 / 235 | 737 / 1 / 0 / 262 | 749 / 0 / 0 / 251 | 217 / 119 / 0 / 664 | 192 / 85 / 1 / 722 | 232 / 129 / 0 / 639 |
| 5 | 679 / 2 / 0 / 319 | 644 / 3 / 0 / 353 | 654 / 1 / 0 / 345 | 135 / 60 / 0 / 805 | 98 / 24 / 0 / 878 | 164 / 95 / 1 / 740 |
| 7.5 | 426 / 11 / 0 / 563 | 370 / 6 / 0 / 624 | 385 / 4 / 0 / 611 | 57 / 28 / 0 / 915 | 19 / 8 / 0 / 973 | 70 / 34 / 0 / 896 |
| 10 | 197 / 16 / 0 / 787 | 112 / 15 / 0 / 873 | 150 / 11 / 0 / 839 | 7 / 4 / 0 / 989 | 3 / 0 / 0 / 997 | 22 / 8 / 0 / 970 |

### 5.2 Single scan, landmark tilt (1,000 own queries per set)

| Tilt (deg) | NCLT roll | NCLT pitch | NCLT rand | MulRan roll | MulRan pitch | MulRan rand |
|---|---|---|---|---|---|---|
| 0 | 789 / 0 / 0 / 211 | = | = | 264 / 162 / 0 / 574 | = | = |
| 1 | 786 / 0 / 0 / 214 | 782 / 0 / 0 / 218 | 786 / 0 / 0 / 214 | 262 / 160 / 0 / 578 | 252 / 158 / 0 / 590 | 262 / 160 / 0 / 578 |
| 2 | 766 / 0 / 0 / 234 | 775 / 1 / 0 / 224 | 783 / 0 / 0 / 217 | 258 / 152 / 1 / 589 | 236 / 142 / 0 / 622 | 252 / 157 / 0 / 591 |
| 3 | 764 / 1 / 0 / 235 | 751 / 0 / 0 / 249 | 766 / 1 / 0 / 233 | 243 / 147 / 2 / 608 | 210 / 110 / 0 / 680 | 239 / 151 / 0 / 610 |
| 5 | 726 / 1 / 0 / 273 | 693 / 5 / 0 / 302 | 732 / 0 / 0 / 268 | 203 / 119 / 0 / 678 | 150 / 47 / 1 / 802 | 196 / 106 / 1 / 697 |
| 7.5 | 606 / 8 / 0 / 386 | 573 / 4 / 0 / 423 | 609 / 7 / 0 / 384 | 156 / 74 / 0 / 770 | 62 / 22 / 1 / 915 | 143 / 72 / 0 / 785 |
| 10 | 480 / 14 / 0 / 506 | 426 / 12 / 0 / 562 | 435 / 14 / 0 / 551 | 106 / 47 / 1 / 846 | 28 / 6 / 1 / 965 | 70 / 43 / 2 / 885 |

### 5.3 Accumulated query, landmark tilt (1,000 own queries per set)

| Tilt (deg) | NCLT roll | NCLT pitch | NCLT rand | MulRan roll | MulRan pitch | MulRan rand |
|---|---|---|---|---|---|---|
| 0 | 832 / 40 / 0 / 128 | = | = | 249 / 163 / 0 / 588 | = | = |
| 1 | 833 / 41 / 0 / 126 | 838 / 40 / 0 / 122 | 837 / 39 / 0 / 124 | 250 / 157 / 0 / 593 | 242 / 146 / 0 / 612 | 246 / 150 / 0 / 604 |
| 2 | 838 / 44 / 0 / 118 | 834 / 36 / 0 / 130 | 829 / 38 / 0 / 133 | 251 / 158 / 0 / 591 | 248 / 149 / 0 / 603 | 240 / 146 / 0 / 614 |
| 3 | 822 / 44 / 0 / 134 | 822 / 36 / 0 / 142 | 837 / 33 / 0 / 130 | 251 / 156 / 0 / 593 | 228 / 132 / 0 / 640 | 244 / 154 / 0 / 602 |
| 5 | 798 / 45 / 0 / 157 | 771 / 55 / 0 / 174 | 788 / 47 / 0 / 165 | 245 / 136 / 0 / 619 | 162 / 80 / 0 / 758 | 209 / 127 / 0 / 664 |
| 7.5 | 731 / 64 / 0 / 205 | 677 / 74 / 0 / 249 | 726 / 56 / 0 / 218 | 218 / 100 / 0 / 682 | 66 / 37 / 0 / 897 | 138 / 62 / 0 / 800 |
| 10 | 599 / 110 / 0 / 291 | 514 / 108 / 0 / 378 | 578 / 86 / 0 / 336 | 175 / 71 / 0 / 754 | 22 / 10 / 0 / 968 | 85 / 43 / 0 / 872 |

### 5.4 Accumulated query, scan tilt (300 own queries per set)

| Tilt (deg) | NCLT roll | NCLT pitch | NCLT rand | MulRan roll | MulRan pitch | MulRan rand |
|---|---|---|---|---|---|---|
| 0 | 256 / 10 / 0 / 34 | = | = | 68 / 49 / 0 / 183 | = | = |
| 1 | 259 / 11 / 0 / 30 | 251 / 9 / 0 / 40 | 255 / 6 / 0 / 39 | 68 / 46 / 0 / 186 | 72 / 43 / 0 / 185 | 70 / 46 / 0 / 184 |
| 2 | 255 / 10 / 0 / 35 | 253 / 12 / 0 / 35 | 260 / 7 / 0 / 33 | 66 / 39 / 0 / 195 | 62 / 44 / 0 / 194 | 66 / 47 / 0 / 187 |
| 3 | 254 / 11 / 0 / 35 | 253 / 12 / 0 / 35 | 247 / 13 / 0 / 40 | 60 / 33 / 0 / 207 | 57 / 34 / 0 / 209 | 66 / 41 / 0 / 193 |
| 5 | 246 / 12 / 0 / 42 | 232 / 19 / 0 / 49 | 239 / 14 / 0 / 47 | 44 / 24 / 0 / 232 | 35 / 12 / 0 / 253 | 43 / 24 / 0 / 233 |
| 7.5 | 203 / 25 / 0 / 72 | 173 / 27 / 0 / 100 | 191 / 15 / 0 / 94 | 19 / 9 / 0 / 272 | 11 / 5 / 0 / 284 | 14 / 11 / 0 / 275 |
| 10 | 132 / 37 / 0 / 131 | 95 / 41 / 0 / 164 | 119 / 37 / 0 / 144 | 7 / 2 / 0 / 291 | 1 / 1 / 0 / 298 | 1 / 4 / 0 / 295 |

MulRan has many near answers at 0 deg already: the Riverside03 queries are scored against the stored truth, which
is offset against the map drive (corrected truth: [truth_corrected.md](truth_corrected.md)). This is the same in the
stored rows.

### 5.5 Landmarks per query and scores of the found answers (rand axis)

Median landmark count per own query, and median S / G of the found answers.

| Row, form | Set | 0 deg | 3 deg | 5 deg | 10 deg |
|---|---|---|---|---|---|
| single, scan | NCLT | 221; 6.89 / 7.83 | 226; 6.76 / 7.74 | 240; 6.44 / 7.29 | 307; 5.58 / 6.21 |
| single, scan | MulRan | 358; 5.62 / 5.48 | 362; 5.38 / 5.55 | 372; 5.19 / 5.57 | 400; 4.75 / 5.58 |
| single, landmarks | NCLT | 221; 6.89 / 7.83 | 221; 6.87 / 7.89 | 221; 6.57 / 7.63 | 221; 6.20 / 7.19 |
| single, landmarks | MulRan | 358; 5.62 / 5.48 | 358; 5.62 / 5.55 | 358; 5.63 / 5.66 | 358; 5.15 / 5.80 |
| accumulated, scan | NCLT | 784; 7.51 / 9.35 | 800; 7.19 / 8.85 | 826; 6.45 / 8.27 | 970; 5.25 / 6.34 |
| accumulated, scan | MulRan | 1,247; 4.26 / 5.79 | 1,256; 4.10 / 5.93 | 1,270; 4.08 / 6.24 | 1,296; 3.98 / 6.20 |
| accumulated, landmarks | NCLT | 778; 7.23 / 9.09 | 778; 7.08 / 9.10 | 778; 7.07 / 8.93 | 778; 5.95 / 7.49 |
| accumulated, landmarks | MulRan | 1,255; 4.32 / 5.85 | 1,255; 4.20 / 5.99 | 1,255; 4.26 / 6.11 | 1,255; 4.05 / 6.42 |

Scan tilt raises the landmark count (ground points enter the height bands of the front-end: up to +45 % on NCLT and
+12 % on MulRan at 10 deg); these extra landmarks are mostly wrong ones. The found answers that remain keep S and G
well above 3: the method loses answers by refusal, not by a slow fall of the scores of all queries.

### 5.6 Tilt at which half of the found answers are lost

Linear between the measured tilts; "> 10" = not reached at 10 deg.

| Row, form | NCLT roll / pitch / rand | MulRan roll / pitch / rand |
|---|---|---|
| single, scan | 7.8 / 7.3 / 7.4 | 5.1 / 4.3 / 5.9 |
| single, landmarks | > 10 / > 10 / > 10 | 8.7 / 5.5 / 7.9 |
| accumulated, scan (300 queries) | > 10 / 8.9 / 9.7 | 6.0 / 5.1 / 5.8 |
| accumulated, landmarks | > 10 / > 10 / > 10 | > 10 / 6.0 / 8.1 |

Loss of found answers within the natural tilt range (scan tilt, single scan, against 0 deg): at 2 deg NCLT 1.8-2.4 %,
MulRan 7.6-12.5 %; at 3 deg NCLT 3.2-6.6 %, MulRan 12.1-27.3 %. Pitch costs more than roll on both sets.

### 5.7 False answers

- **Control queries**: 0 answers at every tilt, in every row and form. Largest scores among the tilted control
  queries: MulRan single scan, scan tilt S 3.10, G 4.09, F 3.25 (refused by F); all other rows S < 2.7.
- **Own queries, wrong answers**: none in the accumulated rows and none on NCLT. MulRan single scan: 10 of 18,000
  tilted runs with landmark tilt (5 queries) and 3 of 18,000 with scan tilt (2 queries) give a wrong answer.

| Query (Riverside03) | Form, tilts with a wrong answer | Answer to truth | Heading error | S / G / F of the wrong answers | 0 deg row |
|---|---|---|---|---|---|
| 5760 | landmarks: roll 3, pitch 5, pitch 7.5, rand 5; scan: rand 5 | 37.6 m | 180 deg | 4.21-5.07 / 3.03-3.31 / 4.66-5.67 | refused (S 4.95, G 2.76) |
| 5747 | landmarks: roll 2, roll 10, rand 10 | 64.6 m | 180 deg | 3.12-3.41 / 3.34-3.41 / 4.83-5.29 | refused (S 3.22, G 2.37) |
| 5757 | landmarks: rand 10; scan: pitch 3, rand 2 | 43.7 m | 180 deg | 3.87-4.49 / 3.20-5.39 / 4.21-5.17 | refused (S 3.88, G 2.30) |
| 5750 | landmarks: pitch 10 | 58.3 m | 180 deg | 3.37 / 4.95 / 4.48 | refused (S 3.68, G 1.97) |
| 978 | landmarks: roll 3 | 50.1 m | 180 deg | 3.75 / 3.76 / 4.28 | refused (S 3.85, G 2.34) |

All 13 are the same road driven in the opposite direction, 38-65 m from the truth: the reversed-road case of the
stored false answers (KITTI 08 / 913, [fp_audit.md](../fp_audit.md) section 2). At 0 deg these queries are refused by
G alone (G 1.97-2.76, S >= 3). The tilt does not make these places look alike; it perturbs the counts of the
true-place candidate and of the reversed candidate, and in a few draws the lead of the reversed candidate passes 3.
5 of the 13 are at 2-3 deg, 8 at 5-10 deg.

## 6. Answer

- **Effect**: tilt costs found answers and turns them into refusals. Half of the found answers of the single scan
  are lost at 7.3-7.8 deg (NCLT) and 4.3-5.9 deg (MulRan) of scan tilt; the accumulated query holds a little longer
  (NCLT 8.9 to > 10 deg, MulRan 5.1-6.0 deg). Within 2 deg the single scan loses 2 % (NCLT) to 8-13 % (MulRan) of
  its found answers.
- **Where**: both the front-end and the matching lose answers. With the tilt applied to the landmarks only, half is
  lost at > 10 deg (NCLT) and 5.5-8.7 deg (MulRan). Single scan, rand axis, found answers lost against 0 deg:
  NCLT 5 deg 135 with scan tilt, 57 with landmark tilt; 10 deg 639 and 354. MulRan 5 deg 100 and 68; 10 deg 242 and
  194. So on NCLT the front-end (ground cells, height bands, which assume z up) causes most of the loss; on MulRan
  the matching (height differences in the key, 4-DoF candidate fit) causes most of it.
- **False answers**: no control answer at any tilt. Among the own queries 13 wrong answers in 36,000 tilted
  single-scan runs on MulRan (2 to 10 deg), all on the reversed road at 38-65 m, from queries that are refused at 0
  deg by G (1.97-2.76). None in the accumulated rows, none on NCLT.
- **Pose**: the 6-DoF output pose takes up the tilt (median re of the found answers against the tilted truth
  0.7-3.5 deg at every tilt up to 10 deg, single scan and accumulated; 0 deg: 1.3-2.0 deg).
- Proposed text for the limits: "Vertical assumed known; half of the single-scan answers are lost at 4-8 deg of
  tilt; tilt gave no control answer and 13 reversed-road answers in 36,000 tilted runs."

## 7. Limits

- Two data sets, one drive each, both development data. KITTI and the Road Trip were not run (KITTI development
  maps are block maps that must be built again; the Road Trip uses another code path).
- One fixed tilt per run. A real tilt error changes with time (braking, slopes, IMU drift); this is not modelled.
  The natural tilt of the stored rows (median 0.8-1.2 deg, largest 5-6 deg) already varies this way.
- Accumulated scan tilt on 300 own and 100 control queries per set, not 1,000 / all.
- The odometry of the accumulated scan tilt is the stored untilted odometry turned by R (R T R^T); GICP on the tilted
  scans was not run.
- The map is never tilted: the map keyframes are placed with full 6-DoF truth poses, so the map is levelled.
- The NCLT control map has no map-only file of the third test; its control queries are decided with two tests (no
  answer there).
- Run times are not reported (shared GPU and processor).
- Code: `scripts/proof/tilt_test.py` (sample, scan cache, runs, tables, figure), `scripts/proof/tilt_chain.sh`
  (three streams, each GPU job under the shared lock and an 8 GB memory limit, then the tables).
