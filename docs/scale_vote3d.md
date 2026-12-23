# Upright-free voting for the quads (agent "vote3d", 2026-11-19)

code removed on 2026-12-23, see tag before-cleanup-2026-12-23

The user's request: the voting of the quad back end must work for any orientation of the query sensor and use the full
3D rotation and, as an option, the height. The object extractor keeps its upright assumption. The map frame has a known
vertical. Reference: the combined quad variant `ours_gpu_quad_comb` ([scale_quads.md](scale_quads.md), item 8). Run ids
`scale-v-*`, outputs `data/work/demos/scale/vote3d/`. Definitions (user's decision of 2026-11-18): found = answered
within 2 m and 5 deg of the truth, in every set; near = other answers within 15 m; wrong place = answers beyond 15 m;
E answered = answers on the not-in-map set E. No ICP. All numbers are measured unless marked "estimated".

## Answer

- **Yes.** A fully upright-free voting gives the results of today's bins on Glen Shields validation: the chosen
  variant `v3_quat_nb_q` (bins of x, y and the full 3D rotation on the cube of the quaternion, neighbour sums for the
  top bins, bins taken in the frame of the query) finds 378 of 414 (today 375), with 0 near, 0 wrong place and 0 of 109
  E answered, and the same margins (median top count 112, rival 10, bound 10^-48.2; today 112, 10, 10^-48.3).
- **It is upright-free by test.** With each query's objects turned by a random rotation (uniform in SO(3)) or by a
  pitch of 90 deg, it gives the same status for 523 of 523 validation queries and the same poses within 1e-13 m. Today's
  bins lose 5, 21, 33 and 60 found queries at a pitch of 60, 80, 85 and 90 deg (375 to 315, and 3 near answers).
- **The full 3D rotation helps a little, z does not.** +3 found on validation (+0.7 points), +13 on Glen Shields test
  (3,739 against 3,726 of 3,827), and on the freeway FA +41, FB +8, FC +78 (35.8% against 34.2%), with 3 near answers
  fewer and no wrong place. Engine time and working memory as today (within the load noise). Binning z (3 m) loses 6
  found with the same bins; no variant with z found more than its version without z.
- **Step A** (rotation gate of the members, today's bins) changes nothing measurable: 373 / 375 / 376 / 375 found at
  5 / 10 / 15 / 20 deg, margins unchanged. The wrong members of the top group are mostly not separable by rotation.
- **The decision stays as it is.** Its chance table and local term live in the map frame and do not depend on the
  sensor's orientation (shown by the rotation test). A 6-DoF form makes the bound pass on 13-17 of the 109 E queries
  (today: 0); only the ratio rule then keeps them unanswered. Not recommended.

## Summary (Glen Shields validation: 414 in-map queries, 109 E)

Found / near / wrong place on the 414 in-map queries; E = answered of 109. Margins: medians over the 375 queries that
the stored reference `scale-q-gs-val-comb` finds: count and votes of the top group, count and votes of the best rival
(the best group more than 5 m away, the rule of the decision), log10 of the bound (NFA; the decision needs below -2).
"E max": the largest top count and the smallest log10 bound on the E queries (the E query closest to an answer).
Rotation test: random rotation per query (seed 1), found / near / wrong / E, and the number of the 523 queries with the
same status as without the rotation (for the reference through `v3_xyyaw`, which gives its answers: 523 of 523, 5.9e-14
m). Pitch 90: all queries turned by 90 deg about the sensor's y axis. Times: the runs'
engine time under load (load average 20-37 on 16 cores; the bench below gives relative times).

| Variant | Found / near / wrong / E | Count, votes top | Count, votes rival | log10 bound | E max: count, log10 bound | Rotation test: found / near / wrong / E, same status | Pitch 90: found | Runs: ms median |
|---|---|---|---|---|---|---|---|---|
| reference `ours_gpu_quad_comb` (today's bins x, y, yaw) | 375 / 0 / 0 / 0 | 112, 55 | 10, 5 | -48.3 | 27, -1.85 | 376 / 1 / 0 / 0, 513 of 523 | 315 / 3 / 0 / 0 | 4.0 |
| A: gate 5 deg (`v3_gate05`) | 373 / 0 / 0 / 0 | 111, 59 | 9, 5 | -48.1 | 27, -1.85 | | | 3.8 |
| A: gate 10 deg (`v3_gate10`) | 375 / 0 / 0 / 0 | 111, 54 | 10, 5 | -48.4 | 27, -1.85 | 377 / 0 / 0 / 0, 515 of 523 | 315 / 3 / 0 / 0 | 3.8 |
| A: gate 15 deg (`v3_gate15`) | 376 / 0 / 0 / 0 | 112, 55 | 10, 5 | -48.4 | 27, -1.85 | | | 3.9 |
| A: gate 20 deg (`v3_gate20`) | 375 / 0 / 0 / 0 | 112, 55 | 10, 5 | -48.3 | 27, -1.85 | | | 3.8 |
| D: quaternion cube, two shifted grids, frame of the map (`v3_quat`) | 370 / 0 / 0 / 0 | 110, 25 | 8, 4 | -48.0 | 35, -1.85 | 368 / 0 / 0 / 0, 511 of 523 | 360 | 4.5 |
| D: the same, frame of the query (`v3_quat_q`) | 372 / 0 / 0 / 0 | 110, 24 | 8, 4 | -47.6 | 33, -1.85 | 372 / 0 / 0 / 0, **523 of 523** | 372 | 3.9 |
| D: neighbour sums, frame of the map (`v3_quat_nb`) | 378 / 0 / 0 / 0 | 112, 82 | 9, 6 | -48.2 | 30, -1.85 | 374 / 0 / 0 / 0, 517 of 523 | | 4.3 |
| **D: neighbour sums, frame of the query (`v3_quat_nb_q`, chosen)** | **378 / 0 / 0 / 0** | 112, 84 | 10, 6 | -48.2 | 28, -1.85 | **378 / 0 / 0 / 0, 523 of 523** | **378** | 4.0 |
| D: `v3_quat_nb_q` with z bins of 3 m (`_z3`) | 372 / 0 / 0 / 0 | 111, 74 | 9, 5 | -47.8 | 28, -1.85 | 372 / 0 / 0 / 0, 523 of 523 | | 4.0 |
| D: `v3_quat_q` with z bins of 3 m (`_z3`) | 360 / 0 / 0 / 0 | 109, 18 | 8, 4 | -45.6 | 33, -3.10 | 360 / 0 / 0 / 0, 523 of 523 | | 4.2 |
| D: `v3_quat_nb_q` + gate 10 deg (`_g10`) | 377 / 0 / 0 / 0 | 112, 85 | 10, 6 | -48.0 | 32, -1.85 | | | 4.4 |
| P: lattice, frame of the map (`v3_perm`) | 375 / 0 / 0 / 0 | 112, 20.1 | 8, 2.0 | -47.8 | 27, -1.65 | 373 / 0 / 0 / 0, 517 of 523 | | 4.2 |
| P: lattice, frame of the query (`v3_perm_q`) | 374 / 0 / 0 / 0 | 111, 17.1 | 8, 2.0 | -48.3 | 27, -1.85 | 374 / 0 / 0 / 0, **523 of 523** | 374 | 3.6 |
| P: `v3_perm_q` with z (3 m; `_z3`) | 366 / 1 / 0 / 0 | 110, 11.3 | 7, 1.7 | -46.5 | 27, -1.65 | 366 / 1 / 0 / 0, 523 of 523 | | 4.4 |

Votes are not comparable between the bin forms: a bin of today holds a whole yaw interval, a quaternion bin a 10 deg
cell of all three rotation axes; the neighbour sums add 243 bins; a lattice vertex holds barycentric weights. The counts,
the bound and the found numbers are comparable.

Ablations of the chosen form (validation, frame of the query, rotation test 523 of 523 each): top bins read for the
neighbour sums 64 / 256 / 1,024: 370 / 377 / 378 found; rotation cells of 15 deg (n = 12): 376; lattice with 1,024 top
vertices: 374 (128: 374).

## How today's voting uses the members' rotations

Code: `q2_bins`, `q2_choose`, `q2_members`, `q2_pool_runs`, `q2_group_solve` in
[backend.cu](../src/ellipse_recog/gpu/cuda/backend.cu), driver `Backend.run_vote_compact` in
[backend.py](../src/ellipse_recog/gpu/backend.py).

- Each candidate (query quad, map quad) gets its 4-point fit (R, t) and the residual gate. The fit is used for one
  thing only: the bin key (x, y of t; yaw = atan2(R10, R00)). Roll and pitch of a member are never compared with
  anything.
- A member gives its four (query object, map object) pairs to the group. The group keeps one pair per query object and
  per map object (mutual best support = the number of members that propose the pair). The pooled pose is an unweighted
  least-squares fit over these pairs, refined by three fixed passes (pairs within 4 m, 0.8 m, 0.8 m of the current
  pose). The count is taken at the pooled pose; the output pose is a fit on the counted matches.
- So a member with a wrong tilt enters the pool. Its pairs leave only if they do not fit the pooled pose in the passes.
  The members' rotations themselves are discarded after the binning.

## Step A: rotation gate of the members (today's bins)

**Method** (`vote3d.rot_gate_deg`; kernel `v3_members` in [vote3d.cu](../src/ellipse_recog/gpu/cuda/vote3d.cu)):
after the pooled fit, a second member pass keeps only the members whose rotation R satisfies
trace(R_pool^T R) >= 1 + 2 cos(theta), i.e. a geodesic angle to the group's pooled rotation of at most theta. Then the
pooled pairs, the pooled fit with its passes, the count and the final fit are computed again from the kept members. The
group's votes (its bin) stay. A gate of 180 deg gives the result without the gate (unit test).

**Result** (table above, runs `scale-v-gs-val-A`): 373 / 375 / 376 / 375 found at 5 / 10 / 15 / 20 deg against 375; no
near, no wrong place, no E answered; median margins unchanged (top count 111-112, rival 9-10, bound -48.1 to -48.4).
By set (A / B / B2 / C / D): reference 67 / 21 / 21 / 195 / 71; gate 10 deg 68 / 21 / 21 / 195 / 70. The gate does
not change anything measurable, so step D was built as asked and reported separately.

**Diagnosis with the truth** ([vote3d_diag.py](../scripts/study/vote3d_diag.py); the truth is read in the script only;
`diag_val2.csv`). A candidate is true when all four of its object pairs lie within 1 m of each other at the true pose.

- Rotation of the true candidates to the true rotation (405 in-map queries with true candidates, median 69 per query):
  per query the median is 2.9 deg (median over queries; 90% of the queries below 4.6 deg), the 90th percentile 7.6 deg
  (90% of the queries below 21 deg). A few true candidates per query are far off (largest per query: median 19 deg):
  small or flat quads whose 4-point fit is ill-conditioned although their pairs are correct.
- Top group at the true place (380 queries, today's bins): 27,700 members, 4,551 of them (16.4%) not true. The gate
  removes of the wrong members / of the true members: 5 deg 73.5% / 19.0%; 10 deg 27.2% / 4.2%; 15 deg 10.7% / 1.4%;
  20 deg 4.6% / 0.6% (pooled over the queries).
- Reading: most wrong members lie within 10 deg of the pooled rotation (they are near the true pose, e.g. three good
  pairs and one bad). The pooled pairs and the 4 m pass already drop their bad pairs. A tight gate removes true members
  as fast as wrong ones. This is why A changes nothing.

## Step D: upright-free bins

**Rotation** (`vote3d.bins = "quat"`; `v3_quat`, `v3_rotbin`, `v3_key` in [vote3d.cu](../src/ellipse_recog/gpu/cuda/vote3d.cu)):

- Unit quaternion of R by Shepperd's method. Sign rule: **the largest component is positive.** Reason: it treats the
  four components alike (no axis and no rotation is special), and the sign can change only where the largest component
  changes, which is a face border anyway. The rule w >= 0 would make the identity special and cut the x, y, z faces in
  half at w = 0.
- Projection onto the cube of the 4D space: face = index of the largest |component| (4 faces: q and -q are one point);
  the three other components divided by it give u in [-1, 1]^3 (each face is the chart of the Gibbs vector about one
  of the rotations I, Rx(180), Ry(180), Rz(180); the four faces are congruent). Tangent warp s = (4 / pi) atan(u), then
  a uniform grid of n cells per axis on s. No preferred axis, no singular orientation.
- Cell size: n = round(180 / rot_step) = 18 for 10 deg: the centre cell of a face is 10 deg wide.
- Cell volume on SO(3) (Haar measure, quadrature; [vote3d.py](../src/ellipse_recog/gpu/vote3d.py)
  `cube_cell_volumes`, unit test): **largest / smallest = 2.11** with the warp (13.2 without). As the side of a cube of
  equal volume (metric: rotation angle): largest 10.0 deg (face centre), smallest 7.8 deg (face corner), mean 8.6 deg.

**Translation** (unchanged point): t of the pose map = R x + t, i.e. the position of the query frame's origin (the
sensor) in the map frame, as today. It does not change when the query objects are turned about the sensor. x, y bins
of 3 m as today; z (`vote3d.vote_z`, bin size in m, 0 = not binned, as today).

**Frame of the bins** (`vote3d.rot_frame`). A fixed grid on SO(3) cannot be invariant under all rotations: turning
the query moves every candidate rotation R to R Q^T, and the cluster moves relative to the grid. So:

- `map`: the bins of R. No preferred axis, but a turned query meets other bin borders: the rotation test changes 6-12
  of 523 statuses (found +-2 to 4), statistically the same.
- `query`: the bins of R F, with F the frame of the first query tuple (largest span; u = b - a, v = the part of c - a
  normal to u, w = u x v; objects in index order). F turns with the query (F' = Q F), so R' F' = R F: every bin, and
  so the whole result, is the same for any orientation up to rounding. The frame is only a gauge; no axis is
  preferred.

**Bin borders** (a true cluster is cut by a border more often in 5 or 6 dimensions):

- (i) `border = "shift2"`: today's two grids, the second shifted by half a bin in every field (x, y, z and the three cube
  coordinates; the face borders are the same in both grids). Group choice as today (two bins are one place when their
  cells overlap). A group = the members of one bin.
- (ii) `border = "nbsum"`: one grid. For the 1,024 largest bins, the votes of the 3^5 = 243 (with z 3^6 = 729)
  neighbour bins are added by key lookup (binary search in the sorted unique bins; a neighbour cell beyond a face
  border is the cell of the next face that holds its centre; duplicates removed). Greedy choice by the sums; a bin in
  the neighbourhood of a chosen one is skipped. A group = the candidates in the neighbourhood of its bin.
- **Which keeps the true group whole** (diagnosis with the truth, top group at the true place; share of a query's true
  candidates that are members of the top group, median / mean): today's bins (x, y, yaw) 0.80 / 0.73; quaternion
  two grids 0.46 / 0.44; **quaternion neighbour sums 0.98 / 0.93**; lattice 0.82 / 0.72. With z: two grids 0.33,
  neighbour sums 0.92. So the two shifted grids cut the true group in 5-6 dimensions (about half lost); the neighbour
  sums keep it whole. Found: two grids 372, neighbour sums 378 (frame of the query).
- The neighbour sums need enough top bins: a weak true cluster spreads its votes over several cells, so its best
  single bin is not among the 64 largest bins (370 found with 64, 377 with 256, 378 with 1,024).

**Keys and bit budget** (`make_layout`): one sortable int64 key, 62 bits of fields (bit 62 = grid, bit 63 = sign, the
sentinel is the largest int64). Fields x, y (and z) count cells from the map box minus a margin (1 km in x, y; 200 m in
z: a candidate's t lies within the query range of 100 m of a map object), then face (2 bits) and three rotation
indices (5 bits each for n + 1 = 19 values): rotation 17 bits.

| Map | Box, km | x / y / z bits | Total bits |
|---|---|---|---|
| Glen Shields (outbound) | 1.7 x 2.3 | 11 / 11 / - (z: 8) | 39 (z: 47) |
| Freeway (57 km) | 9.1 x 46.5 | 12 / 14 / - (z: 8) | 43 (z: 51) |
| 500 km route, box at most 500 x 500 km, z range 3 km (estimated) | 500 x 500 | 18 / 18 / - (z: 11) | 53 (z: 64, too many) |

Without z the 45 bits left for x and y cover 12,600 km per axis at 3 m: any map on Earth. With z bins of 3 m and a z
range of 3 km, x and y get 17 bits each = 393 km per axis. Beyond that the fields wrap: places one period apart (393 km)
share bins. Effect: their votes add and their members pool; the pooled fit keeps the pairs of the stronger place (the
4 m pass), and the count is taken at the pooled pose, so an alias alone does not make a wrong answer; it can cost a weak
true group its votes. `make_layout` warns when it wraps. Not tested beyond the freeway.

## Step P: permutohedral lattice

Method (Adams, Baek, Davis 2010; `vote3d.bins = "perm"`; `pl_*` kernels in
[vote3d.cu](../src/ellipse_recog/gpu/cuda/vote3d.cu)):

- Position of a candidate in bin units: (x / 3 m, y / 3 m, [z / vote_z], q / qs), with q the unit quaternion of R (or
  R F) and qs = 2 sin(rot_step / 4) = 0.0872, the chord between the quaternions of two rotations 10 deg apart. So d = 6
  numbers (7 with z), the 6 or 7 numbers of D (translation and the 4 numbers of the rotation).
- The rotation embedding is the quaternion in R^4; no axis is special. **q and -q:** every candidate is splatted at
  both lifts q and -q (the double cover of the rotations), so no sign rule cuts a cluster; each cluster appears twice,
  and the group choice treats a vertex near -q of a chosen vertex as the same place (|q1 . q2|).
- Elevation onto the hyperplane of R^(d+1) (orthonormal basis times alpha = (d+1)^((d - 1/2) / d), so that the lattice
  (d+1) A*_d has one vertex per unit volume, the volume of a D bin), the enclosing simplex (closest remainder-0 point,
  ranks), and the vote goes to the d + 1 vertices with barycentric weights (fixed point 2^-20, integer sums, so the
  sums do not depend on the order). Vertex = 62-bit hash of its first d integer coordinates (collision chance about
  n^2 / 2^63 per query, below 1e-6 for a million vertices; not checked per query).
- Distinct pairs: a vertex weight of a candidate is dropped when an earlier ordering of the same query tuple with the
  same map quad (twin) also touches the vertex.
- Choice: the 128 largest vertices (16 x groups), greedy: a vertex is skipped when it lies within one bin in x, y [z]
  and within 10 deg in rotation of a chosen one. A group = the candidates that touch its vertex (its star: about d + 1
  bin volumes).

Against D on the same queries (validation, frame of the query): lattice 374 found against 378 (neighbour sums) and 372
(two grids); keeps the true group whole as today's bins (0.82); 0 near, 0 wrong, 0 E; rotation test 523 of 523; working
memory 39.2 MB at most against 31.2 MB (14 vertex entries of 16 bytes per candidate and their sort). Time: see the
bench. With z: 366 and one near answer.

## Rotation test and pitch test

`vote3d.rotate_seed` (method option, evaluation only, in `OursGpu._localize_vote`): after the extraction, each query's
object positions are turned by a rotation Q uniform in SO(3) (seed 1 and the frame id; the same rotation in every
run) about the sensor origin; the back end runs on the turned objects (they are all it reads from the query); the
answer is turned back: R = R' Q, t unchanged. `vote3d.rotate_tilt_deg`: one fixed rotation about the sensor's y axis
for all queries (a pitched sensor; at 90 deg the sensor's x axis points along the vertical of a level vehicle, where
atan2(R10, R00) is undefined).

| Variant | No rotation | Random rotation: found / near / wrong / E; same status (of 523); largest pose difference | Pitch 60 / 80 / 85 / 90 deg: found (near) |
|---|---|---|---|
| today's bins | 375 | 376 / 1 / 0 / 0; 513; 2.2 m | 370 (1) / 354 / 342 (1) / 315 (3) |
| A, gate 10 deg | 375 | 377 / 0 / 0 / 0; 515; 1.3 m | - / - / - / 315 (3) |
| D two grids, map frame | 370 | 368 / 0 / 0 / 0; 511; 1.2 m | - / - / - / 360 |
| D two grids, query frame | 372 | 372 / 0 / 0 / 0; **523; 1e-13 m** | - / - / - / 372 |
| D neighbour sums, map frame | 378 | 374 / 0 / 0 / 0; 517; 0.43 m | |
| **D neighbour sums, query frame** | **378** | **378 / 0 / 0 / 0; 523; 8e-14 m** | - / - / - / **378** |
| D neighbour sums, query frame, z | 372 | 372 / 0 / 0 / 0; 523; 6e-14 m | |
| P map frame | 375 | 373 / 0 / 0 / 0; 517; 0.75 m | |
| P query frame | 374 | 374 / 0 / 0 / 0; 523; 9e-14 m | - / - / - / 374 |
| 6-DoF decision, today's bins | 375 | 377 / 1 / 0 / 0; 514; 2.2 m | |
| 6-DoF decision, D neighbour sums, query frame | 377 | 377 / 0 / 0 / 0; 523; 6e-14 m | |

How today's bins fail: the random rotations of the test are rarely near the singular pitch (18 of 414 in-map queries
have the turned x axis within 15 deg of the vertical; 16 of them are found with and without the rotation, as the
uniform rotation puts only 3.4% of the queries there). At a fixed pitch the yaw of the true
candidates spreads as 1 / cos(pitch): at 90 deg it is the angle of noise, so the true votes spread over many yaw bins,
the true group is weak or missing (median top votes 7 against 55) and 60 queries are lost; the gate does not help. The
loss is per set A / B / B2 / C / D: 67 / 21 / 21 / 195 / 71 to 66 / 21 / 20 / 151 / 57.

## Every place in the quad back end where the result depends on the query's orientation

From the code, confirmed by the rotation test (frame of the query: 523 of 523 queries with the same status, poses
within 1e-13 m, so no other stage depends on the orientation beyond rounding):

1. Vote bins (`q2_bin`): yaw = atan2(R10, R00) of the candidate rotation; roll and pitch not binned. Depends.
2. Group choice (`q2_choose`): two bins are one place by their x, y and yaw distances. Depends (through 1).
3. Twin rule (one vote per distinct pair and bin) and the member assignment: through the bins. Depends.
4. A group fitted on fewer than 3 pooled pairs gets the identity rotation (`block_fit`): orientation-dependent output,
   but its count is 0 and it is never answered.
5. Not dependent: query tuple selection (3D distances and spans, ties by object index), the descriptor (invariant to
   every rotation), the lookup and its float32 pre-test (rounding only), the 4-point fit and the residual gate, the
   pooled fit and its passes, the count (object grid in x, y of the map frame, 3D distances of the moved query
   objects), the final fit, and the decision: chance table at the group position t, local term with shifts in the map
   frame, ratio rule by the x, y distance of the groups' t, number of tests. All of them work in the map frame, whose
   vertical is known; the query orientation enters only through R x + t.
6. Outside the back end: the object extractor (vertical extent, horizontal footprint in the sensor frame) assumes a
   near-level sensor; accepted by the user; the test turns the objects after the extraction.

## Decision without a line

The chance table (map turned about the vertical, shifted 3-20 m horizontally) and the local term (32 horizontal shifts)
are unchanged for every variant above. They are properties of the map frame: the rotation test shows that the decision
does not depend on the sensor's orientation.

**6-DoF form** (separate labelled variant, `vote3d.decision6`; `chance_table_6dof` and `NFA_SHIFTS_3D` in
[decision.py](../src/ellipse_recog/core/decision.py), kernel `v3_shift_counts`): the map near a cell turned by a
rotation uniform in SO(3) and shifted 3-20 m in a direction uniform on the sphere; 32 local shifts in directions of a
Fibonacci sphere (6-18 m). Runs `scale-v-gs-val-d6`:

| Bins | Decision | Found / near / wrong / E | Median log10 bound (found set) | E: queries that pass the bound / the ratio rule / both | E: smallest log10 bound |
|---|---|---|---|---|---|
| today's | today's | 375 / 0 / 0 / 0 | -48.3 | 0 / 0 / 0 | -1.85 |
| today's | 6-DoF | 375 / 0 / 0 / 0 | -62.6 | **16** / 0 / 0 | -3.94 |
| D neighbour sums, query frame | today's | 378 / 0 / 0 / 0 | -48.2 | 0 / 1 / 0 | -1.85 |
| D neighbour sums, query frame | 6-DoF | 377 / 0 / 0 / 0 | -62.6 | **17** / 1 / 0 | -8.27 |
| D two grids, query frame | 6-DoF | 372 / **1** / 0 / 0 | -62.9 | 13 / 0 / 0 | -3.79 |
| P query frame | 6-DoF | 374 / **1** / 0 / 0 | -62.7 | 14 / 0 / 0 | -4.45 |

Reading: a random 3D rotation of a road map rarely puts objects on objects (the wrong poses that compete are near-level
ones), so the 6-DoF chance p is lower and the bound weaker by about 14 orders of magnitude. 13-17 of the 109 E queries
then pass the bound; only the ratio rule keeps them unanswered, and two near answers appear. It finds nothing more.
**Keep the decision as it is**, also for an upright-free back end: the chance table models the map, not the sensor.

## Time and memory

Bench [vote3d_bench.sh](../scripts/gpu/vote3d_bench.sh) ([kernel_bench.py](../scripts/study/kernel_bench.py)): the back
end alone (query objects in, groups and decision out), every variant in one process on the same queries, shared GPU
lock, **machine under load** (load average 25-32 on 16 cores: another agent's CPU measurements). The reference runs
first and last (freeway: four times, alternating with the chosen variant), so the drift of the load is seen: freeway
reference 4.8 to 6.8 ms median between its first and last pass in bench 1, 5.4 to 6.5 ms in bench 2. Ratio = median
over the queries of (variant time / mean reference time of the same query). Working memory = GPU peak of a query minus
the map. Map on the GPU: the same for all variants (56.2 MB Glen Shields, 267.3 MB freeway; the bins add no map array).

| Variant | Glen Shields val (523): ms median, ratio | Freeway (1,000 queries, 200 per set): ms median, ratio (bench 1; bench 2) | Working memory, largest (GS / freeway) |
|---|---|---|---|
| reference `ours_gpu_quad_comb` | 2.93-2.99, 1 | 4.8-6.8, 1 | 31.2 / 31.2 MB |
| today's bins through the new pipeline `v3_xyyaw` | 3.18, 1.06 | 5.95, 1.05 | 31.2 / 31.2 MB |
| A: gate 10 deg | 3.47, 1.18 | 6.67, 1.15 | 31.2 / 31.2 MB |
| D: two grids, query frame | 3.10, 1.04 | 10.0, 1.62; 6.18, 0.94 | 31.2 / 31.2 MB |
| **D: neighbour sums, query frame (chosen)** | **2.91, 0.97** | **6.10, 1.01; 5.0-5.8, 0.91** | **31.2 / 31.2 MB** |
| D: neighbour sums, query frame, z | 2.77, 0.94 | 7.89, 1.38 | 31.2 / 31.2 MB |
| P: lattice, query frame | 3.12, 1.06 | 8.26, 1.36; 7.63, 1.15 | 39.2 / **303.9 MB** |
| D chosen + 6-DoF decision | 4.13, 1.09 | 5.33, 0.94 | 31.2 / 31.2 MB |

- The chosen variant costs the same as today within the noise of the shared machine (ratio 0.91-1.01): one grid
  instead of two saves a bin pass and a sort (fit and bins 0.48 against 0.76 ms GPU median on the freeway); the
  neighbour sums of 1,024 top bins and the member test in 8 sorted rows add about as much. Its working memory is
  today's: about 50 bytes per candidate as before, plus the neighbour rows (1,024 x 256 keys = 2 MB, with z 8 MB).
- The lattice needs 14 vertex entries per candidate (key and weight, 16 bytes each) plus their sort (keys and int64
  indices, library scratch): 0.73 KB per candidate by a linear fit over the bench queries (304 MB for the largest
  freeway query of the bench, 398,692 candidates). At the cap of 4 million candidates this would be about 2.9 GB
  (estimated), above the budget of 1 GB per query.
- The 6-DoF chance table of the freeway took 110 s once (cached in `data/work/demos/scale/kernels/chance/`).
- Not measured on the idle machine (the task allowed no exclusive lock); the lead may repeat the bench with
  `scripts/tools/gpu_lock.sh exclusive scripts/gpu/vote3d_bench.sh idle both`.

## Glen Shields test and freeway (chosen variant, applied once)

The choice on validation, by a rule fixed before the step-D runs: among the upright-free variants with the frame of the
query (the rotation test must give the same status for every query), with no near answer, no wrong place and no E
answer, the one with the most found queries; on a tie the shorter engine time. Chosen: `v3_quat_nb_q` (378). Nothing
was chosen on test or on the freeway.

**Glen Shields test** (run `scale-v-gs-test-nbq`, the reference and the rotation twin in the same run):

| Method | A (382) | B (318) | B2 (318) | C (1,529) | D (1,280) | All in map (3,827) | Near / wrong place | E answered (of 615) | Margins: count, rival count, log10 bound | E: smallest log10 bound |
|---|---|---|---|---|---|---|---|---|---|---|
| `ours_gpu_quad_comb` (this run; the stored `scale-q-gs-test-comb`: 4,442 of 4,442 the same, 9.1e-13 m) | 382 | 318 | 316 | 1,481 | 1,229 | 3,726 (97.4%) | 1 / 0 | 0 | 109, 9, -64.3 | -1.84 |
| **`v3_quat_nb_q`** | 382 | 318 | 315 | 1,487 | 1,237 | **3,739 (97.7%)** | 0 / 0 | 0 | 109, 8, -64.3 | -2.39 |
| `v3_quat_nb_q`, random rotation per query | 382 | 318 | 315 | 1,487 | 1,237 | 3,739 | 0 / 0 | 0 | same | same |

- +13 found (28 gained, 15 lost), the near answer of the reference is gone. Rotation test: 4,442 of 4,442 queries with
  the same status, poses within 7.2e-13 m.
- E: 2 of the 615 E queries pass the bound with the chosen variant (top counts 16 and 7, log10 bound -2.00 and -2.39;
  the reference: none); the ratio rule refuses both (rivals 14 and 6). No E answer, but a smaller safety margin on these
  two queries.

**Freeway** (16,647 queries; run `scale-v-fw-nbq`; report only, nothing chosen here). Found (near) per set; wrong place
in every row 0.

| Method | FA (5,679) | FB (588) | FC (4,955) | FE (247) | FN (5,178) | Near, all sets | Margins (found set of the reference): count, rival count, log10 bound |
|---|---|---|---|---|---|---|---|
| `ours_gpu_quad_comb` (stored `scale-q-fw-comb`) | 5,301 (93.3%) | 542 (92.2%) | 1,695 (34.2%) (13) | 19 | 14 (1) | 14 | 99, 9, -49.1 |
| **`v3_quat_nb_q`** | **5,342 (94.1%)** | **550 (93.5%)** | **1,773 (35.8%)** (9) | 19 (1) | 12 (1) | 11 | 99, 10, -49.2 |
| `v3_quat_nb_q`, random rotation per query | 5,342 | 550 | 1,774 (9) | 19 (1) | 12 (1) | 11 | same |

- +41 FA, +8 FB, +78 FC, 0 FE, -2 FN found; 3 near answers fewer; no wrong place; not-in-map sets FE and FN: 33
  answers (31 found, 2 near) against 34 (33, 1).
- Rotation test: 16,646 of 16,647 queries with the same status, poses within 2.2e-11 m. The one difference (FC
  `3a507da542fedfbf`, found only with the rotation): same top group (count 25), but the count of a rival group more
  than 5 m away is 13 without and 7 with the rotation, so the ratio rule (25 >= 3 x rival) fails once and holds once.
  A rounding difference of the moved objects changes that rival's pooled fit (a pair at the border of a pass).
- Fall-off with the distance to the map drive (all 16,647 queries, found %; bands of
  [scale_bands.py](../scripts/study/scale_bands.py), computed by `vote3d_report.py --bands`, `bands_fw.csv`):

| Distance to the nearest map keyframe, m | 0-5 | 5-15 | 15-20 | 20-25 | 25-30 | 30-35 | 35-40 | 40-45 | 45-50 | 50-60 | 60-70 | 70-80 | 80-100 | 100-150 | > 150 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Queries | 5,902 | 365 | 466 | 427 | 61 | 710 | 1,023 | 1,693 | 575 | 88 | 120 | 72 | 134 | 332 | 4,679 |
| quads combined (today's bins) | 93.1 | 95.3 | 57.9 | 61.8 | 93.4 | 53.0 | 25.6 | 22.9 | 13.7 | 19.3 | 5.0 | 2.8 | 5.2 | 0.3 | 0.0 |
| upright-free `v3_quat_nb_q` | 93.9 | 96.4 | 59.7 | 62.3 | 96.7 | 53.9 | 28.0 | 25.0 | 13.6 | 19.3 | 5.0 | 2.8 | 3.7 | 0.3 | 0.0 |

## How to run

    # methods (written into configs/boreas/vote3d_gs.toml and vote3d_fw.toml from ours_gpu_quad_comb)
    env -u PYTHONPATH uv run python scripts/gpu/vote3d_methods.py
    # runs (shared GPU lock, 10 GB RAM limit, --no-refine); logs in data/work/demos/scale/vote3d/logs/
    scripts/gpu/vote3d_runs.sh gs-validation:scale-v-gs-val-D2:v3_quat_nb_q,v3_quat_nb_q_rot
    # tables: found / near / wrong / E, margins, rotation-test pairs, tilt bands; fall-off with distance (freeway)
    env -u PYTHONPATH uv run python scripts/study/vote3d_report.py scale-v-gs-val-D2 \
        --ref scale-q-gs-val-comb:ours_gpu_quad_comb --pairs v3_quat_nb_q:v3_quat_nb_q_rot --tilt --out x.csv
    env -u PYTHONPATH uv run python scripts/study/vote3d_report.py --bands scale-q-fw-comb scale-v-fw-nbq:v3_quat_nb_q \
        --out bands_fw.csv
    # diagnosis with the truth (true candidates, gate, whole groups)
    scripts/tools/mem_run.sh 10 scripts/tools/gpu_lock.sh shared env -u PYTHONPATH uv run python \
        scripts/study/vote3d_diag.py --variants xyyaw quat_q quat_nb_q perm_q --out diag_val2.csv
    # engine time and working memory relative to ours_gpu_quad_comb (same process)
    scripts/tools/mem_run.sh 10 scripts/tools/gpu_lock.sh shared scripts/gpu/vote3d_bench.sh v3 both

Options (method table `vote3d`, read by `ours_gpu`; absent = today's pipeline unchanged):

| Option | Values | Meaning |
|---|---|---|
| `bins` | `xyyaw` (today), `quat`, `perm` | bin form |
| `border` | `shift2`, `nbsum` | two shifted grids or neighbour sums (`quat`) |
| `rot_frame` | `map`, `query` | bins of R, or of R F (F: frame of the first query tuple) |
| `vote_z` | 0 (off), metres | z bin size |
| `rot_step_deg` | 10 | rotation scale: n = round(180 / rot_step) cells per face axis; lattice unit |
| `rot_gate_deg` | 0 (off), degrees | step A |
| `nb_top` | 0 = 1,024 (`nbsum`), 128 (`perm`) | top bins / vertices read |
| `rotate_seed`, `rotate_tilt_deg` | none | rotation test, pitch test (evaluation only) |
| `decision6` | false | 6-DoF chance table and local term (variant) |

Code: [vote3d.cu](../src/ellipse_recog/gpu/cuda/vote3d.cu) (compiled after backend.cu in one module, so a candidate's
fit is the code of `q2_fit`), [vote3d.py](../src/ellipse_recog/gpu/vote3d.py) (`run_vote_v3`, the counterpart of
`Backend.run_vote_compact`; the pooled pairs, the group solve and the count are the existing `q2_pool_runs` and
`q2_group_solve`), [ours_gpu.py](../src/ellipse_recog/methods/ours_gpu.py) (option table, rotation test, 6-DoF
decision). No file of the existing pipeline was changed except `ours_gpu.py` (new optional table) and `decision.py`
(two new functions). Tests: [tests/test_vote3d.py](../tests/test_vote3d.py).

## Identity of the stored variants

- `ours_gpu_quad_comb` with this code on Glen Shields validation (`scale-v-gs-val-A`) against the stored
  `scale-q-gs-val-comb`: 523 of 523 queries with the same status, largest pose difference 6.4e-14 m (375 found).
- `v3_xyyaw` (the new pipeline with today's bins, no gate) against it: 523 of 523, 5.9e-14 m; unit test: the same
  votes, counts, pairs and poses as `run_vote_compact` (also with a forced repeat of the member pass).
- `ours_gpu_quad_comb` with this code on Glen Shields test (`scale-v-gs-test-nbq`) against `scale-q-gs-test-comb`:
  4,442 of 4,442, 9.1e-13 m.
- The full test suite passes (334 tests collected, exit code 0; 15 of them in `tests/test_vote3d.py`).

## Not done, caveats

- **Load.** Every time in this document was measured with the machine under load (load average 20-37 on 16 cores) and
  the shared GPU lock. Relative times come from one process per bench with the reference measured more than once; they
  carry about +-20% (the reference itself drifted by up to 40% within one bench). Found counts and memory do not depend
  on the load.
- **Design on validation.** The first neighbour-sum runs read the 64 largest bins (370 found). After looking at the
  differing validation queries (weak true groups whose best single bin was not among the 64), the default became 1,024
  (378). The ablation 64 / 256 / 1,024 is reported. The lattice got the same chance (1,024 top vertices: no change).
  The z field's origin changed once (margin 1 km to 200 m); all z results are from the runs after the change
  (`scale-v-gs-val-D2`; the first D run's z rows are superseded).
- **The first diagnosis run had a bug**: in one process, map-frame and query-frame variants shared the parameter buffer,
  so the map-frame variants used a stale query frame. Fixed (one buffer per option set, unit test
  `test_frames_do_not_mix`); the numbers above are from the second run (`diag_val2.csv`). The method runs were not
  affected (one back end per method).
- **True candidate** (diagnosis only): all four pairs within 1 m at the true pose. The spread and the gate shares depend
  on this definition.
- **Rotation test**: the objects are turned after the extraction, so the extractor's level-sensor assumption is not
  tested (accepted). The frame of the query is only a gauge: any frame that turns with the query works; this one comes
  from the first query tuple. Map-frame bins are upright-free (no preferred axis, no singular orientation) but not
  exactly invariant: a turned query meets other bin borders (6-12 of 523 statuses change).
- **Neighbour sums**: near face borders the neighbour cell is the cell that holds the neighbour's centre in the next
  face, so the neighbourhood there is approximate (duplicates removed, a corner cell may be missed). A twin pair (two
  orderings of one query tuple on one map quad) in two adjacent bins counts twice in a sum (rare).
- **Lattice**: no blur and no slice step (votes only); the vertex hash is not checked for collisions per query
  (chance about n^2 / 2^63, below 1e-6 for a million vertices); both lifts double the splat work and memory.
- **Bit budget**: wrapping of the x, y fields (maps above about 393 km per axis with z bins, 12,600 km without) was not
  tested.
- **Decision**: unchanged for every variant. The 6-DoF form is a variant only; it was not run on test or the freeway.
  On Glen Shields test 2 of the 615 E queries pass the bound with the chosen variant (none with today's bins); the
  ratio rule refuses both.
- **One freeway query** changes its status under the rotation test (a rounding difference changes a rival group's
  pooled fit). The poses of all other answered queries agree within 2.2e-11 m.
- Not done: the 8-byte map quads (`idx=16`) with `vote3d` (the kernels read the same `tup` form, so it should work; not
  run); the triples (not part of this work); an idle-machine bench; [scale_bands.py](../scripts/study/scale_bands.py)
  was not edited (its rows take whole runs, and the runs here hold two methods); the same bands are in `bands_fw.csv`.
- [scale_plan.md](scale_plan.md) and [demo_status.md](demo_status.md) are not edited (the lead does).
