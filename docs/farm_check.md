# Farm-loop check: one straight rural road of the Boreas Road Trip (2026-12-16)

Small check, not a benchmark. Question of the user: another system (a multi-session submap SLAM) matched the keyframe
scan 1755090882861847 of drive `boreas-2025-08-13-09-01` into its own submap 170 m back along a straight road. Do we
place this scan, and do we give a false answer on this road?

## Answer

- **Test 1 (map from another session, drive 10-12): yes, the keyframe scan is placed.** Single scan: 0.03 m and
  0.04 deg from the truth (count 168.75 against the map level 107.9). Accumulation: 0.49 m (all of it along the road),
  0.22 deg. Over the stretch, single scan: 312 of 325 queries found, 0 wrong places.
- **Test 2 (own session, map = scans at least 10 s older): no answer for the keyframe scan** (single-scan count 27.5
  against the map level 68.0; the best raw pose lay 256 m back along the road, refused). Over the stretch, the single
  scan gave **5 false answers** (117-173 m back along the road), all in one small early map (52 keyframes, 117 m of road).
  The accumulation gave 0 false answers.

## Set-up

| Item | Value |
|---|---|
| Method | Final design, docs/map_null.md section 13 (`ours_uf_car`: objects + top-view corners, triples, gravity vote, finer index, count check, pick among 5) and its accumulation row, section 15 (query scan + earlier scans at every 10 m back to 60 m, moved by scan-to-scan GICP odometry; method `ours_ufa`). Car landmark values. No value changed. |
| Decision | Frozen map rule: map-only statistics of the same engine (every map view as a query, hypotheses within 30 m dropped; accumulation: raw views and window exclusion); answer if P <= 1e-3 for the count and for the lead; at least 20 views (single scan) / 100 views (accumulation). |
| Stretch | Path position 4,751-5,949 m of the 10.8 km loop of drive 09-01 (1,617 scans, 168 s); drive 10-12 on the same road (1,675 scans). Scans: `deskewed_scan` to the paired image time, truth `gt_T_map_lidar` (freeway pipeline). |
| Test 1 | Map: 2 m keyframes of 10-12 (497), truth poses. Queries: every 5th 09-01 scan + the keyframe scan (325). |
| Test 2 | Map: 2 m keyframes of the 09-01 stretch scans at least 100 frames (10 s) older than the query: block maps of 100 frames, as the loop-closure runs (KITTI rule). Map-only statistics of a block: the views of this block map and of the earlier ones. Queries: every scan with a map (1,417; the first 200 scans have none). |
| Labels | found = within 2 m and 5 deg of the truth; near = answer within 15 m; wrong = answer beyond 15 m; none = refused. |
| Along / across | Error of the answer along the road (tangent of the true path at the query) and across it. |

## Test 1: map = drive 10-12

| Row | Found | Near | Wrong | None | Along error, median / max (m) | Across error, median / max (m) |
|---|---|---|---|---|---|---|
| Single scan | 312 | 0 | 0 | 13 | 0.02 / 0.18 | 0.02 / 0.07 |
| Accumulation | 284 | 2 | 0 | 39 | 0.19 / 2.07 | 0.03 / 0.55 |

Keyframe scan:

| Row | Label | Error (m / deg) | Count / map level | Lead / map level | S / G | Counts of the 5 candidates |
|---|---|---|---|---|---|---|
| Single scan | found | 0.03 / 0.04 | 168.75 / 107.9 | 107.9 / 51.0 | 5.49 / 6.00 | 168.75, 60.4, 58.8, 60.9, 55.1 |
| Accumulation | found | 0.49 / 0.22 (along -0.49) | 167.6 / 160.3 | 167.6 / 91.1 | 3.20 / 5.15 | 167.6, 138.6, 124.0, 138.9, 111.1 |

S, G = -log10 of the chance that a wrong place of the map reaches the count or the lead (answer if both >= 3).

- The answers do not slide along the road. Of the raw poses (before the decision), 323 of 325 single-scan poses are
  within 2 m and 5 deg; the 2 others (66-69 m along the road, at the stretch end where the map ends) were refused.
- The 13 single-scan misses: 8 at 5,484-5,575 m and 3 at 5,923-5,935 m have the right pose (0.1 m) but too low a
  score (S 2.0-3.8, G 2.3-3.6); 2 at the stretch end (no map ahead).
- Accumulation: errors along the road up to 2.1 m (the two near answers, 2.06 and 2.08 m). The GICP odometry is weak
  along this road: against the truth, 1.13 m median (max 3.95 m) error over 52 scans (about 60 m). It finds 28 fewer
  than the single scan.

## Test 2: map = own session, at least 10 s older

The true place is not in the map, but the scanner sees 60-110 m behind the car, so a right pose can still be reached
from the map's landmarks. A right pose counts as found (project rule: found at every distance to the map). Every
answer beyond 2 m / 5 deg is a false one.

| Row | Answers | Found | Near | Wrong | None |
|---|---|---|---|---|---|
| Single scan | 13 | 8 | 0 | **5** | 1,404 |
| Accumulation | 27 | 25 | 2 | **0** | 1,390 |

False answers of the single scan (all in block 3: map of 52 keyframes, path 4,751-4,868 m; map level 25.1):

| Query scan | Query path (m) | Answer path (m) | Back along the road (m) | Across (m) | Count | S / G |
|---|---|---|---|---|---|---|
| 317 | 4,940 | 4,818 | 122.1 | -1.9 | 31.0 | 3.52 / 4.60 |
| 358 | 4,959 | 4,809 | 149.6 | 2.0 | 33.6 | 3.72 / 4.63 |
| 380 | 4,971 | 4,798 | 173.0 | -2.5 | 27.1 | 3.19 / 3.76 |
| 381 | 4,972 | 4,855 | 117.5 | -0.7 | 26.4 | 3.12 / 3.74 |
| 397 | 4,982 | 4,862 | 119.9 | -0.3 | 38.6 | 4.06 / 4.97 |

- This is the failure of the figure: a pose 117-173 m back along the same straight road. It occurs only in the
  smallest maps (52 views, just above the minimum of 20). From block 4 (78 keyframes) on, the map level is 54-132 and
  the single scan gives no false answer.
- This small map exists only because the test map starts at the start of the stretch. On the full drive the map at
  this place would hold the whole loop so far (about 2,400 keyframes at 4.75 km).
- Keyframe scan: single-scan count 27.5 against the level 68.0 (S 0.52); accumulation count 35.0 against 90.6. The
  raw pose of the single scan lay 256 m back along the road (accumulation: 321 m back, 97 deg off). Both refused.
- Raw poses before the decision: 1,353 of 1,417 single-scan poses are beyond 15 m; 82% of these are along the road
  (along error > 3 x across error). The decision refuses them because of the map level, not because the vote finds
  the right place.
- Accumulation found / near: 1.1-2.3 m from the truth, mostly along the road (odometry, see test 1).

Map levels per block (single / accumulation count level): block 2 (26 keyframes) 24.6 / 18.5, block 3 25.1 / 43.6,
block 4 53.6 / 93.5, blocks 5-13 59-68 / 91-105, block 14 131.7 / 180.6, blocks 15-16 101-103 / 169. The jump at
block 14 comes from map views at 5,500-5,560 m whose best wrong-place hypothesis lies 32-47 m along the road (just
beyond the 30 m drop): the straight road is self-similar, and the map statistics see it.

## Why: landmarks on this road

Median per scan (every 20th scan of the 09-01 stretch: 81 scans; freeway drive 2025-08-13-11-52: 150 scans, every
40th scan of its first part). Kinds by a coarse rule: corner = top-view corner; pole = object with a footprint of at
most 0.8 m and at least 2 m above the local ground; tree / bush = other object at least 2 m high; low object = below
2 m. Ground share = points within 0.3 m of the lowest point of their 2 m cell (not the measure of the other system,
which gave 82%).

| Set | Points | Landmarks | Objects | Corners | Pole | Tree / bush | Low object | Ground share |
|---|---|---|---|---|---|---|---|---|
| Farm road | 103,489 | 537 | 146 | 383 | 1 | 21 | 119 | 0.57 |
| Freeway | 162,818 | 600 | 162 | 425 | 2 | 50 | 104 | 0.39 |

- The count is close to the freeway's; the kind is not. The figure shows the corners in long lines parallel to the road
  (road edges, ditches, field edges), few poles and trees. Lines parallel to the road give the same triples at many
  places along it: the vote has a ridge along the road. A single scan that sees these lines and little else can fit
  117-256 m back.
- Keyframe scan, test 1: the best pose has 168.75, the next candidates 55-61 (a factor of 2.8). On the own-session map
  of test 2: 27.5 against 27.1 (no margin).

Figure: `data/work/demos/farm_check/fig_keyframe_test1.png` (keyframe scan landmarks on the 10-12 map at the true
pose); `fig_keyframe_test2.png` (on the own-session map: at the true pose, where the map has no landmarks, and at the
refused pose 256 m back).

## Cost of a full evaluation of the loop

| Item | Value |
|---|---|
| Drives | 5 (2025-08-13 09-01, 09-21, 09-46, 10-12, 10-36), 10.8 km each, same direction |
| Scans | 59,926 (10,772 / 12,742 / 12,890 / 12,242 / 11,280) |
| Disk | about 2.5 MB per scan: 150 GB for all scans (30 GB per drive). Free now: T9 38 GB, internal 137 GB. Every 5th scan as query + all scans of one map drive: about 30 + 4 x 6 = 54 GB |
| Download | 14 MB/s measured: 3 h for 150 GB, 1.1 h for 54 GB |
| Across sessions (map = one drive, queries = the other 4, every 5th scan, single + accumulation) | map 5,400 keyframes: build about 4 min, map-only step about 8 min (both modes); 9,600 queries at about 70 ms each (shared lock): 11 min; odometry of the query drives (accumulation, 95 ms per scan on 4 cores): about 75 min over 48,000 scans. About 1.7 h per map drive. |
| Loop closure (own session, block maps every 100 scans) | 120 block maps per drive, each rebuilt (4 s + 0.03 s per keyframe): about 2.5 h per drive, 12 h for 5 drives |

Times are from this run on a shared GPU (not valid as timing results).

## Limits

- One road of 1.2 km, one query drive. Test 2 maps start at the stretch start; the small early maps are an artefact
  of this (see test 2).
- The landmark kinds are from a coarse rule and the figure, not from labels.
- Ground truth: map poses and evaluation only. Accumulation: GICP odometry, no ground truth.

Code: `scripts/farm_check/select.py` (stretch), `farm_run.py` (odometry, tests, landmark statistics), `report.py`
(tables, figures), `chain.sh`. Outputs: `data/work/demos/farm_check/` (`test1.jsonl`, `test2.jsonl`, `summary.json`,
`lmstat.csv`, `stats/`, `maps/`, figures).
