# Boreas Road Trip: our LiDAR place recognition on every drive (2026-12-16/17)

The user's request: "run our lidar pr work on the rest of the boreas rt sequences". Every Road Trip drive except the
three freeway drives (done before) was run: 70 drives on 6 routes, 90,447 query scans.

## Method and terms

| Item | Value |
|---|---|
| Method | Frozen final design of docs/map_null.md section 13 (`ours_uf_car`: objects + top-view corners, triples, gravity vote, finer index, count check, pick among 5), single scan. Car landmark values. No value changed. |
| Decision | Thresholds from the map: map-only statistics (every map view as a query, hypotheses within 30 m dropped); answer if the chance that a wrong place of the map reaches the count and the lead is at most 1e-3 each. "Map level" = the count (lead) at this chance. |
| Map | One map drive per route, one keyframe every 2 m of travel (truth poses of the map drive). Glen Shields: the 2020 drive `boreas-2020-11-26-13-58` (old Boreas), as the brief says. |
| Queries | One scan every 5 m of travel of every other drive of the route. Scans de-skewed to the paired image time; truth = `Sequence.gt_T_map_lidar`. |
| Labels | found = answer within 2 m and 5 deg of the truth; near = answer within 15 m; wrong = answer beyond 15 m (a false answer); none = no answer. |
| Recall | found among the queries with a map keyframe within 5 m (the positives of the benchmark, form (a)). |
| Direction | same / opposite: heading of the query against the nearest map keyframe (less / more than 90 deg). Queries far from the map drive get the direction of the nearest keyframe; it has no meaning there. |
| Control | Farm queries against the freeway map drive 2025-07-18-16-24 (2 m keyframes among the 22,003 freeway scans on disk: 19,390 keyframes). Only the start of the loop is on the freeway: an answer is right only there. |
| Accumulation | Not run. The query drives are thinned to one scan every 5 m, so there are no consecutive scans for its odometry. Only the 1.2 km farm stretch has them (docs/farm_check.md). |

## Result per route (sum over the query drives)

| Route | Map drive | Direction | Query drives | Queries | Found | Near | Wrong | None | Recall (map within 5 m) |
|---|---|---|---|---|---|---|---|---|---|
| Farm loop | 2025-08-13-10-12 | same | 9 | 17,261 | 13,688 | 0 | 0 | 3,573 | 79.3% of 17,254 |
| Farm loop | 2025-08-13-10-12 | opposite | 9 | 24 | 24 | 0 | 0 | 0 | 100.0% of 24 |
| Farm loop, control | 2025-07-18-16-24 (freeway) | same | 3 | 1,977 | 90 | 0 | 0 | 1,887 | 100.0% of 53 |
| Farm loop, control | 2025-07-18-16-24 (freeway) | opposite | 3 | 3,778 | 29 | 0 | 0 | 3,749 | 100.0% of 9 |
| Short road | 2024-12-04-14-28 | same | 4 | 1,343 | 775 | 0 | 0 | 568 | 57.7% of 1,343 |
| Short road | 2024-12-04-14-28 | opposite | 5 | 1,545 | 628 | 1 | 1 | 915 | 100.0% of 253 |
| Glen Shields | 2020-11-26-13-58 | same | 33 | 28,348 | 20,520 | 6 | 8 | 7,814 | 93.3% of 21,659 |
| Glen Shields | 2020-11-26-13-58 | opposite | 33 | 7,797 | 2,612 | 0 | 1 | 5,184 | 84.1% of 2,652 |
| Loop of 2025-08-06 | 2025-08-06-06-33 | same | 6 | 9,510 | 8,311 | 1,153 | 0 | 46 | 88.0% of 9,426 |
| Loop of 2025-08-06 | 2025-08-06-06-33 | opposite | 6 | 48 | 44 | 4 | 0 | 0 | 91.7% of 48 |
| Loop of 2024-12-04 | 2024-12-04-11-45 | same | 4 | 7,626 | 4,849 | 0 | 0 | 2,777 | 63.6% of 7,626 |
| Loop of 2024-12-04 | 2024-12-04-11-45 | opposite | 1 | 1 | 1 | 0 | 0 | 0 | 100.0% of 1 |
| Loop of 2025-07-18 | 2025-07-18-10-00 | same | 4 | 11,189 | 9,108 | 1,404 | 0 | 677 | 81.4% of 11,188 |

- **False answers: 10 of 90,447 queries** (9 Glen Shields, 1 short road). Control: 119 answers of 5,755 queries on the
  freeway map, all right (on the shared freeway part), 0 false.
- Glen Shields: 9 of the 10,066 queries more than 200 m from the 2020 map route (the out-and-back drives and the
  2.7 km variant leave it) gave a false answer: 0.9 per 1,000, the false-answer chance the map rule is set to (1e-3).
- The near answers of the two 2025 summer loops are not errors of ours: see "Truth heights" below.

## Fall-off with the distance to the map drive (query truth to the nearest map keyframe)

| Route | Direction | Distance to the map drive (m) | Queries | Found | Found % | Wrong |
|---|---|---|---|---|---|---|
| Farm loop | same | 0-5 | 17,254 | 13,681 | 79.3 | 0 |
| Farm loop | same | 5-15 | 7 | 7 | 100.0 | 0 |
| Farm loop | opposite | 0-5 | 24 | 24 | 100.0 | 0 |
| Short road | same | 0-5 | 1,343 | 775 | 57.7 | 0 |
| Short road | opposite | 0-5 | 253 | 253 | 100.0 | 0 |
| Short road | opposite | 5-15 | 424 | 279 | 65.8 | 1 |
| Short road | opposite | 15-30 | 740 | 90 | 12.2 | 0 |
| Short road | opposite | 30-50 | 75 | 5 | 6.7 | 0 |
| Short road | opposite | 50-200 | 53 | 1 | 1.9 | 0 |
| Glen Shields | same | 0-5 | 21,659 | 20,208 | 93.3 | 0 |
| Glen Shields | same | 5-15 | 194 | 116 | 59.8 | 0 |
| Glen Shields | same | 15-30 | 62 | 57 | 91.9 | 0 |
| Glen Shields | same | 30-50 | 169 | 139 | 82.2 | 0 |
| Glen Shields | same | 50-200 | 326 | 0 | 0.0 | 0 |
| Glen Shields | same | >200 | 5,938 | 0 | 0.0 | 8 |
| Glen Shields | opposite | 0-5 | 2,652 | 2,231 | 84.1 | 0 |
| Glen Shields | opposite | 5-15 | 84 | 83 | 98.8 | 0 |
| Glen Shields | opposite | 15-30 | 238 | 227 | 95.4 | 0 |
| Glen Shields | opposite | 30-50 | 67 | 48 | 71.6 | 0 |
| Glen Shields | opposite | 50-200 | 628 | 23 | 3.7 | 0 |
| Glen Shields | opposite | >200 | 4,128 | 0 | 0.0 | 1 |
| Loop of 2025-08-06 | same | 0-5 | 9,426 | 8,293 | 88.0 | 0 |
| Loop of 2025-08-06 | same | 5-15 | 84 | 18 | 21.4 | 0 |
| Loop of 2025-08-06 | opposite | 0-5 | 48 | 44 | 91.7 | 0 |
| Loop of 2024-12-04 | same | 0-5 | 7,626 | 4,849 | 63.6 | 0 |
| Loop of 2024-12-04 | opposite | 0-5 | 1 | 1 | 100.0 | 0 |
| Loop of 2025-07-18 | same | 0-5 | 11,188 | 9,107 | 81.4 | 0 |
| Loop of 2025-07-18 | same | 5-15 | 1 | 1 | 100.0 | 0 |

## Landmarks, map level and time per query

Landmarks: median per query scan; kinds by the coarse rule of docs/farm_check.md on every 10th query scan (corner =
top-view corner; pole = object of at most 0.8 m footprint and at least 2 m high; tree / bush = other object at least
2 m high; low object = below 2 m); ground share = points within 0.3 m of the lowest point of their 2 m cell. Time:
whole call (landmark extraction of the scan + engine + decision), median, shared machine: not a timing result.

| Route | Map keyframes | Map level count / lead | Landmarks per query scan | Corners | Objects | Poles | Trees / bushes | Low objects | Ground share | Time per query (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| Farm loop, control | 19390 | 97.3 / 47.9 | 519 | 379 | 119 | 2 | 23 | 77 | 0.52 | 14.4 |
| Farm loop | 4178 | 99.6 / 47.3 | 518 | 384 | 115 | 2 | 25 | 74 | 0.51 | 17.0 |
| Glen Shields | 3196 | 35.3 / 21.6 | 684 | 489 | 194 | 10 | 128 | 48 | 0.33 | 14.7 |
| Loop of 2025-07-18 | 5927 | 106.3 / 48.2 | 848 | 656 | 192 | 24 | 123 | 38 | 0.13 | 16.7 |
| Loop of 2025-08-06 | 3523 | 61.7 / 23.0 | 734 | 447 | 273 | 16 | 165 | 86 | 0.26 | 14.5 |
| Loop of 2024-12-04 | 4042 | 57.2 / 24.5 | 226 | 126 | 90 | 1 | 40 | 42 | 0.42 | 13.8 |
| Short road | 800 | 61.1 / 28.5 | 516 | 362 | 111 | 1 | 59 | 27 | 0.25 | 14.0 |

## What limits each route

- **Farm loop (10.8 km, 9 query drives):** same day as the map (2025-08-13): 96.9-97.9% recall, 0 false. 26 days
  earlier (2025-07-18, 5 drives): 61.4-70.0%. The misses are spread along the rural roads (route figure): the
  landmarks there are lines of corners along the road (docs/farm_check.md), and the fields and verges changed in 26
  days. No false answer, also not on the straight road of the user's figure.
- **Short road (2 km):** same direction 57.3-58.1% in every drive. The misses are one block of about 0.8 km in the
  middle, a road between concrete barriers (repeated pattern; scan check figure): no answer there, no false answer.
  Opposite direction: 100% of the few queries within 5 m; 65.8% at 5-15 m (279 of 424) (corrected 2026-12-25, docs/proof/numbers.md item 8 and D5; was: 62.7%), 12.2% at 15-30 m (the other carriageway).
  1 false answer: drive 2024-12-04-15-10 (opposite), scan 85, 16.4 m from the truth along the road (corrected 2026-12-25, docs/proof/numbers.md item 7 and D6; was: 16.5 m), heading right
  (1 deg), 11.6 m from the map route; count 65.4 against the map level 61.1 (S 3.58, G 3.53).
- **Glen Shields (2020 map, 33 drives of 2024-12 to 2025-09):** 4-5 years after the map: 93.3% same direction,
  84.1% opposite. The 7.9 km loop drives: 90.3-99.3% (same direction); the 5.4 km variants 87.8-94.0%; the 2.7 km
  variants (2025-02): 72.7-80.2%.
  Parts more than 50 m from the 2020 route: almost no right answer (opposite direction 3.7% found at 50-200 m, where
  the scans still overlap the map), 9 false answers beyond 600 m (next section).
- **Loop of 2025-08-06 (8.6 km, 6 query drives, slow traffic):** 88.0% found; with the truth height error ignored
  (horizontal error within 2 m) 9,155 of 9,558 (95.8%).
- **Loop of 2024-12-04 (11.1 km, 4 drives):** 63.4-63.8% in every drive. The misses are one block of about 1.7 km in
  the middle (open area; 226 landmarks per scan, the fewest of all routes). No false answer.
- **Loop of 2025-07-18 (16.3 km, 4 drives):** 81.4% found; horizontal within 2 m 10,512 of 11,189 (94.0%). Drive
  11-53 has the largest truth height error (818 near answers).

## Truth heights (near answers of the 2025 summer loops)

The 1,404 (loop of 2025-07-18) and 1,153 (loop of 2025-08-06) near answers have a horizontal error of 1.0-1.2 m
(median) and a height error of 2.2 m (median, up to 4.2 m). At the same place (query truth within 1.5 m of a map
keyframe), the truth height of the query drive and of the map drive differ by 2.3 m (median) for these answers and by
0.1-0.3 m for the found answers; our height agrees with the map truth to 0.03 m (median). So the near answers come
from height errors of the Applanix truth between drives, not from our poses. The labels are left as they are (no
change of the rule); the horizontal counts are given for information. The found answers show no constant offset in
any drive (median along / across error at most 0.04 m, except drive 2025-07-18-11-53: -0.39 / -0.38 m).

## False answers: where they point and why (as docs/map_null.md section 16)

| Route | Query drive, scan | Truth to the map route (m) | Answer error (m / deg) | Answer to a map keyframe (m) | Count / lead | S / G | True place among the 50 hypotheses |
|---|---|---|---|---|---|---|---|
| Short road | 2024-12-04-15-10, 85 | 11.6 | 16.4 / 1.3 (corrected 2026-12-25, docs/proof/numbers.md D6; was: 16.5) | 11.2 | 65.4 / 34.4 | 3.58 / 3.53 | no |
| Glen Shields | 2024-12-03-13-13, 861 | 1,605 | 2,856 / 164.3 | 8.1 | 49.0 / 49.0 | 4.39 / 6.70 | no |
| Glen Shields | 2024-12-03-13-13, 863 | 1,615 | 2,871 / 164.4 | 9.1 | 47.3 / 25.0 | 4.22 / 3.46 | no |
| Glen Shields | 2024-12-10-12-07, 831 | 1,456 | 2,734 / 162.5 | 9.2 | 39.8 / 22.4 | 3.45 / 3.10 | no |
| Glen Shields | 2024-12-10-12-07, 851 | 1,584 | 2,856 / 163.6 | 6.3 | 38.6 / 23.0 | 3.34 / 3.19 | no |
| Glen Shields | 2024-12-10-12-07, 1113 | 2,749 | 3,738 / 106.3 | 2.1 | 38.3 / 29.6 | 3.30 / 4.09 | no |
| Glen Shields | 2024-12-10-12-38, 814 | 1,456 | 2,723 / 18.1 | 4.1 | 39.8 / 28.9 | 3.45 / 3.99 | no |
| Glen Shields | 2024-12-10-12-56, 1 | 4,755 | 5,540 / 12.6 | 1.1 | 35.9 / 23.5 | 3.05 / 3.26 | no |
| Glen Shields | 2024-12-10-12-56, 704 | 1,558 | 2,825 / 15.9 | 4.9 | 44.3 / 23.0 | 3.91 / 3.19 | no |
| Glen Shields | 2024-12-10-12-56, 897 | 602 | 812 / 96.0 | 14.6 | 36.8 / 26.3 | 3.14 / 3.63 | no |

- Glen Shields: every false answer is a query far outside the 2020 map (602-4,755 m): the place is not in the map
  (case 1 of section 16). The answer lies on the map route (1-15 m from a keyframe). Map level 35.3: the counts of
  these answers (35.9-49.0) are just above it. Four answers are reversed (162-164 deg from the query heading) and lie at the
  same map place: scans 861 / 863 of 13-13 and 831 / 851 of 12-07 (the same road in two drives); two more are 96-106
  deg off. The best counts of
  the 1,167 queries of drive 12-07 outside the map (median 10.2, 90% 16.8, max 39.8) match the map's own
  statistics (median 10.0, 90% 16.0, max 39.9): the null model holds, and 9 / 10,066 is its set rate.
- Short road: a slide of 16.4 m along the road (corrected 2026-12-25, docs/proof/numbers.md item 7 and D6; was: 16.5 m) on the opposite carriageway, just beyond the 15 m limit; the true place
  is not among the hypotheses.

## Disk and what did not run

| Item | Value |
|---|---|
| New scans, internal (`data/datasets/boreas_rt/`) | 72 GB: farm 09-46 and 07-18-15-12, short road (3 drives), Glen Shields (4 drives), loop of 2025-08-06 (map and 12-20) |
| New scans, T9 (`/media/leonard/T9/ellipse-recog/boreas/`) | 16.4 GB in the first chain (farm 10-12 map, 09-01 queries); 363.8 GB in the second chain (all other drives); T9 free at the end 67 GB (limit 60) |
| Work files (`data/work/demos/boreas_rt/`) | 15 GB (maps, engine caches; the freeway control map is the largest) |
| Not run | The 3 freeway drives (done before). No drive was left out by the disk limit. |

Times of the chains: first chain 18:30-21:18 (farm, short road, Glen Shields 4 drives, loop of 2025-08-06 1 drive),
second chain 21:18-02:33 (all other drives). Map build 1-7 min per map (freeway control map 44 min), map-only step
0.2-3 min (control 20 min).

## Limits

- One map drive per route; no map from several drives.
- The direction label of queries far from the map route has no meaning.
- The near label of the summer loops mixes truth height errors with our errors (see "Truth heights").
- Landmark kinds from a coarse rule, not from labels. Times from a shared machine.

Code: `scripts/farm_check/rt.py` (plan, budgeted download, map, queries), `rt_chain.sh`, `rt_chain2.sh`,
`rt_report.py` (tables, figures). Outputs `data/work/demos/boreas_rt/`: `runs/*.jsonl` (one row per query), `report.json`,
`*/result.json`, route figures `fig_route_rt_<route>_map.png` (and `fig_route_rt_farm_control.png`), scan check
`fig_scan_check.png`.

## Appendix: every query drive

| Route | Query drive | Direction | Queries | Found | Near | Wrong | None | Recall |
|---|---|---|---|---|---|---|---|---|
| Farm loop | 2025-07-18-14-55 | same | 1876 | 1314 | 0 | 0 | 562 | 70.0% of 1876 |
| Farm loop | 2025-07-18-14-55 | opposite | 10 | 10 | 0 | 0 | 0 | 100.0% of 10 |
| Farm loop | 2025-07-18-15-12 | same | 1893 | 1202 | 0 | 0 | 691 | 63.4% of 1886 |
| Farm loop | 2025-07-18-15-12 | opposite | 1 | 1 | 0 | 0 | 0 | 100.0% of 1 |
| Farm loop | 2025-07-18-15-30 | same | 1928 | 1234 | 0 | 0 | 694 | 64.0% of 1928 |
| Farm loop | 2025-07-18-15-30 | opposite | 1 | 1 | 0 | 0 | 0 | 100.0% of 1 |
| Farm loop | 2025-07-18-15-48 | same | 1877 | 1174 | 0 | 0 | 703 | 62.5% of 1877 |
| Farm loop | 2025-07-18-15-48 | opposite | 4 | 4 | 0 | 0 | 0 | 100.0% of 4 |
| Farm loop | 2025-07-18-16-05 | same | 1870 | 1149 | 0 | 0 | 721 | 61.4% of 1870 |
| Farm loop | 2025-07-18-16-05 | opposite | 2 | 2 | 0 | 0 | 0 | 100.0% of 2 |
| Farm loop | 2025-08-13-09-01 | same | 1932 | 1891 | 0 | 0 | 41 | 97.9% of 1932 |
| Farm loop | 2025-08-13-09-01 | opposite | 2 | 2 | 0 | 0 | 0 | 100.0% of 2 |
| Farm loop | 2025-08-13-09-21 | same | 1980 | 1930 | 0 | 0 | 50 | 97.5% of 1980 |
| Farm loop | 2025-08-13-09-21 | opposite | 1 | 1 | 0 | 0 | 0 | 100.0% of 1 |
| Farm loop | 2025-08-13-09-46 | same | 1925 | 1876 | 0 | 0 | 49 | 97.5% of 1925 |
| Farm loop | 2025-08-13-09-46 | opposite | 2 | 2 | 0 | 0 | 0 | 100.0% of 2 |
| Farm loop | 2025-08-13-10-36 | same | 1980 | 1918 | 0 | 0 | 62 | 96.9% of 1980 |
| Farm loop | 2025-08-13-10-36 | opposite | 1 | 1 | 0 | 0 | 0 | 100.0% of 1 |
| Farm loop, control | 2025-07-18-15-12 | same | 646 | 31 | 0 | 0 | 615 | 100.0% of 14 |
| Farm loop, control | 2025-07-18-15-12 | opposite | 1248 | 9 | 0 | 0 | 1239 | 100.0% of 3 |
| Farm loop, control | 2025-08-13-09-01 | same | 659 | 30 | 0 | 0 | 629 | 100.0% of 19 |
| Farm loop, control | 2025-08-13-09-01 | opposite | 1275 | 8 | 0 | 0 | 1267 | 100.0% of 3 |
| Farm loop, control | 2025-08-13-09-46 | same | 672 | 29 | 0 | 0 | 643 | 100.0% of 20 |
| Farm loop, control | 2025-08-13-09-46 | opposite | 1255 | 12 | 0 | 0 | 1243 | 100.0% of 3 |
| Short road | 2024-12-04-14-34 | opposite | 305 | 121 | 0 | 0 | 184 | 100.0% of 51 |
| Short road | 2024-12-04-14-38 | same | 338 | 196 | 0 | 0 | 142 | 58.0% of 338 |
| Short road | 2024-12-04-14-44 | opposite | 322 | 127 | 0 | 0 | 195 | 100.0% of 53 |
| Short road | 2024-12-04-14-50 | same | 341 | 196 | 0 | 0 | 145 | 57.5% of 341 |
| Short road | 2024-12-04-14-59 | opposite | 310 | 127 | 0 | 0 | 183 | 100.0% of 45 |
| Short road | 2024-12-04-15-04 | same | 335 | 192 | 0 | 0 | 143 | 57.3% of 335 |
| Short road | 2024-12-04-15-10 | opposite | 301 | 125 | 1 | 1 | 174 | 100.0% of 55 |
| Short road | 2024-12-04-15-19 | same | 329 | 191 | 0 | 0 | 138 | 58.1% of 329 |
| Short road | 2024-12-04-15-24 | opposite | 307 | 128 | 0 | 0 | 179 | 100.0% of 49 |
| Glen Shields | 2024-12-03-10-24 | same | 1352 | 1332 | 0 | 0 | 20 | 98.6% of 1342 |
| Glen Shields | 2024-12-03-10-24 | opposite | 63 | 60 | 0 | 0 | 3 | 95.2% of 63 |
| Glen Shields | 2024-12-03-12-54 | same | 1367 | 1333 | 0 | 0 | 34 | 97.6% of 1364 |
| Glen Shields | 2024-12-03-12-54 | opposite | 50 | 45 | 0 | 0 | 5 | 90.0% of 50 |
| Glen Shields | 2024-12-03-13-13 | same | 1230 | 288 | 0 | 2 | 940 | 95.9% of 291 |
| Glen Shields | 2024-12-03-13-13 | opposite | 392 | 23 | 0 | 0 | 369 | 100.0% of 23 |
| Glen Shields | 2024-12-03-13-34 | same | 598 | 222 | 0 | 0 | 376 | 96.9% of 228 |
| Glen Shields | 2024-12-03-13-34 | opposite | 891 | 21 | 0 | 0 | 870 | 76.5% of 17 |
| Glen Shields | 2024-12-05-14-12 | same | 656 | 145 | 1 | 0 | 510 | 87.8% of 164 |
| Glen Shields | 2024-12-05-14-12 | opposite | 306 | 81 | 0 | 0 | 225 | 96.8% of 63 |
| Glen Shields | 2024-12-05-14-25 | same | 1356 | 1330 | 0 | 0 | 26 | 98.2% of 1355 |
| Glen Shields | 2024-12-05-14-25 | opposite | 72 | 68 | 0 | 0 | 4 | 94.4% of 72 |
| Glen Shields | 2024-12-10-12-07 | same | 1190 | 273 | 0 | 3 | 914 | 96.7% of 274 |
| Glen Shields | 2024-12-10-12-07 | opposite | 405 | 34 | 0 | 0 | 371 | 91.9% of 37 |
| Glen Shields | 2024-12-10-12-24 | same | 571 | 202 | 0 | 0 | 369 | 98.0% of 203 |
| Glen Shields | 2024-12-10-12-24 | opposite | 875 | 42 | 0 | 0 | 833 | 91.7% of 36 |
| Glen Shields | 2024-12-10-12-38 | same | 1179 | 278 | 0 | 1 | 900 | 96.9% of 262 |
| Glen Shields | 2024-12-10-12-38 | opposite | 395 | 30 | 0 | 0 | 365 | 85.7% of 35 |
| Glen Shields | 2024-12-10-12-56 | same | 596 | 229 | 0 | 2 | 365 | 99.1% of 227 |
| Glen Shields | 2024-12-10-12-56 | opposite | 892 | 20 | 0 | 1 | 871 | 66.7% of 15 |
| Glen Shields | 2024-12-23-16-27 | same | 636 | 141 | 0 | 0 | 495 | 92.1% of 152 |
| Glen Shields | 2024-12-23-16-27 | opposite | 306 | 90 | 0 | 0 | 216 | 96.0% of 75 |
| Glen Shields | 2024-12-23-16-44 | same | 630 | 143 | 0 | 0 | 487 | 94.0% of 151 |
| Glen Shields | 2024-12-23-16-44 | opposite | 309 | 79 | 0 | 0 | 230 | 86.8% of 68 |
| Glen Shields | 2024-12-23-17-01 | same | 659 | 130 | 1 | 0 | 528 | 88.4% of 146 |
| Glen Shields | 2024-12-23-17-01 | opposite | 303 | 79 | 0 | 0 | 224 | 94.4% of 71 |
| Glen Shields | 2024-12-23-17-18 | same | 637 | 129 | 0 | 0 | 508 | 89.0% of 145 |
| Glen Shields | 2024-12-23-17-18 | opposite | 313 | 90 | 0 | 0 | 223 | 93.4% of 76 |
| Glen Shields | 2025-01-08-10-59 | same | 1367 | 1349 | 0 | 0 | 18 | 98.7% of 1362 |
| Glen Shields | 2025-01-08-10-59 | opposite | 52 | 48 | 0 | 0 | 4 | 92.3% of 52 |
| Glen Shields | 2025-01-08-11-22 | same | 1371 | 1357 | 0 | 0 | 14 | 99.0% of 1368 |
| Glen Shields | 2025-01-08-11-22 | opposite | 50 | 42 | 0 | 0 | 8 | 84.0% of 50 |
| Glen Shields | 2025-01-08-12-28 | same | 1385 | 1374 | 0 | 0 | 11 | 99.3% of 1380 |
| Glen Shields | 2025-01-08-12-28 | opposite | 47 | 42 | 0 | 0 | 5 | 89.4% of 47 |
| Glen Shields | 2025-02-15-15-58 | same | 321 | 236 | 1 | 0 | 84 | 72.7% of 297 |
| Glen Shields | 2025-02-15-15-58 | opposite | 180 | 155 | 0 | 0 | 25 | 85.2% of 149 |
| Glen Shields | 2025-02-15-16-08 | same | 309 | 234 | 0 | 0 | 75 | 78.4% of 268 |
| Glen Shields | 2025-02-15-16-08 | opposite | 205 | 175 | 0 | 0 | 30 | 82.9% of 170 |
| Glen Shields | 2025-02-15-16-16 | same | 323 | 253 | 0 | 0 | 70 | 80.2% of 278 |
| Glen Shields | 2025-02-15-16-16 | opposite | 193 | 158 | 0 | 0 | 35 | 78.9% of 166 |
| Glen Shields | 2025-02-15-16-25 | same | 291 | 215 | 0 | 0 | 76 | 75.1% of 245 |
| Glen Shields | 2025-02-15-16-25 | opposite | 213 | 174 | 0 | 0 | 39 | 79.3% of 188 |
| Glen Shields | 2025-02-15-16-33 | same | 317 | 246 | 0 | 0 | 71 | 79.1% of 282 |
| Glen Shields | 2025-02-15-16-33 | opposite | 191 | 160 | 0 | 0 | 31 | 82.1% of 162 |
| Glen Shields | 2025-02-15-16-58 | same | 1369 | 1297 | 1 | 0 | 71 | 95.2% of 1360 |
| Glen Shields | 2025-02-15-16-58 | opposite | 85 | 77 | 0 | 0 | 8 | 90.6% of 85 |
| Glen Shields | 2025-02-15-17-19 | same | 1316 | 1243 | 1 | 0 | 72 | 94.6% of 1313 |
| Glen Shields | 2025-02-15-17-19 | opposite | 79 | 68 | 0 | 0 | 11 | 86.1% of 79 |
| Glen Shields | 2025-02-21-14-51 | same | 1381 | 1305 | 0 | 0 | 76 | 94.5% of 1381 |
| Glen Shields | 2025-02-21-14-51 | opposite | 58 | 46 | 0 | 0 | 12 | 79.3% of 58 |
| Glen Shields | 2025-02-22-11-24 | same | 345 | 267 | 0 | 0 | 78 | 76.3% of 321 |
| Glen Shields | 2025-02-22-11-24 | opposite | 146 | 117 | 0 | 0 | 29 | 76.7% of 120 |
| Glen Shields | 2025-02-22-11-32 | same | 1384 | 1298 | 0 | 0 | 86 | 93.8% of 1384 |
| Glen Shields | 2025-02-22-11-32 | opposite | 61 | 43 | 0 | 0 | 18 | 70.5% of 61 |
| Glen Shields | 2025-02-22-11-52 | same | 357 | 274 | 0 | 0 | 83 | 75.5% of 331 |
| Glen Shields | 2025-02-22-11-52 | opposite | 141 | 117 | 0 | 0 | 24 | 79.5% of 117 |
| Glen Shields | 2025-02-22-12-01 | same | 351 | 274 | 0 | 0 | 77 | 77.9% of 330 |
| Glen Shields | 2025-02-22-12-01 | opposite | 145 | 118 | 0 | 0 | 27 | 77.8% of 117 |
| Glen Shields | 2025-02-22-12-09 | same | 355 | 276 | 0 | 0 | 79 | 77.0% of 331 |
| Glen Shields | 2025-02-22-12-09 | opposite | 140 | 114 | 0 | 0 | 26 | 77.8% of 117 |
| Glen Shields | 2025-02-22-12-18 | same | 349 | 278 | 0 | 0 | 71 | 79.1% of 326 |
| Glen Shields | 2025-02-22-12-18 | opposite | 143 | 115 | 0 | 0 | 28 | 76.9% of 117 |
| Glen Shields | 2025-02-22-12-26 | same | 1399 | 1304 | 0 | 0 | 95 | 93.2% of 1399 |
| Glen Shields | 2025-02-22-12-26 | opposite | 47 | 40 | 0 | 0 | 7 | 85.1% of 47 |
| Glen Shields | 2025-09-22-13-16 | same | 1401 | 1265 | 1 | 0 | 135 | 90.3% of 1399 |
| Glen Shields | 2025-09-22-13-16 | opposite | 49 | 41 | 0 | 0 | 8 | 83.7% of 49 |
| Loop of 2025-08-06 | 2025-08-06-07-05 | same | 1548 | 1422 | 122 | 0 | 4 | 91.9% of 1548 |
| Loop of 2025-08-06 | 2025-08-06-07-05 | opposite | 8 | 7 | 1 | 0 | 0 | 87.5% of 8 |
| Loop of 2025-08-06 | 2025-08-06-07-41 | same | 1583 | 1308 | 272 | 0 | 3 | 82.6% of 1583 |
| Loop of 2025-08-06 | 2025-08-06-07-41 | opposite | 3 | 2 | 1 | 0 | 0 | 66.7% of 3 |
| Loop of 2025-08-06 | 2025-08-06-08-35 | same | 1593 | 1240 | 347 | 0 | 6 | 81.2% of 1527 |
| Loop of 2025-08-06 | 2025-08-06-08-35 | opposite | 5 | 3 | 2 | 0 | 0 | 60.0% of 5 |
| Loop of 2025-08-06 | 2025-08-06-10-48 | same | 1589 | 1586 | 0 | 0 | 3 | 99.8% of 1582 |
| Loop of 2025-08-06 | 2025-08-06-10-48 | opposite | 9 | 9 | 0 | 0 | 0 | 100.0% of 9 |
| Loop of 2025-08-06 | 2025-08-06-11-32 | same | 1584 | 1161 | 412 | 0 | 11 | 73.1% of 1574 |
| Loop of 2025-08-06 | 2025-08-06-11-32 | opposite | 18 | 18 | 0 | 0 | 0 | 100.0% of 18 |
| Loop of 2025-08-06 | 2025-08-06-12-20 | same | 1613 | 1594 | 0 | 0 | 19 | 98.8% of 1612 |
| Loop of 2025-08-06 | 2025-08-06-12-20 | opposite | 5 | 5 | 0 | 0 | 0 | 100.0% of 5 |
| Loop of 2024-12-04 | 2024-12-04-11-56 | same | 1920 | 1221 | 0 | 0 | 699 | 63.6% of 1920 |
| Loop of 2024-12-04 | 2024-12-04-12-08 | same | 1883 | 1196 | 0 | 0 | 687 | 63.5% of 1883 |
| Loop of 2024-12-04 | 2024-12-04-12-19 | same | 1942 | 1232 | 0 | 0 | 710 | 63.4% of 1942 |
| Loop of 2024-12-04 | 2024-12-04-12-34 | same | 1881 | 1200 | 0 | 0 | 681 | 63.8% of 1881 |
| Loop of 2024-12-04 | 2024-12-04-12-34 | opposite | 1 | 1 | 0 | 0 | 0 | 100.0% of 1 |
| Loop of 2025-07-18 | 2025-07-18-10-33 | same | 2813 | 2572 | 81 | 0 | 160 | 91.4% of 2813 |
| Loop of 2025-07-18 | 2025-07-18-11-00 | same | 2756 | 2530 | 70 | 0 | 156 | 91.8% of 2756 |
| Loop of 2025-07-18 | 2025-07-18-11-25 | same | 2817 | 2201 | 435 | 0 | 181 | 78.1% of 2817 |
| Loop of 2025-07-18 | 2025-07-18-11-53 | same | 2803 | 1805 | 818 | 0 | 180 | 64.4% of 2802 |
