# Robustness of the found answers against large maps (agent "selectivity", 2026-12-09)

Branch `next/robust` (from devel f05dadb). Development data only: KITTI 13 (k13) and NCLT 2012-05-26 (n0526) with their
maps. The 1,000 km map is the joint map of the plan `nclt0204/all` (`scale_lookup/maps/joint/ours_u_t_nclt0204_j1000`):
its own map is NCLT 2012-01-15, the map of n0526, so the development queries run on it without a rebuild; the test
queries of that plan were not run or read. Every number labelled ORACLE uses the ground truth of the development
queries after the run; the ground truth never reaches the method.

Final design (docs/scale_lookup.md sections 12-13): sub-cell index, fixed quota table of 256 entries per sub-cell
(stored without descriptors: `inplace:fmt=none,sub=1,quota=256`), member room 65,536, decision rule A (tail model of the
best count and of the lead from the map-only runs of the own map with the same engine, `null/<set>_q256.npz`, level
1e-3). Found = 2 m and 5 deg; wrong = beyond 15 m.

## 1. Where the right answers are lost (ORACLE)

Script `scripts/selectivity/robust_diag.py`. Per query of the positives (a map entry within 5 m):
- right entries in the map: the query probes (orderings of query triples) whose three landmarks, moved with the true
  pose, have their nearest own-map landmark within 1 m, whose map triple exists in the own map's triple set and whose
  descriptors lie within 0.8 m: the entries a lookup without a quota would read;
- right entries read: those among the candidates of the bounded read;
- the right pose group: the first vote group within 2 m of the truth (rank, votes), and the 5 candidates of the count
  check.

Each lost positive is put in the first class that applies:

| Query set | Map | Positives | Found | No right entry in the map | Right entries not read (all thinned out) | Read, right pose not in the vote list (50 groups) | In the list, not among the 5 candidates | Among the 5, refused by rule A or another pick | Right entries in the map, median | Right entries read, median | Share read (pooled) | Right votes / best other (median) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| k13 | own | 390 | 389 | 0 | 0 | 1 | 0 | 0 | 160 | 157 | 0.970 | 606 / 90 |
| k13 | 10 km | 390 | 389 | 0 | 0 | 1 | 0 | 0 | 160 | | 0.883 | 529 / 90 |
| k13 | 30 km | 390 | 388 | 0 | 0 | 1 | 1 | 0 | 160 | | 0.777 | 457 / 76 |
| k13 | 100 km | 390 | 387 | 0 | 0 | 1 | 1 | 1 | 160 | 100 | 0.612 | 336 / 47 |
| n0526 | own | 901 | 749 | 2 | 5 | 36 | 1 | 108 | 26 | 18 | 0.726 | 401 / 167 |
| n0526 | 100 km | 901 | 662 | 3 | 96 | 51 | 0 | 89 | 26 | 4 | 0.226 | 102 / 50 |
| n0526 | 1,000 km | 901 | 498 | 3 | 266 | 63 | 0 | 71 | 26 | 1 | 0.065 | 24 / 25 |

All 1,000 queries, rule A: n0526 found 778 (own), 691 (100 km), 525 (1,000 km), 0 wrong; k13 444 and 418.

- **The lead's expectation holds: the loss with map size is the thinning by the quota.** On n0526 the positives with no
  right entry read grow from 5 (own map) to 96 (100 km) and 266 (1,000 km); the other classes change little (36 -> 51 ->
  63 not in the vote list; 108 -> 89 -> 71 refused among the 5). The share of right entries read falls from 0.73 to 0.23
  and 0.065, as the sub-cells fill (a right entry survives with 256 / n).
- **Why NCLT and not KITTI:** an n0526 query has few right entries (median 26, a quarter has 12 or fewer); a k13 query
  has 160. With 160 entries, 61% read still leaves 100; with 26 entries and 6.5% read, the median query keeps 1 entry,
  and the right pose has 24 votes against 25 for the best chance place.
- On the own map the main loss is the count check (108 refused among the 5 candidates), not the lookup.

## 2. What the measurement points to: candidates

The loss is a shortage of right entries per query against the quota. Two ways: more right entries per query (more
query triples: the accumulated query), or a larger share of them kept (a key inside the sub-cell, or a deeper read).

### 2c. The accumulated query at map size (frozen form of docs/map_null.md section 15)

The scan plus earlier scans of the drive at every 10 m back to 60 m, moved by the scan-to-scan odometry (no ground
truth), objects and the 64 strongest corners of each earlier scan, at most 2,000 landmarks, voted with the query views.
Decision: rule A with the statistics of accumulated map views of the final engine on the own map (map_null
`bg_final_accrw/nclt/lm_test2`, window exclusion; levels 47.5 / 28.7). Script `scripts/selectivity/accum_run.py`; all
1,000 queries; shared GPU lock (times indicative: whole call including the cached landmarks of the earlier scans).

ACC_TABLE

### 2b. A deeper second pass for the queries without an answer

TIER_TABLE

### 2a. A key inside the sub-cell

KEY_TABLE

## 3. Verdict

VERDICT
