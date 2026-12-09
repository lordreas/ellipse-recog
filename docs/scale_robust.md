# Robustness of the found answers against large maps (agent "selectivity", 2026-12-09)

Sections 1 and 2c (runs to x100) are the agent's. Its later jobs never started (a wait loop of its script matched
its own launch command); the lead ran them unchanged on 2026-12-09 evening (`run_tier.sh`, `run_x1000.sh`, the map
`xj1000` rebuilt with `bench.py joint`) and wrote the tables of 2c (x1000), 2b, 2a and the verdict.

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

| step | found / near / wrong / distractor (rule A) | out-of-map answers | ms median (90%) | GPU resident GB |
|---|---|---|---|---|
| own | 854 / 36 / 0 / 0 | - | 70.3 (92.9) | 0.08 |
| 100 km | 795 / 8 / 0 / 0 | - | 60.8 (79.8) | 0.91 |
| 1,000 km | 649 / 6 / 0 / 0 | - | 98.3 (154.5) | 4.97 |
| x100 (100 km without the own map) | - | 0 | 49.9 (72.2) | 2.03 |
| x1000 (1,000 km without the own map) | - | 0 | 93.1 (98.4) | 4.97 |

Single scan in the same harness at x1000 (`accum_run.py run --step x1000 --single`, statistics `n0526_q256`, levels
27.0 / 16.1): 0 out-of-map answers of 1,000 (largest S 1.78, largest G 2.19), median 25.9 ms.

- Accumulation against the single scan (section 1: 778 / 691 / 525): +76 on the own map, +104 at 100 km, +124 at
  1,000 km, 0 wrong and 0 out-of-map answers at both sizes. The loss from the own map to 1,000 km is 24% (single scan
  33%).
- Near answers: 36 on the own map, 8 and 6 on the large maps (single scan 0).
- Cost: the table of the large maps holds no descriptors (`fmt=none`); the accumulated query has several times
  the landmarks of a single scan (MulRan Sejong: median 990 against 218) and takes 93-98 ms at 1,000 km in this harness (single scan 26 ms). The times of the own
  map and of 100 km ran beside other jobs. No run with stored descriptors (x8) was made.

### 2b. A deeper second pass for the queries without an answer

A query without an answer in the first pass (256 per sub-cell, rule A with the own-map statistics at 256) runs again
with 512, 1,024 or 2,048 entries per sub-cell (no code); its answer is taken if it passes rule A with the own-map
statistics of that depth (designs T512, T1024, T2048 of `d2.py nullstat`, never refitted). All 1,000 queries of n0526
ran at every depth (`run_tier.sh`, plain sub-cell layout `inplace:fmt=none,sub=1`, cap at the read); the combination
is made offline (`tier_table.py`).

| design | levels (count / lead) | own: found / near / wrong / distractor | 100 km | x100: out-of-map answers | second pass at 100 km: queries, median ms of the pass |
|---|---|---|---|---|---|
| 256 (first pass alone) | 27.0 / 16.1 | 778 / 0 / 0 / 0 | 691 / 0 / 0 / 0 | 0 | - |
| 512 alone | 27.9 / 16.2 | 778 / 1 / 0 / 0 | 704 / 0 / 0 / 0 | 0 | - |
| 256, then 512 | as the two rows | 796 / 0 / 0 / 0 | 729 / 0 / 0 / 0 | 0 | 309 of 1,000, 27.2 |
| 1,024 alone | 28.4 / 15.9 | 771 / 0 / 0 / 0 | 697 / 0 / 0 / 0 | 0 | - |
| 256, then 1,024 | as the two rows | 799 / 0 / 0 / 0 | 731 / 0 / 0 / 0 | 0 | 309 of 1,000, 37.6 |
| 2,048 alone | 28.2 / 15.9 | 773 / 0 / 0 / 0 | 667 / 0 / 0 / 0 | **4** | - |
| 256, then 2,048 | as the two rows | 801 / 0 / 0 / 0 | 723 / 0 / 0 / 0 | **4** | 309 of 1,000, 46.2 |

- The second pass with 512 recovers 38 of the 87 answers lost between the own map and 100 km (691 -> 729), with no
  wrong and no out-of-map answer. 1,024 adds 2 more.
- 2,048 gives 4 out-of-map answers at x100: a deep read is not safe with the own-map statistics.
- A deeper read alone is not better than the first pass (512: 704 against 691 at 100 km; 2,048: 667): more chance
  entries are read with the right ones.
- Not run at 1,000 km: the plain sub-cell layout of that map (1.14 billion triples) does not fit the 10 GB rule; a
  quota table of 512 would have to be built (up to twice the kept triples of the 256 table, 220 million).
- Engine time per pass at 100 km (shared lock, no stored descriptors): 17.0 ms at 256, 27.2 at 512, 37.6 at 1,024,
  46.2 at 2,048.

### 2a. A key inside the sub-cell

Estimate before building (`keyed_est.py`): the quota of 256 applied per (sub-cell, key) group. Survival = mean chance
that an entry of the own map is kept on the n0526 100 km map, min(1, 256 / n) with n the entries of its group.
Agreement (ORACLE) = share of the true query-map triple pairs of docs/tuple_selectivity.md section 2 (NCLT) whose keys
agree. Keys: the ordered landmark types (8 values); one bit per landmark from the shape code (at least 18 of 32 cells
occupied; 8 values); both (64 values).

| key | values | mean survival of own-map entries at 100 km | gain against no key | true pairs that agree (ORACLE) | expected right entries kept, relative to no key |
|---|---|---|---|---|---|
| none | 1 | 0.325 | 1.00 | 1.000 | 1.00 |
| type | 8 | 0.582 | 1.79 | 0.729 | 1.31 |
| code bit | 8 | 0.583 | 1.79 | 0.733 | 1.32 |
| type + code bit | 64 | 0.771 | 2.38 | 0.517 | 1.23 |

- A key keeps 1.8 times the entries (and the memory of the table) for 1.3 times the right entries: 27% of the true
  pairs carry different keys in the query and in the map and are lost outright.
- The finer key (64 values) is worse: its agreement falls to 0.52.
- Not built: the expected gain (1.3 times the right entries at 100 km) is below that of a quota of 512, which keeps up
  to twice the entries with every true pair intact and brought +13 answers alone and +38 as a second pass.

## 3. Verdict

Development set n0526 (NCLT 2012-05-26), found answers of 1,000 queries, all rows with 0 wrong answers:

| design | own map | 100 km | 1,000 km | out-of-map answers (x100 / x1000) |
|---|---|---|---|---|
| final design, single scan | 778 | 691 | 525 | 0 / 0 |
| 256, then 512 for the queries without an answer | 796 | 729 | not run | 0 / not run |
| accumulated query (frozen form of docs/map_null.md section 15) | 854 | 795 | 649 | 0 / 0 |

1. **Where the answers are lost:** at the lookup. The quota of 256 entries per sub-cell thins the right entries of a
   query (share read 0.73 on the own map, 0.23 at 100 km, 0.065 at 1,000 km). NCLT loses more than KITTI because its
   queries have few right entries (median 26 against 160).
2. **Accumulation is the remedy that holds at map size:** more query triples give more right entries per query; it
   keeps 649 answers at 1,000 km against 525, with no wrong and no out-of-map answer at 100 km and at 1,000 km. Its
   cost is the time of the larger query (93-98 ms at 1,000 km without stored descriptors).
3. **A second pass with 512** is a small, safe gain at 100 km (+38) for 31% of the queries; deeper reads are not safe
   (4 out-of-map answers at 2,048). It needs a second table at 1,000 km.
4. **A key inside the sub-cell** and **the shape code** (docs/tuple_selectivity.md section 4b.3) do not enter the
   design: the key loses 27% of the true pairs for 1.3 times the right entries; the code lets look-alike places of
   other maps into the count check.

Nothing of this section changed the frozen designs; no test set was read.
