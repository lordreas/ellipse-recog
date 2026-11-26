# Scans on the other carriageway of the freeway: where they are lost, and the satellite lessons (agent "fwopp", 2026-11-26)

Status: split written down before any run (this section). Results follow below when they exist.

## Split (fixed by the lead; written here before any run)

- Map drive `boreas-2025-07-18-16-24` (southbound). Query drive in the opposite direction `boreas-2025-08-13-07-54`
  (northbound, 5,790 scans, about 10 m apart). Per-scan table `data/work/demos/limits/tables/fw-direction-perscan.csv`
  (`s` = distance along the drive in m, `near_map_m` = distance to the map drive in m).
- **Tuning part:** scans of `boreas-2025-08-13-07-54` with `near_map_m` in [30, 50) and `s` in [20,000, 25,000) or
  [45,000, 50,000): 1,000 scans (500 per stretch; all of set FC). Present result of the reference with the object
  check on it: 354 found, 2 near, 644 refused, 0 wrong place (column `obj` of the per-scan table).
- **Held out:** every other scan of the opposite direction. No new variant runs on it; no result of a new variant on
  it is read.
- **Guard sets** (may be run): (1) same direction: drive `boreas-2025-08-13-11-52` (set FA), every 11th scan in drive
  order, 517 scans (the brief says about 500); found must not fall. (2) not in map: the 615 scans of Glen Shields set
  E (`boreas-2022-08-05-15-01`, query pack `gs-test`) against the freeway map; answers must stay at 0 (every answer
  there is a wrong place: the scans lie 7-18 km from the freeway map).
- Labels (evaluation only): found = within 2 m and 5 deg of the truth; near = other answers within 15 m; wrong place
  = beyond 15 m. No in-map label by distance. ORACLE = a number that uses the truth (diagnosis only).

## Expectations written before the runs (2026-11-26, committed 10:19; the tuning pass started 10:26)

Seen before writing: the stored group lists of the reference on the tuning part (`runs/lv-ho-fw`, 8 groups per scan):
619 of the 644 refused scans have no group within 2 m and 5 deg among the 8; 25 have it first (21 refused by the
ratio, 3 by ratio and bound); 1 has it second. *Correction (about 10:22, after the expectations were written; found while the two-scan rule was applied to the stored reference lists, before any GPU result): these counts
read the float16 copy `group_t` of the group positions (8 m steps at 10 km); with the centimetre copy `group_t_cm`
they are 545 without a true group among the 8, 97 with it first (83 refused by the ratio with the bound passed, 13 by
both, 1 by the bound), 2 with it second or later. The expectations below were not changed.* A smoke test of the GPU pass on the first 10 tuning scans: the count at
the true pose is 38-47 for the 5 refused and the 4 found scans alike; the refused ones have 4-13 votes in the true bin
against 11-76; one refused scan has the true group first with a count of 19 (the count at the truth 42).

- **F1:** most of the loss lies before the verification: the true vote bin is missing (L) or weak and not chosen (V),
  together about 600 of the 644 refused scans. I expect more V than L, and the evidence at the truth (count of the
  pooled fit from the true pose) to be mostly as large as that of found scans: the objects are shared, the triples
  are not.
- **F2a (512 bins, no cap, tail order):** the true group enters the list in many more scans (several hundred), but the
  engine's decision gains little or loses: the ratio test meets more far groups with high counts, and a true group
  verified from a weak bin keeps a low count. Expected found: within -50 to +50 of the reference.
- **F2b (refit and soft count both ways, best 64 in tail order, threshold from the control at 1e-3):** the refit
  recovers the count of weak true groups; a prototype at the true pose (100 tuning scans, oracle) gave score2 median
  148 against at most -9 for the false groups of the reference lists. Expected: check alone 300-450 found, union with
  the reference 450-550 found, 0 wrong place, 0-1 control acceptances.
- **F2c (two scans):** a few tens more on top of the best single-scan variant, 0 wrong place.

### Expectations for F2d, written before its runs (2026-11-26, committed 10:46; the first F2d pass started 10:54)

Seen before writing: F1 and F2a/F2b on the 512-bin lists. After the check of the best 128 hypotheses, 352 tuning scans
still lack the true place in the list; 326 of them have a true vote bin with a median of 2 votes that is not among the
512 chosen bins, 22 have no true bin; their count at the true pose is median 47 (found scans: 59). So the vote is the
loss and F2d applies. Variants (each alone, lists of 512 bins, then the same check, N = 64 and 128, threshold from
its own control):
- **d1, query cap 4,096** (instead of 1,024 query triples, largest span first): the cap is reached in every scan; more
  query triples give the true bin more votes. Expected: true place in the list +50 to +100, found after the check +30
  to +80; more candidates and chance votes, so the threshold may rise a little.
- **d2, 12 query neighbours and query cap 4,096** (the satellite work's 12 query neighbours): the map triples come
  from the 8 nearest objects of each map view; a query object on the other carriageway has other neighbours, so a
  larger query neighbourhood contains more map triples. Expected: more than d1 (+80 to +150 in the list).
- **d3, lookup tolerance 1.0 m** (instead of 0.8 m; the count radius stays 0.8 m): the map oracle of docs/scale_map.md
  shows that half of the existing map triples of the far carriageway fail the lookup or the fit. Expected: +30 to +80
  in the list.

### Expectation for F2e (shape term in the check), written before its run (2026-11-26, about 10:47, just before the run started)

Seen before writing: the check c1 on the 512-bin lists (union 566 found at N = 64, 0 wrong place, 0 control
acceptances; 74 scans have the true place first after the check but stay below the threshold, score2 median 132
against a threshold of 164; the largest false score is 159, a place 33 km away that matches 41 of 134 objects).
ORACLE pairs of 200 tuning scans: the distance of the two shape vectors (feature `geom`) is below 0.1 for 10% of the
true pairs and for fewer false pairs; the likelihood ratio per bin of 0.1 is 6.6, 2.3, 1.2, 0.8, 0.7, 0.7, 0.6, 0.6,
0.4, 0.2. Variant c2 = c1 with each pair of the soft count weighted by this ratio (both directions). Expected: true
scores rise and false scores fall a little; +10 to +40 found at the same threshold rule, 0 wrong place.

### Expectation for the combined list variant, written before its run (2026-11-26, 11:24)

Seen before writing: union of the reference and the check (N = 64) on the tuning part: lists of 512 bins 566 found,
d1 (query cap 4,096) 621, d2 (12 neighbours, cap 4,096) 620, d3 (tolerance 1.0 m): its check was still running; the
true place is in the list (after the check) for 643 / 676 / 689 scans and d3 has the true bin chosen in 649. Variant
d13 = query cap 4,096 and tolerance 1.0 m. Expected: true place in the list about 685, found after the check within
+-10 of d1 (the threshold rises with the chance candidates, as for d2).
