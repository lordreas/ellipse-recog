# Scans on the other carriageway of the freeway: where they are lost, and the satellite lessons (agent "fwopp", 2026-11-26)

code removed on 2026-12-23, see tag before-cleanup-2026-12-23

Status (2026-11-26, 21:10): F1, F2a-F2e on the tuning part; F3 below; the declared variant was run once on the held-out part
(sections 13 and 14): opposite direction 2,584 -> 3,690 found of 4,790, 30-50 m band 41.1% -> 72.8%, same direction
5,520 -> 5,662 of 5,679, 0 wrong place in every group; control: 2 false answers of the new steps in 10,469 scans.
Every count below can be recounted from the per-scan tables `data/work/demos/limits/tables/fo-*.csv` (section 12).

## Summary

Tuning part: 1,000 northbound scans 30-50 m from the southbound map drive (two stretches of 5 km, 500 scans each).
Reference = `ours_gpu_tri_comb` with the object check (`ours_gpu_tri_comb_lv2o3`); re-run through its own `localize`,
it reproduces the stored run `lv-ho-fw` in all 1,000 scans (same answer, position difference 0).

**F1. Where the reference loses the 644 refused scans** (ORACLE diagnosis; `fo-f1-tune.csv`). Stages in order; a scan
is counted at the first stage it fails. "Count at the true pose" = the engine's count rule with the true pose (0.8 m,
unique matches); "check at the truth" = the second check of F2b started from the true pose against its threshold.

| Stage | scans | 20-25 km / 45-50 km | median count at the true pose | median true-bin votes | check at the truth passes (threshold 164.4) |
|---|---|---|---|---|---|
| found | 354 | 234 / 120 | 59 | 20 | 331 |
| near (2-15 m) | 2 | 2 / 0 | 45 | 29 | 2 |
| L: no vote bin near the truth among all candidates (no shared triple) | 22 | 16 / 6 | 42 | 0 | 6 |
| **V: true bin exists, not among the 8 verified bins (the vote)** | **519** | 188 / 331 | 49 | 4 | 350 |
| X: true bin verified, its group fit is not true | 6 | 3 / 3 | 48 | 18 | 3 |
| O: true group verified, another group has a higher count | 2 | 1 / 1 | 47 | 15 | 1 |
| D: true group first, refused by the decision | 95 | 56 / 39 | 40 | 15 | 66 |

- **The objects are shared; the triples are not.** Refused scans have a count of 47 at the true pose (median; found
  scans 59) and 37% of their objects within 1 m of a map object (found: 45%). But the true vote bin has 4 votes
  (median of stage V; found: 20) and 902 bins have more votes (median). 22 scans have no true triple at all.
- **The vote is the largest loss: 519 of 644.** The decision refuses 95 true first groups (81 by the ratio test alone,
  the object check did not rescue them; 14 by the bound, 13 of them also by the ratio).
- **What no matcher can fix** (ORACLE, the check started from the true pose): 241 of the 1,000 scans stay below the
  check's threshold even at the true pose (226 with the threshold of the best variant). With the engine's bound alone
  only 12 scans fail at the true pose, but the bound alone is not safe (a false place 33 km away matched 41 of 134
  objects, section 6).

**F2. Variants on the tuning part** (found / near / wrong place / refused of 1,000; control = the same scans against the
map without the objects within 300 m of the truth, every answer false; guards: every 11th scan of the same-direction
drive (517) and Glen Shields set E against the freeway map (615); time per scan = median GPU time (the reference plus
the lists, on a GPU shared with other agents) + the check on one CPU thread):

| Variant | tuning part | control answers | same direction found (of 517) | set E answers | time per scan |
|---|---|---|---|---|---|
| reference with the object check | 354 / 2 / 0 / 644 | - | 500 | 0 | 9.5 ms (GPU) |
| a: 512 verified bins, no cap, engine decision, count order (tail order) | 204 / 0 / 0 / 796 (201) | 0 | 484 | 0 | 40 ms + 0.2 s (object counts) |
| a: 64 bins, count order (tail order) | 292 / 1 / 0 / 707 (291) | 0 | 499 | 0 | 40 ms + 0.2 s |
| b: check of the best 64 (tail order) of the 512-bin lists, alone | 544 / 0 / 0 / 456 | 0 | 513 | 0 | 40 ms + 0.16 s |
| b: reference, else the check (union) | 566 / 2 / 0 / 432 | 0 | 513 | 0 | 50 ms + 0.16 s |
| c: two scans on the reference | 404 / 4 / 0 / 592 | not run | not run | not run | + 24 us |
| c: two scans on the union b | 624 / 2 / 0 / 374 | 0 false agreements | 514 | 0 | + 24 us |
| d1: query cap 4,096, then the union b | 621 / 2 / 0 / 377 | 0 | 513 | 0 | 73 ms + 0.16 s |
| d2: 12 query neighbours, cap 4,096, then the union b | 620 / 2 / 0 / 378 | 0 | 514 | 0 | 80 ms + 0.16 s |
| d3: lookup tolerance 1.0 m, then the union b | 582 / 2 / 0 / 416 | 0 | 514 | 0 | 72 ms + 0.16 s |
| d13: query cap 4,096 and tolerance 1.0 m, then the union b | 596 / 2 / 0 / 402 | 0 | 513 | 0 | 276 ms + 0.16 s |
| e: shape term in the check (c2), union b | 545 / 2 / 0 / 453 | 0 | 514 | 0 | as b |
| **best: d1 + union b + two scans (c)** | **670 / 2 / 0 / 328** | **0** | **514** | **0** | 73 ms + 0.16 s |

- More verified bins alone (a) lose: the true group is first after the count in 612 scans with 512 bins (446 with 8),
  but the ratio test refuses most of them (found 350 -> 204). The tail order does not help the first place.
- The second check (b) is the gain: after its refit and soft count both ways, the true place is first in every scan
  where it is among the 64 checked hypotheses (643 of 643). The threshold from the control (tail rule 1e-3) is 164.4;
  the largest false score is 159.0.
- The query cap of 4,096 (d1) doubles the votes of the true bin (median 7 -> 14) and lowers the largest false score
  (159 -> 138): +55 found over b.
- Two scans (c) add 49-58 on top of every single-scan variant, 0 wrong place, 0 false agreements in the control.
- The shape term (e) raises the false tail more than the true scores: -21. Dropped.

**F3. Verdict.** The largest loss is the vote (the true triples are few: 519 of 644 refused scans lose the true bin
before verification). The loss no matcher can fix is the evidence itself: 226-241 of the 1,000 scans do not pass the
check even from the true pose, because the objects seen from the other carriageway also match look-alike places of
the 57 km map. The best variant (query cap 4,096, 512 bins, the check of the best 64 with the frozen threshold, union
with the reference, two scans) finds 670 of 1,000 (reference 354), 0 wrong place, 0 control answers. Its declared form
for a run on the held-out rest is in section 10; it was not run.

## 1. Split (fixed by the lead; written here before any run)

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

## 2. Expectations written before the runs (2026-11-26, committed 10:19; the tuning pass started 10:26)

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

How the expectations held: F1 as expected (L + V = 541; V far larger than L; the count at the true pose of refused scans
is close to that of found ones). F2a as expected (-146 at 512 bins, -62 at 64). F2b above the expected range (union
566 against 450-550; 0 wrong place, 0 control answers). F2c in range (+49 to +58). d1 in range (+55 found), d2 below
(+54 found, the larger list was eaten by a higher threshold), d3 below the list gain expected (+22 in the list, +16
found), d13 wrong (+30 found, below d1). F2e wrong in sign (-21).

## 3. Setting and checks

- **Map:** the freeway map of the reference (`maps/freeway/ours-681279b46ff1`, 626,189 objects, 22,003 map views),
  loaded through the method (`configs/limits/lv_ho_fw.toml`, block `ours_gpu_tri_comb_lv2o3`) by
  `scripts/limits/fo_lib.py` (`Fw`). Query objects: the stored landmark cache (query pack `fw`, `gs-test` for set E).
- **Reference re-run:** `Fw.reference` calls the method's own `localize`. On the tuning part and the same-direction
  guard every answer equals the stored run `runs/lv-ho-fw` (1,000 and 517 scans, position difference 0) and every class
  equals the per-scan table (`scripts/limits/fo_identity.py`). The 8 verified bins of the reference come from
  `run_compact(keep=True)`; its group counts equal those of `localize` in all 1,000 scans. No tuning scan reaches the
  candidate cap of 4 million (largest 1.97 million), so "no candidate cap" changes nothing for the reference.
- **Lists of B bins** (`Fw.lists`): all candidates (no cap), both vote grids, the first B = 512 bins in the stable
  choose order of the satellite work (`aerial/pieces.choose_lattice`), verified in batches of 64 by
  `aerial/pieces._verify` (members, pooled fit, regroup, count, final fit; the whole map as one piece). The first B'
  groups of a list of 512 are the list of B' (the satellite work's prefix property). No engine file was changed.
- **ORACLE numbers** (evaluation only, never used by a step of a variant): the true bin = the best bin within one
  vote cell (3 m) in x, y and z and one heading step (10 deg) of the truth, its votes and the number of bins with more
  votes; the rank of the first chosen bin near the truth; the count at the true pose (the engine's count rule,
  `kernels_tri.shift_counts` with no shift); the count of the pooled fit started from the truth (`_oracle_count`);
  query objects within 0.8 and 1.0 m of a map object at the true pose.
- **Not-in-map control:** per tuning scan, the map objects within 300 m (horizontal) of the true position are removed:
  candidates whose map triple holds one are dropped after the lookup, the count grid holds none (`Fw.control_grid`:
  the method's grid with these objects taken out of their cells), the object check and the second check do not see
  them. Every answer of the control is false. Not exact in one point: a rebuilt map would form a few new map triples
  at the edge of the removed zone; the chance table of the decision is that of the full map (section 11).

## 4. F1 details (`scripts/limits/fo_f1.py`, `tables/fo-f1-tune.csv`)

Columns of the per-scan table: `stage` (found, near, L, V, X, O, D as in the summary), `refused_by` (stage D), `n`
(query objects), `rep08`, `rep10` (objects within 0.8 / 1.0 m of a map object at the true pose), `count_true`,
`votes_true`, `n_more` (bins with more votes than the true bin), `rank_chosen` (the true bin's place among the 512
chosen bins, -1 = not chosen), `ref_bin_true` (the same among the reference's 8), `ref_group_true` (decision-order
index of the first true group of the reference, -1 = none), `oc_count` (pooled fit from the truth), `truth_bound_ok`
(the engine's bound with the local term passes at `count_true`), decision terms of the reference (`ref_count`,
`ref_count_far`, `ref_lnfa`, `ref_base`, `ref_local`, `ref_ratio_ok`, `ref_bound_ok`).

- Stage V: the true bin has 2 / 4 / 6 votes (quartiles); 89 / 902 / 8,264 bins have more (quartiles). With 512 bins
  in the stable order, 187 of the 519 true bins are chosen; with the check (F2b) and the cap 4,096 (d1) about 220 of
  the 519 end found (table of section 7).
- Stage D (95): the true group has a count of 32 after its pooled fit (median; 40 at the true pose) against 16 for the
  best group farther than 5 m: the ratio test (3x) refuses 81 with the bound passed; the object check did not rescue
  them. The verification loses counts from weak bins (one smoke-test scan: count 19 after the pooled fit, 42 at the
  truth); the refit of the check recovers them.
- The engine's bound passes at the true pose in 988 of 1,000 scans (`truth_bound_ok`): by the bound alone, almost
  every scan has enough shared objects. The check from the true pose (F2b) passes its safe threshold in 759 (774 at
  the threshold of d1): that is the evidence limit of a safe decision on these objects.
- By stretch: 20-25 km found 234 of 500, 45-50 km 120 of 500; the 45-50 km stretch has more stage V (331 against 188).

## 5. F2a: more verified bins, no cap, tail order (`scripts/limits/fo_decide.py`, `tables/fo-f2a-*.csv`)

The engine's decision (ratio 3 against the best count farther than 5 m; bound with H = the fits, at least the 22,003
map views, plus the local term at the top's pooled pose) and the object check of the reference, on the first B' groups
of the 512-bin lists. Top group by the count (the engine) or by the binomial tail of the count at the chance rate of
its place (`tail`). Found / near / wrong place / refused; ORACLE: top group true / a true group in the list.

| B' | count order | tail order | ORACLE (count order) | same direction (count) | control, set E |
|---|---|---|---|---|---|
| 8 (stable order, no cap) | 350 / 2 / 0 / 648 | 350 / 2 / 0 / 648 | 446 / 448 | 499 | 0, 0 |
| 16 | 336 / 2 / 0 / 662 | 336 / 2 / 0 / 662 | 474 / 478 | | |
| 32 | 315 / 1 / 0 / 684 | 315 / 1 / 0 / 684 | 502 / 510 | | |
| 64 | 292 / 1 / 0 / 707 | 291 / 1 / 0 / 708 | 535 / 547 | 499 | 0, 0 |
| 128 | 262 / 0 / 0 / 738 | 261 / 0 / 0 / 739 | 560 / 576 | | |
| 256 | 228 / 0 / 0 / 772 | 226 / 0 / 0 / 774 | 587 / 612 | | |
| 512 | 204 / 0 / 0 / 796 | 201 / 0 / 0 / 799 | 612 / 641 | 484 | 0, 0 |

With 512 bins the true group is first in 612 scans; 397 of them are refused by the ratio test alone (the best far
count grows with the list). As on the satellite map: more verified bins put the true group first more often, and the
ratio rule then refuses more. Stable order with 8 bins differs from the reference (torch.topk order, cap 4 million) in
a few scans: 350 against 354 found.

## 6. F2b: second geometric check (`scripts/limits/fo_check.py`, `fo_check_eval.py`)

**The check** (the form of `aerial/check2.py` for 3D object centroids without directions; it reads the query objects,
the map objects near the hypothesis and the hypothesis pose, nothing else):
1. Refit from the hypothesis pose: unique matches (nearest map object within the radius per query object, each map
   object keeps its closest query object), rigid 3D fit (Kabsch), radii 2.0, 1.2, 0.8 m, 2 iterations each, at least 6
   pairs.
2. Soft count both ways at the refined pose (score2 = forward + reverse): per query object
   log((1 - pi) + pi sum_j N(e_ij) / rho_i), N a Gaussian of 0.35 m horizontal and 0.25 m vertical, rho_i the density
   of the map objects in a slab of 15 m radius and +-2 m height around the placed object, pi = 0.35; per map object
   inside the view of the scan (the 36 sectors of the scan up to its farthest query object, less 2 m), the same against
   the density of the placed query objects, pi = 0.07. The four values were read from ORACLE statistics of 250 tuning
   scans at the refined true pose (residual median 0.30 m horizontal, 0.14 m vertical; 36% of the query objects and
   6.8% of the map objects in view matched within 0.8 m); they were not searched.
3. The hypotheses: the best N of the 512-bin list in tail order. The answer: the hypothesis with the highest score2,
   at its refined pose. Accepted if score2 passes the threshold of the tail rule (exponential tail of the scores of all
   false hypotheses above their 99th percentile, 1e-3 false acceptances per scan with N hypotheses; the larger of the
   control's threshold and that of the in-map hypotheses farther than 15 m), as `g2_eval.tail_threshold`. Threshold
   from all 1,000 tuning scans (the frozen form) and, as a check, half-split (even scans from odd ones and back).
4. Union: the reference's answer where it answers, else the check's.

The answer's pose is the method's own: a refit on the method's matched objects (centroids), no scan points and no
dense registration.

**Results** (tuning part; found / near / wrong place / refused; control answers):

| Lists | N | true place in the N (after the refit) / first after the check | threshold (halves) | largest false score | check alone | union | union, half-split |
|---|---|---|---|---|---|---|---|
| 512 bins | 32 | 641 / 641 | 156.7 (159.0 / 155.5) | 159.0 | 561 / 0 / **1** / 438; 1 | 574 / 2 / **1** / 423 | 572 / 2 / 1 / 425; 1 |
| 512 bins | 64 | 643 / 643 | 164.4 (165.5 / 161.0) | 159.0 | 544 / 0 / 0 / 456; 0 | **566 / 2 / 0 / 432**; 0 | 566 / 2 / 0 / 432; 0 |
| 512 bins | 128 | 648 / 647 | 162.7 (169.8 / 155.1) | 159.0 | 553 / 0 / 0 / 447; 0 | 572 / 2 / 0 / 426; 0 | 570 / 2 / **1** / 427; 1 |
| d1 (cap 4,096) | 64 | 676 / 675 | 161.6 (161.5 / 162.7) | 138.2 | 605 / 0 / 0 / 395; 0 | **621 / 2 / 0 / 377**; 0 | 620 / 2 / 0 / 378; 0 |
| d1 (cap 4,096) | 128 | 677 / 676 | 168.3 | 138.2 | 587 / 0 / 0 / 413; 0 | 612 / 2 / 0 / 386; 0 | 612 / 2 / 0 / 386; 0 |

- **Order: the check is enough.** After the check the true place is first in every scan where it is among the
  checked hypotheses (but 1 at N = 128).
- **Decision: safe at N = 64, thin margin.** The largest false score on the 512-bin lists is 159.0: one scan
  (`148256af9127511a`, s = 20,751 m) has a place 33 km away that matches 41 of its 134 objects at 0.8 m; it is in both
  the in-map list and the control. At N = 32 and in one half-split at N = 128 the threshold falls below it (1 wrong
  place, 1 control answer). With the cap of 4,096 (d1) this place is no longer among the best 64 and the largest false
  score is 138.2 against a threshold of 161.6.
- True answers score 245 (median); 101 of the 647 true first answers at N = 128 lie below 165.
- Guards (threshold of all tuning scans, 512-bin lists, N = 64): same direction 513 found of 517 (reference 500), 0
  near, 0 wrong place; set E 0 answers (largest score 65.7).
- Cost: 2.45 ms per hypothesis on one CPU thread (Python and SciPy, under load): 0.16 s per scan at N = 64. A GPU
  kernel was not built.

## 7. F2c: two scans (`scripts/limits/fo_twoscan.py`, `tables/fo-f2c-*.csv`)

The declared setting of docs/lidar_seq.md: a refused scan is answered with its first hypothesis if the first
hypothesis of the latest earlier tuning scan at least 200 m back (by the wheel odometry, at most 300 m) agrees after
the odometry motion (2 m + 2% of the distance, 5 deg; planar). First hypothesis = the check's best hypothesis (refined
pose) for the check variants, the reference's first group for the reference. Only tuning scans are partners: 958 of
1,000 have one (the first 200 m of each stretch have none). Control: the same rule on the control lists, same partners.

| Single-scan variant | before | after | new found / near / wrong | false agreements in the control |
|---|---|---|---|---|
| reference with the object check | 354 / 2 / 0 / 644 | 404 / 4 / 0 / 592 | 50 / 2 / 0 | not run (no control list of the reference) |
| union b, 512 bins, N = 64 | 566 / 2 / 0 / 432 | 624 / 2 / 0 / 374 | 58 / 0 / 0 | 0 |
| union b, 512 bins, N = 128 | 572 / 2 / 0 / 426 | 628 / 2 / 0 / 370 | 56 / 0 / 0 | 0 |
| **union b on d1, N = 64** | 621 / 2 / 0 / 377 | **670 / 2 / 0 / 328** | 49 / 0 / 0 | 0 |

Guards of the 512-bin union (N = 64) with two scans: same direction 514 found (partners in the every-11th sample, 512
of 517 have one), set E 0 answers (595 of 615 scans have a partner; odometry of that drive with the calibration of
docs/lidar_seq.md).

Best variant by stage of F1 (d1 + union + two scans; ORACLE): L 0 of 22, V 221 of 519, X 5 of 6, O 2 of 2, D 88 of
95 found. By stretch: 20-25 km 380 of 500, 45-50 km 290 of 500. Fall-off with the distance to the map drive (found,
reference -> best variant): 30-35 m 95 -> 157 of 211; 35-40 m 139 -> 223 of 289; 40-45 m 87 -> 182 of 303; 45-50 m
33 -> 108 of 197. Of its 328 refused scans, 168 would pass the check
from the true pose (the vote did not bring the true place into the 64) and 160 would not (the evidence).

## 8. F2d: more query triples, wider lookup tolerance (`scripts/limits/fo_pass2.sh`)

F1 shows that the vote is the loss, so F2d applies. Lists of 512 bins, then the check c1 (N = 64 and 128) with the
threshold from each variant's own control. Method values changed by `fo_run.py --tweak` (scripts only; no engine
default changed):

| Variant | true-bin votes, median | true bin chosen (of 1,000) | true place in the list | candidates, median | lists ms, median | union b, N = 64 (threshold; largest false) | union b, N = 128 |
|---|---|---|---|---|---|---|---|
| 512 bins (reference values) | 7 | 634 | 641 | 0.66 M | 40 | 566 / 2 / 0 / 432 (164.4; 159.0) | 572 / 2 / 0 / 426 |
| d1: query cap 4,096 | 14 | 661 | 671 | 2.57 M | 63 | **621 / 2 / 0 / 377** (161.6; 138.2) | 612 / 2 / 0 / 386 |
| d2: 12 query neighbours, cap 4,096 | 17 | 682 | 689 | 2.51 M | 70 | 620 / 2 / 0 / 378 (167.8; 151.5) | 602 / 2 / 0 / 396 |
| d3: lookup tolerance 1.0 m | 12 | 649 | 663 | 1.79 M | 62 | 582 / 2 / 0 / 416 (165.2; 152.3) | 576 / 2 / 0 / 422 |
| d13: cap 4,096 and tolerance 1.0 m | 21 | 643 | 655 | 6.83 M | 266 | 596 / 2 / 0 / 402 (168.4; 150.3) | 594 / 2 / 0 / 404 |

Control answers 0 in every row. More query triples help most per unit of cost (d1). The combination d13 gives the
true bin the most votes (21) but also 6.8 million candidates; chance bins then crowd the true bin out of the 512 chosen
(643 against 661 for d1), and the union finds 596 (d1: 621). The expectation for d13 (about 685 in the list, within
+-10 of d1) was wrong. 12 neighbours put more true places
into the list but also more chance places with high scores, so the threshold rises and the gain is eaten. The wider
tolerance adds fewer true votes than the larger cap. The lookup tolerance needs its own layout file
(`demos/boreas/engine/freeway-ours-681279b46ff1-cfce6e24.layout-plain-r1.npz`, 331 MB, written by the load).

## 9. F2e: what else F1 points to

- **Shape term in the check (c2):** each pair of the soft count weighted by a likelihood ratio of the two objects'
  shape vectors (feature `geom`; table read from ORACLE pairs of 200 tuning scans). Union at N = 64: 545 / 2 / 0 / 453
  (c1: 566), threshold 185.2, largest false score 175.8 (c1: 159.0). The look-alike places also have look-alike
  objects (the same poles and posts along the freeway). Dropped.
- **Map with objects seen from one side; extraction at 30-50 m:** not done. F1 says the objects are shared (count at
  the true pose 47, median, refused scans); the loss is the triples (and the look-alikes), not the extraction.
- **The bound alone** (no ratio test) would accept the true pose in 988 of 1,000 scans; it was not tested as a
  decision, because one false place reaches 41 matched objects of 134 (section 6) and the satellite work found the
  bound-only rules unsafe on held-out data.

## 10. F3: verdict, and the run on the held-out rest that would follow (declared here, NOT run)

- **Largest loss:** the vote. 519 of the 644 refused scans lose the true bin before verification; the true bin has 4
  votes (median) because few query triples of the other carriageway exist as map triples. 22 scans have no true triple.
- **Loss the matcher cannot fix:** the evidence against look-alike places. From the true pose the check stays below
  its safe threshold in 226-241 of the 1,000 scans. The objects are shared (the engine's bound would pass in 988), but
  the freeway repeats its objects, and a safe decision must beat the best look-alike of 57 km of map.
- **Best variant:** query cap 4,096, lists of 512 bins without a candidate cap, the check of the best 64 (tail
  order) with the frozen threshold, union with the reference, two scans: 670 of 1,000 found (reference 354), 2 near,
  0 wrong place, 0 control answers.

**Declared run for the held-out rest (for the lead's decision; not run):**
- Scans: every scan of the opposite direction not in the tuning part (4,790 scans of `boreas-2025-08-13-07-54`),
  reported per distance band (0-15, 15-30, 30-50, beyond 50 m) and per 5 km; plus the same-direction drive (all 5,679)
  and FN (5,178) and Glen Shields set E (615) as guards; numbers always per direction.
- Method: the reference with the object check unchanged; for every scan it refuses: lists with `engine.query_cap =
  4096`, no candidate cap, 512 bins (stable choose order), the best 64 in tail order, check c1 (`fo_check.DEFAULTS`
  as committed), answer = the highest score2 if score2 > **161.64** (the threshold of all 1,000 tuning scans and
  their control, d1, N = 64; frozen), else the two-scan rule (causal, 200 m, 2 m + 2%, 5 deg, wheel odometry; partners
  among all scans of the drive).
- Control: the held-out scans against the map without the objects within 300 m of their truth (as here); every
  acceptance is false. Expected from the tuning part: in the 30-50 m band 65-70% found (tuning part 67%; the tuning
  part is a little harder than the band: the reference finds 35% there against 40% in the whole band), 0 wrong place;
  the risk is a look-alike stronger than the tuning part's (the margin there is 161.6 against 138.2). The bands 0-30 m
  and beyond 50 m were never looked at with the new variant; there the check only answers scans the reference refuses.

## 11. Not done, not verified, caveats

- Nothing was run on the held-out part. The variant and every value were chosen on the tuning part; only the
  threshold comes from the control. The half-split shows the threshold's spread (155-170 at N = 128).
- The decision margin is thin: one false place reaches 159.0 against thresholds of 156.7-164.4 on the 512-bin lists.
  With d1 the margin is 23 (161.6 against 138.2), but this was not tested on other places.
- The control removes the objects within 300 m of the truth from the lookup, the count and the checks, but does not
  rebuild the map triples at the edge of the removed zone, and the chance table of the decision is that of the full
  map. Both affect only places 200-400 m from the truth.
- Guards were run for every list variant with the check (union, N = 64): same direction 513-514 found of 517, set E
  0 answers in every case. The two-scan rule on the reference has no control list and no guard run; the two-scan rule
  was run on the guards for the 512-bin union and for d1 only.
- The check's four values (sigma, sigma_z, two priors) were read from ORACLE statistics of the tuning part, not
  searched; the shape table of c2 was read from ORACLE pairs.
- Times were measured on a GPU shared with other agents and with three CPU processes running; the check is Python
  on one thread (2.45 ms per hypothesis). No timing under the exclusive lock.
- Two-scan partners are tuning scans only (the other scans of the drive are held out), so the first 200 m of each
  stretch have no partner.
- The yaw of the 2025 drives' gyro may come from the post-processing of the truth system (docs/lidar_seq.md); the
  stress test there applies.
- The first expectation paragraph read the float16 copy of the stored group positions; corrected in place (section 2).

## 12. Files and commands

Code (no file of `src/ellipse_recog` changed): `scripts/limits/fo_lib.py` (map, reference, B-bin lists, control grid,
decisions), `fo_run.py` (GPU pass), `fo_f1.py` (funnel), `fo_decide.py` (F2a), `fo_check.py` (the check),
`fo_check_eval.py` (thresholds and decision), `fo_twoscan.py` (F2c), `fo_oracle_true.py` (the check from the true
pose), `fo_identity.py` (reference identity), `fo_pass1.sh`, `fo_pass2.sh`, `fo_pass2_all.sh`, `fo_pass3.sh`,
`fo_pass4.sh`.

Per-scan tables (`data/work/demos/limits/tables/`):
- `fo-f1-tune.csv`: F1 (one row per tuning scan, the stage and the ORACLE numbers).
- `fo-f2a-{tune,tune-ctl,same,gse}.csv`: F2a, one column per variant (class) plus `_toptrue`, `_intrue`, `_why`.
- `fo-f2b-<check>-<lists>-n<N>-tail-score2.csv`: F2b per tuning scan (`chk_all`, `chk_half`, `union_all`,
  `union_half`, `ctl_all`, `ctl_half`, `chk_score`, `true_in_N`, first hypothesis); `...-same.csv`, `...-gse.csv`: guards.
- `fo-f2c-<variant>.csv`: F2c (`acc` before, `after`, `new`, `partner`, `agree`, `ctl_new`).
- `fo-oracle-true-{c1,c2}.csv`: the check from the true pose.
Raw outputs (`data/work/demos/limits/fo/`): `runs/<lists>-<set>[-ctl].csv/.npz` (per scan and the group lists),
`check/<check>-<lists>-<set>-n128-tail.part*.npz` (every checked hypothesis), `fo-f1.md`, `fo-f2a-*.md`, `fo-f2b-*.md`
and `.json` (thresholds), `logs/`. The chunk files `runs/*.part*.npz` of `fo_run.py` were deleted after the merge (a
rerun recomputes them). New files in all: 2.3 GB here and the 331 MB layout file of the 1.0 m tolerance.

Commands (from the worktree root; `export WORK_ROOT=/home/leonard/git/ellipse-recog/data/work`):

    # GPU pass: reference, 512-bin lists, control, guards (one shared lock)
    scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 10 bash scripts/limits/fo_pass1.sh l512
    env -u PYTHONPATH uv run python scripts/limits/fo_identity.py --tag l512
    env -u PYTHONPATH uv run python scripts/limits/fo_f1.py --tag l512
    env -u PYTHONPATH uv run python scripts/limits/fo_decide.py --tag l512 --sets tune same gse
    env -u PYTHONPATH uv run python scripts/limits/fo_decide.py --tag l512 --sets tune-ctl
    # the check (3 processes of one thread each), then its decision
    for k in 0 1 2; do OMP_NUM_THREADS=1 scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python \
        scripts/limits/fo_check.py --runs l512-tune l512-tune-ctl --N 128 --order tail --tag c1 --part $k/3 & done
    for k in 0 1; do OMP_NUM_THREADS=1 scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python \
        scripts/limits/fo_check.py --runs l512-same l512-gse --N 128 --order tail --tag c1 --part $k/2 & done
    env -u PYTHONPATH uv run python scripts/limits/fo_check_eval.py --tag c1 --lists l512 --N 64 --from-N 128 \
        --order tail --guards same gse
    env -u PYTHONPATH uv run python scripts/limits/fo_oracle_true.py --tag c1
    # two scans
    env -u PYTHONPATH uv run python scripts/limits/fo_twoscan.py --variant ref
    env -u PYTHONPATH uv run python scripts/limits/fo_twoscan.py --variant check-n64 \
        --table data/work/demos/limits/tables/fo-f2b-c1-l512-n64-tail-score2.csv
    env -u PYTHONPATH uv run python scripts/limits/fo_twoscan.py --variant check-n64 --guard same \
        --table data/work/demos/limits/tables/fo-f2b-c1-l512-n64-tail-score2-same.csv
    # F2d list variants (tune and control), the combined variant and the guards of d1 and d13
    bash scripts/limits/fo_pass2_all.sh
    bash scripts/limits/fo_pass4.sh
    # then fo_check.py --runs d1q4k-tune d1q4k-tune-ctl ... and fo_check_eval.py --lists d1q4k (as above)
    env -u PYTHONPATH uv run python scripts/limits/fo_twoscan.py --variant check-d1-n64 \
        --table data/work/demos/limits/tables/fo-f2b-c1-d1q4k-n64-tail-score2.csv
    # F2e: the shape term
    for k in 0 1 2; do OMP_NUM_THREADS=1 scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python \
        scripts/limits/fo_check.py --runs l512-tune l512-tune-ctl --N 128 --order tail --tag c2 \
        --prm '{"shape_lr": "default"}' --part $k/3 & done

## 13. Held-out run (pre-registered 2026-11-26, before any held-out scan is run)

Approval: the user, 2026-11-26 ("go ahead with points 3 and 4"; point 4 = this run), passed on by the coordinator.
One run. No value is changed after a look at the results; a technical fault that forces a re-run is reported exactly.
The values are those of section 10, frozen on the tuning part:

- **Reference:** `ours_gpu_tri_comb_lv2o3` of `configs/limits/lv_ho_fw.toml` (the reference with the object check),
  its own `localize`, values unchanged.
- **Lists:** the reference values with `engine.query_cap = 4096`; all candidates (no candidate cap); 512 bins in the
  stable choose order, verified in batches of 64 (`fo_lib.Fw.lists`).
- **Check:** the best 64 groups of the list in tail order; check c1 with `fo_check.DEFAULTS` as committed (no option);
  answer = the hypothesis with the highest score2, at its refined pose, if score2 > **161.64**.
- **Union:** the reference's answer where it answers, else the check's.
- **Two scans:** else the check's best hypothesis, if the check's best hypothesis of the latest EARLIER scan of the
  same drive at least 200 m back by the wheel odometry (at most 300 m) agrees with it after the odometry motion within
  2 m + 2% of the distance and 5 deg (planar). Wheel odometry of docs/lidar_seq.md (`ls/ls-odo-fw.csv`; set E: the same
  calibration, `fo_twoscan.gse_odometry`). Partners: all scans of the drive. For the opposite drive this includes the
  1,000 tuning scans with their hypotheses of the same variant (`d1q4k-tune` lists, check c1).
- As on the tuning part, the lists and the check run on every scan, so that every scan has a first hypothesis for the
  two-scan rule; the answer of a scan the reference answers stays the reference's.

**Scan lists** (`data/work/demos/limits/tables/fo-ho-scans.csv`, column `group`; written from the per-scan table
`fw-direction-perscan.csv` and the queries of `runs/lv-ho-gs-test`):
- `ho`: the 4,790 scans of `boreas-2025-08-13-07-54` not in the tuning part (FB 588, FC 3,955, FE 247; by distance to
  the map drive 0-15 m 588, 15-30 m 954, 30-50 m 3,001, over 50 m 247);
- `sameall`: all 5,679 scans of `boreas-2025-08-13-11-52` (FA; 517 of them were the guard sample);
- `gse`: the 615 scans of Glen Shields set E (not in the map: every answer is a wrong place);
- `fn`: the 5,178 scans of FN (ten Glen Shields drives against the freeway map; labelled by the truth like every
  other scan; no in-map label by distance).

**Control:** `ho` and `sameall` against the map without the objects within 300 m (horizontal) of each scan's truth
(`Fw.lists(removed=...)`, as on the tuning part). Step 1 cannot run the reference's own `localize` on a reduced map;
it is replaced by the engine's decision with the object check on the first 8 groups of control lists with the
reference values (stable order, no candidate cap; on the tuning part this rule gave 350 against the reference's 354
found and 0 control answers). Steps 2 and 3 as declared, on the control lists. Every control acceptance is false.

**Report:** always per direction. Opposite: per distance band and per 5 km of the drive; found / near / wrong place /
no answer for the reference and for the variant on the same scans, the single-scan form (reference, else the check)
and the full form (then two scans), the answers of each step, the control answers per step, the guards, the time per
scan (GPU part and the check on the processor). Same direction: the same columns. Per-scan tables
`tables/fo-ho-<group>.csv`.

**Expectation (from the tuning part, section 10):** opposite direction, 30-50 m band: 65-70% found, 0 wrong place.

**Commands:** `bash scripts/limits/fo_ho_run.sh gpu`, `bash scripts/limits/fo_ho_run.sh check`,
`env -u PYTHONPATH uv run python scripts/limits/fo_ho_eval.py`. The pipeline was tested before this commit on the
first 30 tuning scans: the lists equal those of `d1q4k-tune` (candidates, groups, poses) and the evaluation equals
the tuning table `fo-f2c-check-d1-n64.csv` scan by scan; the test files were deleted.

## 14. Results of the held-out run (one run, 2026-11-26, 18:26-21:00; pre-registration commit 21eb684)

Counts: found / near / wrong place / no answer. Every number is recounted from `tables/fo-ho-<group>.csv` (columns
`ref_cls` = the reference, `single` = reference else check, `full` = then two scans, `step`, and the control columns
`ctl_ref`, `ctl_chk`, `ctl_two`, `ctl_any`). The reference re-run equals the stored run `lv-ho-fw` in every scan of
every group (answers and position, difference 0; `fo_identity.py --tag horef`).

### 14.1 Opposite direction (`boreas-2025-08-13-07-54`, the 4,790 held-out scans)

| Distance to the map drive | scans | reference | single scan (reference, else check) | full (then two scans) | answers from reference / check / two scans | control answers: reference step / check / two scans |
|---|---|---|---|---|---|---|
| **all** | 4,790 | 2,584 / 3 / 0 / 2,203 | 3,589 / 3 / 0 / 1,198 | **3,690 / 8 / 0 / 1,092** | 2,587 / 1,005 / 106 | 3 / 0 / 1 |
| 0-15 m | 588 | 559 / 1 / 0 / 28 | 581 / 1 / 0 / 6 | 583 / 1 / 0 / 4 | 560 / 22 / 2 | 0 / 0 / 0 |
| 15-30 m | 954 | 762 / 0 / 0 / 192 | 826 / 0 / 0 / 128 | 860 / 3 / 0 / 91 | 762 / 64 / 37 | 0 / 0 / 0 |
| **30-50 m** | 3,001 | 1,233 / 2 / 0 / 1,766 (41.1%) | 2,126 / 2 / 0 / 873 (70.8%) | **2,184 / 4 / 0 / 813 (72.8%)** | 1,235 / 893 / 60 | 3 / 0 / 1 |
| over 50 m | 247 | 30 / 0 / 0 / 217 | 56 / 0 / 0 / 191 | 63 / 0 / 0 / 184 | 30 / 26 / 7 | 0 / 0 / 0 |

Per 5 km of the drive (`s`; the stretches 20-25 and 45-50 km are the tuning part):

| s | scans | reference | single scan | full | from reference / check / two scans | control answers |
|---|---|---|---|---|---|---|
| 0-5 km | 495 | 480 / 0 / 0 / 15 | 490 / 0 / 0 / 5 | 491 / 1 / 0 / 3 | 480 / 10 / 2 | 0 / 0 / 0 |
| 5-10 km | 500 | 347 / 0 / 0 / 153 | 393 / 0 / 0 / 107 | 418 / 2 / 0 / 80 | 347 / 46 / 27 | 0 / 0 / 0 |
| 10-15 km | 497 | 393 / 0 / 0 / 104 | 408 / 0 / 0 / 89 | 422 / 0 / 0 / 75 | 393 / 15 / 14 | 3 / 0 / 0 |
| 15-20 km | 500 | 268 / 0 / 0 / 232 | 364 / 0 / 0 / 136 | 370 / 1 / 0 / 129 | 268 / 96 / 7 | 0 / 0 / 0 |
| 25-30 km | 500 | 107 / 0 / 0 / 393 | 242 / 0 / 0 / 258 | 265 / 0 / 0 / 235 | 107 / 135 / 23 | 0 / 0 / 1 |
| 30-35 km | 500 | 211 / 2 / 0 / 287 | 381 / 2 / 0 / 117 | 390 / 2 / 0 / 108 | 213 / 170 / 9 | 0 / 0 / 0 |
| 35-40 km | 501 | 191 / 0 / 0 / 310 | 372 / 0 / 0 / 129 | 377 / 1 / 0 / 123 | 191 / 181 / 6 | 0 / 0 / 0 |
| 40-45 km | 499 | 175 / 0 / 0 / 324 | 310 / 0 / 0 / 189 | 316 / 0 / 0 / 183 | 175 / 135 / 6 | 0 / 0 / 0 |
| 50-55 km | 500 | 143 / 0 / 0 / 357 | 338 / 0 / 0 / 162 | 348 / 0 / 0 / 152 | 143 / 195 / 10 | 0 / 0 / 0 |
| 55-60 km | 298 | 269 / 1 / 0 / 28 | 291 / 1 / 0 / 6 | 293 / 1 / 0 / 4 | 270 / 22 / 2 | 0 / 0 / 0 |

- **Found 2,584 -> 3,690 (+1,106; 53.9% -> 77.0%), 0 wrong place.** The check answers 1,005 of the 2,203 scans the
  reference refuses, all found; the two-scan rule adds 101 found and 5 near.
- **30-50 m band: 72.8% found (single scan 70.8%), 0 wrong place.** Expected from the tuning part: 65-70% and 0 wrong
  place; the result is 2.8 points above the range. The tuning part itself: 67.0% (reference 35.4%); this band of the
  held-out part: reference 41.1%.
- **The check:** its best hypothesis is a true place in 3,739 scans (median score2 359), a wrong place in 1,044
  (largest score2 131.5), near in 7 (largest 63.4); the threshold 161.64 accepts no wrong and no near best hypothesis.
  On the control the largest score2 is 137.0 (tuning part: 138.2). Control answers of the check step: 0.
- **Near answers of the full form (8):** 3 of the reference; 5 of the two-scan rule (2 with a heading error of
  5.3-5.6 deg and a position error below 0.6 m; 3 with 2.1-3.3 m and 1.4-4.6 deg).
- **Control answers (4 of 4,790; every one false):**
  - reference step, 3: neighbouring scans at s = 13.04-13.10 km; on the reduced map the engine's decision (8 groups,
    object check) accepts a group about 1 km from the truth with a count of 27-29 of 209-241 objects. This is the
    reference's own rule on a map without the true place (here its stand-in of section 13), not a step of the new
    variant. On the full map these three scans are answered at the true place.
  - two scans, 1: scan `f9919fd94b5f5a5f` (s = 27.67 km) and its partner 210 m back both have their best control
    hypothesis turned by 180 deg (the scan placed backwards, 400-830 m from the truth); the two agree within the
    tolerance. A false agreement of the two-scan rule (tuning part and its guards: 0).
- Partners: 4,767 of the 4,790 scans have one (42 partners are tuning scans; 4 two-scan answers use them).
- **Time per scan** (GPU shared with other agents' jobs; median): reference 7.4 ms, lists 73.5 ms (p95 154.7 ms); the
  check 2.85 ms per hypothesis on one CPU thread, 0.18 s per scan for 64 hypotheses.

Fall-off with the distance to the map drive, found (reference -> single scan -> full; `fo-ho-more.md`): 0-5 m 200 ->
218 -> 220 of 223; 5-15 m 359 -> 363 -> 363 of 365; 15-20 m 366 -> 399 -> 422 of 466; 20-25 m 335 -> 366 -> 377 of
427; 25-30 m 61 of 61; 30-35 m 383 -> 444 -> 450 of 499; 35-40 m 269 -> 513 -> 530 of 734; 40-45 m 504 -> 925 -> 949
of 1,390; 45-50 m 77 -> 244 -> 255 of 378; 50-60 m 17 -> 33 -> 33 of 53; 60-100 m 11 -> 21 -> 24 of 70; 100-150 m 2 ->
2 -> 6 of 34; over 150 m 0 of 90.

### 14.2 Same direction (`boreas-2025-08-13-11-52`, all 5,679 scans; all 0-5 m from the map drive)

| Group | scans | reference | single scan | full | answers from reference / check / two scans | control answers: reference step / check / two scans |
|---|---|---|---|---|---|---|
| **all** | 5,679 | 5,520 / 1 / 0 / 158 | 5,657 / 1 / 0 / 21 | **5,662 / 2 / 0 / 15** | 5,521 / 137 / 6 | 3 / 1 / 0 |

Per 5 km (found, reference -> full): 0-5 km 472 -> 493 of 494; 5-10 km 440 -> 493 of 496; 10-15 km 468 -> 496 of 500;
15-20 km 498 -> 500; 20-25 km 499 -> 500; 25-30 km 491 -> 500; 30-35 km 498 -> 500; 35-40 km 490 -> 495; 40-45 km 496 ->
500; 45-50 km 493 -> 500; 50-55 km 439 -> 448 of 452; 55-60 km 236 -> 237 of 237 (all rows of `fo-ho-summary.md`).

- Found 5,520 -> 5,662 (97.2% -> 99.7%), 0 wrong place, no found scan lost (the reference's answers stay).
- The check's best hypothesis is a wrong place in 15 scans (largest score2 91.4).
- **Control answers (4 of 5,679; every one false):**
  - check, 1: scan `e7dfeff82164aaf1` (s = 30 m, the third scan of the drive): on the map without the objects within
    300 m of its truth, its best hypothesis lies 39.4 km away, turned by 121 deg, with score2 205.5 (threshold 161.64).
    On the full map this scan is found by the reference. It is the first control acceptance of the check (tuning part
    and its control: 0 of 1,000; opposite held-out control: 0 of 4,790).
  - reference step, 3: two scans with a group 551-994 m from the truth (count 30-36 of 161-213 objects) and one with a
    single group of count 9 (all others 0) 11 km away.

### 14.3 Guards

| Group | scans | reference | single scan | full | answers from reference / check / two scans |
|---|---|---|---|---|---|
| Glen Shields set E (not in the map) | 615 | 0 / 0 / 0 / 615 | 0 / 0 / 0 / 615 | 0 / 0 / 0 / 615 | 0 / 0 / 0 |
| FN (5,178 scans of ten Glen Shields drives, all over 50 m from the map drive) | 5,178 | 42 / 0 / 0 / 5,136 | 42 / 0 / 0 / 5,136 | 42 / 0 / 0 / 5,136 | 42 / 0 / 0 |

No answer of the check or the two-scan rule on the guards; the 42 FN answers are the reference's, all found.

### 14.4 Time per scan (median; GPU shared with other agents' timing jobs, the check in 3 processes of one thread)

| Group | reference (GPU) | lists (GPU), median / p95 | check per hypothesis (CPU) | check per scan (64 hypotheses) |
|---|---|---|---|---|
| opposite | 7.4 ms | 73.5 / 154.7 ms | 2.85 ms | 0.18 s |
| same direction | 8.0 ms | 64.5 / 104.0 ms | 3.50 ms | 0.22 s |
| set E | 7.5 ms | 44.4 / 69.2 ms | 2.26 ms | 0.14 s |
| FN | 6.7 ms | 63.3 / 102.0 ms | 3.26 ms | 0.21 s |

The lists and the check run on every scan here (so that every scan has a hypothesis for the two-scan rule); a vehicle
needs them only where the reference refuses (opposite 46%, same direction 2.8% of the scans). The two-scan rule costs
microseconds.

### 14.5 Against the expectation, and caveats

- **Expectation met:** 30-50 m band of the opposite direction 72.8% found (expected 65-70%), 0 wrong place. Over all
  held-out opposite scans 77.0% (reference 53.9%); same direction 99.7% (reference 97.2%); 0 wrong place in every group,
  0 answers on set E, no new answer on FN.
- **The control is not clean:** 8 false answers in 10,469 control scans. 6 come from the reference step (its stand-in:
  the engine's decision on 8 groups of the reduced map); this concerns the reference's rule when the true place is
  missing, not the new variant. The new steps make 2: the check 1 (score2 205.5 against 161.64; rate 1 in 10,469, below
  the declared 1e-3 per scan) and the two-scan rule 1 (a false agreement of two backwards hypotheses 210 m apart).
- **Scheduling, not computation, was changed during the run:** the four control steps of `fo_ho_run.sh gpu` were
  stopped while they waited for the GPU lock (other agents' exclusive timing jobs took the lock between the single steps
  for about 20 min each) and run with the same commands under one lock (`fo_ho_ctl.sh`); no step had started. The
  checks ran per list run as soon as its lists existed (`fo_ho_check1.sh`, `fo_ho_check_all.sh`; 3 processes) instead of
  the 4-process call of `fo_ho_run.sh check`. Nothing was re-run.
- The guard checks on Glen Shields set E and FN, and the evaluation of these two groups, were run once before the
  controls had finished (the same code, the same files; their numbers did not change in the final evaluation).
- The reference step of the control is a stand-in (8 groups, stable choose order, no candidate cap), not the method's
  own `localize`; on the tuning part it gave 350 found against 354.
- Times were measured on a shared GPU and with 3 to 4 CPU processes; the check is Python.
- The truth labels of FN: these scans lie over 50 m from the map drive; 42 are found by the reference (as in the
  stored run). No in-map label by distance was used anywhere.
