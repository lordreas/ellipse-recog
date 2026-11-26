# Three ideas from the registration literature on the satellite demo (agent "litideas", 2026-11-26)

Offline studies, scripts only (`scripts/aerial/li_*`); nothing in the engine, no default changed. Tune part only (204
single images), never the report part. Map 2,460 km2 unless stated. Found = within 10 m and 5 deg; wrong place =
beyond 50 m; counts are found / near / wrong place / control acceptances. ORACLE = a number that uses the truth
(diagnosis only). Times on the shared machine, other agents on the GPU and the processors ("under load").

## 0. Summary

**Reference numbers** (recomputed: `li_eval.py ref` on the stored statistics of the agent "geo2"): triple list with
12 query neighbours (`pc-hyp1000-pc-tk2460-t12-g512-s0-ordnfa`): true place among the best 300 = **179** of 204 (not
186: 186 is the rank merge of the pair list and the triple list, `pc-hyp1000-pc-tk2460-mrrk2t12fix-...`; the check
numbers 178 / 139 belong to the triple list, so it is the reference here, and the merge is reported next to it); true
place first after the second check 178; one view, tail rule 1e-3: 139/0/0/0 (thresholds from the other half), 138/0/0/0
(frozen threshold 88.57).

### L1. Exhaustive pose scan without tuples (count of query corners on a map corner with agreeing direction)

Cell 1 m, heading step 1.5 deg, radius 2 m, direction 10 deg (30 bins of 3 deg); local maxima in +-10 m.

| Map | Scan: true place rank 1 / in 10 / in 300 | Hash vote list (triples): rank 1 / in 10 / in 300 | Rank merge (pairs + triples): rank 1 / in 300 | In 300: scan only / hash only | Scan + second check: true first; one view halves; one view at 88.57 |
|---|---|---|---|---|---|
| 100 km2 | 129 / 153 / 201 | 163 / 184 / 187 (a) | - | 14 / 0 | 194; 140/0/0/0; 137/0/0/0 |
| 625 km2 | 64 / 103 / 145 | 125 / 166 / 187 | 110 / 193 | 3 / 45 | 144; 117/0/0/0; 126/0/0/0 |
| 2,460 km2 | 42 / 65 / 125 | 97 / 133 / **179** | 78 / 186 | 2 / 56 | 125; 111/0/0/0; 119/0/0/0 |
| reference (hash list + check, 2,460 km2) | | | | | **178; 139/0/0/0; 138/0/0/0** |

Scan ranks: position of the first true maximum in the merged list of the area (ties of the integer count broken by
the fixed cell hash). With ties counted against / for the true place (from the histogram of all maxima): rank 1
126-130 / 64-66 / 41-45, in 10 151-153 / 102-107 / 65-70, in 300 198-202 / 144-153 / 125-128.
(a) the 2,460 km2 triple list restricted to the 100 km2 area (the pieces vote independently, so this is the 100 km2
vote for every hypothesis in the global best 1,000; a lower bound).

- **Is the true place lost by the hash while the corners still carry it? Mostly no.** Of the 25 queries without the
  true place among the best 300 of the hash list, the scan puts 2 in its best 300 at 2,460 km2 (frames 2141 at rank
  97, 12091 at rank 19) and 5 in its best 1,000; median scan rank 7,464. Their count at the true place is low (true
  maximum 29-70, median 44; all queries: median 68). Of the 18 queries that the rank-merged list misses, the scan
  recovers 1 (12091). The corners carry little evidence for them, as the ORACLE of `docs/sat_geo2.md` (only 3 of the
  25 pass the threshold from the true pose) already showed.
- **The plain count does not scale:** the best wrong count grows with the area (median 61 at 100 km2, 75.5 at 625,
  80.5 at 2,460 km2) and passes the median count of the true place (68) between 100 and 625 km2. The scan beats the
  hash vote at 100 km2 (201 against 187 in 300) and loses from 625 km2 on (145 against 187; 125 against 179). A
  normalised score (count against its local chance, Poisson scan statistic) is worse (100 km2: 167 in 300; section 1.6).
- **Decision with the scan score alone is useless:** threshold = largest control score: 8 found at 100 km2, 2 at
  2,460 km2 (in-sample); with thresholds from the other half 2-10 found, 0-2 wrong places and 1-2 control answers.
- **Scan + second check at 2,460 km2:** 111/0/0/0 (halves) and 119/0/0/0 (frozen 88.57) against 139 / 138: fewer,
  because the scan lists hold the true place less often (125 against 179). It gains 2 queries (1741, 2141) and loses
  24-30.
- **Cost** (GPU lock held exclusively, `li_timing.sh`, pieces 44 and 0, 204 queries): 34.5 ms per query and 25 km2
  piece (kernel), 44 ms with the local maxima: 1.4 / 1.8 ms per km2 per query, linear in the area: 3.4 s / 4.3 s per
  query at 2,460 km2 (in the runs under load: median 49 ms per piece, sums 4.9 s / 6.6 s per query), against
  11.8-12.7 s of the hash engine for the triple list (`docs/sat_report3.md`, `sat_tuples.md`).
  GPU memory 1.07 GB per piece job. Map side: the corners only; the coverage planes are built per piece in 0.47 s
  (30 bits per cell = 3.75 MB per km2 if stored). A grid of 2 m and 2.5 deg costs 1.1 s per query at 2,460 km2 and
  holds the true place in 300 for 117 (section 1.6).
- Extra (not in the brief): the union of the hash list and the scan list (600 hypotheses) into the check: true first
  179; tail rule recalibrated for 600: 122/0/0/0; at the old threshold 88.57: 142/0/0/0 (+4), in-sample, with the
  best control score2 at 81.2 (hash lists: 60.1): not a safe gain (section 1.5).
- **Verdict L1: cost only.** A brute-force scan is practical in time (cheaper than the vote per query at this size)
  but its plain count ranks the true place worse than the hash vote from 625 km2 on, and it does not recover the
  queries the hash loses.

### L2. Exact local consensus (interval stabbing) in place of the refit

Best 300 hypotheses of the vote list; window +-10 m (0.5 m lattice), +-10 deg exact; radius 1 m.

| Score | True first | One view, tail 1e-3, halves | One view, frozen (threshold) | Time per hypothesis |
|---|---|---|---|---|
| present check: lsd after the refit | **178** | **139/0/0/0** | 138/0/0/0 (88.57) | 1.2-1.4 ms (refit + score2) |
| lsd at the L2 pose, scale 1 | 178 | 114/0/0/0 | 114/0/0/0 (91.46); 116/0/0/0 at 88.57 | 56 ms (53 ms stabbing) |
| lsd at the L2 pose, 3 scale values (0.98, 0.99, 1.00) | **180** | 123/0/0/0 | 123/0/0/0 (92.14); 123/0/0/0 at 88.57 | 156 ms |
| exact count, tail with the local direction share | 141 (3 scales: 152) | 61/1/1/1 (82/0/1/1) | 60/1/1/1 (79/0/1/1) | 56 ms (156 ms) |
| exact count, tail with 20/90 | 140 (147) | 61/0/0/0 (75/0/1/1) | 60/0/0/0 (76/0/0/0) | same |
| exact count | 96 (110) | 7/0/0/0 (7/0/0/0) | 7/0/0/0 (7/0/0/0) | same |

- The window of +-10 m and +-10 deg recovers 3 true hypotheses that the list pose misses (a true L2 pose among the
  300 for 182 queries, list pose 179): with 3 scale values the true place is first for 180 queries (2 more than the
  present check; first gained 9616, 10416, 10441, 12066, 12141, lost 6041, 10516, 12941).
- The exact optimum of the hard count is a worse pose for score2 than the least-squares refit: median score2 of the
  true hypotheses 114.5 against 130.6 (scale 1); and it raises the best wrong scores (largest wrong score2 83.1
  against 60.1), because the window search also optimises every wrong hypothesis. The decision loses 16-25 queries.
- The exact count is a weak score (first 96-152); its tails accept a wrong place (frame 1866 with 3 scale values,
  one with scale 1).
- **Verdict L2: no gain for the decision** (+2 first with 3 scales, -16 accepted), 40-120 times the cost of the refit.

### L3. Sequential log odds (Astrometry.net form) as the one-view score

Refined poses of the present check; query corners in the order of strength.

| Variant | True first | Full sum: tail 1e-3 halves / frozen | Sequential (first accepted in vote order) | Corners per hypothesis, B = -10 / no reject bound |
|---|---|---|---|---|
| r 2 m, q 0.48 | 164 | 92/0/0/0 / 94/0/0/0 | 111/0/0/0 | 70 / 168 |
| r 2 m, q fitted per strength third (other half) | 168 | 106/0/0/0 / 108/0/0/0 | 111/0/0/0 | 76 / 168 |
| r 1.5 m, q 0.48 | 160 | 91/0/0/0 / 92/0/0/0 | 106/0/0/0 | 55 / 167 |
| r 1.5 m, q fitted | **169** | **109/0/0/0** / 107/0/0/0 | **115/0/0/0** | 91 / 167 |
| r 1 m, q 0.48 | 161 | 70/0/0/0 / 69/0/0/0 | 91/0/0/0 | 39 / 168 |
| r 1 m, q fitted | 165 | 101/0/0/0 / 101/0/0/0 | 109/0/0/0 | 120 / 167 |
| score2 (lsd), same poses | **178** | **139/0/0/0 / 138/0/0/0** | - | all corners, and the map corners of the footprint |

- Fitted q (ORACLE fit on the other half): 0.52 / 0.32 / 0.22 (2 m), 0.43 / 0.25 / 0.16 (1.5 m), 0.31 / 0.16 / 0.10
  (1 m) for the strongest / middle / weakest third; 0.48 holds only for the strongest third at 2 m.
- The sequential test needs 39-120 corners per hypothesis instead of 168 (the reject bound changes no decision: the
  same answers for B = -10, -20, none), but it finds 91-115 against 139.
- Time: 0.45-0.64 ms per hypothesis for the match vectors (one processor thread), after the refit (0.55-0.6 ms).
- **Verdict L3: no gain.** The hard match and the one-way sum lose against the soft count both ways of score2; early
  stopping saves corners, not decisions.

## 1. L1 details

### 1.1 Method (`scripts/aerial/li_scan.py`)

Score of a pose (x, y, heading) = the number of query corners that land within 2 m of a map corner whose edge
direction agrees within 10 deg (directions modulo 90 deg). Corner sets of the count step and the second check: the
dense query corners (`d_harris05_d12k_ow4_z19`, 103-213 per single image, median 173) at the rangefinder scale
(scale 1); the dense map corners (`cache/g2/countset_harris05_d12k_ow4_h24800.npz`, 28.6 million). No tuple, no
hash, no truth.

Grid and rasters, chosen from the tolerances of the count step:
- cell 1 m; the nadir point of the query is a cell centre; each query corner goes to the nearest cell of its rotated
  position: position error at most 0.71 m (mean 0.38 m) per corner, plus the translation step (at most 0.71 m from
  the true translation);
- heading step 1.5 deg over 360 deg (240 headings): at most 0.75 deg from the true heading, 0.6 m at the median
  corner radius of 44 m (ORACLE sensitivity of the count at the true pose: 0.75 deg costs 4 %, 0.5 m costs 2.5 %);
- 30 direction bins of 3 deg; a map corner belongs to coverage plane b if its direction is within 10 deg of the bin
  centre; a query corner uses the bin of (its direction + heading): the direction test is 10 +- 1.5 deg;
- coverage plane b: a cell is covered if a map corner of plane b lies within 2 m of the cell centre.
The score of nadir cell T at heading theta is sum_i M_{b_i}(T + u_i): the correlation of the query rasters with the
coverage planes, summed over the bins. Two implementations with equal integer results:
- the fast Fourier transform (`cupy.fft`, one correlation per bin and heading; the reference);
- a direct correlation kernel (CUDA through `cupy.RawKernel`): 32 cells per thread as one bit word, the coverage bits
  of each query corner read with a funnel shift, bit-sliced 8-bit counters, all 240 headings in one launch, and the
  best heading per cell kept in bit-sliced form. It is used for the runs (the FFT form was not timed).
Check (`li_scan.py --check-fft`, `results/li-scan-checkfft-chk.json`): kernel = FFT in 18 of 18 crops (6 queries x 3
headings, 256 x 200 cells, random places within 2 km of the flight area); a host count with a k-d tree (exact geometry
of the rule) equals the kernel in 360 of 360 cells.

Local maxima: per nadir cell the best score over the headings and its heading; a cell is a local maximum if its
score, with ties broken by a fixed hash of the global cell index, is the largest in the square window of +-10 m
(maxima are at least 11 m apart). The map is scanned in the 100 pieces of 5 km of the 2,460 km2 grid; a piece raster
holds its core, 10 m for the window of the maxima and 160 m of map margin; a maximum belongs to the piece whose core
holds its nadir point (no place twice, maxima independent of the cut). Per piece and query: the best 400 maxima and
the histogram of the scores of all maxima (about 38,000 per piece). Ranks of the true place: 1 + the number of maxima
with a higher score (with ties: the number with an equal or higher score).

ORACLE (evaluation only, `--oracle`): on a crop of +-40 m around the true pose on the same global grid (so the
maxima equal those of the pieces; checked: the rank from the histogram matches the position in the merged list in
202 of 202 queries): the best local maximum within 10 m and 5 deg of the truth ("true maximum") and the score at the
true pose (nearest cell and heading step). True maximum exists for 203 of 204 queries (frame 12891: none; its pose
is the "near" answer of all earlier studies, a heading error above 5 deg); te / re of the true maxima median 1.3 m /
0.6 deg. Score at the true pose median 57; true maximum median 68 (the maximum over the window adds chance).

Areas (`li_scan_eval.py`): 100 km2 = the 4 flight pieces 44, 45, 54, 55; control = pieces 24, 25, 34, 35 (100 km2,
west of them). 625 km2 = the box of the 625 km2 hash list (map centre +-12.5 km, maxima of 36 pieces restricted to
the box; the histogram of the cut pieces holds only their kept maxima, so ranks above about 400 are lower bounds
there); control = the 25 non-flight pieces nearest to the flight pieces. 2,460 km2 = all 100 pieces; control = the 96
non-flight pieces (2,360 km2, as the control of the hash lists).

### 1.2 Ranks against the hash vote

See the summary table. Per query: `results/li-scan-c1h15-<area>.csv` (columns: `s_truepose, s_truemax` (ORACLE),
`rank_lo, rank_hi` (rank with ties counted optimistically / pessimistically), `first_true_in_list` (position of the
first true maximum in the merged list of the area), `best_score, best_te, best_re, best_found`, `best_false` (best
score of a wrong place), `n_maxima`, `ctrl_best`, `hash_rank` (triple list), `hash_rank_merged`, times, decision
columns). Figure `fig/litideas/li_rank_scan_hash_<area>.png`.

- 100 km2: the scan has the true place in 300 for 201 queries, the restricted hash list for 187; the scan recovers 14
  (frames 9516-9666, 10391, 10416, 12066-12241, 12791), the hash none that the scan misses. At rank 1 the hash list
  (tail order) is better: 163 against 126.
- 625 km2: scan 145, hash 187 (merge 193); the scan recovers 3 (10416, 12066, 12141; all three are in the merged
  list), the hash 45.
- 2,460 km2: scan 125, hash 179 (merge 186); the scan recovers 2 (2141 at rank 97, 12091 at rank 19; 2141 is in the
  merged list at 169), the hash 56.

### 1.3 The empirical null (best wrong score against the map area)

Pieces added in the order of their distance to the flight pieces (`results/li-scan-c1h15-null.npz`, figure
`fig/litideas/li_null_area.png`): median best wrong score 59 (one piece, 25 km2) - 61 (100 km2) - 73 (125 km2) - 75
(500 km2) - 80 (1,000 km2) - 80.5 (2,460 km2); 90 % quantile 71 - 73 - 91 - 94 - 100 - 103. The control (non-flight
pieces in the same order) gives 73 at 25 and 100 km2, 76 at 625 km2, 80.5 at 2,360 km2 (90 %: 91, 91, 94, 103): the
nearest non-flight pieces (34, 35) are dense. The median score of the true place is 68 (75 % quantile 84). The plain
count has a high chance level that depends on the local corner density: the null jumps with the pieces that are
added more than it grows with the area.

| Map | Median best wrong score | Median best control score | Median true maximum | Queries with true maximum above the best wrong score |
|---|---|---|---|---|
| 100 km2 | 61 | 75 | 68 | 126 |
| 625 km2 | 75.5 | 76 | 68 | 64 |
| 2,460 km2 | 80.5 | 80.5 | 68 | 41 |

### 1.4 Decision with the scan score

Threshold = the largest best score of the control (in-sample, all 204 queries; or from the other half):

| Map | Threshold (all / halves) | Accepted, all queries: found / near / wrong | Halves: found / near / wrong / control |
|---|---|---|---|
| 100 km2 | 103 / 102-103 | 8 / 0 / 0 | 10 / 0 / 0 / 2 |
| 625 km2 | 103 / 102-103 | 8 / 0 / 0 | 10 / 0 / 2 / 2 |
| 2,460 km2 | 121 / 120-121 | 2 / 0 / 0 | 2 / 0 / 1 / 1 |

### 1.5 The best 300 maxima into the second check

`g2_check.py` unchanged (`check2.DEFAULTS`) on the lists `results/li-scan-c1h15-<area>-s0[-nim].npz` (the best 300
maxima of the area and of its control, keys of the hash lists); statistics `results/g2-stats-li-scan-c1h15-<area>-s0[-nim]-rts.npz`;
per query `results/li-scan-c1h15-<area>-s0-rts-lsd-{tailhalves,tailfrozen,thr88}.csv` and the control's `-nim-` files.
3.8-3.9 ms per hypothesis on one thread (all statistics of the check).

| Map | True in 300 | True first | One view, tail 1e-3 halves (threshold) | Tail frozen (threshold) | Frozen 88.57 of the decision without images |
|---|---|---|---|---|---|
| 100 km2 | 201 | 194 | 140/0/0/0 (89.9) | 144/0/0/0 (83.7) | 137/0/0/0 |
| 625 km2 | 145 | 144 | 117/0/0/0 (100.4) | 119/0/0/0 (96.1) | 126/0/0/0 |
| 2,460 km2 | 125 | 125 | 111/0/0/0 (106.2) | 112/0/0/0 (101.9) | 119/0/0/0 |
| reference: hash list + check, 2,460 km2 | 179 | 178 | 139/0/0/0 (86.7 / 92.3) | 138/0/0/0 (88.57) | 138/0/0/0 |

- The thresholds of the tail rule rise on the scan lists (106 against 87-92): the scan's best maxima are the
  best-count places of the whole map, so their wrong hypotheses get higher score2 after the refit.
- At 100 km2 the scan with the check finds 140 (halves); not comparable with 139 (2,460 km2).
- At 2,460 km2, against the present pipeline (halves): gained 1741, 2141; lost 30. With 88.57: gained 1741, 2141,
  10466, 12116; lost 24.

**Extra (not in the brief): union of the hash list and the scan list** (`li_union.py`, `li_union_runs.sh`; 600
hypotheses per query, the check on all; per query `results/li-union-c1h15-a2460-s0-rts[-n600]-lsd-*.csv`). The first
300 are the hash list: the check on them reproduces the reference exactly (179 / 178 / 139/0/0/0 / 138/0/0/0). All 600:
true in 600 181, true first 179; tail rule 1e-3 recalibrated for N = 600: 122/0/0/0 (halves; threshold 100.1: the
best control score2 rises from 60.1 to 81.2 with the scan maxima); at the frozen 88.57 (calibrated for the hash lists
of 300, not for this list): 142/0/0/0, gained 1741, 2141, 10466, 12116, lost none. The gain at 88.57 is in-sample and
the margin of the control to the threshold falls from 28 to 7: not a safe gain.

### 1.6 Variants

- **Count normalised by its local chance** (`li_scan_norm.py`, tag `n1h15`; 100 km2 only): expected chance count
  mu(T, theta) = sum_b n_b(theta) C_b(T) (C_b = covered share of plane b in the 160 m box around T, blocks of 32 m);
  score G = k ln(k / mu) - (k - mu) (Poisson scan statistic, the Chernoff form of the tail that orders the hash
  lists). Same rasters; the crop of the ORACLE lies on the block lattice of the piece (G of the true maximum equal in
  the piece list and the crop, 7 of 7 checked). 100 km2: true place rank 1 for 116, in 10 for 140, in 300 for 167
  (plain count: 126 / 151 / 201). Worse: sparse areas with a few aligned structures get a low mu and a high G. Per
  query: `results/li-scan-n1h15-a100.csv`. 65 ms per piece and query (kernel).
- **Coarser grid** (tag `c2h25`: cell 2 m, heading 2.5 deg, the example of the brief; all 100 pieces, own ORACLE
  crops): true place in the best 300 (merged list) 197 / 139 / 117 at 100 / 625 / 2,460 km2 (1 m grid: 201 / 145 /
  125); rank 1: 111 / 44 / 30 (129 / 64 / 42); scan only in 300 against the triple list: 12 / 4 / 4. Kernel 7.9 ms
  per piece and query, 11.4 ms with the maxima (exclusive GPU; 0.78 s / 1.12 s per query at 2,460 km2; GPU memory
  0.28 GB): 4 times cheaper, slightly worse. Per query: `results/li-scan-c2h25-<area>.csv`.
- Times of the normalised scan (exclusive GPU): 65 ms per piece and query (kernel), 75 ms with the maxima, 1.23 GB.

## 2. L2 details (`scripts/aerial/li_l2.py`)

Input: the best 300 hypotheses of the vote list (`pc-hyp1000-pc-tk2460-t12-g512-s0-ordnfa`, tail order) and of its
control (`-nim`). Window around the list pose: translation +-10 m on a lattice of 0.5 m (41 x 41), heading +-10 deg,
exact. Scale 1 (rangefinder), and a variant with 0.98, 0.99, 1.00 (the quartiles of the refit scale at the true pose
are 0.982-1.002, `docs/sat_geo2.md` section 3). Match radius r = 1 m, direction 10 deg.

For a lattice point t, a pair (query corner i at radius rho_i and angle alpha_i, map corner j at v = m_j - t) is an
inlier for the headings with |R(theta) q_i - v| <= r: theta in [beta - alpha_i - w, beta - alpha_i + w], beta = angle
of v, cos w = (rho^2 + |v|^2 - r^2) / (2 rho |v|). This interval is cut with the direction interval (within 10 deg of
md_j - qd_i, modulo 90 deg) and with the window. The intervals of one query corner are joined (a corner counts once;
the map side is not unique, as in the scan), then the heading in the most intervals is found by sorting the interval
ends and a sweep. Only pairs whose annulus | |v| - rho_i | <= r meets a lattice point are formed (enumerated column by
column; the same results as the dense test of every pair at every lattice point in 5 of 5 checked hypotheses, 2.3
times faster). Median 4,245 candidate pairs per hypothesis. The pose of the maximum: among tied lattice points the one
nearest to their mean, the middle of the heading range.

Scores: (a) `lsd` at the L2 pose without refit; (b) `kmax`, its binomial tail (`check2.tail`) with the chance rate of
the check at radius r (local density within 20 m; direction share 20/90: `tail_t`; local direction share: `tail_d`).
The window recovers 3 hypotheses: a true L2 pose among the 300 for 182 queries (list pose: 179).

Per query: `results/li-l2-r1[s3]-<score>-{tailhalves,tailfrozen}.csv` (and `-nim-`), `li-l2-r1[s3]-lsd-thr88.csv`;
statistics `results/li-l2-stats-s0[-nim]-r1[s3].npz` (per hypothesis: kmax, pose, scale, tails, lsd, pairs, ms).
Against the present check (halves): lsd at the L2 pose gains 1741, 10216, 10466 and loses 28 (scale 1); gains 1741,
1816, 6416, 10466 and loses 20 (3 scales). With 3 scale values the maximum count takes the scale 0.98 in 54 % of the
hypotheses (0.99: 25 %, 1.00: 20 %).

## 3. L3 details (`scripts/aerial/li_l3.py`, `li_l3_eval.py`)

Input: the refined poses of the second check (`g2-stats-tk2460-t12-s0[-nim]-rts.npz`). Per hypothesis and query
corner (in the order of strength, Harris response): matched or not (a map corner within r with the direction within 10
deg) and the chance of a match p = (1 - exp(-rho pi r^2)) f (rho = local map density within 20 m, floor 500 per km2;
f = local share of map directions within 10 deg, `check2.DirDensity`). Log odds of a corner: matched
log((q + (1 - q) p) / p), unmatched log(1 - q). Decisions: (i) full sum, order by it, tail rule 1e-3 on the first
(as score2); (ii) sequential: the hypotheses in the order of the vote list, each tested corner by corner until the
running sum passes A or falls to B; the answer is the first accepted one; A = the tail rule 1e-3 on the statistic of
the test (the largest running sum before B) of the wrong and control hypotheses of the other half.

The reject bound B changes no answer: the sequential answers are the same for B = -10, -20 and none in all 6
variants (checked per query). Against the present check (halves, 139): the best variant (1.5 m, fitted q, sequential,
115) gains 5816, 6241, 12116 and loses 27; the full sum of that variant (109) gains 5816, 12116 and loses 32.

Per query: `results/li-l3-r<r>-l3_<q>-{tailhalves,tailfrozen}.csv`, `li-l3-r<r>-<q>-seqB{10,20,none}.csv` and the
control's `-nim-` files; summaries `results/li-l3-r<r>.json`; vectors `cache/litideas/l3-*.npz`.

## 4. Not done, not verified

- Single images only; no strips.
- L1: no branch-and-bound; the scan is exhaustive on the lattice of 1 m and 1.5 deg, so the true pose is approximated
  to 0.7 m and 0.75 deg. Scale fixed at 1. The count is not unique on the map side (as the stabbing of L2). The
  625 km2 area is the box of the hash list; its control is a set of 25 non-flight pieces of the same size, not a box.
- L1 variant with the normalised count run at 100 km2 only (worse there); no second check on it.
- L2: radius 1 m only (2 m not run); the stabbing is exact on the 0.5 m lattice, not over the continuous translation.
- L3: no reverse direction (map corners on query corners) in the sequential sum; q fitted with the truth of the other
  half (ORACLE fit).
- Times: the scan times of the summary were measured with the GPU lock held exclusively (my 3 processes of L2 ran on
  the processor at the same time); in the runs under load the kernel times vary from 32 to 67 ms per piece and query.
  L2 and L3 times are on one processor thread under load.
- Not verified: the hash engine times (11.8-12.7 s per query) are copied from `docs/sat_report3.md` and
  `docs/sat_tuples.md`; the 625 km2 ranks of the scan above about 400 (cut pieces, see 1.1).
- The test suite was not run (only new scripts; no existing file changed).
- The brief named 18 queries without the true place among the best 300 (the rank-merged list, 186); with the triple
  list of the check there are 25. All 204 queries were scanned at every map size, so both sets are covered.

## 5. Commands (from the worktree root; `export WORK_ROOT=/home/leonard/git/ellipse-recog/data/work`)

    M="scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python"
    $M scripts/aerial/li_qcache.py --strip 0                       # query corners (no truth)
    $M scripts/aerial/li_eval.py ref                               # reference 179 / 178 / 139 / 138
    # L1
    scripts/tools/gpu_lock.sh shared $M scripts/aerial/li_scan.py --tag chk --check-fft --queries 0:6
    ORACLE=1 bash scripts/aerial/li_scan_runs.sh c1h15 0           # ORACLE crops
    bash scripts/aerial/li_scan_runs.sh c1h15 23 $(seq 0 99)       # 100 pieces, 204 queries
    $M scripts/aerial/li_scan_eval.py --tag c1h15 --areas a100 a625 a2460 --write-lists --null
    for a in a100 a625 a2460; do bash scripts/aerial/li_check_runs.sh c1h15 $a 1; done
    $M scripts/aerial/li_plots.py --tag c1h15
    ORACLE=1 bash scripts/aerial/li_scan_norm_runs.sh n1h15 0; bash scripts/aerial/li_scan_norm_runs.sh n1h15 8 44 45 54 55 24 25 34 35
    $M scripts/aerial/li_scan_eval.py --tag n1h15 --areas a100 --write-lists
    ORACLE=1 bash scripts/aerial/li_scan_runs.sh c2h25 0 -- --cell 2 --dhead 2.5
    bash scripts/aerial/li_scan_runs.sh c2h25 50 $(seq 0 99) -- --cell 2 --dhead 2.5
    $M scripts/aerial/li_scan_eval.py --tag c2h25 --areas a100 a625 a2460
    bash scripts/aerial/li_timing.sh                               # times with the GPU lock held exclusively
    bash scripts/aerial/li_union_runs.sh c1h15 a2460 1             # extra: union of hash and scan lists
    # L2
    bash scripts/aerial/li_l2_runs.sh r1 --r 1.0
    bash scripts/aerial/li_l2_runs.sh r1s3 --r 1.0 --scales 0.98,0.99,1.0
    $M scripts/aerial/li_eval.py l2 --name r1; $M scripts/aerial/li_eval.py l2 --name r1s3
    # L3
    bash scripts/aerial/li_l3_runs.sh 2 1 1.5
