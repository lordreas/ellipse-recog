# Plan: memory and map size at larger scale

Status: **reviewed by the user on 2026-11-17** (decisions and agent list in section 8). Nothing here is
implemented yet. After the review, Opus agents implement the
approved items; the lead session checks them against the frozen runs.

Request (user, 2026-11-17): the method needs much memory during voting on the 57 km freeway map. Ideas to
plan: (1) a hierarchical vote table that allocates fine blocks only where votes collect, (2) object features,
so that candidates with different features do not vote, (3) local submaps in the lookup map, to have fewer
objects.

## 1. What was measured first (no method change)

Scripts: [scripts/boreas/stage_memory.py](../scripts/boreas/stage_memory.py) (GPU peak per engine stage; 60
random FA queries and the 15 FA queries with the largest memory, both frozen methods),
[scripts/boreas/map_statistics.py](../scripts/boreas/map_statistics.py) (map objects and descriptors).

**Where the working memory of a query goes** (freeway map, cap of 400,000 candidates):

| | Triples | Quads |
|---|---|---|
| Working memory, 60 random queries, median / largest | 1.9 / 7.2 GB | 2.3 / 5.3 GB |
| Working memory, the 15 largest, median / largest | 8.6 / 11.0 GB | 6.5 / 7.1 GB |
| Stage with the peak | lookup, 75 of 75 queries | lookup, 74 of 75 |
| Largest peak of every later stage (fits, vote bins, regroup, pooled fit, count) | 0.36 GB | 0.49 GB |
| Map tuples examined by the lookup, median | 40 million | 39 million |
| Candidates returned, median | 0.49 million (1.2%) | 0.12 million (0.3%) |
| Memory per examined tuple | 84 bytes | 96 bytes |
| Data held per candidate after the fits | 370 bytes | 410 bytes |

The profile reproduces the working memory of the runs exactly. With the cap at 4 million (triples): candidates
median 0.70 million, largest 8.1 million; vote bins peak 0.40 GB median, 2.2 GB largest; the lookup is still
the peak in 75 of 75 queries.

**The map** (frozen triples; Glen Shields in brackets):

- 626,189 objects and 34.4 million triples for 57.4 km: 10.9 objects and 600 triples per metre (10.3; 624).
  2.9 GB on the GPU = 89 bytes per triple, 51 MB per km.
- A map object is seen in 3 keyframes (median; keyframes are 2 m apart). 40% are seen in 2 keyframes, the
  minimum that is kept (41%); 77% in at most 5 (78%). 19% of all observations are dropped because they were
  seen once. The nearest other map object is 1.0 m away (median; 0.9 m).
- 78% of the triples hold an object that was seen in fewer than 5 keyframes (76%).
- The descriptors are concentrated: the 34.4 million triples occupy 278,036 lookup cells. The 10% of triples in
  the most crowded cells give 59% of the expected candidates, the 20% give 79% (50%; 69%). The crowded triples
  are short (median 9.6 m against 16.8 m) and 74% of them have all three objects at one height.
- Candidates grow faster than the map: 8.2 times more triples, 26 times more candidates per query (19,800 on
  Glen Shields set A, 510,000 on FA). A map triple shares its lookup cell with 7,494 others (mean; 431).

## 2. Reading

There are three different costs, and the ideas act on different ones.

1. **The peak is the lookup, not the votes.** The PyTorch grid collects every tuple of the 32 cells (triples)
   or 64 cells (quads) around each probe in tensors and tests the radius afterwards. 99% of what it collects is
   thrown away. The CUDA triple back-end (`gpu/backend_tri.py`) uses the same grid, so it has the same peak.
   A lookup that tests in place removes this cost and changes no answer.
2. **After that, memory = candidates x 370 bytes.** This is 0.14 GB at the cap of 400,000 and 1.4 GB at 4
   million. It limits the cap, and the cap costs recall (10 times the cap: FA 94.7% to 97.2%).
3. **Candidates and map size grow with the map.** Candidates grow faster than linear, because a longer road
   repeats the same local arrangements. Features, a stop list and a smaller map act here.

So a hierarchical vote table alone does not lower today's peak. Its place is after items S1 and S2 below.

## 3. Work items

Every item reports the table of section 5 against the frozen runs.

### S1. Lookup that tests in place (exact; do first)

- **Change:** one GPU thread per (probe, cell): count the tuples within the radius, prefix sum, write only
  those pairs. `gpu/lookup_grid.py` has such kernels for the six-number descriptor (`GridSorted`, `GridHash`);
  add the five-number triples and use them in the engine and in `backend_tri`. Stop-gap in PyTorch: chunks by
  examined tuples (for example 4 million) and not by 512 probes.
- **Option:** cells of 1 x radius (3 per axis). The examined volume falls from (4r)^5 to (3r)^5, 4.2 times
  fewer tests; the existing kernel already drops cell boxes outside the radius.
- **Expected:** working memory 0.3-0.5 GB at the frozen cap (today 1.9 GB median, 11.0 GB largest). The GPU
  limit goes back from 26 GB to the frozen 5 GB. Same pairs in the same order, so every answer is identical;
  check on all freeway and Glen Shields test queries.
- **Risk:** low. **Effort:** small.

### S2. Compact candidates and a sparse vote table (lifts the cap)

- **Today:** every candidate keeps rotation, translation, scale, its landmark indices on both sides and a
  pair key, as 64-bit values (370 bytes). The later stages need these only for the members of the 8 groups.
- **Change:** a candidate is (probe row, map tuple row), 8 bytes. For the triples the vote follows in closed
  form (heading from the two AB directions, translation from the centroids). Vote bins as a sparse table:
  sorted keys with run lengths (as `bin_votes` does) or a GPU hash table (`backend_tri` has one for distinct
  pairs). Members of the selected groups and the regroup test are recomputed in chunks from the 8-byte rows.
- **Expected:** about 30 bytes per candidate: 4 million candidates in 0.12 GB (today up to 2.2 GB). The cap
  can go to 4 million or go away. With the same cap the answers are identical to today's.
- **Note:** this table already stores only occupied bins. It is the flat form of the user's idea 1.
- **Risk:** low to medium (must reproduce the distinct-pair rule and the order of ties). **Effort:** medium.

### S3. Hierarchical vote table (user's idea 1; analysis first, build only if it pays)

- **Design:** level 0 counts distinct pairs in coarse cells (for example x, y at 12 m, heading at 20 deg) in a
  sparse table. Level 1 allocates the fine bins (3 m, 3 m, 3 m, 10 deg, two shifted grids) only inside the
  coarse cells that are selected. Selection that keeps the result exact: a fine bin cannot have more votes
  than the coarse cells it lies in, so refine coarse cells from the largest count down and stop when the 8th
  best fine count is at least the next coarse count.
- **What it saves:** against S2 at most the fine keys of candidates in cold cells (16 of about 30 bytes per
  candidate), and the fits and regroup tests of those candidates (time).
- **Risk:** a correct group with few votes is hidden in a coarse cell full of false votes. Then the exact rule
  refines nearly all cells and saves nothing; a fixed "top K cells" rule would lose the group.
- **Analysis before any build** (offline, on the vote keys of S2): how many candidates lie in the coarse
  cells that the exact rule refines, for cells of 6, 12 and 24 m, on FA, FB, FC.
- **My view:** build it only if the analysis shows at least 5 times fewer candidates after level 0 with no
  lost group, or if the target map size (decision D3) gives more than about 10^8 candidates per query.

### S4. Stop list for crowded descriptor cells (my proposal)

- **Evidence:** 10% of the triples give 59% of the expected candidates.
- **Change (map only, no engine change):** keep at most K triples per lookup cell when the map is built (by
  span, or a fixed random choice), or drop the cells above an occupancy limit. This is the stop list of visual
  words. Variant: keep the triples but give votes a weight that falls with the occupancy.
- **Ablation:** K such that 5, 10, 20, 30% of the triples go.
- **Expected:** 50-80% fewer candidates, 10-30% smaller map, fewer queries at the cap. **Risk:** places where
  the scene has only crowded arrangements (regular posts along a road); recall per 5 km shows this.
  **Effort:** small.

### S5. Object features in the lookup key (user's idea 2)

- **Earlier result** (2026-11-12, Glen Shields, feature `geom`, tested after the candidate fit): at a
  threshold that keeps 90% of the true candidates, 16% of the false ones stay. Recall did not improve on the
  test split, and the feature was not stable between sessions and viewing sides. That test could not save
  lookup work, because the feature acted after the lookup.
- **New purpose:** fewer examined tuples and candidates. So the feature must be part of the key.
- **Step A, study** (offline; ground truth only in the evaluator): for true object matches of FA, FB, FC and
  Glen Shields C, D against random pairs, measure how often a feature agrees (repeatability) and how much it
  separates (selectivity), by range and viewing side. Features: height, base height above the local ground,
  footprint, shape from the eigenvalues (line, plane, scatter), surface curvature and roughness of the
  object's points, vertical profile, point count corrected for range, LiDAR intensity.
- **Step B, integration,** two forms: (1) 2-4 classes per object with a margin, the class triple selects a
  sub-table, and a query object near a class border probes both classes; (2) one or two more descriptor
  numbers scaled by their noise (needs S1: every added lookup dimension doubles the cells per probe).
- **Decision rule:** adopt if candidates fall at least 3 times on the freeway at a recall loss below 0.5
  points, and Glen Shields C and D (other seasons, opposite side) do not fall.
- **Risk:** a triple survives only if all three objects agree: 0.9 per object gives 73%, 0.8 gives 51%.
- **Effort:** study small, integration medium.

### S6. Map thinning and submaps (user's idea 3)

- **Evidence:** one physical object gives several short-lived map objects (seen in 3 keyframes, 1 m apart).
  The map is a catalogue of views. It is not known whether this redundancy is what lets a single scan match.
- **Step A, existing switches, no new code:** `min_obs` 2 to 3, 5, 10; `keyframe_stride` 1 to 2, 5;
  `merge_radius` 0.6 to 1.0 m. Map size and candidates against recall.
- **Step B, oracle** (ground truth only in the evaluator): per query, the share of its objects with a map
  object within the hash radius, and the share of its triples that exist in the map, for each map variant.
  This shows whether the stable or the short-lived objects carry the matches.
- **Step C, submap map:** accumulate the map scans over 10, 20, 40 m with the map poses (motion-compensated),
  extract objects once per submap, one view per submap with half overlap, triples inside a submap.
- **Main concern:** a single query scan sees one side of an object. Its centroid and its segmentation differ
  from the complete object of a submap, possibly by more than the hash radius (0.8 m). Step B measures this
  before Step C is built. If it fails, the remedy is a query submap of a few scans with odometry, which
  changes the task (decision D4). STD and BTC accumulate about 10 scans per keyframe (from memory, to check).
- **Effort:** A small, B small, C medium.

### S7. Bytes per map triple (no method change)

89 bytes today: three 64-bit indices (24), the descriptor twice in 32-bit floats (40; grid order and map
order), a 64-bit row (8), and smaller map state. With 32-bit indices and one descriptor copy: about 36 bytes,
so 2.9 GB becomes about 1.2 GB with identical answers. With the descriptor in 16-bit steps of 2 cm: about 26
bytes (0.9 GB); this moves border cases of the radius test, so the answers must be compared. The cache on disk
shrinks alike. **Effort:** small; do with S1.

## 4. Order and agents

1. S1 and S7 (engine agent). Exact, and every later measurement needs them.
2. S4 and S6 A, B (map agent), in parallel with step 1. Cheap and they show how much of the map is needed.
3. S5 A (feature agent), in parallel.
4. S2 (engine agent), then the S3 analysis on its vote keys.
5. Review of the numbers; then S5 B, S6 C and S3 only where the numbers support them.

## 5. What every item reports

Sets: Glen Shields test (A, B, B2, C, D, E) and freeway (FA, FB, FC, FE, FN). Per method and set: found (% of
all queries, before ICP), wrong answers (near and wrong place; must stay 0), not-in-map queries answered,
candidates (median, share at the cap), engine time (median, p95, largest), GPU working memory (median,
largest), map memory on the GPU and per km, map build time. Final variants also after the common ICP.

## 6. Decisions for the user

- **D1.** Do S1 first, although it is not one of the three ideas? (Recommended: it removes today's peak.)
- **D2.** Data for the new choices (stop-list size, feature classes, submap length). The freeway split is all
  test today. Proposal: the first 10 km of the map are validation for S4-S6, the other 47 km stay test.
- **D3.** Target map size: 57 km, 500 km, or more? This decides whether S3 is needed. For 10 times the map,
  distractor routes of Boreas Road Trip (if the release has that much road) need about 800 GB of scans, and
  450 GB are free; copies of the freeway map at other places test only time and memory.
- **D4.** May the query become a short submap (several scans with odometry), or must it stay one scan?
- **D5.** Object features were dropped from the claim on 2026-11-12. S5 brings them back as a tool for scale,
  not for recall. Confirm.

## 7. Prior work

- Hierarchical vote spaces: Fast Hough Transform (Li, Lavin, Le Master, 1986) and Adaptive Hough Transform
  (Illingworth, Kittler, 1987) refine only the cells with many votes; the hidden-peak problem of S3 is known
  for both.
  Hough Pyramid Matching (Tolias, Avrithis, ICCV 2011) puts correspondences in a pyramid over the
  transformation space, linear in their number.
- Small local vote tables: point pair features (Drost et al., CVPR 2010) vote per reference point in a 2D
  table, so the table does not grow with the scene.
- Sparse vote spaces on the GPU: Deep Hough Voting for registration (Lee et al., ICCV 2021) votes in a sparse
  6D tensor. Sparse hierarchical grids: VDB (Museth, 2013), voxel hashing (Niessner et al., 2013); GPU hash
  tables: Alcantara et al. (2009), SlabHash (2018), WarpCore (2020), ASH (Dong et al., 2022).
- Fixed-memory counting of the largest bins: Misra-Gries (1982), Space-Saving (2005), Count-Min (2005).
- Stop lists and crowded words: Video Google (Sivic, Zisserman, 2003), burstiness (Jegou et al., 2009).

I found no published sparse, coarse-to-fine vote table on the GPU for pose votes of tuple matches. Checked by
a web search today: Tolias and Avrithis, Drost et al., Lee et al., and STD. The others are cited from memory.

## 8. Decisions of the user and agent list (2026-11-17)

**Decisions.**

- D1: S1 first. **Every method that is compared runs in CUDA kernels, no PyTorch.** State today: the frozen
  triples have a kernel version (`ours_gpu_tri_live`, item L9), but its lookup is the PyTorch grid; the quads
  have one with a kernel lookup (`ours_gpu_vote_live`); the freeway runs used the PyTorch engine.
- D2: **no tuning on the freeway split.** Settings are chosen on the Glen Shields validation region, as
  relative quantities where they depend on the map size, and applied once to the freeway. Freeway ablation
  tables are reported but do not choose a setting. The acceptance rule from now on is the **decision without
  a line** of [night_2026-11-13.md](night_2026-11-13.md): count of the best group at least 3 times the best
  group more than 5 m away, and a-contrario bound below 0.01. It replaces the tuned line `count >= a + b N`.
- D3: the target is cross-dataset localisation (one scan; VBR, Boreas Road Trip, Oxford Spires, Grand Tour or
  none), so 500 km and more. No test on those datasets now, but every structure is built for this scale.
  Budgets (proposal): map at most 10 MB per km on the GPU (today 51), working memory of a query at most 1 GB
  and independent of the map size, no structure that grows with the map area per query.
- D4: the query may be a submap of several scans with odometry, with correct undistortion. Ablation wanted:
  scan to scan (done), scan to submap map, submap to scan map, submap to submap.
- D5: features come back as a tool for scale; the 2026-11-12 finding is evaluated again on the larger map.
- New: compress the descriptor (for example 16-bit numbers; "4 float16") and ablate it.

**The decision without a line on the stored freeway runs** (offline, `scripts/study/freeway_decision.py`,
the 8 stored groups per query, nothing tuned; right = top group within 2 m and 5 deg of the truth):

| Set | Queries | Triples: line | Triples: no line | Quads: line | Quads: no line |
|---|---|---|---|---|---|
| FA | 5,679 | 5,380 right, 0 wrong | 5,373, 0 | 5,209, 0 | 5,234, 0 |
| FB | 588 | 555, 0 | 554, 0 | 532, 0 | 537, 0 |
| FC | 4,955 | 1,963, 0 | 2,052, 0 | 1,459, 0 | 1,678, 0 |
| FE | 247 | 10, 0 | 23, 0 | 11, 0 | 20, 0 |
| FN | 5,178 | 0, 0 | 30, 0 | 0, 0 | 11, 1 |

The 30 FN answers of the triples are Glen Shields frames of 2020-2021 (8 sequences, night and snow among
them) that are 50-102 m from the freeway drive of 2025; all are at the right place. The one wrong answer of
the quads has 4 matches of 28 objects and no second group. The ratio rule alone gives 8 wrong answers for the
triples and the bound alone 128; both together give none. Known limit: the ratio rule failed on EuRoC and
DigiForests (night report), so it is established for road scenes only.

**Agents** (Opus; each owns its files; freeway-size GPU jobs take a lock; times and memory are measured on
the idle machine by the kernels agent or the lead):

| Agent | Work | Owns | Starts |
|---|---|---|---|
| kernels | S1 in-place lookup for triples and quads; S7 and the descriptor compression ablation (32-bit, 16-bit float, 16-bit fixed, 8-bit; 5 and 4 numbers); S2 compact candidates and sparse vote table; the decision without a line in kernels; reference runs of triples and quads on kernels (Glen Shields, freeway); S3 analysis on the vote keys | `src/ellipse_recog/gpu/` | first |
| map | S4 stop list; S6 A thinning switches; S6 B oracle (which map objects carry the matches) | map tuple selection, `scripts/study/map_*` | first, CPU and Glen Shields until S1 is in |
| features | S5 A: the 2026-11-12 gate again on the freeway, then repeatability and selectivity per feature (curvature, shape, height, intensity); S5 B (classes in the key) only if the rule of S5 is met | feature extraction, `scripts/study/feature_*` | first, offline |
| submap | undistorted submaps on the map side and the query side (true relative poses first, then an odometry); the 2 x 2 ablation of D4; uses the oracle of the map agent | new module `submap`, its scripts | after the map agent's oracle |
| lead (this session) | the decision without a line as an engine option and its check on all stored runs; the lock and the report table; checks every agent's numbers against the frozen runs; final freeze on Glen Shields validation | `core/decision.py`, configs, docs | now |

## 9. Progress (2026-11-17, evening)

- The user gave the go. Agents "kernels", "map" and "features" run; "submap" starts after the map oracle. Their
  results: `docs/scale_kernels.md`, `docs/scale_map.md`, `docs/scale_features.md`.
- GPU lock for all sessions: [gpu_lock.sh](../scripts/tools/gpu_lock.sh).
- Lead, done: the decision without a line as an engine option (`decision = "nfa"`), with one change (tested
  poses at least the number of map views), checked on all stored runs and in a live validation run; the ICP
  fitness gate as reference columns and the table of what the ICP does. Both in
  [boreas_log.md](boreas_log.md), section "2026-11-17, evening".
