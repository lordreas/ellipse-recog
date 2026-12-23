# Plan: memory and map size at larger scale

code removed on 2026-12-23, see tag before-cleanup-2026-12-23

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

## 10. Results of the night of 2026-11-17/18 and decisions for the user

All numbers in this section were recomputed by the lead from the result files of the runs, unless marked
"agent". Details and commands: [scale_kernels.md](scale_kernels.md), [scale_map.md](scale_map.md),
[scale_features.md](scale_features.md), [scale_submap.md](scale_submap.md), and the log
[boreas_log.md](boreas_log.md), sections "2026-11-17, evening" and "2026-11-17, night".

### 10.1 Result per item

| Item | Result | Verdict |
|---|---|---|
| S1 lookup in place | Kernel triples and quads give the answers of the PyTorch engine on all 16,647 freeway queries and on Glen Shields (pose differences below 5e-11 m). Working memory of a query 152 MB against up to 13-16 GB | done, exact |
| S7 bytes per triple, compression | Every 5-number storage (float32, float16, 16-bit fixed, 8-bit relative) gives the same found counts. Chosen: no stored descriptor (the lookup recomputes it from the three map objects, exact): freeway map 436 MB = 7.6 MB per km (PyTorch 51, frozen kernel layout 30.4); with 8-byte triples 5.4. Four numbers are not enough: 4.8 to 22 times more candidates | done; "4 float16" answered: storing nothing is exact and smaller |
| S2 compact candidates | 8-byte candidates, vote table from sorted keys: identical answers, working memory 82 MB at the frozen cap, 158-350 MB with a cap of 4 million | done, exact |
| S2 lifted cap | Cap 4 million: FA 97.0%, FB 95.2%, FC 43.8% with the line, and one answer 3.2 km off (first wrong place on the freeway). No cap: nothing more found | variant; needs the local term |
| Decision without a line | In the engine and the kernels (same function). Freeway: FA 94.6%, FB 94.0%, FC 41.4%, no wrong place; Glen Shields test 3,816 | done |
| Local term of the bound (new) | One more test per shifted pose of the answer (32 poses, 6-18 m away). Refuses the wrong answer of the lifted cap and, on Glen Shields validation, 3 of 3 wrong-place answers of submap rows; costs 1 right answer of about 8,000 on the freeway, none on Glen Shields; 0.1-0.4 ms | variant; recommended |
| S3 hierarchical vote table | Analysis only: the exact coarse-to-fine rule reads 0.4% of the candidates at 6 m cells; a fixed top-K rule loses true far-carriageway groups (agent). With S2 the vote stage is 82 MB already | not needed now |
| S4 stop list | 20% of the triples in the most crowded lookup cells removed (chosen on Glen Shields validation): freeway FA 95.5%, FB 95.2%, FC 41.3% with the line, no wrong answer; loses in no 5 km segment | adopt |
| S5 object features | Height above ground as a key: 3.6 times fewer candidates on Glen Shields, 1.7 times on the freeway (expected), 0.9 points lost there | not built |
| S6 A thinning | Objects seen in 3 keyframes, with the stop list (58% of the triples): freeway with the line FA 94.4%, FC 36.8%; without a line (offline, agent) FA 5,380 and FC 2,167 right against 5,413 and 2,162 for the stop list alone. Triples formed in 2 map views: 13% of the triples, FA 90.9% | not adopted; the first is a possible further saving under the decision without a line (not run on kernels) |
| S6 B oracle | 55-75% of the query objects have a map object within 0.8 m at the true pose (far carriageway 39%); the map cannot be thinned to stable objects (agent) | done |
| S6 C submaps, 2 x 2 | Query submap (40 m, scans 4 m apart, objects seen in 2 scans): Glen Shields validation 384 to 410 of 414, far carriageway 42.5 to 59.7% (subsample), no wrong place. Window maps keep this at half and a quarter of the map. ICP odometry in place of the oracle: -5 to +3 of 496 queries (agent) | adopt as the second query form |

### 10.2 The combined variant

`ours_gpu_tri_comb` in [freeway_gpu.toml](../configs/boreas/freeway_gpu.toml) and
[kernels_gs.toml](../configs/boreas/kernels_gs.toml): triples on CUDA kernels (S1, S7 without stored descriptor,
S2), stop list 20%, candidate cap 4 million, decision without a line with the local term. Found = within 2 m and
5 deg; % of all queries of the set. Frozen = `ours_engine_tri` (PyTorch engine, line).

| Set | n | Frozen: found before / after ICP | Combined: found before ICP | after ICP | after ICP with the gate | Wrong place before ICP |
|---|---|---|---|---|---|---|
| Glen Shields validation, in map | 414 | 387 / 378 | 391 (94.4%) | 383 | 391 | 0 |
| Glen Shields test, in map | 3,827 | 3,818 / 3,813 | 3,817 (99.7%) | 3,812 | 3,817 | 0 |
| Glen Shields test, E (not in map) | 615 | 0 answered | 0 answered | | | |
| Freeway FA, same direction | 5,679 | 5,380 (94.7%) / 5,380 | 5,497 (96.8%) | 5,497 | 5,497 | 0 |
| Freeway FB, opposite, within 15 m | 588 | 555 (94.4%) / 555 | 557 (94.7%) | 558 | 558 | 0 |
| Freeway FC, opposite, 15-50 m | 4,955 | 1,963 (39.6%) / 1,843 | 2,252 (45.4%) | 2,098 | 2,200 | 0 |
| Freeway FE, beyond 50 m | 247 | 10 answered, all right | 26 answered, all right | 10 stay | 26 | 0 |
| Freeway FN, Glen Shields frames | 5,178 | 0 answered | 23 answered, all right | 1 stays | 23 | 0 |

- Near answers before ICP (2-15 m): 2 on the freeway (FB 1, FC 1), none on Glen Shields.
- The common ICP moves right answers away where the scan and the dense map overlap little, as for the frozen method
  (log of 2026-11-17): FC 155 of 2,252 leave 2 m and 5 deg (39 of them beyond 15 m; 1 near answer comes in), FE
  16 of 26, FN 22 of 23. With
  the fitness gate of 0.5: FC 2,200, 4 beyond 15 m. Precise level (0.25 m, 2 deg) on the Glen Shields test: 3,763
  before, 3,792 after ICP.
- Memory and time (idle machine, back-end alone): freeway map 357 MB = 6.2 MB per km (frozen PyTorch 2,926 MB =
  51), working memory at most 158 MB (frozen up to 13.0 GB), engine 7.2 ms median, 13.2 ms p95, 21.1 ms largest
  (frozen PyTorch 36 ms median in the runner); Glen Shields 1.8 / 2.1 / 2.4 ms with a map of 67 MB. The process
  holds 1.1 GB of CUDA context and libraries besides.
- With a query submap on the same method (subsample of every 10th freeway query): FA 565 of 568 (99.5%; one scan
  555), FB 57 of 59 (56), FC 337 of 496 (67.9%; one scan 226, 45.6%); with the ICP odometry FC 323 (65.1%). Glen
  Shields validation 410 of 414, test 3,825 of 3,827 (2 near answers). No answer at a wrong place.
- Recall per distance to the map drive: `data/work/demos/scale/bands_scale.csv`, figure `bands_scale.png`
  ([scale_bands.py](../scripts/study/scale_bands.py)).

Where each part was chosen: the storage, the lookup and the compact candidates are exact; the stop list on Glen
Shields validation by a rule fixed before the results; the decision without a line by the user; the local term
was designed on one freeway failure and then confirmed on Glen Shields validation rows it was not designed on; the
cap of 4 million is a memory bound (no Glen Shields query reaches either cap, so validation cannot choose it; it
was the first value tried, and no cap finds nothing more).

### 10.3 Decisions for the user

1. **Local term** as part of the decision without a line (engine option `nfa_local`, off by default today).
   Recommended: yes.
2. **Combined variant as the new reference** in place of the frozen triples with the line. The cap of 4 million
   comes from the freeway (see above). Recommended: yes, with the frozen method kept as a row.
3. **Query submap** as a second query form in the tables (it needs 40 m of travel before the query and an
   odometry). The freeway numbers are a subsample of 10%; the full sets need about 400 GB of scans (357 GB free).
4. **Storage cell size.** Cells of 2 x radius: 6.2-7.6 MB per km at 7-9 ms per query. Cells of 1 x radius: 8.2 MB
   per km at 5.6 ms (not run with the stop list). Glen Shields cannot choose this; say which matters more.
5. **Not-in-map label.** The label is "more than 50 m from every map keyframe". The better variants answer 23-27
   such frames per set, all at the true place. Proposal: report them as "answered at the true place", not as
   errors, or define the label by overlap.
6. **ICP gate.** The gate of 0.5 (Glen Shields validation) leaves 4 FC answers beyond 15 m; the freeway sweep
   suggests 0.7, but nothing is chosen on the freeway.
7. **Not measured:** the full freeway effect of the feature key (about 45 minutes of extraction); window maps
   with the stop list on kernels; quads with S2 and S7.

### 10.4 Decisions of the user (2026-11-18)

1. **Combined variant** (`ours_gpu_tri_comb`) is the reference method. The frozen triples with the line stay as a
   row of the tables.
2. **Local term** is part of the decision without a line (it is set in the combined variant; the engine default
   stays off so that the stored parameters of the frozen methods do not change).
3. **No in-map label by distance.** An answer at the true place counts as found at every distance to the map
   drive; an answer more than 15 m from the truth is a wrong place. The report gives the fall-off of recall with
   the distance (table below).
4. **ICP:** not run and not reported from now on (it moved right answers away at 30 m and more from the map
   drive). The gate question is closed.
5. **Query submap** is a second query form. **Descriptors of 4 numbers or 16 bits:** closed (no stored descriptor
   is exact and smaller). The storage stays at cells of 2 x radius (6.2 MB per km).

**Fall-off with the distance to the map drive** (all 16,647 freeway queries, one scan, found = within 2 m and
5 deg; `scripts/study/scale_bands.py`, `data/work/demos/scale/bands_all.csv`). No variant answers at a wrong
place in any band.

| Distance to the nearest map keyframe, m | Queries | Frozen (line) | Kernels, no line | Combined |
|---|---|---|---|---|
| 0-5 | 5,902 | 94.5% | 94.3% | 96.5% |
| 5-15 | 365 | 98.6% | 98.4% | 98.4% |
| 15-20 | 466 | 71.2% | 74.7% | 78.3% |
| 20-25 | 427 | 71.7% | 76.3% | 77.5% |
| 25-30 | 61 | 95.1% | 98.4% | 98.4% |
| 30-35 | 710 | 56.3% | 60.8% | 63.7% |
| 35-40 | 1,023 | 31.4% | 33.2% | 37.7% |
| 40-45 | 1,693 | 28.5% | 28.4% | 33.3% |
| 45-50 | 575 | 11.1% | 11.3% | 16.3% |
| 50-60 | 88 | 5.7% | 17.0% | 23.9% |
| 60-70 | 120 | 2.5% | 7.5% | 6.7% |
| 70-80 | 72 | 2.8% | 12.5% | 12.5% |
| 80-100 | 134 | 0.0% | 11.9% | 6.7% |
| 100-150 | 332 | 0.0% | 0.6% | 0.6% |
| > 150 | 4,679 | 0.0% | 0.0% | 0.0% |

### 10.5 Quads in the new layout (2026-11-18, agent "quads"; counts recomputed by the lead)

The user asked for the quads' map memory below 10 MB per km. Details: [scale_quads.md](scale_quads.md). An in-place
lookup for quads existed before (`ours_gpu_quad_k`); the map side and the pipeline after the lookup were the old
ones. The port did for the quads what sections 8-10 did for the triples.

**Where the 20.1 MB per km went** (freeway, 15,947,491 map quads, 1,154.7 MB before, 291.6 MB after):

| Array | Before, MB | After, MB |
|---|---|---|
| Stored descriptor (6 float32 per quad) | 365.0 | removed (recomputed from the 4 map objects) |
| Second copy of the quads in the back end | 243.3 | removed (it reads the lookup's copy) |
| Quads of the lookup (4 int32 per quad) | 243.3 | 243.3 (121.7 as 8-byte quads) |
| Sub-cell table of the cells of 1 x radius | 193.9 | none (cells of 2 x radius) |
| Original-row array | 60.8 | removed (recomputed) |
| Map objects, object grid of the count, cell table | 48.3 | 48.3 |

**Variants** (found = within 2 m and 5 deg; no answer at a wrong place in any row; times of the back end on the idle
machine, 1,000 freeway queries, exclusive GPU lock):

| Variant | FA / FB / FC found | FE / FN found | Glen Shields val / test found (of 414 / 3,827) | Candidates, median | Engine ms median / p95 / max | Working memory | Map, MB per km |
|---|---|---|---|---|---|---|---|
| Quads before (`ours_gpu_quad_k`, line) | 91.7 / 90.5 / 29.4% | 11 / 0 | 368 / 3,712 | 146,120 | 2.14 / 2.74 / 3.02 | 138.7 MB | 20.13 |
| Quads, new layout, line (`_k2`; same answers) | 91.7 / 90.5 / 29.4% | 11 / 0 | 368 / 3,712 | 146,120 | 5.49 / 10.0 / 13.0 | 31.2 MB | 5.08 |
| **Quads combined** (`ours_gpu_quad_comb`) | **93.3 / 92.2 / 34.2%** | 19 / 14 | **375 / 3,726** | 92,849 | 3.99 / 5.68 / 7.56 | 32.6 MB | **4.66** |
| Quads combined, 8-byte quads (`_comb8`; same answers) | same | same | same (validation) | same | 4.40 / 6.83 / 9.57 | 31.2 MB | **2.79** |
| Triples combined (`ours_gpu_tri_comb`, reference) | 96.8 / 94.7 / 45.4% | | 391 / 3,817 | | 7.2 median, 21 largest | 158 MB | 6.2 |

- **Identity** (recomputed from the result files): `_k2` against the stored kernel run `scale-k-fw-quad-s1sub` and
  against the PyTorch runs: 16,647 of 16,647 freeway queries with the same status, largest pose difference 2.2e-11 m
  and 3.6e-11 m; `_comb8` against `_comb`: 16,647 of 16,647, 1.5e-11 m.
- **Combined quad variant:** no stored descriptor, cells of 2 x radius, compact pipeline, stop list `cap_random`
  10%, cap 4 million, decision without a line with the local term. The stop list share was chosen on Glen Shields
  validation by the rule of the triples (no wrong answer, at most 2 found fewer than the reference, then fewest
  candidates): 5% found 369, 10% 366, 20% 363, 30% 357 of 414; 10% is the choice. The triples took 20%.
- **Near answers** of the combined quads: 15 (freeway FC 13 at 2.0-3.2 m, FN 1 with 6.7 deg, Glen Shields test D 1
  at 1.19 m and 6.2 deg). Wrong place: 0. Not-in-map queries of Glen Shields (E) answered: 0.
- **Cap:** no quad query reaches 4 million candidates (largest 1.15 million; 456,287 with the stop list).
- **Time:** without the stored descriptor the lookup recomputes 6 numbers per map quad. A float32 pre-test with
  error margins brought the freeway lookup from 11.8 to 3.4 ms. The combined variant takes 3.99 ms against 2.14 ms
  before; the stop list pays a part of it back.
- **Against the triples:** the quads now need less map memory (4.66 against 6.2 MB per km; 2.79 with 8-byte quads)
  and less time (3.99 against 7.2 ms), and find less in every set (FC 34.2 against 45.4%).
- **Fall-off with distance:** quad rows are in the second table of `scripts/study/scale_bands.py`; quads combined
  93.1% at 0-5 m, 53.0% at 30-35 m, 19.3% at 50-60 m, 0.3% at 100-150 m.
- **Not level sensors:** the quad descriptor, the fit and the count are 3D. The vote bins (x, y, heading), the
  chance table and the local term (turn about the vertical, horizontal shifts) and the object extractor assume a
  near-level sensor ([scale_quads.md](scale_quads.md), section "Parts of the quad pipeline that assume a near-level
  sensor"). They must get a 6-DoF form before a dataset with a tilted or hand-held sensor.
- **Caveats:** the recomputed descriptor repeats numpy's summation order of the machine that built the map cache
  (check script `scripts/study/quad_desc_check.py` for a cache built elsewhere); the margins of the float32 pre-test
  are from a rounding analysis, verified by equal candidate counts, not proved; the stop list was chosen under the
  frozen line, not under the decision without a line; `_comb8` was not run on Glen Shields test.

**Open for the user:** which quad map form is the reference: 16-byte quads (4.66 MB per km, 3.99 ms) or 8-byte
quads (2.79 MB per km, 4.40 ms; same answers).

### 10.6 Upright-free voting for the quads (2026-11-19; [scale_vote3d.md](scale_vote3d.md))

**User's decision of 2026-11-19: the upright-free quads are the quad reference.** Method `v3_quat_nb_q`
(`configs/boreas/vote3d_gs.toml`, `vote3d_fw.toml`): the combined quads of section 10.5 with new vote bins.

- **Bins:** x and y in bins of 3 m, and the full 3D rotation as a unit quaternion on the faces of the 4D cube
  (18 cells per face axis, about 10 deg). One grid; the 1,024 largest bins are summed with their 243 neighbours.
  The rotation is binned in the frame of the first query tuple, so no axis of the sensor is special.
- **Results** (counts recomputed by the lead from the result files; today's x, y, yaw bins in brackets): Glen
  Shields validation 378 found (375), test 3,739 (3,726); freeway FA 5,342 (94.1%), FB 550 (93.5%), FC 1,773
  (35.8%), FE 19, FN 12 (5,301 / 542 / 1,695 / 19 / 14); 11 near answers, no answer at a wrong place.
- **Rotation test:** each query turned by a random 3D rotation gives the same status in 523 of 523, 4,442 of 4,442
  and 16,646 of 16,647 queries. With today's bins a pitch of 60 / 80 / 85 / 90 deg gives 370 / 354 / 342 / 315 found
  on Glen Shields validation.
- **Variants that did not help on Glen Shields validation:** a rotation gate inside the groups (373 to 376), z bins
  of 3 m (372), the permutohedral lattice (374 to 375, working memory 304 MB on the freeway), a 6-DoF chance model
  (13 to 17 of 109 not-in-map queries pass the bound).
- **Caveats:** the number of summed bins was changed from 64 to 1,024 on validation (370 to 378); 2 of 615
  not-in-map test queries pass the bound and are refused by the ratio rule only; the chance table and the local
  term still use the level form; the object extractor still needs the vertical; the CPU engine (section 10.7) has
  today's bins only.
- **Merged code check** (run `scale-m-gs-val-merge`): `ours_gpu_quad_comb` 523 of 523 equal to `scale-q-gs-val-comb`;
  `v3_quat_nb_q` 523 of 523 equal to `scale-v-gs-val-D2`.

### 10.7 The query path on the processor (2026-11-19; [scale_cpu.md](scale_cpu.md))

Methods `ours_cpu_tri_comb` and `ours_cpu_quad_comb`: the combined variants in C++ with OpenMP, the lookup loop also
in ISPC; the per-item maths is one header shared with the kernels (`gpu/cuda/item_math.cuh`). No GPU library is loaded.

- **Same answers** (checked by the lead from the runs `scale-c-f-*`): same status as the GPU in every query of Glen
  Shields validation (523), test (4,442) and the freeway (16,647), triples and quads; largest position difference
  2.2e-11 m.
- **Time per query**, freeway map, idle machine (Ryzen 7 9800X3D, 8 cores), median of 1,000 queries:

  | Freeway, ms | 1 thread | 8 threads | 16 threads | GPU | Map in RAM |
  |---|---|---|---|---|---|
  | triples, plain C++ | 323.8 | 45.8 | 35.0 | 7.16 | 354.3 MB (6.2 MB per km) |
  | triples, ISPC | 183.8 | 26.8 | 25.9 | | 354.3 MB |
  | triples, ISPC, stored descriptors | 98.6 | 17.6 | 16.7 | | 878.9 MB (15.3 MB per km) |
  | quads, plain C++ | 403.7 | 55.9 | 37.3 | 3.99 | 264.5 MB (4.6 MB per km) |
  | quads, ISPC | 184.8 | 26.0 | 22.7 | | 264.5 MB |
  | quads, ISPC, stored descriptors | 56.3 | 10.9 | 9.7 | | 593.0 MB (10.3 MB per km) |

- **Memory against time:** without stored descriptors each tested map tuple loads 3 or 4 objects from scattered
  memory (a median freeway query tests 18 to 26 million tuples); the GPU hides this wait, the processor does not.
  Stored descriptors (6 float32 per quad, 5 per triple) are read in order: the lookup of the quads drops from 17.2
  to 3.4 ms at 16 threads, for 328.5 MB more RAM.
- Working memory per query: quads 17 MB median, 52 MB largest; triples 40 to 48 MB median, 202 MB largest.
- An AVX2-only build with ISPC is 16% (triples) and 35% (quads) slower at 8 threads, 1 to 3% with stored descriptors.
- **Caveats:** ISPC and the option variants were checked on the 1,523 bench queries, the plain C++ path on all sets;
  NEON is not built; the upright-free bins of section 10.6 are not in the CPU engine; one block of timings was
  repeated because a wait loop of the agent used one core (the tables use the clean rows only).

### 10.8 Extractor studies (2026-11-19): cloth simulation filter, plane clusters, corners

Ablations only; no default was changed.

- **Cloth simulation filter as the ground step** ([extractor_csf.md](extractor_csf.md)): Glen Shields validation,
  triples 391 with today's ground step against 382 (values of the realtime trees code), 375 (library defaults) and
  391 (0.5 m cloth); quads 375 against 369 / 371 / 376; DigiForests D2 282 to 235 and 236 to 204; 189 ms per scan
  against 10 ms (one thread).
- **Landmarks without a vertical** ([extractor_planes.md](extractor_planes.md); Oxford Spires, Christ Church 02 as
  the map, 03 as the queries, and Glen Shields): plane-removal clusters repeat as often as today's objects in the
  town (60.0% within 0.8 m) and less indoors (one scan 66.3% against 83.8%, 1 s submap 78.5% against 81.2%); their
  chance level is about twice as high. Three-plane corners are precise (3 to 9 cm) and rare (median 0 per scan).
  Today's objects levelled by the IMU repeat as well as levelled by the ground truth (83.8% against 84.4%).
- **Next (agent started 2026-11-19):** end-to-end runs on the Christ Church pair with the upright-free quads, and
  corners added to today's objects with a sampling weight of 1, 2 and 4 (user's request; no tuning).

### 10.9 Christ Church end to end, and corners added to today's objects (2026-11-19; [spires_e2e.md](spires_e2e.md))

Oxford Spires, sequence 02 as the map, 03 as the 252 queries (hall level 215, staircase 37). All values frozen from
Boreas. Counts recomputed by the lead from the result files (runs `scale-x-*`).

| Landmark set | Upright-free quads `v3_quat_nb_q` | with z bins | today's quads | triples |
|---|---|---|---|---|
| today's objects, IMU-levelled, one scan | 27 | 27 | 29 (1 wrong place) | 4 |
| today's objects, IMU-levelled, 1 s submap | 47 | 42 | 30 | 20 |
| plane clusters, one scan | 43 (2 near) | 38 | 32 | - |
| plane clusters, 1 s submap | **133** (1 near, 1 wrong place) | 129 | 135 (3 near) | - |
| today's objects + corners, one scan | 35 | | | |
| today's objects + corners, 1 s submap | 71 | | | |

- **The method finds the place more often than it answers.** The top group is within 2 m of the truth in 208 (one
  scan) and 236 (submap) of 252 queries for the triples, and in 107 to 197 for the upright-free quads. The ratio rule
  refuses most of them: top count 29 against 21 for the best group more than 5 m away (triples, median). The rivals
  are other places of the self-similar hall, half of them turned by 160 to 180 deg.
- Found answers are precise: 0.06 to 0.10 m median. Engine 1.2 to 1.7 ms.
- z bins did not help (42 against 47, 129 against 133). A random 3D rotation of the query gives the same result.
- **Corners added to today's objects** (support 1.6 m; option `tag_weight`, off by default): Glen Shields validation
  triples 391 to 397, upright-free quads 378 to 383, no answer at a wrong place, 0 of 109 not-in-map queries
  answered. Christ Church 27 to 35 (one scan) and 47 to 71 (submap; staircase 8 to 24).
- **The sampling weight adds nothing:** weight 2 / 4 gives 397 / 393 (triples) and 383 / 383 (quads) on Glen
  Shields, 34 / 32 and 71 / 74 on Christ Church.
- **Caveats:** one pair of one day; the corner effect in the town is +5 to +6 queries on one split and one run, not
  checked on the test split or the freeway; corner extraction is processor code at about 0.9 s per scan; the ratio
  rule was not changed (that would be tuning on this pair).

### 10.10 One joint map of the datasets on disk (2026-11-20; [cross_dataset.md](cross_dataset.md))

User's go of 2026-11-20 for the cross-dataset work. Agent "cross" (Opus); the lead recomputed every count below
from the stored poses (`data/work/runs/cross-*/results/<pack>/<method>.jsonl`, not from the agent's class field).
Methods frozen (`v3_quat_nb_q`, `ours_gpu_tri_comb`), no threshold changed, one extractor with the frozen Boreas
values for all datasets.

- **Joint map `all5bu`:** Glen Shields and freeway (one part, they share the Boreas frame), Christ Church,
  Wild-Places Venman, DigiForests D2. 65.3 km, 741,642 objects; GPU map 4.9 MB per km (quads), 6.6 (triples).
- **Own maps reproduce the stored runs** (same class in all 523 + 4,442 + 16,647 + 252 queries).
- **Found, own map to joint map (quads / triples):** Glen Shields validation 378 to 363 / 391 to 362; test 3,739
  to 3,625 / 3,817 to 3,769; freeway 7,696 to 11,649 / 8,355 to 12,641 (set FN, the Glen Shields part of the
  freeway drives, is now found through the Glen Shields map: 12 to 4,199 / 23 to 4,371); Christ Church 27 to 22 /
  4 to 0; Venman 511 to 502 / 436 to 421; D2 658 to 639 / 648 to 649.
- **Wrong answers in the joint map:** 2 of 2 x 23,670 queries, both quads: one Christ Church hall query answered
  in Venman, one Venman query at a wrong place of Venman. No town or freeway query is answered in another dataset.
- **Leave one dataset out:** 1 false answer (the same Christ Church query, in Venman). With Glen Shields left out,
  117 of 523 validation queries are found through the freeway map, and 4,398 freeway queries are found through
  the Glen Shields map when the freeway is left out (same roads, so these are right answers).
- **Cause of the losses (agent's analysis, not recomputed):** the forests at the common values hold 190 to 330
  objects per scan; at wrong poses they match many query objects by chance, the ratio rule refuses and their
  groups take the 8 vote groups. Without the forests Glen Shields loses 7 (validation) and 35 (test) queries.
- **Two rules of the builder:** datasets that share a frame are one part (placed apart, the shared road is in the
  map twice and the ratio rule refuses: validation 378 to 246); each dataset keeps its own stop list (a stop list
  over the whole map removes 54% of Venman's quads).
- **Distractor test (mirrored copies; cost and chance answers only):** fixed sample of 2,060 queries, quads:
  found 1,264 (65 km), 1,216 (102 km), 1,041 (249 km); no answer in a copy; median candidates 188k, 241k, 472k;
  123 queries at the 4 million cap at 249 km. **The 500.7 km map does not load:** killed at 10.9 GB of host
  memory (the lookup grid is built from all descriptors at once).
- **Limits found, not fixed:** float32 object counts relative to the map centre (the count changes by 1 to 3 in
  17% of the Glen Shields answers at 250 km from the centre); the 23-bit object index (8.4 million objects, about
  770 km of freeway or 550 km of town); host memory of map build and load (28 to 37 MB per km at load); query
  cost grows with the map (candidates x 2.5 at 249 km).
- **One engine change:** the warm-up query of the triples is capped at the 2,144 objects that their group kernel
  holds (a dense forest map crashed it); stored Boreas maps are below the cap.
- **Open for the user:** (1) the ratio rule compares raw counts across places of different density (forests
  against roads): accept, keep forests apart, or a density-aware rule (a method change, same family as the
  postponed indoor question); (2) fix the float32 count and widen the object index before 250 km; (3) a streamed
  map build and load for 500 km; (4) a coarse first stage if the query time must stay flat; (5) next data: Boreas
  Road Trip routes (470 km, same sensor and frame, CC BY 4.0), then VBR, further Spires sites, GrandTour.
- Times in the document are under load (four agents); the idle command is in its section 8.

### 10.11 The upright-free quad reference on the processor; 8-byte quads (2026-11-20; [scale_cpu3d.md](scale_cpu3d.md))

User's request of 2026-11-20. Agent "cpu3d" (Opus); the lead recomputed the counts and the identity below from the
result files of the runs `scale-c3-*`.

- **8-byte against 16-byte map quads under the upright-free bins (GPU):** same status in all 523 + 4,442 + 16,647
  queries (largest pose difference 1.5e-11 m). Map 2.79 against 4.66 MB per km; GPU working memory equal (31 MB);
  freeway engine time 4.61 / 7.41 / 10.34 ms against 3.86-4.15 / 5.50-5.94 / 7.36-8.05 ms (median / p95 / max,
  agent's timing under light load). Limit of the 8-byte form (agent): 25-bit anchor = 33.5 million objects, about
  3,000 km at the freeway density; its side table grows with the number of drives over one place (3.2% of the
  quads on Glen Shields, 0.013% on the freeway), not measured on a map of many drives.
  **Agent's recommendation, shared by the lead: 8-byte quads as the map form of the quad reference.**
- **Upright-free bins on the CPU engine:** same status as the GPU reference `v3_quat_nb_q` in all 523 (validation,
  378 found), 4,442 (test, 3,739 found) and 16,647 (freeway, 7,696 found, 11 near, 0 wrong) queries; largest pose
  difference 1.5e-11 m. The random-rotation run gives the same status in all 523 validation queries. The 8-byte
  quads on the CPU give the same status on validation and test. Without `vote3d` the CPU methods reproduce the
  runs of 2026-11-19 with pose difference 0.
- **Cause of the last-bit differences (agent, not recomputed):** fused multiply-add in the GPU's vote3d module;
  with `--fmad=false` no fit and no frame differs. The GPU build default is unchanged (open decision).
- **Times are under load** (four agents): freeway at 8 threads 69.6 / 38.2 / 16.0 ms (plain C++ / ISPC / ISPC with
  stored descriptors), equal to today's bins in the same session (71.1 / 38.6 / 15.9); the vote stage takes 1.8 ms
  of it. Idle command: `scripts/cpu/cpu3d_bench_chain.sh idle`. Map RAM as on 2026-11-19 (4.61 MB per km as the
  GPU, 10.34 with stored descriptors, 2.74 with 8-byte quads).
- **Not ported to the CPU:** the variants that are not the reference (two shifted grids, lattice, rotation gate,
  6-DoF decision).

### 10.12 Corners on Glen Shields test and the freeway (2026-11-20; [corners_check.md](corners_check.md))

User's request of 2026-11-20 ("check them on Glen Shields and the freeway; I guess there they don't add a lot").
Agent "corners" (Opus); one run per cell, values of `corners_gs.toml` frozen, weight 1; the lead recomputed the
counts and the gained and lost queries from the runs `corner-*`.

- **Glen Shields test (3,827 in-map queries):** triples 3,817 to 3,818 found (+5 / -4); upright-free quads 3,739 to
  3,753 (+18 / -4). No near answer, no wrong place, 0 of 615 not-in-map queries answered, in every cell.
- **Spread of the method** (quads, objects alone, other seeds of the random stop list): 3,738 and 3,739 found,
  +7 / -8 and +10 / -10 against the frozen seed. The quad gain of +14 net is above this spread; the triples' +1 is
  inside it.
- **Freeway (16,647 queries):** triples 8,355 to 8,355 (+10 / -10), quads 7,696 to 7,696 (+4 / -4); near answers
  and wrong places unchanged (2 / 0 and 11 / 0). Corners are rare there: 6.7% of the map keyframes have one,
  4.7 corners per km of map (Glen Shields 154 per km; agent's counts).
- **Cost (agent, not recomputed):** extraction 0.5 to 0.6 s per scan on one thread on the quiet machine (objects
  0.22 to 0.26 s); map +0.15 to +0.22 MB per km on Glen Shields, unchanged on the freeway.
- **User's decision stands: corners are not a default.** They stay as the kind `objects_corners`.
- **New engine option** `map_select.seed` (seed of the random stop list; absent = the frozen draw; stored stop
  lists reproduced tuple by tuple): the tool to measure the spread of the method.

**Idle-machine timing of section 10.11** (lead, 2026-11-20 15:00, `scripts/cpu/cpu3d_bench_chain.sh idle`, tables by
`scripts/study/cpu3d_tables.py --prefix idle --max-other 0.6`; other processes used 0.2 to 0.4 cores). Upright-free
quad reference on the CPU, engine with decision, median ms at 1 / 8 / 16 threads; same answers as the GPU bench in
all 1,000 freeway and 523 Glen Shields bench queries at every thread count:

| Variant | Freeway | Glen Shields | Map MB per km (freeway) |
|---|---|---|---|
| plain C++ | 383.9 / 53.2 / 37.3 | 95.8 / 13.4 / 9.5 | 4.61 |
| ISPC | 187.3 / 26.1 / 22.4 | 46.2 / 6.9 / 5.5 | 4.61 |
| ISPC + stored descriptors | 60.0 / 10.8 / 9.5 | 16.3 / 3.0 / 2.5 | 10.34 |
| 8-byte quads, ISPC (8 threads) | 31.0 | 8.5 | 2.74 |
| today's bins, ISPC + stored descriptors (8 threads) | 10.9 | 3.0 | 10.34 |
| GPU `v3_quat_nb_q` / 8-byte (agent's bench) | 3.86-4.15 / 4.61 | 2.34 / 2.44 | 4.66 / 2.79 |

The upright-free bins cost no time against today's bins (10.8 against 10.9 ms at 8 threads). The vote stage takes
1.3 ms at 8 threads; the lookup (3.6 ms) and the fits (5.0 ms) are the larger stages. The 8-byte quads are slower on
the CPU (31.0 against 26.1 ms, ISPC at 8 threads) because the lookup decodes every tested quad. Working memory per
query 10.9 MB median, 36 MB largest.

### 10.13 Decisions of the user (2026-11-20, afternoon) and the work started on them

- **The 8-byte quads are the quad reference** (`v3_quat_nb_q8`; CPU `ours_cpu_v3_8`). Reason: same status as the
  16-byte quads in all 21,612 queries (section 10.11), 2.79 against 4.66 MB of map per km. The 16-byte form stays
  as a variant (it is faster on the processor: 26.1 against 31.0 ms, ISPC at 8 threads).
- **Corners stay an option, off by default** (section 10.12: they add in some places, nothing on the freeway, and
  they lose nothing).
- **Aerial demo:** the user's student gave satellite tiles of the flight area (zoom 19 and 20, 1.29 km x 1.00 km,
  `data/datasets/mars_lvig/AMtown01/maps/student_tiles/`). The tiles carry a Google watermark: local use only, no
  further download. The user approves triples for this demo, also in a scale-invariant form for the query (the
  flight height is not always known). The aerial agent works on this (second part of
  [aerial_satellite.md](aerial_satellite.md)).
- **Number formats for more than 500 km:** the agent "limits" widens the 23-bit object index of the pooled-pair and
  count keys, adds the count without the float32 loss as an option, and makes the load of the 500 km map fit the
  10 GB rule (document `docs/scale_limits.md` when it is done).

### 10.14 Number formats and host memory for more than 500 km (2026-11-20; [scale_limits.md](scale_limits.md))

Agent "limits"; the lead recomputed the counts of this section from the stored poses (identity, option on, shift
test, 500 km run). Tests: 409 passed, 1 skipped.

- **Object index:** the map-object field of the pooled-pair and count keys has 27 bits (was 23): 134 M objects, about
  12,000 km of freeway or 8,800 km of town. Query objects below 2^13. No answer changed: Glen Shields validation,
  523 of 523 with the same status for the triples, the 16-byte and 8-byte quads and the CPU engine (pose difference
  0 for the triples and the CPU, 6.4e-14 m for the GPU quads, which is their run-to-run spread).
- **Count without the float32 loss:** option `count_local`, off by default. The place-dependent arithmetic of the
  count runs in float64; only the differences to the map objects are float32. With the map moved by 250 km and
  1,000 km, all 523 queries keep their status (pose difference below 5e-10 m) for the triples, the 8-byte quads and
  the CPU. Without the option the same shift changes 0 to 2 statuses of 523 and moves poses by up to 6.9 cm.
  Against the stored references with the option on: Glen Shields validation and test, same status in all queries
  (391 / 3,817 triples, 378 / 3,739 quads); freeway quads 16,647 of 16,647 (7,696 found); freeway triples one query
  goes from found to refused (8,355 to 8,354; rival count 13 to 14 against a top count of 39, ratio rule). Cost
  (agent, under load): +28% on the count kernel, about 3 microseconds per query on the GPU; 12 bytes less per map
  object.
- **Map load:** the 500.7 km distractor map now loads: host RAM peak 2.56 GB (was killed at 10.9 GB), GPU load peak
  5.7 GB; union build 1.31 GB (was 8.3 GB). GPU map 2.27 MB per km (8-byte quads), 3.77 (16-byte).
- **The 500 km run** (8-byte quads, the sample of 2,060 queries): found 1,017 (65 km: 1,264; 249 km: 1,041), no
  answer in a copy, 2 near, 2 wrong place. The 2 wrong answers are the 2 of the 65 km joint map (section 10.10).
  Median 732,500 candidates; 196 queries at the cap of 4 M, all Venman; 36 ms median (under load). The 16-byte quads
  give the same counts. With `count_local`: 1,018.
- **Open:** the 8-byte quads stop at 2^25 objects (33.5 M, about 3,000 km of freeway). Shorter offsets (12 bits,
  28-bit anchor) move 2.7% (freeway) to 12.2% (Glen Shields) of the quads into the side table (+0.1 to +0.8 MB per
  km); the agent proposes to choose the layout per map. Not built. The triples were not run at 500 km. The GPU load
  peak grows with the map (14 GB at about 1,250 km of quads). Recall falls with the map size; that is the method,
  not the number format.
- **Decision for the user:** make `count_local` the default (new reference runs: one freeway triple answer less).

### 10.15 Decisions of the user (2026-11-21) and the work started on them

- **`count_local` is the default** ("it seems to work just as well and better"). New reference runs with the
  defaults (run ids `ref2-*`) by the agent "limits".
- **Quad layout per map:** the 8-byte form below 2^25 objects; above it a wider anchor or the 16-byte form (the user
  accepts the 16-byte form for big maps).
- **GPU peak during the map load:** explain it and remove it (agent "limits").
- **Aerial demo:** the landmarks are the key. The agent studies corner detectors, semantic masks, line features and
  tree tops for what is found again between drone and satellite images. The metric CUDA triples are the aerial
  reference.
- **Tiles of the surroundings:** the user allowed the download for private use. The lead runs it
  (`scripts/aerial/fetch_tiles.py`, zoom 19, 50 km x 50 km = 731,025 tiles, rings outwards from the flight area,
  6 requests per second, it stops on refusals; same source as the student's tiles). The tiles stay on this machine.

### 10.16 New reference runs, quad form per map, map load without the GPU peak (2026-11-21; [scale_limits.md](scale_limits.md) section 10)

Agent "limits", second part; the lead recomputed the counts from the stored poses. Tests: 417 passed, 1 skipped.

- **`count_local` is on by default** (GPU methods and CPU engine). The old count stays as an option and still
  reproduces the stored old runs (523 of 523 on Glen Shields validation).
- **New reference runs** (run ids `ref2-gpu-*`, `ref2-cpu-*`; found of all queries of the split):

  | Method | Glen Shields validation (523) | Glen Shields test (4,442) | Freeway (16,647) |
  |---|---|---|---|
  | Triples `ours_gpu_tri_comb` | 391 | 3,817 | 8,354 (2 near) |
  | Quads `v3_quat_nb_q8` (reference), `v3_quat_nb_q`, CPU `ours_cpu_v3_8`, `ours_cpu_v3` | 378 | 3,739 | 7,696 (11 near) |

  No wrong place in any run; no answer to a not-in-map query on Glen Shields. The four quad methods have the same
  status in every query. Against the old references: one freeway triple query less (8,355 to 8,354), nothing else.
- **Joint map `all5bu`** with the 8-byte quads and the triples (run `ref2-cross-all5bu`): same status as the stored
  `cross-joint-all5bu` in 23,670 of 23,670 queries (quads) and 23,669 of 23,670 (triples: one freeway query more,
  12,641 to 12,642 found). The 2 wrong answers of section 10.10 stay.
- **Quad form per map:** 8 bytes below 2^25 objects, the 16-byte form above (+1.5 MB per km; same answers).
- **Map load:** the lookup order is computed once and stored in a layout file next to the engine cache
  (1.8-5.8 MB of disk per km). Later loads copy it to the GPU: the 500 km map peaks at 1,292 MB with 1,062 MB
  resident (was 5,661 MB), same answers in all 2,060 sample queries. The agent's estimate: a 14 GB GPU is full at
  about 3,900 km of quads or 2,350 km of triples.
- **Triples:** the per-query table over all map objects is a hash table now (same answers; working memory per
  query 18-92 MB, was 94-106 MB, agent's measurement).
- **Open:** the first load of a map builds the layout file on the host (38 bytes per tuple of RAM: 10 GB at about
  1,250 km of quads); the triples were not run at 500 km; the aerial glue (`aerial/tri_gpu.py`) keeps the old count
  (map of 50 km at most: 2 mm steps; the frozen aerial runs are unchanged by this merge, 204 of 204 twice).

### 10.17 Decisions of the user (2026-11-23): reliable recognition in the 2,460 km2 satellite map is the next main goal

- **Goal:** "To localize reliably within these 2,500 square kilometers." Run time is not the goal here ("have the
  GPU churn for maybe seconds"). The work is exploratory, on the branch `satellite-recog` (from `boreas-eval`).
- **Candidates:** the cap goes; all candidates are fitted and voted in pieces, so that neither the candidates nor
  the map are in memory as one block. Agent "pieces" (`data/work/demos/_status/brief_pieces.md`): map in square
  pieces, the engine per piece, one global decision; oracle count, 625 and 2,460 km2 on tune.
- **Key points:** better landmarks than Harris corners, object detection, the line direction as an attribute
  ("Try it"). Agent "features" (`brief_features.md`): direction attribute as candidate filter and in the count,
  learned detectors, object corners.
- **Limits of change:** "The idea of counting votes with hash lookups should remain, but you can alter
  significantly." One method for LiDAR and images: after a change in the engine, Glen Shields validation must give
  the same answers with the option off.
- **Image check:** an image comparison (edge overlap, a dense matcher) may check the best hypotheses of the
  geometric vote; it is reported as a separate variant next to the geometry-only result (pop-up answer).
- **Commits:** the user is the only author. No co-author line and no session link in any commit message. The
  messages of all 317 local commits and of the 2 unpushed OKVIS submodule commits were rewritten on 2026-11-23 (all
  hashes changed; hashes quoted in the documents were updated; backup bundles and the hash map are in
  `data/work/backup/pre_rewrite_2026-11-23/`).
- **Plots for the user:** plain (one title, axis labels, legend), no text in the figure.
- State of the data: download complete (731,025 zoom-19 tiles, 9.7 GB); the largest complete landmark map is the
  +-24.8 km box (2,460 km2, 11.8 million Harris landmarks). Rules of the night: `agent_rules_v4.md`.

### 10.18 Night of 2026-11-23 to 2026-11-24: recognition in the 2,460 km2 satellite map (branch `satellite-recog`)

Three agents (documents [sat_pieces.md](sat_pieces.md), [sat_features.md](sat_features.md),
[sat_imgcheck.md](sat_imgcheck.md)); the lead recomputed the found, near, wrong-place and control counts below from the
per-query files (`data/work/demos/aerial/results/{ft,pc,ic}-*.csv`). Found = within 10 m and 5 deg; wrong place =
beyond 50 m. Tune part 204 queries, report part 203 queries (no common frame; the report half of the flight has far
fewer buildings).

**Method at the end of the night.**
1. Landmarks: Harris corners at 0.5 m, 5,000 per km2 (11.8 million in the map), each with an edge direction modulo
   90 deg (structure tensor, 4 m window). Learned detectors, mixed landmark types, a local selection rule and a
   second attribute (polarity, strength, second direction) were measured and are worse.
2. Triples of 8 neighbours, lookup with a tolerance of 2 m, in 100 map pieces of 5 km x 5 km with 200 m overlap:
   every candidate of every piece is looked up (976 million per query at 2,460 km2).
3. Direction test of the candidates (the three direction differences must agree with one rotation within 10 deg):
   3-4% pass (36 million), these are fitted and voted. Options, off by default; LiDAR identity on Glen Shields
   validation: 523 of 523 same status for both reference methods (recomputed by the lead).
4. 512 vote bins per piece are verified by the count with direction on a denser corner set (12,000 per km2, count
   only); the best 100 or 300 groups over all pieces go on. Strips of 7 images use 4,096 query triples.
5. Decision: geometry only (today's rule: ratio 1.5 and bound), or an image check of the best hypotheses: gradient
   correlation of the drone image against the satellite crop at the hypothesis pose, one threshold from the tail of
   the wrong scores at 100 km2 on tune (single 5.057, strips 4.813), frozen before the larger maps. Option: a RoMa
   v2 stage on the accepted hypothesis (more than 16 matches that agree with the pose).

**Report part, first variant, one run** (lists ordered by the count, tolerance 2 m; found; wrong place 0 and control acceptances 0 in every cell; control
= the map without the flight area):

| Query, decision | 100 km2 | 625 km2 | 2,460 km2 |
|---|---|---|---|
| single images, method of 2026-11-21 | 9 | 1 | not run |
| single images, geometry only (8 bins per piece) | 51 | 32 | 20 |
| single images, image check, best 100 / 300 | 94 / 94 | 88 / 92 | 93 / 97 |
| strips of 7, geometry only | 61 | 29 | 20 |
| strips of 7, image check, best 100 / 300 | 113 / 113 | 112 / 116 | 107 / 113 |

With the RoMa stage (agent's count, best 300): single images 89 / 87 / 92, strips 107 / 110 / 107 at 100 / 625 / 2,460 km2.

**Report part, second variant, one run** (declared at 03:40 on 2026-11-24 before any of its report numbers, chosen on
tune: the hypothesis list is ordered by the binomial tail of the count at the place of each group
(`scripts/aerial/pc_order.py`); single images use a lookup tolerance of 2.5 m; strips are unchanged except for the
order. Thresholds of the image check unchanged. Headline list length 300. Found; wrong place / control acceptances):

| Query, decision | 100 km2 | 625 km2 | 2,460 km2 |
|---|---|---|---|
| single images, geometry only (8 bins per piece) | 47; 0 / 0 | 28; 0 / 0 | 21; 0 / 0 |
| single images, image check, best 100 | 102; 0 / 0 | 101; 0 / 0 | 94; 0 / 0 |
| single images, image check, best 300 | 102; 0 / 0 | 105; 0 / 0 | 99; 0 / 0 |
| single images, image check, best 1,000 | 102; 1 / 0 | 111; 0 / 0 | 107; 0 / 0 |
| strips of 7, image check, best 100 | 113; 0 / 0 | 107; 0 / 0 | 93; 0 / 0 |
| strips of 7, image check, best 300 | 113; 0 / 0 | 113; 0 / 1 | 104; 0 / 0 |
| strips of 7, image check, best 1,000 | 114; 0 / 0 | 120; 0 / 1 | 113; 1 / 1 |

- Single images gain at every size against the first variant at 300 (102 / 105 / 99 against 94 / 92 / 97). Strips do
  not (113 / 113 / 104 against 113 / 116 / 113): at 2,460 km2 fewer true hypotheses are in the first 300 of the
  tail-ordered list (108 against 117).
- The acceptances at a wrong place (all recomputed by the lead; each is 0.01 to 0.20 above the threshold, each has
  0 RoMa matches that agree with the pose, so the RoMa stage refuses it): single images at 100 km2, best 1,000:
  frame 8891, a place 5.0 km away, score 5.234 against 5.057; strips at 625 km2, best 300 and 1,000, control only:
  frame 8216, 12.9 km away, 5.014 against 4.813; strips at 2,460 km2, best 1,000, in the map and in the control:
  frame 3491, 16.6 km away, 4.824 against 4.813. The thresholds were set for lists of 100 (one false acceptance in
  1,000 queries expected); longer lists need the threshold of their length (tail formula: single 5.344 / 5.658,
  strips 5.065 / 5.34 for 300 / 1,000), which refuses all three. That rule was not declared, so it is not a result.
- With the RoMa stage (more than 16 agreeing matches; found at 100 / 300 / 1,000; 0 wrong place and 0 control
  acceptances in every cell): single images 95 / 95 / 95, 96 / 100 / 104 and 89 / 94 / 102 at 100, 625 and
  2,460 km2; strips 107 / 107 / 107, 103 / 107 / 114 and 90 / 99 / 107. RoMa alone is not a safe rule: two control
  look-alikes that the gradient rule refuses reach 17 and 18 agreeing matches.

**Tune part** (204 queries; found, 0 wrong place in every row):

| Single images | 1.27 km2 | 25 km2 | 100 km2 | 625 km2 | 2,460 km2 |
|---|---|---|---|---|---|
| Harris, cap 4 M (2026-11-21) | 77 | 61 | 20 | 0 | not run |
| cap 64 M | 77 | 65 | 56 | 25 | not run |
| + direction | 98 | 91 | 89 | 72 | 41 (pieces) |
| + dense count | 113 | 105 | 102 | 78 | 55 (pieces) |
| + image check, best 100 / 300 | | | 162 (first pass) | 154 / 162 | 140 / 151 (first pass 143 / 148) |

Strips of 7 with the image check: 143 at 100 km2 (first pass), 162 / 168 at 625 km2, 135 / 138 at 2,460 km2 (first
pass; the second pass on tune was dropped for time).

Tune look-ahead at 2,460 km2, single images, image check with the frozen threshold (found at best 100 / 300 / 1,000;
this chose the second variant): tolerance 2.5 m, count order 142 / 152 / 160 (1 control acceptance at 1,000);
tolerance 2.5 m, tail order 156 / 164 / 172 (0 wrong place, 0 control); tolerance 2 m, tail order 152 / 162 / 168 with
the first wrong place of the gradient rule on tune (frame 12141, a place 23.3 km away, score 5.138 against 5.057;
the RoMa stage refuses it) and 1 control acceptance.

**What limits it now.**
- The hypothesis list: the image check accepts the queries whose true place is in the list and nothing else. At
  2,460 km2 on tune the vote loses 31 of 204 single images (the true vote bin is not among the 512 verified bins of
  any piece) and the count ordering 27-30.
- The landmarks: the lost queries have a third of the corners found again (funnel of the features agent: of 1,024
  query triples a median of 64.5 have all corners found again for the winners, 18 for the losers; the map pool,
  the stop list, the lookup tolerance and the direction test then leave 16 and 2).
- A lookup tolerance of 2.5 m for single images gains on tune and on the report part (second variant). 3 m for
  strips gained at 25 and 100 km2 on tune but not at 625 km2; closed.
- The image check with one threshold is safe for lists of 100 on the report part (0 wrong place, 0 control
  acceptances in all 12 cells of both variants). For lists of 300 and 1,000 it gave 1 control acceptance and 2
  wrong places in the second variant; the threshold must grow with the list length, or the RoMa stage must follow.
- Geometry-only decision: today's rule is safe on the report part (0 wrong place, 0 control answers) but accepts
  few. The bound's local term has no factor for the number of places; with that factor (option
  `nfa_local_ref_fits`, off by default) and a threshold from the 100 km2 tune control it held on tune but NOT on
  the report part (single images at 100 km2: 70 found, 8 wrong places, 6 control answers; agent's count). Open.
- On the report part the strip hypotheses are less exact (12% more than 4 m off against 1% on tune); the image
  check searches 3 m, so 15 true hypotheses at 100 km2 are not accepted. A wider second look is a candidate; tune
  cannot show its gain.

**Cost** (under load): lookup, vote and count 5.6 s per query at 2,460 km2 (1.35 s at 625 km2), 0.37 GB of GPU
memory per piece job, 2.2 GB of host memory; image check on the GPU 3.0-3.6 ms per hypothesis (1 s for 300),
4.25 GB; map 0.88 MB per km2 for the landmarks, plus 1.4 MB per km2 for the dense count set and 3.9 MB per km2
of tiles for the image check.

**Closed ideas of the lead:** weighted votes (worse on all 408 queries), the local selection rule (found again
0.26 against 0.48), "the number of tests is per piece" (wrong: it is the local term).
Plots: `data/work/demos/aerial/fig/night/night_*.png` (`scripts/aerial/night_plots.py`, `night_example.py`).

### 10.19 Decisions of the user (2026-11-24): hash dimensionality and hash levels on the satellite map

The user: "I feel like at this point we are suffering hash collisions ... I suggest using this large-scale demo also
as an ablation on the hash dimensionality." Signed-off plan (2026-11-24, evening):

- **Part A, one hash:** tuples of 2 to 5 points with 0 to k corner directions in the key, so that the number of
  descriptor numbers changes without the number of points (2D, known scale: 2k - 3 numbers plus one per direction;
  4 numbers in three ways: 3 points + 1 direction difference, 4 points without scale, 4 points with one number
  dropped). Common axis: the measured bits of a hash (-log2 of the chance match probability). The trade-off: share of
  true tuples kept against candidates.
- **Direction in the lookup key** (the user: "Maybe we can put this into the hash too"): built in any case.
- **Part B, hash of hashes** (the user's idea): a level-1 triple becomes an object (centroid, shape, orientation),
  level 2 is the tuple builder run on these objects; levels up to 4 are counted, level 2 is built in the engine in
  any case, and it is tested on the LiDAR references and the cross-dataset map for candidates and run time.
- **Unknown flight height:** scale-free variants are run in the engine, not only counted.
- **Objects:** found-again tests of road junctions with arm directions and of land-cover boundary junctions.
- No run on the report part this night; the user decides in the morning whether the winner gets one.
- Five Opus agents: "dims" (statistics, `docs/sat_dims.md`), "key" (`docs/sat_key.md`), "tuples"
  (`docs/sat_tuples.md`), "levels" (`docs/sat_levels.md`), "objects" (`docs/sat_objects.md`). Rules and briefs:
  `data/work/demos/_status/agent_rules_v5.md`, `brief_{dims,key,tuples,levels,objects}.md`.
- The lead's expectation, written before any number: the sweet spot is at 3 points with directions or at pairs with
  directions, not at 4 or 5 points and not at level 2 (the lost queries have 2 true triples; they lack true tuples
  more than selectivity); level 2 may be the faster path for the queries it covers.

### 10.20 Night of 2026-11-24 to 2026-11-25: hash dimensionality, hash levels, objects (branch `satellite-recog`)

**Correction of 2026-11-25:** every number of this section that uses the pair list at 2,460 km2 (pairs alone, the merged
lists, the pair row of the tuple-order ablation, their controls) was measured with a defect that left 33 of the 100
pieces without pair candidates. The corrected numbers are in section 10.21 (amendment); the triple numbers stand.

Five agents (documents [sat_dims.md](sat_dims.md), [sat_key.md](sat_key.md), [sat_tuples.md](sat_tuples.md),
[sat_levels.md](sat_levels.md), [sat_objects.md](sat_objects.md)). Tune part only (204 queries, single images unless
named); no run on the report part. The lead recomputed the found, wrong-place, control and list counts below from the
per-query files; statistics ("model", "oracle") are the agents' and are named so. Found = within 10 m and 5 deg;
wrong place = beyond 50 m. No run of the night gave a wrong place by the geometry rule or by the image check.

**Result at 2,460 km2** (image check with the threshold frozen on 2026-11-23, lists in tail order; found at the best
100 / 300 hypotheses; 0 wrong place and 0 control acceptances in every row; at most 1 near answer per row: frame
12891, right place, heading error 7-8 deg):

| List | True place in the best 100 / 300 | Found, image check | Voting candidates per query |
|---|---|---|---|
| triples, setting of 2026-11-24 (reference) | 158 / 166 | 156 / 164 | 71 M |
| triples, 12 query neighbours, 4,096 query triples, map unchanged ("t12q4k") | 172 / 179 | 171 / 178 | 146 M |
| pairs with 2 directions in the key | 173 / 177 | 170 / 173 | 160 M |
| pairs + reference triples, lists merged by rank | 179 / 185 | 177 / 183 | 238 M |
| pairs + t12q4k triples, lists merged by rank | 183 / 189 | 182 / 188 | 304 M |
| the same two lists merged by tail score | 176 / 182 | 175 / 181 | 304 M |
| pairs + reference triples merged by tail score (agent's count) | 168 / 178 | 166 / 176 | 238 M |

At 625 km2 the same five lists give 172 / 174, 185 / 185, 173 / 173, 183 / 186 and 189 / 190 found (one control
acceptance for the pairs alone at 300). The merge by rank (alternate the two lists, drop a hypothesis within 5 m and
5 deg of an earlier one) was chosen on the tune part with the oracle coverage. Geometry only (today's rule, 8 bins)
at 2,460 km2: 54 found for the reference and for t12q4k.

**Strips of 7 images at 2,460 km2** (tune, 204 queries, strip threshold 4.813 frozen on 2026-11-23, tail order; found
at the best 100 / 300; 0 wrong place, 0 control acceptances, 1 near answer (frame 12891) in every row; the first
pass of 2026-11-23 without the dense count gave 135 / 138):

| List | True place in the best 100 / 300 | Found, image check | Voting candidates per strip |
|---|---|---|---|
| triples, 4,096 query triples, 2 m (setting of 2026-11-24, new layout) | 149 / 158 | 149 / 158 | 109 M |
| pairs with 2 directions (408 pairs per strip, no cap) | 167 / 174 | 166 / 172 | 279 M |
| pairs + those triples, merged by rank | 171 / 179 | 170 / 177 | 393 M |
| triples, 12 query neighbours (4,952 per strip, no cap needed) | 178 / 184 | 178 / 184 | 181 M |
| pairs + 12-neighbour triples, merged by rank | 186 / 192 | 186 / 191 | 469 M |

Today's geometry rule alone: 42, 53 and 60 found for the three single forms. Engine time per strip 8.3-10.6 s for a
single form (agent's value, GPU free of other agents, not the idle-machine protocol).

**The ablation over one hash** (the user's question: where is the sweet spot).
- Engine, same 102 tune queries at 2,460 km2, true place in the best 100 / 300 (tail order), voting candidates per
  query: 2 points + 2 directions 87 / 89, 160 M; 3 points + 3 directions 80 / 85, 71 M; 4 points + 4 directions
  without the query cap 70 / 75, 10.5 M. At 100 km2 (204): 170, 175, 150 in the best 300; 4 points with the query
  cap 124; 4 points without directions 79; 5 points: 0 true tuples per query (oracle), not run at scale.
- Model of the "dims" agent (verified true bins of 204 at 2,460 km2; validated on the reference: 175 predicted, 181
  measured; resolution about 8 queries): 3 points 145; + 1 direction difference (4 numbers) 152; + 2 differences
  148; + 3 directions (10.9 bits) 173-175; 4 points 102; 4 points + 4 directions 123 with the cap, 139-147 without;
  5 points 55-61. The model was wrong for the pairs (163 predicted, 178 measured at 625 km2) and its reason for the
  4-point loss (chance bins of 17-28 votes) is not seen in the engine (512th bin: 4 votes): the weak queries have
  too few true votes.
- The query cap "1,024 tuples, largest span first" removes the 4-point tuples that the map rebuilds (true-bin votes
  7 with the cap, 26 without). It costs the triples nothing.
- Construction of the triple (model): the optimum is broad at 2.5-3 m and 10-15 deg; map take 12 or 16 and take 12
  on both sides give no gain at 512 verified bins (engine at 100 km2: 176 against 175); 2,048 verified bins give no
  gain in the lists of 100 and 300 (engine, 625 km2: 182 / 189 against 186 / 187); a vote that counts distinct
  corners (lead's idea) gives no gain for the triples (167 against 175).
- What gains: more QUERY triples from 12 query neighbours (map unchanged), pairs as a second form (they cover other
  queries: either list 95 of 102 at 2,460 km2), and one vote for both forms gains less than the merged lists (100
  km2: 184 against 188).

**Direction in the lookup key** ("key" agent). Lossless form (bound on the angle of AB): the same per-query arrays as
the test after the lookup in 204 / 204 queries at 100, 625 and 2,460 km2 (the lead checked 625 km2). Enumerated
candidates per query 1,856 M -> 334 M at 2,460 km2. The time gain comes from the layout (stored descriptors and
sub-cells, existing options) with the key in the sub-cells: lookup per piece 105 -> 7 ms, one query through all 100
pieces 20.5 -> 12 s (reference) and 28 -> 14 s (t12q4k), measured with another agent's jobs on the GPU; verification
and counts are now 10 of the 12 s. GPU map 2.5-2.9 MB per km2 against 0.9-1.05.
**On the idle machine** (lead, 2026-11-25 03:37, exclusive GPU lock, 3 tune queries, the faster of 2 runs,
`scripts/aerial/ky_onequery.py`, file `data/work/demos/aerial/diag/lead_onequery_idle_h24800.txt`): one query through
all 100 pieces of the 2,460 km2 map takes 6.3-7.8 s with the layout of 2026-11-24 (vote stage 4.5-5.9 s), 2.1-2.4 s
with the new layout and key (vote stage 0.4-0.6 s, verification 0.7-0.8 s, choose 0.13 s), and 2.7-3.0 s for t12q4k
with the new layout. Loading the 100 pieces: 548 s for the stop lists and chance tables (not cached), 22-26 s for the
layouts.

**Unknown flight height** (scale factor unknown in 0.5-2; scale-free triple with 3 directions): 100 km2: 143 in the
best 300 (known height 175), found by today's rule 85 (107); 625 km2: 146 (176), found 66 (73); fitted scale 0.98 of
the true one (quartiles 0.96-1.00); 0 wrong place, 0 control answers; 37.7 s per query at 625 km2 under load. 2,460 km2
(every 4th query, 51): 36 / 37 in the best 100 / 300 against 38 / 42 with the known height on the same queries, found
11 against 12, 86 M voting candidates against 71 M.
**Scale offset:** with the truth, the count at the true pose is largest at 0.97 times the rangefinder scale; the best
factor differs by flight segment (0.950 for frames 2000-4000, 1.011 for 10000-12000). Constant 0.97 at 625 km2: lists
179 / 184 against 174 / 176, first place 129 against 108, today's rule 68 against 73. At 2,460 km2 with t12q4k (every 2nd
query, 102): lists 87 / 92 against 87 / 91, image check 87 / 92 found, today's rule 26 against 32: no gain; the
constant is closed, the offset by flight segment is open.

**Hash of hashes** ("levels" agent; level-1 triples as objects with centroid, shape and orientation).
- Satellite map: level 2 as triples of objects finds 0-2 of 204 alone at 100, 625 and 2,460 km2; with the level-1
  fallback the result equals level 1 (106 / 73 / 54 by today's rule) at 3-7 times the time. Pairs of objects at
  100 km2: 64-88 found alone (level 1 on the same pieces 75) at 11 times the voting candidates and 5 times the map.
  Oracle: at most 14-74 (triples of objects) and 119-151 (pairs) of 204 queries have a true level-2 tuple; level 1:
  202. Levels 3 and 4 were counted only (upper bounds 62-108 and 43-81 queries with dense objects, 0 with sparse).
- LiDAR, Glen Shields validation (523): reference 391 found; level 2 alone 274-339; level 2 first with fallback
  389-394; 0 wrong place. Cross-dataset sample (1,343 queries of the 65 km joint map): reference 779 found, 1 near;
  triples of objects first with fallback 793-796 found, 7-10 near; pairs first with fallback 796, 4 near; 0 wrong.
  The gain is the decision: in 20 of 21 gained queries the reference's top group is the true place and fails only
  the ratio rule; level 2 has fewer chance rivals. **Object check** (level 1 unchanged; a group refused only by the
  ratio rule is accepted if its count of matched objects passes the same ratio; no level-2 lookup): 394 on Glen
  Shields validation (+3, 0 lost), 791 on the cross sample (+12, 0 lost, 0 wrong); over 7,116 queries of leave-one-
  out maps it examined 25 wrong candidates and accepted 0 (thinnest ratio 8 / 3). Its design followed the gained
  queries, so these numbers are not held out; values frozen at 01:30 on 2026-11-25. Level 2 is slower than level 1
  everywhere (lookup scan 19-370 times the level-1 entries; 0.5 m key tolerance cuts it 7 times).

**Objects** ("objects" agent; found again at 3 m against a uniform chance share; Harris corners 0.48 / 0.115): road
junctions 0.02-0.15; road centre-line points 0.58 / 0.03 but they slide along the road (engine on the flight area:
112 with them in the count, 69 mixed into the triples, against 120); land-cover junctions 0.03-0.05; vegetation
patches 0.10; building patches 0.41 / 0.007 (engine 109-112); class-free segment junctions 0.004-0.03. A road-mask
score of the hypotheses separates no query that the gradient score does not. No object type beats the corners.

**Closed ideas of the lead:** pairs lose on large maps (wrong: they gain), the vote by distinct corners, the merge by
tail score at 2,460 km2, take 12 on both sides. **Plots:** `data/work/demos/aerial/fig/night2/`
(`scripts/aerial/night2_plots.py`, and the agents' `dims_*`, `tuples_*`, `levels_*`, `objects_*`).

### 10.21 Decisions of the user (2026-11-25) and the declared held-out runs

The user (2026-11-25, morning): "For 1 and 2, yes, do these held out runs. Yes, to the new layout and direction key."
Also: example figures in the plain style (the hash idea; the satellite version with the vote, the map and the best
hash with the edge directions).

**Declared before any number of the report part exists (one run per variant, no choice on these runs):**

- **Satellite, variant 3** (report part, 203 queries, 2,460 km2, 100 pieces of 5 km with 200 m overlap, 512 bins per
  piece, dense count set, new layout and direction key). Two lists per query, each in tail order: pairs with 2
  directions in the key (`k2-rel01-key`), and triples with 12 query neighbours (single images:
  `configs/aerial/ky/c64_h25_f10n10_kbL_t12q4k.toml`; strips of 7: `configs/aerial/tk/c64_q8k_t12_f10n10_kbL.toml`).
  The lists are merged by rank (`tk_merge_lists.py --mode rank`). Decision: the image check with the frozen thresholds
  (5.057 single images, 4.813 strips) on the best 300 hypotheses; the best 100 are reported from the same lists. The
  not-in-map control is the same run without the flight pieces. By-products of the same runs, reported next to it:
  each list alone, the geometry-only rule, the RoMa variant.
- **LiDAR, object check** (`engine.extra.levels`, `mode = "objcheck"`, values as frozen on 2026-11-25 01:30): Glen
  Shields test and the freeway, each on its own map, next to the reference `ours_gpu_tri_comb` of the same setup.

**Expectation of the lead (written before the runs).** The report part is harder than the tune part: variant 2 found
164 of 204 on tune and 99 of 203 on the report part (strips 158 and 104). If the gain of the night carries over in
proportion, the merged list finds about 120 single images (range 110-135) and about 135 strips (range 120-150), with
0 wrong place and 0 control acceptances. The object check gains 0-2 queries per LiDAR split and loses none (its
design followed queries of the cross sample; Glen Shields test had no gained query there).

**New layout and direction key** are from now on the standard of the satellite map pieces (configs with the suffix
`kbL`; same answers as the old layout in all 204 tune queries at 100, 625 and 2,460 km2, query 3 times faster).
Standard configs: `configs/aerial/standard/single.toml` and `strips.toml` (the triple list of variant 3).

**Example figures in the plain style** (one heading, axis labels, a legend; 2026-11-25):
- the hash idea on a small generated 2D example, with the descriptor of `core/triples.py`
  (`scripts/viz/hash_idea.py`; `data/work/demos/_viz/hash_idea/hash_1_scene.png` to `hash_7_count.png`: scene, triples
  of an anchor, hash of a triple, lookup, candidates, vote, count);
- the satellite version for one tune query that is found at 2,460 km2 (`scripts/aerial/example_figs.py`, frame 12566,
  stored results of the tune run with 12 query neighbours; `data/work/demos/aerial/fig/example/sat_1_map.png` to
  `sat_7_answer.png`: map and pieces, corners with edge directions, the triple with 3 directions and the pair with 2
  directions in the drone image and in the map, the verified vote bins of all 100 pieces, their votes and counts, the
  answer on the dense count set). The figures 2, 3, 4 and 7 show tiles and drone images and stay on the machine.

### 10.22 Results of 2026-11-25: held-out runs, the pair defect, geometry only

**LiDAR, held-out run of the frozen object check** ([sat_levels.md](sat_levels.md) section 5c; runs `lv-ho-gs-test`,
`lv-ho-fw`; counts recomputed by the lead from the per-query files; found = 2 m and 5 deg, wrong place = beyond 15 m):

| Split, own map, all queries | Reference found / near / wrong | Object check found / near / wrong | Gained | Lost |
|---|---|---|---|---|
| Glen Shields test (4,442) | 3,817 / 0 / 0 | 3,822 / 0 / 0 | 5 | 0 |
| Freeway (16,647) | 8,354 / 2 / 0 | 8,500 / 6 / 0 | 146 | 0 |

The reference rows equal `ref2-gpu-gs-test` and `ref2-gpu-fw` in all queries. The 4 new near answers of the freeway are
within 0.06-0.28 m in the plane and 2.1-4.0 m off in height. Agent's counts: 445 groups examined on the freeway, 150
accepted; 16 examined groups are not at the true place, their largest object ratio is 2.0 (threshold 3). The lead's
expectation (0-2 gained per split) was wrong for the freeway. A minimum number of matched objects (5, 8, 10) would
refuse 0, 2 and 7 found answers and no other: not needed on these splits.

**Satellite, held-out run of variant 3** (report part, 203 queries, 2,460 km2, one run per list and query type, pair
key fixed; agent "report3", [sat_report3.md](sat_report3.md); counts recomputed by the lead from the per-query files;
all files hold the 203 report frames and no tune frame; every one of the 100 pieces has candidates in all four runs).
Image check with the frozen thresholds, found at the best 100 / 300; 0 wrong place, 0 near and 0 control acceptances
in every cell:

| List | Single images: true in list | Single images: found | Strips of 7: true in list | Strips of 7: found |
|---|---|---|---|---|
| triples, 12 query neighbours | 102 / 107 | 101 / 106 | 101 / 117 | 100 / 115 |
| pairs + 2 directions | 95 / 98 | 95 / 97 | 107 / 114 | 105 / 110 |
| **rank merge (declared variant 3)** | 104 / 109 | **103 / 108** | 106 / 117 | **104 / 113** |
| variant 2 of 2026-11-23 | 94 / 100 | 94 / 99 | 94 / 108 | 93 / 104 |

Geometry-only rule of the engine (8 bins) on the report part: 25 single images and 34 strips with the triples, 21 and
40 with the pairs; 0 wrong, 0 control answers. Agent's numbers: with the RoMa stage 98 / 103 single and 101 / 110
strips for the merged list; voting candidates per query 89 M (triples), 197 M (pairs), 298 M (merged), strips 177 M,
377 M, 538 M. Reading: variant 3 gains 9 queries over variant 2 for both query types (tune: 21 and 29). The pairs
add 2 single images and lose 2 strips against the triples alone, for more than 3 times the candidates: on held-out
data the second list is not worth its cost. The lead's expectation (about 120 single images, range 110-135; about 135
strips, range 120-150) was too high for both. The report part stays much harder than the tune part: the true place
is among the best 300 for 109 of 203 single images (tune: 186 of 204); the list is the limit there, not the decision.

**Geometry only at 2,460 km2** (user question of 2026-11-25: a map of hashes without images; tune part, 204 queries,
stored runs of the triples with 12 query neighbours, 0 wrong place and 0 control answers in every row):

| | Single images | Strips of 7 |
|---|---|---|
| true place among the best 300 hypotheses | 179 | 184 |
| true place is the first hypothesis (tail order) | 97 | 75 |
| found by the engine's rule, 8 bins per piece | 54 | 60 |
| found by the engine's rule, 512 bins per piece | 16 | 18 |
| found with the image check of the best 300 | 178 | 184 |

Two simple rules on the list score (the score of the first hypothesis; its margin to the best other place; threshold
from one half for 0 wrong, counted on the other half) find 0-7 and are not safe. Storage for 2,460 km2: tiles of zoom
19 9.7 GB; stored triples of the 100 pieces 7.0 GB; the corners with directions 0.3 GB (the triples can be rebuilt
from them); dense count set about 0.5 GB in compact form (estimate). Proposed, not started: agreement of consecutive
queries with the known motion; a second geometric check of the best 300 (dense corners, line segments); a compact
edge layer in place of the tiles.

**Defect of the pair list** (found by the agent "report3" before the report-part run): a corner without a direction
gives a NaN key number, and the key grid of the whole piece then returns no candidate. 33 of the 100 pieces at
2,460 km2 (1 of 25 at 625 km2) gave 0 pair candidates in all tune runs of the night of 2026-11-24; the flight pieces
are not among them. All tune numbers of 10.20 that use the pair list at 2,460 km2 were measured with pairs that
searched 67 of 100 pieces. The fix (tuples with such a corner are left out) and the tune rerun come before any pair
run on the report part.

**Decision of the user (2026-11-25, later):** test the agreement of consecutive queries ("a bit longer scale" than the
strips) and a second geometric check of the best 300; the compact edge layer is a backup only if both fail; report
on the two first, then the user decides. Started: agents "seq" (`docs/sat_seq.md`, brief
`data/work/demos/_status/brief_seq.md`) and "geo2" (`docs/sat_geo2.md`, `brief_geo2.md`), tune part only, triple
lists only, no image and no tile in the check.

**Amendment to the declaration of variant 3 (2026-11-25 09:45, before any pair run on the report part; the lead has
seen no report-part number at this time).** The pair list runs with the fix of the pair key (commit `9f295e3` of the
agent "report3": a tuple with a corner that has no direction is left out of a keyed form; pieces without such a corner
give the same arrays as before in all 204 tune queries). Nothing else of the declaration changes. Tune part at
2,460 km2 with the fix, recomputed by the lead (image check, best 100 / 300, found; 0 wrong place in every cell):

| List | Single images, before the fix | Single images, fixed | Strips of 7, before the fix | Strips of 7, fixed |
|---|---|---|---|---|
| triples, 12 query neighbours (not affected) | 171 / 178 | 171 / 178 | 178 / 184 | 178 / 184 |
| pairs + 2 directions | 170 / 173 | 164 / 171 | 166 / 172 | 165 / 170 |
| rank merge of both | 182 / 188 | 171 / 185 | 186 / 191 | 178 / 187 |

Control acceptances: 0, except 1 for the fixed pair list and the fixed merged list of the strips at 300 (frame 5716,
score 4.857 against the threshold 4.813; the RoMa stage refuses it). The gain of the merged list over the triples
alone is now 7 single images and 3 strips at 300 and 0 at 100, for 2.3 times the voting candidates (agent: 390 M
against 146 M per single image). The numbers 188 and 191 of section 10.20 are withdrawn. At 625 km2 the fixed merged
list finds 189 / 190 (before: 189 / 190).

### 10.23 A decision without images (2026-11-25; tune part only; [sat_geo2.md](sat_geo2.md), [sat_seq.md](sat_seq.md))

User question: can the map store only the corners (hashes), no images? Two tests on the stored triple lists (12 query
neighbours) at 2,460 km2, 204 tune queries; every count recomputed by the lead from the per-query files; no image,
tile or truth is read by the checks. All choices were made on the tune part; only thresholds come from the other half.

**Second geometric check** (agent "geo2"; `aerial/check2.py`): each of the best 300 hypotheses is refitted (heading,
translation, scale within 0.93-1.03) on the dense corner set and scored by a soft count in both directions (query to
map and map to query; position 0.75 m, direction 3.5 deg; chance from the local corner density and the local
direction density). True place first: 178 single images and 184 strips (list order 97 and 75; in the list 179 and
184). Decision of one view (found / near / wrong / control acceptances):

| | tail rule 1e-3 | tail rule 1e-2 | geometry rule of the engine | image check |
|---|---|---|---|---|
| single images | 139 / 0 / 0 / 0 | 159 / 0 / 0 / 0 | 54 / 0 / 0 / 0 | 178 / 1 / 0 / 0 |
| strips of 7 | 155 / 0 / 0 / 0 | 167 / 1 / 0 / 1 | 60 / 0 / 0 / 0 | 184 / 1 / 0 / 0 |

625 km2, single images: first 186, tail rule 146 / 165. ORACLE (agent): from the true pose the check passes the
1e-3 threshold in 137 / 163 of 204 queries: the limit is the evidence in the corners (refused true answers have
29-30% of their corners found again against 37-39%). 0.4 s per query on one processor thread (agent); the map side is
the dense corner set only (28.6 million corners, 686 MB as cached; about 70 KB per km2 in a compact form, estimate).

**Agreement of views** (agent "seq"; `aerial/seqcheck.py`; motion from the chained image motion, tolerance 10 m + 10%
of the distance and 5 deg):
- Neighbouring queries (10 m apart) share their chance places: on the vote lists a false pair agrees in 199 of 200
  query pairs; on the re-scored lists with only the first hypotheses the control still accepts 7 of 200 neighbour
  pairs (agent's counts). Views must not overlap.
- Vote lists of 300: three views without overlap: 46 of 61 (earlier views only), 99 of 153 (later views allowed), 0
  wrong, 0 control; two views are not safe; lists of 1,000 are not safe at 625 km2.
- Re-scored lists, first hypothesis only, two views with overlap of at most 0.1: 107 of 143 found (earlier view,
  about 35 s wait), 151 of 204 (later view allowed); strips 85 of 101 and 145 of 180; 2 and 1 near; 0 wrong, 0
  control. Lists of 300 are not safe for two views.

**Union** (one view passes the tail rule 1e-3, or two views agree; lead's count): single images 177 found of 204 with
a later view allowed (163 with earlier views only), strips 180 (171); 2 and 1 near; 0 wrong place, 0 control
acceptances. The image check finds 178 and 184. Limit of the test: the tune part is 4 blocks of 100-170 s, so a
query at the start of a block has no earlier view without overlap. Not held out.

### 10.24 Held-out run of the decision without images (declared 2026-11-25, before the run)

User decision of 2026-11-25: "go" for one run of the image-free decision of 10.23 on the report part (203 queries,
2,460 km2). It is the third use of the report part. The variant is declared here before any report-part file is read
by the new checks; nothing is chosen on the report part.

**Declared variant** (every parameter as on the tune part, 10.23):
- Lists: triples with 12 query neighbours, single images (`pc-hyp1000-r3-report-B24.8km-P5o200-t12-s0-g512-s0-ordnfa`)
  and strips of 7 (`...-t12-s7-g512-s3-ordnfa`), each with its not-in-map control (`-nim`).
- Second geometric check: `check2.DEFAULTS` (refit with scale 0.93-1.03), the best 300 hypotheses, order by the score
  of the re-scored tune lists (`score2_expr` of `pc-hyp1000-g2-tk2460-t12-s0-rts.npz`).
- Rule of one view: the first hypothesis after the check is accepted if its score passes the tail threshold 1e-3.
  The threshold is frozen from ALL 204 tune queries and their control (the larger of the two), one value for single
  images and one for strips, computed and written down before the report part is processed. (On the tune part the
  threshold of each half came from the other half.)
- Rule of two views: the first hypotheses of two report queries of the same flight block agree (image motion chain,
  10 m + 10% of the distance between the views, 5 deg) and their footprints overlap by at most 0.1; at most 40 query
  steps apart. Reported with earlier views only and with a later view allowed.
- Answer: the rule of one view, otherwise the rule of two views (the union). Found = 10 m and 5 deg, wrong place =
  beyond 50 m. Control: the same decision on the control lists; every acceptance there is false.
- The pipeline is first validated on the tune part: it must reproduce 177 / 163 (single images, later view allowed /
  earlier only) and 180 / 171 (strips) with the half-split thresholds before the report part is processed.

**Lead's expectation, written before the run:** the true place is among the best 300 hypotheses for 109 of the 203
single-image queries, and the image check finds 106 (single) and 115 (strips). Expected for the union with a later
view allowed: about 90 single images and about 100 strips; 0 wrong place and 0 control acceptances.

**Result of the run (2026-11-25; one run, no re-run; [sat_noimg_report.md](sat_noimg_report.md); every count recomputed
by the lead from `results/ni-report-*.csv`).** The pipeline reproduced all tune numbers of 10.23 query by query before
the run. Frozen thresholds from all 204 tune queries: 88.574 (single images), 72.247 (strips), written at 15:03; the
report part was processed from 15:04. Found of 203; 0 near, 0 wrong place and 0 control acceptances in every row:

| | single images | strips of 7 |
|---|---|---|
| true place in the best 300 / first after the check | 107 / 104 | 117 / 117 |
| rule of one view | 83 | 101 |
| rule of two views, earlier only / later allowed | 56 / 66 | 55 / 68 |
| union, earlier views only | 85 | 109 |
| union, later view allowed | 99 | 109 |
| image check (10.22) | 106 | 115 |
| geometry rule of the engine (10.22) | 25 | 34 |

The lead's expectation (about 90 and about 100) was low by 9 on both. The decision without images reaches 93% (single
images, later view allowed) and 95% (strips) of the image check on held-out data, with a map that stores corners only.
The second check costs 0.8 s (single) to 1.0 s (strips) per query on one processor thread for 300 hypotheses (agent's
timing, machine under load). Not examined: a RuntimeWarning in the statistic `spread_m2` on the report run (it does
not enter the score).

The figure of found and missed queries on the map (`scripts/aerial/fig_found_map.py`, user request of 2026-11-25)
shows the report part per query: the misses are whole stretches of flight lines, and the south-east loop (1 of 30
found) was flown at 41-54 m above ground against 70-90 m elsewhere (lead's check of the rangefinder heights). This is
a look into the report part; no setting was changed from it.

### 10.25 Agreement of two scans on Boreas (2026-11-25; [lidar_seq.md](lidar_seq.md); user: "perhaps also run the geometric-only verification with multiple views ... also with Boreas, if applicable")

The decision of 10.23 moved to the LiDAR reference: a scan that the present rule refuses is answered with its first
vote group if the first group of a partner scan 200 m back agrees (2 m + 2% of the distance, 5 deg; declared before
the run, both splits are held-out data). Motion from wheel pulses and the gyro yaw rate (dead reckoning; error at
200 m: median 0.36 m). Every count recomputed by the lead from `tables/ls-fw-*.csv`.

- Glen Shields test: not applicable. Only 1 of the 620 not-found queries has a correct first hypothesis (ORACLE).
- Freeway (16,647 queries), triples with the object check: 8,500 -> 8,687 found (+187; FA +30, FB +9, FC +143,
  FE +5), near 6 -> 17, wrong place 0. Reference without the object check: 8,354 -> 8,620, near 2 -> 17, wrong 0.
  ORACLE bound of any decision on first hypotheses: +344.
- False agreements (a new wrong answer each) by the gap to the partner: 11 at 5-10 m, 3 at 20 m, 1 at 50 m, 0 at
  100, 150, 200 and 300 m. Neighbouring scans share their chance places, as on the satellite map.
- The 11 new near answers are right in the plane and 2-6 m off in height (the agreement is planar).
- Caveat: the 2025 freeway drives ship only a processed `imu.csv`; its yaw rate may come from the post-processing
  that also gives the truth. A stress test with a 2% scale error and a gyro bias of 0.1 deg/s (4.6 m median error at
  200 m) still gives +169 and 0 wrong at the declared setting. Not adopted; the user decides.

**Freeway split by direction (user rule of 2026-11-25: freeway numbers and plots are always given per direction).**
Map drive `boreas-2025-07-18-16-24` (southbound); query drives of 2025-08-13, 26 days later: southbound (set FA, 5,679
scans, 0-5 m from the map drive) and northbound (sets FB, FC, FE, 5,790 scans); set FN = 5,178 scans of Glen Shields
drives of 2020-2022. Direction per scan from the heading against the nearest map pose (`scripts/boreas/
freeway_direction.py`, table `tables/fw-direction.md`); it agrees with the set names for every scan within 50 m.
Found with the object check: same direction 5,520 (97.2%), opposite 2,938 (50.7%; 95.1% at 0-15 m, 79.9% at 15-30 m,
39.7% at 30-50 m, 12.1% beyond 50 m); with the two-scan rule 5,550 and 3,095; 0 wrong place in every row.

### 10.26 Decisions of the user (2026-11-26) and the work started on them

- **The decision without images with earlier views only (causal) is the main satellite variant** ("only earlier views,
  this is for robotics, so should be causal"). Its held-out numbers are those of the one run of section 10.24 (no new
  run on the report part): 85 of 203 single images, 109 of 203 strips of 7, 0 wrong place, 0 control answers; tune
  part (frozen thresholds) 163 and 170 of 204. The image check and the later view are variants. Notion (demo page,
  database row, banner) shows this variant first.
- **Map size, prominent on the demo page:** 1.0 GB of corners for 2,460 km2 (dense count set 686 MB = 28,594,731
  corners x 24 bytes; landmarks for the triples 189 MB plus directions 95 MB) against 9.7 GB of satellite images. The
  686 MB are the dense corner set, not the triples; the triples are built from the corners (7.0 GB on disk, 32 bytes
  per triple). 98.6% of the sparse corners are also in the dense set (2 km box at the map centre).
- **Held-out misses:** the user's reading is that the missed stretches lie over terrain without stable structure
  (wild growth); "an ill-posed problem we not yet need to fix". No work on it now.
- **Freeway, opposite direction, by distance and by time** (lead, from `tables/fw-direction-perscan.csv`): the scans
  are spaced by distance (median 9.8 m), so the found share by scan equals the share by route length (50.7% and 50.9%);
  by time it is 63.9% (slow sections count more). The 30-50 m band (other carriageway) is 69% of the route (40.0 km)
  with 39.7% found; per 5 km of the drive 21% to 54%.
- **Tuning part for the other carriageway** (user: "a small subset tune part on the opposing high way section"):
  scans of `boreas-2025-08-13-07-54` with `near_map_m` in [30, 50) and `s` in [20, 25) km or [45, 50) km. The rest of
  the opposite direction stays held out. Agent "fwopp": loss funnel and the satellite lessons as variants
  (`docs/lidar_fw_opposite.md`).
- **Scaling analysis** (run time and storage against the map size, reallocation, verification work, ways to a cost
  that does not grow with the map): agent "scaling" (`docs/sat_scaling.md`), tune part only.
- **Literature** (globally optimal registration without correspondences, interval stabbing, OrienterNet, camera pose
  voting, SegMap / X-View): two research agents, reports in the session; ideas under test by the agent "litideas"
  (`docs/sat_litideas.md`: exhaustive pose scan by correlation, exact local consensus with interval stabbing,
  sequential log-odds verification), tune part only, nothing goes into the engine.

## 10.27 Scaling study merged (2026-11-26)

Report: [sat_scaling.md](sat_scaling.md) (agent "scaling", merged in fd169ec). The lead recomputed these numbers from
the per-query tables (`results/sc-s1-queries.csv`, `sc-s3-lists.csv`, `ni-sc-*.csv`); all agree with the report.

- Time per query, tune part, minimum of 3 runs, median of 51 queries: 27.9 ms at 25 km2, 3,058 ms at 2,460 km2;
  log-log slope 1.02; 1.24 ms per km2. Voting candidates 1.32 M to 145.5 M (slope 1.04). Bins verified 512 to 51,200.
- True place in the best 300 of the merged list (of 204): 187 up to 625 km2, 186 at 1,225 km2, 179 at 2,460 km2.
- Fewer bins per piece (lists rebuilt offline from the stored 512 groups, tune part, chosen there). Decision without
  images, found of 204 (earlier views only / a later view allowed), wrong place, control answers:
  512 bins 163 / 177, 0, 0; 256 bins 168 / 181, 0, 0; 128 bins 168 / 179, 0, 0; 64 bins 165 / 174, 0, 0.
  The report gives the later-view form; the main (causal) form gains 5 queries with 128 or 256 bins.
- Not adopted. Open decisions of the user: 128 or 256 bins per piece as the declared variant (needs a full method run
  on the tune part first, and a held-out run only on the user's word); the exact changes (no decision terms and no
  chance table for the declared variant, query side once per query, resident pieces) are engine work without a
  change of answers.

## 10.28 Freeway, other carriageway: tuning-part study merged (2026-11-26)

Report: [lidar_fw_opposite.md](lidar_fw_opposite.md) (agent "fwopp"). Tuning part only (1,000 scans, 30-50 m from the
map drive, drive km 20-25 and 45-50); nothing was run on the held-out rest. The lead recounted from the per-scan
tables `data/work/demos/limits/tables/fo-*.csv`; all agree.

- Reference (triples with the object check): 354 found, 2 near, 0 wrong, 644 refused.
- Loss funnel of the 644 (ORACLE): 22 no true vote bin, 519 true bin not among the 8 verified bins, 6 group fit not
  true, 2 not first, 95 first but refused (81 by the ratio test).
- Best variant: query cap 4,096, 512 verified bins without the candidate cap, second geometric check of the best 64
  (threshold 161.64 from the not-in-map control, tail rule 1e-3), union with the reference: 621 found; with the
  agreement of two scans (the partner is an earlier scan, 200-300 m back): 670 found, 2 near, 0 wrong, 328 refused.
  Control answers 0 of 1,000. Guards: same direction 514 of 517 found (reference 500), Glen Shields set E 0 answers
  of 615.
- Caveats: on the 512-bin lists without the larger query cap one false place scores 159.0 against a threshold of
  164.4 (1 wrong place at N = 32); 226-241 of the 1,000 scans stay below the threshold even from the true pose; times
  were taken on a shared GPU (73 ms + 0.16 s for the check on one processor thread per scan).
- Not adopted. A run of the declared variant (section 10 of the report) on the held-out rest is the user's decision.

## 10.29 Decisions of the user (2026-11-26, afternoon)

- **Pairs are dropped.** The pair list (two corners with two directions) is no part of any variant and is removed
  from the Notion pages (drone page: table rows, hash bullet, pair figure; main page: the tuple sizes and the engine
  check line). No file under `configs/aerial/` uses pairs; the study scripts stay as they are.
- **Map size, stated correctly.** The robot carries the corners: 1.0 GB for 2,460 km2 (dense set 686 MB, corners of
  the triples with directions 0.3 GB) against 9.7 GB of satellite images. The triples are an index built from the
  corners (220 s on one core for the 100 pieces): 7.4 GB if stored on disk, 15.2 GB of GPU memory if the whole map
  stays loaded (6.2 MB per km2; the lookup part is 2.7 MB per km2). So the carried map is 10% of the images, but the
  built index is as large as the images. Both numbers are on the Notion pages now.
- **Recall@1 and false positive rate per map size:** follow-up task to the agent "scaling" (nested maps of 25 to
  2,460 km2, tune part; after the count, after the second check, with the causal decision; frozen and re-derived
  thresholds; wrong-place answers and control answers).
- **Baselines started** (Opus agents in worktrees, tune parts only for the satellite data):
  - "tfbase": Terlizzi and Fathian (arXiv 2609.28225) with our corners on the nested maps, and our engine on their
    landmarks if their data is public. Report `docs/sat_baseline_tf.md`.
  - "lrbase": learned retrieval over satellite tiles (DINOv2 descriptors) plus a matcher (RoMa), same task knowledge
    as ours (known scale, no position or heading prior). Report `docs/sat_baseline_lr.md`.
  - "segbase": SegMatch (and SegMap if its descriptor can be loaded) on the Boreas RT freeway, split by direction,
    values chosen on Glen Shields. Report `docs/lidar_baseline_seg.md`.

## 10.30 Literature ideas tested and merged (2026-11-26)

Report: [sat_litideas.md](sat_litideas.md) (agent "litideas"). Tune part, 204 single images, scripts only. The lead
recounted from the per-query tables (`results/li-*.csv`; ranks there start at 1); all agree. No idea is adopted.

- Correction of a number of the lead: the triples list holds the true place in its best 300 for 179 of 204 (tune)
  and 107 of 203 (held out). The 186 and 109 used before belong to the merge with the pair list, which is dropped.
  The Notion drone page is corrected.
- L1, exhaustive pose scan (corner count at every pose, 1 m and 1.5 deg, GPU kernel): true place first / in the best
  10 / in the best 300: 129 / 153 / 201 at 100 km2, 64 / 103 / 145 at 625 km2, 42 / 65 / 125 at 2,460 km2; the hash
  list: 163 / 184 / 187, 125 / 166 / 187, 97 / 133 / 179. The scan is better only in the best 300 at 100 km2. Of the
  25 queries that the hash list misses at 2,460 km2, the scan has 2 in its best 300. So the hash loses almost no
  place that the corners still support; the limit is the corner evidence. Scan time 3.4 s per query at 2,460 km2.
- L2, exact consensus by interval stabbing in place of the refit: true place first 178 (180 with 3 scales), but one
  view accepts 114 (123) against 138 now; 56 ms per hypothesis against 1.3 ms.
- L3, sequential log odds: first 169; one view 107-115 against 138.

## 10.31 Recall@1 and false positive rate per map size (2026-11-26)

[sat_scaling.md](sat_scaling.md) section 8 (agent "scaling"); recounted by the lead from
`results/sc-r1-queries.csv`, all agree. Tune part, 204 single images, 512 bins per piece, frozen threshold 88.574.

| Map (km2) | True place first after the count | In the best 300 | First after the second check | Causal decision found | Wrong place | Control answers |
|---|---|---|---|---|---|---|
| 25 | 178 | 187 | 186 | 170 | 0 | 0 |
| 100 | 161 | 187 | 186 | 170 | 0 | 0 |
| 225 | 142 | 187 | 186 | 170 | 0 | 0 |
| 400 | 140 | 187 | 186 | 170 | 0 | 0 |
| 625 | 122 | 187 | 185 | 170 | 0 | 0 |
| 1,225 | 107 | 186 | 184 | 168 | 0 | 0 |
| 2,460 | 97 | 179 | 178 | 163 | 0 | 0 |

With the threshold fitted on the control of each size (56.5 to 88.2) the causal decision finds 181, 181, 180, 178,
173, 170, 164. Two near answers at every size (right place, heading error just over 5 deg). 0 of 204 bounds each
false rate by 1.5% (95%). The thresholds are in-sample (same 204 queries).

## 10.32 Commerge comparison started (2026-11-26)

The user approved both directions of a comparison with Commerge (arXiv 2606.25386; LiDAR map merging between
robots). Agent "commerge" (Opus, worktree), report `docs/lidar_commerge.md`:

- their front part (SOLiD descriptor, retrieval, KISS-Matcher registration) on the Boreas freeway, split by
  direction, thresholds chosen on Glen Shields;
- our frozen reference and the same front part on MCD NTU session pairs (one tune pair, the others report pairs):
  recall@1, found / wrong, registration success at 2 m and 5 deg, bytes exchanged, one rigid alignment of the two
  sessions from the accepted matches.

The full Commerge system (graph optimisations with Gurobi, exchange policy) is not reproduced unless its code is
public. Disk: about 100 GB free; the agent downloads at most 35 GB.

## 10.33 SegMatch baseline on the freeway merged (2026-11-26)

Report: [lidar_baseline_seg.md](lidar_baseline_seg.md) (agent "segbase"); recounted by the lead from
`data/work/demos/limits/tables/sg-*.csv`, all agree. SegMatch is a re-implementation in Python that calls the
original libraries for the random forest (OpenCV) and the geometric check (PCL); forest trained on Glen Shields.

| Query | Method | Same direction found | Opposite direction found | Wrong place | Set E answers (of 615) |
|---|---|---|---|---|---|
| one scan (5,679 / 5,790) | reference | 5,520 | 2,938 | 0 | 0 |
| one scan | SegMatch, published values | 0 | 0 | 0 | 0 |
| one scan | SegMatch, values chosen on Glen Shields | 5 | 0 | 0 | 0 |
| submap of 40 m, every 10th query (568 / 555) | reference (no object check) | 565 | 394 | 0 | not run |
| submap | SegMatch, published values | 2 | 0 | 0 | 0 |
| submap | SegMatch, values chosen on Glen Shields | 3 | 0 | 1 | 0 |

Glen Shields validation (4.5 km map, 414 queries, submap): SegMatch 78 (published) and 156 (chosen), reference 410.
Cause (ORACLE diagnosis of the agent, not recounted): 23% of the query segments are in the map, but the eigenvalue
features rank the true segment at a median of 14% of the 45,233 map segments, so k nearest neighbours rarely hold
it on the 57 km map. SegMap was not run: its trained weights are on a server with an expired certificate; the agent's
download without the certificate check was refused by the permission system, and the lead did not do it either
(the user's decision).

## 10.34 Terlizzi-Fathian baseline merged (2026-11-26)

Report: [sat_baseline_tf.md](sat_baseline_tf.md) (agent "tfbase"); recounted by the lead from
`results/tf-grid2-s<P>-k30-m1-t5.csv`, all agree. Their code and flight data are not public (the earlier reading
"code public" was wrong), so the method is re-implemented from the paper and our method could not be run on their
data. Also corrected: their map is a disc of buildings around the flight (no separate prior), and one query is the
stitched map of a whole flight (30-133 buildings), not one image; their method has no rule that refuses an answer.

Their matcher (Delaunay stars, pose vote in 100 m bins, rescoring of the best 20) on our corners, tune part, 204
single images, found (10 m, 5 deg) at 25 / 100 / 225 / 400 / 625 / 1,225 / 2,460 km2: 21 / 8 / 7 / 6 / 6 / 4 / 3;
every other query gets a wrong place (the method always answers); the control gets 204 answers of 204. True place
in the best 300: 32 / 18 / 17 / 14 / 9 / 5 / 4. Identity check (map corners as the query): 204 of 204 at four sizes.
Cause (ORACLE diagnosis of the agent, not recounted): a Delaunay star needs all its corners; with 31% of the query
corners found again within 2 m, 0.16 whole stars per image are in the map. With buildings (Microsoft footprints,
strips of up to 41 images) it finds 31 at 25 km2 and 2 at 2,460 km2.

## 10.35 Commerge comparison merged (2026-11-26)

Report: [lidar_commerge.md](lidar_commerge.md) (agent "commerge"); recounted by the lead from
`data/work/demos/commerge/tables/cm-*.csv`, all agree. The Commerge code is public (github.com/sparolab/Commerge,
BSD) and runs with a free solver. MCD NTU could not be downloaded (Google Drive quota of the owner exceeded at every
try), so the second comparison ran on Wild-Places Venman, another dataset of the paper (no published numbers there).

Freeway, every 2nd scan, their front part (SOLiD retrieval, KISS-Matcher registration; thresholds from Glen Shields)
against our stored reference on the same scans, found / near / wrong place / no answer:

| Queries | n | Their front part | Ours |
|---|---|---|---|
| same direction | 2,840 | 1,614 / 0 / 43 / 1,183 | 2,759 / 0 / 0 / 81 |
| opposite direction | 2,895 | 42 / 0 / 72 / 2,781 | 1,455 / 2 / 0 / 1,438 |
| opposite, 0-15 m | 295 | 8 / 0 / 6 / 281 | 283 / 0 / 0 / 12 |
| opposite, 15-30 m | 477 | 7 / 0 / 7 / 463 | 379 / 0 / 0 / 98 |
| opposite, 30-50 m | 1,999 | 27 / 0 / 58 / 1,914 | 778 / 2 / 0 / 1,219 |
| opposite, over 50 m | 124 | 0 / 0 / 1 / 123 | 15 / 0 / 0 / 109 |
| set E (not in the map) | 615 | 6 answers | 0 answers |

SOLiD recall@1 (5 m): 1,501 of 2,840 same direction; 8 of the 111 opposite scans that have a map keyframe within 5 m.
Venman, same keyframes for both: V-01 to V-02 (tune pair, 1,100): front part 128 found, 13 near, 0 wrong; ours 475
found, 1 near, 0 wrong. V-02 to V-03 (report pair, 1,204): front part 39 found, 5 near, 1 wrong; ours 227 found, 0
wrong. One rigid alignment of the two sessions from the accepted answers: 0.26 m (ours) and 0.23 m (front part) on
the tune pair, 0.31 m and 0.39 m on the report pair. Bytes: ours 2.8 and 3.0 MB of query objects; front part 1.0 MB
of descriptors plus 71.6 and 21.7 MB of scans for the accepted matches. Times were taken under heavy load.
A retry loop for the MCD files (`scripts/commerge/mcd_fetch.sh`, every 30 minutes until 2026-11-27 20:10) is running.

## 10.36 Learned-retrieval baseline merged (2026-11-26)

Report: [sat_baseline_lr.md](sat_baseline_lr.md) (agent "lrbase"); recounted by the lead from
`results/lr-recall-full.csv` and `lr-full-megaloc_black_r24-{lg,out}.csv`, all agree. Tune part, 204 single images,
same task knowledge as ours (known scale, nadir view, no position or heading prior).

Baseline: 984,064 satellite tiles of 100 m on a 50 m stride, MegaLoc descriptor (DINOv2 with a place-recognition
head), query at 24 headings, best K tiles matched with SuperPoint + LightGlue (4 rotations), similarity by RANSAC,
decision by the inlier count with the tail rule 1e-3 (threshold from the other half of the queries).

| Map (km2) | Tile recall @1 / @20 / @100 / @300 | LightGlue K = 20: found | K = 100: found | wrong | control answers |
|---|---|---|---|---|---|
| 25 | 81 / 171 / 202 / 204 | 197 | 203 | 0 | 1 at K = 20, 0 at K = 100 |
| 625 | 65 / 128 / 177 / 198 | 148 | 196 | 0 | 0 |
| 2,460 | 60 / 114 / 156 / 184 | 126 | 178 | 0 | 0 |

At 2,460 km2: K = 50 finds 159, K = 300 finds 196 (0 wrong, 0 control; 1 near answer in every row). RoMa as the
matcher: 120 (K = 20) and 171 (K = 100) with 1 wrong place and 1 control answer at K = 100. Ours on the same queries:
163 (causal decision without images), 177 (a later view allowed), 178 (image check). Per query, LightGlue K = 100
against our causal rule (agent's count): 148 both, 30 baseline only, 15 ours only, 11 neither.
Cost (agent's measurements, not repeated): 0.8 / 3.8 / 11.3 s per query at K = 20 / 100 / 300; database 16.6 GB of
descriptors plus the 9.7 GB of images for the matcher (26.3 GB on the robot); about 17 GB of GPU memory with the
database resident; build 1.04 h. Not run on the held-out part (the user's decision).

## 10.37 Held-out run of the learned baseline approved (2026-11-26)

The user approved one run of the learned baseline (MegaLoc retrieval, SuperPoint + LightGlue) on the held-out part
(203 single images). Agent "lrbase", resumed. Frozen from the tune part: database, headings, matcher, RANSAC, one
threshold per K from the control scores of all 204 tune queries (tail rule 1e-3). K = 100 is the declared variant;
K = 20, 50, 300 are side rows of the same pass. The protocol is committed before the run. Our method is not re-run;
its stored held-out numbers (85 causal without images, 99 with a later view, 106 with the image check, of 203) stand
beside the baseline. This is the first use of the held-out part for a baseline; our own method has used it three
times.

## 10.38 Commerge comparison on MCD NTU merged (2026-11-26)

[lidar_commerge.md](lidar_commerge.md) section 3.4 (agent "commerge"); recounted by the lead from
`data/work/demos/commerge/tables/cm-mcd-ntu_*.csv`, all agree. Files downloaded by the user. Sensor: Livox Mid-70
(70 deg field of view). Map = ntu_day_01; tune pair 01-02 (546 keyframes), report pair 01-10 (1,371 keyframes);
one keyframe per metre of true travel. Found / near / wrong place / no answer (2 m, 5 deg; wrong beyond 15 m):

| Pair, query form | SOLiD recall@1 (5 m) | Their front part (SOLiD, KISS-Matcher) | Ours (frozen reference) |
|---|---|---|---|
| 01-02, one sweep (tune) | 331 of 546 | 49 / 22 / 0 / 475 | 237 / 17 / 0 / 292 |
| 01-10, one sweep (report) | 785 of 1,061 | 117 / 43 / 0 / 1,211 | 638 / 16 / 0 / 717 |
| 01-02, 5 sweeps (tune) | 444 of 546 | 384 / 5 / 0 / 157 | 474 / 3 / 0 / 69 |
| 01-10, 5 sweeps (report) | 887 of 1,061 | 826 / 13 / 2 / 530 | 1,016 / 10 / 0 / 345 |

The 5-sweep rows accumulate sweeps with the true relative poses (ORACLE odometry), for map and queries, for both
methods; N = 5 chosen on the tune pair. Error of one rigid alignment of the two sessions (ours / front part): 0.19 /
0.15 m and 0.15 / 0.06 m with one sweep, 0.09 / 0.03 m and 0.14 / 0.04 m with 5 sweeps; the full Commerge stage
(release code, free solver) gives 0.09 m on both pairs (agent; paper's e_rmse 1.78 and 2.59 m, with SLAM drift, not
comparable). Megabytes exchanged (ours = objects of the query session / front part = descriptors and the scans of the
accepted matches): 0.25 / 7.6 and 0.71 / 17.0 with one sweep; the full stage 3.7 and 3.3 (paper 2.9 and 3.9).

## 10.38b Held-out run of the learned baseline merged (2026-11-26)

[sat_baseline_lr.md](sat_baseline_lr.md) section 11; recounted by the lead from
`results/lr-report-megaloc_black_r24-lg.csv` and `lr-recall-report.csv`, all agree. The protocol commit 4bd1097
(16:33:49) is before the start of the run (log: 16:33:59). One run, 203 single images, 2,460 km2, thresholds frozen
from the 204 tune controls.

| Method | Found of 203 | Wrong place | Control answers |
|---|---|---|---|
| Learned baseline, best 20 tiles | 118 | 0 | 0 |
| Learned baseline, best 50 tiles | 138 | 0 | 0 |
| Learned baseline, best 100 tiles (declared) | 146 | 0 | 0 |
| Learned baseline, best 300 tiles | 160 | 0 | 0 |
| Ours, without images, causal (stored) | 85 | 0 | 0 |
| Ours, a later view allowed (stored) | 99 | 0 | 0 |
| Ours, image check (stored) | 106 | 0 | 0 |

Tile recall @1 / 5 / 20 / 100 / 300: 58 / 91 / 115 / 151 / 166. Largest control score at K = 100: 37 inliers
(threshold 62.9). Per query, baseline K = 100 against ours causal: 80 both, 66 baseline only, 5 ours only, 52 neither;
against ours with a later view: 93 / 53 / 6 / 51. Along the flight (agent's blocks, not recounted): northern block
85 of 86 (ours causal 45), middle block 52 of 87 (40), low south-east loop 9 of 30 (0).
Reading: on the held-out part the learned baseline is clearly better than our method (146 against 85 to 106). The
loss of our method there is a loss of the corners (true place in our best 300: 107), not of the task: images still
carry the place for 154 of 203 queries in 100 tiles.

## 10.39 Decisions of the user (2026-11-26, evening) and the work started

- **Descriptors per landmark** (agent "desc", report `docs/sat_desc.md`). The user wants the first idea of the
  project back: geometric lookup first, appearance to prune and to verify; no bolt-on of the learned baseline.
  Correction of the lead's proposal: a swap of the detector to SuperPoint was already tested on 2026-11-23
  (docs/sat_features.md B.1): learned detectors repeat worse than Harris (0.19-0.29 against 0.48). So the study
  keeps the Harris points and SAMPLES a descriptor at them (SuperPoint dense map, DINOv2 patch features).
  Hypotheses: a descriptor buys key bits that cost no repeatability; the bits are spent on coverage (denser points,
  pairs in place of triples, wider tolerance, more neighbours, no stop list, weighted votes); every geometric
  candidate fixes the heading, so the query is described at R rotations and geometry selects the bank. Tune part only.
- **Exact speed changes and bins per piece** (agent "speed"): options off by default; identity checks; full tune runs
  with 128 and 256 bins, single images and strips.
- **Freeway held-out run** of the declared variant of docs/lidar_fw_opposite.md section 10 (agent "fwopp", resumed):
  pre-registration commit first, one run, split by direction.
- **More nadir datasets** (agent "datasets", report `docs/aerial_datasets.md`): survey; preparation of MARS-LVIG
  AMtown02 / 03 (covered by the present map) and other areas; the agent downloads no tiles and reports the boxes;
  the lead downloads the tiles (the user asked for this on 2026-11-26: "can you then build the satellite tile
  dataset yourself?"). A split into a development set and a locked set is proposed to the user.

## 10.40 More nadir datasets prepared (2026-11-26)

Report: [aerial_datasets.md](aerial_datasets.md) (agent "datasets", merged). No method was run on the new data and
no tile was downloaded. The lead checked the query counts (5,001 new MARS-LVIG queries in 19 runs, 301 VPAIR queries)
and one truth overlay (AMtown02 frame 673 on the existing tiles: the drone image and the satellite image agree).

- Source: UAVScenes (ICCV 2025, Hugging Face, CC BY-NC-SA 4.0) re-publishes every 5th frame of all 20 MARS-LVIG
  camera runs with a camera pose per frame; the MARS-LVIG bags themselves are behind a Google Drive quota.
- Prepared: AMtown02 / 03 (240 / 208 queries; same village as AMtown01, inside the 2,460 km2 map), AMvalley01-03
  (855; inside the map; almost no buildings; height above ground 40-150 m inside one run), HKairport x 7 (1,651;
  airfield in forest), HKisland x 7 (2,047; rocks and sea), VPAIR (301 queries in 11 segments of 10 km; Bonn to
  Eifel at 300-400 m; about a third urban).
- Truth: AMtown02 / 03 are offset by about 2 m against the tiles (a shift per RTK session; the evaluation needs one
  satellite offset per session). Runs of one area agree within 0-1.1 m.
- Tiles needed (zoom 19): Hong Kong: 20,306 per area for 100 km2, about 126,000 per area for 625 km2, 471,226 for
  one map of 2,347 km2 with both areas. VPAIR: 378,048 for its 885 km2 box, or the open orthophotos of the state
  (North Rhine-Westphalia), which the dataset already uses as its reference.
- Open decisions of the user: the split (development against locked), the map size per new area, the tile source
  for VPAIR.

## 10.41 Decisions of the user on the new flights (2026-11-26, night)

- **Split (approved).** Development: AMtown02, AMvalley01, HKisland01, HKisland_GNSS01, the even segments of VPAIR.
  Locked for the final report: all 7 HKairport runs, AMtown03, AMvalley02, AMvalley03, HKisland02, HKisland03,
  HKisland_GNSS02, HKisland_GNSS03, HKisland_GNSS_Evening, the odd segments of VPAIR. No method is run on a locked
  flight and no image of it is opened without the user's word.
- **Hong Kong map:** one map with both areas, 22.09039-22.53066 N, 113.91845-114.38377 E, 471,226 tiles at zoom 19
  (2,356 km2), "so we have the same reference" size as the AMtown map. The lead downloads it
  (`scripts/aerial/fetch_tiles_box.py`: same source and rules as `fetch_tiles.py`, 6 requests per second, stops on
  refusals; order by the distance to the nearer flight area, so 100 km2 around each area is there after about 2 h,
  625 km2 after about 12 h, all after about 22 h). Root `data/datasets/mars_lvig/HK/maps/google_sat/19`; log
  `data/work/demos/aerial_datasets/logs/fetch_hk.log`. Started 2026-11-26 20:32.
- **VPAIR map:** from the open orthophotos of the state survey (agent "vpairmap"; no commercial tile server).
- **First generalisation run** (agent "devrun", report `docs/aerial_dev.md`): the frozen main variant and the frozen
  learned baseline on AMtown02 and AMvalley01 against the present 2,460 km2 map; protocol committed before the run.
  Hong Kong and VPAIR follow when their maps exist.

## 10.42 Freeway held-out run of the variant for the other carriageway merged (2026-11-26)

[lidar_fw_opposite.md](lidar_fw_opposite.md) sections 13 (pre-registration, commit 21eb684 at 18:26:43; the first
held-out list file is from 18:40) and 14 (results); recounted by the lead from
`data/work/demos/limits/tables/fo-ho-*.csv`, all agree. One run. Found / near / wrong place / no answer:

| Scans | n | Reference | Single scan (reference, else check) | Full (then two scans) |
|---|---|---|---|---|
| Opposite direction, held out | 4,790 | 2,584 / 3 / 0 / 2,203 | 3,589 / 3 / 0 / 1,198 | 3,690 / 8 / 0 / 1,092 |
| opposite, 0-15 m | 588 | 559 / 1 / 0 / 28 | 581 / 1 / 0 / 6 | 583 / 1 / 0 / 4 |
| opposite, 15-30 m | 954 | 762 / 0 / 0 / 192 | 826 / 0 / 0 / 128 | 860 / 3 / 0 / 91 |
| opposite, 30-50 m | 3,001 | 1,233 / 2 / 0 / 1,766 | 2,126 / 2 / 0 / 873 | 2,184 / 4 / 0 / 813 |
| opposite, over 50 m | 247 | 30 / 0 / 0 / 217 | 56 / 0 / 0 / 191 | 63 / 0 / 0 / 184 |
| Same direction, all | 5,679 | 5,520 / 1 / 0 / 158 | 5,657 / 1 / 0 / 21 | 5,662 / 2 / 0 / 15 |

Guards: Glen Shields set E 0 answers of 615; FN (5,178): only the reference's 42 answers. No found scan of the
reference is lost. Control (true place removed from the map, 10,469 scans): the new steps give 2 false answers
(the check 1: a same-direction scan, a place 39 km away, score 205.5 against the threshold 161.64; the two-scan
rule 1: two hypotheses 210 m apart that agree falsely); the stand-in of the reference step gives 6. Time: lists
64-74 ms on a shared GPU and 0.18-0.22 s for the check on one processor thread, only where the reference refuses
(46% of the opposite scans, 2.8% of the same-direction scans). Not adopted as the reference yet: the user decides.

## 10.43 Descriptor study merged (2026-11-27)

Report: [sat_desc.md](sat_desc.md) (agent "desc"); the main rows recounted by the lead from
`results/ds-rs-ds-hyp1000-ds-d12f8-P*-k64.csv` and `ni-ds-rs-ds-d12f8-P100-k64-*.csv`, all agree. Tune part only
(204 single images); nothing under `src/` changed; the truth enters only the ORACLE ranks (checked in
`ds_rescore.py` and `ds_run.py`).

Method of the best variant: Harris corners at 12,000 per km2 for the vote (the dense set), triples as before; a
32-byte code per corner (SuperPoint dense descriptor sampled at the corner, PCA from map descriptors) at 12 rotation
banks for the query; (A) a vote candidate passes only if its 3 corner pairs agree in the code (bank chosen by the
candidate's heading); (B) each hypothesis of the merged list is ordered by its count of code-confirmed corner pairs.

| 2,460 km2, 204 tune queries | True place in the list | First | Causal decision: found / near / wrong / control |
|---|---|---|---|
| Reference with the second geometric check | 187 | 178 | 164 / 2 / 0 / 0 |
| Reference vote, list ordered by the code count (B) | 187 | 186 | 181 / 2 / 0 / 1 |
| Dense corners, code test (A) and code count (B) | 203 | 203 | 184 / 1 / 0 / 0 (a later view allowed: 202 / 1 / 0 / 0) |

The true place is first for 203 of 204 also at 100 and 625 km2. Voting candidates 13.7 M per query (reference
145.5 M), but the lookup still enumerates all candidates before the test (1.4 G), so the time does not fall yet
(not timed on an idle machine). Carried map: dense corners 0.7 GB plus codes 0.9 GB. SuperPoint weights are
non-commercial. All choices on the tune part: the next step is the frozen variant on the development flights.

## 10.44 VPAIR reference map merged (2026-11-27)

[aerial_datasets.md](aerial_datasets.md) section 10 (agent "vpairmap"). The lead checked the tile count (441,216
tiles, 7.0 GB on the internal disk), the overview figure (Bonn, the Rhine, the whole track inside the map) and the
one changed line of `aerial/satellite.py` (the blur uses the latitude of the map's origin; unchanged for AMtown).

- Source: open orthophotos of the state survey offices. North Rhine-Westphalia: DOP10 of 2025, licence
  "Datenlizenz Deutschland - Zero - 2.0" (939 files). Rhineland-Palatinate (south-east corner, no camera position
  above it): DOP20 of 2023, licence "Datenlizenz Deutschland - Namensnennung - 2.0"; every figure or publication of
  the map must carry "(c) GeoBasis-DE / LVermGeoRP2026, dl-de/by-2-0, www.lvermgeo.rlp.de [Daten bearbeitet]".
- Form: XYZ tiles of 256 px at zoom 19 in the `TileCache` layout, box plus 1 km = 1,018 km2; local frame with the
  origin (50.65 N, 7.10 E); 48 pieces of 5 km. Flight of 2020-10-13 against a map of 2023-2025.
- Check on the even segments (ORACLE): the map agrees with the truth to (-0.35, -0.26) m in the median (1.1 m median
  length); the dataset's own renders are 3.2 m off and turned by 1.5 deg (grid north).
- Next: the corner map and the pieces for this box (the front-end scripts have the AMtown root and origin built in
  and need parameters), then the development run on the even segments.

## 10.45 Restart after the usage limit (2026-11-27 morning)

- At about 01:00 the weekly usage limit stopped four agents in mid-work ("desc" round 2, "speed", "devrun",
  "maps"); their work is saved. The user said to continue; all four are resumed with their tasks unchanged.
- New task for "desc" (user): an ablation of the code size per corner (raw 256 dimensions, 64 / 32 / 16 / 8 / 4 / 2
  bytes, binary codes of 128 to 16 bits) on the tune part, after the frozen run on the new flights.
- Clean-up asked by the user: 23 wait loops of old agents were stopped (most from 2026-11-12 to 2026-11-17; they
  waited with `pgrep -f` for a pattern that matched their own command line, so they could never end). Kept: the
  memory watchdog (`scripts/tools/mem_watchdog.sh`), the Hong Kong tile download and the front-end watcher of the
  agent "maps".
- Hong Kong tiles at 09:50: 285,000 of 471,226 checked, 232,231 downloaded, 52,742 without imagery (open sea),
  radius 15.8 km around each flight area, no refusal.

## 10.46 Frozen method and learned baseline on AMtown02 and AMvalley01 merged (2026-11-27)

Report: [aerial_dev.md](aerial_dev.md) (agent "devrun"); the decision counts recounted by the lead from
`data/work/demos/aerial_dev/results/ni-dv-*-t12-s0-*.csv` and `lr-*-megaloc_black_r24-lg.csv`, all agree. Protocol
commit cdde358 (2026-11-26 20:46) before the first query. Everything frozen from AMtown01; single images; 2,460 km2.

| Flight | Queries | Ours, causal: found | Ours: true place in the best 300 | Baseline, 100 tiles: found | Wrong (both) | Control answers (both) |
|---|---|---|---|---|---|---|
| AMtown02 (same village, same day) | 240 | 152 | 171 | 192 | 0 | 0 |
| AMtown02, held-out side of the AMtown01 split line (agent's split) | 101 | 49 | - | 71 | 0 | 0 |
| AMvalley01 (new terrain, almost no buildings) | 405 | 19 | 62 | 320 | 0 | 0 |

Baseline at 20 / 50 / 300 tiles: AMtown02 163 / 182 / 214; AMvalley01 280 / 300 / 329. Diagnosis (ORACLE, agent):
on AMvalley01 the vote fails (343 of 386 misses have no true place in the best 300; share of query corners with a
map corner within 3 m: 0.27 against 0.48 on AMtown, chance 0.15); below 60 m above ground neither method finds a
query (46 queries). The fixed code in the satellite side (origin, box, tile root, shift) must get an area parameter
before any Hong Kong or VPAIR run (the agent "maps" does this). For VPAIR the image-motion chain must run over all
frames, not only the queries.

## 10.47 Map definition and corner maps of the new areas merged (2026-11-27)

Report: [aerial_maps.md](aerial_maps.md) (agent "maps"). The lead checked the identity file (38 entries, no failed
flag: 120 corner chunks, the box landmarks at 100 and 2,460 km2, three pieces, the count set and two code blocks
equal the stored AMtown products) and ran the test suite on the merged state (all pass, 3 skipped).

- `aerial/mapdef.py`: one definition per map area (`amtown` default, `vpair`, `hkairport`, `hkisland`); the map
  tools take `--area`; `scripts/aerial/maps_build.sh <area> [half]` builds every product.
- Built (corners at 5,000 / 12,000 per km2; pieces; codes): VPAIR 1,018 km2: 4.73 M / 11.50 M corners, 48 pieces,
  11.8 GB. HKairport 484 km2: 2.35 M / 5.67 M, 25 pieces, 6.1 GB. HKisland 484 km2: 1.38 M / 3.33 M, 25 pieces,
  3.7 GB (38% of the box is sea). The codes use the AMtown network, PCA and thresholds; nothing is fitted on a new
  map. Hong Kong is 22 km squares for now (the download radius was 16 km); 16 tiles failed with network errors.
- Open: the 625 km2 and the full Hong Kong map when the download ends; no calibration shift for Hong Kong
  (HKairport is locked, so its shift cannot be measured before the final run); the query side of the run tools
  (round 2 of the agent "devrun": HKisland01, HKisland_GNSS01 and the even VPAIR segments, frozen variant and frozen
  baseline).

## 10.48 Exact speed options and bins per piece merged (2026-11-27)

[sat_scaling.md](sat_scaling.md) section 9 (agent "speed"); the bins table and the identity table recounted by the
lead from `results/sp-p2-summary.csv`, `ni-sp-*-F-*.csv` and `sp-ident-sp-time.csv`, all agree. Merged without a
conflict with the map loaders. Tune part only.

- Options, off by default (`aerial/pieces.py` only): `--no-terms` (no decision terms of the old rule, no chance
  table) and `--shared-query` (query side once per query). With the options on, the groups of 20,400 of 20,400
  piece-queries and the lists of 204 of 204 queries (map and control) equal the stored run.
- Time per query (51 timing queries, exclusive GPU, processor loaded by other agents): 28.7 to 24.8 ms at 25 km2,
  763 to 542 ms at 625 km2, 3,185 to 2,231 ms at 2,460 km2 (30% less). Piece load per pass over the map: 1,168 s to
  242 s.
- Bins per piece, full runs at 2,460 km2, own frozen threshold per variant, found by the causal rule / with a later
  view / by one view; 0 wrong place and 0 control answers in every row:

| Query | 512 bins | 256 bins | 128 bins |
|---|---|---|---|
| Single images | 163 / 177 / 138 | 167 / 181 / 139 | 168 / 179 / 145 |
| Strips of 7 | 170 / 180 / 155 | 174 / 182 / 159 | 176 / 184 / 160 |
| Time per query, single images (with the speed options) | 2,428 ms | 1,707 ms | 1,329 ms |

- The agent recommends 128 bins (thresholds 82.443 single images, 64.807 strips). Not adopted yet: the user decides;
  the descriptor variant may change the vote and the order anyway.

## 10.49 Descriptor variant on two new flights, timing and code size merged (2026-11-27)

[sat_desc.md](sat_desc.md) sections 8 and 9 (agent "desc"); recounted by the lead from
`results/ds-dev-<flight>-d12f8-queries.csv` and `ds-size-summary.csv`, all agree. Pre-registration d7bf99c
(2026-11-26 22:56) before the runs of 2026-11-27 09:55. Frozen variant: dense corners (12,000 per km2), code test in
the vote, code count as the order, thresholds from AMtown01. 2,460 km2, single images.

| Flight | Queries | True place first: old / new | Causal found: old / new | Learned baseline, 100 tiles | Wrong: new | Control answers: new |
|---|---|---|---|---|---|---|
| AMtown02 | 240 | 165 / 208 | 152 / 195 | 192 | 0 | 1 |
| AMvalley01 | 405 | 60 / 109 | 19 / 59 | 320 | 1 | 1 |

- AMvalley01: the wrong answer and the control answer are the same hypothesis (14.3 km away, score 97.8 against the
  threshold 74.75 from the town). Transfer check (ORACLE, agent): repeated corners per image above chance at 12,000
  per km2: 59 against 5.8 (AMtown01), 59 against 5.4 (AMtown02), 34 against 11.3 (AMvalley01); the code keeps 85%
  of the true pairs at 1/64 of the chance pairs on the town flights and 74% on the valley, where it passes 1.3-1.5
  times the intended chance share. So on the valley the corners are the weak part, and the town thresholds are not
  safe there.
- Timing (exclusive GPU, 625 km2): reference 733 ms, code test on the 5,000 corners 632 ms, dense variant 1,842 ms
  per query (lookup 783 ms, direction test 491 ms).
- Code size (AMtown01 tune, 625 km2, own thresholds per code): the result is level from 512 bytes to 8 bytes
  (causal found 186-196 of 204); 64 sign bits (8 bytes): 195 found, 0 control answers, 0.75 M voting candidates,
  carried map 0.92 GB for 2,460 km2 (corners 0.69 GB); 4 bytes binary: 189; 2 bytes: 175 with a wrong answer.
  Not run at 2,460 km2.

## 10.50 Round 2 of the development flights merged: Hong Kong island and VPAIR (2026-11-27)

[aerial_dev.md](aerial_dev.md) sections 11-14 (agent "devrun"); recounted by the lead from
`data/work/demos/aerial_dev/results/dv-<flight>-perquery.csv` and `ni-dv-*`, all agree. Protocol commit 487ed82
before the runs. Old frozen variant (Harris 5,000 per km2, no codes) and frozen learned baseline; single images.

| Flight | Queries; map | Ours: true place in the best 300 | Ours: found (main rule) | Baseline, 100 tiles: found | Wrong (both) | Control answers: ours / baseline |
|---|---|---|---|---|---|---|
| HKisland01 | 212; 484 km2 | 1 | 0 | 95 | 0 | 0 / 0 |
| HKisland_GNSS01 | 211; 484 km2 | 2 | 0 | 113 | 0 | 0 / 0 |
| VPAIR, even segments | 156; 1,018 km2 | 28 | 23 (one view; causal 24) | 85 | 0 | 0 / 1 |

- The baseline's control answer on VPAIR lies 0.9 m from the truth (the true place matched through a tile beyond the
  300 m removal radius; a VPAIR footprint is up to 330 m wide), so it is a fault of the control, not a false place.
  At 20 tiles on HKisland_GNSS01 the baseline has one real false control answer (1,289 m away).
- Diagnosis (ORACLE, agent): all three fail in the vote. HKisland: about half of each image is sea; corners repeat
  at 0.20 within 2 m (AMtown02: 0.33); the true vote bin has a median of 1 vote (AMtown02: 25). VPAIR: about 445
  corners per query and the cap of 4,096 query triples uses a small share of them; corners repeat at 0.27; two of
  the six even segments are nearly empty for both methods.
- The query side of the run tools now takes `--area` (identity on AMtown01 tune: 0 differences).
- Summary over the five development flights with the old variant: found 152 of 240, 19 of 405, 0 of 212, 0 of 211,
  23 of 156; the learned baseline 192, 320, 95, 113, 85.

## 10.51 Hong Kong tiles complete; full maps started (2026-11-27 18:30)

- Download ended after 21.9 h: 471,226 tiles checked, 375,930 downloaded, 95,269 without imagery (open sea, HTTP
  404), no refusal. The 16 tiles that failed with network errors were fetched again by the lead: 14 arrived, 2 are
  sea. On disk: 375,971 tiles.
- 625 km2 squares (`h12500`) built for both areas (lead, before the 14 tiles arrived: 8 holes of about 70 m per
  map): hkisland 4.14 M dense corners, hkairport 7.32 M.
- Full map "so we have the same reference": the two flight areas have separate local frames (the truth of each
  area uses its own origin), so the whole downloaded box is one fixed box per frame: hkairport (-12,600, -35,900,
  34,900, 12,500) m = 2,299 km2 and hkisland (-34,900, -12,500, 12,600, 35,800) m = 2,294 km2
  (`mapdef.py`, tag `box`; both hold both flight areas; the chunk grid of the squares is reused). The lead started
  `maps_build.sh <area> -` for both, after `--redo-filled` for the 14 tiles.

## 10.52 Descriptor study round 3 merged: denser corners, 8-byte code, per-query rule (2026-11-27)

[sat_desc.md](sat_desc.md) section 10 (agent "desc"); the decision counts recounted by the lead from the nine
tables `results/ds-r3-<flight>-<variant>-queries.csv`, all agree. Development data: AMtown01 tune, AMtown02,
AMvalley01 (everything here was chosen on them).

- Density (ORACLE, agent): repeated corners per image above chance: valley 20 / 79 / 169 / 250 at 12,000 / 30,000 /
  60,000 / 100,000 Harris corners per km2; town 63 / 155 / 296 / 472. SuperPoint key points are weaker than Harris
  (valley 54 at 30,000).
- Best variant: 30,000 corners per km2, the 8-byte binary code in the vote test and the count, and a decision rule
  per query (accept the first hypothesis if its code count is beyond the 1e-7 tail fitted on the other hypotheses of
  its own list). At 2,460 km2, causal found / near / wrong / control answers:

| Flight | Old variant | Frozen 12,000 + 32-byte code | 30,000 + 8-byte code + per-query rule | Learned baseline, 100 tiles |
|---|---|---|---|---|
| AMtown01 tune (204) | 163 / 2 / 0 / 0 | 184 / 1 / 0 / 0 | 193 / 1 / 0 / 0 | 178 |
| AMtown02 (240) | 152 / 0 / 0 / 0 | 195 / 0 / 0 / 1 | 199 / 0 / 0 / 0 | 192 |
| AMvalley01 (405) | 19 / 0 / 0 / 0 | 59 / 0 / 1 / 1 | 103 / 7 / 0 / 0 | 320 |

- The valley's vote is still the limit: true place in the list for 132 of 405 at 30,000 per km2.
- Cost: lookup candidates 20 G per query at 2,460 km2 on the town; 36-39 s per query with other jobs on the GPU
  (about 20 s alone, agent's estimate); map 7.8 MB per km2 on disk for the 30,000 pieces.
- Code bits in the lookup key were not built (a sign bit loses half of the true triples; ceiling of the saving 40%).
- Below 60 m above ground the footprint is 0.0037 km2 and the repeated share equals chance.
- Next (round 4, started): the frozen test of this variant on HKisland01, HKisland_GNSS01 and the even VPAIR
  segments; then pairs with the code on the valley (a pair survives with p squared, a triple with p cubed).

## 10.53 Full Hong Kong maps built (2026-11-27 23:30)

`maps_build.sh hkisland -` and `maps_build.sh hkairport -` (lead; processor only; 5 processes): every one of the
160,388 chunks of each box is done (0 missing). hkisland box (2,294 km2): 21,016,110 dense corners, done 20:48;
hkairport box (2,299 km2): 21,044,803 dense corners, done 23:28. Products (corners at 5,000 and 12,000 per km2,
pieces, count set, 32-byte codes) under `data/work/demos/aerial/maps/<area>/` with the tag `box` (32 and 33 GB per
area with the smaller squares). No run uses them yet: the frozen tests of round 4 use the 484 km2 square, as the
old-variant runs did.

## 10.54 Descriptor study round 4 merged: the frozen test on new ground fails (2026-11-28)

[sat_desc.md](sat_desc.md) sections 11 and 12 (agent "desc"); part A recounted by the lead from
`results/ds-r4-<flight>-queries.csv`, all agree. Pre-registration 0ed7d1d (2026-11-27 22:08) before the results
(00:29). Frozen variant of round 3: 30,000 Harris corners per km2, 8-byte code, per-query tail rule 1e-7.

| Flight | Queries; map | True place in the best 300 | Found (main rule) | Wrong | Control answers | Old variant | Learned baseline, 100 tiles |
|---|---|---|---|---|---|---|---|
| HKisland01 | 212; 484 km2 | 19 | 4 | 0 | 0 | 0 | 95 |
| HKisland_GNSS01 | 211; 484 km2 | 6 | 1 | 1 | 1 | 0 | 113 |
| VPAIR, even segments | 156; 1,018 km2 | 30 | 22 (one view; causal 25) | 0 | 0 | 23 | 85 |

- The per-query rule fails once: one HKisland_GNSS01 query is answered 9.8 km away with a tail value of 2e-12, and
  the same query is answered on the control.
- Deviation on VPAIR (forced, post hoc): a kernel takes at most 2,144 query corners; the strongest 2,144 were kept
  (an image has a median of 2,671 at 30,000 per km2).
- Pairs (B1, ORACLE count, agent): no gain. On the valley 9-15% of the corners repeat (town: 34-39%); pairs raise the
  true votes but the chance votes grow 10-30 times faster; true votes per million chance votes: town triples 28-42,
  valley triples 0.0, valley pairs 0.2. The pair vote was not run.
- Reading of the lead: the corner tuple hash, with or without codes, works where a third or more of the corners
  repeat (built-up ground) and fails where a tenth repeat (valley, rocks and sea, fields). The code improves the
  order and the decision, not the vote. Open direction for the user: better-repeating landmarks, or votes from
  single corners with their code (the usual feature-lookup paradigm), or the built-up scope as the stated limit.

## 10.55 Count for votes from single corners merged (2026-11-28)

[sat_desc.md](sat_desc.md) section 13 (agent "desc"; ORACLE count from the caches, development flights only; the
lead read the table `results/ds-r5-single.csv`, which agrees with the report). Each query corner is matched to
every map corner whose 8-byte code is within Hamming distance 19 (1/1024 of the chance pairs on the town); a match
votes for 4 headings; bins of 5 m and 10 deg; "best chance bin" from a Poisson tail over all bins of the map.

| Flight | Corners per km2; map | True votes (median) | Best chance bin (Poisson) | Queries above it | Tuple vote today: true place in the list |
|---|---|---|---|---|---|
| AMtown01 tune | 30,000; 2,460 km2 | 63 | 6 | 100% | 203 of 204 |
| AMtown02 | 30,000; 2,460 km2 | 69 | 6 | 96% | 215 of 240 |
| AMvalley01 | 30,000; 2,460 km2 | 47 | 8 | 80% | 132 of 405 |
| HKisland01 | 30,000; 484 km2 | 9 | 6 | 53% | 20 of 212 |
| HKisland_GNSS01 | 30,000; 484 km2 | 14 | 6 | 68% | 6 of 211 |
| VPAIR, even segments | 30,000; 1,018 km2 | 107 | 9 | 87% | 30 of 156 |

The count is optimistic: chance votes are clumped (scaling study, S3), true votes spread over neighbouring bins,
and the chance share on new ground is 2-4 times the town's. Cost: 3 million to 0.6 billion matches per query at
2,460 km2; a Hamming index is needed. This is the usual order (feature lookup, then a geometric vote); whether to
go there is the user's decision. No agent is running; the next step waits for that decision.

## 10.56 Descriptor study round 6 merged: tuple selection by features, vote from single corners (2026-11-28)

[sat_desc.md](sat_desc.md) section 14 (agent "desc"); the lead read the summary tables (`ds-r6-t-summary.csv`,
`ds-r6-s-summary.csv`), not the per-query files (token economy). Development flights only.

- Tuple selection by features (user's idea; ORACLE count at 30,000 corners per km2; gain in true votes per chance
  vote against nearest neighbours, triples / pairs): similar codes 0.4-1.2; dissimilar codes 0.5-2.0; rare codes
  2.1 / 2.1 on the valley, 12.6 / 2.9 on VPAIR; strongest 30% of the corners 1.8 / 2.4 on the valley, 6-8 on
  HKisland, 7.5 on the town. No rule reaches 3 times on the valley; on HKisland the median query still has 0 true
  tuples. The self-test of repeatability was not done.
- Vote from single corners (625 km2, every 5th query, brute force): AMvalley01 (81 queries): true place in the best
  300 for 61 and first for 57, against 29 and 28 with the tuple vote; but the per-query rule accepts 24 against 22
  (0 wrong, 0 control answers). Town flights: about equal to the tuple vote. Time 28-39 s per query with three jobs
  on the GPU. The frozen test on Hong Kong and VPAIR was not run (the agent's rule: only after a clear gain in found
  queries).
- Reading: single corners repair the vote on the valley; the decision rule is now the limit, because the tail it
  fits comes from a list chosen by the same code matches. A chance level from outside the list is needed.

## 10.57 Descriptor study round 7 merged: no safe decision rule for the single-corner vote (2026-11-30)

[sat_desc.md](sat_desc.md) section 15 (agent "desc"; summary table read by the lead). On the stored round-6 lists
(every 5th query, 625 km2): a chance level from random poses and a binomial model both accept the first hypothesis
of almost every control list (77-81 of 81 on the valley, all on the town flights), so they are unsafe; the
agreement of two views alone accepts nothing on the subsample (no partner at that spacing); the second geometric
check was not tried. The only clean rule stays the per-query tail rule: 24 of 81 on the valley (tuple vote 22). A
Hamming index does not pay at radius 19 of 64 bits. The frozen test on Hong Kong and VPAIR was not run.
Reading of the lead: the vote from single corners brings the true place first (57 of 81 on the valley) but no rule
tested can tell it from the best chance place; chance code matches clump on repeated structures.

## 10.58 Descriptor study round 8 merged: tighter tolerances give nothing; the single-corner vote works on the full valley sequence (2026-11-30)

[sat_desc.md](sat_desc.md) section 16 (agent "desc"; user decision of 2026-11-30: tighter bounds and the two cheap
checks as the last steps on natural ground). The lead recounted the valley counts of part B1 from
`results/ds-r8-r8s-AMvalley01-queries.csv`; the other numbers are the agent's recount.
- Tighter tolerances (8-byte-code tuple variant, every 5th query, 625 km2): the position error of true corner
  matches is 1.3-1.5 m (median) and 2.7-2.8 m (95 %), so the present bounds are already at the corner error. No
  tighter side tolerance, direction tolerance or vote bin adds an answer; Hamming 25 adds 1 answer on the valley
  but gives 1 wrong place and 1 control answer. Side tolerance 1.5 m is a speed option only (half the time, 2-3
  answers fewer per flight).
- Single-corner vote on all 405 valley queries (625 km2): per-query rule 149 found, two views alone 81, union
  (causal) 185; 0 wrong, 0 control answers; true place first for 277. Tuple vote on the same queries: 108 / 112.
  Learned baseline at 2,460 km2: 320. About 29 s per query (brute force).
- Second geometric check on the single-corner lists (every 5th query): valley 27-30 found (per-query rule 24),
  0 wrong, 0 control.
- Not run: the frozen test on Hong Kong and VPAIR (the user's decision), the map of 2,460 km2.

## 10.59 Descriptor study round 9 merged: frozen test of the single-corner vote on all development flights (2026-11-30)

[sat_desc.md](sat_desc.md) section 17 (protocol committed before the runs; user decision of 2026-11-30). Method
frozen as round 8 part B1. The lead recounted the counts below from `results/ds-r9-r9s-<flight>-queries.csv`.
Causal union, found / wrong (tuple vote with codes, causal; learned baseline K = 100):
- HKisland01 (212, Hong Kong map of 484 km2): 23 / 1 (4; 95). The wrong place comes from the one-view rule.
- HKisland_GNSS01 (211): 5 / 0 (1; 113).
- VPAIR even segments (156): 73 / 0 (25; 85).
- AMtown02 (240, 625 km2): 199 / 0 (205; 192). AMtown01 tune (204): 190 / 0 (200; -).
- AMvalley01 (405, round 8): 185 / 0 (112; 320).
0 control answers on every flight. True place in the best 300: HKisland 101 and 109, VPAIR 107 (tuple vote 19, 6,
30). Deviation: the Hong Kong map is the 484 km2 box of round 4, not 625 km2. Not run: the valley at 2,460 km2.

## 10.60 Cost study of the single-corner vote merged: 29 s to 0.59 s per query, same answers (2026-12-01)

[sat_corner_cost.md](sat_corner_cost.md) (agent "cost"; summary table `results/ds-r10-summary.csv` read by the
lead). Exact options, off by default, in `scripts/aerial/ds_r10_vote.py` (`--fused --f32 --ctl-reuse --dense`): one
GPU kernel for the code test and the headings, bank in float32, control list from the same matches, bincount
instead of a sort. AMvalley01, 405 queries, 625 km2: vote stage 29.0 s to 0.59 s (median), same counts as round 8
(causal 185 found, 0 wrong, 0 control; first 277; best 300 311). The verification on the CPU (0.57 s) is unchanged,
total about 1.2 s. Rejected: coarse-to-fine and thinned map (lose the list), strongest 250-400 query corners (199
found on the valley but 2 control answers).
