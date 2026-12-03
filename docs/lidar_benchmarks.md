# LiDAR benchmarks, stage 2: protocol (written 2026-12-03, before any run)

Protocol only; nothing of this document has run. Stage 1 (KITTI, map and queries inside one sequence) is in
[kitti_baselines.md](kitti_baselines.md). The papers' set-ups are from `docs/benchmark_datasets.md` (branch
`benchmark-datasets`). Common rules: ground truth only in the map builder and the evaluator; development data chosen
before any run (our values for a new scanner, baseline thresholds, any fine-tuning); each test sequence run once per
method variant with frozen values; labels found (2 m, 5 deg) / near / wrong place (beyond 15 m), no in-map label by
distance; control queries against the map of another sequence; one job at a time, at most 6 cores, 10 GB per job
(KISS-Matcher: 32 GB, alone).

## A. KITTI loop closure (Scan Context, STD, BTC, BEVPlace++ papers)

- **Task**: every scan queries the map of all earlier scans except the most recent ones (no map / query split).
  Exclusion and revisit distance as each paper: Scan Context 50 nodes, revisit 4 m; BEVPlace++ 100 frames, 5 m,
  SemanticKITTI poses; STD and BTC key frames of 10 accumulated scans, revisit 20 m (STD, outdoor). Main row: the
  BEVPlace++ rule (100 frames, 5 m), with SemanticKITTI poses (primary since 2026-12-03); each paper's own rule as a
  second row of its method.
- **STD and BTC with their own key frames**: 10 consecutive scans joined by scan-to-scan GICP odometry (the walk
  odometry of the Spires bench; no ground truth reaches the query), one descriptor set per key frame.
- **Test**: 00, 02, 05, 06, 08 (BEVPlace++; Scan Context and STD report 00, 02, 05, 08). **Development**: 07, 09, 13,
  15, 16, 18 and the negatives 03, 04, 10 (as stage 1); the stage-1 thresholds are not reused (other task); new
  thresholds at zero wrong places on development.
- **Metrics**: precision-recall over all queries with a revisit, maximum F1, average precision, recall at 100%
  precision (the papers'), plus found / near / wrong and time per query.
- **Ours**: the map grows with the walk; the engine has no incremental map. Proposal: block-causal map, rebuilt every
  100 frames from the keyframes (2 m) older than the exclusion window; the queries of a block use the latest map.
- **Missing adapters**: block-incremental maps for ours and the baselines (Scan Context, BEVPlace++, EgoNN: a growing
  descriptor table; STD / BTC: an "add key frame" command in `runner.cpp`; KISS-Matcher: map rebuilt per block, too
  slow: every 10th query only or no row).
- **Cost**: about 14,700 queries per method (five sequences); ours 150 map builds (10-150 s each) plus 95 ms per
  query: about 5 h; baselines 0.5-2 h each; KISS-Matcher about 12 h for every 10th query. Disk: caches under 5 GB.

## B. MulRan (on the T9: DCC 01-03, KAIST 01-03, Riverside 01-03; Sejong not downloaded)

- **Test, as the papers**: loop closure inside KAIST 01, 02, 03, DCC 03, Riverside 02 (LoGG3D-Net: revisit 3 m, the
  last 90 s excluded; Scan Context++: KAIST 03, Riverside 02); cross-session DCC 01 -> 02 and Riverside 01 -> 02
  (HOTFLoc++: map session 01, queries 02, 5 m and 20 m, success 2 m / 5 deg). Sejong 01 -> 02 (EgoNN, BEVPlace++,
  Scan Context++) after its download (24 GB zipped).
- **Development**: Riverside 03 (loop closure) and Riverside 01 -> 03 (cross-session). Our front-end values for the
  Ouster OS1-64 (ring count, range) only there; thresholds of the baselines there.
- **Data notes** (README on the T9): the first stamp of KAIST01 has no scan; the last scans of DCC03 (0 bytes),
  KAIST01 and Riverside02 (partial) are dropped.
- **Missing**: a MulRan reader (Ouster `.bin` float32 x, y, z, intensity; `global_pose.csv` at the scan stamps by
  interpolation; the LiDAR-to-base extrinsic of the MulRan calibration page, not in the folders); EgoNN's MulRan
  loader settings (ground cut -0.9 m) exist.
- **Cost**: 70,500 scans (1 MB each, 107 GB on the T9); queries every 1 m of travel (about 20,000); per method 1-4 h,
  ours about 4 h, KISS-Matcher only cross-session with every 10th query.

## C. NCLT (BEVPlace++ global localisation)

- **Test**: map 2012-01-15; queries 2012-02-04, 2012-03-17, 2012-06-15, 2012-09-28, 2012-11-16, 2013-02-23 (BEVPlace++
  Table IV recall@1 at 5 m and success within 2 m / 5 deg). **Development**: queries 2012-05-26 and 2012-08-20
  against the 2012-01-15 map (sessions of Scan Context and STD, not of BEVPlace++); 2013-04-05 kept as a spare.
- **Missing**: an NCLT reader (`velodyne_sync` HDL-32E packets as stored, `ground_truth` per session, body-to-LiDAR
  extrinsic), a query sampling rule (BEVPlace++: nv; proposal every 1 m of travel).
- **Cost**: 10 sessions, 252 GB on the T9 (33,600 scans per session); queries about 6 x 3,000; per method 1-3 h.
  Indoor parts of the campus (useful for the hand-held question).

## D. Map-size study (proposal, not run)

- **Design** (as the 500 km distractor test of [cross_dataset.md](cross_dataset.md)): a fixed query sample (1,000
  queries each of KITTI 00, MulRan DCC 02, NCLT 2012-02-04) against its own map plus distractor maps of the other data
  sets on disk (KITTI 00-21, MulRan, NCLT, Boreas, Wild-Places, Spires TLS), each placed in a disjoint frame. Map size
  steps: own map only (3-6 km), 10, 30, 100, 300 km of map path (about 15,000 to 450,000 map scans). Per method and
  step: found / wrong place, control answers, time per query (stages), map memory, map build time; fit of found,
  time and memory against the map size (power law; log-log slope).
- **Which methods at which size** (10 GB host rule, GPU 32 GB shared): ours to about 250 km (the 23-bit object index and
  the 10 GB build limit, cross_dataset.md); Scan Context and BEVPlace++ global descriptors to 300 km (BEVPlace++ needs
  its local features only for the first candidate: 32 KB global descriptor per scan, 14 GB at 450,000 scans, so
  stored on disk and paged); EgoNN to about 100 km (70 KB per scan); STD / BTC to about 30 km (descriptor tables
  grow with every key frame); KISS-Matcher not beyond the own map (stage 1: over 10 GB at 3.4 km).
- **Cost**: descriptors of all map scans once per method (450,000 scans x 6-95 ms: 1-12 h per method), queries 3,000
  per step x 5 steps; total about 2-3 days of machine time at 6 cores; disk 50-150 GB of caches on the internal drive.
- **Open choices for the lead**: (1) the query data sets and the step sizes; (2) whether Wild-Places submaps (forest,
  already downsampled) and the Spires TLS views count as distractors of a car map; (3) the order: MulRan and NCLT
  first, then the map-size study on top of them.
