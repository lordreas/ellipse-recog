# Pass criteria for a paper (user, 2026-12-04)

The LiDAR place recognition method goes to a paper when all of these hold.

1. **No false positives of our method.** Zero wrong places (answers beyond 15 m) and zero control answers (answers
   for a query whose place is not in the map), on every data set.
2. **Better than most baselines.** Our method finds more than most baselines on most data sets. A loss by a small
   margin on some data sets is acceptable if we can explain it.
3. **Run time better than all baselines**, front-end plus engine plus decision, per query.
4. **One unified architecture.** The same engine, vote and decision rule on every data set, ideally with the same
   landmark types. A choice of landmark type by problem class is acceptable (clusters for 3-D problems, top-view
   corners for planar driving scenes): it shows the flexibility of the method.
5. **Accumulation is an option only.** The main row of our method is a single view, compared with single-view
   baselines. The rolling window (several views along the path) is reported as an extra row.
6. **Tuning is equal for all methods.** The baselines have one acceptance threshold per data set, set on development
   data; our method may be set per data set in the same way. In addition, every method is reported with one single
   setting for all data sets.

Per-data-set settings of our method that are always allowed: sensor-level values (ring spacing, point density,
sensor height, range, single scan or short submap for a sparse hand-held scanner).

## State on 2026-12-04 (before the unified-method test)

| Criterion | State |
|---|---|
| 1. No false positives | not met: 1 wrong place on KITTI loop closure, 1 on MulRan loop closure, 2 on NCLT; 1 control answer on KITTI |
| 2. Better than most baselines | met on KITTI and MulRan; narrowly behind fine-tuned BEVPlace++ on Oxford Spires (single view); a clear loss on NCLT |
| 3. Run time | met on the workstation and on the Jetson for the rows measured; a common run on a quiet machine is owed |
| 4. One architecture | not met: landmark types, list length and decision rule differ between the data sets |
| 5. Accumulation as an option | rolling-window row exists for Oxford Spires only |
| 6. Equal tuning | baselines: per-data-set thresholds; rows with one setting for all data sets do not exist yet |
