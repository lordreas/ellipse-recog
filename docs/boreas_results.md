# Boreas: first results

Status: first main run (`m1`) on sets A, B and B2; numbers filled in from
`data/work/runs/merged-m1/report.md`. Condition sets (C, D) and the not-in-map
set (E) need sequences that are not on disk yet.

## Setup in one paragraph

Map: outbound leg of `boreas-2020-11-26-13-58` (2,237 keyframes, one per 2 m).
Queries are single frames (one LiDAR scan with its paired image), no pose
prior. **A**: `2020-12-01` driving the same direction (451); **B**: return leg
of the map session, opposite direction, same day (339); **B2**: `2020-12-01`
opposite direction (339). Every method returns one pose and a score; the
runner refines a copy with one common ICP; both are scored against ground
truth. Levels: *place* = within 15 m; (2 m, 5°); (0.5 m, 5°); (0.25 m, 2°).
Back-end budget 2 s. The ground truth is good to about 5 cm (ICP from the
true pose moves it by 4.8 cm median), so the 0.25 m level is meaningful.
Caveat: the method groups ran in parallel on a loaded machine (load average
25-37 on 16 cores), so absolute times are inflated and budget-limited methods
may be slightly handicapped.

## Methods in the tables

| row | what it is |
|---|---|
| `keyframe_oracle` | reference: nearest map keyframe with the true orientation (the ceiling for retrieval-only methods) |
| `scan_context`, `scan_context_top50` | Scan Context, 10 (original) or 50 ring-key candidates |
| `btc`, `std` | released BTC / STD cores, upstream outdoor configs, single scans, their plane ICP off |
| `visual` | whitened GeM-DINOv2 retrieval (top 50), SuperPoint + LightGlue, PnP; forward camera only |
| `ours_l1`, `ours_l2_*`, `ours_l3*` | the tuple hash **as ported** (merged-map tuples), on L1 LiDAR corners, L2 image corners (rgb/desc/dino/clip), L3 LiDAR objects (geom or CLIP) |
| `feature_first_*`, `association_*` | group-1 baselines on the same landmark maps |
| `ours_l3*_kfq*` | **improvement milestone, not the ported method**: keyframe map tuples + map-rule query pool (+ triangles for `kfq3`) |

RESULTS_TABLES

## Comparison with published numbers

None of the published Boreas numbers uses our task exactly (single frame, no
prior, pose accuracy, opposite-view sets); the closest are listed in
[boreas_published_numbers.md](boreas_published_numbers.md).

COMPARISON

## Findings and ideas

FINDINGS

