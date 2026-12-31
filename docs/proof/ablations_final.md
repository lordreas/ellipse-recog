# Ablations of the final design: which parts show an effect (2026-12-30 / 31)

Question (user, 2026-12-30): "If we cannot show that it has an effect or improves something, we shouldn't have it in
the method. That's why we do the ablations." The audit `kb/review/component_effects_2026-12-30.md` (paper repository)
lists 90 parts of the method and the evidence for each. This document runs the ablations that the audit found
missing, on development data only, and gives a verdict for each part. No default changes here: a part without an
effect is a candidate for removal, not removed.

## 1. Plan (written before the first run)

### 1.1 Rule of the verdict (fixed before any number of this document was computed)

- **effect shown**: the TP count changes by more than 2 % of the baseline on at least one of the two sets, or the
  FPs at a wrong place (W) change, or the control answers change, or (only for parts that exist for speed or
  memory) the time per query or the map memory changes by more than 10 %.
- **no effect on this sample**: otherwise.
- For group A (recounts on the stored development rows) "the two sets" are replaced by the development row groups
  of `f_from_map.md` 4.2; the same thresholds apply per group.

### 1.2 Sample, decision, commit

- **Sample** (as `sensitivity.md` section 2, the same tooling `scripts/proof/sensitivity.py`): NCLT 2012-05-26
  against the map 2012-01-15 (control: the same drive against the KITTI 00 map) and MulRan Riverside03 against
  Riverside01 (control: against DCC01). 1,000 own queries per set (seed 20261226, the sample of the tilt test) and
  all control queries (564 NCLT, 531 MulRan). Single scan. Query landmarks from the stored landmark cache.
- **Decision**: the final decision, answer iff S >= 3, G >= 3 and Fc >= 3, with the statistics of the map's own
  views. For every variant that changes the counts of the views, the map-only step runs again on both maps of the
  set with the changed engine (the thresholds always come from the changed map's own views).
- **Baseline**: the stored default of the sample with the final decision (`fc_recount.md` item 5b): NCLT 797 TP /
  1 FP / 0 W, 0 control answers; MulRan 279 TP / 174 FP / 0 W, 0 control answers. The default run of this document
  must reproduce the stored rows exactly (pick, counts, pose, views); otherwise no ablation runs.
- **Metric**: TP = answer within 2 m and 5 deg of the truth; FP = every other answer; W = FP more than 15 m off.
  Stored truth (MulRan Riverside03 has many FPs within 15 m at every setting: the truth offset of that drive,
  `truth_corrected.md`).
- **Commit**: branch `exp/ablations-final` from `devel` 024a16a6.
- **Development data only**: the six car test sets, the locked Road Trip routes and the held-out sets are not read.

### 1.3 Groups

- **A**: recounts from stored development rows, processor only (the decision with each test removed; the small
  rules of the tail; other audit rows with "recount" as the cheapest check).
- **B**: runs on the two-set sample through the shared GPU lock and the memory wrapper, one job at a time.
- **C**: front-end and map-build values on car data (audit list 3.2 item 7), as far as the time allows.

## 2. Group A: recounts from stored rows

Command (about 1 min, processor only; output `data/work/ablations_final/recount.json`, `recount.md`):

```
env -u PYTHONPATH uv run python scripts/proof/ablations_recount.py run
```

Rows: the development row groups of [f_from_map.md](f_from_map.md) 4.2, read with its own functions (the same
filters). Single scan: Road Trip city route and short road (per direction), KITTI loop closure dev, MulRan Riverside03
loop closure, MulRan Riverside03 against Riverside01, NCLT 2012-05-26 and 2012-08-20 against 2012-01-15; 35,293 own
car queries + 3,541 control queries + 39,033 Road Trip queries. Accumulated: Road Trip with the stored odometry
repair only (39,033 queries; the car accumulated rows hold no object count). Every variant computes S, G, O, F and Fc
again from the stored raw values s, g, o and the stored map views.

**Check.** The base variant (final decision) gives the decision of f_from_map variant V3 on every row of every group
(12 of 12 groups equal, 0 rows differ): single scan 37,730 TP / 958 FP within 15 m / 2 W / 0 control answers,
accumulated 26,556 / 12 / 0 / 0, as f_from_map.md 4.1.

### 2.1 Totals

Entries: TP / FP within 15 m / W / control answers; rows whose decision differs from the final decision; TP change
against the final decision over all groups. No row of any variant was answered without a stored object count.

| Part (audit row) | Variant | Single scan | changed rows | TP change | Accumulated (Road Trip) | changed rows |
|---|---|---|---|---|---|---|
| - | final decision | 37,730 / 958 / 2 / 0 | 0 | 0 | 26,556 / 12 / 0 / 0 | 0 |
| D2 count test S | S removed (G, Fc kept) | 38,083 / 1,028 / 2 / 0 | 512 | +0.94 % | 26,556 / 12 / 0 / 0 | 58 |
| D3 lead test G | G removed (S, Fc kept) | 37,964 / 1,025 / **42** / 0 | 366 | +0.62 % | 26,556 / 12 / 0 / 0 | 3 |
| D4 third test Fc | Fc removed (S, G kept) | 37,866 / 983 / **10** / 0 | 169 | +0.36 % | 26,557 / 12 / **5** / 0 | 6 |
| D5 calibration of F | F >= 3 in place of Fc >= 3 | 37,777 / 962 / 2 / 0 | 51 | +0.12 % | 26,557 / 12 / **1** / 0 | 2 |
| D8 Lomax tail | plug-in exponential tail | 37,759 / 966 / **9** / 0 | 46 | +0.08 % | 26,556 / 12 / 0 / 0 | 1 |
| D9 floor 0.25 of sigma | no floor | 37,730 / 958 / 2 / 0 | 0 | 0 | 26,556 / 12 / 0 / 0 | 0 |
| D10 case m = 0 | sigma = 0.25 in place of 1 | 37,730 / 958 / 2 / 0 | 0 | 0 | 26,556 / 12 / 0 / 0 | 0 |
| D12 level 1e-3 | 1e-2 | 38,900 / 1,241 / **48** / 0 | 1,733 | +3.10 % | 26,557 / 12 / **2** / 0 | 48 |
| | 3e-3 | 38,304 / 1,104 / **11** / 0 | 831 | +1.52 % | 26,556 / 12 / **1** / 0 | 18 |
| | 3e-4 | 36,899 / 804 / **0** / 0 | 987 | -2.20 % | 26,524 / 12 / 0 / 0 | 32 |
| D1 thresholds per map | one set of tails from the views of all development maps pooled | 29,106 / 418 / **0** / 0 | 9,176 | -22.86 % | not computed | - |

### 2.2 Per group (TP change against the final decision; the rule of 1.1 applies per group)

| Group | final TP / near / W | S removed | G removed | Fc removed | exp tail | pooled tails |
|---|---|---|---|---|---|---|
| RT short road, same | 775 / 0 / 0 | 0 % | 0 % | 0 % | 0 % | -0.1 % |
| RT short road, opposite | 628 / 0 / 0 | 0 % | 0 % | 0 %, W +1 | 0 % | -2.7 % |
| RT city route, same | 20,515 / 5 / 2 | 0 % | 0 % | 0 %, W +6 | 0 % | -4.1 %, W -2 |
| RT city route, opposite | 2,612 / 0 / 0 | 0 % | 0 % | 0 %, W +1 | 0 % | -12.0 % |
| KITTI loop closure dev | 1,660 / 0 / 0 | +1.9 % | +0.4 %, W +1 | 0 % | +0.3 %, W +7 | -4.0 % |
| MulRan Riverside03 loop closure | 2,013 / 0 / 0 | **+4.0 %** | +0.4 % | 0 % | 0 % | -0.3 % |
| MulRan Riverside03 against Riverside01 | 1,499 / 947 / 0 | **+5.1 %** | +2.0 %, W +39 | **+2.1 %** | +0.5 % | -45.6 % |
| NCLT against 2012-01-15 | 8,028 / 6 / 0 | **+2.1 %** | **+2.4 %** | +1.2 % | +0.2 % | -83.3 % |

### 2.3 Small rules of the tail: how often they are active

- **D9 floor 0.25**: over 204 development maps (single-scan maps, loop-closure block maps, accumulated Road Trip
  maps) and four tails each (count b, lead l, object count o, F of the views), the raw mean excess is below 0.25 only
  for the tail of F on 8 KITTI loop-closure block maps (blocks 2-4 of KITTI 03, 13, 16, 18). Switching the floor off
  changes no answer (table 2.1).
- **D10 m = 0** (no view above the 90 % value): occurs on 0 of 204 maps for each of the four tails. Identity on the
  data.
- **D13 at least 20 views**: the smallest development map that answers queries has 24 views; no stored development
  query faces a map with fewer than 20 views. Identity on the data.
- **D14 views with at least 10 landmarks**: on the four maps of the sample (NCLT 2012-01-15, KITTI 00 control map,
  MulRan Riverside01, DCC01) the smallest view holds 11, 155, 30 and 162 map landmarks: no view is dropped by the
  rule. Identity on the data.
- **A9 at least 100 accumulated views**: the accumulated Road Trip maps hold thousands of views; the rule does not
  bind on the development rows (the car accumulated rows hold no object count, so they cannot be recounted with Fc).

### 2.4 Verdicts, group A

| Part | Verdict | Note |
|---|---|---|
| D2 count test S | effect shown | removing S raises TP by 4.0-5.1 % on MulRan and 2.1 % on NCLT and adds 70 FPs within 15 m, but adds no W and no control answer on the development rows: S costs TP here without removing a W |
| D3 lead test G | effect shown | removing G adds 40 W (39 on MulRan across sessions) |
| D4 third test Fc | effect shown | removing Fc adds 8 W (single scan) and 5 W (accumulated) |
| D5 calibration of F | effect shown | F >= 3 adds 1 W (accumulated) for +47 TP (single scan) |
| D8 Lomax tail | effect shown | the plug-in tail adds 7 W (KITTI) |
| D9 floor 0.25 | no effect on this sample | active on 8 of 816 tails, changes no answer |
| D10 case m = 0 | no effect on this sample | never active |
| D12 level 1e-3 | effect shown | a required value: W 48 at 1e-2, 11 at 3e-3, 0 at 3e-4 with -2.2 % TP |
| D13 20-view minimum | no effect on this sample | never active |
| D14 views >= 10 landmarks | no effect on this sample | never active on the sample maps |
| D1 thresholds per map | effect shown | pooled tails lose 23 % TP (NCLT -83 %) and remove the 2 W |

## 3. Group B: runs on the two-set sample

Commands (outputs under `data/work/ablations_final/`: `res/`, `views/`, `time/`, `summary.json`, `table.md`):

```
scripts/proof/ablations_chain.sh < jobs.txt                          # lines "<variant> <set>" or "time:<variant> <set>"
env -u PYTHONPATH uv run python scripts/proof/ablations_final.py table
```

Code: branch `exp/ablations-final` = devel 024a16a6 plus three engine options whose defaults leave every answer
unchanged (section 3.1). The numbers do not include the engine changes of devel 0f98a1b5 (gate removed, query limit,
unread entries, decision inside the engine).

### 3.1 Engine options added for the ablations (off by default)

| Option | What it does | File |
|---|---|---|
| `extra.one_grid = true` | only grid 0 enters the choice of the 50 hypotheses (the top bins of grid 1 are not read) | `gpu/backend_tri.py` |
| `extra.final_refit = false` | the answer pose (and the pose of the count check) is the pooled fit, not the final refit on the matches | `gpu/backend_tri.py` |
| `extra.fit = 'gravity'` | the pooled and final fits turn about z only (heading and 3-D translation), not 6-DoF (the option existed for the CPU engine; now also in the kernels: flag `g_fit_gravity` in `block_fit2`) | `gpu/cuda/triples.cu`, `gpu/backend_tri.py`, `gpu/tri_config.py`, `core/engine.py` |

All other variants are configuration values (`extra.regroup`, `extra.max_candidates`, `engine.fit_radius`,
`engine.max_span`, `engine.min_span`, `engine.order_slack`, `engine.neighborhood_radius`, `map_select.drop`,
`gpu.lookup` sub-cell order, `extra.query_select`, `lmrule.pick`), the moved copies of the count check as a module
constant of the script process (as in sensitivity.py), and, for one landmark type, maps and queries filtered to that
type (the map merge is per type, so the filtered map equals a map built from that type alone).

### 3.2 Check: the default run reproduces the stored rows

Default run with the three options off, against the stored default rows of the sensitivity study: NCLT own 1,000 of
1,000, control 564 of 564, MulRan own 1,000 of 1,000, control 531 of 531 queries with the same pick, the same five
counts, the same lead, the same object counts and the same pose (exact equality); the four map-only files are equal
in every array. Final decision: NCLT 797 TP / 1 FP / 0 W, MulRan 279 / 174 / 0, 0 control answers (= `fc_recount.md`
item 5b).

### 3.3 Results

Entries: TP / FP / W among the 1,000 own queries; control answers among 564 (NCLT) and 531 (MulRan) control
queries; TP change against the default; time = median wall time per own query in a second pass under the exclusive
GPU lock (default 3.45 ms NCLT, 2.97 ms MulRan; "-" = not timed, the part does not exist for speed); map GPU
memory = memory of the loaded map (engine map, lookup, count grid). Verdict by the rule of section 1.1.

| Part (audit row) | Variant | NCLT | ctl | MulRan | ctl | TP change NCLT / MulRan | time NCLT / MulRan (ms) | map MB NCLT / MulRan | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| - | default | 797 / 1 / 0 | 0 | 279 / 174 / 0 | 0 | 0 / 0 | 3.45 / 2.97 | 174 / 135 | - |
| R2, R3 regroup at 1.5 m and refit after it | regroup off | 799 / 1 / 0 | 0 | 280 / 167 / 0 | 0 | +0.3 % / +0.4 % | 3.09 / 2.64 | 174 / 135 | no effect on this sample (the regroup costs 0.33-0.36 ms, 10-11 % of the query time) |
| V4 second vote grid | grid 0 only | 808 / 1 / 0 | 0 | 264 / 172 / 0 | 0 | +1.4 % / **-5.4 %** | 3.34 / 2.93 | 174 / 135 | effect shown |
| R5 final refit | pose of the pooled fit | 789 / 1 / 0 | 0 | 240 / 136 / **1** | 0 | -1.0 % / **-14.0 %** | - | 174 / 135 | effect shown |
| R5 0.4 m pass of the final refit | final radius 0 (refit on all matches) | 801 / 1 / 0 | 0 | 285 / 179 / 0 | 0 | +0.5 % / **+2.2 %** | - | 174 / 135 | effect shown (the pass costs 6 TPs on MulRan) |
| R6 6-DoF fits | 4-DoF fits (heading, 3-D translation) | 740 / 0 / 0 | 0 | 289 / 152 / **4** | 0 | **-7.2 %** / +3.6 % | - | 174 / 135 | effect shown |
| C7 excess count | plain count (no moved copies) | 680 / 0 / 0 | 0 | 255 / 148 / 0 | 0 | **-14.7 %** / **-8.6 %** | - | 174 / 135 | effect shown |
| C9 turns of the moved copies | shifts only (5 copies) | 798 / 1 / 0 | 0 | 281 / 180 / 0 | 0 | +0.1 % / +0.7 % | - | 174 / 135 | no effect on this sample |
| C9 shifts of the moved copies | turns only (3 copies) | 778 / 0 / 0 | 0 | 266 / 162 / 0 | 0 | **-2.4 %** / **-4.7 %** | - | 174 / 135 | effect shown |
| C10 number of copies (8) | 4 copies (2 shifts, 2 turns) | 792 / 1 / 0 | 0 | 270 / 171 / 0 | 0 | -0.6 % / **-3.2 %** | - | 174 / 135 | effect shown |
| | 16 copies (8 shifts of 6 m, 8 turns of 40 deg steps) | 792 / 0 / 0 | 0 | 285 / 181 / 0 | 0 | -0.6 % / **+2.2 %** | - | 174 / 135 | effect shown |
| L5 candidate limit 4e6 | 2e6 | 797 / 1 / 0 | 0 | 279 / 174 / 0 | 0 | 0 / 0 | 3.66 / 2.97 | 174 / 135 | no effect on this sample |
| | 8e6 | 797 / 1 / 0 | 0 | 279 / 174 / 0 | 0 | 0 / 0 | 3.64 / 3.07 | 174 / 135 | no effect on this sample |
| | no limit | 797 / 1 / 0 | 0 | 279 / 174 / 0 | 0 | 0 / 0 | 3.59 / 3.13 | 174 / 135 | no effect on this sample (the limit never binds: largest 2.26 M candidates per query; 2e6 binds on 17 NCLT queries without a change) |
| V1 residual test 0.5 m | test off (1,000 m) | 797 / 1 / 0 | 0 | 279 / 174 / 0 | 0 | 0 / 0 | 3.47 / 2.96 | 174 / 135 | no effect on this sample (same answers, same time) |
| T4 largest side 40 m | no limit (1,000 m) | 797 / 1 / 0 | 0 | 287 / 181 / **1** | 0 | 0 / **+2.9 %** | 3.48 / 3.15 | 174 / 135 | effect shown (+8 TP and the W of query 5760 on MulRan) |
| T3 smallest side 4 m | 2 m | 792 / 0 / 0 | 0 | 283 / 169 / 0 | 0 | -0.6 % / +1.4 % | - | **242 / 205** | no effect on the answers; map memory +39 % / +52 % |
| | 0.01 m (0 is refused by the configuration check) | 795 / 0 / 0 | 0 | 279 / 170 / 0 | 0 | -0.3 % / 0 | 3.74 / 3.23 | **245 / 208** | no effect on the answers; map memory +41 % / +54 %, time +8 % / +9 % |
| T8a order slack 0.6 m | slack 0 (one order) | 796 / 1 / 0 | 0 | 265 / 168 / 0 | 0 | -0.1 % / **-5.0 %** | 3.23 / 2.84 | 174 / 135 | effect shown |
| T8a, T8b slack and the second order condition | every order (slack 100 m) | 798 / 1 / 0 | 0 | 279 / 174 / 0 | 0 | +0.1 % / 0 | 4.19 / 3.72 | 174 / 135 | no change of the answers; +21 % / +25 % time (the limit to 0.6 m saves time) |
| T2 both neighbours within 25 m | no limit (1,000 m) | 790 / 1 / 0 | 0 | 268 / 176 / 0 | 0 | -0.9 % / **-3.9 %** | 3.64 / 3.06 | 178 / 143 | effect shown |
| L3 stop list (20 %) | off (share 0) | 792 / 1 / 0 | 0 | 283 / 174 / 0 | 0 | -0.6 % / +1.4 % | 3.50 / 3.16 | **213 / 163** | effect shown (memory: the stop list saves 18-17 % of the map memory; time +1 % / +6 % without it) |
| F11 two landmark types | objects only | 153 / 0 / 0 | 0 | 71 / 83 / **5** | 0 | **-80.8 %** / **-74.6 %** | - | 59 / 84 | effect shown |
| | corners only | 715 / 0 / 0 | 0 | 272 / 182 / **1** | 0 | **-10.3 %** / -2.5 % | - | 133 / 79 | effect shown |
| L2 sub-cells of 0.8 m in cells of 1.6 m | cell-level read (`sub=0`) | 776 / 0 / 0 | 0 | 209 / 129 / **1** | 0 | **-2.6 %** / **-25.1 %** | 2.55 / 2.43 | 147 / 112 | effect shown |
| T6 order of the query triples (largest side first) | fewest map entries first (`query_select` rare) | 783 / 0 / 0 | 0 | 284 / 175 / **1** | 0 | -1.8 % / +1.8 % | - | 174 / 135 | effect shown (one W) |
| C11 pick = largest s of the 5 | pick = first of the 5 (rule a; view statistics with the same rule) | 801 / 0 / 0 | 0 | 269 / 173 / 0 | 0 | +0.5 % / **-3.6 %** | - | 174 / 135 | effect shown |

Every W in the table is a reversed-road query of MulRan Riverside03 (heading error 180 deg): 5760 (37.6 m) with
final refit off, 4-DoF fits, largest side off, corners only, cell-level read and the
triple order; 5754, 5757, 978 with 4-DoF fits; 5747, 5736, 5735, 960, 5722 with objects only. No control query is
answered in any variant.

### 3.4 Recounts on the default rows of the sample

- **C13 lead without a competitor** (g = s when no other place among the 5 candidates): 170 of 1,000 NCLT own
  queries (165 answered, all TP) and 3 MulRan own queries (2 answered, both TP); no control query. Refusing such
  queries instead would lose 165 TP on NCLT (-20.7 %) and 2 on MulRan: effect shown.
- **T10 at least 8 query landmarks**: no query of the sample has fewer than 8 landmarks (default; 12 / 2 queries
  with objects only). Identity on the sample: no effect on this sample.
- **Pose error of the TPs** (median / 90 %), NCLT: default 0.133 / 0.261 m, 1.41 / 2.58 deg; pooled pose (final refit
  off) 0.153 / 0.286 m, 1.43 / 2.65 deg; 4-DoF fits 0.157 / 0.341 m, 1.50 / 2.55 deg; refit on all matches 0.138 /
  0.272 m. MulRan: 1.68 / 1.90 m at every variant (the truth offset of Riverside03 dominates); 4-DoF fits lower the
  rotation error there (0.93 against 1.28 deg median).
- **TL1 type label**: not run again; `no_type.md` measured it on the same sample with the final decision
  (`fc_recount.md` item 5d): one type for all landmarks gives NCLT 814 / 2 / 0 (+2.1 %), MulRan 288 / 201 / 0 (+3.2 %)
  against 797 / 1 / 0 and 279 / 174 / 0, 0 W in both: effect shown (the label costs TP on this sample and lowers the
  FPs within 15 m; it is needed for the object count of the third test, D4).

## 4. Group C: front-end and map-build values

Commands (outputs under `data/work/ablations_final/c/`; the copied scans were deleted after the run):

```
scripts/proof/ablations_frontend_chain.sh        # extraction per setting, map builds, map-only steps, queries, table
env -u PYTHONPATH uv run python scripts/proof/ablations_frontend.py table
```

Car data only: MulRan Riverside03 against Riverside01 (control: against DCC01), the 1,000 own and 531 control
queries of the sample; single scan; final decision with the statistics of the rebuilt maps. The raw scans of every
map keyframe (1, 2 and 4 m spacing) and of every query (10,628 scans) were copied once from the NAS (about 25 min,
6 reading threads); then each front-end setting extracts the landmarks of all scans again with the GPU front-end
(16-28 s per setting), the two maps are built again with the unchanged map builder, and the map-only step and the
queries run as in group B. One setting took about 2.5 min in all (whole chain 48 min), so every value of the audit list 3.2 item 7 that a
parameter reaches was run.

**Checks.** The default extraction equals the stored landmark cache on every cached scan (0 of 10,628 scans differ,
bit for bit); the default maps built from it equal the stored maps Riverside01 and DCC01 in every array; the default
run gives 279 / 174 / 0, 0 control answers (= group B).

Entries: TP / FP / W among the 1,000 own queries; control answers among 531; map landmarks and map triples of
Riverside01; median landmarks per query.

| Part (audit row) | Setting | MulRan | ctl | TP change | map landmarks | map triples | query landmarks | Verdict |
|---|---|---|---|---|---|---|---|---|
| - | default | 279 / 174 / 0 | 0 | 0 | 96,225 | 3,253,510 | 358 | - |
| F2 lower end of the height band (0.3 m) | 0.15 m | 254 / 163 / 0 | 0 | **-9.0 %** | 96,529 | 3,278,010 | 355 | effect shown |
| | 0.6 m | 279 / 173 / 0 | 0 | 0 | 94,473 | 3,119,844 | 357 | |
| F2 upper end of the height band (6 m) | 3 m | 307 / 199 / **1** | 0 | **+10.0 %** | 82,277 | 2,776,829 | 322 | effect shown |
| | 12 m | 276 / 154 / 0 | 0 | -1.1 % | 110,113 | 3,966,781 | 373 | |
| F4 voxel (0.15 m) | 0.10 m | 285 / 174 / 0 | 0 | **+2.2 %** | 96,199 | 3,253,834 | 358 | effect shown |
| | 0.225 m | 265 / 158 / 0 | 0 | **-5.0 %** | 96,192 | 3,243,647 | 355 | |
| F6b footprint (at most 4 m) | 2 m | 276 / 182 / 0 | 0 | -1.1 % | 84,296 | 2,831,901 | 325 | no effect on this sample |
| | 8 m | 278 / 179 / 0 | 0 | -0.4 % | 102,420 | 3,455,588 | 368 | |
| F6b vertical extent (at least 0.25 m) | 0.125 m | 289 / 173 / 0 | 0 | **+3.6 %** | 98,543 | 3,287,550 | 364 | effect shown |
| | 0.5 m | 280 / 175 / **1** | 0 | +0.4 % | 88,738 | 3,070,098 | 334 | |
| F9 corner response threshold (0.1 of the ideal corner) | 0.05 | 272 / 200 / 0 | 0 | **-2.5 %** | 109,744 | 3,520,140 | 418 | effect shown |
| | 0.2 | 279 / 135 / **1** | 0 | 0 | 81,180 | 2,914,555 | 279 | |
| M1 keyframe spacing (2 m) | 1 m | 281 / 183 / 0 | 0 | +0.7 % | 137,004 | 6,191,276 | 358 | effect shown |
| | 4 m | 234 / 138 / **1** | 0 | **-16.1 %** | 71,495 | 1,976,785 | 358 | |
| M2 merge radius (0.6 m) | 0.4 m | 294 / 184 / 0 | 0 | **+5.4 %** | 116,104 | 3,274,026 | 358 | effect shown |
| | 0.9 m | 226 / 160 / 0 | 0 | **-19.0 %** | 71,204 | 3,007,829 | 358 | |
| M3 landmark seen from at least 2 keyframes | 1 | 290 / 182 / 0 | 0 | **+3.9 %** | 161,361 | 3,799,070 | 358 | effect shown |
| | 3 | 272 / 162 / **1** | 0 | **-2.5 %** | 67,141 | 2,796,764 | 358 | |

The W is the reversed-road query Riverside03 5760 (37.6 m, 180 deg) in four settings and query 973 (62.0 m, 180 deg)
at 4 m keyframes. No control answer in any setting. These are required values (a front-end or a map without them
cannot run); "effect shown" here means the answers depend on the value, not that the default is best: a lower top of
the height band (3 m), a smaller merge radius (0.4 m) and single-keyframe landmarks give more TPs on this one set,
some with one W more. This is a measurement on one development set, not a tuning.

Not run in group C: F8 one corner band in place of two and F10 the corner height (the GPU front-end has no parameter
for them: a code change), M4 map triples over all map landmarks instead of within one view (a code change in the map
build), F12 the DigiForests values (forest data, not car data), and the front-end values on NCLT (not car data).

## 5. Lists

### 5.1 Candidates for removal (no effect on this sample)

| Part | Evidence | Note |
|---|---|---|
| R2, R3 regroup at 1.5 m and the refit after it | TP +0.3 % / +0.4 %, W 0 / 0, FP 167 against 174 on MulRan | the regroup costs 10-11 % of the query time (3.45 against 3.09 ms NCLT) |
| V1 residual test 0.5 m | same answers on every query; same time | |
| L5 candidate limit 4e6 | never binds on the sample (largest 2.26 M candidates); 2e6 and no limit give the same answers | it may bind on large maps (median 2.0-3.6 M at 300-1,000 km, kb 14.4.2): not tested here |
| C9 turns of the moved copies | shifts only (5 copies) gives TP +0.1 % / +0.7 %, 0 W | the shifts are needed (turns only: -2.4 % / -4.7 %) |
| T3 smallest side 4 m | 2 m and 0.01 m: TP within 0.6 % / 1.4 %, 0 W | without it the map memory grows by 41 % / 54 % and the time by 8-9 %: keep it only as a memory limit and say so |
| F6b footprint at most 4 m | 2 m and 8 m within 1.1 % | |
| D9 floor 0.25 of the tail scale | active on 8 of 816 development tails; no answer changes | |
| D10 case m = 0 of the tail | never active | |
| D13 at least 20 views | never active on the development rows | |
| D14 views with at least 10 landmarks | never active on the sample maps | |
| T10 at least 8 query landmarks | no sample query has fewer | also a guard of the code (fewer than 4 cannot form a query) |
| T8b all orders | every order (slack 100 m) gives the same answers | the 0.6 m slack saves 21-25 % of the query time; slack 0 loses 5 % TP on MulRan, so the slack stays |

### 5.2 Effect shown

- Decision: S (removal adds no W but gains 2-5 % TP on three development groups: S costs TP here), G (removal: +40
  W), Fc (+8 W single scan, +5 W earlier scans), the calibration of F (+1 W), the Lomax tail (+7 W with the
  exponential tail), the level 1e-3, the thresholds per map (pooled tails: -23 % TP).
- Vote and refinement: second vote grid (-5.4 % MulRan), final refit (-14.0 % MulRan, +1 W; pose error 0.133 against
  0.153 m median on NCLT), its 0.4 m pass (it costs 2.2 % TP on MulRan), 6-DoF fits (4-DoF: -7.2 % NCLT, +4 W),
  order of the query triples (+1 W with another order).
- Count check: excess count (plain count -14.7 % / -8.6 %), shifts and number of the moved copies, pick by the
  largest s (-3.6 % MulRan with the first hypothesis), lead without a competitor (165 NCLT TPs use it), type label
  (`no_type.md`).
- Triples and lookup: largest side 40 m (+1 W without it), order slack (slack 0: -5.0 %), neighbour radius 25 m
  (-3.9 % without it), stop list (map memory -18 %), sub-cells (-25.1 % MulRan with cell-level read), both landmark
  types (objects only -81 % / -75 %, 5 W; corners only -10 % / -2.5 %, 1 W).
- Front-end and map build (MulRan): height band (both ends), voxel, vertical extent, corner response threshold,
  keyframe spacing, merge radius, at least 2 keyframes per landmark.

### 5.3 Not run

- Audit rows that no switch reaches without a larger code change: V3 3-D vote, V5 twin rule, V6 merge of the bins,
  T7 removal of duplicate triples, C4 one-to-one assignment, C6 same-type assignment alone, R4 order of the
  hypotheses by votes only, D16 raw single-scan views, TL2 one merge with labels, F8, F10, M4.
- Earlier scans (A3, A4, A6, A8, A9) and the de-skew (F14): the sample is single scan; the de-skew rows are on the
  freeway (not development data).
- Scale (L4 read limit at 100-1,000 km, L5 at scale): the sample maps are 2,000-3,500 views.

## 6. Limits

- Two development sets, one drive each, 1,000 own queries per set. On MulRan 2 % of the baseline is 6 TPs, so a
  change near the line is a few queries. Group C uses MulRan only.
- MulRan Riverside03 has the stored truth with its offset (many FPs within 15 m at every setting); a few decimetres of
  pose change move a query between TP and FP. Every W of groups B and C is a reversed-road query (heading error 180
  deg); the same borderline queries as in the sensitivity study.
- Times: median of 1,000 own queries under the exclusive GPU lock, one run per variant; differences below about 5 %
  are within the spread of repeated runs.
- The numbers come from devel 024a16a6 plus the three options of section 3.1, not from devel 0f98a1b5 (assignment
  gate removed, query limit 8,191, unread entries not loaded, decision inside the engine).
- One part at a time; interactions are not measured. No default was changed.
