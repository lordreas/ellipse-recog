# Ablations of the final design: which parts show an effect (2026-12-30)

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

(filled after the run)

## 4. Group C: front-end and map-build values

(filled after the run)

## 5. Lists

(filled after the runs)

## 6. Limits

- Two development sets, one drive each, 1,000 own queries per set. On MulRan 2 % of the baseline is 6 TPs.
