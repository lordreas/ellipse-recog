# E7: what does the landmark type label add? (2026-12-26)

Question (review simulation 2026-12-26, finding F15, experiment E7): the paper says that the engine reads landmark
positions only. The front-end also gives each landmark a type label (object or corner). Where does the label enter the
final design, and what does it change? Development data only. Evaluation only: no change under `src/`, no threshold
or default changed, no stored row, map or map-only file changed. The relabelling is a wrapper in the script.

Commands:

```
scripts/proof/no_type_chain.sh                                   # map builds, map-only steps, queries, tables
env -u PYTHONPATH uv run python scripts/proof/no_type.py table   # tables again from the stored runs
```

Maps, map-only files, runs, `summary.json`, `rows.pkl`, `table.txt`: `/media/leonard/T9/ellipse-recog/no_type/`
(1.9 GB).

## 1. Terms

- **Final design**: single scan `ours_uf` ([final_design_f.md](../final_design_f.md)). Answer if S >= 3, G >= 3 and
  F >= 3.7, with the statistics of the map's own views (map-only step, mode `f3`).
- **Type label (tag)**: 0 = object (cluster above the ground), 1 = corner (top-view corner). The front-end sets it.
- **Variant default**: the stored maps and the stored map-only files.
- **Variant one type**: every landmark of the map keyframes and of the query gets the label 0 before it reaches the
  engine. The map is built again from the relabelled keyframe landmarks (landmark cache, the same 2 m keyframes and
  poses). The map-only step runs again on the new map. So S, G and F use thresholds from the changed map's own views.
- **Found / near / wrong / refused**: answer within 2 m and 5 deg of the truth / other answer within 15 m / answer
  farther than 15 m (a false answer) / no answer. **Control query**: a query against the map of another place; every
  answer is false.
- **Level of s (of g)**: the count at which S = 3 (G = 3) under the map's tail model (`map_statistics.level`), in
  counts.

## 2. Where the type label enters

Read in `src/ellipse_recog/` (configuration `ours_uf_car`, `ours_uf_nclt` in `configs/lidar_benchmarks/unified.toml`):

| Stage | Reads the label? | Where |
|---|---|---|
| Front-end | sets it; corner z = middle of its height band | `topview_corners.py`, `frontend_cuda` |
| Map build: merge of keyframe landmarks | yes: each type merged on its own (0.6 m) | `landmarks/map.py` `merge_tagged` |
| Key (5 numbers of a triple), lookup, candidate fit, vote, groups, group count, output pose | no | `core/types.py`, `gpu/backend_tri.py`, `gpu/kernels*.py` |
| Count check (s, g) | yes: a query landmark is assigned only to a map landmark of the same type | `gpu/lmrule_kernels.py` `LmGrid.assign`, `core/lmrules.py` |
| Third test F (object count o) | yes: o counts the query landmarks of type 0 only | `lmrules.object_excess`, `c3_obj` |
| Accumulated query and accumulated map views | yes: at most 64 corners per earlier view | `lc.Accum`, `map_null.raw_query` (not in this test) |

Options that put the label into the lookup exist but are off in the final design: `attr_filter` (candidate filter by
type), `tag_weight` (query cap), `drop_tag`. The key never holds the label. `lmrule.types` is read only by the rules
`llr` and `lookalike`, not by `test2`.

No existing parameter switches the label off in the count check alone, and the label is not in the key. So the
variants "type in the key only" and "type in the count check only" (item 3 of E7) do not exist as parameters. They
were not run.

With one type label, the object count o equals the count s (every landmark is type 0), and the map's o_view equals its
b. So O = S, and F = -log10[q (1 - ln q)] with q = 10^(-2S). At S = 3, F = 4.83 > 3.7. In this variant F never
refuses a query that passes S. "No type" therefore means: no type in the map merge, in the count check and in F.

## 3. Data and sample

- **NCLT 2012-05-26** against the map 2012-01-15 (`lm_test2`); control queries of the same drive against the KITTI 00
  map (`control_kitti00_lm_test2`).
- **MulRan Riverside03** against the map Riverside01 (`ours_u_Riverside01`); control queries of the same drive
  against the map DCC01.
- The sample of the tilt test ([tilt_test.md](tilt_test.md) section 3): 1,000 own queries per set (seed 20261226),
  all control queries (564 NCLT, 531 MulRan). Query landmarks from the landmark cache (no scan read).
- The KITTI 00 control map had no stored map-only file of mode `f3`. It was made here for both variants, so all
  control queries are decided with three tests (the tilt test used two tests there).

## 4. Check

- **Map build**: the build path of the script with the default labels gives the stored map of all four maps exactly
  (landmark positions, saliency, size, observations, owners, tags, keyframes, tuple index; every array equal).
- **Map-only step**: the step on the stored maps gives the stored `f3` files of `lm_test2`, `ours_u_Riverside01` and
  `ours_u_DCC01` exactly (every array equal).
- **Queries**: on every sampled query, the default row gives the stored pick, s, g and pose (largest difference 0), the
  stored S and G of the development decision (`fp_audit/dev.pkl`, largest difference 0) and the stored two-test
  decision; and the three-test decision of the tilt test at 0 deg (NCLT control: its two-test decision).

| Set | own queries equal | control queries equal |
|---|---|---|
| NCLT | 1,000 / 1,000 | 564 / 564 |
| MulRan | 1,000 / 1,000 | 531 / 531 |

## 5. Results

### 5.1 Maps and thresholds

Landmarks per map (objects / corners in the default map) and the level of s and g (counts). Tail values u, sigma, m
of the map's b (best count at a wrong place) are in `summary.json`.

| Map | Landmarks default | Landmarks one type | Level s default / one | Level g default / one | Level o default |
|---|---|---|---|---|---|
| NCLT 2012-01-15 | 119,396 (31,217 / 88,179) | 117,951 | 27.03 / 27.95 | 16.11 / 15.30 | 10.35 |
| KITTI 00 (NCLT control) | 67,698 (15,363 / 52,335) | 64,349 | 81.24 / 83.30 | 28.08 / 26.05 | 15.30 |
| MulRan Riverside01 | 96,225 (41,595 / 54,630) | 90,374 | 48.67 / 50.79 | 30.56 / 31.62 | 18.57 |
| MulRan DCC01 | 130,003 (64,377 / 65,626) | 119,290 | 52.52 / 56.35 | 28.10 / 28.54 | 16.43 |

With one type, objects and corners within 0.6 m merge: the maps lose 1.2 % (NCLT) to 8.2 % (DCC01) of their
landmarks. The levels of s rise by 0.9 to 3.8 counts; the levels of g change by -2.0 to +1.1 counts.

### 5.2 Own and control queries

Entries: found / near / wrong / refused among 1,000 own queries; control answers among all control queries.

| Set | Variant | Three tests (final design) | Control answers | Two tests (S, G only) | Control answers, two tests | Refused by F only |
|---|---|---|---|---|---|---|
| NCLT | default | 789 / 0 / 0 / 211 | 0 / 564 | 804 found, 0 wrong | 0 | 16 |
| NCLT | one type | 814 / 2 / 0 / 184 | 0 / 564 | 814 found, 0 wrong | 0 | 0 |
| MulRan | default | 264 / 162 / 0 / 574 | 0 / 531 | 287 found, 0 wrong | 0 | 37 |
| MulRan | one type | 288 / 201 / 0 / 511 | 0 / 531 | 288 found, 0 wrong | 0 | 0 |

"Refused by F only": own and control queries that pass S and G but not F. All are own queries.

Query by query (own queries, three tests, default to one type): NCLT 770 found in both, 19 found to refused, 44
refused to found, 2 refused to near. MulRan 236 found in both, 26 found to refused, 2 found to near, 50 refused to
found, 50 refused to near, 11 near to refused.

Largest scores of the control queries: NCLT S 0.46 (default) and 0.31 (one type); MulRan S 2.66 / G 2.18 (default)
and S 2.21 / G 1.97 (one type). No control query comes near S = 3 and G = 3 in either variant.

Median S / G of the found answers: NCLT 6.89 / 7.83 (default), 6.96 / 8.67 (one type); MulRan 5.62 / 5.48 (default),
5.52 / 5.13 (one type).

### 5.3 Engine work per query

Medians over own and control queries. The query landmarks are the same in both variants (NCLT 220.5, MulRan 356; 78 %
and 65 % corners in the default labels).

| Set | Variant | Probes | Candidates | Group members |
|---|---|---|---|---|
| NCLT | default | 1,703 | 747,651 | 2,864 |
| NCLT | one type | 1,703 | 759,292 | 2,560 |
| MulRan | default | 1,598 | 488,121 | 1,863 |
| MulRan | one type | 1,598 | 487,046 | 1,654 |

The probes are equal: the key does not hold the label, and the query landmarks are equal. The candidates differ by
less than 2 %: the merged map has other triples. Run times are not reported: the GPU was shared with two other
experiments (the median engine time of the default rows was 20-22 ms here; a single test query of the same map took 6 ms
earlier the same day). The
count check assigns every query landmark in both variants, so the label does not change the work of any stage.

## 6. Answer

- **Where**: the label enters the map merge, the count check (same-type assignment) and the third test F (objects
  only). It does not enter the key, the lookup, the vote or the group count.
- **Found answers**: without the label the final design finds more, not fewer: +25 on NCLT (789 to 814), +24 on
  MulRan (264 to 288) of 1,000. Most of the gain is the loss of F (F refuses 16 and 37 queries with the label, none
  without it). With the two tests alone the label changes almost nothing: 804 against 814 (NCLT), 287 against 288
  (MulRan).
- **False answers**: none in either variant on this sample: 0 wrong own answers, 0 of 1,095 control answers. The
  largest control scores are lower without the label. The sample has no false answer with the label either, so it
  cannot show whether F (which needs the label) removes false answers here; the audit that led to F used other
  queries ([fp_audit.md](../fp_audit.md) sections 5-7). Near answers on MulRan rise from 162 to 201 (offset truth of
  Riverside03, [truth_corrected.md](truth_corrected.md)).
- **Run time**: the label does not change the probes, and the candidates change by less than 2 %. No measurable
  effect is expected; times were not measured on a free GPU.
- **"Positions only"**: variant one type reads positions only (plus saliency, which orders the merge, as in the default). It finds as many answers as the final design or more, with no false answer on these two
  development sets. The final design as frozen reads the label. Proposed text: "Engine reads positions and a landmark
  type label; without the label, development recall is equal (two tests) and the third test F is void".

## 7. Limits

- Two development sets, one drive each, 1,000 own queries per set. No false answer occurs in either variant, so the
  effect of the label on the false-answer rate is not measured. KITTI, the Road Trip and the forests were not run.
- Single scan only. The accumulated query also uses the label to cap corners per earlier view; that use was not
  tested.
- The front-end still produces the two kinds of landmarks; only the label is removed. The corner height is still the
  middle of a height band (finding F15, second point); this test does not change it.
- No separate test of "type in the key" or "type in the count check": no such parameter exists (section 2).
- Run times are not reported (shared GPU).
- Code: `scripts/proof/no_type.py` (map build, map-only step, queries, tables), `scripts/proof/no_type_chain.sh`
  (two streams, each GPU job under the shared lock and an 8 GB memory limit, then the tables).
