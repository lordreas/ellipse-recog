# Tuple selectivity: bits of the triple descriptor, landmark attributes, key points (agent "selectivity", 2026-12-06/07)

Branch `tuple-selectivity` (from `nclt-diagnosis`). Question of the user: on large joint maps the chance candidates per
query grow with the map, and the time per query grows almost linearly with them. Which information in the landmarks
and in the tuple descriptor makes the chance candidates fall while the true candidates are still found? Development
data only: KITTI 07, 09, 13, 15, 16, 18; NCLT 2012-01-15 (map) and 2012-05-26 (queries); MulRan Riverside01 (map),
Riverside03 (queries); Oxford Spires tuning sequences (Christ Church 02, 03, Keble College 02, 03, 04, Observatory
Quarter 01). Test sequences, Spires validation sequences and locked sites appear only as distractor map content of the
joint maps of `data/work/demos/mapsize/` (built by the map-size study, not changed here). Every number labelled ORACLE
uses the ground truth of development queries to label pairs; the ground truth never reaches a method.

Code: `scripts/selectivity/` (study), `src/ellipse_recog/landmarks/wall_edges.py` (new front-end, off by default).
Data: `data/work/demos/selectivity/` of the main checkout.

## 1. The bit budget of the present descriptor (task 1)

Script `scripts/selectivity/bits.py`; numbers in `bits/maps.json`. Descriptor of U (`ours_gpu_tri_comb`,
`core/triples.py`): h = [L, c_along, c_across, z_B - z_A, z_C - z_A] in metres, radius 0.8 m. The sign of c_across
is in the descriptor: the triple already carries its handedness.

Definitions:
- lookup cell: the 1.6 m cell (2 x radius) of the descriptor, the cell of the map-tuple stop list;
- H_cell: Shannon entropy of the share of map triples per occupied cell (bits); log2(N) is the most it can be;
- probe: one ordering of a query triple (the slack rule of `core/triples.variants`; 1.54-1.70 probes per query
  triple); candidates per probe = map triples within 0.8 m of the probe (the engine's test);
- b_probe = log2(N / mean candidates per probe): the bits that one probe resolves. Chance near one per probe needs
  log2(N) bits, so the missing bits = log2(mean candidates per probe).

Probes: query triples of development scans with the U front-end. Own maps: 60 scans of the map's own development
query sequence (KITTI 13: KITTI 07, 09, 15, 16, 18; NCLT 2012-05-26; MulRan Riverside03). These probes also find
their true map triples (at most a few per probe), which is negligible against the counts below. Spires tuning maps
and the joint maps: the KITTI development probes; KITTI is not in these maps, so every candidate there is chance. The
joint maps are the distractor parts of the map-size study (`ours_u_kitti00_all_x10/x30/x100`: map content only, car
values, no KITTI). Maps above 12 M triples are counted on a random 12 M subsample (counts scaled).

| Map | km | map triples N | log2 N | H_cell (bits) | b_probe (bits) | candidates per probe: mean / median / p90 | per query triple | per query | missing bits |
|---|---|---|---|---|---|---|---|---|---|
| KITTI 13, frames 0-899 | 0.6 | 0.63 M | 19.3 | 10.8 | 11.6 | 206 / 22 / 572 | 317 | 0.32 M | 7.7 |
| Spires tuning (6 sequences) | 2.6 | 0.72 M | 19.5 | 10.8 | 11.8 | 203 / 19 / 573 | 313 | 0.32 M | 7.7 |
| MulRan Riverside01 | 4.7 | 3.25 M | 21.6 | 11.7 | 12.3 | 630 / 84 / 1,645 | 987 | 0.97 M | 9.3 |
| MulRan Riverside03 | 5.6 | 4.51 M | 22.1 | 11.2 | 12.2 | 932 / 102 / 2,337 | 1,460 | 1.43 M | 9.9 |
| NCLT 2012-01-15 | 7.1 | 4.56 M | 22.1 | 11.6 | 11.6 | 1,484 / 242 / 4,088 | 2,523 | 2.54 M | 10.5 |
| joint 10 km | 10 | 7.53 M | 22.8 | 11.4 | 12.4 | 1,368 / 222 / 3,949 | 2,108 | 2.16 M | 10.4 |
| joint 30 km | 30 | 24.6 M | 24.6 | 12.0 | 12.4 | 4,528 / 692 / 12,759 | 6,979 | 7.15 M | 12.1 |
| joint 100 km | 100 | 84.2 M | 26.3 | 11.9 | 12.3 | 16,891 / 2,274 / 44,760 | 26,036 | 26.7 M | 14.0 |

(km of the joint maps: the nominal length of the study's steps; the keyframe count x 2 m gives 8.9 / 25.9 / 86.9 km.)

- **The present descriptor resolves about 12 bits per probe on every map** (b_probe 11.6-12.4 from 0.6 to 100 km),
  and H_cell stays near 12 bits from 10 to 100 km: the map triples fill the same part of the descriptor space more
  densely, and the chance candidates per probe grow in proportion to N (206 at 0.6 km, 16,891 at 100 km).
- At 100 km a query has 26.7 M chance candidates (1,024 query triples, the query cap, x 1.54 probes x 16,891); this
  is above the engine's cap of 4 M candidates, so the cap cuts the queries at 100 km.
- **Bits needed** for about one chance candidate per query triple: at 100 km log2(26,036) = 14.7 more bits; at
  1,000 km (estimate: N x 10, the density grows linearly as measured from 10 to 100 km) 18.0 more bits. Per probe:
  14.0 and 17.3 bits. In other words the descriptor would need about 26-30 bits in place of 12.
- **Handedness** is already used (signed c_across). Without the sign, a probe would also take the mirrored triples:
  measured on every map, the mirrored probe has as many candidates as the probe (16,889 against 16,891 at 100 km), so
  dropping the sign would double the chance candidates. It is worth 1 bit and it is in.
- The resolution per dimension (entropy of the 1.6 m cells of one number at 100 km): L 3.5, c_along 2.3, c_across
  3.0, z_B - z_A 2.4, z_C - z_A 2.2 bits; the sum (13.4) is above the joint 11.9 bits, so the numbers are partly
  dependent. The two height differences carry about 2.3 bits each.

By landmark type (corners per triple: 0 = three objects ... 3 = three top-view corners), 100 km joint map:

| Corners per triple | share of map triples | H_cell of these map triples (bits) | candidates per probe of this kind | share of all candidates that are map triples of this kind |
|---|---|---|---|---|
| 0 (objects only) | 24% | 14.6 | 2,489 | 6% |
| 1 | 17% | 12.5 | 8,366 | 10% |
| 2 | 26% | 10.9 | 16,796 | 23% |
| 3 (corners only) | 33% | 9.3 | 38,292 | 61% |

- **The top-view corners make the descriptor dense.** Triples of three corners hold 33% of the map triples and
  draw 61% of all chance candidates; a probe of three corners gets 15 times the candidates of a probe of three
  objects (38,292 against 2,489). Corner triples use 9.3 bits of the cell entropy, object triples 14.6 bits. The
  corners lie on a few straight walls with repeated spacings and at two fixed heights (band middles 1.25 m and 3.5 m
  above the ground), so their triples repeat. The same holds on every map (NCLT: 2,877 against 480; MulRan
  Riverside03: 2,394 against 267; Spires tuning: 466 against 28).
