# Key ablation with the final design and an astrometry quad (2026-12-30; development data only)

Status: done (all keys, all sets and maps).

Branch `exp/key-ablation-final` (from `devel` a638cd42). Ablation code only; no engine change. Scripts:
`scripts/key_ablation_final/` and additive changes in `scripts/key_ablation/` (keys.py: astrometry keys; engine.py:
object count o; maps.py, common.py: read-only use of the stored caches). Rows: `/media/leonard/T9/ellipse-recog/key_ablation_final/`.

## 1. Question and terms

Only the key changes between rows: the tuple and the numbers that are hashed. Landmarks, map build, view rule of the
map tuples (8 nearest neighbours per landmark in one view), stop list, lookup (sub-cells, read cap 256), 4-DoF fit,
vote, count check and decision are those of the final design.

- **Key**: the numbers of a tuple that go into the hash grid. **Candidate**: a pair (query tuple, map tuple) whose keys
  are within the lookup radius r.
- **s, g, o**: excess count of the pick, lead over the best other place more than 5 m away, the same count over the
  query objects only. **S, G, O** = -log10 of their tail probability under the own map's views (map-only step of the
  same key). **F** = fisher(S, O). **Fc** = -log10 P_F(F), P_F = the same tail model fitted to F of the map's views.
- **Decision** (all rows): answer iff S >= 3, G >= 3 and Fc >= 3. Applied offline to the stored rows with the
  reference implementation (`MapStat` / `decide` V3 of `scripts/proof/f_from_map.py`, branch `exp/f-from-map`), since
  `feat/f-calibrated` was not ready. Joint maps use the own map's statistics (rule A).
- **TP**: answer within 2 m and 5 deg. **FP**: every other answer; in brackets those more than 15 m away (wrong place).
  **Control**: queries against the 100 km map without the own map (x100); every answer is false.
- Data: k13 (KITTI 13, 1,000 queries), n0526 (NCLT 2012-05-26 against 2012-01-15, 1,000), r03 (MulRan Riverside03
  against Riverside01, 1,000 of 5,301). Maps: own, own + 100 km of other drives (100), 100 km alone (x100).

## 2. Keys and their settings

| key | numbers | tuple | setting and rule |
|---|---|---|---|
| 1 pair | L (horizontal), dz >= 0 | 2 | r = 0.8 m |
| 2 triple, 3 numbers | L, c_along, c_across | 3 | r = 0.8 m |
| 3 triple, 5 numbers (design) | L, c_along, c_across, zB-zA, zC-zA | 3 | r = 0.8 m |
| 4 sorted sides (STD / Outram) | three side lengths, sorted | 3 | r = 0.8 m |
| 5 quad, 8 numbers | key 3 + d_along, d_across, zD-zA | 4 | r = 0.8 m |
| 6a astrometry quad | kappa (xC, yC, xD, yD) | 4 | r = 0.8 m in kappa units |
| 6b astrometry quad + span | 6a + L (m) | 4 | r = 0.8 m |

Rule for all keys: the reference values of the stored ablation (8 neighbours, r = 0.8 m, read cap 256, stop list
cap_random 20 % with cells of 2 r). Nothing was searched on results.

Astrometry key (Lang et al. 2010, astrometry.net), exact form: horizontal coordinates only; heights are not used in
the key (they enter only the 4-DoF fit and the count check, as for every key). AB = the pair with the largest
horizontal distance. The plane similarity that takes A to (0, 0) and B to (1, 1) takes C, D to (xC, yC), (xD, yD).
Symmetry rule: xC + xD <= 1 (else A and B swap), then xC <= xD (else C and D swap). C, D are not required to lie in
the circle on AB (no tuple is dropped). The code does not change with rotation, translation and scale. Scale to make
r meaningful: kappa = L_med / sqrt(2), L_med = median |AB| of the own map's 4-point tuples (k13 6.33 m, kappa 4.47;
n0526 6.18 m, 4.37; r03 5.93 m, 4.20; set once per set before any astrometry run; joint maps of a set use the same
kappa). Then a key error of 0.8 equals 0.8 m at the median span. Query orderings: AB within s = 0.6 m of the longest
pair; the two symmetry rules within 3 s (in kappa units), as the slack rules of the 8-number quad.

## 3. Reference check (key 3 on the ablation path against the CUDA engine of devel)

Engine rows: `engine_ref.py` (final design, variant member=65536+ccap=256, finer index); on k13 own they equal the
stored bench rows exactly. The ablation path (PyTorch) is not bit-equal to the kernels:

| set / map | queries with any count difference | answered (engine / path) | decisions that differ | largest pose difference of answered queries |
|---|---|---|---|---|
| k13 own | 7 | 444 / 444 | 0 | 2.9 mm |
| k13 100 | 375 | 418 / 418 | 0 | 19 mm |
| k13 x100 | 329 | 0 / 0 | 0 | - |
| n0526 own | 12 | 769 / 769 | 0 | 7 mm |
| r03 own | 8 | 476 / 476 | 0 | 0 |

Map-only step: k13 and r03 views give the same levels (k13 identical; r03 one view differs); n0526 16 of 3,549 views
differ (theta 27.03 against 27.06). Every decision equals the engine's with either path's statistics. On the 100 km
map the count differs by small amounts in many refused queries (float rounding of placed descriptors and of the fit
sums, as in docs/key_ablation.md section 3); S and G of answered queries differ by at most 0.32.

## 4. Main table (TP / FP (wrong place); x100: control answers; 1,000 queries per cell)

| key | k13 own | k13 100 | k13 x100 | n0526 own | n0526 100 | n0526 x100 | r03 own |
|---|---|---|---|---|---|---|---|
| 1 pair (L, dz) | 436 / 0 (0) | 3 / 0 (0) | 0 | 544 / 4 (0) | 22 / 2 (0) | 0 | 88 / 74 (3) |
| 2 triple, 3 numbers | 437 / 0 (0) | 341 / 0 (0) | 0 | 731 / 4 (0) | 266 / 3 (0) | 3 | 183 / 100 (0) |
| 3 triple, 5 numbers (design) | 444 / 0 (0) | 418 / 0 (0) | 0 | 769 / 0 (0) | 678 / 0 (0) | 0 | 285 / 191 (0) |
| 4 sorted sides (STD) | 431 / 0 (0) | 296 / 0 (0) | 0 | 693 / 3 (0) | 171 / 0 (0) | 0 | 130 / 98 (1) |
| 5 quad, 8 numbers | 398 / 0 (0) | 394 / 0 (0) | 0 | 609 / 2 (0) | 536 / 0 (0) | 2 | 59 / 35 (0) |
| 6a astrometry quad, 4 numbers | 392 / 0 (0) | 112 / 0 (0) | 0 | 449 / 6 (0) | 46 / 2 (0) | 0 | 28 / 21 (3) |
| 6b astrometry quad + span, 5 numbers | 415 / 0 (0) | 393 / 0 (0) | 0 | 717 / 3 (0) | 424 / 1 (0) | 0 | 113 / 41 (0) |

r03: the ground truths of Riverside01 and Riverside03 do not align (docs/tuple_selectivity.md 2.1), so many right
answers fall between 2 and 15 m and count as FP here; none of them is a wrong place for key 3.

## 5. Mechanics per key (candidates, bits, true tuples in the table, time, memory)

Times: median wall time of one query on the PyTorch ablation path, not the CUDA engine (engine key 3: 3.5 ms k13
own, 8.7 ms k13 100). Own-map rows and most joint rows ran under the shared GPU lock beside other jobs, so times are
indicative only. "True tuples in the table": share of query tuples whose true partner tuple is in the map table
(oracle, own map).

| key | set | map | candidates per query (median) | bits per lookup | true tuples in the table | right candidates (median) | ms per query (median) | table MB | map tuples (M) | two tests: TP / FP / control |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 pair (L, dz) | k13 | own | 550834 | 7.9 | 0.382 | 7 | 32 | 3 | 0.15 | 436 / 0 |
| 1 pair (L, dz) | k13 | 100 | 549643 | 14.3 | - | 0 | 46 | 242 | 12.12 | 3 / 0 |
| 1 pair (L, dz) | k13 | x100 | 549414 | 14.3 | - | - | 46 | 239 | 11.97 | 0 |
| 1 pair (L, dz) | n0526 | own | 313120 | 10.1 | 0.130 | 16 | 24 | 15 | 0.73 | 548 / 5 |
| 1 pair (L, dz) | n0526 | 100 | 313392 | 14.7 | - | 0 | 36 | 352 | 17.62 | 27 / 2 |
| 1 pair (L, dz) | n0526 | x100 | 312012 | 14.7 | - | - | 26 | 338 | 16.89 | 1 |
| 1 pair (L, dz) | r03 | own | 327496 | 9.5 | 0.024 | 4 | 24 | 9 | 0.46 | 98 / 82 |
| 2 triple, 3 numbers | k13 | own | 794512 | 11.0 | 0.239 | 45 | 35 | 30 | 1.08 | 437 / 0 |
| 2 triple, 3 numbers | k13 | 100 | 1364106 | 16.5 | - | 1 | 35 | 2389 | 85.30 | 341 / 0 |
| 2 triple, 3 numbers | k13 | x100 | 1364540 | 16.5 | - | - | 33 | 2359 | 84.22 | 0 |
| 2 triple, 3 numbers | n0526 | own | 1380132 | 12.4 | 0.049 | 294 | 38 | 128 | 4.56 | 735 / 4 |
| 2 triple, 3 numbers | n0526 | 100 | 1541498 | 17.0 | - | 15 | 34 | 3383 | 120.82 | 269 / 6 |
| 2 triple, 3 numbers | n0526 | x100 | 1538465 | 17.0 | - | - | 33 | 3256 | 116.26 | 3 |
| 2 triple, 3 numbers | r03 | own | 1236299 | 12.0 | 0.004 | 36 | 43 | 91 | 3.25 | 202 / 116 |
| 3 triple, 5 numbers (design) | k13 | own | 157643 | 13.3 | 0.236 | 20 | 64 | 43 | 1.08 | 444 / 0 |
| 3 triple, 5 numbers (design) | k13 | 100 | 1236998 | 16.7 | - | 4 | 104 | 3133 | 85.30 | 418 / 0 |
| 3 triple, 5 numbers (design) | k13 | x100 | 1231006 | 16.7 | - | - | 99 | 3094 | 84.23 | 0 |
| 3 triple, 5 numbers (design) | n0526 | own | 800234 | 13.2 | 0.048 | 294 | 70 | 175 | 4.56 | 778 / 0 |
| 3 triple, 5 numbers (design) | n0526 | 100 | 1745757 | 16.8 | - | 77 | 127 | 4434 | 120.82 | 688 / 0 |
| 3 triple, 5 numbers (design) | n0526 | x100 | 1733086 | 16.8 | - | - | 128 | 4269 | 116.26 | 0 |
| 3 triple, 5 numbers (design) | r03 | own | 470839 | 13.3 | 0.004 | 31 | 53 | 127 | 3.25 | 290 / 198 |
| 4 sorted sides (STD) | k13 | own | 1077460 | 10.3 | 0.236 | 29 | 55 | 30 | 1.08 | 431 / 0 |
| 4 sorted sides (STD) | k13 | 100 | 1571257 | 16.1 | - | 0 | 31 | 2389 | 85.30 | 296 / 0 |
| 4 sorted sides (STD) | k13 | x100 | 1572186 | 16.1 | - | - | 32 | 2358 | 84.22 | 0 |
| 4 sorted sides (STD) | n0526 | own | 1695620 | 11.9 | 0.049 | 193 | 72 | 128 | 4.56 | 700 / 4 |
| 4 sorted sides (STD) | n0526 | 100 | 1772082 | 16.6 | - | 10 | 33 | 3383 | 120.82 | 175 / 0 |
| 4 sorted sides (STD) | n0526 | x100 | 1770464 | 16.5 | - | - | 33 | 3255 | 116.26 | 1 |
| 4 sorted sides (STD) | r03 | own | 1509609 | 11.5 | 0.004 | 26 | 74 | 91 | 3.25 | 154 / 105 |
| 5 quad, 8 numbers | k13 | own | 131 | 25.1 | 0.108 | 0 | 446 | 199 | 3.07 | 398 / 0 |
| 5 quad, 8 numbers | k13 | 100 | 2104 | 27.4 | - | 0 | 231 | 14492 | 247.47 | 394 / 0 |
| 5 quad, 8 numbers | k13 | x100 | 1924 | 27.5 | - | - | 179 | 14319 | 244.40 | 0 |
| 5 quad, 8 numbers | n0526 | own | 5415 | 22.2 | 0.014 | 46 | 500 | 762 | 11.94 | 620 / 3 |
| 5 quad, 8 numbers | n0526 | 100 | 77586 | 23.2 | - | 40 | 464 | 19977 | 339.42 | 545 / 1 |
| 5 quad, 8 numbers | n0526 | x100 | 73193 | 23.2 | - | - | 393 | 19307 | 327.48 | 2 |
| 5 quad, 8 numbers | r03 | own | 1266 | 23.7 | 0.000 | 0 | 319 | 596 | 9.22 | 68 / 39 |
| 6a astrometry quad, 4 numbers | k13 | own | 1939454 | 12.0 | 0.088 | 12 | 142 | 111 | 3.07 | 392 / 0 |
| 6a astrometry quad, 4 numbers | k13 | 100 | 2285735 | 18.1 | - | 0 | 54 | 8899 | 247.20 | 112 / 0 |
| 6a astrometry quad, 4 numbers | k13 | x100 | 2284835 | 18.1 | - | - | 82 | 8789 | 244.13 | 0 |
| 6a astrometry quad, 4 numbers | n0526 | own | 2279572 | 14.0 | 0.011 | 152 | 113 | 430 | 11.94 | 456 / 8 |
| 6a astrometry quad, 4 numbers | n0526 | 100 | 2298874 | 18.8 | - | 5 | 55 | 12219 | 339.40 | 48 / 3 |
| 6a astrometry quad, 4 numbers | n0526 | x100 | 2295145 | 18.7 | - | - | 46 | 11789 | 327.47 | 0 |
| 6a astrometry quad, 4 numbers | r03 | own | 2322320 | 13.5 | 0.000 | 21 | 100 | 332 | 9.22 | 34 / 22 |
| 6b astrometry quad + span, 5 numbers | k13 | own | 230172 | 15.1 | 0.108 | 22 | 175 | 125 | 3.07 | 415 / 0 |
| 6b astrometry quad + span, 5 numbers | k13 | 100 | 2070471 | 18.3 | - | 3 | 86 | 9891 | 247.20 | 393 / 0 |
| 6b astrometry quad + span, 5 numbers | k13 | x100 | 2067196 | 18.2 | - | - | 86 | 9768 | 244.13 | 0 |
| 6b astrometry quad + span, 5 numbers | n0526 | own | 1743202 | 14.4 | 0.013 | 1387 | 208 | 479 | 11.94 | 727 / 3 |
| 6b astrometry quad + span, 5 numbers | n0526 | 100 | 2462266 | 18.7 | - | 124 | 76 | 13578 | 339.41 | 433 / 3 |
| 6b astrometry quad + span, 5 numbers | n0526 | x100 | 2453966 | 18.6 | - | - | 71 | 13101 | 327.47 | 1 |
| 6b astrometry quad + span, 5 numbers | r03 | own | 1180764 | 14.5 | 0.000 | 92 | 157 | 371 | 9.22 | 125 / 48 |

| key | set | views | theta | delta | level of F | views passing S, G / and Fc |
|---|---|---|---|---|---|---|
| 1 pair (L, dz) | k13 | 509 | 56.4 | 29.7 | 3.90 | 0 / 0 |
| 1 pair (L, dz) | n0526 | 3549 | 18.2 | 12.1 | 3.41 | 1 / 0 |
| 1 pair (L, dz) | r03 | 2338 | 38.5 | 24.9 | 3.99 | 1 / 0 |
| 2 triple, 3 numbers | k13 | 509 | 52.2 | 34.1 | 3.01 | 0 / 0 |
| 2 triple, 3 numbers | n0526 | 3549 | 22.3 | 13.3 | 3.13 | 2 / 2 |
| 2 triple, 3 numbers | r03 | 2338 | 43.6 | 30.9 | 3.68 | 0 / 0 |
| 3 triple, 5 numbers (design) | k13 | 509 | 53.9 | 29.0 | 3.23 | 0 / 0 |
| 3 triple, 5 numbers (design) | n0526 | 3549 | 27.1 | 16.3 | 3.24 | 9 / 9 |
| 3 triple, 5 numbers (design) | r03 | 2338 | 48.7 | 30.6 | 3.03 | 0 / 0 |
| 4 sorted sides (STD) | k13 | 509 | 53.3 | 30.7 | 2.86 | 0 / 0 |
| 4 sorted sides (STD) | n0526 | 3549 | 21.7 | 12.6 | 3.06 | 1 / 1 |
| 4 sorted sides (STD) | r03 | 2338 | 39.5 | 27.0 | 3.88 | 1 / 0 |
| 5 quad, 8 numbers | k13 | 509 | 40.0 | 26.1 | 3.09 | 0 / 0 |
| 5 quad, 8 numbers | n0526 | 3549 | 26.5 | 15.5 | 3.15 | 12 / 9 |
| 5 quad, 8 numbers | r03 | 2338 | 38.7 | 24.7 | 3.77 | 1 / 0 |
| 6a astrometry quad, 4 numbers | k13 | 509 | 41.2 | 29.1 | 3.58 | 0 / 0 |
| 6a astrometry quad, 4 numbers | n0526 | 3549 | 20.4 | 12.8 | 3.57 | 2 / 2 |
| 6a astrometry quad, 4 numbers | r03 | 2338 | 38.1 | 25.3 | 3.83 | 1 / 0 |
| 6b astrometry quad + span, 5 numbers | k13 | 509 | 47.3 | 26.6 | 2.99 | 0 / 0 |
| 6b astrometry quad + span, 5 numbers | n0526 | 3549 | 23.1 | 14.1 | 3.55 | 5 / 3 |
| 6b astrometry quad + span, 5 numbers | r03 | 2338 | 41.6 | 26.5 | 3.67 | 1 / 0 |

Oracle shares of the astrometry keys (own map; share of query tuples whose true partner tuple is in the table): k13
0.088 (6a) / 0.108 (6b), n0526 0.011 / 0.013, r03 0.000 / 0.000. For comparison: key 3 0.236 / 0.048, key 5 0.108 /
0.014. The share of query quads whose four points are all seen again is the same for every 4-point key (k13 0.72,
n0526 0.48; q^4 = 0.68, 0.52).

## 6. What the numbers show

- Key 3 (the design) has the most true positives in every cell (k13 444 / 418, n0526 769 / 678, r03 285) and no
  wrong-place answer and no control answer anywhere.
- Control answers with the final decision: key 2 gives 3 (n0526), key 5 gives 2 (n0526). All other keys give 0.
  Wrong places: key 1 and key 6a give 3 each on r03, key 4 gives 1 there.
- From own map to 100 km: key 1 falls to 3 / 22, key 4 to 296 / 171, key 2 to 341 / 266. Key 5 keeps most of its
  answers on k13 (398 -> 394 against 444 -> 418), but on n0526 it loses 73 (609 -> 536) against 91 for key 3
  (769 -> 678) and stays 142 below key 3.
- Astrometry quad: without metric scale (6a) the code does not separate places; with about 2.3 million candidates per
  query it falls from 392 to 112 (k13) and from 449 to 46 (n0526) at 100 km. With the span (6b) it holds better on k13
  (415 -> 393) but falls on n0526 (717 -> 424, 1 FP). It needs 4 points seen again (true partner tuple in the table
  for 11 % and 1.3 % of query tuples against 24 % and 4.8 % for key 3) and has no height numbers.
- Where key 3 is not best: on k13 own the pair and the 3-number triple are within 8 answers; the 8-number quad and
  the astrometry quad with span lose fewer answers from own map to 100 km on k13. No key beats key 3 in any cell.
- The third test changes few rows: compared with the two tests (column "two tests" of section 5) it removes some
  near answers and the single n0526 control answer of keys 1, 4 and 6b (1 -> 0), not those of keys 2 (3) and 5 (2).

## 7. Commands

```
scripts/key_ablation_final/chain_engine.sh      # engine reference rows and map-only steps
scripts/key_ablation_final/chain_prep.sh Q      # 4-point part tables (processor)
scripts/key_ablation_final/chain_own.sh         # own maps: queries and map-only step per key
scripts/key_ablation_final/chain_joint.sh       # 100 km maps (shared GPU lock)
scripts/key_ablation_final/py.sh scripts/key_ablation_final/evaluate_final.py [--ref]
scripts/key_ablation_final/py.sh scripts/key_ablation_final/ref_answered.py
```
