# Memory work for the quads (agent "quads", 2026-11-18)

The quad counterpart of the triples' memory work of [scale_kernels.md](scale_kernels.md): the map arrays on the GPU
(item 1), no stored descriptor (item 2), the cell size of the lookup (item 3), the identity checks (item 4), the
compact pipeline (item 5, S2), the stop list (item 6, S4), the cap (item 7) and the combined quad variant (item 8).
New run ids start with `scale-q-`. Outputs: `data/work/demos/scale/quads/`.

## Stop list: choice rule (fixed on 2026-11-18 before any stop-list run)

The rule of the map agent for the triples ([scale_map.md](scale_map.md), section 2.2), applied to the quads:

- Variants: `map_select = {rule = "cap_random", drop = D}` with D = 5%, 10%, 20%, 30% of the map quads (the shares
  of the triples' ablation).
- Runs: Glen Shields validation (523 queries: 414 in map, 109 not in map (E)), the quad reference of the new layout
  (`ours_gpu_quad_k2`: no stored descriptor, cells of 2 x radius, compact pipeline, frozen cap) with the frozen line
  (the map agent's primary rule was under the frozen line).
- Reference: `ours_gpu_quad_k2` on the same queries (expected 368 found, as `scale-k-gs-validation-quad_k-nr`).
- A variant qualifies if it gives no wrong answer (no near answer 2-15 m, no wrong place beyond 15 m, no answer on E)
  and finds at least the reference minus 2 queries (366 of 414).
- Choice: the qualifying variant with the fewest candidates per query (median over all 523 queries). If none
  qualifies, the combined variant has no stop list.
- Nothing is chosen on freeway results.
