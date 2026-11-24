# Hash levels ("hash of hashes"): level 2 on the satellite map and on LiDAR (night 2026-11-24 to 2026-11-25)

Agent "levels" (brief `data/work/demos/_status/brief_levels.md`, rules `agent_rules_v5.md`). Branch `levels` (worktree
`.claude/worktrees/agent-ae1f3edfca87ad959`, from `satellite-recog` at 255b4c9). Tune part only (204 queries, single
images); no run on the report part. ORACLE = a number that uses the ground truth (diagnosis only; it never enters a
step of the method). All times were measured while other agents used the GPU ("under load").

## 1. Method

**Objects (level 1 -> object).** An object is a level-1 triple of the engine's rule (an anchor with a pair of its
`take` nearest points within the neighbourhood radius, span limits). Object rules (repeatable between query and map,
bounded per km2):

- `compact<n>`: per anchor point, the first n valid pairs in the order of the neighbour ranks (0,1), (0,2), (1,2),
  (0,3), ... (the most compact triangles); at most n objects per point;
- `all`: every level-1 triple of the pool (76,000 per km2 on the satellite map);
- `span<lo>-<hi>`: the level-1 triples whose longest side lies in [lo, hi] m.

Attributes of an object (no dependence on the pose): centroid; the three side lengths sorted (shape); the line of the
longest side (orientation modulo 180 deg); the full orientation A to B of the canonical order of `core/triples.py`
(period 360 deg) with a flag when A and B lie within 1.8 m of a swap.

**Level 2, triples of objects.** The engine's triple rule on the object centroids (each object with every pair of its
`take` nearest objects within `radius`, span limits); key = the 5-number descriptor of `core/triples.py` of the three
centroids, looked up with the engine's in-place lookup; after the lookup the three object pairs must agree in
orientation (the direction test `s2_dir` of the features work, period 180 deg, 15 deg) and shape (2.5 m aerial, 1.2 m
LiDAR). The candidates are fitted and voted on the centroids (the stages of `gpu/backend_tri.run_compact`); a group
is counted with the level-1 points at its pooled pose (aerial: the dense corner count set with directions; LiDAR: the
map objects of the reference count). Level 3 would be the same rule on level-2 objects (not built, section 7).

**Level 2, pairs of objects** (lead's request). Two objects that are neighbours (each object with each of its `take`
nearest objects at `min_dist` or more within `radius`); numbers: centroid distance, both full orientations relative to
the connecting line (period 360 deg; flip variants for flagged objects), both shapes; key (5 numbers, float32,
in-place lookup): distance, both orientations scaled to metres, both longest sides; exact tests after the lookup. A
candidate enters the engine as the triple (a, b, b) of the two centroids.

**On LiDAR** (`ours_gpu`, option `engine.extra.levels`, off when absent): objects and level-2 triples are built inside
each map keyframe view (the rule of the level-1 map tuples) and joined; the query takes its scan's objects. Modes:
`alone` (level 2 only) and `fallback` (level 2 first; if the decision refuses, the level-1 vote; the level-2 fits are
added to the tests of the level-1 decision).

Code: `src/ellipse_recog/core/levels.py` (rules, attributes, view-wise map build, LiDAR back-end, shape test),
`src/ellipse_recog/aerial/levels.py` (aerial engine of one piece, triples and pairs), `methods/ours_gpu.py` (the
option: 20 added lines), scripts `scripts/aerial/lv_*`, `scripts/limits/lv_*`.
