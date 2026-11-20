"""Tuples and descriptors of the engine (both tuple variants, one code path).

- ``dim = 3``: the ``frame`` descriptor of ``tuplehash`` (6 numbers; 5 when normalised by |AB|);
- ``dim = 2``: the ``astrometry`` quad of ``tuplehash`` (metric variant: |AB| and the 4 quad coordinates;
  normalised: the 4 quad coordinates).

Map tuples: every landmark with every 3 of its ``take`` nearest landmarks inside one view (the map-side rule
of ``tuplehash.index.tuple_pool`` when ``take = 5``, ``methods/ours.wide_pool`` otherwise), the union over
all views, canonical order and descriptor from ``Descriptor.canonical``. This is the loop of
``methods/ours.keyframe_index`` over a list of index arrays instead of observation records, without the
record cap and without the processor k-d trees.

Map tuple selection (scale plan S4, off unless a method asks for it): :func:`select_map_tuples` keeps at most
K map tuples per lookup cell of the descriptor space or drops whole crowded cells (a stop list); the method
passes the kept tuples to ``Engine(..., tuples=, hashes=)`` and names its cache after the selection.

Query tuples: the map rule on the query (``methods/ours._map_rule_pool``), largest span first, capped at
``query_cap``. Query descriptors: all valid orderings of every tuple on the GPU (``gpu/torch_ops.variants``
in 3D, :func:`quad_variants` in 2D, both the rule of ``Descriptor.variants``).
"""
from __future__ import annotations

import numpy as np

from ..tuplehash.descriptors import Descriptor
from ..tuplehash.index import SpatialConfig, tuple_pool

BIG = 1e12


def similarity(cfg) -> bool:
    """Scale is estimated (similarity fits) when the descriptor is normalised, the scale has a covariance
    term or the scale is a vote dimension."""
    return cfg.scale != 'none' or bool(cfg.vote_scale)


def triple(cfg) -> bool:
    """Triples with a known vertical (``extra['tuple'] = 'triple_gravity'``, :mod:`core.triples`), or 2D triples
    (``'triple_2d'``, option of 2026-11-20)."""
    return cfg.extra.get('tuple', 'quad') in ('triple_gravity', 'triple_std', 'triple_2d')


def triple_2d(cfg) -> bool:
    """2D triples (``extra['tuple'] = 'triple_2d'``, dim = 2): metric with ``scale = 'none'``, the triangle shape
    only with ``scale = 'normalised'`` (:func:`core.triples.canonical_2d`)."""
    return cfg.extra.get('tuple', 'quad') == 'triple_2d'


def triple_std(cfg) -> bool:
    """Ablation: triples with the descriptor of STD (three sorted side lengths, no vertical, 6-DoF fits)."""
    return cfg.extra.get('tuple', 'quad') == 'triple_std'


def descriptor(cfg) -> Descriptor:
    """The ``tuplehash`` descriptor of quads. For triples only ``points`` (3) is used, by the tuple rules."""
    if triple(cfg):
        return Descriptor('frame', 3, 3)
    kind = 'frame' if cfg.dim == 3 else 'astrometry'
    return Descriptor(kind, cfg.dim, 4, scale_invariant=cfg.scale == 'normalised')


def width(cfg) -> int:
    """Number of descriptor values."""
    from .triples import WIDTH, WIDTH_2D, WIDTH_STD
    if triple_2d(cfg):
        return WIDTH_2D[cfg.scale == 'normalised']
    return (WIDTH_STD if triple_std(cfg) else WIDTH) if triple(cfg) else descriptor(cfg).width


def spatial_config(cfg) -> SpatialConfig:
    """The ``tuplehash`` configuration for the tuple rules (only spans, neighbourhood and noise are read)."""
    return SpatialConfig(noise=cfg.order_slack / 6.0, hash_radius=cfg.hash_radius, fit_radius=cfg.fit_radius,
                         verification_radius=cfg.count_radius,
                         neighborhood_radius=cfg.neighborhood_radius if cfg.neighborhood_radius else BIG,
                         min_span=cfg.min_span if cfg.min_span else 1e-9,
                         max_span=cfg.max_span if cfg.max_span else BIG, max_samples=max(int(cfg.query_cap), 1))


def _take(cfg) -> int | None:
    if triple(cfg):                                     # every 2 of the take nearest (wide_pool)
        return int(cfg.take)
    return None if cfg.take == 5 else int(cfg.take)     # None: the ported rule of tuple_pool (4 points + 1)


def _pool(x, desc, scfg, take):
    from ..methods.ours import wide_pool
    if take is None:
        return tuple_pool(x, np.zeros((len(x), 1)), desc, scfg, 'geometry')
    return wide_pool(x, desc, scfg, take)


def map_tuples(x: np.ndarray, views: list[np.ndarray] | None, cfg, chunk: int = 4096):
    """Tuples (T, 4) in canonical order and descriptors (T, w) of the map; tuples are formed inside each
    view (``views is None``: one view with all landmarks)."""
    desc, scfg, take = descriptor(cfg), spatial_config(cfg), _take(cfg)
    x = np.asarray(x, np.float64)
    views = [np.arange(len(x))] if views is None else views
    pools = []
    for ids in views:
        ids = np.unique(np.asarray(ids, np.int64))
        if len(ids) < desc.points:
            continue
        local = _pool(x[ids], desc, scfg, take)
        if len(local):
            pools.append(ids[local])
    if not pools:
        return np.empty((0, desc.points), np.int64), np.empty((0, width(cfg)))
    pool = np.unique(np.sort(np.concatenate(pools), axis=1), axis=0)
    if triple(cfg):
        from .triples import canonical, canonical_2d, canonical_std
        if triple_std(cfg):
            canonical = canonical_std
        elif triple_2d(cfg):
            norm = cfg.scale == 'normalised'
            canonical = lambda P: canonical_2d(P, norm)  # noqa: E731
    else:
        canonical = desc.canonical
    hs, ts = [], []
    for s in range(0, len(pool), chunk):
        tt = pool[s:s + chunk]
        h, order, valid = canonical(x[tt])
        hs.append(h[valid])
        ts.append(np.take_along_axis(tt, order, axis=1)[valid])
    return np.concatenate(ts), np.concatenate(hs)


# ---- map tuple selection (scale plan S4: stop list for crowded descriptor cells) -----------------------------
SELECT_RULES = ('cap_span', 'cap_random', 'drop_cells', 'min_views')


def map_tuple_views(x: np.ndarray, views: list[np.ndarray] | None, cfg, tuples: np.ndarray) -> np.ndarray:
    """In how many views each of the given map tuples is formed by the rule of :func:`map_tuples` (the same
    per-view pools; a tuple of ``map_tuples`` is formed in at least one view)."""
    desc, scfg, take = descriptor(cfg), spatial_config(cfg), _take(cfg)
    x = np.asarray(x, np.float64)
    views = [np.arange(len(x))] if views is None else views
    B = np.int64(len(x))

    def key(t):
        t = np.sort(np.asarray(t, np.int64), axis=1)
        k = t[:, 0]
        for j in range(1, t.shape[1]):
            k = k * B + t[:, j]
        return k

    keys = []
    for ids in views:
        ids = np.unique(np.asarray(ids, np.int64))
        if len(ids) < desc.points:
            continue
        local = _pool(x[ids], desc, scfg, take)
        if len(local):
            keys.append(key(ids[local]))
    if not keys or not len(tuples):
        return np.zeros(len(tuples), np.int64)
    uk, cnt = np.unique(np.concatenate(keys), return_counts=True)
    tk = key(tuples)
    i = np.searchsorted(uk, tk).clip(max=len(uk) - 1)
    return np.where(uk[i] == tk, cnt[i], 0)


def cell_occupancy(hashes: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """Lookup cell of every map tuple (cells of side ``cell`` in descriptor space, origin 0, the same for every
    map) as a dense id, and the number of map tuples in each cell. Returns (cell id per tuple, count per cell)."""
    k = np.floor(np.asarray(hashes, np.float64) / cell).astype(np.int64)
    if not len(k):
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    k -= k.min(0)
    bits = [int(v).bit_length() for v in k.max(0)]
    if sum(bits) > 62:                                   # cannot pack: slower row-wise unique
        _, inv, n = np.unique(k, axis=0, return_inverse=True, return_counts=True)
        return inv.reshape(-1), n
    key = np.zeros(len(k), np.int64)
    for j, b in enumerate(bits):
        key = (key << b) | k[:, j]
    _, inv, n = np.unique(key, return_inverse=True, return_counts=True)
    return inv.reshape(-1), n


def stable_random(tuples: np.ndarray, seed: int = 0) -> np.ndarray:
    """A fixed pseudo-random number per tuple from its object ids (splitmix64 of the sorted ids): the same
    tuple gets the same number in every build, independent of the tuple order. ``seed`` (default 0, the frozen
    numbers; docs/corners_check.md): the start value of the mix is the splitmix64 finaliser of the seed (0 for seed 0),
    so another seed gives another fixed draw."""
    t = np.sort(np.asarray(tuples, np.int64), axis=1).astype(np.uint64)
    z = np.zeros(len(t), np.uint64)
    with np.errstate(over='ignore'):
        if seed:
            s = np.uint64(int(seed) % (1 << 64)) * np.uint64(0x9E3779B97F4A7C15)
            s ^= s >> np.uint64(31)
            s *= np.uint64(0xBF58476D1CE4E5B9)
            s ^= s >> np.uint64(27)
            z[:] = s
        for j in range(t.shape[1]):
            z = (z ^ t[:, j]) * np.uint64(0x9E3779B97F4A7C15)
            z ^= z >> np.uint64(31)
            z *= np.uint64(0xBF58476D1CE4E5B9)
            z ^= z >> np.uint64(27)
    return z


def tag_weighted_keys(tuples: np.ndarray, tagged: np.ndarray, weight: float, seed: int = 0) -> np.ndarray:
    """Sort keys of the weighted random choice of ``cap_random`` (tag weight, docs/spires_e2e.md): the exponential race
    of Efraimidis and Spirakis (2006). u = the pseudo-random number of :func:`stable_random` in (0, 1); key =
    -ln(1 - u) / w with w = ``weight`` for a tuple with a tagged landmark (``tagged``) and 1 otherwise; the K
    smallest keys of a cell stay. This is a draw without replacement with probabilities proportional to w: a tagged
    tuple is w times as likely to be drawn first. The key grows with u, so with w = 1 it keeps the order of
    :func:`stable_random` (ties of the 53-bit u are broken by the 64-bit number, see :func:`select_map_tuples`)."""
    z = stable_random(tuples, seed)
    u = ((z >> np.uint64(11)).astype(np.float64) + 0.5) / float(1 << 53)
    return -np.log1p(-u) / np.where(np.asarray(tagged, bool), float(weight), 1.0)


def weighted_cap(tagged: np.ndarray, cap: int, weight: float) -> np.ndarray:
    """Rows of a ranked tuple pool (rank order: largest span first) that the query cap keeps with the tag weight
    (docs/spires_e2e.md). The cap is a deterministic ranking, not a draw; the closest equivalent of "w times as likely
    to be kept": a tuple with a tagged landmark takes the rank r / w instead of r (r = 0, 1, ...), the ``cap`` tuples
    with the smallest such rank stay (ties by r), in their original rank order. If the cap keeps the first share f of
    a pool, a tagged tuple stays when its rank lies in the first share w f: under a uniform rank its chance to stay is
    w times larger (at most 1). With w = 1, or a pool not larger than the cap, these are the first ``cap`` rows."""
    n = len(tagged)
    if n <= cap or weight == 1:
        return np.arange(min(n, cap))
    r = np.arange(n, dtype=np.float64)
    eff = np.where(np.asarray(tagged, bool), r / float(weight), r)
    return np.sort(np.lexsort((r, eff))[:cap])


def select_map_tuples(tuples: np.ndarray, hashes: np.ndarray, spec: dict, hash_radius: float,
                      view_count: np.ndarray | None = None, tagged: np.ndarray | None = None):
    """Rows of the map tuples that a stop list keeps (sorted), and a dictionary that describes the selection.

    ``spec``: ``rule`` one of :data:`SELECT_RULES`, ``drop`` the share of the map tuples to remove (relative
    quantity, so that it transfers to a larger map), optional ``cell`` (default ``2 * hash_radius``, the cell of
    the lookup grid), optional ``weight`` (tag weight w, ``cap_random`` only; default 1 = off): a tuple with a tagged
    landmark (``tagged``, one flag per tuple) is w times as likely to be kept (:func:`tag_weighted_keys`); K is the
    same as without the weight, only the choice inside a crowded cell changes. Optional ``seed`` (``cap_random``
    only; default 0 = the frozen draw; docs/corners_check.md): another fixed pseudo-random draw
    (:func:`stable_random`), K unchanged; for the spread of the method between draws.

    - ``cap_span``: at most K tuples per cell, the K with the longest horizontal |AB| (``hashes[:, 0]``) stay;
    - ``cap_random``: at most K tuples per cell, a fixed pseudo-random choice (:func:`stable_random`);
    - ``drop_cells``: every tuple of a cell with more than L tuples goes;
    - ``min_views`` (further variant, not a stop list): only tuples formed in at least ``views`` map views stay
      (``view_count`` from :func:`map_tuple_views`); no ``drop``.

    K (or L) is the smallest value that removes at most ``drop`` of the tuples. The description holds K or L,
    the median and mean cell occupancy seen by a tuple, and the share removed.
    """
    rule = spec.get('rule')
    if rule not in SELECT_RULES:
        raise ValueError(f'map_select.rule must be one of {SELECT_RULES}')
    unknown = set(spec) - {'rule', 'drop', 'cell', 'views', 'weight', 'seed'}
    if unknown:
        raise ValueError(f'unknown map_select keys {sorted(unknown)}')
    seed = int(spec.get('seed', 0))
    if seed and rule != 'cap_random':
        raise ValueError('map_select.seed is for rule = "cap_random"')
    weight = float(spec.get('weight', 1.0))
    if weight != 1.0:
        if rule != 'cap_random':
            raise ValueError('map_select.weight (tag weight) is for rule = "cap_random"')
        if tagged is None or len(tagged) != len(tuples):
            raise ValueError('map_select.weight needs one tag flag per map tuple')
        if not weight > 0:
            raise ValueError('map_select.weight must be positive')
    if rule == 'min_views':
        if view_count is None or len(view_count) != len(tuples):
            raise ValueError('min_views needs the view count of every map tuple')
        rows = np.flatnonzero(np.asarray(view_count) >= int(spec['views']))
        T = len(tuples)
        return rows, dict(rule=rule, views=int(spec['views']), tuples_in=T, limit=int(spec['views']),
                          removed=int(T - len(rows)), removed_share=float(1 - len(rows) / max(T, 1)))
    drop = float(spec['drop'])
    cell = float(spec.get('cell') or 2 * hash_radius)
    T = len(tuples)
    inv, n = cell_occupancy(hashes, cell)
    seen = n[inv]                                        # occupancy of the cell of each tuple
    info = dict(rule=rule, drop_target=drop, cell=cell, tuples_in=T, cells=len(n),
                occupancy_median=float(np.median(seen)) if T else 0.0, occupancy_mean=float(seen.mean()) if T else 0.0)
    if not T or drop <= 0:
        return np.arange(T), dict(info, limit=None, removed=0, removed_share=0.0)
    budget = drop * T
    if rule == 'drop_cells':
        # removed(L) = sum of n over the cells with n > L; smallest L (a cell size that occurs) with
        # removed(L) <= budget
        ns = np.sort(n)
        tail = np.r_[np.cumsum(ns[::-1])[::-1], 0]       # tail[i] = sum(ns[i:])
        vals = np.unique(n)
        removed = tail[np.searchsorted(ns, vals, side='right')]
        L = int(vals[np.argmax(removed <= budget)])     # removed is 0 at the largest value
        keep = seen <= L
        limit = L
    else:
        # removed(K) = sum over cells of max(n - K, 0); smallest K with removed(K) <= budget
        lo, hi = 1, int(n.max())
        while lo < hi:
            mid = (lo + hi) // 2
            if np.maximum(n - mid, 0).sum() <= budget:
                hi = mid
            else:
                lo = mid + 1
        K = lo
        if rule == 'cap_span':
            score = -np.asarray(hashes[:, 0], np.float64)          # longest first
            tie = stable_random(tuples)
            order = np.lexsort((tie, score, inv))
        elif weight != 1.0:                                           # tag weight (off by default)
            order = np.lexsort((stable_random(tuples, seed), tag_weighted_keys(tuples, tagged, weight, seed), inv))
            info.update(weight=weight, tagged=int(np.count_nonzero(tagged)))
        else:
            order = np.lexsort((stable_random(tuples, seed), inv))
        if seed:
            info.update(seed=seed)
        first = np.r_[0, np.cumsum(n)[:-1]]                           # start of each cell in the sorted order
        rank = np.empty(T, np.int64)
        rank[order] = np.arange(T) - first[inv[order]]
        keep = rank < K
        limit = K
    rows = np.flatnonzero(keep)
    return rows, dict(info, limit=limit, limit_over_median=limit / max(info['occupancy_median'], 1e-9),
                      removed=int(T - len(rows)), removed_share=float(1 - len(rows) / T))


def query_pool(x: np.ndarray, cfg) -> np.ndarray:
    """Query tuples by the map rule, largest span first, at most ``query_cap``."""
    from ..methods.ours import _map_rule_pool
    return _map_rule_pool(int(cfg.query_cap), _take(cfg))(np.asarray(x, np.float64), None, descriptor(cfg),
                                                          spatial_config(cfg), 'geometry')


# ---- query descriptors on the GPU ------------------------------------------------------------------------
def quad_variants(P, noise: float):
    """P (T, 4, 2). All orderings of ``quad_query_variants`` (every near-longest pair as AB, both directions,
    both orders of C and D), as indices into ``torch_ops.ORD``; returns the 4 quad coordinates (V, 4), tuple
    and ordering index. Same rule and numbers as ``Descriptor('astrometry').variants``."""
    import torch
    from ..gpu.torch_ops import ORD
    pp = P[:, ORD]                                                     # (T, 24, 4, 2)
    dist = (pp[..., :, None, :] - pp[..., None, :, :]).norm(dim=-1)
    ab = dist[..., 0, 1]
    good = ab >= torch.clamp(dist.amax((-1, -2)) - 6 * noise, min=1e-6)
    a = pp[..., 0, :]
    diag = pp[..., 1, :] - a
    l2 = (diag ** 2).sum(-1).clamp_min(1e-30)
    perp = torch.stack([-diag[..., 1], diag[..., 0]], -1)
    rel = pp[..., 2:, :] - a[..., None, :]                             # (T, 24, 2, 2)
    along = (rel * diag[..., None, :]).sum(-1) / l2[..., None]
    across = (rel * perp[..., None, :]).sum(-1) / l2[..., None]
    h = torch.stack([along + across, along - across], -1).reshape(*along.shape[:-1], 4)
    good &= torch.isfinite(h).all(-1)
    ti, oi = torch.nonzero(good, as_tuple=True)
    return h[ti, oi], ab[ti, oi], ti, oi


def query_descriptors(P, cfg):
    """Descriptors of all valid orderings of the query tuples P (T, 4, d) float64 on the GPU.

    Returns h (V, w), the |AB| length of every variant (V,), tuple index (V,) and ordering index (V,) into
    ``torch_ops.ORD``; ``w`` and the layout equal ``descriptor(cfg).width`` and ``Descriptor.canonical``."""
    import torch
    noise = cfg.order_slack / 6.0
    if triple_2d(cfg):
        from .triples import variants_2d
        return variants_2d(P, cfg.order_slack, cfg.scale == 'normalised')
    if triple(cfg):
        from .triples import variants as triple_variants, variants_std
        return (variants_std if triple_std(cfg) else triple_variants)(P, cfg.order_slack)
    if cfg.dim == 3:
        from ..gpu.torch_ops import variants
        h, ti, oi = variants(P, noise)
        length = h[:, 0]
        if cfg.scale == 'normalised':
            h = h[:, 1:] / length.clamp_min(1e-30)[:, None]
        return h, length, ti, oi
    h, length, ti, oi = quad_variants(P, noise)
    if cfg.scale != 'normalised':
        h = torch.cat([length[:, None], h], 1)
    return h, length, ti, oi


def coordinate_scale(cfg, width: int):
    """Optional factor per descriptor dimension (``extra['quad_unit']``, 2D metric only): the 4 quad
    coordinates are multiplied by this length so that one metric radius applies to all 5 numbers. None =
    the descriptor of ``tuplehash`` unchanged."""
    unit = cfg.extra.get('quad_unit')
    if unit is None or cfg.dim != 2 or cfg.scale == 'normalised' or triple(cfg):
        return None
    return np.array([1.0] + [float(unit)] * (width - 1))


def normalise(h, dim: int):
    """Scale-free part of a metric descriptor (``scale = 'term'`` looks up with it): 3D frame ``h[1:] / L``,
    2D quad the 4 coordinates. Same numbers as ``descriptor(normalised)``. Works on numpy and torch."""
    return h[:, 1:] / h[:, :1] if dim == 3 else h[:, 1:]
