"""Map tuples of a large map built block by block (memory and time), with the SAME tuples as ``core.tuples.map_tuples``
(one view): the rule of ``methods/ours.wide_pool`` (each landmark with every k-1 of its ``take`` nearest, all within
``neighborhood_radius``, span limits) evaluated for the anchors of one block at a time on the block plus a margin
wider than the neighbourhood radius, so every anchor sees its true neighbours. Duplicates (one tuple from two anchors)
are removed. Tuples int32, descriptors float32 (the precision of the GPU lookup). Checked against ``map_tuples`` on the
flight-area map (scripts/aerial/check_blocktuples.py)."""
from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree


def _anchor_pool(x, anchors, desc, scfg, take):
    """wide_pool restricted to the given anchor rows of x (x: the block window)."""
    from ..tuplehash.descriptors import pairs
    k = desc.points
    n = len(x)
    if n < k or not len(anchors):
        return np.empty((0, k), np.int64)
    nn = min(n - 1, take)
    _, near = cKDTree(x).query(x[anchors], k=nn + 1)
    near = near[:, 1:]
    d2 = np.sum((x[near] - x[anchors][:, None]) ** 2, axis=-1)
    combos = np.array(list(combinations(range(nn), k - 1)))
    tuples = np.concatenate([np.broadcast_to(anchors[:, None, None], (len(anchors), len(combos), 1)),
                             near[:, combos]], -1)
    ok_nb = (d2 <= scfg.neighborhood_radius ** 2)[:, combos].all(-1)
    pts = x[tuples]
    ij = pairs(k)
    span = np.linalg.norm(pts[:, :, ij[:, 0]] - pts[:, :, ij[:, 1]], axis=-1).max(-1)
    valid = ok_nb & (span >= scfg.min_span) & (span <= scfg.max_span)
    return np.sort(tuples[valid], axis=1)


def canonical_fn(cfg):
    from ..core.tuples import descriptor, triple, triple_2d, triple_std
    if triple(cfg):
        from ..core.triples import canonical, canonical_2d, canonical_std
        if triple_std(cfg):
            return canonical_std
        if triple_2d(cfg):
            return lambda P: canonical_2d(P, cfg.scale == 'normalised')
        return canonical
    return descriptor(cfg).canonical


def block_tuples(x: np.ndarray, cfg, block_m: float = 1000.0, log=None):
    from ..core.tuples import _take, descriptor, spatial_config
    desc, scfg, take = descriptor(cfg), spatial_config(cfg), _take(cfg)
    if take is None:
        raise NotImplementedError('block_tuples: the wide_pool rule (take != 5 or triples) only')
    margin = float(scfg.neighborhood_radius) + 1.0
    x = np.asarray(x, np.float64)
    if len(x) >= 2 ** 31:
        raise ValueError('block_tuples: landmark indices must fit in int32')
    lo, hi = x[:, :2].min(0), x[:, :2].max(0)
    nb = np.ceil((hi - lo) / block_m).astype(int) + 1
    T = []
    for bi in range(nb[0]):
        for bj in range(nb[1]):
            c0 = lo + np.array([bi, bj]) * block_m
            c1 = c0 + block_m
            win = np.flatnonzero((x[:, 0] >= c0[0] - margin) & (x[:, 0] < c1[0] + margin) &
                                 (x[:, 1] >= c0[1] - margin) & (x[:, 1] < c1[1] + margin))
            if len(win) < desc.points:
                continue
            xw = x[win]
            core = np.flatnonzero((xw[:, 0] >= c0[0]) & (xw[:, 0] < c1[0]) & (xw[:, 1] >= c0[1]) & (xw[:, 1] < c1[1]))
            local = _anchor_pool(xw, core, desc, scfg, take)
            if len(local):
                T.append(win[local].astype(np.int32))
        if log:
            log(f'block column {bi + 1}/{nb[0]}: {sum(len(t) for t in T):,} tuples (with duplicates)')
    if not T:
        raise ValueError('block_tuples: no map tuples')
    # duplicates removed in the row order of np.unique(axis=0) (lexicographic), with int32 rows and one sort, so
    # that 2,500 km2 maps fit in memory (same tuples in the same order as before)
    pool = np.concatenate(T)
    del T
    pool = pool[np.lexsort(pool.T[::-1])]
    keep = np.ones(len(pool), bool)
    keep[1:] = (pool[1:] != pool[:-1]).any(1)
    pool = pool[keep]
    del keep
    canonical = canonical_fn(cfg)
    ts = hs = None
    k = 0
    for s in range(0, len(pool), 1 << 20):
        tt = pool[s:s + (1 << 20)]
        h, order, valid = canonical(x[tt])
        if hs is None:                                 # filled in place: no copy of the whole map at the end
            hs = np.empty((len(pool), h.shape[1]), np.float32)
            ts = np.empty((len(pool), pool.shape[1]), np.int32)
        nv = int(valid.sum())
        hs[k:k + nv] = h[valid]
        ts[k:k + nv] = np.take_along_axis(tt, order, axis=1)[valid]
        k += nv
    return ts[:k], hs[:k]
