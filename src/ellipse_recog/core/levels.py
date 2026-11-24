"""Hash levels ("hash of hashes", brief "levels", docs/sat_levels.md; 2026-11-24, exploratory, off by default).

A level-1 triple becomes an OBJECT: position = centroid of its three points, attributes = its shape and its
orientation. Level 2 = the triple rule of the engine run on the object centroids (each object with every pair of
its ``take`` nearest objects, neighbourhood radius and span limits): a level-2 triple holds 3 objects (5 to 9 points).
Its lookup key is the 5-number descriptor of ``core/triples.py`` on the three centroids; the attributes of the three
object pairs are tested after the lookup. Level 3 = the same rule on level-2 objects.

Object rule (must be repeatable between query and map and bounded per km2): ``compact``: per anchor point, among
the pairs of its ``take`` nearest points within the neighbourhood radius, taken in the order of the neighbour ranks
(0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3), ..., the first ``per_anchor`` pairs whose triple meets the span
limits. Every object is a level-1 triple of the engine's rule (the same anchor, the same neighbours, the same
limits), so it is in the level-1 pool of the map. At most ``per_anchor`` objects per point.

Object attributes (all invariant under a rotation about the vertical and a translation):
- ``shape``: the three side lengths sorted from short to long (no dependence on the order of the points);
- ``orient``: the horizontal direction of the longest side, modulo pi (radians; the sign of a side is not
  repeatable when two sides have about the same length, its line is);
- ``dz``: (3D only) the heights of the points above the lowest one, sorted (not used in 2D).

The functions take numpy arrays and are shared by the aerial demo (2D points lifted with z = 0) and LiDAR (3D points
with a known vertical).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def rank_pairs(take: int) -> np.ndarray:
    """Pairs (i, j), i < j, of neighbour ranks 0..take-1 in the order (i + j, i): the most compact first."""
    p = [(i, j) for j in range(take) for i in range(j)]
    p.sort(key=lambda ij: (ij[0] + ij[1], ij[0]))
    return np.array(p, np.int64).reshape(-1, 2)


def _span(P: np.ndarray) -> np.ndarray:
    """Largest distance between the points of each tuple P (..., k, d)."""
    d = np.linalg.norm(P[..., :, None, :] - P[..., None, :, :], axis=-1)
    return d.max((-1, -2))


def _near(tree, x, a, nn: int, min_dist: float):
    """The ``nn`` nearest points of the anchors ``a`` (rows of x), skipping those closer than ``min_dist`` (and the
    anchor itself); missing neighbours get the index len(x) and an infinite distance."""
    n = len(x)
    if min_dist <= 0:
        d, near = tree.query(x[a], k=nn + 1)
        return near[:, 1:], d[:, 1:]
    k = min(n, nn + 1)
    while True:                                        # enough candidates beyond min_dist for every anchor
        d, near = tree.query(x[a], k=k)
        d, near = d.reshape(len(a), -1), near.reshape(len(a), -1)
        far = (d >= min_dist) & (near != a[:, None]) & (near < n)
        if (far.sum(1) >= nn).all() or k >= n:
            break
        k = min(n, 2 * k)
    rank = np.cumsum(far, axis=1) - 1
    out = np.full((len(a), nn), n, np.int64)
    dd = np.full((len(a), nn), np.inf)
    r, c = np.nonzero(far & (rank < nn))
    out[r, rank[r, c]] = near[r, c]
    dd[r, rank[r, c]] = d[r, c]
    return out, dd


def anchor_triples(x: np.ndarray, take: int, radius: float, min_span: float, max_span: float,
                   anchors: np.ndarray | None = None, per_anchor: int = 0, chunk: int = 1 << 16,
                   min_dist: float = 0.0) -> np.ndarray:
    """Triples of the engine's rule (``methods/ours.wide_pool``): each anchor with pairs of its ``take`` nearest
    points within ``radius``, span within [min_span, max_span] (Euclidean on all coordinates of ``x``).
    ``per_anchor`` = 0: every pair (the level-1 pool); > 0: the first ``per_anchor`` valid pairs in rank order
    (:func:`rank_pairs`; the object rule ``compact``). ``min_dist`` > 0: the nearest points at ``min_dist`` or more
    (for dense object centroids). Returns sorted unique rows (T, 3) int64."""
    x = np.asarray(x, np.float64)
    n = len(x)
    if n < 3:
        return np.zeros((0, 3), np.int64)
    if n >= 1 << 21:
        raise ValueError('anchor_triples: at most 2^21 points (keys of 63 bits)')
    anchors = np.arange(n) if anchors is None else np.asarray(anchors, np.int64)
    nn = min(n - 1, int(take))
    tree = cKDTree(x)
    combos = rank_pairs(nn)
    ci, cj = combos[:, 0], combos[:, 1]
    xp = np.r_[x, np.full((1, x.shape[1]), np.nan)]   # index n: no neighbour
    out = []
    for s in range(0, len(anchors), chunk):
        a = anchors[s:s + chunk]
        near, dn = _near(tree, x, a, nn, min_dist)
        if min_dist <= 0:                              # the engine's test: squared distances from the coordinates
            dn = np.sqrt(np.sum((x[near] - x[a][:, None]) ** 2, axis=-1))
        ok = (dn <= radius)[:, ci] & (dn <= radius)[:, cj]
        pn = xp[near]                                  # (m, nn, d)
        with np.errstate(invalid='ignore'):
            dij = np.sqrt(np.sum((pn[:, ci] - pn[:, cj]) ** 2, axis=-1))
            sp = np.maximum(np.maximum(dn[:, ci], dn[:, cj]), dij)
            ok &= (sp >= min_span) & (sp <= max_span)
        if per_anchor > 0:
            ok &= np.cumsum(ok, axis=1) <= per_anchor
        r, c = np.nonzero(ok)
        T = np.sort(np.stack([a[r], near[r, ci[c]], near[r, cj[c]]], 1), axis=1)
        out.append((T[:, 0] << 42) | (T[:, 1] << 21) | T[:, 2])
    k = np.unique(np.concatenate(out)) if out else np.zeros(0, np.int64)
    m = (1 << 21) - 1
    return np.stack([k >> 42, (k >> 21) & m, k & m], 1)


def attributes(x: np.ndarray, objs: np.ndarray) -> dict:
    """Centroid (K, d), sorted side lengths (K, 3), orientation of the longest side modulo pi (K,), and in 3D the
    sorted heights above the lowest point (K, 3), of the objects ``objs`` (K, 3) over points ``x`` (N, d)."""
    x = np.asarray(x, np.float64)
    P = x[objs]                                                         # (K, 3, d)
    pairs = np.array([[1, 2], [0, 2], [0, 1]])                          # side opposite point 0, 1, 2
    v = P[:, pairs[:, 1]] - P[:, pairs[:, 0]]                           # (K, 3, d)
    hor = v[..., :2]
    side = np.linalg.norm(v, axis=-1)
    order = np.argsort(side, axis=1, kind='stable')
    longest = order[:, 2]
    vl = hor[np.arange(len(objs)), longest]
    out = dict(centroid=P.mean(1), shape=np.take_along_axis(side, order, axis=1),
               orient=np.mod(np.arctan2(vl[:, 1], vl[:, 0]), np.pi))
    if x.shape[1] == 3:
        z = P[..., 2]
        out['dz'] = np.sort(z - z.min(1, keepdims=True), axis=1)
    return out


def level_triples(c: np.ndarray, take: int, radius: float, min_span: float, max_span: float,
                  anchors: np.ndarray | None = None, min_dist: float = 0.0):
    """Level-2 triples over object centroids ``c`` (K, 3; 2D lifted with z = 0): the engine's triple rule on the
    centroids, canonical order and the 5-number descriptor of ``core/triples.canonical``. Returns (triples (T, 3)
    int32 in canonical order, descriptors (T, 5) float32)."""
    from .triples import canonical
    T = anchor_triples(c, take, radius, min_span, max_span, anchors, min_dist=min_dist)
    if not len(T):
        return np.zeros((0, 3), np.int32), np.zeros((0, 5), np.float32)
    c = np.asarray(c, np.float64)
    TS, HS = [], []
    for s in range(0, len(T), 1 << 21):                # pieces of 2 M triples (host memory)
        t = T[s:s + (1 << 21)]
        h, order, valid = canonical(c[t])
        TS.append(np.take_along_axis(t, order, axis=1)[valid].astype(np.int32))
        HS.append(h[valid].astype(np.float32))
    return np.concatenate(TS), np.concatenate(HS)


def wrap(d: np.ndarray, period: float) -> np.ndarray:
    d = np.mod(d, period)
    return np.minimum(d, period - d)


def objects_of(x: np.ndarray, rule: str, take: int, radius: float, min_span: float, max_span: float):
    """Objects (K, 3) of a point set and their attributes. Rules: ``compact<n>``, ``all`` (the level-1 pool),
    ``span<lo>-<hi>`` (level-1 triples whose longest side lies in [lo, hi])."""
    per = int(rule[7:]) if rule.startswith('compact') else 0
    objs = anchor_triples(x, take, radius, min_span, max_span, per_anchor=per)
    at = attributes(x, objs)
    if rule.startswith('span'):
        lo, hi = (float(v) for v in rule[4:].split('-'))
        k = (at['shape'][:, 2] >= lo) & (at['shape'][:, 2] <= hi)
        objs, at = objs[k], {n: v[k] for n, v in at.items()}
    return objs, at


def level_pool(c3: np.ndarray, lv: dict) -> np.ndarray:
    """Level-2 triples of the query objects (centroids (K, 3)): the map rule, largest span first, ties by the
    indices, at most ``lv['cap']`` (int32)."""
    T = anchor_triples(c3, int(lv['take']), float(lv['radius']), float(lv['min_span']), float(lv['max_span']),
                       min_dist=float(lv.get('min_dist', 0.0)))
    if not len(T):
        return np.zeros((0, 3), np.int32)
    P = np.asarray(c3, np.float64)[T]
    span = np.linalg.norm(P[:, :, None] - P[:, None, :], axis=-1).max((1, 2))
    o = np.lexsort((T[:, 2], T[:, 1], T[:, 0], -span))
    return T[o][:int(lv['cap'])].astype(np.int32)


def shape_filter(mtup, cand, pool, qshape, mshape, tol: float):
    """Keep the candidates (keys slot << 32 | layout row, twin mask in bits 48-53) whose three object pairs agree in
    shape: Euclidean distance of the sorted side lengths at most ``tol`` for each pair (query object of position k
    under the candidate's ordering against the map object k of the canonical map triple). The twin bits of the
    orderings that fail are cleared, as the direction test ``s2_dir`` does. ``mtup`` (rows, 3) map triples in the
    layout order, ``pool`` the query triples, ``qshape`` / ``mshape`` (objects, 3) float64 on the GPU."""
    import torch
    from ..gpu.kernels_tri import PERM3
    n = len(cand)
    if not n:
        return cand
    perm = torch.as_tensor(np.asarray(PERM3), device=cand.device)                 # (6, 3)
    mt = mtup.view(-1, 3)
    pool3 = pool.view(-1, 3).long()
    sh = torch.arange(6, device=cand.device)
    out = []
    for s in range(0, n, 1 << 22):
        c = cand[s:s + (1 << 22)]
        slot = (c >> 32) & 0xffff
        mask = (c >> 48) & 63
        row = c & 0xffffffff
        t, o = slot // 6, slot % 6
        mo = mt[row].long()                                                      # (m, 3) map objects, canonical
        qt = pool3[t]                                                            # (m, 3) query objects of the triple
        ok = torch.ones((len(c), 6), dtype=torch.bool, device=c.device)
        for k in range(3):                                                       # position k under ordering j
            qk = qt.gather(1, perm[:, k][None].expand(len(c), 6))                 # (m, 6)
            ok &= (qshape[qk] - mshape[mo[:, k]][:, None]).norm(dim=-1) <= tol
        keep = ok.gather(1, o[:, None])[:, 0]
        bits = (ok.long() << sh).sum(1)
        c = (c & ((1 << 48) - 1)) | ((mask & bits) << 48)
        out.append(c[keep])
    return torch.cat(out)


# ---- level 2 of the LiDAR triples (``ours_gpu`` with ``engine.extra['levels']``; off when absent) -------------------
LIDAR_DEFAULTS = dict(rule='compact2', take=8, radius=40.0, min_span=4.0, max_span=60.0, min_dist=0.0, key_tol=0.8,
                      shape_tol=1.2, orient_deg=15.0, fit_radius=0.5, cap=1024, chunk=128, mode='fallback')


class _FilteredGrid:
    """The in-place lookup of the level-2 backend with the attribute tests: ``candidates`` looks up in pieces of
    ``chunk`` query triples (6 orderings each, so the twins stay together) and applies the orientation test
    (``s2_dir``, period 180 deg) and the shape test to each piece; the cap applies after the tests. Every other
    attribute is the lookup's."""

    def __init__(self, grid, morient, mshape, orient_tol: float, shape_tol: float, chunk: int):
        self._g, self.morient, self.mshape = grid, morient, mshape
        self.orient_tol, self.shape_tol, self.chunk = float(orient_tol), float(shape_tol), int(chunk)
        self.q = None                                  # (pool, x, qorient, qshape) of the running query

    def __getattr__(self, k):
        return getattr(self._g, k)

    def candidates(self, h, good, cap, nper: int = 0):
        import math
        import torch
        from ..gpu import kernels_scale as KS
        pool, x, qor, qsh = self.q
        step = 6 * self.chunk
        parts, n_all = [], 0
        for a0 in range(0, len(good), step):
            c, nn = self._g.candidates(h[a0:a0 + step], good[a0:a0 + step], None, nper=nper)
            n_all += nn
            if len(c):
                if a0:
                    c = c + (a0 << 32)
                c = KS.dir_filter(c, pool, x, self._g.tup, self._g.xm, qor, self.morient, math.pi, self.orient_tol)
                parts.append(shape_filter(self._g.mtup, c, pool, qsh, self.mshape, self.shape_tol))
            del c
        cand = torch.cat(parts) if parts else torch.zeros(0, dtype=torch.int64, device=h.device)
        self.n_filtered = len(cand)
        if cap is not None and len(cand) > cap:
            cand = cand[:cap]
        return cand, n_all


class LevelBackend:
    """Level 2 over the map objects of a triple map (3D, known vertical): objects by the rule ``lv['rule']`` on the
    map objects (the level-1 rule of ``cfg``: take, neighbourhood radius, spans), level-2 triples over their
    centroids, a ``gpu/backend_tri.TripleBackend`` on the centroids whose lookup applies the attribute tests. The
    groups of a query are recounted with the level-1 objects (the count of the reference) at their pooled pose."""

    def __init__(self, xm: np.ndarray, cfg, lv: dict, device: str = 'cuda'):
        import copy
        import math
        import torch
        from ..gpu.backend_tri import TripleBackend
        self.lv = {**LIDAR_DEFAULTS, **dict(lv)}
        unknown = set(self.lv) - set(LIDAR_DEFAULTS)
        if unknown:
            raise ValueError(f'unknown levels options {sorted(unknown)}')
        if self.lv['mode'] not in ('alone', 'fallback'):
            raise ValueError("levels.mode must be 'alone' or 'fallback'")
        self.cfg1 = cfg
        xm = np.asarray(xm, np.float64)
        self.rule1 = (int(cfg.take), float(cfg.neighborhood_radius), float(cfg.min_span), float(cfg.max_span))
        objs, at = objects_of(xm, self.lv['rule'], *self.rule1)
        t2, h2 = level_triples(at['centroid'], int(self.lv['take']), float(self.lv['radius']),
                               float(self.lv['min_span']), float(self.lv['max_span']),
                               min_dist=float(self.lv['min_dist']))
        self.n_objects, self.n_level2 = len(objs), len(t2)
        c2 = copy.deepcopy(cfg)
        c2.take = min(int(self.lv['take']), 8)
        c2.neighborhood_radius = float(self.lv['radius'])
        c2.min_span, c2.max_span = float(self.lv['min_span']), float(self.lv['max_span'])
        c2.hash_radius, c2.fit_radius = float(self.lv['key_tol']), float(self.lv['fit_radius'])
        c2.query_cap = int(self.lv['cap'])
        c2.extra = {k: v for k, v in cfg.extra.items() if k != 'levels'}
        self.be = TripleBackend(at['centroid'], t2, h2, c2, device=device, lookup=dict(kind='inplace', fmt='none'))
        self.be.pool = self._pool
        self.grid = _FilteredGrid(self.be.grid, torch.as_tensor(np.asarray(at['orient'], np.float32), device=device),
                                  torch.as_tensor(at['shape'], device=device), math.radians(self.lv['orient_deg']),
                                  float(self.lv['shape_tol']), int(self.lv['chunk']))
        self.be.grid = self.grid
        self.device = device

    def _pool(self, x):
        import torch
        T = level_pool(x.cpu().numpy(), self.lv)
        cap = max(int(self.lv['cap']), 1)
        pool = torch.zeros((cap, 3), dtype=torch.int32, device=x.device)
        if len(T):
            pool[:len(T)] = torch.as_tensor(T, device=x.device)
        self.grid.q = (pool, x) + self.grid.q[2:]
        return pool, torch.tensor([len(T)], dtype=torch.int32, device=x.device)

    def run(self, x: np.ndarray, count_grid) -> dict:
        """Groups of one query (query objects ``x`` (N, 3)) in the keys of ``TripleBackend.run_compact``; ``count``
        is the count of the query objects against the level-1 map (``count_grid``, the back-end's ``objects``) at
        the pooled pose of each group."""
        import time
        import torch
        from ..gpu.kernels_tri import shift_counts
        t0 = time.perf_counter()
        x = np.asarray(x, np.float64)
        objs, at = objects_of(x, self.lv['rule'], *self.rule1)
        res = dict(n=len(x), tuples=0, probes=0, candidates=0, fits=0, groups=0, count=np.zeros(0, int),
                   level2_objects=len(objs), level2_filtered=0)
        if len(objs) < 3:
            res['timing'] = dict(level2_s=time.perf_counter() - t0)
            return res
        self.grid.q = (None, None, torch.as_tensor(np.asarray(at['orient'], np.float32), device=self.device),
                       torch.as_tensor(at['shape'], device=self.device))
        r = self.be.run_compact(at['centroid'])
        r['n'] = len(x)
        r['level2_objects'] = len(objs)
        r['level2_filtered'] = int(getattr(self.grid, 'n_filtered', 0))
        if r.get('groups'):
            xq = torch.as_tensor(x, device=self.device)
            r['count_level2'] = r['count']
            r['count'] = np.array([int(shift_counts(r['R_pool'][g], r['t_pool'][g], np.zeros((1, 2)), xq,
                                                    count_grid)[0]) for g in range(r['groups'])], np.int64)
            e = np.zeros(0, np.int64)
            r.update(match_pose=e, match_q=e, match_m=e)      # the matches of the centroids are not query objects
        r.setdefault('timing', {})
        r['timing'] = {f'level2_{k}': v for k, v in r['timing'].items()}
        r['timing']['level2_s'] = time.perf_counter() - t0
        return r
