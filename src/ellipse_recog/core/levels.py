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

import math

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
    # full orientation (period 2 pi): from A to B, AB the longest side, A the end nearer to the third point C (the
    # canonical order of core/triples); ``flip`` = A and B within ``3 x 0.6 m`` of a swap (two orientations possible)
    r = np.arange(len(objs))
    c = longest                                                         # C: the point opposite the longest side
    a_, b_ = pairs[c, 0], pairs[c, 1]
    dca = np.linalg.norm((P[r, a_] - P[r, c])[:, :2], axis=1)
    dcb = np.linalg.norm((P[r, b_] - P[r, c])[:, :2], axis=1)
    A = np.where(dca <= dcb, a_, b_)
    B = np.where(dca <= dcb, b_, a_)
    vab = (P[r, B] - P[r, A])[:, :2]
    out['orient2'] = np.mod(np.arctan2(vab[:, 1], vab[:, 0]), 2 * np.pi)
    out['flip'] = np.abs(dca - dcb) <= 1.8
    out['flipd'] = np.abs(dca - dcb)
    if x.shape[1] == 3:
        z = P[..., 2]
        out['dz'] = np.sort(z - z.min(1, keepdims=True), axis=1)
    return out


def anchor_pairs(c: np.ndarray, take: int, radius: float, min_span: float, max_span: float,
                 min_dist: float = 0.0) -> np.ndarray:
    """Level-2 pairs of objects: each object with each of its ``take`` nearest (at ``min_dist`` or more) within
    ``radius``, distance within [min_span, max_span] (horizontal). Sorted unique rows (T, 2) int64."""
    c = np.asarray(c, np.float64)
    n = len(c)
    if n < 2:
        return np.zeros((0, 2), np.int64)
    tree = cKDTree(c[:, :2])
    nn = min(n - 1, int(take))
    keys = []
    for s in range(0, n, 1 << 15):                     # pieces of anchors (host memory)
        a = np.arange(s, min(n, s + (1 << 15)))
        near, d = _near(tree, c[:, :2], a, nn, min_dist)
        ok = (d <= radius) & (d >= min_span) & (d <= max_span) & (near < n)
        r, k = np.nonzero(ok)
        T = np.sort(np.stack([a[r], near[r, k]], 1), axis=1)
        keys.append((T[:, 0] << 31) | T[:, 1])
    k = np.unique(np.concatenate(keys)) if keys else np.zeros(0, np.int64)
    return np.stack([k >> 31, k & ((1 << 31) - 1)], 1)


def pair_numbers(c: np.ndarray, orient2: np.ndarray, T: np.ndarray):
    """Numbers of ordered object pairs T (V, 2): distance of the centroids (horizontal) and the two full orientations
    relative to the direction from the first to the second centroid (radians in [0, 2 pi))."""
    d = c[T[:, 1], :2] - c[T[:, 0], :2]
    phi = np.arctan2(d[:, 1], d[:, 0])
    return np.hypot(d[:, 0], d[:, 1]), np.mod(orient2[T[:, 0]] - phi, 2 * np.pi), np.mod(orient2[T[:, 1]] - phi,
                                                                                            2 * np.pi)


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


def view_levels(xm: np.ndarray, views, rule: str, rule1: tuple, lv: dict, objects_only: bool = False):
    """Objects and level-2 triples of a map seen in views (LiDAR keyframes; the rule of the level-1 map tuples,
    ``core/tuples.map_tuples``): the object rule inside each view, the union of the objects (global point ids); the
    level-2 rule on the centroids of the objects of each view, the union. ``views is None``: one view with all points.
    Returns (objects (K, 3) int64 sorted global ids, attributes, level-2 triples (T, 3) int32 canonical, descriptors
    (T, 5) float32)."""
    from .triples import canonical
    xm = np.asarray(xm, np.float64)
    n = len(xm)
    if n >= 1 << 21:
        raise ValueError('view_levels: at most 2^21 map points')
    views = [np.arange(n)] if views is None else views

    def enc(T):
        return (T[:, 0] << 42) | (T[:, 1] << 21) | T[:, 2]

    per = []
    for ids in views:
        ids = np.unique(np.asarray(ids, np.int64))
        if len(ids) < 3:
            continue
        o, _ = objects_of(xm[ids], rule, *rule1)
        if len(o):
            per.append(np.sort(ids[o], axis=1))
    if not per:
        return np.zeros((0, 3), np.int64), attributes(xm, np.zeros((0, 3), np.int64)), np.zeros((0, 3), np.int32), \
            np.zeros((0, 5), np.float32)
    ko = np.unique(np.concatenate([enc(g) for g in per]))
    m = (1 << 21) - 1
    objs = np.stack([ko >> 42, (ko >> 21) & m, ko & m], 1)
    at = attributes(xm, objs)
    if objects_only:
        return objs, at, np.zeros((0, 3), np.int32), np.zeros((0, 5), np.float32)
    c = at['centroid']
    k2, block = [], []
    pairs = lv.get('form', 'triples') == 'pairs'

    def uniq(parts):                                   # unique rows of int32 arrays (sorted rows), one array
        a = np.ascontiguousarray(np.concatenate(parts).astype(np.int32))
        v = a.view(np.dtype((np.void, a.dtype.itemsize * a.shape[1])))
        _, first = np.unique(v, return_index=True)
        return a[np.sort(first)]
    n_parts = 0
    for g in per:
        rows = np.searchsorted(ko, enc(g))
        if pairs:                                      # level-2 pairs
            t = anchor_pairs(c[rows], int(lv['take']), float(lv['radius']), float(lv['min_span']),
                             float(lv['max_span']), min_dist=float(lv.get('min_dist', 0.0)))
        else:
            t = anchor_triples(c[rows], int(lv['take']), float(lv['radius']), float(lv['min_span']),
                               float(lv['max_span']), min_dist=float(lv.get('min_dist', 0.0)))
        if len(t):
            block.append(np.sort(rows[t], axis=1).astype(np.int32))
            n_parts += 1
            if n_parts % 256 == 0:                     # neighbouring views overlap: drop the repeats of a block of views
                k2.append(uniq(block))
                block = []
    if block:
        k2.append(uniq(block))
    if pairs:
        T = uniq(k2) if k2 else np.zeros((0, 2), np.int32)
        return objs, at, T[np.lexsort(T.T[::-1])], None
    if not k2:
        return objs, at, np.zeros((0, 3), np.int32), np.zeros((0, 5), np.float32)
    T = uniq(k2).astype(np.int64)
    T = T[np.lexsort(T.T[::-1])]
    TS, HS = [], []
    for s in range(0, len(T), 1 << 21):
        t = T[s:s + (1 << 21)]
        h, order, valid = canonical(c[t])
        TS.append(np.take_along_axis(t, order, axis=1)[valid].astype(np.int32))
        HS.append(h[valid].astype(np.float32))
    return objs, at, np.concatenate(TS), np.concatenate(HS)


def level_pool(c3: np.ndarray, lv: dict) -> np.ndarray:
    """Level-2 triples of the query objects (centroids (K, 3)): the map rule, at most ``lv['cap']`` (int32) in the
    order ``lv['order']``: 'span_desc' (largest span first, the engine's rule; default), 'span_asc' (smallest span
    first) or 'random' (a fixed pseudo-random order); ties by the indices."""
    T = anchor_triples(c3, int(lv['take']), float(lv['radius']), float(lv['min_span']), float(lv['max_span']),
                       min_dist=float(lv.get('min_dist', 0.0)))
    if not len(T):
        return np.zeros((0, 3), np.int32)
    P = np.asarray(c3, np.float64)[T]
    span = np.linalg.norm(P[:, :, None] - P[:, None, :], axis=-1).max((1, 2))
    order = lv.get('order', 'span_desc')
    if order == 'span_desc':
        key = -span
    elif order == 'span_asc':
        key = span
    elif order == 'random':
        from .tuples import stable_random
        key = stable_random(T.astype(np.int64)).astype(np.float64)
    else:
        raise ValueError(f'unknown level-2 query order {order!r}')
    o = np.lexsort((T[:, 2], T[:, 1], T[:, 0], key))
    return T[o][:int(lv['cap'])].astype(np.int32)


def scanned(grid, h, good=None) -> int:
    """Map entries that the in-place lookup (``gpu/lookup_inplace.InplaceGrid``, cells of 2 x radius, no sub-cells)
    examines for the probes ``h`` (P, D): the entries of every occupied bucket cell (2^D per probe) whose box lies within
    the radius plus the margin (the kernel's pruning). A structural number of the lookup's work (torch, diagnosis)."""
    import torch
    if grid.sub:
        raise ValueError('scanned: the grid without sub-cells')
    if good is not None:
        h = h[good.bool()]
    if not len(h):
        return 0
    D = h.shape[1]
    r, cinv, cell, reach2 = float(grid.scal[0]), float(grid.scal[1]), float(grid.scal[3]), float(grid.scal[5])
    bits = int(grid.bits)
    side = 1 << bits
    q = h.float()
    if getattr(grid, 'proj', None) is not None:
        q = q @ grid.proj.T
    lo = grid.lo.float()
    base = torch.floor((q - np.float32(r) - lo) * np.float32(cinv)).long()
    cnt = (grid.cstart[1:] - grid.cstart[:-1]).long()
    total = 0
    qd = q.double()
    for o in range(1 << D):
        off = torch.tensor([(o >> (D - 1 - d)) & 1 for d in range(D)], device=h.device)
        c = base + off
        inside = ((c >= 0) & (c < side)).all(1)
        cc = c.clamp(0, side - 1)
        key = torch.zeros(len(c), dtype=torch.int64, device=h.device)
        for d in range(D):
            key = (key << bits) | cc[:, d]
        b0 = lo.double() + c.double() * cell
        t = torch.clamp(torch.maximum(b0 - qd, qd - (b0 + cell)), min=0.0)
        ok = inside & ((t * t).sum(1) <= reach2)
        pos = torch.searchsorted(grid.ukeys, key).clamp_(max=len(grid.ukeys) - 1)
        ok &= grid.ukeys[pos] == key
        total += int(cnt[pos][ok].sum().item())
    return total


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
                      shape_tol=1.2, orient_deg=15.0, fit_radius=0.5, cap=1024, chunk=1024, mode='fallback',
                      lookup='inplace:fmt=none', refit=True, order='span_desc', form='triples')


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
        self.last = (h, good)                          # the probes of the last query (diagnosis: scanned())
        import time
        step = 6 * self.chunk
        parts, n_all = [], 0
        t_lookup = t_tests = 0.0                       # synchronised stage times (the prototype's split)
        for a0 in range(0, len(good), step):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            c, nn = self._g.candidates(h[a0:a0 + step], good[a0:a0 + step], None, nper=nper)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            t_lookup += t1 - t0
            n_all += nn
            if len(c):
                if a0:
                    c = c + (a0 << 32)
                c = KS.dir_filter(c, pool, x, self._g.tup, self.xm, qor, self.morient, math.pi, self.orient_tol)
                parts.append(shape_filter(self._g.mtup, c, pool, qsh, self.mshape, self.shape_tol))
            del c
            torch.cuda.synchronize()
            t_tests += time.perf_counter() - t1
        cand = torch.cat(parts) if parts else torch.zeros(0, dtype=torch.int64, device=h.device)
        self.n_filtered = len(cand)
        self.t_lookup_kernel, self.t_tests = t_lookup, t_tests
        if cap is not None and len(cand) > cap:
            cand = cand[:cap]
        return cand, n_all


PAIR_MAX_V = 65535 // 6                               # ordered query pairs (the 16-bit slot of a candidate = 6 x row)


def canonical_pairs(P, L):
    """Pairs (T, 2) in the canonical order: the object with the longer longest side ``L`` first (ties: lower index)."""
    P = np.asarray(P, np.int64).reshape(-1, 2)
    sw = (L[P[:, 1]] > L[P[:, 0]]) | ((L[P[:, 1]] == L[P[:, 0]]) & (P[:, 1] < P[:, 0]))
    return np.where(sw[:, None], P[:, ::-1], P)


def pair_numbers3(c, o2, P, fa, fb):
    """Numbers of ordered object pairs P (V, 2) in 3D with a known vertical: horizontal distance, height difference of
    the centroids, the two full orientations (+ pi where fa / fb) relative to the horizontal line from the first to
    the second centroid (radians in [0, 2 pi))."""
    d = c[P[:, 1]] - c[P[:, 0]]
    phi = np.arctan2(d[:, 1], d[:, 0])
    return (np.hypot(d[:, 0], d[:, 1]), d[:, 2], np.mod(o2[P[:, 0]] + fa * np.pi - phi, 2 * np.pi),
            np.mod(o2[P[:, 1]] + fb * np.pi - phi, 2 * np.pi))


def pair_key3(dh, dz, ra, rb, La, Lb, lv):
    """The 6-number lookup key of ordered pairs, every number scaled so that its tolerance is ``key_tol``."""
    tol = float(lv['key_tol'])
    s = tol / np.radians(float(lv['orient_deg']))
    k = tol / float(lv['shape_tol'])
    return np.stack([dh, dz, ra * s, rb * s, La * k, Lb * k], 1)


def query_pair_variants(c, at, P, lv):
    """The ordered query pairs to probe: the canonical order; the other order where the longest sides differ by at most
    ``shape_tol``; the orientation turned by 180 deg where A and B of an object lie within 3.6 m of a swap. Returns
    (pair row, a, b, numbers (dh, dz, rel_a, rel_b))."""
    L = at['shape'][:, 2]
    P = canonical_pairs(P, L)
    amb = np.abs(L[P[:, 0]] - L[P[:, 1]]) <= float(lv['shape_tol'])
    O = np.concatenate([P, P[amb][:, ::-1]])
    pid = np.concatenate([np.arange(len(P)), np.flatnonzero(amb)])
    flip = at['flipd'] <= 3.6
    rows, A, B, N = [], [], [], []
    for fa in (0, 1):
        for fb in (0, 1):
            k = np.ones(len(O), bool)
            if fa:
                k &= flip[O[:, 0]]
            if fb:
                k &= flip[O[:, 1]]
            idx = np.flatnonzero(k)
            rows.append(pid[idx])
            A.append(O[idx, 0])
            B.append(O[idx, 1])
            N.append(np.stack(pair_numbers3(c, at['orient2'], O[idx], np.full(len(idx), fa), np.full(len(idx), fb)), 1))
    N = np.concatenate(N) if N else np.zeros((0, 4))
    return np.concatenate(rows), np.concatenate(A), np.concatenate(B), [N[:, j] for j in range(4)]


class _PairGrid:
    """The lookup of the level-2 pairs as ``run_compact`` calls it: the probes of the query pairs (set by the pool),
    the in-place lookup over the 6-number keys, the exact tests (horizontal distance and height difference within
    key_tol, both orientations within orient_deg, both shapes within shape_tol), one candidate per (query pair, map
    pair). Every other attribute is the lookup's."""

    def __init__(self, ig, mnum, mpid, mshape, lv):
        self._g, self.mnum, self.mpid, self.mshape, self.lv = ig, mnum, mpid, mshape, lv
        self.qat = None

    def __getattr__(self, k):
        return getattr(self._g, k)

    def set_query(self, c, at, rows, a, b, nums, pool, lv):
        import torch
        dev = pool.device
        tol, ang = float(lv['key_tol']), np.radians(float(lv['orient_deg']))
        key = pair_key3(*nums, at['shape'][a, 2], at['shape'][b, 2], lv)
        s = tol / ang
        pv, pk = [np.arange(len(key))], [key]
        for j, rel in ((2, nums[2]), (3, nums[3])):            # probes across the wrap of each orientation
            v0, k0 = np.concatenate(pv), np.concatenate(pk)
            r_ = rel[v0]
            for sgn, m in ((+1, r_ <= ang), (-1, r_ >= 2 * np.pi - ang)):
                if m.any():
                    kk = k0[m].copy()
                    kk[:, j] += sgn * 2 * np.pi * s
                    pv.append(v0[m])
                    pk.append(kk)
        self.probe_v = torch.as_tensor(np.concatenate(pv), device=dev)
        self.probes = torch.as_tensor(np.concatenate(pk), device=dev)
        self.qnum = torch.as_tensor(np.stack(nums, 1), dtype=torch.float32, device=dev) if len(rows) else \
            torch.zeros((0, 4), dtype=torch.float32, device=dev)
        self.qpair = torch.as_tensor(rows, device=dev)
        self.qshape = torch.as_tensor(at['shape'], device=dev)
        self.pool = pool

    def candidates(self, h, good, cap, nper: int = 0):
        import time
        import torch
        dev = self.probes.device
        tol, stol = float(self.lv['key_tol']), float(self.lv['shape_tol'])
        ang = float(np.radians(float(self.lv['orient_deg'])))
        mt = self._g.mtup.view(-1, 3)
        parts, n_all = [], 0
        t_lookup = t_tests = 0.0
        chunk = 6 * int(self.lv['chunk'])
        good1 = torch.ones(len(self.probes), dtype=torch.uint8, device=dev)
        for s0 in range(0, len(self.probes), chunk):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            c, nn = self._g.candidates(self.probes[s0:s0 + chunk], good1[s0:s0 + chunk], None, nper=0)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            t_lookup += t1 - t0
            n_all += int(nn)
            if len(c):
                v = self.probe_v[(c >> 32) + s0]
                row = c & 0xffffffff
                qn, mn = self.qnum[v], self.mnum[row]
                ok = ((qn[:, 0] - mn[:, 0]).abs() <= tol) & ((qn[:, 1] - mn[:, 1]).abs() <= tol)
                for j in (2, 3):
                    e = torch.remainder(qn[:, j] - mn[:, j], 2 * np.pi)
                    ok &= torch.minimum(e, 2 * np.pi - e) <= ang
                mo = mt[row].long()
                pq = self.pool[v].long()
                ok &= (self.qshape[pq[:, 0]] - self.mshape[mo[:, 0]]).norm(dim=1) <= stol
                ok &= (self.qshape[pq[:, 1]] - self.mshape[mo[:, 1]]).norm(dim=1) <= stol
                parts.append(((6 * v[ok]) << 32) | row[ok])
            torch.cuda.synchronize()
            t_tests += time.perf_counter() - t1
        cand = torch.cat(parts) if parts else torch.zeros(0, dtype=torch.int64, device=dev)
        if len(cand):                                  # one candidate per (query pair, map pair)
            k = self.qpair[(cand >> 32) // 6] * (int(self.mpid.max()) + 2) + self.mpid[cand & 0xffffffff]
            _, first = np.unique(k.cpu().numpy(), return_index=True)
            cand = cand[torch.as_tensor(np.sort(first), device=dev)].contiguous()
        self.n_filtered = len(cand)
        self.t_lookup_kernel, self.t_tests = t_lookup, t_tests
        self.last = (self.probes, good1)
        if cap is not None and len(cand) > cap:
            cand = cand[:cap]
        return cand, n_all


def merge_groups(r2: dict, r1: dict) -> dict:
    """The groups of level 2 (``r2``) and level 1 (``r1``) as one result (mode 'merged'): the per-group arrays
    concatenated (level 2 first), the fits added (the tests of both lookups), the matches of level 1 kept."""
    g2, g1 = int(r2.get('groups', 0) or 0), int(r1.get('groups', 0) or 0)
    out = dict(r1)
    out['fits'] = int(r1.get('fits', 0)) + int(r2.get('fits', 0))
    if not g2:
        return out
    if not g1:
        out.update({k: r2[k] for k in ('count', 'votes', 't', 'R', 'R_pool', 't_pool', 'pairs')})
        out['groups'] = g2
        e = np.zeros(0, np.int64)
        out.update(match_pose=e, match_q=e, match_m=e)
        return out
    for k in ('count', 'votes', 't', 'R', 'R_pool', 't_pool', 'pairs'):
        out[k] = np.concatenate([np.asarray(r2[k])[:g2], np.asarray(r1[k])[:g1]])
    out['groups'] = g2 + g1
    out['match_pose'] = np.asarray(r1['match_pose']) + g2
    return out


class LevelBackend:
    """Level 2 over the map objects of a triple map (3D, known vertical): objects by the rule ``lv['rule']`` on the
    map objects (the level-1 rule of ``cfg``: take, neighbourhood radius, spans), level-2 triples over their
    centroids, a ``gpu/backend_tri.TripleBackend`` on the centroids whose lookup applies the attribute tests. The
    groups of a query are recounted with the level-1 objects (the count of the reference) at their pooled pose."""

    def __init__(self, xm: np.ndarray, cfg, lv: dict, device: str = 'cuda', views=None):
        import copy
        import math
        import torch
        from ..gpu.backend_tri import TripleBackend
        self.lv = {**LIDAR_DEFAULTS, **dict(lv)}
        unknown = set(self.lv) - set(LIDAR_DEFAULTS)
        if unknown:
            raise ValueError(f'unknown levels options {sorted(unknown)}')
        if self.lv['mode'] not in ('alone', 'fallback', 'merged', 'objcheck'):
            raise ValueError("levels.mode must be 'alone', 'fallback', 'merged' or 'objcheck'")
        self.cfg1 = cfg
        xm = np.asarray(xm, np.float64)
        self.rule1 = (int(cfg.take), float(cfg.neighborhood_radius), float(cfg.min_span), float(cfg.max_span))
        # objects and level-2 triples inside each map view (the rule of the level-1 map tuples), their union
        self.pairs = self.lv['form'] == 'pairs'
        objs, at, t2, h2 = view_levels(xm, views, self.lv['rule'], self.rule1, self.lv,
                                       objects_only=self.lv['mode'] == 'objcheck')
        self.n_objects, self.n_level2 = len(objs), len(t2)
        # the map objects for the object count (mode 'objcheck'; ``object_counts``)
        self.otree = cKDTree(at['centroid'])
        self.oshape, self.oorient = at['shape'], at['orient']
        self.xm1, self.tree1 = xm, cKDTree(xm)            # the level-1 map objects (final fit of an answer)
        if self.lv['mode'] == 'objcheck':                 # no level-2 lookup: only the object count of level-1 groups
            self.device = device
            return
        c2 = copy.deepcopy(cfg)
        c2.take = min(int(self.lv['take']), 8)
        c2.neighborhood_radius = float(self.lv['radius'])
        c2.min_span, c2.max_span = float(self.lv['min_span']), float(self.lv['max_span'])
        c2.hash_radius, c2.fit_radius = float(self.lv['key_tol']), float(self.lv['fit_radius'])
        c2.query_cap = PAIR_MAX_V if self.pairs else int(self.lv['cap'])
        c2.extra = {k: v for k, v in cfg.extra.items() if k != 'levels'}
        from ..gpu.lookup_inplace import parse_spec
        self.device = device
        if self.pairs:                                 # level-2 pairs (t2 = the pairs (T, 2) of object rows)
            self._init_pairs(at, t2, c2)
        else:
            self.be = TripleBackend(at['centroid'], t2, h2, c2, device=device, lookup=parse_spec(self.lv['lookup']))
            self.be.pool = self._pool
            self.grid = _FilteredGrid(self.be.grid, torch.as_tensor(np.asarray(at['orient'], np.float32),
                                                                    device=device),
                                      torch.as_tensor(at['shape'], device=device), math.radians(self.lv['orient_deg']),
                                      float(self.lv['shape_tol']), int(self.lv['chunk']))
            self.grid.xm = self.be.xm
            self.be.grid = self.grid

    # ---- level-2 pairs on LiDAR (form 'pairs'): one entry per pair, the query probes the variants ----------------------
    def _init_pairs(self, at, P, c2):
        import torch
        from ..gpu.backend_tri import TripleBackend
        from ..gpu.lookup_inplace import InplaceGrid
        from .triples import _descriptor
        c = np.asarray(at['centroid'], np.float64)
        L = at['shape'][:, 2]
        P = canonical_pairs(P, L)
        nums = pair_numbers3(c, at['orient2'], P, np.zeros(len(P)), np.zeros(len(P)))
        key = pair_key3(*nums, L[P[:, 0]], L[P[:, 1]], self.lv)
        rep = np.stack([P[:, 0], P[:, 1], P[:, 1]], 1).astype(np.int32)
        h0, _ = _descriptor(c[rep[:1].astype(np.int64)], np)      # a placeholder triple; the lookup is replaced
        self.be = TripleBackend(c, rep[:1], h0.astype(np.float32), c2, device=self.device,
                                lookup=dict(kind='inplace', fmt='none'))
        tol = float(self.lv['key_tol'])
        ig = InplaceGrid(key, tol * math.sqrt(2.0), tuples=rep, fmt='f32', keep_layout=True, device=self.device)
        lay = ig.layout
        self.be.grid, self.be.mtup, self.be.T = ig, ig.mtup, len(rep)
        self.n_level2 = len(P)
        self.pgrid = _PairGrid(ig, torch.as_tensor(np.stack(nums, 1)[lay], dtype=torch.float32, device=self.device),
                               torch.as_tensor(np.arange(len(P))[lay], device=self.device),
                               torch.as_tensor(at['shape'], device=self.device), self.lv)
        self.grid = self.pgrid
        self.be.grid = self.pgrid
        self.be.pool = self._pool_pairs
        torch.cuda.empty_cache()

    def _pool_pairs(self, x):
        """The query pairs and their probes (set on the pair grid); the pool rows are the ordered variants (a, b, b)."""
        import torch
        at = self.pgrid.qat
        c = x.cpu().numpy()
        P = anchor_pairs(c, int(self.lv['take']), float(self.lv['radius']), float(self.lv['min_span']),
                         float(self.lv['max_span']), min_dist=float(self.lv['min_dist']))
        rows, a, b, nums = query_pair_variants(c, at, P, self.lv)
        rows, a, b, nums = rows[:PAIR_MAX_V], a[:PAIR_MAX_V], b[:PAIR_MAX_V], [v[:PAIR_MAX_V] for v in nums]
        pool = torch.zeros((PAIR_MAX_V, 3), dtype=torch.int32, device=x.device)
        if len(rows):
            pool[:len(rows)] = torch.as_tensor(np.stack([a, b, b], 1).astype(np.int32), device=x.device)
        self.pgrid.set_query(c, at, rows, a, b, nums, pool, self.lv)
        return pool, torch.tensor([len(rows)], dtype=torch.int32, device=x.device)

    def _refit(self, x, R, t):
        """Final fit of a level-2 group on the level-1 objects: the query objects at the pose (R, t) matched to their
        nearest map object within a radius (every map object once), then a fit of the matches. ``refit``:
        'kabsch3d' (the first form of this night; ``True`` in the runs before 01:00 on 2026-11-25): rigid 3D fits at
        the count radius and the final radius; 'yaw' (default from then): the pose made upright, fits of the heading
        and the translation at 2 m and the count radius, then rigid 3D fits at the count and final radius (the pose of
        a level-2 group comes from centroids, whose tilt can be off by degrees). (None, None) below 3 matches."""
        mode = self.lv.get('refit', 'yaw')
        if mode is True:
            mode = 'yaw'
        cr = float(self.cfg1.count_radius)
        fr = float(self.cfg1.final_radius or cr)
        steps = [('3d', cr), ('3d', fr)] if mode == 'kabsch3d' else [('yaw', 2.0), ('yaw', cr), ('3d', cr), ('3d', fr)]
        R, t = np.asarray(R, np.float64), np.asarray(t, np.float64)
        if mode != 'kabsch3d':
            yaw = math.atan2(R[1, 0], R[0, 0])
            R = np.array([[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0], [0, 0, 1.0]])
        for kind, radius in steps:
            p = x @ R.T + t
            d, j = self.tree1.query(p, distance_upper_bound=radius)
            ok = np.flatnonzero(np.isfinite(d))
            if len(ok):
                o = ok[np.argsort(d[ok], kind='stable')]
                _, first = np.unique(j[o], return_index=True)
                ok = o[first]
            if len(ok) < 3:
                return None, None
            A, Bm = x[ok], self.xm1[j[ok]]
            ca, cb = A.mean(0), Bm.mean(0)
            if kind == 'yaw':
                Hm = (A - ca)[:, :2].T @ (Bm - cb)[:, :2]
                yaw = math.atan2(Hm[0, 1] - Hm[1, 0], Hm[0, 0] + Hm[1, 1])
                R = np.array([[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0], [0, 0, 1.0]])
            else:
                U, _, Vt = np.linalg.svd((A - ca).T @ (Bm - cb))
                S = np.eye(3)
                S[2, 2] = np.sign(np.linalg.det(Vt.T @ U.T))
                R = Vt.T @ S @ U.T
            t = cb - R @ ca
        return R, t

    def object_counts(self, x, poses) -> np.ndarray:
        """Per pose (R, t): the number of query objects (the object rule on the query objects ``x``) whose centroid
        lies within ``key_tol`` of a map object's centroid with the same shape (``shape_tol``) and orientation
        (``orient_deg``, under the pose's heading); every map object once. A count of objects, not of points."""
        objs, at = objects_of(np.asarray(x, np.float64), self.lv['rule'], *self.rule1)
        out = np.zeros(len(poses), np.int64)
        if not len(objs):
            return out
        tol, stol = float(self.lv['key_tol']), float(self.lv['shape_tol'])
        otol = math.radians(float(self.lv['orient_deg']))
        for k, (R, t) in enumerate(poses):
            R = np.asarray(R, np.float64)
            p = at['centroid'] @ R.T + np.asarray(t, np.float64)
            yaw = math.atan2(R[1, 0], R[0, 0])
            cand = self.otree.query_ball_point(p, tol)
            used = set()
            for i, js in enumerate(cand):
                for j in js:
                    if j in used:
                        continue
                    if np.linalg.norm(at['shape'][i] - self.oshape[j]) > stol:
                        continue
                    if float(wrap(at['orient'][i] + yaw - self.oorient[j], math.pi)) > otol:
                        continue
                    used.add(j)
                    break
            out[k] = len(used)
        return out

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
        if self.pairs:
            self.pgrid.qat = at
        else:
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
            if self.lv.get('refit', True):                     # final fit on the matched level-1 objects
                for g in range(r['groups']):
                    R, t = self._refit(x, r['R_pool'][g], r['t_pool'][g])
                    if R is not None:
                        r['R'][g], r['t'][g] = R, t
        r.setdefault('timing', {})
        r['timing'] = {f'level2_{k}': v for k, v in r['timing'].items()}
        r['timing']['level2_lookup_kernel_s'] = float(getattr(self.grid, 't_lookup_kernel', 0.0))
        r['timing']['level2_tests_s'] = float(getattr(self.grid, 't_tests', 0.0))
        r['timing']['level2_s'] = time.perf_counter() - t0
        return r
