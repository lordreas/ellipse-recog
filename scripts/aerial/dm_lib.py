"""Library of the hash-dimensionality study (brief "dims", night 2026-11-24; docs/sat_dims.md). Statistics only: no
engine file is changed and no method uses these functions.

- k-point tuples with the pool rule of the engine (each anchor with every k-1 of its ``take`` nearest, all within the
  neighbourhood radius, span limits; ``aerial/blocktuples._anchor_pool`` for any k);
- the canonical order (map) and the orderings a query must try (the slack rule of ``core/triples.variants`` for any k);
- the numbers of every variant: metric part (frame of AB: L, then x, y of every further point; or divided by L
  without scale), angle part (directions modulo 90 deg relative to AB, or differences to the first corner);
- a lookup on the GPU (all pairs within the tolerance, by windows of the first number), the 2D rigid fit of a
  candidate and the vote bins of the engine (cell 5 m, 36 heading steps, two grids shifted by half a step:
  ``gpu/cuda/item_math.cuh`` ``bin_key``).
"""
from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.spatial import cKDTree

P90 = math.pi / 2
CELL = 5.0
NANG = 36
ASTEP = 2 * math.pi / NANG
PERMS = {k: np.array(list(itertools.permutations(range(k)))) for k in (2, 3, 4, 5)}


# ---- tuples --------------------------------------------------------------------------------------------------------
def tuples_k(x: np.ndarray, k: int, anchors=None, take: int = 8, nbr: float = 80.0, smin: float = 10.0,
             smax: float = 150.0, chunk: int = 4096) -> np.ndarray:
    """Sorted unique index tuples (T, k) of the pool rule for the anchor rows ``anchors`` of x (N, 2)."""
    x = np.asarray(x, np.float64)
    n = len(x)
    if n < k:
        return np.zeros((0, k), np.int64)
    nn = min(n - 1, take)
    anchors = np.arange(n) if anchors is None else np.asarray(anchors)
    tree = cKDTree(x)
    combos = np.array(list(itertools.combinations(range(nn), k - 1)))
    ij = np.array(list(itertools.combinations(range(k), 2)))
    out = []
    for s in range(0, len(anchors), chunk):
        a = anchors[s:s + chunk]
        if not len(a):
            continue
        _, near = tree.query(x[a], k=nn + 1)
        near = near[:, 1:]
        d2 = np.sum((x[near] - x[a][:, None]) ** 2, axis=-1)
        T = np.concatenate([np.broadcast_to(a[:, None, None], (len(a), len(combos), 1)), near[:, combos]], -1)
        ok = (d2 <= nbr ** 2)[:, combos].all(-1)
        pts = x[T]
        span = np.linalg.norm(pts[:, :, ij[:, 0]] - pts[:, :, ij[:, 1]], axis=-1).max(-1)
        ok &= (span >= smin) & (span <= smax)
        out.append(np.sort(T[ok], axis=1))
    if not out:
        return np.zeros((0, k), np.int64)
    T = np.concatenate(out)
    return np.unique(T, axis=0) if len(T) else T


def span_of(P: np.ndarray) -> np.ndarray:
    k = P.shape[1]
    ij = np.array(list(itertools.combinations(range(k), 2)))
    return np.linalg.norm(P[:, ij[:, 0]] - P[:, ij[:, 1]], axis=-1).max(-1)


def cap_largest_span(T: np.ndarray, x: np.ndarray, cap: int) -> np.ndarray:
    if not len(T) or cap <= 0:
        return T
    o = np.argsort(-span_of(x[T]), kind='stable')
    return T[o[:cap]]


# ---- orderings -----------------------------------------------------------------------------------------------------
def _dists(P):
    return np.linalg.norm(P[:, :, None] - P[:, None], axis=-1)


def canonical_order(P: np.ndarray) -> np.ndarray:
    """(T, k) canonical order: A, B the farthest pair, A the end with the smaller sum of distances to the others (for
    k = 3 the rule of ``core/triples.canonical``), the other points by their distance from A. k = 2: as given."""
    T, k = P.shape[:2]
    if k == 2:
        return np.tile(np.arange(2), (T, 1))
    D = _dists(P)
    iu = np.triu_indices(k, 1)
    pi = np.argmax(D[:, iu[0], iu[1]], 1)
    a, b = iu[0][pi].copy(), iu[1][pi].copy()
    r = np.arange(T)
    S = D.sum(-1)
    flip = S[r, a] > S[r, b]
    a2 = np.where(flip, b, a)
    b2 = np.where(flip, a, b)
    rest = np.array([[i for i in range(k) if i != u and i != v] for u, v in zip(a2, b2)]).reshape(T, k - 2)
    dr = D[r[:, None], a2[:, None], rest]
    rest = np.take_along_axis(rest, np.argsort(dr, axis=1, kind='stable'), 1)
    return np.column_stack([a2, b2, rest])


def query_orderings(P: np.ndarray, slack: float):
    """Orderings a query tuple must try (the slack rule of ``core/triples.variants`` for k = 3: AB within ``slack``
    of the farthest pair, the A-rule within 3 x slack; for more points the sum rule within 3 x slack x (k - 2) and
    the other points by distance from A within 2 x slack). Returns (tuple index (V,), permutation (V, k))."""
    T, k = P.shape[:2]
    perm = PERMS[k]
    if k == 2:
        ti = np.repeat(np.arange(T), 2)
        return ti, np.tile(perm, (T, 1))
    D = _dists(P)
    a, b, rest = perm[:, 0], perm[:, 1], perm[:, 2:]
    ok = D[:, a, b] >= D.max((1, 2))[:, None] - slack - 1e-9
    sa = D[:, a[:, None], rest].sum(-1)
    sb = D[:, b[:, None], rest].sum(-1)
    ok &= sa <= sb + 3 * slack * (k - 2) + 1e-9
    if k > 3:
        dr = D[:, a[:, None], rest]
        ok &= (dr[:, :, :-1] <= dr[:, :, 1:] + 2 * slack + 1e-9).all(-1)
    ti, oi = np.nonzero(ok)
    return ti, perm[oi]


# ---- numbers -------------------------------------------------------------------------------------------------------
def frame_numbers(P: np.ndarray, d: np.ndarray):
    """Ordered tuples P (N, k, 2), directions d (N, k) -> L (N,), x (N, k-2), y (N, k-2), angle of AB (N,), directions
    relative to AB modulo 90 deg (N, k; NaN stays NaN)."""
    A = P[:, 0]
    v = P[:, 1] - A
    L = np.linalg.norm(v, axis=1)
    u = v / np.maximum(L, 1e-30)[:, None]
    R = P[:, 2:] - A[:, None]
    xs = R[..., 0] * u[:, None, 0] + R[..., 1] * u[:, None, 1]
    ys = -R[..., 0] * u[:, None, 1] + R[..., 1] * u[:, None, 0]
    ang = np.arctan2(u[:, 1], u[:, 0])
    rel = np.mod(d - ang[:, None], P90)
    return L, xs, ys, ang, rel


def metric_key(L, xs, ys, kind: str):
    """'m': [L, x2, y2, ...] (2k - 3 numbers); 's': without scale [x2/L, y2/L, ...] (2k - 4); 'drop': 4 points with
    one number dropped [L, x2, y2, |AD|]."""
    if kind == 'm':
        return np.column_stack([L] + [np.column_stack([xs[:, i], ys[:, i]]) for i in range(xs.shape[1])])
    if kind == 's':
        return np.column_stack([np.column_stack([xs[:, i], ys[:, i]]) / L[:, None] for i in range(xs.shape[1])])
    if kind == 'drop':
        return np.column_stack([L, xs[:, 0], ys[:, 0], np.hypot(xs[:, 1], ys[:, 1])])
    raise ValueError(kind)


def wrap90(a):
    """|a| folded into [0, 45 deg] for angles modulo 90 deg; NaN -> 0 (a missing direction agrees: the engine rule)."""
    w = np.abs(np.mod(a + P90 / 2, P90) - P90 / 2)
    return np.where(np.isnan(w), 0.0, w)


# ---- fit and bins (torch) ------------------------------------------------------------------------------------------
def fit2d(Pq, Pm, similarity: bool = False):
    """Rigid 2D fit (torch, (n, k, 2) each, float64): heading, t (n, 2), rms residual. ``similarity``: also the
    scale (least squares), returned as a fourth value (the rigid fit returns only three)."""
    import torch
    cq, cm = Pq.mean(1), Pm.mean(1)
    a, b = Pq - cq[:, None], Pm - cm[:, None]
    h00 = (a[..., 0] * b[..., 0]).sum(1)
    h11 = (a[..., 1] * b[..., 1]).sum(1)
    h01 = (a[..., 0] * b[..., 1]).sum(1)
    h10 = (a[..., 1] * b[..., 0]).sum(1)
    th = torch.atan2(h01 - h10, h00 + h11)
    c, s = torch.cos(th), torch.sin(th)
    if similarity:
        sc = torch.sqrt((h00 + h11) ** 2 + (h01 - h10) ** 2) / (a ** 2).sum((1, 2)).clamp_min(1e-12)
        c, s = c * sc, s * sc
    t = torch.stack([cm[:, 0] - (c * cq[:, 0] - s * cq[:, 1]), cm[:, 1] - (s * cq[:, 0] + c * cq[:, 1])], 1)
    px = c[:, None] * Pq[..., 0] - s[:, None] * Pq[..., 1] + t[:, :1]
    py = s[:, None] * Pq[..., 0] + c[:, None] * Pq[..., 1] + t[:, 1:]
    rms = torch.sqrt((((px - Pm[..., 0]) ** 2 + (py - Pm[..., 1]) ** 2)).mean(1))
    if similarity:
        return th, t, rms, sc
    return th, t, rms


SCALE_STEP = math.log(1.1)                          # scale bins of the unknown-height option (10%)


def scale_bin(sc, g: int):
    """Scale bin (6 bits, offset 32) of grid g, half a step shifted in grid 1, as the other numbers."""
    import torch
    return (torch.floor(torch.log(sc) / SCALE_STEP + (0.5 if g else 0.0)).long() + 32).clamp(0, 63)


def bin_keys(th, t, g: int):
    """Engine bin of grid g (no z: the 2D fit has t_z = 0, which is one z cell in both grids): int64 key with
    kx, ky (offset 8192, 14 bits each) and the heading step (6 bits)."""
    import torch
    sh = 0.5 if g else 0.0
    kx = torch.floor(t[:, 0] / CELL + sh).long()
    ky = torch.floor(t[:, 1] / CELL + sh).long()
    ka = torch.remainder(torch.floor(th / ASTEP + sh).long(), NANG)
    return (int(g) << 34) | ((kx + 8192) << 20) | ((ky + 8192) << 6) | ka


def key_centres(keys: np.ndarray):
    """(n, 3) bin centres (x, y, heading) of keys of ``bin_keys``."""
    keys = np.asarray(keys, np.int64)
    g = (keys >> 34) & 1
    sh = np.where(g == 1, 0.5, 0.0)
    kx = ((keys >> 20) & 16383) - 8192
    ky = ((keys >> 6) & 16383) - 8192
    ka = keys & 63
    return np.column_stack([(kx - sh + 0.5) * CELL, (ky - sh + 0.5) * CELL, (ka - sh + 0.5) * ASTEP])


def near_truth(c: np.ndarray, t_true, h_true: float):
    d = np.abs(np.mod(c[:, 2] - h_true + math.pi, 2 * math.pi) - math.pi)
    return (np.abs(c[:, 0] - t_true[0]) <= CELL) & (np.abs(c[:, 1] - t_true[1]) <= CELL) & (d <= ASTEP)


def choose_greedy(keys: np.ndarray, votes: np.ndarray, vmin: int):
    """The engine's choice order on the bins with at least ``vmin`` votes: by votes (descending), a bin is skipped
    if a chosen bin lies within one cell in x and y and one heading step (strictly less). Returns the votes of the
    chosen bins (descending)."""
    m = votes >= vmin
    keys, votes = keys[m], votes[m]
    if not len(keys):
        return np.zeros(0, np.int64)
    o = np.lexsort((keys, -votes))
    c = key_centres(keys[o])
    # half-cell lattice: grid 0 at odd, grid 1 at even values; two bins are within one cell iff their lattice
    # coordinates differ by at most 1 in x, y and heading (grid 1 vs grid 0) or are equal (same grid)
    lx = np.rint(c[:, 0] / (CELL / 2)).astype(np.int64)
    ly = np.rint(c[:, 1] / (CELL / 2)).astype(np.int64)
    la = np.rint(c[:, 2] / (ASTEP / 2)).astype(np.int64) % (2 * NANG)
    ko = keys[o]
    sb = (ko >> 35) & 63                                # scale bin (option of the unknown height; 0 otherwise)
    ls = np.where(sb > 0, 2 * sb + 1 - ((ko >> 34) & 1), 0)
    ds_list = (-1, 0, 1) if np.any(sb > 0) else (0,)
    chosen = set()
    out = []
    vv = votes[o]
    for i in range(len(o)):
        x, y, a, sc = int(lx[i]), int(ly[i]), int(la[i]), int(ls[i])
        hit = any((x + dx, y + dy, (a + da) % (2 * NANG), sc + ds) in chosen
                  for dx in (-1, 0, 1) for dy in (-1, 0, 1) for da in (-1, 0, 1) for ds in ds_list)
        if not hit:
            chosen.add((x, y, a, sc))
            out.append(int(vv[i]))
    return np.asarray(out, np.int64)


# ---- lookup on the GPU ---------------------------------------------------------------------------------------------
def lookup(kq, km, r: float, Lm=None, chunk: int = 128, max_pairs: int = 1 << 27):
    """All pairs (i, j) with |kq_i - km_j| <= r (Euclidean over the numbers), or <= r / Lm_j for keys without scale
    (``Lm`` given). kq (n, m) and km (M, m) torch float32 on the GPU, both sorted by column 0. Returns (i, j, dist)
    with dist in metres (times Lm_j without scale)."""
    import torch
    dev = kq.device
    c0 = km[:, 0].contiguous()
    halfw = r if Lm is None else r / float(Lm.min().item())
    I, J, D = [], [], []
    tot = 0
    for s in range(0, len(kq), chunk):
        q = kq[s:s + chunk]
        lo = int(torch.searchsorted(c0, q[:1, 0] - halfw).item())
        hi = int(torch.searchsorted(c0, q[-1:, 0] + halfw, right=True).item())
        if hi <= lo:
            continue
        for w0 in range(lo, hi, 16384):
            w1 = min(hi, w0 + 16384)
            m = km[w0:w1]
            d = torch.cdist(q, m, compute_mode='donot_use_mm_for_euclid_dist')
            if Lm is not None:
                d = d * Lm[w0:w1][None]
            ii, jj = torch.nonzero(d <= r, as_tuple=True)
            if len(ii):
                I.append(ii + s)
                J.append(jj + w0)
                D.append(d[ii, jj])
                tot += len(ii)
                if tot > max_pairs:
                    raise MemoryError(f'lookup: more than {max_pairs} pairs; use smaller query groups')
    if not I:
        z = torch.zeros(0, dtype=torch.long, device=dev)
        return z, z, torch.zeros(0, device=dev)
    return torch.cat(I), torch.cat(J), torch.cat(D)
