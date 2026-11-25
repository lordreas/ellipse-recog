"""Second geometric check of the best hypotheses of the hash vote (agent "geo2", 2026-11-25; docs/sat_geo2.md).

A function of (query corners, map corners near the hypothesis, hypothesis pose) only: it reads no image, no tile
and no ground truth. The map side is what a corner-only map stores: the dense count set (Harris corners, 12,000
per km2) with position, edge direction (modulo 90 deg) and corner strength.

Steps per hypothesis (``check2``):
1. Refit: from the hypothesis pose, a 2D similarity (heading, translation, scale; scale limited to a range around
   the rangefinder scale) on the unique matches with the direction test, with a shrinking radius (3, 2, 1 m).
2. Counts with the direction test at several radii at the refined pose, the residuals of the matches, and the
   binomial tail of each count (the chance rate of ``scripts/aerial/pc_order.py``: (1 - exp(-rho pi r^2)) f, with
   the local density rho of the map corners at each query corner and f = 2 tol / period).
3. More evidence from the same corners: a likelihood ratio with continuous position and direction terms (soft
   count), the reverse count (map corners in the footprint against query corners), the spatial spread of the
   matches, and the local coherence of the residuals ("objects": local pairs and triples of matches that agree
   at sub-metre level after the local shift is removed).

Nothing here is used by the engine; it is an offline stage after the vote (``scripts/aerial/g2_check.py``).
"""
from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.special import bdtrc

PERIOD = math.pi / 2                                  # edge directions are known modulo 90 deg
CHUNK = 120.0                                         # core size of the corner chunk files (bigmap_frontend.CORE)


def rot(h: float) -> np.ndarray:
    c, s = math.cos(h), math.sin(h)
    return np.array([[c, -s], [s, c]])


def wrap(d, period: float = PERIOD):
    """Signed difference folded into [-period / 2, period / 2)."""
    return np.mod(np.asarray(d) + period / 2, period) - period / 2


# ---------------------------------------------------------------------------------------------------------------
# map side: the dense corner set with a cell index for crops


class CornerMap:
    """Map corners (N, 2) with direction (radians, NaN = none) and strength, sorted by cells of ``cell`` metres for
    box crops. ``drop`` (optional boolean mask) removes corners (the not-in-map control)."""

    def __init__(self, x, d, s, cell: float = CHUNK, origin=(0.0, 0.0)):
        x = np.asarray(x, np.float64).reshape(-1, 2)
        self.origin = np.asarray(origin, np.float64)
        self.cell = float(cell)
        ij = np.floor((x - self.origin) / self.cell).astype(np.int64)
        self.i0, self.j0 = int(ij[:, 0].min()) if len(x) else 0, int(ij[:, 1].min()) if len(x) else 0
        self.nj = int(ij[:, 1].max()) - self.j0 + 1 if len(x) else 1
        key = (ij[:, 0] - self.i0) * self.nj + (ij[:, 1] - self.j0)
        o = np.argsort(key, kind='stable')
        self.x, self.d = x[o], np.asarray(d, np.float64)[o]
        self.s = np.asarray(s, np.float64)[o]
        self.key = key[o]
        self.ukey, self.start = np.unique(self.key, return_index=True)
        self.end = np.r_[self.start[1:], len(self.key)]

    @classmethod
    def load(cls, path: str, drop_boxes=None, keep_half: float | None = None):
        """``keep_half``: only the corners of the smaller map box of +-keep_half metres around the centre of the
        flight area (the box of ``piece_count_set`` for that half size)."""
        z = np.load(path)
        x, d, s = z['x'], z['d'], z['s']
        if keep_half is not None:
            from .satmap import REPO
            import sys
            sys.path.insert(0, os.path.join(REPO, 'scripts', 'aerial'))
            from bigmap_frontend import CENTRE, E0, N0
            shift = np.array([E0, N0]) - z['origin']      # the georeference shift subtracted from the corners
            keep = np.all(np.abs(x + shift - np.asarray(CENTRE)) <= keep_half, axis=1)
            x, d, s = x[keep], d[keep], s[keep]
        if drop_boxes:                                  # control: corners inside these boxes are not in the map
            keep = np.ones(len(x), bool)
            for lo, hi in drop_boxes:
                keep &= ~((x[:, 0] >= lo[0]) & (x[:, 0] < hi[0]) & (x[:, 1] >= lo[1]) & (x[:, 1] < hi[1]))
            x, d, s = x[keep], d[keep], s[keep]
        return cls(x, d, s, float(z['cell']), z['origin'])

    @property
    def nbytes(self) -> int:
        return int(self.x.nbytes + self.d.nbytes + self.s.nbytes)

    def crop(self, lo, hi) -> np.ndarray:
        """Indices of the corners inside the box [lo, hi)."""
        a = np.floor((np.asarray(lo) - self.origin) / self.cell).astype(np.int64)
        b = np.floor((np.asarray(hi) - self.origin) / self.cell).astype(np.int64)
        idx = []
        for i in range(a[0], b[0] + 1):
            if i < self.i0:
                continue
            j0, j1 = max(a[1], self.j0), min(b[1], self.j0 + self.nj - 1)
            if j1 < j0:
                continue
            k0, k1 = (i - self.i0) * self.nj + (j0 - self.j0), (i - self.i0) * self.nj + (j1 - self.j0)
            u0, u1 = np.searchsorted(self.ukey, [k0, k1 + 1])
            for u in range(u0, u1):
                idx.append(np.arange(self.start[u], self.end[u]))
        if not idx:
            return np.zeros(0, np.int64)
        idx = np.concatenate(idx)
        x = self.x[idx]
        inb = (x[:, 0] >= lo[0]) & (x[:, 0] < hi[0]) & (x[:, 1] >= lo[1]) & (x[:, 1] < hi[1])
        return idx[inb]


def build_count_set(det: str, half_m: float, out: str, threads: int = 4, log=print):
    """All corners of detector ``det`` in the map box of +-half_m (the chunk files of ``piece_count_set``, same
    selection, same georeference shift) with direction and strength, as one file (cell index by chunk)."""
    import json
    import sys
    from .satmap import BIG, REPO, SHIFT
    sys.path.insert(0, os.path.join(REPO, 'scripts', 'aerial'))
    from bigmap_frontend import CENTRE, E0, N0, chunk_list
    shift = np.asarray(json.load(open(SHIFT))['shift_en']) if os.path.exists(SHIFT) else np.zeros(2)
    chunks = chunk_list(half_m / 1000.0)

    def one(ij):
        f = f'{BIG}/{det}/{ij[0]}_{ij[1]}.npz'
        if not os.path.exists(f):
            return None
        z = np.load(f)
        x = z['x']
        inb = (np.abs(x[:, 0] - CENTRE[0]) <= half_m) & (np.abs(x[:, 1] - CENTRE[1]) <= half_m)
        return x[inb] - shift, z['dir1'][inb].astype(np.float32), z['score'][inb].astype(np.float32)
    X, D, S, missing = [], [], [], 0
    with ThreadPoolExecutor(threads) as ex:
        for k, r in enumerate(ex.map(one, chunks, chunksize=256)):
            if r is None:
                missing += 1
                continue
            X.append(r[0])
            D.append(r[1])
            S.append(r[2])
            if k % 20000 == 0:
                log(f'chunks {k}/{len(chunks)}', flush=True)
    x, d, s = np.concatenate(X), np.concatenate(D), np.concatenate(S)
    np.savez(out + '.tmp.npz', x=x, d=d, s=s, cell=CHUNK, origin=np.array([E0, N0]) - shift, missing=missing,
             det=det, half=half_m)
    os.replace(out + '.tmp.npz', out)
    log(f'{len(x)} corners from {len(chunks) - missing} chunks ({missing} missing) -> {out}')
    return out


# ---------------------------------------------------------------------------------------------------------------
# matching and fitting


KNN = 16                                              # map corners considered per query corner (within the radius)


def cands(p, mx, r: float, tree=None):
    """Candidate pairs (query index, map index, squared distance) within ``r``: the ``KNN`` nearest map corners of
    each query corner (a cKDTree of ``mx`` may be given)."""
    from scipy.spatial import cKDTree
    if not len(p) or not len(mx):
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
    tree = cKDTree(mx) if tree is None else tree
    k = min(KNN, len(mx))
    d, j = tree.query(p, k, distance_upper_bound=r)
    d, j = d.reshape(len(p), k), j.reshape(len(p), k)
    ok = np.isfinite(d)
    qi = np.nonzero(ok)[0]
    return qi, j[ok], d[ok] ** 2


def match(p, qd, mx, md, r: float, tol: float | None, period: float = PERIOD, tree=None):
    """Unique matches as ``tri_gpu.DirCount``: each query point takes its nearest map point within ``r`` whose
    direction agrees within ``tol`` (NaN = always agrees; ``qd`` already turned into the map frame), ties by map
    index; each map point keeps its closest query point. Returns (pairs (k, 2), squared distances (k,))."""
    qi, mj, d2 = cands(p, mx, r, tree)
    if tol is not None and len(qi):
        ang = np.abs(wrap(qd[qi] - md[mj], period))
        ok = (ang <= tol) | ~np.isfinite(qd[qi]) | ~np.isfinite(md[mj])
        qi, mj, d2 = qi[ok], mj[ok], d2[ok]
    if not len(qi):
        return np.zeros((0, 2), np.int64), np.zeros(0)
    o = np.lexsort((mj, d2, qi))                       # per query: nearest first, ties by map index
    qi, mj, d2 = qi[o], mj[o], d2[o]
    first = np.r_[True, qi[1:] != qi[:-1]]
    q, m, dj = qi[first], mj[first], np.full(len(p), np.inf)
    dj[q] = d2[first]
    o = np.lexsort((q, dj[q], m))
    q, m = q[o], m[o]
    first = np.r_[True, m[1:] != m[:-1]]
    pairs = np.c_[q[first], m[first]]
    d2 = dj[pairs[:, 0]]
    o = np.argsort(pairs[:, 0])
    return pairs[o], d2[o]


def fit_similarity(a, b, s_lo: float = 0.0, s_hi: float = np.inf):
    """b ~ s R(h) a + t in 2D (least squares); the scale is clipped to [s_lo, s_hi] (the rotation of the 2D fit does
    not depend on the scale). Returns (h, t, s)."""
    ma, mb = a.mean(0), b.mean(0)
    A, B = a - ma, b - mb
    sxx = (A * B).sum()                                 # sum a.b
    sxy = (A[:, 0] * B[:, 1] - A[:, 1] * B[:, 0]).sum()  # sum a x b
    h = math.atan2(sxy, sxx)
    den = (A * A).sum()
    s = (math.cos(h) * sxx + math.sin(h) * sxy) / den if den > 0 else 1.0
    s = float(np.clip(s, s_lo, s_hi))
    t = mb - s * (rot(h) @ ma)
    return h, t, s


def place(q, h, t, s):
    return s * q @ rot(h).T + t


DEFAULTS = dict(
    tol_deg=10.0,                 # direction test of the count (as the engine)
    radii=(3.0, 2.0, 1.0),        # refit: shrinking match radius
    iters=2,                      # refit iterations per radius
    s_range=(0.93, 1.03),         # scale relative to the rangefinder scale
    min_pairs=4,                  # refit only with at least this many matches
    count_radii=(2.0, 1.5, 1.0, 0.7),
    dens_r=20.0,                  # radius of the local map density at each query corner (chance rate)
    sigma=0.75,                   # soft count: residual (m) and direction (deg) scale of a true match
    sigma_deg=3.5,
    prior_strong=0.45,            # soft count: chance that a corner has its partner at the true place, for the
    prior_weak=0.25,              # strongest third of the corners and for the others
    margin=24.0,                  # map crop: the placed query box plus this margin
)


def _prior(strength, P):
    """Per corner: the chance of a partner at the true place (strongest third of the set against the others)."""
    strength = np.asarray(strength, np.float64)
    if not len(strength):
        return np.zeros(0)
    return np.where(strength >= np.quantile(strength, 2 / 3), P['prior_strong'], P['prior_weak'])


class DirDensity:
    """Local density of edge directions (per radian over one period) of a corner set, from a histogram of
    ``bins`` bins smoothed over 3 bins and mixed with the uniform density (weight ``mix``): the chance rate of a
    direction agreement where the corners share a dominant direction (a street grid) is higher than 2 tol / period."""

    def __init__(self, dirs, bins: int = 36, mix: float = 0.1, period: float = PERIOD):
        d = np.asarray(dirs, np.float64)
        d = d[np.isfinite(d)]
        self.bins, self.period = bins, period
        w = period / bins
        if len(d) < 10:
            self.dens = np.full(bins, 1.0 / period)
        else:
            h = np.histogram(np.mod(d, period), bins=bins, range=(0, period))[0].astype(np.float64)
            h = (np.roll(h, 1) + h + np.roll(h, -1)) / 3.0
            self.dens = (1 - mix) * h / (h.sum() * w) + mix / period
        self.cum = np.r_[0.0, np.cumsum(self.dens * w)]          # cumulative share over one period

    def at(self, a):
        a = np.asarray(a, np.float64)
        i = (np.mod(np.where(np.isfinite(a), a, 0.0), self.period) / (self.period / self.bins)).astype(int)
        return np.where(np.isfinite(a), self.dens[np.clip(i, 0, self.bins - 1)], 1.0 / self.period)

    def share(self, a, tol: float):
        """Share of the corners whose direction is within ``tol`` of ``a`` (modulo the period)."""
        a = np.asarray(a, np.float64)
        w = self.period / self.bins

        def F(x):                                       # cumulative share from 0 to x, any real x
            k, r = np.divmod(x, self.period)
            j = np.clip((r / w).astype(int), 0, self.bins - 1)
            return k + self.cum[j] + (r - j * w) * self.dens[j]
        v = F(np.where(np.isfinite(a), a, 0.0) + tol) - F(np.where(np.isfinite(a), a, 0.0) - tol)
        return np.where(np.isfinite(a), v, 1.0)


def _soft(p, qd, mx, md, rho, sigma, sig_a, prior, period=PERIOD, tree=None, dd: DirDensity | None = None):
    """Log likelihood ratio per query corner: (1 - prior) + prior * sum_j N(d_ij; sigma) G(dtheta_ij; sig_a) /
    (rho_i c_j): a partner at the true place against Poisson clutter of the local density; the chance density of
    the direction c_j is uniform (1 / period) or, with ``dd``, the local direction density at the direction of map
    corner j. NaN directions use the chance density (no direction information)."""
    qi, mj, d2 = cands(p, mx, 3.5 * sigma, tree)
    lr = np.zeros(len(p))
    if len(qi):
        g = np.exp(-0.5 * d2 / sigma ** 2) / (2 * math.pi * sigma ** 2)
        da = wrap(qd[qi] - md[mj], period)
        a = np.exp(-0.5 * (da / sig_a) ** 2) / (math.sqrt(2 * math.pi) * sig_a)
        c = dd.at(md[mj]) if dd is not None else np.full(len(mj), 1.0 / period)
        a = np.where(np.isfinite(a), a / c, 1.0)
        np.add.at(lr, qi, g * a)
    return np.log((1 - prior) + prior * lr / np.maximum(rho, 1e-6))


def tail(k: int, n: int, p: float) -> float:
    if k <= 0 or n <= 0:
        return 0.0
    return float(-np.log10(max(bdtrc(k - 1, n, min(max(p, 1e-6), 1 - 1e-9)), 1e-300)))


def check2(q, qd, qs, cmap: CornerMap, head: float, t, s0: float = 1.0, prm: dict | None = None,
           refit: bool = True) -> dict:
    """Statistics of one hypothesis. ``q`` (n, 2) query count corners (metres at the rangefinder scale, query frame),
    ``qd`` their directions (query frame, radians), ``qs`` their strength; ``cmap`` the map corners; the pose maps a
    query point to ``s R(head) q + t``. Returns the refined pose and the statistics (dictionary of floats)."""
    P = dict(DEFAULTS, **(prm or {}))
    tol = math.radians(P['tol_deg'])
    t = np.asarray(t, np.float64)[:2]
    q = np.asarray(q, np.float64)
    n = len(q)
    p0 = place(q, head, t, s0)
    lo, hi = p0.min(0) - P['margin'], p0.max(0) + P['margin']
    idx = cmap.crop(lo, hi)
    mx, md, ms = cmap.x[idx], cmap.d[idx], cmap.s[idx]
    from scipy.spatial import cKDTree
    tree = cKDTree(mx) if len(mx) else None
    h, tt, s = float(head), t.copy(), float(s0)
    lo_s, hi_s = s0 * P['s_range'][0], s0 * P['s_range'][1]
    n_iter = 0
    if refit and tree is not None:
        for r in P['radii']:
            for _ in range(int(P['iters'])):
                pr, _ = match(place(q, h, tt, s), qd + h, mx, md, r, tol, tree=tree)
                if len(pr) < P['min_pairs']:
                    break
                h, tt, s = fit_similarity(q[pr[:, 0]], mx[pr[:, 1]], lo_s, hi_s)
                n_iter += 1
    p = place(q, h, tt, s)
    qdm = qd + h
    out = dict(head=h, tx=tt[0], ty=tt[1], scale=s / s0, n=n, n_map=len(idx), iters=n_iter)
    # local density of the map corners at each placed query corner (chance rate of a count)
    if tree is not None:
        rho = tree.query_ball_point(p, P['dens_r'], return_length=True) / (math.pi * P['dens_r'] ** 2)
    else:
        rho = np.zeros(n)
    f = min(1.0, 2 * tol / PERIOD)
    out['rho'] = float(rho.mean()) * 1e6               # corners per km2 under the placed query
    ddm = DirDensity(md)                                # local direction density of the map corners
    fq = ddm.share(qdm, tol)                            # chance of a direction agreement per query corner
    out['fdir'] = float(fq.mean())
    pairs2 = None
    for r in P['count_radii']:
        pr, d2 = match(p, qdm, mx, md, r, tol, tree=tree)
        k = len(pr)
        pbar = float(np.mean((1 - np.exp(-rho * math.pi * r * r)) * f)) if n else 0.0
        pdd = float(np.mean((1 - np.exp(-rho * math.pi * r * r)) * fq)) if n else 0.0
        tag = f'{r:g}'.replace('.', 'p')
        out[f'c{tag}'] = k
        out[f't{tag}'] = tail(k, n, pbar)
        out[f'z{tag}'] = (k - n * pbar) / math.sqrt(max(n * pbar, 1e-9))
        out[f'd{tag}'] = tail(k, n, pdd)                # the tail with the local direction share
        if r == 2.0:
            pairs2, d22 = pr, d2
    # residuals of the matches at 2 m
    if pairs2 is not None and len(pairs2):
        res = mx[pairs2[:, 1]] - p[pairs2[:, 0]]
        out['res_med'] = float(np.median(np.sqrt(d22)))
        out['res_rms'] = float(np.sqrt(np.mean(d22)))
        dang = np.abs(wrap(qdm[pairs2[:, 0]] - md[pairs2[:, 1]]))
        out['ang_med'] = float(np.degrees(np.nanmedian(dang))) if np.isfinite(dang).any() else 45.0
        # continuous direction agreement: sum of cos(4 dtheta) over the matches (1 = same direction)
        out['dir_cos'] = float(np.nansum(np.cos(2 * math.pi / PERIOD * dang)))
    else:
        res = np.zeros((0, 2))
        out.update(res_med=2.0, res_rms=2.0, ang_med=45.0, dir_cos=0.0)
    # soft count (likelihood ratio with continuous position and direction terms), query side and map side
    rho_m = np.maximum(rho, 1.0 / 1e6 * 500)            # floor 500 per km2
    sq = _soft(p, qdm, mx, md, rho_m, P['sigma'], math.radians(P['sigma_deg']), _prior(qs, P), tree=tree)
    out['llr'] = float(sq.sum())
    out['llr_pos'] = float(np.maximum(sq, 0).sum())     # matched corners only (no penalty for the others)
    out['llr_dd'] = float(_soft(p, qdm, mx, md, rho_m, P['sigma'], math.radians(P['sigma_deg']), _prior(qs, P),
                                tree=tree, dd=ddm).sum())
    # reverse: map corners inside the query box (query frame, shrunk by 3 m) against the query corners
    mq = ((mx - tt) @ rot(h)) / s                        # map corners in the query frame
    qlo, qhi = q.min(0) + 3.0, q.max(0) - 3.0
    inside = np.flatnonzero((mq[:, 0] > qlo[0]) & (mq[:, 0] < qhi[0]) & (mq[:, 1] > qlo[1]) & (mq[:, 1] < qhi[1]))
    if len(inside) and n:
        qt = cKDTree(p)
        rq = qt.query_ball_point(mx[inside], P['dens_r'], return_length=True) / (math.pi * P['dens_r'] ** 2)
        rq = np.maximum(rq, 1.0 / 1e6 * 500)
        sm = _soft(mx[inside], md[inside], p, qdm, rq, P['sigma'], math.radians(P['sigma_deg']),
                   _prior(ms[inside], P), tree=qt)
        out['llr_rev'] = float(sm.sum())
        out['llr_rev_dd'] = float(_soft(mx[inside], md[inside], p, qdm, rq, P['sigma'], math.radians(P['sigma_deg']),
                                        _prior(ms[inside], P), tree=qt, dd=DirDensity(qdm)).sum())
        pr_r, _ = match(mx[inside], md[inside], p, qdm, 2.0, tol, tree=qt)
        out['n_inside'] = len(inside)
        out['c_rev'] = len(pr_r)
    else:
        out.update(llr_rev=0.0, llr_rev_dd=0.0, n_inside=len(inside), c_rev=0)
    # strength: share of the strongest third of the query corners that is matched at 2 m, and of the map corners
    if n and pairs2 is not None:
        strong = qs >= np.quantile(qs, 2 / 3)
        hit = np.zeros(n, bool)
        hit[pairs2[:, 0]] = True
        out['hit_strong'] = float(hit[strong].mean()) if strong.any() else 0.0
        out['hit_weak'] = float(hit[~strong].mean()) if (~strong).any() else 0.0
        if len(inside):
            mstrong = ms[inside] >= np.quantile(ms[inside], 2 / 3)
            mh = np.zeros(len(mx), bool)
            if len(pairs2):
                mh[pairs2[:, 1]] = True
            out['mhit_strong'] = float(mh[inside][mstrong].mean()) if mstrong.any() else 0.0
        else:
            out['mhit_strong'] = 0.0
    else:
        out.update(hit_strong=0.0, hit_weak=0.0, mhit_strong=0.0)
    # spatial spread: occupied cells of a 4 x 4 grid over the query box (query frame) with a match at 2 m
    if n and pairs2 is not None:
        qlo, qhi = q.min(0), q.max(0) + 1e-6
        cell = np.floor((q - qlo) / (qhi - qlo) * 4).astype(int)
        cid = cell[:, 0] * 4 + cell[:, 1]
        occ_q = np.unique(cid)
        occ_m = np.unique(cid[pairs2[:, 0]]) if len(pairs2) else np.zeros(0)
        out['spread'] = len(occ_m) / max(len(occ_q), 1)
        out['n_cells'] = len(occ_m)
        # second moment of the matched corners against that of all corners
        if len(pairs2) >= 2:
            out['spread_m2'] = float(np.sqrt(np.linalg.det(np.cov(q[pairs2[:, 0]].T)) /
                                             max(np.linalg.det(np.cov(q.T)), 1e-9)))
        else:
            out['spread_m2'] = 0.0
    else:
        out.update(spread=0.0, n_cells=0, spread_m2=0.0)
    # local coherence ("objects"): pairs and triples of matches (2 m) close in the query whose residuals agree
    out.update(_coherence(q, res, pairs2))
    # uniqueness of the place: the count against the counts at shifted poses (ring of 6-16 m), as the image check
    # compares its correlation peak with the ring of other shifts
    out.update(shift_profile(p, qdm, mx, md, tol, tree=tree))
    return out


def shift_profile(p, qdm, mx, md, tol, r: float = 2.0, ring=(6.0, 16.0), step: float = 0.5, tree=None):
    """Pairs (query corner, map corner) with agreeing direction counted at every shift of the placed query on a grid
    of ``step`` (pairs within ``r`` of the shifted query corner; not unique). Returns the count at shift 0 and its
    z value and ratio against the shifts of the ring."""
    out = dict(sh0=0.0, shz=0.0, shr=0.0, shmax=0.0, shmean=0.0)
    if tree is None or not len(p):
        return out
    R = ring[1] + r
    nb = tree.query_ball_point(p, R)
    lens = np.fromiter((len(x) for x in nb), np.int64, len(nb))
    if not lens.sum():
        return out
    qi = np.repeat(np.arange(len(p)), lens)
    mj = np.fromiter((j for x in nb for j in x), np.int64, int(lens.sum()))
    ang = np.abs(wrap(qdm[qi] - md[mj]))
    ok = (ang <= tol) | ~np.isfinite(ang)
    off = mx[mj[ok]] - p[qi[ok]]
    nbin = int(round(2 * R / step))
    H, _, _ = np.histogram2d(off[:, 0], off[:, 1], bins=nbin, range=[[-R, R], [-R, R]])
    k = int(math.ceil(r / step))
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1] * step
    disc = ((xx ** 2 + yy ** 2) <= r * r).astype(np.float64)
    from scipy.signal import fftconvolve
    C = fftconvolve(H, disc, mode='same')
    c = (np.arange(nbin) + 0.5) * step - R
    gx, gy = np.meshgrid(c, c, indexing='ij')
    rad = np.hypot(gx, gy)
    centre = rad <= step
    ringm = (rad >= ring[0]) & (rad <= ring[1])
    c0 = float(C[centre].max())
    v = C[ringm]
    out.update(sh0=c0, shmax=float(v.max()), shmean=float(v.mean()),
               shz=float((c0 - v.mean()) / max(v.std(), 0.5)), shr=float(c0 / max(v.max(), 1.0)))
    return out


def lsd_at(q, qd, qs, mx, md, ms, tree, ddm, h: float, t, s: float, P: dict):
    """The soft count both ways with the local direction density (``llr_dd + llr_rev_dd`` of ``check2``) at a fixed
    pose (no refit), on a crop (mx, md, ms) with its cKDTree and DirDensity."""
    from scipy.spatial import cKDTree
    p = place(q, h, t, s)
    qdm = qd + h
    rho = tree.query_ball_point(p, P['dens_r'], return_length=True) / (math.pi * P['dens_r'] ** 2)
    rho_m = np.maximum(rho, 1.0 / 1e6 * 500)
    sa = math.radians(P['sigma_deg'])
    v = float(_soft(p, qdm, mx, md, rho_m, P['sigma'], sa, _prior(qs, P), tree=tree, dd=ddm).sum())
    mq = ((mx - np.asarray(t)) @ rot(h)) / s
    qlo, qhi = q.min(0) + 3.0, q.max(0) - 3.0
    inside = np.flatnonzero((mq[:, 0] > qlo[0]) & (mq[:, 0] < qhi[0]) & (mq[:, 1] > qlo[1]) & (mq[:, 1] < qhi[1]))
    if len(inside):
        qt = cKDTree(p)
        rq = qt.query_ball_point(mx[inside], P['dens_r'], return_length=True) / (math.pi * P['dens_r'] ** 2)
        rq = np.maximum(rq, 1.0 / 1e6 * 500)
        v += float(_soft(mx[inside], md[inside], p, qdm, rq, P['sigma'], sa, _prior(ms[inside], P), tree=qt,
                         dd=DirDensity(qdm)).sum())
    return v


def ring_lsd(q, qd, qs, cmap: CornerMap, h: float, t, s: float, prm: dict | None = None,
             radii=(8.0, 12.0, 16.0), n_ang: int = 12, turns_deg=(-6.0, 6.0)):
    """Uniqueness of a place for the soft count (as the image check compares its peak with a ring of shifts): the
    soft count both ways at the pose and at shifted poses (``n_ang`` directions on each radius, metres) and turned
    poses (heading +- ``turns_deg``, no shift), all without refit. Returns (value at the pose, ring values)."""
    P = dict(DEFAULTS, **(prm or {}))
    t = np.asarray(t, np.float64)[:2]
    p0 = place(q, h, t, s)
    m = P['margin'] + max(radii)
    idx = cmap.crop(p0.min(0) - m, p0.max(0) + m)
    mx, md, ms = cmap.x[idx], cmap.d[idx], cmap.s[idx]
    if len(mx) < 3:
        return 0.0, np.zeros(1)
    from scipy.spatial import cKDTree
    tree = cKDTree(mx)
    lo, hi = p0.min(0) - P['margin'], p0.max(0) + P['margin']   # direction density on the crop of check2
    ddm = DirDensity(md[(mx[:, 0] >= lo[0]) & (mx[:, 0] < hi[0]) & (mx[:, 1] >= lo[1]) & (mx[:, 1] < hi[1])])
    v0 = lsd_at(q, qd, qs, mx, md, ms, tree, ddm, h, t, s, P)
    ring = []
    for r in radii:
        for a in np.arange(n_ang) * 2 * math.pi / n_ang + (r / max(radii)) * math.pi / n_ang:
            ring.append(lsd_at(q, qd, qs, mx, md, ms, tree, ddm, h, t + r * np.array([math.cos(a), math.sin(a)]),
                               s, P))
    for dt in turns_deg:
        c = p0.mean(0)                                    # turn about the centre of the placed query
        h2 = h + math.radians(dt)
        t2 = c - s * rot(h2) @ ((c - t) / s @ rot(h))  # keeps the centre of the query in place
        ring.append(lsd_at(q, qd, qs, mx, md, ms, tree, ddm, h2, t2, s, P))
    return v0, np.array(ring)


def _coherence(q, res, pairs, near=(4.0, 40.0), k_nb: int = 6, tol_pair: float = 0.5, tol_tri: float = 0.5):
    """Local pairs (a match and one of its ``k_nb`` nearest matched neighbours at 4-40 m) whose residual vectors
    differ by less than ``tol_pair``; local triples (a match and two such neighbours) whose residuals all lie within
    ``tol_tri`` of their mean. At the true place the residuals of neighbouring corners are correlated (one local
    shift); at a chance place each residual is independent inside the count radius."""
    out = dict(coh_pairs=0, coh_tri=0, coh_frac=0.0)
    if pairs is None or len(pairs) < 3:
        return out
    from scipy.spatial import cKDTree
    a = q[pairs[:, 0]]
    k = min(k_nb + 1, len(a))
    dd, nb = cKDTree(a).query(a, k)
    good_pairs = set()
    tri = 0
    has = np.zeros(len(a), bool)
    for i in range(len(a)):
        cand = [int(j) for d, j in zip(dd[i, 1:], nb[i, 1:]) if near[0] <= d <= near[1]]
        ok = [j for j in cand if np.linalg.norm(res[i] - res[j]) < tol_pair]
        for j in ok:
            good_pairs.add((min(i, j), max(i, j)))
        if ok:
            has[i] = True
        for u in range(len(ok)):
            for v in range(u + 1, len(ok)):
                r3 = res[[i, ok[u], ok[v]]]
                if np.all(np.linalg.norm(r3 - r3.mean(0), axis=1) < tol_tri):
                    tri += 1
    out['coh_pairs'] = len(good_pairs)
    out['coh_tri'] = tri
    out['coh_frac'] = float(has.mean())
    return out
