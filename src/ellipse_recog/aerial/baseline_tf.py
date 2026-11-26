"""Baseline: the matcher of Terlizzi and Fathian (arXiv 2609.28225, IROS 2026) on our corners (agent "tfbase",
docs/sat_baseline_tf.md).

Their code is not public (README of ariarobotics/aerial_urban_localization, 2026-11-26), so this is a
re-implementation from the paper, sections III-D to III-H. Their landmarks are building centroids with four shape
numbers each; here the landmarks are our Harris corners (no shape), so the shape term is left out (``score``).
Steps (paper section in brackets):

- Delaunay triangulation of the landmarks (III-D). A star = a triangle with exactly three neighbour triangles
  (III-E); boundary triangles have no star.
- Star descriptor (III-E, Table I): per triangle the sorted interior angles and the perimeter, central triangle
  first, the three neighbours ordered by the distance of their centroid from the central centroid (4 x 4 = 16
  numbers; their 4 shape numbers per triangle are not available for corners).
- Hard filter on the central triangle (eq. 1): dA = |a - a'|_1 < 15 deg and dP = |P - P'| / max(P, P') <= 0.3.
  Score (eq. 2): per triangle (2 sA + sP) / 3 with sA = max(0, 1 - dA / 15 deg), sP = min / max of the perimeters
  (their 2:1:1 weights without the shape term); star score = mean over the 4 triangles. The ``k_top`` best matches of
  each query star are kept ("only the top-ranked matches are retained"; the number is not given in the paper).
- Pose of a match (III-F): vertices in sorted-angle order; scale = ratio of the perimeters (the matched edge
  lengths), rotation = direction offset of the edge between the two smallest-angle vertices (the longest edge),
  translation from the centroids. The voted position is the pose applied to the query centre x_q (here the nadir
  point, the origin of the query frame: the position of the drone).
- Vote (eq. 3): weight = star score, bins of b = 100 m (round(x / b)).
- Candidate selection (III-G): per bin, the heading window with the most weight (sectors of ``sector_deg``, window of
  two adjacent sectors) must hold at least ``m_min`` hypotheses; the candidate pose is the weighted mean of the
  members of that window (position, scale, circular mean of the heading). The paper gives neither tolerance.
- Rescoring (III-G, eq. 4): the K = 20 candidates with the most weight are scored by the MNN-Jaccard score
  J = |M| / (|Q| + |R| - |M|) (mutual nearest neighbours within ``tau`` metres between the placed query landmarks Q
  and the map landmarks R inside the placed image footprint); the answer is the candidate with the largest J. There
  is no rule that refuses to answer.
- Refinement (III-H) with N = 1 frame (single images): the query landmarks placed with the answer (scale 1, from
  the height), 1-nearest map landmark within d_max = 50 m, one rigid least-squares fit (Arun / Kabsch), applied to
  the position and heading.

Pose convention (as the engine's lists): ``p_map = s R(head) q + t``; ``t`` = map position of the nadir point.
No ground truth enters any function of this module except those named ``oracle_*`` (evaluation and diagnosis).
"""
from __future__ import annotations

import math
import time

import numpy as np

TAU_A = 15.0            # deg, central-triangle angle tolerance (eq. 1)
TAU_P = 0.3             # perimeter tolerance (eq. 1)
BIN = 100.0             # m, vote bin (eq. 3)
K_RESCORE = 20          # candidates rescored by the MNN-Jaccard score
D_MAX = 50.0            # m, refinement 1-NN distance threshold


# ---- triangles ---------------------------------------------------------------------------------------------------
def tri_features(P: np.ndarray):
    """P (T, 3, 2) vertex coordinates. Returns (angles (T, 3) sorted ascending, degrees; perimeter (T,);
    order (T, 3) vertex index 0..2 in ascending-angle order; centroid (T, 2))."""
    P = np.asarray(P, np.float64)
    u = np.roll(P, -1, axis=1) - P                 # vertex i -> i+1
    v = np.roll(P, -2, axis=1) - P                 # vertex i -> i+2
    cr = np.abs(u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0])
    dt = (u * v).sum(-1)
    ang = np.degrees(np.arctan2(cr, dt))           # interior angle at vertex i
    per = np.linalg.norm(u, axis=-1).sum(-1)
    order = np.argsort(ang, axis=1, kind='stable')
    return np.take_along_axis(ang, order, 1), per, order, P.mean(1)


def circumcircle(P: np.ndarray):
    """Circumcentre (T, 2) and radius (T,) of triangles P (T, 3, 2); inf radius for collinear triangles."""
    a, b, c = P[:, 0], P[:, 1], P[:, 2]
    bx, by = b[:, 0] - a[:, 0], b[:, 1] - a[:, 1]
    cx, cy = c[:, 0] - a[:, 0], c[:, 1] - a[:, 1]
    d = 2.0 * (bx * cy - by * cx)
    with np.errstate(divide='ignore', invalid='ignore'):
        ux = (cy * (bx * bx + by * by) - by * (cx * cx + cy * cy)) / d
        uy = (bx * (cx * cx + cy * cy) - cx * (bx * bx + by * by)) / d
    r = np.hypot(ux, uy)
    r[~np.isfinite(r)] = np.inf
    return np.c_[ux + a[:, 0], uy + a[:, 1]], r


def delaunay(x: np.ndarray) -> np.ndarray:
    """Delaunay triangles (T, 3) int64 of points x (N, 2) (scipy / Qhull; degenerate sets resolved by Qhull)."""
    from scipy.spatial import Delaunay
    if len(x) < 3:
        return np.zeros((0, 3), np.int64)
    return Delaunay(np.asarray(x, np.float64)).simplices.astype(np.int64)


def tiled_delaunay(x: np.ndarray, grid, margin: float = 300.0, log=print):
    """Delaunay triangulation of a large point set, tile by tile (the pieces of ``grid``): each tile is triangulated
    with a margin, and keeps the triangles whose circumcentre lies in its core and whose circumradius is below the
    margin (such a triangle is Delaunay in the whole set iff in the tile). Triangles with a larger circumradius are
    dropped (counted). Returns (triangles (T, 3) int64 global ids, info dict)."""
    out, info = [], dict(dropped_large=0, tiles=len(grid))
    for p in range(len(grid)):
        c0, c1 = grid.box(p)
        sel = np.flatnonzero((x[:, 0] >= c0[0] - margin) & (x[:, 0] < c1[0] + margin)
                             & (x[:, 1] >= c0[1] - margin) & (x[:, 1] < c1[1] + margin))
        tri = sel[delaunay(x[sel])]
        cc, r = circumcircle(x[tri])
        own = grid.index(cc) == p
        big = r >= margin
        info['dropped_large'] += int((own & big).sum())
        out.append(tri[own & ~big])
        if p % 10 == 9:
            log(f'tiles {p + 1}/{len(grid)}: {sum(len(t) for t in out)} triangles')
    return np.concatenate(out), info


def adjacency(tri: np.ndarray, n_points: int):
    """Neighbour triangle across the edge opposite vertex k (T, 3) int64 (-1 = none) and the number of edges shared
    by more than two triangles (0 for a valid triangulation)."""
    T = len(tri)
    a = np.concatenate([tri[:, 1], tri[:, 2], tri[:, 0]])
    b = np.concatenate([tri[:, 2], tri[:, 0], tri[:, 1]])
    key = np.minimum(a, b).astype(np.int64) * int(n_points) + np.maximum(a, b)
    del a, b
    tid = np.tile(np.arange(T, dtype=np.int64), 3)
    kk = np.repeat(np.arange(3, dtype=np.int64), T)
    o = np.argsort(key, kind='stable')
    key, tid, kk = key[o], tid[o], kk[o]
    del o
    nbr = np.full((T, 3), -1, np.int64)
    same = np.flatnonzero(key[1:] == key[:-1])
    bad = 0
    if len(same):
        trip = np.flatnonzero(np.diff(same) == 1)     # three or more triangles on one edge
        bad = len(trip)
        okp = np.ones(len(same), bool)
        okp[trip] = False
        okp[trip + 1] = False
        same = same[okp]
    nbr[tid[same], kk[same]] = tid[same + 1]
    nbr[tid[same + 1], kk[same + 1]] = tid[same]
    return nbr, bad


def all_tri_features(x: np.ndarray, tri: np.ndarray, chunk: int = 1 << 21):
    """:func:`tri_features` of every triangle, in chunks (angles float32, perimeter float32, order int8, centroid)."""
    T = len(tri)
    ang = np.empty((T, 3), np.float32)
    per = np.empty(T, np.float32)
    order = np.empty((T, 3), np.int8)
    cen = np.empty((T, 2), np.float64)
    for c0 in range(0, T, chunk):
        a, p, o, c = tri_features(x[tri[c0:c0 + chunk]])
        ang[c0:c0 + chunk], per[c0:c0 + chunk], order[c0:c0 + chunk], cen[c0:c0 + chunk] = a, p, o, c
    return ang, per, order, cen


def stars(x: np.ndarray, tri: np.ndarray, nbr: np.ndarray, chunk: int = 1 << 21):
    """Star table of the triangles with three neighbours. Returns dict:
    tid (S,) triangle index; desc (S, 16) float32 [central angles (3), perimeter, then the same for the three
    neighbours ordered by centroid distance]; cv (S, 3) central vertex ids in ascending-angle order; ov (S, 3) the
    vertex of each neighbour opposite the shared edge (the star's six vertices are cv and ov); cen (S, 2)."""
    ang, per, order, cen = all_tri_features(x, tri, chunk)
    tid_all = np.flatnonzero((nbr >= 0).all(1))
    S = len(tid_all)
    desc = np.empty((S, 16), np.float32)
    cv = np.empty((S, 3), np.int64)
    ov = np.empty((S, 3), np.int64)
    for c0 in range(0, S, chunk):
        tid = tid_all[c0:c0 + chunk]
        nb = nbr[tid]                                         # (s, 3)
        d = np.linalg.norm(cen[nb] - cen[tid][:, None], axis=-1)
        no = np.argsort(d, axis=1, kind='stable')
        nb = np.take_along_axis(nb, no, 1)
        sl = slice(c0, c0 + len(tid))
        desc[sl, 0:3], desc[sl, 3] = ang[tid], per[tid]
        for j in range(3):
            desc[sl, 4 + 4 * j:7 + 4 * j] = ang[nb[:, j]]
            desc[sl, 7 + 4 * j] = per[nb[:, j]]
        cv[sl] = np.take_along_axis(tri[tid], order[tid].astype(np.int64), 1)
        tn = tri[nb]                                          # (s, 3, 3)
        inc = (tn[..., None] == tri[tid][:, None, None, :]).any(-1)
        ov[sl] = np.where(~inc, tn, -1).max(-1)
    return dict(tid=tid_all, desc=desc, cv=cv, ov=ov, cen=cen[tid_all])


def query_stars(q: np.ndarray):
    """Stars of one query landmark set q (n, 2) (with the triangulation and the star table)."""
    q = np.asarray(q, np.float64).reshape(-1, 2)
    tri = delaunay(q)
    if not len(tri):
        return None
    nbr, _ = adjacency(tri, len(q))
    s = stars(q, tri, nbr)
    s['tri'], s['nbr'] = tri, nbr
    return s


# ---- matching on the GPU -----------------------------------------------------------------------------------------
def tri_score(torch, qa, qp, ma, mp, tau_a=TAU_A):
    """Per-triangle agreement (2 sA + sP) / 3 (eq. 2 without the shape term). qa (.., 3), qp (..), same for m."""
    da = (qa - ma).abs().sum(-1)
    sa = torch.clamp(1.0 - da / tau_a, min=0.0)
    sp = torch.minimum(qp, mp) / torch.maximum(qp, mp)
    return (2.0 * sa + sp) / 3.0


def match(torch, qd, md, k_top: int, chunk: int = 1 << 18, mask=None, tau_a=TAU_A, tau_p=TAU_P):
    """Query stars qd (nq, 16) against map stars md (S, 16) (CUDA float32). Pairs passing the hard filter of the
    central triangle, scored (mean over the 4 triangles); the ``k_top`` best per query star are kept (k_top <= 0:
    all). ``mask`` (S,) bool: map stars that exist (None = all). Returns (qi, mi, score, n_pass)."""
    nq = qd.shape[0]
    keep_q = torch.zeros(0, dtype=torch.int64, device=qd.device)
    keep_m = torch.zeros(0, dtype=torch.int64, device=qd.device)
    keep_s = torch.zeros(0, dtype=torch.float32, device=qd.device)
    n_pass = 0
    qa, qp = qd[:, None, 0:3], qd[:, None, 3]
    for c0 in range(0, md.shape[0], chunk):
        m = md[c0:c0 + chunk]
        da = (qa - m[None, :, 0:3]).abs().sum(-1)
        dp = (qp - m[None, :, 3]).abs() / torch.maximum(qp, m[None, :, 3])
        ok = (da < tau_a) & (dp <= tau_p)
        if mask is not None:
            ok &= mask[None, c0:c0 + chunk]
        del da, dp
        qi, mi = ok.nonzero(as_tuple=True)
        del ok
        if not len(qi):
            continue
        n_pass += len(qi)
        mm = m[mi]
        qq = qd[qi]
        sc = torch.zeros(len(qi), dtype=torch.float32, device=qd.device)
        for j in range(4):
            sc += tri_score(torch, qq[:, 4 * j:4 * j + 3], qq[:, 4 * j + 3], mm[:, 4 * j:4 * j + 3], mm[:, 4 * j + 3],
                            tau_a)
        sc *= 0.25
        keep_q = torch.cat([keep_q, qi])
        keep_m = torch.cat([keep_m, mi + c0])
        keep_s = torch.cat([keep_s, sc])
        if k_top > 0 and len(keep_q) > 4 * k_top * nq:
            keep_q, keep_m, keep_s = top_per_query(torch, keep_q, keep_m, keep_s, k_top)
    if k_top > 0 and len(keep_q):
        keep_q, keep_m, keep_s = top_per_query(torch, keep_q, keep_m, keep_s, k_top)
    return keep_q, keep_m, keep_s, n_pass


def top_per_query(torch, qi, mi, sc, k):
    """The k best scores of every query star (ties: smaller map index first)."""
    o = torch.argsort(mi, stable=True)
    o = o[torch.argsort(-sc[o], stable=True)]
    o = o[torch.argsort(qi[o], stable=True)]
    qs = qi[o]
    start = torch.ones_like(qs, dtype=torch.bool)
    start[1:] = qs[1:] != qs[:-1]
    idx = torch.arange(len(qs), device=qs.device)
    seg0 = torch.cummax(torch.where(start, idx, torch.zeros_like(idx)), 0).values
    keep = o[(idx - seg0) < k]
    return qi[keep], mi[keep], sc[keep]


def poses(torch, qv, qper, mv, mper):
    """Similarity of each match: qv, mv (H, 3, 2) central vertices in ascending-angle order (float64), perimeters.
    Returns (position of the query origin (H, 2), heading (H,), scale (H,))."""
    s = mper / qper
    eq, em = qv[:, 1] - qv[:, 0], mv[:, 1] - mv[:, 0]
    th = torch.atan2(em[:, 1], em[:, 0]) - torch.atan2(eq[:, 1], eq[:, 0])
    c, si = torch.cos(th), torch.sin(th)
    cq, cm = qv.mean(1), mv.mean(1)
    rx = c * cq[:, 0] - si * cq[:, 1]
    ry = si * cq[:, 0] + c * cq[:, 1]
    t = torch.stack([cm[:, 0] - s * rx, cm[:, 1] - s * ry], -1)     # p = s R q + t; x_q = 0 -> position t
    th = torch.remainder(th + math.pi, 2 * math.pi) - math.pi
    return t, th, s


def candidates(torch, pos, th, s, w, m_min: int, sector_deg: float = 10.0, bin_m: float = BIN):
    """Vote in bins of ``bin_m`` and candidate selection (III-G). Returns dict of CUDA tensors sorted by the
    candidate weight (descending): pos (C, 2), head (C,), scale (C,), weight (C,), n (C,), bin_weight (C,) (the raw
    bin vote V), key (C, 2) bin indices; and the raw bin votes of all bins (bins, V)."""
    ns = int(round(360.0 / sector_deg))
    kb = torch.round(pos / bin_m).to(torch.int64)
    key = (kb[:, 0] + (1 << 20)) * (1 << 21) + (kb[:, 1] + (1 << 20))
    ub, b = torch.unique(key, return_inverse=True)
    nb = len(ub)
    V = torch.zeros(nb, dtype=torch.float64, device=pos.device).index_add_(0, b, w.double())
    sec = torch.floor(torch.remainder(th, 2 * math.pi) / (2 * math.pi / ns)).to(torch.int64).clamp_(0, ns - 1)
    W = torch.zeros(nb * ns, dtype=torch.float64, device=pos.device).index_add_(0, b * ns + sec, w.double())
    N = torch.zeros(nb * ns, dtype=torch.int64, device=pos.device).index_add_(0, b * ns + sec,
                                                                             torch.ones_like(sec))
    W, N = W.view(nb, ns), N.view(nb, ns)
    W2, N2 = W + torch.roll(W, -1, 1), N + torch.roll(N, -1, 1)
    kstar = torch.argmax(W2, 1)
    cw = W2.gather(1, kstar[:, None])[:, 0]
    cn = N2.gather(1, kstar[:, None])[:, 0]
    ks = kstar[b]
    mem = (sec == ks) | (sec == torch.remainder(ks + 1, ns))
    wm = torch.where(mem, w.double(), torch.zeros_like(w, dtype=torch.float64))
    sx = torch.zeros(nb, dtype=torch.float64, device=pos.device).index_add_(0, b, wm * pos[:, 0].double())
    sy = torch.zeros(nb, dtype=torch.float64, device=pos.device).index_add_(0, b, wm * pos[:, 1].double())
    sc = torch.zeros(nb, dtype=torch.float64, device=pos.device).index_add_(0, b, wm * torch.cos(th).double())
    ss = torch.zeros(nb, dtype=torch.float64, device=pos.device).index_add_(0, b, wm * torch.sin(th).double())
    sl = torch.zeros(nb, dtype=torch.float64, device=pos.device).index_add_(0, b, wm * s.double())
    ok = cn >= m_min
    idx = torch.nonzero(ok)[:, 0]
    o = idx[torch.argsort(-cw[idx], stable=True)]
    cwo = cw[o]
    kx = torch.div(ub, 1 << 21, rounding_mode='floor') - (1 << 20)
    ky = torch.remainder(ub, 1 << 21) - (1 << 20)
    return dict(pos=torch.stack([sx[o] / cwo, sy[o] / cwo], -1), head=torch.atan2(ss[o], sc[o]),
                scale=sl[o] / cwo, weight=cwo, n=cn[o], bin_weight=V[o], key=torch.stack([kx[o], ky[o]], -1)), \
        (torch.stack([kx, ky], -1), V)


# ---- rescoring and refinement (host) -----------------------------------------------------------------------------
def place(q, head, t, s=1.0):
    c, si = math.cos(head), math.sin(head)
    q = np.asarray(q, np.float64)
    return s * np.c_[c * q[:, 0] - si * q[:, 1], si * q[:, 0] + c * q[:, 1]] + np.asarray(t, np.float64)[:2]


def in_convex(p, poly):
    """Points p (n, 2) inside the convex polygon poly (k, 2), counter-clockwise."""
    ok = np.ones(len(p), bool)
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        ok &= (b[0] - a[0]) * (p[:, 1] - a[1]) - (b[1] - a[1]) * (p[:, 0] - a[0]) >= 0
    return ok


class MapCorners:
    """The map landmarks for the rescoring and the refinement: a KD-tree over all of them, and a per-query
    ``allowed`` test (the landmarks of the map in use, without the excluded ones of a control)."""

    def __init__(self, x: np.ndarray):
        from scipy.spatial import cKDTree
        self.x = np.asarray(x, np.float64)
        self.tree = cKDTree(self.x)

    def footprint_points(self, poly, allowed):
        c = poly.mean(0)
        r = float(np.max(np.linalg.norm(poly - c, axis=1)))
        idx = np.asarray(self.tree.query_ball_point(c, r), np.int64)
        if not len(idx):
            return idx
        idx = idx[allowed(idx)]
        return idx[in_convex(self.x[idx], poly)]


def mnn_jaccard(Qc: np.ndarray, Rc: np.ndarray, tau: float):
    """MNN-Jaccard score (eq. 4) of placed query landmarks Qc and map landmarks Rc (both (n, 2))."""
    if not len(Qc) or not len(Rc):
        return 0.0, 0
    d = np.linalg.norm(Qc[:, None] - Rc[None], axis=-1)
    jq = d.argmin(1)
    ir = d.argmin(0)
    i = np.arange(len(Qc))
    m = (ir[jq] == i) & (d[i, jq] < tau)
    M = int(m.sum())
    return M / (len(Qc) + len(Rc) - M), M


def rescore(q, foot, cands, mc: MapCorners, allowed, tau: float, K: int = K_RESCORE):
    """J of the first K candidates (host arrays pos (C, 2), head, scale). Returns (J (K,), M (K,), |R| (K,))."""
    K = min(K, len(cands['head']))
    J, M, nR = np.zeros(K), np.zeros(K, np.int64), np.zeros(K, np.int64)
    for k in range(K):
        h, t, s = float(cands['head'][k]), cands['pos'][k], float(cands['scale'][k])
        Qc = place(q, h, t, s)
        poly = place(foot, h, t, s)
        ridx = mc.footprint_points(poly, allowed)
        J[k], M[k] = mnn_jaccard(Qc, mc.x[ridx], tau)
        nR[k] = len(ridx)
    return J, M, nR


def refine(q, head, t, mc: MapCorners, allowed, d_max: float = D_MAX, kq: int = 8):
    """III-H with one frame: 1-NN of the placed query landmarks (scale 1) within d_max, one rigid fit.
    Returns (head, t, pairs)."""
    p = place(q, head, t, 1.0)
    d, j = mc.tree.query(p, k=kq, distance_upper_bound=d_max)
    pi, mj = [], []
    for i in range(len(p)):
        for a in range(kq):
            if not np.isfinite(d[i, a]):
                break
            if allowed(np.array([j[i, a]]))[0]:
                pi.append(i)
                mj.append(j[i, a])
                break
    if len(pi) < 2:
        return head, np.asarray(t, np.float64), len(pi)
    P, Qm = p[pi], mc.x[mj]
    mp, mq = P.mean(0), Qm.mean(0)
    H = (P - mp).T @ (Qm - mq)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    dt = mq - R @ mp
    t2 = R @ np.asarray(t, np.float64)[:2] + dt
    dth = math.atan2(R[1, 0], R[0, 0])
    return float((head + dth + math.pi) % (2 * math.pi) - math.pi), t2, len(pi)


# ---- ORACLE (evaluation and diagnosis only) ----------------------------------------------------------------------
def oracle_true_triangles(qs: dict, q: np.ndarray, R, t, s, mx: np.ndarray, mtree, tri_index: dict,
                          r_match: float = 2.0):
    """ORACLE: for every query star, the map triangle that is its true counterpart (all three central vertices have
    a map landmark within ``r_match`` of their true place, and these three form a map Delaunay triangle), else -1.
    Also the repeated corners (bool per query landmark). ``tri_index``: dict sorted vertex triple -> triangle."""
    p = s * (np.asarray(q, np.float64) @ np.asarray(R).T) + np.asarray(t)[:2]
    d, j = mtree.query(p, k=1, distance_upper_bound=r_match)
    rep = np.isfinite(d)
    out = np.full(len(qs['tid']), -1, np.int64)
    for k, cv in enumerate(qs['cv']):
        if rep[cv].all():
            key = tuple(sorted(int(j[c]) for c in cv))
            out[k] = tri_index.get(key, -1)
    return out, rep, j


class Timer:
    def __init__(self, torch=None):
        self.torch = torch
        self.t = {}
        self._t0 = None

    def start(self):
        if self.torch is not None:
            self.torch.cuda.synchronize()
        self._t0 = time.perf_counter()

    def lap(self, name):
        if self.torch is not None:
            self.torch.cuda.synchronize()
        t = time.perf_counter()
        self.t[name] = self.t.get(name, 0.0) + t - self._t0
        self._t0 = t
