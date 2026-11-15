"""Study: lookup of 3D point 4-tuples from 4 image bearings (full 6-DoF, no gravity), synthetic data.

Design B of the method sketch "lookup of 3D point 4-tuples from 4 image bearings" (other session, 2026-11-13):
- database: every map 4-tuple stored once under the cell of its scale-free shape (6 pairwise distances, sorted,
  divided by the largest: 5 numbers), cell size ``cell``;
- query: sweep the 3 depth ratios lambda_2..4 / lambda_1 on a log grid (``n`` values each, ratio range
  ``ratio_max``); every sample gives a tuple shape (law of cosines) and a cell; the unique cells of a query are read;
- check: P3P (Grunert, quartic solved in closed form) for the assignments allowed by the labelled distances of the
  sample that visited the cell, then the angle of the 4th bearing and the depth limits;
- votes: every consistent (query tuple, map tuple, pose) votes for the camera pose; cells of 1 m and 10 deg.
Ground truth never enters the lookup, the check or the votes; it is only used to score.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import torch
from scipy.spatial import cKDTree

DEV = 'cuda'
DEBUG = False
PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
PERM4 = np.array(list(itertools.permutations(range(4))))                    # (24, 4)


def _pair_index():
    idx = {}
    for k, (i, j) in enumerate(PAIRS):
        idx[(i, j)] = idx[(j, i)] = k
    return idx


_PI = _pair_index()
# for a point permutation pi (query point a -> map point pi[a]): the map pair of every query pair
PAIR_PERM = np.array([[_PI[(int(p[i]), int(p[j]))] for (i, j) in PAIRS] for p in PERM4])   # (24, 6)


# ---------------------------------------------------------------------------------------------- world
def world(n: int, density: float = 0.08, zmax: float = 10.0, seed: int = 0, layout: str = 'uniform'):
    """n points, uniform over an L x L area (density per m^2) and heights 0..zmax. layout 'grid': half of the
    points on regular grids of vertical facades (repeated structure)."""
    rng = np.random.default_rng(seed)
    L = math.sqrt(n / density)
    P = np.c_[rng.uniform(0, L, (n, 2)), rng.uniform(0, zmax, n)]
    if layout == 'grid':
        m = n // 2
        k = 0
        while k < m:                                       # facades of 40 m x 10 m, points every 4 m x 2.5 m
            o = rng.uniform(0, L - 40, 2)
            a = rng.uniform(0, math.pi)
            xs, zs = np.meshgrid(np.arange(0, 40, 4.0), np.arange(0, 10, 2.5))
            f = np.c_[o[0] + xs.ravel() * math.cos(a), o[1] + xs.ravel() * math.sin(a), zs.ravel()]
            take = min(len(f), m - k)
            P[k:k + take] = f[:take]
            k += take
    return P, L


def map_tuples(P: np.ndarray, k: int = 6, dmin: float = 1.0, dmax: float = 40.0) -> np.ndarray:
    """Map rule: every point with every 3 of its k nearest points; pairwise distances in [dmin, dmax]."""
    _, nb = cKDTree(P).query(P, k + 1)
    nb = nb[:, 1:]
    comb = np.array(list(itertools.combinations(range(k), 3)))
    T = np.concatenate([np.repeat(np.arange(len(P)), len(comb))[:, None], nb[:, comb].reshape(-1, 3)], 1)
    T = np.unique(np.sort(T, 1), axis=0)
    d = np.stack([np.linalg.norm(P[T[:, i]] - P[T[:, j]], axis=1) for i, j in PAIRS], 1)
    return T[(d.min(1) >= dmin) & (d.max(1) <= dmax)]


def tuple_rows(T: np.ndarray) -> np.ndarray:
    """Sortable byte view of sorted tuples (set membership)."""
    return np.ascontiguousarray(np.sort(T, 1).astype(np.int64)).view(np.dtype((np.void, 32))).ravel()


# ---------------------------------------------------------------------------------------------- shapes
def shape(d: torch.Tensor):
    """d (..., 6) pairwise distances -> scale-free shape h (..., 5) (sorted, divided by the largest), size s."""
    ds, _ = d.sort(-1)
    s = ds[..., 5]
    return ds[..., :5] / s[..., None].clamp_min(1e-12), s


def cell_key(h: torch.Tensor, cell: float) -> torch.Tensor:
    B = int(math.ceil(1.0 / cell)) + 2
    q = (h / cell).floor().long().clamp(0, B - 1)
    k = q[..., 0]
    for j in range(1, 5):
        k = k * B + q[..., j]
    return k


class MapIndex:
    """Map tuples under the cells of their shape. With ``margin`` > 0 a tuple is also stored in every cell within
    ``margin`` (L-infinity) of its shape, so that a query sample within ``margin`` of the shape finds it."""

    def __init__(self, P: np.ndarray, T: np.ndarray, cell: float, margin: float = 0.0):
        self.P = torch.as_tensor(P, dtype=torch.float64, device=DEV)
        self.T = torch.as_tensor(T, device=DEV)
        X = self.P[self.T]                                                          # (D, 4, 3)
        self.d = torch.stack([(X[:, i] - X[:, j]).norm(dim=-1) for i, j in PAIRS], 1)   # labelled distances
        h, self.s = shape(self.d)
        h = h.float()
        self.cell, self.margin = cell, margin
        B = int(math.ceil(1.0 / cell)) + 2
        lo = ((h - margin) / cell).floor().long().clamp(0, B - 1)
        hi = ((h + margin) / cell).floor().long().clamp(0, B - 1)
        bits = torch.tensor([[(b >> j) & 1 for j in range(5)] for b in range(32)], device=DEV)   # (32, 5)
        q = lo[:, None, :] + bits[None] * (hi - lo)[:, None, :]                      # (D, 32, 5)
        ok = ((bits[None] == 0) | (hi > lo)[:, None, :]).all(-1)                    # (D, 32)
        k = q[..., 0]
        for j in range(1, 5):
            k = k * B + q[..., j]
        self.tkeys = torch.where(ok, k, torch.full_like(k, -1))                     # cells of every tuple
        tup = torch.arange(len(T), device=DEV)[:, None].expand_as(k)[ok]
        key = k[ok]
        o = torch.argsort(key)
        self.key, self.order = key[o], tup[o]
        self.rows = tuple_rows(T)
        self.row_order = np.argsort(self.rows)
        self.bytes = sum(t.element_size() * t.numel() for t in (self.key, self.order, self.T, self.s, self.d))

    def find(self, sets: np.ndarray) -> np.ndarray:
        """Index of every 4-set in the map tuples, -1 if absent."""
        r = tuple_rows(sets)
        srt = self.rows[self.row_order]
        pos = np.clip(np.searchsorted(srt, r), 0, len(srt) - 1)
        hit = srt[pos] == r
        return np.where(hit, self.row_order[pos], -1)


# ---------------------------------------------------------------------------------------------- camera
def rand_rot(rng) -> np.ndarray:
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def image(P: np.ndarray, L: float, rng, rmin=1.0, rmax=20.0, sb_deg=0.0, drop=0.2, false=0.2,
          height=(1.0, 5.0)):
    """One 360 deg calibrated camera at a random pose: bearings of the points within [rmin, rmax], a share
    ``drop`` removed, ``false`` random bearings added (id -1), bearing noise sb_deg per axis."""
    C = np.array([rng.uniform(0.25 * L, 0.75 * L), rng.uniform(0.25 * L, 0.75 * L), rng.uniform(*height)])
    R = rand_rot(rng)
    v = P - C
    dist = np.linalg.norm(v, axis=1)
    ids = np.flatnonzero((dist >= rmin) & (dist <= rmax))
    ids = ids[rng.random(len(ids)) >= drop]
    f = (v[ids] @ R.T) / dist[ids, None]
    nf = int(round(false * len(ids)))
    g = rng.normal(size=(nf, 3))
    f = np.r_[f, g / np.linalg.norm(g, axis=1, keepdims=True)]
    ids = np.r_[ids, -np.ones(nf, int)]
    if sb_deg > 0:
        f = f + rng.normal(scale=math.radians(sb_deg), size=f.shape)
        f /= np.linalg.norm(f, axis=1, keepdims=True)
    return dict(C=C, R=R, f=f, ids=ids)


def query_tuples(f: np.ndarray, k: int = 6) -> np.ndarray:
    """Query rule: every bearing with every 3 of its k nearest bearings (by angle)."""
    k = min(k, len(f) - 1)
    if k < 3:
        return np.zeros((0, 4), int)
    _, nb = cKDTree(f).query(f, k + 1)
    nb = nb[:, 1:]
    comb = np.array(list(itertools.combinations(range(k), 3)))
    Q = np.concatenate([np.repeat(np.arange(len(f)), len(comb))[:, None], nb[:, comb].reshape(-1, 3)], 1)
    return np.unique(np.sort(Q, 1), axis=0)


# ---------------------------------------------------------------------------------------------- sweep lookup
def sweep(fq: torch.Tensor, index: MapIndex, n: int, ratio_max: float = 20.0, chunk: int = 2 ** 25):
    """fq (M, 4, 3) query bearings. Unique visited cells per query and, per visited cell, the depth ratios of
    the first sample that visited it. Returns (qi, key, ratios (V, 4)) of the visited cells."""
    M = len(fq)
    cos = torch.stack([(fq[:, i] * fq[:, j]).sum(-1) for i, j in PAIRS], 1).float()      # (M, 6)
    g = torch.exp(torch.linspace(-math.log(ratio_max), math.log(ratio_max), n, device=DEV))
    r2, r3, r4 = torch.meshgrid(g, g, g, indexing='ij')
    rr = torch.stack([torch.ones_like(r2), r2, r3, r4], -1).reshape(-1, 4)            # (S, 4)
    S = len(rr)
    per = max(1, chunk // S)
    out_q, out_k, out_r = [], [], []
    for a in range(0, M, per):
        c = cos[a:a + per]                                                            # (m, 6)
        ri = rr[:, [i for i, _ in PAIRS]]
        rj = rr[:, [j for _, j in PAIRS]]
        d2 = ri[None] ** 2 + rj[None] ** 2 - 2 * ri[None] * rj[None] * c[:, None]   # (m, S, 6)
        h, _ = shape(d2.clamp_min(0).sqrt())
        key = cell_key(h, index.cell)                                                 # (m, S)
        m = len(c)
        B = int(math.ceil(1.0 / index.cell)) + 2
        K = B ** 5
        qk = (torch.arange(m, device=DEV)[:, None] + a) * K + key
        u, inv = torch.unique(qk.ravel(), return_inverse=True)
        first = torch.full((len(u),), qk.numel(), device=DEV, dtype=torch.long)
        first.scatter_reduce_(0, inv, torch.arange(qk.numel(), device=DEV), 'amin')
        out_q.append((u // K).clone())
        out_k.append((u % K).clone())
        out_r.append(rr[first % S])
        del d2, h, key, qk, inv
    return torch.cat(out_q), torch.cat(out_k), torch.cat(out_r)


SIGNS = torch.tensor([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)] + [[0, 0, 0]],
                     dtype=torch.float32)


def _shapes(cos, t):
    """cos (B, 6), t (B, k, 3) log depth ratios of points 2..4 -> shapes (B, k, 5), sizes (B, k), ratios."""
    r = torch.cat([torch.ones_like(t[..., :1]), torch.exp(t)], -1)                  # (B, k, 4)
    ri = r[..., [i for i, _ in PAIRS]]
    rj = r[..., [j for _, j in PAIRS]]
    d = (ri ** 2 + rj ** 2 - 2 * ri * rj * cos[:, None]).clamp_min(0).sqrt()
    h, s = shape(d)
    return h, s, r


def sweep_adaptive(fq: torch.Tensor, index: MapIndex, ratio_max: float = 20.0, n0: int = 8, max_depth: int = 7,
                   depth=(1.0, 20.0), size=None, qchunk: int = 16, box_cap: int = 2 ** 19):
    """Adaptive sweep of the 3 log depth ratios: a box is split until the shapes at its 8 corners and centre lie
    within ``index.margin`` of each other (L-infinity), or ``max_depth`` is reached. Boxes in which no sample has
    an admissible scale (map tuple size in ``size`` and all depths in ``depth``) are dropped. Work queue of box
    batches of at most ``box_cap``. Returns the unique (query, cell) visits, the ratios of one sample per visit,
    and the number of samples evaluated."""
    M = len(fq)
    cos = torch.stack([(fq[:, i] * fq[:, j]).sum(-1) for i, j in PAIRS], 1).float()
    Lr = math.log(ratio_max)
    g = torch.linspace(-Lr + Lr / n0, Lr - Lr / n0, n0, device=DEV)
    c0 = torch.stack(torch.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3)
    half0 = Lr / n0
    half_min = half0 / 2 ** max_depth
    smin, smax = size if size is not None else (float(index.s.min()), float(index.s.max()))
    B = int(math.ceil(1.0 / index.cell)) + 2
    K = B ** 5
    sg = SIGNS.to(DEV)
    oq, ok_, orr, n_samples = [], [], [], 0

    def merge(keys, rats):
        kk = torch.cat(keys)
        rr = torch.cat(rats)
        u, inv = torch.unique(kk, return_inverse=True)
        first = torch.full((len(u),), len(kk), device=DEV, dtype=torch.long)
        first.scatter_reduce_(0, inv, torch.arange(len(kk), device=DEV), 'amin')
        return u.clone(), rr[first]                  # CUDA unique keeps a buffer of the input size: copy

    for a in range(0, M, qchunk):
        m = min(qchunk, M - a)
        stack = [(torch.arange(a, a + m, device=DEV).repeat_interleave(len(c0)), c0.repeat(m, 1), half0)]
        keys, rats = [], []
        it = 0
        while stack:
            it += 1
            if DEBUG and it % 100 == 0:
                print('stack', len(stack), sum(len(x[0]) for x in stack), 'keys', sum(len(k) for k in keys), flush=True)
            qid, ctr, half = stack.pop()
            if len(ctr) > box_cap:
                for j in range(0, len(ctr), box_cap):
                    stack.append((qid[j:j + box_cap], ctr[j:j + box_cap], half))
                continue
            t = ctr[:, None, :] + half * sg[None]                                          # (Bx, 9, 3)
            h, s, r = _shapes(cos[qid], t)
            lo = torch.maximum(depth[0] * s / r.amin(-1), torch.full_like(s, smin))
            hi = torch.minimum(depth[1] * s / r.amax(-1), torch.full_like(s, smax))
            adm = (lo <= hi).any(1)
            span = (h.amax(1) - h.amin(1)).amax(-1)
            done = adm & ((span <= index.margin) | (half <= half_min * 1.0001))
            n_samples += int(done.sum()) * 9
            if done.any():
                kk = (qid[done, None] * K + cell_key(h[done], index.cell)).ravel()
                u, rr = merge([kk], [r[done].reshape(-1, 4)])
                keys.append(u)
                rats.append(rr)
                if sum(len(k) for k in keys) > 4 * box_cap:
                    u, rr = merge(keys, rats)
                    keys, rats = [u], [rr]
            split = adm & ~done
            if split.any():
                stack.append((qid[split].repeat_interleave(8),
                              (ctr[split, None, :] + 0.5 * half * sg[None, :8]).reshape(-1, 3), 0.5 * half))
        if keys:
            u, rr = merge(keys, rats)
            oq.append(u // K)
            ok_.append(u % K)
            orr.append(rr)
    return torch.cat(oq), torch.cat(ok_), torch.cat(orr), n_samples


def candidates(qi, key, index: MapIndex):
    """Map tuples in the visited cells: (visit index, map tuple index)."""
    lo = torch.searchsorted(index.key, key)
    hi = torch.searchsorted(index.key, key, right=True)
    cnt = hi - lo
    vis = torch.repeat_interleave(torch.arange(len(key), device=DEV), cnt)
    start = torch.repeat_interleave(lo - torch.cumsum(cnt, 0) + cnt, cnt)
    pos = start + torch.arange(len(vis), device=DEV)
    return vis, index.order[pos]


# ---------------------------------------------------------------------------------------------- P3P
def _polymul(a, b):
    """Coefficients (..., n) highest first."""
    n, m = a.shape[-1], b.shape[-1]
    out = torch.zeros(*a.shape[:-1], n + m - 1, dtype=a.dtype, device=a.device)
    for i in range(n):
        out[..., i:i + m] += a[..., i:i + 1] * b
    return out


def _pad(a, n):
    return torch.nn.functional.pad(a, (n - a.shape[-1], 0))


def quartic_roots(c):
    """c (B, 5) real coefficients, highest first -> (B, 4) complex roots (Ferrari, then 3 Newton steps)."""
    c = c.to(torch.complex128)
    a = c[:, 0]
    B_, C_, D_, E_ = (c[:, i] / a for i in range(1, 5))
    p = C_ - 3 * B_ ** 2 / 8
    q = D_ - B_ * C_ / 2 + B_ ** 3 / 8
    r = E_ - B_ * D_ / 4 + B_ ** 2 * C_ / 16 - 3 * B_ ** 4 / 256
    # resolvent cubic m^3 + p m^2 + (p^2/4 - r) m - q^2/8 = 0
    a2, a1, a0 = p, p ** 2 / 4 - r, -q ** 2 / 8
    P_ = a1 - a2 ** 2 / 3
    Q_ = 2 * a2 ** 3 / 27 - a2 * a1 / 3 + a0
    disc = torch.sqrt(Q_ ** 2 / 4 + P_ ** 3 / 27)
    w = -Q_ / 2 + disc
    w2 = -Q_ / 2 - disc
    w = torch.where(w.abs() >= w2.abs(), w, w2)
    Cc = w ** (1 / 3)
    z = torch.where(Cc.abs() > 1e-30, Cc - P_ / (3 * torch.where(Cc.abs() > 1e-30, Cc, torch.ones_like(Cc))), torch.zeros_like(Cc))
    m = z - a2 / 3
    m = torch.where(m.abs() < 1e-30, torch.full_like(m, 1e-30), m)
    s2m = torch.sqrt(2 * m)
    roots = []
    for s1 in (1, -1):
        t = torch.sqrt(-(2 * p + 2 * m + s1 * math.sqrt(2) * q / torch.sqrt(m)))
        for s2 in (1, -1):
            roots.append((s1 * s2m + s2 * t) / 2 - B_ / 4)
    x = torch.stack(roots, 1)
    for _ in range(3):                                                   # Newton polish on the monic quartic
        f = (((x + B_[:, None]) * x + C_[:, None]) * x + D_[:, None]) * x + E_[:, None]
        df = ((4 * x + 3 * B_[:, None]) * x + 2 * C_[:, None]) * x + D_[:, None]
        x = x - f / torch.where(df.abs() > 1e-30, df, torch.ones_like(df))
    return x


def kabsch(A, B):
    """B ~ R A + t for batches (N, k, 3)."""
    ma, mb = A.mean(1, keepdim=True), B.mean(1, keepdim=True)
    H = (A - ma).transpose(1, 2) @ (B - mb)
    U, _, Vt = torch.linalg.svd(H)
    d = torch.sign(torch.linalg.det(Vt.transpose(1, 2) @ U.transpose(1, 2)))
    Dm = torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], 1))
    R = Vt.transpose(1, 2) @ Dm @ U.transpose(1, 2)
    t = mb.squeeze(1) - (R @ ma.squeeze(1)[..., None]).squeeze(-1)
    return R, t


def p3p(f, X):
    """f (N, 3, 3) unit bearings, X (N, 3, 3) world points (float64). Up to 4 poses per row (camera = R X + t).
    Returns R (N, 4, 3, 3), t (N, 4, 3), valid (N, 4)."""
    a2 = ((X[:, 1] - X[:, 2]) ** 2).sum(-1)
    b2 = ((X[:, 0] - X[:, 2]) ** 2).sum(-1)
    c2 = ((X[:, 0] - X[:, 1]) ** 2).sum(-1)
    ca = (f[:, 1] * f[:, 2]).sum(-1)
    cb = (f[:, 0] * f[:, 2]).sum(-1)
    cg = (f[:, 0] * f[:, 1]).sum(-1)
    one = torch.ones_like(a2)
    zero = torch.zeros_like(a2)
    # u = Nn(v) / Dn(v); E2: b2 (1 + u^2 - 2 u cg) - c2 (1 + v^2 - 2 v cb) = 0, times Dn^2
    Q = torch.stack([one, -2 * cb, one], 1)                               # v^2 - 2 cb v + 1 (highest first)
    Nn = b2[:, None] * torch.stack([one, zero, -one], 1) - (a2 - c2)[:, None] * Q
    Dn = torch.stack([2 * b2 * ca, -2 * b2 * cg], 1)
    Bq = torch.stack([zero, zero, b2], 1) - c2[:, None] * Q                # b2 - c2 Q
    poly = (b2[:, None] * _polymul(Nn, Nn) - 2 * (b2 * cg)[:, None] * _pad(_polymul(Nn, Dn), 5)
            + _polymul(_polymul(Dn, Dn), Bq))
    v = quartic_roots(poly)                                               # (N, 4)
    real = v.imag.abs() < 1e-6 * (1 + v.real.abs())
    v = v.real
    num = (b2[:, None] * (v ** 2 - 1) - (a2 - c2)[:, None] * (1 - 2 * cb[:, None] * v + v ** 2))
    den = 2 * b2[:, None] * (ca[:, None] * v - cg[:, None])
    u = num / torch.where(den.abs() > 1e-12, den, torch.full_like(den, 1e-12))
    s1 = torch.sqrt((b2[:, None] / (1 + v ** 2 - 2 * v * cb[:, None])).clamp_min(0))
    s = torch.stack([s1, u * s1, v * s1], -1)                             # (N, 4, 3)
    valid = real & (s > 0).all(-1) & torch.isfinite(s).all(-1)
    Xc = s[..., None] * f[:, None]                                        # (N, 4, 3, 3)
    Fw = triad(X)[:, None]                                                # (N, 1, 3, 3)
    Fc = triad(Xc)                                                        # (N, 4, 3, 3)
    R = Fc @ Fw.transpose(-1, -2)
    t = Xc[..., 0, :] - (R @ X[:, None, 0, :, None]).squeeze(-1)
    return R, t, valid


def triad(X):
    """Orthonormal frame (columns) of 3 points (..., 3, 3): x along p1-p0, z normal to the plane."""
    e1 = torch.nn.functional.normalize(X[..., 1, :] - X[..., 0, :], dim=-1)
    e3 = torch.nn.functional.normalize(torch.linalg.cross(e1, X[..., 2, :] - X[..., 0, :], dim=-1), dim=-1)
    e2 = torch.linalg.cross(e3, e1, dim=-1)
    return torch.stack([e1, e2, e3], -1)


# ---------------------------------------------------------------------------------------------- refinement
def _skew_exp(w):
    th = w.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    k = w / th
    K = torch.zeros(*w.shape[:-1], 3, 3, dtype=w.dtype, device=w.device)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
    K = K - K.transpose(-1, -2)
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    return torch.eye(3, dtype=w.dtype, device=w.device) + s * K + (1 - c) * K @ K


def _resid(f, Xw, R, t, sig):
    """Weighted tangent residuals (N, 4*3): f x unit(R X + t) / sigma."""
    u = torch.nn.functional.normalize((R[:, None] @ Xw[..., None]).squeeze(-1) + t[:, None], dim=-1)
    return (torch.linalg.cross(f, u, dim=-1) / sig[..., None]).reshape(len(f), -1)


def refine(f, Xw, R, t, sig, iters=10, h=1e-6):
    """Levenberg-Marquardt on the 6 pose parameters with all 4 bearings (numerical Jacobian). sig (N, 4) angular
    sd. Returns R, t and chi2 = sum of squared weighted residuals (about 2 degrees of freedom for a true match)."""
    eye = torch.eye(6, dtype=f.dtype, device=f.device)
    r0 = _resid(f, Xw, R, t, sig)
    c0 = (r0 ** 2).sum(-1)
    mu = torch.full((len(f),), 1e-3, dtype=f.dtype, device=f.device)
    for _ in range(iters):
        cols = []
        for k in range(6):
            d = torch.zeros(len(f), 6, dtype=f.dtype, device=f.device)
            d[:, k] = h
            cols.append((_resid(f, Xw, _skew_exp(d[:, :3]) @ R, t + d[:, 3:], sig) - r0) / h)
        J = torch.stack(cols, -1)                                            # (N, 12, 6)
        A = J.transpose(1, 2) @ J
        g = (J.transpose(1, 2) @ r0[..., None]).squeeze(-1)
        dA = torch.diagonal(A, dim1=-2, dim2=-1).clamp_min(1e-12)
        dx = -torch.linalg.solve(A + mu[:, None, None] * torch.diag_embed(dA) + 1e-12 * eye, g[..., None]).squeeze(-1)
        Rn = _skew_exp(dx[:, :3]) @ R
        tn = t + dx[:, 3:]
        rn = _resid(f, Xw, Rn, tn, sig)
        cn = (rn ** 2).sum(-1)
        acc = cn < c0
        R = torch.where(acc[:, None, None], Rn, R)
        t = torch.where(acc[:, None], tn, t)
        r0 = torch.where(acc[:, None], rn, r0)
        c0 = torch.where(acc, cn, c0)
        mu = torch.where(acc, mu * 0.3, mu * 10)
    return R, t, c0
