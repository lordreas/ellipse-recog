"""Tuples of k = 2 to 5 points in the piece engine (brief "tuples", docs/sat_tuples.md; exploratory, aerial only).

A new front for the stages of ``aerial/pieces.run_piece`` (votes, choose, verification, count, decision terms): it
replaces the query triples, their descriptors and the lookup; every later stage is unchanged. Nothing here changes
``core``, ``gpu`` or ``cpu``; the triple path of the piece engine is not touched (``pieces.PieceEngine``).

**Form** (``parse_form``): k points in 2D (map and query seen from above, north-up map, levelled nadir image), known
scale or scale-free, optional direction numbers of the corners (edge direction modulo 90 deg):

- geometric numbers: A, B = the pair with the largest distance, A the end with the smaller sum of distances to the
  other points, the others in the order of their coordinate along AB; known scale ``[|AB|, along_C, across_C, ...]``
  (2k - 3 numbers; the triple's numbers equal those of ``core/triples``); scale-free the coordinates divided by |AB|
  (2k - 4 numbers); ``drop`` leaves numbers out;
- direction numbers: ``rel`` = direction of point j minus the direction of AB, ``diff`` = direction of point j minus
  the direction of A, each modulo 90 deg (both do not depend on the heading); ``fit`` = the engine's test of the
  triples (``s2_dir``: the three directions under the heading of the candidate's fit; k >= 3, on the first three
  points). A test number passes when the circular difference is at most ``dtol``; a corner without direction passes.
- ``key``: the direction numbers also in the lookup key (scaled so that ``dtol`` is one lookup radius; the probe is
  repeated across the wrap at 0 / 90 deg), then the exact test. Without it the lookup takes the geometric numbers
  (the float32 test of the engine) and the direction numbers are tested after it. Same voting candidates either way.
  With ``key`` a tuple that holds a corner without direction is left out (map and query side; fix of 2026-11-25,
  docs/sat_report3.md: before, the NaN key of such a tuple broke the stop list and the lookup grid of its whole piece,
  so 33 of the 100 pieces of the 2,460 km2 map gave no candidate).

**Pairs** (k = 2): the map holds both orderings of each pair (so the order of the two points needs no rule and no
slack); the query takes one. The pose of a pair comes from its two points (the 90 deg period of the directions is
only in the descriptor). **k >= 3**: the map holds the canonical ordering; the query takes every ordering that noise
can produce (pair within ``order_slack`` of the largest distance, the A rule within k x slack, the along order
within slack: the rule of ``core/triples.variants`` for k = 3).

**Into the engine stages.** A candidate (query ordering, map tuple) is handed on as the triple candidate of its first
three points (pairs: A, B, B), key ``slot << 32 | layout row`` with slot = 6 x ordering (ordering index 0 of
``PERM3``), so the fit, votes, members, regroup, pooled fit and count of the triples run unchanged. The k-th points
act through the lookup only. The engine counts distinct (query triple, map triple) pairs per vote bin; here one
candidate per (query tuple, map tuple, bin of grid 0) is kept (the other orderings of the same query tuple that put
the same map tuple into the same bin are dropped). At most 10,922 query orderings per query (16-bit slot).
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from itertools import combinations, permutations

import numpy as np

PERIOD = math.pi / 2            # edge directions modulo 90 deg (o4 of the features work)
MAX_ORDERINGS = 65535 // 6      # the slot of a candidate key holds 16 bits


@dataclass(frozen=True)
class Form:
    k: int = 3
    free: bool = False                 # scale unknown: coordinates divided by |AB|
    drop: tuple = ()                   # geometric numbers left out (indices into the full geometric descriptor)
    dmode: str = 'none'                # 'none' | 'rel' | 'diff' | 'fit'
    dpts: tuple = ()                   # canonical positions whose direction numbers are tested
    dtol: float = 10.0                 # degrees
    key_dirs: bool = False             # the direction numbers also in the lookup key
    radius: float | None = None        # lookup tolerance of the geometric numbers (None: cfg.hash_radius)
    qcap: int | None = None            # query tuples (None: cfg.query_cap)
    mtake: int | None = None           # neighbours of a map anchor (None: cfg.take)
    qtake: int | None = None           # neighbours of a query anchor (None: cfg.take)

    @property
    def n_geo(self) -> int:
        return 2 * self.k - 3 - (1 if self.free else 0) - len(self.drop)

    @property
    def n_dir(self) -> int:
        return 3 if self.dmode == 'fit' else (len(self.dpts) if self.dmode in ('rel', 'diff') else 0)

    @property
    def numbers(self) -> int:
        return self.n_geo + self.n_dir


def parse_form(spec: str) -> Form:
    """'k4', 'k2-rel01-key', 'k3-fit', 'k3-diff12', 'k4-rel0123', 'k4-drop4', 'k3f-rel012-r0.06', with optional
    't<deg>' (direction tolerance), 'r<value>' (lookup tolerance), 'q<n>' (query tuples), 'mt<n>' / 'qt<n>' (neighbours
    of a map / query anchor)."""
    tok = spec.split('-')
    m = re.fullmatch(r'k([2-5])(f?)', tok[0])
    if not m:
        raise ValueError(f'form {spec!r}: starts with k2 .. k5, optionally followed by f (scale-free)')
    kw: dict = dict(k=int(m.group(1)), free=m.group(2) == 'f')
    for t in tok[1:]:
        if t == 'fit':
            kw.update(dmode='fit', dpts=(0, 1, 2))
        elif t.startswith('rel'):
            kw.update(dmode='rel', dpts=tuple(int(c) for c in t[3:]))
        elif t.startswith('diff'):
            kw.update(dmode='diff', dpts=tuple(int(c) for c in t[4:]))
        elif t == 'key':
            kw['key_dirs'] = True
        elif t.startswith('drop'):
            kw['drop'] = tuple(int(c) for c in t[4:])
        elif t[0] == 't':
            kw['dtol'] = float(t[1:])
        elif t[0] == 'r':
            kw['radius'] = float(t[1:])
        elif t.startswith('mt'):
            kw['mtake'] = int(t[2:])
        elif t.startswith('qt'):
            kw['qtake'] = int(t[2:])
        elif t[0] == 'q':
            kw['qcap'] = int(t[1:])
        else:
            raise ValueError(f'form {spec!r}: unknown part {t!r}')
    f = Form(**kw)
    if f.free and f.k < 3:
        raise ValueError('a scale-free pair has no shape number')
    if f.dmode == 'fit' and f.k < 3:
        raise ValueError("'fit' tests the first three points")
    if f.dmode == 'diff' and any(j < 1 or j >= f.k for j in f.dpts):
        raise ValueError("'diff' numbers are points 1 .. k-1 against point 0")
    if f.dmode == 'rel' and any(j < 0 or j >= f.k for j in f.dpts):
        raise ValueError("'rel' numbers are points 0 .. k-1")
    if f.key_dirs and f.dmode not in ('rel', 'diff'):
        raise ValueError("'key' needs 'rel' or 'diff' direction numbers")
    if f.n_geo < 1 and not f.key_dirs:
        raise ValueError('no number in the lookup key')
    if any(j < 0 or j >= 2 * f.k - 3 - (1 if f.free else 0) for j in f.drop):
        raise ValueError('drop: index out of the geometric descriptor')
    return f


# ---- tuple sets, orderings, numbers (numpy; map at build time, query once per query) ------------------------------
def _pairs(k):
    return np.array(list(combinations(range(k), 2)))


def tuple_sets(x: np.ndarray, anchors: np.ndarray, k: int, take: int, rnb: float, smin: float, smax: float,
               chunk: int = 1 << 15) -> np.ndarray:
    """Unordered sets (sorted ids, int32) of k points: each anchor with every k-1 of its ``take`` nearest, all within
    ``rnb`` of the anchor, span (largest distance) in [smin, smax] (the rule of ``blocktuples._anchor_pool``); a set
    made from several anchors is kept once. x (N, 2)."""
    from scipy.spatial import cKDTree
    from ..core.tuples import stable_random
    x = np.asarray(x, np.float64)[:, :2]
    n = len(x)
    nn = min(n - 1, take)
    if n < k or nn < k - 1 or not len(anchors):
        return np.zeros((0, k), np.int32)
    tree = cKDTree(x)
    combos = np.array(list(combinations(range(nn), k - 1)))
    ij = _pairs(k)
    out = []
    for s in range(0, len(anchors), chunk):
        a = np.asarray(anchors[s:s + chunk])
        d, near = tree.query(x[a], k=nn + 1)
        near, d = near[:, 1:], d[:, 1:]
        T = np.concatenate([np.broadcast_to(a[:, None, None], (len(a), len(combos), 1)), near[:, combos]],
                           -1).reshape(-1, k)
        ok = (d <= rnb)[:, combos].all(-1).reshape(-1)
        P = x[T]
        span = np.sqrt(((P[:, ij[:, 0]] - P[:, ij[:, 1]]) ** 2).sum(-1)).max(-1)
        ok &= (span >= smin) & (span <= smax)
        out.append(np.sort(T[ok], 1).astype(np.int32))
        del T, P, span, ok
    T = np.concatenate(out)
    del out
    _, first = np.unique(stable_random(T), return_index=True)
    return T[np.sort(first)]


def canonical(P: np.ndarray) -> np.ndarray:
    """The canonical order (T, k) of point sets P (T, k, 2), k >= 3: A, B the farthest pair (first such pair), A the
    end with the smaller sum of distances (a tie keeps the lower position), the others by their coordinate along AB."""
    T, k = P.shape[:2]
    D = np.sqrt(((P[:, :, None] - P[:, None]) ** 2).sum(-1))
    ij = _pairs(k)
    j = D[:, ij[:, 0], ij[:, 1]].argmax(1)
    a, b = ij[j, 0], ij[j, 1]
    rows = np.arange(T)
    S = D.sum(2)
    flip = S[rows, a] > S[rows, b]
    a, b = np.where(flip, b, a), np.where(flip, a, b)
    u = P[rows, b] - P[rows, a]
    u = u / np.maximum(np.hypot(u[:, 0], u[:, 1]), 1e-30)[:, None]
    key = ((P - P[rows, a][:, None]) * u[:, None]).sum(-1)
    key[rows, a] = -2e9
    key[rows, b] = -1e9
    return np.argsort(key, 1, kind='stable')


_PERMS = {k: np.array(list(permutations(range(k)))) for k in (3, 4, 5)}


def orderings(P: np.ndarray, slack: float):
    """Every ordering of the sets P (T, k, 2) that noise of ``slack`` can make canonical: AB within slack of the
    largest distance, the A rule within k x slack, consecutive others in along order within slack. Returns (tuple
    index (V,), permutation (V, k))."""
    T, k = P.shape[:2]
    perms = _PERMS[k]
    pp = P[:, perms]                                                   # (T, k!, k, 2)
    D = np.sqrt(((pp[..., :, None, :] - pp[..., None, :, :]) ** 2).sum(-1))
    good = D[..., 0, 1] >= D.max((-1, -2)) - slack - 1e-10
    S = D.sum(-1)
    good &= S[..., 0] <= S[..., 1] + k * slack + 1e-10
    a = pp[..., 0, :]
    u = pp[..., 1, :] - a
    u = u / np.maximum(np.hypot(u[..., 0], u[..., 1]), 1e-30)[..., None]
    along = ((pp - a[..., None, :]) * u[..., None, :]).sum(-1)
    for m in range(2, k - 1):
        good &= along[..., m] <= along[..., m + 1] + slack + 1e-10
    ti, oi = np.nonzero(good)
    return ti, perms[oi]


def geo_numbers(P: np.ndarray, free: bool):
    """Geometric numbers of ordered tuples P (V, k, 2) and |AB| (V,)."""
    a = P[:, 0]
    d = P[:, 1] - a
    L = np.hypot(d[:, 0], d[:, 1])
    Lc = np.maximum(L, 1e-30)
    ux, uy = d[:, 0] / Lc, d[:, 1] / Lc
    cols = [] if free else [L]
    for j in range(2, P.shape[1]):
        rx, ry = P[:, j, 0] - a[:, 0], P[:, j, 1] - a[:, 1]
        al, ac = rx * ux + ry * uy, -rx * uy + ry * ux
        cols += [al / Lc, ac / Lc] if free else [al, ac]
    return (np.stack(cols, -1) if cols else np.zeros((len(P), 0))), L


def dir_numbers(theta: np.ndarray, P: np.ndarray, form: Form) -> np.ndarray:
    """Direction numbers (V, n) in radians in [0, PERIOD) (NaN = no direction) of ordered tuples: theta (V, k) the
    directions of the ordered points, P (V, k, 2) their positions."""
    if form.dmode == 'rel':
        d = P[:, 1] - P[:, 0]
        phi = np.arctan2(d[:, 1], d[:, 0])
        return np.stack([np.mod(theta[:, j] - phi, PERIOD) for j in form.dpts], -1)
    if form.dmode == 'diff':
        return np.stack([np.mod(theta[:, j] - theta[:, 0], PERIOD) for j in form.dpts], -1)
    return np.zeros((len(P), 0))


def key_numbers(geo: np.ndarray, dn: np.ndarray, form: Form, radius: float) -> np.ndarray:
    """Lookup key: the kept geometric numbers, with ``key`` also the direction numbers scaled to metres (``dtol``
    = ``radius``)."""
    g = np.delete(geo, list(form.drop), axis=1) if form.drop else geo
    if not form.key_dirs:
        return g
    return np.concatenate([g, np.degrees(dn) * (radius / form.dtol)], 1)


# ---- query side ---------------------------------------------------------------------------------------------------
def query_side(xy: np.ndarray, qdir: np.ndarray | None, form: Form, cfg) -> dict:
    """Query tuples, orderings, numbers and probes of one query (host, numpy). xy (N, 2) metres."""
    t0 = time.perf_counter()
    k = form.k
    xy = np.asarray(xy, np.float64)[:, :2]
    n = len(xy)
    cap = int(form.qcap or cfg.query_cap)
    rnb = float(cfg.neighborhood_radius) if cfg.neighborhood_radius else 1e12
    smin = float(cfg.min_span) if cfg.min_span else 1e-9
    smax = float(cfg.max_span) if cfg.max_span else 1e12
    radius = float(form.radius or cfg.hash_radius)
    sets = tuple_sets(xy, np.arange(n), k, int(form.qtake or cfg.take), rnb, smin, smax)
    if len(sets):
        P = xy[sets]
        ij = _pairs(k)
        span = np.sqrt(((P[:, ij[:, 0]] - P[:, ij[:, 1]]) ** 2).sum(-1)).max(-1)
        sets = sets[np.argsort(-span, kind='stable')][:cap]
    if k == 2:
        ti = np.arange(len(sets))
        idx = sets.astype(np.int64)
    elif len(sets):
        ti, perm = orderings(xy[sets], float(cfg.order_slack))
        idx = np.take_along_axis(sets[ti].astype(np.int64), perm, 1)
    else:
        ti, idx = np.zeros(0, np.int64), np.zeros((0, k), np.int64)
    if len(idx) > MAX_ORDERINGS:                       # the 16-bit slot: the first orderings (largest spans) stay
        ti, idx = ti[:MAX_ORDERINGS], idx[:MAX_ORDERINGS]
    P = xy[idx]
    geo, L = geo_numbers(P, form.free)
    th = (np.asarray(qdir, np.float64)[idx] if qdir is not None else np.full(idx.shape, np.nan))
    dn = dir_numbers(th, P, form)
    valid = (L > 1e-6) & np.isfinite(geo).all(1)
    if form.key_dirs:                                  # a corner without direction has no key: the tuple is left out
        valid &= np.isfinite(dn).all(1)                # (after the cap: the other tuples are unchanged)
    ti, idx, geo, dn, L = ti[valid], idx[valid], geo[valid], dn[valid], L[valid]
    key = key_numbers(geo, dn, form, radius)
    po = np.arange(len(idx))
    if form.key_dirs and len(idx):                     # probes across the wrap of each direction number
        tol = math.radians(form.dtol)
        ng = key.shape[1] - dn.shape[1]
        shift = 90.0 * (radius / form.dtol)
        for j in range(dn.shape[1]):
            v = dn[po, j]
            ks, ps = [key], [po]
            for sgn, sel in ((+1.0, v <= tol), (-1.0, v >= PERIOD - tol)):
                if sel.any():
                    kk = key[sel].copy()
                    kk[:, ng + j] += sgn * shift
                    ks.append(kk)
                    ps.append(po[sel])
            key, po = np.concatenate(ks), np.concatenate(ps)
    rep = idx[:, [0, 1, 1]] if k == 2 else idx[:, :3]
    multi = bool(len(ti)) and bool((np.bincount(ti) > 1).any())
    return dict(sets=len(sets), ti=ti, idx=idx, rep=rep.astype(np.int32), geo=geo, dn=dn, key=key, probe_ord=po,
                multi=multi, ms=(time.perf_counter() - t0) * 1e3, n=n, qdir=qdir, L=L)


# ---- map side -----------------------------------------------------------------------------------------------------
def map_side(x: np.ndarray, mdir: np.ndarray | None, form: Form, cfg, own=None, ids=None, select: dict | None = None,
             log=None) -> dict:
    """Map tuples of one piece (host, numpy): x (N, 2) the piece landmarks, ``own`` (lo, hi) the box in which the first
    canonical point must lie (None: all), ``ids`` the global ids of the landmarks (the stop list's pseudo-random choice;
    None: local), ``select`` the stop list (``core.tuples.select_map_tuples``) on the lookup key."""
    from ..core.tuples import select_map_tuples
    t0 = time.perf_counter()
    k = form.k
    x = np.asarray(x, np.float64)[:, :2]
    rnb = float(cfg.neighborhood_radius) if cfg.neighborhood_radius else 1e12
    smin = float(cfg.min_span) if cfg.min_span else 1e-9
    smax = float(cfg.max_span) if cfg.max_span else 1e12
    radius = float(form.radius or cfg.hash_radius)
    if own is None:
        anchors = np.arange(len(x))
    else:
        grow = rnb + 1.0
        lo, hi = np.asarray(own[0], np.float64) - grow, np.asarray(own[1], np.float64) + grow
        anchors = np.flatnonzero((x[:, 0] >= lo[0]) & (x[:, 0] < hi[0]) & (x[:, 1] >= lo[1]) & (x[:, 1] < hi[1]))
    sets = tuple_sets(x, anchors, k, int(form.mtake or cfg.take), rnb, smin, smax)
    t1 = time.perf_counter()
    T, G, DN, LL = [], [], [], []
    for s in range(0, len(sets), 1 << 20):
        ss = sets[s:s + (1 << 20)].astype(np.int64)
        if k == 2:
            tt = ss
        else:
            tt = np.take_along_axis(ss, canonical(x[ss]), 1)
        if own is not None:
            f = x[tt[:, 0]]
            keep = (f[:, 0] >= own[0][0]) & (f[:, 0] < own[1][0]) & (f[:, 1] >= own[0][1]) & (f[:, 1] < own[1][1])
            tt = tt[keep]
        P = x[tt]
        geo, L = geo_numbers(P, form.free)
        th = np.asarray(mdir, np.float64)[tt] if mdir is not None else np.full(tt.shape, np.nan)
        dn = dir_numbers(th, P, form)
        ok = (L > 1e-6) & np.isfinite(geo).all(1)
        if form.key_dirs:                              # a corner without direction has no key: the tuple is left out
            ok &= np.isfinite(dn).all(1)               # (a NaN key broke the stop list and the grid of the piece)
        T.append(tt[ok].astype(np.int32))
        G.append(geo[ok].astype(np.float32))
        DN.append(dn[ok].astype(np.float32))
        LL.append(L[ok].astype(np.float32))
    T = np.concatenate(T) if T else np.zeros((0, k), np.int32)
    G = np.concatenate(G) if G else np.zeros((0, 2 * k - 3), np.float32)
    DN = np.concatenate(DN) if DN else np.zeros((0, form.n_dir if form.dmode != 'fit' else 0), np.float32)
    LL = np.concatenate(LL) if LL else np.zeros(0, np.float32)
    key = key_numbers(G.astype(np.float64), DN.astype(np.float64), form, radius)
    info = dict(sets=int(len(sets)), owned=int(len(T)), build_sets_s=t1 - t0)
    if select and len(T):
        gt = T if ids is None else np.asarray(ids)[T]
        rows, sel = select_map_tuples(gt, key, select, radius)
        T, G, DN, key, LL = T[rows], G[rows], DN[rows], key[rows], LL[rows]
        info['select'] = dict(limit=sel.get('limit'), removed_share=sel.get('removed_share'))
    if k == 2 and len(T):                              # pairs: both orderings, numbers of the reversed one recomputed
        T = np.concatenate([T, T[:, ::-1]])
        P = x[T.astype(np.int64)]
        geo, _ = geo_numbers(P, form.free)
        th = np.asarray(mdir, np.float64)[T] if mdir is not None else np.full(T.shape, np.nan)
        G = geo.astype(np.float32)
        LL = np.hypot(*(P[:, 1] - P[:, 0]).T).astype(np.float32)
        DN = dir_numbers(th, P, form).astype(np.float32)
        key = key_numbers(G.astype(np.float64), DN.astype(np.float64), form, radius)
    rep = T[:, [0, 1, 1]] if k == 2 else T[:, :3]
    info.update(rows=int(len(T)), build_s=time.perf_counter() - t0)
    if log:
        log(f'k-tuples {form}: {info}')
    return dict(T=T, geo=G, dn=DN, key=key, rep=np.ascontiguousarray(rep, np.int32), info=info, L=LL)


# ---- GPU: the front of pieces.run_piece ---------------------------------------------------------------------------
class KGrid:
    """The ``grid`` of the backend as ``run_piece`` and the engine stages read it: ``tup`` (the first three points of
    every map tuple in layout order, plain form of ``cuda/tup.cuh``) and ``candidates`` (lookup, exact test, slots,
    distinct pairs)."""

    def __init__(self, be, key: np.ndarray, rep: np.ndarray, mgeo: np.ndarray, mdn: np.ndarray, form: Form,
                 radius: float, chunk: int = 128, mL: np.ndarray | None = None):
        import torch
        from ..gpu.lookup_inplace import InplaceGrid
        self.be, self.form, self.radius = be, form, float(radius)
        # the in-place lookup is compiled for 4 to 6 numbers: shorter keys get zero columns (same distances), longer
        # ones are looked up on their first 6 numbers and tested exactly after (a coarser lookup, same candidates)
        self.lk = min(key.shape[1], 6)
        self.pad = max(0, 4 - self.lk)
        nd_key = max(0, self.lk - form.n_geo) if form.key_dirs else 0
        self.r_lookup = self.radius * math.sqrt(1 + nd_key)     # covers the geometric ball and the direction box
        self.ig = InplaceGrid(self.lookup_cols(np.asarray(key, np.float64)), self.r_lookup, tuples=rep, fmt='f32',
                              keep_layout=True)
        lay = self.ig.layout
        self.tup = self.ig.tup
        dev = 'cuda'
        self.exact_geo = form.key_dirs or form.n_geo > self.lk
        self.mgeo = torch.as_tensor(mgeo[lay], dtype=torch.float32, device=dev).contiguous() if self.exact_geo else None
        self.mdn = torch.as_tensor(mdn[lay], dtype=torch.float32, device=dev).contiguous() \
            if form.dmode in ('rel', 'diff') and mdn.shape[1] else None
        self.chunk = int(chunk)
        self.M = len(key)
        # scale-free forms: |AB| of every map tuple (the scale of a candidate and the test of the scale range)
        self.mL = torch.as_tensor(mL[lay], dtype=torch.float32, device=dev).contiguous() \
            if form.free and mL is not None else None

    def lookup_cols(self, key):
        """The numbers of the lookup: the first ``lk`` of the key, zero columns up to 4 (numpy or torch)."""
        k = key[:, :self.lk]
        if not self.pad:
            return k
        if isinstance(k, np.ndarray):
            return np.concatenate([k, np.zeros((len(k), self.pad))], 1)
        import torch
        return torch.cat([k, torch.zeros((len(k), self.pad), dtype=k.dtype, device=k.device)], 1).contiguous()

    def nbytes(self) -> int:
        b = sum(self.ig.nbytes().values()) + int(self.ig.store.nbytes)
        for t in (self.mgeo, self.mdn):
            if t is not None:
                b += t.numel() * t.element_size()
        return int(b)

    def candidates(self, h, good, cap=None, nper: int = 0, sub=None, q_off: int = 0, r_off: int = 0, ti_off: int = 0):
        """Candidate keys (slot << 32 | layout row) of the current query (``be.q``) and the number of enumerated
        pairs (lookup output). ``cap`` and ``nper`` (twin masks of the triples) are not used. One vote of several forms
        (``KBackendMulti``): ``sub`` holds the query arrays of this form, ``q_off`` / ``r_off`` / ``ti_off`` are the
        offsets of its orderings, map rows and query tuples in the joined tables."""
        import torch
        from ..gpu import kernels_scale as KS
        main, form = self.be, self.form
        be = sub if sub is not None else main
        dev = h.device
        tol = math.radians(form.dtol)
        P = len(h)
        parts, n_all, n_lookup = [], 0, 0
        for s in range(0, P, self.chunk):
            c, nn = self.ig.candidates(h[s:s + self.chunk], good[s:s + self.chunk], None, nper=0)
            n_all += int(nn)
            if not len(c):
                continue
            probe = (c >> 32) + s
            row = c & 0xffffffff
            del c
            o = be.po[probe]
            ok = torch.ones(len(row), dtype=torch.bool, device=dev)
            if self.mgeo is not None:                  # exact geometric test (the key holds the directions too)
                d = be.qgeo[o] - self.mgeo[row]
                ok &= (d * d).sum(1) <= np.float32(self.radius * self.radius)
                del d
            if self.mL is not None and be.srange is not None:   # scale-free: the scale of the candidate in the range
                ls = torch.log(self.mL[row] / be.qL[o])
                ok &= (ls >= be.srange[0]) & (ls <= be.srange[1])
                del ls
            if self.mdn is not None:                   # the direction numbers, circular, NaN passes
                d = torch.remainder(be.qdn[o] - self.mdn[row], PERIOD)
                d = torch.minimum(d, PERIOD - d)
                ok &= (torch.isnan(d) | (d <= tol)).all(1)
                del d
            c = (6 * (o[ok] + q_off)) << 32 | (row[ok] + r_off)
            del probe, row, o, ok
            n_lookup += len(c)
            if form.dmode == 'fit' and len(c):         # the engine's test of the triples (first three points), per chunk
                c = KS.dir_filter(c, main.pool_t, main.x_t, main.grid.tup, main.xm, main.qdir, main.mdir, PERIOD, tol)
            parts.append(c)
            del c
        cand = torch.cat(parts) if parts else torch.zeros(0, dtype=torch.int64, device=dev)
        del parts
        if be.q['multi'] and len(cand):                # one candidate per (query tuple, map tuple, bin of grid 0)
            from . import pieces as PC
            k0, _, _ = PC.cand_keys(main, cand, main.pool_t, main.x_t)
            qt = be.qti[(cand >> 32) // 6 - q_off] + ti_off
            key1 = qt * main.T + (cand & 0xffffffff)
            o = torch.sort(k0, stable=True).indices
            o = o[torch.sort(key1[o], stable=True).indices]
            a, b = key1[o], k0[o]
            dup = torch.zeros(len(o), dtype=torch.bool, device=dev)
            dup[1:] = (a[1:] == a[:-1]) & (b[1:] == b[:-1])
            keep = torch.ones(len(o), dtype=torch.bool, device=dev)
            keep[o[dup]] = False
            cand = cand[keep]
            del k0, qt, key1, o, a, b, dup, keep
        be.last = dict(n_all=n_all, n_test=n_lookup, n_voting=int(len(cand)), probes=int(P))
        return cand.contiguous(), n_all


class KBackend:
    """The attributes of ``gpu/backend_tri.TripleBackend`` that ``pieces.run_piece`` and its stages read, with the
    k-tuple front (``pool``, ``descriptors``, ``grid.candidates``). ``q`` = ``query_side`` of the current query (set
    by the caller before ``run_piece``)."""

    def __init__(self, x: np.ndarray, ms: dict, form: Form, cfg, mdir: np.ndarray | None):
        import torch
        from ..gpu import kernels as K
        from ..gpu.tri_config import check_config
        from .pieces import lift
        self.cfg, self.opt, self.form = cfg, check_config(cfg), form
        xm = lift(x)
        K.check_key_limits(n_map=len(xm))
        self.xm = torch.as_tensor(xm, device='cuda').contiguous()
        self.T = len(ms['T'])
        radius = float(form.radius or cfg.hash_radius)
        self.grid = KGrid(self, ms['key'], ms['rep'], ms['key'][:, :form.n_geo], ms['dn'], form, radius,
                          mL=ms.get('L'))
        self.srange = None                     # scale-free forms: (lo, hi) of log(scale) of a candidate (the prior)
        self.objects = K.count_grid(xm, cfg.count_radius, self.xm)
        self.radii = torch.as_tensor(np.asarray(cfg.pool_radii, np.float64), device='cuda')
        self.n_ang = int(round(2 * math.pi / math.radians(cfg.vote_angle_deg)))
        self.ang_step = 2 * math.pi / self.n_ang
        self.member_cap = 2048
        self.mdir = torch.as_tensor(np.asarray(mdir, np.float32), device='cuda').contiguous() \
            if mdir is not None else None
        self.q, self.last, self.qdir = None, {}, None
        self.akey = None                       # the attribute key of the agent "key" (pieces.run_piece): not used here

    def set_query(self, q: dict) -> None:
        self.q = q

    def upload(self, x_np: np.ndarray):
        import torch
        return torch.as_tensor(np.asarray(x_np, np.float64), device='cuda').contiguous()

    def pool(self, x):
        import torch
        q = self.q
        self.x_t = x
        self.pool_t = torch.as_tensor(q['rep'].reshape(-1), dtype=torch.int32, device=x.device).contiguous()
        g = np.delete(q['geo'], list(self.form.drop), axis=1) if self.form.drop else q['geo']
        self.qgeo = torch.as_tensor(g, dtype=torch.float32, device=x.device)
        self.qdn = torch.as_tensor(q['dn'], dtype=torch.float32, device=x.device)
        self.po = torch.as_tensor(q['probe_ord'], dtype=torch.int64, device=x.device)
        self.qti = torch.as_tensor(q['ti'], dtype=torch.int64, device=x.device)
        self.qL = torch.as_tensor(q['L'], dtype=torch.float32, device=x.device)
        if q.get('qdir') is not None:
            self.qdir = torch.as_tensor(np.asarray(q['qdir'], np.float32), device=x.device).contiguous()
        self.last = dict(n_all=0, n_test=0, n_voting=0, probes=0)
        return self.pool_t, torch.tensor([len(q['rep'])], dtype=torch.int32, device=x.device)

    def descriptors(self, x, pool, ntup):
        import torch
        h = self.grid.lookup_cols(torch.as_tensor(self.q['key'], dtype=torch.float64, device=x.device)).contiguous()
        return h, torch.ones(len(h), dtype=torch.uint8, device=x.device)


def _piece_base():
    from .pieces import PieceEngine
    return PieceEngine


class KPiece(_piece_base()):
    """``pieces.PieceEngine`` with the k-tuple front: the map tuples of the piece are built at load (host), the
    backend is ``KBackend``; the count set, chance table, regroup cells and direction count are those of the piece
    engine. The triple direction test of the piece engine is off (``dir_filter`` = 0): the form's test replaces it."""

    def __init__(self, x: np.ndarray, mdir: np.ndarray | None, form: Form, cfg, select: dict | None = None,
                 own=None, ids=None, count_x: np.ndarray | None = None, count_dir: np.ndarray | None = None,
                 chance: bool = True, log=None, ms: dict | None = None):
        import torch
        from ..core.decision import chance_table
        from .pieces import GpuCount, lift
        t0 = time.perf_counter()
        self.cfg, self.form = cfg, form
        multi = isinstance(form, (list, tuple))        # one vote of several forms
        if ms is None:                                 # ``ms``: the map side built beforehand (prefetch)
            ms = [map_side(x, mdir, f, cfg, own=own, ids=ids, select=select, log=log) for f in form] if multi else \
                map_side(x, mdir, form, cfg, own=own, ids=ids, select=select, log=log)
        if multi:
            self.info = dict(build_s=sum(m['info']['build_s'] for m in ms), forms=[m['info'] for m in ms])
            self.select = [m['info'].get('select') for m in ms]
            self.n_tuples = int(sum(len(m['T']) for m in ms))
        else:
            self.info = ms['info']
            self.select = ms['info'].get('select')
            self.n_tuples = len(ms['T'])
        self.gid = ids
        self.xm = lift(x)
        t1 = time.perf_counter()
        self.backend = KBackendMulti(x, ms, list(form), cfg, mdir) if multi else KBackend(x, ms, form, cfg, mdir)
        self.map_bytes = int(self.backend.grid.nbytes() + self.xm.nbytes)
        del ms
        self.count_set = count_x is not None
        cx = lift(count_x) if self.count_set else self.xm
        self.chance = chance_table(cx, float(cfg.count_radius)) if chance else None
        self.fcell = 20.0
        self.flo = self.xm[:, :2].min(0) - 1.0
        ij = np.floor((self.xm[:, :2] - self.flo) / self.fcell).astype(np.int64)
        self.fn = ij.max(0) + 1
        self.objcell = torch.as_tensor((ij[:, 0] * self.fn[1] + ij[:, 1]).astype(np.int32), device='cuda')
        ex = cfg.extra
        self.dir_period = math.radians(float(ex.get('dir_period_deg', 180.0)))
        if abs(self.dir_period - PERIOD) > 1e-9:
            raise ValueError('k-tuples: the directions are modulo 90 deg (dir_period_deg = 90)')
        self.dir_filter = 0.0
        self.dir_count = float(ex.get('dir_count_deg', 0.0) or 0.0)
        if self.count_set:
            self.counter = GpuCount(cx, count_dir, float(cfg.count_radius), self.dir_period)
        else:
            self.counter = GpuCount(self.xm, mdir, float(cfg.count_radius), self.dir_period) \
                if self.dir_count > 0 else None
        torch.cuda.empty_cache()                       # the temporaries of the layout build back to the card
        self.gpu_s = time.perf_counter() - t1
        self.load_s = time.perf_counter() - t0


# ---- unknown scale: the vote with a scale axis ----------------------------------------------------------------------
def similarity_2d(q: np.ndarray, m: np.ndarray, w: np.ndarray):
    """Weighted 2D similarity fits m ~ s R q + t of many groups at once: q, m (G, n, 2), w (G, n) 0/1. Returns
    (s, theta, t (G, 2), ok) with ok = at least 3 pairs and a spread."""
    n = w.sum(1)
    nn = np.maximum(n, 1)[:, None]
    mq = (w[..., None] * q).sum(1) / nn
    mm = (w[..., None] * m).sum(1) / nn
    qc, mc = q - mq[:, None], m - mm[:, None]
    a = (w * (qc[..., 0] * mc[..., 0] + qc[..., 1] * mc[..., 1])).sum(1)
    b = (w * (qc[..., 0] * mc[..., 1] - qc[..., 1] * mc[..., 0])).sum(1)
    vq = (w * (qc ** 2).sum(-1)).sum(1)
    th = np.arctan2(b, a)
    s = np.hypot(a, b) / np.maximum(vq, 1e-30)
    c, sn = np.cos(th), np.sin(th)
    t = mm - s[:, None] * np.stack([c * mq[:, 0] - sn * mq[:, 1], sn * mq[:, 0] + c * mq[:, 1]], -1)
    ok = (n >= 3) & (vq > 1e-6) & np.isfinite(s)
    return s, th, t, ok


def run_piece_scale(pe, x_np: np.ndarray, B: int, order: str = 'stable', prefixes=(8, 32, 128, 512), truth=None,
                    qdir=None, n_running: int = 32, count_q=None, batch: int = 64, srange=(0.5, 2.0),
                    width: float = 0.1) -> dict:
    """``pieces.run_piece`` for a scale-free form (the query scale is not given; the prior range ``srange`` of the
    scale is). The scale of a candidate is |AB| map / |AB| query; the vote has a scale axis of slices of ``width`` in
    log scale with a stride of width / 2 (each candidate in the two nearest slices, as the two vote grids): in slice j
    the query is scaled by its centre s_j and the candidates of the slice are fitted, voted, chosen and verified by the
    unchanged stages; the B bins with the most votes over all slices are chosen (the lattice rule inside a slice;
    no suppression across slices). Each verified group gets a 2D similarity fitted on its matches (scale, heading,
    translation) and is counted there (direction test, count set). ``truth`` = (R (2, 2), t (2,), s): oracle numbers
    only. Extra output: g_scale (fitted scale of every group)."""
    import torch
    from ..core.decision import NFA_SHIFTS, chance_at
    from ..gpu import kernels_scale as KS
    from . import pieces as PC
    be = pe.backend
    cfg, opt = be.cfg, be.opt
    N = len(x_np)
    out = dict(n=N, candidates=0, fits=0, bins=0, chosen=0, ms=0.0, ms_vote=0.0, ms_choose=0.0, ms_verify=0.0,
               gpu_peak=0.0, g_count=np.zeros(0, np.int64), g_votes=np.zeros(0, np.int64), g_pairs=np.zeros(0, np.int64),
               g_t=np.zeros((0, 3)), g_head=np.zeros(0), g_bvotes=np.zeros(0, np.int64), g_key=np.zeros(0, np.int64),
               top=np.full(len(prefixes), -1), top_p=np.full(len(prefixes), np.nan),
               top_shc=np.zeros((len(prefixes), len(NFA_SHIFTS)), np.int64),
               votes_true=0, n_more=-1, rank_chosen=-1, oc_pairs=-1, oc_count=-1, oc_t=np.full(3, np.nan),
               oc_head=np.nan, count_at_true=-1, n_members_list=0, n_regroup_list=0, candidates_dir=-1,
               g_count_geo=np.zeros(0, np.int64), rt_idx=np.full(n_running, -1), rt_p=np.full(n_running, np.nan),
               rt_shc=np.zeros((n_running, len(NFA_SHIFTS)), np.int64), g_scale=np.zeros(0), slices=0)
    if N < max(int(opt['min_landmarks']), 4) or be.T == 0:
        return out
    lo_s, hi_s = math.log(srange[0]), math.log(srange[1])
    half = width / 2
    be.srange = (lo_s - half, hi_s + half)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    x = be.upload(np.asarray(x_np, np.float64))
    pool, ntup = be.pool(x)
    h, good = be.descriptors(x, pool, ntup)
    cand, n_all = be.grid.candidates(h, good, None)
    del h, good
    out['candidates'], out['candidates_dir'] = int(n_all), int(len(cand))
    qd = torch.as_tensor(np.asarray(qdir, np.float64), device=x.device) if qdir is not None else None
    tol = math.radians(pe.dir_count) if pe.dir_count > 0 else None
    xcnt, qcnt = x, qd
    if pe.count_set:
        xcnt = torch.as_tensor(PC.lift(count_q[0]), device=x.device)
        qcnt = torch.as_tensor(np.asarray(count_q[1], np.float64), device=x.device)
    if not len(cand):
        out['ms'] = (time.perf_counter() - t0) * 1e3
        return out
    slot = (cand >> 32) & 0xffff
    u = torch.log(be.grid.mL[cand & 0xffffffff].double() / be.qL[slot // 6].double()) / half
    j0 = torch.floor(u).long()
    del u, slot
    jlo, jhi = math.floor(lo_s / half) - 1, math.ceil(hi_s / half) + 1
    nfits = torch.zeros(1, dtype=torch.int64, device=x.device)
    inv_cell, inv_ang = 1.0 / float(cfg.vote_cell), 1.0 / be.ang_step
    S, U0, V0, U1, V1 = [], [], [], [], []
    for j in range(jlo, jhi + 1):
        sel = (j0 == j) | (j0 + 1 == j)
        if not bool(sel.any()):
            continue
        C = cand[sel].contiguous()
        sj = math.exp(j * half)
        xj = (x * sj).contiguous()
        ok = torch.empty(len(C), dtype=torch.int32, device=x.device)
        (ub0, v0), (ub1, v1) = [KS.grid_votes(C, ok, nfits, g, g == 1, pool, xj, be.grid.tup, be.xm,
                                              float(cfg.fit_radius), inv_cell, inv_ang, be.n_ang) for g in (0, 1)]
        jj = len(S)
        tag = (3 * jj) << 6
        S.append(dict(C=C, ok=ok, x=xj, s=sj, j=j))
        U0.append(ub0 + tag)
        V0.append(v0)
        U1.append(ub1 + tag)
        V1.append(v1)
    del j0
    out['fits'] = int(nfits.item())
    out['slices'] = len(S)
    ub0, v0, ub1, v1 = (torch.cat(a) for a in (U0, V0, U1, V1))
    del U0, V0, U1, V1
    out['bins'] = len(ub0) + len(ub1)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    out['ms_vote'] = (t1 - t0) * 1e3
    if not len(ub0):
        out['ms'] = (t1 - t0) * 1e3
        return out
    cell, ang = float(cfg.vote_cell), be.ang_step
    gkey, gv = PC.choose_lattice(ub0, v0, ub1, v1, B, be.n_ang, order)
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    out['ms_choose'] = (t2 - t1) * 1e3
    G = len(gkey)
    kzf = (((gkey & ~(1 << 62)) >> 6) & 4095) - 2048
    gjj = torch.round(kzf.double() / 3).long()
    gk = gkey - ((3 * gjj) << 6)
    gjj_np = gjj.cpu().numpy()
    go = np.zeros((G, 27))
    vts = np.zeros(G, np.int64)
    mts = np.zeros((G, N, 2), np.int64)
    gs_slice = np.zeros(G)
    nm = nr = 0
    for jj in np.unique(gjj_np):
        Sj = S[int(jj)]
        idx = np.flatnonzero(gjj_np == jj)
        k0, k1, m0 = PC.cand_keys(be, Sj['C'], pool, Sj['x'])
        gsrt = torch.sort(gk[torch.as_tensor(idx, device=x.device)]).values
        mem = torch.nonzero(PC._member(k0, gsrt) | PC._member(k1, gsrt))[:, 0]
        cid = pe.objcell[m0.long()]
        del k0, k1, m0
        D = float(np.sqrt((np.asarray(x_np, np.float64) ** 2).sum(1)).max()) * Sj['s'] + float(opt['regroup']) + 1e-6
        for b0 in range(0, len(idx), batch):
            ib = idx[b0:b0 + batch]
            o, v, mt, (a_, b_) = PC._verify(pe, Sj['x'], pool, Sj['C'], Sj['ok'],
                                           gk[torch.as_tensor(ib, device=x.device)].contiguous(), N, mem, cid, D)
            go[ib], vts[ib] = o, v
            mts[ib] = mt.cpu().numpy()
            gs_slice[ib] = Sj['s']
            nm, nr = nm + a_, nr + b_
        del mem, cid
    t3 = time.perf_counter()
    out['ms_verify'] = (t3 - t2) * 1e3
    out['n_members_list'], out['n_regroup_list'] = nm, nr
    # the similarity of every group on its matches (unscaled query, map), then the count there
    nmatch = go[:, 2].astype(np.int64)
    w = (np.arange(N)[None, :] < nmatch[:, None]).astype(np.float64)
    qi = np.where(w > 0, mts[..., 0], 0)
    mi = np.where(w > 0, mts[..., 1], 0)
    xq2 = np.asarray(x_np, np.float64)[:, :2]
    xm2 = pe.xm[:, :2]
    s, th, tt, okf = similarity_2d(xq2[qi], xm2[mi], w)
    Rf = go[:, 15:24].reshape(-1, 3, 3)
    th = np.where(okf, th, np.arctan2(Rf[:, 1, 0], Rf[:, 0, 0]))
    s = np.where(okf, s, gs_slice)
    tt = np.where(okf[:, None], tt, go[:, 24:26])
    R3 = np.zeros((G, 3, 3))
    R3[:, 0, 0], R3[:, 0, 1], R3[:, 1, 0], R3[:, 1, 1] = s * np.cos(th), -s * np.sin(th), s * np.sin(th), s * np.cos(th)
    R3[:, 2, 2] = 1.0
    t3v = np.c_[tt, np.zeros(G)]
    cnt_geo = go[:, 1].astype(np.int64)
    cnt = pe.counter.count(R3, t3v, xcnt, qcnt, tol).astype(np.int64) if G else np.zeros(0, np.int64)
    pfac = min(1.0, 2 * tol / pe.dir_period) if tol is not None else 1.0
    out.update(chosen=G, g_count=cnt, g_votes=vts, g_pairs=go[:, 0].astype(np.int64), g_t=t3v,
               g_head=th, g_bvotes=gv.cpu().numpy(), g_key=gkey.cpu().numpy(), g_count_geo=cnt_geo, g_scale=s)

    def local_term(top):
        if not (bool(opt.get('nfa_local', False)) and cnt[top] > 0):
            return np.zeros(len(NFA_SHIFTS), np.int64)
        Rp = np.repeat(R3[top][None], len(NFA_SHIFTS), 0)
        tp = t3v[top][None] + np.c_[NFA_SHIFTS, np.zeros(len(NFA_SHIFTS))]
        return pe.counter.count(Rp, tp, xcnt, qcnt, tol)

    for k, b in enumerate(prefixes):
        m = min(b, G)
        if not m:
            continue
        top = int(np.lexsort((-vts[:m], -cnt[:m]))[0])
        out['top'][k] = top
        out['top_p'][k] = chance_at(pe.chance, t3v[top]) * pfac if pe.chance is not None else np.nan
        out['top_shc'][k] = local_term(top)
    r = 0
    best = None
    for gi in range(G):
        if best is None or cnt[gi] > cnt[best] or (cnt[gi] == cnt[best] and vts[gi] > vts[best]):
            best = gi
            if r < n_running:
                out['rt_idx'][r] = gi
                out['rt_p'][r] = chance_at(pe.chance, t3v[gi]) * pfac if pe.chance is not None else np.nan
                kk = [j for j, b in enumerate(prefixes) if out['top'][j] == gi]
                out['rt_shc'][r] = out['top_shc'][kk[0]] if kk else local_term(gi)
            r += 1
    out['ms'] = (time.perf_counter() - t0) * 1e3
    out['gpu_peak'] = torch.cuda.max_memory_allocated() / 2 ** 20
    if truth is not None:                              # ---- oracle numbers (evaluation only)
        Rt, tt_, st = truth
        ht = float(math.atan2(Rt[1, 0], Rt[0, 0]))
        lst = math.log(st)
        near_s = [jj for jj, Sj in enumerate(S) if abs(Sj['j'] * half - lst) <= half + 1e-12]
        bestv = 0
        for ub, v in ((ub0, v0), (ub1, v1)):
            kz = (((ub & ~(1 << 62)) >> 6) & 4095) - 2048
            ujj = torch.round(kz.double() / 3).long()
            sel = torch.zeros(len(ub), dtype=torch.bool, device=ub.device)
            for jj in near_s:
                sel |= ujj == jj
            if bool(sel.any()):
                c = PC.bin_centres(ub[sel] - ((3 * ujj[sel]) << 6), cell, ang)
                nrr = PC.near_truth(c, tt_, ht, cell, ang)
                if bool(nrr.any()):
                    bestv = max(bestv, int(v[sel][nrr].max().item()))
        out['votes_true'] = bestv
        if bestv > 0:
            out['n_more'] = int((v0 > bestv).sum().item() + (v1 > bestv).sum().item())
            c = PC.bin_centres(gk, cell, ang)
            nrr = PC.near_truth(c, tt_, ht, cell, ang) & torch.as_tensor(np.isin(gjj_np, near_s), device=c.device)
            if bool(nrr.any()):
                out['rank_chosen'] = int(torch.nonzero(nrr)[0, 0].item())
        R3t = np.eye(3)
        R3t[:2, :2] = st * np.asarray(Rt)
        out['count_at_true'] = int(pe.counter.count(R3t[None], np.r_[tt_, 0.0][None], xcnt, qcnt, tol)[0])
    del cand, ub0, v0, ub1, v1, pool, x, S
    return out


# ---- one vote of several forms (lead's request of 2026-11-25 01:15) ---------------------------------------------
class KMultiGrid:
    """The joined ``grid`` of several forms: ``tup`` = the first three points of the map tuples of every form, one
    after the other (each form in its layout order), and ``candidates`` = the candidates of every form with the
    offsets of its orderings and rows. All candidates then vote into the same bins of the piece."""

    def __init__(self, be, grids):
        import torch
        from ..gpu.kernels import i32
        self.be, self.grids = be, grids
        self.r_off = [0]
        for g in grids[:-1]:
            self.r_off.append(self.r_off[-1] + g.M)
        self.mtup = torch.cat([g.ig.mtup for g in grids]).contiguous()
        self.tup = (self.mtup, None, None, None, None, i32(0))
        self.M = int(sum(g.M for g in grids))

    def nbytes(self) -> int:
        return int(sum(g.nbytes() for g in self.grids) + self.mtup.numel() * 4)

    def candidates(self, h, good, cap=None, nper: int = 0):
        import torch
        be = self.be
        parts, n_all, last = [], 0, dict(n_all=0, n_test=0, n_voting=0, probes=0, per_form=[])
        for i, (g, sub) in enumerate(zip(self.grids, be.subs)):
            hi = g.lookup_cols(torch.as_tensor(sub.q['key'], dtype=torch.float64, device=h.device)).contiguous()
            c, nn = g.candidates(hi, torch.ones(len(hi), dtype=torch.uint8, device=h.device), None, sub=sub,
                                 q_off=be.q_off[i], r_off=self.r_off[i], ti_off=be.ti_off[i])
            n_all += int(nn)
            parts.append(c)
            for k in ('n_all', 'n_test', 'n_voting', 'probes'):
                last[k] += sub.last[k]
            last['per_form'].append(int(sub.last['n_voting']))
        be.last = last
        return torch.cat(parts).contiguous(), n_all


class KBackendMulti(KBackend):
    """``KBackend`` of several forms with one vote (``KMultiGrid``). ``set_query`` takes the list of the forms'
    ``query_side`` results; the joined query pool holds the first three points of every ordering of every form."""

    def __init__(self, x: np.ndarray, mss: list, forms: list, cfg, mdir: np.ndarray | None):
        import torch
        from types import SimpleNamespace
        from ..gpu import kernels as K
        from ..gpu.tri_config import check_config
        from .pieces import lift
        self.cfg, self.opt, self.forms, self.form = cfg, check_config(cfg), forms, forms[0]
        xm = lift(x)
        K.check_key_limits(n_map=len(xm))
        self.xm = torch.as_tensor(xm, device='cuda').contiguous()
        grids = []
        for ms, f in zip(mss, forms):
            if f.free:
                raise ValueError('one vote of several forms: known scale only')
            grids.append(KGrid(self, ms['key'], ms['rep'], ms['key'][:, :f.n_geo], ms['dn'], f,
                               float(f.radius or cfg.hash_radius), mL=ms.get('L')))
            grids[-1].be = self                        # dir_filter and the distinct-pair rule read the joined tables
        self.grid = KMultiGrid(self, grids)
        self.T = self.grid.M
        self.objects = K.count_grid(xm, cfg.count_radius, self.xm)
        self.radii = torch.as_tensor(np.asarray(cfg.pool_radii, np.float64), device='cuda')
        self.n_ang = int(round(2 * math.pi / math.radians(cfg.vote_angle_deg)))
        self.ang_step = 2 * math.pi / self.n_ang
        self.member_cap = 2048
        self.mdir = torch.as_tensor(np.asarray(mdir, np.float32), device='cuda').contiguous() \
            if mdir is not None else None
        self.srange, self.last, self.qdir, self.qs = None, {}, None, None
        self.akey = None
        self.subs = [SimpleNamespace(srange=None, last={}) for _ in forms]

    def set_query(self, qs: list) -> None:
        self.qs = qs
        self.q = qs[0]

    def pool(self, x):
        import torch
        self.x_t = x
        self.q_off, self.ti_off = [0], [0]
        for q in self.qs[:-1]:
            self.q_off.append(self.q_off[-1] + len(q['rep']))
            self.ti_off.append(self.ti_off[-1] + (int(q['ti'].max()) + 1 if len(q['ti']) else 0))
        if self.q_off[-1] + len(self.qs[-1]['rep']) > MAX_ORDERINGS:
            raise ValueError('one vote: more query orderings than the 16-bit slot holds')
        rep = np.concatenate([q['rep'] for q in self.qs])
        self.pool_t = torch.as_tensor(rep.reshape(-1), dtype=torch.int32, device=x.device).contiguous()
        if self.qs[0].get('qdir') is not None:
            self.qdir = torch.as_tensor(np.asarray(self.qs[0]['qdir'], np.float32), device=x.device).contiguous()
        for q, f, sub in zip(self.qs, self.forms, self.subs):
            g = np.delete(q['geo'], list(f.drop), axis=1) if f.drop else q['geo']
            sub.q = q
            sub.qgeo = torch.as_tensor(g, dtype=torch.float32, device=x.device)
            sub.qdn = torch.as_tensor(q['dn'], dtype=torch.float32, device=x.device)
            sub.po = torch.as_tensor(q['probe_ord'], dtype=torch.int64, device=x.device)
            sub.qti = torch.as_tensor(q['ti'], dtype=torch.int64, device=x.device)
            sub.qL = torch.as_tensor(q['L'], dtype=torch.float32, device=x.device)
            sub.last = dict(n_all=0, n_test=0, n_voting=0, probes=0)
        self.last = dict(n_all=0, n_test=0, n_voting=0, probes=0)
        return self.pool_t, torch.tensor([len(rep)], dtype=torch.int32, device=x.device)

    def descriptors(self, x, pool, ntup):
        import torch
        return (torch.zeros((1, 4), dtype=torch.float64, device=x.device),
                torch.ones(1, dtype=torch.uint8, device=x.device))
