"""Hash levels in the satellite demo (brief "levels", docs/sat_levels.md; 2026-11-24, exploratory, off by default).

Level 2 runs the engine of one piece (``aerial/pieces.PieceEngine``, the stages of ``gpu/backend_tri.run_compact``)
on OBJECTS instead of corners: an object is a level-1 triple (rule of ``core/levels.py``), its position the centroid
of its three corners. The level-2 triples are the engine's triples over the centroids (each object with every pair
of its ``take`` nearest objects, neighbourhood radius and span limits); their key is the 5-number descriptor of the
three centroids. After the lookup the three object pairs of every candidate must agree in their level-1 attributes:

- orientation (the line of the longest side, modulo 180 deg) under the heading of the candidate's fit: the
  direction test of the features work (``s2_dir``) with period 180 deg;
- shape (the three sorted side lengths): Euclidean distance at most ``shape_tol`` for each of the three pairs.

The surviving candidates are fitted and voted on the centroids; the chosen bins are verified (members, pooled fit,
regroup, final fit) on the centroids; the count of a group is the count of the CORNERS (the dense count set with the
direction test, ``pieces.GpuCount``) at its pooled pose, as in the reference. Output: the per-query arrays of
``pieces.run_piece``, so ``scripts/aerial/pc_eval.py`` evaluates level 2 unchanged.
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np

from ..core import levels as LV
from . import pieces as PC

LEVEL_DEFAULTS = dict(rule='compact2', take=8, radius=100.0, min_span=10.0, max_span=150.0, min_dist=0.0,
                      key_tol=2.0, shape_tol=2.5, orient_deg=15.0, fit_radius=3.0, cap=1024, key_z=0.0, chunk=1024,
                      form='triples')
# key_z > 0: the height of an object's point in the lookup is key_z times its longest side, so the 5-number key of
# the three centroids holds two differences of that attribute (z_B - z_A, z_C - z_A); the neighbours, spans and the
# canonical order stay horizontal. 0: the centroids at height 0 (a 3-number key)


def level_config(cfg, lv: dict):
    """The engine configuration of level 2: the level-1 one with the level-2 rule and tolerances."""
    c = copy.deepcopy(cfg)
    c.take = min(int(lv['take']), 8)
    c.neighborhood_radius = float(lv['radius'])
    c.min_span, c.max_span = float(lv['min_span']), float(lv['max_span'])
    c.hash_radius = float(lv['key_tol'])
    c.fit_radius = float(lv['fit_radius'])
    c.query_cap = int(lv['cap'])
    c.extra = {**c.extra, 'max_candidates': 0, 'dir_period_deg': 180.0, 'dir_filter_deg': float(lv['orient_deg']),
               'dir_count_deg': 0.0}
    return c


def objects(x2: np.ndarray, cfg, rule: str) -> tuple[np.ndarray, dict]:
    """Objects (K, 3) of a corner set (N, 2) and their attributes (``core/levels.attributes``). Rules:
    ``compact<n>`` (n most compact valid pairs per anchor), ``all`` (the level-1 pool), ``span<lo>-<hi>`` (the
    level-1 triples whose longest side lies in [lo, hi])."""
    x3 = PC.lift(x2)
    per = int(rule[7:]) if rule.startswith('compact') else 0
    objs = LV.anchor_triples(x3, int(cfg.take), float(cfg.neighborhood_radius), float(cfg.min_span),
                             float(cfg.max_span), per_anchor=per)
    at = LV.attributes(x3, objs)
    if rule.startswith('span'):
        lo, hi = (float(v) for v in rule[4:].split('-'))
        k = (at['shape'][:, 2] >= lo) & (at['shape'][:, 2] <= hi)
        objs, at = objs[k], {n: v[k] for n, v in at.items()}
    return objs, at


def build_level(x2: np.ndarray, cfg, lv: dict, owner=None) -> dict:
    """Level-2 map of a corner set: objects, attributes, level-2 triples (canonical order) and descriptors.
    ``owner``: (c0, c1) a box; only the level-2 triples whose first object (canonical order) lies in it are kept."""
    objs, at = objects(x2, cfg, lv['rule'])
    t2, h2 = LV.level_triples(at['centroid'], int(lv['take']), float(lv['radius']), float(lv['min_span']),
                              float(lv['max_span']), min_dist=float(lv['min_dist']))
    if owner is not None and len(t2):
        f = at['centroid'][t2[:, 0]]
        c0, c1 = owner
        k = (f[:, 0] >= c0[0]) & (f[:, 0] < c1[0]) & (f[:, 1] >= c0[1]) & (f[:, 1] < c1[1])
        t2, h2 = t2[k], h2[k]
    c = key_points(at, lv)
    if float(lv.get('key_z', 0.0)) > 0 and len(t2):
        from ..core.triples import _descriptor
        h2 = np.concatenate([_descriptor(c[t2[s:s + (1 << 21)]], np)[0] for s in range(0, len(t2), 1 << 21)]
                            ).astype(np.float32)
    return dict(objs=objs.astype(np.int32), centroid=c, shape=at['shape'], orient=at['orient'], t2=t2, h2=h2)


def key_points(at: dict, lv: dict) -> np.ndarray:
    """The points of the objects in the level-2 engine (K, 3): centroid, height key_z times the longest side."""
    c = np.asarray(at['centroid'], np.float64).copy()
    c[:, 2] = float(lv.get('key_z', 0.0)) * at['shape'][:, 2]
    return c


def query_pool(c3: np.ndarray, lv: dict):
    """Level-2 triples of the query objects (centroids c3 (K, 3)): the map rule, largest span first, at most
    ``cap`` (the order of ``kernels_tri.pool``). Returns (K2, 3) int32."""
    T = LV.anchor_triples(c3, int(lv['take']), float(lv['radius']), float(lv['min_span']), float(lv['max_span']),
                          min_dist=float(lv['min_dist']))
    if not len(T):
        return np.zeros((0, 3), np.int32)
    P = c3[T]
    span = np.linalg.norm(P[:, :, None] - P[:, None, :], axis=-1).max((1, 2))
    o = np.lexsort((T[:, 2], T[:, 1], T[:, 0], -span))
    return T[o][:int(lv['cap'])].astype(np.int32)


class LevelEngine(PC.PieceEngine):
    """The engine of one piece at level 2: the map objects (centroids) as the landmarks of the lookup, fit and vote;
    the corners (count set with directions) for the count, its chance table and its local term."""

    def __init__(self, lmap: dict, cfg1, lv: dict, count_x: np.ndarray, count_dir: np.ndarray,
                 corner_period_deg: float = 90.0, count_deg: float = 10.0, warmup: bool = False, chance: bool = True):
        import torch
        from ..core.decision import chance_table
        t0 = time.perf_counter()
        self.lv = {**LEVEL_DEFAULTS, **lv}
        cfg2 = level_config(cfg1, self.lv)
        super().__init__(lmap['centroid'], lmap['t2'], lmap['h2'], cfg2, None, mdir=lmap['orient'], chance=False)
        # the count: corners of the count set, their directions, the corner period
        self.count_set = True
        self.dir_count = float(count_deg)
        self.corner_period = math.radians(float(corner_period_deg))
        self.counter = PC.GpuCount(count_x, count_dir, float(cfg1.count_radius), self.corner_period)
        self.chance = chance_table(PC.lift(count_x), float(cfg1.count_radius), workers=3) if chance else None
        self.mshape = torch.as_tensor(np.asarray(lmap['shape'], np.float64), device='cuda')
        self.n_objects = len(lmap['centroid'])
        if warmup:
            self.backend.warmup(compact=True)
        torch.cuda.empty_cache()                       # the load scratch back to the shared GPU
        self.load_s = time.perf_counter() - t0


def shape_filter(be, cand, pool, qshape, mshape, tol: float):
    """``core/levels.shape_filter`` on the map triples of the back-end ``be`` (plain, layout order)."""
    if be.grid.mtup is None:
        raise ValueError('shape_filter needs the plain map triples (idx=32)')
    return LV.shape_filter(be.grid.mtup, cand, pool, qshape, mshape, tol)


def run_level(pe: LevelEngine, q2: np.ndarray, qdir_c: np.ndarray, cq: np.ndarray, cqd: np.ndarray, B: int,
              prefixes=(8, 32, 128, 512), truth=None, n_running: int = 32, order: str = 'stable', cfg1=None,
              batch: int = PC.BATCH, chunk: int | None = None) -> dict:
    """One query at level 2 on one piece. ``q2`` (N, 2) the query corners (metres), ``qdir_c`` their directions (not
    used by level 2 itself), ``cq``/``cqd`` the count set of the query (corners and directions). Returns the dict
    of ``pieces.run_piece`` (per-group arrays in choose order, numbers) plus the level-2 numbers."""
    import torch
    from ..core.decision import NFA_SHIFTS, chance_at
    from ..gpu import kernels_scale as KS
    be = pe.backend
    cfg, opt = be.cfg, be.opt
    lv = pe.lv
    out = dict(n=len(cq), candidates=0, fits=0, bins=0, chosen=0, ms=0.0, ms_vote=0.0, ms_choose=0.0, ms_verify=0.0,
               gpu_peak=0.0, g_count=np.zeros(0, np.int64), g_votes=np.zeros(0, np.int64),
               g_pairs=np.zeros(0, np.int64), g_t=np.zeros((0, 3)), g_head=np.zeros(0), g_bvotes=np.zeros(0, np.int64),
               g_key=np.zeros(0, np.int64), top=np.full(len(prefixes), -1), top_p=np.full(len(prefixes), np.nan),
               top_shc=np.zeros((len(prefixes), len(NFA_SHIFTS)), np.int64), votes_true=0, n_more=-1,
               rank_chosen=-1, oc_pairs=-1, oc_count=-1, oc_t=np.full(3, np.nan), oc_head=np.nan, count_at_true=-1,
               n_members_list=0, n_regroup_list=0, candidates_dir=-1, g_count_geo=np.zeros(0, np.int64),
               rt_idx=np.full(n_running, -1), rt_p=np.full(n_running, np.nan),
               rt_shc=np.zeros((n_running, len(NFA_SHIFTS)), np.int64),
               n_obj=0, n_l2=0, candidates_shape=-1, ms_front=0.0)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    objs, at = objects(q2, cfg1, lv['rule'])
    out['n_obj'] = len(objs)
    if len(objs) < 3 or be.T == 0:
        out['ms'] = (time.perf_counter() - t0) * 1e3
        return out
    c3 = at['centroid']
    T = query_pool(c3, lv)
    out['n_l2'] = len(T)
    out['ms_front'] = (time.perf_counter() - t0) * 1e3
    if not len(T):
        out['ms'] = (time.perf_counter() - t0) * 1e3
        return out
    x = torch.as_tensor(key_points(at, lv), device='cuda').contiguous()
    pool = torch.zeros((max(int(lv['cap']), len(T)), 3), dtype=torch.int32, device='cuda')
    pool[:len(T)] = torch.as_tensor(T, device='cuda')
    ntup = torch.tensor([len(T)], dtype=torch.int32, device='cuda')
    h, good = be.descriptors(x, pool, ntup)
    qor = torch.as_tensor(np.asarray(at['orient'], np.float32), device='cuda')
    qshape = torch.as_tensor(np.asarray(at['shape'], np.float64), device='cuda')
    # the lookup in pieces of ``chunk`` query triples (6 orderings each, so the twins stay together), each followed by
    # the attribute tests: the working memory of one piece (the order of run_compact with the direction test)
    step = 6 * int(chunk or lv.get("chunk", 1024))
    parts, n_all, n_dir = [], 0, 0
    for a0 in range(0, 6 * len(T), step):
        c, nn = be.grid.candidates(h[a0:a0 + step], good[a0:a0 + step], None, nper=6)
        n_all += nn
        if len(c):
            if a0:
                c = c + (a0 << 32)
            c = KS.dir_filter(c, pool, x, be.grid.tup, be.xm, qor, be.mdir, be.dir_period, be.dir_tol)
            n_dir += len(c)
            parts.append(shape_filter(be, c, pool, qshape, pe.mshape, float(lv['shape_tol'])))
        del c
    del h, good
    cand = torch.cat(parts) if parts else torch.zeros(0, dtype=torch.int64, device='cuda')
    del parts
    out['candidates'] = int(n_all)
    out['candidates_dir'] = int(n_dir)
    out['candidates_shape'] = len(cand)
    return _back(pe, out, t0, cand, pool, x, c3, cq, cqd, B, prefixes, truth, n_running, order, batch)


def _back(pe, out, t0, cand, pool, x, c3, cq, cqd, B, prefixes, truth, n_running, order, batch):
    """Votes, choose, verification, count of the corners and the decision terms of the level-2 candidates ``cand``
    (keys slot << 32 | layout row over the query rows ``pool`` and the points ``x``), as ``pieces.run_piece``."""
    import torch
    from ..core.decision import NFA_SHIFTS, chance_at
    from ..gpu import kernels_scale as KS
    be = pe.backend
    cfg, opt = be.cfg, be.opt
    xcnt = torch.as_tensor(PC.lift(cq), device='cuda')
    qcnt = torch.as_tensor(np.asarray(cqd, np.float64), device='cuda')
    tol = math.radians(pe.dir_count)
    n = len(cand)
    if not n:
        out['ms'] = (time.perf_counter() - t0) * 1e3
        return out
    ok = torch.empty(n, dtype=torch.int32, device='cuda')
    nfits = torch.zeros(1, dtype=torch.int64, device='cuda')
    inv_cell, inv_ang = 1.0 / float(cfg.vote_cell), 1.0 / be.ang_step
    (ub0, v0), (ub1, v1) = [KS.grid_votes(cand, ok, nfits, g, g == 1, pool, x, be.grid.tup, be.xm,
                                          float(cfg.fit_radius), inv_cell, inv_ang, be.n_ang) for g in (0, 1)]
    out['fits'] = int(nfits.item())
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
    N = len(c3)
    D = float(np.sqrt((np.asarray(c3[:, :2]) ** 2).sum(1)).max()) + float(opt['regroup']) + 1e-6
    k0, k1, m0 = PC.cand_keys(be, cand, pool, x)
    gs = torch.sort(gkey).values
    mem = torch.nonzero(PC._member(k0, gs) | PC._member(k1, gs))[:, 0]
    del k0, k1
    cid = pe.objcell[m0.long()]
    del m0
    outs, vts = [], []
    nm = nr = 0
    for s in range(0, G, batch):
        o, v, _, (a_, b_) = PC._verify(pe, x, pool, cand, ok, gkey[s:s + batch].contiguous(), N, mem, cid, D)
        nm, nr = nm + a_, nr + b_
        outs.append(o)
        vts.append(v)
    go = np.concatenate(outs) if outs else np.zeros((0, 27))
    t3 = time.perf_counter()
    out['ms_verify'] = (t3 - t2) * 1e3
    out['n_members_list'], out['n_regroup_list'] = nm, nr
    vts = np.concatenate(vts).astype(np.int64) if vts else np.zeros(0, np.int64)
    cnt_geo = go[:, 1].astype(np.int64)
    cnt = pe.counter.count(go[:, 3:12].reshape(-1, 3, 3), go[:, 12:15], xcnt, qcnt, tol).astype(np.int64) \
        if G else np.zeros(0, np.int64)
    pfac = min(1.0, 2 * tol / pe.corner_period)
    R = go[:, 15:24].reshape(-1, 3, 3)
    out.update(chosen=G, g_count=cnt, g_votes=vts, g_pairs=go[:, 0].astype(np.int64), g_t=go[:, 24:27].copy(),
               g_head=np.arctan2(R[:, 1, 0], R[:, 0, 0]), g_bvotes=gv.cpu().numpy(), g_key=gkey.cpu().numpy(),
               g_count_geo=cnt_geo)

    def local_term(top):
        if not (bool(opt.get('nfa_local', False)) and cnt[top] > 0):
            return np.zeros(len(NFA_SHIFTS), np.int64)
        Rp = np.repeat(go[top, 3:12].reshape(1, 3, 3), len(NFA_SHIFTS), 0)
        tp = go[top, 12:15][None] + np.c_[NFA_SHIFTS, np.zeros(len(NFA_SHIFTS))]
        return pe.counter.count(Rp, tp, xcnt, qcnt, tol)

    for k, b in enumerate(prefixes):
        m = min(b, G)
        if not m:
            continue
        top = int(np.lexsort((-vts[:m], -cnt[:m]))[0])
        out['top'][k] = top
        out['top_p'][k] = chance_at(pe.chance, go[top, 24:27]) * pfac if pe.chance is not None else np.nan
        out['top_shc'][k] = local_term(top)
    r = 0
    best = None
    for gi in range(G):
        if best is None or cnt[gi] > cnt[best] or (cnt[gi] == cnt[best] and vts[gi] > vts[best]):
            best = gi
            if r < n_running:
                out['rt_idx'][r] = gi
                out['rt_p'][r] = chance_at(pe.chance, go[gi, 24:27]) * pfac if pe.chance is not None else np.nan
                kk = [j for j, b in enumerate(prefixes) if out['top'][j] == gi]
                out['rt_shc'][r] = out['top_shc'][kk[0]] if kk else local_term(gi)
            r += 1
    out['ms'] = (time.perf_counter() - t0) * 1e3
    out['gpu_peak'] = torch.cuda.max_memory_allocated() / 2 ** 20
    if truth is not None:                                  # ---- oracle numbers (evaluation only)
        Rt, tt = truth
        ht = float(math.atan2(Rt[1, 0], Rt[0, 0]))
        bestv = 0
        for ub, v in ((ub0, v0), (ub1, v1)):
            nr_ = PC.near_truth(PC.bin_centres(ub, cell, ang), tt, ht, cell, ang)
            if bool(nr_.any()):
                bestv = max(bestv, int(v[nr_].max().item()))
        out['votes_true'] = bestv
        if bestv > 0:
            out['n_more'] = int((v0 > bestv).sum().item() + (v1 > bestv).sum().item())
            nr_ = PC.near_truth(PC.bin_centres(gkey, cell, ang), tt, ht, cell, ang)
            if bool(nr_.any()):
                out['rank_chosen'] = int(torch.nonzero(nr_)[0, 0].item())
        R3 = np.eye(3)
        R3[:2, :2] = Rt
        out['count_at_true'] = int(pe.counter.count(R3[None], np.r_[tt, 0.0][None], xcnt, qcnt, tol)[0])
    del cand, ok, ub0, v0, ub1, v1, pool, x, cid, mem
    return out


# ---- level 2 as PAIRS of triangle objects (lead's request, 2026-11-24; lv_run.py --form pairs) -----------------------
# A pair = two objects that are neighbours (each object with each of its ``take`` nearest at ``min_dist`` or more, within
# ``radius``, centroid distance within [min_span, max_span]). Numbers: the centroid distance d, the full orientations
# of both objects (A to B, ``core/levels.attributes`` orient2) relative to the line from the first to the second
# centroid (period 360 deg), both shapes. The map holds one entry per pair (the object with the longer longest side
# first); the query probes the other order and the orientation turned by 180 deg where noise can change them.
# Lookup key (5 numbers, float32, the in-place lookup): d, both relative orientations scaled so that ``orient_deg`` is
# ``key_tol`` metres, the longest sides of both; then the exact tests (d within key_tol, each orientation within
# orient_deg, each shape within shape_tol). A candidate enters the engine as the triple (a, b, b) of the centroids.
PAIR_DEFAULTS = dict(LEVEL_DEFAULTS, form='pairs', take=32, min_dist=0.0)
PC_MAX_V = 65535 // 6                                  # query rows of a candidate key (16-bit slot = 6 x row)


def _pair_variants(c, o2, flip, P):
    """Ordered pairs P (V, 2) with their flip variants: (pair row, a, b, d, rel_a, rel_b)."""
    rows, RA, RB = [], [], []
    d = c[P[:, 1], :2] - c[P[:, 0], :2]
    phi = np.arctan2(d[:, 1], d[:, 0])
    dist = np.hypot(d[:, 0], d[:, 1])
    for fa in (0, 1):
        for fb in (0, 1):
            k = np.ones(len(P), bool)
            if fa:
                k &= flip[P[:, 0]]
            if fb:
                k &= flip[P[:, 1]]
            idx = np.flatnonzero(k)
            rows.append(idx)
            RA.append(np.mod(o2[P[idx, 0]] + fa * np.pi - phi[idx], 2 * np.pi))
            RB.append(np.mod(o2[P[idx, 1]] + fb * np.pi - phi[idx], 2 * np.pi))
    rows = np.concatenate(rows)
    return rows, P[rows, 0], P[rows, 1], dist[rows], np.concatenate(RA), np.concatenate(RB)


def canonical_pairs(P, L):
    """Pairs (T, 2) in the canonical order: the object with the longer longest side ``L`` first (ties: lower index)."""
    P = np.asarray(P, np.int64)
    sw = (L[P[:, 1]] > L[P[:, 0]]) | ((L[P[:, 1]] == L[P[:, 0]]) & (P[:, 1] < P[:, 0]))
    return np.where(sw[:, None], P[:, ::-1], P)


def query_pairs(P, at, lv):
    """The ordered query pairs to probe: the canonical order, and the other order where the longest sides differ by
    at most ``shape_tol`` (noise can swap them in the map); flip variants where A and B of an object lie within 3.6 m
    of a swap (twice the map's flag). Returns (pair row, a, b, d, rel_a, rel_b) as ``_pair_variants``."""
    L = at['shape'][:, 2]
    P = canonical_pairs(P, L)
    amb = np.abs(L[P[:, 0]] - L[P[:, 1]]) <= float(lv['shape_tol'])
    O = np.concatenate([P, P[amb][:, ::-1]])
    pid = np.concatenate([np.arange(len(P)), np.flatnonzero(amb)])
    rows, a, b, d, ra, rb = _pair_variants(at['centroid'], at['orient2'], at['flipd'] <= 3.6, O)
    return pid[rows], a, b, d, ra, rb


def _pair_key(d, ra, rb, La, Lb, lv):
    """Lookup key of ordered pairs: every number scaled so that its tolerance is ``key_tol``."""
    tol = float(lv['key_tol'])
    s = tol / math.radians(float(lv['orient_deg']))
    k = tol / float(lv['shape_tol'])
    return np.stack([d, ra * s, rb * s, La * k, Lb * k], 1)


def build_pairs(x2: np.ndarray, cfg, lv: dict, owner=None) -> dict:
    """Level-2 pair map of a corner set: objects, attributes, ordered pairs with flip variants, their keys. ``owner``:
    (c0, c1) a box; only the pairs whose midpoint lies in it are kept."""
    objs, at = objects(x2, cfg, lv['rule'])
    c = at['centroid']
    P = LV.anchor_pairs(c, int(lv['take']), float(lv['radius']), float(lv['min_span']), float(lv['max_span']),
                        min_dist=float(lv['min_dist']))
    if owner is not None and len(P):
        mid = (c[P[:, 0], :2] + c[P[:, 1], :2]) / 2
        c0, c1 = owner
        P = P[(mid[:, 0] >= c0[0]) & (mid[:, 0] < c1[0]) & (mid[:, 1] >= c0[1]) & (mid[:, 1] < c1[1])]
    # one entry per pair: the canonical order (the object with the longer longest side first) and the stored
    # orientations; the query probes the other order and the turned orientations where noise can change them
    P = canonical_pairs(P, at['shape'][:, 2])
    oid = np.arange(len(P))
    rows, a, b, d, ra, rb = _pair_variants(c, at['orient2'], np.zeros(len(objs), bool), P)
    key = _pair_key(d, ra, rb, at['shape'][a, 2], at['shape'][b, 2], lv)
    return dict(objs=objs.astype(np.int32), centroid=key_points(at, {**lv, 'key_z': 0.0}), shape=at['shape'],
                orient=at['orient'], orient2=at['orient2'], flip=at['flip'], pairs=P.astype(np.int32),
                rep=np.stack([a, b, b], 1).astype(np.int32), pid=oid[rows].astype(np.int32),
                key=key.astype(np.float32), rel=np.stack([d, ra, rb], 1).astype(np.float32))


class PairEngine(LevelEngine):
    """The engine of one piece with level-2 pairs: a triple back-end on the centroids whose lookup is replaced by the
    in-place lookup of the pair keys (float32, 5 numbers) over the pair entries (a, b, b)."""

    def __init__(self, lmap: dict, cfg1, lv: dict, count_x, count_dir, **kw):
        import torch
        from ..core.triples import _descriptor
        from ..gpu.lookup_inplace import InplaceGrid
        t0 = time.perf_counter()
        lv = {**PAIR_DEFAULTS, **lv}
        c3 = np.asarray(lmap['centroid'], np.float64)
        r0 = lmap['rep'][:1].astype(np.int64)
        h0, _ = _descriptor(c3[r0], np)                 # one placeholder triple; the lookup is replaced below
        super().__init__(dict(centroid=lmap['centroid'], t2=lmap['rep'][:1], h2=h0.astype(np.float32),
                              orient=lmap['orient'], shape=lmap['shape']), cfg1, lv, count_x, count_dir, **kw)
        be = self.backend
        tol = float(lv['key_tol'])
        self.kscale = tol / math.radians(float(lv['orient_deg']))
        # the key with every tolerance scaled to key_tol (recomputed here from the stored numbers); the lookup ball of
        # radius key_tol x sqrt(2) holds every entry whose deviations reach the full tolerance in two of the five
        # numbers (the box corners of three or more full deviations are not looked up; the exact tests follow)
        rel, rep = np.asarray(lmap['rel'], np.float64), np.asarray(lmap['rep'], np.int64)
        sh = np.asarray(lmap['shape'], np.float64)[:, 2]
        key = _pair_key(rel[:, 0], rel[:, 1], rel[:, 2], sh[rep[:, 0]], sh[rep[:, 1]], lv)
        self.r_lookup = tol * math.sqrt(2.0)
        self.grid = InplaceGrid(key, self.r_lookup, tuples=lmap['rep'], fmt='f32', keep_layout=True)
        del key
        lay = self.grid.layout
        be.grid, be.mtup, be.T = self.grid, self.grid.mtup, len(lmap['rep'])
        self.mrel = torch.as_tensor(np.asarray(lmap['rel'], np.float32)[lay], device='cuda').contiguous()
        self.mpid = torch.as_tensor(np.asarray(lmap['pid'], np.int32)[lay], device='cuda').contiguous()
        self.n_pairs = int(len(lmap['pairs']))
        self.n_tuples = self.n_entries = len(lmap['rep'])
        torch.cuda.empty_cache()
        self.load_s = time.perf_counter() - t0


def run_pairs(pe: PairEngine, q2: np.ndarray, qdir_c: np.ndarray, cq: np.ndarray, cqd: np.ndarray, B: int,
              prefixes=(8, 32, 128, 512), truth=None, n_running: int = 32, order: str = 'stable', cfg1=None,
              batch: int = PC.BATCH, chunk: int = 512) -> dict:
    """One query with level-2 pairs on one piece (the outputs of ``run_level``)."""
    import torch
    from ..core.decision import NFA_SHIFTS
    lv = pe.lv
    out = dict(n=len(cq), candidates=0, fits=0, bins=0, chosen=0, ms=0.0, ms_vote=0.0, ms_choose=0.0, ms_verify=0.0,
               gpu_peak=0.0, g_count=np.zeros(0, np.int64), g_votes=np.zeros(0, np.int64),
               g_pairs=np.zeros(0, np.int64), g_t=np.zeros((0, 3)), g_head=np.zeros(0), g_bvotes=np.zeros(0, np.int64),
               g_key=np.zeros(0, np.int64), top=np.full(len(prefixes), -1), top_p=np.full(len(prefixes), np.nan),
               top_shc=np.zeros((len(prefixes), len(NFA_SHIFTS)), np.int64), votes_true=0, n_more=-1,
               rank_chosen=-1, oc_pairs=-1, oc_count=-1, oc_t=np.full(3, np.nan), oc_head=np.nan, count_at_true=-1,
               n_members_list=0, n_regroup_list=0, candidates_dir=-1, g_count_geo=np.zeros(0, np.int64),
               rt_idx=np.full(n_running, -1), rt_p=np.full(n_running, np.nan),
               rt_shc=np.zeros((n_running, len(NFA_SHIFTS)), np.int64),
               n_obj=0, n_l2=0, candidates_shape=-1, ms_front=0.0)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    objs, at = objects(q2, cfg1, lv['rule'])
    out['n_obj'] = len(objs)
    if len(objs) < 2:
        out['ms'] = (time.perf_counter() - t0) * 1e3
        return out
    c3 = key_points(at, {**lv, 'key_z': 0.0})
    P = LV.anchor_pairs(c3, int(lv['take']), float(lv['radius']), float(lv['min_span']), float(lv['max_span']),
                        min_dist=float(lv['min_dist']))
    out['n_l2'] = len(P)
    if not len(P):
        out['ms'] = (time.perf_counter() - t0) * 1e3
        return out
    rows, a, b, d, ra, rb = query_pairs(P, at, lv)
    if len(rows) > PC_MAX_V:                            # the 16-bit slot of a candidate key
        rows, a, b, d, ra, rb = (v[:PC_MAX_V] for v in (rows, a, b, d, ra, rb))
    key = _pair_key(d, ra, rb, at['shape'][a, 2], at['shape'][b, 2], lv)
    # probes: every variant, repeated across the wrap of each relative orientation
    s, ang = pe.kscale, math.radians(float(lv['orient_deg']))
    pv_list, pk_list = [np.arange(len(key))], [key]
    for j, rel in ((1, ra), (2, rb)):
        pv, pk = np.concatenate(pv_list), np.concatenate(pk_list)
        r_ = rel[pv]
        for sgn, m in ((+1, r_ <= ang), (-1, r_ >= 2 * np.pi - ang)):
            if m.any():
                kk = pk[m].copy()
                kk[:, j] += sgn * 2 * np.pi * s
                pv_list.append(pv[m])
                pk_list.append(kk)
    probe_v, probes = np.concatenate(pv_list), np.concatenate(pk_list)
    out['ms_front'] = (time.perf_counter() - t0) * 1e3
    dev = 'cuda'
    x = torch.as_tensor(c3, device=dev).contiguous()
    pool = torch.as_tensor(np.stack([a, b, b], 1).astype(np.int32), device=dev).contiguous()
    pv_t = torch.as_tensor(probe_v, device=dev)
    qrel = torch.as_tensor(np.stack([d, ra, rb], 1), device=dev)
    qpair = torch.as_tensor(rows, device=dev)
    qshape = torch.as_tensor(np.asarray(at['shape'], np.float64), device=dev)
    h = torch.as_tensor(probes, device=dev)
    good = torch.ones(len(h), dtype=torch.uint8, device=dev)
    tol_d, tol_s = float(lv['key_tol']), float(lv['shape_tol'])
    parts, n_all = [], 0
    mt = pe.grid.mtup.view(-1, 3)
    for s0 in range(0, len(h), chunk):
        c, nn = pe.grid.candidates(h[s0:s0 + chunk], good[s0:s0 + chunk], None, nper=0)
        n_all += int(nn)
        if not len(c):
            continue
        v = pv_t[(c >> 32) + s0]
        row = c & 0xffffffff
        del c
        mr, qr = pe.mrel[row], qrel[v]
        okk = (qr[:, 0] - mr[:, 0]).abs() <= tol_d
        for j in (1, 2):
            e = torch.remainder(qr[:, j] - mr[:, j], 2 * np.pi)
            okk &= torch.minimum(e, 2 * np.pi - e) <= ang
        mo = mt[row].long()
        okk &= (qshape[pool[v, 0].long()] - pe.mshape[mo[:, 0]]).norm(dim=1) <= tol_s
        okk &= (qshape[pool[v, 1].long()] - pe.mshape[mo[:, 1]]).norm(dim=1) <= tol_s
        parts.append(((6 * v[okk]) << 32) | row[okk])
    cand = torch.cat(parts) if parts else torch.zeros(0, dtype=torch.int64, device=dev)
    out['candidates_dir'] = len(cand)
    if len(cand):        # one candidate per (query pair, map pair): flip variants and wrap probes of a pair dropped
        k = qpair[(cand >> 32) // 6] * (pe.n_pairs + 1) + pe.mpid[cand & 0xffffffff]
        _, first = np.unique(k.cpu().numpy(), return_index=True)
        cand = cand[torch.as_tensor(np.sort(first), device=dev)].contiguous()
    out['candidates'] = int(n_all)
    out['candidates_shape'] = len(cand)
    return _back(pe, out, t0, cand, pool, x, c3, cq, cqd, B, prefixes, truth, n_running, order, batch)
