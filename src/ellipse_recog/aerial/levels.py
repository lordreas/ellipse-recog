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
                      key_tol=2.0, shape_tol=2.5, orient_deg=15.0, fit_radius=3.0, cap=1024, key_z=0.0)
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
        self.load_s = time.perf_counter() - t0


def shape_filter(be, cand, pool, qshape, mshape, tol: float):
    """``core/levels.shape_filter`` on the map triples of the back-end ``be`` (plain, layout order)."""
    if be.grid.mtup is None:
        raise ValueError('shape_filter needs the plain map triples (idx=32)')
    return LV.shape_filter(be.grid.mtup, cand, pool, qshape, mshape, tol)


def run_level(pe: LevelEngine, q2: np.ndarray, qdir_c: np.ndarray, cq: np.ndarray, cqd: np.ndarray, B: int,
              prefixes=(8, 32, 128, 512), truth=None, n_running: int = 32, order: str = 'stable', cfg1=None,
              batch: int = PC.BATCH, chunk: int = 128) -> dict:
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
    step = 6 * int(chunk)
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
