"""The CUDA triple reference ``ours_gpu_tri_comb`` on aerial points, unchanged: glue only, no matching logic.

The steps are those of ``methods/ours_gpu.py`` for the triples (``_load_map_tri``, ``run_backend``, ``_decide``):
map triples of the engine (``core.tuples.map_tuples`` with ``extra['tuple'] = 'triple_gravity'``), the stop list
``cap_random`` (``core.tuples.select_map_tuples``), ``gpu/backend_tri.TripleBackend`` with the in-place lookup and
the compact pipeline, and the decision without a line (``core.decision``: chance table of the map, ratio rule, bound,
local term with ``kernels_tri.shift_counts``). The 2D landmarks become 3D points with z = 0: the image is levelled,
so the vertical is known; the scale comes from the measured height (triples with gravity are metric).
"""
from __future__ import annotations

import math
import time

import numpy as np

from ..core.types import EngineConfig, LandmarkSet, Result


def lift(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    return np.c_[x, np.zeros(len(x))] if x.shape[1] == 2 else x


def wrap(d: np.ndarray, period: float) -> np.ndarray:
    """|d| folded into [0, period / 2] (direction difference modulo period)."""
    d = np.mod(d, period)
    return np.minimum(d, period - d)


class DirCount:
    """The count of ``group_solve3`` (unique matches: each query object takes its nearest map object within the
    count radius, each map object keeps its closest query object) recomputed on the host, with an optional
    direction test (option of 2026-11-23): a pair counts only if the query direction turned by the pose heading
    agrees with the map direction within ``tol`` (modulo ``period``; NaN = no direction, always agrees).
    With ``tol = None`` it is the geometric count (checked against the backend's count)."""

    def __init__(self, xm: np.ndarray, mdir: np.ndarray | None, radius: float, period: float):
        from scipy.spatial import cKDTree
        self.xm = np.asarray(xm, np.float64)[:, :2]
        self.tree = cKDTree(self.xm)
        self.mdir = None if mdir is None else np.asarray(mdir, np.float64)
        self.r, self.period = float(radius), float(period)

    def count(self, R, t, xq, qdir=None, tol=None):
        R, t = np.asarray(R, np.float64), np.asarray(t, np.float64)
        p = (np.asarray(xq, np.float64) @ R.T + t)[:, :2]
        heading = math.atan2(R[1, 0], R[0, 0])
        nb = self.tree.query_ball_point(p, self.r)
        best_m = np.full(len(p), -1, np.int64)
        best_d = np.full(len(p), np.inf)
        for i, js in enumerate(nb):
            if not js:
                continue
            js = np.asarray(js, np.int64)
            d2 = np.sum((self.xm[js] - p[i]) ** 2, 1)
            if tol is not None and qdir is not None and self.mdir is not None and np.isfinite(qdir[i]):
                md = self.mdir[js]
                ok = ~np.isfinite(md) | (wrap(qdir[i] + heading - md, self.period) <= tol)
                js, d2 = js[ok], d2[ok]
                if not len(js):
                    continue
            k = int(np.lexsort((js, d2))[0])            # nearest, ties by map index
            best_m[i], best_d[i] = js[k], d2[k]
        q = np.flatnonzero(best_m >= 0)
        if not len(q):
            return 0, np.zeros((0, 2), np.int64)
        o = np.lexsort((q, best_d[q], best_m[q]))       # per map object: the closest query object first
        q = q[o]
        m = best_m[q]
        first = np.r_[True, m[1:] != m[:-1]]
        pairs = np.c_[q[first], m[first]]
        return len(pairs), pairs[np.argsort(pairs[:, 0])]


class TriGpuEngine:
    def __init__(self, map_x: np.ndarray, cfg: EngineConfig, map_select: dict | None = None,
                 lookup: str = 'inplace:fmt=none', tuples: np.ndarray | None = None, hashes: np.ndarray | None = None,
                 map_dir: np.ndarray | None = None, count_x: np.ndarray | None = None,
                 count_dir: np.ndarray | None = None):
        """``map_dir`` (option of 2026-11-23): one direction per map landmark (radians, NaN = none) for the options
        ``extra['dir_filter_deg']`` (direction test of the candidates, in the backend) and ``extra['dir_count_deg']``
        (direction test in the count, here), both modulo ``extra['dir_period_deg']`` (default 180); the query
        directions come in ``query.meta['dir']``. All off by default.
        ``count_x``, ``count_dir`` (option of 2026-11-23, needs the host count): a second landmark set of the map used
        only in the count (and its chance table); the query's count set comes in ``query.meta['count_x']`` and
        ``query.meta['count_dir']``; the triples, votes and groups use ``map_x`` as before."""
        from ..core.decision import chance_table
        from ..core.tuples import map_tuples, select_map_tuples
        from ..gpu.backend_tri import TripleBackend
        from ..gpu.lookup_inplace import parse_spec
        self.cfg = cfg
        self.xm = lift(map_x)
        t0 = time.perf_counter()
        if tuples is None:
            tuples, hashes = map_tuples(self.xm, None, cfg)
        self.select = None
        if map_select:
            rows, self.select = select_map_tuples(tuples, hashes, map_select, cfg.hash_radius)
            tuples, hashes = tuples[rows], hashes[rows]
        self.n_tuples = len(tuples)
        self.backend = TripleBackend(self.xm, tuples, hashes, cfg, lookup=parse_spec(lookup))
        self.build_s = time.perf_counter() - t0
        self.map_bytes = int(self.xm.nbytes + 12 * len(tuples))   # objects + 3 int32 per map triple, no descriptor
        self.chance = chance_table(self.xm, float(cfg.count_radius))
        self.nfa_local = bool(cfg.extra.get('nfa_local', False))
        self.backend.warmup(compact=True)
        ex = cfg.extra
        self.dir_period = math.radians(float(ex.get('dir_period_deg', 180.0)))
        self.dir_filter = float(ex.get('dir_filter_deg', 0.0) or 0.0)
        self.dir_count = float(ex.get('dir_count_deg', 0.0) or 0.0)
        self.recount = bool(ex.get('recount', False)) or self.dir_count > 0     # host count (check: recount alone)
        if (self.dir_filter > 0 or self.dir_count > 0) and map_dir is None:
            raise ValueError('the direction options need map_dir')
        if self.dir_filter > 0:
            self.backend.set_directions(map_dir, self.dir_filter, math.degrees(self.dir_period))
            if ex.get('dir_key'):                    # option (agent key, 2026-11-24): the directions in the key
                self.backend.set_dir_key(str(ex['dir_key']), float(ex.get('dir_key_deg', 0.0) or 0.0))
        self.count_set = count_x is not None
        if self.count_set:                           # a second, denser set counts (and gives the chance table)
            self.recount = True
            cx = lift(count_x)
            self.chance = chance_table(cx, float(cfg.count_radius))
            self.counter = DirCount(cx, count_dir, float(cfg.count_radius), self.dir_period)
        else:
            self.counter = DirCount(self.xm, map_dir, float(cfg.count_radius), self.dir_period) if self.recount else None

    def localize(self, query: LandmarkSet) -> Result:
        import torch
        from ..core.decision import NFA_SHIFTS, chance_at, decide_nfa
        from ..gpu.kernels_tri import shift_counts
        x = lift(query.x)
        qdir = None
        if self.dir_filter > 0 or self.dir_count > 0:
            qdir = np.asarray(query.meta.get('dir', np.full(len(x), np.nan)), np.float64)
            if len(qdir) != len(x):
                raise ValueError('query.meta["dir"] needs one direction per landmark')
        if self.dir_filter > 0:
            self.backend.qdir = torch.as_tensor(qdir.astype(np.float32), device=self.backend.device).contiguous()
        t0 = time.perf_counter()
        res = self.backend.run_compact(x)
        torch.cuda.synchronize()
        out = Result(n=len(x), stats=dict(tuples=res.get('tuples', 0), probes=res.get('probes', 0),
                                          candidates=res.get('candidates', 0), fits=res.get('fits', 0),
                                          groups=res.get('groups', 0)))
        if 'candidates_dir' in res:
            out.stats['candidates_dir'] = res['candidates_dir']
        if not res.get('groups'):
            out.timing['engine_s'] = time.perf_counter() - t0
            return out
        cnt, vts = np.asarray(res['count']), np.asarray(res['votes'])
        cnt_geo = cnt.copy()
        tol = math.radians(self.dir_count) if self.dir_count > 0 else None
        xc, qdc = x, qdir                            # the landmarks that count
        if self.count_set:
            xc = lift(np.asarray(query.meta['count_x'], np.float64))
            qdc = np.asarray(query.meta.get('count_dir', np.full(len(xc), np.nan)), np.float64)
        n_count = len(xc)
        if self.recount:                             # host count (with the direction test when dir_count_deg > 0)
            # the backend counts at the pooled pose (group_solve: pooled fit, passes, count, then the final fits)
            mt = [self.counter.count(res['R_pool'][g], res['t_pool'][g], xc, qdc, tol) for g in range(len(cnt))]
            cnt = np.array([m[0] for m in mt], np.int64)
            if not self.count_set:
                out.stats['count_check'] = int(np.sum(np.array(
                    [self.counter.count(res['R_pool'][g], res['t_pool'][g], x)[0] for g in range(len(cnt))]) != cnt_geo))
        top = int(np.lexsort((-vts, -cnt))[0])
        p = chance_at(self.chance, res['t'][top])
        if tol is not None:                          # chance of a direction agreement at a random heading
            p = p * min(1.0, 2 * tol / self.dir_period)
        shc = None
        if self.nfa_local and cnt[top] > 0:          # as ours_gpu: the pooled pose of the top group
            if self.recount:
                Rp, tp = res['R_pool'][top], res['t_pool'][top]
                shc = np.array([self.counter.count(Rp, tp + np.r_[s, 0.0], xc, qdc, tol)[0] for s in NFA_SHIFTS])
            else:
                shc = shift_counts(res['R_pool'][top], res['t_pool'][top], NFA_SHIFTS, self.backend.upload(x),
                                   self.backend.objects)
        best, score, det = decide_nfa(cnt, vts, res['t'], n_count, int(res['fits']), p, self.cfg.extra,
                                      min_tests=0, shift_counts=shc)
        order = np.lexsort((-vts, -cnt))
        if best is not None:
            order = np.r_[best, order[order != best]]
        out.groups = dict(R=res['R'][order], t=res['t'][order], s=np.ones(len(order)), count=cnt[order],
                          votes=vts[order], count_geo=cnt_geo[order])
        out.count = int(cnt[order[0]])
        out.score = float(score)
        out.stats.update(chance_p=p, log10_nfa=det['log10_nfa'], count_far=det['count_far'])
        far = np.linalg.norm(res['t'][:, :2] - res['t'][top, :2], axis=1) > 5.0
        out.stats['count_other'] = int(cnt[far].max()) if far.any() else 0
        if self.recount:
            out.matches = mt[order[0]][1]
        else:
            sel = res['match_pose'] == order[0]
            out.matches = np.c_[res['match_q'][sel], res['match_m'][sel]]
        if best is not None:
            out.R, out.t, out.s, out.accepted = res['R'][best], res['t'][best], 1.0, True
        out.timing['engine_s'] = time.perf_counter() - t0
        return out
