"""Library of the study of the freeway scans on the other carriageway (agent "fwopp", docs/lidar_fw_opposite.md).

Nothing here changes the engine: the reference is the stored method (``configs/limits/lv_ho_fw.toml``) run through
its own ``localize``; the variants call the stages of ``gpu/backend_tri.TripleBackend`` and of ``aerial/pieces.py``
(the B-bin verification of the satellite work) on the loaded map. Ground truth enters only the functions named
``oracle_*`` and the labels; the decisions and checks of a variant read the query objects, the map and the group lists.

Query sets (``queries``): 'tune' (the tuning part of the split, 1,000 scans), 'same' (guard: every 11th scan of the
same-direction drive, 517 scans), 'gse' (guard: the 615 not-in-map scans of Glen Shields set E). The held-out run
(declared in docs/lidar_fw_opposite.md, section 13; approved 2026-11-26) adds 'ho' (the 4,790 scans of the opposite
drive that are not in the tuning part), 'sameall' (all 5,679 scans of the same-direction drive) and 'fn' (the 5,178
scans of set FN, Glen Shields drives against the freeway map).
"""
from __future__ import annotations

import copy
import math
import os
import sys
import time
import tomllib
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '4')

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))

from ellipse_recog.boreas.paths import work_root  # noqa: E402

TABLES = work_root() / 'demos' / 'limits' / 'tables'
OUT = work_root() / 'demos' / 'limits' / 'fo'
PERSCAN = TABLES / 'fw-direction-perscan.csv'
CONFIG = REPO / 'configs' / 'limits' / 'lv_ho_fw.toml'
REF, OBJ = 'ours_gpu_tri_comb', 'ours_gpu_tri_comb_lv2o3'
STORED_RUN = work_root() / 'runs' / 'lv-ho-fw'
FOUND_M, FOUND_DEG, WRONG_M = 2.0, 5.0, 15.0
QDRIVE = 'boreas-2025-08-13-07-54'          # northbound, opposite to the map drive
SDRIVE = 'boreas-2025-08-13-11-52'          # southbound, same direction as the map drive
TUNE_S = ((20000.0, 25000.0), (45000.0, 50000.0))
TUNE_NEAR = (30.0, 50.0)
PREFIXES = (8, 16, 32, 64, 128, 256, 512)


# ---- query sets ------------------------------------------------------------------------------------------------------
def perscan():
    import pandas as pd
    return pd.read_csv(PERSCAN)


def tune_table():
    """The tuning part of the split (docs/lidar_fw_opposite.md), in drive order."""
    d = perscan()
    q = d[d.sequence == QDRIVE]
    s_ok = np.zeros(len(q), bool)
    for a, b in TUNE_S:
        s_ok |= (q.s.values >= a) & (q.s.values < b)
    t = q[s_ok & (q.near_map_m.values >= TUNE_NEAR[0]) & (q.near_map_m.values < TUNE_NEAR[1])]
    return t.sort_values('s').reset_index(drop=True)


def same_table():
    """Guard sample of the same direction: every 11th scan of the drive in drive order."""
    d = perscan()
    fa = d[d.sequence == SDRIVE].sort_values('s').reset_index(drop=True)
    return fa.iloc[::11].reset_index(drop=True)


HO_KINDS = ('ho', 'sameall', 'fn')


def ho_table(kind: str):
    """Scan lists of the held-out run (docs/lidar_fw_opposite.md, section 13), in drive order."""
    d = perscan()
    if kind == 'ho':
        q = d[d.sequence == QDRIVE]
        q = q[~q.uid.isin(set(tune_table().uid))]
    elif kind == 'sameall':
        q = d[d.sequence == SDRIVE]
    elif kind == 'fn':
        q = d[d.set == 'FN']
    else:
        raise ValueError(kind)
    return q.sort_values(['sequence', 'lidar_stamp']).reset_index(drop=True)


def queries(kind: str) -> list[dict]:
    """[{uid, set, x (N, 3) float64 query objects, T (4, 4) truth (evaluation only), s, near_map_m}]"""
    from ellipse_recog.cross import data as D
    if kind in ('tune', 'same') + HO_KINDS:
        t = tune_table() if kind == 'tune' else (same_table() if kind == 'same' else ho_table(kind))
        P = D.Pack.load('fw')
        at = {u: i for i, u in enumerate(P.uid)}
        out = []
        for r in t.itertuples():
            i = at[r.uid]
            out.append(dict(uid=r.uid, set=r.set, x=np.asarray(P.landmarks(i), np.float64), T=P.T_gt[i],
                            s=float(r.s), near_map_m=float(r.near_map_m), sequence=r.sequence,
                            lidar_stamp=int(r.lidar_stamp)))
        return out
    if kind == 'gse':
        P = D.Pack.load('gs-test')
        return [dict(uid=str(P.uid[i]), set='E', x=np.asarray(P.landmarks(i), np.float64), T=P.T_gt[i], s=np.nan,
                     near_map_m=np.nan, sequence='', lidar_stamp=0) for i in np.flatnonzero(P.set == 'E')]
    raise ValueError(kind)


# ---- labels (evaluation only) ----------------------------------------------------------------------------------------
def errors(T, Tg) -> tuple[float, float]:
    from ellipse_recog.geometry import pose_errors
    return pose_errors(np.asarray(T, np.float64), np.asarray(Tg, np.float64))


def classify(T, Tg, in_map: bool = True) -> str:
    """'found' / 'near' / 'wrong' / 'none' (no answer). Not in map: every answer is 'wrong'."""
    if T is None:
        return 'none'
    if not in_map:
        return 'wrong'
    te, re = errors(T, Tg)
    if te <= FOUND_M and re <= FOUND_DEG:
        return 'found'
    return 'wrong' if te > WRONG_M else 'near'


def pose(R, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def tail(k, n, p) -> np.ndarray:
    """-log10 P(Binomial(n, p) >= k) per group (k, p arrays)."""
    from scipy.special import bdtrc
    k = np.asarray(k, np.float64)
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-9)
    sf = np.where(k > 0, bdtrc(np.maximum(k - 1, 0), int(n), p), 1.0)
    return -np.log10(np.maximum(sf, 1e-300))


# ---- the loaded map ----------------------------------------------------------------------------------------------------
class Fw:
    """The freeway map of the reference, loaded once through the method (``ours_gpu_tri_comb_lv2o3`` of
    configs/limits/lv_ho_fw.toml: the reference triples plus the object check)."""

    def __init__(self, method: str = OBJ, gpu_gb: float = 6.0, config: Path = CONFIG, tweak=None):
        import torch
        torch.set_num_threads(4)
        from ellipse_recog.api import make_method
        from ellipse_recog.cross import data as D
        cfg = tomllib.loads(Path(config).read_text())['methods']
        p = copy.deepcopy(cfg[method])
        p['gpu']['gpu_memory_gb'] = float(gpu_gb)
        if tweak is not None:                         # variant of the method values (scripts only)
            tweak(p)
        self.params = copy.deepcopy(p)
        m = make_method(p.pop('method'), p)
        m.name = method
        t0 = time.perf_counter()
        m.load_map(D.MAPS['fw'])
        self.load_s = time.perf_counter() - t0
        self.provider = {}
        m.extract = lambda frame: self.provider[frame.uid]
        self.m, self.be = m, m.backend
        self.xm = np.asarray(m.lmap.xyz, np.float64)
        self.n_views = int(m.n_views)
        self._pe = None
        self._tree = None
        self._grid0 = None

    # ---- the reference ----
    def reference(self, uid: str, x: np.ndarray):
        """The method's own answer (Estimate): ``localize`` on the query objects (no ground truth)."""
        from ellipse_recog.api import Frame
        from ellipse_recog.landmarks.base import Landmarks
        self.provider[uid] = Landmarks(np.asarray(x, np.float32), np.ones(len(x), np.float32),
                                       np.zeros(len(x), np.float32), {}, 'objects')
        e = np.zeros((0, 3), np.float32)
        fr = Frame(uid, e, np.zeros(0, np.float32), np.zeros(0, np.uint8), np.zeros((1, 1, 3), np.uint8), np.eye(3),
                   np.eye(4))
        try:
            return self.m.localize(fr, None)
        finally:
            self.provider.pop(uid, None)

    # ---- helpers of the B-bin lists ----
    @property
    def tree(self):
        if self._tree is None:
            from scipy.spatial import cKDTree
            self._tree = cKDTree(self.xm)
        return self._tree

    def pe(self):
        """The piece shim of ``aerial/pieces._verify`` (the whole map as one piece)."""
        if self._pe is None:
            import torch
            from ellipse_recog.aerial.pieces import PieceEngine
            pe = PieceEngine.__new__(PieceEngine)
            pe.backend, pe.cfg, pe.chance = self.be, self.be.cfg, self.m.chance
            pe.count_set, pe.counter, pe.dir_filter, pe.dir_count = False, None, 0.0, 0.0
            pe.fcell = 20.0
            pe.flo = self.xm[:, :2].min(0) - 1.0
            ij = np.floor((self.xm[:, :2] - pe.flo) / pe.fcell).astype(np.int64)
            pe.fn = ij.max(0) + 1
            pe.objcell = torch.as_tensor((ij[:, 0] * pe.fn[1] + ij[:, 1]).astype(np.int32), device='cuda')
            self._pe = pe
        return self._pe

    def control_grid(self, removed: np.ndarray):
        """The count grid of the map without the objects ``removed`` (bool (M,)): the cells of the method's grid, the
        removed objects taken out of their cells (the same kernel arguments otherwise)."""
        import torch
        from ellipse_recog.gpu.count_grid import local_grid
        g0 = self.be.objects
        if self._grid0 is None:
            g = local_grid(self.xm, float(self.be.cfg.count_radius))
            if not (np.array_equal(g['oid'], g0.ids.cpu().numpy()) and np.array_equal(g['ocount'], g0.count.cpu().numpy())):
                raise RuntimeError('the host copy of the count grid differs from the method grid')
            self._grid0 = g
        g = self._grid0
        keep = ~removed[g['oid']]
        cum = np.r_[0, np.cumsum(keep)]
        start = g['ostart']
        cnt = cum[start + g['ocount']] - cum[start]
        out = copy.copy(g0)
        dev = g0.ids.device
        out.ids = torch.as_tensor(g['oid'][keep], dtype=torch.int64, device=dev)
        out.start = torch.as_tensor(cum[start].astype(np.int64), device=dev)
        out.count = torch.as_tensor(cnt.astype(np.int64), device=dev)
        return out

    def shift_counts(self, R, t, x_np: np.ndarray, shifts=None, grid=None) -> np.ndarray:
        """Counts of the engine's count rule of the query at (R, t + shift) (``kernels_tri.shift_counts``)."""
        import torch
        from ellipse_recog.core.decision import NFA_SHIFTS
        from ellipse_recog.gpu.kernels_tri import shift_counts
        sh = NFA_SHIFTS if shifts is None else shifts
        xq = torch.as_tensor(np.asarray(x_np, np.float64), device='cuda')       # not be.upload (one pinned buffer)
        return shift_counts(np.asarray(R, np.float64), np.asarray(t, np.float64), sh, xq,
                            self.be.objects if grid is None else grid)

    # ---- B-bin lists (the satellite work's verification of many vote bins, aerial/pieces.run_piece) ----
    def lists(self, x_np: np.ndarray, B: int = 512, T_true=None, removed=None, cap=None, oracle_count: bool = True):
        """All candidates of the query (``cap`` None: no cap), both vote grids, the first ``B`` bins in the stable
        choose order verified in batches of 64 (members, pooled fit, regroup, count, final fit). ``removed`` (bool (M,),
        the not-in-map control): candidates whose map triple holds a removed object are dropped and the count grid
        has no removed object. ``T_true``: ORACLE numbers (evaluation only; never used by the steps above).
        Returns a dict of numbers and per-group arrays in choose order."""
        import torch
        from ellipse_recog.aerial.pieces import (_member, _oracle_count, _verify, bin_centres, cand_keys,
                                                 choose_lattice)
        from ellipse_recog.gpu import kernels_scale as KS
        be = self.be
        pe = self.pe()
        cfg, opt = be.cfg, be.opt
        N = len(x_np)
        out = dict(n=N, candidates=0, candidates_kept=0, fits=0, bins=0, chosen=0, ms=0.0, ms_lookup=0.0,
                   ms_vote=0.0, ms_choose=0.0, ms_verify=0.0)
        grid_ctl = None
        saved = be.objects
        if removed is not None:
            grid_ctl = self.control_grid(removed)
            be.objects = grid_ctl
        try:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            if N < max(int(opt['min_landmarks']), 4):
                return out
            x = be.upload(np.asarray(x_np, np.float64))
            pool, ntup = be.pool(x)
            h, good = be.descriptors(x, pool, ntup)
            cand, n_all = be.grid.candidates(h, good, None, nper=6)
            out['candidates'] = int(n_all)
            if removed is not None and len(cand):
                rem = torch.as_tensor(removed, device=x.device)
                rows = (cand & 0xFFFFFFFF).long()
                cand = cand[~rem[be.mtup[rows].long()].any(1)]
            if cap is not None and len(cand) > cap:
                cand = cand[:cap]
            out['candidates_kept'] = n = len(cand)
            torch.cuda.synchronize()
            out['ms_lookup'] = (time.perf_counter() - t0) * 1e3
            if not n:
                return out
            ok = torch.empty(n, dtype=torch.int32, device=x.device)
            nfits = torch.zeros(1, dtype=torch.int64, device=x.device)
            inv_cell, inv_ang = 1.0 / float(cfg.vote_cell), 1.0 / be.ang_step
            (ub0, v0), (ub1, v1) = [KS.grid_votes(cand, ok, nfits, g, g == 1, pool, x, be.grid.tup, be.xm,
                                                  float(cfg.fit_radius), inv_cell, inv_ang, be.n_ang) for g in (0, 1)]
            out['fits'] = int(nfits.item())
            out['bins'] = len(ub0) + len(ub1)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            out['ms_vote'] = (t1 - t0) * 1e3 - out['ms_lookup']
            if not len(ub0):
                out['ms'] = (t1 - t0) * 1e3
                return out
            cell, ang = float(cfg.vote_cell), be.ang_step
            gkey, gv = choose_lattice(ub0, v0, ub1, v1, B, be.n_ang, 'stable')
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            out['ms_choose'] = (t2 - t1) * 1e3
            G = len(gkey)
            D = float(np.sqrt((np.asarray(x_np, np.float64) ** 2).sum(1)).max()) + float(opt['regroup']) + 1e-6
            k0, k1, m0 = cand_keys(be, cand, pool, x)
            gs = torch.sort(gkey).values
            mem = torch.nonzero(_member(k0, gs) | _member(k1, gs))[:, 0]
            del k0, k1
            cid = pe.objcell[m0.long()]
            del m0
            outs, vts = [], []
            for s in range(0, G, 64):
                o, v, _, _ = _verify(pe, x, pool, cand, ok, gkey[s:s + 64].contiguous(), N, mem, cid, D)
                outs.append(o)
                vts.append(v)
            go = np.concatenate(outs) if outs else np.zeros((0, 27))
            torch.cuda.synchronize()
            t3 = time.perf_counter()
            out['ms_verify'] = (t3 - t2) * 1e3
            out['ms'] = (t3 - t0) * 1e3
            out.update(chosen=G, g_count=go[:, 1].astype(np.int64), g_votes=np.concatenate(vts).astype(np.int64),
                       g_pairs=go[:, 0].astype(np.int64), g_R_pool=go[:, 3:12].reshape(-1, 3, 3).copy(),
                       g_t_pool=go[:, 12:15].copy(), g_R=go[:, 15:24].reshape(-1, 3, 3).copy(),
                       g_t=go[:, 24:27].copy(), g_bvotes=gv.cpu().numpy().astype(np.int64),
                       g_key=gkey.cpu().numpy())
            if T_true is not None:                         # ---- ORACLE numbers (evaluation only)
                Tt = np.asarray(T_true, np.float64)
                tt, Rt = Tt[:3, 3], Tt[:3, :3]
                ht = math.atan2(Rt[1, 0], Rt[0, 0])
                best = 0
                for ub, v in ((ub0, v0), (ub1, v1)):
                    nr = near_bins(bin_centres(ub, cell, ang), tt, ht, cell, ang)
                    if bool(nr.any()):
                        best = max(best, int(v[nr].max().item()))
                out['votes_true'] = best
                out['n_more'] = int((v0 > best).sum().item() + (v1 > best).sum().item()) if best > 0 else -1
                nr = near_bins(bin_centres(gkey, cell, ang), tt, ht, cell, ang)
                out['rank_chosen'] = int(torch.nonzero(nr)[0, 0].item()) if bool(nr.any()) else -1
                if oracle_count:
                    oc = _oracle_count(pe, x, pool, cand, ok, Rt, tt, N, cid, D)
                    out['oc_pairs'], out['oc_count'] = int(oc[0]), int(oc[1])
                    out['oc_t'], out['oc_head'] = np.asarray(oc[2]), float(oc[3])
            del cand, ok, ub0, v0, ub1, v1, pool, x, cid, mem
            return out
        finally:
            be.objects = saved


def near_bins(c, t_true, head_true: float, cell: float, ang: float):
    """Bins (centres c (n, 4): x, y, z, heading) within one cell in x, y and z and one heading step of the true pose
    (evaluation only)."""
    import torch
    d = torch.remainder(c[:, 3] - head_true, 2 * math.pi)
    d = torch.minimum(d, 2 * math.pi - d)
    return (((c[:, 0] - t_true[0]).abs() <= cell) & ((c[:, 1] - t_true[1]).abs() <= cell)
            & ((c[:, 2] - t_true[2]).abs() <= cell) & (d <= ang))


def true_groups(R, t, T_true) -> np.ndarray:
    """(G,) bool: groups within 2 m and 5 deg of the truth (ORACLE; final pose of each group)."""
    Tt = np.asarray(T_true, np.float64)
    te = np.linalg.norm(np.asarray(t) - Tt[:3, 3], axis=1)
    from ellipse_recog.geometry import rotation_angle_deg
    re = np.array([rotation_angle_deg(np.asarray(r).T @ Tt[:3, :3]) for r in R])
    return (te <= FOUND_M) & (re <= FOUND_DEG)


# ---- decisions on a group list (the engine's rule; variants: order by tail, B prefixes) --------------------------------
def top_of(count, votes, t, n: int, chance, order: str) -> int:
    """Top group of a list: 'count' (the engine: count, ties votes) or 'tail' (the binomial tail of the count at the
    chance rate of the group's place, ties count, votes)."""
    count, votes = np.asarray(count, np.float64), np.asarray(votes, np.float64)
    if order == 'count':
        return int(np.lexsort((-votes, -count))[0])
    from ellipse_recog.core.decision import chance_at
    p = np.array([chance_at(chance, tt) for tt in np.asarray(t)])
    tl = tail(count, n, p)
    return int(np.lexsort((-votes, -count, -tl))[0])


def decide(count, votes, t, top: int, n: int, H: int, n_views: int, p: float, shc) -> dict:
    """The engine's decision without a line (core/decision.decide_nfa) for a given top group: ratio against the best
    count farther than 5 m, the bound with H tests (at least the map views) and the local term of ``shc`` (the counts
    at the 32 shifted poses; None: no local term)."""
    from ellipse_recog.core.decision import log10_local, log10_nfa
    count = np.asarray(count, np.int64)
    t = np.asarray(t, np.float64)
    far = np.linalg.norm(t[:, :2] - t[top, :2], axis=1) > 5.0
    k, k2 = int(count[top]), (int(count[far].max()) if far.any() else 0)
    base = log10_nfa(k, int(n), float(p), max(int(H), int(n_views)))
    loc = log10_local(k, int(n), shc) if shc is not None else -np.inf
    lnfa = float(np.logaddexp(base * math.log(10), loc * math.log(10)) / math.log(10)) if np.isfinite(loc) else base
    ratio_ok = k > 0 and k >= 3.0 * max(k2, 1)
    bound_ok = k > 0 and lnfa < -2.0
    return dict(top=top, k=k, k_far=k2, base=base, local=loc, lnfa=lnfa, ratio_ok=bool(ratio_ok),
                bound_ok=bool(bound_ok), base_ok=bool(k > 0 and base < -2.0), accepted=bool(ratio_ok and bound_ok))


def object_counts(levels, x, poses, removed_level=None) -> np.ndarray:
    """``LevelBackend.object_counts`` (the object check), with level objects ``removed_level`` (bool) taken out of the
    map (the not-in-map control). Same rule and order as the method's."""
    from ellipse_recog.core.levels import objects_of, wrap
    objs, at = objects_of(np.asarray(x, np.float64), levels.lv['rule'], *levels.rule1)
    out = np.zeros(len(poses), np.int64)
    if not len(objs):
        return out
    tol, stol = float(levels.lv['key_tol']), float(levels.lv['shape_tol'])
    otol = math.radians(float(levels.lv['orient_deg']))
    for k, (R, t) in enumerate(poses):
        R = np.asarray(R, np.float64)
        p = at['centroid'] @ R.T + np.asarray(t, np.float64)
        yaw = math.atan2(R[1, 0], R[0, 0])
        cand = levels.otree.query_ball_point(p, tol)
        used = set()
        for i, js in enumerate(cand):
            for j in js:
                if j in used or (removed_level is not None and removed_level[j]):
                    continue
                if np.linalg.norm(at['shape'][i] - levels.oshape[j]) > stol:
                    continue
                if float(wrap(at['orient'][i] + yaw - levels.oorient[j], math.pi)) > otol:
                    continue
                used.add(j)
                break
        out[k] = len(used)
    return out


def objcheck_accepts(oc: np.ndarray, t: np.ndarray, top: int) -> bool:
    """The object check of the reference: the top group's object count passes the ratio (3) against the best object
    count of a group farther than 5 m."""
    far = np.linalg.norm(np.asarray(t)[:, :2] - np.asarray(t)[top, :2], axis=1) > 5.0
    ocf = int(oc[far].max()) if far.any() else 0
    return bool(oc[top] > 0 and oc[top] >= 3.0 * max(ocf, 1))
