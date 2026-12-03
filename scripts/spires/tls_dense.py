"""Round 9 of the TLS bench: check of the top hypotheses with the points of the query (docs/spires_tls_bench.md,
section 18). OFFLINE on stored hypothesis lists; no engine change. The reported pose is the hypothesis pose of the
vote, unchanged (no ICP, no refinement).

  hyps    --split S --det objects [--grow]   top K groups of the vote (pose, count, votes, chance, bound) of every
                                             query, single view or growing horizon (round-7 values), forms B and Bc
  qpts    --split S                          points of the query (1 s submap and single scan; 0.25 m voxels, 1-60 m
                                             from the sensor) and the range image of the query scan
  score   --split S [--grow]                 dense scores of every stored hypothesis against the TLS cloud of the
                                             map site (own site; control: another site)
  table   --split tune                       ORACLE table and decision rules with leave-one-sequence-out
  apply   --split val                        the frozen rule (FROZEN, section 18.0)

Scores of a hypothesis (pose T = (R R_lev, t): scan frame to map):
  s1    share of the query points within tau of the TLS cloud (0.05 m voxels; nearest neighbour), for tau 0.15, 0.3,
        0.5 m and tau = 0.15 m + range x tan(2 deg); query points within 20, 40, 60 m; all points or the points above
        the ground (levelled height > ground + 0.5 m)
  s1tol maximum of s1 over 27 pose offsets (x, y -0.4 / 0 / +0.4 m, heading -1.5 / 0 / +1.5 deg; 2,000 points);
        the reported pose stays unchanged
  s2    free space: TLS points (0.5 m voxels) within 40 m of the pose, put into the range image of the query scan
        (64 rows over -52.1..52.1 deg, 1 deg columns, nearest return of the cell, returns below 1 m ignored): share
        of them in front of the measured surface by more than 0.3 m + 2% of the range (the query looks through the
        map) and share within that margin (agree)
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tls_e2e as E  # noqa: E402

B = E.B
DENSE = E.E2E / 'dense'
QPTS = B.OUT / 'dense_q'
K = 10
VOXEL_Q, RMIN, RMAX = 0.25, 1.0, 60.0
TAUS = (0.15, 0.3, 0.5, 'grow')
RANGES = (20.0, 40.0, 60.0)
SUBSETS = ('all', 'above ground')
EL0, EL1, ROWS, COLS = -52.1, 52.1, 64, 360
FS_RADIUS, FS_MARGIN, FS_SLOPE = 40.0, 0.3, 0.02
OFFS = np.array([(dx, dy, da) for dx in (-0.4, 0, 0.4) for dy in (-0.4, 0, 0.4) for da in (-1.5, 0, 1.5)])
N_TOL = 2000
N_S1 = 8000                          # part 2: fixed subsample of the query points for s1
# Frozen rules (section 18.0, written before the validation run): per variant and score (without / with the
# tolerance variant) the rule and selection with 0 false answers in the leave-one-sequence-out check, else the fewest
# (wrong places + control answers), ties: the most found on tuning. Score: s1, tau 0.3 m, 60 m, above the ground.
_S1, _S1T = ('s1', 1, 2, 1), ('s1tol', 1, 2, 1)
FROZEN = [
    dict(spec='objects', groups=8, grow=False, rule='b', key=_S1, theta=0.65, delta=0.2),
    dict(spec='objects', groups=8, grow=False, rule='b', key=_S1T, theta=0.75, delta=0.25),
    dict(spec='objects+topview@r03', groups=50, grow=False, rule='a', key=_S1, theta=0.75, delta=0.05),
    dict(spec='objects+topview@r03', groups=50, grow=False, rule='a', key=_S1T, theta=0.75, delta=0.05),
    dict(spec='objects+topview@r03#64', groups=50, grow=True, rule='b', key=_S1, theta=0.7, delta=0.05),
    dict(spec='objects+topview@r03#64', groups=50, grow=True, rule='a', key=_S1T, theta=0.75, delta=0.05),
]


def stem(split: str, spec: str = 'objects', groups: int = 8, cloud: str = 'sub') -> str:
    """File stem of a hypothesis generator: the reference (objects, 8 groups) or a landmark union of the candidate
    study (cand_cover.py, its maps of the 5 m grid) with a longer list."""
    return f'{split}_objects_sub' if (spec, groups, cloud) == ('objects', 8, 'sub') else \
        f'{split}_{spec}_g{groups}_{cloud}'


OTHER2 = {B.CC: B.OQ, B.KC: B.CC, B.OQ: B.KC}          # part 2: the second other site of the control queries


def map_site(site: str, form: str) -> str:
    """Map site of a form: B the own site; Bc the other site of tls_e2e (OTHER); Bc2 the remaining site."""
    return {'B': site, 'Bc': E.OTHER[site], 'Bc2': OTHER2[site]}[form]


def _hyp_record(m, x, extra, k=K):
    """Top K groups of the vote and the decision of the reference rule (no ground truth)."""
    from ellipse_recog.core.decision import chance_at, log10_nfa
    t1 = time.perf_counter()
    res = m.run_backend(x)
    best, score, det = m._decide(res, x)
    dt = time.perf_counter() - t1
    rec = dict(n=len(x), accepted=best is not None, t_s=dt, **extra)
    if res.get('groups'):
        order = np.lexsort((-res['votes'], -res['count']))[:k]
        H = max(int(res.get('fits', 0)), int(getattr(m, 'n_views', 0) or 0))
        p = [float(chance_at(m.chance, res['t'][i])) for i in order]
        rec.update(R=res['R'][order].copy(), t=res['t'][order].copy(), count=res['count'][order].copy(),
                   votes=res['votes'][order].copy(), p=np.array(p),
                   bound=np.array([log10_nfa(int(res['count'][i]), len(x), pi, H) for i, pi in zip(order, p)]),
                   ratio_ok=bool(det.get('ratio_ok', False)), bound_ok=bool(det.get('bound_ok', False)),
                   count_far=int(det.get('count_far', 0)), log10_nfa=float(det.get('log10_nfa', np.nan)))
    return rec


def cmd_hyps(a):
    import torch
    from ellipse_recog.api import make_method
    import cand_cover as CC
    CC.register(a.spec)
    cfg = tomllib.loads(E.CONFIG.read_text())['methods']
    if a.groups != 8:
        cfg[E.TRI] = E._deep_merge(cfg[E.TRI], {'engine': {'groups': a.groups}})
    DENSE.mkdir(parents=True, exist_ok=True)
    Q = E.queries(a.split)
    tag = '_grow' if a.grow else ''
    for form in a.forms:
        out = DENSE / f'{stem(a.split, a.spec, a.groups, a.clouds[0])}_{form}_hyps{tag}{a.suffix}.pkl'
        if out.exists():
            continue
        if a.grow:                                      # growing horizon of round 7 (frozen: L_max 60 m, d 10 m)
            V = B.views_items(a.split)
            hz = E._horizon_grow(Q, V, 60.0, 10.0)
            odo = {s: B.odometry(s) for s in Q['sequence'].unique()}
        rows, cache = [], {}

        def raw(uid):                                   # query-side landmarks of the spec (caps '#N'), scan frame
            if uid not in cache:
                cache[uid] = CC.lm_raw(a.spec, a.clouds[0], uid)
            return cache[uid]
        for site, g in Q.groupby('site'):
            ms = map_site(site, form)
            p = dict(cfg[E.TRI])
            m = make_method(p.pop('method'), p)
            m.load_map(CC.build_map(a.spec, ms, f'v5{a.clouds[0]}'))
            for r in g.itertuples():
                Rq = B.level_rotation(np.load(B.OUT / 'chain' / f'{r.uid}.npz')['up'])
                extra = dict(uid=r.uid, sequence=r.sequence, site=site, map_site=ms, env=r.env, Rlev=Rq)
                pts = [raw(r.uid)]
                if a.grow:
                    Tq = odo[r.sequence]['T'][int(r.scan)]
                    h = hz[r.uid]
                    for vu, vs in h[1]:
                        Tqv = np.linalg.inv(Tq) @ odo[r.sequence]['T'][vs]
                        x, s_, sz, tg = raw(vu)
                        pts.append((x @ Tqv[:3, :3].T + Tqv[:3, 3], s_, sz, tg))
                    extra.update(views=1 + len(h[1]), avail=h[2])
                cat = [np.concatenate([p_[i] for p_ in pts]) for i in range(4)]
                cat[0] = cat[0] @ Rq.T
                lm = CC.to_landmarks(a.spec, *cat)
                m._set_query_tag(lm)
                ends = np.cumsum([len(p_[0]) for p_ in pts])
                views = [(int(e - len(p_[0])), int(e)) for p_, e in zip(pts, ends) if len(p_[0])]
                m.query_views = views if len(views) > 1 else None
                rows.append(_hyp_record(m, lm.xyz.astype(np.float64), extra, a.k))
                m.query_views = None
            del m
            gc.collect()
            torch.cuda.empty_cache()
        pd.DataFrame(rows).to_pickle(out)
        print(f'{out.name}: {len(rows)} rows', flush=True)


def _range_image(p: np.ndarray) -> np.ndarray:
    """Nearest return per cell (rows by elevation, 1 deg columns) of points in the scan frame; inf: no return."""
    r = np.linalg.norm(p, axis=1)
    ok = r >= RMIN
    p, r = p[ok], r[ok]
    row = np.floor((np.degrees(np.arcsin(np.clip(p[:, 2] / r, -1, 1))) - EL0) / (EL1 - EL0) * ROWS).astype(np.int64)
    col = np.minimum(((np.arctan2(p[:, 1], p[:, 0]) + np.pi) / (2 * np.pi) * COLS).astype(np.int64), COLS - 1)
    ok = (row >= 0) & (row < ROWS)
    img = np.full(ROWS * COLS, np.inf)
    np.minimum.at(img, row[ok] * COLS + col[ok], r[ok])
    return img.reshape(ROWS, COLS).astype(np.float32)


def _thin(p: np.ndarray) -> np.ndarray:
    from ellipse_recog.spires_tls import voxel_thin
    r = np.linalg.norm(p, axis=1)
    p = p[(r >= RMIN) & (r <= RMAX)]
    return voxel_thin(p, VOXEL_Q).astype(np.float32)


def _qpts_job(row):
    out = QPTS / f"{row['uid']}.npz"
    if out.exists():
        return 0
    sub, _ = B.load_cloud(row, 'sub')
    scan = B.seq(row['sequence']).points(int(row['scan'])).astype(np.float64)
    tmp = out.with_name(f"{row['uid']}.tmp.npz")
    np.savez(tmp, sub=_thin(sub), scan=_thin(scan), img=_range_image(scan))
    tmp.rename(out)
    return 1


def cmd_qpts(a):
    QPTS.mkdir(parents=True, exist_ok=True)
    rows = E.queries(a.split).to_dict('records')
    t0 = time.perf_counter()
    with ProcessPoolExecutor(a.workers) as ex:
        n = sum(ex.map(_qpts_job, rows, chunksize=8))
    print(f'qpts {a.split}: {n} new of {len(rows)}, {time.perf_counter() - t0:.0f} s', flush=True)


class SiteMap:
    """The TLS cloud of a site for the checks: nearest neighbour tree of the 0.05 m cloud (s1) and of the 0.5 m
    cloud (s2)."""

    def __init__(self, site: str):
        from scipy.spatial import cKDTree
        from ellipse_recog.spires_tls import voxel_thin
        t0 = time.perf_counter()
        x = np.load(B.OUT / 'tls' / f'{site}_005.npz')['xyz'].astype(np.float64)
        self.tree = cKDTree(x, leafsize=32, balanced_tree=False, compact_nodes=False)
        self.n = len(x)
        x2 = voxel_thin(np.load(B.OUT / 'tls' / f'{site}_010.npz')['xyz'].astype(np.float64), 0.5)
        self.x2 = x2
        self.tree2 = cKDTree(x2)
        self.build_s = time.perf_counter() - t0
        self.mb = (self.n * 3 * 8 + self.n * 8 + len(x2) * 32) / 2 ** 20   # points and indices of the trees
        del x


def _s1(d, r, ng, grow_tau):
    """s1 for every (tau, range, subset): array (len(TAUS), len(RANGES), len(SUBSETS))."""
    out = np.zeros((len(TAUS), len(RANGES), len(SUBSETS)))
    for ri, R in enumerate(RANGES):
        inr = r <= R
        for si, sub in enumerate((inr, inr & ng)):
            k = max(int(sub.sum()), 1)
            for ti, tau in enumerate(TAUS):
                thr = grow_tau if tau == 'grow' else tau
                ok = (d <= thr) & sub
                out[ti, ri, si] = ok.sum() / k
    return out


def score_hyp(sm: SiteMap, pts, img, Rlev, R, t, workers: int, rng_idx) -> dict:
    """Dense scores of one hypothesis (scan frame points ``pts``; pose (R, t) of the levelled query in the map)."""
    t0 = time.perf_counter()
    Rm = R @ Rlev
    r = np.linalg.norm(pts, axis=1)
    zl = (pts @ Rlev.T)[:, 2]
    near = r < 15.0
    zg = np.percentile(zl[near], 5) if near.any() else zl.min()
    ng = zl > zg + 0.5
    grow_tau = 0.15 + r * np.tan(np.radians(2.0))
    q = pts @ Rm.T + t
    d, _ = sm.tree.query(q, distance_upper_bound=3.0, workers=workers)
    s1 = _s1(d, r, ng, grow_tau)
    t1 = time.perf_counter()
    # tolerance variant: offsets about the hypothesis position (output pose unchanged)
    qs = q[rng_idx] - t
    rs, ngs, gts = r[rng_idx], ng[rng_idx], grow_tau[rng_idx]
    allq = []
    for dx, dy, da in OFFS:
        c, s = np.cos(np.radians(da)), np.sin(np.radians(da))
        Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        allq.append(qs @ Rz.T + t + np.array([dx, dy, 0.0]))
    dd, _ = sm.tree.query(np.concatenate(allq), distance_upper_bound=3.0, workers=workers)
    dd = dd.reshape(len(OFFS), -1)
    s1tol = np.max([_s1(dd[o], rs, ngs, gts) for o in range(len(OFFS))], axis=0)
    t2 = time.perf_counter()
    # free space against the range image of the query scan
    idx = sm.tree2.query_ball_point(t, FS_RADIUS, return_sorted=False)
    fs = dict(fs_n=0, fs_viol=np.nan, fs_agree=np.nan)
    if len(idx):
        pm = (sm.x2[np.asarray(idx)] - t) @ Rm                   # map points in the scan frame
        rm = np.linalg.norm(pm, axis=1)
        ok = rm >= RMIN
        pm, rm = pm[ok], rm[ok]
        row = np.floor((np.degrees(np.arcsin(np.clip(pm[:, 2] / rm, -1, 1))) - EL0) / (EL1 - EL0) * ROWS).astype(int)
        col = np.minimum(((np.arctan2(pm[:, 1], pm[:, 0]) + np.pi) / (2 * np.pi) * COLS).astype(int), COLS - 1)
        ok = (row >= 0) & (row < ROWS)
        rq = np.full(len(rm), np.inf)
        rq[ok] = img[row[ok], col[ok]]
        v = np.isfinite(rq)
        if v.any():
            tol = FS_MARGIN + FS_SLOPE * rm[v]
            fs = dict(fs_n=int(v.sum()), fs_viol=float((rm[v] < rq[v] - tol).mean()),
                      fs_agree=float((np.abs(rm[v] - rq[v]) <= tol).mean()))
    return dict(s1=s1, s1tol=s1tol, **fs, t_s1=t1 - t0, t_tol=t2 - t1, t_fs=time.perf_counter() - t2)


def evidence(pts: np.ndarray, Rlev: np.ndarray) -> dict:
    """Minimum-evidence quantities of a query (no hypothesis): points above the ground within 60 m, azimuth sectors
    (10 deg) holding at least 10 of them, and the ratio of the smaller to the larger eigenvalue of their horizontal
    spread (about 0 for one flat wall seen from the side)."""
    r = np.linalg.norm(pts, axis=1)
    pl = pts @ Rlev.T
    near = r < 15.0
    zg = np.percentile(pl[near, 2], 5) if near.any() else pl[:, 2].min()
    ab = (pl[:, 2] > zg + 0.5) & (r <= 60.0)
    q = pl[ab, :2]
    if len(q) < 3:
        return dict(n_above=int(len(q)), sectors=0, eig_ratio=0.0, zg=float(zg))
    az = np.floor((np.arctan2(q[:, 1], q[:, 0]) + np.pi) / (2 * np.pi) * 36).astype(int) % 36
    ev = np.linalg.eigvalsh(np.cov(q.T))
    return dict(n_above=int(len(q)), sectors=int((np.bincount(az, minlength=36) >= 10).sum()),
                eig_ratio=float(ev[0] / max(ev[1], 1e-9)), zg=float(zg))


def score2_hyp(sm: SiteMap, pts, img, Rlev, R, t, zg, sel_s1, sel_tol, workers: int) -> dict:
    """Part 2: s1 (tau 0.15 / 0.3 m, above the ground, 60 m; on a fixed subsample) and its tolerance variant, s1 of
    the high points (more than 4 m above the ground), and the reverse check: TLS points above the ground within 40 m
    of the pose in the range image of the query scan: confirmed (within 0.3 m + 2% of the range of the measured
    surface), free (in front of it: the query looks through them), no return (cell without a return), occluded
    (behind it; not counted)."""
    Rm = R @ Rlev
    t0 = time.perf_counter()
    p = pts[sel_s1]
    r = np.linalg.norm(p, axis=1)
    zl = (p @ Rlev.T)[:, 2]
    ab = (zl > zg + 0.5) & (r <= 60.0)
    hi = (zl > zg + 4.0) & (r <= 60.0)
    d, _ = sm.tree.query(p @ Rm.T + t, distance_upper_bound=1.0, workers=workers)
    out = dict(s1_30=float((d[ab] <= 0.3).mean()) if ab.any() else 0.0,
               s1_15=float((d[ab] <= 0.15).mean()) if ab.any() else 0.0,
               s1_hi=float((d[hi] <= 0.3).mean()) if hi.any() else 0.0, n_hi=int(hi.sum()))
    t1 = time.perf_counter()
    p = pts[sel_tol]
    r = np.linalg.norm(p, axis=1)
    ab = ((p @ Rlev.T)[:, 2] > zg + 0.5) & (r <= 60.0)
    qs = p[ab] @ Rm.T
    allq = []
    for dx, dy, da in OFFS:
        c, s_ = np.cos(np.radians(da)), np.sin(np.radians(da))
        allq.append(qs @ np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]]).T + t + np.array([dx, dy, 0.0]))
    dd, _ = sm.tree.query(np.concatenate(allq), distance_upper_bound=1.0, workers=workers)
    out['s1tol_30'] = float((dd.reshape(len(OFFS), -1) <= 0.3).mean(1).max()) if len(qs) else 0.0
    t2 = time.perf_counter()
    idx = sm.tree2.query_ball_point(t, FS_RADIUS, return_sorted=False)
    cnt = dict(conf=0, free=0, noret=0, occl=0)
    if len(idx):
        pm = (sm.x2[np.asarray(idx)] - t) @ Rm                   # map points in the scan frame
        rm = np.linalg.norm(pm, axis=1)
        zlm = (pm @ Rlev.T)[:, 2]
        ok = (rm >= RMIN) & (zlm > zg + 0.5)
        pm, rm = pm[ok], rm[ok]
        row = np.floor((np.degrees(np.arcsin(np.clip(pm[:, 2] / rm, -1, 1))) - EL0) / (EL1 - EL0) * ROWS).astype(int)
        col = np.minimum(((np.arctan2(pm[:, 1], pm[:, 0]) + np.pi) / (2 * np.pi) * COLS).astype(int), COLS - 1)
        ok = (row >= 0) & (row < ROWS)
        rm, rq = rm[ok], img[row[ok], col[ok]].astype(np.float64)
        tol = FS_MARGIN + FS_SLOPE * rm
        fin = np.isfinite(rq)
        cnt = dict(conf=int((fin & (np.abs(rm - rq) <= tol)).sum()), free=int((fin & (rm < rq - tol)).sum()),
                   noret=int((~fin).sum()), occl=int((fin & (rm > rq + tol)).sum()))
    out.update(cnt, t_s1=t1 - t0, t_tol=t2 - t1, t_fs=time.perf_counter() - t2)
    return out


def cmd_score2(a):
    """Part 2 scores (score2_hyp) of the top 5 hypotheses of every query of the forms; one row per hypothesis."""
    tag = '_grow' if a.grow else ''
    st = stem(a.split, a.spec, a.groups, a.clouds[0])
    for form in a.forms:
        out = DENSE / f'{st}_{form}_two{tag}.pkl'
        if out.exists():
            continue
        H = pd.read_pickle(DENSE / f'{st}_{form}_hyps{tag}.pkl')
        rows = []
        for ms, g in H.groupby('map_site'):
            sm = SiteMap(ms)
            print(f'{form} map {ms}: {sm.n} points, {sm.build_s:.1f} s, {sm.mb:.0f} MB', flush=True)
            for r in g.to_dict('records'):
                if not isinstance(r.get('t'), np.ndarray):
                    continue
                z = np.load(QPTS / f"{r['uid']}.npz")
                pts = z[a.clouds[0]].astype(np.float64)
                Rlev = np.asarray(r['Rlev'])
                ev = evidence(pts, Rlev)
                rng = np.random.default_rng(0)
                sel_s1 = rng.choice(len(pts), min(N_S1, len(pts)), replace=False)
                sel_tol = rng.choice(len(pts), min(N_TOL, len(pts)), replace=False)
                for i in range(min(len(r['t']), 5)):
                    s = score2_hyp(sm, pts, z['img'], Rlev, r['R'][i], r['t'][i], ev['zg'], sel_s1, sel_tol, a.threads)
                    rows.append(dict(uid=r['uid'], k=i, **ev, **s))
            del sm
            gc.collect()
        pd.DataFrame(rows).to_pickle(out)
        print(f'{out.name}: {len(rows)} rows', flush=True)


def cmd_score(a):
    tag = '_grow' if a.grow else ''
    Q = E.queries(a.split).set_index('uid')
    for form in a.forms:
        out = DENSE / f'{stem(a.split, a.spec, a.groups, a.clouds[0])}_{form}_dense{tag}.pkl'
        if out.exists():
            continue
        H = pd.read_pickle(DENSE / f'{stem(a.split, a.spec, a.groups, a.clouds[0])}_{form}_hyps{tag}.pkl')
        rows, info = [], []
        for ms, g in H.groupby('map_site'):
            sm = SiteMap(ms)
            info.append(dict(site=ms, points=sm.n, build_s=sm.build_s, mb=sm.mb))
            print(f'{form} map {ms}: {sm.n} points, {sm.build_s:.1f} s, {sm.mb:.0f} MB', flush=True)
            for r in g.to_dict('records'):
                if not isinstance(r.get('t'), np.ndarray):
                    rows.append(dict(uid=r['uid'], k=0))
                    continue
                z = np.load(QPTS / f"{r['uid']}.npz")
                for cloud in a.clouds:
                    pts = z[cloud].astype(np.float64)
                    rng = np.random.default_rng(0)
                    sel = rng.choice(len(pts), min(N_TOL, len(pts)), replace=False)
                    for i in range(len(r['t'])):
                        t0 = time.perf_counter()
                        s = score_hyp(sm, pts, z['img'], np.asarray(r['Rlev']), r['R'][i], r['t'][i], a.threads, sel)
                        rows.append(dict(uid=r['uid'], cloud=cloud, k=i, t_s=time.perf_counter() - t0,
                                         npts=len(pts), **s))
            del sm
            gc.collect()
        pd.DataFrame(rows).to_pickle(out)
        pd.DataFrame(info).to_csv(DENSE / f'{stem(a.split, a.spec, a.groups, a.clouds[0])}_{form}_mapinfo{tag}.csv',
                                  index=False)
        print(f'{out.name}: {len(rows)} rows', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['hyps', 'qpts', 'score', 'score2', 'table', 'table2', 'apply'])
    ap.add_argument('--split', default='tune')
    ap.add_argument('--spec', default='objects', help='landmarks: objects or a union of cand_cover.py')
    ap.add_argument('--groups', type=int, default=8, help='engine.groups (8: the reference configuration)')
    ap.add_argument('--k', type=int, default=K, help='hypotheses kept per query')
    ap.add_argument('--suffix', default='', help='hyps: suffix of the output name (round 10: _k50)')
    ap.add_argument('--forms', nargs='+', default=['B', 'Bc'])
    ap.add_argument('--clouds', nargs='+', default=['sub'])
    ap.add_argument('--grow', action='store_true')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--key', default='', help='table: score key, e.g. s1,1,1,1 (kind, tau, range, subset indices)')
    ap.add_argument('--keys2', nargs='+', default=['S1', 'S2', 'S3', 'S4', 'S1t', 'S3t', 'S4t'], help='table2: scores')
    ap.add_argument('--evidence', nargs='+', default=['0,0'], help='table2: minimum points above ground,sectors')
    a = ap.parse_args()
    a.evidence = [tuple(int(v) for v in e.split(',')) for e in a.evidence]
    a.key = tuple(int(v) if v.isdigit() else v for v in a.key.split(',')) if a.key else None
    if a.cmd in ('table', 'apply'):
        import tls_dense_rules as RU
        {'table': RU.cmd_table, 'apply': RU.cmd_apply}[a.cmd](a)
        return
    if a.cmd == 'table2':
        import tls_dense_part2 as P2
        P2.cmd_table2(a)
        return
    {'hyps': cmd_hyps, 'qpts': cmd_qpts, 'score': cmd_score, 'score2': cmd_score2}[a.cmd](a)


if __name__ == '__main__':
    main()
