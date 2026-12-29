"""Hard out-of-map check with a map rebuilt without the place (docs/proof/cut_map.md; review findings F6, F12).

A map drive is cut: contiguous stretches of its route are chosen by a fixed seed, every map keyframe within R_CUT of a
keyframe of a stretch is removed, the map and both map-only steps (single-scan views, accumulated views) are built
again from the kept keyframes, and every query of the set runs on the cut map with the frozen final design. Queries
on the cut road with no kept map landmark within 50 m are out-of-map queries: every answer is a false answer. The
other queries measure the loss by the cut. The full map, rebuilt by the same code, is the check: it must give the
stored map, the stored statistics and the stored rows.

  cut_map.py plan                               stretches and removed keyframes (evaluator: map poses only), queries
  cut_map.py build --cfg C                      map of config C and its map-only files (single, acc)
  cut_map.py run --cfg C --mode single|acc --part k --nparts n
                                                queries of part k on the map of C (method side: uid, scan, odometry)
  cut_map.py clean --cfg C                      delete the map folder and engine cache of C (statistics stay)
  cut_map.py table                              evaluation (reads the truth), tables to OUT/table.json

Configs: <ds>_full, <ds>_c200 (stretches of 200 m), <ds>_c500 (stretches of 500 m); ds = nclt (map 2012-01-15,
queries: the six NCLT test sessions) or glen (Road Trip city route, map 2020-11-26-13-58, its 33 query drives).
No change under src/; engine, thresholds and the decision are the frozen final design.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
os.environ.setdefault('KITTI_POSES', 'semantic')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BIG = Path('/media/leonard/T9/ellipse-recog/cut_map')
OUT = ROOT / 'data' / 'work' / 'demos' / 'proof' / 'cut_map'
LB = ROOT / 'data' / 'work' / 'demos' / 'lidar_benchmarks'
SEED = 20261226
LENGTHS = (200, 500)          # stretch length along the map route (m)
N_STRETCH = 5                 # at most this many stretches per config
MAX_SHARE = 0.4               # removed keyframes at most this share of the map
ON_ROAD = 10.0                # a query is on the cut road if its nearest full-map keyframe is removed and within this
OUT_DIST = 50.0               # out-of-map: no kept map landmark within this of the true position
BANDS = (15.0, 30.0, 50.0)
STRICT_ACC = 110.0            # accumulated query, strict class: OUT_DIST + window length 60 m
NCLT_MAP = '2012-01-15'


# ---- data sets -------------------------------------------------------------------------------------------------------
def full_wd(ds):
    if ds == 'nclt':
        return LB / 'nclt_diag' / 'lm_test2' / 'map'
    return ROOT / 'data' / 'work' / 'demos' / 'boreas_rt' / 'maps' / 'rt_glen_map' / 'map'


def cfg_wd(cfg):
    return BIG / 'maps' / cfg / 'map'


def engine_cache(cfg):
    return BIG / 'demos' / 'boreas' / 'engine'


class NcltSet:
    name = 'nclt'

    def __init__(self):
        sys.path.insert(0, str(ROOT / 'scripts' / 'final_f'))
        import ff  # noqa: F401  (paths and modules of the final-design runs)
        import data as Dm
        import lc as L
        self.ff, self.Dm, self.L = ff, Dm, L
        self.D = Dm.dataset('nclt')
        self.kf = Dm.keyframes(self.D.poses(NCLT_MAP), np.arange(self.D.n(NCLT_MAP)), 2.0)

    def method(self):
        return self.L.unified('ours_uf', 'nclt')

    def build(self, lcm, keep, wd):
        return lcm.build(self.D, NCLT_MAP, self.kf[keep], wd)

    def raw(self, lcm, keep, wd):
        import map_null as MN
        return MN.raw_fn(lcm, self.D, NCLT_MAP, self.kf[keep], wd)

    def queries(self):
        d = pd.read_parquet(ROOT / 'data' / 'work' / 'demos' / 'final_f' / 'rows' / 'nclt_ours_uf3.parquet')
        d = d[d['own']].reset_index(drop=True)
        T = np.stack([self.D.poses(s)[int(f)] for s, f in zip(d['seq'], d['frame'])])     # evaluator
        return pd.DataFrame(dict(seq=d['seq'].astype(str), frame=d['frame'].astype(int), stamp=0,
                                 uid=[self.D.uid(s, int(f)) for s, f in zip(d['seq'], d['frame'])],
                                 direction='all', truth=list(T.reshape(len(T), 16))))

    def run(self, lcm, q, mode):
        ex = lcm.m.extract
        rows = []
        for seq, g in q.groupby('seq', sort=False):
            acc = None
            if mode == 'acc':
                fr = g['frame'].astype(int).to_numpy()
                rel = self.ff.odometry_of(self.D, 'nclt', 'nclt', seq, fr, 'A')
                acc = self.L.Accum(lcm, self.ff.Cached(self.D, ex), seq, rel)
            for r in g.itertuples():
                i = int(r.frame)
                p = np.zeros((0, 3), np.float32) if ex.path(r.uid).exists() else self.D.scan(seq, i)
                res = acc.query(i, p, r.uid) if acc is not None else lcm.query(p, r.uid)
                rows.append(row_of(r, res))
        return rows


class GlenSet:
    name = 'glen'

    def __init__(self):
        sys.path.insert(0, str(ROOT / 'scripts' / 'final_f'))
        import ff_rt
        import lc as L
        self.N, self.L = ff_rt.N, L
        self.R = self.N.routes()['glen']
        self.DM, self.P, _ = self.N._map_drive(self.R)

    def method(self):
        return self.N.method()

    def build(self, lcm, keep, wd):
        return lcm.build(self.DM, None, np.arange(self.DM.n())[keep], wd)

    def raw(self, lcm, keep, wd):
        from ellipse_recog.landmarks.base import Landmarks
        K = np.load(wd / 'landmarks.npz')['keyframes']
        idx = np.arange(self.DM.n())[keep]
        if len(K) != len(idx) or np.abs(K[:, :3, 3] - self.P[idx, :3, 3]).max() > 1e-6:
            raise ValueError(f'keyframes of {wd} are not the kept keyframes')
        ex = lcm.m.extract

        def raw(j):
            uid = self.DM.uid(None, int(idx[j]))
            if ex.path(uid).exists():
                return Landmarks.load(ex.path(uid))
            return ex(self.L._frame(uid, self.DM.scan(None, int(idx[j]))))
        return raw

    def queries(self):
        rows = []
        for f in sorted((ROOT / 'data' / 'work' / 'demos' / 'boreas_rt' / 'runs').glob('rt_glen_map__*.jsonl')):
            for ln in f.read_text().splitlines():
                r = json.loads(ln)
                rows.append(dict(seq=r['seq'], frame=int(r['i']), stamp=int(r['stamp']),
                                 uid=f"rt_{r['seq']}_{int(r['stamp'])}", direction=r['direction'],
                                 truth=np.asarray(r['truth'], float)))
        return pd.DataFrame(rows)

    def run(self, lcm, q, mode):
        N, L = self.N, self.L
        ex = lcm.m.extract
        rows = []
        odo = Path('/media/leonard/T9/ellipse-recog/odo_fix/A')
        for seq, g in q.groupby('seq', sort=False):
            if mode == 'acc':
                D = N.FullDrive(seq)
                rel = np.load(odo / f'rel_{seq}.npy')
                acc = L.Accum(lcm, N.CachedViews(D, ex), None, rel)
            for r in g.itertuples():
                if mode == 'acc':
                    i = D.pos.get(int(r.stamp))
                    if i is None or i >= len(rel) or D.uid(None, i) != r.uid:
                        rows.append(dict(seq=r.seq, frame=int(r.frame), uid=r.uid, skip='no scan or odometry step'))
                        continue
                    p = N.EMPTY if ex.path(r.uid).exists() else D.scan(None, i)
                    res = acc.query(int(i), p, r.uid)
                else:
                    p = N.EMPTY if ex.path(r.uid).exists() else N.ListedDrive(r.seq, [int(r.stamp)]).scan(None, 0)
                    res = lcm.query(p, r.uid)
                rows.append(row_of(r, res))
        return rows


def dataset(ds):
    return {'nclt': NcltSet, 'glen': GlenSet}[ds]()


def row_of(r, res):
    pk = res.get('lm_pick')
    sc, ob = res.get('lm_score'), res.get('lm_obj')
    T = res.get('T')
    return dict(seq=r.seq, frame=int(r.frame), uid=r.uid,
                s=None if pk is None or sc is None else float(sc[int(pk)]),
                g=res.get('lm_margin'), o=None if pk is None or ob is None else float(ob[int(pk)]),
                est=None if T is None else [float(v) for v in np.asarray(T).ravel()], views=res.get('views'))


# ---- plan (evaluator: map poses and the extractor's landmark ranges) ---------------------------------------------
def max_range(ds):
    """Largest horizontal distance of a landmark from its keyframe over the extractor output of all map keyframes."""
    from ellipse_recog.landmarks.base import Landmarks
    S = dataset(ds)
    lcm = S.method()
    ex = lcm.m.extract
    if ds == 'nclt':
        uids = [S.D.uid(NCLT_MAP, int(i)) for i in S.kf]
    else:
        uids = [S.DM.uid(None, j) for j in range(S.DM.n())]
    r = 0.0
    for u in uids:
        x = Landmarks.load(ex.path(u)).xyz
        if len(x):
            r = max(r, float(np.hypot(x[:, 0], x[:, 1]).max()))
    return r


def stretches(K, L, rcut, rng):
    """Up to N_STRETCH stretches of length L along the map route (path of the keyframes), start uniform; removed: every
    keyframe within rcut (horizontal) of a keyframe of a stretch; zones of two stretches share no keyframe; the removed
    share stays at most MAX_SHARE. Returns the list of stretches and the removed mask."""
    xy = K[:, :2, 3]
    path = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    rem = np.zeros(len(K), bool)
    out = []
    for _ in range(5000):
        if len(out) >= N_STRETCH:
            break
        s0 = float(rng.uniform(0, path[-1] - L))
        core = np.flatnonzero((path >= s0) & (path <= s0 + L))
        if len(core) < 2 or path[core[-1]] - path[core[0]] < 0.9 * L:     # a gap in the drive: draw again
            continue
        d = np.min(np.hypot(xy[:, None, 0] - xy[None, core, 0], xy[:, None, 1] - xy[None, core, 1]), axis=1)
        zone = d <= rcut
        if (zone & rem).any() or (rem | zone).mean() > MAX_SHARE:
            continue
        rem |= zone
        out.append(dict(start_m=s0, core=[int(core[0]), int(core[-1])], core_kf=int(len(core)), zone_kf=int(zone.sum())))
    return out, rem


def cmd_plan(a):
    plan = {}
    OUT.mkdir(parents=True, exist_ok=True)
    for ds in ('nclt', 'glen'):
        K = np.load(full_wd(ds) / 'landmarks.npz')['keyframes']
        mr = max_range(ds)
        rcut = OUT_DIST + 10.0 * np.ceil(mr / 10.0)
        plan[f'{ds}_full'] = dict(ds=ds, keep=np.ones(len(K), bool).tolist(), stretches=[], rcut=rcut, max_range=mr)
        for L in LENGTHS:
            st, rem = stretches(K, L, rcut, np.random.default_rng([SEED, L]))
            plan[f'{ds}_c{L}'] = dict(ds=ds, keep=(~rem).tolist(), stretches=st, rcut=rcut, max_range=mr, length=L)
            print(ds, L, 'stretches', len(st), 'removed', int(rem.sum()), 'of', len(K), f'({rem.mean():.1%})',
                  'rcut', rcut, flush=True)
        q = dataset(ds).queries()
        q.to_pickle(OUT / f'queries_{ds}.pkl')
        print(ds, 'queries', len(q), flush=True)
    (OUT / 'plan.json').write_text(json.dumps(plan))


def load_plan():
    return json.loads((OUT / 'plan.json').read_text())


# ---- build and map-only steps (map builder: map poses) -----------------------------------------------------------
def stats_file(cfg, mode):
    return BIG / 'stats' / f'{cfg}_{mode}.npz'


def cmd_build(a):
    cfg = a.cfg
    P = load_plan()[cfg]
    S = dataset(P['ds'])
    import map_null as MN
    keep = np.asarray(P['keep'], bool)
    lcm = S.method()
    wd = cfg_wd(cfg)
    t0 = time.perf_counter()
    if not (wd / '.built').exists():
        S.build(lcm, keep, wd)
    tb = time.perf_counter() - t0
    lcm.load(wd)
    log = dict(cfg=cfg, keyframes=int(keep.sum()), build_s=tb)
    z = np.load(wd / 'landmarks.npz')                  # kept landmarks and keyframes, for the evaluation
    (BIG / 'geom').mkdir(parents=True, exist_ok=True)
    np.save(BIG / 'geom' / f'{cfg}_kept_lm.npy', z['xyz'][:, :2])
    np.save(BIG / 'geom' / f'{cfg}_kept_kf.npy', z['keyframes'][:, :2, 3])
    log['landmarks'] = int(len(z['xyz']))
    for mode, accum in (('single', False), ('acc', 'raw')):
        f = stats_file(cfg, mode)
        if f.exists():
            continue
        raw = S.raw(lcm, keep, wd) if accum == 'raw' else None
        lcm.m.lmrule['top'] = 50
        try:
            nrun, dt = MN.run_views(lcm.m, wd, f, 0, tag=f'cut_{cfg}_{mode}', accum=accum, raw=raw)
        finally:
            lcm.m.lmrule['top'] = 5
        log[f'{mode}_views'], log[f'{mode}_s'] = nrun, dt
        print(cfg, mode, nrun, 'views', f'{dt:.0f} s', flush=True)
    print(json.dumps(log), flush=True)
    (BIG / 'logs').mkdir(parents=True, exist_ok=True)
    with open(BIG / 'logs' / 'build.jsonl', 'a') as fh:
        fh.write(json.dumps(log) + '\n')


def cmd_clean(a):
    wd = cfg_wd(a.cfg)
    for c in engine_cache(a.cfg).glob(f'{wd.parent.name}-*'):
        c.unlink()
    shutil.rmtree(wd.parent, ignore_errors=True)
    print('cleaned', a.cfg, flush=True)


# ---- queries (method side: uid, scan or landmark file, odometry guess) ----------------------------------------------
def rows_file(cfg, mode, k, n):
    return BIG / 'rows' / f'{cfg}_{mode}_p{k}of{n}.jsonl'


def cmd_run(a):
    cfg, mode = a.cfg, a.mode
    out = rows_file(cfg, mode, a.part, a.nparts)
    if out.exists():
        print(out, 'exists', flush=True)
        return
    P = load_plan()[cfg]
    S = dataset(P['ds'])
    q = pd.read_pickle(OUT / f"queries_{P['ds']}.pkl")
    q = q.iloc[np.array_split(np.arange(len(q)), a.nparts)[a.part]]
    lcm = S.method()
    wd = cfg_wd(cfg)
    if not (wd / '.built').exists():
        raise SystemExit(f'{wd}: not built')
    lcm.load(wd)
    t0 = time.perf_counter()
    rows = S.run(lcm, q[['seq', 'frame', 'stamp', 'uid']], mode)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp')
    tmp.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    tmp.replace(out)
    print(cfg, mode, a.part, len(rows), f'{time.perf_counter() - t0:.0f} s', flush=True)


# ---- evaluation (reads the truth) ---------------------------------------------------------------------------------
def tails(cfg, mode):
    from ellipse_recog.core import map_statistics as MS
    z = dict(np.load(stats_file(cfg, mode)))
    v = MS.view_statistics(z, window=(mode == 'acc'))
    ok = np.isfinite(v['best'])
    return dict(V=int(ok.sum()), tb=MS.tail_model(v['best'][ok]), tl=MS.tail_model(v['lead'][ok]),
                to=MS.object_tail(v), q99=float(np.quantile(v['best'][ok], 0.99)), n_views=int(z['n_views']))


def load_rows(cfg, mode):
    fs = sorted((BIG / 'rows').glob(f'{cfg}_{mode}_p*.jsonl'))
    rows = [json.loads(x) for f in fs for x in f.read_text().splitlines()]
    return pd.DataFrame(rows)


def evaluate(cfg, mode, q):
    """Rows of one config and mode with S, G, O, F, both decisions, errors and labels."""
    from ellipse_recog.core import map_statistics as MS
    d = load_rows(cfg, mode)
    if not len(d):
        return None
    d = q.merge(d, on=['seq', 'frame', 'uid'], how='left', validate='one_to_one')
    st = tails(cfg, mode)
    minv = MS.MIN_VIEWS_ACC if mode == 'acc' else MS.MIN_VIEWS
    has = d['est'].notna().to_numpy() & (st['V'] >= minv)
    s = pd.to_numeric(d['s'], errors='coerce').fillna(-np.inf).to_numpy(float)
    g = pd.to_numeric(d['g'], errors='coerce').fillna(-np.inf).to_numpy(float)
    o = pd.to_numeric(d['o'], errors='coerce').to_numpy(float)
    o = np.where(has, o, 0.0)
    S, G, O, F, _, ok3 = MS.decide_f(np.where(has, s, -np.inf), np.where(has, g, -np.inf), o, st['tb'], st['tl'], st['to'])
    ok2 = has & (S >= 3) & (G >= 3)
    ok3 = has & ok3
    te = np.full(len(d), np.nan)
    re = np.full(len(d), np.nan)
    ex, ey = np.full(len(d), np.nan), np.full(len(d), np.nan)
    for k, (T, Tg) in enumerate(zip(d['est'], d['truth'])):
        if T is None or (isinstance(T, float) and np.isnan(T)):
            continue
        T, Tg = np.asarray(T).reshape(4, 4), np.asarray(Tg).reshape(4, 4)
        te[k] = np.linalg.norm(T[:3, 3] - Tg[:3, 3])
        re[k] = np.degrees(np.arccos(np.clip((np.trace(Tg[:3, :3].T @ T[:3, :3]) - 1) / 2, -1, 1)))
        ex[k], ey[k] = T[0, 3], T[1, 3]
    lab = np.where((te <= 2) & (re <= 5), 'found', np.where(te <= 15, 'near', 'wrong'))
    d = d.assign(sv=s, gv=g, ov=o, S=S, G=G, O=O, F=F, two=ok2, three=ok3, te=te, re=re, ax=ex, ay=ey,
                 lab2=np.where(ok2, lab, 'none'), lab3=np.where(ok3, lab, 'none'), hard=s > st['q99'])
    return d, st


def geometry(cfg, q):
    """Per query (evaluator): distance to the nearest full-map keyframe and whether it is removed; distance to the
    nearest kept map landmark and kept keyframe (from the built map of the config)."""
    from scipy.spatial import cKDTree
    P = load_plan()[cfg]
    keep = np.asarray(P['keep'], bool)
    Kf = np.load(full_wd(P['ds']) / 'landmarks.npz')['keyframes'][:, :2, 3]
    xy = np.stack([np.asarray(t).reshape(4, 4)[:2, 3] for t in q['truth']])
    dk, ik = cKDTree(Kf).query(xy)
    zl = BIG / 'geom' / f'{cfg}_kept_lm.npy'
    if not zl.exists():
        z = np.load(cfg_wd(cfg) / 'landmarks.npz')
        zl.parent.mkdir(parents=True, exist_ok=True)
        np.save(zl, z['xyz'][:, :2])
        np.save(BIG / 'geom' / f'{cfg}_kept_kf.npy', z['keyframes'][:, :2, 3])
    X = np.load(zl)
    Kk = np.load(BIG / 'geom' / f'{cfg}_kept_kf.npy')
    dl = cKDTree(X).query(xy)[0]
    dkk = cKDTree(Kk).query(xy)[0]
    rem_xy = Kf[~keep]
    drem = cKDTree(rem_xy).query(xy)[0] if len(rem_xy) else np.full(len(xy), np.inf)
    cut = (~keep[ik]) & (dk <= ON_ROAD)
    return pd.DataFrame(dict(d_full=dk, cut=cut, d_lm=dl, d_kf=dkk, d_rem=drem, x=xy[:, 0], y=xy[:, 1]))


def klass(gm):
    c = np.full(len(gm), 'kept', object)
    cut = gm['cut'].to_numpy()
    dl, dk = gm['d_lm'].to_numpy(), gm['d_kf'].to_numpy()
    c[cut & (dl > OUT_DIST)] = 'out'
    c[cut & (dl <= OUT_DIST) & (dk >= 50)] = 'lm_lt50_kf_ge50'
    c[cut & (dl <= OUT_DIST) & (dk < 50) & (dk >= 30)] = 'b30_50'
    c[cut & (dl <= OUT_DIST) & (dk < 30) & (dk >= 15)] = 'b15_30'
    c[cut & (dl <= OUT_DIST) & (dk < 15)] = 'lt15'
    return c


def counts(lab):
    return {k: int((lab == k).sum()) for k in ('found', 'near', 'wrong', 'none')}


def cmd_table(a):
    sys.path.insert(0, str(HERE))
    import tail_proof as TP
    from scipy.spatial import cKDTree
    plan = load_plan()
    res = dict(plan={k: {kk: vv for kk, vv in v.items() if kk != 'keep'} | dict(kept=int(np.sum(v['keep'])),
                                                                                  total=len(v['keep']))
                     for k, v in plan.items()}, checks={}, lines=[], false=[], top_refused=[], kept=[], kept_new_false=[], stats={})
    for ds in ('nclt', 'glen'):
        q = pd.read_pickle(OUT / f'queries_{ds}.pkl')
        ref = {}
        for mode in ('single', 'acc'):
            e = evaluate(f'{ds}_full', mode, q)
            if e is not None:
                ref[mode] = e[0]
                res['stats'][f'{ds}_full/{mode}'] = dict(V=e[1]['V'], n_views=e[1]['n_views'], q99=e[1]['q99'])
                res['checks'][f'{ds}/{mode}'] = check_full(ds, mode, e[0])
        for L in LENGTHS:
            cfg = f'{ds}_c{L}'
            if not (BIG / 'rows').exists() or not list((BIG / 'rows').glob(f'{cfg}_*')):
                continue
            gm = geometry(cfg, q)
            cl = klass(gm)
            Kf = np.load(full_wd(ds) / 'landmarks.npz')['keyframes'][:, :2, 3]
            keep = np.asarray(plan[cfg]['keep'], bool)
            for mode in ('single', 'acc'):
                e = evaluate(cfg, mode, q)
                if e is None:
                    continue
                d, st = e
                res['stats'][f'{cfg}/{mode}'] = dict(V=st['V'], n_views=st['n_views'], q99=st['q99'],
                                                    level_s=float(level(st['tb'])), level_g=float(level(st['tl'])))
                d = pd.concat([d.reset_index(drop=True), gm.reset_index(drop=True)], axis=1)
                d['cls'] = cl
                if mode == 'acc':
                    d.loc[(d['cls'] == 'out') & (d['d_lm'] > STRICT_ACC), 'cls2'] = 'out_strict'
                dirs = ('same', 'opposite') if ds == 'glen' else ('all',)
                for dr in dirs:
                    dd = d if dr == 'all' else d[d['direction'] == dr]
                    for c in ('out', 'out_strict', 'lm_lt50_kf_ge50', 'b30_50', 'b15_30', 'lt15'):
                        g = dd[dd['cls2'] == c] if c == 'out_strict' and 'cls2' in dd else dd[dd['cls'] == c]
                        if c == 'out_strict' and 'cls2' not in dd:
                            continue
                        g = g.reset_index(drop=True)
                        g['grp'] = cfg
                        n = len(g)
                        rec = dict(cfg=cfg, mode=mode, direction=dr, cls=c, n=n,
                                   scans=int(g[['seq', 'frame']].drop_duplicates().shape[0]),
                                   places=len(TP.places(g[['x', 'y']].to_numpy(float))) if n else 0,
                                   cells=int(len({(int(x // 50), int(y // 50)) for x, y in zip(g['x'], g['y'])})),
                                   hard=int(g['hard'].sum()), hard_share=float(g['hard'].mean()) if n else np.nan,
                                   lab2=counts(g['lab2']), lab3=counts(g['lab3']),
                                   skipped=int(g['est'].isna().sum()) if 'skip' not in g else int(g['skip'].notna().sum()))
                        for rn in ('two', 'three'):
                            fa = g[rn].to_numpy(bool) & (g['te'].to_numpy(float) > 15)
                            sz = TP.place_sizes(g, fa) if n else []
                            de, ci = TP.cluster_ci(sz, n) if n else (np.nan, (np.nan, np.nan))
                            rec[rn] = dict(k=int(fa.sum()), places=len(sz), per1000=1e3 * fa.sum() / max(n, 1),
                                           lo=1e3 * ci[0], hi=1e3 * ci[1])
                        res['lines'].append(rec)
                    # false answers of the out-of-map and band classes: where they point
                    cut = dd[dd['cls'] != 'kept']
                    for r in cut[cut['two'] & (cut['te'] > 15)].itertuples():
                        a_xy = np.array([r.ax, r.ay])
                        res['false'].append(dict(cfg=cfg, mode=mode, direction=dr, cls=r.cls, seq=r.seq, frame=int(r.frame),
                                                 uid=r.uid, te=float(r.te), re=float(r.re), d_lm=float(r.d_lm),
                                                 d_kf=float(r.d_kf), S=float(r.S), G=float(r.G), O=float(r.O),
                                                 F=float(r.F), three=bool(r.three),
                                                 ans_to_removed=float(cKDTree(Kf[~keep]).query(a_xy)[0]),
                                                 ans_to_kept_kf=float(cKDTree(Kf[keep]).query(a_xy)[0])))
                    oo = dd[dd['cls'] == 'out']
                    m = np.minimum(oo['S'], oo['G'])
                    top = oo.assign(m=m)[~oo['two']].sort_values('m', ascending=False).head(5)
                    res['top_refused'] += [dict(cfg=cfg, mode=mode, direction=dr, uid=r.uid, S=float(r.S), G=float(r.G),
                                                F=float(r.F), te=float(r.te), d_lm=float(r.d_lm)) for r in top.itertuples()]
                    oo3 = oo[~oo['three']]
                    if len(oo3):
                        r = oo3.loc[oo3['F'].idxmax()]
                        res['top_refused'].append(dict(cfg=cfg, mode=mode, direction=dr, uid=r['uid'], S=float(r['S']),
                                                       G=float(r['G']), F=float(r['F']), te=float(r['te']),
                                                       d_lm=float(r['d_lm']), note='highest F refused by the three tests'))
                    # kept part: labels on the cut map against the full map (same queries)
                    if mode in ref:
                        fm = ref[mode].set_index(['seq', 'frame'])
                        kk = dd[dd['cls'] == 'kept']
                        f0 = fm.loc[list(zip(kk['seq'], kk['frame']))]
                        rec = dict(cfg=cfg, mode=mode, direction=dr, n=len(kk),
                                   full2=counts(f0['lab2'].to_numpy()), cut2=counts(kk['lab2'].to_numpy()),
                                   full3=counts(f0['lab3'].to_numpy()), cut3=counts(kk['lab3'].to_numpy()),
                                   lost3=int(((f0['lab3'].to_numpy() == 'found') & (kk['lab3'].to_numpy() != 'found')).sum()),
                                   gained3=int(((f0['lab3'].to_numpy() != 'found') & (kk['lab3'].to_numpy() == 'found')).sum()))
                        dr_ = kk['d_rem'].to_numpy()
                        lo_ = (f0['lab3'].to_numpy() == 'found') & (kk['lab3'].to_numpy() != 'found')
                        ga_ = (f0['lab3'].to_numpy() != 'found') & (kk['lab3'].to_numpy() == 'found')
                        rec['by_dist_to_removed'] = {f'{a_}-{b_}': dict(n=int(((dr_ > a_) & (dr_ <= b_)).sum()),
                                                                        full_found3=int(((dr_ > a_) & (dr_ <= b_) & (f0['lab3'].to_numpy() == 'found')).sum()),
                                                                        lost3=int((lo_ & (dr_ > a_) & (dr_ <= b_)).sum()),
                                                                        gained3=int((ga_ & (dr_ > a_) & (dr_ <= b_)).sum()))
                                                     for a_, b_ in ((0, 150), (150, 300), (300, 1e9))}
                        rec['wrong2_cut'] = int((kk['lab2'] == 'wrong').sum())
                        nw = (kk['lab2'].to_numpy() == 'wrong') & (f0['lab2'].to_numpy() != 'wrong')
                        for r, fl in zip(kk[nw].itertuples(), f0['lab2'].to_numpy()[nw]):
                            res['kept_new_false'].append(dict(cfg=cfg, mode=mode, direction=dr, uid=r.uid, full_label2=fl,
                                                              d_full=float(r.d_full), d_rem=float(r.d_rem), d_lm=float(r.d_lm),
                                                              te=float(r.te), re=float(r.re), S=float(r.S), G=float(r.G),
                                                              O=float(r.O), F=float(r.F), three=bool(r.three)))
                        res['kept'].append(rec)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'table.json').write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ('checks', 'stats')}, indent=1, default=float))


def level(t):
    from ellipse_recog.core import map_statistics as MS
    return MS.level(t)


def check_full(ds, mode, d):
    """The rebuilt full map against the stored map, statistics and rows."""
    out = {}
    z0 = np.load(full_wd(ds) / 'landmarks.npz')
    z1 = np.load(cfg_wd(f'{ds}_full') / 'landmarks.npz') if (cfg_wd(f'{ds}_full') / 'landmarks.npz').exists() else None
    if z1 is not None:
        out['map_equal'] = bool(all(np.array_equal(z0[k], z1[k]) for k in ('xyz', 'keyframes', 'obs_kf', 'obs_owner')))
    else:
        out['map_equal'] = (BIG / 'geom' / f'{ds}_full_map_equal.json').read_text() \
            if (BIG / 'geom' / f'{ds}_full_map_equal.json').exists() else 'map deleted before the table'
    sf = stats_file(f'{ds}_full', mode)
    z = np.load(sf)
    if ds == 'nclt':
        ref = LB / 'map_null' / ('src_f3' if mode == 'single' else 'src_f3_accr') / 'nclt' / 'lm_test2.npz'
    else:
        ref = (ROOT / 'data' / 'work' / 'demos' / 'fp_audit' / 'obj' / 'rt_glen_map_views.npz' if mode == 'single'
               else ROOT / 'data' / 'work' / 'demos' / 'final_f' / 'rt_stats' / 'rt_glen_map_f3_accrw.npz')
    r = np.load(ref)
    ob = r['obj'] if 'obj' in r.files else r['split'][..., 1]
    same = z['score'].shape == r['score'].shape and np.array_equal(z['view'], r['view'])
    out['stats_equal'] = bool(same and np.allclose(z['score'], r['score'], equal_nan=True, atol=0)
                              and np.allclose(z['obj'], ob, equal_nan=True, atol=0))
    out['stats_ref'] = str(ref.relative_to(ROOT))
    # rows: s, g and decision against the stored rows
    if ds == 'nclt':
        if mode == 'single':
            s0 = pd.read_parquet(ROOT / 'data' / 'work' / 'demos' / 'final_f' / 'rows' / 'nclt_ours_uf3.parquet')
            s0 = s0[s0['own']]
            key = list(zip(s0['seq'].astype(str), s0['frame'].astype(int)))
            ref_rows = dict(zip(key, zip(s0['s'], s0['g'], s0['acc3'], s0['lab3'])))
        else:
            s0 = pd.read_parquet(ROOT / 'data' / 'work' / 'demos' / 'final_f' / 'rows' / 'nclt_ours_ufa3_odoA.parquet')
            s0 = s0[s0['own']]
            key = list(zip(s0['seq'].astype(str), s0['frame'].astype(int)))
            lab = np.where(~s0['acc'], 'none', np.where((s0['te'] <= 2) & (s0['re'] <= 5), 'found',
                                                         np.where(s0['te'] <= 15, 'near', 'wrong')))
            ref_rows = dict(zip(key, zip([np.nan] * len(s0), [np.nan] * len(s0), s0['acc'], lab)))
            qa = {}
            for x in (ROOT / 'data' / 'work' / 'demos' / 'final_f' / 'q' / 'nclt_ours_ufa_all_odoA.jsonl').read_text().splitlines():
                y = json.loads(x)
                pk = y.get('lm_pick')
                qa[(str(y['seq']), int(y['frame']))] = (np.nan if pk is None else float(y['lm_score'][int(pk)]),
                                                        np.nan if y.get('lm_margin') is None else float(y['lm_margin']))
            ref_rows = {k: (qa.get(k, (np.nan, np.nan))[0], qa.get(k, (np.nan, np.nan))[1], v[2], v[3])
                        for k, v in ref_rows.items()}
    else:
        if mode == 'single':
            s0 = pd.read_parquet(ROOT / 'data' / 'work' / 'demos' / 'final_f' / 'rows' / 'rt_ours_uf3.parquet')
            s0 = s0[s0['set'] == 'rt_glen']
            key = list(zip(s0['seq'].astype(str), s0['frame'].astype(int)))
            ref_rows = dict(zip(key, zip(s0['s'], s0['g'], s0['acc3'], s0['lab3'])))
        else:
            ref_rows = {}
            for f in (ROOT / 'data' / 'work' / 'demos' / 'final_f' / 'rt_acc').glob('rt_glen_map__*.jsonl'):
                for x in f.read_text().splitlines():
                    y = json.loads(x)
                    ref_rows[(y['seq'], int(y['stamp']))] = (y['s'], y['g'], y['accept3'], y['label3'])
    n = same_sg = same_dec = same_lab = miss = 0
    ex = []
    acc_rt = ds == 'glen' and mode == 'acc'           # the stored accumulated Road Trip rows are keyed by the stamp
    for r in d.itertuples():
        w = ref_rows.get((str(r.seq), int(r.uid.rsplit('_', 1)[1]) if acc_rt else int(r.frame)))
        if w is None:
            miss += 1
            continue
        n += 1
        sv = r.sv if np.isfinite(r.sv) else np.nan
        gv = r.gv if np.isfinite(r.gv) else np.nan
        ws = np.nan if w[0] is None else float(w[0])
        wg = np.nan if w[1] is None else float(w[1])
        ok_sg = (np.isnan(ws) and np.isnan(wg)) or ((abs(np.nan_to_num(sv) - np.nan_to_num(ws)) < 1e-6)
                                                    and abs(np.nan_to_num(gv) - np.nan_to_num(wg)) < 1e-6)
        same_sg += bool(ok_sg)
        same_dec += bool(bool(w[2]) == bool(r.three))
        same_lab += bool(str(w[3]) == str(r.lab3))
        if not (ok_sg and bool(w[2]) == bool(r.three) and str(w[3]) == str(r.lab3)) and len(ex) < 5:
            ex.append((r.seq, int(r.frame), sv, gv, ws, wg, bool(w[2]), bool(r.three), str(w[3]), str(r.lab3)))
    out.update(rows=n, no_reference=miss, same_s_g=same_sg, same_decision3=same_dec, same_label3=same_lab, examples=ex)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['plan', 'build', 'run', 'clean', 'table', 'mapcheck'])
    ap.add_argument('--cfg', default='')
    ap.add_argument('--mode', default='single')
    ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--nparts', type=int, default=1)
    a = ap.parse_args()
    if a.cmd == 'mapcheck':                      # full map: compare with the stored map before the folder is deleted
        ds = a.cfg.split('_')[0]
        z0, z1 = np.load(full_wd(ds) / 'landmarks.npz'), np.load(cfg_wd(a.cfg) / 'landmarks.npz')
        eq = {k: bool(np.array_equal(z0[k], z1[k])) for k in z0.files}
        (BIG / 'geom').mkdir(parents=True, exist_ok=True)
        (BIG / 'geom' / f'{ds}_full_map_equal.json').write_text(json.dumps(eq))
        print(a.cfg, eq, flush=True)
        return
    {'plan': cmd_plan, 'build': cmd_build, 'run': cmd_run, 'clean': cmd_clean, 'table': cmd_table}[a.cmd](a)


if __name__ == '__main__':
    main()
