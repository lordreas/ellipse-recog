"""Fair test of the frozen rows 1-10 on Bodleian Library, sequence bodleian-library-02 (docs/spires_tls_bench.md,
section 22). Every value as on the development sites; the functions of tls_bench, cand_cover, tls_dense,
tls_lmrules, tls_llr and tls_lookalike are reused unchanged. Blenheim Palace and New College are never read.

  tls        0.10 m cloud from the converted 0.05 m cloud (tls_fair_e57.py)
  items      queries of the sequence (one per 2 m of travel; fair/items.csv, fair/truth.npz)
  chains     1 s submap chains of the queries (3 workers)
  labels     indoor / outdoor (evaluation)
  align      check: share of submap points within 0.3 m of the TLS cloud at the true pose (evaluation side)
  vscans     virtual scans of the round-1 viewpoints (products for the baselines)
  vmap       viewpoints of the 5 m grid, virtual 1 s submaps, landmarks (objects, topview@r03)
  maps       landmark maps of the candidate study (topview@r03, objects+topview@r03)
  extract    query and view landmarks (objects, topview@r03; 1 s submaps)
  odo        walk odometry; views every 0.5 m (fair/items_views.csv)
  hyps       hypothesis lists (variants B, C, D; own map, the three development maps, development queries on Bodleian)
  lookalike  map-only look-alike statistics of the Bodleian map (rows 8-10)
  prep       test-2 counts and the offsets of rounds 11 and 12 at the top 5
  table      rows 1-10 (e2e/r13_fair.md)
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
import tomllib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tls_dense as D  # noqa: E402
import tls_llr as LL  # noqa: E402
import tls_lmrules as LR  # noqa: E402

E, B = D.E, D.B
BL, SEQB = 'bodleian-library', '2024-05-20-bodleian-library-02'
FAIR = B.OUT / 'fair'
DEV = (B.CC, B.KC, B.OQ)
VARS = {'B': ('topview@r03#96', False), 'C': ('objects+topview@r03', False), 'D': ('objects+topview@r03#64', True)}
FORMS = ('own', f'on_{B.CC}', f'on_{B.KC}', f'on_{B.OQ}', 'dev_on_bl')
WORKERS = 3


def fair_items() -> pd.DataFrame:
    d = pd.read_csv(FAIR / 'items.csv')
    lab = FAIR / 'labels.csv'
    if lab.exists():
        d = d.merge(pd.read_csv(lab)[['uid', 'env']], on='uid', how='left')
    return d


def fair_truth() -> dict:
    z = np.load(FAIR / 'truth.npz')
    return dict(zip(z['uid'].tolist(), z['T']))


def cmd_tls(a):
    from ellipse_recog.spires_tls import voxel_thin
    f05, f10 = B.OUT / 'tls' / f'{BL}_005.npz', B.OUT / 'tls' / f'{BL}_010.npz'
    if not f10.exists():
        np.savez(f10, xyz=voxel_thin(np.load(f05)['xyz'].astype(np.float64), B.TLS_INPUT).astype(np.float32))
    p = B.tls_cloud(BL)
    print(f'{BL}: {len(np.load(f05)["xyz"]) / 1e6:.1f} M voxels of 0.05 m, {len(p) / 1e6:.1f} M of 0.10 m; extent '
          f'{p.min(0).round(1)} .. {p.max(0).round(1)}', flush=True)


def cmd_items(a):
    FAIR.mkdir(parents=True, exist_ok=True)
    s = B.seq(SEQB)
    st = s.stamps
    T = s.gt_T_world_lidar(s.times)
    k = np.flatnonzero(np.isfinite(T[:, 0, 0]))
    k = k[(st[k] > st[0] + 1.0) & (st[k] < st[-1] - 1.0)]
    sel = k[B._by_distance(T[k, :3, 3], B.Q_SPACING)]
    rows, uids, Ts = [], [], []
    for i in sel:
        u = B._uid(SEQB, f'{st[i]:.6f}')
        rows.append(dict(uid=u, sequence=SEQB, site=BL, split='fair', role='query', scan=int(i), stamp=st[i]))
        uids.append(u)
        Ts.append(T[i])
    pd.DataFrame(rows).to_csv(FAIR / 'items.csv', index=False)
    np.savez(FAIR / 'truth.npz', uid=np.array(uids), T=np.stack(Ts))
    path = np.sum(np.linalg.norm(np.diff(T[k, :3, 3], axis=0), axis=1))
    print(f'{SEQB}: {len(st)} scans, {len(k)} with ground truth, {path:.0f} m, {len(rows)} queries', flush=True)


def cmd_chains(a):
    (B.OUT / 'chain').mkdir(exist_ok=True)
    B._pool_run(B._chain_job, fair_items().to_dict('records'), WORKERS, 'chains')


def cmd_labels(a):
    from scipy.spatial import cKDTree
    from ellipse_recog.spires_tls import covered
    d = pd.read_csv(FAIR / 'items.csv')
    T = fair_truth()
    p = B.tls_cloud(BL)
    pos = np.stack([T[u][:3, 3] for u in d['uid']])
    cov = covered(cKDTree(p[:, :2]), p[:, 2], pos)
    lab = pd.DataFrame(dict(uid=d['uid'], covered=cov, env=np.where(cov, 'indoor', 'outdoor')))
    lab.to_csv(FAIR / 'labels.csv', index=False)
    print(lab['env'].value_counts().to_string(), flush=True)


def cmd_align(a):
    """Share of the 1 s submap points (1-60 m) within 0.3 m of the 0.05 m TLS cloud at the true pose."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(0)
    out = []
    sets = [(BL, fair_items(), fair_truth())]
    Qd, Td = B.items(), B.truth()
    Qd = Qd[(Qd['role'] == 'query') & (Qd['split'] == 'tune')]
    for s in DEV:
        sets.append((s, Qd[Qd['site'] == s], Td))
    for site, Q, T in sets:
        tree = cKDTree(np.load(B.OUT / 'tls' / f'{site}_005.npz')['xyz'].astype(np.float64))
        rows = Q.iloc[rng.choice(len(Q), min(40, len(Q)), replace=False)].to_dict('records')
        sh = []
        for r in rows:
            p, _ = B.load_cloud(r, 'sub')
            rr = np.linalg.norm(p, axis=1)
            p = p[(rr > 1) & (rr < 60)][::10]
            q = p @ T[r['uid']][:3, :3].T + T[r['uid']][:3, 3]
            d, _ = tree.query(q, distance_upper_bound=1.0, workers=WORKERS)
            sh.append(float(np.mean(d <= 0.3)))
        out.append(f'{site}: {len(rows)} queries, share within 0.3 m median {np.median(sh):.3f} (p10 '
                   f'{np.percentile(sh, 10):.3f}, min {np.min(sh):.3f})')
        print(out[-1], flush=True)
    (FAIR / 'align.txt').write_text('\n'.join(out))


def cmd_vscans(a):
    B.cmd_vscans(SimpleNamespace(site=BL, workers=WORKERS))


def cmd_vmap(a):
    B.cmd_vmap(SimpleNamespace(site=BL, spacing=5.0, kind='sub', dets='objects,topview@r03', workers=WORKERS))


def cmd_maps(a):
    import cand_cover as CC
    for spec in ('topview@r03', 'objects+topview@r03'):
        CC.register(spec)
        print(spec, CC.build_map(spec, BL, 'v5sub'), flush=True)


def cmd_odo(a):
    (B.OUT / 'odo').mkdir(exist_ok=True)
    print(B._odo_job(SEQB), flush=True)
    o = B.odometry(SEQB)
    s = B.seq(SEQB)
    st, path = s.times, o['s']
    ok = (s.stamps > s.stamps[0] + 1.0) & (s.stamps < s.stamps[-1] - 1.0)
    nxt, sel, rows = 0.0, [], []
    for k in np.flatnonzero(ok):
        if path[k] >= nxt:
            sel.append(k)
            nxt = path[k] + B.VIEW_STEP
    for k in sel:
        u = B._uid(SEQB, f'{s.stamps[k]:.6f}')
        rows.append(dict(uid=u, sequence=SEQB, site=BL, split='fair', role='view', scan=int(k), stamp=s.stamps[k],
                         path_m=float(path[k])))
        f = B.OUT / 'chain' / f'{u}.npz'
        if not f.exists():
            idx = np.array([j for j in range(k, -1, -1) if st[k] - st[j] <= B.SUB_SPAN_S + 1e-6][::-1])
            Tk = np.linalg.inv(o['T'][k])
            np.savez(f, idx=idx, T=np.stack([Tk @ o['T'][j] for j in idx]), up=s.up_lidar(st[k]))
    pd.DataFrame(rows).to_csv(FAIR / 'items_views.csv', index=False)
    print(f'{SEQB}: {len(sel)} views over {path[-1]:.0f} m of odometry path', flush=True)


def cmd_extract(a):
    rows = fair_items().to_dict('records')
    if (FAIR / 'items_views.csv').exists():
        rows += pd.read_csv(FAIR / 'items_views.csv').to_dict('records')
    rows = list({r['uid']: r for r in rows}.values())
    B._pool_run(B._extract_job, [(r, ['objects', 'topview@r03'], ['sub']) for r in rows], WORKERS, 'extract')


# ---- hypotheses -------------------------------------------------------------------------------------------------
def queries_all():
    """Development tuning queries and the Bodleian queries, with views and horizons for the growing horizon."""
    Qd = E.queries('tune')
    Qb = fair_items()
    Vd = B.views_items('tune')
    Vb = pd.read_csv(FAIR / 'items_views.csv')
    hz = {**E._horizon_grow(Qd, Vd, 60.0, 10.0), **E._horizon_grow(Qb, Vb, 60.0, 10.0)}
    odo = {s: B.odometry(s) for s in list(Qd['sequence'].unique()) + [SEQB]}
    return Qd, Qb, hz, odo


def cmd_hyps(a):
    import torch
    from ellipse_recog.api import make_method
    import cand_cover as CC
    cfg = tomllib.loads(E.CONFIG.read_text())['methods']
    p0 = E._deep_merge(cfg[E.TRI], {'engine': {'groups': 50}})
    Qd, Qb, hz, odo = queries_all()
    QI = pd.concat([Qd, Qb]).drop_duplicates('uid').set_index('uid')
    jobs = [('own', Qb, BL)] + [(f'on_{s}', Qb, s) for s in DEV] + [('dev_on_bl', Qd, BL)]
    for var, (spec, grow) in VARS.items():
        CC.register(spec)
        cache = {}
        for form, Q, ms in jobs:
            out = FAIR / f'hyps_{var}_{form}.pkl'
            if out.exists():
                continue
            p = dict(p0)
            m = make_method(p.pop('method'), p)
            m.load_map(CC.build_map(spec, ms, 'v5sub'))
            rows = []

            def raw(uid):
                if uid not in cache:
                    cache[uid] = CC.lm_raw(spec, 'sub', uid)
                return cache[uid]
            for r in Q.to_dict('records'):
                Rq = B.level_rotation(np.load(B.OUT / 'chain' / f"{r['uid']}.npz")['up'])
                pts = [raw(r['uid'])]
                if grow:                                   # as tls_dense.py hyps --grow (round 9)
                    Tq = odo[r['sequence']]['T'][int(r['scan'])]
                    for vu, vs in hz[r['uid']][1]:
                        Tqv = np.linalg.inv(Tq) @ odo[r['sequence']]['T'][vs]
                        x, s_, sz, tg = raw(vu)
                        pts.append((x @ Tqv[:3, :3].T + Tqv[:3, 3], s_, sz, tg))
                cat = [np.concatenate([p_[i] for p_ in pts]) for i in range(4)]
                cat[0] = cat[0] @ Rq.T
                lm = CC.to_landmarks(spec, *cat)
                m._set_query_tag(lm)
                ends = np.cumsum([len(p_[0]) for p_ in pts])
                views = [(int(e - len(p_[0])), int(e)) for p_, e in zip(pts, ends) if len(p_[0])]
                m.query_views = views if len(views) > 1 else None
                rows.append(D._hyp_record(m, lm.xyz.astype(np.float64),
                                          dict(uid=r['uid'], sequence=r['sequence'], site=r['site'], map_site=ms,
                                               env=r.get('env', 'outdoor'), scan=int(r['scan']), Rlev=Rq), k=50))
                m.query_views = None
            pd.DataFrame(rows).to_pickle(out)
            print(f'{out.name}: {len(rows)} rows', flush=True)
            del m
            gc.collect()
            torch.cuda.empty_cache()


def cmd_lookalike(a):
    """Map-only look-alike statistics of the Bodleian map (as tls_lookalike.py: strongest look-alike per view of
    Bodleian and of the development sites; site-wide p_L, sigma_L per landmark type)."""
    import torch
    from ellipse_recog.api import make_method
    import cand_cover as CC
    import tls_lookalike as LK
    spec = LK.SPEC
    CC.register(spec)
    cfg = tomllib.loads(E.CONFIG.read_text())['methods']
    p = E._deep_merge(cfg[E.TRI], {'engine': {'groups': 50}})
    m = make_method(p.pop('method'), p)
    m.load_map(CC.build_map(spec, BL, 'v5sub'))
    maps = LL._maps(spec, BL)
    rows = []
    t0 = time.perf_counter()
    for vs in (BL,) + DEV:
        eyes = np.load(CC.grid_file(vs, 'v5sub'))
        parts = [(CC.tls_map(part, vs, 'v5sub'), 0 if tag is None else tag) for part, tag in CC.parts(spec)]
        for i, eye in enumerate(eyes):
            xs, ss, zs, tg = [], [], [], []
            for z, tag in parts:
                k = z['view'] == i
                xs.append(z['xyz'][k] - eye)
                ss.append(np.abs(z['score'][k]))
                zs.append(z['size'][k])
                tg.append(np.full(int(k.sum()), tag, np.int8))
            x, tg = np.concatenate(xs), np.concatenate(tg).astype(int)
            lm = CC.to_landmarks(spec, x, np.concatenate(ss), np.concatenate(zs), tg)
            m._set_query_tag(lm)
            rec = D._hyp_record(m, lm.xyz.astype(np.float64), dict(view=i), k=10)
            if not isinstance(rec.get('t'), np.ndarray):
                continue
            best = None
            for j in range(len(rec['t'])):
                R, t = rec['R'][j], rec['t'][j]
                if vs == BL:
                    dyaw = abs((float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))) + 180.0) % 360.0 - 180.0)
                    if float(np.hypot(*(t[:2] - eye[:2]))) <= 5.0 and dyaw <= 30.0:
                        continue
                pdat = LL._pose_data(maps, {0: 0, 1: 1}, x, tg, R, t)
                n05 = int((pdat['d3'] <= 0.5).sum())
                if best is None or n05 > best[0]:
                    best = (n05, pdat)
            if best is not None:
                rows.append(dict(view_site=vs, view=i, ty=tg.astype(np.int8), **best[1]))
    st = {}
    for typ in (0, 1):
        s = LK._stats_of([r['d3'][r['ty'] == typ] for r in rows], [r['n3'][r['ty'] == typ] for r in rows])
        st[typ] = dict(sigma=s['sigma'], p_d=s['p_d'], n=s['n'])
    pd.to_pickle(dict(rows=len(rows), stats=st), FAIR / 'lookalike_bl.pkl')
    print(f"Bodleian map: {len(rows)} look-alikes ({time.perf_counter() - t0:.0f} s); objects sigma_L "
          f"{st[0]['sigma']:.3f} m, p_L {st[0]['p_d']:.2f}; corners sigma_L {st[1]['sigma']:.3f} m, p_L "
          f"{st[1]['p_d']:.2f}", flush=True)
    del m
    torch.cuda.empty_cache()


def cmd_prep(a):
    """Test-2 counts (round 10) and offsets and densities (rounds 11, 12) at the top 5 of every list."""
    from ellipse_recog.core.decision import log10_nfa
    Qd, Qb, hz, odo = queries_all()
    QI = pd.concat([Qd, Qb]).drop_duplicates('uid').set_index('uid')
    for var, (spec, grow) in VARS.items():
        out = FAIR / f'prep_{var}.pkl'
        if out.exists():
            continue
        mtag = {0: 0, 1: 1} if '+' in spec else {1: 0}
        cache, trees, maps, rows = {}, {}, {}, []
        for form in FORMS:
            H = pd.read_pickle(FAIR / f'hyps_{var}_{form}.pkl')
            for r in H.to_dict('records'):
                if not isinstance(r.get('t'), np.ndarray):
                    rows.append(dict(uid=r['uid'], form=form, k=0))
                    continue
                ms = r['map_site']
                if ms not in trees:
                    trees[ms], maps[ms] = LR._map(spec, ms), LL._maps(spec, ms)
                t0 = time.perf_counter()
                x, tg = LR._query(spec, grow, dict(uid=r['uid'], Rlev=r['Rlev']), cache, odo, hz, QI)
                ty = LL.types_of(var, tg)
                k = min(5, len(r['t']))
                c, ch, pdat = [], [], []
                for i in range(k):
                    R, t = r['R'][i], r['t'][i]
                    c.append(LR._counts(trees[ms], x, tg, R, t))
                    cc = []
                    for dx, dy, da in LR.PERTURB:
                        cz, sz = np.cos(np.radians(da)), np.sin(np.radians(da))
                        Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
                        cc.append(LR._counts(trees[ms], x, tg, Rz @ R, t + np.array([dx, dy, 0.0])))
                    ch.append(np.mean(cc, axis=0))
                    pdat.append(LL._pose_data(maps[ms], mtag, x, ty, R, t))
                cl = None
                if grow:
                    cz = np.floor(x / LL.CELL).astype(np.int64)
                    cl = (cz[:, 0] * 100003 + cz[:, 1]) * 100003 + cz[:, 2]
                logH = (float(r['bound'][0]) - log10_nfa(int(r['count'][0]), int(r['n']), float(r['p'][0]), 1)) * \
                    np.log(10)
                rows.append(dict(uid=r['uid'], form=form, k=k, map_site=ms, site=r['site'], env=r['env'],
                                 ref=bool(r['accepted']), R=r['R'][:k], t=r['t'][:k], Rlev=r['Rlev'], n=len(x),
                                 c=np.array(c), ch=np.array(ch), hyp=pdat, ty=ty.astype(np.int8), cells=cl, logH=logH,
                                 t_vote=r['t_s'], t_prep=time.perf_counter() - t0))
        pd.to_pickle(rows, out)
        print(f'{out.name}: {len(rows)} rows', flush=True)


# frozen rows (sections 20.5, 21.3)
ROW2_4 = {'B': (20.6, 8.0), 'C': (18.8, 5.0), 'D': (35.9, 8.0)}
ROW5_7 = {'B': ({1: dict(sigma=0.203, p_d=0.39)}, True, False),
          'C': ({0: dict(sigma=0.295, p_d=0.46), 1: dict(sigma=0.208, p_d=0.34)}, True, False),
          'D': ({0: dict(sigma=0.340, p_d=0.19), 1: dict(sigma=0.289, p_d=0.20)}, False, True)}
ROW8_10 = {'B': ({1: dict(sigma=0.232, p_d=0.54)}, False),
           'C': ({0: dict(sigma=0.295, p_d=0.46), 1: dict(sigma=0.238, p_d=0.53)}, False),
           'D': ({0: dict(sigma=0.340, p_d=0.19), 1: dict(sigma=0.289, p_d=0.20)}, True)}
P_L = {B.CC: {0: dict(sigma=0.410, p_d=0.02), 1: dict(sigma=0.295, p_d=0.22)},
       B.KC: {0: dict(sigma=0.400, p_d=0.01), 1: dict(sigma=0.319, p_d=0.17)},
       B.OQ: {0: dict(sigma=0.411, p_d=0.01), 1: dict(sigma=0.351, p_d=0.13)}}
EPS_F = 1e-4


def cmd_table(a):
    from ellipse_recog.geometry import pose_errors
    import tls_lookalike as LK
    T = fair_truth()
    lk = pd.read_pickle(FAIR / 'lookalike_bl.pkl')['stats']
    P_L[BL] = {t: dict(sigma=s['sigma'], p_d=s['p_d']) for t, s in lk.items()}
    thr = np.log((1 - EPS_F) / EPS_F)
    out = ['# Fair test, Bodleian Library (bodleian-library-02): frozen rows 1-10', '',
           Path(FAIR / 'align.txt').read_text(), '',
           f"Bodleian look-alike statistics (map only): objects sigma_L {P_L[BL][0]['sigma']:.3f} m, p_L "
           f"{P_L[BL][0]['p_d']:.2f}; corners sigma_L {P_L[BL][1]['sigma']:.3f} m, p_L {P_L[BL][1]['p_d']:.2f}", '',
           '| row | variant | rule | found / near / wrong | indoor / outdoor found | control: Bodleian on development '
           'maps (of 999) | control: development on Bodleian (of 1,294) | false answers |', '|---|---|---|---|---|---|---|---|']
    cov = []
    for var in ('B', 'C', 'D'):
        rows = pd.read_pickle(FAIR / f'prep_{var}.pkl')
        for r in rows:
            if not r['k']:
                continue
            if r['form'] == 'own':
                lab = []
                for i in range(r['k']):
                    Pq = E._pose_scan(dict(R=r['R'][i].tolist(), t=r['t'][i].tolist(), Rlev=np.asarray(r['Rlev'])))
                    te, re = pose_errors(Pq, T[r['uid']])
                    lab.append('true' if te <= 2 and re <= 5 else 'wrong' if te > 15 else 'near')
                r['lab'] = lab
            else:
                r['lab'] = ['control'] * r['k']
        own = [r for r in rows if r['form'] == 'own']
        cov.append(f"{var}: first hypothesis true {sum(1 for r in own if r['k'] and r['lab'][0] == 'true')} of "
                   f"{len(own)}; true in the top 5 {sum(1 for r in own if r['k'] and 'true' in r['lab'])}; vote "
                   f"{1000 * np.median([r['t_vote'] for r in own if r['k']]):.1f} ms, counts and offsets "
                   f"{1000 * np.median([r['t_prep'] for r in own if r['k']]):.1f} ms per query (median)")

        def tally(pick):
            o = dict(true=0, near=0, wrong=0, ctl_bl=0, ctl_dev=0, tin=0, tout=0, types=[])
            for r in rows:
                if not r['k']:
                    continue
                i = pick(r)
                if i is None:
                    continue
                lab = r['lab'][i]
                if r['form'] == 'own':
                    o[lab] += 1
                    if lab == 'true':
                        o['tin' if r['env'] == 'indoor' else 'tout'] += 1
                    if lab == 'wrong':
                        o['types'].append(f"own site, {np.hypot(*(r['t'][i][:2] - T[r['uid']][:2, 3])):.0f} m")
                elif r['form'] == 'dev_on_bl':
                    o['ctl_dev'] += 1
                    o['types'].append(f"{r['site'][:6]} query on Bodleian")
                else:
                    o['ctl_bl'] += 1
                    o['types'].append(f"Bodleian query on {r['map_site'][:6]}")
            return o

        def first_if(cond):
            return lambda r: 0 if cond(r) else None

        def row2(r):
            th, de = ROW2_4[var]
            s = r['c'][:, 0] - r['ch'][:, 0]
            i = int(np.argmax(s))
            far = np.hypot(*(r['t'][:, :2] - r['t'][i, :2]).T) > 5.0
            far[i] = False
            gap = s[i] - (s[far].max() if far.any() else 0.0)
            return i if (s[i] >= th and gap >= de) else None

        def row5(r):
            st, two, cells = ROW5_7[var]
            Sv = np.array([LL.score(h, r['ty'], st, None, two, r['cells'] if cells else None) for h in r['hyp']])
            i, M = LL.decide(Sv, r['t'], 'b', r['logH'])
            return i if M >= thr else None

        def row8(r):
            st, cells = ROW8_10[var]
            Sv = np.array([LK.score_ll(h, r['ty'], st, P_L[r['map_site']], r['cells'] if cells else None)
                           for h in r['hyp']])
            i, M = LL.decide(Sv, r['t'], 'a', r['logH'])
            return i if M >= thr else None
        for name, pick in ((f'1 present vote rule', first_if(lambda r: r['ref'])),
                           (f"{ {'B': 2, 'C': 3, 'D': 4}[var]} round 10 test 2", row2),
                           (f"{ {'B': 5, 'C': 6, 'D': 7}[var]} round 11", row5),
                           (f"{ {'B': 8, 'C': 9, 'D': 10}[var]} round 12", row8)):
            o = tally(pick)
            out.append(f"| {name.split()[0]} | {var} | {' '.join(name.split()[1:])} | {o['true']} / {o['near']} / "
                       f"{o['wrong']} | {o['tin']} / {o['tout']} | {o['ctl_bl']} | {o['ctl_dev']} | "
                       f"{'; '.join(o['types'][:4]) or '-'} |")
    out += ['', 'ORACLE coverage and time:', ''] + [f'- {c}' for c in cov]
    txt = '\n'.join(out)
    (E.E2E / 'r13_fair.md').write_text(txt)
    print(txt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd')
    a = ap.parse_args()
    cmds = {k[4:]: v for k, v in globals().items() if k.startswith('cmd_')}
    cmds[a.cmd](a)


if __name__ == '__main__':
    main()
