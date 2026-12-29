"""Spires front-end study, round 2, agent planeobj: objects after the removal of large planes (detector objects_pr,
src/ellipse_recog/landmarks/plane_objects.py). Tuning sequences only.

  fe_planeobj.py sample                     seeded sample of tuning queries (60 indoor + 60 outdoor per site where
                                            they exist), r2_planeobj/sample.csv
  fe_planeobj.py cache-q [--workers 4]      levelled 1 s submaps of the sample (stored scene-vertical rotation R of
                                            run/_in/grav_scene2/objects/<uid>.npz), 0.10 m voxel centroids (int16, 1 mm)
  fe_planeobj.py cache-v                    (GPU, shared lock) virtual submaps of the 3 m grid (fe_mapb g3r: heading x,
                                            1.6 m), 0.10 m voxel centroids relative to the viewpoint
  fe_planeobj.py audit --name <n> [--params JSON] [--workers 4]    ORACLE repeatability of objects_pr and of the
                                            stored objects / corners on the sample (fe_repeat.bench), map = merged raw
                                            detections of all 3 m grid views (0.3 m, >= 2 views), and against the raw
                                            detections of the nearest viewpoint
  fe_planeobj.py query --name <n> [--params JSON] [--workers 4]    objects_pr on all 1,294 tuning queries, _in format
                                            (xyz scan frame, score, size, R) under r2_planeobj/q/<n>/

Map side for the engine: fe_mapb.py render-detect --variant g3r --det fe_planeobj:det_<variant> --out <abs folder>
  det_c      stored front-end C (check: reproduces the stored v3sub raw detections)
  det_pr     objects_pr only (tag 0)
  det_add    objects (tag 0), corners (tag 1), objects_pr (tag 2)
Detector values: PARAMS (chosen on the audit) or the environment variable PLANEOBJ_PARAMS (JSON).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'src'))
sys.path.insert(0, str(HERE))
from ellipse_recog.landmarks import plane_objects as PO  # noqa: E402

OUT = Path('/media/leonard/T9/ellipse-recog/spires_frontend/r2_planeobj')
RUN = Path('/media/leonard/T9/ellipse-recog/spires_frontend/run')
GRAV = RUN / '_in' / 'grav_scene2'
Q_UNIT = 0.001
PARAMS: dict = {}          # chosen values (filled after the audit); PLANEOBJ_PARAMS overrides


def params() -> dict:
    e = os.environ.get('PLANEOBJ_PARAMS')
    return {**PARAMS, **(json.loads(e) if e else {})}


def _save_q(f: Path, v: np.ndarray):
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f, np.round(v / Q_UNIT).astype(np.int16 if np.abs(v).max() < 32 else np.int32))


def _load_q(f: Path) -> np.ndarray:
    return np.load(f).astype(np.float64) * Q_UNIT


# ---- sample -------------------------------------------------------------------------------------------------------
def cmd_sample(a):
    import fe_repeat as FR
    Q = FR.tuning_queries()
    S = pd.concat([g.sample(min(60, len(g)), random_state=0) for _, g in Q.groupby(['site', 'env'])])
    OUT.mkdir(parents=True, exist_ok=True)
    S.to_csv(OUT / 'sample.csv', index=False)
    print(S.groupby(['site', 'env']).size())


def sample() -> pd.DataFrame:
    return pd.read_csv(OUT / 'sample.csv')


def _qjob(row):
    import tls_bench as B
    f = OUT / 'qcache' / f"{row['uid']}.npy"
    if f.exists():
        return 0
    p, _ = B.load_cloud(row, 'sub')
    R = np.load(GRAV / 'objects' / f"{row['uid']}.npz")['R']
    pl = p @ R.T
    r = np.linalg.norm(pl, axis=1)
    pl = pl[(r >= 1.0) & (r <= 60.0)]
    _save_q(f, PO.voxelise(pl, 0.10))
    return 1


def cmd_cache_q(a):
    import multiprocessing as mp
    rows = [dict(r) for _, r in sample().iterrows()]
    with mp.get_context('fork').Pool(a.workers) as pool:
        n = sum(pool.imap_unordered(_qjob, rows, chunksize=2))
    print('query clouds cached:', n)


def cmd_cache_v(a):
    import torch
    import tls_bench as B
    import fe_mapb
    for site in (B.CC, B.KC, B.OQ):
        d = OUT / 'vcache' / site
        e, zf = fe_mapb.floor_eyes(site, '3')
        eye = np.c_[e[:, :2], zf + fe_mapb.VIEW_HEIGHT]
        if (d / 'eyes.npy').exists():
            continue
        P = torch.as_tensor(B.tls_cloud(site, B.TLS_VOXEL).astype(np.float32), device='cuda')
        t0 = time.time()
        for i in range(len(eye)):
            q = fe_mapb._render(P, eye[i], 0.0).astype(np.float64)
            r = np.linalg.norm(q, axis=1)
            _save_q(d / f'{i:05d}.npy', PO.voxelise(q[(r >= 1.0) & (r <= 60.0)], 0.10))
        np.save(d / 'eyes.npy', eye)
        del P
        torch.cuda.empty_cache()
        print(site, len(eye), f'{time.time() - t0:.0f} s', flush=True)


# ---- audit (ORACLE) -----------------------------------------------------------------------------------------------
_P: dict = {}


GRID = {'g': '3'}


def _view(site, i):
    if GRID['g'] == '3':
        return _load_q(OUT / 'vcache' / site / f'{i:05d}.npy')
    import fe_vsub_cache as FV            # stored 5 m grid virtual submaps (no GPU)
    q = FV.vsub(site, i)
    r = np.linalg.norm(q, axis=1)
    return PO.voxelise(q[(r >= 1.0) & (r <= 60.0)], 0.10)


def _eyes(site):
    if GRID['g'] == '3':
        return np.load(OUT / 'vcache' / site / 'eyes.npy')
    import fe_vsub_cache as FV
    return FV.eyes(site)


def _vjob(args):
    site, i = args
    x, s, sz = PO.detect(_view(site, i), _P)
    return site, i, x, s, sz


def _qdet(uid):
    t0 = time.perf_counter()
    x, s, sz, info = PO.detect(_load_q(OUT / 'qcache' / f'{uid}.npy'), _P, return_info=True)
    return uid, x, s, sz, time.perf_counter() - t0, info


def raw_maps(par: dict, workers: int):
    import multiprocessing as mp
    import tls_bench as B
    _P.clear()
    _P.update(par)
    jobs = []
    for site in (B.CC, B.KC, B.OQ):
        eye = _eyes(site)
        jobs += [(site, i) for i in range(len(eye))]
    with mp.get_context('fork').Pool(workers) as pool:
        res = pool.map(_vjob, jobs, chunksize=8)
    out = {}
    for site in (B.CC, B.KC, B.OQ):
        eye = _eyes(site)
        rs = [r for r in res if r[0] == site]
        out[site] = dict(xyz=np.concatenate([r[2] + eye[r[1]] for r in rs]),
                         score=np.concatenate([r[3] for r in rs]), size=np.concatenate([r[4] for r in rs]),
                         view=np.concatenate([np.full(len(r[2]), r[1]) for r in rs]), eyes=eye)
    return out


def merged_map(raw: dict, radius=0.3, min_obs=2):
    from ellipse_recog.landmarks.map import merge
    x, s, sz, nobs, _, _ = merge(raw['xyz'], np.abs(raw['score']).astype(np.float64),
                                 np.asarray(raw['size'], np.float64), {}, raw['view'], radius, min_obs)
    return x


def nearest_raw(lm_fn, raws: dict, Q: pd.DataFrame, draws=5, seed=0):
    """ORACLE: shares of query landmarks with a raw detection of the nearest viewpoint (to the true position) within
    0.3 m (3D, horizontal), and at false poses (fe_repeat rule) against the raw detections of the viewpoint nearest to
    the false position."""
    from scipy.spatial import cKDTree
    import tls_bench as B
    T = B.truth()
    rng = np.random.default_rng(seed)
    rows = []
    for site, g in Q.groupby('site'):
        R_ = raws[site]
        etree = cKDTree(R_['eyes'][:, :2])
        by_view = {}
        o = np.argsort(R_['view'], kind='stable')
        ends = np.searchsorted(R_['view'][o], np.arange(len(R_['eyes']) + 1))
        for r in g.itertuples():
            x = np.asarray(lm_fn(r.uid), np.float64).reshape(-1, 3)
            Tg = T[r.uid]
            xw = x @ Tg[:3, :3].T + Tg[:3, 3]

            def hits(pts, at):
                d, j = etree.query(at[:2])
                if j not in by_view:
                    m = R_['xyz'][o[ends[j]:ends[j + 1]]]
                    by_view[j] = (cKDTree(m) if len(m) else None, cKDTree(m[:, :2]) if len(m) else None)
                t3, t2 = by_view[j]
                if t3 is None or not len(pts):
                    return 0, 0
                return int((t3.query(pts)[0] < 0.3).sum()), int((t2.query(pts[:, :2])[0] < 0.3).sum())
            f3, f2 = hits(xw, Tg[:3, 3])
            c3 = c2 = 0.0
            for _ in range(draws):
                ang = rng.uniform(0, 2 * np.pi)
                Rz = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]])
                sh, be = rng.uniform(3, 20), rng.uniform(0, 2 * np.pi)
                dt = np.array([sh * np.cos(be), sh * np.sin(be), 0])
                xf = (xw - Tg[:3, 3]) @ Rz.T + Tg[:3, 3] + dt
                a3, a2 = hits(xf, Tg[:3, 3] + dt)
                c3 += a3 / draws
                c2 += a2 / draws
            rows.append(dict(site=site, env=r.env, n=len(x), f3=f3, f2=f2, c3=c3, c2=c2))
    d = pd.DataFrame(rows)
    out = []
    for env, gg in d.groupby('env'):
        n = gg.n.sum()
        out.append(dict(env=env, per_query=float(gg.n.median()), raw_f3=round(gg.f3.sum() / n, 3),
                        raw_f2=round(gg.f2.sum() / n, 3), raw_c3=round(gg.c3.sum() / n, 4),
                        raw_c2=round(gg.c2.sum() / n, 4), raw_rep3_per_query=round(gg.f3.sum() / len(gg), 2)))
    return pd.DataFrame(out)


def audit_one(name, lm_fn, raws, merge_r, min_obs, Q):
    import fe_repeat as FR
    maps = {s: (merged_map(raws[s], merge_r, min_obs), np.zeros(0, int)) for s in raws}
    maps = {s: (m, np.zeros(len(m), int)) for s, (m, _) in maps.items()}
    d = FR.bench(lambda u: (lm_fn(u), np.zeros(len(lm_fn(u)), int)), maps, queries=Q)
    t = FR.table(d)
    t['rep3_per_query'] = [round(float(d[d.env == e]['f3@0.3'].sum() / (d.env == e).sum()), 2) for e in t.env]
    t = t.merge(nearest_raw(lm_fn, raws, Q), on='env', suffixes=('', '_raw'))
    t.insert(0, 'det', name)
    t['map_lm'] = sum(len(m[0]) for m in maps.values())
    return t


def cmd_audit(a):
    import multiprocessing as mp
    import cand_cover as CC
    Q = sample()
    GRID['g'] = a.grid
    tv = 'v3sub' if a.grid == '3' else 'v5sub'
    rows = []
    if a.stored:
        for det, key, mo in (('objects', 'objects', 2), ('topview@r03', 'topview', 3)):
            raws = {}
            for site in Q.site.unique():
                z = CC.tls_map(det, site, tv)
                raws[site] = dict(xyz=z['xyz'].astype(np.float64), score=np.abs(z['score']), size=z['size'],
                                  view=z['view'].astype(np.int64),
                                  eyes=np.load(CC.grid_file(site, tv)) if tv == 'v3sub' else _eyes(site))

            def lm_fn(u, key=key):
                return np.load(GRAV / key / f'{u}.npz')['xyz']
            rows.append(audit_one(f'stored {key} ({mo} views)', lm_fn, raws, 0.3, mo, Q))
            print(rows[-1].to_string(index=False), flush=True)
    if a.skip_pr:
        return
    par = {**json.loads(a.params)} if a.params else {}
    t0 = time.time()
    raws = raw_maps(par, a.workers)
    t_map = time.time() - t0
    _P.clear()
    _P.update(par)
    with mp.get_context('fork').Pool(a.workers) as pool:
        res = pool.map(_qdet, list(Q.uid), chunksize=4)
    lm = {}
    for uid, x, s, sz, dt, info in res:
        R = np.load(GRAV / 'objects' / f'{uid}.npz')['R']
        lm[uid] = x @ R
    times = np.array([r[4] for r in res])
    for mo in a.min_obs:
        t = audit_one(f'{a.name} ({mo} views)', lambda u: lm[u], raws, 0.3, mo, Q)
        t['ms_median'] = round(1e3 * float(np.median(times)), 1)
        rows.append(t)
    T = pd.concat(rows)
    pd.set_option('display.width', 300)
    print(f'# params {json.dumps(par)}; map side {t_map:.0f} s', flush=True)
    print(T.to_string(index=False), flush=True)
    (OUT / 'audit').mkdir(parents=True, exist_ok=True)
    T.assign(params=json.dumps(par), grid=a.grid).to_csv(OUT / 'audit' / f'{a.name}_g{a.grid}.csv', index=False)


def cmd_combo(a):
    """ORACLE: absolute repeatable landmarks per query (3D, 0.3 m, true pose) and chance per query (false poses), per
    site and env, for the stored landmarks (objects 0.3 m / 2 views, corners 0.3 m / 3 views) with and without
    objects_pr (0.3 m / 2 views), each tag against its own merged map."""
    import multiprocessing as mp
    import cand_cover as CC
    import fe_repeat as FR
    Q = sample()
    GRID['g'] = a.grid
    tv = 'v3sub' if a.grid == '3' else 'v5sub'
    par = json.loads(a.params) if a.params else {}
    raws = raw_maps(par, a.workers)
    _P.clear()
    _P.update(par)
    with mp.get_context('fork').Pool(a.workers) as pool:
        res = pool.map(_qdet, list(Q.uid), chunksize=4)
    lmq = {uid: x @ np.load(GRAV / 'objects' / f'{uid}.npz')['R'] for uid, x, *_ in res}
    maps = {}
    for site in Q.site.unique():
        parts = []
        for tag, (det, mo) in enumerate((('objects', 2), ('topview@r03', 3))):
            z = CC.tls_map(det, site, tv)
            parts.append((merged_map(dict(xyz=z['xyz'].astype(np.float64), score=np.abs(z['score']), size=z['size'],
                                          view=z['view'].astype(np.int64)), 0.3, mo), tag))
        parts.append((merged_map(raws[site], 0.3, 2), 2))
        maps[site] = (np.concatenate([p for p, _ in parts]), np.concatenate([np.full(len(p), t) for p, t in parts]))

    def lm_fn(u):
        xs = [np.load(GRAV / 'objects' / f'{u}.npz')['xyz'], np.load(GRAV / 'topview' / f'{u}.npz')['xyz'], lmq[u]]
        return np.concatenate(xs), np.concatenate([np.full(len(x), t) for t, x in enumerate(xs)])
    d = FR.bench(lm_fn, maps, queries=Q)
    rows = []
    for (site, env), g in d.groupby(['site', 'env']):
        nq = g.groupby(['site', 'env']).ngroups and len(g[g.tag == 0])
        st, pr = g[g.tag < 2], g[g.tag == 2]
        rows.append(dict(site=site, env=env, queries=nq,
                         lm_stored=round(st.n.sum() / nq, 1), rep_stored=round(st['f3@0.3'].sum() / nq, 2),
                         chance_stored=round(st['c3@0.3'].sum() / nq, 3),
                         lm_pr=round(pr.n.sum() / nq, 1), rep_pr=round(pr['f3@0.3'].sum() / nq, 2),
                         chance_pr=round(pr['c3@0.3'].sum() / nq, 3),
                         rep_all=round(g['f3@0.3'].sum() / nq, 2), chance_all=round(g['c3@0.3'].sum() / nq, 3)))
    T = pd.DataFrame(rows)
    pd.set_option('display.width', 300)
    print(f'# combo grid {a.grid} params {json.dumps(par)}')
    print(T.to_string(index=False))
    (OUT / 'audit').mkdir(parents=True, exist_ok=True)
    T.to_csv(OUT / 'audit' / f'combo_{a.name}_g{a.grid}.csv', index=False)


# ---- tuning queries, _in format -------------------------------------------------------------------------------------
_QN = {}


def _fulljob(row):
    import tls_bench as B
    uid = row['uid']
    f = _QN['dir'] / f'{uid}.npz'
    if f.exists():
        return 0, 0.0
    p, _ = B.load_cloud(row, 'sub')
    R = np.load(GRAV / 'objects' / f'{uid}.npz')['R']
    t0 = time.perf_counter()
    x, s, sz = PO.detect(p @ R.T, _QN['par'])
    dt = time.perf_counter() - t0
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, xyz=np.asarray(x, np.float64).reshape(-1, 3) @ R, score=s, size=sz, R=R, t=np.float64(dt))
    return 1, dt


def cmd_query(a):
    import multiprocessing as mp
    import fe_repeat as FR
    Q = FR.tuning_queries()
    _QN.update(dir=OUT / 'q' / a.name, par={**PARAMS, **(json.loads(a.params) if a.params else {})})
    (OUT / 'q' / a.name).mkdir(parents=True, exist_ok=True)
    (OUT / 'q' / a.name / 'params.json').write_text(json.dumps(_QN['par']))
    t0 = time.time()
    with mp.get_context('fork').Pool(a.workers) as pool:
        res = list(pool.imap_unordered(_fulljob, [dict(r) for _, r in Q.iterrows()], chunksize=2))
    ts = [r[1] for r in res if r[0]]
    print(f'{a.name}: {sum(r[0] for r in res)} new of {len(Q)} ({time.time() - t0:.0f} s); detector median '
          f'{1e3 * np.median(ts) if ts else 0:.0f} ms', flush=True)


# ---- map-side detectors for fe_mapb render-detect ------------------------------------------------------------------
def det_c(q):
    import fe_views as FVw
    return FVw.frontend_c(q)


def det_pr(q):
    x, s, sz = PO.detect(np.asarray(q, np.float64), params())
    return np.asarray(x).reshape(-1, 3), s, sz, np.zeros(len(x), np.int64)


def det_add(q):
    xc, sc, zc, tc = det_c(q)
    x, s, sz = PO.detect(np.asarray(q, np.float64), params())
    return (np.concatenate([xc, np.asarray(x).reshape(-1, 3)]), np.concatenate([sc, s]).astype(np.float32),
            np.concatenate([zc, sz]).astype(np.float32), np.concatenate([np.asarray(tc, np.int64),
                                                                          np.full(len(x), 2, np.int64)]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['sample', 'cache-q', 'cache-v', 'audit', 'query', 'combo'])
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--name', default='pr')
    ap.add_argument('--params', default='')
    ap.add_argument('--stored', action='store_true')
    ap.add_argument('--grid', default='3', choices=['3', '5'])
    ap.add_argument('--skip_pr', action='store_true')
    ap.add_argument('--min_obs', type=int, nargs='+', default=[2])
    a = ap.parse_args()
    {'sample': cmd_sample, 'cache-q': cmd_cache_q, 'cache-v': cmd_cache_v, 'audit': cmd_audit,
     'query': cmd_query, 'combo': cmd_combo}[a.cmd](a)


if __name__ == '__main__':
    main()
