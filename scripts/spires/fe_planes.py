"""Front-end study on Oxford Spires, agent planes (2026-12-29): true-3D landmarks from pairs of planes
(``ellipse_recog.landmarks.plane_edges``): edges of two wall patches met with the canonical plane (floor + 1 m) as
tag 1, 3D clusters of the non-plane centroids as tag 0; vertical and floor from the planes (no IMU, no top view).

  extract --variant V [--params JSON] [--imu] --side q|t --worker w --nw n
        query side: the cached 0.1 m centroids of the tuning 1 s submaps (fe_planes_cache.py); TLS side: the virtual
        1 s submaps of the viewpoints (fe_vsub_cache.vsub), landmarks moved to the site frame. --imu: the IMU vertical
        instead of the scene vertical (comparison only; query side).
  rep --variant V [--tv V] [--merge 0.6] [--clpos centroid|canon] [--kinds K] [--clcap N] [--min-obs 1]
        kinds: '+'-joined of edges, clusters, objects (stored, tag 0), corners (stored top-view corners, tag 1),
        ccorners (the same at the canonical height), poles (pole clusters as tag 1)
        repeatability (fe_repeat.bench, ORACLE) against a TLS map of the same kinds, the tilt audit (ORACLE) and
        the position error of the matches.
  map --variant V [--tv V] [--merge 0.6] [--clpos ...] [--kinds ...] [--min-obs 1] --name NAME
        TLS landmark maps (E._merged, E._landmark_map) under OUT/maps/NAME (for the engine runner fe_planes_e2e.py).

Variants of the study (params of plane_edges.extract): v1 {}; v2 {vertical_walls, pair_deg 25, min_sup 3};
v3/v4 {vertical_walls, multi_start, pair_deg 20, min_sup 3, min_overlap -1} (v4: query side only, final vertical).
Best rows: front-end C with the scene vertical of v4 and the map builder with --min-obs 1 (map Co1; e2e
`fe_planes_e2e.py run --name Co1 --variant v4 --kinds corners+objects --level scene`).

Ground truth: read only by ``rep`` (audit). Outputs: /media/leonard/T9/ellipse-recog/spires_frontend/planes/.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import sys
import time
from pathlib import Path

for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(k, '1')
os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'src'))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'scripts' / 'study'))
import tls_bench as B  # noqa: E402
import fe_repeat as FR  # noqa: E402
import fe_vsub_cache as VC  # noqa: E402
from ellipse_recog.landmarks import plane_edges as PE  # noqa: E402

OUT = Path('/media/leonard/T9/ellipse-recog/spires_frontend/planes')
VOX = OUT / 'vox'
SITES = (B.CC, B.KC, B.OQ)


def _keep(o):
    return {k: o[k] for k in ('xyz', 'tag', 'score', 'size', 'up', 'floor', 'cent', 'pole', 'info')}


def cmd_extract(a):
    params = json.loads(a.params) if a.params else {}
    d = OUT / 'var' / a.variant
    d.mkdir(parents=True, exist_ok=True)
    (d / 'params.json').write_text(json.dumps(dict(params=params, imu=a.imu, defaults=PE.DEFAULTS), default=str))
    res = []
    if a.side == 'q':
        Q = FR.tuning_queries()
        for i, r in enumerate(Q.itertuples()):
            if i % a.nw != a.worker:
                continue
            z = np.load(VOX / f'{r.uid}.npz')
            up = z['R'].T @ [0, 0, 1.0] if a.imu else None
            t0 = time.perf_counter()
            o = PE.extract(z['v'].astype(np.float64), params, up=up, voxelised=True)
            res.append(dict(uid=r.uid, site=r.site, env=r.env, t=time.perf_counter() - t0, **_keep(o)))
    else:
        k = 0
        for site in SITES:
            E = VC.eyes(site)
            for i, e in enumerate(E):
                k += 1
                if k % a.nw != a.worker:
                    continue
                t0 = time.perf_counter()
                o = PE.extract(VC.vsub(site, i), params, up=None if not a.imu else np.array([0, 0, 1.0]))
                o = _keep(o)
                o['xyz'] = o['xyz'] + e
                o['cent'] = o['cent'] + e
                res.append(dict(site=site, view=i, eye=e, t=time.perf_counter() - t0, **o))
    with open(d / f'{a.side}_{a.worker}.pkl', 'wb') as f:
        pickle.dump(res, f)
    print(a.variant, a.side, a.worker, len(res), flush=True)


def load(variant, side):
    out = []
    for f in sorted(glob.glob(str(OUT / 'var' / variant / f'{side}_*.pkl'))):
        out += pickle.load(open(f, 'rb'))
    return out


def positions(o, clpos):
    """xyz, tag of one result with the cluster position rule applied (edges are always at the canonical plane)."""
    x, tg = o['xyz'].copy(), o['tag']
    if clpos == 'canon' and len(o['cent']):
        u = o['up']
        k = np.flatnonzero(tg == 0)
        c = o['cent']
        canon = o['floor'] + 1.0
        nonpole = ~o['pole']
        xc = c + np.outer(canon - c @ u, u)
        x[k[nonpole]] = xc[nonpole]
    if POLES and len(o['pole']):         # pole-like clusters (axis foot at the canonical plane) join the edges (tag 1)
        tg = tg.copy()
        tg[np.flatnonzero(o['tag'] == 0)[o['pole']]] = 1
    return x, tg


def stored(det, uid=None, site=None):
    import cand_cover as CC
    if uid is not None:
        z = B.load_lm(det, 'sub', uid)
        return np.asarray(z['xyz'], np.float64).reshape(-1, 3), np.abs(z['score']), np.asarray(z['size'])
    z = CC.tls_map(det, site, 'v5sub')
    return z['xyz'].astype(np.float64), np.abs(z['score']), np.asarray(z['size'], np.float32), z['view'].astype(int)


MIN_OBS = 0        # map builder: views a landmark must be seen in (0: the stored 2)
POLES = False      # kinds with '+poles'
CLCAP = 0          # clusters kept per query / per TLS view (largest first); 0: all


def _clcap(k, score):
    if CLCAP and len(k) > CLCAP:
        k = k[np.sort(np.argsort(-np.asarray(score)[k], kind='stable')[:CLCAP])]
    return k


def query_lm(o, kinds, clpos, cap=None):
    """Query landmarks (scan frame): xyz, score, size, tag for the kinds of a variant."""
    x, tg = positions(o, clpos)
    s_, sz = np.asarray(o['score'], np.float32), np.asarray(o['size'], np.float32)
    parts = []
    if 'edges' in kinds:
        k = tg == 1
        parts.append((x[k], s_[k], sz[k], np.ones(k.sum(), np.int8)))
    if 'clusters' in kinds:
        k = _clcap(np.flatnonzero(tg == 0), s_)
        k = k[np.argsort(-s_[k], kind='stable')]
        parts.append((x[k], s_[k], sz[k], np.zeros(len(k), np.int8)))
    if 'ccorners' in kinds:           # stored top-view corners, height replaced by the canonical plane (floor + 1 m)
        xo, so, zo = stored('topview@r03', uid=o['uid'])
        u = np.asarray(o['up'], float)
        xo = xo + np.outer(o['floor'] + 1.0 - xo @ u, u)
        parts.append((xo, so.astype(np.float32), zo.astype(np.float32), np.ones(len(xo), np.int8)))
    elif 'corners' in kinds:          # stored top-view corners of front-end C, added to the edges (tag 1)
        xo, so, zo = stored('topview@r03', uid=o['uid'])
        parts.append((xo, so.astype(np.float32), zo.astype(np.float32), np.ones(len(xo), np.int8)))
    if 'objects' in kinds:
        xo, so, zo = stored('objects', uid=o['uid'])
        parts.append((xo, so.astype(np.float32), zo.astype(np.float32), np.zeros(len(xo), np.int8)))
    x, s_, sz, tg = (np.concatenate([p[i] for p in parts]) for i in range(4))
    if cap is None:
        cap = 2000 if 'corners' in kinds else 300
    if len(x) > cap:          # keep every edge first, then the largest clusters / objects
        o_ = np.lexsort((-s_, -tg))[:cap]
        x, s_, sz, tg = x[o_], s_[o_], sz[o_], tg[o_]
    return x, s_, sz, tg


def tls_obs(T, site, kinds, clpos):
    """Raw TLS observations per tag for the map builder: [((xyz, sal, size, view), tag), ...]."""
    obs = []
    rows = [o for o in T if o['site'] == site]
    for tag, kind in ((0, 'clusters' if 'clusters' in kinds else 'objects'), (1, 'edges')):
        if kind not in kinds:
            continue
        if kind == 'objects':
            x, s_, sz, v = stored('objects', site=site)
            obs.append(((x, s_, sz, v), 0))
            continue
        xs, ss, zs, vs = [], [], [], []
        for o in rows:
            x, tg = positions(o, clpos)
            k = np.zeros(len(tg), bool)
            k[_clcap(np.flatnonzero(tg == tag), o['score']) if tag == 0 else np.flatnonzero(tg == tag)] = True
            xs.append(x[k]), ss.append(np.asarray(o['score'])[k]), zs.append(np.asarray(o['size'])[k])
            vs.append(np.full(k.sum(), o['view']))
        obs.append(((np.concatenate(xs), np.concatenate(ss).astype(np.float64), np.concatenate(zs),
                     np.concatenate(vs)), tag))
    if 'corners' in kinds:
        x, s_, sz, v = stored('topview@r03', site=site)
        if 'ccorners' in kinds:       # the floor of each view from the plane front-end (site z is the vertical)
            fl = {o['view']: o['eye'][2] + o['floor'] for o in rows}
            x = x.copy()
            x[:, 2] = np.array([fl[int(j)] for j in v]) + 1.0
        obs.append(((x, s_, sz, v), 1))
    return obs


def build_map(T, site, kinds, clpos, merge):
    import tls_e2e as E
    keep, keep_o = E.MERGE_RADIUS, E.MIN_OBS
    E.MERGE_RADIUS = merge
    E.MIN_OBS = MIN_OBS or keep_o
    try:
        eyes = VC.eyes(site)
        poses = np.tile(np.eye(4), (len(eyes), 1, 1))
        poses[:, :3, 3] = eyes
        lm = E._landmark_map(E._merged(tls_obs(T, site, kinds, clpos), len(eyes)), poses, 'planes')
    finally:
        E.MERGE_RADIUS, E.MIN_OBS = keep, keep_o
    return lm


def cmd_rep(a):
    Qr = load(a.variant, 'q')
    T = load(a.tv or a.variant, 't')
    print(f'{len(Qr)} queries, {len(T)} views', flush=True)
    maps = {}
    for site in SITES:
        lm = build_map(T, site, a.kinds, a.clpos, a.merge)
        maps[site] = (lm.xyz, lm.tag)
        print(site, 'map landmarks per tag', {int(t): int((lm.tag == t).sum()) for t in np.unique(lm.tag)}, flush=True)
    by = {o['uid']: o for o in Qr}

    def lm_fn(uid):
        x, _, _, tg = query_lm(by[uid], a.kinds, a.clpos)
        return x, tg
    Q = FR.tuning_queries()
    Q = Q[Q.uid.isin(by)]
    d = FR.bench(lm_fn, maps, Q)
    pd.set_option('display.width', 250)
    print(FR.table(d).to_string(index=False))
    print(FR.table(d, by=('tag', 'site', 'env')).to_string(index=False))
    # ORACLE audits: tilt error of the vertical, upper floor of Christ Church, position error of the matches
    Tr = B.truth()
    from scipy.spatial import cKDTree
    rows = []
    for o in Qr:
        Tg = Tr[o['uid']]
        tu = Tg[:3, :3].T @ [0, 0, 1.0]
        x, tg = lm_fn(o['uid'])
        xw = x @ Tg[:3, :3].T + Tg[:3, 3]
        mx, mt = maps[o['site']]
        err = {}
        for t in (0, 1):
            k = tg == t
            if k.sum() and (mt == t).sum():
                dd, j = cKDTree(mx[mt == t]).query(xw[k])
                err[t] = (dd[dd < 0.3], (xw[k] - mx[mt == t][j])[dd < 0.3, 2])
        rows.append(dict(uid=o['uid'], site=o['site'], env=o['env'], upper=bool(Tg[2, 3] > 5.3),
                         tilt=float(np.degrees(np.arccos(np.clip(o['up'] @ tu, -1, 1)))),
                         floor_err=float(o['floor'] + Tg[2, 3]) if False else np.nan,
                         n_e=int((tg == 1).sum()), n_c=int((tg == 0).sum()), t=o['t'],
                         e_med=float(np.median(err[1][0])) if 1 in err and len(err[1][0]) else np.nan,
                         e_dz=float(np.median(np.abs(err[1][1]))) if 1 in err and len(err[1][1]) else np.nan,
                         c_med=float(np.median(err[0][0])) if 0 in err and len(err[0][0]) else np.nan,
                         **{f'i_{k}': v for k, v in o['info'].items()}))
    R = pd.DataFrame(rows)
    print('tilt error deg (ORACLE): median %.2f p95 %.2f max %.2f' % (R.tilt.median(), R.tilt.quantile(.95),
                                                                       R.tilt.max()))
    print(R.groupby(['env']).agg(q=('uid', 'size'), n_e=('n_e', 'median'), n_c=('n_c', 'median'),
                                 e_med=('e_med', 'median'), e_dz=('e_dz', 'median'), c_med=('c_med', 'median'),
                                 tilt=('tilt', 'median'), t=('t', 'median')).to_string())
    up = R[(R.site == B.CC) & R.upper]
    print('Christ Church upper floor (ORACLE z > 5.3):', len(up), 'queries, edges median', up.n_e.median(),
          'clusters median', up.n_c.median())
    # lost edges (stage counts, median over queries)
    cols = [c for c in R.columns if c.startswith('i_')]
    print(R.groupby('env')[cols].median().to_string())
    tag = f'{a.variant}_{a.tv or a.variant}_{a.kinds}_{a.clpos}_m{a.merge}_cl{CLCAP}_o{MIN_OBS}'
    (OUT / 'rep').mkdir(exist_ok=True)
    d.to_csv(OUT / 'rep' / f'{tag}.csv', index=False)
    R.to_csv(OUT / 'rep' / f'{tag}_q.csv', index=False)


def cmd_map(a):
    T = load(a.tv or a.variant, 't')
    for site in SITES:
        lm = build_map(T, site, a.kinds, a.clpos, a.merge)
        wd = OUT / 'w' / 'maps' / f'{site}-{a.name}-v5sub'
        wd.mkdir(parents=True, exist_ok=True)
        lm.save(wd / 'landmarks.npz')
        (wd / '.built').write_text(json.dumps(dict(variant=a.variant, tv=a.tv, kinds=a.kinds, clpos=a.clpos,
                                                   merge=a.merge, clcap=CLCAP, landmarks=len(lm))))
        print(wd, len(lm), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['extract', 'rep', 'map'])
    ap.add_argument('--variant', required=True)
    ap.add_argument('--tv', default=None)
    ap.add_argument('--params', default='')
    ap.add_argument('--imu', action='store_true')
    ap.add_argument('--side', default='q')
    ap.add_argument('--worker', type=int, default=0)
    ap.add_argument('--nw', type=int, default=1)
    ap.add_argument('--merge', type=float, default=0.6)
    ap.add_argument('--clpos', default='centroid')
    ap.add_argument('--kinds', default='edges+clusters')
    ap.add_argument('--name', default='')
    ap.add_argument('--clcap', type=int, default=0)
    ap.add_argument('--min-obs', type=int, default=0)
    a = ap.parse_args()
    global CLCAP, POLES, MIN_OBS
    MIN_OBS = a.min_obs
    CLCAP = a.clcap
    POLES = 'poles' in a.kinds
    {'extract': cmd_extract, 'rep': cmd_rep, 'map': cmd_map}[a.cmd](a)


if __name__ == '__main__':
    main()
