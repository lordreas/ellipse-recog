"""Spires front-end study, agent "height": the z of the landmarks and the ground model of front-end C
(src/ellipse_recog/landmarks/floor_frame.py). Tuning sequences only.

  extract --side query|map [--workers 3]   landmarks of every variant per tuning query (1 s submap, IMU levelled) and
                                           per TLS viewpoint (virtual 1 s submap, fe_vsub_cache)
  repeat [--merge 0.6] [--minobs 2]        maps per variant (stored map builder) and fe_repeat tables (ORACLE)
  diag                                     ORACLE audit of dz among horizontal matches

Variants (one key per tag): objects 'o_<det>_<z>' and corners 'c_<det>[_z<m>]'; det = ground model of the detection
(grid = stored, plane, hybrid, clip); objects z = centroid | canon (model ground + 1 m) | band (mean z of the part
0.3-2 m above the model ground) | canon<m> (stored detection, canonical z of model m); corners z = model ground + band
middle, '_z<m>': stored detection with the ground of model m.
"""
from __future__ import annotations

import argparse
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
sys.path.insert(0, str(HERE.parents[1] / 'scripts' / 'study'))
import tls_bench as B  # noqa: E402
import fe_vsub_cache as VC  # noqa: E402
from ellipse_recog.landmarks import floor_frame as FF  # noqa: E402

OUT = Path('/media/leonard/T9/ellipse-recog/spires_frontend/height')
H_QUERY, H_VIEW = 1.85, 1.6
MODELS = ('grid', 'plane', 'hybrid', 'clip')
SITES = (B.CC, B.KC, B.OQ)


def run_all(pl: np.ndarray, sensor_h: float) -> dict:
    """Every variant of one levelled cloud (sensor at the origin). xyz in the levelled frame."""
    out, tm = {}, {}
    t0 = time.perf_counter()
    plane, info = FF.fit_floor(pl, sensor_h)
    tm['t_plane'] = time.perf_counter() - t0
    out['plane'] = np.asarray(plane, np.float64)
    out['plane_info'] = np.array([info['ok'], info['cells'], info['inl'], info['tilt']], np.float64)
    # grid ground at the sensor (lowest point of the 3 x 3 cells of 2 m around the origin) for the audit
    g, go = FF.ground_grid(pl[np.hypot(pl[:, 0], pl[:, 1]) >= 1.0], 2.0)
    out['grid_at_sensor'] = FF.ground_at(g, go, 2.0, np.zeros((1, 2)))
    others = tuple(m for m in MODELS if m != 'grid')
    for det in MODELS:
        t0 = time.perf_counter()
        zx = others if det == 'grid' else ()
        o, sal, size, ox = FF.objects(pl, det, plane, ('centroid', 'canon', 'band'), zextra=zx)
        tm[f't_o_{det}'] = time.perf_counter() - t0
        for zm, x in o.items():
            out[f'o_{det}_{zm}'] = x
        for m, z in ox.items():
            out[f'o_{det}_canon{m}'] = np.c_[o['centroid'][:, :2], z]
        out[f'o_{det}_s'], out[f'o_{det}_sz'] = sal, size
        t0 = time.perf_counter()
        x, s, k, cx = FF.topview(pl, det, plane, zextra=zx)
        tm[f't_c_{det}'] = time.perf_counter() - t0
        out[f'c_{det}'] = x
        for m, z in cx.items():
            out[f'c_{det}_z{m}'] = np.c_[x[:, :2], z]
        out[f'c_{det}_s'], out[f'c_{det}_k'] = s, k
    out.update({k: np.float64(v) for k, v in tm.items()})
    return out


EXTRA = ('asym', 'low15')
CEIL_MIN = 0.2


def run_extra(pl: np.ndarray, sensor_h: float) -> dict:
    """Second pass: the banded ground models (objects centroid and canon, corners)."""
    out = {}
    plane, _ = FF.fit_floor(pl, sensor_h)
    for det in EXTRA:
        t0 = time.perf_counter()
        o, sal, size, _ = FF.objects(pl, det, plane, ('centroid', 'canon'))
        out[f't_o_{det}'] = np.float64(time.perf_counter() - t0)
        for zm, x in o.items():
            out[f'o_{det}_{zm}'] = x
        out[f'o_{det}_s'], out[f'o_{det}_sz'] = sal, size
        t0 = time.perf_counter()
        x, s, k, _ = FF.topview(pl, det, plane)
        out[f't_c_{det}'] = np.float64(time.perf_counter() - t0)
        out[f'c_{det}'], out[f'c_{det}_s'], out[f'c_{det}_k'] = x, s, k
    return out


class Both(dict):
    """Keys of the first and the second pass of one cloud."""
    def __init__(self, f1, f2):
        super().__init__(np.load(f1))
        for f in (f2, Path(str(f2).replace('lm2', 'lm3'))):
            if f.exists():
                self.update(np.load(f))
        self._auto()
        self.files = list(self.keys())

    def _auto(self):
        """'auto' variants: the plane model under a roof (ceiling share >= CEIL_MIN), else the banded model asym."""
        if 'ceil' not in self or 'c_asym' not in self:
            return
        src = 'plane' if float(self['ceil']) >= CEIL_MIN else 'asym'
        for t, sfx in (('c', ('', '_s', '_k')), ('o', ('_centroid', '_s', '_sz'))):
            for x in sfx:
                self[f'{t}_auto{x}'] = self[f'{t}_{src}{x}']


def load_q(uid):
    return Both(qpath(uid), OUT / 'lm2' / f'{uid}.npz')


def load_v(site, i):
    return Both(vpath(site, i), OUT / 'vlm2' / site / f'{i:05d}.npz')


def qpath(uid):
    return OUT / 'lm' / f'{uid}.npz'


def vpath(site, i):
    return OUT / 'vlm' / site / f'{i:05d}.npz'


PASS = 1


def _job_query(row):
    f = qpath(row['uid']) if PASS == 1 else OUT / f'lm{PASS}' / f"{row['uid']}.npz"
    if f.exists():
        return 0
    t0 = time.perf_counter()
    p, R = B.load_cloud(row, 'sub')
    t_load = time.perf_counter() - t0
    if PASS == 3:
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, ceil=np.float64(FF.ceiling_share(p @ R.T)))
        return 1
    if PASS == 2:
        out = run_extra(p @ R.T, H_QUERY)
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, **out)
        return 1
    out = run_all(p @ R.T, H_QUERY)
    out['R'], out['t_load'], out['n_points'] = R, np.float64(t_load), np.int64(len(p))
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f'{f.stem}.{os.getpid()}.tmp.npz')
    np.savez(tmp, **out)
    tmp.replace(f)
    return 1


def _job_view(job):
    site, i = job
    f = vpath(site, i) if PASS == 1 else OUT / f'vlm{PASS}' / site / f'{i:05d}.npz'
    if f.exists():
        return 0
    if PASS == 3:
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, ceil=np.float64(FF.ceiling_share(VC.vsub(site, i))))
        return 1
    out = (run_all if PASS == 1 else run_extra)(VC.vsub(site, i), H_VIEW)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f'{f.stem}.{os.getpid()}.tmp.npz')
    np.savez(tmp, **out)
    tmp.replace(f)
    return 1


def tuning_queries():
    import fe_repeat
    return fe_repeat.tuning_queries()


def cmd_extract(a):
    import multiprocessing as mp
    global PASS
    PASS = a.pass_
    if a.side == 'query':
        Q = tuning_queries()
        if a.limit:
            Q = Q.groupby('site', group_keys=False).head(a.limit)
        jobs, fn = [dict(r) for _, r in Q.iterrows()], _job_query
    else:
        jobs = [(s, i) for s in SITES for i in range(len(VC.eyes(s)))]
        if a.limit:
            jobs = [j for j in jobs if j[1] < a.limit]
        fn = _job_view
    t0 = time.time()
    n = 0
    with mp.get_context('fork').Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(fn, jobs, chunksize=2)):
            n += r
            if k % 100 == 0:
                print(f'{a.side}: {k}/{len(jobs)} ({time.time() - t0:.0f} s)', flush=True)
    print(f'{a.side}: {n} new of {len(jobs)} ({time.time() - t0:.0f} s)', flush=True)


# ---- maps and repeatability ----------------------------------------------------------------------------------------
def variant_keys(z) -> tuple[list, list]:
    o = sorted(k for k in z.files if k.startswith('o_') and not k.endswith(('_s', '_sz')))
    c = sorted(k for k in z.files if k.startswith('c_') and not k.endswith(('_s', '_k')))
    return o, c


def _score(key, z):
    det = key.split('_')[1]
    return (z[f'o_{det}_s'], z[f'o_{det}_sz']) if key.startswith('o_') else \
        (np.abs(z[f'c_{det}_s']), np.zeros(len(z[f'c_{det}_s'])))


def raw_views(site, keys, maprange: float = 0.0):
    """Raw detections of every viewpoint per variant key, site frame: {key: (xyz, score, size, view)}; maprange > 0:
    only the detections within this horizontal distance of their viewpoint."""
    E_ = VC.eyes(site)
    acc = {k: ([], [], [], []) for k in keys}
    for i, e in enumerate(E_):
        z = load_v(site, i)
        for k in keys:
            x = z[k]
            s_, sz = _score(k, z)
            if maprange > 0:
                kk = np.hypot(x[:, 0], x[:, 1]) <= maprange
                x, s_, sz = x[kk], s_[kk], sz[kk]
            acc[k][0].append(x + e), acc[k][1].append(s_), acc[k][2].append(sz)
            acc[k][3].append(np.full(len(x), i))
    return {k: tuple(np.concatenate(v) for v in vals) for k, vals in acc.items()}


def merged(raw, radius, minobs):
    from ellipse_recog.landmarks.map import merge
    x, s_, sz, v = raw
    if not len(x):
        return np.zeros((0, 3))
    return merge(x, s_.astype(np.float64), sz.astype(np.float64), {}, v, radius, minobs)[0]


def cmd_repeat(a):
    import fe_repeat
    Q = tuning_queries()
    if a.upper:                          # ORACLE: Christ Church queries on the upper floor (true z above 5.3 m)
        T = B.truth()
        Q = Q[(Q.site == B.CC) & np.array([T[u][2, 3] > 5.3 for u in Q.uid])].reset_index(drop=True)
    z0 = load_v(B.CC, 0)
    ok, ck = variant_keys(z0)
    keys = [k for k in ok + ck if not a.keys or k in a.keys.split(',')]
    maps = {}
    for site in SITES:
        raw = raw_views(site, keys, a.maprange)
        maps[site] = {k: merged(raw[k], a.merge, a.minobs) for k in keys}
        print(site, {k: len(v) for k, v in maps[site].items() if k.endswith(('centroid', 'grid'))}, flush=True)
    cache = {}

    def load(uid):
        if uid not in cache:
            cache[uid] = load_q(uid)
        return cache[uid]
    rows = []
    for k in keys:
        tag = 0 if k.startswith('o_') else 1
        mp_ = {s: (maps[s][k], np.full(len(maps[s][k]), tag)) for s in SITES}

        def lm_fn(uid, k=k, tag=tag):
            z = load(uid)
            x = z[k] @ z['R']                 # levelled -> scan frame
            return x, np.full(len(x), tag)
        d = fe_repeat.bench(lm_fn, mp_, queries=Q)
        t = fe_repeat.table(d, by=('site', 'env') if a.bysite else ('env',))
        t.insert(0, 'variant', k)
        t['map'] = sum(len(maps[s][k]) for s in SITES)
        rows.append(t)
        print(t.to_string(index=False, header=len(rows) == 1), flush=True)
    res = pd.concat(rows)
    tag = f'm{a.merge:g}_o{a.minobs}' + (f'_r{a.maprange:g}' if a.maprange else '') + ('_site' if a.bysite else '') + ('_upper' if a.upper else '')
    res.to_csv(OUT / f'repeat_{tag}.csv', index=False)
    pd.set_option('display.width', 250)
    cols = ['variant'] + (['site'] if a.bysite else []) + ['env', 'per_query', 'f3@0.3', 'c3@0.3', 'ratio3@0.3', 'f2@0.3', 'c2@0.3', 'f3@1', 'f2@1', 'map']
    print(res[cols].to_string(index=False))


def cmd_diag(a):
    """ORACLE: dz among horizontal matches (query landmark of the stored detection against the raw TLS detections
    of the 3 viewpoints nearest to the true position, nearest horizontally within 0.3 m), split into the ground
    under the landmark (grid ground of each side) and the height above it; ground at the sensor indoors."""
    from scipy.spatial import cKDTree
    Q = tuning_queries()
    T = B.truth()
    mid = np.array([1.25, 3.5])
    vw = {}
    for site in SITES:
        e = VC.eyes(site)
        vw[site] = (e, cKDTree(e), [dict(np.load(vpath(site, i))) for i in range(len(e))])
    rows, qrows = [], []
    for r in Q.itertuples():
        z = dict(np.load(qpath(r.uid)))
        Tg = T[r.uid]
        M_ = Tg[:3, :3] @ z['R'].T                       # levelled -> site
        e, tr, V = vw[r.site]
        pos = Tg[:3, 3]
        qrows.append(dict(uid=r.uid, site=r.site, env=r.env, zt=pos[2], plane_c=z['plane'][2], plane_ok=z['plane_info'][0],
                          plane_tilt=z['plane_info'][3], grid0=float(z['grid_at_sensor'][0])))
        near = tr.query(pos, 3)[1]
        for tag, key, gkey in ((0, 'o_grid_centroid', 'o_grid_canon'), (1, 'c_grid', None)):
            xq = z[key]
            if not len(xq):
                continue
            if tag == 0:
                gq_l = z[gkey][:, 2] - FF.OBJ_Z
            else:
                gq_l = xq[:, 2] - mid[z['c_grid_k']]
            pq_l = {m: (z[f'o_grid_canon{m}'][:, 2] - FF.OBJ_Z if tag == 0 else z[f'c_grid_z{m}'][:, 2] - mid[z['c_grid_k']])
                    for m in ('plane', 'hybrid', 'clip')}
            xs = xq @ M_.T + pos
            gs = np.c_[xq[:, :2], gq_l] @ M_.T + pos
            ps = {m: (np.c_[xq[:, :2], v] @ M_.T + pos)[:, 2] for m, v in pq_l.items()}
            tx, tg_, tp = [], [], {m: [] for m in pq_l}
            for i in near:
                v = V[i]
                xt = v[key] + e[i]
                tx.append(xt)
                tg_.append((v[gkey][:, 2] - FF.OBJ_Z if tag == 0 else v[key][:, 2] - mid[v['c_grid_k']]) + e[i][2])
                for m in pq_l:
                    tp[m].append((v[f'o_grid_canon{m}'][:, 2] - FF.OBJ_Z if tag == 0 else
                                  v[f'c_grid_z{m}'][:, 2] - mid[v['c_grid_k']]) + e[i][2])
            tx, tg_ = np.concatenate(tx), np.concatenate(tg_)
            tp = {m: np.concatenate(v) for m, v in tp.items()}
            if not len(tx):
                continue
            d2, j = cKDTree(tx[:, :2]).query(xs[:, :2])
            k = d2 < 0.3
            rng = np.hypot(xq[:, 0], xq[:, 1])
            for i in np.flatnonzero(k):
                jj = j[i]
                row = dict(site=r.site, env=r.env, tag=tag, band=int(z['c_grid_k'][i]) if tag == 1 else -1,
                           range=rng[i], dz=xs[i, 2] - tx[jj, 2], dg=gs[i, 2] - tg_[jj],
                           upper=bool(pos[2] > 5.3 and r.site == B.CC))
                for m in pq_l:
                    row[f'dg_{m}'] = ps[m][i] - tp[m][jj]
                rows.append(row)
    d = pd.DataFrame(rows)
    d['dh'] = d['dz'] - d['dg']
    qd = pd.DataFrame(qrows)
    d.to_pickle(OUT / 'diag_matches.pkl'), qd.to_pickle(OUT / 'diag_queries.pkl')
    pd.set_option('display.width', 250)
    d['rbin'] = pd.cut(d['range'], [0, 5, 10, 20, 40, 100])

    def summ(g):
        out = dict(n=len(g))
        for c in ('dz', 'dg', 'dh', 'dg_plane', 'dg_hybrid', 'dg_clip'):
            out[f'|{c}|med'] = round(float(g[c].abs().median()), 3)
        out['dz<0.3'] = round(float((g['dz'].abs() < 0.3).mean()), 3)
        out['dg_plane<0.3'] = round(float((g['dg_plane'].abs() < 0.3).mean()), 3)
        out['dg_clip<0.3'] = round(float((g['dg_clip'].abs() < 0.3).mean()), 3)
        return pd.Series(out)
    for by in (['tag', 'env'], ['tag', 'band', 'env'], ['tag', 'rbin'], ['tag', 'upper'], ['tag', 'site', 'env']):
        print(d.groupby(by, observed=True).apply(summ).to_string(), flush=True)
    qd['below05'] = qd['grid0'] < qd['plane_c'] - 0.5
    qd['below15'] = qd['grid0'] < qd['plane_c'] - 1.5
    qd['upper'] = (qd['zt'] > 5.3) & (qd['site'] == B.CC)
    print(qd.groupby(['site', 'env', 'upper'])[['plane_ok', 'plane_c', 'plane_tilt', 'below05', 'below15']].agg(
        ['mean', 'count']).round(3).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['extract', 'repeat', 'diag'])
    ap.add_argument('--side', default='query', choices=['query', 'map'])
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--merge', type=float, default=0.6)
    ap.add_argument('--minobs', type=int, default=2)
    ap.add_argument('--keys', default='')
    ap.add_argument('--maprange', type=float, default=0.0)
    ap.add_argument('--bysite', action='store_true')
    ap.add_argument('--upper', action='store_true')
    ap.add_argument('--pass', dest='pass_', type=int, default=1)
    a = ap.parse_args()
    {'extract': cmd_extract, 'repeat': cmd_repeat, 'diag': cmd_diag}[a.cmd](a)


if __name__ == '__main__':
    main()
