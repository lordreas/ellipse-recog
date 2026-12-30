"""Front-end study on Oxford Spires, round 2, agent indoormap: TLS viewpoints indoors and on upper floors (map
builder side only; the query side stays mb_g3o23sv).

  diag            ORACLE: per indoor tuning query, the nearest stored 3 m viewpoint, and why the floor rule of
                  ellipse_recog.spires_tls.viewpoints finds no viewpoint near the true position (reason codes)
  eyes            viewpoint sets V1 (stored 3 m grid + indoor 1.5 m grid) and V2 (V1 + relaxed floor rule indoors)
                  under OUT; stored files untouched
  cover --set S   ORACLE: coverage table of a viewpoint set (as the lead's table) on the tuning queries
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'src'))
sys.path.insert(0, str(HERE))
import tls_bench as B  # noqa: E402
import tls_e2e as E  # noqa: E402
import cand_cover as CC  # noqa: E402

OUT = Path('/media/leonard/T9/ellipse-recog/spires_frontend/r2_indoormap')
SITES = (B.CC, B.KC, B.OQ)
SHORT = {B.CC: 'CC', B.KC: 'KC', B.OQ: 'OQ'}


def qtable() -> pd.DataFrame:
    """Tuning queries with the true sensor position (ORACLE) and the height band (thirds of the z range of all
    tuning queries of the site)."""
    q = E.queries('tune')
    T = B.truth()
    xyz = np.array([T[u][:3, 3] for u in q.uid])
    q['x'], q['y'], q['z'] = xyz.T
    q['band'] = ''
    for s, g in q.groupby('site'):
        lo, hi = g.z.min(), g.z.max()
        e = lo + (hi - lo) * np.array([1 / 3, 2 / 3])
        q.loc[g.index, 'band'] = np.where(g.z < e[0], 'low', np.where(g.z < e[1], 'mid', 'high'))
    return q


def floor_reason(p, tree, xy, zlo, zhi, radius=0.5, min_gap=2.2, flat=0.05, min_points=20):
    """Reason code of the stored floor rule for floors between zlo and zhi in the column at xy:
    'ok', 'nopts' (fewer than min_points in the disc in the band), 'gap' (a floor-like level with something within
    min_gap above), 'flat', 'spread'. Same tests as spires_tls.viewpoints, but restricted to the band."""
    nb = tree.query_ball_point(xy, radius)
    if len(nb) < min_points:
        return 'nopts'
    nb = np.asarray(nb)
    nb = nb[np.argsort(p[nb, 2])]
    z = p[nb, 2]
    inb = (z >= zlo) & (z <= zhi)
    if inb.sum() < min_points:
        return 'nopts'
    gap = np.r_[np.diff(z), np.inf]
    best = 'gap'
    for k in np.flatnonzero(gap >= min_gap):
        if not (zlo <= z[k] <= zhi):
            continue
        sel = (z <= z[k]) & (z >= z[k] - 0.15)
        if sel.sum() < min_points or z[sel].std() >= flat:
            best = 'flat' if best == 'gap' else best
            continue
        if (p[nb[sel], :2].std(0) >= 0.4 * radius).all():
            return 'ok'
        best = 'spread'
    return best


def cmd_diag(a):
    from scipy.spatial import cKDTree
    q = qtable()
    rows = []
    for site in SITES:
        p = B.tls_cloud(site)
        tree = cKDTree(p[:, :2])
        eye = np.load(CC.grid_file(site, 'v3sub'))
        g = q[(q.site == site)]
        for _, r in g.iterrows():
            d = eye - [r.x, r.y, r.z]
            dh, dz = np.hypot(d[:, 0], d[:, 1]), np.abs(d[:, 2] + 0.25)   # sensor ~1.85 m, viewpoint 1.6 m
            ok = dz < 1.0
            near = dh[ok].min() if ok.any() else np.inf
            # floor rule at the true xy (floor 1.2 to 2.5 m below the sensor) and on a 0.5 m grid within 2 m
            rs = floor_reason(p, tree, [r.x, r.y], r.z - 2.5, r.z - 1.2)
            o = np.arange(-2.0, 2.01, 0.5)
            ox, oy = np.meshgrid(o, o)
            k = np.hypot(ox, oy).ravel() <= 2.0
            cand = np.c_[ox.ravel()[k] + r.x, oy.ravel()[k] + r.y]
            rr = [floor_reason(p, tree, c, r.z - 2.5, r.z - 1.2) for c in cand]
            # points of the TLS cloud in the floor band within 1 m, and above the head within 1 m
            nb = np.asarray(tree.query_ball_point([r.x, r.y], 1.0), int)
            zz = p[nb, 2] - r.z if len(nb) else np.zeros(0)
            rows.append(dict(uid=r.uid, site=SHORT[site], env=r.env, band=r.band, z=r.z, near2=near,
                             near3d=np.sqrt(dh ** 2 + dz ** 2).min(), at=rs,
                             grid_ok=np.mean([x == 'ok' for x in rr]),
                             **{f'g_{c}': np.mean([x == c for x in rr]) for c in ('nopts', 'gap', 'flat', 'spread')},
                             n_floor=int(((zz > -2.5) & (zz < -1.2)).sum()),
                             ceil=float(np.min(zz[zz > 0.1])) if (zz > 0.1).any() else np.inf))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / 'diag.csv', index=False)
    pd.set_option('display.width', 250)
    agg = d.groupby(['site', 'env', 'band']).agg(
        n=('uid', 'size'), z=('z', 'median'), near_med=('near2', 'median'),
        within2_dz1=('near2', lambda x: np.mean(x <= 2.0)), within1_5=('near2', lambda x: np.mean(x <= 1.5)),
        at_ok=('at', lambda x: np.mean(x == 'ok')), at_gap=('at', lambda x: np.mean(x == 'gap')),
        at_nopts=('at', lambda x: np.mean(x == 'nopts')), at_flat=('at', lambda x: np.mean(x == 'flat')),
        at_spread=('at', lambda x: np.mean(x == 'spread')),
        grid_ok=('grid_ok', 'median'), g_gap=('g_gap', 'median'), g_nopts=('g_nopts', 'median'),
        g_flat=('g_flat', 'median'), n_floor=('n_floor', 'median'), ceil=('ceil', 'median'))
    print(agg.round(2).to_string())


RELAXED = dict(radius=0.25, min_gap=1.8, min_points=8, flat=0.08)


def indoor(p_tree_xy, p, eye, lo=0.5, hi=12.0, radius=0.5, min_points=10):
    """Indoor rule: at least min_points TLS points in the column of radius `radius` between lo and hi metres above
    the viewpoint (a ceiling, roof or vault above it)."""
    out = np.zeros(len(eye), bool)
    for i, nb in enumerate(p_tree_xy.query_ball_point(eye[:, :2], radius)):
        if len(nb):
            dz = p[np.asarray(nb), 2] - eye[i, 2]
            out[i] = ((dz > lo) & (dz < hi)).sum() >= min_points
    return out


def _dedup(new, old, dh=1.0, dz=0.5):
    """Drop rows of new within dh horizontally and dz vertically of a row of old."""
    from scipy.spatial import cKDTree
    if not len(old) or not len(new):
        return new
    t = cKDTree(old[:, :2])
    keep = np.ones(len(new), bool)
    for i, nb in enumerate(t.query_ball_point(new[:, :2], dh)):
        if nb and (np.abs(old[nb, 2] - new[i, 2]) < dz).any():
            keep[i] = False
    return new[keep]


def cmd_eyes(a):
    """V1 = stored 3 m grid + indoor viewpoints of the 1.5 m grid (stored floor rule); V2 = V1 + indoor viewpoints of
    the 1.5 m grid with the relaxed floor rule (RELAXED); V1g10 = stored 3 m grid + indoor 1.0 m grid (stored rule).
    The stored viewpoints come first, in their order, so their view indices stay the same."""
    from scipy.spatial import cKDTree
    from ellipse_recog.spires_tls import viewpoints
    import json
    meta = {}
    for site in SITES:
        p = B.tls_cloud(site)
        t = cKDTree(p[:, :2])
        e3 = np.load(CC.grid_file(site, 'v3sub'))
        sets = {}
        g15 = viewpoints(p, step=1.5, height=B.VIEW_HEIGHT)
        g15 = _dedup(g15[indoor(t, p, g15)], e3)
        sets['V1'] = np.r_[e3, g15]
        r15 = viewpoints(p, step=1.5, height=B.VIEW_HEIGHT, **RELAXED)
        r15 = _dedup(_dedup(r15[indoor(t, p, r15)], sets['V1'], dh=0.75), sets['V1'], dh=0.75)
        sets['V2'] = np.r_[sets['V1'], r15]
        g10 = viewpoints(p, step=1.0, height=B.VIEW_HEIGHT)
        g10 = _dedup(g10[indoor(t, p, g10)], e3, dh=0.7)
        sets['V1g10'] = np.r_[e3, g10]
        ind3 = indoor(t, p, e3)
        for k, v in sets.items():
            (OUT / f'eyes_{k}').mkdir(exist_ok=True)
            np.save(OUT / f'eyes_{k}' / f'eyes_{site}.npy', v)
            ind = np.r_[ind3, np.ones(len(v) - len(e3), bool)]
            meta.setdefault(k, {})[SHORT[site]] = dict(views=len(v), indoor=int(ind.sum()), outdoor=int((~ind).sum()),
                                                       added=len(v) - len(e3))
        meta.setdefault('stored3', {})[SHORT[site]] = dict(views=len(e3), indoor=int(ind3.sum()),
                                                           outdoor=int((~ind3).sum()))
        print(site, {k: v[SHORT[site]] for k, v in meta.items()}, flush=True)
    (OUT / 'eyes_meta.json').write_text(json.dumps(meta, indent=1))


def cmd_cover(a):
    """ORACLE coverage of a viewpoint set: per site, env, band."""
    from scipy.spatial import cKDTree
    q = qtable()
    rows = []
    for site in SITES:
        eye = np.load(CC.grid_file(site, 'v3sub')) if a.set == 'stored3' else np.load(OUT / f'eyes_{a.set}' / f'eyes_{site}.npy')
        mp = np.load(a.map.format(site=site))['xyz'] if a.map else None
        g = q[q.site == site]
        for _, r in g.iterrows():
            d = eye - [r.x, r.y, r.z]
            dh = np.hypot(d[:, 0], d[:, 1])
            dz = np.abs(d[:, 2] + 0.25)
            ok = dz < 1.0
            rows.append(dict(site=SHORT[site], env=r.env, band=r.band, z=r.z, tp=np.nan,
                             near=np.linalg.norm(d, axis=1).min(), near2dz1=dh[ok].min() if ok.any() else np.inf,
                             v5=int((np.linalg.norm(d, axis=1) < 5).sum()),
                             lm10=int((np.linalg.norm(mp - [r.x, r.y, r.z], axis=1) < 10).sum()) if mp is not None else -1))
    d = pd.DataFrame(rows)
    agg = d.groupby(['site', 'env', 'band']).agg(
        n=('z', 'size'), z=('z', 'median'), near_med=('near', 'median'), near_90=('near', lambda x: np.quantile(x, .9)),
        share_2m_dz1=('near2dz1', lambda x: np.mean(x <= 2.0)), views5_med=('v5', 'median'), lm10_med=('lm10', 'median'))
    print(f'coverage of {a.set} (ORACLE, tuning queries)')
    print(agg.round(2).to_string())


def cmd_rows(a):
    """Per candidate (tuning, single view): the row of the study, TP per site, indoor / outdoor, indoor TP per site
    and band, map statistics, and the ORACLE truth audit (indoor: query landmarks with a map landmark of the same tag
    within 0.3 m in 3D at the true pose, median per site and band)."""
    from scipy.spatial import cKDTree
    import fe_run as R
    q = qtable().set_index('uid')
    T = B.truth()
    for name in a.cands.split(','):
        R.setup(name)
        R.EV._MS.clear()
        d = R.EV.load('tune', 'sub', 'single')
        o = d[d.own].copy()
        o['tp'] = o.ans & o.tp_pose
        fp = o.ans & ~o.tp_pose
        wp = fp & (o.te > 15)
        neg = d[~d.own]
        ng2 = d[(~d.own) | (d.own & (d.te > 15))]
        ng2 = ng2[np.isfinite(ng2.s)]
        o['band'] = q.loc[o.uid, 'band'].to_numpy()
        o['S3'] = o.site.map(SHORT)
        print(f'## {name}')
        print(f'TP {int(o.tp.sum())} FP {int(fp.sum())} wrong place {int(wp.sum())} control answers {int(neg.ans.sum())} '
              f'of {len(neg)}; TP per site ' + ' / '.join(str(int(o.tp[o.site == s].sum())) for s in SITES) +
              f'; indoor {int(o.tp[o.env == "indoor"].sum())} of {int((o.env == "indoor").sum())}, outdoor '
              f'{int(o.tp[o.env == "outdoor"].sum())} of {int((o.env == "outdoor").sum())}')
        print('highest negative score per map: ' + ' / '.join(f'{ng2[ng2.map_site == s].score.max():.2f}' for s in SITES))
        lev = {}
        for s in SITES:
            x = R.EV.mapstat(s, 'sub', 'single').summary()
            z = np.load(R.FS.map_dir(s, 'sub') / 'landmarks.npz')
            lev[s] = float(x['level_s'])
            print(f"  {SHORT[s]}: views {x['views']}, landmarks {len(z['xyz'])} (objects {(z['tag'] == 0).sum()}, "
                  f"corners {(z['tag'] == 1).sum()}), level s {x['level_s']} g {x['level_g']} F {x['level_F']}")
        ind = o[o.env == 'indoor']
        rows = []
        maps = {}
        for s in (B.CC, B.KC):
            z = np.load(R.FS.map_dir(s, 'sub') / 'landmarks.npz')
            maps[s] = {t: cKDTree(z['xyz'][z['tag'] == t]) for t in (0, 1)}
        for _, r in ind.iterrows():
            x, _, _, tg = R.FS.lm_raw('sub', r.uid)
            Tq = T[r.uid]
            w = x @ Tq[:3, :3].T + Tq[:3, 3]
            n = sum(int((maps[r.site][t].query(w[tg == t], distance_upper_bound=0.3)[0] <= 0.3).sum()) for t in (0, 1))
            rows.append(dict(S3=r.S3, band=r.band, rep=n, n=len(x), tp=r.tp))
        au = pd.DataFrame(rows)
        tb = au.groupby(['S3', 'band']).agg(queries=('n', 'size'), TP=('tp', 'sum'), landmarks=('n', 'median'),
                                            repeat03=('rep', 'median'))
        tb['level_s'] = [lev[{v: k for k, v in SHORT.items()}[i[0]]] for i in tb.index]
        print(tb.round(1).to_string())
        print()


def cmd_substats(a):
    """Candidate dst = the map and query runs of src, with map statistics (levels) from the views of the stored 3 m
    viewpoints only (the first views of the set; view indices unchanged). No GPU: the statistics rows of src are
    filtered."""
    import json
    import shutil
    R = Path('/media/leonard/T9/ellipse-recog/spires_frontend/run')
    src, dst = R / a.src, R / a.dst
    (dst / 'runs').mkdir(parents=True, exist_ok=True)
    (dst / 'stats').mkdir(exist_ok=True)
    c = json.loads((src / 'cand.json').read_text())
    (dst / 'cand.json').write_text(json.dumps(dict(c, substats_of=a.src)))
    shutil.copy2(src / 'runs' / 'tune_sub_single.pkl', dst / 'runs' / 'tune_sub_single.pkl')
    for site in SITES:
        m = dst / 'w' / 'maps' / f'{site}-{a.dst}-v5sub'
        m.mkdir(parents=True, exist_ok=True)
        for fn in ('landmarks.npz', '.built'):
            shutil.copy2(src / 'w' / 'maps' / f'{site}-{a.src}-v5sub' / fn, m / fn)
        n3 = len(np.load(CC.grid_file(site, 'v3sub')))
        z = dict(np.load(src / 'stats' / f'{site}_sub_single.npz'))
        k = z['view'] < n3
        out = {key: (v[k] if key in ('view', 'n', 'nv', 'pos', 'score', 'obj', 't') else v) for key, v in z.items()}
        out['n_views'], out['kf'], out['window'] = np.array(n3), z['kf'][:n3], z['window'][:n3]
        np.savez(dst / 'stats' / f'{site}_sub_single.npz', **out)
        print(site, 'views', int(z['n_views']), '->', n3, 'rows', len(z['view']), '->', int(k.sum()))


def cmd_rangecut(a):
    """Set <src>r<R>: the raw detections of set src, where the views added to the stored 3 m grid keep only the
    detections within R metres of their viewpoint (the stored views keep all). No new render."""
    import json
    import shutil
    src = OUT / a.src
    dst = OUT / f'{a.src}r{a.range:g}'
    dst.mkdir(exist_ok=True)
    for site in SITES:
        n3 = len(np.load(CC.grid_file(site, 'v3sub')))
        eye = np.load(src / f'eyes_{site}.npy')
        shutil.copy2(src / f'eyes_{site}.npy', dst / f'eyes_{site}.npy')
        for tag in (0, 1):
            z = dict(np.load(src / f'tag{tag}_{site}.npz'))
            r = np.linalg.norm(z['xyz'] - eye[z['view']], axis=1)
            k = (z['view'] < n3) | (r <= a.range)
            np.savez(dst / f'tag{tag}_{site}.npz', **{key: v[k] for key, v in z.items()})
            print(site, tag, len(k), '->', int(k.sum()))
    R = Path('/media/leonard/T9/ellipse-recog/spires_frontend/run')
    for suf, mo in (('', [2, 3]), ('_o22', [2, 2])):
        c = json.loads((R / 'mb_g3o23sv' / 'cand.json').read_text())
        c.pop('tlsvar', None)
        c.update(merge=0.3, min_obs=mo, tls=[str(dst / ('tag0_{site}.npz')), str(dst / ('tag1_{site}.npz'))],
                 eyes=str(dst / 'eyes_{site}.npy'))
        d = R / f'im_{dst.name.lower()}{suf}'
        d.mkdir(exist_ok=True)
        (d / 'cand.json').write_text(json.dumps(c))
        print(d)


def cmd_indoorset(a):
    """Indoor-only set in_<src>: the viewpoints of set src that pass the indoor rule (`indoor`), their raw
    detections (views renumbered), and the candidate im_in_<src> (merge 0.3 m, objects 2 views, corners 3)."""
    import json
    from scipy.spatial import cKDTree
    src = OUT / a.src
    pre = 'out' if a.invert else 'in'
    dst = OUT / f'{pre}_{a.src}'
    dst.mkdir(exist_ok=True)
    for site in SITES:
        p = B.tls_cloud(site)
        eye = np.load(src / f'eyes_{site}.npy')
        ind = indoor(cKDTree(p[:, :2]), p, eye)
        if a.invert:                # complementary set: the viewpoints that do not pass the indoor rule
            ind = ~ind
        new = np.full(len(eye), -1, np.int64)
        new[ind] = np.arange(int(ind.sum()))
        np.save(dst / f'eyes_{site}.npy', eye[ind])
        for tag in (0, 1):
            z = dict(np.load(src / f'tag{tag}_{site}.npz'))
            k = ind[z['view']]
            out = {key: v[k] for key, v in z.items()}
            out['view'] = new[z['view'][k]]
            np.savez(dst / f'tag{tag}_{site}.npz', **out)
        print(site, pre, 'views', int(ind.sum()), 'of', len(eye), flush=True)
    R = Path('/media/leonard/T9/ellipse-recog/spires_frontend/run')
    c = json.loads((R / 'mb_g3o23sv' / 'cand.json').read_text())
    c.pop('tlsvar', None)
    c.update(merge=0.3, min_obs=[2, 3], tls=[str(dst / 'tag0_{site}.npz'), str(dst / 'tag1_{site}.npz')],
             eyes=str(dst / 'eyes_{site}.npy'))
    d = R / f'im_{pre}_{a.src.lower()}'
    d.mkdir(exist_ok=True)
    (d / 'cand.json').write_text(json.dumps(c))
    print(d)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['diag', 'eyes', 'cover', 'rows', 'substats', 'rangecut', 'indoorset'])
    ap.add_argument('--set', default='')
    ap.add_argument('--cands', default='mb_g3o23sv')
    ap.add_argument('--src', default='')
    ap.add_argument('--invert', action='store_true', help='indoorset: the viewpoints outside the rule')
    ap.add_argument('--range', type=float, default=8.0)
    ap.add_argument('--dst', default='')
    ap.add_argument('--map', default='', help='landmarks.npz pattern with {site} (map landmarks within 10 m)')
    a = ap.parse_args()
    {'diag': cmd_diag, 'eyes': cmd_eyes, 'cover': cmd_cover, 'rows': cmd_rows, 'substats': cmd_substats, 'rangecut': cmd_rangecut, 'indoorset': cmd_indoorset}[a.cmd](a)


if __name__ == '__main__':
    main()
