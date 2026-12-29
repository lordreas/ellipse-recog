"""Front-end study on Oxford Spires, agent mapb: what the TLS map holds and from which views (map-builder side only;
reads the TLS cloud, never a query or the ground truth).

1. merged(obs, radius, min_obs, rule): the map builder of tls_e2e._merged (ellipse_recog.landmarks.map.merge per
   tag, same clusters, same view counts, same output dict for tls_e2e._landmark_map) with another position of the
   merged landmark: 'best' = the detection of the highest score of the cluster (the seed of the greedy merge),
   'medoid' = the detection with the smallest sum of distances to the others, 'median' = coordinate-wise median.
   'mean' gives exactly tls_e2e._merged.
2. render-detect: virtual 1 s submaps of a viewpoint set (5 virtual QT64 scans on a 1 m line, stored renderer
   virtual_scan_torch, 60 m) at a chosen height above the floor, optional measured range fall-off
   (fe_views.MEASURE keep curve), random or x heading; the detector is a parameter (fe_views.DETECTORS[name]:
   levelled cloud relative to the sensor -> xyz, score, size, tag). Clouds are kept in memory only. Writes one raw
   detection file per site and tag in the format of cand_cover.tls_map (xyz site frame, score, size, view) and the
   viewpoint file, for fe_run.py candidates (keys tls = file pattern, eyes = file pattern).

  fe_mapb.py render-detect --variant <name> [--workers 2] [--det C|module:function] [--out <folder>]
                           [--sites <site,...> --eyes <pattern with {site}>]   (Bodleian: fe_final_inputs.py)
                                                    (GPU under the shared lock: render; processor: detect)
  Recommended map builder with another detector (agent mapb, 2026-12-29): --variant g3r --det <detector>, then a
  fe_run.py candidate {"merge": 0.3, "min_obs": 2, "tls": [".../<folder>/tag0_{site}.npz", ".../tag1_{site}.npz"],
  "eyes": ".../<folder>/eyes_{site}.npy"} (one tls entry per tag). With detector C this equals the stored v3sub
  detections (candidate mb_g3o2: {"merge": 0.3, "min_obs": 2, "tlsvar": "v3sub"}).

Variants (VARIANTS): grid ('5' stored 5 m grid, '2.5' stored 2.5 m grid, '5h' 5 m grid plus its dual-grid nodes),
height above the floor (stored viewpoints: 1.6 m), falloff (bool), heading ('x' as virtual_submap, 'random'),
det (fe_views.DETECTORS key). Outputs: /media/leonard/T9/ellipse-recog/spires_frontend/mapb/<variant>/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'src'))
sys.path.insert(0, str(HERE))

OUT = Path('/media/leonard/T9/ellipse-recog/spires_frontend/mapb')
VIEW_HEIGHT = 1.6


# ---- 1. map builder with another position rule -----------------------------------------------------------------------
def _positions(x, sal, owner, n, rule):
    """Position per kept cluster 0..n-1 from its member detections (owner = cluster id or -1)."""
    m = owner >= 0
    idx = np.flatnonzero(m)
    o = owner[idx]
    srt = np.lexsort((-sal[idx], o))           # by cluster, then score descending (stable: seed first on ties)
    idx, o = idx[srt], o[srt]
    starts = np.searchsorted(o, np.arange(n))
    ends = np.searchsorted(o, np.arange(n), side='right')
    out = np.empty((n, 3))
    for k in range(n):
        mem = idx[starts[k]:ends[k]]
        p = x[mem]
        if rule == 'best' or (rule == 'medoid' and len(mem) <= 2):
            out[k] = p[0]
        elif rule == 'medoid':
            d = np.linalg.norm(p[:, None] - p[None], axis=2).sum(1)
            out[k] = p[int(np.argmin(d))]
        elif rule == 'median':
            out[k] = np.median(p, axis=0)
        else:
            raise ValueError(rule)
    return out


def merged(obs: list, radius, min_obs, rule: str = 'mean'):
    """tls_e2e._merged with the position rule `rule` (the clusters, saliency, size, view counts are unchanged);
    radius and min_obs: one value, or one per tag."""
    from ellipse_recog.landmarks.map import merge
    cols = {k: [] for k in ('xyz', 's', 'size', 'nobs', 'kf', 'owner', 'tag')}
    off = 0
    for (x, sal, size, view), tag in obs:
        sal = sal.astype(np.float64)
        rad = float(radius[tag or 0]) if isinstance(radius, (list, tuple)) else float(radius)
        mo = int(min_obs[tag or 0]) if isinstance(min_obs, (list, tuple)) else int(min_obs)
        xyz, s_, sz, nobs, _, owner = merge(x, sal, size.astype(np.float64), {}, view, rad, mo)
        if rule != 'mean':
            xyz = _positions(x, sal, owner, len(xyz), rule)
        cols['xyz'].append(xyz)
        cols['s'].append(s_)
        cols['size'].append(sz)
        cols['nobs'].append(nobs)
        cols['kf'].append(view)
        cols['owner'].append(np.where(owner >= 0, owner + off, -1))
        cols['tag'].append(np.full(len(xyz), 0 if tag is None else tag, np.int8))
        off += len(xyz)
    out = {k: np.concatenate(v) for k, v in cols.items()}
    if obs[0][1] is None:
        out['tag'] = None
    return out


# ---- 2. viewpoints, render, detect -----------------------------------------------------------------------------------
VARIANTS = {
    'g5h185f': dict(grid='5', height=1.85, falloff=True, heading='random', det='C'),     # sensor-like views
    'g5h185': dict(grid='5', height=1.85, falloff=False, heading='random', det='C'),     # height only
    'g5h16f': dict(grid='5', height=1.6, falloff=True, heading='random', det='C'),       # fall-off only
    'g5r': dict(grid='5', height=1.6, falloff=False, heading='x', det='C'),              # check: stored views
    'g5h': dict(grid='5h', height=1.6, falloff=False, heading='x', det='C'),             # dual-grid nodes only
    'g3h185f': dict(grid='3', height=1.85, falloff=True, heading='random', det='C'),     # 3 m grid, sensor-like
    'g3r': dict(grid='3', height=1.6, falloff=False, heading='x', det='C'),              # 3 m grid as stored
    'g3h185': dict(grid='3', height=1.85, falloff=False, heading='random', det='C'),     # 3 m grid, height only
}


def floor_eyes(site: str, grid: str):
    """Viewpoints (V, 3) at VIEW_HEIGHT above their floor (stored rule) and the floor height per viewpoint."""
    import tls_bench as B
    import cand_cover as CC
    import fe_vsub_cache as VC
    if grid == '5':
        e = VC.eyes(site)
    elif grid in ('2.5', '3'):
        e = np.load(CC.grid_file(site, f'v{grid}sub'))
    elif grid == '5h':          # dual-grid nodes of the 5 m grid (fe_views.view_positions: floor rule, offsets)
        import fe_views as FVw
        vp = FVw.view_positions(site, dict(per_node=1))
        e = np.c_[vp[:, 1:3], vp[:, 3] + VIEW_HEIGHT]
    else:
        raise ValueError(grid)
    _ = B
    return np.asarray(e, np.float64), np.asarray(e, np.float64)[:, 2] - VIEW_HEIGHT


def _render(P, eye, heading):
    from ellipse_recog.spires_tls import virtual_scan_torch
    import tls_bench as B
    u = np.array([np.cos(heading), np.sin(heading), 0.0])
    parts = [virtual_scan_torch(P, eye + u * t, max_range=B.VS_RANGE) + u * t for t in np.linspace(-1.0, 0.0, 5)]
    return np.concatenate(parts).astype(np.float32)


def _falloff(q, keep, rng):
    r = np.linalg.norm(q, axis=1)
    b = np.clip(np.floor(r).astype(int), 0, len(keep) - 1)
    return q[rng.random(len(q)) < keep[b]]


_JOB = {}


def detector(name: str):
    """fe_views.DETECTORS[name], or 'module:function' (a module under scripts/spires or src): levelled cloud
    relative to the sensor (N, 3) -> xyz (K, 3), score (K,), size (K,), tag (K,)."""
    import importlib
    import fe_views as FVw
    if ':' in name:
        mod, fn = name.split(':')
        return getattr(importlib.import_module(mod), fn)
    return FVw.DETECTORS[name]


def _detect(i):
    q, seed = _JOB['clouds'][i], _JOB['seed'] + i
    q = np.asarray(q, np.float64)
    if _JOB['keep'] is not None:
        q = _falloff(q, _JOB['keep'], np.random.default_rng(seed))
    t0 = time.perf_counter()
    x, s_, sz, tg = _JOB['fn'](q)
    return x, s_, sz, tg, len(q), time.perf_counter() - t0


def cmd_render_detect(a):
    import multiprocessing as mp
    import torch
    import tls_bench as B
    import fe_views as FVw
    cfg = dict(VARIANTS[a.variant])
    if a.det:
        cfg['det'] = a.det
    wd = OUT / (a.out or a.variant)
    wd.mkdir(parents=True, exist_ok=True)
    keep = np.asarray(json.loads(FVw.MEASURE.read_text())['keep']) if cfg['falloff'] else None
    meta = {}
    for si, site in enumerate(a.sites.split(',') if a.sites else (B.CC, B.KC, B.OQ)):
        if (wd / f'eyes_{site}.npy').exists():
            continue
        if a.eyes:                  # viewpoint file made elsewhere (fe_final_inputs.py grid), same floor rule
            e = np.asarray(np.load(a.eyes.format(site=site)), np.float64)
            e, zf = e, e[:, 2] - VIEW_HEIGHT
        else:
            e, zf = floor_eyes(site, cfg['grid'])
        eye = np.c_[e[:, :2], zf + cfg['height']]
        rng = np.random.default_rng(7 + si)
        heads = rng.uniform(0, 2 * np.pi, len(eye)) if cfg['heading'] == 'random' else np.zeros(len(eye))
        P = torch.as_tensor(B.tls_cloud(site, B.TLS_VOXEL).astype(np.float32), device='cuda')
        t0 = time.perf_counter()
        clouds = [_render(P, eye[i], heads[i]) for i in range(len(eye))]
        t_render = time.perf_counter() - t0
        del P
        torch.cuda.empty_cache()
        _JOB.update(clouds=clouds, keep=keep, fn=detector(cfg['det']), seed=100_000 * (si + 1))
        t1 = time.perf_counter()
        with mp.get_context('fork').Pool(a.workers) as pool:
            res = pool.map(_detect, range(len(eye)), chunksize=4)
        t_det = time.perf_counter() - t1
        _JOB.clear()
        del clouds
        ntag = max([int(np.max(r[3])) + 1 for r in res if len(r[3])] + [2])
        for tag in range(ntag):
            xs, ss, zs, vw = [], [], [], []
            for i, (x, s_, sz, tg, _, _) in enumerate(res):
                k = tg == tag
                xs.append(np.asarray(x, np.float64)[k] + eye[i]), ss.append(s_[k]), zs.append(sz[k])
                vw.append(np.full(int(k.sum()), i, np.int64))
            np.savez(wd / f'tag{tag}_{site}.npz', xyz=np.concatenate(xs), score=np.concatenate(ss),
                     size=np.concatenate(zs), view=np.concatenate(vw))
        np.save(wd / f'eyes_{site}.npy', eye)
        meta[site] = dict(views=len(eye), render_s=t_render, detect_wall_s=t_det,
                          detect_median_s=float(np.median([r[5] for r in res])),
                          points_median=float(np.median([r[4] for r in res])))
        print(site, json.dumps(meta[site]), flush=True)
    old = json.loads((wd / 'meta.json').read_text()) if (wd / 'meta.json').exists() else {}
    (wd / 'meta.json').write_text(json.dumps(dict(cfg=cfg, sites={**old.get('sites', {}), **meta}), indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['render-detect'])
    ap.add_argument('--variant', required=True)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--det', default='', help="detector: fe_views.DETECTORS key or 'module:function'")
    ap.add_argument('--out', default='', help='output folder name (default: the variant) or an absolute path')
    ap.add_argument('--sites', default='', help='comma list of sites (default: the three development sites)')
    ap.add_argument('--eyes', default='', help='viewpoint file pattern with {site} (default: the grid of the variant)')
    a = ap.parse_args()
    cmd_render_detect(a)


if __name__ == '__main__':
    main()


# ---- 3. ORACLE audit: which map landmarks the true matches use ---------------------------------------------------------
def audit(map_files: dict, lm_fn, draws: int = 5, seed: int = 0, bins=(1, 2, 3, 5, 9, 10_000)):
    """ORACLE (reads the ground truth). Per query landmark of the tuning queries at the true pose and at false poses
    (fe_repeat: turned about the vertical, shifted 3-20 m): the nearest map landmark of the same tag within 0.3 m
    (3D) and its number of views n_obs. Returns pooled rows (tag, env, n_obs bin, true hits per query landmark,
    chance hits per query landmark, map landmarks of the bin)."""
    import pandas as pd
    from scipy.spatial import cKDTree
    import fe_repeat as FR
    import tls_bench as B
    Q = FR.tuning_queries()
    T = B.truth()
    rng = np.random.default_rng(seed)
    acc = {}
    nmap = {}
    for site, g in Q.groupby('site'):
        z = np.load(map_files[site])
        mx, mt, no = z['xyz'].astype(np.float64), z['tag'], z['n_obs']
        b = np.digitize(no, bins) - 1
        for t in np.unique(mt):
            for k in range(len(bins) - 1):
                nmap[(int(t), k)] = nmap.get((int(t), k), 0) + int(((mt == t) & (b == k)).sum())
        trees = {int(t): (cKDTree(mx[mt == t]), b[mt == t]) for t in np.unique(mt)}
        for r in g.itertuples():
            x, tg = lm_fn(r.uid)
            Tg = T[r.uid]
            xw = np.asarray(x, np.float64) @ Tg[:3, :3].T + Tg[:3, 3]
            for t in np.unique(tg):
                if int(t) not in trees:
                    continue
                tr, bb = trees[int(t)]
                k = tg == t
                key = (int(t), r.env)
                a = acc.setdefault(key, dict(n=0, f=np.zeros(len(bins) - 1), c=np.zeros(len(bins) - 1)))
                a['n'] += int(k.sum())
                d, i = tr.query(xw[k], distance_upper_bound=0.3)
                ok = np.isfinite(d)
                a['f'] += np.bincount(bb[i[ok]], minlength=len(bins) - 1)
                for _ in range(draws):
                    ang = rng.uniform(0, 2 * np.pi)
                    Rz = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]])
                    sh, be = rng.uniform(3, 20), rng.uniform(0, 2 * np.pi)
                    xf = (xw[k] - Tg[:3, 3]) @ Rz.T + Tg[:3, 3] + [sh * np.cos(be), sh * np.sin(be), 0]
                    d, i = tr.query(xf, distance_upper_bound=0.3)
                    ok = np.isfinite(d)
                    a['c'] += np.bincount(bb[i[ok]], minlength=len(bins) - 1) / draws
    rows = []
    for (t, env), a in sorted(acc.items()):
        for k in range(len(bins) - 1):
            rows.append(dict(tag=t, env=env, n_obs=f'{bins[k]}-{bins[k + 1] - 1}' if bins[k + 1] - 1 > bins[k]
                             else str(bins[k]), f3=round(a['f'][k] / a['n'], 4), c3=round(a['c'][k] / a['n'], 4),
                             ratio=round(a['f'][k] / max(a['c'][k], 1e-9), 1), map_lm=nmap.get((t, k), 0)))
    return pd.DataFrame(rows)
