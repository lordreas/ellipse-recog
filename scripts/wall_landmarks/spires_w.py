"""Oxford Spires tuning in the U protocol (docs/unified_method.md: 1 s submaps against the TLS map of virtual 1 s
submaps on the 5 m grid, docs/spires_candidates.md) for U (objects + top-view corners, spec ``objects+topview@r03``)
and W (objects + wall landmarks, spec ``objects+walls``); docs/wall_landmarks.md. Tuning sequences of Christ Church,
Keble College and Observatory Quarter only (no validation sequence, no Bodleian, no locked site).

  spires_w.py extract                 wall landmarks of the tuning queries (1 s submaps)
  spires_w.py vmap                    wall landmarks of the virtual 1 s submaps of the three TLS maps (5 m grid)
  spires_w.py run --m U|W             engine with lmrule test2 (theta and margin off: every score stored), forms B
                                      (own site), Bc, Bc2 (controls: the two other sites' maps)

New outputs only under WORK_ROOT/demos/wall_landmarks/spires/; the stored caches and maps of the Spires work are read.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'scripts' / 'spires'))
sys.path.insert(0, str(REPO / 'scripts' / 'study'))
import tls_bench as B  # noqa: E402
import tls_e2e as E  # noqa: E402
import cand_cover as CC  # noqa: E402
import tls_dense as D  # noqa: E402

WS = B.OUT.parent / 'wall_landmarks' / 'spires'
SITES = (B.CC, B.KC, B.OQ)
SPEC = {'U': 'objects+topview@r03', 'W': 'objects+walls', 'Wp': 'objects+topview@r03+walls'}
FORMS = ('B', 'Bc', 'Bc2')
WALLS = dict(end_tol=1.5, max_turn=25.0, min_length=0.8)        # the KITTI values (docs/tuple_selectivity.md task 3)


def _walls(params):
    from ellipse_recog.landmarks.wall_edges import WallEdges
    ex = WallEdges(**params)

    def f(p, bounds=None):
        r = ex.run(p)
        x = np.concatenate([r['xyz'], r['ends']]).reshape(-1, 3)
        k = np.r_[np.zeros(len(r['xyz']), np.int64), np.ones(len(r['ends']), np.int64)]
        s = np.r_[r['score'], np.ones(len(r['ends']))]
        return x, np.zeros(len(x)), k, s
    return f


B.DETECTORS['walls'] = (True, _walls, dict(WALLS), dict(WALLS), True)
_prev_lm_path = B._lm_path


def _lm_path(det, cloud, uid):
    if det.startswith('walls'):
        return WS / 'lm' / det / cloud / f'{uid}.npz'
    return _prev_lm_path(det, cloud, uid)


B._lm_path = _lm_path
_prev_tls_map, _prev_map_dir = CC.tls_map, CC.map_dir


def tls_map(det, site, variant):
    if det.startswith('walls'):
        return dict(np.load(WS / 'tlsmap' / variant / det / f'{site}.npz'))
    return _prev_tls_map(det, site, variant)


def map_dir(spec, site, variant):
    if 'walls' in spec:
        return WS / 'maps' / f'{site}-{CC.map_spec(spec)}-{variant}'
    return _prev_map_dir(spec, site, variant)


CC.tls_map, CC.map_dir = tls_map, map_dir


def cmd_extract(a):
    Q = E.queries('tune')
    t0 = time.time()
    n = 0
    for k, row in enumerate(Q.to_dict('records')):
        path = _lm_path('walls', 'sub', row['uid'])
        if path.exists():
            continue
        p, R = B.load_cloud(row, 'sub')
        B._save(path, dict(B.run_detector('walls', p.astype(np.float32), R), n_points=len(p)))
        n += 1
        if k % 200 == 0:
            print(f'  {k}/{len(Q)} ({time.time() - t0:.0f} s)', flush=True)
    print(f'extract: {n} new of {len(Q)} ({time.time() - t0:.0f} s)', flush=True)


def cmd_vmap(a):
    import torch
    from ellipse_recog.spires_tls import virtual_submap
    variant = 'v5sub'
    for site in SITES:
        g = WS / 'tlsmap' / variant / 'walls' / f'{site}.npz'
        if g.exists():
            continue
        eyes = np.load(CC.grid_file(site, variant))
        p = B.tls_cloud(site, B.TLS_VOXEL)
        P = torch.as_tensor(p.astype(np.float32), device='cuda')
        print(f'{site}: {len(eyes)} viewpoints, {len(p)} TLS points, GPU {torch.cuda.memory_allocated() / 1e9:.2f} GB',
              flush=True)
        t0 = time.time()
        res, n_pts = [], []
        for i in range(len(eyes)):
            q = virtual_submap(P, eyes[i], max_range=B.VS_RANGE)
            n_pts.append(len(q))
            res.append((i, B.run_detector('walls', q, np.eye(3), side='mobile')))
            if i % 200 == 0:
                print(f'  {i}/{len(eyes)} ({time.time() - t0:.0f} s)', flush=True)
        out = dict(xyz=np.concatenate([o['xyz'] + eyes[i] for i, o in res]),
                   size=np.concatenate([o['size'] for _, o in res]), kind=np.concatenate([o['kind'] for _, o in res]),
                   score=np.concatenate([o['score'] for _, o in res]),
                   view=np.concatenate([np.full(len(o['xyz']), i) for i, o in res]),
                   t=np.array([o['t'] for _, o in res]), n_points=np.array(n_pts))
        g.parent.mkdir(parents=True, exist_ok=True)
        np.savez(g, **out)
        print(f'{site} walls: {len(out["xyz"])} landmarks ({time.time() - t0:.0f} s)', flush=True)
        del P
        torch.cuda.empty_cache()


def cmd_run(a):
    import torch
    from ellipse_recog.api import make_method
    from ellipse_recog.geometry import pose_errors
    from spires_e2e import _frame
    spec = SPEC[a.m]
    CC.register(spec)
    cfg = tomllib.loads(E.CONFIG.read_text())['methods'][E.TRI]
    types = {'U': ['objects', 'corners'], 'W': ['objects', 'walls'], 'Wp': ['objects', 'corners', 'walls']}[a.m]
    lmrule = dict(rule='test2', pick='b', radius=0.3, theta=-1e9, margin=-1e9, types=types)
    patch = {'engine': {'groups': 50}, 'lmrule': lmrule, 'member_cap': 65536}
    if a.m == 'Wp':                     # W+: no triple made of top-view corners only (tag 1), map and query
        patch['engine']['extra'] = {'drop_tag': 1}
        patch['map_select'] = {**cfg['map_select'], 'drop_tag': 1}
    p0 = E._deep_merge(cfg, patch)
    Q = E.queries('tune')
    T = B.truth()
    rows, maps = [], {}
    for form in FORMS:
        for site, g in Q.groupby('site'):
            ms = D.map_site(site, form)
            p = dict(p0)
            m = make_method(p.pop('method'), p)
            wd = CC.build_map(spec, ms, 'v5sub')
            m.load_map(wd)
            if ms not in maps:
                from ellipse_recog.landmarks.map import LandmarkMap
                lm = LandmarkMap.load(wd / 'landmarks.npz')
                tag = np.zeros(len(lm.xyz), np.int8) if lm.tag is None else np.asarray(lm.tag)
                maps[ms] = dict(landmarks=int(len(lm.xyz)), by_tag={int(t): int((tag == t).sum()) for t in np.unique(tag)},
                                views=int(len(lm.keyframes)), observations=int((np.asarray(lm.obs_owner) >= 0).sum()),
                                triples=int(m.backend.T), bytes_lm=int(13 * len(lm.xyz)))
            provider = {}
            m.extract = lambda frame: provider[frame.uid]
            for r in g.itertuples():
                Rq = B.level_rotation(np.load(B.OUT / 'chain' / f'{r.uid}.npz')['up'])
                x, s_, sz, tg = CC.lm_raw(spec, 'sub', r.uid)
                provider[r.uid] = CC.to_landmarks(spec, x @ Rq.T, s_, sz, tg)
                t0 = time.perf_counter()
                est = m.localize(_frame(r.uid), None)
                dt = time.perf_counter() - t0
                dbg = est.debug
                txt = dbg.get('text', '')
                cnt = {kv.split('=')[0]: int(kv.split('=')[1]) for kv in txt.split() if '=' in kv and
                       kv.split('=')[1].lstrip('-').isdigit()}
                sc, pk = dbg.get('lm_score'), dbg.get('lm_pick')
                s = float(np.asarray(sc)[int(pk)]) if sc is not None and pk is not None else -np.inf
                gm = float(dbg['lm_margin']) if 'lm_margin' in dbg else -np.inf
                lab, te = 'none', np.nan
                if est.T_map_lidar is not None:
                    if form == 'B':
                        L4 = np.eye(4)
                        L4[:3, :3] = Rq
                        te, re = pose_errors(np.asarray(est.T_map_lidar) @ L4, T[r.uid])
                        lab = 'true' if te <= 2 and re <= 5 else 'wrong' if te > 15 else 'near'
                    else:
                        lab = 'control'
                gt = np.asarray(dbg['group_t'])[:10] if 'group_t' in dbg else np.zeros((0, 3))
                gv = np.asarray(dbg['group_votes'])[:10].astype(int).tolist() if 'group_votes' in dbg else []
                gc_ = np.asarray(dbg['group_count'])[:10].astype(int).tolist() if 'group_count' in dbg else []
                de = np.linalg.norm(gt[:, :2] - T[r.uid][:2, 3], axis=1).tolist() if form == 'B' and len(gt) else []
                rows.append(dict(form=form, site=site, map_site=ms, uid=r.uid, s=s, g=gm, has=est.T_map_lidar is not None,
                                 lab=lab, te=float(te), n=len(provider[r.uid]),
                                 n_wall=int((tg == tg.max()).sum()) if len(tg) and a.m != 'U' else int((tg > 0).sum()), cand=cnt.get('candidates', -1),
                                 examined=cnt.get('examined', -1), g_dist=de, g_votes=gv, g_count=gc_,
                                 t_backend=est.timing.get('backend_s'), t_lm=est.timing.get('lmrule_s'), t_wall=dt))
            print(f'{a.m} {form} {site}: {len(g)} queries', flush=True)
            del m
            gc.collect()
            torch.cuda.empty_cache()
    WS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_pickle(WS / f'run_{a.m}.pkl')
    (WS / f'maps_{a.m}.json').write_text(json.dumps(maps, indent=1))
    d = pd.DataFrame(rows)
    print(d.groupby('form')['lab'].value_counts().to_string(), flush=True)


def cmd_score(a):
    """Pair (theta, delta) by the policy of U's freeze (wl.calibrate) on form B + controls Bc, Bc2; forms, recall at
    100% precision (form b; every query is in the map), ORACLE diagnosis of the stored groups, counts, times."""
    sys.path.insert(0, str(HERE))
    import wl
    out = {}
    for m in ('U', 'W', 'Wp'):
        f = WS / f'run_{m}.pkl'
        if not f.exists():
            continue
        d = pd.read_pickle(f)
        s, g = d['s'].to_numpy(float), d['g'].to_numpy(float)
        lab = np.where(d['has'], d['lab'], 'none').astype(object)
        th, de = wl.calibrate(s, g, lab)
        res = {}
        for name, (t_, d_) in (('own', (th, de)), ('frozen_u', (18.8, 5.0))):
            acc = d['has'] & (s >= t_) & (g >= d_)
            res[name] = dict(theta=t_, delta=d_, **{k: int((acc & (lab == k)).sum()) for k in ('true', 'near', 'wrong',
                                                                                             'control')})
        B_ = d[d['form'] == 'B']
        items = sorted([(r.s, r.lab == 'true', r.lab in ('wrong', 'control')) for r in d.itertuples()
                        if r.has and r.g >= de], key=lambda t: -t[0])
        right = best = 0
        for _, r_, f_ in items:
            if f_:
                break
            right += int(r_)
            best = right
        rank = [next((k + 1 for k, x in enumerate(gd) if x <= 5.0), None) for gd in B_['g_dist']]
        vt = [gv[k - 1] if k else 0 for k, gv in zip(rank, B_['g_votes'])]
        vf = [max([v for v, x in zip(gv, gd) if x > 15.0], default=0) for gv, gd in zip(B_['g_votes'], B_['g_dist'])]
        out[m] = dict(queries=len(B_), controls=int((d['form'] != 'B').sum()), res=res,
                      recall100_b=100.0 * best / len(B_),
                      lm_med=float(B_['n'].median()), wall_med=float(B_['n_wall'].median()),
                      cand_med=float(B_['cand'].median()), examined_med=float(B_['examined'].median()),
                      ms_med=float(1e3 * B_['t_wall'].median()), oracle_first=float(np.mean([k == 1 for k in rank])),
                      oracle_top10=float(np.mean([k is not None for k in rank])), v_true_med=float(np.median(vt)),
                      v_false_med=float(np.median(vf)),
                      maps=json.loads((WS / f'maps_{m}.json').read_text()))
        print(m, json.dumps(out[m]), flush=True)
    (WS / 'score.json').write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['extract', 'vmap', 'run', 'score'])
    ap.add_argument('--m', default='W')
    a = ap.parse_args()
    {'extract': cmd_extract, 'vmap': cmd_vmap, 'run': cmd_run, 'score': cmd_score}[a.cmd](a)


if __name__ == '__main__':
    main()
