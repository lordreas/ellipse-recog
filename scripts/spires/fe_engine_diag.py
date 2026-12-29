"""Engine diagnostic on Oxford Spires (round 2, agent engine): the final candidate of the front-end study
(fe_run.py, default mb_g3o23sv) with engine values of ours_uf_car overridden at method construction. No default
changes: without --eng every value is the stored one and the rows of the candidate are reproduced.

  run  --tag T [--eng JSON] [--cand C]   copy the candidate's three development maps (and engine caches) into the
                                         tag folder, map-only step with the same engine values, tuning queries
  eval --tag T [--eng JSON] [--cand C]   decision and scoring (final_spires_eval), one JSON row + markdown line

--eng: dotted keys into the parameter dictionary of ours_uf_car, e.g. '{"engine.groups": 64, "lmrule.top": 10,
"engine.query_cap": 2048, "engine.extra.query_take": 10}'. lmrule.top also sets the candidates of the map
statistics (core.map_statistics.view_statistics top) in eval. The map-only step runs the count check on all
engine.groups hypotheses (final_spires: 50 = groups) and stores all of them.

Outputs: /media/leonard/T9/ellipse-recog/spires_frontend/r2_engine/<tag>/. Tuning only; Bodleian, validation,
Blenheim and New College are never read. The ground truth is read by eval only (ORACLE values).
"""
from __future__ import annotations

import argparse
import copy
import functools
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '2')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import fe_run as R  # noqa: E402

FS, EV, B, E = R.FS, R.EV, R.B, R.E
OUT = Path('/media/leonard/T9/ellipse-recog/spires_frontend/r2_engine')
DEV = R.DEV


def set_key(p: dict, key: str, v):
    d = p
    ks = key.split('.')
    for k in ks[:-1]:
        d = d.setdefault(k, {})
    d[ks[-1]] = v


def params(eng: dict) -> dict:
    p = FS.method_params()
    for k, v in eng.items():
        set_key(p, k, v)
    return p


def setup(a):
    eng = json.loads(a.eng) if a.eng else {}
    R.setup(a.cand)                                   # loaders of the candidate (query landmarks, verticals)
    sf = OUT / a.tag
    src_maps = R.ROOT / a.cand / 'w' / 'maps'
    FS.SF, FS.MAPS, FS.RES, FS.STATS = sf, sf / 'w' / 'maps', sf / 'runs', sf / 'stats'
    FS.SPEC = a.cand
    EV.OUT = sf / 'tables'
    EV._MS.clear()

    def make(top=None):
        from ellipse_recog.api import make_method
        p = params(eng)
        if top:
            p['lmrule'] = dict(p['lmrule'], top=top)
        return make_method(p.pop('method'), p)
    FS.make = make
    return eng, sf, src_maps


def prepare(sf: Path, src_maps: Path, cand: str):
    """The three development maps and their engine caches (cache files of other keys are built here)."""
    for site in DEV:
        name = f'{site}-{cand}-v5sub'
        dst = sf / 'w' / 'maps' / name
        if not (dst / 'landmarks.npz').exists():
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_maps / name / 'landmarks.npz', dst / 'landmarks.npz')
            shutil.copy2(src_maps / name / '.built', dst / '.built')
        eng_src = src_maps.parent.parent / 'demos' / 'boreas' / 'engine'
        eng_dst = sf / 'demos' / 'boreas' / 'engine'
        eng_dst.mkdir(parents=True, exist_ok=True)
        for f in eng_src.glob(f'maps-{name}-*'):
            if not (eng_dst / f.name).exists():
                shutil.copy2(f, eng_dst / f.name)


def groups_of(eng) -> int:
    return int(params(eng)['engine']['groups'])


def mapstep(eng):
    """final_spires.cmd_mapstep (single views) with the count check on all G hypotheses, G stored."""
    G = groups_of(eng)
    for site in DEV:
        out = FS.STATS / f'{site}_sub_single.npz'
        if out.exists():
            continue
        wd = FS.map_dir(site, 'sub')
        m = FS.make(top=G)
        t0 = time.perf_counter()
        m.load_map(wd)
        t_load = time.perf_counter() - t0
        z, V = FS.map_views(wd)
        eyes = z['keyframes'][:, :3, 3]
        rows = []
        t1 = time.perf_counter()
        for j, (idx, T) in enumerate(V):
            if len(idx) < 10:
                continue
            x = (z['xyz'][idx].astype(np.float64) - T[:3, 3]) @ T[:3, :3]
            lm = FS.to_lm(x, z['saliency'][idx], z['size'][idx], z['tag'][idx].astype(np.int8))
            m._frame_uid = f'sf_{site}_sub_single_{j}'
            m.query_views = None
            d = m._localize_vote(np.asarray(x, np.float64), lm, {}).debug
            if 'lm_score' not in d:
                continue
            sc, t = np.asarray(d['lm_score'], float), np.asarray(d['lm_t'], float).reshape(-1, 3)
            rows.append(dict(view=j, n=len(x), nv=1, pos=eyes[j].copy(), score=sc, t=t,
                             obj=np.asarray(d.get('lm_obj', np.full(len(sc), np.nan)), float)))
        dt = time.perf_counter() - t1
        k = G

        def pad(v, w=None):
            return np.pad(v, (0, k - len(v)) if w is None else ((0, k - len(v)), (0, 0)), constant_values=np.nan)
        FS.STATS.mkdir(parents=True, exist_ok=True)
        wl = np.full((len(V), int(FS.LMAX / FS.STEP)), -1, int)
        np.savez(out, n_views=len(V), view=np.array([r['view'] for r in rows], int),
                 n=np.array([r['n'] for r in rows], int), nv=np.array([r['nv'] for r in rows], int),
                 pos=np.array([r['pos'] for r in rows]).reshape(-1, 3),
                 score=np.array([pad(r['score']) for r in rows]).reshape(-1, k),
                 obj=np.array([pad(r['obj']) for r in rows]).reshape(-1, k),
                 t=np.array([pad(r['t'], 3) for r in rows]).reshape(-1, k, 3), kf=eyes, window=wl)
        log = dict(site=site, views=len(V), run=len(rows), load_s=t_load, query_s=dt, eng=eng)
        with open(FS.STATS / 'mapstep_log.jsonl', 'a') as f:
            f.write(json.dumps(log) + '\n')
        print(json.dumps(log), flush=True)
        del m
        gc.collect()


def queries(eng, limit=0):
    """final_spires.cmd_queries (tune, sub, single), also storing the yaw of every group (rank audit)."""
    import torch
    from spires_e2e import _frame
    out = FS.RES / 'tune_sub_single.pkl'
    if out.exists() and not limit:
        print('exists', out)
        return
    Q = FS.queries('tune')
    if limit:
        Q = Q.groupby('site', group_keys=False).head(limit)
    rows = []
    for form, ms, g in FS.jobs('tune', Q):
        m = FS.make()
        m.load_map(FS.map_dir(ms, 'sub'))
        provider = {}
        m.extract = lambda frame: provider[frame.uid]
        for r in g.itertuples():
            Rq = FS.up_rotation(r.uid)
            x, s_, sz, tg = FS.lm_raw('sub', r.uid)
            x = x @ Rq.T
            provider[r.uid] = FS.to_lm(x, s_, sz, tg)
            m.query_views = None
            t0 = time.perf_counter()
            est = m.localize(_frame(r.uid), None)
            dt = time.perf_counter() - t0
            d = est.debug
            has = 'lm_score' in d and est.T_map_lidar is not None
            pick = int(d['lm_pick']) if has else None
            T = None
            if has:
                L4 = np.eye(4)
                L4[:3, :3] = Rq
                T = np.asarray(est.T_map_lidar) @ L4
            rows.append(dict(
                split='tune', cloud='sub', mode='single', form=form, map_site=ms, uid=r.uid, sequence=r.sequence,
                site=r.site, env=r.env, n=len(x), n_obj=int((tg == 0).sum()), n_cor=int((tg == 1).sum()), n_views=1,
                s=float(np.asarray(d['lm_score'])[pick]) if has else np.nan,
                g=float(d['lm_margin']) if has else np.nan,
                o=float(np.asarray(d['lm_obj'])[pick]) if has and 'lm_obj' in d else np.nan,
                pick=pick, T=T, lm_t=np.asarray(d['lm_t']) if has else None,
                lm_score=np.asarray(d['lm_score']) if has else None,
                lm_obj=np.asarray(d['lm_obj']) if has and 'lm_obj' in d else None,
                group_t=np.asarray(d['group_t']) if 'group_t' in d else None,
                group_count=np.asarray(d['group_count']) if 'group_count' in d else None,
                group_votes=np.asarray(d['group_votes']) if 'group_votes' in d else None,
                group_yaw=np.asarray(d['group_yaw']) if 'group_yaw' in d else None,
                Rq=Rq, t_wall=dt, t_backend=est.timing.get('backend_s'), t_lm=est.timing.get('lmrule_s')))
        print(f'tune {form} on {ms}: {len(g)} queries', flush=True)
        del m
        gc.collect()
        torch.cuda.empty_cache()
    FS.RES.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_pickle(out if not limit else FS.RES / 'smoke_tune_sub_single.pkl')
    print(f'{len(df)} rows, wall median {1e3 * df.t_wall.median():.2f} ms', flush=True)


def cmd_run(a):
    eng, sf, src = setup(a)
    sf.mkdir(parents=True, exist_ok=True)
    (sf / 'eng.json').write_text(json.dumps(dict(cand=a.cand, eng=eng)))
    prepare(sf, src, a.cand)
    import torch
    torch.set_num_threads(2)
    mapstep(eng)
    queries(eng, a.limit)


def rank_audit(d: pd.DataFrame) -> dict:
    """ORACLE: rank (decision order: count, ties by votes) of the first group within 2 m and 5 deg (yaw) of the
    truth, own map only. The truth's pose of the levelled query frame is T_true @ inv(L4(Rq))."""
    from ellipse_recog.geometry import pose_errors  # noqa: F401
    T = EV.truth()
    out = []
    for r in d[d['own']].itertuples():
        if r.group_t is None or not len(r.group_t):
            out.append(dict(env=r.env, site=r.site, rank=np.nan))
            continue
        L4 = np.eye(4)
        L4[:3, :3] = r.Rq
        Tl = T[r.uid] @ np.linalg.inv(L4)
        yaw_t = np.arctan2(Tl[1, 0], Tl[0, 0])
        order = np.lexsort((-np.asarray(r.group_votes, float), -np.asarray(r.group_count)))
        gt, gy = np.asarray(r.group_t)[order], np.asarray(r.group_yaw)[order]
        dy = np.degrees(np.abs((gy - yaw_t + np.pi) % (2 * np.pi) - np.pi))
        ok = (np.linalg.norm(gt - Tl[:3, 3], axis=1) <= EV.FOUND_M) & (dy <= EV.FOUND_DEG)
        out.append(dict(env=r.env, site=r.site, rank=float(np.argmax(ok) + 1) if ok.any() else np.nan))
    x = pd.DataFrame(out)
    res = {}
    for env in ('indoor', 'outdoor'):
        rk = x[x.env == env]['rank']
        res[env] = dict(n=len(rk), in_list=int(rk.notna().sum()),
                        **{f'le{k}': int((rk <= k).sum()) for k in (1, 5, 10, 20, 50, 64)})
    return res


def cmd_eval(a):
    eng, sf, _ = setup(a)
    from ellipse_recog.core import map_statistics as MS
    top = int(params(eng)['lmrule'].get('top', 5))
    if not hasattr(MS, '_vs_orig'):
        MS._vs_orig = MS.view_statistics
    MS.view_statistics = functools.partial(MS._vs_orig, top=top)
    d = EV.load('tune', 'sub', 'single')
    o = d[d.own]
    tp, fp = o.ans & o.tp_pose, o.ans & ~o.tp_pose
    wp = fp & (o.te > EV.WRONG_M)
    neg = d[~d.own]
    ng2 = d[(~d.own) | (d.own & (d.te > EV.WRONG_M))]
    ng2 = ng2[np.isfinite(ng2.s)]
    S3 = ('christ-church', 'keble-college', 'observatory-quarter')
    row = dict(tag=a.tag, eng=eng, tp=int(tp.sum()), fp=int(fp.sum()), wrong=int(wp.sum()),
               ctl=int(neg.ans.sum()), ctl_n=len(neg),
               tp_site=[int(tp[o.site == s].sum()) for s in S3],
               tp_indoor=int(tp[o.env == 'indoor'].sum()), tp_outdoor=int(tp[o.env == 'outdoor'].sum()),
               hineg=[round(float(ng2[ng2.map_site == s].score.max()), 2) for s in S3],
               t_med_ms=round(1e3 * float(d.t_wall.median()), 2), t_p95_ms=round(1e3 * float(d.t_wall.quantile(.95)), 2),
               levels=[EV.mapstat(s, 'sub', 'single').summary() for s in S3])
    if 'group_yaw' in d.columns:
        row['rank'] = rank_audit(d)
    print(json.dumps(row))
    (sf / 'row.json').write_text(json.dumps(row))
    print(f"| {a.tag} | {row['tp']} | {row['fp']} | {row['wrong']} | {row['ctl']} of {row['ctl_n']} | "
          f"{' / '.join(map(str, row['tp_site']))} | {row['tp_indoor']} / {row['tp_outdoor']} | "
          f"{' / '.join(f'{v:.2f}' for v in row['hineg'])} | {row['t_med_ms']} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['run', 'eval'])
    ap.add_argument('--tag', required=True)
    ap.add_argument('--eng', default='')
    ap.add_argument('--cand', default='mb_g3o23sv')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    {'run': cmd_run, 'eval': cmd_eval}[a.cmd](a)


if __name__ == '__main__':
    main()
