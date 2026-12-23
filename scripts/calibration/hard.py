"""Experiment 2 (hard out-of-map queries) and the vote input of experiment 8 (docs/calibration.md).

Queries with a place in the map (a map entry within 5 m of the true position) run once against the full map of the
frozen final design (`ours_uf`), with the list of the count check widened from 5 to 50 hypotheses (the width of the
map-only step); every hypothesis is stored (test2 count, position, yaw, vote count, vote-group count). The method sees
no truth. The evaluator then forms the hard out-of-map query: the hypotheses within 30 m of the true position are
dropped, the first 5 of the rest give count and lead (the simulated rule of the map-only step, now on a real query).
The same rows also give the deployed answer (first 5 hypotheses, nothing dropped), checked against the stored test
rows.

  hard.py plan                        sample the queries (fixed seed 0), write BIG/hard/plan.json (evaluator)
  hard.py check --set S [--n 30]      run the first n queries of the plan and compare with the stored test rows
  hard.py run --set S                 all queries of a set (GPU; one map loaded at a time)
  hard.py views --set S [--n 1000]    map views with the vote counts stored (sample of n views per map, seed 0)

Sets: kgl, klc, mlc, mxs, nclt, sejong (six car test sets), rt_farm, rt_short, rt_l0806, rt_l1204, rt_l0718 (Road
Trip routes other than the city route) and rt_glen (city route, development area; reference).
"""
from __future__ import annotations

import argparse
import json
import time

import common as C
import numpy as np
import pandas as pd

HARD = C.BIG / 'hard'
N_SAMPLE = 2000
N_RT = 1000
RT = C.ROOT / 'data' / 'work' / 'demos' / 'boreas_rt'
CAR = ('kgl', 'klc', 'mlc', 'mxs', 'nclt', 'sejong')
ROUTES = ('farm', 'short', 'l0806', 'l1204', 'l0718', 'glen')


# ---- plan (evaluator: reads the truth) ------------------------------------------------------------------------------
def _car_jobs(name, rng):
    import data as Dm
    import lc as L
    import map_null as M
    d = pd.read_parquet(C.BIG / 'rows' / f'car_{name}_ours_uf.parquet')
    d = d[(d['kind'] == 'own') & (d['dmin'] <= 5.0)]
    data = d['data'].iloc[0]
    D = Dm.dataset(data)
    if name in ('klc', 'mlc'):                 # the last block map of each drive (rebuilt here), statistics as stored
        M.set_mode('final')
        maps = {}
        for s in d['seq'].unique():
            keys = M.lc_keys(D, s)
            b, key = [(b, k) for b, k in keys if k is not None][-1]
            b0 = min(bb for bb, k in keys if k == key)          # the first block that built this map
            maps[s] = dict(mkey=key, kind='block', seq=s, block=int(b0), wd=str(C.BIG / 'maps' / f'{name}_{key}' / 'map'))
        d = d.assign(job=d['seq'])
    else:
        mk = d['mkey'].unique()
        maps = {}
        for k in mk:
            if name == 'kgl':
                wd = C.ROOT / 'data' / 'work' / 'demos' / 'kitti_baselines' / 'sem' / 'maps' / 'ours_u' / \
                    f"u_{k.split('_')[-1]}" / 'map'
            elif name == 'nclt':
                wd = Dm.OUT / 'nclt_xs' / 'maps' / 'ours_u' / 'ours_u_2012-01-15' / 'map'
            else:
                wd = Dm.OUT / 'mulran_xs' / 'maps' / 'ours_u' / k / 'map'
            maps[k] = dict(mkey=k, kind='disk', wd=str(wd))
        d = d.assign(job=d['mkey'])
    pick = np.sort(rng.choice(len(d), min(N_SAMPLE, len(d)), replace=False))
    d = d.iloc[pick]
    jobs = []
    for j, g in d.groupby('job'):
        q = []
        for r in g.itertuples():
            P = D.poses(r.seq)[int(r.frame)]
            q.append(dict(seq=r.seq, frame=int(r.frame), uid=D.uid(r.seq, int(r.frame)), T=P.ravel().tolist(),
                          dmin=float(r.dmin)))
        jobs.append(dict(maps[j], data=data, stat='final_20', queries=q))
    return jobs


def _rt_jobs(route, rng):
    rows = []
    for f in sorted((RT / 'runs').glob(f'rt_{route}_map__*.jsonl')):
        for ln in f.read_text().splitlines():
            r = json.loads(ln)
            if r['d_map'] <= 5.0:
                rows.append(dict(seq=r['seq'], frame=int(r['i']), uid=f"rt_{r['seq']}_{int(r['stamp'])}",
                                 T=r['truth'], dmin=float(r['d_map']), direction=r['direction']))
    pick = np.sort(rng.choice(len(rows), min(N_RT, len(rows)), replace=False))
    key = f'rt_{route}_map'
    return [dict(mkey=key, kind='disk', wd=str(RT / 'maps' / key / 'map'), data='boreas', stat='rt_final_20',
                 queries=[rows[i] for i in pick])]


def cmd_plan(a):
    plan = {}
    for name in CAR:
        plan[name] = _car_jobs(name, np.random.default_rng(0))
    for r in ROUTES:
        plan[f'rt_{r}'] = _rt_jobs(r, np.random.default_rng(0))
    HARD.mkdir(parents=True, exist_ok=True)
    (HARD / 'plan.json').write_text(json.dumps(plan))
    for k, v in plan.items():
        print(k, len(v), 'maps', sum(len(j['queries']) for j in v), 'queries', flush=True)


# ---- runs (method side: sees the uid and the scan only) -------------------------------------------------------------
def method_for(data):
    import lc as L
    return L.unified('ours_uf', 'nclt' if data == 'nclt' else 'kitti')


def ensure_map(lcm, job):
    """Disk maps as they are; block maps rebuilt from the landmark cache (the build of lc.block_map)."""
    from pathlib import Path
    wd = Path(job['wd'])
    if job['kind'] == 'block' and not (wd / '.built').exists():
        import data as Dm
        import lc as L
        D = Dm.dataset(job['data'])
        lim = L.block_limit(D, job['seq'], job['block'])
        kf = Dm.keyframes(D.poses(job['seq']), np.arange(lim))
        t = lcm.build(D, job['seq'], kf, wd)
        print(f"built {job['mkey']}: {len(kf)} keyframes, {t:.1f} s", flush=True)
    return wd


def scan_of(job, q):
    """The scan of a query when its landmarks are not in the cache (else no points are needed)."""
    if job['data'] == 'boreas':
        import rt
        D = rt.Drive(q['seq'], [int(q['uid'].rsplit('_', 1)[1])])
        return D.scan(None, 0)
    import data as Dm
    return Dm.dataset(job['data']).scan(q['seq'], q['frame'])


def hyps(d):
    """Every hypothesis of the count check: test2 count, position, yaw, vote count, vote-group count."""
    if 'lm_score' not in d:
        return None
    sc = np.asarray(d['lm_score'], float)
    t = np.asarray(d['lm_t'], float).reshape(-1, 3)
    gt = np.asarray(d['group_t'], float).reshape(-1, 3)
    j = np.argmin(np.linalg.norm(gt[None, :, :] - t[:, None, :], axis=2), axis=1)
    return dict(score=sc.tolist(), t=t.tolist(), yaw=np.asarray(d['group_yaw'], float)[j].tolist(),
                votes=np.asarray(d['group_votes'], float)[j].tolist(),
                gcount=np.asarray(d['group_count'], float)[j].tolist(),
                pick=int(d['lm_pick']), margin=float(d['lm_margin']))


def run_job(lcm, job, out, limit=0):
    import lc as L
    wd = ensure_map(lcm, job)
    lcm.load(wd)
    m = lcm.m
    top = m.lmrule['top']
    m.lmrule['top'] = 50
    rows = []
    try:
        for q in job['queries'][:limit or None]:
            p = np.zeros((0, 3), np.float32) if m.extract.path(q['uid']).exists() else scan_of(job, q)
            t0 = time.perf_counter()
            est = m.localize(L._frame(q['uid'], p), None)
            wall = time.perf_counter() - t0
            h = hyps(est.debug)
            rows.append(dict(q, mkey=job['mkey'], stat=job['stat'], data=job['data'], n_lm=int(est.debug.get('n', 0)),
                             est=None if est.T_map_lidar is None else np.asarray(est.T_map_lidar).ravel().tolist(),
                             wall_s=wall, h=h))
    finally:
        m.lmrule['top'] = top
    with open(out, 'a') as fh:
        for r in rows:
            fh.write(json.dumps(r, default=float) + '\n')
    return rows


def cmd_run(a, limit=0, suffix=''):
    plan = json.loads((HARD / 'plan.json').read_text())
    for name in a.set.split(','):
        out = HARD / 'rows' / f'{name}{suffix}.jsonl'
        out.parent.mkdir(parents=True, exist_ok=True)
        done = set()
        if out.exists() and not limit:
            done = {json.loads(x)['mkey'] for x in out.read_text().splitlines()}
        elif limit:
            out.unlink(missing_ok=True)
        jobs = [j for j in plan[name] if j['mkey'] not in done]
        if not jobs:
            print(name, 'done', flush=True)
            continue
        lcm = method_for(jobs[0]['data'])
        t0 = time.perf_counter()
        n = 0
        for j in jobs:
            n += len(run_job(lcm, j, out, limit))
            print(f"{name} {j['mkey']}: {n} queries, {time.perf_counter() - t0:.0f} s", flush=True)


def cmd_check(a):
    """The deployed answer (first 5, nothing dropped) of the first n queries against the stored test rows."""
    cmd_run(a, limit=a.n, suffix='_check')
    for name in a.set.split(','):
        rows = [json.loads(x) for x in (HARD / 'rows' / f'{name}_check.jsonl').read_text().splitlines()]
        if name.startswith('rt_'):
            d = pd.read_parquet(C.BIG / 'rows' / 'rt.parquet')
            ref = {(r.seq, r.frame): (r.s, r.g) for r in d.itertuples()}
        else:
            d = pd.read_parquet(C.BIG / 'rows' / f'car_{name}_ours_uf.parquet')
            d = d[d['kind'] == 'own']
            ref = {(r.seq, r.frame): (r.s, r.g) for r in d.itertuples()}
        same, diff = 0, []
        for r in rows:
            sc = np.asarray(r['h']['score'][:5])
            t = np.asarray(r['h']['t'][:5])
            b, lead, _ = C.rule_vec(sc[None], t[None], np.array([[1e12, 1e12, 0]]), drop=-1)
            want = ref.get((r['seq'], r['frame']))
            if want is None:
                continue
            if abs(b[0] - want[0]) < 1e-6 and abs(lead[0] - want[1]) < 1e-6:
                same += 1
            else:
                diff.append((r['seq'], r['frame'], float(b[0]), float(lead[0]), want))
        print(name, 'same', same, 'different', len(diff), diff[:5], flush=True)


def cmd_views(a):
    """Map views (the frozen map-only step: a keyframe's map landmarks in its frame) with the vote counts stored."""
    import place_bg as PB
    from pathlib import Path
    from ellipse_recog.landmarks.base import Landmarks
    plan = json.loads((HARD / 'plan.json').read_text())
    for name in a.set.split(','):
        for job in plan[name]:
            out = HARD / 'views' / f"{job['mkey']}.npz"
            if out.exists():
                continue
            lcm = method_for(job['data'])
            wd = ensure_map(lcm, job)
            lcm.load(wd)
            m = lcm.m
            z, V = PB.views(Path(wd))
            sel = np.sort(np.random.default_rng(0).choice(len(V), min(a.n, len(V)), replace=False))
            top = m.lmrule['top']
            m.lmrule['top'] = 50
            rows = []
            t0 = time.perf_counter()
            try:
                for j in sel:
                    idx, T = V[j]
                    if len(idx) < 10:
                        continue
                    x = (z['xyz'][idx].astype(np.float64) - T[:3, 3]) @ T[:3, :3]
                    tg = z['tag'][idx].astype(np.int8) if 'tag' in z.files else None
                    lm = Landmarks(x.astype(np.float32), z['saliency'][idx].astype(np.float32),
                                   z['size'][idx].astype(np.float32), {}, 'objects_topview', 0.0, tg)
                    m._frame_uid = f'mn_cal_{wd.parent.name}_{j}'
                    h = hyps(m._localize_vote(x, lm, {}).debug)
                    if h is not None:
                        rows.append((int(j), T[:3, 3].copy(), h))
            finally:
                m.lmrule['top'] = top
            K = 50

            def pad(v, w=None):
                v = np.asarray(v, float)
                return np.pad(v, ((0, K - len(v)),) + (((0, 0),) if v.ndim == 2 else ()), constant_values=np.nan)
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez(out, view=np.array([r[0] for r in rows]), pos=np.array([r[1] for r in rows]),
                     score=np.array([pad(r[2]['score']) for r in rows]), t=np.array([pad(r[2]['t']) for r in rows]),
                     votes=np.array([pad(r[2]['votes']) for r in rows]), yaw=np.array([pad(r[2]['yaw']) for r in rows]),
                     n_views=len(V))
            print(f"views {job['mkey']}: {len(rows)} of {len(V)}, {time.perf_counter() - t0:.0f} s", flush=True)


# ---- check of the approximation: the map rebuilt without the keyframes within 30 m of the query ---------------------
class _KittiMap:
    """KITTI global-localisation map frames (run_kitti build: map part, 2 m keyframes; uid kitti<seq>_<i>)."""
    name = 'kitti'

    def __init__(self):
        import kitti as K
        self.K = K

    def poses(self, seq):
        return self.K.poses(seq)

    def uid(self, seq, i):
        return f'kitti{seq}_{int(i)}'

    def scan(self, seq, i):
        return self.K.scan(seq, int(i))


def map_frames(job):
    """(dataset object, sequence, keyframe indices) of the full map of a job, in the order of the map build."""
    import data as Dm
    import lc as L
    if job['data'] == 'boreas':
        import rt
        route = job['mkey'].split('_')[1]
        D = rt.Drive(rt.ROUTES[route]['map'], rt.selection(rt.ROUTES[route]['map'], rt.KF_STEP))
        return D, None, np.arange(D.n())
    if job['mkey'].startswith('kgl_'):
        D = _KittiMap()
        seq = job['mkey'].split('_')[-1]
        return D, seq, D.K.map_frames(seq)[D.K.keyframes_2m(seq)]
    D = Dm.dataset(job['data'])
    if job['kind'] == 'block':
        return D, job['seq'], Dm.keyframes(D.poses(job['seq']), np.arange(L.block_limit(D, job['seq'], job['block'])))
    seq = '2012-01-15' if job['data'] == 'nclt' else job['mkey'].replace('ours_u_', '')
    return D, seq, Dm.keyframes(D.poses(seq), np.arange(D.n(seq)), 2.0)


def cmd_reduced(a):
    """For the selected queries of experiment 2 (every hard query with min(S, G) >= 2 under the full-map statistics,
    and a fixed random sample of the others): the map built again without the keyframes within 30 m of the true
    position (evaluator), the query run once (list of 50), the deployed rule read from the first 5 hypotheses."""
    import shutil
    from pathlib import Path
    sel = json.loads((HARD / 'reduced_sel.json').read_text())
    plan = json.loads((HARD / 'plan.json').read_text())
    out = HARD / 'rows' / 'reduced.jsonl'
    done = set()
    if out.exists():
        done = {(json.loads(x)['set'], json.loads(x)['seq'], json.loads(x)['frame']) for x in out.read_text().splitlines()}
    lcms = {}
    import os
    todo = [it for it in sel if (it['set'], it['seq'], it['frame']) not in done][:int(os.environ.get('CAL_LIMIT', 0)) or None]
    for it in todo:
        job = next(j for j in plan[it['set']] if j['mkey'] == it['mkey'])
        q = next(x for x in job['queries'] if x['seq'] == it['seq'] and x['frame'] == it['frame'])
        D, seq, kf = map_frames(job)
        full = np.load(Path(job['wd']) / 'landmarks.npz')['keyframes'][:, :3, 3]
        P = D.poses(seq)[kf][:, :3, 3]
        if len(P) != len(full) or np.abs(P - full).max() > 1e-3:
            print('keyframes differ', it, len(P), len(full), flush=True)
            continue
        tq = np.asarray(q['T']).reshape(4, 4)[:3, 3]
        keep = kf[np.hypot(P[:, 0] - tq[0], P[:, 1] - tq[1]) > 30.0]
        lcm = lcms.setdefault(job['data'], method_for(job['data']))
        wd = C.BIG / 'maps' / 'reduced' / f"{it['set']}_{it['seq']}_{it['frame']}" / 'map'
        t0 = time.perf_counter()
        if not (wd / '.built').exists():
            lcm.build(D, seq, keep, wd)
        tb = time.perf_counter() - t0
        rj = dict(job, wd=str(wd), queries=[q], kind='disk')
        tmp = HARD / 'rows' / '_reduced_tmp.jsonl'
        tmp.unlink(missing_ok=True)
        r = run_job(lcm, rj, tmp)[0]
        tmp.unlink(missing_ok=True)
        r.update(set=it['set'], kf_full=int(len(kf)), kf_kept=int(len(keep)), build_s=tb)
        with open(out, 'a') as fh:
            fh.write(json.dumps(r, default=float) + '\n')
        shutil.rmtree(wd.parent, ignore_errors=True)
        print(f"reduced {it['set']} {it['seq']} {it['frame']}: kept {len(keep)} of {len(kf)} keyframes, build {tb:.0f} s",
              flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['plan', 'check', 'run', 'views', 'reduced'])
    ap.add_argument('--set', default='')
    ap.add_argument('--n', type=int, default=30)
    a = ap.parse_args()
    {'plan': cmd_plan, 'check': cmd_check, 'run': cmd_run, 'views': cmd_views, 'reduced': cmd_reduced}[a.cmd](a)


if __name__ == '__main__':
    main()
