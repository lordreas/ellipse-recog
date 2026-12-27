"""Sensitivity of the accumulated query to its own values (docs/proof/acc_rule.md section 6), car development sets.

Values (one at a time, about 0.5, 0.75, 1.5, 2 times the default; all others at their defaults):
  window   path length of the window (60 m): earlier views every 10 m back to 30, 45, 90, 120 m
  cap      strongest corners kept per earlier view (64): 32, 48, 96, 128
  maxq     landmarks per accumulated query at most (2,000): 1,000, 1,500 (larger: not tried, the room of the
           group kernel was set for 2,000)
The value is the same for the real query (lc.Accum) and for the accumulated map views (map_null.raw_query, window
exclusion of map_statistics.view_statistics): the method takes its thresholds from the map's own views, so the
map-only step runs again on the own map and on the control map of each set with the changed value.

Data (development only, as docs/proof/sensitivity.md): NCLT 2012-05-26 against 2012-01-15 (control: the KITTI 00 map),
MulRan Riverside03 against Riverside01 (control: DCC01); the sample of the tilt test (1,000 own queries, all control
queries); stored odometry (the odometry of the stored development rows; repair A for these drives is not on disk and
the NAS was too slow to make it, see the report).

  acc_sens.py prep --set S                 landmark files of the window scans up to 120 m that are not cached (NAS)
  acc_sens.py run --var V --val X --set S  map-only step on both maps + queries -> OUT/{views,res}/V/X/
  acc_sens.py table                        decision, labels, tables -> OUT/sens_summary.json

Values are module constants (map_statistics.WINDOW_*, map_null.ACC_*, lc.Accum.*) set in this process: no source
change. New landmark files are written under OUT/landmarks (the existing ones are read first). The ground truth is
read only by ``table``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
for p in ('proof', 'lidar_benchmarks', 'kitti_baselines', 'baseline_scale', 'paper_tables', 'fp_audit'):
    sys.path.insert(0, str(ROOT / 'scripts' / p))
OUT = Path('/media/leonard/T9/ellipse-recog/acc_rule/sens')
VARS = {'window': (60.0, (30.0, 45.0, 90.0, 120.0)), 'cap': (64, (32, 48, 96, 128)), 'maxq': (2000, (1000, 1500))}


def set_value(var, val):
    import ellipse_recog.core.map_statistics as MS
    import lc as L
    import map_null as MN
    lmax, cap, maxq = 60.0, 64, 2000
    if var == 'window':
        lmax = float(val)
    elif var == 'cap':
        cap = int(val)
    elif var == 'maxq':
        maxq = int(val)
    MS.WINDOW_LENGTH, MS.WINDOW_CORNERS, MS.WINDOW_MAX = lmax, cap, maxq
    MN.ACC_LMAX, MN.ACC_CAP, MN.ACC_MAXQ = lmax, cap, maxq
    L.Accum.LMAX, L.Accum.CAP, L.Accum.MAXQ = lmax, cap, maxq


def parse(var, s):
    if var == 'default':
        return 'default'
    return type(VARS[var][0])(float(s))


def overlay(ex):
    """Landmark files: the existing cache first; new files under OUT/landmarks."""
    old = ex.dir
    new = OUT / 'landmarks' / old.name
    new.mkdir(parents=True, exist_ok=True)

    def path(uid):
        p = old / uid[:2] / f'{uid}.npz'
        return p if p.exists() else new / uid[:2] / f'{uid}.npz'
    ex.path = path
    return ex


def method(sname):
    import lc as L
    import tilt_test as TT
    lcm = L.unified('ours_ufa', TT.SETS[sname]['data'])
    overlay(lcm.m.extract)
    return lcm


def cmd_prep(a):
    import lc as L
    import tilt_test as TT
    S = TT.SETS[a.set]
    D = TT.dataset(a.set)
    sm = TT.sample()[a.set]
    lcm = method(a.set)
    ex = lcm.m.extract
    allq = [f for f, _ in sm['own'] + sm['ctl']]
    rel = TT.odometry(D, a.set, allq)
    set_value('window', 120.0)
    acc = L.Accum(None, D, S['seq'], rel)
    need = set(int(f) for f in allq)
    for f in allq:
        need.update(acc.views(int(f)))
    miss = sorted(j for j in need if not ex.path(D.uid(S['seq'], j)).exists())
    print(a.set, 'frames', len(need), 'missing', len(miss), flush=True)
    t0 = time.perf_counter()
    for k, j in enumerate(miss):
        ex(L._frame(D.uid(S['seq'], j), D.scan(S['seq'], j)))
        if k % 100 == 0:
            print(a.set, k, 'of', len(miss), f'{time.perf_counter() - t0:.0f} s', flush=True)
    print(a.set, 'prep done', len(miss), f'{time.perf_counter() - t0:.0f} s', flush=True)


def vdir(kind, var, val):
    return OUT / kind / var / str(val)


def cmd_run(a):
    import map_null as MN
    import tilt_test as TT
    import lc as L
    import torch
    var, val = a.var, parse(a.var, a.val)
    set_value(var, val)
    S = TT.SETS[a.set]
    seq, data = S['seq'], S['data']
    sm = TT.sample()[a.set]
    D = TT.dataset(a.set)
    rd, vd = vdir('res', var, val), vdir('views', var, val)
    rd.mkdir(parents=True, exist_ok=True)
    vd.mkdir(parents=True, exist_ok=True)
    allq = [f for f, _ in sm['own'] + sm['ctl']]
    rel = TT.odometry(D, a.set, allq)
    for kind in ('own', 'ctl'):
        key = S['own'] if kind == 'own' else S['ctl']
        out, vout = rd / f'{a.set}_{kind}.jsonl', vd / f'{a.set}_{kind}.npz'
        if out.exists() and vout.exists():
            print(out, 'exists', flush=True)
            continue
        lcm = method(a.set)
        wd = MN.FIXED_MAPS[(data, key)]
        lcm.load(wd)
        info = dict(var=var, val=val, set=a.set, kind=kind)
        if not vout.exists():
            dn, mseq = MN.FIXED_SRC[(data, key)]
            Dm_ = MN.Dm.dataset(dn)
            raw = MN.raw_fn(lcm, Dm_, mseq, MN.Dm.keyframes(Dm_.poses(mseq), np.arange(Dm_.n(mseq)), 2.0), wd)
            top = lcm.m.lmrule['top']
            lcm.m.lmrule['top'] = 50
            tmp = vout.with_name(vout.stem + '.tmp.npz')
            nrun, dt = MN.run_views(lcm.m, wd, tmp, tag=f'accsens_{var}_{val}', accum='raw', raw=raw)
            tmp.replace(vout)
            lcm.m.lmrule['top'] = top
            info.update(views=nrun, views_s=dt)
            print(f'{var} {val} {a.set} {kind}: {nrun} views in {dt:.0f} s', flush=True)
        ex = lcm.m.extract
        accum = L.Accum(lcm, D, seq, rel)
        qs = sm['own'] if kind == 'own' else sm['ctl']
        rows = []
        t1 = time.perf_counter()
        for i, _ in qs:
            i = int(i)
            uid = D.uid(seq, i)
            t2 = time.perf_counter()
            lm, views = TT.acc_landmarks(accum, ex, D, seq, i, np.eye(3), 'lm')
            if lm is None:
                r, nlm = dict(T=None), 0
            else:
                r, nlm = TT.query_with(lcm, lm, uid, views), len(lm)
            T = r.get('T')
            rows.append(dict(set=a.set, kind=kind, frame=i, n_lm=nlm, nviews=1 if views is None else len(views),
                             lm_score=r.get('lm_score'), lm_pick=r.get('lm_pick'), lm_margin=r.get('lm_margin'),
                             lm_obj=r.get('lm_obj'),
                             est=None if T is None else [float(v) for v in np.asarray(T).ravel()],
                             s_wall=time.perf_counter() - t2))
        info.update(queries=len(rows), queries_s=time.perf_counter() - t1)
        tmp = out.with_suffix('.tmp')
        tmp.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        tmp.replace(out)
        (rd / f'{a.set}_{kind}.info.json').write_text(json.dumps(info))
        print(f'{var} {val} {a.set} {kind}: {len(rows)} queries in {info["queries_s"]:.0f} s', flush=True)
        del lcm
        torch.cuda.empty_cache()


# ---- tables (evaluation: reads the ground truth) ----------------------------------------------------------------------
def stats(vf, lmax):
    """Tail models of the accumulated views of one file, with the window exclusion of this window length."""
    import ellipse_recog.core.map_statistics as MS
    MS.WINDOW_LENGTH = lmax
    v = MS.view_statistics(np.load(vf), window=True)
    MS.WINDOW_LENGTH = 60.0
    ok = np.isfinite(v['best'])
    tb, tl = MS.tail_model(v['best'][ok]), MS.tail_model(v['lead'][ok])
    ob = v['obj'][ok]
    to = MS.tail_model(ob[np.isfinite(ob)]) if np.isfinite(ob).any() else None
    return dict(V=int(ok.sum()), tb=tb, tl=tl, to=to, theta=float(MS.level(tb)), delta=float(MS.level(tl)),
                n_med=float(np.median(np.load(vf)['n'])))


def cell(var, val, sname, P):
    import ellipse_recog.core.map_statistics as MS
    import sensitivity as SE
    lmax = float(val) if var == 'window' else 60.0
    out = dict(var=var, val=val, set=sname)
    for kind in ('own', 'ctl'):
        f = vdir('res', var, val) / f'{sname}_{kind}.jsonl'
        vf = vdir('views', var, val) / f'{sname}_{kind}.npz'
        if not f.exists() or not vf.exists():
            return None
        rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        st = stats(vf, lmax)
        s = np.array([(-np.inf if not isinstance(r.get('lm_score'), list) or r.get('lm_pick') is None
                       else float(r['lm_score'][int(r['lm_pick'])])) for r in rows])
        g = np.array([(-np.inf if r.get('lm_margin') is None else float(r['lm_margin'])) for r in rows])
        est = np.array([r['est'] is not None for r in rows])
        o = np.array([MS.pick_value(r.get('lm_obj'), r.get('lm_pick')) for r in rows])
        o = np.where(est, o, 0.0)
        S, G, ok2 = MS.decide(s, g, st['tb'], st['tl'])
        if st['V'] < MS.MIN_VIEWS_ACC:
            ok2[:] = False
        acc3 = ok2.copy()
        if st['to'] is not None:
            _, _, _, F, acc3 = MS.decide_f(s, g, o, st['tb'], st['tl'], st['to'])
            acc3 &= ok2
        for nm, acc in (('two', est & ok2), ('three', est & acc3), ('pair', est & (g > 45.375))):
            lab = SE.labels(rows, dict(acc=acc), sname, P[sname])
            if kind == 'own':
                out[nm] = {c: lab.count(c) for c in ('found', 'near', 'wrong', 'refused')}
                out[nm]['wrong_list'] = [dict(frame=rows[k]['frame'], S=float(S[k]), G=float(G[k]), s=float(s[k]),
                                              g=float(g[k])) for k, x in enumerate(lab) if x == 'wrong']
            else:
                out[nm]['control'] = lab.count('control')
        out[f'{kind}_theta'], out[f'{kind}_delta'], out[f'{kind}_V'] = st['theta'], st['delta'], st['V']
        out[f'{kind}_nview_med'] = st['n_med']
        out[f'{kind}_nlm_med'] = float(np.median([r['n_lm'] for r in rows]))
        out[f'{kind}_ms'] = 1e3 * float(np.median([r['s_wall'] for r in rows]))
    return out


def cmd_table(a):
    import tilt_test as TT
    P = {s: TT.dataset(s).poses(TT.SETS[s]['seq']) for s in TT.SETS}
    cells = []
    for var, (d, steps) in [('default', (None, ('default',)))] + list(VARS.items()):
        for val in steps:
            for s in ('nclt', 'mulran'):
                c = cell(var, val, s, P)
                if c is not None:
                    cells.append(c)
                    print(var, val, s, {k: c[k] for k in ('two', 'three', 'pair')}, c['own_theta'], c['own_delta'],
                          flush=True)
    (OUT / 'sens_summary.json').write_text(json.dumps(cells, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['prep', 'run', 'table'])
    ap.add_argument('--set', choices=['nclt', 'mulran'])
    ap.add_argument('--var', default='default')
    ap.add_argument('--val', default='default')
    a = ap.parse_args()
    {'prep': cmd_prep, 'run': cmd_run, 'table': cmd_table}[a.cmd](a)


if __name__ == '__main__':
    main()
