"""Final design with the third test F on the Boreas Road Trip (docs/final_design_f.md): accumulated query with the
odometry of repair A (docs/odo_fix.md) and the decision with F (docs/map_null.md section 17).

  ff_rt.py accstats ROUTE        map-only step of the accumulation row with the object count (raw accumulated views,
                                 window exclusion; as rt_night.py accstats); the audit's views (same run, with the
                                 split counts) are taken where they exist and match the stored statistics exactly
  ff_rt.py acc ROUTE DRIVE       every 5 m query of the drive, accumulated with the A odometry; rows with S, G, O, F
                                 and both decisions (two tests; three tests)

Runner: rt_night.py of the worktree boreas-night (or scripts/boreas/rt_night.py once it is on devel), read only.
Outputs: data/work/demos/final_f/rt_stats/, data/work/demos/final_f/rt_acc/. Ground truth: map poses (map builder)
and the evaluation only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402

MAIN = Path('/home/leonard/git/ellipse-recog')
NIGHT = next(p for p in (MAIN / 'scripts' / 'boreas', MAIN / '.claude' / 'worktrees' / 'boreas-night' / 'scripts' / 'boreas')
             if (p / 'rt_night.py').exists())
# the modules of this checkout first (engine with lm_obj, map_null.run_views with obj); rt_night.py then finds them
# in sys.modules (as fp_audit/objcount.py does): only its own code comes from its location
sys.path.insert(0, str(MAIN / 'src'))
sys.path.insert(0, str(MAIN / 'scripts' / 'lidar_benchmarks'))
sys.path.insert(0, str(MAIN / 'scripts' / 'farm_check'))
from ellipse_recog.core import map_statistics as MS  # noqa: E402
import rt as _rt  # noqa: E402,F401
import farm_run as _fr  # noqa: E402,F401
import lc as _lc  # noqa: E402,F401
import map_null as _mn  # noqa: E402,F401
sys.path.insert(0, str(NIGHT))
import rt_night as N  # noqa: E402
assert Path(MS.__file__).is_relative_to(MAIN / 'src') and Path(_lc.__file__).parent == MAIN / 'scripts' / 'lidar_benchmarks'

OUT = MAIN / 'data' / 'work' / 'demos' / 'final_f'
AUD = MAIN / 'data' / 'work' / 'demos' / 'fp_audit' / 'obj'
ODO_A = Path('/media/leonard/T9/ellipse-recog/odo_fix/A')


def stats_file(R):
    return OUT / 'rt_stats' / f'{R["key"]}_f3_accrw.npz'


def tails(R):
    v = MS.view_statistics(np.load(stats_file(R)), window=True)
    ok = np.isfinite(v['best'])
    return dict(V=int(ok.sum()), tb=MS.tail_model(v['best'][ok]), tl=MS.tail_model(v['lead'][ok]),
                to=MS.object_tail(dict(best=v['best'][ok], obj=v['obj'][ok])))


def cmd_accstats(a):
    import lc as L
    import map_null as MN
    R = N.routes()[a.route]
    f = stats_file(R)
    if f.exists():
        return
    f.parent.mkdir(parents=True, exist_ok=True)
    old = np.load(N.acc_stats_file(R))
    aud = AUD / f'{R["key"]}_accviews.npz'
    if aud.exists():
        z = np.load(aud)
        same = (z['score'].shape == old['score'].shape and np.array_equal(z['view'], old['view'])
                and np.allclose(z['score'], old['score'], equal_nan=True))
        if same:
            np.savez(f, **{k: z[k] for k in z.files if k != 'split'}, obj=z['split'][..., 1])
            print(a.route, 'from the audit views (scores equal to the stored statistics)', flush=True)
            return
        print(a.route, 'audit views differ from the stored statistics: run again', flush=True)
    t0 = time.perf_counter()
    lcm = N.method()
    D, P, wd = N._map_drive(R)
    lcm.load(wd)
    ex = lcm.m.extract

    def raw(j):
        uid = D.uid(None, int(j))
        return ex(L._frame(uid, N.EMPTY if ex.path(uid).exists() else D.scan(None, int(j))))
    lcm.m.lmrule['top'] = 50
    try:
        MN.run_views(lcm.m, wd, f, 0, tag=f'f3rtacc_{R["key"]}', accum='raw', raw=raw)
    finally:
        lcm.m.lmrule['top'] = 5
    z = np.load(f)
    print(a.route, 'views', len(z['view']), 'max |score - stored|',
          float(np.nanmax(np.abs(z['score'] - old['score']))) if z['score'].shape == old['score'].shape else 'shape differs',
          f'{time.perf_counter() - t0:.0f} s', flush=True)


def cmd_acc(a):
    import lc as L
    RT = N.RT
    R = N.routes()[a.route]
    q = a.drive
    out = OUT / 'rt_acc' / f'{R["key"]}__{q}.jsonl'
    if out.exists():
        return
    odo = ODO_A / f'rel_{q}.npy'
    if not (ODO_A / f'rel_{q}.npy.DONE').exists():
        print('SKIP', q, 'no A odometry', flush=True)
        return
    t0 = time.perf_counter()
    st = tails(R)
    lcm = N.method()
    DM, P, wd = N._map_drive(R)
    lcm.load(wd)
    kxy, kyaw = P[:, :2, 3], RT.yaw(P)
    D = N.FullDrive(q)
    rel = np.load(odo)
    sel = [D.pos[int(t)] for t in RT.selection(q, RT.Q_STEP) if int(t) in D.pos and D.pos[int(t)] < len(rel)]
    acc = L.Accum(lcm, N.CachedViews(D, lcm.m.extract), None, rel)
    rows = []
    for i in sel:
        uid = D.uid(None, i)
        p = N.EMPTY if lcm.m.extract.path(uid).exists() else D.scan(None, i)     # the landmark file when it exists
        r = acc.query(int(i), p, uid)
        Tg = D.S.gt_T_map_lidar(int(D.stamps[i]))       # evaluation only
        e = RT.eval_row(r, Tg, P, kxy, kyaw, dict(V=st['V'], tb=st['tb'], tl=st['tl']), 'own')
        pk = r.get('lm_pick')
        o = float(r['lm_obj'][int(pk)]) if pk is not None and r.get('lm_obj') is not None else np.nan
        s, g = e['count'], e['lead']
        if st['V'] >= MS.MIN_VIEWS_ACC and r.get('T') is not None:
            S, G, O, F, Fc, ok3 = MS.decide_f(np.array([s]), np.array([g]), np.array([o]), st['tb'], st['tl'],
                                              st['to'])
            S, G, O, F, Fc, ok3 = float(S[0]), float(G[0]), float(O[0]), float(F[0]), float(Fc[0]), bool(ok3[0])
        else:
            S = G = O = F = Fc = 0.0
            ok3 = False
        row = dict(map=R['key'], seq=q, i=int(i), stamp=int(D.stamps[i]), views=r.get('views'), s=s, g=g, o=o,
                   S=S, G=G, O=O, F=F, Fc=Fc, accept2=bool(e['accept']), accept3=ok3, te=e.get('te'), re=e.get('re'),
                   d_map=e['d_map'], direction=e['direction'], ans_d_map=e.get('ans_d_map'), est=e.get('est'))
        lab = 'none'
        if row['te'] is not None:
            lab = 'found' if row['te'] <= 2 and row['re'] <= 5 else ('near' if row['te'] <= 15 else 'wrong')
        row['label2'] = lab if row['accept2'] else 'none'
        row['label3'] = lab if row['accept3'] else 'none'
        rows.append(row)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp')
    tmp.write_text(''.join(json.dumps(x, default=float) + '\n' for x in rows))
    tmp.replace(out)
    c2 = {k: sum(r['label2'] == k for r in rows) for k in ('found', 'near', 'wrong')}
    c3 = {k: sum(r['label3'] == k for r in rows) for k in ('found', 'near', 'wrong')}
    print('DONE', a.route, q, len(rows), 'two tests', c2, 'three tests', c3, f'{(time.perf_counter() - t0) / 60:.1f} min',
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['accstats', 'acc'])
    ap.add_argument('route')
    ap.add_argument('drive', nargs='?', default='')
    a = ap.parse_args()
    {'accstats': cmd_accstats, 'acc': cmd_acc}[a.cmd](a)


if __name__ == '__main__':
    main()
