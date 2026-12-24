"""Evaluation of the odometry variants (docs/odo_fix.md). Ground truth is read here only (evaluator side).

  evaluate.py windows VARIANT[,VARIANT] DRIVE...   bad windows (a window scan more than 2 m off its true place
                                                    relative to the query scan), path error, per accumulated query
                                                    of the stored rows; writes OUT/eval/windows_<variant>.pkl
  evaluate.py acc ROUTE VARIANT DRIVE... [--sample N] [--seed S]
                                                    accumulated query run again with the window poses of VARIANT
                                                    (frozen engine, map, rule); writes OUT/eval/acc_<route>_<variant>.pkl
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'scripts' / 'fp_audit'))
import odo as O  # noqa: E402
import odo_check as OC  # noqa: E402
import fp_frames as F  # noqa: E402

N = O.N
EV = O.OUT / 'eval'
SETOF = {'short': 'rt_short', 'glen': 'rt_glen', 'l1204': 'rt_l1204', 'farm': 'rt_farm', 'freeway': 'rt_freeway',
         'l0718': 'rt_l0718', 'l0806': 'rt_l0806'}


class VDrive(OC.Drive):
    def __init__(self, q, variant):
        self.D = N.FullDrive(q)
        rel = O.rel_of(variant, q)
        P = np.tile(np.eye(4), (len(rel), 1, 1))
        for j in range(1, len(rel)):
            P[j] = P[j - 1] @ np.linalg.inv(rel[j])
        self.P, self.rel = P, rel
        self.path = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P[:, :3, 3], axis=0), axis=1))]
        self.G = None


def stored(q):
    f = F.load()
    return f[(f['seq'] == q) & (f['row'] == 'ours_ufa') & f['set'].str.startswith('rt_')]


def cmd_windows(a):
    EV.mkdir(parents=True, exist_ok=True)
    for v in a.variant.split(','):
        out = []
        for q in a.drives:
            d = VDrive(q, v)
            for _, r in stored(q).iterrows():
                i = d.D.pos.get(int(r['stamp']))
                if i is None or i >= len(d.P):
                    continue
                w = d.window(i)
                out.append(dict(variant=v, set=r['set'], seq=q, stamp=int(r['stamp']), lab_stored=r['lab'],
                                d_map=r['d_map'], direction=r['direction'], n_views=w['n_views'],
                                max_off=w['max_off'], path_err=abs(w['odo_path'] - w['true_path']), ratio=w['ratio']))
        x = pd.DataFrame(out)
        f = EV / f'windows_{v}.pkl'
        if f.exists():
            old = pd.read_pickle(f)
            x = pd.concat([old[~old['seq'].isin(a.drives)], x], ignore_index=True)
        x.to_pickle(f)
        print(v, len(x), 'bad', int((x['max_off'] > 2).sum()), flush=True)


def cmd_acc(a):
    import lc as L
    import map_null as MN
    import farm_run as FR
    RT = N.RT
    R = N.routes()[a.route]
    st = FR.tails([MN.file_rule(np.load(N.acc_stats_file(R)), window=True)])
    lcm = N.method()
    DM, P, wd = N._map_drive(R)
    lcm.load(wd)
    kxy, kyaw = P[:, :2, 3], RT.yaw(P)
    EV.mkdir(parents=True, exist_ok=True)
    f = EV / f'acc_{a.route}_{a.variant}{a.tag}.pkl'
    rows = [] if not f.exists() else pd.read_pickle(f).to_dict('records')
    done = {(r['seq'], r['stamp']) for r in rows}
    rng = np.random.default_rng(a.seed)
    t0 = time.perf_counter()
    for q in a.drives:
        s = stored(q)
        s = s[s['set'] == SETOF[a.route]]
        stamps = s['stamp'].astype(np.int64).to_numpy()
        if a.only:
            w = pd.read_pickle(EV / f'windows_{a.only}.pkl')
            bad = set(w.loc[(w['seq'] == q) & (w['max_off'] > 2), 'stamp'].astype(np.int64))
            stamps = np.array([t for t in stamps if t in bad], np.int64)
        if a.sample and len(stamps) > a.sample:
            stamps = np.sort(rng.choice(stamps, a.sample, replace=False))
        D = N.FullDrive(q)
        rel = O.rel_of(a.variant, q)
        acc = L.Accum(lcm, N.CachedViews(D, lcm.m.extract), None, rel)
        for t in stamps:
            if (q, int(t)) in done:
                continue
            i = D.pos[int(t)]
            r = acc.query(int(i), D.scan(None, i), D.uid(None, i))
            Tg = D.S.gt_T_map_lidar(int(t))
            row = dict(variant=a.variant, seq=q, stamp=int(t), **RT.eval_row(r, Tg, P, kxy, kyaw, st, 'own'))
            rows.append(row)
        pd.DataFrame(rows).to_pickle(f)
        print(a.route, a.variant, q, len(rows), f'{time.perf_counter() - t0:.0f} s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['windows', 'acc'])
    ap.add_argument('args', nargs='+')
    ap.add_argument('--sample', type=int, default=0)
    ap.add_argument('--seed', type=int, default=20261223)
    ap.add_argument('--only', default='', help='only the queries with a bad window under this variant')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    if a.cmd == 'windows':
        a.variant, a.drives = a.args[0], a.args[1:]
    else:
        a.route, a.variant, a.drives = a.args[0], a.args[1], a.args[2:]
    {'windows': cmd_windows, 'acc': cmd_acc}[a.cmd](a)


if __name__ == '__main__':
    main()
