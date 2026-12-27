"""Accumulated query of the short road with the odometry of odo_k.py (first guess of repair A times k).

The query is rt_night.py acc (the same map, map statistics with the object count final_f/rt_stats, Accum, decision
of the final design with two and three tests); only the odometry file differs. k = 1 reads the stored repair-A
file (odo_fix/A).

  rt_k.py --k K        -> OUT/rt_k/k<K>/<drive>.jsonl for the nine short-road drives
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts' / 'acc_rule'))
import odo_k as OK  # noqa: E402  (imports rt_night, lc)

N, L = OK.N, OK.L
RT, FR = N.RT, N.FR
W = Path('/home/leonard/git/ellipse-recog/data/work/demos')


def main():
    import map_null as MN
    ap = argparse.ArgumentParser()
    ap.add_argument('--k', type=float, required=True)
    a = ap.parse_args()
    R = N.routes()['short']
    z = MN.file_rule(np.load(W / 'final_f' / 'rt_stats' / 'rt_short_map_f3_accrw.npz'), window=True)
    st = FR.tails([z], third=True)
    st2 = FR.tails([z], third=False)
    lcm = N.method()
    DM, P, wd = N._map_drive(R)
    lcm.load(wd)
    kxy, kyaw = P[:, :2, 3], RT.yaw(P)
    od = OK.OUT / 'rt_k' / f'k{a.k:g}'
    od.mkdir(parents=True, exist_ok=True)
    for q in OK.SHORT:
        out = od / f'{q}.jsonl'
        if out.exists():
            continue
        f = N.odo_file(q, 'A') if a.k == 1 else OK.OUT / 'odo' / f'k{a.k:g}' / f'rel_{q}.npy'
        if not f.exists():
            print('no odometry', f, flush=True)
            continue
        rel = np.load(f)
        D = N.FullDrive(q)
        sel = [D.pos[int(t)] for t in RT.selection(q, RT.Q_STEP) if int(t) in D.pos and D.pos[int(t)] < len(rel)]
        acc = L.Accum(lcm, N.CachedViews(D, lcm.m.extract), None, rel)
        rows = []
        t0 = time.perf_counter()
        for i in sel:
            r = acc.query(int(i), D.scan(None, i), D.uid(None, i))
            Tg = D.S.gt_T_map_lidar(int(D.stamps[i]))       # evaluation only
            e3 = RT.eval_row(dict(r), Tg, P, kxy, kyaw, st, 'own')
            e2 = RT.eval_row(dict(r), Tg, P, kxy, kyaw, st2, 'own')
            rows.append(dict(seq=q, i=int(i), stamp=int(D.stamps[i]), n_lm=r.get('n_lm'), views=r.get('views'),
                             s=e3['count'], g=e3['lead'], S=e3['S'], G=e3['G'], F=e3['F'], te=e3.get('te'),
                             re=e3.get('re'), d_map=e3['d_map'], direction=e3['direction'], label3=e3['label'],
                             label2=e2['label']))
        tmp = out.with_suffix('.tmp')
        tmp.write_text(''.join(json.dumps(x, default=float) + '\n' for x in rows))
        tmp.replace(out)
        print(f'k {a.k:g} {q}: {len(rows)} queries, {time.perf_counter() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
