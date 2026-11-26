"""F2c: agreement of two scans (docs/lidar_seq.md, declared setting) on top of a single-scan variant (agent "fwopp",
docs/lidar_fw_opposite.md).

A tuning scan that the single-scan variant refuses is answered with its first hypothesis if the first hypothesis of a
partner scan, moved by the wheel odometry between the two scans, agrees with it within 2 m + 2% of the distance and
5 deg (planar pose x, y, yaw; ``limits/scanpair.agree``). Partner: the latest EARLIER tuning scan of the same drive at
least 200 m away by the odometry (at most 300 m; causal). Only tuning scans are partners (the other scans of the drive
are held out), so a scan in the first 200 m of a stretch has no partner. The odometry poses are those of
docs/lidar_seq.md (``ls/ls-odo-fw.csv``: wheel pulses and the gyro yaw rate, no truth). Control: the same rule on the
not-in-map control lists with the same partners; every acceptance there is false.

Input: a per-scan table with ``uid``, ``acc`` (class of the single-scan answer: found / near / wrong / none),
``hyp_x, hyp_y, hyp_yaw, hyp_cls`` (first hypothesis and its ORACLE class), and optionally ``ctl_acc`` (control
answer: wrong / none) and ``ctl_x, ctl_y, ctl_yaw`` (first hypothesis of the control list).

    env -u PYTHONPATH uv run python scripts/limits/fo_twoscan.py --variant ref
    env -u PYTHONPATH uv run python scripts/limits/fo_twoscan.py --variant check --table <fo-f2b csv>
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fo_lib as L  # noqa: E402

D_M, EXTRA_M, TOL_M, TOL_REL, TOL_DEG = 200.0, 100.0, 2.0, 0.02, 5.0


def ref_table():
    """The reference with the object check: its answer class and its first group (stored run, decision order)."""
    import pandas as pd
    t = L.tune_table()
    Q = {q['uid']: q for q in L.queries('tune')}
    rows = []
    for r in t.itertuples():
        z = np.load(L.STORED_RUN / 'debug' / L.OBJ / f'{r.uid}.npz')
        row = dict(uid=r.uid, acc=r.obj)
        if 'group_t' in z.files and len(z['group_t']):
            g = z['group_t_cm'][0].astype(np.float64) / 100.0          # cm, int64 (group_t is float16)
            yaw = float(z['group_yaw'][0])
            T = Q[r.uid]['T']
            te = float(np.linalg.norm(g - T[:3, 3]))
            ye = abs(math.degrees((yaw - math.atan2(T[1, 0], T[0, 0]) + math.pi) % (2 * math.pi) - math.pi))
            row.update(hyp_x=g[0], hyp_y=g[1], hyp_yaw=yaw,
                       hyp_cls='found' if te <= 2 and ye <= 5 else ('wrong' if te > 15 else 'near'))
        rows.append(row)
    return pd.DataFrame(rows)


def gse_odometry():
    """Wheel odometry poses (x, y, yaw) of the Glen Shields set E scans (the calibration and the rule of
    scripts/limits/ls_odo.py: pulses per metre of the freeway map drive, the gyro of the drive; no truth)."""
    import json
    import pandas as pd
    from ellipse_recog.boreas.paths import boreas_root
    from ellipse_recog.limits import odometry as O
    cal = json.loads((L.work_root() / 'demos' / 'limits' / 'ls' / 'ls-odo-calib.json').read_text())
    q = pd.read_csv(L.work_root() / 'runs' / 'lv-ho-gs-test' / 'queries.csv')
    q = q[q.set == 'E']
    root = boreas_root()
    rows = []
    for seq, g in q.groupby('sequence'):
        dr = O.read_drive(root / seq)
        lever, yoff = O.mounting(root / seq / 'calib', root / 'boreas-2025-07-18-16-24' / 'calib')
        t, x, y, psi = O.dead_reckon(dr['t_dmi'], dr['pulses'], cal['pulses_per_m'], dr['t_gyro'],
                                     cal['yaw_sign'] * dr['yaw_rate'])
        P = O.sensor_poses(g['camera_stamp'].to_numpy() / 1e6, t, x, y, psi, lever, yoff)
        rows.append(pd.DataFrame(dict(uid=g.uid.to_numpy(), sequence=seq, lidar_stamp=g.lidar_stamp.to_numpy(),
                                      x=P[:, 0], y=P[:, 1], yaw=P[:, 2])))
    return pd.concat(rows, ignore_index=True)


def main():
    import pandas as pd
    from ellipse_recog.limits import scanpair as SP
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', default='ref')
    ap.add_argument('--table', default='')
    ap.add_argument('--acc-col', default='union_all')
    ap.add_argument('--ctl-col', default='ctl_all')
    ap.add_argument('--guard', default='', choices=['', 'same', 'gse'], help='a guard set (table of fo_check_eval)')
    a = ap.parse_args()
    if a.guard:
        v = pd.read_csv(a.table).rename(columns={'union': 'acc', 'chk_x': 'hyp_x', 'chk_y': 'hyp_y', 'chk_yaw': 'hyp_yaw',
                                                 'chk_cls_first': 'hyp_cls'})
        if a.guard == 'same':
            t = L.same_table()[['uid', 'sequence', 'lidar_stamp', 's']]
            odo = pd.read_csv(L.work_root() / 'demos' / 'limits' / 'ls' / 'ls-odo-fw.csv').set_index('uid')
        else:
            go = gse_odometry()
            t = go[['uid', 'sequence', 'lidar_stamp']]
            odo = go.set_index('uid')
        v = t.merge(v, on='uid', how='inner')
        v['hyp_cls'] = v.hyp_cls.fillna('none')
        a.variant = f'{a.variant}-{a.guard}'
    else:
        t = L.tune_table()
        if a.variant == 'ref':
            v = ref_table()
        else:
            v = pd.read_csv(a.table)
            v = v.rename(columns={a.acc_col: 'acc', 'chk_x': 'hyp_x', 'chk_y': 'hyp_y', 'chk_yaw': 'hyp_yaw',
                                  'chk_cls_first': 'hyp_cls', a.ctl_col: 'ctl_acc'})
        v = t[['uid', 'sequence', 'lidar_stamp', 's']].merge(v, on='uid', how='left')
        odo = pd.read_csv(L.work_root() / 'demos' / 'limits' / 'ls' / 'ls-odo-fw.csv').set_index('uid')
    P = odo.loc[v.uid, ['x', 'y', 'yaw']].to_numpy()
    part = np.full(len(v), -1, np.int64)
    for _, g in v.groupby('sequence'):                     # partners within one drive
        idx = g.index.to_numpy()
        p = SP.partners(g.lidar_stamp.to_numpy(), P[idx, :2], D_M, EXTRA_M, 'past')
        part[idx[p >= 0]] = idx[p[p >= 0]]
    hyp = v[['hyp_x', 'hyp_y', 'hyp_yaw']].to_numpy(np.float64)
    has_ctl = {'ctl_x', 'ctl_y', 'ctl_yaw'} <= set(v.columns)
    hc = v[['ctl_x', 'ctl_y', 'ctl_yaw']].to_numpy(np.float64) if has_ctl else None
    new = np.array(['none'] * len(v), dtype=object)
    agree = np.zeros(len(v), bool)
    ctl_new = np.zeros(len(v), bool)
    for i in np.flatnonzero(part >= 0):
        j = part[i]
        phi, d = SP.motion(P[j], P[i])                      # motion of scan i in the frame of partner j (odometry)
        agree[i] = SP.agree(hyp[j], hyp[i], phi, d, TOL_M, TOL_REL, TOL_DEG)
        if v.acc[i] == 'none' and agree[i]:
            new[i] = v.hyp_cls[i]
        if has_ctl and str(v.get('ctl_acc', pd.Series(['none'] * len(v)))[i]) == 'none':
            ctl_new[i] = SP.agree(hc[j], hc[i], phi, d, TOL_M, TOL_REL, TOL_DEG)
    v['partner'] = part
    v['agree'] = agree.astype(int)
    v['new'] = new
    v['after'] = np.where(new != 'none', new, v.acc)
    v['ctl_new'] = ctl_new.astype(int)
    out = L.TABLES / f'fo-f2c-{a.variant}.csv'
    v.to_csv(out, index=False)
    b, c = v.acc.value_counts(), v['after'].value_counts()
    nn = pd.Series(new).value_counts()
    print(f'{a.variant}: scans with a partner {int((part >= 0).sum())} of {len(v)}')
    print(f"before: found {b.get('found', 0)} near {b.get('near', 0)} wrong {b.get('wrong', 0)} none {b.get('none', 0)}")
    print(f"after:  found {c.get('found', 0)} near {c.get('near', 0)} wrong {c.get('wrong', 0)} none {c.get('none', 0)}")
    print(f"new: found {nn.get('found', 0)} near {nn.get('near', 0)} wrong {nn.get('wrong', 0)}; control acceptances "
          f"{int(ctl_new.sum()) if has_ctl else 'n/a'}")
    print(f'-> {out}')


if __name__ == '__main__':
    main()
