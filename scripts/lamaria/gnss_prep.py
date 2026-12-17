"""GNSS fixes of the Aria glasses as input of the OKVIS2-X GPS back-end (docs/lamaria_gnssokvis.md). No truth is read.

  gnss_prep.py <sequence> [...]        (Python with pyproj: data/work/envs/aria/bin/python)

Input: data/work/demos/lamaria_gnss/<seq>/gps.csv (1 Hz; device time t_ns, lat, lon, alt, accuracy, speed).
Conversion: WGS84 (EPSG 4979, ellipsoidal height) -> LV95 (EPSG 2056, ellipsoidal height kept) minus the fixed offset
OFF of the LaMAria truth frame. This is a datum conversion, not a use of the truth: the poses of OKVIS in the GNSS
frame can then be compared with the truth without any alignment.
Filter (in this order; the first failed test is the reason):
  nonfinite  lat, lon, alt or accuracy not finite, or lat = 0;
  accuracy   reported horizontal accuracy above ACC_MAX m (or not positive);
  jump       horizontal step to the last accepted fix above (v + V_ADD) dt + K_ACC (acc_prev + acc), where v is the larger
             reported speed of the two fixes (V_NAN if not finite), or vertical step above VZ dt + K_ACC_Z (acc_prev +
             acc). After N_RESET rejections in a row the fix is accepted (restart of the test from it).
Output data/work/demos/lamaria_gnssokvis/gnss/<seq>/:
  fixes.csv        all rows: t_ns, E, N, H (truth frame), accuracy, speed, kept, reason;
  G1/data.csv      kept fixes, format of the OKVIS "cartesian" reader: t_ns, x, y, z, sigma_x, sigma_y, sigma_z;
                   sigma = accuracy horizontally, V_FAC * accuracy vertically (the vertical accuracy column is 0);
  G2/data.csv      same fixes, fixed sigma SIG_H horizontally, SIG_V vertically.
Each data.csv ends with one copy of the last fix at time + 1e6 s: the reader stops the whole run when the GPS file
ends, and a fix later than every image is never used by the estimator (measurements are used only once a newer frame
exists).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

MAIN = Path('/home/leonard/git/ellipse-recog')
SRC = MAIN / 'data' / 'work' / 'demos' / 'lamaria_gnss'
OUT = MAIN / 'data' / 'work' / 'demos' / 'lamaria_gnssokvis' / 'gnss'
OFF = np.array([2683594.413, 1247727.747, 417.31])   # truth frame = LV95 - OFF (docs/lamaria_slam.md, gnss_eval.py)

ACC_MAX = 20.0
V_ADD, V_NAN, K_ACC = 2.0, 3.0, 2.0
VZ, K_ACC_Z = 1.0, 3.0
N_RESET = 5
V_FAC = 1.5
SIG_H, SIG_V = 6.0, 10.0


def prep(seq: str) -> dict:
    d = pd.read_csv(SRC / seq / 'gps.csv')
    tr = Transformer.from_crs(4979, 2056, always_xy=True)
    E, N, H = tr.transform(d.lon.to_numpy(float), d.lat.to_numpy(float), d.alt.to_numpy(float))
    P = np.c_[E, N, H] - OFF
    acc = d.accuracy.to_numpy(float)
    spd = d.speed.to_numpy(float)
    t = d.t_ns.to_numpy(np.int64)
    reason = np.array([''] * len(d), dtype=object)
    fin = np.isfinite(P).all(1) & np.isfinite(acc) & (d.lat.to_numpy(float) != 0)
    reason[~fin] = 'nonfinite'
    bad_acc = fin & ~((acc > 0) & (acc <= ACC_MAX))
    reason[bad_acc] = 'accuracy'
    last, nrej = None, 0
    for i in range(len(d)):
        if reason[i]:
            continue
        if last is not None:
            dt = (t[i] - t[last]) * 1e-9
            v = np.nanmax([spd[i], spd[last]]) if np.isfinite([spd[i], spd[last]]).any() else V_NAN
            dh = np.linalg.norm(P[i, :2] - P[last, :2])
            dz = abs(P[i, 2] - P[last, 2])
            if (dh > (v + V_ADD) * dt + K_ACC * (acc[i] + acc[last]) or dz > VZ * dt + K_ACC_Z * (acc[i] + acc[last])) \
                    and nrej < N_RESET:
                reason[i] = 'jump'
                nrej += 1
                continue
        last, nrej = i, 0
    kept = reason == ''
    o = OUT / seq
    for g in ('G1', 'G2'):
        (o / g).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(t_ns=t, E=P[:, 0], N=P[:, 1], H=P[:, 2], accuracy=acc, speed=spd, kept=kept.astype(int),
                      reason=reason)).to_csv(o / 'fixes.csv', index=False, float_format='%.4f')
    k = np.flatnonzero(kept)
    for g in ('G1', 'G2'):
        if g == 'G1':
            sh, sv = acc[k], V_FAC * acc[k]
        else:
            sh, sv = np.full(len(k), SIG_H), np.full(len(k), SIG_V)
        rows = [f'{t[i]},{P[i, 0]:.4f},{P[i, 1]:.4f},{P[i, 2]:.4f},{a:.3f},{a:.3f},{b:.3f}' for i, a, b in zip(k, sh, sv)]
        i = k[-1]
        rows.append(f'{t[i] + 10**15},{P[i, 0]:.4f},{P[i, 1]:.4f},{P[i, 2]:.4f},{sh[-1]:.3f},{sh[-1]:.3f},{sv[-1]:.3f}')
        (o / g / 'data.csv').write_text('#timestamp [ns],x,y,z,sigma_x,sigma_y,sigma_z\n' + '\n'.join(rows) + '\n')
    r = dict(seq=seq, n=len(d), kept=int(kept.sum()), nonfinite=int((reason == 'nonfinite').sum()),
             accuracy=int((reason == 'accuracy').sum()), jump=int((reason == 'jump').sum()))
    r['removed_pct'] = 100.0 * (1 - r['kept'] / r['n'])
    return r


def main():
    rs = [prep(s) for s in sys.argv[1:]]
    df = pd.DataFrame(rs)
    print(df.to_string(index=False, float_format=lambda x: f'{x:.1f}'))
    df.to_csv(OUT / 'filter_summary.csv', index=False, float_format='%.2f')


if __name__ == '__main__':
    main()
