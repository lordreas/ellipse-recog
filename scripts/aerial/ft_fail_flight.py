"""Failure analysis, flight state (night 2026-11-23): body tilt, turn rate (change of the true heading over +-1 s) and
height above ground of the queries in and not in the pieces agent's list at 625 km2 (diag/ft_fail_*.csv)."""
import numpy as np
import pandas as pd

from ellipse_recog.aerial.data import Frames, Mount

F, M = Frames(), Mount.load()
R = '/home/leonard/git/ellipse-recog/data/work/demos/aerial/diag/'


def head(i):
    Rr, _, _ = F.true_similarity(int(i), M, 80.0)
    return np.arctan2(Rr[1, 0], Rr[0, 0])


for s in ('s0', 's3'):
    d = pd.read_csv(R + f'ft_fail_pc-tune-B12.5km-P5-dir-g512-{s}.csv')
    d['tilt'] = [F.tilt_deg(int(f), M) for f in d.frame]
    d['turn'] = [abs(np.degrees((head(f + 10) - head(f - 10) + np.pi) % (2 * np.pi) - np.pi)) / 2 for f in d.frame]
    d['agl'] = [float(F.agl[int(f)]) for f in d.frame]
    d.to_csv(R + f'ft_fail_flight_{s}.csv', index=False)
    print(s, d.groupby('in_list')[['tilt', 'turn', 'agl']].median().round(2).to_string())
    for col, thr in (('tilt', 5.0), ('turn', 2.0)):
        print(f'  {col} > {thr}: misses {(d[~d.in_list][col] > thr).mean():.2f}, in the list {(d[d.in_list][col] > thr).mean():.2f}')
