"""ORACLE diagnosis, post hoc (agent "devrun", docs/aerial_dev.md): is the low found-again share of a flight a
matter of scale (relief: the measured height above ground sets one scale for the whole image)?

Per query, the triple corners (``harris05_d5k_ow4``) at the true pose: (a) the found-again share (3 m) by the distance
of the corner from the nadir point (rings of 20 m); (b) the share when the query is scaled by a factor f about the
nadir point (f = 0.80 ... 1.25), the best factor per query. A scale that is right near the nadir point and wrong at
the edges shows as a share that falls with the distance at f = 1 and as a best factor away from 1.

    scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/aerial/dv_relief.py AMtown01-tune AMtown02 AMvalley01
Output: data/work/demos/aerial_dev/results/dv-<seq>-relief.csv (one row per query) and printed tables.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dv_common as DC  # noqa: E402

VAR = {'type': 'det', 'det': 'harris05_d5k_ow4', 'zoom': 19}
FACTORS = np.round(np.arange(0.80, 1.2501, 0.025), 3)
RINGS = [0, 20, 40, 60, 80, 100, 140, 1e9]


def main():
    x = np.load(f'{DC.AER}/pieces/landmarks_big_d_harris05_d5k_z19_h24800.npy')
    for name in sys.argv[1:]:
        seq = DC.make_seq(name)
        fl = seq.flight_xy()
        lo, hi = fl.min(0) - 2000, fl.max(0) + 2000
        tree = cKDTree(x[(x[:, 0] > lo[0]) & (x[:, 0] < hi[0]) & (x[:, 1] > lo[1]) & (x[:, 1] < hi[1])])
        rows, ring_hit, ring_n = [], np.zeros(len(RINGS) - 1), np.zeros(len(RINGS) - 1)
        for f in seq.frames:
            q, _, _ = seq.points(int(f), VAR)
            q = np.asarray(q, np.float64).reshape(-1, 2)
            if not len(q):
                continue
            R, t, s = seq.truth(int(f), DC.HEIGHT)                       # ORACLE
            qm = s * q                                                  # metres at the measured height
            r = np.hypot(*qm.T)
            hit = np.isfinite(tree.query(qm @ R.T + t, distance_upper_bound=3.0)[0])
            k = np.digitize(r, RINGS) - 1
            np.add.at(ring_hit, k, hit)
            np.add.at(ring_n, k, 1)
            sh = [float(np.isfinite(tree.query(fac * qm @ R.T + t, distance_upper_bound=3.0)[0]).mean())
                  for fac in FACTORS]
            j = int(np.argmax(sh))
            rows.append(dict(frame=int(f), agl=seq.agl(int(f)), n=len(q), share_1=float(hit.mean()),
                             best_factor=float(FACTORS[j]), share_best=sh[j], r_max=float(r.max())))
        df = pd.DataFrame(rows)
        df.to_csv(f'{DC.RES}/dv-{name}-relief.csv', index=False)
        print(f'\n{name}: {len(df)} queries; share at f = 1: {df.share_1.mean():.3f}; at the best factor per query: '
              f'{df.share_best.mean():.3f}; best factor median {df.best_factor.median():.3f}, |f - 1| >= 0.05 in '
              f'{int((abs(df.best_factor - 1) >= 0.05).sum())} queries')
        print('  share by distance from the nadir point (m): ' + ', '.join(
            f'{RINGS[i]:.0f}-{RINGS[i + 1]:.0f}: {ring_hit[i] / max(ring_n[i], 1):.2f} ({int(ring_n[i])})'
            for i in range(len(RINGS) - 1)).replace('-1000000000', '+'))
        df['band'] = pd.cut(df.agl, [0, 60, 90, 120, 150, 1e9], right=False)
        print(df.groupby('band', observed=True).agg(queries=('frame', 'size'), share_1=('share_1', 'mean'),
                                                     share_best=('share_best', 'mean'),
                                                     best_factor=('best_factor', 'median')).round(3).to_string())


if __name__ == '__main__':
    main()
