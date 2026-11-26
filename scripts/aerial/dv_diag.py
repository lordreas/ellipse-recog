"""ORACLE diagnosis of a development flight (agent "devrun", docs/aerial_dev.md): how many query corners the map
holds at the true pose. Per query: the share of the query corners with a map corner within 3 m at the true pose
(``core.diagnose.found_again``, as ``scripts/aerial/diag.py``), and the chance level (``core.diagnose.chance_level``:
the query turned by a random angle with its centroid on a random map corner, 100 samples) on the map corners within
2 km of the flight's cameras. Both corner sets: the triple corners (map ``big_d_harris05_d5k_z19``, query
``harris05_d5k_ow4``; the published AMtown01 tune value is 0.48 at chance 0.15) and the dense count corners (map count
set ``harris05_d12k_ow4``, query ``harris05_d12k_ow4``). The same code on ``AMtown01-tune`` gives the reference.

    scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/aerial/dv_diag.py AMtown02 AMvalley01 AMtown01-tune
Output: data/work/demos/aerial_dev/results/dv-<seq>-corners.csv (one row per query) and a summary line per set.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dv_common as DC  # noqa: E402

from ellipse_recog.core.diagnose import chance_level, found_again  # noqa: E402
from ellipse_recog.core.types import LandmarkSet  # noqa: E402

SETS = {'d5k': (f'{DC.AER}/pieces/landmarks_big_d_harris05_d5k_z19_h24800.npy',
                {'type': 'det', 'det': 'harris05_d5k_ow4', 'zoom': 19}),
        'd12k': (f'{DC.AER}/cache/g2/countset_harris05_d12k_ow4_h24800.npz',
                 {'type': 'det', 'det': 'harris05_d12k_ow4', 'zoom': 19})}
RADIUS, WINDOW = 3.0, 2000.0


def map_points(path):
    return np.load(path) if path.endswith('.npy') else np.load(path)['x']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('seqs', nargs='+')
    ap.add_argument('--samples', type=int, default=100)
    a = ap.parse_args()
    maps = {k: map_points(p) for k, (p, _) in SETS.items()}
    for name in a.seqs:
        seq = DC.make_seq(name)
        fl = seq.flight_xy()
        lo, hi = fl.min(0) - WINDOW, fl.max(0) + WINDOW
        rows = {int(f): dict(frame=int(f), agl=seq.agl(f)) for f in seq.frames}
        for k, (_, var) in SETS.items():
            x = maps[k]
            x = x[(x[:, 0] > lo[0]) & (x[:, 0] < hi[0]) & (x[:, 1] > lo[1]) & (x[:, 1] < hi[1])]
            mp = LandmarkSet(x)
            tree = cKDTree(x)
            for f in seq.frames:
                q, _, _ = seq.points(int(f), var)
                q = np.asarray(q, np.float64).reshape(-1, 2)
                R, t, s = seq.truth(int(f), DC.HEIGHT)          # ORACLE
                r = rows[int(f)]
                r[f'n_{k}'] = len(q)
                if not len(q):
                    continue
                fa = found_again(LandmarkSet(q), mp, R, t, s, radius=RADIUS, tree=tree)
                ch = chance_level(LandmarkSet(q * s), mp, radius=RADIUS, samples=a.samples, seed=int(f))
                r[f'share_{k}'] = fa['share']
                r[f'chance_{k}'] = ch['mean']
            df = pd.DataFrame(rows.values())
            ok = df[f'n_{k}'] > 0
            print(f'{name} {k}: {len(df)} queries, corners per query median {df[f"n_{k}"].median():.0f}, map '
                  f'{len(x)} corners within 2 km; found again mean {df.loc[ok, f"share_{k}"].mean():.3f} (median '
                  f'{df.loc[ok, f"share_{k}"].median():.3f}), chance mean {df.loc[ok, f"chance_{k}"].mean():.3f}',
                  flush=True)
        df = pd.DataFrame(rows.values())
        df.to_csv(f'{DC.RES}/dv-{name}-corners.csv', index=False)


if __name__ == '__main__':
    main()
