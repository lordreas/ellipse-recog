"""M1 of the brief "pieces": the count that the true place reaches (ORACLE: the engine's pooled and final fit started
from the true pose) next to the best count of a wrong group in the stored runs at 25, 100 and 625 km2 (tune).

    env -u PYTHONPATH uv run python scripts/aerial/pc_m1.py --tag h5000_single_b512

Best wrong count of a stored run (per query, from the CSV of scripts/aerial/run.py): the top count if the top group
is not the true group (true_rank != 0), else count_other (best group more than 5 m from the top).
"""
import argparse
import glob

import numpy as np
import pandas as pd

from ellipse_recog.aerial.data import OUT

ap = argparse.ArgumentParser()
ap.add_argument('--tag', default='h5000_single_b512')
a = ap.parse_args()
R = f'{OUT}/results'


def q(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return f'{np.percentile(v, 25):.0f} / {np.median(v):.0f} / {np.percentile(v, 75):.0f} (n={len(v)})'


for st in (0, 3):
    z = np.load(glob.glob(f'{OUT}/pieces_runs/{a.tag}/s{st}/0000.npz')[0])
    fr = z['frame']
    oc = pd.Series(z['oc_count'], index=fr)
    ct = pd.Series(z['count_at_true'], index=fr)
    print(f'--- strip {st} ({"single images" if not st else "strips of 7"}), tune, {len(fr)} queries')
    print(f'ORACLE count of the fit started from the true pose (100 km2 map, 25/50/75 %): {q(oc)}')
    print(f'ORACLE count at the true pose without a fit: {q(ct)}')
    for name, run in [('25 km2 cap 64M', f'aerial-tune-B2.5km-tri-cap64m-s{st}'),
                      ('100 km2 cap 64M', f'aerial-tune-B5km-tri-cap64m-s{st}'),
                      ('625 km2 cap 64M', f'aerial-tune-B12.5km-tri-cap64m-s{st}'),
                      ('625 km2 cap 64M tol 1.5 m', f'aerial-tune-B12.5km-tri-cap64m_h15-s{st}')]:
        d = pd.read_csv(f'{R}/{run}.csv').set_index('frame')
        wrong = np.where(d.true_rank == 0, d.count_other, d.best_count)
        d['wrong'] = wrong
        j = d.join(oc.rename('oc'))
        above = int((j.oc > j.wrong).sum())
        print(f'{name:28s} best wrong count {q(wrong)}; oracle count above it in {above} of {len(j)}; '
              f'found {int(d.found.sum())}, true top {int((d.true_rank == 0).sum())}')
