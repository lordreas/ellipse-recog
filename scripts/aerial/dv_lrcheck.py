"""Identity check of ``dv_lr.py`` on the AMtown01 tune queries (agent "devrun"): the query descriptors, the per-piece
lists and the recall of the stored tune run of the baseline (tag ``full``) against the same stages run through
``dv_lr.py`` (tag ``AMtown01-tune``).

    scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/aerial/dv_lrcheck.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dv_common as DC  # noqa: E402

A = f'{DC.AER}/baselines/lr'
D = f'{DC.DEV}/baselines/lr'
VAR = 'megaloc_black_r24'


def main():
    ma, md = (json.load(open(f'{x}/q/{t}/meta.json')) for x, t in ((A, 'full'), (D, 'AMtown01-tune')))
    print('frames equal:', ma['frames'] == md['frames'], len(md['frames']))
    for k in ('megaloc_black', 'dino_gem_black', 'dino_mean_black'):
        a, d = (np.load(f'{x}/q/{t}/{k}.npy').astype(np.float32) for x, t in ((A, 'full'), (D, 'AMtown01-tune')))
        cos = (a * d).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(d, axis=-1)
        print(f'{k}: equal {np.array_equal(a, d)}, max abs difference {np.abs(a - d).max():.2e}, cosine min '
              f'{cos.min():.6f}')
    neq = nidx = 0
    for p in range(100):
        za, zd = (np.load(f'{x}/lists/{t}/{VAR}/{p:03d}.npz') for x, t in ((A, 'full'), (D, 'AMtown01-tune')))
        for c in ('idx', 'cidx', 'rot', 'crot'):
            nidx += 1
            neq += int(np.array_equal(za[c], zd[c]))
    print(f'list arrays equal: {neq} of {nidx} (idx, cidx, rot, crot of 100 pieces)')
    ra = pd.read_csv(f'{DC.AER}/results/lr-recall-full.csv')
    ra = ra[(ra.variant == VAR) & (ra.km2 == 2460)].set_index('frame')
    rd = pd.read_csv(f'{DC.RES}/lr-recall-AMtown01-tune.csv').set_index('frame')
    for k in (1, 5, 20, 100, 300):
        print(f'r@{k}: stored {int(ra[f"r@{k}"].sum())}, check {int(rd.loc[ra.index, f"r@{k}"].sum())}, '
              f'per query equal {bool((ra[f"r@{k}"] == rd.loc[ra.index, f"r@{k}"]).all())}')


if __name__ == '__main__':
    main()
