"""Level 2 first, the level-1 vote as the fallback (brief "levels"), combined from the per-query files of a level-2 run
(``lv_eval.py``) and the level-1 run of the same map and queries (``pc_eval.py``): a query that level 2 answers stops
there (its time is the level-2 time); every other query takes the level-1 answer, list and candidates (its time is
the level-2 time plus the level-1 time). Writes results/<out>.csv (columns of pc_eval) and, with ``--hyp``, the list
pc-hyp1000-<out>.npz (level-2 list for the queries answered by level 2, else the level-1 list).

    env -u PYTHONPATH uv run python scripts/aerial/lv_fallback.py --l2 lv-tune-B12.5km-P5-c3t8z-g512-s0 \
        --l1 pc-tune-B12.5km-P5-dircd12k-h25-g8-s0 --out lv-tune-B12.5km-P5-c3t8z-fb-s0 \
        [--hyp2 ... --hyp1 ...]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ellipse_recog.aerial.data import OUT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--l2', required=True)
    ap.add_argument('--l1', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--hyp2', default=None, help='list file of level 2 (pc-hyp1000-...npz)')
    ap.add_argument('--hyp1', default=None, help='list file of level 1')
    a = ap.parse_args()
    if not a.out.startswith('lv-'):
        raise SystemExit('run ids of this work start with lv-')
    d2 = pd.read_csv(f'{OUT}/results/{a.l2}.csv').set_index('frame')
    d1 = pd.read_csv(f'{OUT}/results/{a.l1}.csv').set_index('frame')
    common = d2.index.intersection(d1.index)
    d2, d1 = d2.loc[common], d1.loc[common]
    stop = d2.answered.astype(bool)
    out = d1.copy()
    out.loc[stop] = d2.loc[stop]
    out['run'] = a.out
    out['level2_answered'] = stop
    out['engine_ms'] = d2.engine_ms + np.where(stop, 0.0, d1.engine_ms)
    out['ms_level2'] = d2.engine_ms
    out['ms_level1'] = np.where(stop, 0.0, d1.engine_ms)
    out['candidates_level2'] = d2.candidates
    out['fits_level2'] = d2.fits
    out = out.reset_index()
    out.to_csv(f'{OUT}/results/{a.out}.csv', index=False)
    s = dict(queries=len(out), found=int(out.found.sum()), near=int(out.near.sum()),
             wrong_place=int(out.wrong_place.sum()), answered=int(out.answered.sum()),
             stopped_at_level2=int(stop.sum()), ms_median=float(out.engine_ms.median()),
             ms_median_stopped=float(out.engine_ms[stop.values].median()) if stop.any() else None,
             ms_median_fallback=float(out.engine_ms[~stop.values].median()))
    print(a.out, s)
    if a.hyp2 and a.hyp1:
        h2, h1 = np.load(f'{OUT}/results/{a.hyp2}'), np.load(f'{OUT}/results/{a.hyp1}')
        f2, f1 = list(h2['frame']), list(h1['frame'])
        res = {k: h1[k][[f1.index(f) for f in out.frame]].copy() for k in h1.files if k != 'frame'}
        for i, f in enumerate(out.frame):
            if out.level2_answered[i]:
                j = f2.index(f)
                for k in res:
                    if k in h2.files and h2[k].shape[1:] == res[k].shape[1:]:
                        res[k][i] = h2[k][j]
        np.savez(f'{OUT}/results/pc-hyp1000-{a.out}.npz', frame=np.asarray(out.frame), **res)


if __name__ == '__main__':
    main()
