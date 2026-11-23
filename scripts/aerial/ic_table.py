"""Image check: markdown tables from the result files of ic_eval.py (counts recomputed from the per-query CSV files).

    env -u PYTHONPATH uv run python scripts/aerial/ic_table.py ic-tune-B5km-single-dir-g512-s0-grad05-mean_z-tail0.001 ...
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ic_eval as E  # noqa: E402

RES = '/home/leonard/git/ellipse-recog/data/work/demos/aerial/results'


def tail_table(names):
    """The wrong-score tail of each run (all queries, N = 100): how it moves with the map size."""
    print('| Run | Wrong hypotheses | 99th percentile u | Mean excess beta | 99.9th percentile | Largest | '
          'Threshold this run would fit (1e-3, N = 100) | Wrong hypotheses above 5.057 / 4.813 |')
    print('|---|---|---|---|---|---|---|---|')
    for nm in names:
        js = json.load(open(f'{RES}/{nm}.json'))
        x = js['N']['100']
        w, f = x['wrong_scores'], x['tail_fit_all']
        d = E.load(os.path.basename(js['scores']))
        s = E.score_of(d, 'mean', 'z')[d['is_wrong']]
        print(f"| {nm} | {w['n']} | {w['q99']:.2f} | {f['beta']:.3f} | {w['q999']:.2f} | {w['max']:.2f} | "
              f"{x['thr_all']:.2f} | {int((s > 5.057).sum())} / {int((s > 4.813).sum())} |")


def main():
    if sys.argv[1] == '--tail':
        return tail_table(sys.argv[2:])
    names = sys.argv[1:]
    print('| Run | N | Geometry found (true first) | True in N | True above best wrong | Min true / max wrong score '
          '| Found even + odd = sum | Near | Wrong place | Not in map accepted | Thresholds (even / odd rows) |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    for nm in names:
        js = json.load(open(f'{RES}/{nm}.json'))
        g = js['geometry']
        for N in sorted(js['N'], key=int):
            df = pd.read_csv(f'{RES}/{nm}-n{N}.csv')
            t = df[df.true_in_N]
            above = int((t.true_score > t.wrong_score.fillna(-np.inf)).sum())
            fe, fo = int(df.found[df.half == 'even'].sum()), int(df.found[df.half == 'odd'].sum())
            te = df.thr[df.half == 'even'].iloc[0]
            to = df.thr[df.half == 'odd'].iloc[0]
            print(f"| {nm} | {N} | {g['found']} ({g['true_first']}) | {len(t)} | {above} | "
                  f"{t.true_score.min():.2f} / {df.wrong_score.max():.2f} | {fe} + {fo} = {fe + fo} | {int(df.near.sum())} | "
                  f"{int(df.wrong_place.sum())} | {int(df.nim_accepted.sum())} | {te:.2f} / {to:.2f} |")


if __name__ == '__main__':
    main()
