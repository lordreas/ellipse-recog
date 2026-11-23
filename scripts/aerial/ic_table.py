"""Image check: markdown tables from the result files of ic_eval.py (counts recomputed from the per-query CSV files).

    env -u PYTHONPATH uv run python scripts/aerial/ic_table.py ic-tune-B5km-single-dir-g512-s0-grad05-mean_z-tail0.001 ...
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

RES = '/home/leonard/git/ellipse-recog/data/work/demos/aerial/results'


def main():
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
