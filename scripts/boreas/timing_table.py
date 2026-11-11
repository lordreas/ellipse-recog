"""Timing table for the results document: per method and per outcome of the query.

Usage: timing_table.py RUN_DIR [RUN_DIR ...] [--split test|validation|all] [--methods m1 m2 ...] [--sets ...]

Outcomes: answer at the right place / answer at a wrong place / in map without answer /
not in map without answer / not in map with answer. Columns: front-end time (landmarks or network
descriptors; for cached landmarks this is the time recorded when the cache was written), back-end
time (everything after the front-end, without the common ICP) as median, 99th percentile and maximum.
Runs that shared the machine with other jobs give inflated times; the table says nothing about that,
so name the conditions next to it.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ellipse_recog.eval import metrics as M
from ellipse_recog.eval.runner import load_results

OUTCOMES = ['right place', 'wrong place', 'in map, no answer', 'not in map, no answer', 'not in map, answer']


def outcome(df: pd.DataFrame) -> np.ndarray:
    in_map = df['label'].isin(M.IN_MAP).to_numpy()
    answered = (df['status'] == 'ok').to_numpy()
    right = M.correct(df, 'place')
    return np.select([in_map & right, in_map & answered, in_map, ~answered], OUTCOMES[:4], OUTCOMES[4])


def ms(v) -> str:
    return '–' if not np.isfinite(v) else (f'{1000 * v:.0f}' if v >= 0.01 else f'{1000 * v:.1f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', type=Path, nargs='+')
    ap.add_argument('--split', default='test')
    ap.add_argument('--methods', nargs='*')
    ap.add_argument('--sets', nargs='*')
    a = ap.parse_args()
    df = pd.concat([load_results(r) for r in a.runs], ignore_index=True).drop_duplicates(['method', 'uid'], keep='last')
    if a.split != 'all':
        df = df[df['split'] == a.split]
    if a.sets:
        df = df[df['set'].isin(a.sets)]
    methods = a.methods or list(dict.fromkeys(df['method']))
    print('Time per query in milliseconds. Back-end: median / 99th percentile / maximum.\n')
    print('| method | outcome | queries | front-end, median | back-end | ICP, median |')
    print('|---|---|---:|---:|---:|---:|')
    for m in methods:
        g = df[df['method'] == m]
        if g.empty:
            continue
        out = outcome(g)
        for o in OUTCOMES:
            h = g[out == o]
            if h.empty:
                continue
            front = pd.to_numeric(h.get('t_frontend_s', pd.Series(np.nan, index=h.index)), errors='coerce')
            b = h['backend_s'].to_numpy(float)
            icp = pd.to_numeric(h.get('refine_s', pd.Series(np.nan, index=h.index)), errors='coerce')
            print(f'| {m} | {o} | {len(h)} | {ms(np.nanmedian(front)) if front.notna().any() else "–"} | '
                  f'{ms(np.median(b))} / {ms(np.percentile(b, 99))} / {ms(b.max())} | '
                  f'{ms(np.nanmedian(icp)) if icp.notna().any() else "–"} |')


if __name__ == '__main__':
    main()
