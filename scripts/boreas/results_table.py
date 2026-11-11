"""Markdown tables for the results document: one or more run directories, test split only by default.

Usage: results_table.py RUN_DIR [RUN_DIR ...] [--split test|validation|all] [--methods m1 m2 ...]
Rows of a method found in several runs come from the last run given.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ellipse_recog.eval import metrics as M
from ellipse_recog.eval.runner import load_results


def pct(v):
    return '–' if v is None or not np.isfinite(v) else f'{100 * v:.0f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', type=Path, nargs='+')
    ap.add_argument('--split', default='test')
    ap.add_argument('--methods', nargs='*')
    ap.add_argument('--sets', nargs='*', default=['A', 'B', 'B2'])
    a = ap.parse_args()
    frames = {}
    for r in a.runs:
        df = load_results(r)
        for m, g in df.groupby('method', sort=False):
            frames[m] = g
    df = pd.concat(frames.values(), ignore_index=True)
    if a.split != 'all':
        df = df[df['split'] == a.split]
    methods = a.methods or list(frames)
    df = df[df['method'].isin(methods)]
    n = {s: int(df[df['set'] == s]['uid'].nunique()) for s in a.sets}
    print(f'Success rate (%) of the returned pose, {a.split} split; n = ' + ', '.join(f'{s} {n[s]}' for s in a.sets) + '.')
    print('Each cell: before ICP / after ICP. 95% block-bootstrap interval for the place level in brackets.\n')
    head = '| method | ' + ' | '.join(f'{s} place | {s} 0.5 m, 5° | {s} 0.25 m, 2°' for s in a.sets) + ' |'
    print(head)
    print('|---|' + '---:|' * (3 * len(a.sets)))
    for m in methods:
        cells = []
        for s in a.sets:
            g = df[(df['method'] == m) & (df['set'] == s) & df['label'].isin(M.IN_MAP)]
            if g.empty:
                cells += ['–'] * 3
                continue
            lo, hi = M.block_bootstrap(g, 'place')
            for L in ('place', '0.5m5d', '0.25m2d'):
                b, c = M.correct(g, L).mean(), (M.correct(g, L, True).mean() if 'te_icp' in g else np.nan)
                cell = f'{pct(b)} / {pct(c)}'
                if L == 'place':
                    cell += f' [{pct(lo)}–{pct(hi)}]'
                cells.append(cell)
        print(f'| {m} | ' + ' | '.join(cells) + ' |')
    print('\nMedian error of place-level successes before ICP, median back-end / total time, wrong answers:\n')
    print('| method | ' + ' | '.join(f'{s} median error' for s in a.sets) + ' | back-end s | total s | wrong answers |')
    print('|---|' + '---:|' * (len(a.sets) + 3))
    for m in methods:
        g = df[df['method'] == m]
        if g.empty:
            continue
        errs = []
        for s in a.sets:
            gs = g[g['set'] == s]
            ok = M.correct(gs, 'place')
            te, re = M.errors(gs, False)
            errs.append(f'{np.median(te[ok]):.2f} m, {np.median(re[ok]):.2f}°' if ok.any() else '–')
        wrong = int(((g['status'] == 'ok') & ~M.correct(g, 'place')).sum())
        be = pd.to_numeric(g.get('backend_s', g['total_s']), errors='coerce').median()
        print(f"| {m} | " + ' | '.join(errs) + f" | {be:.3f} | {g['total_s'].median():.3f} | {wrong} of {int((g['status'] == 'ok').sum())} answered |")


if __name__ == '__main__':
    main()
