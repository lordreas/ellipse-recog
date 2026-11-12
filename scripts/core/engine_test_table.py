"""Per-set table of standard-runner runs, with the evaluator's own criteria (``ellipse_recog.eval.metrics``).

Per method and set: in-map queries n, found at place level and at (0.25 m, 2 deg), before / after the common
ICP (share of in-map queries, top-1 answer), answered, wrong answers (answered in-map queries that are not
correct at place level) and not-in-map queries answered (label ``absent``, an estimate returned).

    env -u PYTHONPATH uv run python scripts/core/engine_test_table.py data/work/runs/vote-test-{ab,c,de} \
        data/work/runs/engine-tri-test-{ab,c,de} --split test
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ellipse_recog.eval import metrics as M
from ellipse_recog.eval.runner import load_results


def table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (method, s), g in df.groupby(['method', 'set'], sort=True):
        inmap = g[g['label'].isin(M.IN_MAP)]
        absent = g[~g['label'].isin(M.IN_MAP)]
        answered = (inmap['status'] == 'ok').to_numpy()
        place = M.correct(inmap, 'place')
        rows.append(dict(method=method, set=s, n=len(inmap),
                         place=place.mean() if len(inmap) else np.nan,
                         place_icp=M.correct(inmap, 'place', True).mean() if len(inmap) else np.nan,
                         fine=M.correct(inmap, '0.25m2d').mean() if len(inmap) else np.nan,
                         fine_icp=M.correct(inmap, '0.25m2d', True).mean() if len(inmap) else np.nan,
                         answered=int(answered.sum()), wrong=int((answered & ~place).sum()),
                         absent_n=len(absent), absent_answered=int((absent['status'] == 'ok').sum()),
                         backend_ms=1e3 * float(g['backend_s'].median())))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', type=Path, nargs='+')
    ap.add_argument('--split', default='test')
    a = ap.parse_args()
    df = pd.concat([load_results(r) for r in a.runs], ignore_index=True)
    df = df.drop_duplicates(['method', 'uid'], keep='last')
    if a.split != 'all':
        df = df[df['split'] == a.split]
    t = table(df)
    print('| method | set | n in map | place % (ICP) | 0.25 m, 2 deg % (ICP) | answered | wrong | not-in-map answered | back-end ms (under load) |')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|')
    for r in t.itertuples():
        f = (lambda v: '–' if not np.isfinite(v) else f'{100 * v:.1f}')
        print(f'| {r.method} | {r.set} | {r.n} | {f(r.place)} ({f(r.place_icp)}) | {f(r.fine)} ({f(r.fine_icp)}) | '
              f'{r.answered} | {r.wrong} | {r.absent_answered} / {r.absent_n} | {r.backend_ms:.0f} |')
    for m, g in t.groupby('method'):
        print(f'{m}: answered {g.answered.sum()}, wrong {g.wrong.sum()}, not-in-map answered '
              f'{g.absent_answered.sum()} / {g.absent_n.sum()}')


if __name__ == '__main__':
    main()
