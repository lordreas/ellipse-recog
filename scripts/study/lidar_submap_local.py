"""Local term of the bound (engine option ``nfa_local``, lead's commit 0795c2c) on the submap rows of Glen Shields
validation that gave wrong answers (docs/scale_submap.md, section "Local term of the bound (variant)").

Without the term: the stored runs of section 2 (same queries, same engine path). With the term: runs
``scale-s-x-local-q`` (scan map) and ``scale-s-x-local-m`` (window maps), driver option ``--extra nfa_local=true``.
Per row (query, map): found (in-map), wrong answers (near and wrong place, all sets), not-in-map queries answered;
per wrong answer of either run: count, n, count_far, shift_max, log10 NFA without and with the term.

  env -u PYTHONPATH uv run python scripts/study/lidar_submap_local.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.boreas.paths import work_root  # noqa: E402
from ellipse_recog.eval.runner import load_results  # noqa: E402

WITHOUT = ['scale-s-val-scan-scan', 'scale-s-x-q5s0o-scan', 'scale-s-x-qA1-scan', 'scale-s-x-qA2-scan',
           'scale-s-x-scan-m20o', 'scale-s-x-m20o1', 'scale-s-x-m20o-q40s4', 'scale-s-x-m40o', 'scale-s-x-m40o4']
WITH = ['scale-s-x-local-q', 'scale-s-x-local-m']


def load(runs):
    d = pd.concat([load_results(work_root() / 'runs' / r) for r in runs], ignore_index=True)
    d = d[d['method'].str.endswith('__nfa')].copy()
    d['query'] = d['method'].str.split('__').str[0].str.replace('-nfalocal', '', regex=False)
    d['map'] = d['method'].str.split('__').str[1]
    d = d.drop_duplicates(['query', 'map', 'uid'])
    ans = d['est'].notna()
    te, re = d['te'].astype(float), d['re'].astype(float)
    d['found'] = ans & (te <= 2) & (re <= 5)
    d['wrong'] = ans & ~d['found']
    d['answered'] = ans
    return d


def main():
    a, b = load(WITHOUT), load(WITH)
    keys = sorted(set(map(tuple, b[['query', 'map']].values)) & set(map(tuple, a[['query', 'map']].values)))
    rows, wrongs = [], []
    for q, m in keys:
        x = a[(a['query'] == q) & (a['map'] == m)]
        y = b[(b['query'] == q) & (b['map'] == m)]
        common = set(x['uid']) & set(y['uid'])
        x, y = x[x['uid'].isin(common)], y[y['uid'].isin(common)]
        r = dict(query=q, map=m, n=len(common))
        for tag, z in (('without', x), ('with', y)):
            inm = z['label'] != 'absent'
            r[f'found_{tag}'] = int(z.loc[inm, 'found'].sum())
            r[f'wrong_{tag}'] = int(z['wrong'].sum())
            r[f'E_{tag}'] = int(z.loc[~inm, 'answered'].sum())
        rows.append(r)
        bad = set(x.loc[x['wrong'], 'uid']) | set(y.loc[y['wrong'], 'uid'])
        for u in sorted(bad):
            xu, yu = x[x['uid'] == u].iloc[0], y[y['uid'] == u].iloc[0]
            wrongs.append(dict(query=q, map=m, uid=u, set=xu['set'], te=xu['te'], re=xu['re'], count=xu['count'],
                               n=xu['n_obj'], count_far=xu['count_far'], shift_max=yu.get('shift_max', np.nan),
                               log10_nfa_without=xu['log10_nfa'], log10_nfa_with=yu['log10_nfa'],
                               log10_local=yu.get('log10_local', np.nan), answered_with=bool(yu['answered'])))
    R, W = pd.DataFrame(rows), pd.DataFrame(wrongs)
    out = work_root() / 'demos' / 'scale' / 'submap' / 'tables'
    out.mkdir(parents=True, exist_ok=True)
    R.to_csv(out / 'val_local.csv', index=False)
    W.to_csv(out / 'val_local_wrong.csv', index=False)
    pd.set_option('display.width', 250)
    print(R.to_string(index=False))
    print(W.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
