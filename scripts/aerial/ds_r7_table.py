"""Round 7, D1 table (agent "desc"): the rules (a), (b), (c) on the round-6 single-corner lists, with the labels of the
round-6 decision tables (found 10 m and 5 deg; wrong place beyond 50 m; control = any answer on the control list).

    env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_r7_table.py
Output: results/ds-r7-rules.csv and markdown on stdout.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_lib as D  # noqa: E402

rows = []
for s in ('AMvalley01', 'AMtown02', 'AMtown01-tune'):
    d = pd.read_csv(f'{D.RES}/ds-r7-d1-{s}.csv')
    lab = pd.read_csv(f'{D.RES}/ni-ds-dev-r6s-{s}-perq-past.csv')
    ctl = pd.read_csv(f'{D.RES}/ni-ds-dev-r6s-{s}-perq-past-nim.csv')
    a, c = d[d.list == 'in-map'].reset_index(drop=True), d[d.list == '-nim'].reset_index(drop=True)
    assert np.array_equal(a.frame, lab.frame) and np.array_equal(c.frame, ctl.frame)
    tf, far, two, two_c = lab.true_first.to_numpy(), (lab.te > 50.0).to_numpy(), lab.two_views.to_numpy(), \
        ctl.two_views.to_numpy()
    rules = {'(a) random-pose tail, 1e-3 per box': (a.score1 > a.thr_a, c.score1 > c.thr_a),
             '(b) binomial x bins < 1e-3': (a.log10_b < -3, c.log10_b < -3),
             '(b) binomial x bins < 1e-6': (a.log10_b < -6, c.log10_b < -6),
             '(c) two views only': (np.zeros(len(a), bool), np.zeros(len(c), bool))}
    for name, (x, y) in rules.items():
        x, y = np.nan_to_num(x.to_numpy() if hasattr(x, 'to_numpy') else x).astype(bool), \
            np.nan_to_num(y.to_numpy() if hasattr(y, 'to_numpy') else y).astype(bool)
        r = dict(flight=s, queries=len(a), rule=name)
        for part, acc, cacc in (('one_view', x, y), ('causal', x | two, y | two_c)):
            if name.startswith('(c)') and part == 'one_view':
                r[part] = '-'
                continue
            r[part] = f'{int((acc & tf).sum())} / {int((acc & ~tf & ~far).sum())} / {int((acc & far).sum())} / ' \
                      f'{int((~acc).sum())}; control {int(cacc.sum())}'
        rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(f'{D.RES}/ds-r7-rules.csv', index=False)
print('| Flight | Rule | One view (found / near / wrong / none; control) | Causal |')
print('|---|---|---|---|')
for _, r in df.iterrows():
    print(f'| {r.flight} ({r.queries}) | {r.rule} | {r.one_view} | {r.causal} |')
