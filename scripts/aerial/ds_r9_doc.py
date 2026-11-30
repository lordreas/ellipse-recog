"""Round 9 (agent "desc"): section 17.1 of docs/sat_desc.md, recounted from the stored files: the per-query tables
``results/ds-r9-r9s-<seq>-queries.csv``, the decision tables ``ni-ds-dev-r9s-<seq>-perq-past[-nim].csv`` (two views),
the vote tables ``ds-dev-r9s-<seq>-vote.csv`` (time); beside them the tuple vote (round 3: ``ds-r3-<seq>-30k-h12500``,
round 4: ``ds-r4-<seq>``) and the learned baseline at K = 100 of the devrun agent where it exists.

    env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_r9_doc.py >> docs/sat_desc.md
"""
from __future__ import annotations

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_lib as D  # noqa: E402

R, DEV = D.RES, '/home/leonard/git/ellipse-recog/data/work/demos/aerial_dev/results'
FL = [('HKisland01', 'ds-r4-HKisland01'), ('HKisland_GNSS01', 'ds-r4-HKisland_GNSS01'), ('VPAIR-even', 'ds-r4-VPAIR-even'),
      ('AMtown02', 'ds-r3-AMtown02-30k-h12500'), ('AMtown01-tune', 'ds-r3-AMtown01-tune-30k-h12500'),
      ('AMvalley01', 'ds-r3-AMvalley01-30k-h12500')]


def oc(acc, tf, te):
    w = acc & ~tf & (te > 50.0)
    return f'{int((acc & tf).sum())} / {int((acc & ~tf & ~w).sum())} / {int(w.sum())} / {int((~acc).sum())}'


print('\n### 17.1 Results (`scripts/aerial/ds_r9_s.py`, `ds_r9.sh`, `ds_r9_doc.py`; per query `results/ds-r9-r9s-<flight>-queries.csv`)\n')
print('Found / near / wrong place (beyond 50 m) / no answer; control = answers on the control lists (one view, two '
      'views, causal). AMvalley01: the full-sequence run of section 16.3 (`r8s`). Time = median wall time per query '
      '(the GPU shared with other jobs).\n')
print('| Flight | True in 300 / first | One view (p 1e-7) | Two views alone | Causal union | Control | Time per query | '
      'Tuple vote, causal (round 3/4) | Learned baseline K = 100 |')
print('|---|---|---|---|---|---|---|---|---|')
for s, tup in FL:
    run = 'r8s' if s == 'AMvalley01' else 'r9s'
    pre = 'ds-r8-r8s' if s == 'AMvalley01' else 'ds-r9-r9s'
    p = f'{R}/{pre}-{s}-queries.csv'
    if not os.path.exists(p):
        continue
    q = pd.read_csv(p)
    ni = pd.read_csv(f'{R}/ni-ds-dev-{run}-{s}-perq-past.csv')
    nc = pd.read_csv(f'{R}/ni-ds-dev-{run}-{s}-perq-past-nim.csv')
    v = pd.read_csv(f'{R}/ds-dev-{run}-{s}-vote.csv')
    tf, te = q.true_first.astype(bool), q.te
    one, two, cau = q.one_view.astype(bool), ni.two_views.astype(bool), q.causal.astype(bool)
    ctl = f'{int((q.control_p_first < 1e-7).sum())}, {int(nc.two_views.sum())}, {int(q.control_causal.sum())}'
    tq = pd.read_csv(f'{R}/{tup}-queries.csv') if os.path.exists(f'{R}/{tup}-queries.csv') else None
    tup_s = '-' if tq is None else str(int((tq.causal.astype(bool) & tq.true_first.astype(bool)).sum()))
    bp = f'{DEV}/dv-{s}-perquery.csv'
    base = str(int(pd.read_csv(bp).lr100_found.sum())) if os.path.exists(bp) else '-'
    print(f'| {s} ({len(q)}) | {int(q.true_in_300.sum())} / {int(tf.sum())} | {oc(one, tf, te)} | {oc(two, tf, te)} | '
          f'{oc(cau, tf, te)} | {ctl} | {v.ms.median() / 1e3:.0f} s | {tup_s} | {base} |')
print()
