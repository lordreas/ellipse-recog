"""Round 6, part S table (agent "desc"): the single-corner vote against the tuple vote of round 3 (30,000 corners,
8-byte code, 625 km2) on the same queries (every 5th). Found = 10 m and 5 deg; wrong place beyond 50 m.

    env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_r6_s_table.py
Output: results/ds-r6-s-summary.csv and markdown on stdout.
"""
from __future__ import annotations

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_lib as D  # noqa: E402


def outcome(d, acc):
    f = acc & d.true_first
    w = acc & ~d.true_first & (d.te > 50.0)
    return f'{int(f.sum())} / {int((acc & ~f & ~w).sum())} / {int(w.sum())} / {int((~acc).sum())}'


rows = []
for s in ('AMvalley01', 'AMtown02', 'AMtown01-tune'):
    a = pd.read_csv(f'{D.RES}/ds-r6-r6s-{s}-queries.csv')
    v = pd.read_csv(f'{D.RES}/ds-dev-r6s-{s}-vote.csv')
    b = pd.read_csv(f'{D.RES}/ds-r3-{s}-30k-h12500-queries.csv').set_index('frame').loc[a.frame].reset_index()
    for name, d, ms in (('single corners', a, v.ms.median()), ('tuple vote (round 3)', b, float('nan'))):
        rows.append(dict(flight=s, vote=name, queries=len(d), in_300=int(d.true_in_300.sum()), first=int(d.true_first.sum()),
                         one_view=outcome(d, d.one_view), causal=outcome(d, d.causal),
                         control=f'{int((d.control_p_first < 1e-7).sum())} / {int(d.control_causal.sum())}', ms=ms))
df = pd.DataFrame(rows)
df.to_csv(f'{D.RES}/ds-r6-s-summary.csv', index=False)
print('| Flight | Vote | Queries | True in the best 300 / first | One view | Causal | Control (one view / causal) | Time per query |')
print('|---|---|---|---|---|---|---|---|')
for _, r in df.iterrows():
    print(f'| {r.flight} | {r.vote} | {r.queries} | {r.in_300} / {r["first"]} | {r.one_view} | {r.causal} | {r.control} | '
          f'{"" if r.ms != r.ms else f"{r.ms / 1e3:.0f} s"} |')
