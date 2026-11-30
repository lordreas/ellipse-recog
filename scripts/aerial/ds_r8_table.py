"""Round 8, part A table (agent "desc"): per setting and flight (every 5th query): lookup candidates and time per
query (median), the vote's signal to chance at the true place (votes of the best true bin over the best bin more than
50 m away, median over the queries with a true bin), true place in the best 300 / first, one view with the per-query
rule p = 1e-7 (found / near / wrong place beyond 50 m / no answer), control answers.

    DS_EVERY=5 env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_r8_table.py base h15 ...
Output: results/ds-r8-sweep.csv and markdown on stdout.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_devio as DV  # noqa: E402
import ds_lib as D  # noqa: E402

SEQS = ('AMvalley01', 'AMtown02', 'AMtown01-tune')
rows = []
for n in sys.argv[1:]:
    for s in SEQS:
        seq = DV.make_seq(s)
        vn = 'base' if n == 'r15' else n
        v = pd.read_csv(f'{D.RES}/ds-dev-r8-{vn}-{s}-vote.csv')
        d = pd.read_csv(f'{D.RES}/ds-r8-r8-{n}-{s}-queries.csv')
        L = np.load(f'{D.RES}/ds-dev-hyp1000-r8-{n}-{s}.npz')
        ratio = []
        for k, f in enumerate(L['frame']):
            R, t, _ = seq.truth(int(f))
            hq = DV.heading(np.asarray(R))
            dist = np.hypot(*(L['t'][k, :, :2] - np.asarray(t)[:2]).T)
            dh = np.degrees(np.abs((L['head'][k] - hq + np.pi) % (2 * np.pi) - np.pi))
            ok = L['count'][k] >= 0
            tr, far = ok & (dist <= 10.0) & (dh <= 5.0), ok & (dist > 50.0)
            if tr.any() and far.any():
                ratio.append(L['votes'][k][tr].max() / max(L['votes'][k][far].max(), 1))
        acc = d.one_view.astype(bool)
        tf, wr = d.true_first.astype(bool), d.te > 50.0
        rows.append(dict(setting=n, flight=s, queries=len(d), lookup_M=float(v.candidates.median()) / 1e6,
                         ms=float(v.ms.median()), signal_chance=float(np.median(ratio)) if ratio else np.nan,
                         in_300=int(d.true_in_300.sum()), first=int(tf.sum()),
                         one_view=f'{int((acc & tf).sum())} / {int((acc & ~tf & ~wr).sum())} / {int((acc & wr).sum())} / '
                                  f'{int((~acc).sum())}', control=int((d.control_p_first < 1e-7).sum())))
df = pd.DataFrame(rows)
df.to_csv(f'{D.RES}/ds-r8-sweep.csv', index=False)
print('| Setting | Flight | Lookup candidates | Time per query | Signal / chance | True in 300 / first | One view, p 1e-7 | Control |')
print('|---|---|---|---|---|---|---|---|')
for _, r in df.iterrows():
    print(f'| {r.setting} | {r.flight} ({r.queries}) | {r.lookup_M:.0f} M | {r.ms / 1e3:.1f} s | {r.signal_chance:.2f} | '
          f'{r.in_300} / {r["first"]} | {r.one_view} | {r.control} |')
