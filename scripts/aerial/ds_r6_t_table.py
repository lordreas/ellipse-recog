"""Round 6, part T table (agent "desc"): per flight and rule, true tuples with the code at 1/8 (median, share of
queries with 3 or more), chance candidates at 625 km2 (median of the sampled queries x 625), true per million
chance, its ratio to T0, and the repeat share of the selected query corners.

    env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_r6_t_table.py
Output: results/ds-r6-t-summary.csv and markdown on stdout.
"""
from __future__ import annotations

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_lib as D  # noqa: E402

rows = []
for s in ('AMvalley01', 'HKisland01', 'VPAIR-even', 'AMtown02'):
    d = pd.read_csv(f'{D.RES}/ds-r6-t-{s}.csv')
    for kind, nm in (('triples', 't3'), ('pairs', 't2')):
        base = None
        for rule, g in d.groupby('rule', sort=False):
            t, c = g[f'{nm}_true8'], g[f'{nm}_chance8'].dropna() * 625.0
            r = dict(flight=s, tuples=kind, rule=rule, true=float(t.median()), true3=float((t >= 3).mean()),
                     chance625=float(c.median()), selected=float(g.selected.median()),
                     selected_repeat=float(g.selected_repeat.median()))
            r['per_million'] = r['true'] / max(r['chance625'], 1e-9) * 1e6
            r['mean_per_million'] = float(t.mean()) / max(float(c.mean()), 1e-9) * 1e6
            base = base or r['mean_per_million']
            r['vs_T0'] = r['mean_per_million'] / max(base, 1e-12)
            rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(f'{D.RES}/ds-r6-t-summary.csv', index=False)
print('| Flight | Tuples | Rule | Selected corners (repeat share) | True, code 1/8 (share >= 3) | Chance at 625 km2 | '
      'True per million chance (median; mean) | Mean ratio to T0 |')
print('|---|---|---|---|---|---|---|---|')
for _, r in df.iterrows():
    print(f'| {r.flight} | {r.tuples} | {r.rule} | {r.selected:.0f} ({r.selected_repeat:.2f}) | {r.true:.0f} ({r.true3:.2f}) | '
          f'{r.chance625 / 1e6:.2f} M | {r.per_million:.2f}; {r.mean_per_million:.2f} | {r.vs_T0:.1f} |')
