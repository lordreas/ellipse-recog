"""Recount of the agent "lseq" (docs/lidar_seq.md) from the per-query files alone.

Per file `data/work/demos/limits/tables/ls-<split>-<method>-<direction>-D<D>[-<motion>].csv`: found / near / wrong
place / none before and after, new found / near / wrong and lost per set at one tolerance; the fall-off with the
distance to the map drive (`near_map_m`); the new near answers; the false agreements (pairs that agree while the
query's first hypothesis is a wrong place).

    env -u PYTHONPATH uv run python scripts/limits/ls_table.py ls-fw-obj-causal-D200 [--tol 2]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ls_lib as L  # noqa: E402

EDGES = [0, 5, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 100, 150, 1e9]
LABELS = ['0-5', '5-15', '15-20', '20-25', '25-30', '30-35', '35-40', '40-45', '45-50', '50-60', '60-70', '70-80',
          '80-100', '100-150', '> 150']


def recount(f: pd.DataFrame, tol: str) -> pd.DataFrame:
    rows = []
    b, a, acc = f['class_before'], f[f'class_after_t{tol}'], f[f'accepted_t{tol}'].astype(bool)
    for s in sorted(f['set'].unique()) + ['all']:
        sel = (f['set'] == s) if s != 'all' else pd.Series(True, index=f.index)
        rows.append(dict(set=s, queries=int(sel.sum()), answerable=int((sel & (f['partner_uid'].fillna('') != '')).sum()),
                         before=' / '.join(str(int((sel & (b == c)).sum())) for c in ('found', 'near', 'wrong')),
                         after=' / '.join(str(int((sel & (a == c)).sum())) for c in ('found', 'near', 'wrong')),
                         new=' / '.join(str(int((sel & acc & (a == c)).sum())) for c in ('found', 'near', 'wrong')),
                         lost=int((sel & (b == 'found') & (a != 'found')).sum()),
                         false_agree=int((sel & f[f'agree_t{tol}'].astype(bool) & (f['cls_first'] == 'wrong')).sum())))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--tol', default='2')
    a = ap.parse_args()
    f = pd.read_csv(L.tables_dir() / f'{a.name}.csv', dtype={'partner_uid': str})
    t = recount(f, a.tol)
    print(f'## {a.name}, tol {a.tol} m (found / near / wrong place)\n')
    print('| ' + ' | '.join(t.columns) + ' |')
    print('|' + '---|' * len(t.columns))
    for _, r in t.iterrows():
        print('| ' + ' | '.join(str(v) for v in r.to_numpy()) + ' |')
    acc = f[f'accepted_t{a.tol}'].astype(bool)
    after = f[f'class_after_t{a.tol}']
    f['band'] = pd.cut(f['near_map_m'], EDGES, labels=LABELS, right=True, include_lowest=True)
    print('\nFall-off with the distance to the map drive: found before -> after (new found / new near / new wrong)\n')
    print('| Distance m | queries | found before | found after | new found / near / wrong |')
    print('|---|---|---|---|---|')
    for band, g in f.groupby('band', observed=True):
        n = len(g)
        fb, fa = int((g['class_before'] == 'found').sum()), int((after[g.index] == 'found').sum())
        ga = acc[g.index]
        print(f"| {band} | {n} | {fb} ({100 * fb / n:.1f}%) | {fa} ({100 * fa / n:.1f}%) | "
              f"{int((ga & (after[g.index] == 'found')).sum())} / {int((ga & (after[g.index] == 'near')).sum())} / "
              f"{int((ga & (after[g.index] == 'wrong')).sum())} |")
    nn = f[acc & (after == 'near')]
    if len(nn):
        print('\nNew near answers (te = 3D position error of the first group, re = its yaw error):')
        for _, r in nn.iterrows():
            print(f"  {r['set']} {r['uid']} {r['sequence']} {r['lidar_stamp']}: te {r['te']:.2f} m, re {r['re']:.2f} "
                  f"deg, in the plane {r['te_xy']:.2f} m; partner {r['partner_uid']} at {r['gap_m']:.0f} m / "
                  f"{r['gap_s']:.1f} s, partner's first group {r['cls_partner_first']}")
    g = f['gap_s'][acc]
    if len(g):
        print(f'\nAccepted new answers: partner gap {f["gap_m"][acc].median():.0f} m median; time to the partner '
              f'{np.abs(g).median():.1f} s median; answers that wait for a later scan: {int((g < 0).sum())}')


if __name__ == '__main__':
    main()
