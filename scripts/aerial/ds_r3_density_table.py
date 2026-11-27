"""Round 3, S1 table and plot (agent "desc"): medians per flight, point set and band of the height above ground of the
evidence above chance (repeated minus chance; with the direction test, and with the 8-byte code at 1/8 and 1/64).

    env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_r3_density_table.py AMvalley01 AMtown02 AMtown01-tune
Output: results/ds-r3-density-summary.csv, fig/desc/r3_density.png, markdown on stdout.
"""
from __future__ import annotations

import os
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_lib as D  # noqa: E402

SETS = ['h12k', 'h30k', 'h60k', 'h100k', 'sp12k', 'sp30k', 'sp60k', 'sp100k']
BANDS = [(0, 60), (60, 90), (90, 120), (120, 150), (150, 1e9)]


def main():
    rows = []
    for seq in sys.argv[1:]:
        df = pd.read_csv(f'{D.RES}/ds-r3-density-{seq}.csv')
        parts = [('all', np.ones(len(df), bool))] + [(f'{lo:.0f}-{hi:.0f} m' if hi < 1e8 else f'{lo:.0f} m+',
                                                      ((df.agl >= lo) & (df.agl < hi)).to_numpy()) for lo, hi in BANDS]
        for part, m in parts:
            if not m.any():
                continue
            for s in SETS:
                d = df[m]
                rows.append(dict(seq=seq, part=part, queries=int(m.sum()), set=s, n=float(d[f'n_{s}'].median()),
                                 rep=float(d[f'rep_{s}'].median()), chance=float(d[f'chance_{s}'].median()),
                                 above=float((d[f'rep_{s}'] - d[f'chance_{s}']).median()),
                                 above8=float((d[f'rep8_{s}'] - d[f'chance8_{s}']).median()),
                                 above64=float((d[f'rep64_{s}'] - d[f'chance64_{s}']).median()),
                                 chance8=float(d[f'chance8_{s}'].median()), chance64=float(d[f'chance64_{s}'].median())))
    out = pd.DataFrame(rows)
    out.to_csv(f'{D.RES}/ds-r3-density-summary.csv', index=False)
    a = out[out.part == 'all']
    print('| Flight | Points | Per image | Repeated / chance | Above chance | With code 1/8: above (chance) | '
          'With code 1/64: above (chance) |')
    print('|---|---|---|---|---|---|---|')
    for _, r in a.iterrows():
        print(f'| {r.seq} | {r.set} | {r.n:.0f} | {r.rep:.0f} / {r.chance:.1f} | {r.above:.0f} | {r.above8:.0f} '
              f'({r.chance8:.1f}) | {r.above64:.0f} ({r.chance64:.2f}) |')
    print()
    b = out[(out.part != 'all')]
    print('| Flight | Band | Queries | ' + ' | '.join(SETS) + ' |')
    print('|---|---|---|' + '---|' * len(SETS))
    for (seq, part), g in b.groupby(['seq', 'part'], sort=False):
        v = g.set_index('set')
        print(f'| {seq} | {part} | {int(g.queries.iloc[0])} | ' + ' | '.join(f'{v.loc[s, "above"]:.0f}' for s in SETS) + ' |')
    C = {'AMtown01-tune': '#2a78d6', 'AMtown02': '#1baf7a', 'AMvalley01': '#eb6834'}
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    dens = [12, 30, 60, 100]
    for seq in sys.argv[1:]:
        g = a[a.seq == seq].set_index('set')
        ax.plot(dens, [g.loc[f'h{d}k', 'above'] for d in dens], marker='o', lw=2, color=C.get(seq, '#555'),
                label=f'{seq}, Harris')
        ax.plot(dens, [g.loc[f'sp{d}k', 'above'] for d in dens], marker='s', lw=2, ls='--', mfc='white',
                color=C.get(seq, '#555'), label=f'{seq}, SuperPoint')
    ax.axhline(50, color='#999', lw=1, ls=':')
    ax.set_xscale('log')
    ax.set_xticks(dens)
    ax.set_xticklabels([f'{d}k' for d in dens])
    ax.set_xlabel('points per km2')
    ax.set_ylabel('repeated points above chance per image (median)')
    ax.set_title('Evidence per image against the point density')
    ax.grid(True, color='#e6e5e0', lw=0.8)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(f'{D.FIG}/r3_density.png', dpi=150)


if __name__ == '__main__':
    main()
