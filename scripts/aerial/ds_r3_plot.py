"""Round 3 plot (agent "desc"): causal found against the corner density per flight (625 km2, per-query tail rule),
with the learned baseline of docs/aerial_dev.md as dashed lines.

    env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_r3_plot.py --rule "per-query tail 1e-06"
Output: fig/desc/r3_found_density.png.
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_lib as D  # noqa: E402

FLIGHTS = [('AMtown01-tune', 'AMtown01 tune', '#2a78d6', 178), ('AMtown02', 'AMtown02', '#1baf7a', 192),
           ('AMvalley01', 'AMvalley01', '#eb6834', 320)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rule', default='per-query tail 1e-06')
    a = ap.parse_args()
    r = pd.read_csv(f'{D.RES}/ds-r3-rules.csv')
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for seq, name, col, base in FLIGHTS:
        ys = []
        for k in (12, 30):
            row = r[(r.run == f'r3-{seq}-{k}k-h12500') & (r.rule == a.rule)].iloc[0]
            ys.append(int(row.causal.split('/')[0]))
        ax.plot([12, 30], ys, marker='o', lw=2, color=col, label=f'{name}, this method (causal)')
        ax.axhline(base, color=col, lw=1.2, ls='--', label=f'{name}, learned baseline')
    ax.set_xticks([12, 30])
    ax.set_xticklabels(['12,000', '30,000'])
    ax.set_xlabel('Harris corners per km2 (triples, count and code)')
    ax.set_ylabel('queries found')
    ax.set_title('Found against the corner density (625 km2)')
    ax.grid(True, color='#e6e5e0', lw=0.8)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(f'{D.FIG}/r3_found_density.png', dpi=150)


if __name__ == '__main__':
    main()
