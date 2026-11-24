"""Plot of the brief "tuples": true place among the best 300 hypotheses against the voting candidates per query, one
point per tuple form and map size (tune part, single images). Reads a CSV of scripts/aerial/tk_table.py.

    env -u PYTHONPATH uv run python scripts/aerial/tk_plot.py <table.csv> [--order tail|count] [--out <png>]
"""
from __future__ import annotations

import argparse
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

OUT = os.environ.get('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work') + '/demos/aerial/fig/night2'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('table')
    ap.add_argument('--order', default='tail', choices=['tail', 'count'])
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    df = pd.read_csv(a.table)
    col = f'{a.order}_300'
    df = df[df[col].notna() & df.voting.notna()].copy()
    df['share'] = 100.0 * df[col] / df.queries                 # the 2,460 km2 runs use every second query
    os.makedirs(OUT, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.5, 5))
    markers = {100: 'o', 625: 's', 2460: '^'}
    forms = list(dict.fromkeys(df.form))
    cmap = plt.get_cmap('tab10')
    for i, f in enumerate(forms):
        d = df[df.form == f].sort_values('map_km2')
        n = int(d.numbers.iloc[0])
        ax.plot(d.voting, d.share, '-', color=cmap(i % 10), lw=1, alpha=0.6)
        for _, r in d.iterrows():
            ax.plot(r.voting, r.share, markers.get(int(r.map_km2), 'x'), color=cmap(i % 10), ms=7,
                    label=f'{f} ({n} numbers)' if _ == d.index[0] else None)
    for km2, m in markers.items():
        if (df.map_km2 == km2).any():
            ax.plot([], [], m, color='grey', label=f'{km2:,} km2')
    ax.set_xscale('log')
    ax.set_xlabel('voting candidates per query (median)')
    ax.set_ylabel(f'true place among the best 300 ({a.order} order), % of queries')
    ax.set_title('Tuple forms: list coverage against candidates (tune, single images)')
    ax.legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.01, 1.0))
    ax.grid(alpha=0.3)
    out = a.out or f'{OUT}/tuples_{a.order}300_vs_candidates.png'
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print('wrote', out)


if __name__ == '__main__':
    main()
