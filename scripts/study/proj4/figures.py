"""Figure of the 4-tuple lookup study (synthetic): sampling recall, scaling with map size, noise.

  env -u PYTHONPATH uv run python figures.py
Output: data/work/demos/proj4/proj4_study.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parents[3] / 'data' / 'work' / 'demos' / 'proj4'
INK, MUTED, GRID = '#222222', '#6b6b6b', '#e6e6e6'
SERIES = ['#0072B2', '#E69F00', '#009E73']                 # Okabe-Ito, fixed order
ONE = '#0072B2'


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc='left', fontsize=11, color=INK, fontweight='bold')
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color('#bbbbbb')
    ax.tick_params(colors=MUTED)


def main():
    sw = pd.read_csv(OUT / 'sweep.csv')
    sz = pd.read_csv(OUT / 'size.csv')
    nz = pd.read_csv(OUT / 'noise.csv') if (OUT / 'noise.csv').exists() else None
    fig, axs = plt.subplots(2, 3, figsize=(16, 9.2))
    # A: sampling lookup at zero noise
    ax = axs[0, 0]
    g = sw.groupby(['cell', 'n']).agg(recall=('recall_lookup', 'mean'), cand=('cand_per_query', 'mean'),
                                      D=('n_tuples', 'first')).reset_index()
    for c, col in zip(sorted(g.cell.unique()), SERIES):
        s = g[g.cell == c].sort_values('n')
        ax.plot(100 * s.cand / s.D, 100 * s.recall, '-o', color=col, lw=2, ms=6, label=f'cell {c:g}')
        last = s.iloc[-1]
        ax.annotate(f'{int(last.n)}³ samples', (100 * last.cand / last.D, 100 * last.recall), textcoords='offset points',
                    xytext=(-8, 6), ha='right', fontsize=8, color=MUTED)
    ax.set_xscale('log')
    ax.legend(frameon=False, fontsize=9, loc='upper left')
    style(ax, 'Sampling lookup: true tuple found', 'map tuples read per query tuple (% of the map)',
          'true tuple found (% of covered queries)')
    # B, C, D: map size, zero noise, exact lookup
    s = sz.groupby('n_tuples').agg(cons=('consistent_per_query', 'mean'), t=('t_check_ms', 'mean'),
                                   q=('n_query', 'mean'), mb=('vote_mb', 'mean'), ok=('success', 'mean'),
                                   rec=('recall_checked', 'mean')).reset_index()
    ax = axs[0, 1]
    ax.plot(s.n_tuples, s.cons, '-o', color=ONE, lw=2, ms=6)
    for _, r in s.iterrows():
        ax.annotate(f'{r.cons:.3g}', (r.n_tuples, r.cons), textcoords='offset points', xytext=(0, 7), ha='center',
                    fontsize=8, color=MUTED)
    ax.set_xscale('log')
    ax.set_yscale('log')
    style(ax, 'Zero noise: tuples that project the same way', 'map tuples', 'consistent tuples per query tuple')
    ax = axs[0, 2]
    ax.plot(s.n_tuples, s.t / s.q, '-o', color=ONE, lw=2, ms=6)
    for _, r in s.iterrows():
        ax.annotate(f'{r.t / r.q:.3g} ms', (r.n_tuples, r.t / r.q), textcoords='offset points', xytext=(0, 7),
                    ha='center', fontsize=8, color=MUTED)
    ax.set_xscale('log')
    ax.set_yscale('log')
    style(ax, 'Exact lookup (GPU P3P): time', 'map tuples', 'ms per query tuple')
    if nz is not None:
        lv = [(0.0, 0.0)] + list(dict.fromkeys(zip(nz.sb, nz.sp)))
        names = ['0', '0.1°, 5 cm', '0.3°, 10 cm', '0.5°, 20 cm'][:len(lv)]
        base = sz[sz.n_points == 10000]
        rows = [dict(share=100 * base.consistent_per_query.mean() / base.n_tuples.iloc[0], mb=base.vote_mb.mean(),
                     ok=base.success.mean(), rec=base.recall_checked.mean())]
        for sb, sp in lv[1:]:
            d = nz[(nz.sb == sb) & (nz.sp == sp)]
            rows.append(dict(share=100 * d.consistent_per_query.mean() / d.n_tuples.iloc[0], mb=d.vote_mb.mean(),
                             ok=d.success.mean(), rec=d.recall_checked.mean()))
        r = pd.DataFrame(rows)
        x = np.arange(len(r))
        for ax, col, title, ylab, fmt in ((axs[1, 0], 'share', 'Noise: consistent share of the map',
                                           'consistent tuples per query tuple (% of map)', '{:.2g}%'),
                                          (axs[1, 1], 'mb', 'Noise: vote memory per image',
                                           'MB per image (100 query tuples)', '{:.3g} MB'),
                                          (axs[1, 2], 'ok', 'Noise: top pose correct', 'images (%)', '{:.0f}%')):
            v = r[col] * (100 if col == 'ok' else 1)
            ax.bar(x, v, width=0.6, color=ONE)
            for xi, vi in zip(x, v):
                ax.annotate(fmt.format(vi), (xi, vi), textcoords='offset points', xytext=(0, 4), ha='center',
                            fontsize=9, color=INK)
            ax.set_xticks(x, names)
            if col == 'mb':
                ax.set_yscale('log')
            style(ax, title, 'bearing noise, map point noise (1 sd)', ylab)
    fig.suptitle('4-tuple lookup from 4 image bearings, full 6 DoF, synthetic map (0.08 points per m², '
                 'camera sees 1-20 m, 10,000 points unless noted)', x=0.01, ha='left', fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT / 'proj4_study.png', dpi=130)
    print(OUT / 'proj4_study.png')


if __name__ == '__main__':
    main()
