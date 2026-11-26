"""Plots of the agent "desc" (docs/sat_desc.md): plain (one heading, axis labels, legend).

    env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_plots.py
Output: data/work/demos/aerial/fig/desc/*.png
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

C = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300']


def style(ax):
    ax.grid(True, color='#e6e5e0', lw=0.8)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def d1():
    df = pd.read_csv(f'{D.RES}/ds-d1-queries.csv')
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for i, (ps, lab) in enumerate((('h5k', 'Harris 5,000'), ('h12k', 'Harris 12,000'), ('h30k', 'Harris 30,000'),
                                   ('h100k', 'Harris 100,000'), ('sp5k', 'SuperPoint 5,000'),
                                   ('sp12k', 'SuperPoint 12,000'))):
        g = df[df.pset == ps]
        ax.scatter(g.chance2_dir, g.found2_dir, s=9, color=C[i], label=lab, alpha=0.6, lw=0)
    m = max(df.found2_dir.max(), df.chance2_dir.max())
    ax.plot([0.5, m], [0.5, m], color='#9a998f', lw=1)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('points on a map point at random poses (2 m, direction 10 deg)')
    ax.set_ylabel('points on a map point at the true pose')
    ax.set_title('Repeated points per tune image')
    style(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(f'{D.FIG}/d1_repeated_points.png', dpi=150)
    plt.close(fig)


def d2():
    df = pd.read_csv(f'{D.RES}/ds-d2-table.csv')
    df = df[(df['filter'] == 'dir') & (df.pset == 'h5k') & (df['mode'] == 'R12')]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    keeps = [2, 4, 16, 64]
    for i, (m, comp, lab) in enumerate((('sp50', 'raw', 'SuperPoint 0.5 m, 256 numbers'),
                                        ('sp50', 'pcam32', 'SuperPoint 0.5 m, 32 bytes'),
                                        ('sp25', 'raw', 'SuperPoint 0.25 m, 256 numbers'),
                                        ('ml50', 'raw', 'MegaLoc backbone 0.5 m, 768 numbers'),
                                        ('dS50', 'raw', 'DINOv2 ViT-S 0.5 m, 384 numbers'),
                                        ('mlf50', 'raw', 'MegaLoc local features 0.5 m, 256 numbers'))):
        r = df[(df.model == m) & (df.comp == comp)]
        if not len(r):
            continue
        r = r.iloc[0]
        y = [r[f'true_kept_at_1/{k}'] for k in keeps]
        ax.plot([np.log2(k) for k in keeps], y, marker='o', ms=5, lw=2, color=C[i], label=lab)
    ax.set_xticks([1, 2, 4, 6])
    ax.set_xlabel('bits of the test (chance pairs kept: 2^-bits)')
    ax.set_ylabel('share of the true pairs kept')
    ax.set_ylim(0, 1.02)
    ax.set_title('Descriptor test after the direction test (12 rotation banks)')
    style(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(f'{D.FIG}/d2_selectivity.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    os.makedirs(D.FIG, exist_ok=True)
    d1()
    d2()
