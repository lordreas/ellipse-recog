"""Figure: found-again share at the true pose next to the chance level, and the pose-search bound, per landmark
candidate (tune part), from the per-query diagnosis files.

    scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python scripts/aerial/fig_found_again.py
Output: data/work/demos/aerial/fig/found_again.png
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from ellipse_recog.aerial.data import OUT  # noqa: E402

ROWS = [  # (diag file stem, label)
    ('msb_seg_roof30_tune_r3_h500', 'roof centroids (SAM, shape rule) vs footprint centroids'),
    ('msb_seg_roof60_tune_r3_h500', 'large roof centroids vs footprint centroids'),
    ('msb_seg_roof_tune_r3_h500', 'all roof-like parts vs footprint centroids'),
    ('msb_seg_big_tune_r3_h500', 'all segments >= 30 m2 vs footprint centroids'),
    ('msbc_cor_roof30_tune_r3_h500', 'roof corners vs footprint vertices'),
    ('msbc_cor_roofc_tune_r3_h500', 'roof corners (CLIP roof class) vs footprint vertices'),
    ('msb_seg_tree_tune_r3_h500', 'tree crowns vs footprint centroids (control)'),
]
BLUE, ORANGE = '#2a78d6', '#eb6834'


def main():
    rows = []
    for stem, label in ROWS:
        p = f'{OUT}/diag/{stem}.csv'
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p)
        ok = d['n'] > 0
        rows.append(dict(label=label, share=d.loc[ok, 'share'].mean(), chance=d.loc[ok, 'chance'].mean(),
                         n=d['n'].median(), bound=d['bound_win'].fillna(False).astype(bool).mean()
                         if 'bound_win' in d else float('nan'), q=len(d)))
    df = pd.DataFrame(rows)[::-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 0.75 * len(df) + 1.8), gridspec_kw=dict(width_ratios=[2, 1]),
                                 sharey=True)
    y = range(len(df))
    h = 0.36
    a1.barh([v + h / 2 for v in y], df.share, height=h - 0.04, color=BLUE, label='found again at the true pose')
    a1.barh([v - h / 2 for v in y], df.chance, height=h - 0.04, color=ORANGE, label='chance level (wrong poses)')
    for v, (s, c, n) in enumerate(zip(df.share, df.chance, df.n)):
        a1.text(s + 0.005, v + h / 2, f'{s:.2f}  ({n:.0f} landmarks per image)', va='center', fontsize=9, color='#333')
        a1.text(c + 0.005, v - h / 2, f'{c:.2f}', va='center', fontsize=9, color='#333')
    a1.set_yticks(list(y))
    a1.set_yticklabels(df.label, fontsize=10)
    a1.set_xlabel('share of the drone landmarks with a map landmark within 3 m')
    a1.set_xlim(0, max(0.6, df.share.max() + 0.2))
    a1.legend(loc='lower right', fontsize=9, frameon=False)
    a1.grid(axis='x', color='#e5e5e5')
    a1.set_axisbelow(True)
    a2.barh(list(y), df.bound, height=0.5, color=BLUE)
    for v, b in enumerate(df.bound):
        a2.text(b + 0.01, v, f'{b:.0%}', va='center', fontsize=9, color='#333')
    a2.set_xlim(0, 1)
    a2.set_xlabel('pose-search bound: share of queries where\nthe true pose has the highest count')
    a2.grid(axis='x', color='#e5e5e5')
    a2.set_axisbelow(True)
    for ax in (a1, a2):
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    fig.suptitle(f'Drone landmarks against the building map, tune part ({int(df.q.max())} images, map 1 km2)', fontsize=12)
    fig.tight_layout()
    fig.savefig(f'{OUT}/fig/found_again.png', dpi=110)


if __name__ == '__main__':
    main()
