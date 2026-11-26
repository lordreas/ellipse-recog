"""Learned-retrieval baseline: one plain figure, the true place in the best K against the map size (ORACLE), the
baseline (MegaLoc retrieval, then RoMa v2 or SuperPoint + LightGlue: a fitted pose of the best K tiles within 10 m and
5 deg) against our method (a hypothesis of the best K of the merged list within 10 m and 5 deg; sc-s3-lists.csv).

    scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python scripts/aerial/lr_plot.py
Output: data/work/demos/aerial/fig/baseline/lr_true_in_k.png
"""
from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lr_common as L  # noqa: E402


def main():
    out = f'{L.OUT}/fig/baseline'
    os.makedirs(out, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ours = pd.read_csv(f'{L.RES}/sc-s3-lists.csv')
    ours['km2'] = ours.P.map(L.KM2)
    for K, ls in ((20, '-'), (100, '--'), (300, ':')):
        y = ours.groupby('km2').rank_ref.apply(lambda r: int(((r >= 0) & (r < K)).sum()))
        ax.plot(y.index, y.values, ls, color='black', marker='o', label=f'ours, best {K} hypotheses')
    for m, name, col in (('out', 'RoMa v2', 'tab:blue'), ('lg', 'SuperPoint+LightGlue', 'tab:orange')):
        f = f'{L.RES}/lr-full-megaloc_black_r24-{m}.csv'
        if not os.path.exists(f):
            continue
        df = pd.read_csv(f)
        df = df[(df.rule == 'tail') & (df.score == 'inl')]
        for K, ls in ((20, '-'), (100, '--'), (300, ':')):
            x = df[df.K == K]
            if not len(x):
                continue
            y = x.groupby('km2').true_in_K.sum()
            ax.plot(y.index, y.values, ls, color=col, marker='s', label=f'MegaLoc + {name}, best {K} tiles')
    ax.set_xscale('log')
    ax.set_xticks(list(L.KM2.values()))
    ax.set_xticklabels([f'{v:,}' for v in L.KM2.values()])
    ax.set_xlabel('map size (km2)')
    ax.set_ylabel('queries with the true place in the best K (of 204)')
    ax.set_ylim(0, 204)
    ax.set_title('True place in the best K, tune part')
    ax.legend(fontsize=8, loc='lower left')
    fig.tight_layout()
    fig.savefig(f'{out}/lr_true_in_k.png', dpi=150)
    print(f'{out}/lr_true_in_k.png')


if __name__ == '__main__':
    main()
