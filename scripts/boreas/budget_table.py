"""Recall against back-end budget from the budget-<b>-* runs (test split, before ICP).

Late results (back-end beyond 1.1 x budget + 50 ms) count as failures, as in every budgeted metric.
Also writes WORK_ROOT/runs/budget_recall.png.
"""
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from ellipse_recog.boreas.paths import work_root  # noqa: E402
from ellipse_recog.eval import metrics as M  # noqa: E402
from ellipse_recog.eval.runner import load_results  # noqa: E402


def main():
    runs = work_root() / 'runs'
    rows = []
    for d in sorted(runs.glob('budget-*')):
        b = float(d.name.split('-')[1])
        df = load_results(d)
        if df.empty:
            continue
        df = df[(df['split'] == 'test') & df['label'].isin(M.IN_MAP)]
        for (m, s), g in df.groupby(['method', 'set']):
            rows.append({'method': m, 'set': s, 'budget': b, 'n': len(g),
                         'place': M.correct(g, 'place').mean(), '0.25m2d': M.correct(g, '0.25m2d').mean(),
                         'late': (g['status'] == 'late').mean(),
                         'backend_med': pd.to_numeric(g['backend_s'], errors='coerce').median()})
    t = pd.DataFrame(rows).sort_values(['method', 'set', 'budget'])
    piv = t.pivot_table(index=['method', 'set'], columns='budget', values=['place', '0.25m2d', 'late'])
    print((100 * piv).round(0).to_string())
    print(t.groupby(['method', 'budget'])['backend_med'].median().unstack().round(3).to_string())
    sets = sorted(t['set'].unique())
    fig, axes = plt.subplots(1, len(sets), figsize=(5 * len(sets), 4), squeeze=False)
    for ax, s in zip(axes[0], sets):
        for m, g in t[t['set'] == s].groupby('method'):
            ax.plot(g['budget'], 100 * g['place'], 'o-', label=m)
        ax.set_xscale('log')
        ax.set_xlabel('back-end budget (s)')
        ax.set_ylabel('place-level success (%)')
        ax.set_title(f'set {s} (test)')
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.3)
    axes[0, -1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(runs / 'budget_recall.png', dpi=120)
    print(runs / 'budget_recall.png')


if __name__ == '__main__':
    main()
