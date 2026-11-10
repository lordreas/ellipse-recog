"""Static figures for a run directory (plan section 10).

``python -m ellipse_recog.viz.plots <run_dir>`` writes PNGs to ``<run_dir>/figures``:
recall bars per set (before / after ICP), cumulative translation-error curves
per set, and a route map per method coloured by outcome.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..boreas import splits as splits_mod  # noqa: E402
from ..eval import metrics as M  # noqa: E402
from ..eval.report import HIDDEN  # noqa: E402

OUTCOME = [('0.5m5d', '#1b7837', '≤ 0.5 m, 5°'), ('2m5d', '#7fbf7b', '≤ 2 m, 5°'), ('place', '#f1a340', '≤ 15 m'),
           (None, '#d73027', 'wrong or none')]


def recall_bars(df: pd.DataFrame, out: Path) -> None:
    rec = M.recall_table(df)
    rec = rec[~rec['method'].isin(HIDDEN)]
    sets = list(dict.fromkeys(rec['set']))
    methods = list(dict.fromkeys(rec['method']))
    levels = [L for L, _, _ in M.LEVELS]
    fig, axes = plt.subplots(len(sets), 1, figsize=(max(8, 0.9 * len(methods) + 3), 3.2 * len(sets)), squeeze=False)
    w = 0.8 / len(levels)
    colours = ['#d9d9d9', '#9ecae1', '#4292c6', '#08519c']
    for ax, s in zip(axes[:, 0], sets):
        g = rec[rec['set'] == s].set_index('method').reindex(methods)
        x = np.arange(len(methods))
        for k, L in enumerate(levels):
            ax.bar(x + (k - 1.5) * w, 100 * g[L], w, color=colours[k], label=L if s == sets[0] else None)
            if f'{L}_icp' in g and g[f'{L}_icp'].notna().any():
                ax.scatter(x + (k - 1.5) * w, 100 * g[f'{L}_icp'], marker='_', s=80, color='k', zorder=3,
                           label='after ICP' if (s == sets[0] and k == 0) else None)
        ax.set_xticks(x, methods, rotation=30, ha='right')
        ax.set_ylim(0, 100)
        ax.set_ylabel(f'set {s}: success %')
        ax.grid(axis='y', alpha=0.3)
    axes[0, 0].legend(ncol=5, fontsize=8, loc='upper right')
    fig.tight_layout()
    fig.savefig(out / 'recall.png', dpi=130)
    plt.close(fig)


def error_cdf(df: pd.DataFrame, out: Path) -> None:
    d = df[df['label'].isin(M.IN_MAP) & ~df['method'].isin(HIDDEN)]
    sets = list(dict.fromkeys(d['set']))
    fig, axes = plt.subplots(1, len(sets), figsize=(5 * len(sets), 4), squeeze=False)
    for ax, s in zip(axes[0], sets):
        for m, g in d[d['set'] == s].groupby('method', sort=False):
            te, _ = M.errors(g, False)
            xs = np.sort(te[np.isfinite(te)])
            line, = ax.step(xs, np.arange(1, len(xs) + 1) / len(g), where='post', label=m)
            if 'te_icp' in g and g['te_icp'].notna().any():
                te2, _ = M.errors(g, True)
                xs2 = np.sort(te2[np.isfinite(te2)])
                ax.step(xs2, np.arange(1, len(xs2) + 1) / len(g), where='post', ls=':', color=line.get_color())
        ax.set_xscale('log')
        ax.set_xlim(0.02, 100)
        ax.set_ylim(0, 1)
        ax.set_xlabel('translation error (m); dotted = after ICP')
        ax.set_title(f'set {s}')
        ax.grid(alpha=0.3)
    axes[0, -1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / 'error_cdf.png', dpi=130)
    plt.close(fig)


def route_map(df: pd.DataFrame, out: Path, map_split: str = 'outbound') -> None:
    kf = splits_mod.load_map(map_split)
    for m, g in df[~df['method'].isin(HIDDEN)].groupby('method', sort=False):
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.plot(kf['x'], kf['y'], '-', color='#bbbbbb', lw=3, zorder=0, label='map')
        gt = np.stack(g['gt'].apply(lambda v: np.asarray(v).reshape(4, 4)[:3, 3]).to_numpy())
        done = np.zeros(len(g), bool)
        for L, col, lab in OUTCOME:
            sel = ~done if L is None else (M.correct(g, L) & ~done)
            ax.scatter(gt[sel, 0], gt[sel, 1], s=9, color=col, label=f'{lab} ({sel.sum()})', zorder=2)
            done |= sel
        ax.set_aspect('equal')
        ax.set_title(f'{m}: outcome before ICP')
        ax.legend(fontsize=8, loc='best')
        fig.tight_layout()
        fig.savefig(out / f'route_{m}.png', dpi=110)
        plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir', type=Path)
    a = ap.parse_args(argv)
    df = pd.read_parquet(a.run_dir / 'results.parquet')
    out = a.run_dir / 'figures'
    out.mkdir(exist_ok=True)
    recall_bars(df, out)
    error_cdf(df, out)
    route_map(df, out)
    print(out)


if __name__ == '__main__':
    main()
