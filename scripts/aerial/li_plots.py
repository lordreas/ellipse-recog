"""Plots of the literature studies (agent "litideas"; plain style: one heading, axis labels, a legend).

    scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python scripts/aerial/li_plots.py --tag c1h15

Writes data/work/demos/aerial/fig/litideas/:
- li_null_area.png: best score of a wrong place against the map area (pieces added in the order of their distance
  to the flight area; in-map and not-in-map control), with the score of the true place;
- li_rank_scan_hash.png: rank of the true place in the scan against the hash vote list (2,460 km2);
- li_true_vs_false.png: per query, the score of the true place against the best wrong score (2,460 km2).
"""
from __future__ import annotations

import argparse
import os

import matplotlib
import numpy as np
import pandas as pd

import li_common as LC

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402


def null_area(tag, out):
    z = np.load(f'{LC.RES}/li-scan-{tag}-null.npz')
    bf, km2, fl = z['best_false'], z['km2'], z['flight']
    orc = pd.read_csv(f'{LC.RES}/li-scan-oracle-{tag}.csv')
    s_true = orc.s_truemax.to_numpy()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for sel, lab, col in ((np.ones(len(km2), bool), 'best wrong score, map with the flight area', 'C0'),
                          (~fl, 'best score, not-in-map control', 'C1')):
        a = np.cumsum(km2[sel])
        m = np.maximum.accumulate(bf[:, sel], axis=1)
        med = np.median(m, 0)
        hi = np.quantile(m, 0.9, 0)
        ax.step(a, med, where='post', color=col, label=lab + ' (median)')
        ax.step(a, hi, where='post', color=col, ls='--', lw=0.9, label=lab + ' (90 %)')
    ok = s_true >= 0
    ax.axhline(np.median(s_true[ok]), color='C2', label='score of the true place (median)')
    ax.axhline(np.quantile(s_true[ok], 0.75), color='C2', ls='--', lw=0.9, label='score of the true place (75 %)')
    ax.set_xscale('log')
    ax.set_xlabel('map area (km2)')
    ax.set_ylabel('scan score (query corners on a map corner)')
    ax.set_title('Exhaustive pose scan: best wrong score against map area')
    ax.legend(fontsize=7, loc='lower right')
    fig.tight_layout()
    fig.savefig(f'{out}/li_null_area.png', dpi=150)
    plt.close(fig)


def rank_scan_hash(tag, area, out):
    df = pd.read_csv(f'{LC.RES}/li-scan-{tag}-{area}.csv')
    bh, bs = 2000, 1e6
    s = np.where(df.rank_hi >= 1, df.rank_hi, bs)
    h = np.where(df.hash_rank >= 1, df.hash_rank, bh)
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    ax.scatter(h, s, s=10, alpha=0.6, label='query')
    ax.plot([1, bh], [1, bh], color='0.5', lw=0.8, label='equal rank')
    ax.axvline(300, color='C3', lw=0.8, ls='--', label='rank 300')
    ax.axhline(300, color='C3', lw=0.8, ls='--')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('true place rank, hash vote (2000 = not in its 1,000)')
    ax.set_ylabel('true place rank, scan (1e6 = no true maximum)')
    ax.set_title(f'True place: scan against hash vote ({area[1:]} km2)')
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f'{out}/li_rank_scan_hash_{area}.png', dpi=150)
    plt.close(fig)


def true_vs_false(tag, area, out):
    df = pd.read_csv(f'{LC.RES}/li-scan-{tag}-{area}.csv')
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    found = df.best_found
    ax.scatter(df.best_false[~found], df.s_truemax[~found], s=10, color='C3', label='true place not first')
    ax.scatter(df.best_false[found], df.s_truemax[found], s=10, color='C0', label='true place first')
    m = max(df.s_truemax.max(), df.best_false.max()) + 5
    ax.plot([0, m], [0, m], color='0.5', lw=0.8, label='equal score')
    ax.set_xlabel('best score of a wrong place (beyond 50 m)')
    ax.set_ylabel('score of the true place (best maximum within 10 m and 5 deg)')
    ax.set_title(f'Exhaustive pose scan, {area[1:]} km2')
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f'{out}/li_true_vs_false_{area}.png', dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--areas', nargs='+', default=['a100', 'a625', 'a2460'])
    a = ap.parse_args()
    os.makedirs(LC.FIG, exist_ok=True)
    if os.path.exists(f'{LC.RES}/li-scan-{a.tag}-null.npz'):
        null_area(a.tag, LC.FIG)
    for ar in a.areas:
        if os.path.exists(f'{LC.RES}/li-scan-{a.tag}-{ar}.csv'):
            rank_scan_hash(a.tag, ar, LC.FIG)
            true_vs_false(a.tag, ar, LC.FIG)
    print('figures in', LC.FIG)


if __name__ == '__main__':
    main()
