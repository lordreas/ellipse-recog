"""Image check: score of the true hypothesis against the best score of a wrong place, one point per query (tune part).

    env -u PYTHONPATH uv run python scripts/aerial/ic_plot.py --csv <ic-...-n100.csv> <ic-...-n100.csv> \
        --labels "single images" "strips of 7" --out data/work/demos/aerial/fig/night/ic_sep_100km2.png [--title ...]
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RES = '/home/leonard/git/ellipse-recog/data/work/demos/aerial/results'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', nargs='+', required=True)
    ap.add_argument('--labels', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--title', default='Image check at 100 km2 (tune): true against best wrong score')
    ap.add_argument('--xlabel', default='best score of a wrong place (beyond 50 m) among the 100 first hypotheses')
    ap.add_argument('--ylabel', default='best score of a true hypothesis (10 m, 5 deg)')
    a = ap.parse_args()
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    markers = ['o', 's', '^', 'D']
    lo, hi = np.inf, -np.inf
    thr = []
    for p, lab, mk in zip(a.csv, a.labels, markers):
        df = pd.read_csv(p if os.path.isabs(p) else f'{RES}/{p}')
        t = df[df.true_in_N]
        ax.scatter(t.wrong_score, t.true_score, s=14, marker=mk, alpha=0.7, label=f'{lab} ({len(t)} queries)')
        lo = min(lo, np.nanmin(t.wrong_score), np.nanmin(t.true_score))
        hi = max(hi, np.nanmax(t.wrong_score), np.nanmax(t.true_score))
        thr.extend(df.thr.unique().tolist())
    ax.plot([lo, hi], [lo, hi], color='0.5', lw=1, label='equal scores')
    th = max(thr)
    ax.axhline(th, color='C3', lw=1, ls='--', label=f'larger threshold of the two halves ({th:.1f})')
    ax.set_xlabel(a.xlabel)
    ax.set_ylabel(a.ylabel)
    ax.set_title(a.title)
    ax.legend(loc='lower right', fontsize=8)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.tight_layout()
    fig.savefig(a.out, dpi=150)
    print(a.out)


if __name__ == '__main__':
    main()
