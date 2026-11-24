"""Plain plots of the night 2026-11-24/25 (hash dimensionality) from the per-variant table of the statistics study.

    env -u PYTHONPATH uv run python scripts/aerial/night2_plots.py [table.csv]
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2] / 'data' / 'work' / 'demos' / 'aerial'
OUT = ROOT / 'fig' / 'night2'
COLOR = {2: 'tab:green', 3: 'tab:red', 4: 'tab:blue', 5: 'tab:purple'}
# variant -> (points, directions in the hash); the forms at today's tolerances (2.5 m, 10 deg)
FORMS = {'k2_d2': (2, 2), 'k3': (3, 0), 'k3_dd1': (3, 1), 'k3_dd2': (3, 2), 'k3_d3': (3, 3), 'k4': (4, 0),
         'k4_dd1': (4, 1), 'k4_dd3': (4, 3), 'k4_d4': (4, 4), 'k5': (5, 0), 'k5_dd4': (5, 4)}
MARK = {0: 'o', 1: 'v', 2: '^', 3: 's', 4: 'D'}


def load(path):
    rows = {}
    for r in csv.DictReader(open(path)):
        if float(r['r']) == 2.5 and float(r['a']) == 10.0 and r['variant'] in FORMS:
            rows[r['variant']] = r
    return rows


def scatter(rows, col, title, ylabel, name, logy=False, ylim=None):
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for v, r in rows.items():
        if r[col] in ('', 'nan'):
            continue
        k, d = FORMS[v]
        ax.plot(float(r['bits']), float(r[col]), marker=MARK[d], color=COLOR[k], markersize=9, linestyle='none')
    h = [Line2D([], [], marker='o', color=COLOR[k], linestyle='none', markersize=9, label=f'{k} points') for k in COLOR]
    h += [Line2D([], [], marker=MARK[d], color='0.4', linestyle='none', markersize=9,
                 label=f'{d} direction{"s" if d != 1 else ""} in the hash') for d in MARK]
    if logy:
        ax.set_yscale('log')
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_title(title)
    ax.set_xlabel('selectivity of the hash (bits)')
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend(handles=h, fontsize=8, ncol=2)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)
    print('wrote', OUT / name)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else ROOT / 'diag' / 'dm_table_a_own_a_own.csv'
    rows = load(path)
    scatter(rows, 'verified_B512', 'Predicted queries with the true place verified (2,460 km2, tune)',
            'queries (of 204)', 'dims_verified.png', ylim=(0, 204))
    scatter(rows, 'votes_found_med', 'True votes per query against the selectivity of the hash',
            'true votes in the true bin (median)', 'dims_true_votes.png')
    scatter(rows, 'cand_2460', 'Chance candidates per query against the selectivity of the hash (2,460 km2)',
            'candidates per query', 'dims_candidates.png', logy=True)


if __name__ == '__main__':
    main()
