"""Plots of the hash levels (brief "levels"): candidates per query and time per query against the map area, for
level 1, level 2 alone and level 2 first with the level-1 fallback (tune, single images; medians; times under load).

    env -u PYTHONPATH uv run python scripts/aerial/lv_plots.py
Files: data/work/demos/aerial/fig/night2/levels_candidates.png, levels_time.png.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

W = os.environ.get('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
R = f'{W}/demos/aerial/results'
FIG = f'{W}/demos/aerial/fig/night2'
AREAS = {100: ('pc-tune-B5km-single-dircd12k_h25-g8-s0', 'lv-tune-B5km-single-c3t8z-g512-s0',
               'lv-tune-B5km-single-c3t8z-fb8-s0'),
         625: ('pc-tune-B12.5km-P5-dircd12k-h25-g8-s0', 'lv-tune-B12.5km-P5-c3t8z-g512-s0',
               'lv-tune-B12.5km-P5-c3t8z-fb8-s0'),
         2460: ('pc-tune-B24.8km-P5o200-dircd12k-h25-g8-s0', 'lv-tune-B24.8km-P5o200-c3t8z-g512-s0',
                'lv-tune-B24.8km-P5o200-c3t8z-fb8-s0')}


def med(run, col):
    p = f'{R}/{run}.csv'
    if not os.path.exists(p):
        return None
    return float(pd.read_csv(p)[col].median())


def main():
    os.makedirs(FIG, exist_ok=True)
    rows = []
    for km2, (l1, l2, fb) in AREAS.items():
        rows.append(dict(km2=km2, l1_cand=med(l1, 'candidates'), l1_fits=med(l1, 'fits'), l1_ms=med(l1, 'engine_ms'),
                         l2_cand=med(l2, 'candidates'), l2_fits=med(l2, 'fits'), l2_ms=med(l2, 'engine_ms'),
                         fb_ms=med(fb, 'engine_ms')))
    df = pd.DataFrame(rows)
    print(df.to_string())
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for col, lab, st in (('l1_cand', 'level 1, lookup candidates', 'o-'), ('l1_fits', 'level 1, voting candidates', 'o--'),
                         ('l2_cand', 'level 2, lookup candidates', 's-'), ('l2_fits', 'level 2, voting candidates', 's--')):
        d = df.dropna(subset=[col])
        ax.plot(d.km2, d[col], st, label=lab)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('map area (km2)')
    ax.set_ylabel('candidates per query (median)')
    ax.set_title('Candidates per query, level 1 and level 2')
    ax.legend()
    fig.tight_layout()
    fig.savefig(f'{FIG}/levels_candidates.png', dpi=150)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for col, lab, st in (('l1_ms', 'level 1', 'o-'), ('l2_ms', 'level 2 alone', 's-'),
                         ('fb_ms', 'level 2 first, level-1 fallback', '^-')):
        d = df.dropna(subset=[col])
        ax.plot(d.km2, d[col] / 1000.0, st, label=lab)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('map area (km2)')
    ax.set_ylabel('time per query (s, median)')
    ax.set_title('Time per query, level 1 and level 2')
    ax.legend()
    fig.tight_layout()
    fig.savefig(f'{FIG}/levels_time.png', dpi=150)
    print(f'{FIG}/levels_candidates.png', f'{FIG}/levels_time.png')


if __name__ == '__main__':
    main()
