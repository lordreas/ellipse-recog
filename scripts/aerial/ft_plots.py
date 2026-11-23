"""Plots of the night (agent features), plain matplotlib, 150 dpi, data/work/demos/aerial/fig/night/:
(a) found-again share against chance share per detector (tune, r = 3 m, truth side; one point per detector);
(b) candidates per query and found on tune against map area, with and without the edge directions.

    env -u PYTHONPATH uv run python scripts/aerial/ft_plots.py
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

A = '/home/leonard/git/ellipse-recog/data/work/demos/aerial'
FIG = f'{A}/fig/night'

DETS = {  # label: diag variant (sat_<variant>_tune_r3_h650.csv)
    'Harris 0.5 m, 5,000/km2': 'd_harris05_d5k_z19',
    'Harris 0.5 m, 3,000/km2': 'd_harris05',
    'Harris 0.5 m, 8,000/km2': 'd_harris05_d8k',
    'Shi-Tomasi 1 m': 'd_shi1',
    'FAST 0.5 m': 'd_fast05',
    'LSD junctions': 'd_lsd025_j',
    'LSD mid points': 'd_lsd025_m',
    'tree tops': 'd_tree_dt',
    'SAM roof centroids': 'seg_roof30',
    'DeDoDe v2 0.5 m': 'd_dedode2_050_z19',
    'DeDoDe v2 0.25 m': 'd_dedode2_025_z19',
    'DeDoDe 0.5 m': 'd_dedode_050_z19',
    'ALIKED 0.5 m': 'd_aliked_050_z19',
    'ALIKED 0.25 m': 'd_aliked_025_z19',
    'DISK 0.5 m': 'd_disk_050_z19',
    'DISK 0.25 m': 'd_disk_025_z19',
    'XFeat 0.5 m': 'd_xfeat_050_z19',
    'XFeat 0.25 m': 'd_xfeat_025_z19',
}


def plot_a():
    pts = []
    for lab, v in DETS.items():
        f = f'{A}/diag/sat_{v}_tune_r3_h650.csv'
        if not os.path.exists(f):
            continue
        d = pd.read_csv(f)
        d = d[d.n > 0]
        pts.append((lab, d.chance.mean(), d.share.mean()))
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for lab, c, s in pts:
        mk = 'o' if lab.startswith(('Harris', 'Shi', 'FAST')) else 's' if lab.startswith(('LSD', 'tree', 'SAM')) else '^'
        ax.scatter(c, s, marker=mk, s=40, label=lab)
    lim = max(max(p[1] for p in pts), max(p[2] for p in pts)) * 1.05
    ax.plot([0, lim], [0, lim], color='0.6', lw=0.8)
    ax.set_xlabel('chance share (random pose)')
    ax.set_ylabel('found-again share (true pose)')
    ax.set_title('Landmarks found again, drone to satellite (tune, 3 m)')
    ax.legend(fontsize=8, loc='center left', bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    fig.savefig(f'{FIG}/found_again_vs_chance.png', dpi=150)
    plt.close(fig)


def plot_b():
    sizes = [('F', 1.27), ('B2.5km', 25.0), ('B5km', 100.0), ('B12.5km', 625.0)]
    # label: (run-id infix of the single images, of the strips of 7)
    series = {'without directions': ('c64', 'c64'),
              'with directions (10 deg, filter and count)': ('c64_f10n10', 'c64_f10n10'),
              'with directions and the dense count set': ('c64_f10n10_cd12k', 'c64_f10n10_cd12k'),
              'same, strips with a query cap of 4,096': (None, 'c64_q4k_f10n10_cd12k'),
              'same, lookup tolerance 2.5 m (single) / 3 m (strips, cap 4,096)': ('c64_h25_f10n10_cd12k',
                                                                                 'c64_q4k_h30_f10n10_cd12k')}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 5.2))
    for lab, (c0, c3) in series.items():
        km0, cand, found_s, km3, found_t = [], [], [], [], []
        for sz, k in sizes:
            f0 = f'{A}/results/ft-tune-{sz}-{c0}-s0.csv' if c0 else ''
            f3 = f'{A}/results/ft-tune-{sz}-{c3}-s3.csv'
            if c0 and os.path.exists(f0):
                d0 = pd.read_csv(f0)
                km0.append(k)
                cd = d0.candidates_dir if (d0.candidates_dir >= 0).any() else d0.candidates
                cand.append(cd.median())
                found_s.append(int(d0.found.sum()))
            if os.path.exists(f3):
                km3.append(k)
                found_t.append(int(pd.read_csv(f3).found.sum()))
        if km0:
            if 'count set' not in lab:                # the count set does not change the candidates
                a1.plot(km0, cand, marker='o', label=lab)
            a2.plot(km0, found_s, marker='o', label=f'{lab}, single images')
        if km3:
            a2.plot(km3, found_t, marker='s', ls='--', label=f'{lab}, strips of 7' if c0 else lab)
    a1.set_xscale('log')
    a1.set_yscale('log')
    a1.set_xlabel('map area (km2)')
    a1.set_ylabel('candidates per query (median, after the test)')
    a1.set_title('Candidates per query')
    a1.legend(fontsize=8)
    a2.set_xscale('log')
    a2.set_xlabel('map area (km2)')
    a2.set_ylabel('found of 204 tune queries')
    a2.set_title('Found on tune (single map, cap 64 M)')
    a2.legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(f'{FIG}/candidates_found_vs_area.png', dpi=150)
    plt.close(fig)


def main():
    os.makedirs(FIG, exist_ok=True)
    plot_a()
    plot_b()
    print('written to', FIG)


if __name__ == '__main__':
    main()
