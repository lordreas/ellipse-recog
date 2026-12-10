"""Figures of the Notion page "LiDAR place recognition ablations": run time, stored map size, found answers against the
map size. Plots stored numbers only (copied from the documents named at each block); runs no method.

  env -u PYTHONPATH uv run python scripts/viz/ablations_scale.py

Output: data/work/demos/_viz/ablations/{runtime_own,runtime_mapsize,storage_1000,mapsize_found}.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / 'data' / 'work' / 'demos' / '_viz' / 'ablations'
COL = {'ours': 'black', 'ours_acc': 'dimgray', 'bevplace': 'tab:blue', 'egonn': 'tab:orange', 'sc': 'tab:green',
       'unilgl': 'tab:cyan'}
LAB = {'ours': 'ours, single scan', 'ours_acc': 'ours, accumulation', 'bevplace': 'BEVPlace++', 'egonn': 'EgoNN',
       'sc': 'Scan Context', 'unilgl': 'UniLGL'}
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '0.9', 'grid.linewidth': 0.6, 'axes.axisbelow': True, 'legend.frameon': False})


def tint(c, f=0.6):
    r = np.array(to_rgb(c))
    return tuple(r + (1 - r) * f)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f'{name}.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(OUT / f'{name}.png')


def runtime_own():
    """docs/runtime_cuda.md table 10.5a / 10.5b (front-end (A)) and the BEVPlace++ stages: development sets, own maps,
    exclusive GPU lock. (total, extraction); extraction None = no split stored. UniLGL: docs/baseline_unilgl.md (run of
    2026-12-10 23:42, extraction = images + network of the query). ImLPR (136.2 / 60.3 / 50.2 ms, docs/baseline_imlpr.md)
    is not drawn: it is outside the axis; the page gives it in the table."""
    sets = ['KITTI 13', 'NCLT 2012-05-26', 'MulRan Riverside03']
    D = {'ours': [(6.57, 2.98), (7.45, 2.85), (6.65, 2.52)],
         'ours_acc': [(10.31, 2.98), (13.57, 2.85), (11.75, 2.52)],      # the extraction of the newest scan only
         'bevplace': [(16.51, 5.75 + 10.09), (13.84, 2.68 + 10.38), (12.94, 2.16 + 10.14)],
         'unilgl': [(27.48, 7.90 + 4.98), (22.99, 4.89 + 5.37), (24.25, 6.00 + 5.37)],
         'sc': [(5.84, None), (4.12, None), (3.82, None)]}
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    w = 0.15
    for k, m in enumerate(D):
        for i, (tot, ext) in enumerate(D[m]):
            x = i + (k - (len(D) - 1) / 2) * (w + 0.02)
            if ext is None:
                ax.bar(x, tot, w, color=tint(COL[m], 0.3), edgecolor='white', linewidth=0.8)
            else:
                ax.bar(x, ext, w, color=COL[m], edgecolor='white', linewidth=0.8)
                ax.bar(x, tot - ext, w, bottom=ext, color=tint(COL[m]), edgecolor='white', linewidth=0.8)
    ax.set_xticks(range(len(sets)), sets)
    ax.set_ylabel('time per query, median (ms)')
    ax.set_title('Full chain on the own map')
    ax.grid(axis='x', visible=False)
    h = [Patch(color=COL[m], label=LAB[m]) for m in D]
    h += [Patch(color='0.25', label='extraction'), Patch(color=tint('0.25'), label='lookup to decision')]
    ax.legend(handles=h, ncol=4, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.1), frameon=False)
    ax.set_ylim(0, 30)
    save(fig, 'runtime_own')


def runtime_mapsize():
    """Ours: docs/scale_lookup.md section 14.4 (branch next/table16), 400 queries of NCLT 2012-05-26, joined code,
    exclusive lock. Baselines: data/work/demos/baseline_scale/report1000.md, queries of NCLT 2012-02-04, sum of the
    stage medians (descriptor + retrieval + pose). Both against the map NCLT 2012-01-15 plus the joint-map parts."""
    km_o = [7.5, 108, 308, 1008]
    ours = {'stored descriptors': [7.8, 9.3, 9.7, 9.9], '16-bit descriptors': [7.8, 9.6, 9.9, 10.4],
            'no stored descriptors': [10.5, 15.0, 18.5, 23.3]}
    sty = {'stored descriptors': ('-', 'o', 'black'), '16-bit descriptors': ('--', 's', 'white'),
           'no stored descriptors': (':', '^', 'black')}
    km_b = [7.6, 17.6, 37.6, 107.6, 323.6, 1007.6]
    base = {'bevplace': [13.7 + r + 0.8 for r in (0.22, 0.24, 0.36, 0.59, 1.30, 4.07)],
            'sc': [1.2 + r for r in (0.21, 0.34, 0.58, 1.55, 3.87, 21.03)],
            'egonn': [19.3 + r + 6.4 for r in (0.78, 1.21, 3.28, 9.11, 22.95)]}
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    for m, v in base.items():
        ax.plot(km_b[:len(v)], v, color=COL[m], lw=2, marker='o', ms=4, label=LAB[m])
    for name, v in ours.items():
        ls, mk, mfc = sty[name]
        ax.plot(km_o, v, color='black', lw=2.4, ls=ls, marker=mk, ms=5, mfc=mfc, mec='black', label=f'ours, {name}')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(3, 2000)
    ax.set_ylim(1, 100)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('map length (km)')
    ax.set_ylabel('time per query (ms)')
    ax.set_title('Full chain against the map length (NCLT)')
    ax.legend(fontsize=8, loc='center left', bbox_to_anchor=(1.02, 0.5))
    save(fig, 'runtime_mapsize')


def storage():
    """docs/baseline_scale.md section 4.6, column 1,000 km (GB on disk)."""
    rows = [('ours: landmark map', 1.24, 'ours', False),
            ('Scan Context: descriptors', 1.87, 'sc', False),
            ('BEVPlace++: global descriptors', 12.8, 'bevplace', False),
            ('EgoNN: global and local features (estimate)', 0.40 + 26.2, 'egonn', True),
            ('BEVPlace++: global descriptors and local features', 12.8 + 102, 'bevplace', False)]
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    for i, (lab, gb, m, est) in enumerate(rows[::-1]):
        ax.barh(i, gb, 0.6, color=tint(COL[m], 0.5) if est else COL[m], hatch='///' if est else None,
                edgecolor='white', linewidth=0.8)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]])
    ax.set_xscale('log')
    ax.set_xlim(0.5, 300)
    ax.set_xlabel('stored map at 1,000 km (GB)')
    ax.set_title('Map on disk at 1,000 km')
    ax.grid(axis='y', visible=False)
    save(fig, 'storage_1000')


def mapsize_found():
    """Found answers of 1,000 queries (2 m and 5 deg). Ours: docs/scale_lookup.md sections 13.2 and 13.3 (rule A);
    baselines: docs/baseline_scale.md sections 4.4 and 4.5 (report1000.md)."""
    S = {'KITTI 00': dict(km=[2.3, 12, 32, 102, 318.3, 1002.3], ours=[560, 556, 553, 548, 542, 529],
                          bevplace=[510] * 6, sc=[361] * 6, egonn=[501] * 5),
         'MulRan DCC02': dict(km=[4.9, 15, 35, 105, 320.9, 1004.9], ours=[208, 211, 209, 208, 206, 188],
                              bevplace=[202] * 6, sc=[140, 140, 139, 138, 131, 130], egonn=[57] * 5),
         'NCLT 2012-02-04': dict(km=[7.6, 18, 38, 108, 323.6, 1007.6], ours=[874, 873, 863, 851, 816, 721],
                                 bevplace=[824] * 5 + [823], sc=[0] * 6, egonn=[358] * 5)}
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.3), sharey=True)
    for ax, (name, d) in zip(axs, S.items()):
        for m in ('bevplace', 'egonn', 'sc', 'ours'):
            v = d[m]
            ax.plot(d['km'][:len(v)], v, color=COL[m], lw=2.6 if m == 'ours' else 1.8, marker='o', ms=4,
                    label='ours, single scan' if m == 'ours' else LAB[m], zorder=3 if m == 'ours' else 2)
        ax.set_xscale('log')
        ax.set_xlim(1.5, 1500)
        ax.set_ylim(-20, 1000)
        ax.set_xlabel('map length (km)')
        ax.set_title(name)
    axs[0].set_ylabel('found answers of 1,000 queries')
    axs[0].legend(fontsize=8, loc='upper left', ncol=2)
    fig.subplots_adjust(wspace=0.08)
    save(fig, 'mapsize_found')


if __name__ == '__main__':
    runtime_own()
    runtime_mapsize()
    storage()
    mapsize_found()
