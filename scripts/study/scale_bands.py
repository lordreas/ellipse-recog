"""Recall per band of the distance to the map drive, northbound freeway sets (FB, FC, FE): frozen method against
the variants of the scale work. Table and figure for the report of 2026-11-18.

Full sets (16,647 freeway queries; here the 5,790 northbound ones):
  frozen      PyTorch runs freeway-tri + freeway-tri-fc (line)
  no line     scale-k-fw-tri-k-noline (kernels, decision without a line)
  combined    scale-k-fw-tri-comb (kernels, stop list 20%, cap 4 million, no line, local term)
Quads (second table only, all 16,647 queries; docs/scale_quads.md):
  quads frozen   PyTorch runs freeway-quad + freeway-quad-fc (line)
  quads, no line + local term   scale-k-fw-quad-k-noline-local (kernels, stored descriptors)
  quads, new layout (line)      scale-q-fw-k2 (no stored descriptor, compact; same answers as the frozen quads)
  quads combined                scale-q-fw-comb (stop list 10%, cap 4 million, no line, local term)
Subsample of the submap work (every 10th query of FB and FC), scan map, combined variant:
  one scan, submap (oracle odometry), submap (ICP odometry; FC only)
Found = answered and within 2 m and 5 deg before ICP. The truth is read for the evaluation only.

    env -u PYTHONPATH uv run python scripts/study/scale_bands.py
Output: data/work/demos/scale/bands_scale.csv, bands_scale.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

EDGES = [0, 15, 20, 25, 30, 35, 40, 45, 50, 1000]
LABELS = ['0-15', '15-20', '20-25', '25-30', '30-35', '35-40', '40-45', '45-50', '> 50']
EDGES_ALL = [0, 5, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 100, 150, 1e9]
LABELS_ALL = ['0-5', '5-15', '15-20', '20-25', '25-30', '30-35', '35-40', '40-45', '45-50', '50-60', '60-70', '70-80',
              '80-100', '100-150', '> 150']
FULL = {'frozen (one scan, line)': (['freeway-tri', 'freeway-tri-fc'], None),
        'kernels, no line': (['scale-k-fw-tri-k-noline'], None),
        'combined (one scan)': (['scale-k-fw-tri-comb'], None)}
QUADS = {'quads frozen (line)': (['freeway-quad', 'freeway-quad-fc'], None),
         'quads, kernels, no line, local term': (['scale-k-fw-quad-k-noline-local'], None),
         'quads, new layout (line)': (['scale-q-fw-k2'], None),
         'quads combined': (['scale-q-fw-comb'], None)}
SUB = {'combined, one scan (subsample)': (['scale-s-k-fw'], 'scan@ours_gpu_tri_comb__scan__nfa'),
       'combined, submap (subsample)': (['scale-s-k-fw'], 'L40-s4-obj2-oracle@ours_gpu_tri_comb__scan__nfa'),
       'combined, submap, ICP odometry (subsample)': (['scale-s-k-fw'], 'L40-s4-obj2-odometry@ours_gpu_tri_comb__scan__nfa')}


def main():
    from ellipse_recog.boreas import splits as splits_mod
    from ellipse_recog.boreas.paths import work_root
    from ellipse_recog.eval.runner import load_results
    W = work_root()
    q = splits_mod.load_queries('freeway')[['sequence', 'lidar_stamp', 'near_map_m']]
    rows = []
    for name, (runs, method) in {**FULL, **SUB}.items():
        d = pd.concat([load_results(W / 'runs' / r) for r in runs], ignore_index=True)
        if method:
            d = d[d['method'] == method]
        d = d[d['set'].isin(['FB', 'FC', 'FE'])].drop_duplicates(['sequence', 'lidar_stamp'])
        d = d.merge(q, on=['sequence', 'lidar_stamp'], how='left', validate='one_to_one')
        ok = d['status'].eq('ok')
        d['found'] = ok & (d['te'].astype(float) <= 2) & (d['re'].astype(float) <= 5)
        d['wrong'] = ok & (d['te'].astype(float) > 15)
        d['band'] = pd.cut(d['near_map_m'], EDGES, labels=LABELS, right=True)
        g = d.groupby('band', observed=False).agg(n=('found', 'size'), found=('found', 'sum'), wrong=('wrong', 'sum'))
        g['variant'] = name
        rows.append(g.reset_index())
    t = pd.concat(rows, ignore_index=True)
    t['found_pct'] = (100 * t['found'] / t['n'].where(t['n'] > 0)).round(1)
    out = W / 'demos' / 'scale'
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / 'bands_scale.csv', index=False)
    wide = t.pivot(index='variant', columns='band', values='found_pct').loc[list({**FULL, **SUB})]
    n = t.pivot(index='variant', columns='band', values='n').loc[list({**FULL, **SUB})]
    with pd.option_context('display.width', 250):
        print('found %, per band of the distance to the nearest map keyframe (m)')
        print(wide.to_string())
        print('queries per band')
        print(n.to_string())
        print('wrong place, all bands:', t.groupby('variant')['wrong'].sum().to_dict())

    # every freeway query (all five sets) by its distance to the map drive, no in-map / not-in-map label
    # (decision of 2026-11-18: an answer at the true place counts at every distance; report the fall-off)
    rows = []
    ALL = {**FULL, **{k: v for k, v in QUADS.items() if all((W / 'runs' / r).exists() for r in v[0])}}
    for name, (runs, _) in ALL.items():
        d = pd.concat([load_results(W / 'runs' / r) for r in runs], ignore_index=True)
        d = d.drop_duplicates(['sequence', 'lidar_stamp']).merge(q, on=['sequence', 'lidar_stamp'], validate='one_to_one')
        ok = d['status'].eq('ok')
        te, re = d['te'].astype(float), d['re'].astype(float)
        d['found'], d['near'], d['wrong'] = ok & (te <= 2) & (re <= 5), ok & ~((te <= 2) & (re <= 5)) & (te <= 15), ok & (te > 15)
        d['band'] = pd.cut(d['near_map_m'], EDGES_ALL, labels=LABELS_ALL, right=True, include_lowest=True)
        g = d.groupby('band', observed=False).agg(n=('found', 'size'), found=('found', 'sum'), near=('near', 'sum'),
                                                  wrong=('wrong', 'sum'))
        g['variant'] = name
        rows.append(g.reset_index())
    ta = pd.concat(rows, ignore_index=True)
    ta['found_pct'] = (100 * ta['found'] / ta['n'].where(ta['n'] > 0)).round(1)
    ta.to_csv(out / 'bands_all.csv', index=False)
    with pd.option_context('display.width', 250):
        print('all 16,647 freeway queries: found % per band (queries per band in the first row)')
        print(ta.pivot(index='variant', columns='band', values='n').iloc[:1].to_string())
        print(ta.pivot(index='variant', columns='band', values='found_pct').loc[list(ALL)].to_string())
        print('found / near / wrong counts:')
        ta['fnw'] = ta['found'].astype(str) + ' / ' + ta['near'].astype(str) + ' / ' + ta['wrong'].astype(str)
        print(ta.pivot(index='variant', columns='band', values='fnw').loc[list(ALL)].to_string())

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    INK, MUTED = '#1f2328', '#6b7280'
    style = {'frozen (one scan, line)': ('#8b949e', '-', 'o'), 'combined (one scan)': ('#1f6feb', '-', 'o'),
             'combined, one scan (subsample)': ('#1f6feb', ':', 's'), 'combined, submap (subsample)': ('#bc4c00', '-', 's'),
             'combined, submap, ICP odometry (subsample)': ('#bc4c00', ':', '^')}
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    x = np.arange(len(LABELS))
    for name, (c, ls, mk) in style.items():
        y = wide.loc[name].to_numpy(float)
        m = np.isfinite(y) & (n.loc[name].to_numpy() >= 10)
        ax.plot(x[m], y[m], color=c, ls=ls, marker=mk, ms=5, lw=2, label=name)
    ax.set_xticks(x, LABELS)
    ax.set_ylim(0, 100)
    ax.set_xlabel('distance of the query to the nearest map keyframe, m', color=MUTED)
    ax.set_ylabel('found, % of the queries of the band', color=MUTED)
    ax.set_title('Freeway, opposite direction: recall against the distance to the map drive (no answer at a wrong place)',
                 loc='left', fontsize=11, color=INK)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, axis='y', color='#e5e7eb', lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc='upper right')
    fig.tight_layout()
    fig.savefig(out / 'bands_scale.png', dpi=140)
    print(out / 'bands_scale.png')


if __name__ == '__main__':
    main()
