"""The banner of the demo page: one found example per demo in the plain style (three rows: what the sensor gives,
the map with the answered pose, the votes over the map), with the share of found queries and of wrong answers.

    scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/viz/banner.py

The numbers under each column are the checked results of docs/demo_status.md (state 2026-11-25). The column of the
nadir satellite demo shows a satellite tile and a drone image (private use). The DigiForests demo has no stored
example files and has no column. The cross-dataset column reads data/work/demos/cross/fig/example/banner_example.npz
(scripts/cross/example_figs.py).
Output: data/work/demos/_viz/banner.png
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys
import tomllib
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'aerial'))
import make_all as MA  # noqa: E402

from ellipse_recog.viz import demo_data as D  # noqa: E402
from ellipse_recog.viz import figures as FG  # noqa: E402
from ellipse_recog.viz.style import MPL  # noqa: E402

# column name, share of found queries, share of wrong answers (checked numbers, docs/demo_status.md)
COLUMNS = [
    ('boreas', 'LiDAR objects\nBoreas', 'found 99.7%, wrong 0%'),
    ('cross', 'LiDAR, joint map of 5 datasets\n65 km', 'found 98.5%, wrong 0%'),
    ('forest', 'LiDAR trees\nWild-Places', 'found 99.1%, wrong 0.6%'),
    ('euroc', 'Visual-inertial landmarks\nEuRoC', 'found 27.3%, wrong 0%'),
    ('euroc_objects', 'Segmented objects\nEuRoC', 'found 21.3%, wrong 1.3%'),
    ('aerial', 'Drone image to satellite map\nMARS-LVIG, 2,460 km2', 'found 53%, wrong 0%'),
    ('vigor', 'Panorama to satellite image\nVIGOR', 'found 3.0%, wrong 0%'),
    ('floorplan', 'Fisheye image to floor plan\nHilti-Trimble', 'found 2.2%, wrong 0%'),
]
ROWS = ['query in the sensor frame', 'map with the answered pose', 'votes over the map']


def clean(ax):
    for loc in ('left', 'center', 'right'):
        ax.set_title('', loc=loc)
    ax.set_xticks([])
    ax.set_yticks([])


def demo_column(axs, name):
    v = MA.main_variant(name)
    cfg = MA.CONFIG.get(name, {})
    q, row, _ = FG._pick_example(MA.folder(name), v, cfg.get('example'), 'success', cfg.get('prefer'))
    m = D.map_of_query(q, MA.folder(name))
    if m is None:
        mp = D.find_map(MA.folder(name), v)
        m = D.load_map(mp) if mp is not None else None
    FG.panel_sensor(axs[0], q)
    FG.panel_map(axs[1], q, m, D.outcome(row, q))
    FG.panel_votes(axs[2], q, m)


def aerial_column(axs, frame=5841):
    """One tune query of the satellite demo, from the stored results (as scripts/aerial/example_figs.py); corners
    only."""
    import csv
    from ft_oracle_count import pose3
    from ellipse_recog.aerial import pieces as PC
    from ellipse_recog.aerial import queries as Q
    from ellipse_recog.aerial.data import OUT, Frames, Mount
    from ellipse_recog.aerial.tri_gpu import DirCount
    repo = Path(__file__).resolve().parents[2]
    idn = 'tk2460-t12-g512-s0-ordnfa'
    run = f'{OUT}/pieces_runs/ky_h24800_p5o200_dircd12k_h25_kbL_t12q4k_b512'
    r = next(x for x in csv.DictReader(open(f'{OUT}/results/ic-h1000-{idn}-gpu05-mean_z-thrall100-n300.csv'))
             if int(x['frame']) == frame)
    z = np.load(f'{OUT}/results/pc-hyp1000-pc-{idn}.npz')
    i, k = int(np.flatnonzero(z['frame'] == frame)[0]), int(r['chosen'])
    t, head = z['t'][i][k][:2], float(z['head'][i][k])
    meta = json.load(open(f'{run}/meta.json'))
    V = tomllib.load(open(repo / 'configs/aerial/variants.toml', 'rb'))
    cvar = V[meta['count_variant']]
    qc, _, _ = Q.frame_points(frame, cvar)
    qd = Q.frame_dirs(frame, cvar)
    Rt, t_true, s = Frames().true_similarity(frame, Mount.load(), 80.0)
    R = np.array([[math.cos(head), -math.sin(head)], [math.sin(head), math.cos(head)]])
    p = s * qc @ R.T + t
    c, half = p.mean(0), 75.0
    xc, dc = PC.piece_count_set(c - half - 20, c + half + 20, 0.0, meta['half'], meta['count_variant'])
    R3, t3 = pose3(head, t)
    _, pairs = DirCount(xc, dc, 2.0, math.pi / 2).count(R3, t3, np.c_[s * qc, np.zeros(len(qc))], qd, math.radians(10.0))
    hit = np.zeros(len(qc), bool)
    hit[pairs[:, 0]] = True
    import cv2
    from ellipse_recog.aerial import satellite as S
    from ellipse_recog.aerial.satmap import SHIFT
    img = cv2.cvtColor(cv2.imread(f'{OUT}/cache/img025/drone/{frame:06d}.png'), cv2.COLOR_BGR2RGB)
    mz = np.load(f'{OUT}/cache/img025/drone/{frame:06d}.npz')
    pxq = qc / (float(mz['gsd']) * 80.0 / float(mz['height'])) * np.array([1, -1]) + mz['nadir']
    ax = axs[0]                                                    # the drone image with its corners
    ax.imshow(img)
    ax.plot(pxq[~hit, 0], pxq[~hit, 1], 'X', ms=5, mfc=MPL['unmatched'], mec='white', mew=0.5, ls='none')
    ax.plot(pxq[hit, 0], pxq[hit, 1], 'o', ms=5.5, mfc=MPL['matched'], mec='white', mew=0.7, ls='none')
    ax.set_xlim(0, img.shape[1])
    ax.set_ylim(img.shape[0], 0)
    ax = axs[1]                                                    # the satellite map, its corners and the placed query
    sh = np.asarray(json.load(open(SHIFT))['shift_en'])
    sat, _ = S.raster(S.TileCache('google_sat', 19, S.STUDENT_ROOT, size=256), c[0] - half + sh[0], c[1] - half + sh[1],
                      c[0] + half + sh[0], c[1] + half + sh[1], 0.25)
    ax.imshow(cv2.cvtColor(sat, cv2.COLOR_BGR2RGB), extent=(c[0] - half, c[0] + half, c[1] - half, c[1] + half), zorder=0)
    ax.plot(xc[:, 0], xc[:, 1], 'o', ms=4, mfc=MPL['map'], mec='white', mew=0.5, ls='none')
    pt = s * qc @ Rt.T + t_true
    ax.plot(pt[:, 0], pt[:, 1], 'o', ms=8, mfc='none', mec=MPL['truth'], mew=1.4, ls='none')
    ax.plot(p[hit, 0], p[hit, 1], 'o', ms=7, mfc=MPL['matched'], mec='white', mew=0.8, ls='none')
    ax.plot(p[~hit, 0], p[~hit, 1], 'X', ms=8, mfc=MPL['unmatched'], mec='white', mew=0.8, ls='none')
    for pose_t, ang, col, lw in ((t_true, math.atan2(Rt[1, 0], Rt[0, 0]), MPL['truth'], 6.0), (t, head, MPL['estimate'], 3.0)):
        f = 18.0 * np.array([-math.sin(ang), math.cos(ang)])     # the image "up" direction
        ax.annotate('', xy=pose_t + f, xytext=pose_t, arrowprops=dict(arrowstyle='-|>', color=col, lw=lw, shrinkA=0, shrinkB=0))
        ax.plot(*pose_t, 'o', ms=9, color=col)
    ax.set_xlim(c[0] - half, c[0] + half)
    ax.set_ylim(c[1] - half, c[1] + half)
    ax.set_aspect('equal')
    FG._scale_bar(ax, [c[0] - half, c[0] + half, c[1] - half, c[1] + half])
    T, BV = [], []                                                 # the verified vote bins of all 100 pieces
    for f in sorted(glob.glob(f'{run}/s0/[0-9]*.npz')):
        zz = np.load(f)
        j = int(np.flatnonzero(zz['frame'] == frame)[0])
        ok = zz['g_bvotes'][j] > 0
        T.append(zz['g_t'][j][ok, :2])
        BV.append(zz['g_bvotes'][j][ok])
    T, BV = np.concatenate(T), np.concatenate(BV)
    ax = axs[2]
    ax.scatter(T[:, 0], T[:, 1], s=1 + 14 * (BV / BV.max()) ** 2, c=MPL['vote'], lw=0)
    ax.plot(*t_true, 'o', ms=20, mfc='none', mec=MPL['truth'], mew=2.5, zorder=6)
    ax.plot(*t, '*', ms=17, mfc=MPL['estimate'], mec='#333333', mew=0.8, zorder=7)
    ax.set_xlim(meta['lo'][0], meta['hi'][0])
    ax.set_ylim(meta['lo'][1], meta['hi'][1])
    ax.set_aspect('equal')
    FG._scale_bar(ax, [meta['lo'][0], meta['hi'][0], meta['lo'][1], meta['hi'][1]])


def cross_column(axs):
    """One Glen Shields scan found in the joint map of five LiDAR datasets (scripts/cross/example_figs.py)."""
    z = np.load(MA.ROOT / 'cross' / 'fig' / 'example' / 'banner_example.npz', allow_pickle=True)
    q, hit, p, w = z['q'], z['hit'].astype(bool), z['p'], z['window']
    ax = axs[0]
    ax.plot(-q[hit, 1], q[hit, 0], 'o', ms=6, mfc=MPL['matched'], mec='white', mew=0.8, ls='none')
    ax.plot(-q[~hit, 1], q[~hit, 0], 'X', ms=7, mfc=MPL['unmatched'], mec='white', mew=0.8, ls='none')
    ax.plot(0, 0, '^', ms=12, color='#333333')
    r = 1.05 * np.abs(q).max()
    ax.set_xlim(-r, r)
    ax.set_ylim(-r, r)
    ax.set_aspect('equal')
    FG._scale_bar(ax, [-r, r, -r, r])
    ax = axs[1]
    ax.plot(z['map_xy'][:, 0], z['map_xy'][:, 1], 'o', ms=4, mfc=MPL['map'], mec='white', mew=0.5, ls='none')
    ax.plot(p[hit, 0], p[hit, 1], 'o', ms=7, mfc=MPL['matched'], mec='white', mew=0.8, ls='none')
    ax.plot(p[~hit, 0], p[~hit, 1], 'X', ms=8, mfc=MPL['unmatched'], mec='white', mew=0.8, ls='none')
    L = 0.12 * (w[1] - w[0])
    for t, h, col, lw in ((z['t_true'], float(z['head_true']), MPL['truth'], 6.0), (z['t_est'], float(z['head_est']), MPL['estimate'], 3.0)):
        f = L * np.array([math.cos(h), math.sin(h)])
        ax.annotate('', xy=t + f, xytext=t, arrowprops=dict(arrowstyle='-|>', color=col, lw=lw, shrinkA=0, shrinkB=0))
        ax.plot(*t, 'o', ms=9, color=col)
    ax.set_xlim(w[0], w[1])
    ax.set_ylim(w[2], w[3])
    ax.set_aspect('equal')
    FG._scale_bar(ax, list(w))
    ax = axs[2]
    a = z['all_xy']
    ax.plot(a[:, 0], a[:, 1], '.', ms=1.5, color='#d0d0d0')
    gw = z['groups_w']
    if len(gw):
        o = np.argsort(gw)
        ax.scatter(z['groups_xy'][o, 0], z['groups_xy'][o, 1], s=60 + 440 * gw[o] / gw.max(), c=MPL['vote'], edgecolors='white', linewidths=1.0, zorder=4)
    ax.plot(*z['t_true'], 'o', ms=20, mfc='none', mec=MPL['truth'], mew=2.5, zorder=6)
    ax.plot(*z['t_est'], '*', ms=17, mfc=MPL['estimate'], mec='#333333', mew=0.8, zorder=7)
    ax.set_aspect('equal')
    ax.margins(0.03)
    x0, x1 = a[:, 0].min(), a[:, 0].max()
    y0, y1 = a[:, 1].min(), a[:, 1].max()
    FG._scale_bar(ax, [x0, x1, y0 - 0.25 * (x1 - x0), y1])
    ax.set_ylim(y0 - 0.25 * (x1 - x0), y1 + 0.1 * (x1 - x0))


def main():
    n = len(COLUMNS)
    fig, axs = plt.subplots(3, n, figsize=(4.3 * n, 13.6), gridspec_kw=dict(hspace=0.06, wspace=0.06))
    for k, (name, title, numbers) in enumerate(COLUMNS):
        col = axs[:, k]
        try:
            {'aerial': aerial_column, 'cross': cross_column}[name](col) if name in ('aerial', 'cross') else demo_column(col, name)
        except Exception as e:                                     # a demo without stored debug files stays empty
            print(f'{name}: FAILED {type(e).__name__}: {e}')
        for ax in col:
            clean(ax)
    fig.canvas.draw()
    for k, (name, title, numbers) in enumerate(COLUMNS):
        b = axs[1, k].get_position()
        fig.text(0.5 * (b.x0 + b.x1), 0.905, title, ha='center', va='bottom', fontsize=15)
        fig.text(0.5 * (b.x0 + b.x1), 0.092, numbers, ha='center', va='top', fontsize=15)
    for r, label in enumerate(ROWS):
        b = axs[r, 0].get_position()
        fig.text(0.112, 0.5 * (b.y0 + b.y1), label, ha='right', va='center', rotation=90, fontsize=14)
    h = [Line2D([], [], marker='o', ls='none', ms=7, mfc=MPL['map'], mec='white', label='map landmarks'),
         Line2D([], [], marker='o', ls='none', ms=9, mfc=MPL['matched'], mec='white', label='query landmark on a map landmark'),
         Line2D([], [], marker='X', ls='none', ms=10, mfc=MPL['unmatched'], mec='white', label='query landmark without one'),
         Line2D([], [], color=MPL['estimate'], lw=3, marker='*', ms=13, label='answered pose'),
         Line2D([], [], color=MPL['truth'], lw=3, marker='o', ms=9, mfc='none', mew=2, label='true pose'),
         Line2D([], [], marker='o', ls='none', ms=7, mfc=MPL['vote'], mec='none', label='votes')]
    fig.legend(handles=h, loc='lower center', ncol=6, frameon=False, fontsize=14, bbox_to_anchor=(0.5, 0.03))
    fig.suptitle('One found query per demo: the same hash, vote and count for every sensor', fontsize=19, y=0.985)
    out = MA.ROOT / '_viz' / 'banner.png'
    fig.savefig(out, dpi=100, bbox_inches='tight')
    print('wrote', out)


if __name__ == '__main__':
    main()
