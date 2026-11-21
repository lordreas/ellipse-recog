"""Figure: landmark types on one drone image (top row, turned north up with the TRUE pose: figure only) and the same
place in the satellite image (bottom row); a landmark with a counterpart within 3 m in the other view is filled.

    scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python scripts/aerial/fig_types.py --frame 2116
Needs the RoMa oracle crops (roma/img/<frame>_drone.png, _sat.png; tune frames). Output: fig/types_<frame>.png
"""
from __future__ import annotations

import argparse
import json
import os
import tomllib

import matplotlib

matplotlib.use('Agg')
import cv2  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from ellipse_recog.aerial import queries as Q  # noqa: E402
from ellipse_recog.aerial import satmap  # noqa: E402
from ellipse_recog.aerial.data import OUT, Frames, Mount  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LABEL = {'d_harris05_d5k': 'Harris corners (0.5 m, 5,000 per km2)', 'd_lsd025_j': 'line junctions (LSD)',
         'd_lsd025_m': 'long-line mid points (LSD)', 'seg_roof30': 'roof centroids (SAM, shape rule)',
         'd_tree_dt': 'tree tops (canopy distance maxima)'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frame', type=int, required=True)
    ap.add_argument('--types', nargs='+', default=['d_harris05_d5k', 'd_lsd025_j', 'd_lsd025_m', 'seg_roof30',
                                                    'd_tree_dt'])
    ap.add_argument('--radius', type=float, default=3.0)
    a = ap.parse_args()
    V = tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))
    F, M = Frames(), Mount.load()
    name = f'{a.frame:06d}'
    dimg = cv2.cvtColor(cv2.imread(f'{OUT}/roma/img/{name}_drone.png'), cv2.COLOR_BGR2RGB)
    simg = cv2.cvtColor(cv2.imread(f'{OUT}/roma/img/{name}_sat.png'), cv2.COLOR_BGR2RGB)
    box = np.load(f'{OUT}/roma/img/{name}_box.npz')
    g, e0, n1 = float(box['gsd']), float(box['e0']), float(box['n1'])
    shift = np.asarray(json.load(open(satmap.SHIFT))['shift_en'])
    R, t, s = F.true_similarity(a.frame, M, 80.0)

    def px(en):
        return np.c_[(en[:, 0] - e0) / g, (n1 - en[:, 1]) / g]
    n = len(a.types)
    fig, axes = plt.subplots(2, n, figsize=(4.2 * n, 8.8))
    for c, v in enumerate(a.types):
        q, _, _ = Q.frame_points(a.frame, V[v])
        de = s * q @ R.T + t                          # drone landmarks at the true pose (ENU)
        me, _, _ = satmap.sat_points(V[v])            # map landmarks (shift-corrected ENU)
        inb = (me[:, 0] > e0) & (me[:, 0] < e0 + simg.shape[1] * g) & (me[:, 1] < n1) & (me[:, 1] > n1 - simg.shape[0] * g)
        me = me[inb]
        hd = np.isfinite(cKDTree(me).query(de, distance_upper_bound=a.radius)[0]) if len(me) and len(de) else \
            np.zeros(len(de), bool)
        hm = np.isfinite(cKDTree(de).query(me, distance_upper_bound=a.radius)[0]) if len(me) and len(de) else \
            np.zeros(len(me), bool)
        for r, (img, pts, hit, tag) in enumerate(((dimg, px(de), hd, 'drone'), (simg, px(me + shift), hm, 'satellite'))):
            ax = axes[r, c]
            ax.imshow(img)
            ax.scatter(pts[~hit, 0], pts[~hit, 1], s=18, facecolors='none', edgecolors='#ff3b30', linewidths=1.0)
            ax.scatter(pts[hit, 0], pts[hit, 1], s=18, c='#34c759', edgecolors='k', linewidths=0.4)
            ax.set_xlim(0, img.shape[1])
            ax.set_ylim(img.shape[0], 0)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(f'{LABEL.get(v, v)}\n{tag}: {len(pts)}, with a partner within 3 m: {int(hit.sum())}',
                             fontsize=10)
            else:
                ax.set_title(f'{tag}: {len(pts)}, with a partner: {int(hit.sum())}', fontsize=10)
            L = 20 / g
            ax.plot([10, 10 + L], [img.shape[0] - 12] * 2, 'w-', lw=3)
            ax.text(10 + L / 2, img.shape[0] - 20, '20 m', color='w', ha='center', fontsize=9)
    fig.suptitle(f'Landmark types on drone frame {a.frame} (top; turned north up with the true pose, figure only) and '
                 f'the satellite tile crop of the same 160 m box (bottom). Filled: a partner within 3 m in the other view.',
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.subplots_adjust(hspace=0.18)
    os.makedirs(f'{OUT}/fig', exist_ok=True)
    fig.savefig(f'{OUT}/fig/types_{a.frame}.png', dpi=95)


if __name__ == '__main__':
    main()
