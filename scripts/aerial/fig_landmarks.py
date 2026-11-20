"""Figure: what the front-end detects in one drone image, against the map at the true pose.

Left: levelled drone image with the query landmarks of a variant (circles), the building footprints of the map
drawn with the TRUE pose (yellow outlines; figure only) and the map centroids (blue dots); found again within the
radius = filled. Right: the same for a second variant.
    scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python scripts/aerial/fig_landmarks.py --frame 2516
Output: data/work/demos/aerial/fig/landmarks_<frame>.png
"""
from __future__ import annotations

import argparse
import os
import tomllib

import matplotlib

matplotlib.use('Agg')
import cv2  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from ellipse_recog.aerial import buildings  # noqa: E402
from ellipse_recog.aerial import maps as MP  # noqa: E402
from ellipse_recog.aerial import queries as Q  # noqa: E402
from ellipse_recog.aerial.camera import query_to_pixels  # noqa: E402
from ellipse_recog.aerial.data import OUT, Frames, Mount  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frame', type=int, required=True)
    ap.add_argument('--variants', nargs='+', default=['seg_roof30', 'seg_all'])
    ap.add_argument('--maps', nargs='+', default=['msb', 'msb'])
    ap.add_argument('--radius', type=float, default=3.0)
    a = ap.parse_args()
    V = tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))
    F, M = Frames(), Mount.load()
    d = Q._load(a.frame)
    g, H = float(d['gsd']), float(d['height'])
    img, valid, nad = F.query_image(a.frame, M, g, H)
    R, t, s = F.true_similarity(a.frame, M, H)
    b = buildings.load()
    st, P, cen = b['outline_start'], b['outline'], b['centroid']
    near = np.flatnonzero(np.abs(cen - t).max(1) < 120)
    fig, axes = plt.subplots(1, len(a.variants), figsize=(7.5 * len(a.variants), 7))
    axes = np.atleast_1d(axes)
    for ax, vname, mname in zip(axes, a.variants, a.maps):
        mp = MP.build_map(mname, 500)
        q, sc, _ = Q.frame_points(a.frame, V[vname])
        p = s * q @ R.T + t
        hit = np.isfinite(cKDTree(mp.x).query(p, distance_upper_bound=a.radius)[0]) if len(p) else np.zeros(0, bool)
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        for k in near:
            uv = query_to_pixels(((P[st[k]:st[k + 1]] - t) @ R) / s, nad, g)
            ax.plot(np.r_[uv[:, 0], uv[:1, 0]], np.r_[uv[:, 1], uv[:1, 1]], '-', color='yellow', lw=0.8)
        mq = ((mp.x - t) @ R) / s
        inv = np.abs(mq).max(1) < 90
        muv = query_to_pixels(mq[inv], nad, g)
        ax.scatter(muv[:, 0], muv[:, 1], s=10, c='#2166ac', label='map landmarks (true pose)')
        uv = query_to_pixels(q, nad, g)
        ax.scatter(uv[~hit, 0], uv[~hit, 1], s=40, facecolors='none', edgecolors='red', linewidths=1.2,
                   label=f'drone landmarks, no map landmark within {a.radius:g} m ({int((~hit).sum())})')
        ax.scatter(uv[hit, 0], uv[hit, 1], s=40, c='lime', edgecolors='k', linewidths=0.6,
                   label=f'found again ({int(hit.sum())})')
        ax.set_xlim(0, img.shape[1])
        ax.set_ylim(img.shape[0], 0)
        L = 20 / g
        ax.plot([12, 12 + L], [img.shape[0] - 14] * 2, 'w-', lw=4)
        ax.text(12 + L / 2, img.shape[0] - 24, '20 m', color='w', ha='center', fontsize=11)
        ax.set_title(f'{vname} against {mname}: {len(q)} landmarks, {int(hit.sum())} found again', fontsize=11)
        ax.legend(loc='upper right', fontsize=8, framealpha=0.85)
        ax.axis('off')
    fig.suptitle(f'Frame {a.frame}: drone landmarks and the map drawn with the true pose (yellow: building footprints)',
                 fontsize=12)
    fig.tight_layout()
    os.makedirs(f'{OUT}/fig', exist_ok=True)
    fig.savefig(f'{OUT}/fig/landmarks_{a.frame}.png', dpi=100)


if __name__ == '__main__':
    main()
