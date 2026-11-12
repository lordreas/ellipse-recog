"""Figure of G4 answers from the debug files: per query the turned panorama with its landmark pixels and the
mosaic around the labelled position with the map landmarks (cyan), the query landmarks moved by the
engine's pose (red: matched, yellow: not), the labelled position (white star) and the answer (red cross).

    env -u PYTHONPATH uv run python scripts/vigor/g4_figure.py --tag mk2__e2d_tile2__tile --pids a,b,c --out name
"""
from __future__ import annotations

import argparse
import math

import cv2
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

import data as D  # noqa: E402
import mosaic  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--area', default='m1')
    ap.add_argument('--tag', default='mk2__e2d_tile2__tile')
    ap.add_argument('--pids', required=True)
    ap.add_argument('--out', default='g4_answers')
    ap.add_argument('--radius', type=float, default=25.0)
    a = ap.parse_args()
    pids = a.pids.split(',')
    A, img = mosaic.load(a.area)
    fig, axs = plt.subplots(len(pids), 2, figsize=(26, 8 * len(pids)), gridspec_kw=dict(width_ratios=[2, 1]))
    axs = np.atleast_2d(axs)
    for ax, pid in zip(axs, pids):
        z = np.load(D.OUT / 'debug' / a.tag / f'{pid}.npz', allow_pickle=False)
        Mp = np.load(str(z['map']))
        pim = cv2.imread(str(z['image']))[:, :, ::-1]
        uv = z['landmark_uv']
        matched = np.zeros(len(z['q_x']), bool)
        if len(z['matches']):
            matched[z['matches'][:, 0]] = True
        ax[0].imshow(pim)
        ax[0].plot(uv[matched, 0], uv[matched, 1], 'r+', ms=12, mew=2)
        ax[0].plot(uv[~matched, 0], uv[~matched, 1], 'y+', ms=12, mew=2)
        ax[0].set_title(str(z['text']))
        t_true = z['true_t']
        R_ = a.radius
        c0, r0 = mosaic.to_px(A, np.array([t_true[0] - R_, t_true[1] + R_]))
        c1, r1 = mosaic.to_px(A, np.array([t_true[0] + R_, t_true[1] - R_]))
        c0, r0, c1, r1 = int(max(c0, 0)), int(max(r0, 0)), int(c1), int(r1)
        sub = img[r0:r1, c0:c1]
        e0 = mosaic.to_xy(A, c0 - 0.5, r1 - 0.5)
        e1 = mosaic.to_xy(A, c1 - 0.5, r0 - 0.5)
        ax[1].imshow(sub, extent=[e0[0], e1[0], e0[1], e1[1]])
        mx = Mp['x']
        m = (np.abs(mx - t_true) < R_).all(1)
        ax[1].plot(mx[m, 0], mx[m, 1], 'c+', ms=9, mew=1.2)
        if bool(z['accepted']):
            P = float(z['est_s']) * z['q_x'] @ z['est_R'].T + z['est_t']
            ax[1].plot(P[matched, 0], P[matched, 1], 'rx', ms=10, mew=2)
            ax[1].plot(P[~matched, 0], P[~matched, 1], 'yx', ms=8, mew=1.5)
            ax[1].plot(*z['est_t'], 'r+', ms=25, mew=3)
            fwd = z['est_R'] @ [0, 4.0]
            ax[1].arrow(*z['est_t'], *fwd, color='r', width=0.25)
        ax[1].plot(*t_true, 'w*', ms=22, mec='k')
        fwd = z['true_R'] @ [0, 4.0]
        ax[1].arrow(*t_true, *fwd, color='w', width=0.15)
        ax[1].set_xlim(t_true[0] - R_, t_true[0] + R_)
        ax[1].set_ylim(t_true[1] - R_, t_true[1] + R_)
        ax[1].set_title('mosaic: map landmarks (cyan), query moved by the answer (red matched / yellow not)')
    out = D.OUT / 'fig' / f'{a.out}.png'
    fig.savefig(out, dpi=45, bbox_inches='tight')
    print(out)


if __name__ == '__main__':
    main()
