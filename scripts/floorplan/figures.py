"""Result figures of the floor-plan demo from ``results/<variant>.csv``.

1. Plan per floor with the true query positions: green found, red wrong (line to the answer), grey no answer.
2. Offsets of the wrong answers from the truth (to see repetition: column period along the facade).

    env -u PYTHONPATH uv run python scripts/floorplan/figures.py <variant>
"""
from __future__ import annotations

import sys

import cv2
import numpy as np
import pandas as pd

from common import WORK
from plan_landmarks import mask_path


def main(variant: str):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    df = pd.read_csv(WORK / 'results' / f'{variant}.csv')
    df = df[df['in_map']]
    floors = sorted(df['map'].astype(str).unique())
    fig, axes = plt.subplots(1, len(floors) + 1, figsize=(9 * len(floors) + 6, 7),
                             gridspec_kw=dict(width_ratios=[3] * len(floors) + [2]))
    for ax, fl in zip(axes, floors):
        m = cv2.imread(str(mask_path(fl)), cv2.IMREAD_GRAYSCALE)
        H, W = m.shape
        ax.imshow(m[::4, ::4], cmap='gray', extent=[0, W * 0.01, 0, H * 0.01], alpha=0.5)
        d = df[df['map'].astype(str) == fl]
        no = d[~d['answered']]
        ok = d[d['found']]
        wr = d[d['wrong']]
        ax.plot(no['true_x'], no['true_y'], '.', color='0.6', ms=4, label=f'no answer ({len(no)})')
        ax.plot(ok['true_x'], ok['true_y'], '.', color='tab:green', ms=6, label=f'found ({len(ok)})')
        for _, r in wr.iterrows():
            ax.plot([r['true_x'], r['est_x']], [r['true_y'], r['est_y']], '-', color='tab:red', lw=0.6)
        ax.plot(wr['true_x'], wr['true_y'], '.', color='tab:red', ms=6, label=f'wrong ({len(wr)})')
        ax.set_xlim(3, 53)
        ax.set_ylim(1, 41)
        ax.set_aspect('equal')
        ax.legend(loc='lower left', fontsize=8)
        ax.set_title(f'{variant}: floor {fl}, {len(d)} queries')
    ax = axes[-1]
    if 'best_x' in df:                     # best group of every query (no rejection) that is not the truth
        wr = df[~df['best_found'] & df['best_x'].notna()]
        ax.plot(wr['best_x'] - wr['true_x'], wr['best_y'] - wr['true_y'], 'r.', ms=3)
        ax.set_title(f'best group not at the truth ({len(wr)}): best minus truth (m)')
    else:
        wr = df[df['wrong']]
        ax.plot(wr['est_x'] - wr['true_x'], wr['est_y'] - wr['true_y'], 'r.', ms=5)
        ax.set_title('wrong answers: answer minus truth (m)')
    ax.axhline(0, color='0.7', lw=0.5)
    ax.axvline(0, color='0.7', lw=0.5)
    ax.set_aspect('equal')
    fig.tight_layout()
    out = WORK / 'figs' / f'results_{variant}.png'
    fig.savefig(out, dpi=80)
    print(out)


def answer_figure(debug_npz: str, out_path: str):
    """Plan with the query landmarks at the engine's pose (red) and at the true pose (green)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    D = np.load(debug_npz, allow_pickle=True)
    M = np.load(str(D['map']))
    m = cv2.imread(str(M['bg_mask']), cv2.IMREAD_GRAYSCALE)
    H, W = m.shape
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(m[::4, ::4], cmap='gray', extent=[0, W * 0.01, 0, H * 0.01], alpha=0.5)
    ax.plot(M['x'][:, 0], M['x'][:, 1], '.', color='tab:blue', ms=3, label='plan landmarks')
    qx = D['q_x']
    ts = float(D['true_s']) if np.isfinite(D['true_s']) else 1.0
    pt = ts * qx @ D['true_R'].T + D['true_t']
    ax.plot(pt[:, 0], pt[:, 1], 'o', mfc='none', mec='tab:green', ms=6, label='query at true pose')
    ax.plot(*D['true_t'], '^', color='tab:green', ms=12)
    if np.isfinite(D['est_t']).all():
        pe = float(D['est_s']) * qx @ D['est_R'].T + D['est_t']
        ax.plot(pe[:, 0], pe[:, 1], 'x', color='tab:red', ms=6, label='query at engine pose')
        ax.plot(*D['est_t'], '^', color='tab:red', ms=12)
    ax.set_xlim(3, 53)
    ax.set_ylim(1, 41)
    ax.set_aspect('equal')
    ax.legend(loc='lower left', fontsize=8)
    ax.set_title(str(D['text']), fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=80)
    plt.close(fig)


if __name__ == '__main__':
    main(sys.argv[1])
