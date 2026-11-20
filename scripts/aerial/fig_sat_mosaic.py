"""Figure: the satellite mosaic (student tiles; stays on this machine) with the map landmarks of some variants, and
the flight track. Optional crop for a close view.

    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/aerial/fig_sat_mosaic.py \
        --variants seg_roof30 cor_roofc seg_treec [--crop E N HALF]
Output: data/work/demos/aerial/fig/sat_mosaic[_crop].png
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

from ellipse_recog.aerial import satmap  # noqa: E402
from ellipse_recog.aerial.data import OUT, Frames  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COLS = ['#e7298a', '#ffd92f', '#1b9e77', '#2a78d6', '#eb6834']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variants', nargs='+', default=['seg_roof30', 'cor_roofc'])
    ap.add_argument('--crop', nargs=3, type=float, default=None)
    a = ap.parse_args()
    V = tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))
    meta = json.load(open(f'{OUT}/sat/mosaic_z19_g0.5.json'))
    img = cv2.cvtColor(cv2.imread(f'{OUT}/sat/mosaic_z19_g0.5.jpg'), cv2.COLOR_BGR2RGB)
    g, e0, n1 = meta['gsd'], meta['e0'], meta['n1']
    h, w = img.shape[:2]
    ext = (e0, e0 + w * g, n1 - h * g, n1)
    shift = np.asarray(json.load(open(satmap.SHIFT))['shift_en'])
    fig, ax = plt.subplots(figsize=(14, 11) if a.crop is None else (10, 10))
    ax.imshow(img, extent=ext)
    F = Frames()
    tr = F.enu[F.ok, :2]
    ax.plot(tr[:, 0], tr[:, 1], '-', color='white', lw=0.8, alpha=0.7, label='flight track (RTK)')
    for v, c in zip(a.variants, COLS):
        x, _, _ = satmap.sat_points(V[v])
        x = x + shift                       # draw on the tiles as they are (the shift is an evaluation calibration)
        ax.scatter(x[:, 0], x[:, 1], s=6 if a.crop is None else 22, c=c, label=f'{v}: {len(x)} landmarks', lw=0)
    if a.crop:
        ce, cn, hw = a.crop
        ax.set_xlim(ce - hw, ce + hw)
        ax.set_ylim(cn - hw, cn + hw)
        L = 20 if hw < 100 else 50
        x0, y0 = ce - hw + 0.05 * hw, cn - hw + 0.06 * hw
    else:
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        L = 200
        x0, y0 = ext[0] + 30, ext[2] + 40
    ax.plot([x0, x0 + L], [y0, y0], 'w-', lw=4)
    ax.text(x0 + L / 2, y0 + (8 if L > 50 else 3), f'{L} m', color='w', ha='center', fontsize=11)
    ax.set_xlabel('east (m)')
    ax.set_ylabel('north (m)')
    ax.set_title('Satellite map of the flight area (student tiles, zoom 20 at 0.25 m for detection; north up) '
                 'with the landmarks detected in it', fontsize=11)
    ax.legend(loc='upper right', fontsize=9, markerscale=3 if a.crop is None else 1.5)
    fig.tight_layout()
    os.makedirs(f'{OUT}/fig', exist_ok=True)
    fig.savefig(f'{OUT}/fig/sat_mosaic' + ('_crop' if a.crop else '') + '.png', dpi=100)


if __name__ == '__main__':
    main()
