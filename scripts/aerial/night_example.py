"""Example figure of the night 2026-11-23/24: one report query that the method finds in the 2,460 km2 map.

Left: the drone image with its corners. Right: the satellite crop at the ANSWERED pose (the hypothesis that the
image check accepted) with the map corners and the drone corners placed by that pose. The scale comes from the
flight height, as in the method. The truth is used only to print the error in the terminal.

    scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/aerial/night_example.py [--frame N]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import tomllib

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ft_oracle_count import pose3  # noqa: E402

from ellipse_recog.aerial import maps as MP  # noqa: E402
from ellipse_recog.aerial import queries as Q  # noqa: E402
from ellipse_recog.aerial import satellite as S  # noqa: E402
from ellipse_recog.aerial.data import OUT, Frames, Mount  # noqa: E402
from ellipse_recog.aerial.satmap import SHIFT, map_dirs  # noqa: E402
from ellipse_recog.aerial.tri_gpu import DirCount  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IMG = f'{OUT}/cache/img025/drone'
RUN = 'report-B24.8km-P5o200-dircd12k-g512-s0'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frame', type=int, default=0, help='0 = the accepted report query with the median score')
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(f'{OUT}/results/ic-h1000-{RUN}-gpu05-mean_z-thrall100-n300.csv'))
            if r['accepted'] in ('True', '1')]
    rows.sort(key=lambda r: float(r['score']))
    r = next(x for x in rows if int(x['frame']) == a.frame) if a.frame else rows[len(rows) // 2]
    frame, k = int(r['frame']), int(r['chosen'])
    z = np.load(f'{OUT}/results/pc-hyp1000-pc-{RUN}.npz')
    i = int(np.flatnonzero(z['frame'] == frame)[0])
    t, head = z['t'][i][k][:2], float(z['head'][i][k])
    V = tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))
    var = V['d_harris05_d5k_ow4_z19']
    q, _, _ = Q.frame_points(frame, var)
    qd = Q.frame_dirs(frame, var)
    _, t_true, s = Frames().true_similarity(frame, Mount.load(), 80.0)
    print(f'frame {frame}: hypothesis {k} of the list, image score {float(r["score"]):.1f}, '
          f'{np.linalg.norm(t - t_true):.1f} m from the truth, count {int(z["count"][i][k])}')
    R = np.array([[math.cos(head), -math.sin(head)], [math.sin(head), math.cos(head)]])
    p = s * q @ R.T + t
    mp = MP.build_map('big_d_harris05_d5k_z19', 5000.0, V)
    counter = DirCount(mp.x, map_dirs('big_d_harris05_d5k_z19', 5000.0, 'harris05_d5k_ow4'), 2.0, math.pi / 2)
    R3, t3 = pose3(head, t)
    n_dir, pairs = counter.count(R3, t3, np.c_[s * q, np.zeros(len(q))], qd, math.radians(10.0))

    img = cv2.cvtColor(cv2.imread(f'{IMG}/{frame:06d}.png'), cv2.COLOR_BGR2RGB)
    m = np.load(f'{IMG}/{frame:06d}.npz')
    g, nad, h = float(m['gsd']), m['nadir'], float(m['height'])
    px = q / (g * 80.0 / h) * np.array([1, -1]) + nad
    c, half = p.mean(0), 80.0
    box = (c[0] - half, c[1] - half, c[0] + half, c[1] + half)
    sh = np.asarray(json.load(open(SHIFT))['shift_en'])
    sat, _ = S.raster(S.TileCache('google_sat', 19, S.STUDENT_ROOT, size=256), box[0] + sh[0], box[1] + sh[1],
                      box[2] + sh[0], box[3] + sh[1], 0.25)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 7.0))
    a1.imshow(img)
    a1.scatter(px[:, 0], px[:, 1], s=28, facecolors='none', edgecolors='yellow', label=f'drone corners ({len(px)})')
    if len(pairs):
        a1.scatter(px[pairs[:, 0], 0], px[pairs[:, 0], 1], s=28, c='magenta', label=f'matched with direction ({n_dir})')
    a1.set_xlabel('drone image')
    a1.set_xticks([])
    a1.set_yticks([])
    a1.legend(loc='lower right', fontsize=8)
    a2.imshow(cv2.cvtColor(sat, cv2.COLOR_BGR2RGB), extent=(box[0], box[2], box[1], box[3]))
    mx = mp.x[(np.abs(mp.x[:, 0] - c[0]) < half) & (np.abs(mp.x[:, 1] - c[1]) < half)]
    a2.scatter(mx[:, 0], mx[:, 1], s=12, c='#2166ac', label='map corners')
    a2.scatter(p[:, 0], p[:, 1], s=28, facecolors='none', edgecolors='orange', label='drone corners at the answered pose')
    if len(pairs):
        a2.scatter(p[pairs[:, 0], 0], p[pairs[:, 0], 1], s=28, c='magenta', label='matched with direction')
    a2.set_xlim(box[0], box[2])
    a2.set_ylim(box[1], box[3])
    a2.set_xlabel('satellite map at the answered pose (160 m x 160 m)')
    a2.set_xticks([])
    a2.set_yticks([])
    a2.legend(loc='lower right', fontsize=8)
    fig.suptitle(f'Report query found in the 2,460 km2 map (frame {frame})')
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = f'{OUT}/fig/night/night_example_{frame}.png'
    fig.savefig(out, dpi=150)
    print('wrote', out)


if __name__ == '__main__':
    main()
