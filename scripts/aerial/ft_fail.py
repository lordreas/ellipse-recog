"""Failure analysis (night 2026-11-23, tune, ORACLE / truth side): the queries whose true place is NOT among the
best 100 verified hypotheses of the pieces agent at 625 km2 (results/pc-hyp-<run>.npz; "in the list" = a hypothesis
within 10 m and 5 deg of the truth). For each query: the number of landmarks, the count at the true pose without and
with the direction test (aerial/tri_gpu.DirCount, radius 2 m, 10 deg, the 625 km2 map), simple image measures (share
of vegetation by excess green, mean gradient), and a cause:
  A  few found again: count at the true pose below --few (geometric, 2 m);
  B  the direction disagrees: enough found again, but the direction keeps less than --dir-share of them;
  C  enough found again and in direction, the vote misses.

    scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/aerial/ft_fail.py \
        --hyp pc-tune-B12.5km-P5-dir-g512-s0 [--strip 3] [--figs 3]
Output: diag/ft_fail_<hyp>.csv, a table by cause, figures fig/night/fail_<frame>.png (drone image and satellite
crop at the true pose, landmarks drawn; the true pose is used for the figure only).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tomllib

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ft_oracle_count import pose3  # noqa: E402

from ellipse_recog.aerial import maps as MP  # noqa: E402
from ellipse_recog.aerial import queries as Q  # noqa: E402
from ellipse_recog.aerial.data import OUT, Frames, Mount  # noqa: E402
from ellipse_recog.aerial.satmap import SHIFT, map_dirs  # noqa: E402
from ellipse_recog.aerial.tri_gpu import DirCount  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IMG = f'{OUT}/cache/img025/drone'


def image_measures(frame):
    img = cv2.imread(f'{IMG}/{frame:06d}.png')
    m = np.load(f'{IMG}/{frame:06d}.npz')
    v = m['valid'] > 0
    f = img.astype(np.float32) / 255
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    exg = 2 * g - r - b
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gm = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    return dict(veg=float((exg[v] > 0.05).mean()), grad=float(gm[v].mean()), bright=float(gray[v].mean()))


def figure(frame, x80, qd, R, t, s, mp_x, counter, title, path, var):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from ellipse_recog.aerial import satellite as S
    img = cv2.cvtColor(cv2.imread(f'{IMG}/{frame:06d}.png'), cv2.COLOR_BGR2RGB)
    m = np.load(f'{IMG}/{frame:06d}.npz')
    g, nad, h = float(m['gsd']), m['nadir'], float(m['height'])
    px = x80 / (g * 80.0 / h) * np.array([1, -1]) + nad
    p = s * x80 @ R.T + t                                     # map frame at the true pose
    c = p.mean(0)
    half = 80.0
    box = (c[0] - half, c[1] - half, c[0] + half, c[1] + half)
    sh = np.asarray(json.load(open(SHIFT))['shift_en'])
    sat, _ = S.raster(S.TileCache('google_sat', 19, S.STUDENT_ROOT, size=256), box[0] + sh[0], box[1] + sh[1],
                      box[2] + sh[0], box[3] + sh[1], 0.25)
    R3, t3 = pose3(math.atan2(R[1, 0], R[0, 0]), t)
    n_dir, pairs = counter.count(R3, t3, np.c_[s * x80, np.zeros(len(x80))], qd, math.radians(10.0))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 6.5))
    a1.imshow(img)
    a1.scatter(px[:, 0], px[:, 1], s=28, facecolors='none', edgecolors='yellow', label=f'drone corners ({len(px)})')
    if len(pairs):
        a1.scatter(px[pairs[:, 0], 0], px[pairs[:, 0], 1], s=28, c='magenta', label=f'found again with direction ({n_dir})')
    a1.set_title(f'drone image, frame {frame}')
    a1.axis('off')
    a1.legend(loc='lower right', fontsize=8)
    a2.imshow(cv2.cvtColor(sat, cv2.COLOR_BGR2RGB), extent=(box[0], box[2], box[1], box[3]))
    mx = mp_x[(np.abs(mp_x[:, 0] - c[0]) < half) & (np.abs(mp_x[:, 1] - c[1]) < half)]
    a2.scatter(mx[:, 0], mx[:, 1], s=12, c='#2166ac', label='map corners')
    a2.scatter(p[:, 0], p[:, 1], s=28, facecolors='none', edgecolors='orange', label='drone corners at the true pose')
    if len(pairs):
        a2.scatter(p[pairs[:, 0], 0], p[pairs[:, 0], 1], s=28, c='magenta', label='found again with direction')
    a2.set_xlim(box[0], box[2])
    a2.set_ylim(box[1], box[3])
    a2.set_title('satellite map (zoom-19 tiles), north up')
    a2.axis('off')
    a2.legend(loc='lower right', fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hyp', default='pc-tune-B12.5km-P5-dir-g512-s0')
    ap.add_argument('--map', default='big_d_harris05_d5k_z19')
    ap.add_argument('--half', type=float, default=12500.0)
    ap.add_argument('--variant', default='d_harris05_d5k_ow4_z19')
    ap.add_argument('--map-dir', default='harris05_d5k_ow4')
    ap.add_argument('--strip', type=int, default=0)
    ap.add_argument('--few', type=int, default=12)
    ap.add_argument('--dir-share', type=float, default=0.6)
    ap.add_argument('--figs', type=int, default=0)
    a = ap.parse_args()
    V = tomllib.load(open(f'{REPO}/configs/aerial/variants.toml', 'rb'))
    var = V[a.variant]
    z = np.load(f'{OUT}/results/pc-hyp-{a.hyp}.npz')
    F, M = Frames(), Mount.load()
    allf = list(Q.cached_frames())
    motion = Q.motion_table() if a.strip else None
    mp = MP.build_map(a.map, a.half, V)
    md = map_dirs(a.map, a.half, a.map_dir)
    counter = DirCount(mp.x, md, 2.0, math.pi / 2)
    rows = []
    keep = {}
    for k, i in enumerate(z['frame']):
        i = int(i)
        if a.strip:
            j = allf.index(i)
            fs = allf[max(0, j - a.strip):j + a.strip + 1]
            q, _, _, _, qd = Q.strip_points(fs, i, var, motion, with_dir=True)
        else:
            q, _, _ = Q.frame_points(i, var)
            qd = Q.frame_dirs(i, var)
        R2, t2, s = F.true_similarity(i, M, 80.0)
        ang = math.atan2(R2[1, 0], R2[0, 0])
        ok = z['count'][k] > 0
        dt = np.linalg.norm(z['t'][k][ok][:, :2] - t2, axis=1)
        dh = np.abs((z['head'][k][ok] - ang + np.pi) % (2 * np.pi) - np.pi)
        in_list = bool(np.any((dt <= 10) & (dh <= math.radians(5))))
        row = dict(frame=i, n=len(q), in_list=in_list, **image_measures(i))
        if len(q) >= 4:
            x = np.c_[s * q, np.zeros(len(q))]
            R3, t3 = pose3(ang, t2)
            row['geo'] = counter.count(R3, t3, x, qd)[0]
            row['dir'] = counter.count(R3, t3, x, qd, math.radians(10.0))[0]
        else:
            row['geo'] = row['dir'] = 0
        g_, d_ = row['geo'], row['dir']
        row['cause'] = '' if in_list else ('A few found again' if g_ < a.few else
                                           'B direction disagrees' if d_ < a.dir_share * g_ else 'C vote misses')
        rows.append(row)
        keep[i] = (q, qd, R2, t2, s)
    df = pd.DataFrame(rows)
    out = f'{OUT}/diag/ft_fail_{a.hyp}.csv'
    df.to_csv(out, index=False)
    print(out)
    print(f'in the list {int(df.in_list.sum())} of {len(df)}')
    grp = df.groupby(df.in_list.map({True: 'in the list', False: 'not in the list'}))
    print(grp[['n', 'geo', 'dir', 'veg', 'grad', 'bright']].median().round(2).to_string())
    miss = df[~df.in_list]
    print(miss.groupby('cause')[['n', 'geo', 'dir', 'veg', 'grad']].agg(['count', 'median']).round(2).to_string())
    if a.figs:
        os.makedirs(f'{OUT}/fig/night', exist_ok=True)
        for cause in sorted(miss.cause.unique()):
            sel = miss[miss.cause == cause].sort_values('geo')
            for _, r in sel.iloc[[len(sel) // 2]].iterrows() if len(sel) else []:
                q, qd, R2, t2, s = keep[int(r.frame)]
                if len(q) < 4:
                    continue
                figure(int(r.frame), q, qd, R2, t2, s, mp.x, counter,
                       f'Not in the list at 625 km2 ({cause}): {int(r.n)} corners, {int(r.geo)} found again at the true '
                       f'pose, {int(r.dir)} with direction', f'{OUT}/fig/night/fail_{a.hyp}_{int(r.frame)}.png', var)
                print('figure', int(r.frame), cause)


if __name__ == '__main__':
    main()
